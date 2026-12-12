# SPDX-License-Identifier: Apache-2.0
"""Fuse affine8 HC up projection and stream mixing during prefill and C4 decode."""

import logging
from functools import cache

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    _qwen4_hyper_pointwise,
    _row_invariant_quantized_projection,
)

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.metal import _read_v2_metal_source, get_ops

_HIDDEN = 2048
_WIDTH = 4 * _HIDDEN
_RANK = 256
_ROWS = 4
_prefill_ready: bool | None = None
logger = logging.getLogger(__name__)


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qwen4_c4_affine8_hc_up_mix",
        input_names=["low", "normed", "weights", "scales", "biases"],
        output_names=["mixed"],
        source=_read_v2_metal_source("qwen4_hc_up_mix.metal"),
    )


@cache
def _log_path() -> None:
    logger.info("Qwen4 affine8 HC up projection and mix active")


def supports_hc_up_mix(linear: nn.Module) -> bool:
    return (
        type(linear) is nn.QuantizedLinear
        and linear.mode == "affine"
        and linear.group_size == 64
        and linear.bits == 8
        and "bias" not in linear
        and linear.weight.shape == (_WIDTH, _RANK // 4)
        and linear.weight.dtype == mx.uint32
        and linear.scales.shape == (_WIDTH, _RANK // 64)
        and linear.scales.dtype == mx.bfloat16
        and linear.biases is not None
        and linear.biases.shape == linear.scales.shape
        and linear.biases.dtype == mx.bfloat16
    )


def try_hc_up_mix(
    linear: nn.Module, low: mx.array, normed: mx.array
) -> mx.array | None:
    # Other projection shapes can choose a different MLX reduction order.
    if (
        mx.default_device() != mx.gpu
        or linear.training
        or low.shape != (1, _ROWS, _RANK)
        or normed.shape != (1, _ROWS, _WIDTH)
        or low.dtype != mx.bfloat16
        or normed.dtype != low.dtype
    ):
        return None

    _log_path()
    return _kernel()(
        inputs=[low, normed, linear.weight, linear.scales, linear.biases],
        template=[("T", low.dtype)],
        grid=(32 * _HIDDEN, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, _ROWS, _HIDDEN)],
        output_dtypes=[low.dtype],
    )[0]


def _pure_c4(ctx: PagedAttentionContext | None, hidden: mx.array) -> bool:
    return (
        ctx is not None
        and ctx.num_decode_requests
        == ctx.num_decode_tokens
        == len(ctx.offsets)
        == _ROWS
        and ctx.cu_seqlens == [0, 1, 2, 3, 4]
        and ctx.verify_window_q == 1
        and ctx.segment_positions is None
        and not ctx.all_rows_consumed
        and hidden.shape == (1, _ROWS, _WIDTH)
        and hidden.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


def hc_rows_eligible(
    ctx: PagedAttentionContext | None,
    hidden: mx.array,
    *,
    allow_singleton: bool = False,
) -> bool:
    """Only residual fusion admits singleton decode and short MTP verify steps."""
    if ctx is None or not ctx.cu_seqlens:
        return False
    decode_rows = ctx.num_decode_tokens
    enabled = (
        envs.VLLM_METAL_QWEN4_MIXED_HC
        if decode_rows
        else envs.VLLM_METAL_QWEN4_PREFILL_HC
    )
    single = (
        allow_singleton
        # One-row decode is the same packed shape with or without MTP; the
        # two- and three-row verification windows stay with the experiment.
        and (envs.VLLM_METAL_EXPERIMENT_QWEN4_MTP or decode_rows == 1)
        and ctx.num_decode_requests == len(ctx.offsets) == 1
        and decode_rows in (1, 2, 3)
        and ctx.cu_seqlens == [0, decode_rows]
        and ctx.verify_window_q == decode_rows
    )
    prefill = (
        ctx.verify_window_q == 1
        and decode_rows == ctx.num_decode_requests < len(ctx.offsets)
        and 2048 <= ctx.cu_seqlens[-1] - decode_rows <= 8192
    )
    return (
        enabled
        and (single or prefill)
        and not envs.VLLM_METAL_DISABLE_NAX
        and not ctx.all_rows_consumed
        and ctx.segment_positions is None
        and hidden.shape == (1, ctx.cu_seqlens[-1], _WIDTH)
        and hidden.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


@cache
def _prefill_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_affine8_up_mix",
        input_names=["act", "w", "scales", "biases", "xn"],
        output_names=["mixed"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal")
        + _read_v2_metal_source("qwen4_hc_prefill_header.metal"),
        source=_read_v2_metal_source("qwen4_hc_prefill.metal"),
    )


def _try_prefill_up_mix(
    linear: nn.QuantizedLinear, low: mx.array, normed: mx.array
) -> mx.array | None:
    """Run only the prefill suffix. Match MLX's unsplit 64x64 affine8 QMM."""
    global _prefill_ready  # noqa: PLW0603
    rows = normed.shape[1]
    if (
        _prefill_ready is False
        or mx.default_device() != mx.gpu
        or linear.training
        or rows <= 64
        or low.shape != (1, rows, _RANK)
        or normed.shape != (1, rows, _WIDTH)
        or low.dtype != mx.bfloat16
        or normed.dtype != low.dtype
    ):
        return None
    if _prefill_ready is None and not get_ops().nax_supported():
        _prefill_ready = False
        return None
    try:
        (mixed,) = _prefill_kernel()(
            inputs=[
                low.reshape(rows, _RANK),
                linear.weight,
                linear.scales,
                linear.biases,
                normed.reshape(rows, _WIDTH),
            ],
            template=[("T", normed.dtype), ("R", _RANK), ("H", _HIDDEN), ("HC", 4)],
            grid=(128 * (_HIDDEN // 16), (rows + 63) // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, rows, _HIDDEN)],
            output_dtypes=[normed.dtype],
        )
        if _prefill_ready is None:
            mx.eval(mixed)
            logger.info("Qwen4 HC prefill up projection and gated mix active")
    except RuntimeError as exc:
        if _prefill_ready:
            raise
        _prefill_ready = False
        logger.warning("Qwen4 HC prefill up projection uses the stock path: %s", exc)
        return None
    _prefill_ready = True
    return mixed


def mix_normalized(
    hc: Qwen4ExpGatedResidual, normed: mx.array, *, decode_rows: int
) -> mx.array:
    """Mix freshly normalized streams or the previous layer's fused residual."""
    activate, mix_streams, _ = _qwen4_hyper_pointwise(4, _HIDDEN)
    low = activate(hc.input_mix_weight_down(normed))
    if type(hc) is FusedHCUpMix and not hc.training and envs.VLLM_METAL_QWEN4_HC_UP_MIX:
        up = hc._up_mix_linear
        if decode_rows == normed.shape[1]:
            mixed = try_hc_up_mix(up, low, normed)
        else:
            mixed = _try_prefill_up_mix(
                up, low[:, decode_rows:], normed[:, decode_rows:]
            )
            if mixed is not None and decode_rows:
                # Keep the small decode projection independent of prefill length.
                decode = mix_streams(up(low[:, :decode_rows]), normed[:, :decode_rows])
                mixed = mx.concatenate([decode, mixed], axis=1)
        if mixed is not None:
            return mixed
    return mix_streams(hc.input_mix_weight_up(low), normed)


class FusedHCUpMix(Qwen4ExpGatedResidual):
    """Use the ordinary HC projection down and preserve the injection gate."""

    def __call__(self, hyper_input: mx.array):
        ctx = get_context()
        if (
            self.training
            or not envs.VLLM_METAL_QWEN4_HC_UP_MIX
            or ctx is None
            or not (
                hc_rows_eligible(ctx, hyper_input)
                or ("block_inject_weight" in self and _pure_c4(ctx, hyper_input))
            )
        ):
            return super().__call__(hyper_input)
        normed = self.hc_norm(hyper_input)
        mixed = mix_normalized(self, normed, decode_rows=ctx.num_decode_tokens)
        if "block_inject_weight" not in self:
            return mixed
        _, _, injection_gate = _qwen4_hyper_pointwise(4, _HIDDEN)
        injection = _row_invariant_quantized_projection(
            self.block_inject_weight, normed
        )
        return mixed, hyper_input, injection_gate(injection)
