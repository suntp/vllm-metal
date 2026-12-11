# SPDX-License-Identifier: Apache-2.0
"""Fuse affine8 HC up projection and stream mixing in pure C4 decode."""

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
from vllm_metal.metal import _read_v2_metal_source

_HIDDEN = 2048
_WIDTH = 4 * _HIDDEN
_RANK = 256
_ROWS = 4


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
    logging.getLogger(__name__).info("Qwen4 affine8 HC up projection and mix active")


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


class DecodeHCUpMix(Qwen4ExpGatedResidual):
    """Reuse stock normalization, projection down and injection."""

    def __call__(self, hyper_input: mx.array):
        if (
            self.training
            or not envs.VLLM_METAL_QWEN4_HC_UP_MIX
            or not _pure_c4(get_context(), hyper_input)
        ):
            return super().__call__(hyper_input)

        normed = self.hc_norm(hyper_input)
        activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(4, _HIDDEN)
        low = activate(self.input_mix_weight_down(normed))
        mixed = try_hc_up_mix(self._up_mix_linear, low, normed)
        if mixed is None:
            mixed = mix_streams(self.input_mix_weight_up(low), normed)
        if "block_inject_weight" not in self:
            return mixed
        injection = _row_invariant_quantized_projection(
            self.block_inject_weight, normed
        )
        return mixed, hyper_input, injection_gate(injection)
