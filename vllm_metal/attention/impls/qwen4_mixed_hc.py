# SPDX-License-Identifier: Apache-2.0
"""Fuse Qwen4 HC residual, normalization and injection on packed rows."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    Qwen4ExpRMSNorm,
)
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.qwen4_hc_up_mix import (
    FusedHCUpMix,
    hc_rows_eligible,
    mix_normalized,
)
from vllm_metal.metal import _read_v2_metal_source

logger = init_logger(__name__)
_HIDDEN = 2048
_STREAMS = 4
_WIDTH = _HIDDEN * _STREAMS
_ready: bool | None = None

# Submit early decoder layers while the host still builds later ones, as oMLX
# does: one layer at a time for the first few, then every third layer. Small
# steps only; prefill chunks are long enough to keep the GPU busy anyway.
_SUBMIT_WARMUP_LAYERS = 6
_SUBMIT_INTERVAL = 3
_SUBMIT_MAX_ROWS = 64


def _submits_after(index: int, count: int) -> bool:
    return index + 1 < count and (
        index < _SUBMIT_WARMUP_LAYERS or index % _SUBMIT_INTERVAL == 0
    )


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_affine8_write_norm_inject",
        input_names=[
            "residual",
            "branch",
            "previous_gate",
            "eps",
            "norm_weight",
            "weights",
            "scales",
            "biases",
        ],
        output_names=["written", "normed", "injection"],
        source=_read_v2_metal_source("qwen4_hc_norm_inject.metal"),
    )


@cache
def _epsilon(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


def _write_residual(residual: mx.array, branch: mx.array, gate: mx.array) -> mx.array:
    injection = branch[..., None, :] * gate[..., None]
    return residual + injection.reshape(residual.shape)


def _can_fuse(hc: Qwen4ExpGatedResidual) -> bool:
    if (
        type(hc) not in (Qwen4ExpGatedResidual, FusedHCUpMix)
        or type(hc.hc_norm) is not Qwen4ExpRMSNorm
        or hc.hc_norm.group_size != _HIDDEN
        or hc.hidden_size != _HIDDEN
        or hc.hc_count != _STREAMS
        or "block_inject_weight" not in hc
    ):
        return False
    norm, inject = hc.hc_norm, hc.block_inject_weight
    return (
        norm.weight.shape == (_WIDTH,)
        and norm.weight.dtype == mx.bfloat16
        and type(inject) is nn.QuantizedLinear
        and inject.mode == "affine"
        and inject.bits == 8
        and inject.group_size == 64
        and "bias" not in inject
        and inject.weight.shape == (_STREAMS, _WIDTH // 4)
        and inject.weight.dtype == mx.uint32
        and inject.scales.shape == (_STREAMS, _WIDTH // 64)
        and inject.scales.dtype == mx.bfloat16
        and inject.biases is not None
        and inject.biases.shape == inject.scales.shape
        and inject.biases.dtype == mx.bfloat16
    )


def _try_hc_norm_inject(hc, residual, branch, gate):
    global _ready  # noqa: PLW0603
    rows = residual.shape[1]
    if (
        _ready is False
        or residual.shape != (1, rows, _WIDTH)
        or branch.shape != (1, rows, _HIDDEN)
        or gate.shape != (1, rows, _STREAMS)
        or residual.dtype != mx.bfloat16
        or branch.dtype != residual.dtype
        or gate.dtype != residual.dtype
    ):
        return None
    norm, inject = hc.hc_norm, hc.block_inject_weight
    try:
        raw, normed, injection = _kernel()(
            inputs=[
                residual,
                branch,
                gate,
                _epsilon(norm.eps),
                norm.weight,
                inject.weight,
                inject.scales,
                inject.biases,
            ],
            template=[("T", residual.dtype)],
            grid=(512, 1, rows),
            threadgroup=(512, 1, 1),
            output_shapes=[residual.shape, residual.shape, gate.shape],
            output_dtypes=[residual.dtype] * 3,
        )
        if _ready is None:
            mx.eval(raw, normed, injection)
            logger.info("Qwen4 HC residual, norm, and injection fusion active")
    except RuntimeError as exc:
        if _ready is not None:
            raise
        _ready = False
        logger.warning("Qwen4 HC uses the stock path: %s", exc)
        return None
    _ready = True
    if rows in (1, 2, 3):
        logger.info_once("Qwen4 singleton HC fusion active, rows=%d", rows)
    return raw, normed, injection


def _packed_hc_eligible(ctx: PagedAttentionContext | None, hidden, input_ids) -> bool:
    return (
        input_ids is not None
        and input_ids.shape == hidden.shape[:2]
        and hc_rows_eligible(ctx, hidden, allow_singleton=True)
    )


def _from_normalized(hc, raw, normed, gate, *, decode_rows=0):
    return mix_normalized(hc, normed, decode_rows=decode_rows), raw, gate


def _take_transition(ctx, hc, hidden):
    pending = ctx.qwen4_mixed_hc_transition
    ctx.qwen4_mixed_hc_transition = None
    if pending is not None and pending[0] is hc and pending[1] is hidden:
        return pending[2], pending[3]
    return None


class _MixedHCDecoderLayer(Qwen4ExpDecoderLayer):
    _next_mixed_hc: Qwen4ExpGatedResidual | None = None
    _submit_after: bool = False

    def __call__(self, hidden_states, input_ids, mask, cache, position_ids):
        ctx = get_context()
        if self.training or not _packed_hc_eligible(ctx, hidden_states, input_ids):
            out = super().__call__(hidden_states, input_ids, mask, cache, position_ids)
        else:
            assert ctx is not None
            out = self._forward(
                ctx, hidden_states, input_ids, mask, cache, position_ids
            )
        if (
            self._submit_after
            and ctx is not None
            and not self.training
            and hidden_states.shape[0] * hidden_states.shape[1] <= _SUBMIT_MAX_ROWS
        ):
            # Same stream and dependencies; only the command-buffer boundary
            # moves, so the GPU starts while later layers are still built.
            pending = ctx.qwen4_mixed_hc_transition
            if pending is not None and pending[1] is out:
                mx.async_eval(out, pending[2], pending[3])
            else:
                mx.async_eval(out)
        return out

    def _forward(self, ctx, hidden_states, input_ids, mask, cache, position_ids):
        if "ple" in self:
            hidden_states = hidden_states + self.ple(
                hidden_states, input_ids, cache, mask
            )
        attn_hc = self.attn_hyper_connection
        carried = _take_transition(ctx, attn_hc, hidden_states)
        if carried is None:
            mixed, residual, gate = attn_hc(hidden_states)
        else:
            mixed, residual, gate = _from_normalized(
                attn_hc, hidden_states, *carried, decode_rows=ctx.num_decode_tokens
            )
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )

        mlp_hc = self.mlp_hyper_connection
        prepared = _try_hc_norm_inject(mlp_hc, residual, branch, gate)
        if prepared is None:
            mixed, residual, gate = mlp_hc(_write_residual(residual, branch, gate))
        else:
            mixed, residual, gate = _from_normalized(
                mlp_hc, *prepared, decode_rows=ctx.num_decode_tokens
            )
        branch = self.mlp(mixed)
        next_hc = self._next_mixed_hc
        if next_hc is not None:
            prepared = _try_hc_norm_inject(next_hc, residual, branch, gate)
            if prepared is not None:
                raw, normed, gate = prepared
                ctx.qwen4_mixed_hc_transition = next_hc, raw, normed, gate
                return raw
        return _write_residual(residual, branch, gate)


def install_qwen4_mixed_hc(body: Qwen4ExpModel) -> None:
    if not (envs.VLLM_METAL_QWEN4_MIXED_HC or envs.VLLM_METAL_QWEN4_PREFILL_HC):
        return
    for layer in body.layers:
        if type(layer) is Qwen4ExpDecoderLayer and _can_fuse(
            layer.mlp_hyper_connection
        ):
            layer.__class__ = _MixedHCDecoderLayer
    for layer, following in zip(body.layers, body.layers[1:], strict=False):
        if (
            type(layer) is _MixedHCDecoderLayer
            and type(following) is _MixedHCDecoderLayer
            and "ple" not in following
            and _can_fuse(following.attn_hyper_connection)
        ):
            object.__setattr__(layer, "_next_mixed_hc", following.attn_hyper_connection)
    if envs.VLLM_METAL_QWEN4_STAGED_SUBMIT:
        count = len(body.layers)
        for index, layer in enumerate(body.layers):
            if type(layer) is _MixedHCDecoderLayer and _submits_after(index, count):
                object.__setattr__(layer, "_submit_after", True)
