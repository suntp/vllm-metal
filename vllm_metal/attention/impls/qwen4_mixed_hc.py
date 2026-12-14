# SPDX-License-Identifier: Apache-2.0
"""Fuse Qwen4 HC residual, normalization and injection on packed rows."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
)
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.qwen4_hc_decode import (
    epsilon,
    has_hc_norm,
    take_transition,
    try_decode_down,
    write_residual,
)
from vllm_metal.attention.impls.qwen4_hc_projection import (
    _HIDDEN,
    _STREAMS,
    _WIDTH,
    has_hc_weights,
    same_bf16_bits,
    stock_injection_gate,
    try_hc_projection,
)
from vllm_metal.attention.impls.qwen4_hc_up_mix import (
    FusedHCUpMix,
    hc_rows_eligible,
    mix_normalized,
)
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = init_logger(__name__)
_ready: dict[int, bool] = {}

# Submit early decoder layers while the host still builds later ones, as oMLX
# does: one layer at a time for the first few, then every third layer. Small
# steps only; prefill chunks are long enough to keep the GPU busy anyway.
_SUBMIT_MAX_ROWS = 64


def _submits_after(index: int, count: int) -> bool:
    return index + 1 < count and (
        index < envs.VLLM_METAL_QWEN4_SUBMIT_WARMUP
        or index % envs.VLLM_METAL_QWEN4_SUBMIT_INTERVAL == 0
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
        header=_read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_norm_inject.metal"),
        compile_options={"math_mode": "safe"},
    )


def _can_fuse(hc: Qwen4ExpGatedResidual) -> bool:
    if type(hc) not in (Qwen4ExpGatedResidual, FusedHCUpMix) or not has_hc_norm(hc):
        return False
    inject = hc.get("block_inject_weight")
    plan = hc.__dict__.get("_hc_projection")
    if plan is not None and plan.matches_injector(inject):
        return True
    return has_hc_weights(inject, _STREAMS)


def _norm_inputs(hc, fast_host):
    if fast_host:
        cached = hc.__dict__.get("_decode_norm_inputs")
        if (
            cached is not None
            and hc.hidden_size == _HIDDEN
            and hc.hc_count == _STREAMS
            and cached[0].matches(hc)
        ):
            return cached[1]
        hc.__dict__.pop("_decode_norm_inputs", None)
    if not _can_fuse(hc):
        return None
    norm, inject = hc["hc_norm"], hc["block_inject_weight"]
    inputs = (
        epsilon(norm.eps),
        norm["weight"],
        inject["weight"],
        inject["scales"],
        inject["biases"],
    )
    if fast_host:
        bindings = get_ops().ModuleBindings(hc, [norm, inject])
        object.__setattr__(hc, "_decode_norm_inputs", (bindings, inputs))
    return inputs


def _try_hc_norm_inject(hc, residual, branch, gate, *, fast_host=False, decode=True):
    if residual.ndim != 3:
        return None
    rows = residual.shape[1]
    # Keep prefill in one bucket and validate each decode width independently.
    key = rows if decode else 0
    ready = _ready.get(key)
    if (
        ready is False
        or rows == 0
        or residual.shape != (1, rows, _WIDTH)
        or branch.shape != (1, rows, _HIDDEN)
        or gate.shape != (1, rows, _STREAMS)
        or residual.dtype != mx.bfloat16
        or branch.dtype != residual.dtype
        or gate.dtype != residual.dtype
    ):
        return None
    operands = _norm_inputs(hc, fast_host)
    if operands is None:
        return None
    try:
        raw, normed, injection = _kernel()(
            inputs=[residual, branch, gate, *operands],
            template=[("T", residual.dtype), ("GATHER_INJECT", rows > 1)],
            grid=(512, 1, rows),
            threadgroup=(512, 1, 1),
            output_shapes=[residual.shape, residual.shape, gate.shape],
            output_dtypes=[residual.dtype] * 3,
        )
        if ready is None:
            mx.eval(raw, normed, injection)
    except RuntimeError as exc:
        if ready:
            raise
        _ready[key] = False
        logger.warning("Qwen4 HC uses the stock path for rows=%d: %s", rows, exc)
        return None
    if ready is None:
        if key:
            written = write_residual(residual, branch, gate)
            normalized = hc["hc_norm"](written)
            if not (
                same_bf16_bits(raw, written)
                and same_bf16_bits(normed, normalized)
                and same_bf16_bits(injection, stock_injection_gate(hc, normalized))
            ):
                _ready[key] = False
                logger.warning("Qwen4 HC fusion failed bitwise check, rows=%d", rows)
                return None
            logger.info_once("Qwen4 decode HC fusion active, rows=%d", rows)
        _ready[key] = True
        logger.info("Qwen4 HC residual, norm, and injection fusion active")
    return raw, normed, injection


def _packed_hc_eligible(ctx: PagedAttentionContext | None, hidden, input_ids) -> bool:
    return (
        input_ids is not None
        and input_ids.shape == hidden.shape[:2]
        and hc_rows_eligible(ctx, hidden, allow_decode=True)
    )


def _prepare_transition(ctx, hc, residual, branch, gate):
    if type(hc) is FusedHCUpMix and hc._decode_down:
        prepared = try_decode_down(hc, ctx, residual, branch, gate)
        if prepared is not None:
            return prepared
    base = _try_hc_norm_inject(
        hc,
        residual,
        branch,
        gate,
        fast_host=ctx.qwen4_decode is not None,
        decode=ctx.num_decode_requests == len(ctx.offsets),
    )
    return (*base, None) if base is not None else None


def _from_normalized(hc, raw, normed, gate, low=None, *, ctx=None):
    # Writeback already produced the injection gate, including carried layers.
    decode_rows = ctx.num_decode_tokens if ctx is not None else 0
    if low is None:
        low, gate = try_hc_projection(hc, normed, ctx, gate) or (None, gate)
    mixed = mix_normalized(
        hc,
        normed,
        decode_rows=decode_rows,
        low=low,
        step=ctx.qwen4_decode if ctx is not None else None,
    )
    return mixed, raw, gate


class _MixedHCDecoderLayer(Qwen4ExpDecoderLayer):
    _next_mixed_hc: Qwen4ExpGatedResidual | None = None
    _submit_after: bool = False

    def __call__(self, hidden_states, input_ids, mask, cache, position_ids):
        ctx = get_context()
        training = self.training
        if training or not _packed_hc_eligible(ctx, hidden_states, input_ids):
            out = super().__call__(hidden_states, input_ids, mask, cache, position_ids)
        else:
            assert ctx is not None
            out = self._forward(
                ctx, hidden_states, input_ids, mask, cache, position_ids
            )
        if (
            self._submit_after
            and ctx is not None
            and not training
            and hidden_states.shape[0] * hidden_states.shape[1] <= _SUBMIT_MAX_ROWS
        ):
            # Same stream and dependencies; only the command-buffer boundary
            # moves, so the GPU starts while later layers are still built.
            pending = ctx.qwen4_mixed_hc_transition
            if pending is not None and pending[1] is out:
                mx.async_eval(out, *(x for x in pending[2:] if x is not None))
            else:
                mx.async_eval(out)
        return out

    def _forward(self, ctx, hidden_states, input_ids, mask, cache, position_ids):
        if "ple" in self:
            hidden_states = hidden_states + self["ple"](
                hidden_states, input_ids, cache, mask
            )
        attn_hc = self["attn_hyper_connection"]
        carried = take_transition(ctx, attn_hc, hidden_states)
        if carried is None:
            mixed, residual, gate = attn_hc(hidden_states)
        else:
            mixed, residual, gate = _from_normalized(
                attn_hc, hidden_states, *carried, ctx=ctx
            )
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )

        mlp_hc = self["mlp_hyper_connection"]
        prepared = _prepare_transition(ctx, mlp_hc, residual, branch, gate)
        if prepared is None:
            mixed, residual, gate = mlp_hc(write_residual(residual, branch, gate))
        else:
            mixed, residual, gate = _from_normalized(mlp_hc, *prepared, ctx=ctx)
        branch = self["mlp"](mixed)
        next_hc = self._next_mixed_hc
        if next_hc is not None:
            prepared = _prepare_transition(ctx, next_hc, residual, branch, gate)
            if prepared is not None:
                ctx.qwen4_mixed_hc_transition = (next_hc, *prepared)
                return prepared[0]
        return write_residual(residual, branch, gate)


def install_qwen4_mixed_hc(body: Qwen4ExpModel, *, mtp: bool) -> None:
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
    if (
        body.layers
        and type(body.layers[-1]) is _MixedHCDecoderLayer
        and envs.VLLM_METAL_QWEN4_HC_FINAL
        and not mtp
        and "block_inject_weight" not in body.hyper_connection_mixer
    ):
        object.__setattr__(
            body.layers[-1], "_next_mixed_hc", body.hyper_connection_mixer
        )
    if envs.VLLM_METAL_QWEN4_STAGED_SUBMIT:
        count = len(body.layers)
        for index, layer in enumerate(body.layers):
            if type(layer) is _MixedHCDecoderLayer and _submits_after(index, count):
                object.__setattr__(layer, "_submit_after", True)
