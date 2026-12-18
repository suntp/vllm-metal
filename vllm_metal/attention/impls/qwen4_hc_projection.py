# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B HC input projections, adapted from oMLX 5872dbca hc_projection.py."""

from __future__ import annotations

import logging
from functools import cache
from typing import NamedTuple, TypeGuard

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    _qwen4_hyper_pointwise,
    _row_invariant_quantized_projection,
)

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_moe import has_affine_weights
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_HIDDEN = 2048
_STREAMS = 4
_WIDTH = _STREAMS * _HIDDEN
_RANK = 256
_PARAMETERS = ("weight", "scales", "biases")
_ready: dict[tuple[int, bool], bool] = {}


class HCProjection(NamedTuple):
    """Bindings for the two independently quantized banks, outside the module tree."""

    wrapper: nn.Module
    down: nn.QuantizedLinear
    inject: nn.QuantizedLinear | None
    operands: tuple[mx.array, ...]

    def matches_injector(self, bank: nn.Module | None) -> bool:
        return (
            self.inject is not None
            and bank is self.inject
            and _unchanged(self.inject, self.operands, 3)
        )

    def matches(self, hc: Qwen4ExpGatedResidual, *, fast_host: bool = False) -> bool:
        if fast_host:
            cached = hc.__dict__.get("_decode_projection")
            if cached is not None and cached[0] is self and cached[1].matches(hc):
                return True
            hc.__dict__.pop("_decode_projection", None)
        valid = (
            hc.get("input_mix_weight_down") is self.wrapper
            and self.wrapper.get("inner") is self.down
            and self.wrapper._verify_by_depth
            and _unchanged(self.down, self.operands, 0)
            and (
                self.matches_injector(hc["block_inject_weight"])
                if "block_inject_weight" in hc
                else self.inject is None
            )
        )
        if valid and fast_host:
            banks = [self.wrapper, self.down]
            if self.inject is not None:
                banks.append(self.inject)
            bindings = get_ops().ModuleBindings(hc, banks)
            object.__setattr__(hc, "_decode_projection", (self, bindings))
        return valid


def has_hc_weights(
    bank: nn.Module | None, rows: int, width: int = _WIDTH
) -> TypeGuard[nn.QuantizedLinear]:
    return (
        bank is not None
        and type(bank) is nn.QuantizedLinear
        and all(isinstance(bank.get(k), mx.array) for k in _PARAMETERS)
        and has_affine_weights(bank, (rows, width), bits=8, group_size=64)
    )


def prepare_hc_projection(
    wrapper: nn.Module, inject: nn.Module | None
) -> HCProjection | None:
    down = wrapper.get("inner")
    if not has_hc_weights(down, _RANK):
        return None
    if inject is None:
        return HCProjection(wrapper, down, None, tuple(down[k] for k in _PARAMETERS))
    if not has_hc_weights(inject, _STREAMS):
        return None
    return HCProjection(
        wrapper,
        down,
        inject,
        tuple(bank[k] for bank in (down, inject) for k in _PARAMETERS),
    )


def _unchanged(
    bank: nn.QuantizedLinear, operands: tuple[mx.array, ...], i: int
) -> bool:
    # Replaced parameters, bias and format changes must not reuse raw bindings.
    return (
        type(bank) is nn.QuantizedLinear
        and not bank.training
        and bank.bits == 8
        and bank.group_size == 64
        and bank.mode == "affine"
        and "bias" not in bank
        and "global_scale" not in bank
        and bank.get("weight") is operands[i]
        and bank.get("scales") is operands[i + 1]
        and bank.get("biases") is operands[i + 2]
    )


def single_hc_step(ctx: PagedAttentionContext) -> bool:
    """One text decode request with no prefill suffix or expanded segments."""
    q = ctx.num_decode_tokens
    if q == 1:
        return ctx.is_single_text_decode
    return (
        q in (2, 3)
        and ctx.num_decode_requests == len(ctx.offsets) == 1
        and ctx.cu_seqlens == [0, q]
        and ctx.verify_window_q == q
        and ctx.segment_positions is None
        and not ctx.all_rows_consumed
    )


def can_project_hc(ctx: PagedAttentionContext, x: mx.array) -> bool:
    policy = ctx.qwen4_verify_policy
    if policy is not None:
        return policy.project_hc and policy.matches(x, _WIDTH)
    if (step := ctx.qwen4_decode) is not None:
        return step.project_hc and x.shape == (1, 1, _WIDTH) and x.dtype == mx.bfloat16
    return (
        single_hc_step(ctx)
        and not ctx.qwen4_final_tail_rows
        and x.shape == (1, ctx.num_decode_tokens, _WIDTH)
        and x.dtype == mx.bfloat16
        and envs.VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def same_bf16_bits(candidate: mx.array, reference: mx.array) -> bool:
    return (
        candidate.dtype == reference.dtype == mx.bfloat16
        and candidate.shape == reference.shape
        and bool(
            mx.array_equal(candidate.view(mx.uint16), reference.view(mx.uint16)).item()
        )
    )


def stock_injection_gate(hc: Qwen4ExpGatedResidual, normed: mx.array) -> mx.array:
    _, _, injection_gate = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
    injection = _row_invariant_quantized_projection(hc.block_inject_weight, normed)
    return injection_gate(injection)


@cache
def _kernel(gate_ready: bool, stream_gate: bool):
    names = ["x", "down_w", "down_s", "down_b"]
    outputs = ["low"]
    if not gate_ready:
        names.extend(["inject_w", "inject_s", "inject_b"])
        outputs.append("injection")
    name = "qwen4_hc_down_silu" if gate_ready else "qwen4_hc_hybrid_projection"
    defines = f"#define HC_GATE_READY {int(gate_ready)}\n"
    if stream_gate:
        name = "qwen4_hc_stream_gate"
        defines += "#define HC_STREAM_GATE\n"
    return mx.fast.metal_kernel(
        name=name,
        input_names=names,
        output_names=outputs,
        header=defines + _read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_hybrid_projection.metal"),
        compile_options={"math_mode": "safe"},
    )


def _project(
    plan: HCProjection, x: mx.array, gate_ready: bool, *, stream_gate: bool = False
) -> list[mx.array]:
    q = x.shape[1]
    shapes = [(1, q, _RANK)]
    if not gate_ready:
        shapes.append((1, q, _STREAMS))
    # Verification exposes more independent outputs per launch. Schedule
    # one down-projection channel per SIMD group and retain the original
    # four-channel fold for ordinary single-token decode.
    channels = 1 if q > 1 else 4
    # Single-window residuals defer their injection to this grid. Each
    # gate uses its own SIMD group, just like the original residual kernel.
    if stream_gate:
        assert not gate_ready and channels == 1
    extra = _STREAMS if stream_gate else 2 * int(not gate_ready)
    return _kernel(gate_ready, stream_gate)(
        inputs=[x, *(plan.operands[:3] if gate_ready else plan.operands)],
        template=[
            ("K", _WIDTH),
            ("RANK", _RANK),
            ("GATHER_INJECT", q > 1 and not gate_ready),
            ("CHANNELS", channels),
        ],
        grid=(32, _RANK // channels + extra, q),
        threadgroup=(32, 2, 1),
        output_shapes=shapes,
        output_dtypes=[x.dtype] * len(shapes),
    )


def _matches_reference(
    plan: HCProjection, x: mx.array, gate_ready: bool, result: list[mx.array]
) -> bool:
    down = plan.wrapper(x)
    if gate_ready:
        activate, _, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
        reference = [activate(down)]
    else:
        assert plan.inject is not None
        reference = [down, _row_invariant_quantized_projection(plan.inject, x)]
    return all(
        same_bf16_bits(got, want) for got, want in zip(result, reference, strict=True)
    )


def try_hc_projection(
    hc: Qwen4ExpGatedResidual,
    x: mx.array,
    ctx: PagedAttentionContext | None,
    gate: mx.array | None = None,
) -> tuple[mx.array, mx.array] | None:
    """Return the activated low rank and gate, reusing a fused residual gate."""
    if ctx is None or hc.training or not can_project_hc(ctx, x):
        return None
    if gate is not None and (
        gate.shape != (1, ctx.num_decode_tokens, _STREAMS) or gate.dtype != x.dtype
    ):
        return None
    plan = hc.__dict__.get("_hc_projection")
    if (
        plan is None
        or plan.inject is None
        or not plan.matches(hc, fast_host=ctx.qwen4_decode is not None)
    ):
        return None
    gate_ready = gate is not None
    key = (ctx.num_decode_tokens, gate_ready)
    ready = _ready.get(key)
    if ready is False:
        return None
    try:
        result = _project(plan, x, gate_ready)
        if ready is None:
            mx.eval(*result)
    except RuntimeError as exc:
        if ready:
            raise
        _ready[key] = False
        logger.warning(
            "Qwen4 HC projection disabled for rows=%d, gate_ready=%s: %s", *key, exc
        )
        return None

    if ready is None:
        if not _matches_reference(plan, x, gate_ready, result):
            _ready[key] = False
            logger.warning(
                "Qwen4 HC projection disabled after a bitwise mismatch "
                "for rows=%d, gate_ready=%s",
                *key,
            )
            return None
        _ready[key] = True
        logger.info("Qwen4 HC projection active, rows=%d, gate_ready=%s", *key)
    if gate is not None:
        return result[0], gate
    activate, _, injection_gate = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
    return activate(result[0]), injection_gate(result[1])
