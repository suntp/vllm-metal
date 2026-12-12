# SPDX-License-Identifier: Apache-2.0
"""Three-launch BF16 decode for the Qwen4-35B oQ4e MoE block.

Adapted from oMLX 5872dbca, qwen35_moe_routed_decode.py and
qwen35_moe_router.py (Apache-2.0). mlx-vlm 0.8.3 has separate gate/up
banks and reduces the selected scores in ascending order in BF16.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import cache
from itertools import chain
from operator import is_
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_moe import (
    _EXPERTS,
    _HIDDEN,
    _TOP_K,
    _WIDTH,
    has_affine4_experts,
    has_affine_weights,
)
from vllm_metal.metal import _read_v2_metal_source

logger = logging.getLogger(__name__)
_ready: bool | None = None
_Unwrap = Callable[[nn.Module], nn.Module]
# Two output rows per SIMD group, two groups per gate/up threadgroup.
_ROWS = 2
_GROUPS = 2
_SLOTS = _TOP_K + 1  # The last slot is the shared expert.
_TEMPLATE = [("H", _HIDDEN), ("I", _WIDTH), ("TOPK", _TOP_K), ("ROWS", _ROWS)]


class _Plan(NamedTuple):
    router: mx.array
    gate_up: tuple[mx.array, ...]
    down: tuple[mx.array, ...]


def _operands(*layers: nn.Module) -> tuple[mx.array, ...]:
    return tuple(
        layer[key] for layer in layers for key in ("weight", "scales", "biases")
    )


def _build_plan(block: Qwen4ExpSparseMoeBlock, unwrap: _Unwrap) -> _Plan | None:
    router = unwrap(block["gate"])
    routed = unwrap(block["switch_mlp"])
    shared = block["shared_expert"]
    if (
        type(router) is not nn.Linear
        or "bias" in router
        or router.weight.shape != (_EXPERTS, _HIDDEN)
        or router.weight.dtype != mx.bfloat16
        or type(shared) is not Qwen3_5MLP
        or not has_affine4_experts(routed)
    ):
        return None
    gate = unwrap(shared["gate_proj"])
    up = unwrap(shared["up_proj"])
    down = unwrap(shared["down_proj"])
    scale = block["shared_expert_gate"]
    for layer, n, k, group_size in (
        (gate, _WIDTH, _HIDDEN, 128),
        (up, _WIDTH, _HIDDEN, 128),
        (down, _HIDDEN, _WIDTH, 128),
        (scale, 1, _HIDDEN, 64),
    ):
        if type(layer) is not nn.QuantizedLinear or not has_affine_weights(
            layer, (n, k), bits=8, group_size=group_size
        ):
            return None
    return _Plan(
        router.weight,
        _operands(routed.gate_proj, routed.up_proj, gate, up, scale),
        _operands(routed.down_proj, down),
    )


def _bindings(block: nn.Module, sources: list[dict]) -> tuple:
    return tuple(chain(block.values(), *map(dict.values, sources)))


def _plan_for(block: Qwen4ExpSparseMoeBlock, unwrap: _Unwrap) -> _Plan | None:
    # Adapted from oMLX's module_cache. MLX stores arrays and child modules
    # in the module dict, but format attributes (bits, group_size) in vars().
    entry = block.__dict__.get("_moe_decode_plan")
    if entry is not None:
        sources, previous, plan = entry
        current = _bindings(block, sources)
        if len(current) == len(previous) and all(map(is_, current, previous)):
            return plan
    plan = _build_plan(block, unwrap)
    sources = [d for child in block.modules()[1:] for d in (child, vars(child))]
    object.__setattr__(
        block, "_moe_decode_plan", (sources, _bindings(block, sources), plan)
    )
    return plan


@cache
def _router_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_decode_router",
        input_names=["x", "weight"],
        output_names=["logits"],
        source=_read_v2_metal_source("qwen4_moe_decode_router.metal"),
    )


def _bank_names(*prefixes: str) -> list[str]:
    return [f"{p}_{suffix}" for p in prefixes for suffix in ("w", "s", "b")]


@cache
def _gate_up_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_decode_gate_up",
        input_names=[
            "x",
            "logits",
            *_bank_names("gate", "up", "shared_gate", "shared_up", "scale"),
        ],
        output_names=["activated", "indices", "scores"],
        header=_read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + _read_v2_metal_source("qwen4_moe_decode_topk.metal"),
        source=_read_v2_metal_source("qwen4_moe_decode_gate_up.metal"),
    )


@cache
def _down_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_decode_down",
        input_names=["activated", "indices", "scores", *_bank_names("down", "shared")],
        output_names=["out"],
        header=_read_v2_metal_source("qwen4_moe_decode_qmv.metal"),
        source=_read_v2_metal_source("qwen4_moe_decode_down.metal"),
    )


def _router(x: mx.array, weight: mx.array) -> mx.array:
    return _router_kernel()(
        inputs=[x, weight],
        template=[("H", _HIDDEN)],
        grid=(32, _EXPERTS, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, _EXPERTS)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _gate_up(plan: _Plan, x: mx.array, logits: mx.array):
    # Block zero computes the shared gate and writes routing for the down pass.
    blocks = 1 + _SLOTS * _WIDTH // (_GROUPS * _ROWS)
    return _gate_up_kernel()(
        inputs=[x, logits, *plan.gate_up],
        template=_TEMPLATE,
        grid=(32, blocks * _GROUPS, 1),
        threadgroup=(32, _GROUPS, 1),
        output_shapes=[(_SLOTS * _WIDTH + 1,), (1, 1, _TOP_K), (1, 1, _TOP_K)],
        output_dtypes=[mx.bfloat16, mx.uint32, mx.bfloat16],
    )


def _decode(plan: _Plan, x: mx.array) -> mx.array:
    activated, indices, scores = _gate_up(plan, x, _router(x, plan.router))
    return _down_kernel()(
        inputs=[activated, indices, scores, *plan.down],
        template=_TEMPLATE,
        grid=(32, _SLOTS * _HIDDEN // _ROWS, 1),
        threadgroup=(32, _SLOTS, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def try_fused_moe_decode(
    block: Qwen4ExpSparseMoeBlock,
    x: mx.array,
    ctx: PagedAttentionContext,
    unwrap: _Unwrap,
) -> mx.array | None:
    """Return None to keep the original block outside pure one-token decode."""
    global _ready  # noqa: PLW0603
    if (
        _ready is False
        or x.shape != (1, 1, _HIDDEN)
        or x.dtype != mx.bfloat16
        or ctx.num_decode_requests != 1
        or ctx.num_decode_tokens != 1
        or len(ctx.offsets) != 1
        or ctx.cu_seqlens != [0, 1]
        or ctx.verify_window_q != 1
        or ctx.qwen4_final_tail_rows
        or ctx.segment_positions is not None
        or ctx.all_rows_consumed
        or block.training
        or block.num_experts != _EXPERTS
        or block.top_k != _TOP_K
        or not block.norm_topk_prob
        or not envs.VLLM_METAL_QWEN4_MOE_DECODE_FUSED
        or mx.default_device() != mx.gpu
    ):
        return None
    plan = _plan_for(block, unwrap)
    if plan is None:
        return None
    try:
        y = _decode(plan, x)
        if _ready is None:
            mx.eval(y)
    except RuntimeError as exc:
        if _ready is not None:
            raise
        _ready = False
        logger.warning("Qwen4 MoE decode uses the stock path: %s", exc)
        return None
    if _ready is None:
        reference = Qwen4ExpSparseMoeBlock.__call__(block, x)
        if not mx.array_equal(y.view(mx.uint16), reference.view(mx.uint16)).item():
            _ready = False
            logger.warning("Qwen4 MoE decode disabled after a bitwise mismatch")
            return reference
        _ready = True
        logger.info("Qwen4 fused one-token MoE decode active")
    return y
