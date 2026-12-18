# SPDX-License-Identifier: Apache-2.0
"""BF16 decode and MTP verification for the Qwen4-35B oQ4e MoE block.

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
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion, is_verify_window
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_ready: bool | None = None
_verify = VerifyFusion("MoE")


_batch = VerifyFusion("routed MoE")
_Unwrap = Callable[[nn.Module], nn.Module]
_GROUPS = 2
_SLOTS = _TOP_K + 1  # The last slot is the shared expert.
# The batched route computes the shared expert separately. Its routed
# projection reuses a loaded input across four channels per SIMD group.
# The combined kernel keeps two channels to expose more threadgroups.
_ROWS_PER_SIMD = {_TOP_K: 4, _SLOTS: 2}


@cache
def _template(slots: int, rows: int):
    return [
        ("H", _HIDDEN),
        ("I", _WIDTH),
        ("TOPK", _TOP_K),
        ("ROWS", rows),
        ("SLOTS", slots),
    ]


@cache
def _batch_verify(width: int) -> VerifyFusion:
    return VerifyFusion(f"MoE (window={width})")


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


def _plan_for(
    block: Qwen4ExpSparseMoeBlock, unwrap: _Unwrap, *, fast_host: bool = False
) -> _Plan | None:
    if fast_host:
        cached = block.__dict__.get("_moe_host_plan")
        if cached is not None and cached[0].matches(block):
            return cached[1]
        plan = _build_plan(block, unwrap)
        bindings = get_ops().ModuleBindings(block, block.modules()[1:])
        object.__setattr__(block, "_moe_host_plan", (bindings, plan))
        return plan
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
def _select_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_select",
        input_names=["logits"],
        output_names=["indices", "scores"],
        header=_read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + _read_v2_metal_source("qwen4_moe_decode_topk.metal"),
        source="""
            const uint token = threadgroup_position_in_grid.x;
            moe_select<true>(logits + token * EXPERTS, thread_index_in_simdgroup, 0,
                             indices + token * TOPK, scores + token * TOPK);
        """,
    )


@cache
def _shared_route_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_shared_route",
        input_names=["x", "logits", *_bank_names("gate", "up", "scale")],
        output_names=["indices", "scores", "alpha", "shared_in"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal")
        + _read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + _read_v2_metal_source("qwen4_moe_decode_topk.metal")
        + _read_v2_metal_source("qwen4_moe_decode_swiglu.metal")
        + _read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_moe_shared_route.metal"),
    )


@cache
def _concurrent_gate_down_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_concurrent_gate_down",
        input_names=[
            "x",
            "indices",
            *_bank_names("gate", "up"),
            "shared_in",
            *_bank_names("shared"),
        ],
        output_names=["activated", "shared_out"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal")
        + _read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + _read_v2_metal_source("qwen4_moe_decode_swiglu.metal"),
        source=_read_v2_metal_source("qwen4_moe_joint_down.metal")
        + _read_v2_metal_source("qwen4_moe_selected_gate_up.metal"),
    )


@cache
def _selected_gate_up_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_selected_gate_up",
        input_names=["x", "indices", *_bank_names("gate", "up")],
        output_names=["activated"],
        header=_read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + _read_v2_metal_source("qwen4_moe_decode_swiglu.metal"),
        source=_read_v2_metal_source("qwen4_moe_selected_gate_up.metal"),
    )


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
        + _read_v2_metal_source("qwen4_moe_decode_topk.metal")
        + _read_v2_metal_source("qwen4_moe_decode_swiglu.metal"),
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
        grid=(32, _EXPERTS, x.shape[1]),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, x.shape[1], _EXPERTS)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _wide_route(tokens: int, slots: int) -> bool:
    # Larger routed batches can amortize a separate top-k dispatch and
    # still expose enough down-projection groups at eight channels each.
    return slots == _TOP_K and tokens >= 8


def _gate_up(plan: _Plan, x: mx.array, logits: mx.array, slots: int = _SLOTS):
    # Only the full decode kernel needs a slot and scalar for the shared expert.
    tokens = x.shape[1]
    routes = (1, tokens, _TOP_K)
    if _wide_route(tokens, slots):
        # One SIMD group selects all experts for a token. A separate dispatch
        # makes those indices visible to every channel tile without atomics.
        indices, scores = _select_kernel()(
            inputs=[logits],
            template=[("EXPERTS", _EXPERTS), ("TOPK", _TOP_K)],
            grid=(32 * tokens, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[routes, routes],
            output_dtypes=[mx.uint32, mx.bfloat16],
        )
        activated = _selected_activation(plan, x, indices, slots)
        return activated, indices, scores
    blocks = 1 + slots * _WIDTH // (_GROUPS * _ROWS_PER_SIMD[slots])
    stride = slots * _WIDTH + int(slots > _TOP_K)
    return _gate_up_kernel()(
        inputs=[x, logits, *plan.gate_up],
        template=_template(slots, _ROWS_PER_SIMD[slots]),
        grid=(32, tokens * _GROUPS, blocks),
        threadgroup=(32, _GROUPS, 1),
        output_shapes=[(tokens * stride,), routes, routes],
        output_dtypes=[mx.bfloat16, mx.uint32, mx.bfloat16],
    )


def _experts(plan: _Plan, x: mx.array, logits: mx.array, slots: int) -> mx.array:
    activated, indices, scores = _gate_up(plan, x, logits, slots)
    rows = 8 if _wide_route(x.shape[1], slots) else _ROWS_PER_SIMD[slots]
    return _project_down(plan, x, activated, indices, scores, slots, rows)


def _selected_activation(
    plan: _Plan, x: mx.array, indices: mx.array, slots: int
) -> mx.array:
    tokens = x.shape[1]
    threads = 32 * _GROUPS
    return _selected_gate_up_kernel()(
        inputs=[x, indices, *plan.gate_up[:6]],
        template=[*_template(slots, _ROWS_PER_SIMD[slots]), ("GROUPS", _GROUPS)],
        grid=(threads, tokens * slots, _WIDTH // (_GROUPS * _ROWS_PER_SIMD[slots])),
        threadgroup=(threads, 1, 1),
        output_shapes=[(tokens * slots * _WIDTH,)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _project_down(
    plan: _Plan,
    x: mx.array,
    activated: mx.array,
    indices: mx.array,
    scores: mx.array,
    slots: int,
    rows: int,
) -> mx.array:
    return _down_kernel()(
        inputs=[activated, indices, scores, *plan.down],
        template=_template(slots, rows),
        # Keep the same output channels adjacent across tokens so repeated
        # experts can reuse weight lines. Each group still owns all slots.
        grid=(32, slots * x.shape[1], _HIDDEN // rows),
        threadgroup=(32, slots, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def _decode(plan: _Plan, x: mx.array) -> mx.array:
    return _experts(plan, x, _router(x, plan.router), _SLOTS)


def _batch_decode(
    block: Qwen4ExpSparseMoeBlock,
    plan: _Plan,
    x: mx.array,
    ctx: PagedAttentionContext | None = None,
) -> mx.array:
    # One NAX tile covers up to two groups of eight input rows.
    # The router keeps its original shape and top-k tie ordering.
    tokens = x.shape[1]
    if (
        ctx is not None
        and tokens in (8, 16)
        and not envs.VLLM_METAL_DISABLE_NAX
        and mx.config.get("MLX_ENABLE_TF32", 1)
        and get_ops().nax_supported()
    ):
        routes = (1, tokens, _TOP_K)
        indices, scores, scale, shared_in = _shared_route_kernel()(
            inputs=[x, block.gate(x), *plan.gate_up[6:]],
            template=[("EXPERTS", _EXPERTS), ("TOPK", _TOP_K), ("Tokens", tokens)],
            # One group per 16 gate/up channels plus one per four
            # independent router and scalar-gate pairs.
            grid=((_WIDTH // 16 + tokens // 4) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[routes, routes, (1, tokens, 1), (1, tokens, _WIDTH)],
            output_dtypes=[mx.uint32, x.dtype, x.dtype, x.dtype],
        )
        # Match MLX 0.32.5's two K partitions for 32 output tiles.
        # The shared down projection can now overlap routed gate/up work.
        if 2 * (_HIDDEN // 64) <= 6 * get_ops().detected_gpu_core_count():
            rows = _ROWS_PER_SIMD[_TOP_K]
            threads = 32 * _GROUPS
            tiles = _WIDTH // (_GROUPS * rows)
            activated, shared = _concurrent_gate_down_kernel()(
                inputs=[x, indices, *plan.gate_up[:6], shared_in, *plan.down[3:]],
                template=[
                    *_template(_TOP_K, rows),
                    ("GROUPS", _GROUPS),
                    ("Tokens", tokens),
                ],
                grid=(threads, tokens * _TOP_K, tiles + 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(tokens * _TOP_K * _WIDTH,), x.shape],
                output_dtypes=[x.dtype, x.dtype],
            )
        else:
            activated = _selected_activation(plan, x, indices, _TOP_K)
            shared = mx.quantized_matmul(
                shared_in, *plan.down[3:], group_size=128, bits=8
            )
        routed = _project_down(plan, x, activated, indices, scores, _TOP_K, 8)
    else:
        routed = _experts(plan, x, block.gate(x), _TOP_K)
        scale = block._shared_expert_scale(x)
        shared = block.shared_expert(x)
    combined = routed + scale * shared
    if ctx is not None and ctx.is_qwen4_verify_batch:
        # Keep the lazy sum as fallback for a boundary or unpaired layer.
        ctx.qwen4_expert_transition = (combined, routed, scale, shared)
    return combined


def _verify_by_depth(
    block: Qwen4ExpSparseMoeBlock, plan: _Plan, x: mx.array, width: int
) -> mx.array:
    # Preserve the original batch reductions at each depth. Only routed
    # experts are row independent. Restore request order before combining.
    depths = [mx.contiguous(x[:, d::width]) for d in range(width)]
    logits = mx.stack([block.gate(rows) for rows in depths], axis=2)
    routed = _experts(plan, x, logits.reshape(1, x.shape[1], _EXPERTS), _TOP_K)
    shared = mx.stack(
        [
            block._shared_expert_scale(rows) * block.shared_expert(rows)
            for rows in depths
        ],
        axis=2,
    )
    return routed + shared.reshape(x.shape)


def try_fused_moe_decode(
    block: Qwen4ExpSparseMoeBlock,
    x: mx.array,
    ctx: PagedAttentionContext,
    unwrap: _Unwrap,
    *,
    verify_reference: Callable[[], mx.array] | None = None,
) -> mx.array | None:
    """Select a checked kernel for singleton, packed decode or MTP verification."""
    global _ready  # noqa: PLW0603
    step = ctx.qwen4_decode
    if verify_reference is not None:
        policy = ctx.qwen4_verify_policy
        check = _verify
        if ctx.num_decode_requests > 1:
            check = _batch_verify(ctx.verify_window_q)
            enabled = (
                (ctx.is_qwen4_verify_batch or ctx.qwen4_matrix_rows == x.shape[1] > 0)
                and envs.VLLM_METAL_QWEN4_VERIFY_MOE_FUSED
                and mx.default_device() == mx.gpu
            )
        else:
            enabled = (
                policy.fuse_moe
                if policy is not None
                else is_verify_window(ctx, x) and envs.VLLM_METAL_QWEN4_VERIFY_MOE_FUSED
            )
        if not enabled or check.ready.get(ctx.num_decode_tokens) is False:
            return None
    elif ctx.num_decode_tokens > 1:
        if (
            not envs.VLLM_METAL_QWEN4_MOE_DECODE_FUSED
            or not ctx.is_text_decode_batch(ctx.num_decode_tokens)
            or _batch.ready.get(ctx.num_decode_tokens) is False
        ):
            return None
    elif (
        _ready is False
        or not ctx.is_single_text_decode
        or not (step.moe if step else envs.VLLM_METAL_QWEN4_MOE_DECODE_FUSED)
    ):
        return None
    if (
        x.shape != (1, ctx.num_decode_tokens, _HIDDEN)
        or x.dtype != mx.bfloat16
        or ctx.qwen4_final_tail_rows
        or block.training
        or block.num_experts != _EXPERTS
        or block.top_k != _TOP_K
        or not block.norm_topk_prob
        or (verify_reference is None and step is None and mx.default_device() != mx.gpu)
    ):
        return None
    packed = (
        verify_reference is not None
        and ctx.num_decode_requests > 1
        and x.shape[1] == ctx.qwen4_matrix_rows
    )
    plan = _plan_for(block, unwrap, fast_host=step is not None or packed)
    if plan is None:
        return None
    if packed:
        return check.run(
            ctx.num_decode_tokens,
            lambda: _batch_decode(block, plan, x, ctx),
            lambda: Qwen4ExpSparseMoeBlock.__call__(block, x),
            phase="packed verify",
        )
    if verify_reference is not None:
        if ctx.num_decode_requests > 1:
            return check.run(
                ctx.num_decode_tokens,
                lambda: _verify_by_depth(block, plan, x, ctx.verify_window_q),
                verify_reference,
                phase="verify",
            )
        return _verify.run(x.shape[1], lambda: _decode(plan, x), verify_reference)
    if ctx.num_decode_tokens > 1:
        return _batch.run(
            ctx.num_decode_tokens,
            lambda: _batch_decode(block, plan, x),
            lambda: Qwen4ExpSparseMoeBlock.__call__(block, x),
            phase="decode",
        )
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
