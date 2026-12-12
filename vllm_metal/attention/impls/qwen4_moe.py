# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE weight layouts and segmented affine4 prefill."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_EXPERTS = 256
_TOP_K = 8
_HIDDEN = 2048
_WIDTH = 512
_ready: bool | None = None


def has_affine_weights(
    projection, shape: tuple[int, ...], *, bits: int, group_size: int
) -> bool:
    """Check the packed rows and BF16 quantization parameters before raw access."""
    *rows, inputs = shape
    return (
        projection.mode == "affine"
        and projection.bits == bits
        and projection.group_size == group_size
        and "bias" not in projection
        and "global_scale" not in projection
        and projection.weight.dtype == mx.uint32
        and projection.weight.shape == (*rows, inputs * bits // 32)
        and projection.scales.shape == (*rows, inputs // group_size)
        and projection.scales.dtype == mx.bfloat16
        and projection.get("biases") is not None
        and projection.biases.shape == projection.scales.shape
        and projection.biases.dtype == mx.bfloat16
    )


def has_affine4_experts(experts: SwitchGLU) -> bool:
    if (
        type(experts) is not SwitchGLU
        or experts.training
        or experts.num_experts != _EXPERTS
        or type(experts.activation) is not SwiGLU
    ):
        return False
    return all(
        type(bank) is QuantizedSwitchLinear
        and has_affine_weights(bank, (_EXPERTS, n, k), bits=4, group_size=64)
        for bank, n, k in (
            (experts.gate_proj, _WIDTH, _HIDDEN),
            (experts.up_proj, _WIDTH, _HIDDEN),
            (experts.down_proj, _HIDDEN, _WIDTH),
        )
    )


def can_fuse_experts(
    experts: SwitchGLU, x: mx.array, ctx: PagedAttentionContext
) -> bool:
    if (
        _ready is False
        or ctx.num_decode_requests >= len(ctx.offsets)
        or not envs.VLLM_METAL_QWEN4_MOE_PREFILL
        or envs.VLLM_METAL_DISABLE_NAX
        or not ctx.cu_seqlens
        or ctx.num_decode_tokens != ctx.num_decode_requests
        or ctx.verify_window_q != 1
        or ctx.segment_positions is not None
        or ctx.all_rows_consumed
        or x.shape != (1, ctx.cu_seqlens[-1], _HIDDEN)
        or not 2048 <= x.shape[1] - ctx.num_decode_tokens <= 8192
        or x.dtype != mx.bfloat16
        or mx.default_device() != mx.gpu
        or not has_affine4_experts(experts)
    ):
        return False
    return _ready is True or get_ops().nax_supported()


@cache
def _route_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_route_map",
        input_names=["flat", "order"],
        output_names=["experts", "rows", "inverse"],
        source=_read_v2_metal_source("qwen4_moe_route_map.metal"),
    )


@cache
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_tile_scan",
        input_names=["expert_ids", "params"],
        output_names=["tiles", "tile_count"],
        source=_read_v2_metal_source("qwen4_moe_tile_scan.metal"),
    )


@cache
def _projection_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_segmented",
        input_names=[
            "x",
            "w",
            "scales",
            "biases",
            "up_w",
            "up_s",
            "up_b",
            "row_map",
            "tiles",
            "tile_count",
        ],
        output_names=["out"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source=_read_v2_metal_source("qwen4_moe_segmented.metal"),
    )


@cache
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_sorted_weighted_sum",
        input_names=["sorted", "scores", "inverse"],
        output_names=["combined"],
        source=_read_v2_metal_source("qwen4_moe_combine.metal"),
    )


def _project(
    x: mx.array,
    bank: QuantizedSwitchLinear,
    ids: mx.array,
    rows: mx.array,
    *,
    up: QuantizedSwitchLinear | None = None,
) -> mx.array:
    gate_up = up is not None
    # Two column SIMD groups for every 32 rows. Gate/up pairs two 16-column
    # fragments, while down writes 64 columns from each threadgroup.
    tile_rows, tile_cols = (128, 32) if gate_up else (96, 64)
    experts, columns, _ = bank.weight.shape
    threads = (tile_rows // 32) * 64
    # At most one partial tile per expert. Keep the live count on the GPU.
    capacity = (ids.size + tile_rows - 1) // tile_rows + experts
    tiles, count = _scan_kernel()(
        inputs=[ids, mx.array([ids.size, experts, capacity], mx.int32)],
        template=[("MAX_EXPERTS", _EXPERTS), ("BM", tile_rows)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(capacity * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    # The down specialization compiles out all accesses to the second bank.
    other = up if up is not None else bank
    return _projection_kernel()(
        inputs=[
            x,
            bank.weight,
            bank.scales,
            bank.biases,
            other.weight,
            other.scales,
            other.biases,
            rows,
            tiles,
            count,
        ],
        template=[("T", x.dtype), ("GATE_UP", gate_up)],
        grid=(threads * 32, ((capacity + 31) // 32) * (columns // tile_cols), 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(ids.size, 1, columns)],
        output_dtypes=[x.dtype],
    )[0]


def _combine(sorted_output: mx.array, scores: mx.array, inverse: mx.array) -> mx.array:
    return _combine_kernel()(
        inputs=[sorted_output, scores, inverse],
        template=[("T", scores.dtype), ("K", _TOP_K), ("H", _HIDDEN)],
        grid=(_HIDDEN, scores.shape[1], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, scores.shape[1], _HIDDEN)],
        output_dtypes=[scores.dtype],
    )[0]


def try_fused_experts(
    experts: SwitchGLU, x: mx.array, indices: mx.array, scores: mx.array
) -> mx.array | None:
    """Reduce prevalidated expert banks using the router's own top-k indices."""
    global _ready  # noqa: PLW0603
    if (
        _ready is False
        or x.ndim != 3
        or x.shape != (1, x.shape[1], _HIDDEN)
        or x.dtype != mx.bfloat16
        or indices.shape != (*x.shape[:2], _TOP_K)
        or scores.shape != indices.shape
        or scores.dtype != mx.bfloat16
    ):
        return None
    flat = indices.reshape(-1).astype(mx.uint32)
    try:
        ids, rows, inverse = _route_kernel()(
            inputs=[flat, mx.argsort(flat)],
            grid=(flat.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(flat.size,)] * 3,
            output_dtypes=[mx.uint32] * 3,
        )
        activated = _project(x, experts.gate_proj, ids, rows, up=experts.up_proj)
        routed = _project(activated, experts.down_proj, ids, rows)
        combined = _combine(routed, scores, inverse)
        if _ready is None:
            mx.eval(combined)
            logger.info("Qwen4 segmented affine4 MoE prefill and reduction active")
    except RuntimeError as exc:
        if _ready:
            raise
        _ready = False
        logger.warning("Qwen4 MoE prefill uses the stock path: %s", exc)
        return None
    _ready = True
    return combined
