# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE weight layouts and segmented affine4 prefill."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_int8 import encoded_input, project_experts
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_EXPERTS = 256
_TOP_K = 8
_HIDDEN = 2048
_WIDTH = 512
_ready: bool | None = None


def sorted_route_threshold(num_experts: int) -> int:
    # MLX switches to sorted gather-QMM at four routes per expert.
    return 4 * num_experts


# Two 16-row register tiles fit the row extent of a segmented SIMD
# group. At higher mean density, amortize the shared weight staging.
_REGISTER_ROWS = 16
REGISTER_TOKEN_LIMIT = 2 * _REGISTER_ROWS * _EXPERTS // _TOP_K


def sparse_route_batch(rows: int) -> bool:
    return rows * _TOP_K <= sorted_route_threshold(_EXPERTS)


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


class _LaneProjection(nn.Module):
    """A packed bank must never reach MLX gather_qmm in checkpoint order."""

    bits = 4
    group_size = 64
    mode = "affine"

    def __init__(self, source):
        super().__init__()
        from .qwen4_moe_layout import Bank, Layout, reorder

        packed = reorder(Bank(source.weight, source.scales, source.biases), Layout.LANE)
        self.weight, self.scales, self.biases = packed.tensors()
        mx.eval(*packed.tensors())
        self.freeze()
        self.eval()

    @property
    def input_dims(self):
        return self.weight.shape[-1] * 8

    @property
    def output_dims(self):
        return self.weight.shape[-2]


class LaneExperts(nn.Module):
    """Serve the unfused SwitchGLU call without reconstructing the checkpoint."""

    def __call__(self, x, indices):
        if (
            x.ndim != 3
            or x.shape[-1] != _HIDDEN
            or x.dtype != mx.bfloat16
            or indices.shape != (*x.shape[:2], _TOP_K)
            or not x.size
            or not mx.issubdtype(indices.dtype, mx.integer)
        ):
            raise ValueError("Invalid Lane expert inputs")
        if indices.size < sorted_route_threshold(self.num_experts):
            from .affine_q4_moe import project_affine_q4

            return project_affine_q4(self, x, indices, lane=True)
        out, inverse = _sorted_outputs(self, x.reshape(1, -1, _HIDDEN), indices)
        return out[inverse].reshape(*indices.shape, _HIDDEN)


def install_lane_experts(experts):
    """Transfer one bank at a time, before building any plans or bindings."""
    if type(experts) is not SwitchGLU or not has_affine4_experts(experts):
        return False
    for name in ("gate_proj", "up_proj", "down_proj"):
        experts[name] = _LaneProjection(experts[name])
    experts.__class__ = LaneExperts
    return True


def has_affine4_experts(experts: SwitchGLU) -> bool:
    return _supported_experts(experts, int8=False)


def _supported_experts(experts: SwitchGLU, *, int8: bool) -> bool:
    bank_type = (
        _LaneProjection if type(experts) is LaneExperts else QuantizedSwitchLinear
    )
    if (
        type(experts) not in (SwitchGLU, LaneExperts)
        or experts.training
        or experts.num_experts != _EXPERTS
        or type(experts.activation) is not SwiGLU
    ):
        return False
    if int8 and (
        type(experts.gate_proj) is not bank_type
        or type(experts.up_proj) is not bank_type
        or experts.gate_proj.bits != experts.up_proj.bits
        or experts.gate_proj.group_size != experts.up_proj.group_size
    ):
        return False
    return all(
        type(bank) is bank_type
        and bank.bits in ((4, 5, 8) if int8 else (4,))
        and bank.group_size in ((64, 128) if int8 else (64,))
        and has_affine_weights(
            bank, (_EXPERTS, n, k), bits=bank.bits, group_size=bank.group_size
        )
        for bank, n, k in (
            (experts.gate_proj, _WIDTH, _HIDDEN),
            (experts.up_proj, _WIDTH, _HIDDEN),
            (experts.down_proj, _HIDDEN, _WIDTH),
        )
    )


def can_fuse_experts(
    experts: SwitchGLU,
    x: mx.array,
    ctx: PagedAttentionContext,
    *,
    verify: bool = False,
    int8: bool = False,
) -> bool:
    if (
        (_ready is False and not int8)
        or not (verify or ctx.has_text_prefill_suffix)
        or not envs.VLLM_METAL_QWEN4_MOE_PREFILL
        or envs.VLLM_METAL_DISABLE_NAX
        or not ctx.cu_seqlens
        or x.shape != (1, ctx.cu_seqlens[-1], _HIDDEN)
        or x.dtype != mx.bfloat16
        or mx.default_device() != mx.gpu
        or not _supported_experts(experts, int8=int8)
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
def _projection_kernel(compact: bool, *, tiled: bool = False, lane: bool = False):
    name = "qwen4_moe_register_tile" if compact else "qwen4_moe_segmented"
    return mx.fast.metal_kernel(
        name=name + ("_lane" if lane else "_tiled" if tiled else ""),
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
        header=_read_v2_metal_source("qwen4_nax_gemm.metal")
        + (_read_v2_metal_source("qwen4_moe_lane.metal") if lane else ""),
        source=(
            "#define LANE_Q4 1\n" if lane else "#define TILED_Q4 1\n" if tiled else ""
        )
        + _read_v2_metal_source(f"{name}.metal"),
    )


@cache
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_sorted_weighted_sum",
        input_names=["sorted", "scores", "inverse"],
        output_names=["combined"],
        source=_read_v2_metal_source("qwen4_moe_combine.metal"),
    )


def _tiles(ids: mx.array, tile_rows: int) -> tuple[mx.array, mx.array]:
    # At most one partial tile per expert. Keep the live count on the GPU.
    capacity = (ids.size + tile_rows - 1) // tile_rows + _EXPERTS
    tiles, count = _scan_kernel()(
        inputs=[ids, mx.array([ids.size, _EXPERTS, capacity], mx.int32)],
        template=[("MAX_EXPERTS", _EXPERTS), ("BM", tile_rows)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(capacity * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return tiles, count


_SEGMENT_ROWS = 96


@cache
def _group_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_group",
        input_names=["indices", "params"],
        output_names=["rows", "inverse", "tiles", "count_out"],
        source=_read_v2_metal_source("qwen4_moe_group.metal"),
    )


def _group_routes(flat: mx.array, compact: bool, *, segment_rows: int = _SEGMENT_ROWS):
    """Group the routes and build one shared grid plus the inverse permutation."""
    if compact:
        ids, rows, inverse = _route_kernel()(
            inputs=[flat, mx.argsort(flat)],
            grid=(flat.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(flat.size,)] * 3,
            output_dtypes=[mx.uint32] * 3,
        )
        tiles = _tiles(ids, _REGISTER_ROWS)
        return rows, inverse, tiles, tiles

    # Both projections now consume the same sorted activation segments.
    capacity = (flat.size + segment_rows - 1) // segment_rows + _EXPERTS
    rows, inverse, descriptors, count = _group_kernel()(
        inputs=[flat, mx.array([flat.size], mx.uint32)],
        template=[
            ("EXPERTS", _EXPERTS),
            ("TOP_K", _TOP_K),
            ("SEGMENT_ROWS", segment_rows),
        ],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(flat.size,), (flat.size,), (4 * capacity,), (1,)],
        output_dtypes=[mx.uint32] * 4,
    )
    tiles = descriptors, count
    return rows, inverse, tiles, tiles


def _project(
    x: mx.array,
    bank: QuantizedSwitchLinear,
    rows: mx.array,
    grid: tuple[mx.array, mx.array],
    *,
    compact: bool,
    up: QuantizedSwitchLinear | None = None,
    tiled: bool = False,
    lane: bool = False,
) -> mx.array:
    gate_up = up is not None
    columns = bank.weight.shape[1]
    tiles, count = grid
    if compact:
        threads = 32
        tile_cols = 16 if gate_up else 32
    else:
        tile_rows, tile_cols = _SEGMENT_ROWS, 32 if gate_up else 64
        threads = (tile_rows // 32) * 64
    capacity = tiles.size // 4
    # The down specialization compiles out all accesses to the second bank.
    other = up if up is not None else bank
    if tiled and compact:
        raise ValueError("Segmented storage requires the segmented projection")
    return _projection_kernel(compact, tiled=tiled, lane=lane)(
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
        grid=(threads * 32, ((capacity + 31) // 32) * (columns // tile_cols), 1)
        if compact
        else (threads, capacity * (columns // tile_cols), 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows.size, 1, columns)],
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


def int8_experts(ctx, experts, x, indices, scores, parts):
    """Quantize once per token and once per routed SwiGLU output."""
    rows, inverse, tiles, _ = _group_routes(
        indices.reshape(-1).astype(mx.uint32), False, segment_rows=_REGISTER_ROWS
    )
    lane = type(experts) is LaneExperts
    intermediate = project_experts(
        encoded_input(ctx, x),
        experts.gate_proj,
        rows,
        tiles,
        up=experts.up_proj,
        tiled=lane,
    )
    (routed,) = project_experts(
        intermediate, experts.down_proj, rows, tiles, tiled=lane
    )
    parts.extend((routed, scores, inverse))
    return _combine(routed, scores, inverse)


def _sorted_outputs(experts, x, indices):
    flat = indices.reshape(-1).astype(mx.uint32)
    compact = x.shape[1] <= REGISTER_TOKEN_LIMIT
    lane = type(experts) is LaneExperts
    rows, inverse, gate, down = _group_routes(flat, compact)
    activated = _project(
        x, experts.gate_proj, rows, gate, up=experts.up_proj, compact=compact, lane=lane
    )
    return _project(
        activated, experts.down_proj, rows, down, compact=compact, lane=lane
    ), inverse


def try_fused_experts(
    experts: SwitchGLU,
    x: mx.array,
    indices: mx.array,
    scores: mx.array,
    *,
    parts: list[mx.array] | None = None,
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
    try:
        routed, inverse = _sorted_outputs(experts, x, indices)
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
    if parts is not None:
        parts.extend((routed, scores, inverse))
    return combined
