# SPDX-License-Identifier: Apache-2.0
"""Single-query QSA over packed scheduler pages, in MLX SDPA reduction order."""

from __future__ import annotations

from functools import cache, lru_cache
from typing import TYPE_CHECKING, cast

import mlx.core as mx

if TYPE_CHECKING:
    from vllm_metal.attention.caches.qsa import QSAPageView


_SPLIT = r"""
    constexpr uint WIDTH = D / 32;
    using V = vec<T, 4>;
    const uint lane = thread_index_in_simdgroup;
    const uint head = thread_position_in_grid.y;
    const uint part = thread_position_in_grid.z;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint col = lane * WIDTH;
    const uint end = bounds[0];
    const uint count = bounds[1];
    const uint expanded = count - end % RATIO;

    float q[WIDTH];
    float4 acc[WIDTH / 4] = {};
    for (uint j = 0; j < WIDTH; ++j) {
        const long at = head * query_strides[1] + (col + j) * query_strides[3];
        q[j] = scale[0] * float(query[at]);
    }
    float peak = -3.402823466e38f;
    float total = 0.0f;
    // Partition the logical gather order, including the unfinished last group.
    for (uint i = part; i < count; i += PARTS) {
        uint token = i;
        if (SPARSE) {
            if (i < expanded) {
                const uint block = blocks[i / RATIO];
                if (block >= end / RATIO) continue;
                token = block * RATIO + i % RATIO;
            } else {
                token = end - (count - i);
            }
        }
        const uint page = pages[token / PAGE_ROWS];
        const ulong base = ulong(page) * bank_strides[0]
                         + ulong(token % PAGE_ROWS) * bank_strides[1]
                         + ulong(kv_head) * bank_strides[2] + col;
        const device V* key = reinterpret_cast<const device V*>(bank + base);
        float score = 0.0f;
        V value[WIDTH / 4];
        for (uint j = 0; j < WIDTH / 4; ++j) {
            const float4 k = float4(key[j]);
            value[j] = key[D / 4 + j];
            for (uint c = 0; c < 4; ++c) score += q[j * 4 + c] * k[c];
        }
        score = simd_sum(score);
        const float next = max(peak, score);
        const float keep = fast::exp(peak - next);
        const float add = fast::exp(score - next);
        peak = next;
        total = total * keep + add;
        for (uint j = 0; j < WIDTH / 4; ++j) {
            acc[j] = acc[j] * keep + add * float4(value[j]);
        }
    }

    const uint row = head * PARTS + part;
    if (lane == 0) {
        stats[2 * row] = peak;
        stats[2 * row + 1] = total;
    }
    auto dst = reinterpret_cast<device vec<P, 4>*>(partials + row * D + col);
    for (uint j = 0; j < WIDTH / 4; ++j) dst[j] = vec<P, 4>(acc[j]);
"""

_MERGE = r"""
    // Reuse peak and denominator across neighboring channel vectors.
    const uint lane = thread_index_in_simdgroup;
    const uint head = thread_position_in_grid.y;
    const uint col = (thread_position_in_grid.x / 32) * (4 * Vecs);
    // A short split leaves idle lanes. Keep them in the collective
    // with neutral inputs, without reading into the next head.
    float peak = -INFINITY;
    for (uint j = lane; j < PARTS; j += 32) {
        peak = max(peak, stats[2 * (head * PARTS + j)]);
    }
    peak = simd_max(peak);
    float total = 0.0f;
    float4 acc[Vecs] = {};
    for (uint j = lane; j < PARTS; j += 32) {
        const uint row = head * PARTS + j;
        const float weight = fast::exp(stats[2 * row] - peak);
        total += weight * stats[2 * row + 1];
        const device P* src = partials + row * D + col;
        const device vec<P, 4>* v = reinterpret_cast<const device vec<P, 4>*>(src);
        #pragma unroll
        for (uint jv = 0; jv < Vecs; ++jv)
            acc[jv] += weight * float4(v[jv]);
    }
    total = simd_sum(total);
    #pragma unroll
    for (uint c = 0; c < 4 * Vecs; ++c) {
        const float sum = simd_sum(acc[c / 4][c % 4]);
        if (lane == 0) {
            const uint i = head * D + col + c;
            const T result = T(total == 0 ? sum : sum / total);
#ifdef QSA_OUTPUT_GATE
            const T x = gate[i];
            const auto tail = 1 / (1 + metal::precise::exp(metal::abs(x)));
            const T sigmoid = x < 0 ? tail : 1 - tail;
            output[i] = result * sigmoid;
#else
            output[i] = result;
#endif
        }
    }
"""


@cache
def _kernels():
    split = mx.fast.metal_kernel(
        name="qsa_paged_decode_split",
        input_names=["query", "bank", "pages", "blocks", "bounds", "scale"],
        output_names=["partials", "stats"],
        source=_SPLIT,
        ensure_row_contiguous=False,
    )
    merge = mx.fast.metal_kernel(
        name="qsa_paged_decode_merge",
        input_names=["partials", "stats"],
        output_names=["output"],
        source=_MERGE,
    )
    return split, merge


def _reduction_size(count: int) -> int:
    # MLX 0.32.5 changes reduction topology at powers of two, using both
    # strict and inclusive comparisons. Keep exact powers separate from
    # the intervening spans. Count is the visible selection after top-k.
    power = 1 << (count.bit_length() - 1)
    return power if power == count else power + 1


@lru_cache(maxsize=128)
def _sdpa_reduction(
    group: int, dim: int, dtype: mx.Dtype, keys: int
) -> tuple[int, mx.Dtype] | None:
    """Identify the installed SDPA reduction without a device-name table.

    Zero queries give every key the same weight. At stride P, a small
    increment shares a split with +256 when the number of splits divides P.
    Rounding that partial to BF16 or FP16 erases the increment before -256
    cancels it. The unsplit FP32 path retains every increment. One extra
    channel is a positive control. No model data or RNG state is involved.
    """
    strides = range(5, (keys - 1).bit_length())
    if not strides:
        return 32, mx.float32
    # A power plus one gives partition zero an extra element. Use two
    # equal-length partitions so FP16 normalisation cannot bias the probe.
    if keys & (keys - 1):
        keys += 2
    q = mx.zeros((1, group, 1, dim), dtype)
    k = mx.zeros((1, 1, keys, dim), dtype)
    v = mx.zeros((keys, dim), dtype)
    v[1, : len(strides)] = 256
    v[2, : len(strides)] = -256
    for channel, exponent in enumerate(strides):
        v[(1 << exponent) + 1, channel] = 0.0625
    v[3, len(strides)] = 0.0625
    result = mx.fast.scaled_dot_product_attention(q, k, v[None, None], scale=1.0)
    # A one-dimensional slice of the real-valued attention output.
    *values, control = cast(list[float], result[0, 0, 0, : len(strides) + 1].tolist())
    if not control > 0:
        return None
    for i, value in enumerate(values):
        if value == 0:
            if any(values[i:]):
                return None
            return 1 << strides[i], dtype
        if value != control:
            return None
    return 32, mx.float32


@lru_cache(maxsize=16)
def _parameters(end: int, count: int, scale: float) -> tuple[mx.array, mx.array]:
    return mx.array([end, count], dtype=mx.int32), mx.array([scale], dtype=mx.float32)


def try_paged_decode(
    query: mx.array,
    kv: QSAPageView,
    table: list[int],
    end: int,
    *,
    scale: float,
    blocks: mx.array | None = None,
    ratio: int = 1,
) -> mx.array | None:
    """Attend a dense prefix or the selected complete groups and causal tail."""
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or query.ndim != 4
        or query.shape[0] != 1
        or query.shape[2] != 1
        or query.shape[3] not in (128, 256)
        or query.dtype not in (mx.bfloat16, mx.float16)
        or not 0 < end < 2**31
        or mx.config.get("MLX_SDPA_BLOCKS", 0) > 0
    ):
        return None
    count = end
    if blocks is not None:
        if (
            ratio < 1
            or blocks.dtype != mx.int32
            or not 0 < blocks.size <= end // ratio
            or blocks.ndim == 0
            or blocks.size != blocks.shape[-1]
        ):
            return None
        count = blocks.size * ratio + end % ratio
    view = kv.decode_view(table, end)
    if view is None:
        return None
    bank, pages = view
    _, heads, _, dim = query.shape
    _, page_rows, kv_heads, packed = bank.shape
    if bank.dtype != query.dtype or packed != 2 * dim or not kv_heads:
        return None
    group, remainder = divmod(heads, kv_heads)
    if remainder or not 1 <= group <= 16:
        return None

    reduction = _sdpa_reduction(group, dim, query.dtype, _reduction_size(count))
    if reduction is None:
        return None
    parts, partial_dtype = reduction
    split, _ = _kernels()
    bounds, factor = _parameters(end, count, scale)
    template = [("T", query.dtype), ("P", partial_dtype), ("D", dim), ("PARTS", parts)]
    partials, stats = split(
        inputs=[
            query,
            bank,
            pages,
            pages if blocks is None else mx.contiguous(blocks),
            bounds,
            factor,
        ],
        template=[
            *template,
            ("PAGE_ROWS", page_rows),
            ("SPARSE", blocks is not None),
            ("RATIO", 1 if blocks is None else ratio),
        ],
        grid=(32, heads, parts),
        threadgroup=(32, group, 1),
        output_shapes=[(heads, parts, dim), (heads, parts, 2)],
        output_dtypes=[partial_dtype, mx.float32],
    )
    return merge_paged_partials(query, partials, stats)


@cache
def _gated_merge():
    return mx.fast.metal_kernel(
        name="qsa_paged_gated_merge",
        input_names=["partials", "stats", "gate"],
        output_names=["output"],
        source="#define QSA_OUTPUT_GATE 1\n" + _MERGE,
    )


def merge_paged_partials(query, partials, stats, gate=None):
    """Reduce split-KV partials in flattened (row, head) order."""
    _, merge = _kernels()
    heads, parts, dim = partials.shape
    template = [("T", query.dtype), ("P", partials.dtype), ("D", dim), ("PARTS", parts)]
    vectors = 4 if parts <= 32 and dim == 256 and heads >= 64 else 1
    template.append(("Vecs", vectors))
    if gate is not None:
        assert gate.size == heads * dim and gate.dtype == query.dtype
        merge = _gated_merge()
    return merge(
        inputs=[partials, stats] if gate is None else [partials, stats, gate],
        template=template,
        grid=(32 * (dim // (4 * vectors)), heads, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[query.shape],
        output_dtypes=[query.dtype],
    )[0]
