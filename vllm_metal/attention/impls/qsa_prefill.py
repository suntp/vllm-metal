# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions adapted from mlx-vlm/models/qwen4_exp/qsa_kernel.py.
# Copyright © 2025 Prince Canuma
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Sparse QSA prefill with K/V loads shared across query heads."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.qsa_kernel import (
    QSAExecutionPlan,
    select_qsa_execution_plan,
)

_GROUPED_SOURCE = r"""
    constexpr int HEAD_SIZE = 256;
    constexpr int SIMD_WIDTH = 32;
    constexpr int VALUES_PER_LANE = HEAD_SIZE / SIMD_WIDTH;
    constexpr int BLOCK_SIZE = 4;
    constexpr int SELECTED = BLOCK_SIZE * TOPK;
    constexpr int TAIL_OFFSET = ((SELECTED + SIMD_WIDTH - 1) / SIMD_WIDTH) * SIMD_WIDTH;
    using HeadValues = vec<float, HEADS_PER_GROUP>;

    const int group = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int row = threadgroup_position_in_grid.y;
    const int query_length = queries_shape[2];
    const int key_length = keys_shape[2];
    // Schedule all groups for a (KV head, query) next to each other.
    const int kv_head = threadgroup_position_in_grid.z;
    const int batch = kv_head / keys_shape[1];
    const int query = row / GROUPS_PER_KV;
    const int first_head =
        (kv_head * GROUPS_PER_KV + row % GROUPS_PER_KV) * HEADS_PER_GROUP;
    const int query_row = batch * query_length + query;
    const int query_end = query_ends[query_row];
    const int tail_start = query_end / BLOCK_SIZE * BLOCK_SIZE;
    const size_t query_base = (size_t(first_head) * query_length + query) * HEAD_SIZE;
    const size_t head_stride = size_t(query_length) * HEAD_SIZE;
    const int lane_offset = lane * VALUES_PER_LANE;

    HeadValues q[VALUES_PER_LANE];
    HeadValues accum[VALUES_PER_LANE];
    for (int j = 0; j < VALUES_PER_LANE; ++j) {
        const size_t i = query_base + lane_offset + j;
        #pragma unroll
        for (int head = 0; head < HEADS_PER_GROUP; ++head) {
            q[j][head] = scale[0] * float(queries[i + head * head_stride]);
        }
        accum[j] = HeadValues(0);
    }

    constexpr float LOWEST = -3.4028234663852886e38f;
    HeadValues max_score(LOWEST);
    HeadValues sum_exp(0);
    // A SIMD group walks one key every 32 tokens, hence every eighth
    // block. For top-512 each lane can preload two of the 64 block IDs.
    constexpr int BLOCK_STRIDE = SIMD_WIDTH / BLOCK_SIZE;
    constexpr int BLOCKS_PER_LOAD = SIMD_WIDTH * BLOCK_STRIDE;
    const device int* blocks = block_indices + size_t(query_row) * TOPK;
    int2 picked;
    if constexpr (TOPK == 2 * BLOCKS_PER_LOAD) {
        const int slot = group / BLOCK_SIZE + lane * BLOCK_STRIDE;
        picked = int2(blocks[slot], blocks[slot + BLOCKS_PER_LOAD]);
    }

    // Keep the same interleaved token order and FP32 softmax as mlx-vlm.
    // The incomplete compression group adds up to three causal tail tokens.
    for (int i = group; i < TAIL_OFFSET + BLOCK_SIZE - 1; i += SIMD_WIDTH) {
        int key_pos;
        if (i >= TAIL_OFFSET) {
            key_pos = tail_start + group;
        } else if (i < SELECTED) {
            int block;
            if constexpr (TOPK == 2 * BLOCKS_PER_LOAD) {
                const int step = i / SIMD_WIDTH;
                block = simd_shuffle(step < SIMD_WIDTH ? picked.x : picked.y,
                                     ushort(step % SIMD_WIDTH));
            } else {
                block = blocks[i / BLOCK_SIZE];
            }
            key_pos = block * BLOCK_SIZE + i % BLOCK_SIZE;
        } else {
            continue;
        }
        if (key_pos < 0 || key_pos >= query_end || key_pos >= key_length) {
            continue;
        }
        const size_t base =
            (size_t(kv_head) * key_length + key_pos) * HEAD_SIZE + lane_offset;
        HeadValues score(0);
        for (int j = 0; j < VALUES_PER_LANE; ++j) {
            score += q[j] * float(keys[base + j]);
        }
        #pragma unroll
        for (int head = 0; head < HEADS_PER_GROUP; ++head) {
            score[head] = simd_sum(score[head]);
        }
        const HeadValues new_max = max(max_score, score);
        const HeadValues factor = fast::exp(max_score - new_max);
        const HeadValues weight = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + weight;
        for (int j = 0; j < VALUES_PER_LANE; ++j) {
            accum[j] = accum[j] * factor + weight * float(values[base + j]);
        }
    }

    threadgroup HeadValues maxima[SIMD_WIDTH];
    threadgroup HeadValues denominators[SIMD_WIDTH];
    threadgroup HeadValues partials[SIMD_WIDTH * SIMD_WIDTH];
    if (lane == 0) {
        maxima[group] = max_score;
        denominators[group] = sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = maxima[lane];
    HeadValues global_max;
    #pragma unroll
    for (int head = 0; head < HEADS_PER_GROUP; ++head) {
        global_max[head] = simd_max(max_score[head]);
    }
    const HeadValues factor = fast::exp(max_score - global_max);
    const HeadValues sum = denominators[lane] * factor;
    HeadValues total;
    #pragma unroll
    for (int head = 0; head < HEADS_PER_GROUP; ++head) {
        total[head] = simd_sum(sum[head]);
    }
    // XOR spreads the transpose across columns. Swapping lane and group
    // leaves the column unchanged, preserving the FP32 reduction order.
    const int column = lane ^ group;
    for (int j = 0; j < VALUES_PER_LANE; ++j) {
        partials[lane * SIMD_WIDTH + column] = accum[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const HeadValues weighted = partials[group * SIMD_WIDTH + column] * factor;
        #pragma unroll
        for (int head = 0; head < HEADS_PER_GROUP; ++head) {
            const float numerator = simd_sum(weighted[head]);
            if (lane == 0) {
                const size_t i =
                    query_base + head * head_stride + group * VALUES_PER_LANE + j;
                out[i] = T(total[head] == 0 ? 0.0f : numerator / total[head]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@cache
def _grouped_kernel():
    return mx.fast.metal_kernel(
        name="qsa_prefill_grouped",
        input_names=[
            "queries",
            "keys",
            "values",
            "block_indices",
            "query_ends",
            "scale",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_GROUPED_SOURCE,
    )


def try_grouped_qsa_prefill(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    indices_in_position_order: bool = False,
) -> mx.array | None:
    """Group query heads that share a KV head on supported prefill shapes."""
    batch, q_heads, query_length, head_dim = queries.shape
    if query_length < 2 or head_dim != 256 or block_size != 4:
        return None
    plan = select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return None
    kv_heads = keys.shape[1]
    heads_per_kv = q_heads // kv_heads
    if not heads_per_kv or heads_per_kv % 2:
        return None
    heads_per_group = 4 if heads_per_kv % 4 == 0 else 2
    groups_per_kv = heads_per_kv // heads_per_group

    # Radix emits chronological IDs, including any leading -1 padding.
    selected = block_indices.astype(mx.int32)
    if not indices_in_position_order:
        selected = mx.sort(selected, axis=-1)
    return _grouped_kernel()(
        inputs=[
            queries,
            keys,
            values,
            selected,
            query_ends.astype(mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("T", queries.dtype),
            ("TOPK", block_indices.shape[-1]),
            ("HEADS_PER_GROUP", heads_per_group),
            ("GROUPS_PER_KV", groups_per_kv),
        ],
        grid=(1024, query_length * groups_per_kv, batch * kv_heads),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
