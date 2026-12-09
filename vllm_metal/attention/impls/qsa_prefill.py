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

"""Sparse QSA prefill with K/V loads shared by two query heads."""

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

    const int group = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int row = threadgroup_position_in_grid.y;
    const int query_length = queries_shape[2];
    const int key_length = keys_shape[2];
    const int query = row % query_length;
    const int first_head = (row / query_length) * 2;
    const int batch = first_head / queries_shape[1];
    const int kv_head = first_head / (queries_shape[1] / keys_shape[1]);
    const int query_row = batch * query_length + query;
    const int query_end = query_ends[query_row];
    const int tail_start = query_end / BLOCK_SIZE * BLOCK_SIZE;
    const size_t query_base = (size_t(first_head) * query_length + query) * HEAD_SIZE;
    const size_t head_stride = size_t(query_length) * HEAD_SIZE;
    const int lane_offset = lane * VALUES_PER_LANE;

    float2 q[VALUES_PER_LANE];
    float2 accum[VALUES_PER_LANE];
    for (int j = 0; j < VALUES_PER_LANE; ++j) {
        const size_t i = query_base + lane_offset + j;
        q[j] = scale[0] * float2(float(queries[i]), float(queries[i + head_stride]));
        accum[j] = float2(0);
    }

    constexpr float LOWEST = -3.4028234663852886e38f;
    float2 max_score(LOWEST);
    float2 sum_exp(0);
    // Keep the same interleaved token order and FP32 softmax as mlx-vlm.
    // The incomplete compression group adds up to three causal tail tokens.
    for (int i = group; i < TAIL_OFFSET + BLOCK_SIZE - 1; i += SIMD_WIDTH) {
        int key_pos;
        if (i >= TAIL_OFFSET) {
            key_pos = tail_start + group;
        } else if (i < SELECTED) {
            const int block = block_indices[query_row * TOPK + i / BLOCK_SIZE];
            key_pos = block * BLOCK_SIZE + i % BLOCK_SIZE;
        } else {
            continue;
        }
        if (key_pos < 0 || key_pos >= query_end || key_pos >= key_length) {
            continue;
        }
        const size_t base =
            (size_t(kv_head) * key_length + key_pos) * HEAD_SIZE + lane_offset;
        float2 score(0);
        for (int j = 0; j < VALUES_PER_LANE; ++j) {
            score += q[j] * float(keys[base + j]);
        }
        score = float2(simd_sum(score.x), simd_sum(score.y));
        const float2 new_max = max(max_score, score);
        const float2 factor = fast::exp(max_score - new_max);
        const float2 weight = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + weight;
        for (int j = 0; j < VALUES_PER_LANE; ++j) {
            accum[j] = accum[j] * factor + weight * float(values[base + j]);
        }
    }

    threadgroup float2 maxima[SIMD_WIDTH];
    threadgroup float2 denominators[SIMD_WIDTH];
    threadgroup float2 partials[SIMD_WIDTH * SIMD_WIDTH];
    if (lane == 0) {
        maxima[group] = max_score;
        denominators[group] = sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = maxima[lane];
    const float2 global_max(simd_max(max_score.x), simd_max(max_score.y));
    const float2 factor = fast::exp(max_score - global_max);
    const float2 sum = denominators[lane] * factor;
    const float2 total(simd_sum(sum.x), simd_sum(sum.y));
    for (int j = 0; j < VALUES_PER_LANE; ++j) {
        partials[lane * SIMD_WIDTH + group] = accum[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 weighted = partials[group * SIMD_WIDTH + lane] * factor;
        const float2 numerator(simd_sum(weighted.x), simd_sum(weighted.y));
        if (lane == 0) {
            const size_t i = query_base + group * VALUES_PER_LANE + j;
            out[i] = T(total.x == 0 ? 0.0f : numerator.x / total.x);
            out[i + head_stride] = T(total.y == 0 ? 0.0f : numerator.y / total.y);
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
) -> mx.array | None:
    """Use paired heads on supported paged QSA prefill shapes."""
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
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL or (
        (q_heads // keys.shape[1]) % 2 != 0
    ):
        return None

    return _grouped_kernel()(
        inputs=[
            queries,
            keys,
            values,
            mx.sort(block_indices.astype(mx.int32), axis=-1),
            query_ends.astype(mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("T", queries.dtype), ("TOPK", block_indices.shape[-1])],
        grid=(1024, batch * (q_heads // 2) * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
