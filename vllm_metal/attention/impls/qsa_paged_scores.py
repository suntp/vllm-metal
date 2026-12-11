# SPDX-License-Identifier: Apache-2.0
"""Score one Qwen4 decode row without gathering the index key bank."""

from functools import cache

import mlx.core as mx

_ONE_ROW = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        uint page = pages[row / PAGE_ROWS];
        constexpr uint q_offset = 0;
        const uint score_offset = row;
"""


_BATCH_ROWS = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        const uint request = thread_position_in_grid.z;
        const uint score_offset = request * lengths[0] + row;
        if (row >= lengths[request + 1]) {
            if (lane == 0) scores[score_offset] = -INFINITY;
            return;
        }
        const uint q_offset = request * 512;
        const uint page = pages[request * pages_shape[1] + row / PAGE_ROWS];
"""


_SCORE_BODY = r"""
        ulong at = ulong(page) * PAGE_STRIDE + ulong(row % PAGE_ROWS) * ROW_STRIDE;
        float a = 0, b = 0, c = 0, d = 0;
        for (uint i = lane; i < 128; i += 32) {
            float x = float(keys[at + i]);
            a = fma(x, float(query[q_offset + i]), a);
            b = fma(x, float(query[q_offset + 128 + i]), b);
            c = fma(x, float(query[q_offset + 256 + i]), c);
            d = fma(x, float(query[q_offset + 384 + i]), d);
        }
        a = max(simd_sum(a), 0.0f);
        b = max(simd_sum(b), 0.0f);
        c = max(simd_sum(c), 0.0f);
        d = max(simd_sum(d), 0.0f);
        if (lane == 0) scores[score_offset] = ((a + b) + (c + d)) / sqrt(128.0f);
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_score_paged_index",
        input_names=["query", "keys", "pages"],
        output_names=["scores"],
        ensure_row_contiguous=False,
        source=_ONE_ROW + _SCORE_BODY,
    )


def score_paged_index(
    query: mx.array,
    keys: mx.array,
    pages: mx.array,
    page_stride: int,
    row_stride: int,
    length: int,
) -> mx.array:
    """Return one FP32 score per complete block in logical token order."""
    return _kernel()(
        inputs=[mx.contiguous(query), keys, pages],
        template=[
            ("PAGE_ROWS", keys.shape[1]),
            ("PAGE_STRIDE", page_stride),
            ("ROW_STRIDE", row_stride),
        ],
        grid=(32, length, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, length)],
        output_dtypes=[mx.float32],
    )[0]


@cache
def _batch_kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_score_paged_index_batched",
        input_names=["query", "keys", "pages", "lengths"],
        output_names=["scores"],
        ensure_row_contiguous=False,
        source=_BATCH_ROWS + _SCORE_BODY,
    )


def score_paged_index_batch(query, keys, pages, page_stride, row_stride, lengths):
    """Return row-major per-request scores; padding is negative infinity."""
    width = max(lengths)
    return _batch_kernel()(
        inputs=[
            mx.contiguous(query),
            keys,
            mx.contiguous(pages),
            mx.array([width, *lengths], dtype=mx.uint32),
        ],
        template=[
            ("PAGE_ROWS", keys.shape[1]),
            ("PAGE_STRIDE", page_stride),
            ("ROW_STRIDE", row_stride),
        ],
        grid=(32, width, len(lengths)),
        threadgroup=(32, 4, 1),
        output_shapes=[(len(lengths), 1, width)],
        output_dtypes=[mx.float32],
    )[0]
