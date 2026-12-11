# SPDX-License-Identifier: Apache-2.0
"""Score one Qwen4 decode row without gathering the index key bank."""

from functools import cache

import mlx.core as mx


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_score_paged_index",
        input_names=["query", "keys", "pages"],
        output_names=["scores"],
        ensure_row_contiguous=False,
        source="""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        uint page = pages[row / PAGE_ROWS];
        ulong at = ulong(page) * PAGE_STRIDE + ulong(row % PAGE_ROWS) * ROW_STRIDE;
        float a = 0, b = 0, c = 0, d = 0;
        for (uint i = lane; i < 128; i += 32) {
            float x = float(keys[at + i]);
            a = fma(x, float(query[i]), a);
            b = fma(x, float(query[128 + i]), b);
            c = fma(x, float(query[256 + i]), c);
            d = fma(x, float(query[384 + i]), d);
        }
        a = max(simd_sum(a), 0.0f);
        b = max(simd_sum(b), 0.0f);
        c = max(simd_sum(c), 0.0f);
        d = max(simd_sum(d), 0.0f);
        if (lane == 0) scores[row] = ((a + b) + (c + d)) / sqrt(128.0f);
        """,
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
