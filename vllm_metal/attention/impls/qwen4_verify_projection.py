# SPDX-License-Identifier: Apache-2.0
"""Preserve Qwen4's decode projection reduction at each verify depth."""

from collections.abc import Callable

import mlx.core as mx


def project_verify_decode_rows(
    project: Callable[[mx.array], mx.array],
    x: mx.array,
    cu_seqlens: list[int],
    num_decode_requests: int,
) -> mx.array:
    """Project only decode rows and restore the scheduler's request-major order."""
    starts = cu_seqlens[:num_decode_requests]
    ends = cu_seqlens[1 : num_decode_requests + 1]
    groups = [
        [
            start + depth
            for start, end in zip(starts, ends, strict=True)
            if start + depth < end
        ]
        for depth in range(
            max(end - start for start, end in zip(starts, ends, strict=True))
        )
    ]
    outputs = []
    packed_order = []
    for rows in groups:
        if len(rows) == 1:
            values = mx.contiguous(x[:, rows[0] : rows[0] + 1])
        else:
            values = mx.take(x, mx.array(rows, dtype=mx.int32), axis=1)
        outputs.append(project(values))
        packed_order.extend(rows)
    decode_rows = ends[-1]
    merged = mx.concatenate(outputs, axis=1)
    if packed_order != list(range(decode_rows)):
        inverse = [0] * decode_rows
        for i, row in enumerate(packed_order):
            inverse[row] = i
        merged = mx.take(merged, mx.array(inverse, dtype=mx.int32), axis=1)
    return merged
