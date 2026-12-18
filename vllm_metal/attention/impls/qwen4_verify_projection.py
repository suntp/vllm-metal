# SPDX-License-Identifier: Apache-2.0
"""Project complete Qwen4 verification matrices, with a per-depth fallback."""

from collections.abc import Callable
from functools import cache

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.qwen4_moe import has_affine_weights
from vllm_metal.attention.impls.qwen4_verify import (
    MIN_MATRIX_ROWS,
    Q8_TILE_ROWS,
    VerifyFusion,
)
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = init_logger(__name__)


def wide_singleton(x: mx.array) -> bool:
    rows = x.shape[1]
    if rows <= 3 or x.dtype != mx.bfloat16:
        return False
    ctx = get_context()
    return (
        ctx is not None
        and ctx.qwen4_matrix_rows == rows
        and ctx.num_decode_requests == 1
    )


@cache
def _projection_check(k, n):
    return VerifyFusion(f"Q8 channel reduction {k} to {n}")


@cache
def _projection_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_verify_q8_stream",
        input_names=["x", "weights", "scales", "biases"],
        output_names=["out"],
        source=_read_v2_metal_source("qwen4_gdn_q8_stream.metal"),
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
    )


def _project(x, w, s, b):
    _, m, k = x.shape
    n = w.shape[0]
    return _projection_kernel()(
        inputs=[x, w, s, b],
        template=[("Rows", m), ("N", n), ("K", k)],
        grid=(n // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def packed_projection(layer, x: mx.array) -> mx.array | None:
    """Let MLX select a matrix kernel for wide BF16 verification batches."""
    if (
        type(layer) is nn.QuantizedLinear
        and not layer.training
        and x.shape[1] >= MIN_MATRIX_ROWS
        and x.shape[-1] >= 1024
        and x.dtype == mx.bfloat16
        and (ctx := get_context()) is not None
        and x.shape[:2] == (1, ctx.qwen4_matrix_rows)
    ):
        logger.info_once("Qwen4 packed affine verification active")
        # Keep QKV, Z and output separate. No slices of a strided joint
        # result need to be materialized before the recurrent kernel.
        if x.ndim == 3 and x.shape[1] <= Q8_TILE_ROWS:
            _, m, k = x.shape
            n = layer.weight.shape[0]
            if (
                # Eight SIMD groups each consume 128 channels per iteration.
                # Partial K stripes would read past the end of a weight row.
                k % (8 * 128) == 0
                and n >= 2048
                and n % 32 == 0
                and has_affine_weights(layer, (n, k), bits=8, group_size=64)
                and not envs.VLLM_METAL_DISABLE_NAX
                and mx.default_device() == mx.gpu
                and get_ops().nax_supported()
            ):
                return _projection_check(k, n).run(
                    m,
                    lambda: _project(x, layer.weight, layer.scales, layer.biases),
                    lambda: layer(x),
                    phase="verify",
                )
        return layer(x)
    return None


def project_verify_decode_rows(
    project: Callable[[mx.array], mx.array],
    x: mx.array,
    cu_seqlens: list[int],
    num_decode_requests: int,
) -> mx.array:
    """Project only decode rows and restore the scheduler's request-major order."""
    # A long copy span is a complete causal segment. Only the row-local
    # projections and MoE may be evaluated as one matrix.
    ctx = get_context()
    if (
        ctx is not None
        and ctx.qwen4_matrix_rows == x.shape[1]
        and ctx.verify_window_q > 3
        and num_decode_requests == ctx.num_decode_requests
        and x.dtype == mx.bfloat16
    ):
        logger.info_once("Qwen4 wide MTP projection active")
        return project(x)
    candidate = packed_projection(project, x)
    if candidate is not None:
        return candidate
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
