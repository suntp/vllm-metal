# SPDX-License-Identifier: Apache-2.0
"""Project complete Qwen4 verification matrices, with a per-depth fallback."""

from collections.abc import Callable
from functools import cache

import mlx.core as mx
from mlx import nn
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.qwen4_moe import has_affine_weights
from vllm_metal.attention.impls.qwen4_verify import (
    MIN_MATRIX_ROWS,
    Q8_FRAGMENT_ROWS,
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
def _projection_kernel(split=False):
    return mx.fast.metal_kernel(
        name="qwen4_verify_q8_split" if split else "qwen4_verify_q8_stream",
        input_names=["x", "weights", "scales", "biases"],
        output_names=["out", "gate"] if split else ["out"],
        source=("#define SPLIT_GATE\n" if split else "")
        + _read_v2_metal_source("qwen4_gdn_q8_stream.metal"),
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
    )


def _project(x, w, s, b):
    return _project_tiles(x, w, s, b)[0]


def _project_tiles(x, w, s, b, *, split=0):
    """Write an optional aligned suffix to its final dense gate layout."""

    _, m, k = x.shape
    n = w.shape[0]
    if not (0 < m <= Q8_FRAGMENT_ROWS and k % 1024 == 0 and n % 32 == 0):
        raise ValueError("Invalid Q8 tile shape")
    if split and (not 0 < split < n or split % 32):
        raise ValueError("Invalid split Q8 tile")
    outputs = [split, n - split] if split else [n]
    return _projection_kernel(bool(split))(
        inputs=[x, w, s, b],
        template=[
            ("Halves", 1 + int(m > Q8_TILE_ROWS)),
            ("N", n),
            ("K", k),
            ("Cut", split),
        ],
        grid=(n // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, m, width) for width in outputs],
        output_dtypes=[mx.bfloat16] * len(outputs),
    )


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


def tree_output_projection(layer: nn.Module, x: mx.array) -> mx.array | None:
    """Reuse the checked Q8 channel reduction for a single tree's output."""
    if x.ndim != 3 or x.shape[1] > Q8_TILE_ROWS or not wide_singleton(x):
        return None
    ctx = get_context()
    if ctx is None or ctx.draft_tree is None:
        return None
    from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection

    return packed_projection(_unwrap_projection(layer), x)


def project_verify_decode_rows(
    project: Callable[[mx.array], mx.array],
    x: mx.array,
    cu_seqlens: list[int],
    num_decode_requests: int,
) -> mx.array:
    """Project only decode rows and restore the scheduler's request-major order."""
    # Uneven windows are already contiguous in request order. A single
    # projection includes every extra row without gathering by depth.
    ctx = get_context()
    if (
        ctx is not None
        and ctx.qwen4_matrix_rows == x.shape[1]
        and (ctx.verify_window_q > 3 or not ctx.is_qwen4_verify_batch)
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


@cache
def _qsa_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_half_tile",
        input_names=["x", *[p + str(i) for i in range(4) for p in ("w", "s", "b")]],
        output_names=["query", "key", "value", "indexer"],
        source="#define QSA_BANKS\n"
        + _read_v2_metal_source("qwen4_gdn_q8_stream.metal"),
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
    )


@cache
def _qsa_check(widths, k):
    return VerifyFusion(f"QSA Q8 projections {k} to {widths}")


def _qsa_tiles(x, widths, params):
    _, rows, k = x.shape
    return tuple(
        _qsa_kernel()(
            inputs=[x, *params],
            template=[
                ("Halves", 1),
                ("K", k),
                *zip(("Q", "Kout", "V", "IndexWidth"), widths, strict=True),
            ],
            grid=(sum(widths) // 32 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, rows, n) for n in widths],
            output_dtypes=[x.dtype] * 4,
        )
    )


def qsa_half_tile(x, projections, reference):
    """Batch four independent affine projections in the 8-row register layout."""
    from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection

    _, rows, k = x.shape
    if (
        x.shape[0] != 1
        or not MIN_MATRIX_ROWS <= rows <= Q8_TILE_ROWS
        or k % 1024
        or envs.VLLM_METAL_DISABLE_NAX
        or not wide_singleton(x)
        or mx.default_device() != mx.gpu
        or not get_ops().nax_supported()
    ):
        return reference()
    params = []
    widths = []
    for proj in projections:
        layer = _unwrap_projection(proj)
        if type(layer) is not nn.QuantizedLinear or layer.training:
            return reference()
        n = layer.weight.shape[0]
        if n % 32 or not has_affine_weights(layer, (n, k), bits=8, group_size=64):
            return reference()
        params.extend((layer.weight, layer.scales, layer.biases))
        widths.append(n)
    return _qsa_check(tuple(widths), k).run(
        rows, lambda: _qsa_tiles(x, widths, params), reference, phase="verify"
    )
