# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 oMLX contributors.
# Adapted from oMLX's GLM DSA tensor-unit scorer at a0d4cc78.
"""Score multiple sparse Qwen4 prefill queries on Metal."""

from __future__ import annotations

import logging
import math
from functools import cache

import mlx.core as mx

from vllm_metal import envs
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_TILE_QUERIES = 64
_TILE_KEYS = 64
_THREADS = 128
_SCORE_BYTES = 128 * 1024**2
_ready: bool | None = None

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""


def score_window_rows(key_count: int) -> int:
    """Bound each FP32 score matrix to 128 MiB, including long prefixes."""
    if key_count <= 0:
        return 0
    # Only whole query tiles count towards capacity. A partial final
    # tile is masked by the scorer and needs no separate allocation.
    tiles = _SCORE_BYTES // (key_count * mx.float32.size * _TILE_QUERIES)
    return tiles * _TILE_QUERIES


@cache
def _indexer_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_indexer_nax",
        input_names=["q", "k", "params", "divisor"],
        output_names=["out"],
        header=_HEADER,
        source=_read_v2_metal_source("qwen4_qsa_prefill_scores.metal"),
    )


def try_qsa_nax_index_scores(
    query: mx.array,
    keys: mx.array,
    *,
    offset: int,
    block_size: int,
) -> mx.array | None:
    """Return scaled FP32 scores, with incomplete blocks masked."""
    global _ready  # noqa: PLW0603

    if query.ndim != 4 or keys.ndim != 2:
        return None
    rows = query.shape[2]
    key_count = keys.shape[0]
    if (
        _ready is False
        or envs.VLLM_METAL_DISABLE_NAX
        or not mx.config.get("MLX_ENABLE_TF32", 1)
        or not 0 < rows <= score_window_rows(key_count)
        or query.shape != (1, 4, rows, 128)
        or keys.shape != (key_count, 128)
        or offset < 0
        or block_size != 4
        or query.dtype != mx.bfloat16
        or keys.dtype != mx.bfloat16
        or mx.default_device() != mx.gpu
    ):
        return None
    if _ready is None and not get_ops().nax_supported():
        _ready = False
        return None

    q = mx.contiguous(query[0].transpose(1, 0, 2))
    params = mx.array([rows, key_count, offset], dtype=mx.int32)
    try:
        (scores,) = _indexer_kernel()(
            inputs=[q, keys, params, mx.array(math.sqrt(query.shape[-1]), mx.float32)],
            template=[("T", mx.bfloat16), ("WM", 2), ("WN", 2)],
            grid=(
                (key_count + _TILE_KEYS - 1) // _TILE_KEYS * _THREADS,
                (rows + _TILE_QUERIES - 1) // _TILE_QUERIES,
                1,
            ),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, key_count)],
            output_dtypes=[mx.float32],
        )
        if _ready is None:
            mx.eval(scores)
            logger.info("Qwen4 prefill indexer is using Metal tensor units")
        _ready = True
    except RuntimeError as exc:
        if _ready:
            raise
        _ready = False
        logger.warning("Qwen4 NAX indexer unavailable: %s", exc)
        return None
    return scores[None]
