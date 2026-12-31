# SPDX-License-Identifier: Apache-2.0
"""QSA index scoring, causal block selection and exact fallback."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import QSAPageView
from vllm_metal.attention.impls.qsa_paged_scores import (
    decode_score_check,
    score_decode_index,
)
from vllm_metal.attention.impls.qsa_prefill_scores import (
    score_window_rows,
    try_qsa_nax_index_scores,
)
from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk
from vllm_metal.attention.impls.qsa_verify_index import _rotate_index_query
from vllm_metal.metal import get_ops

logger = init_logger(__name__)


def prefill_topk(
    indexer: Qwen4ExpQSAIndexer,
    query: mx.array,
    keys: mx.array,
    query_ends: mx.array,
    *,
    key_len: int,
    offset: int,
) -> SimpleNamespace:
    """Limit FP32 scratch by the compressed key span, even on fallback."""
    rows = query.shape[2]
    window = max(1, score_window_rows(keys.shape[0]))
    complete_counts = query_ends // indexer.compress_ratio
    parts = []
    for start in range(0, rows, window):
        stop = min(start + window, rows)
        chunk = query[:, :, start:stop]
        visible = complete_counts[:, start:stop]
        scores = try_qsa_nax_index_scores(
            chunk, keys, offset=offset + start, block_size=indexer.compress_ratio
        )
        if scores is None:
            scores = index_scores(chunk, keys) / math.sqrt(indexer.head_dim)
        indices = try_qsa_radix_topk(scores, visible, topk=indexer.block_topk)
        if indices is None:
            # Match the position order of adjacent radix windows. A partial
            # group can leave some of the selected slots invalid.
            indices = visible_topk(scores, visible, indexer.block_topk)
            indices = mx.sort(
                mx.where(indices < visible[..., None], indices, -1), axis=-1
            )
        parts.append(indices)
    return make_selection(
        parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1),
        query_ends,
        complete_counts,
        key_len,
        in_position_order=True,
    )


def index_scores(query: mx.array, keys: mx.array) -> mx.array:
    # A single decode query can select MLX's wide GEMV. Keep the matrix
    # reduction used for batched queries and by the paged index kernel.
    # Only the reference path materializes this tile.
    if (
        query.ndim == 4
        and query.shape[0] == query.shape[2] == 1
        and query.shape[1] < 16
    ):
        heads = query.shape[1]
        tile = mx.pad(query.reshape(heads, -1), [(0, 16 - heads), (0, 0)])
        scores = tile.astype(mx.float32) @ keys.astype(mx.float32).T
        dots = scores[:heads].reshape(1, heads, 1, -1)
    else:
        dots = query.astype(mx.float32) @ keys.astype(mx.float32).T
    return mx.sum(mx.maximum(dots, 0), axis=1)


def decode_index_blocks(
    indexer: Qwen4ExpQSAIndexer,
    rotated: mx.array,
    cache: QSAPageView,
    table: list[int],
    length: int,
) -> mx.array:
    # The paged attention kernel partitions the selected blocks by rank,
    # so changing even the order of equal scores can change its FP32 sums.
    def select(scores):
        return scores, index_topk(scores, indexer.block_topk, single_decode=True)

    def stock():
        keys = cache.read_prefix(table, length, single_decode=True)
        return select(index_scores(rotated, keys) / math.sqrt(indexer.head_dim))

    if (
        not envs.VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED
        or rotated.shape != (1, 4, 1, 128)
        or rotated.dtype != mx.bfloat16
        or (indexer.compress_ratio, indexer.block_topk, indexer.head_dim)
        != (4, 512, 128)
        or not 512 < length < 2**31
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return stock()[1]
    try:
        nax = bool(mx.config.get("MLX_ENABLE_TF32", 1)) and get_ops().nax_supported()
    except RuntimeError as exc:
        logger.warning_once("Qwen4 index capability check failed: %s", str(exc))
        return stock()[1]
    if nax and envs.VLLM_METAL_DISABLE_NAX:
        return stock()[1]
    bank = cache.index_prefix_view(table, length, single_decode=True)
    if bank is None:
        return stock()[1]
    keys, pages, page_stride, row_stride = bank
    check = decode_score_check(length, keys.shape[1], page_stride, row_stride, nax)

    def fused():
        return select(score_decode_index(rotated, keys, pages, length, nax))

    return check.run(1, fused, stock)[1]


def select_blocks(
    indexer: Qwen4ExpQSAIndexer,
    query: mx.array,
    keys: mx.array,
    positions: mx.array,
    query_ends: mx.array,
    *,
    key_len: int,
    offset: int | None = None,
    batch_single_queries: bool = False,
) -> SimpleNamespace:
    query = _rotate_index_query(indexer, query, positions)
    if offset is not None and not batch_single_queries and indexer.block_topk == 512:
        return prefill_topk(
            indexer, query, keys, query_ends, key_len=key_len, offset=offset
        )
    if batch_single_queries:
        query = query.swapaxes(0, 2)
    scores = index_scores(query, keys) / math.sqrt(indexer.head_dim)
    if batch_single_queries:
        scores = scores.swapaxes(0, 1)
    return pick_blocks(indexer, scores, query_ends, key_len=key_len)


def visible_topk(scores, complete_counts, topk):
    valid = mx.arange(scores.shape[-1], dtype=mx.int32) < complete_counts[..., None]
    return index_topk(mx.where(valid, scores, -mx.inf), topk)


def pick_blocks(indexer, scores, query_ends, *, key_len):
    # Decode and verification consume rank order, even for many rows.
    complete_counts = query_ends // indexer.compress_ratio
    selected = visible_topk(scores, complete_counts, indexer.block_topk)
    return make_selection(selected, query_ends, complete_counts, key_len)


def row_topk(scores, completes, topk):
    # Trim padding before MLX selection to preserve its tie order.
    if len(set(completes)) > 1:
        return [
            index_topk(scores[i : i + 1, :, :length], topk)
            for i, length in enumerate(completes)
        ]
    result = index_topk(scores, topk)
    return [result[i : i + 1] for i in range(len(completes))]


def index_topk(scores, topk, *, single_decode=False):
    indices = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:]
    # MLX returns uint32. Valid compressed block indices fit in signed int32.
    return indices.view(mx.int32) if single_decode else indices.astype(mx.int32)


def make_selection(
    selected, query_ends, complete_counts, key_len, *, in_position_order=False
):
    return SimpleNamespace(
        in_position_order=in_position_order,
        selected_blocks=mx.where(selected < complete_counts[..., None], selected, -1),
        query_ends=query_ends,
        complete_counts=complete_counts,
        left_padding=mx.zeros((1,), dtype=mx.int32),
        key_len=key_len,
    )
