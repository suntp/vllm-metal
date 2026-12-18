# SPDX-License-Identifier: Apache-2.0
"""Packed text projections and request-local decode addresses for Qwen4 QSA."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.quantized_verifier import singleton_quantized_linear
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpQSAIndexer

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import QSAPagedLayerCache
from vllm_metal.attention.caches.qsa_batch import QSAPageBatch
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_prefill import (
    PREFILL_TILE_ROWS,
    _PrefillLinear,
    _project_matrix,
    _unwrap_projection,
    project_prefill_tile,
)
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion


@cache
def _tail_check(inputs: int, outputs: int) -> VerifyFusion:
    return VerifyFusion(f"batched QSA tail projection ({inputs} to {outputs})")


def _supports_projection(proj: nn.Module, inputs: int, outputs: int) -> bool:
    layer = proj.inner if type(proj) is _PrefillLinear else proj
    if type(layer) is nn.Linear:
        return (
            "bias" not in layer
            and layer.weight.dtype == mx.bfloat16
            and layer.weight.shape == (outputs, inputs)
        )
    return (
        type(layer) is nn.QuantizedLinear
        and "bias" not in layer
        and layer.mode == "affine"
        and layer.bits in (4, 8)
        and layer.group_size == 64
        and inputs % 512 == 0
        and outputs % 8 == 0
        and layer.weight.dtype == mx.uint32
        and layer.weight.shape == (outputs, inputs * layer.bits // 32)
        and layer.biases is not None
        and layer.biases.dtype == layer.scales.dtype == mx.bfloat16
        and layer.biases.shape == layer.scales.shape == (outputs, inputs // 64)
    )


def supports_packed_qsa(
    inner: Qwen4ExpAttention, ctx: PagedAttentionContext, x: mx.array
) -> bool:
    cu = ctx.cu_seqlens
    if not (
        type(inner) is Qwen4ExpAttention
        and type(inner.indexer) is Qwen4ExpQSAIndexer
        and not inner.training
        and ctx.segment_positions is None
        and ctx.segment_bidi_ranges is None
        and not ctx.qwen4_final_tail_rows
        and not ctx.all_rows_consumed
        and len(ctx.offsets) > 1
        and min(ctx.offsets) >= 0
        and cu is not None
        and len(cu) == len(ctx.offsets) + 1
        and cu[0] == 0
        and all(start < end for start, end in pairwise(cu))
        and 0 <= ctx.num_decode_requests <= len(ctx.offsets)
        and ctx.num_decode_tokens == cu[ctx.num_decode_requests]
        and x.ndim == 3
        and x.shape[:2] == (1, cu[-1])
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    ):
        return False
    hidden = x.shape[-1]
    q_dim = inner.num_attention_heads * inner.head_dim
    kv_dim = inner.num_key_value_heads * inner.head_dim
    indexer = inner.indexer
    return (
        hidden > 0
        and inner.head_dim in (64, 128, 256)
        and inner.num_key_value_heads > 0
        and inner.num_attention_heads % inner.num_key_value_heads == 0
        and indexer.kv_heads == 1
        and indexer.compress_ratio > 0
        and indexer.block_topk > 0
        and _supports_projection(inner.q_proj, hidden, 2 * q_dim)
        and _supports_projection(inner.k_proj, hidden, kv_dim)
        and _supports_projection(inner.v_proj, hidden, kv_dim)
        and _supports_projection(
            indexer.index_qk_proj, hidden, (indexer.n_heads + 1) * indexer.head_dim
        )
        and _supports_projection(inner.o_proj, q_dim, hidden)
    )


def project_singletons(proj: nn.Module, x: mx.array) -> mx.array:
    """Try MLX QMM only for complete packed verification windows."""
    from vllm_metal.attention.impls.qwen4_verify_projection import packed_projection

    layer = proj.inner if type(proj) is _PrefillLinear else proj
    if type(layer) is nn.QuantizedLinear:
        result = packed_projection(layer, x)
        if result is not None:
            return result
        result = singleton_quantized_linear(layer, x)
        assert result is not None  # checked by _supports_projection
        return result
    rhs = mx.zeros(x.shape[:2], dtype=mx.uint32)
    return mx.gather_mm(
        mx.contiguous(x)[:, :, None, :], layer.weight.T[None], rhs_indices=rhs
    ).squeeze(2)


def project_cached_tails(
    proj: nn.Module, x: mx.array, ctx: PagedAttentionContext
) -> mx.array:
    """Join only padded prompt projections. Preserve each decode reduction."""
    cu = ctx.cu_seqlens
    assert cu is not None
    n = ctx.num_decode_requests
    inner = _unwrap_projection(proj)
    tail = x[:, cu[n] :]
    rows = tail.shape[1]

    def joined():
        if rows <= PREFILL_TILE_ROWS:
            return project_prefill_tile(tail, proj)[0]
        return _project_matrix(inner, tail)

    def separate():
        return mx.concatenate(
            [project_prefill_tile(x[:, lo:hi], proj)[0] for lo, hi in pairwise(cu[n:])],
            axis=1,
        )

    suffix = _tail_check(x.shape[-1], inner.weight.shape[0]).run(
        rows, joined, separate, phase="prefill"
    )
    if not n:
        return suffix
    prefix = [proj(x[:, i : i + 1]) for i in range(n)]
    return mx.concatenate([*prefix, suffix], axis=1)


def project_segments(
    proj: nn.Module, x: mx.array, ctx: PagedAttentionContext
) -> mx.array:
    """Verify uses singleton reductions at every depth, including for o_proj."""
    cu = ctx.cu_seqlens
    assert cu is not None
    n = ctx.num_decode_requests
    while n < len(ctx.offsets) and cu[n + 1] - cu[n] == 1:
        n += 1
    if n == len(ctx.offsets):
        return project_singletons(proj, x)
    parts = [project_singletons(proj, x[:, : cu[n]])]
    spans = cu[n:]
    # Wrapped long segments already use gather-QMM, whose K partitions
    # don't depend on M. Keep ordinary prefill matmuls at their original M.
    if type(proj) is _PrefillLinear and all(b - a >= 64 for a, b in pairwise(spans)):
        parts.append(_project_matrix(proj.inner, x[:, cu[n] :]))
    else:
        parts.extend(proj(x[:, lo:hi]) for lo, hi in pairwise(spans))
    return mx.concatenate(parts, axis=1)


@dataclass(frozen=True, slots=True)
class DecodeBatch:
    kv: QSAPageBatch
    raw: QSAPageBatch
    compressed: QSAPageBatch
    closing: list[int]
    pending: list[int]
    complete: list[int]
    lengths: list[int]


def plan_decode(
    inner: Qwen4ExpAttention, pool: QSAPagedLayerCache, ctx: PagedAttentionContext
) -> DecodeBatch | None:
    groups = ctx.kv_groups
    assert groups is not None
    views = pool.kv, pool.raw_keys, pool.compressed_keys
    indexer = inner.indexer
    ratio, topk = indexer.compress_ratio, indexer.block_topk
    shape, strides, _ = pool.kv.layout
    if (
        ctx.cu_seqlens != list(range(len(ctx.offsets) + 1))
        or any(not 0 <= view.group_index < len(groups) for view in views)
        or len(shape) != 4
        or groups[pool.kv.group_index].block_size != shape[1]
        or groups[pool.compressed_keys.group_index].block_size != shape[1]
        or groups[pool.raw_keys.group_index].block_size != ratio
        or any(
            view.layout[2] != mx.bfloat16 or view.layout[1][-1] != 1 for view in views
        )
        or shape[2:] != (inner.num_key_value_heads, 2 * inner.head_dim)
        or shape[1] % ratio
        or pool.raw_keys.layout[0][1:] != (ratio, indexer.head_dim)
        or pool.compressed_keys.layout[0][1:] != (shape[1] // ratio, indexer.head_dim)
    ):
        return None
    ends = [p + 1 for p in ctx.offsets]
    complete = [end // ratio for end in ends]
    if max(complete) > topk and not (
        envs.VLLM_METAL_QSA_PAGED_INDEX
        and envs.VLLM_METAL_QSA_BATCH_INDEX
        and (indexer.n_heads, indexer.head_dim) == (4, 128)
    ):
        return None
    closing = [i for i, end in enumerate(ends) if end % ratio == 0]
    pending = [i for i, end in enumerate(ends) if end % ratio]
    kv = pool.kv.batch_pages(
        groups[pool.kv.group_index].block_tables, ends, writing=list(range(len(ends)))
    )
    raw = pool.raw_keys.batch_pages(
        groups[pool.raw_keys.group_index].block_tables,
        [p % ratio + 1 for p in ctx.offsets],
        writing=pending,
    )
    compressed = pool.compressed_keys.batch_pages(
        groups[pool.compressed_keys.group_index].block_tables, complete, writing=closing
    )
    if kv is None or raw is None or compressed is None:
        return None
    lengths = [min(end // ratio, topk) * ratio + end % ratio for end in ends]
    return DecodeBatch(kv, raw, compressed, closing, pending, complete, lengths)


def update_index(
    indexer: Qwen4ExpQSAIndexer,
    pool: QSAPagedLayerCache,
    batch: DecodeBatch,
    projected: mx.array,
    positions: mx.array,
) -> mx.array:
    qk = projected.reshape(-1, indexer.n_heads + 1, indexer.head_dim)
    keys = qk[:, -1]
    ratio = indexer.compress_ratio
    if batch.closing:
        rows = mx.array(batch.closing, dtype=mx.int32)
        current = keys[rows, None, :]
        if ratio > 1:
            ids = mx.array(batch.raw.pages[batch.closing, 0])
            history = pool.raw_keys.read_pages(ids)[:, : ratio - 1]
            current = mx.concatenate((history, current), axis=1)
        mean = mx.mean(current.astype(mx.float32), axis=1).astype(keys.dtype)
        normalized = indexer.k_layernorm(mean)
        anchors = mx.take(positions, rows, axis=2) - (ratio - 1)
        rotated = indexer._apply_rope(normalized[None, None], anchors)[0, 0]
        pool.compressed_keys.write_batch(batch.compressed, rotated)
    # The reference leaves the ring untouched when a group closes.
    if batch.pending:
        pool.raw_keys.write_batch(
            batch.raw, keys[mx.array(batch.pending, dtype=mx.int32)]
        )
    return qk[:, : indexer.n_heads]


def decode_tokens(
    batch: DecodeBatch, blocks: mx.array | None, ratio: int
) -> tuple[mx.array, mx.array | None]:
    """Return logical KV rows in argpartition order, then the unfinished group."""
    width = max(batch.lengths)
    columns = mx.arange(width, dtype=mx.int32)[None]
    tokens = mx.broadcast_to(columns, (len(batch.lengths), width))
    if blocks is not None:
        complete = mx.array(batch.complete, dtype=mx.int32)[:, None]
        topk = blocks.shape[-1]
        lanes = mx.arange(ratio, dtype=mx.int32)
        picked = (blocks.reshape(-1, topk, 1) * ratio + lanes).reshape(-1, topk * ratio)
        if width > topk * ratio:
            tail = complete * ratio + mx.arange(width - topk * ratio, dtype=mx.int32)
            picked = mx.concatenate((picked, tail), axis=1)
        tokens = mx.where(complete > topk, picked, tokens)
    if min(batch.lengths) == width:
        return tokens, None
    valid = columns < mx.array(batch.lengths, dtype=mx.int32)[:, None]
    # Never read an unallocated page, even in masked columns.
    mask = mx.where(valid, 0.0, -mx.inf).astype(mx.bfloat16)
    return mx.where(valid, tokens, 0), mask[:, None, None, :]
