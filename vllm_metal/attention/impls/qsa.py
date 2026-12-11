# SPDX-License-Identifier: Apache-2.0
"""Qwen sparse attention over the scheduler's K/V and indexer pages."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpQSAIndexer
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import QSAPagedLayerCache
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.qsa_paged_scores import score_paged_index
from vllm_metal.attention.impls.qsa_prefill import try_grouped_qsa_prefill


def _positions(start: int, end: int) -> mx.array:
    # Text uses the same positions for each MRoPE axis.
    return mx.broadcast_to(
        mx.arange(start, end, dtype=mx.int32)[None, None], (3, 1, end - start)
    )


class QSAPagedAttentionWrapper(nn.Module):
    """Reuse the model projections with request-relative QSA page lookups."""

    def __init__(
        self, inner: Qwen4ExpAttention, layer_cache: QSAPagedLayerCache
    ) -> None:
        super().__init__()
        if inner.rotary_emb.dim > inner.indexer.head_dim:
            raise ValueError("QSA rotary dimensions must fit inside the indexer head")
        object.__setattr__(self, "_inner", inner)
        self.rebind_cache(layer_cache)

    def rebind_cache(self, layer_cache: QSAPagedLayerCache) -> None:
        object.__setattr__(self, "_layer_cache", layer_cache)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache=None,
        position_ids: mx.array | None = None,
        position_embeddings: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask, cache, position_ids, position_embeddings)
        if ctx.kv_groups is None or ctx.cu_seqlens is None:
            raise RuntimeError("Paged QSA requires grouped KV block tables")
        return mx.concatenate(
            [
                self._forward_row(x[:, lo:hi], ctx, row, past)
                for row, (lo, hi, past) in enumerate(
                    zip(
                        ctx.cu_seqlens[:-1],
                        ctx.cu_seqlens[1:],
                        ctx.offsets,
                        strict=True,
                    )
                )
            ],
            axis=1,
        )

    def _forward_row(
        self,
        x: mx.array,
        ctx: PagedAttentionContext,
        row: int,
        past: int,
    ) -> mx.array:
        inner: Qwen4ExpAttention = self._inner
        pool: QSAPagedLayerCache = self._layer_cache
        groups = ctx.kv_groups
        assert groups is not None
        kv_table = groups[pool.kv.group_index].block_tables[row]
        raw_table = groups[pool.raw_keys.group_index].block_tables[row]
        compressed_table = groups[pool.compressed_keys.group_index].block_tables[row]
        length = x.shape[1]
        end = past + length
        # M-RoPE rotates queries and keys. Page addresses and causal bounds
        # still count physical tokens, including all the image placeholders.
        positions = (
            ctx.segment_positions[row] if ctx.segment_positions is not None else None
        )
        group_positions = None
        if positions is None:
            positions = _positions(past, end)
        else:
            if ctx.qsa_group_positions is None:
                raise RuntimeError(
                    "Paged QSA requires M-RoPE compression group positions"
                )
            group_positions = ctx.qsa_group_positions[row]
        index_query = self._update_indexer(
            x, past, raw_table, compressed_table, group_positions
        )

        q, k, v, gate, _ = inner._prepare_projected_qkv(
            inner.q_proj(x),
            inner.k_proj(x),
            inner.v_proj(x),
            None,
            positions,
            None,
            None,
        )
        pool.kv.write(
            kv_table, past, mx.concatenate([k, v], axis=-1)[0].transpose(1, 0, 2)
        )

        indexer = inner.indexer
        ratio = indexer.compress_ratio
        complete = end // ratio
        # A chunk that straddles the budget must not switch its entire
        # dense prefix to the indexed kernel. At the first partial block the
        # selected complete blocks still cover the whole budget.
        decode = row < ctx.num_decode_requests and length == 1
        dense = min(length, max(0, indexer.block_topk * ratio - past))
        if decode and complete <= indexer.block_topk:
            dense = length
        selection = None
        if dense < length:
            query_ends = mx.arange(past + dense + 1, end + 1, dtype=mx.int32)[None]
            scores = None
            if (
                decode
                and envs.VLLM_METAL_QSA_PAGED_INDEX
                and ctx.num_decode_requests >= 2
                and ctx.num_decode_tokens == ctx.num_decode_requests == len(ctx.offsets)
                and ctx.segment_positions is None
                and complete > indexer.block_topk
                and index_query.shape == (1, 4, 128)
                and index_query.dtype == mx.bfloat16
                and mx.default_device() == mx.gpu
            ):
                bank = pool.compressed_keys.index_prefix_view(
                    compressed_table, complete
                )
                if bank is not None:
                    query = indexer.q_layernorm(index_query).transpose(1, 0, 2)[None]
                    query = indexer._apply_rope(query, positions)
                    scores = score_paged_index(query, *bank, complete)
            if scores is None:
                keys = pool.compressed_keys.read_prefix(compressed_table, complete)
                selection = _select_blocks(
                    indexer,
                    index_query[dense:],
                    keys,
                    positions[..., dense:],
                    query_ends,
                    key_len=end,
                )
            else:
                selection = _pick_blocks(indexer, scores, query_ends, key_len=end)

        if selection is not None and decode:
            # Every block picked for the single query is valid. Read just those
            # K/V rows and the causal tail of the unfinished compression group.
            block_tokens = selection.selected_blocks.reshape(-1, 1) * ratio
            picked = (block_tokens + mx.arange(ratio, dtype=mx.int32)).reshape(-1)
            tail = mx.arange(complete * ratio, end, dtype=mx.int32)
            packed = pool.kv.read(kv_table, mx.concatenate([picked, tail]))
        else:
            packed = pool.kv.read_prefix(kv_table, end)

        k, v = mx.split(packed.astype(q.dtype).transpose(1, 0, 2)[None], 2, axis=-1)
        if decode:
            output = mx.fast.scaled_dot_product_attention(q, k, v, scale=inner.scale)
        else:
            parts = []
            if dense:
                parts.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, :dense],
                        k[:, :, : past + dense],
                        v[:, :, : past + dense],
                        scale=inner.scale,
                        mask="causal",
                    )
                )
            if selection is not None:
                sparse_queries = q[:, :, dense:]
                sparse = try_grouped_qsa_prefill(
                    sparse_queries,
                    k,
                    v,
                    selection.selected_blocks,
                    selection.query_ends,
                    scale=inner.scale,
                    block_size=ratio,
                )
                if sparse is None:
                    sparse = dispatch_qsa_attention(
                        sparse_queries,
                        k,
                        v,
                        selection.selected_blocks,
                        selection.query_ends,
                        cache=None,
                        scale=inner.scale,
                        block_size=ratio,
                        causal=True,
                        mask=None,
                        mask_factory=lambda: indexer.build_mask(selection),
                        allow_sparse_decode=True,
                    )
                parts.append(sparse)
            output = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(1, length, -1)
        return inner.o_proj(output * mx.sigmoid(gate))

    def _update_indexer(
        self,
        x: mx.array,
        past: int,
        raw_table: list[int],
        compressed_table: list[int],
        group_positions: mx.array | None,
    ) -> mx.array:
        pool: QSAPagedLayerCache = self._layer_cache
        indexer: Qwen4ExpQSAIndexer = self._inner.indexer
        ratio = indexer.compress_ratio
        projected = indexer.index_qk_proj(x).reshape(
            x.shape[1], indexer.n_heads + 1, indexer.head_dim
        )
        query, raw_keys = projected[:, : indexer.n_heads], projected[:, indexer.n_heads]
        first = past // ratio
        if tail_length := past % ratio:
            tail = pool.raw_keys.read_prefix(raw_table, tail_length).astype(
                raw_keys.dtype
            )
            raw_keys = mx.concatenate([tail, raw_keys], axis=0)

        complete = raw_keys.shape[0] // ratio
        stop = complete * ratio
        if complete:
            grouped = raw_keys[:stop].reshape(complete, ratio, indexer.head_dim)
            mean = mx.mean(grouped.astype(mx.float32), axis=1).astype(raw_keys.dtype)
            normalized = indexer.k_layernorm(mean)
            if group_positions is None:
                group_positions = _positions(first, first + complete) * ratio
            rotated = indexer._apply_rope(normalized[None, None], group_positions)[0, 0]
            pool.compressed_keys.write(compressed_table, first, rotated)
        pool.raw_keys.write(raw_table, 0, raw_keys[stop:])
        return query


def _select_blocks(
    indexer: Qwen4ExpQSAIndexer,
    query: mx.array,
    keys: mx.array,
    positions: mx.array,
    query_ends: mx.array,
    *,
    key_len: int,
) -> SimpleNamespace:
    query = indexer.q_layernorm(query).transpose(1, 0, 2)[None]
    query = indexer._apply_rope(query, positions)
    scores = query.astype(mx.float32) @ keys.astype(mx.float32).T
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(indexer.head_dim)
    return _pick_blocks(indexer, scores, query_ends, key_len=key_len)


def _pick_blocks(indexer, scores, query_ends, *, key_len):
    complete_counts = query_ends // indexer.compress_ratio
    valid = mx.arange(scores.shape[-1], dtype=mx.int32) < complete_counts[..., None]
    scores = mx.where(valid, scores, -mx.inf)
    topk = indexer.block_topk
    selected = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32)
    return SimpleNamespace(
        selected_blocks=mx.where(selected < complete_counts[..., None], selected, -1),
        query_ends=query_ends,
        complete_counts=complete_counts,
        left_padding=mx.zeros((1,), dtype=mx.int32),
        key_len=key_len,
    )
