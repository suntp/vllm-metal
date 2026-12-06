# SPDX-License-Identifier: Apache-2.0
"""Qwen sparse attention over the scheduler's K/V and indexer pages."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpQSAIndexer
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention
from mlx_vlm.speculative.ops.linear import (
    _target_verify_linear,
    _target_verify_linears,
)

from vllm_metal.attention.caches.qsa import QSAPagedLayerCache, QSAPageView
from vllm_metal.attention.context import PagedKVGroupContext, get_context


def _positions(start: int, end: int) -> mx.array:
    # Text uses the same positions for each MRoPE axis.
    return mx.broadcast_to(
        mx.arange(start, end, dtype=mx.int32)[None, None], (3, 1, end - start)
    )


def _read_selected_kv(
    view: QSAPageView,
    table: list[int],
    blocks: mx.array,
    ratio: int,
    end: int,
) -> mx.array:
    block_tokens = blocks.reshape(-1, 1) * ratio
    picked = (block_tokens + mx.arange(ratio, dtype=mx.int32)).reshape(-1)
    tail = mx.arange((end // ratio) * ratio, end, dtype=mx.int32)
    return view.read(table, mx.concatenate([picked, tail]))


def _attention_kv(packed: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    keys, values = mx.split(packed.astype(dtype).transpose(1, 0, 2)[None], 2, axis=-1)
    return keys, values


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
                self._forward_span(
                    x[:, lo:hi],
                    ctx.kv_groups,
                    row,
                    past,
                    decode=row < ctx.num_decode_requests,
                )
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

    def _forward_span(
        self,
        x: mx.array,
        groups: tuple[PagedKVGroupContext, ...],
        row: int,
        past: int,
        *,
        decode: bool,
    ) -> mx.array:
        if decode and x.shape[1] > 1:
            indexer = self._inner.indexer
            sparse_start = (indexer.block_topk + 1) * indexer.compress_ratio
            if past + 1 >= sparse_start:
                return self._forward_row(x, groups, row, past, sparse_verify=True)
            # Preserve sequential reductions in dense spans and at the
            # dense-to-sparse transition.
            return mx.concatenate(
                [
                    self._forward_row(x[:, i : i + 1], groups, row, past + i)
                    for i in range(x.shape[1])
                ],
                axis=1,
            )
        return self._forward_row(x, groups, row, past)

    def _forward_row(
        self,
        x: mx.array,
        groups: tuple[PagedKVGroupContext, ...],
        row: int,
        past: int,
        *,
        sparse_verify: bool = False,
    ) -> mx.array:
        inner: Qwen4ExpAttention = self._inner
        pool: QSAPagedLayerCache = self._layer_cache
        kv_table = groups[pool.kv.group_index].block_tables[row]
        raw_table = groups[pool.raw_keys.group_index].block_tables[row]
        compressed_table = groups[pool.compressed_keys.group_index].block_tables[row]
        length = x.shape[1]
        end = past + length
        positions = _positions(past, end)
        indexer = inner.indexer
        if sparse_verify:
            index_qk, q_proj, k_proj, v_proj = _target_verify_linears(
                (indexer.index_qk_proj, inner.q_proj, inner.k_proj, inner.v_proj), x
            )
        else:
            index_qk = indexer.index_qk_proj(x)
            q_proj, k_proj, v_proj = inner.q_proj(x), inner.k_proj(x), inner.v_proj(x)
        index_query = self._update_indexer(index_qk, past, raw_table, compressed_table)

        q, k, v, gate, _ = inner._prepare_projected_qkv(
            q_proj,
            k_proj,
            v_proj,
            None,
            positions,
            None,
            None,
        )
        pool.kv.write(
            kv_table, past, mx.concatenate([k, v], axis=-1)[0].transpose(1, 0, 2)
        )

        ratio = indexer.compress_ratio
        complete = end // ratio
        if sparse_verify:
            keys = pool.compressed_keys.read_prefix(compressed_table, complete)
            output = self._attend_sparse_span(
                q, index_query, keys, positions, kv_table, past
            )
            output = output.transpose(0, 2, 1, 3).reshape(1, length, -1)
            return _target_verify_linear(inner.o_proj, output * mx.sigmoid(gate))

        selection = None
        if complete > indexer.block_topk:
            keys = pool.compressed_keys.read_prefix(compressed_table, complete)
            query_ends = mx.arange(past + 1, end + 1, dtype=mx.int32)[None]
            selection = _select_blocks(
                indexer, index_query, keys, positions, query_ends, key_len=end
            )

        if selection is not None and length == 1:
            # Every block picked for the single query is valid. Read just those
            # K/V rows and the causal tail of the unfinished compression group.
            packed = _read_selected_kv(
                pool.kv, kv_table, selection.selected_blocks, ratio, end
            )
        else:
            packed = pool.kv.read_prefix(kv_table, end)

        k, v = _attention_kv(packed, q.dtype)
        if selection is None or length == 1:
            output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=inner.scale, mask="causal" if length > 1 else None
            )
        else:
            output = dispatch_qsa_attention(
                q,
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
            )
        output = output.transpose(0, 2, 1, 3).reshape(1, length, -1)
        return inner.o_proj(output * mx.sigmoid(gate))

    def _attend_sparse_span(
        self,
        q: mx.array,
        index_query: mx.array,
        keys: mx.array,
        positions: mx.array,
        kv_table: list[int],
        past: int,
    ) -> mx.array:
        inner = self._inner
        indexer = inner.indexer
        ratio = indexer.compress_ratio
        outputs = []
        start = 0
        while start < q.shape[2]:
            complete = (past + start + 1) // ratio
            stop = min(q.shape[2], (complete + 1) * ratio - past - 1)
            row_positions = positions[..., start:stop]
            # Rows in this run see the same completed groups. Score them in
            # one batch of single-query products with the same key dimension.
            selection = _select_blocks(
                indexer,
                index_query[start:stop],
                keys[:complete],
                row_positions,
                row_positions[0] + 1,
                key_len=past + stop,
                batch_single_queries=True,
            )
            for offset in range(start, stop):
                end = past + offset + 1
                blocks = selection.selected_blocks[:, offset - start]
                packed = _read_selected_kv(
                    self._layer_cache.kv, kv_table, blocks, ratio, end
                )
                k, v = _attention_kv(packed, q.dtype)
                outputs.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, offset : offset + 1], k, v, scale=inner.scale
                    )
                )
            start = stop
        return mx.concatenate(outputs, axis=2)

    def _update_indexer(
        self,
        projected: mx.array,
        past: int,
        raw_table: list[int],
        compressed_table: list[int],
    ) -> mx.array:
        pool: QSAPagedLayerCache = self._layer_cache
        indexer: Qwen4ExpQSAIndexer = self._inner.indexer
        ratio = indexer.compress_ratio
        projected = projected.reshape(
            projected.shape[1], indexer.n_heads + 1, indexer.head_dim
        )
        query, raw_keys = projected[:, : indexer.n_heads], projected[:, indexer.n_heads]
        first, tail_length = divmod(past, ratio)
        complete = (tail_length + raw_keys.shape[0]) // ratio
        if complete:
            keys_for_compression = raw_keys
            if tail_length:
                tail_positions = mx.arange(past - tail_length, past, dtype=mx.int32)
                tail = pool.raw_keys.read(raw_table, tail_positions).astype(
                    raw_keys.dtype
                )
                keys_for_compression = mx.concatenate([tail, raw_keys], axis=0)
            stop = complete * ratio
            grouped = keys_for_compression[:stop].reshape(
                complete, ratio, indexer.head_dim
            )
            mean = mx.mean(grouped.astype(mx.float32), axis=1).astype(raw_keys.dtype)
            normalized = indexer.k_layernorm(mean)
            starts = _positions(first, first + complete) * ratio
            rotated = indexer._apply_rope(normalized[None, None], starts)[0, 0]
            pool.compressed_keys.write(compressed_table, first, rotated)
            if tail_length:
                # A long prefill can overwrite the raw ring while the
                # compressed-key write still needs its old open group.
                raw_keys = mx.depends(raw_keys, [rotated])
        # A partial accept can move the next offset back into a group this
        # forward just completed. Preserve its raw rows until then.
        pool.raw_keys.write(raw_table, past, raw_keys)
        return query


def _select_blocks(
    indexer: Qwen4ExpQSAIndexer,
    query: mx.array,
    keys: mx.array,
    positions: mx.array,
    query_ends: mx.array,
    *,
    key_len: int,
    batch_single_queries: bool = False,
) -> SimpleNamespace:
    query = indexer.q_layernorm(query).transpose(1, 0, 2)[None]
    query = indexer._apply_rope(query, positions)
    if batch_single_queries:
        # Move token rows to a batch axis so each product uses the decode
        # matvec instead of switching to a multi-row matrix multiply.
        query = query.swapaxes(0, 2)
    scores = query.astype(mx.float32) @ keys.astype(mx.float32).T
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(indexer.head_dim)
    if batch_single_queries:
        scores = scores.swapaxes(0, 1)
    complete_counts = query_ends // indexer.compress_ratio
    valid = mx.arange(keys.shape[0], dtype=mx.int32) < complete_counts[..., None]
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
