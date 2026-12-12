# SPDX-License-Identifier: Apache-2.0
"""Qwen sparse attention over the scheduler's K/V and indexer pages."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpQSAIndexer
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import QSAPagedLayerCache, QSARawVerifyTail
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.qsa_decode_pairs import run_paged_head_pairs
from vllm_metal.attention.impls.qsa_nax import try_qsa_nax_prefill
from vllm_metal.attention.impls.qsa_paged_scores import (
    score_paged_index,
    score_paged_index_batch,
)
from vllm_metal.attention.impls.qsa_prefill import try_grouped_qsa_prefill
from vllm_metal.attention.impls.qsa_prefill_scores import (
    MAX_SCORE_ROWS,
    MIN_SCORE_ROWS,
    try_qsa_nax_index_scores,
)
from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk
from vllm_metal.attention.impls.qsa_qk import try_prefill_qk
from vllm_metal.attention.impls.qwen4_prefill import (
    project_prefill_tile,
    supports_qsa_tail,
)

logger = init_logger(__name__)


def _positions(start: int, end: int) -> mx.array:
    # Text uses the same positions for each MRoPE axis.
    return mx.broadcast_to(
        mx.arange(start, end, dtype=mx.int32)[None, None], (3, 1, end - start)
    )


@dataclass(frozen=True, slots=True)
class _SparseDecodeRow:
    query: mx.array
    gate: mx.array
    table: list[int]
    tokens: mx.array


def _verify_singleton_projection(linear, x: mx.array) -> mx.array:
    return mx.concatenate(
        [linear(mx.contiguous(x[:, j : j + 1])) for j in range(x.shape[1])],
        axis=1,
    )


def _dense_prefix_length(
    past: int, length: int, ratio: int, topk: int, *, decode: bool
) -> int:
    # A decode query remains dense through the unfinished compression group.
    # Verification packs successive decode positions, not a prefill chunk.
    last_dense_end = (topk + 1) * ratio - 1 if decode else topk * ratio
    return min(length, max(0, last_dense_end - past))


def _share_verify_scores(
    ctx: PagedAttentionContext, indexer: Qwen4ExpQSAIndexer, query: mx.array, past: int
) -> bool:
    # The cold 2K crossover is too small to justify sharing. At 8K the
    # index holds 2048 complete keys for the tested four-token compression.
    return (
        past >= 8192
        and ctx.num_decode_requests == len(ctx.offsets) == 1
        and ctx.cu_seqlens == [0, 3]
        and (indexer.compress_ratio, indexer.block_topk) == (4, 512)
        and query.shape == (3, 4, 128)
        and query.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


def _verify_score_end(
    past: int, start: int, length: int, ratio: int, *, share: bool
) -> int:
    """End a sparse score span before the next compressed key becomes visible."""
    if not share:
        return start + 1
    complete = (past + start + 1) // ratio
    return min(length, (complete + 1) * ratio - past - 1)


def _rotate_index_rows(
    indexer, queries: list[mx.array], pasts: list[int]
) -> list[mx.array]:
    return [
        indexer._apply_rope(
            indexer.q_layernorm(q).transpose(1, 0, 2)[None], _positions(p, p + 1)
        )
        for q, p in zip(queries, pasts, strict=True)
    ]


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
        if self._pairs_enabled(ctx, x):
            if ctx.verify_window_q == 1:
                return self._forward_paired_decode(ctx, x)
            return self._forward_paired_verify(ctx, x)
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

    def _pairs_enabled(self, ctx: PagedAttentionContext, x: mx.array) -> bool:
        width = ctx.verify_window_q
        if not (
            envs.VLLM_METAL_QSA_PAIRED_ATTN
            and mx.default_device() == mx.gpu
            and x.dtype == mx.bfloat16
            and ctx.segment_positions is None
            and width in (1, 2)
            and ctx.num_decode_requests == len(ctx.offsets) == 4
            and ctx.num_decode_tokens == x.shape[1] == 4 * width
            and ctx.cu_seqlens == list(range(0, 4 * width + 1, width))
            and min(ctx.offsets) + 1 >= 2052
        ):
            return False
        inner = self._inner
        shape, strides, dtype = self._layer_cache.kv.layout
        return (
            (inner.num_attention_heads, inner.num_key_value_heads, inner.head_dim)
            == (16, 2, 256)
            and inner.indexer.compress_ratio == 4
            and inner.indexer.block_topk == 512
            and shape[2:] == (2, 512)
            and strides[-1] == 1
            and dtype == x.dtype
        )

    def _prepare_batched_index(
        self, ctx: PagedAttentionContext, x: mx.array
    ) -> tuple[list[mx.array], mx.array | None] | None:
        """Under the pure four-row text route, finish all index writes before reading."""
        if not (envs.VLLM_METAL_QSA_BATCH_INDEX and envs.VLLM_METAL_QSA_PAGED_INDEX):
            return None
        indexer = self._inner.indexer
        if (indexer.n_heads, indexer.head_dim) != (4, 128):
            return None
        ends = [past + 1 for past in ctx.offsets]
        complete = ends[0] // indexer.compress_ratio
        if any(end // indexer.compress_ratio != complete for end in ends):
            return None
        groups = ctx.kv_groups
        assert groups is not None
        pool = self._layer_cache
        group = groups[pool.compressed_keys.group_index]
        raw = groups[pool.raw_keys.group_index]
        queries = [
            self._update_indexer(
                x[:, row : row + 1],
                past,
                raw.block_tables[row],
                group.block_tables[row],
                None,
            )
            for row, past in enumerate(ctx.offsets)
        ]
        if any(q.dtype != mx.bfloat16 or q.shape != (1, 4, 128) for q in queries):
            return queries, None
        bank = pool.compressed_keys.index_batch_prefix_view(
            group.block_tables, complete
        )
        if bank is None:
            return queries, None
        rotated = _rotate_index_rows(indexer, queries, ctx.offsets)
        scores = score_paged_index_batch(
            mx.concatenate(rotated, axis=0), *bank, [complete] * 4
        )
        return queries, _index_topk(scores, indexer.block_topk)

    def _forward_paired_decode(
        self, ctx: PagedAttentionContext, x: mx.array
    ) -> mx.array:
        deferred: list[_SparseDecodeRow] = []
        batch_index = self._prepare_batched_index(ctx, x)
        for row, past in enumerate(ctx.offsets):
            self._forward_row(
                x[:, row : row + 1],
                ctx,
                row,
                past,
                deferred=deferred,
                batch_index=batch_index,
            )
        return self._finish_paired_rows(deferred, ctx.offsets)

    def _forward_paired_verify(
        self, ctx: PagedAttentionContext, x: mx.array
    ) -> mx.array:
        pool = self._layer_cache
        assert ctx.kv_groups is not None
        compressed = ctx.kv_groups[pool.compressed_keys.group_index].block_tables
        raw = ctx.kv_groups[pool.raw_keys.group_index].block_tables
        parts = [x[:, row * 2 : row * 2 + 2] for row in range(4)]
        queries = [
            self._update_indexer(
                part, past, raw[row], compressed[row], None, verify_row=row
            )
            for row, (part, past) in enumerate(zip(parts, ctx.offsets, strict=True))
        ]
        picks_by_depth = [
            self._verify_index_picks(
                ctx,
                [q[d : d + 1] for q in queries],
                [p + d for p in ctx.offsets],
                compressed,
            )
            for d in range(2)
        ]
        deferred: list[list[_SparseDecodeRow]] = [[], []]
        for row, (part, past) in enumerate(zip(parts, ctx.offsets, strict=True)):
            self._forward_row(
                part,
                ctx,
                row,
                past,
                verify_index_query=queries[row],
                verify_blocks=[picks[row] for picks in picks_by_depth],
                verify_deferred=deferred,
            )
        outputs = [
            self._finish_paired_rows(rows, [p + d for p in ctx.offsets], verify=True)
            for d, rows in enumerate(deferred)
        ]
        # Convert the per-depth results back to packed request order.
        return mx.stack(outputs, axis=2).flatten(1, 2)

    def _verify_index_picks(
        self,
        ctx: PagedAttentionContext,
        queries: list[mx.array],
        pasts: list[int],
        compressed: list[list[int]],
    ) -> list[mx.array]:
        pool = self._layer_cache
        indexer = self._inner.indexer
        completes = [(p + 1) // indexer.compress_ratio for p in pasts]
        eligible = envs.VLLM_METAL_QSA_PAGED_INDEX and all(
            q.dtype == mx.bfloat16 and q.shape == (1, 4, 128) for q in queries
        )
        if eligible and envs.VLLM_METAL_QSA_BATCH_INDEX and len(set(completes)) == 1:
            bank = pool.compressed_keys.index_batch_prefix_view(
                compressed, completes[0]
            )
            if bank is not None:
                rotated = _rotate_index_rows(indexer, queries, pasts)
                scores = score_paged_index_batch(
                    mx.concatenate(rotated, axis=0), *bank, completes
                )
                result = _index_topk(scores, indexer.block_topk)
                return [result[i : i + 1] for i in range(4)]

        picks = []
        for q, p, c, table in zip(queries, pasts, completes, compressed, strict=True):
            pos = _positions(p, p + 1)
            scores = self._paged_decode_scores(ctx, table, q, pos, c)
            end = mx.array([[p + 1]], dtype=mx.int32)
            if scores is None:
                keys = pool.compressed_keys.read_prefix(table, c)
                selection = _select_blocks(indexer, q, keys, pos, end, key_len=p + 1)
            else:
                selection = _pick_blocks(indexer, scores, end, key_len=p + 1)
            picks.append(selection.selected_blocks)
        return picks

    def _finish_paired_rows(
        self,
        deferred: list[_SparseDecodeRow],
        pasts: list[int],
        *,
        verify: bool = False,
    ) -> mx.array:
        assert len(deferred) == 4
        kv = self._layer_cache.kv
        shape, _, _ = kv.layout
        used = [(p // shape[1]) + 1 for p in pasts]
        tables = [r.table[:n] for r, n in zip(deferred, used, strict=True)]
        lengths = [r.tokens.size for r in deferred]
        width = max(lengths)
        if all(len(table) == n for table, n in zip(tables, used, strict=True)):
            first, last = min(map(min, tables)), max(map(max, tables))
            if 0 <= first <= last < shape[0]:
                table_width = max(used)
                page_ids = mx.array(
                    [
                        [page - first for page in table]
                        + [-1] * (table_width - len(table))
                        for table in tables
                    ],
                    dtype=mx.int32,
                )
                picks = mx.stack(
                    [mx.pad(r.tokens, [(0, width - r.tokens.size)]) for r in deferred]
                )
                output = run_paged_head_pairs(
                    mx.concatenate([r.query for r in deferred], axis=0),
                    kv.read_bank(first, last + 1),
                    picks,
                    lengths,
                    page_ids,
                    self._inner.scale,
                )
                if output is not None:
                    if verify:
                        logger.info_once("Qwen4 C4 MTP native paired QSA active")
                    return mx.concatenate(
                        [
                            self._project_decode(output[i : i + 1], r.gate)
                            for i, r in enumerate(deferred)
                        ],
                        axis=1,
                    )
        return mx.concatenate([self._gather_decode(r) for r in deferred], axis=1)

    def _project_decode(self, output: mx.array, gate: mx.array) -> mx.array:
        output = output.transpose(0, 2, 1, 3).reshape(gate.shape)
        return self._inner.o_proj(output * mx.sigmoid(gate))

    def _gather_decode(self, row: _SparseDecodeRow) -> mx.array:
        packed = self._layer_cache.kv.read(row.table, row.tokens)
        keys, values = mx.split(
            packed.astype(row.query.dtype).transpose(1, 0, 2)[None], 2, axis=-1
        )
        output = mx.fast.scaled_dot_product_attention(
            row.query, keys, values, scale=self._inner.scale
        )
        return self._project_decode(output, row.gate)

    def _paged_decode_scores(
        self,
        ctx: PagedAttentionContext,
        table: list[int],
        query: mx.array,
        positions: mx.array,
        complete: int,
    ) -> mx.array | None:
        """Use the same paged reduction for one visible query at each depth."""
        indexer = self._inner.indexer
        if not (
            envs.VLLM_METAL_QSA_PAGED_INDEX
            and 2 <= ctx.num_decode_requests == len(ctx.offsets)
            and ctx.segment_positions is None
            and complete > indexer.block_topk
            and query.shape == (1, 4, 128)
            and query.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            return None
        bank = self._layer_cache.compressed_keys.index_prefix_view(table, complete)
        if bank is None:
            return None
        normalized = indexer.q_layernorm(query).transpose(1, 0, 2)[None]
        rotated = indexer._apply_rope(normalized, positions)
        return score_paged_index(rotated, *bank, complete)

    def _forward_row(
        self,
        x: mx.array,
        ctx: PagedAttentionContext,
        row: int,
        past: int,
        *,
        deferred: list[_SparseDecodeRow] | None = None,
        batch_index: tuple[list[mx.array], mx.array | None] | None = None,
        verify_index_query: mx.array | None = None,
        verify_blocks: list[mx.array] | None = None,
        verify_deferred: list[list[_SparseDecodeRow]] | None = None,
    ) -> mx.array | None:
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
        # Keep short continuations on the long prompt's Q8 matrix reductions.
        # Position math and all cache writes still use the real segment length.
        short_prefill = (
            row >= ctx.num_decode_requests
            and 0 < length <= 32
            and past >= 2048
            and ctx.num_decode_tokens == ctx.num_decode_requests
            and ctx.segment_positions is None
            and not ctx.all_rows_consumed
            and x.dtype == mx.bfloat16
            and x.shape[-1] == 2048
            and not inner.training
            and supports_qsa_tail(inner)
        )
        index_projection = None
        tail_qkv = None
        if short_prefill:
            *tail_qkv, index_projection = project_prefill_tile(
                x, inner.q_proj, inner.k_proj, inner.v_proj, inner.indexer.index_qk_proj
            )
        index_query = verify_index_query
        if index_query is None:
            index_query = (
                self._update_indexer(
                    x,
                    past,
                    raw_table,
                    compressed_table,
                    group_positions,
                    projected=index_projection,
                    verify_row=row
                    if row < ctx.num_decode_requests and length > 1
                    else None,
                )
                if batch_index is None
                else batch_index[0][row]
            )

        verify = row < ctx.num_decode_requests and length > 1
        if verify:
            query, key, value = (
                _verify_singleton_projection(linear, x)
                for linear in (inner.q_proj, inner.k_proj, inner.v_proj)
            )
        elif tail_qkv is not None:
            query, key, value = tail_qkv
        else:
            query, key, value = inner.q_proj(x), inner.k_proj(x), inner.v_proj(x)
        prepared = None
        if (
            length >= 2048
            and end <= 32768
            and ctx.segment_positions is None
            and row >= ctx.num_decode_requests
            and ctx.num_decode_tokens == ctx.num_decode_requests
            and not ctx.all_rows_consumed
            and value.shape == key.shape
            and value.dtype == key.dtype
        ):
            prepared = try_prefill_qk(inner, query, key, positions)
        if prepared is None:
            q, k, v, gate, _ = inner._prepare_projected_qkv(
                query, key, value, None, positions, None, None
            )
        else:
            q, k = prepared
            v = value.reshape(1, length, 2, 256).transpose(0, 2, 1, 3)
            gate = query.reshape(1, length, 16, 2, 256)[:, :, :, 1].reshape(
                1, length, -1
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
        decode_segment = row < ctx.num_decode_requests
        decode = decode_segment and length == 1
        dense = _dense_prefix_length(
            past, length, ratio, indexer.block_topk, decode=decode_segment
        )
        if verify and ctx.segment_positions is None:
            # Only queries seeing exactly the same completed index groups may
            # share a score bank. Their visible KV tails remain row-specific.
            group_picks = None
            group_start = dense
            group_end = dense
            share = _share_verify_scores(ctx, indexer, index_query, past)
            pieces = []
            for j in range(length):
                qj, gate_j = q[:, :, j : j + 1], gate[:, j : j + 1]
                visible = past + j + 1
                if j < dense:
                    packed = pool.kv.read_prefix(kv_table, visible)
                    kj, vj = mx.split(
                        packed.astype(qj.dtype).transpose(1, 0, 2)[None], 2, axis=-1
                    )
                    output = mx.fast.scaled_dot_product_attention(
                        qj, kj, vj, scale=inner.scale
                    )
                    pieces.append(self._project_decode(output, gate_j))
                    continue
                groups_j = visible // ratio
                if verify_blocks is not None:
                    blocks = verify_blocks[j]
                else:
                    if j == group_end:
                        group_start = j
                        group_end = _verify_score_end(
                            past, j, length, ratio, share=share
                        )
                        batched = group_end > j + 1
                        if batched:
                            logger.info_once("Qwen4 MTP shared index spans active")
                        queries = index_query[j:group_end]
                        pos = positions[..., j:group_end]
                        ends = (
                            mx.arange(visible, past + group_end + 1, dtype=mx.int32)[
                                None
                            ]
                            if batched
                            else mx.array([[visible]], dtype=mx.int32)
                        )
                        # Never score against a group closed by a later draft.
                        paged = (
                            self._paged_decode_scores(
                                ctx, compressed_table, queries, pos, groups_j
                            )
                            if ctx.num_decode_requests > 1
                            else None
                        )
                        if paged is not None:
                            logger.info_once(
                                "Qwen4 multi-request verify paged index active"
                            )
                            group_picks = _pick_blocks(
                                indexer, paged, ends, key_len=visible
                            ).selected_blocks
                        else:
                            keys_j = pool.compressed_keys.read_prefix(
                                compressed_table, groups_j
                            )
                            group_picks = _select_blocks(
                                indexer,
                                queries,
                                keys_j,
                                pos,
                                ends,
                                key_len=past + group_end,
                                batch_single_queries=batched,
                            ).selected_blocks
                    assert group_picks is not None
                    offset = j - group_start
                    blocks = (
                        group_picks
                        if group_end == group_start + 1
                        else group_picks[:, offset : offset + 1]
                    )
                begins = blocks.reshape(-1, 1) * ratio
                picked = (begins + mx.arange(ratio, dtype=mx.int32)).reshape(-1)
                tail = mx.arange(groups_j * ratio, visible, dtype=mx.int32)
                sparse_row = _SparseDecodeRow(
                    qj, gate_j, kv_table, mx.concatenate([picked, tail])
                )
                if verify_deferred is None:
                    pieces.append(self._gather_decode(sparse_row))
                else:
                    verify_deferred[j].append(sparse_row)
            return mx.concatenate(pieces, axis=1) if verify_deferred is None else None
        # K/V and both index-cache writes above always cover the entire input.
        # Earlier layers continue to consume every query. The final layer needs
        # only the sampling tile; pad before o_proj to preserve its reduction.
        tail_only = (
            0 < ctx.qwen4_final_tail_rows <= length - dense
            and getattr(inner, "_sampled_prefill_tail", False)
            and not inner.training
            and ctx.cu_seqlens == [0, length]
            and x.dtype == mx.bfloat16
        )
        sparse_start = length - ctx.qwen4_final_tail_rows if tail_only else dense
        selection = None
        if sparse_start < length:
            query_ends = mx.arange(past + sparse_start + 1, end + 1, dtype=mx.int32)[
                None
            ]
            scores = None
            precomputed = batch_index[1] if batch_index is not None else None
            if precomputed is not None:
                selection = _make_selection(
                    precomputed[row : row + 1], query_ends, query_ends // ratio, end
                )
            else:
                if decode and ctx.num_decode_tokens == ctx.num_decode_requests:
                    scores = self._paged_decode_scores(
                        ctx, compressed_table, index_query, positions, complete
                    )
                if scores is None:
                    keys = pool.compressed_keys.read_prefix(compressed_table, complete)
                    selection = _select_blocks(
                        indexer,
                        index_query[sparse_start:],
                        keys,
                        positions[..., sparse_start:],
                        query_ends,
                        key_len=end,
                        offset=(
                            past + sparse_start
                            if not decode
                            and ctx.segment_positions is None
                            and ctx.verify_window_q == 1
                            and not ctx.all_rows_consumed
                            else None
                        ),
                    )
                else:
                    selection = _pick_blocks(indexer, scores, query_ends, key_len=end)

        if selection is not None and decode:
            # Every block picked for the single query is valid. Read just those
            # K/V rows and the causal tail of the unfinished compression group.
            block_tokens = selection.selected_blocks.reshape(-1, 1) * ratio
            picked = (block_tokens + mx.arange(ratio, dtype=mx.int32)).reshape(-1)
            tail = mx.arange(complete * ratio, end, dtype=mx.int32)
            selected = _SparseDecodeRow(
                q, gate, kv_table, mx.concatenate([picked, tail])
            )
            if deferred is not None:
                deferred.append(selected)
                return None
            return self._gather_decode(selected)

        packed = pool.kv.read_prefix(kv_table, end)

        k, v = mx.split(packed.astype(q.dtype).transpose(1, 0, 2)[None], 2, axis=-1)
        if decode:
            output = mx.fast.scaled_dot_product_attention(q, k, v, scale=inner.scale)
        else:
            parts = []
            if dense and not tail_only:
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
                sparse_queries = q[:, :, sparse_start:]
                sparse = try_qsa_nax_prefill(
                    sparse_queries,
                    k,
                    v,
                    selection.selected_blocks,
                    q_offset=past + sparse_start,
                    scale=inner.scale,
                    block_size=ratio,
                    indices_in_position_order=selection.in_position_order,
                )
                if sparse is None:
                    sparse = try_grouped_qsa_prefill(
                        sparse_queries,
                        k,
                        v,
                        selection.selected_blocks,
                        selection.query_ends,
                        scale=inner.scale,
                        block_size=ratio,
                        indices_in_position_order=selection.in_position_order,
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
        if tail_only:
            output = mx.pad(output, [(0, 0), (0, 0), (sparse_start, 0), (0, 0)])
        output = output.transpose(0, 2, 1, 3).reshape(1, length, -1)
        gated = output * mx.sigmoid(gate)
        if short_prefill:
            return project_prefill_tile(gated, inner.o_proj)[0]
        return inner.o_proj(gated)

    def _update_indexer(
        self,
        x: mx.array,
        past: int,
        raw_table: list[int],
        compressed_table: list[int],
        group_positions: mx.array | None,
        *,
        verify_row: int | None = None,
        projected: mx.array | None = None,
    ) -> mx.array:
        pool: QSAPagedLayerCache = self._layer_cache
        indexer: Qwen4ExpQSAIndexer = self._inner.indexer
        ratio = indexer.compress_ratio
        if projected is None:
            projected = (
                indexer.index_qk_proj(x)
                if verify_row is None
                else _verify_singleton_projection(indexer.index_qk_proj, x)
            )
        projected = projected.reshape(x.shape[1], indexer.n_heads + 1, indexer.head_dim)
        query, raw_keys = projected[:, : indexer.n_heads], projected[:, indexer.n_heads]
        first = past // ratio
        tail_length = past % ratio
        if tail_length:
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
        if verify_row is None:
            pool.raw_keys.write(raw_table, 0, raw_keys[stop:])
        else:
            # Complete groups are bounded by the visible sequence length.
            # The raw index ring needs its accepted tail committed explicitly.
            pool.verify_tails.append(
                QSARawVerifyTail(
                    verify_row, pool.raw_keys, raw_table, raw_keys, tail_length, ratio
                )
            )
        return query


def _try_windowed_topk(
    indexer: Qwen4ExpQSAIndexer,
    query: mx.array,
    keys: mx.array,
    query_ends: mx.array,
    *,
    key_len: int,
    offset: int,
) -> SimpleNamespace | None:
    """Select one long prefill in two windows over the same compressed keys."""
    rows = query.shape[2]
    # Leave enough rows for both kernels even just above the one-window limit.
    split = min(MAX_SCORE_ROWS, rows - MIN_SCORE_ROWS)
    complete_counts = query_ends // indexer.compress_ratio
    parts = []
    for start, stop in ((0, split), (split, rows)):
        # The scorer and selector both need the original causal boundary.
        scores = try_qsa_nax_index_scores(
            query[:, :, start:stop],
            keys,
            offset=offset + start,
            block_size=indexer.compress_ratio,
        )
        if scores is None:
            return None
        indices = try_qsa_radix_topk(
            scores / math.sqrt(indexer.head_dim),
            complete_counts[:, start:stop],
            topk=indexer.block_topk,
        )
        if indices is None:
            return None
        parts.append(indices)
    return _make_selection(
        mx.concatenate(parts, axis=1),
        query_ends,
        complete_counts,
        key_len,
        in_position_order=True,
    )


def _select_blocks(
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
    query = indexer.q_layernorm(query).transpose(1, 0, 2)[None]
    query = indexer._apply_rope(query, positions)
    if batch_single_queries:
        query = query.swapaxes(0, 2)
    scores = None
    if offset is not None and not batch_single_queries:
        rows = query.shape[2]
        if MAX_SCORE_ROWS < rows <= 2 * MAX_SCORE_ROWS and indexer.block_topk == 512:
            selection = _try_windowed_topk(
                indexer, query, keys, query_ends, key_len=key_len, offset=offset
            )
            if selection is not None:
                return selection
        elif rows <= MAX_SCORE_ROWS:
            scores = try_qsa_nax_index_scores(
                query, keys, offset=offset, block_size=indexer.compress_ratio
            )
    if scores is None:
        dots = query.astype(mx.float32) @ keys.astype(mx.float32).T
        scores = mx.sum(mx.maximum(dots, 0), axis=1)
    scores = scores / math.sqrt(indexer.head_dim)
    if batch_single_queries:
        scores = scores.swapaxes(0, 1)
    return _pick_blocks(indexer, scores, query_ends, key_len=key_len)


def _pick_blocks(indexer, scores, query_ends, *, key_len):
    complete_counts = query_ends // indexer.compress_ratio
    if scores.shape[1] >= MIN_SCORE_ROWS:
        selected = try_qsa_radix_topk(scores, complete_counts, topk=indexer.block_topk)
        if selected is not None:
            return _make_selection(
                selected, query_ends, complete_counts, key_len, in_position_order=True
            )
    valid = mx.arange(scores.shape[-1], dtype=mx.int32) < complete_counts[..., None]
    scores = mx.where(valid, scores, -mx.inf)
    selected = _index_topk(scores, indexer.block_topk)
    return _make_selection(selected, query_ends, complete_counts, key_len)


def _index_topk(scores, topk):
    return mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32)


def _make_selection(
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
