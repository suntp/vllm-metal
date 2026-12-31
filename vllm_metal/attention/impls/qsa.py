# SPDX-License-Identifier: Apache-2.0
"""Qwen sparse attention over the scheduler's K/V and indexer pages."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpQSAIndexer
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention
from vllm import envs as vllm_envs
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import (
    QSAPagedLayerCache,
    QSAPairTails,
    QSARawVerifyTail,
)
from vllm_metal.attention.context import PagedAttentionContext, Qwen4Decode, get_context
from vllm_metal.attention.impls import qsa_selection
from vllm_metal.attention.impls.affine_q8_verify import affine_q8_verify
from vllm_metal.attention.impls.qsa_decode_pairs import run_paged_head_pairs
from vllm_metal.attention.impls.qsa_nax import try_qsa_nax_prefill, try_qsa_nax_verify
from vllm_metal.attention.impls.qsa_paged_decode import try_paged_decode
from vllm_metal.attention.impls.qsa_paged_scores import (
    score_paged_index,
    score_paged_index_batch,
    score_verify_index,
)
from vllm_metal.attention.impls.qsa_prefill import try_grouped_qsa_prefill
from vllm_metal.attention.impls.qsa_prefill_scores import (
    score_window_rows,
)
from vllm_metal.attention.impls.qsa_prefill_topk import (
    try_qsa_radix_topk,
)
from vllm_metal.attention.impls.qsa_qk import (
    PackedDecodeQK,
    _pack_decode,
    _supports_text_qk,
    try_decode_qk,
    try_prefill_qk,
)
from vllm_metal.attention.impls.qsa_varlen import (
    decode_tokens,
    plan_decode,
    project_cached_tails,
    project_segments,
    project_singletons,
    supports_packed_qsa,
    update_index,
)
from vllm_metal.attention.impls.qsa_verify_index import (
    _rotate_index_query,
    index_rows,
    text_positions,
)
from vllm_metal.attention.impls.qwen4_decode_input import (
    supports_decode_input,
    try_input_bank,
)
from vllm_metal.attention.impls.qwen4_prefill import (
    _unwrap_projection,
    needs_sparse_tail_padding,
    project_prefill_tile,
    supports_qsa_tail,
)
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion, is_verify_window
from vllm_metal.metal import get_ops

logger = init_logger(__name__)
_verify_inputs = VerifyFusion("QSA input projections")
_verify_dense = VerifyFusion("QSA dense attention and output")
_verify_sparse = VerifyFusion("QSA indexed attention and output")


def _positions(start: int, end: int) -> mx.array:
    # Text uses the same positions for each MRoPE axis.
    return mx.broadcast_to(
        mx.arange(start, end, dtype=mx.int32)[None, None], (3, 1, end - start)
    )


@lru_cache(maxsize=4)
def _decode_position(position: int, rows: int = 1) -> mx.array:
    return mx.array([[list(range(position, position + rows))]] * 3, dtype=mx.int32)


@mx.compile
def _decode_gate(output: mx.array, gate: mx.array) -> mx.array:
    return output * mx.sigmoid(gate)


def _gate_attention(
    output: mx.array, gate: mx.array, *, compile_gate: bool = False
) -> mx.array:
    output = output.transpose(0, 2, 1, 3).reshape(gate.shape)
    return _decode_gate(output, gate) if compile_gate else output * mx.sigmoid(gate)


@dataclass(frozen=True, slots=True)
class _DecodeRow:
    query: mx.array
    gate: mx.array
    table: list[int]
    end: int
    blocks: mx.array | None = None

    def tokens(self, ratio: int) -> mx.array:
        """Expand only for the sparse gather fallback."""
        assert self.blocks is not None
        starts = self.blocks.reshape(-1, 1) * ratio
        picked = (starts + mx.arange(ratio, dtype=mx.int32)).reshape(-1)
        tail = mx.arange(self.end - self.end % ratio, self.end, dtype=mx.int32)
        return mx.concatenate([picked, tail])


def _verify_singleton_projection(linear, x: mx.array) -> mx.array:
    from vllm_metal.attention.impls.qwen4_verify_projection import wide_singleton

    if wide_singleton(x):
        return linear(x)
    return mx.concatenate(
        [linear(mx.contiguous(x[:, j : j + 1])) for j in range(x.shape[1])],
        axis=1,
    )


def _verify_projection(linear, x: mx.array) -> mx.array:
    projected = affine_q8_verify(_unwrap_projection(linear), x)
    return (
        projected if projected is not None else _verify_singleton_projection(linear, x)
    )


def _dense_prefix_length(
    past: int, length: int, ratio: int, topk: int, *, decode: bool
) -> int:
    # A decode query remains dense through the unfinished compression group.
    # Verification packs successive decode positions, not a prefill chunk.
    last_dense_end = (topk + 1) * ratio - 1 if decode else topk * ratio
    return min(length, max(0, last_dense_end - past))


def _prefill_qk_candidate(ctx: PagedAttentionContext, row: int) -> bool:
    return (
        ctx.segment_positions is None
        and row >= ctx.num_decode_requests
        and ctx.num_decode_tokens == ctx.num_decode_requests
        and not ctx.all_rows_consumed
    )


def _share_verify_scores(indexer: Qwen4ExpQSAIndexer, query: mx.array) -> bool:
    # The caller already isolated this request. _verify_score_end splits
    # the window whenever an additional group becomes visible.
    return (
        (indexer.compress_ratio, indexer.block_topk) == (4, 512)
        and query.ndim == 3
        and query.shape[0] > 1
        and query.shape[1:] == (4, 128)
        and query.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


def _verify_topk(rotated, keys, pages, lengths, width):
    """Keep each score matrix within scratch capacity without splitting its KV axis."""
    count = len(lengths)
    limit = score_window_rows(max(lengths))
    if not limit:
        return None
    if count <= limit:
        scores = score_verify_index(rotated, keys, pages, lengths, width)
        picks = try_qsa_radix_topk(
            scores.reshape(1, count, -1), mx.array([lengths], dtype=mx.int32), topk=512
        )
        return None if picks is None else picks[0]

    # Share pages only within a request. A single window can itself exceed
    # the limit, in which case each slice starts a fresh request-local tile.
    blocks = []
    start = 0
    while start < count:
        span = limit // width * width or min(limit, width - start % width)
        stop = min(count, start + span)
        part = _verify_topk(
            rotated[start:stop],
            keys,
            pages[start:stop],
            lengths[start:stop],
            min(width, stop - start),
        )
        if part is None:
            return None
        blocks.append(part)
        start = stop
    return mx.concatenate(blocks)


def _verify_score_end(
    past: int, start: int, length: int, ratio: int, *, share: bool
) -> int:
    """End a sparse score span before the next compressed key becomes visible."""
    if not share:
        return start + 1
    complete = (past + start + 1) // ratio
    return min(length, (complete + 1) * ratio - past - 1)


def _text_positions(offsets: list[int]) -> mx.array:
    return text_positions(mx.array(offsets, dtype=mx.int32))


def _packed_qkv(inner, x: mx.array, positions: mx.array):
    query, key, value = (
        project_singletons(proj, x)
        for proj in (inner.q_proj, inner.k_proj, inner.v_proj)
    )
    return _pack_projected(inner, query, key, value, positions)


def _pack_projected(inner, query, key, value, positions):
    if (
        envs.VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK
        and envs.VLLM_METAL_QWEN4_QSA_DECODE_QK
        and value.shape == key.shape
        and value.dtype == key.dtype
        and _supports_text_qk(inner, query, key, positions)
    ):
        return _pack_decode(inner, query, key, value, positions)
    q, k, v, gate, _ = inner._prepare_projected_qkv(
        query, key, value, None, positions, None, None
    )
    return q, mx.concatenate((k, v), axis=-1)[0].transpose(1, 0, 2), gate


def _rotate_index_rows(
    indexer, queries: list[mx.array], pasts: list[int]
) -> list[mx.array]:
    return [
        _rotate_index_query(indexer, q, _positions(p, p + 1))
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
        if ctx.draft_tree is not None:
            return ctx.draft_tree.attention(self, x, ctx)
        step = ctx.qwen4_decode
        if (
            ctx.is_single_text_decode
            and x.shape[:2] == (1, 1)
            and x.dtype == mx.bfloat16
            and not self._inner.training
            and (step is not None or mx.default_device() == mx.gpu)
        ):
            decode_indices = (
                step.qsa_indices if step else envs.VLLM_METAL_QWEN4_QSA_DECODE_INDICES
            )
            compile_gate = (
                step.qsa_gate if step else envs.VLLM_METAL_QWEN4_QSA_DECODE_GATE
            )
            if decode_indices or compile_gate:
                output = self._forward_row(
                    x,
                    ctx,
                    0,
                    ctx.offsets[0],
                    decode_indices=decode_indices,
                    compile_gate=compile_gate,
                )
                assert output is not None
                return output
        policy = ctx.qwen4_verify_policy
        if (
            is_verify_window(ctx, x)
            and (
                policy.fuse_qsa
                if policy is not None
                else envs.VLLM_METAL_QWEN4_VERIFY_QSA_FUSED
            )
            and x.shape[-1] == 2048
            and type(self._inner) is Qwen4ExpAttention
            and not self._inner.training
            and self._inner.indexer.compress_ratio == 4
            and supports_qsa_tail(self._inner)
        ):
            output = self._forward_row(x, ctx, 0, ctx.offsets[0], fused_verify=True)
            assert output is not None
            return output
        if self._pairs_enabled(ctx, x):
            if ctx.verify_window_q == 1:
                return self._forward_paired_decode(ctx, x)
            return self._forward_paired_verify(ctx, x)
        decode = ctx.num_decode_requests == len(ctx.offsets) == x.shape[1]
        enabled = (
            envs.VLLM_METAL_QSA_VARLEN_DECODE
            if decode
            else envs.VLLM_METAL_QSA_VARLEN_PROJECTIONS
        )
        projected = None
        if enabled and supports_packed_qsa(self._inner, ctx, x):
            if decode:
                if ctx.verify_window_q == 1:
                    output = self._try_varlen_decode(ctx, x)
                    if output is not None:
                        return output
            elif (project_batch := self._segment_projector(ctx, x)) is not None:
                inner = self._inner
                projected = tuple(
                    project_batch(proj, x, ctx)
                    for proj in (
                        inner.q_proj,
                        inner.k_proj,
                        inner.v_proj,
                        inner.indexer.index_qk_proj,
                    )
                )
        outputs = []
        spans = zip(pairwise(ctx.cu_seqlens), ctx.offsets, strict=True)
        for row, ((lo, hi), past) in enumerate(spans):
            part = self._forward_row(
                x[:, lo:hi],
                ctx,
                row,
                past,
                projected=tuple(y[:, lo:hi] for y in projected)
                if projected is not None
                else None,
            )
            assert part is not None
            outputs.append(part)
        packed = mx.concatenate(outputs, axis=1)
        if projected is not None:
            return project_batch(self._inner.o_proj, packed, ctx)
        return packed

    def _segment_projector(self, ctx: PagedAttentionContext, x: mx.array):
        cu = ctx.cu_seqlens
        assert cu is not None
        n = ctx.num_decode_requests
        padded = [
            self._short_prefill(ctx, x, row, hi - lo, ctx.offsets[row])
            for row, (lo, hi) in enumerate(pairwise(cu[n:]), start=n)
        ]
        if len(padded) >= 2 and all(padded):
            logger.info_once(
                "Qwen4 batched cached suffixes: %d decode, %d prefill", n, len(padded)
            )
            return project_cached_tails
        return project_segments if n and not any(padded) else None

    def _try_varlen_decode(
        self, ctx: PagedAttentionContext, x: mx.array, *, paired: bool = False
    ) -> mx.array | None:
        inner, pool = self._inner, self._layer_cache
        batch = plan_decode(inner, pool, ctx)
        if batch is None:
            return None
        positions = _text_positions(ctx.offsets)
        q, kv_rows, gate = _packed_qkv(inner, x, positions)
        pool.kv.write_batch(batch.kv, kv_rows)
        indexer = inner.indexer
        index_query = update_index(
            indexer,
            pool,
            batch,
            project_singletons(indexer.index_qk_proj, x),
            positions,
        )
        blocks = None
        if max(batch.complete) > indexer.block_topk:
            bank = pool.compressed_keys.index_batch_prefix_view(batch.compressed)
            assert bank is not None  # validated before the scatters
            rotated = _rotate_index_query(indexer, index_query, positions).swapaxes(
                0, 2
            )
            scores = score_paged_index_batch(rotated, *bank, batch.complete)
            blocks = qsa_selection.index_topk(scores, indexer.block_topk)

        if paired:
            assert blocks is not None and ctx.kv_groups is not None
            tables = ctx.kv_groups[pool.kv.group_index].block_tables
            ends = [past + 1 for past in ctx.offsets]
            output = self._try_paired_attention(
                q.swapaxes(0, 2), tables, blocks.reshape(len(ends), -1), ends
            )
            if output is not None:
                logger.info_once("Qwen4 packed one-row QSA active")
                return project_singletons(inner.o_proj, _gate_attention(output, gate))
            rows = [
                _DecodeRow(
                    q[:, :, i : i + 1], gate[:, i : i + 1], tables[i], end, blocks[i]
                )
                for i, end in enumerate(ends)
            ]
            return self._gather_rows(rows, verify=False)

        tokens, padding = decode_tokens(batch, blocks, indexer.compress_ratio)
        packed = pool.kv.read_batch(batch.kv, tokens)
        keys, values = mx.split(packed.transpose(0, 2, 1, 3), 2, axis=-1)
        output = mx.fast.scaled_dot_product_attention(
            q.swapaxes(0, 2), keys, values, scale=inner.scale, mask=padding
        )
        return project_singletons(inner.o_proj, _gate_attention(output, gate))

    def _pairs_enabled(self, ctx: PagedAttentionContext, x: mx.array) -> bool:
        width = ctx.verify_window_q
        if not (
            ctx.num_decode_requests == len(ctx.offsets) > 1
            and envs.VLLM_METAL_QSA_PAIRED_ATTN
            and mx.default_device() == mx.gpu
            and x.dtype == mx.bfloat16
            and ctx.segment_positions is None
            and ctx.num_decode_tokens == x.shape[1]
        ):
            return False
        uniform = (
            (width in (1, 2, 3) or ctx.is_qwen4_verify_batch)
            and x.shape[1] == len(ctx.offsets) * width
            and ctx.cu_seqlens == list(range(0, x.shape[1] + 1, width))
        )
        # The per-depth fallback stacks equal-width windows. A variable
        # window must use the packed path or stay on the ordinary row path.
        if not uniform and not self._can_pack_verify(ctx, x):
            return False
        inner = self._inner
        shape, strides, dtype = self._layer_cache.kv.layout
        return (
            (inner.num_attention_heads, inner.num_key_value_heads, inner.head_dim)
            == (16, 2, 256)
            and inner.indexer.compress_ratio == 4
            and inner.indexer.block_topk == 512
            and (min(ctx.offsets) + 1) // inner.indexer.compress_ratio
            > inner.indexer.block_topk
            and shape[2:] == (2, 512)
            and strides[-1] == 1
            and dtype == x.dtype
        )

    def _prepare_batched_index(
        self, ctx: PagedAttentionContext, x: mx.array, complete: int
    ) -> tuple[list[mx.array], mx.array | None] | None:
        """For a packed text step, finish all index writes before reading."""
        if not (envs.VLLM_METAL_QSA_BATCH_INDEX and envs.VLLM_METAL_QSA_PAGED_INDEX):
            return None
        indexer = self._inner.indexer
        if (indexer.n_heads, indexer.head_dim) != (4, 128):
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
        lengths = [complete] * len(queries)
        bank = pool.compressed_keys.index_batch_prefix_view(
            pool.compressed_keys.batch_pages(group.block_tables, lengths)
        )
        if bank is None:
            return queries, None
        rotated = _rotate_index_rows(indexer, queries, ctx.offsets)
        scores = score_paged_index_batch(
            mx.concatenate(rotated, axis=0), *bank, lengths
        )
        return queries, qsa_selection.index_topk(scores, indexer.block_topk)

    def _forward_paired_decode(
        self, ctx: PagedAttentionContext, x: mx.array
    ) -> mx.array:
        # The packed score kernel masks each row at its own compressed length.
        if envs.VLLM_METAL_QSA_VARLEN_DECODE and supports_packed_qsa(
            self._inner, ctx, x
        ):
            output = self._try_varlen_decode(ctx, x, paired=True)
            if output is not None:
                return output
        ratio = self._inner.indexer.compress_ratio
        complete = (min(ctx.offsets) + 1) // ratio
        batch_index = None
        if (max(ctx.offsets) + 1) // ratio == complete:
            batch_index = self._prepare_batched_index(ctx, x, complete)
        deferred: list[_DecodeRow] = []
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

    def _can_pack_verify(self, ctx: PagedAttentionContext, x: mx.array) -> bool:
        return (
            (ctx.is_qwen4_verify_batch or ctx.qwen4_matrix_rows == x.shape[1] > 0)
            and envs.VLLM_METAL_QSA_VARLEN_DECODE
            and envs.VLLM_METAL_QSA_PAGED_INDEX
            and envs.VLLM_METAL_QSA_BATCH_INDEX
            and supports_packed_qsa(self._inner, ctx, x)
        )

    def _append_index_pairs(self, projected, offsets, raw, compressed):
        """Read each request's short ring and pool closing groups in one batch."""
        indexer = self._inner.indexer
        pool = self._layer_cache
        n = len(offsets)
        shape, _, dtype = pool.raw_keys.layout
        if (
            indexer.compress_ratio != 4
            or indexer.head_dim != 128
            or indexer.n_heads != 4
            or projected.dtype != dtype
            or shape[1:] != (4, 128)
            or len(raw) != n
            or len(compressed) != n
            or not all(raw)
        ):
            return None
        lens = [p % 4 for p in offsets]
        closing = [i for i, t in enumerate(lens) if t >= 2]
        ids = tuple(raw[i][0] for i in range(n))
        slots = tuple(
            pool.compressed_keys.decode_slot_ids(compressed[i], offsets[i] // 4, 1)[0]
            for i in closing
        )
        if min(ids) < 0 or max(ids) >= shape[0] or len(set(slots)) != len(slots):
            return None

        qk = projected.reshape(n * 2, 5, 128)
        history = pool.raw_keys.read_pages(mx.array(ids, dtype=mx.int32))
        # Each path starts at the last compression boundary. The first
        # row cannot see its draft. Pad unused columns with the current row.
        windows = []
        for i, t in enumerate(lens):
            path = list(range(4 * i, 4 * i + t))
            for j in range(2):
                path.append(4 * n + 2 * i + j)
                windows.append(path + [path[-1]] * (7 - len(path)))
        ends = mx.array([p + j + 1 for p in offsets for j in range(2)], mx.int32)
        groups = mx.array([p // 4 for p in offsets for _ in range(2)], mx.int32)
        rotated, keys, tails = index_rows(
            indexer,
            qk,
            history.reshape(-1, 128),
            mx.array(windows, mx.int32),
            ends,
            groups,
        )
        if closing:
            # A pair closes at most one block. Its first four keys are
            # identical for both rows if the first row already closed it.
            pool.compressed_keys.write_slots(
                slots, keys[mx.array([2 * i + 1 for i in closing], mx.int32)]
            )
        # The indexer already emitted the pending tail at each depth.
        # Keep that matrix intact until the per-request acceptance arrives.
        pool.verify_tails.append(QSAPairTails(pool.raw_keys, ids, tuple(lens), tails))
        logger.info_once("QSA pair index fusion active")
        return rotated

    def _forward_paired_verify(
        self, ctx: PagedAttentionContext, x: mx.array
    ) -> mx.array:
        pool = self._layer_cache
        assert ctx.kv_groups is not None
        compressed = ctx.kv_groups[pool.compressed_keys.group_index].block_tables
        raw = ctx.kv_groups[pool.raw_keys.group_index].block_tables
        packed = self._can_pack_verify(ctx, x)
        index = (
            project_singletons(self._inner.indexer.index_qk_proj, x) if packed else None
        )
        width = ctx.verify_window_q
        cu = ctx.cu_seqlens
        assert cu is not None
        spans = list(pairwise(cu))
        parts = [x[:, lo:hi] for lo, hi in spans]
        if not ctx.is_qwen4_verify_batch and packed:
            logger.info_once("Qwen4 variable verification QSA active")
        rotation = None
        if (
            packed
            and index is not None
            and len(spans) > 1
            and all(hi - lo == 2 for lo, hi in spans)
        ):
            rotation = self._append_index_pairs(index, ctx.offsets, raw, compressed)
        if rotation is not None:
            queries = [index[0, lo:hi].reshape(2, 5, 128)[:, :4] for lo, hi in spans]
        else:
            queries = [
                self._update_indexer(
                    part,
                    past,
                    raw[row],
                    compressed[row],
                    None,
                    verify_row=row,
                    single_decode=packed and width <= 3,
                    compact_tail=packed,
                    projected=index[:, cu[row] : cu[row + 1]]
                    if index is not None
                    else None,
                )
                for row, (part, past) in enumerate(zip(parts, ctx.offsets, strict=True))
            ]
        if packed:
            # Keep index writes and rollback tails per request. All depths can
            # now read the updated bank, with a separate causal length per row.
            pasts = [
                p + d
                for p, (lo, hi) in zip(ctx.offsets, spans, strict=True)
                for d in range(hi - lo)
            ]
            blocks = self._verify_index_picks(
                ctx,
                [q[d : d + 1] for q in queries for d in range(q.shape[0])],
                pasts,
                [
                    table
                    for table, (lo, hi) in zip(compressed, spans, strict=True)
                    for _ in range(hi - lo)
                ],
                packed=True,
                rotation=rotation,
            )
            q, kv_rows, gate = _packed_qkv(self._inner, x, _text_positions(pasts))
            group = ctx.kv_groups[pool.kv.group_index]
            tables = group.block_tables
            slots = tuple(group.slot_mapping)
            if (
                group.block_size == pool.kv.layout[0][1]
                and len(slots) == kv_rows.shape[0]
                and len(set(slots)) == len(slots)
                and min(slots) >= 0
                and max(slots) < pool.kv.layout[0][0] * group.block_size
            ):
                pool.kv.write_slots(slots, kv_rows)
                logger.info_once("Qwen4 verify KV batch scatter active")
            else:
                for row, past in enumerate(ctx.offsets):
                    lo, hi = spans[row]
                    pool.kv.write(tables[row], past, kv_rows[lo:hi])
            # Both kernels consume request-major rows with causal endpoints.
            row_tables = [
                table
                for table, (lo, hi) in zip(tables, spans, strict=True)
                for _ in range(hi - lo)
            ]
            ends = [p + 1 for p in pasts]
            result = None
            if isinstance(blocks, mx.array):
                result = self._packed_verify_attention(
                    q,
                    blocks,
                    ends,
                    row_tables,
                    gate=gate,
                    page_cache=ctx.qsa_verify_pages,
                )
                if result is not None:
                    return project_singletons(self._inner.o_proj, result)
            if result is None:
                result = self._try_paired_attention(
                    q.swapaxes(0, 2), row_tables, blocks, ends
                )
            if result is not None:
                logger.info_once("Qwen4 packed MTP QSA attention active")
                return project_singletons(
                    self._inner.o_proj, _gate_attention(result, gate)
                )
            # An unavailable paired pipeline has already been checked. Do
            # the normal gather directly without retrying it at every depth.
            fallback = [
                _DecodeRow(
                    q[:, :, i : i + 1],
                    gate[:, i : i + 1],
                    row_tables[i],
                    past + 1,
                    blocks[i],
                )
                for i, past in enumerate(pasts)
            ]
            return self._gather_rows(fallback, verify=True)

        deferred: list[list[_DecodeRow]] = [[] for _ in range(width)]
        picks_by_depth = [
            self._verify_index_picks(
                ctx,
                [q[d : d + 1] for q in queries],
                [p + d for p in ctx.offsets],
                compressed,
            )
            for d in range(width)
        ]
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

    def _packed_verify_attention(
        self,
        q: mx.array,
        blocks: mx.array,
        ends: list[int],
        tables: list[list[int]],
        *,
        gate=None,
        page_cache=None,
    ) -> mx.array | None:
        """Batch sparse rows in request order, with independent block IDs and tails."""
        kv = self._layer_cache.kv
        shape, _, dtype = kv.layout
        if (
            q.shape != (1, 16, len(ends), 256)
            or q.dtype != mx.bfloat16
            or dtype != q.dtype
            or shape[2:] != (2, 512)
            or blocks.shape != (len(ends), 512)
            or blocks.dtype != mx.int32
            or not kv.supports_vector_loads(8)
        ):
            return None
        # Bind the address map once per forward, even when KV page ids are
        # non-monotone. Each layer still reads its own bank after its scatter.
        address = None
        if page_cache is not None:
            key = (kv.group_index, shape, tuple(ends), tuple(map(tuple, tables)))
            address = page_cache.get(key)
        if address is None:
            batch = kv.batch_pages(tables, ends)
            if batch is None:
                return None
            first, last = int(batch.pages.min()), int(batch.pages.max())
            pages = mx.array(batch.pages - first, dtype=mx.int32)
            address = first, last + 1, pages, mx.array(ends, dtype=mx.int32)
            if page_cache is not None:
                page_cache[key] = address
        first, stop, pages, endpoints = address
        bank = kv.read_bank(first, stop)
        queries = q.swapaxes(0, 2)
        ctx = get_context()
        output = try_qsa_nax_verify(
            queries,
            bank,
            blocks,
            endpoints,
            pages,
            self._inner.scale,
            gate=gate,
            plan=ctx.qwen4_matrix_plan if ctx is not None else None,
        )
        if output is None:
            return None
        logger.info_once("Qwen4 MTP packed sparse NAX active: %d rows", len(ends))
        return output.swapaxes(0, 2) if gate is None else output.reshape(gate.shape)

    def _packed_index_picks(self, rotated, bank, completes, width):
        """Keep independent depth masks when adjacent windows share index pages."""
        count = len(completes)
        if (
            bank is None
            or not envs.VLLM_METAL_QWEN4_QSA_NAX
            or not envs.VLLM_METAL_QSA_PAIRED_ATTN
            or mx.config.get("MLX_SDPA_BLOCKS", 0) > 0
            or width < 1
            or count % width
            or rotated.shape != (count, 4, 1, 128)
            or rotated.dtype != mx.bfloat16
            or self._inner.indexer.block_topk != 512
            or self._inner.indexer.compress_ratio != 4
            or min(completes) < 1024
            or vllm_envs.VLLM_BATCH_INVARIANT
            or envs.VLLM_METAL_DISABLE_NAX
            or not mx.config.get("MLX_ENABLE_TF32", 1)
            or not get_ops().nax_supported()
        ):
            return None
        keys, pages, _, _ = bank
        selected = _verify_topk(rotated, keys, pages, completes, width)
        if selected is None:
            return None
        logger.info_once(
            "Qwen4 MTP packed NAX index active: %d rows, width %d, key bits %d",
            count,
            width,
            (max(completes) - 1).bit_length(),
        )
        # The sparse kernel takes the entire matrix. Slice per row only if
        # its layout forces the ordinary attention fallback.
        return selected

    def _verify_index_picks(
        self,
        ctx: PagedAttentionContext,
        queries: list[mx.array],
        pasts: list[int],
        compressed: list[list[int]],
        *,
        packed: bool = False,
        rotation=None,
    ) -> list[mx.array] | mx.array:
        pool = self._layer_cache
        indexer = self._inner.indexer
        completes = [(p + 1) // indexer.compress_ratio for p in pasts]
        eligible = envs.VLLM_METAL_QSA_PAGED_INDEX and all(
            q.dtype == mx.bfloat16 and q.shape == (1, 4, 128) for q in queries
        )
        uniform = len(set(completes)) == 1
        if eligible and envs.VLLM_METAL_QSA_BATCH_INDEX and (uniform or packed):
            bank = pool.compressed_keys.index_batch_prefix_view(
                pool.compressed_keys.batch_pages(compressed, completes)
            )
            if bank is not None:
                if rotation is not None:
                    rotated = rotation
                elif packed:
                    rotated = _rotate_index_query(
                        indexer, mx.concatenate(queries), _text_positions(pasts)
                    ).swapaxes(0, 2)
                else:
                    rotated = mx.concatenate(
                        _rotate_index_rows(indexer, queries, pasts)
                    )
                if packed:
                    # The index kernel shares one page table across WINDOW rows.
                    # Uneven requests bind one table per row to prevent a tile
                    # from sharing a page with the next request.
                    width = (
                        ctx.verify_window_q
                        if ctx.num_decode_requests == 1 or ctx.is_qwen4_verify_batch
                        else 1
                    )
                    picked = self._packed_index_picks(rotated, bank, completes, width)
                    if picked is not None:
                        return picked
                scores = score_paged_index_batch(rotated, *bank, completes)
                return qsa_selection.row_topk(scores, completes, indexer.block_topk)

        picks = []
        for q, p, c, table in zip(queries, pasts, completes, compressed, strict=True):
            pos = _positions(p, p + 1)
            scores = self._paged_decode_scores(ctx, table, q, pos, c)
            end = mx.array([[p + 1]], dtype=mx.int32)
            if scores is None:
                keys = pool.compressed_keys.read_prefix(table, c)
                selection = qsa_selection.select_blocks(
                    indexer, q, keys, pos, end, key_len=p + 1
                )
            else:
                selection = qsa_selection.pick_blocks(
                    indexer, scores, end, key_len=p + 1
                )
            picks.append(selection.selected_blocks)
        return picks

    def _try_paired_attention(
        self,
        queries: mx.array,
        tables: list[list[int]],
        blocks: list[mx.array] | mx.array,
        ends: list[int],
    ) -> mx.array | None:
        kv = self._layer_cache.kv
        shape, _, _ = kv.layout
        used = [(end - 1) // shape[1] + 1 for end in ends]
        pages = [table[:n] for table, n in zip(tables, used, strict=True)]
        if any(len(row) != n for row, n in zip(pages, used, strict=True)):
            return None
        first, last = min(map(min, pages)), max(map(max, pages))
        if not 0 <= first <= last < shape[0]:
            return None
        width = max(used)
        page_ids = mx.array(
            [
                [page - first for page in row] + [-1] * (width - len(row))
                for row in pages
            ],
            dtype=mx.int32,
        )
        return run_paged_head_pairs(
            queries,
            kv.read_bank(first, last + 1),
            blocks
            if isinstance(blocks, mx.array)
            else mx.stack([b.reshape(-1) for b in blocks]),
            ends,
            page_ids,
            self._inner.scale,
        )

    def _finish_paired_rows(
        self,
        deferred: list[_DecodeRow],
        pasts: list[int],
        *,
        verify: bool = False,
    ) -> mx.array:
        assert len(deferred) == len(pasts) > 0
        assert all(row.end == p + 1 for row, p in zip(deferred, pasts, strict=True))
        blocks = []
        for row in deferred:
            assert row.blocks is not None
            blocks.append(row.blocks)
        output = self._try_paired_attention(
            mx.concatenate([r.query for r in deferred], axis=0),
            [r.table for r in deferred],
            blocks,
            [r.end for r in deferred],
        )
        if output is not None:
            if verify:
                logger.info_once("Qwen4 batched MTP native paired QSA active")
            return mx.concatenate(
                [
                    self._inner.o_proj(_gate_attention(output[i : i + 1], r.gate))
                    for i, r in enumerate(deferred)
                ],
                axis=1,
            )
        return self._gather_rows(deferred, verify=verify)

    def _gather_rows(self, deferred: list[_DecodeRow], *, verify: bool) -> mx.array:
        return mx.concatenate(
            [
                self._inner.o_proj(self._gather_decode(r, verify=verify))
                for r in deferred
            ],
            axis=1,
        )

    def _gather_decode(
        self,
        row: _DecodeRow,
        *,
        single_decode: bool = False,
        compile_gate: bool = False,
        verify: bool = False,
        step: Qwen4Decode | None = None,
    ) -> mx.array:
        kv = self._layer_cache.kv
        ratio = self._inner.indexer.compress_ratio
        if not verify and (
            step.qsa_paged if step else envs.VLLM_METAL_QWEN4_QSA_PAGED_DECODE
        ):
            output = try_paged_decode(
                row.query,
                kv,
                row.table,
                row.end,
                scale=self._inner.scale,
                blocks=row.blocks,
                ratio=ratio,
            )
            if output is not None:
                return _gate_attention(output, row.gate, compile_gate=compile_gate)

        if row.blocks is None:
            packed = kv.read_prefix(row.table, row.end, single_decode=single_decode)
        elif single_decode:
            packed = kv.read_decode_blocks(row.table, row.blocks, ratio, row.end)
        else:
            packed = kv.read(row.table, row.tokens(ratio))
        return self._attend_decode(
            row.query, row.gate, packed, compile_gate=compile_gate
        )

    def _attend_decode(
        self,
        query: mx.array,
        gate: mx.array,
        packed: mx.array,
        *,
        compile_gate: bool = False,
    ) -> mx.array:
        output = self._decode_attention(query, packed)
        return _gate_attention(output, gate, compile_gate=compile_gate)

    def _decode_attention(self, query: mx.array, packed: mx.array) -> mx.array:
        if packed.dtype != query.dtype:
            packed = packed.astype(query.dtype)
        keys, values = mx.split(packed.transpose(1, 0, 2)[None], 2, axis=-1)
        return mx.fast.scaled_dot_product_attention(
            query, keys, values, scale=self._inner.scale
        )

    def _single_packed_attention(
        self, q, index_query, positions, past, kv_table, compressed_table
    ):
        if (
            not envs.VLLM_METAL_QWEN4_QSA_NAX
            or envs.VLLM_METAL_DISABLE_NAX
            or not envs.VLLM_METAL_QSA_PAGED_INDEX
        ):
            return None
        rows = q.shape[2]
        indexer = self._inner.indexer
        ends = list(range(past + 1, past + rows + 1))
        completes = [end // indexer.compress_ratio for end in ends]
        cache = self._layer_cache.compressed_keys
        bank = cache.index_batch_prefix_view(
            cache.batch_pages([compressed_table] * rows, completes)
        )
        rotated = _rotate_index_query(indexer, index_query, positions).swapaxes(0, 2)
        picks = self._packed_index_picks(rotated, bank, completes, rows)
        if picks is None:
            return None
        return self._packed_verify_attention(q, picks, ends, [kv_table] * rows)

    def _single_verify_picks(
        self, ctx, index_query, positions, past, dense, compressed_table, rows
    ):
        pool = self._layer_cache
        indexer = self._inner.indexer
        ratio = indexer.compress_ratio
        graph = ctx.qwen4_verify_graph
        keys = pool.compressed_keys.read_prefix(
            compressed_table, (past + rows) // ratio, single_decode=True
        )
        picks = []
        share = _share_verify_scores(indexer, index_query)
        start = dense
        while start < rows:
            stop = _verify_score_end(past, start, rows, ratio, share=share)
            complete = (past + start + 1) // ratio
            span = (
                graph.position_span(positions, start, stop)
                if graph is not None
                else positions[..., start:stop]
            )
            query = _rotate_index_query(indexer, index_query[start:stop], span)
            if stop > start + 1:
                query = query.swapaxes(0, 2)
            # This span sees exactly the same complete groups. Slicing
            # before scoring makes both visibility masks all true.
            scores = qsa_selection.index_scores(query, keys[:complete]) / math.sqrt(
                indexer.head_dim
            )
            blocks = qsa_selection.index_topk(
                scores, indexer.block_topk, single_decode=True
            )
            for j in range(start, stop):
                selected = (
                    blocks
                    if graph is not None and stop == start + 1
                    else blocks[j - start]
                )
                picks.append(selected)
            start = stop
        return picks, share

    def _attend_verify_window(
        self,
        ctx: PagedAttentionContext,
        q: mx.array,
        gate: mx.array,
        index_query: mx.array,
        positions: mx.array,
        past: int,
        dense: int,
        kv_table: list[int],
        compressed_table: list[int],
    ) -> mx.array:
        """Gather each prefix once, preserving per-depth SDPA and index reductions."""
        pool = self._layer_cache
        indexer = self._inner.indexer
        ratio = indexer.compress_ratio
        rows = gate.shape[1]
        graph = ctx.qwen4_verify_graph
        queries = (
            mx.split(q, rows, axis=2)
            if graph is not None
            else [q[:, :, j : j + 1] for j in range(rows)]
        )
        outputs = []
        if dense:
            prefix = pool.kv.read_prefix(kv_table, past + dense, single_decode=True)
            for j in range(dense):
                outputs.append(
                    self._decode_attention(queries[j], prefix[: past + j + 1])
                )
        if dense < rows:
            picks, share = self._single_verify_picks(
                ctx, index_query, positions, past, dense, compressed_table, rows
            )
            if (
                not dense
                and share
                and envs.VLLM_METAL_QSA_PAIRED_ATTN
                and pool.kv.layout[1][-1] == 1
            ):
                output = self._try_paired_attention(
                    q.swapaxes(0, 2),
                    [kv_table] * rows,
                    picks,
                    [past + j + 1 for j in range(rows)],
                )
                if output is not None:
                    return _verify_projection(
                        self._inner.o_proj,
                        _gate_attention(output, gate, compile_gate=True),
                    )
            for j, selected in enumerate(picks, start=dense):
                packed = pool.kv.read_decode_blocks(
                    kv_table, selected, ratio, past + j + 1
                )
                outputs.append(self._decode_attention(queries[j], packed))

        # Each SDPA output has one query [1, heads, 1, dim]. Concatenating
        # along the head axis already gives token-major storage for the gate.
        output = mx.concatenate(outputs, axis=1).reshape(gate.shape)
        return _verify_projection(self._inner.o_proj, _decode_gate(output, gate))

    def _paged_decode_scores(
        self,
        ctx: PagedAttentionContext,
        table: list[int],
        query: mx.array,
        positions: mx.array,
        complete: int,
    ) -> mx.array | None:
        """Keep the paged reduction for every query sharing a visible prefix."""
        indexer = self._inner.indexer
        if not (
            ctx.num_decode_requests == len(ctx.offsets)
            and envs.VLLM_METAL_QSA_PAGED_INDEX
            and ctx.segment_positions is None
            and complete > indexer.block_topk
            and query.ndim == 3
            and query.shape[0] > 0
            and query.shape[1:] == (4, 128)
            and query.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            return None
        bank = self._layer_cache.compressed_keys.index_prefix_view(table, complete)
        if bank is None:
            return None
        rotated = _rotate_index_query(indexer, query, positions)
        width = query.shape[0]
        if width == 1:
            return score_paged_index(rotated, *bank, complete)
        # The caller splits at each newly visible group. Keep the exact
        # score reduction even when the queries come from one request.
        if not envs.VLLM_METAL_QSA_BATCH_INDEX:
            return mx.concatenate(
                [
                    score_paged_index(row, *bank, complete)
                    for row in mx.split(rotated, width, axis=2)
                ],
                axis=1,
            )
        keys, pages, page_stride, row_stride = bank
        scores = score_paged_index_batch(
            rotated.swapaxes(0, 2),
            keys,
            mx.broadcast_to(pages, (width, pages.size)),
            page_stride,
            row_stride,
            [complete] * width,
        )
        return scores.swapaxes(0, 1)

    def _short_prefill(
        self, ctx: PagedAttentionContext, x: mx.array, row: int, length: int, past: int
    ) -> bool:
        return (
            row >= ctx.num_decode_requests
            and ctx.num_decode_tokens == ctx.num_decode_requests
            and ctx.segment_positions is None
            and not ctx.all_rows_consumed
            and x.dtype == mx.bfloat16
            and x.shape[-1] == 2048
            and not self._inner.training
            and supports_qsa_tail(self._inner)
            and needs_sparse_tail_padding(
                length,
                past,
                self._inner.indexer.block_topk * self._inner.indexer.compress_ratio,
            )
        )

    def _forward_row(
        self,
        x: mx.array,
        ctx: PagedAttentionContext,
        row: int,
        past: int,
        *,
        projected: tuple[mx.array, ...] | None = None,
        deferred: list[_DecodeRow] | None = None,
        batch_index: tuple[list[mx.array], mx.array | None] | None = None,
        verify_index_query: mx.array | None = None,
        verify_blocks: list[mx.array] | None = None,
        verify_deferred: list[list[_DecodeRow]] | None = None,
        decode_indices: bool = False,
        compile_gate: bool = False,
        fused_verify: bool = False,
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
            positions = (
                _decode_position(past, length)
                if decode_indices or fused_verify
                else _positions(past, end)
            )
        else:
            if ctx.qsa_group_positions is None:
                raise RuntimeError(
                    "Paged QSA requires M-RoPE compression group positions"
                )
            group_positions = ctx.qsa_group_positions[row]
        # Keep short continuations on the long prompt's Q8 matrix reductions.
        # Position math and all cache writes still use the real segment length.
        short_prefill = self._short_prefill(ctx, x, row, length, past)

        def project(gated: mx.array) -> mx.array:
            # The packed caller projects the gated rows together.
            return gated if projected is not None else inner.o_proj(gated)

        index_projection = None
        projected_qkv = None
        single_decode = projected is None and length == 1 and ctx.is_single_text_decode
        decode_input = single_decode and supports_decode_input(inner, x)
        if projected is not None:
            *projected_qkv, index_projection = projected
        elif decode_input or fused_verify:
            bank_outputs = try_input_bank(inner, x)
            if bank_outputs is not None:
                *projected_qkv, index_projection = bank_outputs
        if fused_verify and projected_qkv is None:
            linears = (
                inner.q_proj,
                inner.k_proj,
                inner.v_proj,
                inner.indexer.index_qk_proj,
            )
            *projected_qkv, index_projection = _verify_inputs.run(
                length,
                lambda: tuple(_verify_projection(proj, x) for proj in linears),
                lambda: tuple(
                    _verify_singleton_projection(proj, x) for proj in linears
                ),
            )
        elif projected_qkv is None and short_prefill:
            *projected_qkv, index_projection = project_prefill_tile(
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
                    single_decode=decode_indices or fused_verify,
                    compact_tail=fused_verify and ctx.qwen4_verify_graph is not None,
                    verify_row=row
                    if row < ctx.num_decode_requests and length > 1
                    else None,
                )
                if batch_index is None
                else batch_index[0][row]
            )

        q, gate = self._project_and_write_kv(
            ctx,
            x,
            row,
            past,
            positions,
            kv_table,
            projected_qkv,
            decode_indices,
            decode_input,
            single_decode,
            fused_verify,
        )

        indexer = inner.indexer
        ratio = indexer.compress_ratio
        complete = end // ratio
        if decode_indices:
            blocks = None
            if complete > indexer.block_topk:
                # A single query sees every key in this exact prefix. Skip
                # both all-true masks without changing score or tie order.
                rotated = _rotate_index_query(indexer, index_query, positions)
                blocks = qsa_selection.decode_index_blocks(
                    indexer, rotated, pool.compressed_keys, compressed_table, complete
                )
            return project(
                self._gather_decode(
                    _DecodeRow(q, gate, kv_table, end, blocks),
                    single_decode=True,
                    compile_gate=compile_gate,
                    step=ctx.qwen4_decode,
                )
            )
        # A chunk that straddles the budget must not switch its entire
        # dense prefix to the indexed kernel. At the first partial block the
        # selected complete blocks still cover the whole budget.
        decode_segment = row < ctx.num_decode_requests
        decode = decode_segment and length == 1
        dense = _dense_prefix_length(
            past, length, ratio, indexer.block_topk, decode=decode_segment
        )
        if decode_segment and length > 1 and ctx.segment_positions is None:
            return self._verify_row(
                ctx,
                x,
                q,
                gate,
                index_query,
                positions,
                past,
                dense,
                kv_table,
                compressed_table,
                project,
                verify_blocks,
                verify_deferred,
                fused_verify,
            )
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
            selection = self._select_sparse_suffix(
                ctx,
                row,
                past,
                end,
                sparse_start,
                compressed_table,
                batch_index,
                index_query,
                positions,
                decode,
            )

        if decode:
            blocks = selection.selected_blocks if selection is not None else None
            selected = _DecodeRow(q, gate, kv_table, end, blocks)
            if deferred is not None:
                deferred.append(selected)
                return None
            return project(
                self._gather_decode(
                    selected, compile_gate=compile_gate, step=ctx.qwen4_decode
                )
            )

        output = self._attend_prefix(
            q, kv_table, past, end, dense, selection, sparse_start, tail_only
        )
        if tail_only and projected is None:
            projected_tail = project(
                _gate_attention(
                    output[:, :, sparse_start:],
                    gate[:, sparse_start:],
                    compile_gate=True,
                )
            )
            return mx.pad(projected_tail, [(0, 0), (sparse_start, 0), (0, 0)])
        gated = _gate_attention(output, gate, compile_gate=True)
        if short_prefill and projected is None:
            return project_prefill_tile(gated, inner.o_proj)[0]
        return project(gated)

    def _project_and_write_kv(
        self,
        ctx,
        x,
        row,
        past,
        positions,
        kv_table,
        projected_qkv,
        decode_indices,
        decode_input,
        single_decode,
        fused_verify,
    ) -> tuple[mx.array, mx.array]:
        inner, pool = self._inner, self._layer_cache
        length = x.shape[1]
        verify = row < ctx.num_decode_requests and length > 1
        if projected_qkv is not None:
            query, key, value = projected_qkv
        elif verify:
            query, key, value = (
                _verify_singleton_projection(linear, x)
                for linear in (inner.q_proj, inner.k_proj, inner.v_proj)
            )
        else:
            tail = ctx.qwen4_final_tail_rows
            if (
                tail
                and length > tail
                and getattr(inner, "_sampled_prefill_tail", False)
                and not inner.training
                and ctx.cu_seqlens == [0, length]
                and not ctx.num_decode_tokens
                and x.dtype == mx.bfloat16
            ):
                query = mx.pad(
                    inner.q_proj(x[:, -tail:]), [(0, 0), (length - tail, 0), (0, 0)]
                )
            else:
                query = inner.q_proj(x)
            key, value = inner.k_proj(x), inner.v_proj(x)
        prepared = None
        if (
            (fused_verify or single_decode)
            and value.shape == key.shape
            and value.dtype == key.dtype
        ):
            prepared = try_decode_qk(
                inner,
                query,
                key,
                value,
                positions,
                verify=fused_verify,
                pack=decode_indices and decode_input,
                step=ctx.qwen4_decode,
            )
        elif (
            _prefill_qk_candidate(ctx, row)
            and value.shape == key.shape
            and value.dtype == key.dtype
        ):
            prepared = try_prefill_qk(inner, query, key, value, positions)
        if isinstance(prepared, PackedDecodeQK):
            q, kv_rows, gate = prepared
        else:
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
            kv_rows = mx.concatenate([k, v], axis=-1)[0].transpose(1, 0, 2)
        pool.kv.write(
            kv_table,
            past,
            kv_rows,
            single_decode=decode_indices or fused_verify,
        )
        return q, gate

    def _verify_row(
        self,
        ctx,
        x,
        q,
        gate,
        index_query,
        positions,
        past,
        dense,
        kv_table,
        compressed_table,
        project,
        verify_blocks,
        verify_deferred,
        fused_verify,
    ) -> mx.array | None:
        inner = self._inner
        indexer, pool = inner.indexer, self._layer_cache
        ratio, length = indexer.compress_ratio, x.shape[1]
        if fused_verify:
            check = _verify_dense if dense == length else _verify_sparse

            def attend_window():
                return self._attend_verify_window(
                    ctx,
                    q,
                    gate,
                    index_query,
                    positions,
                    past,
                    dense,
                    kv_table,
                    compressed_table,
                )

            def packed_projection():
                if dense:
                    return None
                output = self._single_packed_attention(
                    q, index_query, positions, past, kv_table, compressed_table
                )
                if output is None:
                    return None
                return _verify_projection(
                    inner.o_proj, _gate_attention(output, gate, compile_gate=True)
                )

            if check.ready.get(length):
                packed = packed_projection()
                return attend_window() if packed is None else packed
        # Wide windows use regular projections and the same causal QSA
        # tiles. Keep short-window fusion and its first-use probe intact.
        if (
            not dense
            and length > 3
            and ctx.qwen4_mtp_max_seqs
            and ctx.num_decode_requests == len(ctx.offsets) == 1
            and length == ctx.verify_window_q
            and not ctx.all_rows_consumed
        ):
            output = self._single_packed_attention(
                q, index_query, positions, past, kv_table, compressed_table
            )
            if output is not None:
                return _verify_singleton_projection(
                    inner.o_proj, _gate_attention(output, gate)
                )
        # Only queries seeing exactly the same completed index groups may
        # share a score bank. Their visible KV tails remain row-specific.
        group_picks = None
        group_start = dense
        group_end = dense
        share = _share_verify_scores(indexer, index_query)
        pieces = []
        for j in range(length):
            qj, gate_j = q[:, :, j : j + 1], gate[:, j : j + 1]
            visible = past + j + 1
            if j < dense:
                packed = pool.kv.read_prefix(kv_table, visible)
                pieces.append(
                    project(self._attend_decode(qj, gate_j, packed, compile_gate=False))
                )
                continue
            groups_j = visible // ratio
            if verify_blocks is not None:
                blocks = verify_blocks[j]
            else:
                if j == group_end:
                    group_start = j
                    group_end = _verify_score_end(past, j, length, ratio, share=share)
                    batched = group_end > j + 1
                    if batched:
                        logger.info_once("Qwen4 MTP shared index spans active")
                    queries = index_query[j:group_end]
                    pos = positions[..., j:group_end]
                    ends = (
                        mx.arange(visible, past + group_end + 1, dtype=mx.int32)[None]
                        if batched
                        else mx.array([[visible]], dtype=mx.int32)
                    )
                    # Never score against a group closed by a later draft.
                    paged = (
                        self._paged_decode_scores(
                            ctx, compressed_table, queries, pos, groups_j
                        )
                        if not is_verify_window(ctx, x)
                        else None
                    )
                    if paged is not None:
                        logger.info_once(
                            "Qwen4 multi-request verify paged index active"
                        )
                        group_picks = qsa_selection.pick_blocks(
                            indexer, paged, ends, key_len=visible
                        ).selected_blocks
                    else:
                        keys_j = pool.compressed_keys.read_prefix(
                            compressed_table, groups_j
                        )
                        group_picks = qsa_selection.select_blocks(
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
            sparse_row = _DecodeRow(qj, gate_j, kv_table, visible, blocks)
            if verify_deferred is None:
                pieces.append(project(self._gather_decode(sparse_row, verify=True)))
            else:
                verify_deferred[j].append(sparse_row)
        if verify_deferred is not None:
            return None
        reference = mx.concatenate(pieces, axis=1)
        if fused_verify:
            # Both attention paths only read the pages written above.
            verified = check.run(length, attend_window, lambda: reference)
            # The probe checks the reference reduction. Use the same NAX
            # reduction on the first eligible layer as on subsequent calls,
            # including after a process restart with a restored prefix.
            if check.ready.get(length):
                packed = packed_projection()
                if packed is not None:
                    return packed
            return verified
        return reference

    def _select_sparse_suffix(
        self,
        ctx,
        row,
        past,
        end,
        sparse_start,
        compressed_table,
        batch_index,
        index_query,
        positions,
        decode,
    ):
        inner, pool = self._inner, self._layer_cache
        indexer = inner.indexer
        ratio = indexer.compress_ratio
        complete = end // ratio
        query_ends = mx.arange(past + sparse_start + 1, end + 1, dtype=mx.int32)[None]
        scores = None
        precomputed = batch_index[1] if batch_index is not None else None
        if precomputed is not None:
            selection = qsa_selection.make_selection(
                precomputed[row : row + 1], query_ends, query_ends // ratio, end
            )
        else:
            if (
                decode
                and ctx.num_decode_tokens == ctx.num_decode_requests
                and not ctx.is_single_text_decode
            ):
                scores = self._paged_decode_scores(
                    ctx, compressed_table, index_query, positions, complete
                )
            if scores is None:
                keys = pool.compressed_keys.read_prefix(compressed_table, complete)
                selection = qsa_selection.select_blocks(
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
                selection = qsa_selection.pick_blocks(
                    indexer, scores, query_ends, key_len=end
                )
        return selection

    def _attend_prefix(
        self,
        q,
        kv_table,
        past,
        end,
        dense,
        selection,
        sparse_start,
        tail_only,
    ) -> mx.array:
        inner, pool = self._inner, self._layer_cache
        indexer = inner.indexer
        ratio = indexer.compress_ratio
        sparse = None
        if selection is not None:
            sparse_queries = q[:, :, sparse_start:]
            if pool.kv.supports_vector_loads(8):
                view = pool.kv.decode_view(kv_table, end)
                if view is not None:
                    sparse = try_qsa_nax_prefill(
                        sparse_queries,
                        *view,
                        selection.selected_blocks,
                        q_offset=past + sparse_start,
                        scale=inner.scale,
                        block_size=ratio,
                        indices_in_position_order=selection.in_position_order,
                    )

        # Only SDPA and the non-NAX fallback need a materialized prefix.
        parts = []
        dense_rows = 0 if tail_only else dense
        if dense_rows or sparse is None:
            needed = end if sparse is None else past + dense_rows
            packed = pool.kv.read_prefix(kv_table, needed)
            k, v = mx.split(packed.astype(q.dtype).transpose(1, 0, 2)[None], 2, axis=-1)
            if dense_rows:
                parts.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, :dense_rows],
                        k[:, :, : past + dense_rows],
                        v[:, :, : past + dense_rows],
                        scale=inner.scale,
                        mask="causal",
                    )
                )
            if selection is not None and sparse is None:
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
        if sparse is not None:
            parts.append(sparse)
        output = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        if tail_only:
            output = mx.pad(output, [(0, 0), (0, 0), (sparse_start, 0), (0, 0)])
        return output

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
        single_decode: bool = False,
        compact_tail: bool = False,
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
        if single_decode and verify_row is None and tail_length + 1 < ratio:
            # The previous raw keys are already in the ring. Read them only
            # when this token closes the group and needs the pooled mean.
            pool.raw_keys.write(raw_table, tail_length, raw_keys, single_decode=True)
            return query
        if tail_length:
            tail = pool.raw_keys.read_prefix(
                raw_table, tail_length, single_decode=single_decode
            )
            if tail.dtype != raw_keys.dtype:
                tail = tail.astype(raw_keys.dtype)
            raw_keys = mx.concatenate([tail, raw_keys], axis=0)

        complete = raw_keys.shape[0] // ratio
        stop = complete * ratio
        if complete:
            grouped = raw_keys[:stop].reshape(complete, ratio, indexer.head_dim)
            mean = mx.mean(grouped.astype(mx.float32), axis=1).astype(raw_keys.dtype)
            normalized = indexer.k_layernorm(mean)
            if group_positions is None:
                group_positions = (
                    _decode_position(first * ratio)
                    if single_decode
                    else _positions(first, first + complete) * ratio
                )
            rotated = indexer._apply_rope(normalized[None, None], group_positions)[0, 0]
            pool.compressed_keys.write(
                compressed_table, first, rotated, single_decode=single_decode
            )
        if verify_row is None:
            pool.raw_keys.write(raw_table, 0, raw_keys[stop:])
        else:
            # Complete groups are bounded by the visible sequence length.
            # The raw index ring needs its accepted tail committed explicitly.
            pool.verify_tails.append(
                QSARawVerifyTail(
                    verify_row,
                    pool.raw_keys,
                    raw_table,
                    raw_keys,
                    tail_length,
                    ratio,
                    compact_tail,
                )
            )
        return query
