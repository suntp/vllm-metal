# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE with scheduler-backed short convolution history."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding
from vllm.logger import init_logger

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PLE_RESIDENT_HOST_MAX_TOKENS,
    PagedAttentionContext,
    get_context,
)
from vllm_metal.attention.impls.ple_batch import (
    pack_with_prefixes,
    packed_conv_tail_positions,
    packed_ngram_ids,
)
from vllm_metal.attention.impls.ple_decode import DecodeRows
from vllm_metal.attention.impls.qwen4_verify_projection import (
    project_verify_decode_rows,
)

logger = init_logger(__name__)


class _VerifyMMapLookup(QuantizedMMapNGramEmbedding):
    """Index a handful of uncached rows without scanning every mmap shard."""

    __slots__ = ("_ends", "_columns")

    def __init__(self, table: QuantizedMMapNGramEmbedding):
        # Keep the stock lookup, including its counters, deduplication, inverse
        # permutation and dequantization. Only this view has a shard index.
        self.__dict__ = table.__dict__
        self._ends = [end for _, end, _ in table._shards]
        self._columns = [
            (start, tuple(np.asarray(arrays[name]) for name in table._tensor_names))
            for start, _, arrays in table._shards
        ]

    def _read_rows(self, row_ids):
        # __call__ has already checked bounds and supplied nonempty unique IDs.
        columns = tuple(
            np.empty((row_ids.size, *col.shape[1:]), dtype=col.dtype)
            for col in self._columns[0][1]
        )
        for i, row in enumerate(row_ids.tolist()):
            start, source = self._columns[bisect_right(self._ends, row)]
            for dst, src in zip(columns, source, strict=True):
                dst[i] = src[row - start]
        self._misses += row_ids.size
        self._bytes += sum(col.nbytes for col in columns)
        return columns


@dataclass(frozen=True)
class PLEVerifyLayer:
    cache_idx: int
    conv_input: mx.array
    boundaries: list[int]
    width: int
    slots: mx.array
    num_decode_requests: int
    varlen: bool = False

    def tails(self, committed_rows: list[int]) -> mx.array:
        positions = packed_conv_tail_positions(
            self.boundaries,
            self.width,
            committed_rows=committed_rows,
            varlen=self.varlen,
        )
        return self.conv_input[:, mx.array(positions, dtype=mx.int32)].reshape(
            self.slots.size, self.width, self.conv_input.shape[-1]
        )


def apply_ple_verify_acceptance(
    state_cache: PagedStateCache, committed_rows: list[int]
) -> None:
    layers = state_cache.ple_verify_stash
    if not layers:
        return
    state_cache.ple_verify_stash = []
    first = layers[0]
    spans = [
        end - start
        for start, end in zip(first.boundaries[:-1], first.boundaries[1:], strict=True)
    ]
    decode_spans = spans[: first.num_decode_requests]
    if len(committed_rows) != len(decode_spans) or any(
        not 1 <= committed <= length
        for committed, length in zip(committed_rows, decode_spans, strict=True)
    ):
        raise ValueError("Committed PLE rows must be within the decode spans")
    accepted = committed_rows + spans[first.num_decode_requests :]
    for layer in layers:
        state_cache.write_conv_rows(layer.cache_idx, layer.tails(accepted), layer.slots)


def is_qwen4_ple(module: nn.Module) -> bool:
    return hasattr(module, "ple_embedding") and hasattr(module, "short_conv_state_len")


class _DecodeMMapTable(QuantizedMMapNGramEmbedding):
    """Leave sorting, dequantization, inverse gather and reshape in mlx-vlm."""

    def _read_rows(self, row_ids):
        ctx = get_context()
        if ctx is not None and not ctx.is_single_text_decode:
            return super()._read_rows(row_ids)
        columns = self.decode_rows.take(row_ids)
        if columns is None:
            return super()._read_rows(row_ids)
        self._misses += len(row_ids)
        self._bytes += sum(column.nbytes for column in columns)
        return columns


class PLEPagedWrapper(nn.Module):
    """Bind the native PLE operator to the scheduled request slices."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_host_hash_params", None)
        object.__setattr__(self, "_verify_lookup", None)
        object.__setattr__(self, "_hash_sources", None)
        object.__setattr__(self, "_decode_table", None)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        self.close_decode_rows()
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    @property
    def prefetch_enabled(self) -> bool:
        table = self._inner.ple_embedding.ngram_embedding
        return callable(getattr(table, "prefetch", None)) and getattr(
            table, "prefetch_enabled", False
        )

    @property
    def can_prefetch_decode(self) -> bool:
        table = self._inner.ple_embedding.ngram_embedding
        return (
            type(table) in (QuantizedMMapNGramEmbedding, _DecodeMMapTable)
            and not table.cache_rows
        )

    def close_decode_rows(self) -> None:
        table = self._decode_table
        if table is not None:
            table.decode_rows.close()
            del table.decode_rows
            table.__class__ = QuantizedMMapNGramEmbedding
            object.__setattr__(self, "_decode_table", None)

    def prefetch_decode(
        self, read_token: Callable[[], int], history: list[int]
    ) -> Future[int] | None:
        embedding = self._inner.ple_embedding
        table = embedding.ngram_embedding
        if self._decode_table is not table:
            self.close_decode_rows()
            # Parallel pread owns its own cache and prefetch policy. Leave
            # the mutable mlx-vlm LRU on its original synchronous path.
            if not self.can_prefetch_decode or type(table) is _DecodeMMapTable:
                return None
            table.decode_rows = DecodeRows(table)
            table.__class__ = _DecodeMMapTable
            object.__setattr__(self, "_decode_table", table)
        return table.decode_rows.submit(
            read_token,
            history,
            self._hash_params(np),
            embedding.eos_token_id,
            embedding.heads_per_ngram,
            embedding.context_len,
        )

    def _hash_params(self, xp):
        embedding = self._inner.ple_embedding
        params = (
            embedding.layer_multipliers,
            embedding.ngram_heads_vocab_sizes,
            embedding.ngram_heads_offsets,
        )
        if xp is np:
            if self._hash_sources is None or any(
                a is not b for a, b in zip(params, self._hash_sources, strict=True)
            ):
                object.__setattr__(
                    self, "_host_hash_params", tuple(np.asarray(p) for p in params)
                )
                object.__setattr__(self, "_hash_sources", params)
            params = self._host_hash_params
        return params

    def _hash_ids(self, tokens, history, boundaries, *, xp, varlen=True):
        embedding = self._inner.ple_embedding
        return packed_ngram_ids(
            tokens,
            history,
            boundaries,
            self._hash_params(xp),
            embedding.eos_token_id,
            embedding.heads_per_ngram,
            embedding.context_len,
            xp=xp,
            varlen=varlen,
        )

    def prefetch(self, chunks: list[tuple[list[int], list[int]]]) -> None:
        if not self.prefetch_enabled or not chunks:
            return
        tokens = np.array(
            [[token for ids, _ in chunks for token in ids]], dtype=np.int64
        )
        history = [tail for _, tail in chunks]
        boundaries = np.cumsum([0, *(len(ids) for ids, _ in chunks)]).tolist()
        self._prefetch_ids(tokens, history, boundaries)

    def _prefetch_ids(self, tokens, history, boundaries) -> np.ndarray:
        hashes = self._hash_ids(tokens, history, boundaries, xp=np)
        self._inner.ple_embedding.ngram_embedding.prefetch(hashes)
        return hashes

    def stage_verification(self, ctx: PagedAttentionContext) -> None:
        """Overlap a resolved draft's mapped reads with the first target layers."""
        host = ctx.qwen4_ple_tokens
        if not (
            host and ctx.ngram_context and ctx.cu_seqlens and self.prefetch_enabled
        ):
            return
        inputs, ids = host
        hashes = self._prefetch_ids(
            np.array([ids], dtype=np.int64), ctx.ngram_context, ctx.cu_seqlens
        )
        if ctx.qwen4_ple_hashes is None:
            ctx.qwen4_ple_hashes = {}
        ctx.qwen4_ple_hashes[id(self)] = inputs, hashes

    @staticmethod
    def _mapped_tokens(
        ctx: PagedAttentionContext, input_ids: mx.array, host_ids: list[int] | None
    ) -> np.ndarray:
        if host_ids is not None:
            return np.array([host_ids], dtype=np.int64)
        prepared = ctx.qwen4_input
        if (
            prepared is not None
            and prepared.ids is input_ids
            and prepared.host_token is not None
        ):
            return np.array([[prepared.host_token.result()]], dtype=np.int64)
        return np.asarray(input_ids).astype(np.int64, copy=False)

    def _lookup_inputs(self, ctx, input_ids, history, boundaries, varlen):
        table = self._inner.ple_embedding.ngram_embedding
        # Match the bound tensor, not just its shape. An async handoff can
        # replace a reservation with a different vector of the same length.
        host = ctx.qwen4_ple_tokens
        host_ids = host[1] if host is not None and host[0] is input_ids else None
        if isinstance(table, QuantizedMMapNGramEmbedding):
            if host_ids is not None and ctx.qwen4_ple_hashes is not None:
                staged = ctx.qwen4_ple_hashes.get(id(self))
                if staged is not None and staged[0] is input_ids:
                    return staged[1], table
            tokens = self._mapped_tokens(ctx, input_ids, host_ids)
            xp = np
        elif (
            host_ids is not None
            and len(host_ids) <= PLE_RESIDENT_HOST_MAX_TOKENS
            and (gather := getattr(table, "_host_gather", None)) is not None
        ):
            tokens = np.array([host_ids], dtype=np.int64)
            xp = np
            table = gather
            logger.info_once("Qwen4 resident PLE host gather active")
        else:
            tokens = input_ids.astype(mx.int64)
            xp = mx
        hashed = self._hash_ids(tokens, history, boundaries, xp=xp, varlen=varlen)
        return hashed, table

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: ArraysCache | None,
        mask: mx.array | None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(hidden_states, input_ids, cache, mask)

        boundaries = ctx.cu_seqlens
        history = ctx.ngram_context
        if boundaries is None or len(boundaries) < 2 or history is None:
            raise RuntimeError(
                "Paged PLE requires packed boundaries and n-gram context"
            )
        num_requests = len(boundaries) - 1
        if len(history) != num_requests:
            raise RuntimeError("Paged PLE requires one n-gram context per request")

        state_cache = self._state_cache
        cache_idx = self._cache_idx
        slots = state_cache.step_slot_ids(ctx, cache_idx, num_requests)
        graph = ctx.qwen4_verify_graph
        ids = (
            graph.slot_ids(slots)
            if graph is not None
            else mx.array(slots, dtype=mx.int32)
        )
        conv_rows = state_cache.gather_conv_rows(cache_idx, ids).astype(
            hidden_states.dtype
        )
        inner = self._inner
        varlen = (
            num_requests > 1
            and not inner.training
            and ctx.segment_positions is None
            and not ctx.qwen4_final_tail_rows
            and hidden_states.ndim == 3
            and hidden_states.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and mx.default_device() == mx.gpu
        )
        embedding = inner.ple_embedding
        if any(len(tokens) > embedding.context_len for tokens in history):
            raise RuntimeError("Paged PLE n-gram context exceeds the history window")
        hashed, table = self._lookup_inputs(ctx, input_ids, history, boundaries, varlen)
        if (
            ctx.qwen4_verify_index_ple
            and type(table) is QuantizedMMapNGramEmbedding
            and not table.cache_rows
            and table._interleaved is None
            and len(table._shards) > 1
        ):
            lookup = self._verify_lookup
            if lookup is None or lookup.__dict__ is not table.__dict__:
                lookup = _VerifyMMapLookup(table)
                object.__setattr__(self, "_verify_lookup", lookup)
            table = lookup
        embeddings = table(hashed).reshape(*hidden_states.shape[:2], -1)
        if ctx.ple_after_lookup is not None:
            stage, ctx.ple_after_lookup = ctx.ple_after_lookup, None
            stage()
        if graph is not None:
            # Both singleton projections consume exactly the same rows.
            rows = [
                mx.contiguous(row)
                for row in mx.split(embeddings, ctx.verify_window_q, axis=1)
            ]
            projected_keys = mx.concatenate(
                [inner.key_proj(row) for row in rows], axis=1
            )
            values = mx.concatenate([inner.value_proj(row) for row in rows], axis=1)
        elif (
            num_requests == ctx.num_decode_requests
            and ctx.num_decode_tokens > ctx.num_decode_requests
        ):
            projected_keys = project_verify_decode_rows(
                inner.key_proj, embeddings, boundaries, ctx.num_decode_requests
            )
            values = project_verify_decode_rows(
                inner.value_proj, embeddings, boundaries, ctx.num_decode_requests
            )
        else:
            projected_keys = inner.key_proj(embeddings)
            values = inner.value_proj(embeddings)
        keys = inner.norm_key(projected_keys).reshape(
            *hidden_states.shape[:-1], inner.hc_count, inner.hidden_size
        )
        queries = inner.norm_query(hidden_states).reshape(keys.shape)
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            inner.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated = (mx.sigmoid(gate) * values[..., None, :]).reshape(hidden_states.shape)
        normed = inner.norm_conv(gated)
        if isinstance(mask, mx.array) and mask.ndim == 2:
            gated = mx.where(mask[..., None], gated, 0)
            normed = mx.where(mask[..., None], normed, 0)

        width = inner.short_conv_state_len
        if graph is not None:
            # The only prefix is the convolution history, so every valid
            # output belongs to this window in order.
            conv_input = mx.concatenate([conv_rows, normed], axis=1)
            convolved = nn.silu(inner.conv1d(conv_input))
        else:
            conv_input, positions = pack_with_prefixes(
                normed, conv_rows, boundaries, xp=mx, varlen=varlen
            )
            convolved = nn.silu(inner.conv1d(conv_input))[:, positions - width]
        if ctx.num_decode_tokens > ctx.num_decode_requests:
            state_cache.ple_verify_stash.append(
                PLEVerifyLayer(
                    cache_idx,
                    conv_input,
                    boundaries,
                    width,
                    ids,
                    ctx.num_decode_requests,
                    varlen,
                )
            )
        else:
            tail_positions = mx.array(
                packed_conv_tail_positions(boundaries, width, varlen=varlen),
                dtype=mx.int32,
            )
            tails = conv_input[:, tail_positions].reshape(conv_rows.shape)
            state_cache.write_conv_rows(cache_idx, tails, ids)
        return gated + convolved
