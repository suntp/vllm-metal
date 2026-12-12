# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE with scheduler-backed short convolution history."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.ple_batch import (
    pack_with_prefixes,
    packed_conv_tail_positions,
    packed_ngram_ids,
)
from vllm_metal.attention.impls.qwen4_verify_projection import (
    project_verify_decode_rows,
)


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
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    @property
    def prefetch_enabled(self) -> bool:
        table = self._inner.ple_embedding.ngram_embedding
        return callable(getattr(table, "prefetch", None)) and getattr(
            table, "prefetch_enabled", False
        )

    def _hash_ids(self, tokens, history, boundaries, *, xp, varlen=True):
        embedding = self._inner.ple_embedding
        params = (
            embedding.layer_multipliers,
            embedding.ngram_heads_vocab_sizes,
            embedding.ngram_heads_offsets,
        )
        if xp is np:
            if self._host_hash_params is None:
                object.__setattr__(
                    self, "_host_hash_params", tuple(np.asarray(p) for p in params)
                )
            params = self._host_hash_params
        return packed_ngram_ids(
            tokens,
            history,
            boundaries,
            params,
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
        self._inner.ple_embedding.ngram_embedding.prefetch(
            self._hash_ids(tokens, history, boundaries, xp=np)
        )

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
        table = embedding.ngram_embedding
        if any(len(tokens) > embedding.context_len for tokens in history):
            raise RuntimeError("Paged PLE n-gram context exceeds the history window")
        xp = np if isinstance(table, QuantizedMMapNGramEmbedding) else mx
        if xp is np:
            tokens = np.asarray(input_ids).astype(np.int64, copy=False)
        else:
            tokens = input_ids.astype(mx.int64)
        # Every selected token has a full context prefix, so no hash window
        # reaches another request, even without an intervening EOS.
        hashed = self._hash_ids(tokens, history, boundaries, xp=xp, varlen=varlen)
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
