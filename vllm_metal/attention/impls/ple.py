# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE with scheduler-backed short convolution history."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.cache import ArraysCache

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.qwen4_decode import QWEN4_PAGED_DECODE


def is_qwen4_ple(module: nn.Module) -> bool:
    return hasattr(module, "ple_embedding") and hasattr(module, "short_conv_state_len")


@dataclass(frozen=True)
class PLEVerifyRow:
    request_index: int
    slot: int
    cache: ArraysCache


def apply_ple_acceptance(
    state_cache: PagedStateCache, committed_rows: list[int]
) -> None:
    for layer, staged in state_cache.ple_verify_rows.items():
        for row in staged:
            row.cache.commit_speculation([committed_rows[row.request_index]])
        state_cache.write_conv_rows(
            layer,
            mx.concatenate([row.cache[2] for row in staged], axis=0),
            mx.array([row.slot for row in staged], dtype=mx.int32),
        )
    state_cache.ple_verify_rows.clear()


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
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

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
        ids = mx.array(slots, dtype=mx.int32)
        conv_rows = state_cache.gather_conv_rows(cache_idx, ids)
        embedding = self._inner.ple_embedding
        outputs = []
        tails = []
        committed_slots = []
        staged = []
        # mlx-vlm's layer uses ArraysCache entries 2 and 3 for PLE. Each
        # temporary cache sees only one request. Its token history is
        # reconstructed from the request on every step.
        for row, tokens in enumerate(history):
            start, end = boundaries[row : row + 2]
            row_cache = ArraysCache(4)
            row_cache[2] = conv_rows[row : row + 1].astype(hidden_states.dtype)
            prefix = [embedding.eos_token_id] * (embedding.context_len - len(tokens))
            row_cache[3] = mx.array([prefix + tokens], dtype=mx.int64)
            length = end - start
            verify = row < ctx.num_decode_requests and length > 1
            if verify:
                row_cache.start_speculation(length)
            row_mask = (
                mask[:, start:end]
                if isinstance(mask, mx.array) and mask.ndim == 2
                else None
            )
            row_args = (
                hidden_states[:, start:end],
                input_ids[:, start:end],
                row_cache,
                row_mask,
            )
            outputs.append(
                QWEN4_PAGED_DECODE.ple_decode(self._inner, *row_args)
                if row < ctx.num_decode_requests
                else self._inner(*row_args)
            )
            if verify:
                staged.append(PLEVerifyRow(row, slots[row], row_cache))
            else:
                tails.append(row_cache[2])
                committed_slots.append(slots[row])
        if staged:
            state_cache.ple_verify_rows[cache_idx] = staged
        if tails:
            write_ids = mx.array(committed_slots, dtype=mx.int32) if staged else ids
            state_cache.write_conv_rows(
                cache_idx, mx.concatenate(tails, axis=0), write_ids
            )
        return mx.concatenate(outputs, axis=1)
