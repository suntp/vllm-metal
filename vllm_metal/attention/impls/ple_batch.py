# SPDX-License-Identifier: Apache-2.0
"""Packed PLE history and identical NumPy/MLX n-gram hashing."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from itertools import chain, pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_metal import envs

if TYPE_CHECKING:
    import mlx.core as mx


def next_prefill_chunk(token_ids, prompt_len, start, scheduled, context_len, *, budget):
    """Predict up to budget next prompt tokens and their unpadded history tail."""
    end = start + scheduled
    if (
        scheduled <= 0
        or budget <= 0
        or end >= prompt_len
        or len(token_ids) < prompt_len
    ):
        return None
    return (
        token_ids[end : min(end + budget, prompt_len)],
        token_ids[max(0, end - context_len) : end],
    )


def packed_ngram_ids(
    tokens, history, boundaries, params, eos, heads, width, *, xp=np, varlen=True
):
    """Hash request-local tokens with the same EOS padding on every path."""
    if varlen and envs.VLLM_METAL_QWEN4_PLE_VARLEN and len(history) > 1:
        counts = np.fromiter(map(len, history), dtype=np.int32)
        prefix = np.full((len(history), width), eos, dtype=np.int64)
        prefix[np.arange(width) >= width - counts[:, None]] = np.fromiter(
            chain.from_iterable(history), dtype=np.int64
        )
        prefixes = xp.array(prefix, dtype=xp.int64)
    else:
        prefixes = xp.array(
            [[eos] * (width - len(tail)) + tail for tail in history], dtype=xp.int64
        )
    if (
        xp is np
        and tokens.shape == (1, len(history))
        and len(boundaries) == len(history) + 1
        and all(pos == i for i, pos in enumerate(boundaries))
        and len(params[0]) == width + 1
    ):
        # Accumulate all n-gram orders in one pass. An EOS in the
        # history hides older ancestors, never the current token.
        multipliers, sizes, offsets = params
        keys = np.empty((len(history), width + 1), dtype=np.int64)
        keys[:, 0] = tokens[0]
        prior = keys[:, 1:]
        prior[:] = prefixes[:, ::-1]
        prior[np.logical_or.accumulate(prior == eos, axis=1)] = eos
        keys *= multipliers
        np.bitwise_xor.accumulate(keys, axis=1, out=keys)
        ids = prior[:, :, None] % sizes.reshape(width, heads) + offsets.reshape(
            width, heads
        )
        return ids.reshape(1, len(history), width * heads)
    packed, positions = pack_with_prefixes(
        tokens, prefixes, boundaries, xp=xp, varlen=varlen
    )
    return ngram_ids(packed, *params, eos, heads, xp=xp)[:, positions]


@lru_cache(maxsize=32)
def _pack_indices(
    boundaries: tuple[int, ...], width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map [all prefixes, all tokens] to request order without caching values."""
    cu = np.asarray(boundaries, dtype=np.int32)
    prefix_count = width * (len(cu) - 1)
    history = np.arange(prefix_count, dtype=np.int32)
    tokens = np.arange(cu[-1], dtype=np.int32)
    positions = tokens + np.repeat(
        np.arange(1, len(cu), dtype=np.int32) * width, np.diff(cu)
    )
    indices = np.empty(prefix_count + cu[-1], dtype=np.int32)
    indices[history + np.repeat(cu[:-1], width)] = history
    indices[positions] = prefix_count + tokens
    return indices, positions


def gather_with_prefixes(
    values: mx.array | np.ndarray,
    prefixes: mx.array | np.ndarray,
    boundaries: Sequence[int],
    *,
    xp: Any,
) -> tuple[mx.array | np.ndarray, mx.array | np.ndarray]:
    indices, positions = _pack_indices(tuple(boundaries), prefixes.shape[1])
    history = prefixes.reshape(1, -1, *prefixes.shape[2:])
    source = xp.concatenate((history, values), axis=1)
    return xp.take(source, xp.array(indices), axis=1), xp.array(positions)


def pack_with_prefixes(values, prefixes, boundaries, *, xp=np, varlen=True):
    """Prepend each request's history and return its scheduled-token positions."""
    if (
        varlen
        and envs.VLLM_METAL_QWEN4_PLE_VARLEN
        and len(boundaries) > 2
        and prefixes.shape[0] == len(boundaries) - 1
        and values.shape[:2] == (1, boundaries[-1])
        and boundaries[0] == 0
        and all(a < b for a, b in pairwise(boundaries))
    ):
        return gather_with_prefixes(values, prefixes, boundaries, xp=xp)
    parts, positions = [], []
    width = prefixes.shape[1]
    for row, (start, end) in enumerate(
        zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        parts.extend((prefixes[row : row + 1], values[:, start:end]))
        positions.extend(range(start + (row + 1) * width, end + (row + 1) * width))
    return xp.concatenate(parts, axis=1), xp.array(positions, dtype=xp.int32)


def conv_tail_indices(
    boundaries: Sequence[int],
    width: int,
    committed_rows: Sequence[int] | None = None,
) -> np.ndarray:
    cu = np.asarray(boundaries, dtype=np.int32)
    ends = cu[1:]
    if committed_rows is not None:
        counts = np.asarray(committed_rows, dtype=np.int32)
        if counts.shape != ends.shape or np.any((counts < 0) | (counts > np.diff(cu))):
            raise ValueError("Committed PLE rows exceed the packed request span")
        ends = cu[:-1] + counts
    return np.repeat(ends, width) + np.arange(len(ends) * width, dtype=np.int32)


def packed_conv_tail_positions(boundaries, width, *, committed_rows=None, varlen=True):
    """Select each PLE convolution tail at the committed span end.

    Offsets refer to the original packed input, not a repacked accepted batch.
    A committed decode span includes its incoming anchor row. None preserves
    the current behavior of committing every scheduled row.
    """
    if varlen and envs.VLLM_METAL_QWEN4_PLE_VARLEN and len(boundaries) > 2:
        return conv_tail_indices(boundaries, width, committed_rows).tolist()
    if committed_rows is None:
        return [
            i
            for row, end in enumerate(boundaries[1:])
            for i in range(end + row * width, end + (row + 1) * width)
        ]
    spans = zip(boundaries[:-1], boundaries[1:], strict=True)
    positions = []
    for row, ((start, end), committed) in enumerate(
        zip(spans, committed_rows, strict=True)
    ):
        if not 0 <= committed <= end - start:
            raise ValueError("Committed PLE rows exceed the packed request span")
        tail_start = start + row * width + committed
        positions.extend(range(tail_start, tail_start + width))
    return positions


def ngram_ids(tokens, multipliers, sizes, offsets, eos, heads_per_ngram, *, xp=np):
    """Hash int64 tokens; EOS resets history *after* its own position."""
    positions = xp.arange(tokens.shape[1], dtype=xp.int64)
    eos_positions = xp.where(tokens == eos, positions, -1)
    inclusive = (
        np.maximum.accumulate(eos_positions, axis=1)
        if xp is np
        else xp.cummax(eos_positions, axis=1)
    )
    previous_eos = xp.concatenate(
        (xp.full((tokens.shape[0], 1), -1, dtype=xp.int64), inclusive[:, :-1]),
        axis=1,
    )

    def predecessors():
        for shift in range(1, len(multipliers)):
            source = positions - shift
            yield xp.where(
                source[None] > previous_eos, tokens[:, xp.maximum(source, 0)], eos
            )

    return _hash_columns(
        tokens, predecessors(), multipliers, sizes, offsets, heads_per_ngram, xp
    )


def _hash_columns(tokens, history, multipliers, sizes, offsets, heads_per_ngram, xp):
    mixed = tokens * multipliers[0]
    blocks = []
    for shift, shifted in enumerate(history, 1):
        mixed = xp.bitwise_xor(mixed, shifted * multipliers[shift])
        start = (shift - 1) * heads_per_ngram
        end = start + heads_per_ngram
        blocks.append(mixed[..., None] % sizes[start:end] + offsets[start:end])
    return xp.concatenate(blocks, axis=-1)
