# SPDX-License-Identifier: Apache-2.0
"""Packed PLE history and identical NumPy/MLX n-gram hashing."""

import numpy as np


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


def packed_ngram_ids(tokens, history, boundaries, params, eos, heads, width, *, xp=np):
    """Hash request-local tokens with the same EOS padding on every path."""
    prefixes = xp.array(
        [[eos] * (width - len(tail)) + tail for tail in history], dtype=xp.int64
    )
    packed, positions = pack_with_prefixes(tokens, prefixes, boundaries, xp=xp)
    return ngram_ids(packed, *params, eos, heads, xp=xp)[:, positions]


def pack_with_prefixes(values, prefixes, boundaries, *, xp=np):
    """Prepend each request's history and return its scheduled-token positions."""
    parts, positions = [], []
    width = prefixes.shape[1]
    for row, (start, end) in enumerate(
        zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        parts.extend((prefixes[row : row + 1], values[:, start:end]))
        positions.extend(range(start + (row + 1) * width, end + (row + 1) * width))
    return xp.concatenate(parts, axis=1), xp.array(positions, dtype=xp.int32)


def packed_conv_tail_positions(boundaries, width, *, committed_rows=None):
    """Select each PLE convolution tail at the committed span end.

    Offsets refer to the original packed input, not a repacked accepted batch.
    A committed decode span includes its incoming anchor row. None preserves
    the current behavior of committing every scheduled row.
    """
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
    mixed = tokens * multipliers[0]
    blocks = []
    for shift in range(1, len(multipliers)):
        source = positions - shift
        shifted = xp.where(
            source[None] > previous_eos, tokens[:, xp.maximum(source, 0)], eos
        )
        mixed = xp.bitwise_xor(mixed, shifted * multipliers[shift])
        start = (shift - 1) * heads_per_ngram
        end = start + heads_per_ngram
        blocks.append(mixed[..., None] % sizes[start:end] + offsets[start:end])
    return xp.concatenate(blocks, axis=-1)
