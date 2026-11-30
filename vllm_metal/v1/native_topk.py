# SPDX-License-Identifier: Apache-2.0
"""Chunk bounds for MLX top-k sampling and scoring."""

import mlx.core as mx


def chunked_top_k_candidate_ids(
    logits: mx.array, k: int, chunk_size: int, *, vocab_order: bool = False
) -> mx.array:
    """Return real token IDs containing the kth value and all values above it."""
    rows, vocab_size = logits.shape
    full_vocab = (vocab_size // chunk_size) * chunk_size
    chunks = logits[:, :full_vocab].reshape(rows, -1, chunk_size)
    maxima = mx.max(chunks, axis=-1)
    chunk_ids = mx.argsort(-maxima, axis=-1)[:, :k].astype(mx.int32)
    if vocab_order:
        chunk_ids = mx.sort(chunk_ids, axis=-1)
    # Each omitted chunk is bounded by the maxima of the k chosen chunks.
    ids = (
        chunk_ids[:, :, None] * chunk_size
        + mx.arange(chunk_size, dtype=mx.int32)[None, None, :]
    ).reshape(rows, -1)
    if full_vocab < vocab_size:
        # Include the real tail even when its maximum would not win a chunk.
        tail = mx.broadcast_to(
            mx.arange(full_vocab, vocab_size, dtype=mx.int32)[None, :],
            (rows, vocab_size - full_vocab),
        )
        ids = mx.concatenate([ids, tail], axis=-1)
    return ids
