# SPDX-License-Identifier: Apache-2.0
"""Token masks and sparse logit bias for the MLX sampler."""

from collections.abc import Iterable, Sequence

import mlx.core as mx
from vllm.sampling_params import SamplingParams

from vllm_metal.v1.sampling.ops.bad_words import matching_bad_word_token_ids
from vllm_metal.v1.sampling_policy import (
    is_valid_native_logit_bias,
    min_tokens_pending,
    native_token_mask_is_valid,
)


def apply_native_constraints(
    logits: mx.array,
    params: Sequence[SamplingParams],
    output_token_ids: Sequence[list[int]] | None,
    *,
    output_lengths: Sequence[int] | None = None,
) -> mx.array | None:
    """Mask disallowed tokens, including stops before the minimum length.

    Deferred callers pass the generated lengths without histories.
    An available history also enables bad-word suffix matching.

    Return None when the constraints leave a row without candidates, have
    out-of-vocabulary indices, or require unresolved output history. The
    caller can then use the existing sampler with the original logits.
    """
    vocab_size = logits.shape[-1]
    allowed_rows: list[int] = []
    allowed_ids: list[int] = []
    banned_rows: list[int] = []
    banned_ids: list[int] = []
    histories: Sequence[list[int] | None]
    lengths: Iterable[int]
    if output_token_ids is None:
        if output_lengths is None:
            raise ValueError("Output lengths are required without token histories.")
        histories = [None] * len(params)
        lengths = output_lengths
    else:
        histories = output_token_ids
        lengths = map(len, output_token_ids)
    for row, (sp, output_ids, length) in enumerate(
        zip(params, histories, lengths, strict=True)
    ):
        banned = sp.all_stop_token_ids if min_tokens_pending(sp, length) else set()
        if bad_words := sp.bad_words_token_ids:
            if output_ids is None or -1 in output_ids:
                return None
            banned = banned.union(matching_bad_word_token_ids(bad_words, output_ids))
        allowed = sp.allowed_token_ids
        if not native_token_mask_is_valid(allowed, banned, vocab_size):
            return None
        if allowed:
            allowed_rows.extend([row] * len(allowed))
            allowed_ids.extend(allowed)
        banned_rows.extend([row] * len(banned))
        banned_ids.extend(banned)
    if not allowed_ids:
        if not banned_ids:
            return logits
        # A separate array handle keeps the original logits available for raw scores.
        masked = logits[:]
        masked[mx.array(banned_rows), mx.array(banned_ids)] = -mx.inf
        return masked

    blocked = mx.broadcast_to(
        mx.array([bool(sp.allowed_token_ids) for sp in params])[:, None],
        logits.shape,
    )
    blocked[mx.array(allowed_rows), mx.array(allowed_ids)] = False
    if banned_ids:
        blocked[mx.array(banned_rows), mx.array(banned_ids)] = True
    return mx.where(blocked, -mx.inf, logits)


def apply_native_logit_bias(
    logits: mx.array, params: Sequence[SamplingParams]
) -> mx.array | None:
    """Add finite per-token biases in FP32 without changing masked logits."""
    vocab_size = logits.shape[-1]
    rows: list[int] = []
    token_ids: list[int] = []
    biases: list[float] = []
    for row, sp in enumerate(params):
        for token_id, bias in (sp.logit_bias or {}).items():
            if not is_valid_native_logit_bias(token_id, bias, vocab_size):
                return None
            rows.append(row)
            token_ids.append(token_id)
            biases.append(bias)

    if not biases:
        return logits
    indices = (mx.array(rows, dtype=mx.int32), mx.array(token_ids, dtype=mx.int32))
    return logits.astype(mx.float32).at[indices].add(mx.array(biases, dtype=mx.float32))
