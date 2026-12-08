# SPDX-License-Identifier: Apache-2.0
"""Token masks and sparse logit bias for the MLX sampler."""

from collections.abc import Sequence

import mlx.core as mx
from vllm.sampling_params import SamplingParams

from vllm_metal.v1.sampling.ops.bad_words import matching_bad_word_token_ids
from vllm_metal.v1.sampling_policy import (
    allowed_token_ids_fit_vocab,
    is_valid_native_logit_bias,
    min_tokens_pending,
)


def apply_native_constraints(
    logits: mx.array,
    params: Sequence[SamplingParams],
    output_token_ids: Sequence[list[int]] | None,
) -> mx.array | None:
    """Mask disallowed tokens, including stops before the minimum length.

    Deferred callers pass None after the gate admits static allowlists.
    Committed histories enable suffix matching and stop-token masking.

    Return None when the constraints leave a row without candidates, have
    out-of-vocabulary indices, or require unresolved output history. The
    caller can then use the existing sampler with the original logits.
    """
    vocab_size = logits.shape[-1]
    allowed_rows: list[int] = []
    allowed_ids: list[int] = []
    banned_rows: list[int] = []
    banned_ids: list[int] = []
    histories = (
        output_token_ids if output_token_ids is not None else [None] * len(params)
    )
    for row, (sp, output_ids) in enumerate(zip(params, histories, strict=True)):
        bad_words = sp.bad_words_token_ids
        if bad_words and (output_ids is None or -1 in output_ids):
            return None
        banned: set[int] = set()
        if output_ids is not None:
            banned.update(matching_bad_word_token_ids(bad_words or [], output_ids))
            if min_tokens_pending(sp, len(output_ids)):
                banned.update(sp.all_stop_token_ids)
        if banned and (min(banned) < 0 or max(banned) >= vocab_size):
            return None
        allowed = sp.allowed_token_ids
        if allowed:
            if not allowed_token_ids_fit_vocab(allowed, vocab_size):
                return None
            if banned and all(token_id in banned for token_id in allowed):
                return None
            allowed_rows.extend([row] * len(allowed))
            allowed_ids.extend(allowed)
        elif len(banned) == vocab_size:
            return None
        banned_rows.extend([row] * len(banned))
        banned_ids.extend(banned)
    if not allowed_ids and not banned_ids:
        return logits

    blocked = mx.broadcast_to(
        mx.array([bool(sp.allowed_token_ids) for sp in params])[:, None],
        logits.shape,
    )
    if allowed_ids:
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
