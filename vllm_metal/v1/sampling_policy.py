# SPDX-License-Identifier: Apache-2.0
"""Shared sampling-feature admission policy for the Metal backends.

One place that decides which sampling features a request or batch uses,
consumed by the MLX native-path gates (:class:`~vllm_metal.v1.sampling_batch.SamplingBatch`),
the greedy-only spec-decode gate, and the MLX score-option and MPS
request-control checks in ``platform.validate_request``. Pure Python: rows
are duck-typed ``SamplingParams``-shaped objects, so this module imports no
MLX, Torch, or model code at module scope and stays importable before vLLM
selects a platform.

RFC #1314's feature x backend x sync/deferred direction without its
undecided pieces (no RNG migration, no generic framework). Each function
documents its own contract; ``tests/test_sampling_policy.py`` pins the
distinctions between callers (API vs tokenized bad_words, prompt vs output
scores, seeded rows, MPS speculation and Omni repetition, pending vs
admitted min_tokens).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams

# Below this temperature vLLM's sampler argmaxes, so the native paths may
# too. SamplingParams clamps 0 < t < 0.01 to 0.01, so normally only exactly
# zero lands here; the epsilon keeps mutated or cloned rows honest.
GREEDY_TEMPERATURE_EPS = 1e-5
_MAX_FP32_VALUE = float.fromhex("0x1.fffffep+127")


def is_greedy_temperature(params: SamplingParams) -> bool:
    """Whether the row's temperature selects argmax sampling."""
    return params.temperature < GREEDY_TEMPERATURE_EPS


def has_penalties(params: SamplingParams) -> bool:
    """Whether any frequency/presence/repetition penalty is non-neutral."""
    return (
        params.frequency_penalty != 0.0
        or params.presence_penalty != 0.0
        or params.repetition_penalty != 1.0
    )


def needs_sample_logprobs(params: SamplingParams) -> bool:
    """Whether the row asks for sample logprobs (top-k or specific tokens).

    ``num_logprobs`` covers both ``logprobs`` and ``logprob_token_ids``.
    Prompt logprobs are gathered before sampling and do not count.
    """
    return params.num_logprobs is not None


def needs_full_vocab_sample_logprobs(params: SamplingParams) -> bool:
    """Whether the row asks for sample logprobs over the whole vocabulary.

    vLLM admits ``logprobs=-1`` when ``--max-logprobs`` is -1 or at least the
    vocabulary size. The MLX runner cannot serve it.
    """
    return params.logprobs == -1


def uses_processed_scores(logprobs_mode: str | None) -> bool:
    """Whether output scores should use logits after sampling processors."""
    return logprobs_mode in ("processed_logprobs", "processed_logits")


def returns_logits(logprobs_mode: str) -> bool:
    """Whether this score mode returns logits without normalization."""
    return logprobs_mode in ("raw_logits", "processed_logits")


def has_token_constraints(params: SamplingParams) -> bool:
    """Whether the row carries hard token constraints.

    Only the tokenized forms constrain sampling: ``allowed_token_ids`` and
    ``bad_words_token_ids`` (API ``bad_words`` is tokenized into the latter
    once a tokenizer is available).
    """
    return bool(params.allowed_token_ids) or bool(params.bad_words_token_ids)


def allowed_token_ids_fit_vocab(token_ids: Sequence[int], vocab_size: int) -> bool:
    """Check that a nonempty allowlist uses model vocabulary IDs."""
    return bool(token_ids) and 0 <= min(token_ids) and max(token_ids) < vocab_size


def native_token_mask_is_valid(
    allowed: Sequence[int] | None, banned: set[int], vocab_size: int
) -> bool:
    """Check index bounds and that the allowlist and bans leave a candidate."""
    if banned and not (0 <= min(banned) and max(banned) < vocab_size):
        return False
    if allowed:
        return allowed_token_ids_fit_vocab(allowed, vocab_size) and (
            not banned or any(token_id not in banned for token_id in allowed)
        )
    return len(banned) < vocab_size


def has_logit_bias(params: SamplingParams) -> bool:
    return bool(params.logit_bias)


def is_valid_native_logit_bias(token_id: int, bias: float, vocab_size: int) -> bool:
    """Check vocabulary bounds and finite FP32 representability."""
    return 0 <= token_id < vocab_size and -_MAX_FP32_VALUE <= bias <= _MAX_FP32_VALUE


def has_structured_outputs(params: SamplingParams) -> bool:
    return getattr(params, "structured_outputs", None) is not None


def _allows_constraints_and_penalties(
    params: SamplingParams,
    allow_constraints: bool,
    allow_penalties: bool,
    deferred_vocab_size: int | None,
) -> bool:
    constrained = has_token_constraints(params)
    penalized = has_penalties(params)
    if penalized and not allow_penalties:
        return False
    if constrained and not allow_constraints:
        allowed = params.allowed_token_ids
        if (
            deferred_vocab_size is None
            or params.bad_words_token_ids
            or not allowed
            or not allowed_token_ids_fit_vocab(allowed, deferred_vocab_size)
        ):
            return False
    return not (constrained or penalized) or not has_structured_outputs(params)


def _allows_sample_logprobs(params: SamplingParams, allow_logprobs: bool) -> bool:
    return not needs_sample_logprobs(params) or (
        allow_logprobs and not needs_full_vocab_sample_logprobs(params)
    )


def min_tokens_pending(params: SamplingParams, output_length: int) -> bool:
    """Whether the row still needs vLLM's min-tokens stop-token mask.

    The processor masks stop tokens only while a row has generated fewer
    than ``min_tokens`` tokens, so rows past the minimum can sample
    natively again.
    """
    return output_length < params.min_tokens


def any_min_tokens_pending(
    sampling_params_list: Sequence[SamplingParams],
    output_lengths: Sequence[int] | None,
) -> bool:
    """Whether any row still needs vLLM's min-tokens stop-token mask.

    ``None`` counts every row as having generated nothing. The reduction
    short-circuits on the first pending row, so an over-long
    ``output_lengths`` list is only rejected by the zip-strict check when
    no earlier row is pending.
    """
    if output_lengths is None:
        output_lengths = [0] * len(sampling_params_list)
    return any(
        min_tokens_pending(params, output_length)
        for params, output_length in zip(
            sampling_params_list, output_lengths, strict=True
        )
    )


def _allows_logit_controls(
    sampling_params_list: Sequence[SamplingParams],
    output_lengths: Sequence[int] | None,
    *,
    allow_controls: bool,
    deferred_vocab_size: int | None,
) -> bool:
    if output_lengths is None:
        output_lengths = [0] * len(sampling_params_list)
    for params, output_length in zip(sampling_params_list, output_lengths, strict=True):
        # With grammar, the Torch min-tokens processor can restore the only
        # surviving stop token. Keep controlled grammar rows on that path.
        if allow_controls and not has_structured_outputs(params):
            continue
        if min_tokens_pending(params, output_length) and (
            deferred_vocab_size is None
            or has_structured_outputs(params)
            or not native_token_mask_is_valid(
                params.allowed_token_ids, params.all_stop_token_ids, deferred_vocab_size
            )
        ):
            return False
        if params.logit_bias and (
            deferred_vocab_size is None
            or has_structured_outputs(params)
            or not all(
                is_valid_native_logit_bias(token_id, bias, deferred_vocab_size)
                for token_id, bias in params.logit_bias.items()
            )
        ):
            return False
    return True


def params_allow_native_greedy(
    sampling_params_list: Sequence[SamplingParams],
    output_lengths: Sequence[int] | None = None,
    *,
    allow_constraints: bool = False,
    allow_penalties: bool = False,
    allow_logprobs: bool = False,
    allow_controls: bool = False,
    deferred_vocab_size: int | None = None,
) -> bool:
    """Whether MLX argmax matches *sampling_params_list* exactly.

    Greedy temperature with no candidate filters (top-k/top-p).
    Synchronous callers can opt into score gathering, history processors,
    logit bias and the pending min-tokens mask. Passing a vocabulary size
    admits verified allowlists, logit bias and minimum-length masks to deferred sampling. An omitted
    ``output_lengths`` counts every row as having generated nothing.
    """
    return _allows_logit_controls(
        sampling_params_list,
        output_lengths,
        allow_controls=allow_controls,
        deferred_vocab_size=deferred_vocab_size,
    ) and all(
        is_greedy_temperature(params)
        and params.top_k <= 0
        and params.top_p == 1.0
        and _allows_sample_logprobs(params, allow_logprobs)
        and _allows_constraints_and_penalties(
            params, allow_constraints, allow_penalties, deferred_vocab_size
        )
        for params in sampling_params_list
    )


def params_allow_native_random(
    sampling_params_list: Sequence[SamplingParams],
    output_lengths: Sequence[int] | None = None,
    *,
    allow_seed: bool = False,
    allow_constraints: bool = False,
    allow_penalties: bool = False,
    allow_logprobs: bool = False,
    allow_controls: bool = False,
    deferred_vocab_size: int | None = None,
) -> bool:
    """Whether the native MLX sampler supports *sampling_params_list*.

    Requests must use plain temperature/top-k/top-p/min-p sampling; the
    mask is built per row, so rows may mix greedy (temperature 0) with
    random sampling and differ in top-k/top-p/min-p. Seeded rows need
    ``allow_seed`` (their keys are derived from the seed and output
    position). Requests with structured outputs stay on the torch path.
    Synchronous callers can opt into score gathering, history processors,
    logit bias and the pending min-tokens mask. Passing a vocabulary size
    admits verified allowlists, logit bias and minimum-length masks to deferred sampling. An empty batch has no rows.
    """
    if not sampling_params_list:
        return False
    return _allows_logit_controls(
        sampling_params_list,
        output_lengths,
        allow_controls=allow_controls,
        deferred_vocab_size=deferred_vocab_size,
    ) and all(
        (allow_seed or params.seed is None)
        and _allows_sample_logprobs(params, allow_logprobs)
        and not has_structured_outputs(params)
        and _allows_constraints_and_penalties(
            params, allow_constraints, allow_penalties, deferred_vocab_size
        )
        for params in sampling_params_list
    )


def unsupported_mlx_scoring_option(
    params: SamplingParams,
) -> tuple[str, str] | None:
    """``(parameter, description)`` of the first score request MLX rejects.

    Checked at admission so the request gets a 400 instead of reaching the
    runner, where ``logprobs=-1`` raises inside ``sample_tokens`` and is
    fatal to the engine. MPS serves both through MRv2.
    """
    if params.prompt_logprob_start:
        return "prompt_logprob_start", "prompt_logprob_start"
    if needs_full_vocab_sample_logprobs(params):
        return "logprobs", "logprobs=-1"
    return None


def unsupported_request_controls(
    params: SamplingParams,
    *,
    speculative: bool = False,
    allow_repetition_penalty: bool = False,
) -> list[str]:
    """Names of sampling controls the MPS backend cannot apply, in order.

    These are the logits-processor-backed controls; model-specific
    restrictions (diffusion, pooling) stay with their owners. ``bad_words``
    is the API field, read before tokenization fills
    ``bad_words_token_ids``. Under MPS speculation any non-zero temperature
    is unverifiable, so it is rejected exactly (not by the greedy
    epsilon). ``min_tokens`` is rejected at admission, before any output
    length exists to make it pending-aware. The MPS sampler has no penalty
    processors, so all three penalties are listed; repetition_penalty is
    exempted with ``allow_repetition_penalty`` for Omni models, which apply
    it in model code.
    """
    controls = [
        name
        for name, enabled in (
            ("temperature", params.temperature != 0 and speculative),
            ("presence_penalty", params.presence_penalty != 0),
            ("frequency_penalty", params.frequency_penalty != 0),
            (
                "repetition_penalty",
                params.repetition_penalty != 1 and not allow_repetition_penalty,
            ),
            ("allowed_token_ids", bool(params.allowed_token_ids)),
            ("bad_words", bool(params.bad_words)),
            ("logit_bias", bool(params.logit_bias)),
            ("min_tokens", params.min_tokens > 0),
        )
        if enabled
    ]
    controls.extend(
        name
        for name in ("logprob_token_ids", "structured_outputs")
        if getattr(params, name, None) is not None
    )
    return controls
