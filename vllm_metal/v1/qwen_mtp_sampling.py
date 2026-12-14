# SPDX-License-Identifier: Apache-2.0
"""Device-resident proposal distributions for native Qwen MTP."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, cast

import mlx.core as mx

from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    _SamplingResult,
    native_sampling_key,
)
from vllm_metal.v1.sampling_policy import (
    is_greedy_temperature,
    returns_logits,
    uses_processed_scores,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm_metal.v1.model_runner import RequestState


@dataclass(frozen=True, slots=True)
class _Proposal:
    token: mx.array
    probs: mx.array
    position: int


def rejection_sample(
    target: mx.array,
    draft: mx.array,
    token: int,
    uniform: mx.array,
    key: mx.array,
) -> mx.array:
    """Accept with probability min(1, p[d]/q[d]), else draw from (p-q)+."""
    accept = uniform * draft[token] < target[token]
    residual = mx.maximum(target - draft, 0)
    # Keep the unselected branch valid when p == q.
    weights = mx.where(mx.any(residual > 0), residual, target)
    correction = mx.random.categorical(mx.log(weights), key=key)
    return mx.where(accept, token, correction).astype(mx.int32)


class QwenDraftSampler:
    """Keep only the latest proposal for each request until verification."""

    def __init__(self, engine_seed: int) -> None:
        self._seed = engine_seed
        self._counter = count()
        self._pending: dict[str, list[_Proposal]] = {}

    def discard(self, req_id: str) -> None:
        self._pending.pop(req_id, None)

    def _key(self, state: RequestState, depth: int, *, verify: bool) -> mx.array:
        # Separate the proposal and verification streams from ordinary draws.
        seed = state.sampling_params.seed
        if seed is None:
            return native_sampling_key(
                self._seed, next(self._counter), domain="mtp_engine"
            )
        return native_sampling_key(
            seed,
            state.generated_tokens + depth,
            domain="mtp_verify" if verify else "mtp_draft",
        )

    def propose(
        self, logits: mx.array, requests: Sequence[tuple[str, RequestState]], depth: int
    ) -> mx.array:
        tokens = []
        for row, (req_id, state) in enumerate(requests):
            params = state.sampling_params
            if is_greedy_temperature(params):
                tokens.append(mx.argmax(logits[row]))
                continue
            # vLLM's proposal uses temperature only. Filters apply to p below.
            scaled = logits[row].astype(mx.float32) / params.temperature
            token = mx.random.categorical(
                scaled, key=self._key(state, depth, verify=False)
            )
            pending = self._pending.setdefault(req_id, [])
            if len(pending) != depth:
                raise RuntimeError("Qwen MTP proposal depth is out of order")
            pending.append(
                _Proposal(token, mx.softmax(scaled), state.generated_tokens + depth)
            )
            tokens.append(token)
        return mx.stack(tokens).astype(mx.int32)

    def roots(self, req_id: str) -> list[mx.array]:
        return [proposal.probs for proposal in self._pending.get(req_id, ())]

    def verify(
        self,
        logits: mx.array,
        requests: Sequence[tuple[str, RequestState]],
        draft_ids: Sequence[tuple[int, ...]],
        depth: int,
        batch: SamplingBatch,
        logprobs_mode: str | None,
    ) -> _SamplingResult:
        """Verify one active depth, including any shorter rows' bonus draws."""
        raw = logits[:, : batch.vocab_size]
        params = batch.sampling_params_list
        scaled = (
            raw.astype(mx.float32)
            / mx.array([sp.temperature for sp in params], dtype=mx.float32)[:, None]
        )
        if any(
            0 < sp.top_k < batch.vocab_size or sp.top_p < 1 or sp.min_p > 0
            for sp in params
        ):
            values, ids = SamplingBatch._sorted_candidate_logits(
                scaled,
                [sp.top_k for sp in params],
                [sp.top_p for sp in params],
                [sp.min_p for sp in params],
            )
            scaled = mx.put_along_axis(
                mx.full(scaled.shape, -mx.inf), ids, values, axis=-1
            )

        target = mx.softmax(scaled, axis=-1)
        tokens = []
        for row, ((req_id, state), drafts) in enumerate(
            zip(requests, draft_ids, strict=True)
        ):
            key = self._key(state, depth, verify=True)
            if depth == len(drafts):
                tokens.append(
                    mx.random.categorical(scaled[row], key=key).astype(mx.int32)
                )
                continue
            pending = self._pending.get(req_id, [])
            if (
                depth >= len(pending)
                or pending[depth].position != state.generated_tokens + depth
            ):
                raise RuntimeError("Missing or stale Qwen MTP proposal distribution")
            proposal = pending[depth]
            token = drafts[depth]
            if not 0 <= token < batch.vocab_size or proposal.probs.shape != (
                batch.vocab_size,
            ):
                raise ValueError("Invalid Qwen MTP proposal vocabulary")
            accept_key, correction_key = mx.random.split(key)
            result = rejection_sample(
                target[row],
                proposal.probs,
                token,
                mx.random.uniform(key=accept_key),
                correction_key,
            )
            # Check the scheduler handoff without another device synchronization.
            tokens.append(mx.where(proposal.token == token, result, -1))
        emitted = mx.stack(tokens)
        scores = None
        if logprobs_mode is not None:
            distribution = scaled if uses_processed_scores(logprobs_mode) else raw
            scores = SamplingBatch.gather_native_scores(
                distribution,
                mx.maximum(emitted, 0),
                params,
                logits_mode=returns_logits(logprobs_mode),
            ).tolists()
        ids_out = cast(list[int], emitted.tolist())
        if -1 in ids_out:
            raise RuntimeError("Scheduled Qwen MTP token differs from the proposal")
        return _SamplingResult(ids_out, scores)
