# SPDX-License-Identifier: Apache-2.0
"""Device-resident proposal distributions for native Qwen MTP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import mlx.core as mx
from vllm.logger import init_logger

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
    from vllm_metal.v1.spec_decode import PagedDecodeSegment


logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class _Proposal:
    token: mx.array
    probs: mx.array
    position: int


def _correction_logits(target: mx.array, draft: mx.array) -> mx.array:
    residual = mx.maximum(target - draft, 0)
    # Keep the unselected branch valid when p == q.
    return mx.log(mx.where(mx.any(residual > 0), residual, target))


def rejection_sample(
    target: mx.array,
    draft: mx.array,
    token: int,
    uniform: mx.array,
    key: mx.array,
) -> mx.array:
    """Accept with probability min(1, p[d]/q[d]), else draw from (p-q)+."""
    accept = uniform * draft[token] < target[token]
    correction = mx.random.categorical(_correction_logits(target, draft), key=key)
    return mx.where(accept, token, correction).astype(mx.int32)


@mx.compile
def _sample_proposal(logits, temperature, key):
    scaled = logits.astype(mx.float32) / temperature
    return mx.random.categorical(scaled, key=key), mx.softmax(scaled)


@mx.compile
def _sample_pair(accepted, target, draft, bonus, correction_key, bonus_key):
    # One categorical draw is needed in either case. An accepted draft
    # uses the second target row; a rejected draft uses the residual.
    logits = mx.where(accepted, bonus, _correction_logits(target, draft))
    key = mx.where(accepted, bonus_key, correction_key)
    return mx.random.categorical(logits, key=key).astype(mx.int32)


class QwenDraftSampler:
    """Keep only the latest proposal for each request until verification."""

    def __init__(self, engine_seed: int) -> None:
        self._seed = engine_seed
        self._counter = 0
        self._pending: dict[str, list[_Proposal]] = {}
        self._copies: dict[str, tuple[int, tuple[int, ...]]] = {}

    def record_copy(self, req_id: str, position: int, tokens: Sequence[int]) -> None:
        """A suffix proposal is a point mass, not a model distribution."""
        if req_id in self._pending:
            raise RuntimeError("Conflicting Qwen MTP proposals")
        self._copies[req_id] = position, tuple(tokens)

    def is_copy(self, req_id: str) -> bool:
        return req_id in self._copies

    def validate_copy(
        self, req_id: str, position: int, drafts: tuple[int, ...]
    ) -> None:
        start, expected = self._copies[req_id]
        if start != position or drafts != expected[: len(drafts)]:
            raise RuntimeError("Missing or stale Qwen MTP copy")

    def discard(self, req_id: str) -> None:
        self._pending.pop(req_id, None)
        self._copies.pop(req_id, None)

    def _key(self, state: RequestState, depth: int, *, verify: bool) -> mx.array:
        # Separate the proposal and verification streams from ordinary draws.
        seed = state.sampling_params.seed
        if seed is None:
            self._counter += 1
            return native_sampling_key(
                self._seed, self._counter - 1, domain="mtp_engine"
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
            token, probs = _sample_proposal(
                logits[row],
                mx.array(params.temperature, mx.float32),
                self._key(state, depth, verify=False),
            )
            pending = self._pending.setdefault(req_id, [])
            if len(pending) != depth:
                raise RuntimeError("Qwen MTP proposal depth is out of order")
            pending.append(_Proposal(token, probs, state.generated_tokens + depth))
            tokens.append(token)
        return mx.stack(tokens).astype(mx.int32)

    def roots(self, req_id: str) -> list[mx.array]:
        return [proposal.probs for proposal in self._pending.get(req_id, ())]

    def _proposal(
        self, req_id: str, state: RequestState, depth: int, token: int, vocab_size: int
    ) -> _Proposal:
        pending = self._pending.get(req_id, [])
        if (
            depth >= len(pending)
            or pending[depth].position != state.generated_tokens + depth
        ):
            raise RuntimeError("Missing or stale Qwen MTP proposal distribution")
        proposal = pending[depth]
        if not 0 <= token < vocab_size or proposal.probs.shape != (vocab_size,):
            raise ValueError("Invalid Qwen MTP proposal vocabulary")
        return proposal

    def verify_pairs(
        self,
        logits: mx.array,
        requests: Sequence[tuple[str, RequestState]],
        segments: Sequence[PagedDecodeSegment],
        vocab_size: int,
    ) -> list[list[int]]:
        """Validate, correct or draw the bonus with one host handoff."""
        logger.info_once("Qwen4 probabilistic pair verification active")
        rows = [seg.start_row for seg in segments]
        params = [request.sampling_params for _, request in requests]
        temperatures = mx.array([sp.temperature for sp in params], mx.float32)[:, None]
        first = logits[0, mx.array(rows), :vocab_size].astype(mx.float32)
        target = mx.softmax(first / temperatures, axis=-1)
        work = []
        for i, ((rid, request), seg) in enumerate(zip(requests, segments, strict=True)):
            token = seg.draft_token_ids[0]
            q = self._proposal(rid, request, 0, token, vocab_size)
            key, correction = mx.random.split(self._key(request, 0, verify=True))
            accept = mx.random.uniform(key=key) * q.probs[token] < target[i, token]
            work.append((q, token, accept, correction))

        # Unseeded draws share one stream. Only accepted unseeded requests
        # consume a bonus key, in active-row order, just like verify().
        unseeded = [i for i, sp in enumerate(params) if sp.seed is None]
        if unseeded:
            ranks = mx.cumsum(mx.stack([work[i][2] for i in unseeded]).astype(mx.int32))
            keys = mx.stack(
                [
                    native_sampling_key(
                        self._seed, self._counter + j, domain="mtp_engine"
                    )
                    for j in range(len(unseeded))
                ]
            )
            bonuses = dict(zip(unseeded, keys[mx.maximum(ranks - 1, 0)], strict=True))

        outputs = []
        for i, (q, token, accept, correction) in enumerate(work):
            bonus_key = (
                bonuses[i]
                if params[i].seed is None
                else self._key(requests[i][1], 1, verify=True)
            )
            bonus = (
                logits[0, rows[i] + 1, :vocab_size].astype(mx.float32) / temperatures[i]
            )
            draw = _sample_pair(
                accept, target[i], q.probs, bonus, correction, bonus_key
            )
            outputs.append(
                mx.stack(
                    [mx.where(q.token == token, accept.astype(mx.int32), -1), draw]
                )
            )
        result = mx.stack(outputs).tolist()
        emitted = []
        for i, (accepted, drawn) in enumerate(result):
            if accepted < 0:
                raise RuntimeError("Scheduled Qwen MTP token differs from the proposal")
            self._counter += int(accepted and params[i].seed is None)
            emitted.append([work[i][1], drawn] if accepted else [drawn])
        return emitted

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
            # For a point mass at d, sampling p directly accepts d with
            # probability p[d] and otherwise samples the exact residual.
            if depth == len(drafts) or self.is_copy(req_id):
                tokens.append(
                    mx.random.categorical(scaled[row], key=key).astype(mx.int32)
                )
                continue
            token = drafts[depth]
            proposal = self._proposal(req_id, state, depth, token, batch.vocab_size)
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
