# SPDX-License-Identifier: Apache-2.0
"""Speculative decode ownership for the Metal paged target path."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

import mlx.core as mx
import numpy as np
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import DraftTokenIds, LogprobsLists

from vllm_metal import envs
from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
from vllm_metal.v1.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.native_logprobs import gather_native_logprobs
from vllm_metal.v1.proposer import DraftEligibility, PendingDraftIds
from vllm_metal.v1.qwen_mtp_proposer import is_qwen_mtp
from vllm_metal.v1.qwen_mtp_sampling import QwenDraftSampler
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    _SamplingResult,
    sample_from_logits,
)
from vllm_metal.v1.sampling_policy import (
    has_structured_outputs,
    is_greedy_temperature,
    params_allow_native_greedy,
    params_allow_native_random,
    returns_logits,
)

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.sampling_params import SamplingParams

    from vllm_metal.v1.model_runner import RequestState
    from vllm_metal.v1.sampling import Sampler


class _PagedDecodeStateLike(Protocol):
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]


class _SpecDecodeRequestStateLike(Protocol):
    sampling_params: Any
    generated_tokens: int


class _SpecDecodePrefillLike(Protocol):
    req_id: str
    token_ids: Sequence[int]
    block_ids: Sequence[Sequence[int]]
    start_pos: int


def _reached_stop(
    params: SamplingParams, generated_tokens: int, sampled_ids: Sequence[int]
) -> bool:
    # vLLM leaves eos_token_id unset for ignore_eos. Explicit stops still apply.
    return (
        (params.max_tokens is not None and generated_tokens >= params.max_tokens)
        or params.eos_token_id in sampled_ids
        or any(token in (params.stop_token_ids or ()) for token in sampled_ids)
    )


def committed_greedy_ids(
    state: RequestState, ids: list[int], commit_mode: str | None
) -> list[int]:
    """Clip each Qwen4 result before applying any common commit limit."""
    if commit_mode is None:
        return ids
    # Verification precedes the runner's output-count update. Keep the stop
    # token itself, but never commit a following draft or bonus row.
    for count in range(1, len(ids)):
        if _reached_stop(
            state.sampling_params, state.generated_tokens + count, ids[:count]
        ):
            return ids[:count]
    return ids


@dataclass(frozen=True, slots=True)
class PagedDecodeSegment:
    """Logits-row metadata for one paged decode request.

    ``input_token_ids`` is the target-model verification span:
    ``[last_token, *draft_token_ids]``. Each input token produces one logits
    row; draft rows verify scheduled draft tokens, and the final row is the
    bonus token if all drafts are accepted.
    """

    req_id: str
    input_token_ids: tuple[int, ...]
    start_row: int
    num_query_tokens: int
    draft_token_ids: tuple[int, ...]
    cache_start_pos: int
    block_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.start_row < 0:
            raise ValueError("start_row must be non-negative")
        if self.num_query_tokens != len(self.input_token_ids):
            raise ValueError("num_query_tokens must match input_token_ids")
        if self.num_query_tokens != len(self.draft_token_ids) + 1:
            raise ValueError(
                "num_query_tokens must include one bonus row after draft tokens"
            )

    @property
    def draft_verification_rows(self) -> tuple[int, ...]:
        return tuple(range(self.start_row, self.start_row + len(self.draft_token_ids)))

    @property
    def bonus_row(self) -> int:
        return self.start_row + len(self.draft_token_ids)


def gather_verified_logprobs(
    logits: mx.array,
    scored_spans: dict[int, tuple[int, list[int], int]],
    logprobs_mode: str,
) -> dict[int, LogprobsLists]:
    """Gather (target start row, emitted tokens, top-k) spans in one MLX batch."""
    target_rows: list[int] = []
    token_ids: list[int] = []
    topks: list[int] = []
    slices: dict[int, tuple[int, int]] = {}
    for index, (start, emitted, topk) in scored_spans.items():
        length = len(emitted)
        slices[index] = (len(token_ids), length)
        target_rows.extend(range(start, start + length))
        token_ids.extend(emitted)
        topks.extend([topk] * length)
    scores = gather_native_logprobs(
        logits[0, mx.array(target_rows)],
        mx.array(token_ids),
        topks,
        logits_mode=returns_logits(logprobs_mode),
    ).tolists()
    return {
        index: scores.slice_request(start, n) for index, (start, n) in slices.items()
    }


def greedy_pair_lengths(
    requests: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
    segments: Sequence[PagedDecodeSegment],
    targets: mx.array,
) -> mx.array:
    """Count committed rows for unscored K=1 pairs without a host read.

    The first target either rejects the draft (one row) or matches it.
    In the latter case the scheduled token already tells us whether a
    stop or the length limit excludes the bonus row.
    """
    accepted = targets[::2] == mx.array(
        pair_bonus_drafts(requests, segments), dtype=mx.int32
    )
    return accepted.astype(mx.int32) + 1


def pair_bonus_drafts(
    requests: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
    segments: Sequence[PagedDecodeSegment],
) -> list[int]:
    """Return an impossible draft where a stop forbids the next draw."""
    eligible = []
    for (_, state), segment in zip(requests, segments, strict=True):
        (draft,) = segment.draft_token_ids
        stop = _reached_stop(
            state.sampling_params, state.generated_tokens + 1, (draft,)
        )
        eligible.append(-1 if stop else draft)
    return eligible


def can_bind_async_pairs(schedule: SchedulerOutput, ids: tuple[str, ...]) -> bool:
    """One real draft per anchor fits even when the scheduler reserved more."""
    slots = schedule.scheduled_spec_decode_tokens
    counts = schedule.num_scheduled_tokens
    return (
        len(slots) == len(counts) == len(ids)
        and schedule.total_num_scheduled_tokens == sum(counts.values())
        and all(
            (row := slots.get(rid))
            and counts.get(rid) == len(row) + 1
            and row.count(-1) == len(row)
            for rid in ids
        )
    )


def _worker_schedule(
    schedule: SchedulerOutput, drafts: dict[str, list[int]]
) -> SchedulerOutput:
    # The Metal scheduler attaches extra prompt checkpoint destinations at
    # runtime. dataclasses.replace would silently drop these non-field attributes.
    worker = copy(schedule)
    worker.scheduled_spec_decode_tokens = drafts
    return worker


def resolve_async_drafts(
    scheduler_output: SchedulerOutput,
    proposals: DraftTokenIds | None,
) -> SchedulerOutput:
    """Resolve AsyncScheduler's draft slots for the worker's forward."""
    slots_by_request = scheduler_output.scheduled_spec_decode_tokens
    if not slots_by_request:
        return scheduler_output

    proposed = (
        dict(zip(proposals.req_ids, proposals.draft_token_ids, strict=True))
        if proposals is not None
        else {}
    )
    # MRv2 sends both newly admitted and recomputing requests as new requests.
    continuing = set(scheduler_output.scheduled_cached_reqs.req_ids)
    retired = scheduler_output.finished_req_ids | (
        scheduler_output.preempted_req_ids or set()
    )
    effective_drafts: dict[str, list[int]] = {}
    effective_counts = scheduler_output.num_scheduled_tokens.copy()
    unused_slots: dict[str, int] = {}
    for req_id, slots in slots_by_request.items():
        width = len(slots)
        if slots.count(-1) != width or effective_counts.get(req_id) != width + 1:
            raise ValueError(f"Invalid async draft slots for {req_id!r}")
        draft = (
            proposed.get(req_id, [])[:width]
            if req_id in continuing and req_id not in retired
            else []
        )
        if draft:
            effective_drafts[req_id] = draft
        if len(draft) < width:
            unused_slots[req_id] = width - len(draft)
        effective_counts[req_id] = 1 + len(draft)

    # UniProc shares the original output with AsyncScheduler. Its update still
    # needs the reserved width to roll back computed tokens and placeholders.
    # Unused slots count as rejected for accounting, but were never proposals.
    scheduler_output.num_invalid_spec_tokens = unused_slots or None
    worker = _worker_schedule(scheduler_output, effective_drafts)
    worker.num_scheduled_tokens = effective_counts
    worker.total_num_scheduled_tokens -= sum(unused_slots.values())
    worker.num_invalid_spec_tokens = None
    return worker


def bind_async_pairs(
    pending: PendingDraftIds,
    segments: tuple[PagedDecodeSegment, ...],
    schedule: SchedulerOutput,
) -> tuple[mx.array, tuple[PagedDecodeSegment, ...], SchedulerOutput]:
    """Join the device vector to its anchors after page and state preparation.

    The target can consume the original vector. Host PLE, stop checks and
    sampling share a single read of the same drafts in request order.
    """
    vector = pending.packed
    if (
        vector is None
        or vector.size != len(segments)
        or tuple(pending.rows) != tuple(s.req_id for s in segments)
        or any(s.num_query_tokens != 2 for s in segments)
    ):
        raise RuntimeError("Invalid resident MTP layout")
    inputs = pending.next_rows
    if inputs is None:
        anchors = mx.array([s.input_token_ids[0] for s in segments], mx.int32)
        inputs = mx.stack([anchors, vector.reshape(-1).astype(mx.int32)], axis=1)
    drafts = pending.resolve()
    mapping = dict(zip(drafts.req_ids, drafts.draft_token_ids, strict=True))
    bound = tuple(
        replace(
            s,
            draft_token_ids=tuple(mapping[s.req_id]),
            input_token_ids=(s.input_token_ids[0], *mapping[s.req_id]),
        )
        for s in segments
    )
    return (
        inputs.reshape(1, -1),
        bound,
        _worker_schedule(schedule, mapping),
    )


class SpeculativeDecodeController:
    """Owns Metal's current target-side speculative decode contract."""

    def __init__(
        self,
        speculative_config: SpeculativeConfig | None = None,
        *,
        use_async_scheduling: bool = False,
        max_num_seqs: int = 1,
        engine_seed: int = 0,
    ) -> None:
        self._qwen_mtp = is_qwen_mtp(speculative_config) or uses_qwen4_verifier(
            speculative_config
        )
        # Bind both proposal and target kernels to the same engine policy.
        # Zero selects ordinary decode, one selects singleton verification.
        self.qwen4_mtp_max_seqs = (
            max_num_seqs if uses_qwen4_verifier(speculative_config) else 0
        )
        self.draft_sampler = (
            QwenDraftSampler(
                engine_seed,
                temperature_scale=getattr(
                    speculative_config, "draft_temperature_scale", None
                ),
            )
            if self.qwen4_mtp_max_seqs
            and getattr(speculative_config, "draft_sample_method", None)
            == "probabilistic"
            else None
        )
        self.async_ngram = (
            use_async_scheduling
            and speculative_config is not None
            and speculative_config.method == "ngram"
        )

        self.async_qwen4 = (
            use_async_scheduling
            and bool(self.qwen4_mtp_max_seqs)
            and speculative_config is not None
            and (speculative_config.num_speculative_tokens or 0) > 0
        )
        self.worker_drafts = self.async_ngram or self.async_qwen4

    @staticmethod
    def active_spec_decode_tokens(
        scheduler_output: SchedulerOutput,
    ) -> dict[str, tuple[int, ...]]:
        """Scheduler drafts with vLLM 0.25's placeholder padding removed.

        vLLM 0.25 pads a request it admits into an ongoing decode batch up to
        the uniform speculative width and hands back ``[-1] * num_spec_tokens``
        with no invalid-token accounting (``pad_spec_decode``, upstream
        ``v1/core/sched/scheduler.py``). Those placeholders stand for drafts
        that were never proposed, so Metal treats such a request as carrying no
        drafts at all.

        Only that exact signature is dropped: ``-1`` placeholders, no
        invalid-token count, and token accounting matching the padded width.
        An all-``-1`` list that DOES carry an invalid-token count is the
        grammar-rejection handoff, any other negative id is a genuine
        violation, and both still reach the sentinel guards and raise. The one
        upstream path that breaks the accounting condition (a padded request
        clipped by ``long_prefill_token_threshold``) is rejected at config
        time by :meth:`MetalPlatform.check_and_update_config`.
        """
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        invalid_counts = scheduler_output.num_invalid_spec_tokens or {}
        num_scheduled = scheduler_output.num_scheduled_tokens
        return {
            req_id: tuple(tokens)
            for req_id, tokens in spec_tokens.items()
            if not (
                tokens
                and all(token_id == -1 for token_id in tokens)
                and not invalid_counts.get(req_id)
                and num_scheduled.get(req_id) == 1 + len(tokens)
            )
        }

    def validate_supported(
        self,
        scheduler_output: SchedulerOutput,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        *,
        is_hybrid: bool,
        use_async_scheduling: bool = False,
        speculative_config: SpeculativeConfig | None = None,
        hybrid_family: str | None = None,
    ) -> None:
        """Fail fast for unsupported or inconsistent scheduler handoffs."""
        if (
            use_async_scheduling
            and speculative_config is not None
            and not (self.async_qwen4 and is_hybrid)
            and not (self.async_ngram and not is_hybrid)
        ):
            raise NotImplementedError(
                "Speculative decoding on Metal requires synchronous scheduling "
                "so take_draft_token_ids() can hand drafts back to the "
                "scheduler. Use --no-async-scheduling."
            )

        spec_tokens = self.active_spec_decode_tokens(scheduler_output)
        invalid_counts = scheduler_output.num_invalid_spec_tokens or {}
        if not spec_tokens and not invalid_counts:
            return

        active_spec_tokens = {
            req_id: tuple(tokens) for req_id, tokens in spec_tokens.items() if tokens
        }
        has_invalid_spec_tokens = any(count > 0 for count in invalid_counts.values())

        # Hybrid GDN targets verify n-gram and Qwen MTP drafts through packed
        # decode spans:
        # full-attention layers take the extra query rows, the GDN layers run
        # their state scan over the span, and the acceptance fixup in gdn_spec
        # rolls partial accepts back to the accepted depth. The GDN family supports
        # acceptance fixup in the hybrid runtime. Other state
        # families (mamba2, KDA, shortconv) have no rollback, so a partial
        # accept would silently corrupt their recurrent state — and the other
        # speculators are not validated on hybrid targets yet.
        if (active_spec_tokens or has_invalid_spec_tokens) and is_hybrid:
            if hybrid_family is not None and hybrid_family != "gdn":
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    f"Metal is implemented for the GDN state family only; "
                    f"this target's state family is {hybrid_family!r}."
                )
            method = (
                speculative_config.method if speculative_config is not None else None
            )
            if method != "ngram" and not (
                is_qwen_mtp(speculative_config)
                or uses_qwen4_verifier(speculative_config)
            ):
                raise NotImplementedError(
                    "Speculative decode verification for hybrid models on "
                    "Metal supports ngram, native Qwen MTP and Qwen4 DFlash2 only "
                    "(draft-model, other MTP, and block drafts are not "
                    "validated on hybrid GDN targets yet)."
                )

        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        if has_invalid_spec_tokens:
            raise NotImplementedError(
                "Speculative decode verification on Metal does not support "
                "scheduler-invalid draft-token sentinels yet."
            )

        if not active_spec_tokens:
            return

        request_by_id = dict(decode_reqs)
        draft_reqs: list[tuple[str, _SpecDecodeRequestStateLike]] = []
        for req_id, draft_token_ids in active_spec_tokens.items():
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )

            expected_num_scheduled = len(draft_token_ids) + 1
            actual_num_scheduled = scheduler_output.num_scheduled_tokens.get(req_id)
            if actual_num_scheduled != expected_num_scheduled:
                raise ValueError(
                    "Speculative decode scheduler handoff has inconsistent "
                    f"token accounting for {req_id!r}: expected "
                    f"{expected_num_scheduled}, got {actual_num_scheduled}"
                )
            draft_reqs.append((req_id, request_by_id[req_id]))

        self._validate_sampling(draft_reqs)

    def build_decode_segments(
        self,
        decode_reqs: Sequence[tuple[str, _PagedDecodeStateLike]],
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None,
        paged_request_seq_lens: Mapping[str, int],
    ) -> tuple[PagedDecodeSegment, ...]:
        """Build row-span metadata for paged decode requests."""
        spec_tokens = scheduled_spec_decode_tokens or {}
        decode_req_ids = {req_id for req_id, _ in decode_reqs}
        unexpected_req_ids = sorted(set(spec_tokens) - decode_req_ids)
        if unexpected_req_ids:
            raise ValueError(
                "Speculative decode scheduler handoff referenced requests "
                f"outside the current decode set: {unexpected_req_ids}"
            )

        segments: list[PagedDecodeSegment] = []
        start_row = 0

        for req_id, state in decode_reqs:
            # Only the anchor is part of this step. Snapshot the input span
            # below without copying the entire prompt on every decode step.
            token_ids = state.token_ids
            if self.async_qwen4 and hasattr(state, "page_revisions"):
                from vllm_metal.attention.context import PageRevision

                if state.page_revisions is None:
                    state.page_revisions = tuple(
                        PageRevision(group) for group in state.block_ids
                    )
                block_ids = state.page_revisions
            else:
                block_ids = tuple(tuple(group) for group in state.block_ids)
            draft_token_ids = tuple(spec_tokens.get(req_id, ()))
            if any(token_id < 0 for token_id in draft_token_ids):
                raise NotImplementedError(
                    "Speculative decode verification on Metal does not support "
                    "invalid draft-token sentinels yet."
                )
            last_token = token_ids[-1] if token_ids else 0
            input_token_ids = (last_token, *draft_token_ids)
            cache_start_pos = paged_request_seq_lens.get(req_id, len(token_ids) - 1)

            segment = PagedDecodeSegment(
                req_id=req_id,
                input_token_ids=input_token_ids,
                start_row=start_row,
                num_query_tokens=len(input_token_ids),
                draft_token_ids=draft_token_ids,
                cache_start_pos=cache_start_pos,
                block_ids=block_ids,
            )
            segments.append(segment)
            start_row += segment.num_query_tokens

        return tuple(segments)

    def prepare_qwen4_greedy(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
    ) -> mx.array | None:
        """Build the accepted count and next token for an unscored singleton."""
        if (
            not self.qwen4_mtp_max_seqs
            or len(decode_reqs) != 1
            or len(decode_segments) != 1
            or not envs.VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT
        ):
            return None
        req_id, state = decode_reqs[0]
        segment = decode_segments[0]
        rows = segment.num_query_tokens
        params = state.sampling_params
        if (
            rows not in (2, 3)
            or segment.req_id != req_id
            or segment.start_row != 0
            or logits.ndim != 3
            or logits.shape[:2] != (1, rows)
            or params.prompt_logprobs is not None
            or has_structured_outputs(params)
            or not params_allow_native_greedy([params], [state.generated_tokens])
        ):
            return None

        # An impossible draft at the bonus row makes the first mismatch
        # well-defined even when every real draft matches.
        targets = mx.argmax(logits[0], axis=-1).astype(mx.int32)
        drafts = mx.array((*segment.draft_token_ids, -1), dtype=mx.int32)
        accepted = mx.min(
            mx.where(targets == drafts, rows, mx.arange(rows)), keepdims=True
        )
        return mx.concatenate([accepted, targets[accepted]])

    def _forced_matches(
        self,
        logits: mx.array,
        requests: Sequence[tuple[str, RequestState]],
        segments: Sequence[PagedDecodeSegment],
        active: list[int],
        vocab_size: int,
        native: bool,
    ) -> dict[int, list[bool]]:
        """Prove singleton nuclei in parallel without advancing a stateful RNG."""
        matches: dict[int, mx.array] = {}
        for i in active:
            rid, state = requests[i]
            sp = state.sampling_params
            seg = segments[i]
            drafts = seg.draft_token_ids
            if self.draft_sampler is not None:
                if not self.draft_sampler.is_copy(rid):
                    continue
                self.draft_sampler.validate_copy(rid, state.generated_tokens, drafts)
            elif not native:
                continue
            if (
                len(drafts) < 2
                or sp.seed is None
                or sp.logprobs is not None
                or sp.top_p >= 1
            ):
                continue
            rows = logits[0, seg.start_row : seg.start_row + len(drafts), :vocab_size]
            probs = mx.softmax(rows.astype(mx.float32) / sp.temperature, axis=-1)
            mass = mx.take_along_axis(probs, mx.array(drafts)[:, None], axis=-1)
            # Above (1+p)/2 this token is the unique maximum and clears
            # top-p with margin. Top-k and min-p can only raise its mass.
            matches[i] = mass[:, 0] > (1.0 + sp.top_p) * 0.5
        if matches:
            mx.eval(*matches.values())
        return {i: row.tolist() for i, row in matches.items()}

    def verify(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, RequestState]],
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        sampler: Sampler,
        vocab_size: int,
        next_native_rng_key: Callable[[], mx.array] | None,
        batch_decode_count: int | None = None,
    ) -> tuple[list[list[int]], dict[int, LogprobsLists]]:
        """Return committed tokens and requested scores keyed by verify request index."""
        if not self._qwen_mtp:
            return self.verify_greedy(logits, decode_reqs, decode_segments), {}

        greedy = []
        active = []
        for i, ((req_id, state), segment) in enumerate(
            zip(decode_reqs, decode_segments, strict=True)
        ):
            if req_id != segment.req_id:
                raise ValueError(
                    f"Mismatched verify request: {req_id!r} != {segment.req_id!r}"
                )
            if is_greedy_temperature(state.sampling_params):
                greedy.append(i)
            else:
                active.append(i)

        self._validate_sampling([decode_reqs[i] for i in active])
        scores: dict[int, LogprobsLists] = {}
        emitted: list[list[int]] = [[] for _ in decode_reqs]
        commit_mode = (
            envs.VLLM_METAL_QWEN4_MTP_COMMIT if self.qwen4_mtp_max_seqs else None
        )
        if (
            self.draft_sampler is not None
            and commit_mode == "per_row"
            and active
            and not greedy
            and not any(self.draft_sampler.is_copy(rid) for rid, _ in decode_reqs)
            and all(
                len(segment.draft_token_ids) == 1
                and segment.num_query_tokens == 2
                and state.sampling_params.logprobs is None
                and not _reached_stop(
                    state.sampling_params,
                    state.generated_tokens + 1,
                    segment.draft_token_ids,
                )
                for (_, state), segment in zip(
                    decode_reqs, decode_segments, strict=True
                )
            )
        ):
            rows = self.draft_sampler.verify_pairs(
                logits, decode_reqs, decode_segments, vocab_size
            )
            for rid, _ in decode_reqs:
                self.draft_sampler.discard(rid)
            return rows, {}
        if greedy:
            greedy_ids = self.verify_greedy(
                logits,
                [decode_reqs[i] for i in greedy],
                [decode_segments[i] for i in greedy],
            )
            for i, ids in zip(greedy, greedy_ids, strict=True):
                emitted[i] = committed_greedy_ids(decode_reqs[i][1], ids, commit_mode)

        # With common-prefix commits, avoid drawing a token that another
        # request will force us to discard. A plain peer advances one row.
        common_limit = None
        peers = batch_decode_count or len(decode_reqs)
        if commit_mode == "common_prefix" and peers > 1 and emitted:
            common_limit = min(
                len(ids) or segment.num_query_tokens
                for ids, segment in zip(emitted, decode_segments, strict=True)
            )
            if peers > len(decode_reqs):
                common_limit = 1

        # Only a matching draft makes the next row a valid target conditional.
        # Draw each depth together so a rejection never spends the request's
        # stateful torch RNG on discarded rows. MLX sees the same output positions
        # as ordinary single-token decode for its stateless seeded draws.
        # Active batch indices and its score width can change after each rejection.
        score_rows: dict[int, list[tuple[LogprobsLists, int]]] = {}
        forced = (
            self._forced_matches(
                logits,
                decode_reqs,
                decode_segments,
                active,
                vocab_size,
                next_native_rng_key is not None,
            )
            if self.qwen4_mtp_max_seqs
            and active
            and (
                self.draft_sampler is not None
                or any(len(decode_segments[i].draft_token_ids) > 1 for i in active)
            )
            else {}
        )
        depth = 0
        while active:
            if forced and all(
                i in forced and depth < len(forced[i]) and forced[i][depth]
                for i in active
            ):
                draw = _SamplingResult(
                    [decode_segments[i].draft_token_ids[depth] for i in active]
                )
            else:
                rows = [decode_segments[i].start_row + depth for i in active]
                batch = SamplingBatch.from_decode_states(
                    [decode_reqs[i][1] for i in active],
                    vocab_size=vocab_size,
                    accepted_prefixes=[emitted[i] for i in active],
                    # Speculative admission excludes history penalties and
                    # constraints. Do not slice a long prompt at every depth.
                    include_prompt=False,
                )
                depth_logits = logits[0, mx.array(rows)]
                if self.draft_sampler is not None:
                    draw = self.draft_sampler.verify(
                        depth_logits,
                        [decode_reqs[i] for i in active],
                        [decode_segments[i].draft_token_ids for i in active],
                        depth,
                        batch,
                        sampler.logprobs_mode if batch.needs_logprobs else None,
                    )
                else:
                    draw = sample_from_logits(
                        depth_logits,
                        batch,
                        sampler,
                        next_native_rng_key=next_native_rng_key,
                    )
            matched = []
            for row, (i, token) in enumerate(zip(active, draw.token_ids, strict=True)):
                emitted[i].append(token)
                if decode_reqs[i][1].sampling_params.logprobs is not None:
                    assert draw.logprobs is not None
                    score_rows.setdefault(i, []).append((draw.logprobs, row))
                drafts = decode_segments[i].draft_token_ids
                if depth >= len(drafts) or token != drafts[depth]:
                    continue
                state = decode_reqs[i][1]
                if self.qwen4_mtp_max_seqs and _reached_stop(
                    state.sampling_params,
                    state.generated_tokens + depth + 1,
                    emitted[i],
                ):
                    continue
                matched.append(i)
            depth += 1
            if common_limit is not None and (
                depth == common_limit or len(matched) < len(active)
            ):
                common_limit = depth
                break
            active = matched

        if self.draft_sampler is not None:
            for req_id, _ in decode_reqs:
                self.draft_sampler.discard(req_id)

        # A sampled peer may have shortened the greedy span. Gather scores
        # only after the final committed lengths are known.
        greedy_spans = {}
        for i in greedy:
            if common_limit is not None:
                emitted[i] = emitted[i][:common_limit]
            k = decode_reqs[i][1].sampling_params.logprobs
            if k is not None:
                greedy_spans[i] = (decode_segments[i].start_row, emitted[i], k)
        if greedy_spans:
            scores = gather_verified_logprobs(
                logits, greedy_spans, sampler.logprobs_mode
            )
        for i, positions in score_rows.items():
            k = decode_reqs[i][1].sampling_params.logprobs
            assert k is not None
            width = k + 1  # Selected token followed by this request's alternatives.
            scores[i] = LogprobsLists(
                np.stack(
                    [step.logprob_token_ids[row, :width] for step, row in positions]
                ),
                np.stack([step.logprobs[row, :width] for step, row in positions]),
                np.asarray([step.sampled_token_ranks[row] for step, row in positions]),
            )
        return emitted, scores

    def verify_greedy(
        self,
        logits: mx.array,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
    ) -> list[list[int]]:
        """Verify scheduled draft tokens with greedy target logits."""
        if len(decode_reqs) != len(decode_segments):
            raise ValueError("decode_reqs and decode_segments must have equal length")

        if not decode_segments:
            return []

        for (req_id, _), segment in zip(decode_reqs, decode_segments, strict=True):
            if req_id != segment.req_id:
                raise ValueError(
                    "Speculative decode verification received mismatched request "
                    f"metadata: {req_id!r} != {segment.req_id!r}"
                )

        self._validate_sampling(decode_reqs, greedy_only=True)

        num_decode_rows = max(
            segment.start_row + segment.num_query_tokens for segment in decode_segments
        )
        target_tokens = mx.argmax(logits[0, :num_decode_rows, :], axis=-1)
        mx.eval(target_tokens)
        flat_target_tokens: list[int] = target_tokens.tolist()  # type: ignore[assignment]

        sampled_token_ids: list[list[int]] = []
        for segment in decode_segments:
            row_tokens = flat_target_tokens[
                segment.start_row : segment.start_row + segment.num_query_tokens
            ]
            output_ids: list[int] = []
            rejected = False

            for draft_index, draft_token_id in enumerate(segment.draft_token_ids):
                target_token_id = int(row_tokens[draft_index])
                if target_token_id == draft_token_id:
                    output_ids.append(draft_token_id)
                    continue

                output_ids.append(target_token_id)
                rejected = True
                break

            if not rejected:
                output_ids.append(int(row_tokens[len(segment.draft_token_ids)]))
            sampled_token_ids.append(output_ids)

        return sampled_token_ids

    def build_gemma4_mtp_draft_seeds(
        self,
        *,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_segments: Sequence[PagedDecodeSegment],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
        cu_seqlens: Sequence[int],
        num_decode_segments: int,
    ) -> tuple[Gemma4MTPDraftSeed, ...]:
        """Build target-row seeds for one-token Gemma4 MTP drafts."""
        seeds: list[Gemma4MTPDraftSeed] = []
        for (req_id, state), segment, sampled_ids in zip(
            decode_reqs,
            decode_segments,
            decode_token_ids,
            strict=True,
        ):
            if not sampled_ids or not self.can_draft(state, sampled_ids):
                continue
            accepted_offset = len(sampled_ids) - 1
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=req_id,
                    token_id=sampled_ids[-1],
                    target_hidden_row=segment.start_row + accepted_offset,
                    target_position=segment.cache_start_pos + accepted_offset,
                    block_ids=segment.block_ids,
                )
            )

        for i, (prefill, token_id, result_mode) in enumerate(
            zip(prefill_reqs, prefill_token_ids, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate":
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self.can_draft(state, (token_id,)):
                continue
            prefill_end = cu_seqlens[num_decode_segments + i + 1]
            seeds.append(
                Gemma4MTPDraftSeed(
                    req_id=prefill.req_id,
                    token_id=token_id,
                    target_hidden_row=prefill_end - 1,
                    target_position=prefill.start_pos + len(prefill.token_ids) - 1,
                    block_ids=tuple(tuple(group) for group in prefill.block_ids),
                )
            )

        return tuple(seeds)

    def can_draft(
        self,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
    ) -> bool:
        """Whether the proposer can draft the next step for this request."""
        return (
            self.draft_eligibility(request_state, sampled_ids)
            is DraftEligibility.ELIGIBLE
        )

    def draft_eligibility(
        self,
        request_state: _SpecDecodeRequestStateLike,
        sampled_ids: Sequence[int],
    ) -> DraftEligibility:
        """Classify terminal requests separately from sampling restrictions."""
        # Sampling updates the output count before the scheduler retires a request.
        if _reached_stop(
            request_state.sampling_params, request_state.generated_tokens, sampled_ids
        ):
            return DraftEligibility.FINISHED
        if not self._allows_sampling(request_state):
            return DraftEligibility.UNSUPPORTED_SAMPLING
        return DraftEligibility.ELIGIBLE

    def draft_eligible_requests(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[_SpecDecodePrefillLike],
        prefill_token_ids: Sequence[int],
        prefill_result_modes: Sequence[str],
        request_states: Mapping[str, _SpecDecodeRequestStateLike],
    ) -> Sequence[tuple[str, RequestState]]:
        """Filter ``ctx`` to requests eligible for drafting this step.

        Shared eligibility filter for block-draft, draft-model and n-gram
        proposers: skip decode rows that did not sample this step, skip
        finished or ineligible requests via :meth:`can_draft`, skip
        intermediate prefill chunks, and de-duplicate prefill rows whose
        ``req_id`` was already admitted through decode.

        Callers post-process the returned pairs (e.g. the draft-model
        proposer maps each to its per-step ingest plan and drops rows with
        no newly-committed tokens), but the eligibility decisions live here
        so the proposers cannot drift out of sync.
        """
        eligible: list[tuple[str, RequestState]] = []
        seen: set[str] = set()

        for (req_id, state), sampled_ids in zip(
            decode_reqs, decode_token_ids, strict=True
        ):
            if not sampled_ids:
                continue
            if not self.can_draft(state, sampled_ids):
                continue
            eligible.append((req_id, state))  # type: ignore[arg-type]
            seen.add(req_id)

        for i, (prefill, result_mode) in enumerate(
            zip(prefill_reqs, prefill_result_modes, strict=True)
        ):
            if result_mode == "intermediate" or prefill.req_id in seen:
                continue
            state = request_states.get(prefill.req_id)
            if state is None or not self.can_draft(state, (prefill_token_ids[i],)):
                continue
            eligible.append((prefill.req_id, state))  # type: ignore[arg-type]

        return eligible

    def _allows_sampling(
        self, state: _SpecDecodeRequestStateLike, *, greedy_only: bool = False
    ) -> bool:
        params = state.sampling_params
        if self.async_ngram and has_structured_outputs(params):
            # The scheduler builds grammar masks over unresolved draft slots.
            return False
        lengths = [state.generated_tokens]
        allow_logprobs = (
            self._qwen_mtp
            and params.logprob_token_ids is None
            and not has_structured_outputs(params)
        )
        if not is_greedy_temperature(params):
            return (
                self._qwen_mtp
                and not greedy_only
                and params_allow_native_random(
                    [params], lengths, allow_seed=True, allow_logprobs=allow_logprobs
                )
            )
        return params_allow_native_greedy(
            [params],
            lengths,
            allow_logprobs=allow_logprobs,
        )

    def _validate_sampling(
        self,
        decode_reqs: Sequence[tuple[str, _SpecDecodeRequestStateLike]],
        *,
        greedy_only: bool = False,
    ) -> None:
        for req_id, state in decode_reqs:
            if not self._allows_sampling(state, greedy_only=greedy_only):
                raise NotImplementedError(
                    f"Unsupported speculative sampling parameters for {req_id!r}. "
                    "Metal supports plain greedy sampling. Qwen MTP also supports "
                    "plain random sampling and output top-k logprobs."
                )


__all__ = [
    "PagedDecodeSegment",
    "SpeculativeDecodeController",
    "gather_verified_logprobs",
]
