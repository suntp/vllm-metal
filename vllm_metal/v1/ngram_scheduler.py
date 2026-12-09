# SPDX-License-Identifier: Apache-2.0
"""Limit long prefill work when dense N-gram requests are streaming."""

from itertools import islice
from typing import NamedTuple

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request, RequestStatus

_LONG_PROMPT = 4096
_PREFILL_CHUNK_TOKENS = 1024
_TARGETED_PREFILL_CHUNKS = 8
_PAIRED_PREFILL_MIN_TOKENS = 8192
_TAIL_TOKENS = 64
_EARLY_TOKENS = 8


class _StepLimits(NamedTuple):
    tokens: int
    slots: int
    head_start: bool
    prefill_tokens: int = 0
    prefill: Request | None = None
    defer_prefill: bool = False


def _decode_token_budget(decoding: list[Request]) -> int:
    return sum(
        max(
            1,
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens,
        )
        for request in decoding
    )


class InterleavedNgramScheduler(AsyncScheduler):
    """Give new streams a bounded head start, then share each step with decode."""

    max_num_active_reqs: int
    max_num_scheduled_tokens: int
    adaptive_long_prefill_threshold: bool
    prefill_capacity_bound: bool
    _decode_only_steps = 0
    _prefill_to_defer: str | None = None

    def _paired_prefill_limits(self) -> _StepLimits | None:
        continuing = self.running[-1].is_prefill_chunk
        if continuing:
            if not self.running[-2].is_prefill_chunk:
                return None
            prompts = self.running[-2:]
            decoding = self.running[:-2]
        else:
            decoding = self.running
            prompts = list(islice(self.waiting, 2))
            if len(prompts) != 2 or any(
                request.status != RequestStatus.WAITING for request in prompts
            ):
                return None

        decoders = len(decoding)
        slots = decoders + 2
        widths = self.dynamic_sd_lookup
        if (
            not decoding
            or slots > self.max_num_active_reqs
            or widths is None
            or widths[slots] != 0
            # Admission may fit only one new prompt, and queued decode output
            # counts toward the head start only when draft width is zero.
            or (not continuing and any(widths[decoders:slots]))
            or any(request.is_prefill_chunk for request in decoding)
            or any(
                request.num_prompt_tokens < _PAIRED_PREFILL_MIN_TOKENS
                or request.num_preemptions
                or request.resumable
                for request in prompts
            )
        ):
            return None

        # The queued step guarantees one sampled token. A preceding batch
        # with a different K can still have unverified draft placeholders.
        ready = [
            request.num_output_tokens + min(1, request.num_output_placeholders)
            for request in decoding
            if request.num_output_tokens + request.num_output_placeholders
            < request.max_tokens
        ]
        if not ready:
            return None
        if (
            not continuing
            and self._decode_only_steps < _EARLY_TOKENS
            and min(ready) < _EARLY_TOKENS
        ):
            return _StepLimits(self.max_num_scheduled_tokens, decoders, head_start=True)

        # Both prefills advance in the same forward. Cap each row so a spare
        # decode slot cannot turn into a larger prefill or admit a third prompt.
        reserve = _decode_token_budget(decoding)
        chunk = min(
            _PREFILL_CHUNK_TOKENS // 2,
            (self.max_num_scheduled_tokens - reserve) // 2,
        )
        if chunk <= 0:
            return None
        return _StepLimits(
            2 * chunk + reserve, slots, head_start=False, prefill_tokens=chunk
        )

    def _mixed_limits(self) -> _StepLimits | None:
        if not self.running or self.max_num_scheduled_tokens < _LONG_PROMPT:
            return None

        active = len(self.running)
        if (
            active >= 2
            and self.local_prefill_interval == 1
            and (len(self.waiting) >= 2 or self.running[-2].is_prefill_chunk)
        ):
            paired = self._paired_prefill_limits()
            if paired is not None:
                return paired

        if self.running[-1].is_prefill_chunk:
            prompt = self.running[-1]
            decoding = self.running[:-1]
        elif active > 1 and self.running[-2].is_prefill_chunk:
            # The later member of a pair can enter decode first.
            prompt = self.running[-2]
            decoding = [*self.running[:-2], self.running[-1]]
        elif self.waiting and active < self.max_num_active_reqs:
            prompt = self.waiting.peek_request()
            if prompt.status != RequestStatus.WAITING:
                return None
            decoding = self.running
        else:
            return None

        widths = self.dynamic_sd_lookup
        if (
            not decoding
            or widths is None
            or widths[len(decoding) + 1] != 0
            or prompt.num_prompt_tokens < _LONG_PROMPT
            or prompt.num_preemptions
            or prompt.resumable
            or any(r.is_prefill_chunk for r in decoding)
        ):
            return None

        decodes_with_work = [
            r
            for r in decoding
            if r.num_output_tokens + r.num_output_placeholders < r.max_tokens
        ]
        # Bound the head start even if outputs are slow to commit.
        if (
            not prompt.is_prefill_chunk
            and self._decode_only_steps < _EARLY_TOKENS
            and any(r.num_output_tokens < _EARLY_TOKENS for r in decodes_with_work)
        ):
            return _StepLimits(self.max_num_scheduled_tokens, active, head_start=True)

        # Keep the same three decode opportunities in the first eight chunks
        # of a long prompt, but move them to the middle for K=0 decode batches.
        # The later chunks can still cause a pause even when preceded by an
        # extra decode. Use the regular cadence outside that range.
        chunk, unaligned = divmod(prompt.num_computed_tokens, _PREFILL_CHUNK_TOKENS)
        gap_boundary = chunk % 2 == 0
        if (
            len(decoding) > 1
            and widths[len(decoding)] == 0
            and prompt.num_prompt_tokens
            >= _TARGETED_PREFILL_CHUNKS * _PREFILL_CHUNK_TOKENS
            and chunk < _TARGETED_PREFILL_CHUNKS
        ):
            gap_boundary = 3 <= chunk <= 5

        if (
            prompt.is_prefill_chunk
            and self._prefill_to_defer == prompt.request_id
            and not unaligned
            and gap_boundary
            and decodes_with_work
            and self.local_prefill_interval == 1
        ):
            return _StepLimits(
                self.max_num_scheduled_tokens,
                active,
                head_start=False,
                defer_prefill=True,
            )

        # Include outstanding async placeholders and verification slots in
        # the budget. Finish a small remainder in the same forward.
        decode_tokens = _decode_token_budget(decoding)
        remaining = prompt.num_prompt_tokens - prompt.num_computed_tokens
        if remaining <= 0:
            return None
        prefill_tokens = (
            remaining
            if remaining <= _PREFILL_CHUNK_TOKENS + _TAIL_TOKENS
            else _PREFILL_CHUNK_TOKENS
        )
        # A decode awaiting its last output can consume zero tokens. Keep
        # that spare capacity from starting a second prompt in this step.
        return _StepLimits(
            min(prefill_tokens + decode_tokens, self.max_num_scheduled_tokens),
            len(decoding) + 1,
            head_start=False,
            prefill_tokens=prefill_tokens,
            prefill=prompt,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limits = None if throttle_prefills else self._mixed_limits()
        if limits is None:
            self._decode_only_steps = 0
            self._prefill_to_defer = None
            return super().schedule(throttle_prefills=throttle_prefills)

        tokens, slots = self.max_num_scheduled_tokens, self.max_num_active_reqs
        prefill_threshold = self.scheduler_config.long_prefill_token_threshold
        adaptive_prefill = self.adaptive_long_prefill_threshold
        capacity_bound = self.prefill_capacity_bound
        self.max_num_scheduled_tokens, self.max_num_active_reqs = (
            limits.tokens,
            limits.slots,
        )
        # Reserve decode rows separately from the prefill chunk. Do not let a
        # decode that waits for a pending output enlarge the prompt segment.
        if limits.prefill_tokens:
            self.scheduler_config.long_prefill_token_threshold = limits.prefill_tokens
            self.adaptive_long_prefill_threshold = False
        if limits.defer_prefill:
            # We release the hold after one call even if no decode advances.
            # Upstream's backlog guard otherwise skips the hold when waiting
            # prompts did not fit in the preceding capped step.
            self.prefill_capacity_bound = False
        try:
            output = super().schedule(throttle_prefills=limits.defer_prefill)
            self._decode_only_steps = (
                self._decode_only_steps + 1 if limits.head_start else 0
            )
            prompt = limits.prefill
            self._prefill_to_defer = (
                prompt.request_id
                if prompt is not None
                and prompt.is_prefill_chunk
                and prompt.request_id in output.num_scheduled_tokens
                else None
            )
            return output
        finally:
            self.max_num_scheduled_tokens, self.max_num_active_reqs = tokens, slots
            self.scheduler_config.long_prefill_token_threshold = prefill_threshold
            self.adaptive_long_prefill_threshold = adaptive_prefill
            if limits.defer_prefill:
                self.prefill_capacity_bound = capacity_bound
