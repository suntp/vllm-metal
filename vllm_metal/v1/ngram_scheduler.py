# SPDX-License-Identifier: Apache-2.0
"""Limit long prefill work when dense N-gram requests are streaming."""

from typing import NamedTuple

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

_LONG_PROMPT = 4096
_MIXED_TOKENS = 2048
_TAIL_TOKENS = 64
_EARLY_TOKENS = 8


class _StepLimits(NamedTuple):
    tokens: int
    slots: int
    decode_only: bool


class InterleavedNgramScheduler(AsyncScheduler):
    """Give new streams a bounded head start, then share each step with decode."""

    max_num_active_reqs: int
    max_num_scheduled_tokens: int
    _decode_only_steps = 0

    def _mixed_limits(self) -> _StepLimits | None:
        if not self.running or self.max_num_scheduled_tokens < _LONG_PROMPT:
            return None

        active = len(self.running)
        if self.running[-1].is_prefill_chunk:
            prompt = self.running[-1]
            decoding = self.running[:-1]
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

        # Only hold new admissions. Once an input has started, it progresses
        # every step. Bound the hold even if outputs are slow to commit.
        if (
            not prompt.is_prefill_chunk
            and self._decode_only_steps < _EARLY_TOKENS
            and any(
                r.num_output_tokens < _EARLY_TOKENS
                and r.num_output_tokens + r.num_output_placeholders < r.max_tokens
                for r in decoding
            )
        ):
            return _StepLimits(self.max_num_scheduled_tokens, active, decode_only=True)

        # Include outstanding async placeholders and verification slots in
        # the budget. Finish a small remainder in the same forward.
        decode_tokens = sum(
            max(
                1,
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens,
            )
            for r in decoding
        )
        remaining = prompt.num_prompt_tokens - prompt.num_computed_tokens
        if remaining <= 0:
            return None
        if remaining <= _MIXED_TOKENS + _TAIL_TOKENS:
            limit = decode_tokens + remaining
        else:
            limit = max(_MIXED_TOKENS, decode_tokens + 1)
        # A decode awaiting its last output can consume zero tokens. Keep
        # that spare capacity from starting a second prompt in this step.
        return _StepLimits(
            min(limit, self.max_num_scheduled_tokens),
            len(decoding) + 1,
            decode_only=False,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limits = None if throttle_prefills else self._mixed_limits()
        if limits is None:
            self._decode_only_steps = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        tokens, slots = self.max_num_scheduled_tokens, self.max_num_active_reqs
        self.max_num_scheduled_tokens, self.max_num_active_reqs = (
            limits.tokens,
            limits.slots,
        )
        try:
            output = super().schedule()
            self._decode_only_steps = (
                self._decode_only_steps + 1 if limits.decode_only else 0
            )
            return output
        finally:
            self.max_num_scheduled_tokens, self.max_num_active_reqs = tokens, slots
