# SPDX-License-Identifier: Apache-2.0
"""Pause Qwen4 MTP while a full request cohort is waiting for prefill."""

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

QWEN4_MTP_FALLBACK_REQUESTS = 4


class Qwen4MTPScheduler(Scheduler):
    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        output = super().schedule(throttle_prefills)
        # Prefill can saturate the token budget with only part of a cohort.
        # Avoid proposing drafts that would take its remaining prefill budget.
        if (
            output.num_spec_tokens_to_schedule > 0
            and self.get_num_unfinished_requests() >= QWEN4_MTP_FALLBACK_REQUESTS
        ):
            output.num_spec_tokens_to_schedule = 0
        return output
