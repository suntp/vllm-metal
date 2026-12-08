# SPDX-License-Identifier: Apache-2.0
"""Apply online draft budgets before AsyncScheduler reserves worker slots."""

from time import perf_counter
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput

from vllm_metal.v1.auto_speculative_k import AutoSpeculativeK
from vllm_metal.v1.sampling_policy import (
    has_structured_outputs,
    params_allow_native_greedy,
)


class AutoKAsyncScheduler(AsyncScheduler):
    """Use vLLM's dynamic K contract for eligible dense N-gram batches."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.dynamic_sd_lookup is None:
            # Dynamic scheduling also skips fixed-width padding at admission.
            self.dynamic_sd_lookup = [0] + [self.num_spec_tokens] * (
                self.scheduler_config.max_num_seqs
            )
        self._auto_k = AutoSpeculativeK()
        # UniProc delivers each nonempty SchedulerOutput back to this scheduler.
        self._pending_budgets: dict[int, tuple[int, tuple[str, ...], int]] = {}
        self._last_completion = perf_counter()

    def _decode_span(self, output: SchedulerOutput) -> int:
        if (
            not output.num_spec_tokens_to_schedule
            or output.scheduled_new_reqs
            or output.finished_req_ids
            or output.preempted_req_ids
        ):
            return 0
        longest = 0
        for req_id, count in output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            params = request.sampling_params
            if (
                request.num_computed_tokens < request.num_prompt_tokens
                or count != 1 + len(output.scheduled_spec_decode_tokens.get(req_id, ()))
                or params is None
                or params.stop
                or has_structured_outputs(params)
                or not params_allow_native_greedy([params], [request.num_output_tokens])
            ):
                return 0
            longest = max(longest, request.num_computed_tokens + 1)
        return longest

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        max_kv = self._decode_span(scheduler_output)
        if max_kv:
            limit = scheduler_output.num_spec_tokens_to_schedule
            requests = tuple(scheduler_output.num_scheduled_tokens)
            self._pending_budgets[id(scheduler_output)] = limit, requests, max_kv
            scheduler_output.num_spec_tokens_to_schedule = self._auto_k.budget(
                limit, len(requests), max_kv
            )
        super()._update_after_schedule(scheduler_output)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        sample = self._pending_budgets.pop(id(scheduler_output), None)
        results = super().update_from_output(scheduler_output, model_runner_output)
        now = perf_counter()
        elapsed = now - self._last_completion
        self._last_completion = now
        if sample is None:
            self._auto_k.interrupt()
            return results

        limit, requests, max_kv = sample
        emitted = {
            row.request_id: len(row.new_token_ids)
            for batch in results.values()
            for row in batch.outputs
            if row.new_token_ids and not row.finished
        }
        if len(emitted) != len(requests) or any(r not in emitted for r in requests):
            self._auto_k.interrupt()
            return results

        # An older in-flight step can complete after a window has switched K.
        # Both incoming reservations and the next proposal must use the same K.
        k = self._auto_k.choose(limit, requests, max_kv)
        slots = scheduler_output.scheduled_spec_decode_tokens
        if scheduler_output.num_spec_tokens_to_schedule == k and all(
            len(slots.get(req_id, ())) == k for req_id in requests
        ):
            self._auto_k.record(sum(emitted.values()), elapsed)
        return results
