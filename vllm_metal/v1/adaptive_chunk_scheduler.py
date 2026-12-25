# SPDX-License-Identifier: Apache-2.0
"""Share mixed-step prefill work across prompts while decodes stream."""

from itertools import chain, islice
from typing import NamedTuple

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request, RequestStatus

import vllm_metal.envs as envs
from vllm_metal.v1.scheduler_limits import (
    PREFILL_TAIL_TOKENS,
    temporary_scheduler_limits,
)

_MAX_PREFILLS = 2


class _MixedStep(NamedTuple):
    decode_ids: set[str]
    tokens: int
    slots: int
    share: int


def _can_decode(scheduler: Scheduler, request: Request) -> bool:
    # An async sample can supply the next input, unless it is the last
    # output in flight. Holding prefills then could leave an empty step.
    pending = request.num_output_placeholders
    if pending:
        # Pending slots include unverified drafts. Match vLLM's stop rule
        # even if the worker rejects the whole window.
        done = getattr(scheduler, "_needs_no_more_steps", None)
        if done is not None:
            if done(request):
                return False
        elif (
            request.num_computed_tokens + 2 - pending
            >= request.num_prompt_tokens + request.max_tokens
        ):
            return False
    return (
        not request.is_prefill_chunk
        and request.next_decode_eligible_step <= scheduler.current_step + 1
        and request.num_computed_tokens < request.num_tokens_with_spec + pending
        and request.num_computed_tokens < scheduler.max_model_len - 1
        and request.num_output_tokens < request.max_tokens
    )


class AdaptiveChunkScheduler(Scheduler):
    """Budget one token per eligible decode and split the rest between prompts."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._min_chunk = envs.VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK
        self._interleave_steps = envs.VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE
        self._interleave_min_tokens = (
            envs.VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS
        )
        self._decode_steps_left = 0

    def _mixed_step(self) -> _MixedStep | None:
        config = self.scheduler_config
        running, waiting = self.get_request_counts()
        if not running or not config.enable_chunked_prefill:
            return None
        prompts = [r for r in self.running if r.is_prefill_chunk]
        waiting -= self.num_waiting_for_streaming_input
        occupied = running + self.num_waiting_for_streaming_input
        candidates = min(waiting, self.max_num_active_reqs - occupied)
        if len(prompts) == running or (not prompts and candidates <= 0):
            return None

        decode_ids = {r.request_id for r in self.running if _can_decode(self, r)}
        decodes = len(decode_ids)
        available = (
            min(self.max_num_scheduled_tokens, config.max_num_batched_tokens) - decodes
        )
        if not decodes or available <= 0:
            return None

        base = config.long_prefill_token_threshold or config.max_num_batched_tokens
        limit = min(base, available)
        budget = min(limit, max(self._min_chunk, base // (1 + decodes)))
        # A prefill-only step may already have admitted more than two.
        # Keep them all moving before admitting any more.
        prompt_limit = min(budget, _MAX_PREFILLS)
        admissions = max(0, min(candidates, prompt_limit - len(prompts)))
        if admissions:
            queues = chain(self.kv_holding_waiting, self.waiting, self.async_kv_waiting)
            prompts.extend(islice(queues, admissions))
        if config.disable_chunked_mm_input and any(
            p.has_encoder_inputs for p in prompts
        ):
            # A whole image block may need more than a prompt's share.
            return None
        if self._decode_steps_left:
            # Throttling alone still admits single-token prefix cache hits.
            return _MixedStep(decode_ids, self.max_num_scheduled_tokens, occupied, 0)

        # A prefill can precede a decode in RUNNING. Bound each row as well
        # as the total, so even that decode keeps its reserved token.
        share = max(1, budget // len(prompts))
        tail_limit = min(limit, budget + PREFILL_TAIL_TOKENS - 1) // len(prompts)
        for prompt in prompts:
            remaining = prompt.num_tokens - prompt.num_computed_tokens
            if share < remaining <= tail_limit:
                share = remaining
        tokens = decodes + min(available, share * len(prompts))
        return _MixedStep(decode_ids, tokens, occupied + admissions, share)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        step = self._mixed_step()
        if step is None:
            self._decode_steps_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        defer = self._decode_steps_left > 0
        with temporary_scheduler_limits(
            self,
            tokens=step.tokens,
            slots=step.slots,
            prefill_tokens=step.share,
            defer_prefill=defer,
        ):
            output = super().schedule(throttle_prefills=throttle_prefills or defer)

        if defer:
            self._decode_steps_left -= 1
        elif self._interleave_steps:
            # Cache hits, KV pressure and preemption can shrink the actual batch.
            prefilled = sum(
                count
                for key, count in output.num_scheduled_tokens.items()
                if key not in step.decode_ids
            )
            if prefilled >= self._interleave_min_tokens:
                self._decode_steps_left = self._interleave_steps
        return output


class AsyncAdaptiveChunkScheduler(AdaptiveChunkScheduler, AsyncScheduler):
    """Apply the same limits with vLLM's async placeholder bookkeeping."""


class AsyncMTPChunkScheduler(AsyncScheduler):
    """Share prompt capacity, then amortize prefill over bounded decode bursts."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._decode_frontier: dict[str, int] = {}

    _decode_rows_left = 0

    def _prompt_slots(self, count: int) -> int:
        """Reserve the unallocated part of concurrent chunked prefills.

        Upstream checks each incoming sequence against *current* free pages.
        Earlier admissions may still own only their first chunk. Count just
        non-recycling groups here; vLLM retains all per-request checks.
        """
        cache = self.kv_cache_manager
        groups = [
            (i, m)
            for i, m in enumerate(cache.coordinator.single_type_managers)
            if isinstance(m.kv_cache_spec, FullAttentionSpec)
        ]
        if not groups:
            return count
        free = cache.block_pool.get_num_free_blocks()
        for req in self.running:
            if req.is_prefill_chunk:
                for _, group in groups:
                    free -= max(
                        0,
                        -(-req.num_tokens // group.block_size)
                        - len(group.req_to_blocks.get(req.request_id, ())),
                    )
        queued = list(islice(self.waiting, count))
        if len(queued) != count or any(
            r.status != RequestStatus.WAITING for r in queued
        ):
            return count
        costs = [
            sum(-(-r.num_tokens // m.block_size) for _, m in groups) for r in queued
        ]
        if sum(costs) <= free:
            return count
        # Only replay a read-only hit lookup under pressure. Pages already
        # pinned by a running request cost nothing; each shared free page
        # becomes pinned just once. SSD matches still need destination pages.
        pinned = set()
        for index, (req, demand) in enumerate(zip(queued, costs, strict=True)):
            if cache.prefix_cache_lookup_enabled(req):
                hits, _, _ = cache.coordinator.find_longest_cache_hit(
                    req.block_hashes, req.get_max_cache_hit_length()
                )
                for group_index, _ in groups:
                    for block in hits[group_index]:
                        if block.ref_cnt or block.block_id in pinned:
                            demand -= 1
                        pinned.add(block.block_id)
            free -= demand
            if free < 0:
                # Always allow the head of an idle queue to make progress.
                return max(index, int(not self.running))
        return count

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if (
            self.waiting
            and self.scheduler_reserve_full_isl
            and len(self.waiting) == self.get_request_counts()[1]
        ):
            occupied = len(self.running) + self.num_waiting_for_streaming_input
            count = min(len(self.waiting), self.max_num_active_reqs - occupied)
            if count > 0 and (
                count > 1 or any(r.is_prefill_chunk for r in self.running)
            ):
                slots = self._prompt_slots(count)
                if slots < count:
                    with temporary_scheduler_limits(
                        self,
                        tokens=self.max_num_scheduled_tokens,
                        slots=occupied + slots,
                    ):
                        return self._schedule_chunks(throttle_prefills)
        return self._schedule_chunks(throttle_prefills)

    def _schedule_chunks(self, throttle_prefills: bool) -> SchedulerOutput:
        running, waiting = self.get_request_counts()
        waiting -= self.num_waiting_for_streaming_input
        occupied = running + self.num_waiting_for_streaming_input
        admissions = max(0, min(waiting, self.max_num_active_reqs - occupied))
        if running + admissions <= 1:
            self._decode_frontier.clear()
            self._decode_rows_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        budget = self.max_num_scheduled_tokens
        remaining = [
            r.num_tokens - r.num_computed_tokens
            for r in self.running
            if r.is_prefill_chunk
        ]
        pending = len(remaining) + admissions
        # Re-evaluate after upstream prefix matching. A long prompt can now
        # be only a short tail, which must join decode without waiting.
        if not admissions and sum(remaining) <= budget:
            self._decode_frontier.clear()
            self._decode_rows_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        # Account for speculative rows even when the previous sample is pending.
        # Let vLLM own placeholder bookkeeping, prefix matching and state alignment.
        decode = [r for r in self.running if _can_decode(self, r)]
        if (
            decode
            and not admissions
            and self._decode_rows_left > 0
            and min(remaining) > budget
        ):
            with temporary_scheduler_limits(
                self, tokens=budget, slots=occupied, defer_prefill=True
            ):
                out = super().schedule(throttle_prefills=True)
            # The scheduled width includes the maximum copy reservation
            # for every lane. Charge actual stream progress across calls,
            # with a floor of one row per lane to bound prefill deferral.
            progress = 0
            for req in decode:
                count = req.num_output_tokens
                last = self._decode_frontier.get(req.request_id, count)
                progress += max(1, count - last)
                self._decode_frontier[req.request_id] = count
            self._decode_rows_left -= progress
            return out

        reserve = sum(
            r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
            for r in decode
        )
        cap = (budget - reserve) // pending
        # The upstream cap applies to verification rows too. Never truncate
        # them to a prompt's share, or split a lone unopposed prefill.
        if pending > 1 and cap > self.num_spec_tokens:
            with temporary_scheduler_limits(
                self, tokens=budget, slots=self.max_num_active_reqs, prefill_tokens=cap
            ):
                out = super().schedule(throttle_prefills=throttle_prefills)
        else:
            out = super().schedule(throttle_prefills=throttle_prefills)
        self._decode_frontier.clear()
        self._decode_rows_left = budget if out.total_num_scheduled_tokens else 0
        return out
