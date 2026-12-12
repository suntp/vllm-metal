# SPDX-License-Identifier: Apache-2.0
"""Step-local limits for vLLM's scheduler."""

from collections.abc import Iterator
from contextlib import contextmanager

from vllm.v1.core.sched.scheduler import Scheduler

PREFILL_TAIL_TOKENS = 64


@contextmanager
def temporary_scheduler_limits(
    scheduler: Scheduler,
    *,
    tokens: int,
    slots: int,
    prefill_tokens: int = 0,
    defer_prefill: bool = False,
) -> Iterator[None]:
    """Bound admission and each prompt without changing vLLM's queue order."""
    config = scheduler.scheduler_config
    old_tokens = scheduler.max_num_scheduled_tokens
    old_slots = scheduler.max_num_active_reqs
    old_threshold = config.long_prefill_token_threshold
    adaptive = scheduler.adaptive_long_prefill_threshold
    capacity_bound = scheduler.prefill_capacity_bound
    try:
        scheduler.max_num_scheduled_tokens = tokens
        scheduler.max_num_active_reqs = slots
        if prefill_tokens:
            # vLLM's adaptive floor could raise a row above its share.
            config.long_prefill_token_threshold = prefill_tokens
            scheduler.adaptive_long_prefill_threshold = False
        if defer_prefill:
            # A capped step can leave a backlog. vLLM would then ignore
            # throttle_prefills even for a bounded decode-only interval.
            scheduler.prefill_capacity_bound = False
        yield
    finally:
        scheduler.max_num_scheduled_tokens = old_tokens
        scheduler.max_num_active_reqs = old_slots
        config.long_prefill_token_threshold = old_threshold
        scheduler.adaptive_long_prefill_threshold = adaptive
        if defer_prefill:
            scheduler.prefill_capacity_bound = capacity_bound
