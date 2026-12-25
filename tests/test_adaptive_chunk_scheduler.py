# SPDX-License-Identifier: Apache-2.0
"""Mixed prefill and plain decode against vLLM's sync and async schedulers."""

from collections import deque

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from tests.scheduler_helpers import add_request, make_scheduler, update_scheduler
from vllm_metal.v1.adaptive_chunk_scheduler import (
    AdaptiveChunkScheduler,
    AsyncAdaptiveChunkScheduler,
)


@pytest.fixture(autouse=True)
def adaptive_prefill(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK", "1")


def _step(scheduler, pending=None):
    output = scheduler.schedule()
    update_scheduler(scheduler, output, pending=pending)
    return output


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_prefill_only_then_decode_only_matches_base(
    tmp_path, monkeypatch, async_scheduling
):
    options = {
        "async_scheduling": async_scheduling,
        "max_num_batched_tokens": 2048,
        "long_prefill_token_threshold": 1024,
    }
    adaptive = make_scheduler(tmp_path, **options)
    monkeypatch.delenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK")
    base = make_scheduler(tmp_path, **options)
    assert type(base) is (AsyncScheduler if async_scheduling else Scheduler)
    assert type(adaptive) is (
        AsyncAdaptiveChunkScheduler if async_scheduling else AdaptiveChunkScheduler
    )
    for scheduler in (base, adaptive):
        for name in ("a", "b"):
            add_request(scheduler, name, 4096)
    for _ in range(7):
        assert _step(adaptive) == _step(base)


@pytest.mark.parametrize(
    ("decodes", "chunk"), [(1, 1024), (2, 682), (4, 409), (8, 256)]
)
def test_chunk_shrinks_with_decode_load(tmp_path, monkeypatch, decodes, chunk):
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE", "0")
    scheduler = make_scheduler(tmp_path, max_num_seqs=9, max_num_batched_tokens=2048)
    streams = {str(i): 1 for i in range(decodes)}
    for name in streams:
        add_request(scheduler, name, 32)
    scheduler.schedule()
    add_request(scheduler, "long", 8192)
    for _ in range(2):
        assert scheduler.schedule().num_scheduled_tokens == {**streams, "long": chunk}


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("gap", [0, 1, 2])
def test_shared_chunks_and_bounded_decode_gaps(
    tmp_path, monkeypatch, async_scheduling, gap
):
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE", str(gap))
    scheduler = make_scheduler(
        tmp_path,
        async_scheduling=async_scheduling,
        long_prefill_token_threshold=2048,
        long_prefill_token_threshold_adaptive=True,
    )
    pending = deque() if async_scheduling else None
    add_request(scheduler, "stream", 32)
    _step(scheduler, pending)
    for name in ("a", "b", "queued"):
        add_request(scheduler, name, 3100)

    for i in range(6):
        if i:
            for _ in range(gap):
                assert _step(scheduler, pending).num_scheduled_tokens == {"stream": 1}
        # Both prompts finish their last 28 tokens with the sixth chunk.
        share = 512 if i < 5 else 540
        assert _step(scheduler, pending).num_scheduled_tokens == {
            "stream": 1,
            "a": share,
            "b": share,
        }
    assert all(not scheduler.requests[k].is_prefill_chunk for k in ("a", "b"))
    for _ in range(gap):
        assert _step(scheduler, pending).num_scheduled_tokens == {
            "stream": 1,
            "a": 1,
            "b": 1,
        }
    assert _step(scheduler, pending).num_scheduled_tokens["queued"] == 512


def test_running_prefills_cannot_consume_a_later_decode_slot(tmp_path):
    scheduler = make_scheduler(tmp_path, long_prefill_token_threshold=2048)
    for name in ("a", "b", "c"):
        add_request(scheduler, name, 8192)
    add_request(scheduler, "stream", 32)
    _step(scheduler)
    assert _step(scheduler).num_scheduled_tokens == {
        "a": 341,
        "b": 341,
        "c": 341,
        "stream": 1,
    }


def test_last_async_sample_does_not_hold_up_prefill(tmp_path):
    scheduler = make_scheduler(tmp_path, max_num_batched_tokens=2048)
    add_request(scheduler, "stream", 32, max_tokens=2)
    _step(scheduler)
    add_request(scheduler, "long", 3072)
    assert scheduler.schedule().num_scheduled_tokens == {"stream": 1, "long": 1024}
    assert scheduler.schedule().num_scheduled_tokens == {"long": 2048}


def test_minimum_respects_token_and_admission_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK", "4096")
    scheduler = make_scheduler(
        tmp_path,
        max_num_batched_tokens=2048,
        max_num_scheduled_tokens=1536,
        max_num_active_seqs=2,
    )
    add_request(scheduler, "stream", 32)
    _step(scheduler)
    add_request(scheduler, "first", 8192)
    add_request(scheduler, "second", 8192)
    assert _step(scheduler).num_scheduled_tokens == {"stream": 1, "first": 1535}


def test_preempted_chunk_does_not_trigger_another_gap(tmp_path):
    # Only one chunk fits alongside the stream. Let vLLM preempt the prompt.
    scheduler = make_scheduler(
        tmp_path,
        max_num_batched_tokens=2048,
        scheduler_reserve_full_isl=False,
        block_size=16,
        num_blocks=96,
    )
    add_request(scheduler, "stream", 32)
    _step(scheduler)
    add_request(scheduler, "long", 2048)
    mixed = {"stream": 1, "long": 1024}
    assert _step(scheduler).num_scheduled_tokens == mixed
    assert _step(scheduler).num_scheduled_tokens == {"stream": 1}
    preempted = _step(scheduler)
    assert preempted.num_scheduled_tokens == {"stream": 1}
    assert preempted.preempted_req_ids == {"long"}
    assert _step(scheduler).num_scheduled_tokens == mixed


def test_cache_hit_only_counts_new_prefill_towards_interleave(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS", "512")
    scheduler = make_scheduler(
        tmp_path, enable_prefix_caching=True, max_num_batched_tokens=2048
    )
    add_request(scheduler, "stream", 2048)
    _step(scheduler)
    add_request(scheduler, "cached", 2112)
    assert _step(scheduler).num_scheduled_tokens == {"stream": 1, "cached": 64}
    add_request(scheduler, "long", 8192)
    streams = {"stream": 1, "cached": 1}
    assert _step(scheduler).num_scheduled_tokens == {**streams, "long": 682}
    # vLLM normally admits a one-token cache hit even on a throttled step.
    add_request(scheduler, "hit", 2049)
    assert _step(scheduler).num_scheduled_tokens == streams
    assert _step(scheduler).num_scheduled_tokens["hit"] == 1


@pytest.mark.parametrize("defer", [False, True])
def test_failed_schedule_restores_limits(tmp_path, monkeypatch, defer):
    scheduler = make_scheduler(tmp_path, long_prefill_token_threshold_adaptive=True)
    add_request(scheduler, "stream", 32)
    scheduler.schedule()
    for name in ("a", "b", "queued"):
        add_request(scheduler, name, 8192)
    if defer:
        scheduler.schedule()
        assert scheduler.prefill_capacity_bound

    def fail(self, *, throttle_prefills):
        assert throttle_prefills is defer
        assert not self.prefill_capacity_bound
        assert self.max_num_active_reqs == 3
        if not defer:
            assert self.max_num_scheduled_tokens == 4097
            assert self.scheduler_config.long_prefill_token_threshold == 2048
            assert not self.adaptive_long_prefill_threshold
        raise RuntimeError("schedule failed")

    monkeypatch.setattr(AsyncScheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="schedule failed"):
        scheduler.schedule()
    assert scheduler.max_num_active_reqs == 4
    assert scheduler.max_num_scheduled_tokens == 8192
    assert scheduler.scheduler_config.long_prefill_token_threshold == 0
    assert scheduler.adaptive_long_prefill_threshold
    assert scheduler.prefill_capacity_bound is defer


def test_speculative_prefill_shares_prompt_budget_and_bounds_decode_burst(
    tmp_path, monkeypatch
):
    from vllm_metal.config import ASYNC_MTP_CHUNK_SCHEDULER

    monkeypatch.delenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK")
    scheduler = make_scheduler(
        tmp_path,
        scheduler_cls=ASYNC_MTP_CHUNK_SCHEDULER,
        async_scheduling=True,
        max_num_batched_tokens=16,
    )
    add_request(scheduler, "long", 64)
    assert _step(scheduler).num_scheduled_tokens == {"long": 16}
    add_request(scheduler, "short", 8)
    assert _step(scheduler).num_scheduled_tokens == {"long": 8, "short": 8}
    for _ in range(16):
        assert _step(scheduler).num_scheduled_tokens == {"short": 1}
    assert _step(scheduler).num_scheduled_tokens["long"] > 0
    # A prompt with a short uncached tail must not wait for a decode burst.
    add_request(scheduler, "tail", 9)
    assert _step(scheduler).num_scheduled_tokens["tail"] > 0
    assert _step(scheduler).num_scheduled_tokens["tail"] > 0


def test_async_copy_slots_do_not_exhaust_decode_burst(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_metal.config import ASYNC_MTP_CHUNK_SCHEDULER

    monkeypatch.delenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK")
    scheduler = make_scheduler(
        tmp_path,
        scheduler_cls=ASYNC_MTP_CHUNK_SCHEDULER,
        async_scheduling=True,
        max_num_batched_tokens=16,
    )
    add_request(scheduler, "long", 80)
    _step(scheduler)
    add_request(scheduler, "short", 8, max_tokens=8)
    _step(scheduler)
    req = scheduler.requests["short"]
    # One sample and seven unverified copies are still in flight.
    req.num_output_placeholders = 8
    req.num_computed_tokens += 8
    req.spec_token_ids = [-1] * 7
    throttled = []

    def record(self, throttle_prefills=False):
        throttled.append(throttle_prefills)
        return SimpleNamespace(total_num_scheduled_tokens=8)

    monkeypatch.setattr(AsyncScheduler, "schedule", record)
    for _ in range(3):
        scheduler.schedule()
    assert throttled == [True, True, True]


def test_async_mtp_reserves_private_prefill_but_shares_cached_blocks(
    tmp_path, monkeypatch
):
    from vllm.v1.request import RequestStatus

    from vllm_metal.config import ASYNC_MTP_CHUNK_SCHEDULER

    monkeypatch.delenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK")
    scheduler = make_scheduler(
        tmp_path,
        scheduler_cls=ASYNC_MTP_CHUNK_SCHEDULER,
        async_scheduling=True,
        enable_prefix_caching=True,
        num_blocks=7,  # null + six usable pages
        max_num_batched_tokens=16,
        block_size=16,
    )
    for key in ("first", "second"):
        add_request(scheduler, key, 64, max_tokens=1)
    # Two first chunks fit, two complete cold prompts do not.
    assert _step(scheduler).num_scheduled_tokens == {"first": 16}
    scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)
    # Prime the rest of the prefix before admitting two cached requests.
    for _ in range(3):
        _step(scheduler)
    for key in ("third", "fourth"):
        add_request(scheduler, key, 64)
    assert _step(scheduler).num_scheduled_tokens == {"third": 8, "fourth": 8}
