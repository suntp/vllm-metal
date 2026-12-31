# SPDX-License-Identifier: Apache-2.0
"""Mixed prefill and plain decode against vLLM's sync and async schedulers."""

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from tests.scheduler_helpers import add_request, make_scheduler, update_scheduler
from vllm_metal.v1.adaptive_chunk_scheduler import (
    AdaptiveChunkScheduler,
    AsyncAdaptiveChunkScheduler,
    AsyncMTPChunkScheduler,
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


def _mtp_scheduler(tmp_path, monkeypatch, **kwargs):
    from vllm_metal.config import ASYNC_MTP_CHUNK_SCHEDULER

    monkeypatch.delenv("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK")
    return make_scheduler(
        tmp_path,
        scheduler_cls=ASYNC_MTP_CHUNK_SCHEDULER,
        async_scheduling=True,
        **kwargs,
    )


def test_speculative_prefill_shares_prompt_budget_and_bounds_decode_burst(
    tmp_path, monkeypatch
):
    scheduler = _mtp_scheduler(
        tmp_path,
        monkeypatch,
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


def _hybrid_prompt_queue(tmp_path, monkeypatch, boundary):
    import torch
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.request import Request

    scheduler = _mtp_scheduler(
        tmp_path,
        monkeypatch,
        enable_prefix_caching=True,
        block_size=16,
        prefix_match_unit=4,
        prefix_cache_retention_interval=64,
        max_num_batched_tokens=64,
        mamba_spec=MambaSpec(
            block_size=16,
            shapes=((8,),),
            dtypes=(torch.bfloat16,),
        ),
        checkpoint_alignment=4,
    )
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256)

    def enqueue(i, prefix=10, length=boundary):
        tokens = [prefix] * length + [11 + i] * 8
        scheduler.add_request(
            Request(
                str(i), tokens, SamplingParams(max_tokens=1), None, block_hasher=hasher
            )
        )

    return scheduler, enqueue


def test_short_arrivals_cannot_renew_the_long_prompt_delay(tmp_path, monkeypatch):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 192)
    enqueue(0)
    assert _step(scheduler).num_scheduled_tokens == {"0": 64}
    enqueue(1, prefix=20, length=40)
    assert _step(scheduler).num_scheduled_tokens == {"1": 48}
    enqueue(2, prefix=21, length=40)
    assert _step(scheduler).num_scheduled_tokens["0"] > 0


def test_share_full_pages_before_finishing_competing_prompts(tmp_path, monkeypatch):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 192)
    scheduler._neighbor_alignment = scheduler.hash_block_size
    enqueue(0)
    _step(scheduler)
    for i in range(1, 4):
        enqueue(i, prefix=10 + i, length=20)

    first = _step(scheduler)
    assert first.num_scheduled_tokens == {"1": 16, "2": 16, "3": 16}
    final = _step(scheduler)
    assert final.num_scheduled_tokens == {"1": 12, "2": 12, "3": 12}
    # Preserve the previous hash inside the last page for a changed suffix.
    enqueue(4, prefix=11, length=20)
    assert _step(scheduler).scheduled_new_reqs[0].num_computed_tokens == 20


def test_cold_siblings_reuse_the_first_checkpoint(tmp_path, monkeypatch):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 64)
    scheduler._neighbor_alignment = scheduler.hash_block_size
    enqueue(0)
    enqueue(1)
    first = _step(scheduler)
    assert first.num_scheduled_tokens == {"0": 64}
    # The shared cut is now available. Do not defer another turn for
    # the producing request to finish its private tail.
    sibling = _step(scheduler).scheduled_new_reqs
    assert [(r.req_id, r.num_computed_tokens) for r in sibling] == [("1", 64)]


@pytest.mark.parametrize("internal", [True, False], ids=["internal", "split"])
def test_first_prefill_keeps_neighbor_and_identical_prompt_hits(
    tmp_path, monkeypatch, internal
):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 100)
    scheduler._neighbor_alignment = scheduler.hash_block_size
    scheduler.mamba_has_prefill_checkpoint_blocks = internal
    enqueue(0)
    _step(scheduler)
    if not internal:
        assert _step(scheduler).num_scheduled_tokens == {"0": 32}
    final = _step(scheduler)
    if not internal:
        assert final.num_scheduled_tokens == {"0": 8}
        _step(scheduler)
    _step(scheduler)
    # No siblings were present when the producer finished. The next two
    # requests need different recurrent states from the same physical page.
    enqueue(1)
    enqueue(0)
    hits = {}
    for _ in range(3):
        out = _step(scheduler)
        hits.update((r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs)
        if len(hits) == 2:
            break
    assert hits == {"1": 100, "0": 104}
    ((boundary, slots),) = final.metal_prompt_checkpoints["0"]
    assert boundary == 100 and len(slots) == 1 and slots[0] > 0


def test_disk_and_neighbor_checkpoints_have_separate_slots_in_scan_order(
    tmp_path, monkeypatch
):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 100)
    scheduler._neighbor_alignment = scheduler.hash_block_size
    enqueue(0)
    _step(scheduler)
    req = scheduler.requests["0"]
    assert req.num_computed_tokens == 64
    scheduler.connector = SimpleNamespace(requires_full_checkpoint=True)
    output = SimpleNamespace(num_scheduled_tokens={"0": 40})
    retained = []
    scheduler._retain_previous_checkpoint(output, req, 104, retained)
    (full, a), (neighbor, b) = output.metal_prompt_checkpoints["0"]
    assert (full, neighbor) == (96, 100)
    assert a + b == tuple(block.block_id for block in retained)
    assert set(a).isdisjoint(b)


def test_neighbor_checkpoint_cannot_recycle_a_slot_in_the_same_batch(
    tmp_path, monkeypatch
):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 20)
    scheduler._neighbor_alignment = scheduler.hash_block_size
    pool = scheduler.kv_cache_manager.block_pool
    publish = scheduler._update_after_schedule

    def with_one_spare(output):
        pinned = pool.get_new_blocks(pool.get_num_free_blocks() - 1)
        try:
            publish(output)
        finally:
            pool.free_blocks(pinned)

    monkeypatch.setattr(scheduler, "_update_after_schedule", with_one_spare)
    enqueue(0)
    enqueue(1, prefix=21)
    out = _step(scheduler)
    assert len(out.scheduled_new_reqs) == 2
    assert len(out.metal_prompt_checkpoints) == 1


@pytest.mark.parametrize("boundary", [96, 100], ids=["whole-page", "partial-page"])
def test_prefill_siblings_replay_a_missing_checkpoint_once(
    tmp_path, monkeypatch, boundary
):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, boundary)
    enqueue(0)
    for _ in range(3):
        _step(scheduler)
    # The attention prefix goes farther than the last retained GDN state.
    for i in range(1, 4):
        enqueue(i)
    # Sharing the budget would split the replay before page 6. The
    # producer must reach it in one step, then finish any partial page.
    out = _step(scheduler)
    assert out.num_scheduled_tokens == {"1": 32}
    hits = {"1": out.scheduled_new_reqs[0].num_computed_tokens}
    for _ in range(4):
        out = _step(scheduler)
        hits.update((r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs)
        if len(hits) == 3:
            break
    assert hits == {"1": 64, "2": boundary, "3": boundary}


def test_internal_checkpoint_preserves_shared_tail(monkeypatch):
    from weakref import WeakSet

    scheduler = object.__new__(AsyncMTPChunkScheduler)
    scheduler._prefill_depth = 1
    scheduler.cache_config = SimpleNamespace(block_size=8)
    scheduler.block_size = 8
    scheduler.hash_block_size = 2
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.mamba_prefill_checkpoint_alignment = 2
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_partial_cache_hit = scheduler.mamba_shared_prefix_checkpoint = True

    class Prompt:
        num_prompt_tokens = num_tokens = 24
        num_computed_tokens = 0
        shared_prefix_boundary = 20
        block_hashes = ()

    req = Prompt()
    scheduler._shared_prefills = WeakSet()
    split = scheduler._mamba_block_aligned_split
    # Eight rows hit locally. First finish the page, then materialize
    # the shared state via the manager's partial-tail copy.
    assert split(req, 16, num_new_local_computed_tokens=8) == 8
    req.num_computed_tokens = 16
    assert split(req, 8) == 4

    # Whole-page forks and unopposed prompts need no extra cut.
    req.num_computed_tokens = 0
    req.shared_prefix_boundary = 16
    assert split(req, 24) == 16
    req.shared_prefix_boundary = 0
    assert split(req, 24) == 24

    # Competing prefill work can change the last chunk. Even if the peer
    # exits, preserve both the whole page and the tail.
    scheduler.requests = {"r": req}
    scheduler._prefix_groups = (object(),)
    monkeypatch.setattr(AsyncScheduler, "_update_after_schedule", lambda *_: None)
    scheduler._update_after_schedule(
        SimpleNamespace(num_scheduled_tokens={"r": 8}, total_num_scheduled_tokens=16)
    )
    req.num_computed_tokens = 8
    assert split(req, 16) == 8
    req.num_computed_tokens = 16
    assert split(req, 8) == 6


def test_prefix_aliases_stop_at_published_tail(monkeypatch):
    seen = []
    scheduler = object.__new__(AsyncMTPChunkScheduler)
    scheduler.hash_block_size = 2
    scheduler.block_size = 8
    req = SimpleNamespace(
        num_prompt_tokens=16,
        num_computed_tokens=8,
        block_hashes=range(8),
        shared_prefix_boundary=12,
    )
    scheduler.requests = {"r": req}
    pool = SimpleNamespace(
        cache_partial_block=lambda **kw: seen.append(kw["num_tokens"])
    )
    block = SimpleNamespace(block_hash_num_tokens=14)
    scheduler._prefix_groups = (
        SimpleNamespace(
            req_to_blocks={"r": [None, block]}, block_pool=pool, kv_cache_group_id=0
        ),
    )
    monkeypatch.setattr(AsyncScheduler, "_update_after_schedule", lambda *_: None)
    output = SimpleNamespace(
        num_scheduled_tokens={"r": 6}, total_num_scheduled_tokens=6
    )
    scheduler._update_after_schedule(output)
    assert seen == [10, 12]
    block.block_hash_num_tokens = 10
    scheduler._update_after_schedule(output)
    assert seen == [10, 12]
    assert scheduler._last_junction == (3, 5)
    scheduler._junction_groups = [0]
    pool.get_cached_block = lambda key, _: (
        [block] if key == 5 else [SimpleNamespace(is_null=False, ref_cnt=1)]
    )
    scheduler.kv_cache_manager = SimpleNamespace(block_pool=pool)
    block.is_null = False
    block.ref_cnt = 0
    pool.touch = lambda blocks: setattr(blocks[0], "ref_cnt", blocks[0].ref_cnt + 1)
    pool.free_blocks = lambda blocks: setattr(
        blocks[0], "ref_cnt", blocks[0].ref_cnt - 1
    )
    scheduler._refresh_junction()
    assert block.ref_cnt == 0
    pool.get_cached_block = lambda key, _: [block] if key == 5 else None
    scheduler._refresh_junction()
    assert scheduler._last_junction is None


@pytest.mark.parametrize("invariant", [False, True])
def test_cached_greedy_tails_start_decode_together(tmp_path, monkeypatch, invariant):
    monkeypatch.setattr("vllm.envs.VLLM_BATCH_INVARIANT", invariant)
    monkeypatch.setattr("vllm_metal.v1.model_provider.is_qwen4_moe", lambda _: True)
    scheduler = _mtp_scheduler(
        tmp_path, monkeypatch, enable_prefix_caching=True, block_size=16
    )
    add_request(scheduler, "first", 33)
    assert _step(scheduler).num_scheduled_tokens == {"first": 33}
    add_request(scheduler, "second", 33)
    expected = {"second": 1} if invariant else {"first": 1, "second": 1}
    assert _step(scheduler).num_scheduled_tokens == expected
    assert _step(scheduler).num_scheduled_tokens == {"first": 1, "second": 1}
    add_request(scheduler, "later", 33)
    assert _step(scheduler).num_scheduled_tokens == {
        "first": 1,
        "second": 1,
        "later": 1,
    }


def test_async_copy_slots_do_not_exhaust_decode_burst(tmp_path, monkeypatch):
    scheduler = _mtp_scheduler(
        tmp_path,
        monkeypatch,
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

    scheduler = _mtp_scheduler(
        tmp_path,
        monkeypatch,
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


def test_dflash_reserves_copy_space_only_for_confirmed_batches(monkeypatch):
    from weakref import WeakKeyDictionary

    class Stream:
        num_output_tokens = 0
        prompt_token_ids = None
        sampling_params = SimpleNamespace(temperature=0)

    scheduler = object.__new__(AsyncMTPChunkScheduler)
    scheduler._prefix_groups = ()
    scheduler._draft_block = 4
    scheduler._last_committed = WeakKeyDictionary()
    a, b = Stream(), Stream()
    scheduler.requests = {"a": a, "b": b}
    monkeypatch.setattr(AsyncScheduler, "_update_after_schedule", lambda *_: None)

    def schedule(n, m, limit=7):
        a.num_output_tokens += n
        b.num_output_tokens += m
        out = SimpleNamespace(
            num_scheduled_tokens={"a": 4, "b": 4},
            num_spec_tokens_to_schedule=limit,
        )
        scheduler._update_after_schedule(out)
        return out.num_spec_tokens_to_schedule

    scheduler.num_spec_tokens = 7
    # Reserve only if every prompt has a disjoint and unambiguous source.
    tail = list(range(24))
    for stream in (a, b):
        stream.prompt_token_ids = tail + list(range(24, 32)) + tail
        stream.num_prompt_tokens = len(stream.prompt_token_ids)
        stream.num_computed_tokens = stream.num_prompt_tokens - 4
    assert schedule(0, 0) == 7
    assert schedule(1, 1) == 7
    assert schedule(1, 1) == 3
    a, b = Stream(), Stream()
    scheduler.requests = {"a": a, "b": b}
    assert schedule(0, 0) == 3
    assert schedule(4, 4) == 7
    assert schedule(4, 1) == 3
    assert schedule(4, 4, limit=2) == 2
    b.sampling_params = SimpleNamespace(temperature=0.7)
    assert schedule(4, 4) == 3


def test_plain_final_sample_reaches_client_before_prefill_resumes(
    tmp_path, monkeypatch
):
    scheduler = _mtp_scheduler(tmp_path, monkeypatch, max_num_batched_tokens=16)
    pending = deque()
    add_request(scheduler, "long", 64)
    _step(scheduler, pending)
    add_request(scheduler, "short", 8, max_tokens=2)
    _step(scheduler, pending)
    assert _step(scheduler, pending).num_scheduled_tokens == {"short": 1}
    # A full prefill here delays delivery of the final asynchronous sample.
    assert not _step(scheduler, pending).num_scheduled_tokens
    assert _step(scheduler, pending).num_scheduled_tokens == {"long": 16}


def test_cold_first_chunk_leaves_room_for_arrivals(tmp_path, monkeypatch):
    scheduler, enqueue = _hybrid_prompt_queue(tmp_path, monkeypatch, 192)
    enqueue(0)
    first = _step(scheduler)
    assert first.num_scheduled_tokens == {"0": 64}
    while scheduler.has_requests():
        _step(scheduler)
    enqueue(1, prefix=20)
    assert _step(scheduler).num_scheduled_tokens == {"1": 32}
    # If no one arrives, the next step gets the whole budget back.
    assert _step(scheduler).num_scheduled_tokens == {"1": 64}
