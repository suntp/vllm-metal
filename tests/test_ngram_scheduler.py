# SPDX-License-Identifier: Apache-2.0
"""Exercise prompt admission with vLLM's async scheduler and real KV allocator."""

import json
from collections import deque
from itertools import pairwise

import pytest
import torch
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.tiny_configs import TINY_QWEN3_CONFIG
from vllm_metal.config import reset_config
from vllm_metal.v1.ngram_scheduler import InterleavedNgramScheduler
from vllm_metal.v1.spec_decode import resolve_async_ngram_drafts


@pytest.fixture(autouse=True)
def interleave(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_NGRAM_INTERLEAVE", "1")


def _scheduler(tmp_path, *, k2=0, k3=0, **options):
    model = dict(
        TINY_QWEN3_CONFIG,
        max_position_embeddings=max(9216, options.get("max_model_len", 9216)),
    )
    (tmp_path / "config.json").write_text(json.dumps(model))
    options = {"max_model_len": 9216, "enable_prefix_caching": False, **options}
    reset_config()
    try:
        cfg = EngineArgs(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_num_seqs=4,
            max_num_batched_tokens=8192,
            speculative_config={
                "method": "ngram",
                "num_speculative_tokens": 3,
                "num_speculative_tokens_per_batch_size": [
                    (1, 1, 3),
                    (2, 2, k2),
                    (3, 4, k3),
                ],
            },
            **options,
        ).create_engine_config()
    finally:
        reset_config()
    block_size = cfg.cache_config.block_size
    spec = FullAttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    cache = KVCacheConfig(
        num_blocks=4096,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
        kv_cache_layout="LBNHC",
    )
    cfg.cache_config.num_gpu_blocks = cache.num_blocks
    register_all_kvcache_specs(cfg)
    return cfg.scheduler_config.get_scheduler_cls()(
        vllm_config=cfg,
        kv_cache_config=cache,
        block_size=block_size,
        structured_output_manager=StructuredOutputManager(cfg),
    )


def _add(scheduler, name, size, *, max_tokens=32):
    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    scheduler.add_request(Request(name, [10] * size, params, None))


@pytest.mark.parametrize("first_max", [64, 12])
def test_interleave_mixed_steps_and_drain_all_requests(tmp_path, first_max):
    scheduler = _scheduler(tmp_path)
    assert isinstance(scheduler, InterleavedNgramScheduler)
    _add(scheduler, "a", 8192, max_tokens=first_max)
    requests = {}
    pending = deque()
    chunks = {"b": [], "c": []}
    chunk_steps = {"b": [], "c": []}
    ready_at_admission = []
    # Keep one output outstanding, as on the two-entry async engine queue.
    for step in range(96):
        if step == 1:
            _add(scheduler, "b", 8192)
            _add(scheduler, "c", 8192)
        requests.update(scheduler.requests)
        first_is_running = "a" in scheduler.requests
        raw = scheduler.schedule()
        assert scheduler.max_num_scheduled_tokens == 8192
        assert scheduler.max_num_active_reqs == 4
        assert scheduler.scheduler_config.long_prefill_token_threshold == 0
        if step == 0:
            assert raw.num_scheduled_tokens == {"a": 8192}
        if step == 1:
            assert raw.num_scheduled_tokens == {"a": 4}
            assert raw.num_spec_tokens_to_schedule == 3
        for new in raw.scheduled_new_reqs:
            if new.req_id != "a":
                active = "a" if new.req_id == "b" else "b"
                ready_at_admission.append(requests[active].num_output_tokens)
        actual = resolve_async_ngram_drafts(raw, None)
        rows = actual.num_scheduled_tokens
        if any(rows.get(key, 0) > 1 for key in ("b", "c")):
            # If A has its last sample in flight, the spare decode slot
            # must not start C alongside the last chunk of B.
            if rows.get("b", 0) > 1 and first_is_running:
                assert "c" not in rows
            if first_max == 64:
                assert rows["a"] == 1
                assert raw.num_spec_tokens_to_schedule == 0
            for req_id, sizes in chunks.items():
                if rows.get(req_id, 0) > 1:
                    sizes.append(rows[req_id])
                    chunk_steps[req_id].append(step)
        pending.append(
            (
                raw,
                ModelRunnerOutput(
                    req_ids=list(rows),
                    sampled_token_ids=[
                        [] if requests[k].is_prefill_chunk else [23] for k in rows
                    ],
                ),
            )
        )
        if len(pending) == 2:
            scheduler.update_from_output(*pending.popleft())
        if not scheduler.has_requests():
            while pending:
                scheduler.update_from_output(*pending.popleft())
            break
    if first_max == 64:
        assert ready_at_admission == [8, 8]
        assert chunks == {"b": [1024] * 8, "c": [1024] * 8}
        assert [b - a for a, b in pairwise(chunk_steps["b"])] == [1, 2, 1, 2, 1, 2, 1]
        assert [b - a for a, b in pairwise(chunk_steps["c"])] == [1, 1, 2, 2, 2, 1, 1]
    else:
        # The first stream has finished before B finishes its prefill. Stock
        # scheduling can start C alongside B without delaying any decode.
        assert ready_at_admission == [8, 0]
    assert [r.num_output_tokens for r in requests.values()] == [first_max, 32, 32]
    assert not scheduler.has_requests()


@pytest.mark.parametrize(("size", "k2", "expected"), [(2048, 0, 2048), (8192, 1, 8188)])
def test_short_prompts_and_active_drafting_keep_the_original_batch(
    tmp_path, size, k2, expected
):
    scheduler = _scheduler(tmp_path, k2=k2)
    _add(scheduler, "decode", size)
    scheduler.schedule()
    _add(scheduler, "next", size)
    assert scheduler.schedule().num_scheduled_tokens == {"decode": 4, "next": expected}


def test_stalled_output_cannot_hold_admission_indefinitely(tmp_path, monkeypatch):
    scheduler = _scheduler(tmp_path)
    _add(scheduler, "decode", 8192)
    scheduler.schedule()
    _add(scheduler, "next", 8192)

    # Freeze the running request before its first output is committed.
    def observe(scheduler, **kwargs):
        return scheduler.max_num_scheduled_tokens, scheduler.max_num_active_reqs

    monkeypatch.setattr(AsyncScheduler, "schedule", observe)
    assert [scheduler.schedule() for _ in range(8)] == [(8192, 1)] * 8
    assert scheduler.schedule() == (1028, 2)


def test_failed_schedule_restores_admission(tmp_path, monkeypatch):
    scheduler = _scheduler(tmp_path, long_prefill_token_threshold_adaptive=True)
    _add(scheduler, "decode", 8192)
    scheduler.schedule()
    _add(scheduler, "next", 8192)

    def fail(scheduler, **kwargs):
        assert scheduler.max_num_active_reqs == 2
        assert scheduler.scheduler_config.long_prefill_token_threshold == 1024
        assert not scheduler.adaptive_long_prefill_threshold
        raise RuntimeError("schedule failed")

    # Skip the bounded head start so the failing call owns a prefill cap.
    scheduler._decode_only_steps = 8
    monkeypatch.setattr(AsyncScheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="schedule failed"):
        scheduler.schedule()
    assert scheduler.max_num_active_reqs == 4
    assert scheduler.max_num_scheduled_tokens == 8192
    assert scheduler.scheduler_config.long_prefill_token_threshold == 0
    assert scheduler.adaptive_long_prefill_threshold


@pytest.mark.parametrize("adaptive", [False, True])
def test_prefill_chunk_stays_bounded_when_decode_has_no_work(tmp_path, adaptive):
    scheduler = _scheduler(tmp_path, long_prefill_token_threshold_adaptive=adaptive)
    _add(scheduler, "decode", 8192, max_tokens=1)
    scheduler.schedule()
    _add(scheduler, "next", 8192)
    _add(scheduler, "waiting", 8192)

    # The first request has its last token in flight. Its decode reservation
    # cannot grow the next request's chunk or start a second prompt.
    assert scheduler.schedule().num_scheduled_tokens == {"next": 1024}


@pytest.mark.parametrize(
    ("k3", "second_prompt", "paired"),
    [
        pytest.param(0, 8192, True, id="paired"),
        pytest.param(1, 8192, False, id="drafting"),
        pytest.param(0, 7168, False, id="short"),
    ],
)
def test_pair_long_prefills_only_when_both_are_eligible(
    tmp_path, k3, second_prompt, paired
):
    scheduler = _scheduler(tmp_path, k3=k3)
    for name in ("a", "b"):
        _add(scheduler, name, 2048)
    assert scheduler.schedule().num_scheduled_tokens == {"a": 2048, "b": 2048}
    _add(scheduler, "c", 8192)
    _add(scheduler, "d", second_prompt)
    scheduler._decode_only_steps = 8
    if paired:
        expected = {"a": 1, "b": 1, "c": 512, "d": 512}
        assert scheduler.schedule().num_scheduled_tokens == expected
        assert scheduler.schedule().num_scheduled_tokens == expected
        scheduler.finish_requests("c", RequestStatus.FINISHED_ABORTED)
        assert scheduler.schedule().num_scheduled_tokens.get("d") == 1024
    else:
        assert scheduler.schedule().num_scheduled_tokens == {
            "a": 1,
            "b": 1,
            "c": 8190 if k3 else 1024,
        }
    assert scheduler.max_num_scheduled_tokens == 8192
    assert scheduler.max_num_active_reqs == 4
    assert scheduler.scheduler_config.long_prefill_token_threshold == 0


def test_paired_head_start_uses_queued_k0_output(tmp_path):
    scheduler = _scheduler(tmp_path)
    for name in ("a", "b"):
        _add(scheduler, name, 2048)
    initial = scheduler.schedule()
    _add(scheduler, "c", 8192)
    _add(scheduler, "d", 8192)
    output = ModelRunnerOutput(req_ids=["a", "b"], sampled_token_ids=[[23], [23]])
    pair = {"a": 1, "b": 1, "c": 512, "d": 512}
    last = initial
    for _ in range(7):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"a": 1, "b": 1}
        scheduler.update_from_output(last, output)
        last = step
    assert [scheduler.requests[name].num_output_tokens for name in ("a", "b")] == [7, 7]
    assert scheduler.schedule().num_scheduled_tokens == pair


def test_paired_head_start_does_not_credit_unverified_drafts(tmp_path):
    scheduler = _scheduler(tmp_path)
    for name in ("a", "b"):
        _add(scheduler, name, 2048)
    scheduler.schedule()
    for request in scheduler.running:
        request.append_output_token_ids([23] * 5)
        request.num_output_placeholders = 3
    _add(scheduler, "c", 8192)
    _add(scheduler, "d", 8192)
    assert scheduler._mixed_limits().head_start


def test_pair_reverts_to_single_cap_when_later_prompt_finishes_first(tmp_path):
    scheduler = _scheduler(tmp_path, max_model_len=12288)

    def commit(step):
        rows = list(step.num_scheduled_tokens)
        scheduler.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=rows,
                sampled_token_ids=[
                    [] if scheduler.requests[name].is_prefill_chunk else [23]
                    for name in rows
                ],
            ),
        )

    for name in ("a", "b"):
        _add(scheduler, name, 2048, max_tokens=128)
    commit(scheduler.schedule())
    _add(scheduler, "c", 11264)
    _add(scheduler, "d", 8192)
    scheduler._decode_only_steps = 8
    for _ in range(16):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"a": 1, "b": 1, "c": 512, "d": 512}
        commit(step)

    assert scheduler.requests["c"].is_prefill_chunk
    assert not scheduler.requests["d"].is_prefill_chunk
    assert scheduler.schedule().num_scheduled_tokens == {
        "a": 1,
        "b": 1,
        "c": 1024,
        "d": 1,
    }


@pytest.mark.parametrize(("prompt_tokens", "k2"), [(7168, 0), (8192, 1)])
def test_medium_prefill_or_drafting_batch_keeps_regular_cadence(
    tmp_path, prompt_tokens, k2
):
    scheduler = _scheduler(tmp_path, k2=k2)
    for name in ("a", "b"):
        _add(scheduler, name, 2048, max_tokens=64)
    assert scheduler.schedule().num_scheduled_tokens == {"a": 2048, "b": 2048}
    _add(scheduler, "prompt", prompt_tokens)
    scheduler._decode_only_steps = 8
    chunks = prompt_tokens // 1024
    offsets = [
        i
        for i in range(chunks + (chunks - 1) // 2)
        if scheduler.schedule().num_scheduled_tokens.get("prompt")
    ]
    assert [b - a for a, b in pairwise(offsets)] == [1, 2, 1, 2, 1, 2, 1][: chunks - 1]


def test_failed_decode_only_step_restores_prefill_capacity(tmp_path, monkeypatch):
    scheduler = _scheduler(tmp_path)
    _add(scheduler, "decode", 8192)
    scheduler.schedule()
    _add(scheduler, "prefill", 8192)
    _add(scheduler, "waiting", 8192)
    scheduler._decode_only_steps = 8
    for _ in range(2):
        assert scheduler.schedule().num_scheduled_tokens["prefill"] == 1024
    assert scheduler.prefill_capacity_bound

    def fail(scheduler, *, throttle_prefills=False):
        assert throttle_prefills
        assert not scheduler.prefill_capacity_bound
        raise RuntimeError("schedule failed")

    monkeypatch.setattr(AsyncScheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="schedule failed"):
        scheduler.schedule()
    assert scheduler.prefill_capacity_bound
    assert scheduler.max_num_active_reqs == 4


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"enable_prefix_caching": True}, id="cached"),
        pytest.param({"scheduling_policy": "priority"}, id="priority"),
        pytest.param({"long_prefill_token_threshold": 1024}, id="capped"),
        pytest.param(
            {"enable_chunked_prefill": False, "max_model_len": 8192}, id="unchunked"
        ),
        pytest.param({"k2": 1, "k3": 1}, id="always-drafting"),
    ],
)
def test_keep_upstream_admission(tmp_path, options):
    assert type(_scheduler(tmp_path, **options)) is AsyncScheduler


def test_default_scheduler_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_METAL_NGRAM_INTERLEAVE")
    assert type(_scheduler(tmp_path)) is AsyncScheduler
