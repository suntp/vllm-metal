# SPDX-License-Identifier: Apache-2.0
"""Exercise prompt admission with vLLM's async scheduler and real KV allocator."""

import json
from collections import deque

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
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.tiny_configs import TINY_QWEN3_CONFIG
from vllm_metal.config import reset_config
from vllm_metal.v1.ngram_scheduler import InterleavedNgramScheduler
from vllm_metal.v1.spec_decode import resolve_async_ngram_drafts


@pytest.fixture(autouse=True)
def interleave(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_NGRAM_INTERLEAVE", "1")


def _scheduler(tmp_path, *, k2=0, k3=0, **options):
    model = dict(TINY_QWEN3_CONFIG, max_position_embeddings=9216)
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


@pytest.mark.parametrize("first_max", [32, 12])
def test_interleave_mixed_steps_and_drain_all_requests(tmp_path, first_max):
    scheduler = _scheduler(tmp_path)
    assert isinstance(scheduler, InterleavedNgramScheduler)
    _add(scheduler, "a", 8192, max_tokens=first_max)
    requests = {}
    pending = deque()
    chunks = []
    ready_at_admission = []
    # Keep one output outstanding, as on the two-entry async engine queue.
    for step in range(96):
        if step == 1:
            _add(scheduler, "b", 8192)
            _add(scheduler, "c", 8192)
        requests.update(scheduler.requests)
        raw = scheduler.schedule()
        assert scheduler.max_num_scheduled_tokens == 8192
        assert scheduler.max_num_active_reqs == 4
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
            if rows.get("b", 0) > 1:
                assert "c" not in rows
            if first_max == 32:
                assert rows["a"] == 1
                assert raw.num_spec_tokens_to_schedule == 0
            chunks.append(raw.total_num_scheduled_tokens)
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
    assert ready_at_admission == [8, 8]
    assert len(chunks) == 8
    assert all(2048 <= n <= 2112 for n in chunks)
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
    assert scheduler.schedule() == (2048, 2)


def test_failed_schedule_restores_admission(tmp_path, monkeypatch):
    scheduler = _scheduler(tmp_path)
    _add(scheduler, "decode", 8192)
    scheduler.schedule()
    _add(scheduler, "next", 8192)

    def fail(scheduler, **kwargs):
        assert scheduler.max_num_active_reqs == 1
        raise RuntimeError("schedule failed")

    monkeypatch.setattr(AsyncScheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="schedule failed"):
        scheduler.schedule()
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
