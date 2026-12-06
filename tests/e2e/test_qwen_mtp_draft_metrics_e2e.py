# SPDX-License-Identifier: Apache-2.0
"""Exercise the real Qwen MTP scheduler and worker statistics on a local 27B."""

import json
import os
from pathlib import Path

import pytest

PROMPT_TOKENS = 2048
OUTPUT_TOKENS = 48
WIDTHS = (3, 2, 1, 0)


def _llm(target, drafter=None):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_METAL_BACKEND"] = "mlx"
    from vllm import LLM

    spec = None
    if drafter is not None:
        spec = {
            "method": "mtp",
            "num_speculative_tokens": max(WIDTHS),
            "num_speculative_tokens_per_batch_size": [
                [batch, batch, width] for batch, width in enumerate(WIDTHS, 1)
            ],
        }
    return LLM(
        model=target,
        max_model_len=2304,
        max_num_seqs=len(WIDTHS),
        max_num_batched_tokens=4096,
        # Reserve the null block plus the eight blocks used by the
        # single-request fixture for each resident request.
        num_gpu_blocks_override=1 + 8 * len(WIDTHS),
        kv_cache_memory_bytes=8 << 30,
        mamba_cache_mode="none",
        mamba_ssm_cache_dtype="float32",
        async_scheduling=False,
        enable_prefix_caching=False,
        speculative_config=spec,
        additional_config={"qwen_mtp_drafter": drafter} if drafter else {},
    )


def _reference(target, path):
    llm = _llm(target)
    try:
        from vllm import SamplingParams

        tokenizer = llm.get_tokenizer()
        source = Path(__file__).resolve().parents[2] / "docs" / "configuration.md"
        text = source.read_text(encoding="utf-8")
        prompts = [
            tokenizer.encode(
                f"Summarize the setup for device {i}.\n{text}", add_special_tokens=False
            )[:PROMPT_TOKENS]
            for i in range(len(WIDTHS))
        ]
        assert all(len(prompt) == PROMPT_TOKENS for prompt in prompts)
        params = SamplingParams(
            temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True
        )
        (result,) = llm.generate(
            [{"prompt_token_ids": prompts[0]}], params, use_tqdm=False
        )
        tokens = list(result.outputs[0].token_ids)
        assert len(tokens) == OUTPUT_TOKENS
        path.write_text(json.dumps({"prompts": prompts, "tokens": tokens}))
    finally:
        llm.llm_engine.engine_core.shutdown()


def _stats_snapshot(llm):
    (stats,) = llm.collective_rpc("get_qwen_mtp_stats", timeout=60)
    assert stats is not None
    return stats


def _check_fallbacks(llm, proposer, prompt, path):
    from vllm import SamplingParams

    cases = [
        (
            "sampling",
            4,
            {"temperature": 0.7, "presence_penalty": 0.5},
            {"num_sampling_fallback_request_steps": 3},
        ),
        (
            "boundary",
            2,
            {"temperature": 0},
            {
                "num_boundary_clipped_request_steps": 1,
                "num_boundary_fallback_request_steps": 1,
            },
        ),
        (
            "draft_kv",
            4,
            {"temperature": 0},
            {
                "num_boundary_clipped_request_steps": 3,
                "num_boundary_fallback_request_steps": 1,
                "num_draft_kv_fallback_request_steps": 2,
            },
        ),
    ]
    measurements = {}
    budget = proposer.cache_budget
    for name, length, options, expected in cases:
        limit = budget.limit_bytes
        if name == "draft_kv":
            # Force denial in the real drafter allocation path for this request.
            budget.limit_bytes = 1
        try:
            before = _stats_snapshot(llm)
            params = SamplingParams(max_tokens=length, ignore_eos=True, **options)
            (result,) = llm.generate(
                [{"prompt_token_ids": prompt}], params, use_tqdm=False
            )
            assert len(result.outputs[0].token_ids) == length
            after = _stats_snapshot(llm)
        finally:
            budget.limit_bytes = limit
        delta = {
            key: value - before[key]
            for key, value in after.items()
            if key.startswith("num_") and value != before[key]
        }
        measurements[name] = {
            "delta": delta,
            "draft_kv_limit_bytes": before["draft_kv_limit_bytes"],
        }
        path.write_text(json.dumps(measurements, indent=2))
        assert delta == expected, (name, delta)


def _run_schedule(target, drafter, reference, path):
    data = json.loads(reference.read_text())
    llm = _llm(target, drafter)
    from vllm import SamplingParams

    from tests.scheduler_helpers import track_preemptions_and_resumptions
    from tools.benchmark.hybrid_verify_probe import HybridVerifyProbe

    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    worker = engine.model_executor.driver_worker
    proposer = worker.model_runner._drafter
    propose = proposer.propose
    trace = []
    completed = {}
    lifecycle = {"preemptions": 0, "resumptions": 0}

    def record(ctx):
        width = ctx.num_speculative_tokens
        scheduled = len(ctx.decode_reqs) + len(ctx.prefill_reqs)
        assert width == WIDTHS[scheduled - 1]
        result = propose(ctx)
        drafts = (
            dict(zip(result.req_ids, result.draft_token_ids, strict=True))
            if result is not None
            else {}
        )
        verified = {s.req_id: len(s.draft_token_ids) for s in ctx.decode_segments}
        assert all(0 < len(tokens) <= width for tokens in drafts.values())
        trace.append(
            {
                "width": width,
                "scheduled": scheduled,
                "lead_proposed": len(drafts.get(lead, ())),
                "lead_verified": verified.get(lead, 0),
                "proposals": len(drafts),
                "drafted_tokens": sum(map(len, drafts.values())),
            }
        )
        return result

    def step():
        assert engine.has_unfinished_requests()
        for result in engine.step():
            if result.finished:
                completed[result.request_id] = list(result.outputs[0].token_ids)

    def reach(width):
        for _ in range(64):
            step()
            row = trace[-1]
            if row["width"] == row["lead_proposed"] == row["lead_verified"] == width:
                return
        pytest.fail(f"Lead request never proposed and verified width {width}")

    params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    try:
        before = _stats_snapshot(llm)
        config = HybridVerifyProbe.hybrid_verify_config(worker)
        lead = engine.add_request(
            "lead", {"prompt_token_ids": data["prompts"][0]}, params
        )
        proposer.propose = record
        track_preemptions_and_resumptions(scheduler, lifecycle)
        reach(WIDTHS[0])
        for i, width in enumerate(WIDTHS[1:], 1):
            engine.add_request(
                f"peer-{i}", {"prompt_token_ids": data["prompts"][i]}, params
            )
            reach(width)
        assert not completed, "The lead and peers must stay live through the pause"
        paused = _stats_snapshot(llm)
        lead_cache = proposer._states[lead]
        old_position = lead_cache.next_position
        step()
        assert (
            trace[-1]["width"]
            == trace[-1]["lead_proposed"]
            == trace[-1]["lead_verified"]
            == 0
        )
        assert (
            _stats_snapshot(llm)["num_zero_width_request_steps"]
            == paused["num_zero_width_request_steps"] + 4
        )
        assert (
            proposer._states[lead] is lead_cache
            and lead_cache.next_position == old_position + 1
        )

        engine.abort_request([f"peer-{i}" for i in range(1, len(WIDTHS))])
        reach(WIDTHS[0])
        resumed = _stats_snapshot(llm)
        assert resumed["num_drafted_tokens"] > paused["num_drafted_tokens"]
        while engine.has_unfinished_requests():
            step()
        after = _stats_snapshot(llm)
        path.write_text(
            json.dumps(
                {
                    "config": config,
                    "input_tokens": PROMPT_TOKENS,
                    "tokens": completed.get("lead"),
                    "reference_tokens": data["tokens"],
                    "before": before,
                    "paused": paused,
                    "resumed": resumed,
                    "after": after,
                    "steps": trace,
                    "lifecycle": lifecycle,
                },
                indent=2,
            )
        )
        assert completed == {"lead": data["tokens"]}
        assert lifecycle == {"preemptions": 0, "resumptions": 0}
        assert after["num_drafted_request_steps"] - before[
            "num_drafted_request_steps"
        ] == sum(row["proposals"] for row in trace)
        assert after["num_drafted_tokens"] - before["num_drafted_tokens"] == sum(
            row["drafted_tokens"] for row in trace
        )
        assert (
            after["num_draft_kv_fallback_request_steps"]
            == before["num_draft_kv_fallback_request_steps"]
        )
        proposer.propose = propose
        _check_fallbacks(
            llm, proposer, data["prompts"][0], path.with_name("fallbacks.json")
        )
    finally:
        engine.engine_core.shutdown()


@pytest.mark.slow
def test_qwen_mtp_dynamic_width_metrics_and_pause_resume(
    tmp_path, run_in_spawn_process
):
    target = os.getenv("QWEN_MTP_TARGET")
    drafter = os.getenv("QWEN_MTP_DRAFTER")
    if not target or not drafter:
        pytest.skip("set QWEN_MTP_TARGET and QWEN_MTP_DRAFTER to local checkpoints")
    reference = tmp_path / "target.json"
    run_in_spawn_process(
        _reference, target, reference, timeout=600, label="Qwen target"
    )
    run_in_spawn_process(
        _run_schedule,
        target,
        drafter,
        reference,
        tmp_path / "schedule.json",
        timeout=600,
        label="Qwen dynamic MTP",
    )
