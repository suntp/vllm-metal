# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import Mock

import pytest

from tools.hybrid_spec_parity import (
    SAMPLING_KWARGS,
    build_restore_prompt,
    compare_arms,
    run_child,
)


def test_hybrid_mtp_loads_split_weights_through_metal(monkeypatch):
    llm = Mock(side_effect=RuntimeError("captured engine config"))
    monkeypatch.setattr("vllm.LLM", llm)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with pytest.raises(RuntimeError, match="captured engine config"):
        run_child("target", True, False, None, method="mtp", draft_model="split")
    kwargs = llm.call_args.kwargs
    assert kwargs["model"] == "target"
    assert "model" not in kwargs["speculative_config"]
    assert kwargs["additional_config"] == {"qwen_mtp_drafter": "split"}


def _arms(block_size=160):
    checkpoint = 2 * block_size
    reference = {
        "prompts": {
            "edge_tail": [1] * (checkpoint - 2),
            "edge_restore": [1] * (checkpoint + 1),
        },
        "tokens": {"edge_tail": [1] * 48, "edge_restore": [1] * 48},
        "sampling": dict(SAMPLING_KWARGS),
        "block_size": block_size,
        "prefix_cache_retention_interval": None,
        "verify": [],
        "caps": [],
        "admissions": [
            {"case": "edge_tail", "computed": 0},
            {"case": "edge_restore", "computed": checkpoint},
        ],
    }
    spec = deepcopy(reference)
    spec["verify"] = [
        {"case": "edge_tail", "start": checkpoint - 2, "span": 2, "committed": 2},
        {"case": "edge_restore", "start": checkpoint + 1, "span": 4, "committed": 1},
    ]
    spec["caps"] = [{"start": checkpoint - 2, "raw": 3, "cap": 1, "drafts": 1}]
    return reference, spec


@pytest.mark.parametrize("block_size", [160, 640])
def test_exact_outputs_with_observed_boundary_restore_pass(block_size):
    reference, spec = _arms(block_size)
    assert compare_arms(reference, spec, prefix_caching=True)["ok"]


@pytest.mark.parametrize("change", ["token", "shorter", "longer", "missing", "extra"])
def test_nonidentical_outputs_fail(change):
    reference, spec = _arms()
    if change == "token":
        spec["tokens"]["edge_tail"][1] = 9
    elif change == "shorter":
        spec["tokens"]["edge_tail"].pop()
    elif change == "longer":
        spec["tokens"]["edge_tail"].append(1)
    elif change == "missing":
        del spec["tokens"]["edge_tail"]
    else:
        spec["tokens"]["unexpected"] = [1] * 48
    report = compare_arms(reference, spec, prefix_caching=True)
    assert not report["ok"]
    assert report["mismatches"]


def test_matching_truncated_outputs_still_fail():
    reference, spec = _arms()
    reference["tokens"]["edge_tail"].pop()
    spec["tokens"]["edge_tail"].pop()
    assert not compare_arms(reference, spec, prefix_caching=True)["ok"]


@pytest.mark.parametrize("change", ["prompt", "sampling", "block_size", "retention"])
def test_matching_outputs_require_same_inputs_and_configuration(change):
    reference, spec = _arms()
    if change == "prompt":
        spec["prompts"]["edge_restore"][0] = 2
    elif change == "sampling":
        reference["sampling"]["logprobs"] = 5
    elif change == "block_size":
        spec["block_size"] *= 4
    else:
        spec["prefix_cache_retention_interval"] = 0
    assert not compare_arms(reference, spec, prefix_caching=True)["ok"]


@pytest.mark.parametrize("arm", ["reference", "spec"])
def test_an_unrelated_prefix_hit_does_not_prove_boundary_restore(arm):
    reference, spec = _arms()
    target = reference if arm == "reference" else spec
    target["admissions"][1]["computed"] = 160
    target["admissions"].append({"case": "other", "computed": 320})
    assert not compare_arms(reference, spec, prefix_caching=True)["ok"]


def test_boundary_producer_must_start_without_a_cached_prefix():
    reference, spec = _arms()
    spec["admissions"][0]["computed"] = 160
    assert not compare_arms(reference, spec, prefix_caching=True)["ok"]


@pytest.mark.parametrize("change", ["not_trimmed", "not_honored", "not_verified"])
def test_configuring_a_cap_does_not_prove_it_was_exercised(change):
    reference, spec = _arms()
    if change == "not_trimmed":
        spec["caps"][0]["raw"] = 1
    elif change == "not_honored":
        spec["caps"][0]["drafts"] = 3
    else:
        spec["verify"][0]["start"] += 1
    assert not compare_arms(reference, spec, prefix_caching=True)["ok"]


def test_boundary_checkpoint_must_be_reached_by_the_capped_verify():
    reference, spec = _arms()
    spec["verify"][0]["committed"] = 1
    # Full acceptance elsewhere does not cover the protected checkpoint.
    spec["verify"].append(
        {"case": "edge_restore", "start": 325, "span": 4, "committed": 4}
    )
    report = compare_arms(reference, spec, prefix_caching=True)
    assert not report["ok"]
    assert (
        "boundary probe did not fully accept the capped two-row span"
        in report["errors"]
    )


@pytest.mark.parametrize("missing_path", ["full", "rejected"])
def test_both_acceptance_paths_must_execute(missing_path):
    reference, spec = _arms()
    spec["verify"].pop(0 if missing_path == "full" else 1)
    assert not compare_arms(reference, spec, prefix_caching=False)["ok"]


def test_cache_disabled_arm_does_not_require_prefix_hits_or_caps():
    reference, spec = _arms()
    for arm in (reference, spec):
        arm["admissions"] = []
        arm["caps"] = []
    assert compare_arms(reference, spec, prefix_caching=False)["ok"]


def test_restore_prompt_uses_generated_history_and_leaves_one_uncached_token():
    prompt = list(range(318))
    generated = [900, 901, 902, 903]
    assert build_restore_prompt(prompt, generated, 320) == prompt + generated[:3]


def test_restore_prompt_rejects_incomplete_producer():
    with pytest.raises(ValueError, match="enough tokens"):
        build_restore_prompt([1] * 318, [2, 3], 320)


@pytest.mark.parametrize("graph_accept", [False, True])
def test_hybrid_trace_measures_real_calls_and_attributes_mixed_rows(
    monkeypatch, graph_accept
):
    from types import SimpleNamespace

    import mlx.core as mx

    from tools.benchmark import hybrid_verify_probe as probe
    from tools.benchmark.hybrid_verify import summarize_steps
    from vllm_metal.v1.qwen_mtp_proposer import QwenMTPProposer

    # The second proposal is rejected. The prefill is intermediate and
    # contributes 11 forward rows but no emitted token or acceptance row.
    req = SimpleNamespace(token_ids=[0])
    segment = SimpleNamespace(draft_token_ids=(2, 0), start_row=0, num_query_tokens=3)
    state = SimpleNamespace(
        decode_reqs=[("r", req)],
        decode_segments=[segment],
        prefill_reqs=[SimpleNamespace(req_id="p", token_ids=[5] * 11)],
        batch=SimpleNamespace(
            paged_prefill_entries=[SimpleNamespace(result_mode="intermediate")]
        ),
        scheduler_output=SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="r", prompt_token_ids=[0])]
        ),
        logits=mx.array([[[0, 0, 9, 0, 0, 0], [0, 9, 0, 0, 0, 0], [9, 0, 0, 0, 0, 0]]]),
        greedy_verification=None,
    )
    if graph_accept:
        state.greedy_verification = mx.array([1, 1])
        state.prefill_reqs = []
        state.batch.paged_prefill_entries = []
    verify = Mock(return_value=([[2, 1]], {}))
    runner = SimpleNamespace(
        use_async_scheduling=False,
        _drafter=Mock(spec=QwenMTPProposer),
        _spec_decode_controller=SimpleNamespace(verify=verify),
        _paged_attention_runtime=SimpleNamespace(
            commit_verify_state=Mock(return_value=True)
        ),
        _start_paged_forward=Mock(),
        _execute_model_state=state,
    )

    def draw():
        if graph_accept:
            return [[2, 1]], {}
        return runner._spec_decode_controller.verify(
            None, state.decode_reqs, state.decode_segments
        )

    runner._draw_paged_samples = draw

    def sample():
        if not state.decode_reqs:
            return "intermediate"
        (ids,), _ = runner._draw_paged_samples()
        req.token_ids.extend(ids)
        runner._paged_attention_runtime.commit_verify_state([ids])
        runner._drafter.propose(None)
        return "sampled"

    runner._sample_paged_batch = sample
    monkeypatch.setattr(probe, "_measure", lambda fn, *a, **kw: (fn(*a, **kw), 2.0))
    worker = probe.HybridVerifyProbe()
    worker.model_runner = runner
    original_propose = runner._drafter.propose
    worker.start_hybrid_verify_trace()
    with pytest.raises(ValueError, match="already active"):
        worker.start_hybrid_verify_trace()
    runner._start_paged_forward()
    assert runner._sample_paged_batch() == "sampled"
    state.decode_reqs = []
    state.decode_segments = []
    state.greedy_verification = None
    state.scheduler_output.scheduled_new_reqs = []
    runner._start_paged_forward()
    assert runner._sample_paged_batch() == "intermediate"
    observed = worker.finish_hybrid_verify_trace()
    assert observed["steps"][1]["draw_samples_ms"] == 0.0
    assert runner._draw_paged_samples is draw
    assert runner._sample_paged_batch is sample
    assert runner._spec_decode_controller.verify is verify
    assert runner._drafter.propose is original_propose
    result = summarize_steps(observed["steps"])
    step = observed["steps"][0]
    assert step["graph_accept"] == graph_accept
    assert step["draw_samples_ms"] == 2.0
    assert (step["prefill_tokens"], step["draft_widths"], step["accepted"]) == (
        0 if graph_accept else 11,
        [2],
        [1],
    )
    assert result["coverage"]["partial"] == result["coverage"]["rescan_steps"] == 1
    group = result["totals_by_step_type"][
        "verify" if graph_accept else "mixed_prefill_verify"
    ]
    assert [
        group[k]
        for k in ("target_forward_ms", "verify_tokens_ms", "rollback_ms", "propose_ms")
    ] == [2.0, 0.0 if graph_accept else 2.0, 2.0, 2.0]
    (request,) = observed["requests"]
    assert request["tokens"] == [2, 1]
    assert [row[0]["id"] for row in request["top_logprobs"]] == [2, 1]


def test_hybrid_trace_rejects_rescan_of_a_fully_accepted_step():
    from tools.benchmark.hybrid_verify import summarize_steps

    with pytest.raises(ValueError, match="rescan"):
        summarize_steps(
            [{"draft_widths": [0, 3, 1], "accepted": [3, 1], "rescanned": True}]
        )


def test_hybrid_trace_joins_worker_rows_to_http_tokens_by_prompt():
    from tools.benchmark.hybrid_verify import traced_outputs

    inputs = [{"input_ids": [1]}, {"input_ids": [2]}]
    outputs = [{"tokens": [7]}, {"tokens": [8]}]
    rows = [
        {"input_ids": [2], "tokens": [8], "top_logprobs": [["b"]]},
        {"input_ids": [1], "tokens": [7], "top_logprobs": [["a"]]},
    ]
    assert [o["top_logprobs"] for o in traced_outputs(inputs, outputs, rows)] == [
        [["a"]],
        [["b"]],
    ]
    rows[1]["tokens"] = [8]
    with pytest.raises(ValueError, match="completion tokens"):
        traced_outputs(inputs, outputs, rows)


def test_hybrid_serving_measures_cold_work_after_warmup(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from vllm.entrypoints.serve.dev.rpc.api_router import router

    from tools.benchmark import hybrid_verify as bench

    def snapshot(base, completed, path, *, arm):
        # One warmup was already reported before the two measured completions.
        values = {
            "time_to_first_token_seconds_sum": 10 + completed * 0.25,
            "time_to_first_token_seconds_count": completed,
            "request_time_per_output_token_seconds_sum": 7 + completed * 0.02,
            "request_time_per_output_token_seconds_count": completed,
            "generation_tokens_total": completed * 2,
            'prompt_tokens_by_source_total{source="local_compute"}': completed * 3,
            'prompt_tokens_by_source_total{source="local_cache_hit"}': 0,
            'prompt_tokens_by_source_total{source="external_kv_transfer"}': 0,
        }
        path.write_text(
            "".join(f"vllm:{name} {value}\n" for name, value in values.items())
        )
        return {"preemptions": 0, "draft_tokens": 0}

    monkeypatch.setattr(bench, "settled_metrics", snapshot)
    monkeypatch.setattr(
        bench, "http_generate", lambda *a, **k: [{"tokens": [1, 2]}] * 2
    )
    times = iter([9.0, 11.0])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(times))
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = SimpleNamespace(
        collective_rpc=AsyncMock(side_effect=[[2], [6]])
    )
    with TestClient(app) as client:

        def rpc_request(base, endpoint, body):
            response = client.post(endpoint, json=body)
            response.raise_for_status()
            return response.json()

        monkeypatch.setattr(bench, "request", rpc_request)
        row = bench.measure(
            "http://test/v1",
            "test",
            [{"input_ids": [1, 2, 3]}] * 2,
            1,
            2,
            tmp_path,
            1,
            "target-sync",
        )
        assert (row["new_q"], row["prefix_hits"], row["output_tokens_s"]) == (6, 0, 2)
    assert row["deferred_decode_steps"] == 4
    assert row["mean_ttft_ms"] == pytest.approx(250)
    assert row["mean_tpot_ms"] == pytest.approx(20)


def test_hybrid_clients_send_single_prompts_concurrently(monkeypatch):
    from threading import Barrier

    from tools.benchmark import hybrid_verify as bench

    together = Barrier(4, timeout=5)
    prompts = [{"input_ids": [i]} for i in range(4)]

    def complete(url, model, batch, limit):
        (prompt,) = batch
        together.wait()
        return [{"tokens": prompt["input_ids"]}]

    monkeypatch.setattr(bench, "http_generate", complete)
    outputs = bench.serve_requests("local", "qwen", prompts, 2, 4)
    assert [row["tokens"] for row in outputs] == [[0], [1], [2], [3]]


@pytest.mark.parametrize(
    ("concurrency", "changed_arm", "passes"),
    [
        (1, "target-async", False),
        (4, "target-async", True),
        (1, "mtp-sync", False),
        (4, "mtp-sync", True),
        (1, "repeat", False),
        (4, "repeat", True),
    ],
)
def test_hybrid_regression_gates_serial_controls_and_reports_batch_drift(
    concurrency, changed_arm, passes
):
    from tools.benchmark.hybrid_verify import ARMS, compare_runs

    output = {"tokens": [1, 1], "text": "ok"}
    runs = []
    for arm in ARMS:
        batches = {}
        for n in (1, 4):
            cov = {
                "full": 1,
                "partial": 1,
                "first_reject": 0,
                "max_verify_requests": n,
                "mixed_verify_steps": n == 4,
            }
            batches[n] = {
                "outputs": [deepcopy(output)],
                "scored": [deepcopy(output)],
                "trace": {"coverage": cov},
                "mean_ttft_ms": 10,
                "mean_tpot_ms": 6,
                "output_tokens_s": 4,
                "accepted_tokens": 2,
            }
        runs.append({"arm": arm, "batches": batches})
    repeat = deepcopy(runs[2])
    for batch in repeat["batches"].values():
        del batch["trace"], batch["scored"]
        batch.update(mean_tpot_ms=7, accepted_tokens=3)
    runs.append(repeat)
    changed = (
        repeat
        if changed_arm == "repeat"
        else next(r for r in runs if r["arm"] == changed_arm)
    )
    changed["batches"][concurrency]["outputs"][0]["tokens"][-1] = 0
    if changed_arm == "mtp-sync":
        repeat["batches"][concurrency]["outputs"][0]["tokens"][-1] = 0
    report = compare_runs(runs, 2)
    assert report["passed"] is passes
    comp = report["comparisons"][concurrency]
    if changed_arm == "repeat":
        pair = next(
            row["tokens"]
            for row in report["drift"]
            if row["concurrency"] == concurrency
        )
    elif changed_arm == "target-async":
        pair = comp["untraced_exact_vs_sync"][changed_arm]
    else:
        pair = comp["traced_vs_untraced"][changed_arm]
    assert pair["counts"]["FAIL"] == 1
    assert pair["results"][0]["first_divergence"] == 1
    drift = report["drift"][-1]
    assert (
        drift["delta_from_first"]["mean_tpot_ms"]
        == drift["delta_from_first"]["accepted_tokens"]
        == 1
    )
    assert (drift["concurrency"], drift["run"]) == (4, 4)
    for run in runs:
        del run["batches"][4]
    assert set(compare_runs(runs, 2)["comparisons"]) == {1}


def test_hybrid_batched_coverage_needs_simultaneous_prefill_and_verify():
    from tools.benchmark.hybrid_verify import coverage_reached

    coverage = {
        "full": 4,
        "partial": 1,
        "first_reject": 0,
        "max_verify_requests": 4,
        "mixed_verify_steps": 0,
    }
    assert not coverage_reached(coverage, 4)
    coverage["mixed_verify_steps"] = 2
    assert coverage_reached(coverage, 4)
    coverage["max_verify_requests"] = 3
    assert not coverage_reached(coverage, 4)


def test_hybrid_replay_uses_only_the_requested_history():
    from tools.benchmark.hybrid_verify import replay_prompt

    row = {"input_ids": [5, 6], "tokens": [7, 8]}
    assert replay_prompt(row, 1) == {"input_ids": [5, 6, 7]}
    assert replay_prompt(row, 0)["input_ids"] == [5, 6]
    with pytest.raises(ValueError, match="recorded completion"):
        replay_prompt(row, 3)
    with pytest.raises(ValueError, match="nonnegative"):
        replay_prompt({"input_ids": [5]}, -1)


def test_hybrid_depth_counts_stop_after_first_rejection():
    from tools.benchmark.hybrid_verify import PHASES, summarize_steps

    step = dict.fromkeys(PHASES, 0.0)
    step.update(
        draft_widths=[0, 2, 2, 2],
        accepted=[0, 1, 2],
        rescanned=True,
        prefill_requests=0,
        forward_to_sample_return_ms=1.0,
    )
    assert summarize_steps([step])["acceptance_by_depth"] == {
        1: {"reached": 3, "accepted": 2},
        2: {"reached": 2, "accepted": 1},
    }


def test_hybrid_single_prompt_cli_limits_text_admission(tmp_path, monkeypatch):
    import sys

    from tools.benchmark import hybrid_verify as bench

    prompts = tmp_path / "prompts.json"
    prompts.write_text('[{"input_ids":[5,6],"tokens":[7,8]}]')
    argv = [
        "hybrid_verify",
        "--model",
        "local",
        "--inputs",
        str(prompts),
        "--output-dir",
        str(tmp_path / "out"),
        "--text-only",
        "--trust-remote-code",
        "--replay-prefix-tokens",
        "1",
        "--concurrency",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv + ["1"])
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(bench, "machine_state", lambda: {})
    serve = Mock(side_effect=RuntimeError("server arguments captured"))
    monkeypatch.setattr(bench, "serving", serve)
    with pytest.raises(RuntimeError, match="server arguments captured"):
        bench.main()
    args, kwargs = serve.call_args
    assert args[1:3] == (3 + 64, 1)
    assert kwargs["trust_remote_code"]
    options = kwargs["extra_args"]
    assert (
        options[options.index("--limit-mm-per-prompt") + 1] == '{"image":0,"video":0}'
    )
