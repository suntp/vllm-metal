# SPDX-License-Identifier: Apache-2.0
"""Qualify hybrid Qwen MTP on matched loopback HTTP requests."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from prometheus_client.parser import text_string_to_metric_families

from tools.attention_bench_utils import package_versions
from tools.benchmark.dspark_serving_benchmark import (
    machine_state,
    request,
    settled_metrics,
    write_json,
)
from tools.check_parity import http_generate, serving
from tools.continuation_audit import token_ids
from tools.parity_utils import parity_report
from vllm_metal import envs
from vllm_metal.config import QWEN_MTP_DRAFTER_KEY

ARMS = ("target-async", "target-sync", "mtp-sync")
PHASES = ("target_forward_ms", "verify_tokens_ms", "rollback_ms", "propose_ms")


def replay_prompt(row, prefix_tokens):
    """Append the same recorded history to each arm's cold input."""
    ids = token_ids(row.get("input_ids"), name="input_ids")
    if prefix_tokens:
        history = token_ids(row.get("tokens"), name="tokens")
        if not 0 < prefix_tokens <= len(history):
            raise ValueError("Replay prefix must fit the recorded completion")
        ids.extend(history[:prefix_tokens])
        return {"input_ids": ids}
    return row


def summarize_steps(steps):
    groups = {}
    by_depth = {}
    coverage = {
        "full": 0,
        "partial": 0,
        "first_reject": 0,
        "max_verify_requests": 0,
        "mixed_verify_steps": 0,
        "all_full_steps": 0,
        "rescan_steps": 0,
    }
    for step in steps:
        widths = [width for width in step["draft_widths"] if width]
        accepted = step["accepted"]
        if len(accepted) != len(widths) or any(
            not 0 <= n <= w for n, w in zip(accepted, widths, strict=False)
        ):
            raise ValueError("Verify results do not match the scheduled widths")
        needs_rescan = any(n < w for n, w in zip(accepted, widths, strict=True))
        if step["rescanned"] != needs_rescan:
            raise ValueError("GDN rescan disagrees with the accepted prefix lengths")
        if widths:
            group = "mixed_prefill_verify" if step["prefill_requests"] else "verify"
        elif step["decode_requests"]:
            group = "mixed_prefill_decode" if step["prefill_requests"] else "decode"
        else:
            group = "prefill"
        sums = groups.setdefault(
            group,
            dict(
                steps=0, forward_to_sample_return_ms=0.0, **dict.fromkeys(PHASES, 0.0)
            ),
        )
        sums["steps"] += 1
        sums["forward_to_sample_return_ms"] += step["forward_to_sample_return_ms"]
        for phase in PHASES:
            sums[phase] += step[phase]
        coverage["max_verify_requests"] = max(
            coverage["max_verify_requests"], len(widths)
        )
        coverage["mixed_verify_steps"] += group == "mixed_prefill_verify"
        coverage["all_full_steps"] += bool(widths) and not step["rescanned"]
        coverage["rescan_steps"] += step["rescanned"]
        for width, count in zip(widths, accepted, strict=True):
            for depth in range(1, min(width, count + 1) + 1):
                totals = by_depth.setdefault(depth, {"reached": 0, "accepted": 0})
                totals["reached"] += 1
                totals["accepted"] += depth <= count
            key = "full" if width == count else ("partial" if count else "first_reject")
            coverage[key] += 1
    return {
        "totals_by_step_type": groups,
        "coverage": coverage,
        "acceptance_by_depth": by_depth,
    }


def traced_outputs(inputs, outputs, observations):
    by_prompt = {tuple(row["input_ids"]): row for row in observations}
    if len(by_prompt) != len(inputs) or len(observations) != len(inputs):
        raise ValueError("Missing or duplicate traced requests")
    result = []
    for prompt, output in zip(inputs, outputs, strict=True):
        row = by_prompt[tuple(prompt["input_ids"])]
        n = len(output["tokens"])
        if row["tokens"][:n] != output["tokens"] or len(row["tokens"]) != len(
            row["top_logprobs"]
        ):
            raise ValueError("Worker target rows disagree with HTTP completion tokens")
        result.append(
            dict(
                output,
                input_ids=prompt["input_ids"],
                top_logprobs=row["top_logprobs"][:n],
            )
        )
    return result


def serve_requests(url, model, inputs, output_tokens, concurrency):
    if concurrency == 1:
        return http_generate(url, model, inputs, output_tokens)

    def complete(prompt):
        (output,) = http_generate(url, model, [prompt], output_tokens)
        return output

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(complete, inputs))


def _rpc(base, method):
    (result,) = request(base, "/collective_rpc", {"method": method})["results"]
    return result


def _deferred_steps(base):
    # vLLM's dev RPC encodes a scalar worker result as a JSON string.
    return int(_rpc(base, "hybrid_verify_deferred_steps"))


def _counters(path):
    keys = {
        "vllm:time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_count",
        "vllm:request_time_per_output_token_seconds_sum",
        "vllm:request_time_per_output_token_seconds_count",
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_by_source_total",
    }
    values = {}
    for family in text_string_to_metric_families(path.read_text()):
        for s in family.samples:
            if s.name in keys:
                key = s.labels.get("source", s.name)
                values[key] = values.get(key, 0.0) + s.value
    return values


def measure(url, model, inputs, batch, output_tokens, directory, completed, arm):
    base = url.removesuffix("/v1")
    label = "mtp" if arm == "mtp-sync" else "target"
    before = directory / "before.prom"
    after = directory / "after.prom"
    a = settled_metrics(base, completed, before, arm=label)
    deferred = _deferred_steps(base)
    start = perf_counter()
    outputs = serve_requests(url, model, inputs, output_tokens, batch)
    elapsed = perf_counter() - start
    deferred = _deferred_steps(base) - deferred
    b = settled_metrics(base, completed + len(inputs), after, arm=label)
    x, y = _counters(before), _counters(after)
    delta = {k: y[k] - v for k, v in x.items()}
    new_q = sum(len(p["input_ids"]) for p in inputs)
    generated = len(inputs) * output_tokens
    if (
        delta["local_compute"],
        delta["local_cache_hit"],
        delta["external_kv_transfer"],
        delta["vllm:generation_tokens_total"],
    ) != (new_q, 0, 0, generated):
        raise ValueError(f"Unexpected HTTP token or cache counters: {delta}")
    if any(len(out["tokens"]) != output_tokens for out in outputs):
        raise ValueError("Incomplete HTTP completion")

    def mean_ms(hist):
        if delta[hist + "_count"] != len(inputs):
            raise ValueError(f"Missing per-request observations for {hist}")
        return 1000 * delta[hist + "_sum"] / len(inputs)

    stats = {k: b[k] - a[k] for k in a}
    if (stats["draft_tokens"] > 0) != (arm == "mtp-sync") or stats["preemptions"]:
        raise ValueError(f"Wrong draft route or preempted workload: {stats}")
    return {
        "outputs": outputs,
        "elapsed_s": elapsed,
        "output_tokens_s": generated / elapsed,
        "mean_ttft_ms": mean_ms("vllm:time_to_first_token_seconds"),
        "mean_tpot_ms": mean_ms("vllm:request_time_per_output_token_seconds"),
        "deferred_decode_steps": deferred,
        "new_q": new_q,
        "prefix_hits": delta["local_cache_hit"],
        **stats,
    }


def run_arm(args, inputs, arm, directory, trace):
    mtp = arm == "mtp-sync"
    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1")
    extra = [
        "--worker-extension-cls",
        "tools.benchmark.hybrid_verify_probe.HybridVerifyProbe",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--max-num-batched-tokens",
        str(args.chunk_tokens),
        "--async-scheduling" if arm == "target-async" else "--no-async-scheduling",
    ]
    if args.text_only:
        extra.extend(["--limit-mm-per-prompt", '{"image":0,"video":0}'])
    if args.kv_cache_memory_bytes is not None:
        extra.extend(["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)])
    additional = (
        {QWEN_MTP_DRAFTER_KEY: args.draft_model} if mtp and args.draft_model else None
    )
    spec = (
        {"method": "mtp", "num_speculative_tokens": args.draft_tokens} if mtp else None
    )
    length = max(len(p["input_ids"]) for p in inputs) + args.output_tokens
    reports = {}
    with serving(
        args.model,
        length,
        max(args.concurrency),
        args.gpu_memory_utilization,
        directory / "server.log",
        env,
        additional_config=json.dumps(additional) if additional else None,
        speculative_config=spec,
        trust_remote_code=args.trust_remote_code,
        extra_args=extra,
    ) as url:
        base = url.removesuffix("/v1")
        config = _rpc(base, "hybrid_verify_config")
        if (
            config["async_scheduling"],
            config["qwen_mtp"],
            config["prefix_caching"],
        ) != (arm == "target-async", mtp, False):
            raise ValueError(f"Unexpected engine configuration: {config}")
        completed = 0
        for batch in args.concurrency:
            dest = directory / f"b{batch}"
            dest.mkdir()
            start = perf_counter()
            warm = serve_requests(url, args.model, inputs, args.output_tokens, batch)
            warm_seconds = perf_counter() - start
            if any(len(row["tokens"]) != args.output_tokens for row in warm):
                raise ValueError("Incomplete warmup completion")
            completed += len(inputs)
            result = measure(
                url, args.model, inputs, batch, args.output_tokens, dest, completed, arm
            )
            completed += len(inputs)
            result["warmup_s"] = warm_seconds
            write_json(dest / "serving.json", result)
            reports[batch] = result
        if trace:
            for batch in args.concurrency:
                dest = directory / f"b{batch}"
                label = "mtp" if mtp else "target"
                before = settled_metrics(
                    base, completed, dest / "trace-before.prom", arm=label
                )
                _rpc(base, "start_hybrid_verify_trace")
                try:
                    outputs = serve_requests(
                        url, args.model, inputs, args.output_tokens, batch
                    )
                finally:
                    observed = _rpc(base, "finish_hybrid_verify_trace")
                completed += len(inputs)
                after = settled_metrics(
                    base, completed, dest / "trace-after.prom", arm=label
                )
                write_json(dest / "trace.json", observed)
                if after["preemptions"] != before["preemptions"]:
                    raise ValueError("Diagnostic traffic was preempted")
                scored = traced_outputs(inputs, outputs, observed["requests"])
                if any(len(out["tokens"]) != args.output_tokens for out in scored):
                    raise ValueError("Incomplete diagnostic completion")
                reports[batch]["trace"] = summarize_steps(observed["steps"])
                reports[batch]["scored"] = scored
    return {"arm": arm, "config": config, "batches": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", help="Matching split MTP checkpoint")
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help='JSON array of distinct {"input_ids": [...]} prompts',
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--draft-tokens", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--kv-cache-memory-bytes", type=int)
    parser.add_argument("--order", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument(
        "--concurrency", type=int, nargs="+", choices=(1, 4), default=[1, 4]
    )
    parser.add_argument("--replay-prefix-tokens", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("duplicate concurrency")
    if args.replay_prefix_tokens < 0:
        parser.error("replay prefix must be nonnegative")
    inputs = json.loads(args.inputs.read_text())
    if not isinstance(inputs, list) or any(not isinstance(row, dict) for row in inputs):
        parser.error("--inputs must contain an array of tokenized prompts")
    try:
        inputs = [replay_prompt(row, args.replay_prefix_tokens) for row in inputs]
        keys = [tuple(row["input_ids"]) for row in inputs]
    except ValueError as error:
        parser.error(str(error))
    if len(keys) < max(args.concurrency) or len(set(keys)) != len(keys):
        parser.error(
            "supply distinct tokenized prompts covering the requested concurrency"
        )
    if (
        set(args.order) != set(ARMS)
        or args.draft_tokens < 1
        or args.output_tokens < 2
        or args.chunk_tokens < 1
    ):
        parser.error(
            "all three arms, positive draft width, at least two output tokens and a positive chunk budget are required"
        )
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = bool(subprocess.check_output(["git", "-C", root, "status", "--porcelain"]))
    # Only record known performance switches. Core VLLM_* can include API credentials.
    switches = set(envs.environment_variables) | {
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "VLLM_USE_RUST_FRONTEND",
        "MLX_MAX_OPS_PER_BUFFER",
        "MLX_MAX_MB_PER_BUFFER",
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "inputs.json", inputs)
    write_json(
        args.output_dir / "config.json",
        {
            "platform": platform.platform(),
            "git_commit": commit,
            "git_dirty": dirty,
            "environment_overrides": {
                k: os.environ[k] for k in sorted(switches) if k in os.environ
            },
            "model": args.model,
            "draft_model": args.draft_model,
            "draft_tokens": args.draft_tokens,
            "output_tokens": args.output_tokens,
            "chunk_tokens": args.chunk_tokens,
            "order": args.order,
            "concurrency": args.concurrency,
            "replay_prefix_tokens": args.replay_prefix_tokens,
            "trust_remote_code": args.trust_remote_code,
            "text_only": args.text_only,
            "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "versions": package_versions(
                "vllm", "vllm-metal", "mlx", "mlx-lm", "mlx-vlm"
            ),
        },
    )
    runs = []
    first = {}
    for i, arm in enumerate(args.order):
        directory = args.output_dir / f"{i + 1:02d}-{arm}"
        directory.mkdir()
        before = machine_state()
        run = run_arm(
            args, inputs, arm, directory, arm != "target-async" and arm not in first
        )
        run["machine_before"] = before
        run["machine_after"] = machine_state()
        runs.append(run)
        first.setdefault(arm, run)
        write_json(directory / "run.json", run)
    summary = compare_runs(runs, args.output_tokens)
    write_json(args.output_dir / "summary.json", summary)
    return 0 if summary["passed"] else 1


def coverage_reached(coverage, batch):
    return (
        coverage["full"] > 0
        and coverage["partial"] + coverage["first_reject"] > 0
        and coverage["max_verify_requests"] == batch
        and (batch == 1 or coverage["mixed_verify_steps"] > 0)
    )


def compare_runs(runs, max_tokens):
    first = {}
    for run in runs:
        first.setdefault(run["arm"], run)
    ok = True
    comparisons = {}
    drift = []
    for batch in first["target-sync"]["batches"]:
        target = first["target-sync"]["batches"][batch]
        mtp = first["mtp-sync"]["batches"][batch]
        coverage = mtp["trace"]["coverage"]
        reached = coverage_reached(coverage, batch)
        parity = parity_report(
            target["scored"],
            mtp["scored"],
            max_tokens=max_tokens,
            top_k=5,
            labels=("target-sync", "mtp-sync"),
        )
        exact = {}
        for name, other in (
            ("target-async", first["target-async"]["batches"][batch]),
            ("mtp-sync", mtp),
        ):
            exact[name] = parity_report(
                target["outputs"],
                other["outputs"],
                max_tokens=max_tokens,
                labels=("target-sync", name),
            )
        trace_exact = {
            name: parity_report(
                run["outputs"],
                run["scored"],
                max_tokens=max_tokens,
                labels=("untraced", "traced"),
            )
            for name, run in (("target-sync", target), ("mtp-sync", mtp))
        }
        for index, run in enumerate(runs, 1):
            arm = run["arm"]
            if run is first[arm]:
                continue
            base = first[arm]["batches"][batch]
            repeat = run["batches"][batch]
            tokens = parity_report(
                base["outputs"],
                repeat["outputs"],
                max_tokens=max_tokens,
                labels=("first", "repeat"),
            )
            drift.append(
                {
                    "run": index,
                    "arm": arm,
                    "concurrency": batch,
                    "tokens": tokens,
                    "delta_from_first": {
                        key: repeat[key] - base[key]
                        for key in (
                            "mean_ttft_ms",
                            "mean_tpot_ms",
                            "output_tokens_s",
                            "accepted_tokens",
                        )
                    },
                }
            )
            if batch == 1:
                ok &= tokens["passed"]
        comparisons[batch] = {
            "observed_route": reached,
            "coverage": coverage,
            "diagnostic_top5": parity,
            "untraced_exact_vs_sync": exact,
            "traced_vs_untraced": trace_exact,
        }
        ok &= reached and parity["passed"]
        if batch == 1:
            ok &= exact["target-async"]["passed"] and all(
                report["passed"] for report in trace_exact.values()
            )
    return {
        "passed": ok,
        "comparisons": comparisons,
        "drift": drift,
        "order": [r["arm"] for r in runs],
    }


if __name__ == "__main__":
    raise SystemExit(main())
