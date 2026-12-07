# SPDX-License-Identifier: Apache-2.0
"""Compare online TP runs and verify the release of two Macs' RDMA queues."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

if __package__:
    from .check_parity import completion_response, http_result
    from .parity_utils import parity_report
else:
    from check_parity import completion_response, http_result
    from parity_utils import parity_report


TOP_K = 5
MODES = ("greedy", "seeded")
PHASES = ("cold", "hit")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _read_json(path: Path):
    return json.loads(path.read_text())


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def capture(args: argparse.Namespace) -> dict:
    input_ids = _read_json(args.input_ids)
    if (
        not isinstance(input_ids, list)
        or len(input_ids) <= args.cached_prefix_tokens
        or any(type(token) is not int or token < 0 for token in input_ids)
    ):
        raise ValueError(
            "Input must be token IDs extending beyond the expected cached prefix"
        )
    request = {
        "model": args.model,
        "input_ids": input_ids,
        "max_tokens": args.max_tokens,
        "cached_prefix_tokens": args.cached_prefix_tokens,
        "seed": args.seed,
    }
    outputs = {}
    for mode in MODES:
        salt = uuid4().hex
        sampling = {"temperature": 0.7, "top_p": 0.9} if mode == "seeded" else {}
        for phase in PHASES:
            name = f"{mode}-{phase}"
            reply = completion_response(
                args.url,
                args.model,
                input_ids,
                args.max_tokens,
                TOP_K,
                seed=args.seed,
                cache_salt=salt,
                **sampling,
            )
            usage = reply["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            expected = args.cached_prefix_tokens if phase == "hit" else 0
            if cached != expected:
                raise ValueError(
                    f"{name} reported {cached} cached tokens, expected {expected}. "
                    "Check prefix caching and --enable-prompt-tokens-details."
                )
            (choice,) = reply["choices"]
            if (
                choice["index"] != 0
                or choice["prompt_token_ids"] != input_ids
                or choice["finish_reason"] != "length"
                or len(choice["token_ids"]) != args.max_tokens
                or usage["prompt_tokens"] != len(input_ids)
                or usage["completion_tokens"] != args.max_tokens
            ):
                raise ValueError(f"{name} returned a different or incomplete request")
            result = http_result(choice, TOP_K)
            chosen = choice["logprobs"]["token_logprobs"]
            if len(chosen) != args.max_tokens or not all(map(math.isfinite, chosen)):
                raise ValueError(f"{name} returned invalid selected logprobs")
            outputs[name] = {
                **result,
                "prompt": name,
                "cached_tokens": cached,
                "selected_logprobs": chosen,
            }
    return {"request": request, "outputs": outputs}


def compare(reference: dict, candidate: dict, *, strict_scores: bool = False) -> bool:
    request = reference["request"]
    if candidate["request"] != request:
        raise ValueError("The captures must use identical model, inputs and settings")
    names = [f"{mode}-{phase}" for mode in MODES for phase in PHASES]
    ref, got = [], []
    for name in names:
        expected = request["cached_prefix_tokens"] if name.endswith("-hit") else 0
        for source, rows in ((reference, ref), (candidate, got)):
            row = source["outputs"][name]
            if row["cached_tokens"] != expected or row["prompt"] != name:
                raise ValueError(f"Unexpected cache receipt for {name}")
            rows.append(row)
    report = parity_report(
        ref,
        got,
        max_tokens=request["max_tokens"],
        top_k=TOP_K,
        labels=("reference", "candidate"),
    )
    exact_scores = True
    for old, new, result in zip(ref, got, report["results"], strict=True):
        mismatch = result["first_divergence"]
        # At the first differing token the model still saw the same history.
        shared = request["max_tokens"] if mismatch is None else mismatch + 1
        scores = old["top_logprobs"][:shared] == new["top_logprobs"][:shared]
        if mismatch is None:
            scores &= old["selected_logprobs"] == new["selected_logprobs"]
        print(
            f"  {old['prompt']} scores on shared history: {'exact' if scores else 'differ'}"
        )
        exact_scores &= scores
    return report["counts"]["EXACT"] == len(names) and (
        exact_scores or not strict_scores
    )


def _pid_is_alive(pid: int | None) -> bool | None:
    if pid is None:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # An inaccessible process still exists.
    return True


def snapshot(worker_pid: int | None) -> dict:
    boot = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], text=True, timeout=10
    ).strip()
    registry = subprocess.check_output(
        [
            "/usr/sbin/ioreg",
            "-r",
            "-c",
            "AppleThunderboltRDMAQueuePair",
            "-d",
            "1",
            "-w",
            "0",
        ],
        text=True,
        timeout=10,
    )
    queue_pairs = re.findall(
        r"class AppleThunderboltRDMAQueuePair, id (0x[\da-fA-F]+)", registry
    )
    return {
        "host": socket.gethostname(),
        "boot": boot,
        "queue_pairs": sorted(set(queue_pairs)),
        "worker_pid": worker_pid,
        "worker_alive": _pid_is_alive(worker_pid),
    }


def verify_release(
    baseline: list[dict], active: list[dict], stopped: list[dict]
) -> None:
    boots = [host["boot"] for host in baseline]
    if len(boots) != 2 or len(set(boots)) != 2 or not all(boots):
        raise ValueError("RDMA release needs snapshots from two different Macs")
    for before, live, after in zip(baseline, active, stopped, strict=True):
        host = before["host"]
        if not before["boot"] == live["boot"] == after["boot"]:
            raise ValueError(f"{host} rebooted or the snapshots are out of order")
        baseline_pairs = set(before["queue_pairs"])
        held = set(live["queue_pairs"])
        if not baseline_pairs < held or set(after["queue_pairs"]) != baseline_pairs:
            raise ValueError(f"{host} did not create and release RDMA queue pairs")
        if (
            type(live["worker_pid"]) is not int
            or live["worker_pid"] < 1
            or live["worker_alive"] is not True
            or live["worker_pid"] != after["worker_pid"]
            or after["worker_alive"] is not False
        ):
            raise ValueError(f"{host} worker exit was not confirmed")
        released = len(held - baseline_pairs)
        print(
            f"{host} worker {live['worker_pid']} exited and released {released} queues"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser(
        "capture", help="capture cold and hit online completions"
    )
    serve.add_argument("--url", required=True, help="serving endpoint ending in /v1")
    serve.add_argument("--model", required=True, help="served model name")
    serve.add_argument(
        "--input-ids", type=Path, required=True, help="JSON list of token IDs"
    )
    serve.add_argument("--cached-prefix-tokens", type=_positive, required=True)
    serve.add_argument("--max-tokens", type=_positive, default=32)
    serve.add_argument("--seed", type=int, default=713)
    serve.add_argument("--output", type=Path, required=True)

    diff = commands.add_parser("compare", help="compare matched online captures")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--strict-scores", action="store_true")

    state = commands.add_parser(
        "snapshot", help="record this Mac's boot, RDMA queues and worker"
    )
    state.add_argument("--worker-pid", type=_positive)
    state.add_argument("--output", type=Path, required=True)

    release = commands.add_parser(
        "verify-release", help="check both workers and RDMA queues"
    )
    for flag in ("baseline", "active", "stopped"):
        release.add_argument(f"--{flag}", nargs=2, type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            _write_json(args.output, capture(args))
        elif args.command == "compare":
            return int(
                not compare(
                    _read_json(args.reference),
                    _read_json(args.candidate),
                    strict_scores=args.strict_scores,
                )
            )
        elif args.command == "snapshot":
            _write_json(args.output, snapshot(args.worker_pid))
        else:
            verify_release(
                *[
                    [_read_json(path) for path in group]
                    for group in (args.baseline, args.active, args.stopped)
                ]
            )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Qualification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
