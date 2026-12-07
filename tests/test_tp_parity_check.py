# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the online TP tool's cache and exit receipts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools import tp_parity_check as tool


@pytest.fixture
def capture_args(tmp_path):
    prompt = tmp_path / "input.json"
    prompt.write_text("[1, 2, 3]")
    return SimpleNamespace(
        url="http://localhost/v1",
        model="qwen3",
        input_ids=prompt,
        cached_prefix_tokens=2,
        max_tokens=1,
        seed=713,
    )


def _reply(cached):
    return {
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        "choices": [
            {
                "index": 0,
                "prompt_token_ids": [1, 2, 3],
                "token_ids": [4],
                "text": "a",
                "finish_reason": "length",
                "logprobs": {
                    "top_logprobs": [{"token_id:4": -0.5}],
                    "token_logprobs": [-0.5],
                },
            }
        ],
    }


def test_capture_requires_a_real_hit_and_matches_sampling_settings(
    monkeypatch, capture_args
):
    calls = []

    def response(*args, **options):
        calls.append(options)
        return _reply(2 if len(calls) % 2 == 0 else 0)

    monkeypatch.setattr(tool, "completion_response", response)
    first = tool.capture(capture_args)
    assert [row["cached_tokens"] for row in first["outputs"].values()] == [0, 2, 0, 2]
    salts = [row["cache_salt"] for row in calls]
    assert salts[0] == salts[1] and salts[2] == salts[3] and salts[0] != salts[2]
    assert [row.get("temperature", 0) for row in calls] == [0, 0, 0.7, 0.7]
    assert all(row["seed"] == 713 for row in calls)

    changed = deepcopy(first)
    changed["outputs"]["seeded-hit"]["selected_logprobs"] = [-0.75]
    assert tool.compare(first, changed)
    assert not tool.compare(first, changed, strict_scores=True)
    changed["outputs"]["seeded-hit"]["tokens"] = [5]
    assert not tool.compare(first, changed)


def test_capture_fails_when_the_warmed_prefix_misses(monkeypatch, capture_args):
    monkeypatch.setattr(tool, "completion_response", lambda *a, **kw: _reply(0))
    with pytest.raises(ValueError, match="greedy-hit reported 0 cached tokens"):
        tool.capture(capture_args)


def test_snapshot_counts_unique_queue_pairs(monkeypatch):
    # ioreg can print an entry in more than one registry branch.
    registry = "\n".join(
        f"+-o QueuePair <class AppleThunderboltRDMAQueuePair, id {entry}>"
        for entry in ("0x10", "0x10", "0x20", "0x20")
    )
    monkeypatch.setattr(
        tool.subprocess,
        "check_output",
        lambda command, **kwargs: registry if command[0].endswith("/ioreg") else "boot",
    )

    assert tool.snapshot(None)["queue_pairs"] == ["0x10", "0x20"]


def test_release_requires_both_workers_and_detects_reboot():
    baseline = [
        {"host": host, "boot": host, "queue_pairs": []} for host in ("pro", "max")
    ]
    active = [
        dict(
            host,
            queue_pairs=[f"0x{i}"],
            worker_pid=i,
            worker_alive=True,
        )
        for i, host in enumerate(baseline, start=1)
    ]
    stopped = [dict(host, queue_pairs=[], worker_alive=False) for host in active]
    tool.verify_release(baseline, active, stopped)

    stopped[1]["worker_alive"] = True
    with pytest.raises(ValueError, match="max worker exit"):
        tool.verify_release(baseline, active, stopped)
    stopped[1]["worker_alive"] = False
    stopped[1]["queue_pairs"] = ["0x2"]
    with pytest.raises(ValueError, match="max did not create and release"):
        tool.verify_release(baseline, active, stopped)
    stopped[1]["queue_pairs"] = []
    stopped[1]["boot"] = "new"
    with pytest.raises(ValueError, match="max rebooted"):
        tool.verify_release(baseline, active, stopped)
