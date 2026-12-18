# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP shortlists only draft projections, preserving full target IDs."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest

from tests.test_qwen_mtp_proposer import _request_state, _verify_ctx
from vllm_metal.v1 import qwen4_mtp_proposer as mtp
from vllm_metal.v1.proposer import PendingDraftIds
from vllm_metal.v1.spec_decode import SpeculativeDecodeController


@pytest.fixture
def head(monkeypatch):
    monkeypatch.setattr(mtp, "_QWEN4_VOCAB_SIZE", 16)
    monkeypatch.delenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", raising=False)
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", "8")
    linear = nn.Linear(64, 16, bias=False)
    linear.weight = mx.eye(16, 64)
    return linear.to_quantized(group_size=64, bits=6)


def _proposer(head):
    return mtp.Qwen4MTPProposer(
        drafter=SimpleNamespace(_lm_head_fn=head, make_cache=list),
        controller=SpeculativeDecodeController(),
    )


def _selector(proposer, *, generated=2, history=None, prefill=False):
    request = SimpleNamespace(
        generated_tokens=generated, token_ids=[7] * 256 if history is None else history
    )
    ctx = SimpleNamespace(
        decode_reqs=[("r", request)], prefill_reqs=[object()] if prefill else []
    )
    return proposer._draft_selector(ctx, [(SimpleNamespace(req_id="r"), None, 1)])


@pytest.mark.parametrize(
    "enabled,size", [("0", 8), ("1", -1), ("1", 0), ("1", 16), ("1", 17)]
)
def test_disabled_or_invalid_prefix_uses_full_head(monkeypatch, head, enabled, size):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", enabled)
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", str(size))
    proposer = _proposer(head)
    assert _selector(proposer, history=[248_044] * 256) == proposer._greedy


def test_missing_or_ineligible_head_uses_greedy(head):
    head.biases = None
    for other in (
        None,
        head,
        nn.Linear(64, 16),
        nn.QuantizedLinear(64, 16, bias=False, bits=6, group_size=32),
        nn.QuantizedLinear(64, 16, bias=False, bits=8, group_size=64),
        nn.QuantizedLinear(64, 16, bias=True, bits=6, group_size=64),
        nn.QuantizedLinear(64, 15, bias=False, bits=6, group_size=64),
    ):
        proposer = _proposer(other)
        assert _selector(proposer) == proposer._greedy


@pytest.mark.parametrize(
    "step",
    [
        {"generated": 1},
        {"history": []},
        {"history": [7] * 254 + [8, 8, 8, 8]},
        {"history": [7] * 84 + [8]},
        {"history": [7] * 252 + [8, 8, 8, 248_043]},
        {"prefill": True},
    ],
)
def test_ineligible_step_uses_full_head(head, step):
    proposer = _proposer(head)
    assert _selector(proposer, **step) == proposer._greedy
    assert proposer.stats_snapshot()["num_draft_vocab_shortlist_request_steps"] == 0


@pytest.mark.parametrize("count", [1, 2, 3, 7])
def test_shortlist_checks_only_active_requests_and_preserves_row_order(head, count):
    proposer = _proposer(head)
    requests = [
        (str(i), SimpleNamespace(generated_tokens=2, token_ids=[7] * (i + 1)))
        for i in range(count)
    ]
    other = SimpleNamespace(generated_tokens=2, token_ids=[8])
    ctx = SimpleNamespace(decode_reqs=[("paused", other), *requests], prefill_reqs=[])
    seeds = [(SimpleNamespace(req_id=r), None, 2) for r, _ in reversed(requests)]
    selector = proposer._draft_selector(ctx, seeds)
    assert selector is proposer._shortlist
    hidden = mx.eye(count, 64)[::-1]
    assert selector(hidden).tolist() == list(reversed(range(count)))
    assert proposer.stats_snapshot()["num_draft_vocab_shortlist_request_steps"] == count
    # Active rows share the full head if even one history needs it.
    for rid in ("paused", "missing"):
        active = [*seeds, (SimpleNamespace(req_id=rid), None, 1)]
        assert proposer._draft_selector(ctx, active) == proposer._greedy
    assert proposer.stats_snapshot()["num_draft_vocab_shortlist_request_steps"] == count


def test_greedy_rescore_keeps_candidates_local_to_each_row():
    linear = nn.Linear(128, 128, bias=False)
    linear.weight = mx.eye(128, dtype=mx.bfloat16)
    head = linear.to_quantized(group_size=64, bits=6)
    proposer = _proposer(head)
    from vllm_metal.v1.qwen4_draft_vocab import coarse_candidates, make_coarse

    proposer._coarse = make_coarse(head)
    ids = [126, 3, 73, 15]
    hidden = linear.weight[mx.array(ids)]
    with patch.object(
        type(head), "__call__", side_effect=AssertionError("full projection")
    ):
        assert proposer._greedy(hidden).tolist() == ids
        assert proposer._greedy(hidden, skip=(16, 64)).tolist() == ids
        # A prefix ending before the vocabulary tail must not let an
        # excluded winner back into the rescore, even with fewer than k IDs.
        prefix_ids = proposer._greedy(hidden, skip=(16, 128)).tolist()
        assert max(prefix_ids) < 16 and prefix_ids[1::2] == [3, 15]
        # For a batched shortlist, keep the high token IDs
        # from the reserved suffix after removing the middle of the vocabulary.
        candidates, scores = coarse_candidates(
            head, hidden.reshape(2, 2, -1), proposer._coarse, skip=(16, 64)
        )
        best = mx.argmax(scores, axis=-1, keepdims=True)
        assert mx.take_along_axis(candidates, best, axis=-1).reshape(-1).tolist() == ids


def test_shortlist_returns_full_vocab_ids_for_configured_prefix(monkeypatch, head):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", "4")
    proposer = _proposer(head)
    # A running proposer keeps the configuration it was built with.
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", "8")
    select = _selector(proposer, history=[1] * 256)
    hidden = mx.concatenate([mx.eye(2, 64), mx.arange(64, dtype=mx.float32)[None]])
    ids = select(hidden)
    assert ids.dtype == mx.int32
    assert ids.tolist() == mx.argmax(head(hidden)[:, :4], axis=-1).tolist() == [0, 1, 3]


def test_two_shortlisted_drafts_count_once_and_allow_full_vocab_correction(
    monkeypatch, head
):
    proposer = _proposer(head)
    proposer.cache_budget.limit_bytes = 1024

    def forward(state, tokens, hidden):
        state.draft_feedback_hc = hidden
        return hidden

    monkeypatch.setattr(proposer, "_forward", forward)
    request = _request_state(generated_tokens=2)
    # Only three count. The first ID is too old and 248_044 is excluded.
    request.token_ids = [8] + [7] * 250 + [8, 8, 248_043, 248_044, 1, 7]
    hidden = mx.arange(64, dtype=mx.float32)[None]
    ctx = _verify_ctx("r", 1, [], [7], 255, hidden, request_state=request)
    with patch.object(mx, "quantized_matmul", wraps=mx.quantized_matmul) as project:
        pair = proposer.propose(replace(ctx, num_speculative_tokens=2))
    assert [call.args[1].shape[0] for call in project.call_args_list] == [8, 8]
    assert isinstance(pair, PendingDraftIds)
    drafts = pair.resolve().draft_token_ids[0]
    assert drafts == [7, 7]
    assert proposer.stats_snapshot()["num_draft_vocab_shortlist_request_steps"] == 1

    rows = mx.broadcast_to(hidden, (3, 64))
    verify = _verify_ctx("r", 7, drafts, [15], 256, rows, request_state=request)
    assert proposer._controller.verify_greedy(
        head(rows)[None], verify.decode_reqs, verify.decode_segments
    ) == [[15]]
