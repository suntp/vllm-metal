# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen3.5 MTP proposer's request-local drafter cache."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from huggingface_hub import ResolvedRevision
from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
    Qwen3_5MTPDraftModel,
)
from vllm import SamplingParams

from tests.stub_runner import make_stub_runner, qwen_mtp_spec_config
from vllm_metal.config import QWEN_MTP_DRAFTER_KEY
from vllm_metal.v1.proposer import PendingDraftIds, ProposeContext
from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer
from vllm_metal.v1.qwen_mtp_cache import DraftKVFullError, QwenMTPKVCacheBudget
from vllm_metal.v1.qwen_mtp_proposer import (
    QwenMTPProposer,
    drafter_source,
    is_qwen_mtp,
)
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController

HIDDEN = 32
VOCAB = 64
K = 3


def _drafter(layers: int = 1) -> Qwen3_5MTPDraftModel:
    mx.random.seed(0)
    config = Qwen3_5MTPConfig.from_dict(
        {
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": HIDDEN,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": VOCAB,
                "rms_norm_eps": 1e-6,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 1,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 512,
                "tie_word_embeddings": False,
                "mtp_num_hidden_layers": layers,
            }
        }
    )
    drafter = Qwen3_5MTPDraftModel(config)
    target = SimpleNamespace(
        embed_tokens=nn.Embedding(VOCAB, HIDDEN),
        lm_head=nn.Linear(HIDDEN, VOCAB, bias=False),
    )
    drafter.bind(target)
    mx.eval(drafter.parameters(), target.embed_tokens.parameters())
    return drafter


def _proposer(drafter, budget=16 * 2**20):
    proposer = QwenMTPProposer(
        drafter=drafter, controller=SpeculativeDecodeController(qwen_mtp_spec_config())
    )
    proposer.cache_budget.limit_bytes = budget
    return proposer


def _request_state(max_tokens=None, generated_tokens=0, *, min_tokens=0, temperature=0):
    return SimpleNamespace(
        sampling_params=SamplingParams(
            temperature=temperature, min_tokens=min_tokens, max_tokens=max_tokens
        ),
        generated_tokens=generated_tokens,
    )


def _prefill_ctx(
    req_id,
    chunk,
    start_pos,
    rows,
    sampled_token,
    *,
    final=True,
    request_state=None,
    draft_caps=None,
    finished=frozenset(),
):
    request_state = request_state or _request_state()
    return ProposeContext(
        target_hidden_states=rows,
        decode_reqs=[],
        decode_segments=[],
        decode_token_ids=[],
        prefill_reqs=[
            SimpleNamespace(req_id=req_id, token_ids=list(chunk), start_pos=start_pos)
        ],
        prefill_token_ids=[sampled_token],
        prefill_result_modes=["final" if final else "intermediate"],
        request_states={req_id: request_state},
        cu_seqlens=[0, len(chunk)],
        num_decode_segments=0,
        num_speculative_tokens=K,
        finished_req_ids=set(finished),
        draft_caps=draft_caps,
    )


def _verify_ctx(
    req_id, last_token, drafts, sampled, start_pos, rows, *, request_state=None
):
    segment = PagedDecodeSegment(
        req_id=req_id,
        input_token_ids=(last_token, *drafts),
        start_row=0,
        num_query_tokens=len(drafts) + 1,
        draft_token_ids=tuple(drafts),
        cache_start_pos=start_pos,
        block_ids=((0,),),
    )
    request_state = request_state or _request_state()
    return ProposeContext(
        target_hidden_states=rows,
        decode_reqs=[(req_id, request_state)],
        decode_segments=[segment],
        decode_token_ids=[list(sampled)],
        prefill_reqs=[],
        prefill_token_ids=[],
        prefill_result_modes=[],
        request_states={req_id: request_state},
        cu_seqlens=[0, len(drafts) + 1],
        num_decode_segments=1,
        num_speculative_tokens=K,
        finished_req_ids=set(),
    )


def _drafts(out) -> dict[str, list[int]]:
    return dict(zip(out.req_ids, out.draft_token_ids, strict=True)) if out else {}


@pytest.fixture(scope="module")
def drafter():
    return _drafter()


@pytest.mark.parametrize("accepted", [0, 1, K])
@pytest.mark.parametrize("temperature", [0, 0.7])
def test_incremental_cache_matches_single_pass(drafter, accepted, temperature) -> None:
    """Chunked prefill + a verify step leave the same cache and drafts as one
    prefill over the committed tokens, whatever the target accepted."""
    mx.random.seed(1)
    prompt = [5, 9, 12, 7, 3, 30, 41, 2]
    hidden = mx.random.normal((len(prompt) + K + 1, HIDDEN))
    first = 17

    incremental = _proposer(drafter)
    request = _request_state(temperature=temperature)
    split = 5
    assert (
        incremental.propose(
            _prefill_ctx(
                "r",
                prompt[:split],
                0,
                hidden[:split],
                0,
                final=False,
                request_state=request,
            )
        )
        is None
    )
    out = incremental.propose(
        _prefill_ctx(
            "r",
            prompt[split:],
            split,
            hidden[split : len(prompt)],
            first,
            request_state=request,
        )
    )
    drafts = _drafts(out)["r"]
    assert len(drafts) == K

    # The target accepts `accepted` drafts, then emits its own token.
    correction = (drafts[accepted] + 1) % VOCAB if accepted < K else 11
    sampled = [*drafts[:accepted], correction]
    verify_rows = hidden[len(prompt) : len(prompt) + K + 1]
    after_verify = _drafts(
        incremental.propose(
            _verify_ctx(
                "r",
                first,
                drafts,
                sampled,
                len(prompt),
                verify_rows,
                request_state=request,
            )
        )
    )["r"]

    committed = [*prompt, first, *drafts[:accepted]]
    single = _proposer(drafter)
    expected = _drafts(
        single.propose(
            _prefill_ctx("r", committed, 0, hidden[: len(committed)], correction)
        )
    )["r"]

    assert after_verify == expected
    _assert_same_cache(incremental, single)


def _assert_same_cache(actual, expected):
    for got, want in zip(
        actual._states["r"].cache, expected._states["r"].cache, strict=True
    ):
        assert got.offset == want.offset
        for a, b in zip(got.state, want.state, strict=True):
            assert mx.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("miss", ["min_tokens", "missing_hidden"])
def test_decode_admits_from_first_eligible_target_row(drafter, miss):
    hidden = mx.random.normal((4, HIDDEN))
    state = _request_state(
        generated_tokens=1, min_tokens=4 if miss == "min_tokens" else 0
    )
    proposer = _proposer(drafter)
    prompt_rows = None if miss == "missing_hidden" else hidden
    assert (
        proposer.propose(
            _prefill_ctx("r", [1, 2, 3, 4], 0, prompt_rows, 5, request_state=state)
        )
        is None
    )
    position = 4
    while state.generated_tokens < state.sampling_params.min_tokens - 1:
        state.generated_tokens += 1
        assert (
            proposer.propose(
                _verify_ctx("r", 5, [], [5], position, hidden[:1], request_state=state)
            )
            is None
        )
        position += 1

    state.generated_tokens += 1
    actual = proposer.propose(
        _verify_ctx("r", 5, [], [6], position, hidden[:1], request_state=state)
    )
    fresh = _proposer(drafter)
    expected = fresh.propose(_prefill_ctx("r", [5], position, hidden[:1], 6))
    assert len(_drafts(actual)["r"]) == K
    assert _drafts(actual) == _drafts(expected)
    _assert_same_cache(proposer, fresh)


@pytest.mark.parametrize("start_pos", [0, 9])
def test_discontinuous_prefill_restarts_drafter(drafter, start_pos):
    hidden = mx.random.normal((3, HIDDEN))
    proposer = _proposer(drafter)
    proposer.propose(_prefill_ctx("r", [1, 2, 3], 0, hidden, 0, final=False))
    resumed = _prefill_ctx("r", [7, 8], start_pos, hidden[:2], 9)
    fresh = _proposer(drafter)
    assert _drafts(proposer.propose(resumed)) == _drafts(fresh.propose(resumed))
    _assert_same_cache(proposer, fresh)


def test_decode_restarts_after_missing_verify_rows(drafter):
    proposer = _proposer(drafter)
    rows = mx.random.normal((3, HIDDEN))
    drafts = _drafts(proposer.propose(_prefill_ctx("r", [1, 2, 3], 0, rows, 4)))["r"]
    assert (
        proposer.propose(_verify_ctx("r", 4, drafts, [drafts[0], 5], 3, None)) is None
    )

    actual = proposer.propose(_verify_ctx("r", 5, [], [6], 5, rows[:1]))
    fresh = _proposer(drafter)
    assert _drafts(actual) == _drafts(
        fresh.propose(_prefill_ctx("r", [5], 5, rows[:1], 6))
    )
    _assert_same_cache(proposer, fresh)


@pytest.mark.parametrize(
    ("draft_caps", "max_tokens", "generated", "expected"),
    [
        (None, None, 0, K),
        ({"r": 1}, None, 0, 1),
        (None, 10, 8, 1),
        ({"r": 2}, 10, 0, 2),
        ({"r": 0}, None, 0, 0),
    ],
)
def test_draft_length_respects_caps(
    drafter, draft_caps, max_tokens, generated, expected
) -> None:
    proposer = _proposer(drafter)
    out = proposer.propose(
        _prefill_ctx(
            "r",
            [1, 2, 3],
            0,
            mx.zeros((3, HIDDEN)),
            4,
            request_state=_request_state(max_tokens, generated),
            draft_caps=draft_caps,
        )
    )
    assert len(_drafts(out).get("r", [])) == expected
    stats = proposer.stats_snapshot()
    assert stats["num_drafted_request_steps"] == int(expected > 0)
    assert stats["num_drafted_tokens"] == expected
    assert stats["num_boundary_clipped_request_steps"] == int(expected < K)
    assert stats["num_boundary_fallback_request_steps"] == int(expected == 0)
    assert stats["num_zero_width_request_steps"] == 0
    assert stats["num_draft_kv_fallback_request_steps"] == 0


def test_batched_drafts_match_single_request_drafts(drafter) -> None:
    """Several requests drafted together (shared LM head call per step) give
    the same drafts as each drafted alone, whatever their draft caps."""
    mx.random.seed(2)
    prompts = {"a": [3, 8, 1, 22], "b": [40, 5], "c": [9, 9, 14]}
    sampled = {"a": 6, "b": 13, "c": 50}
    caps = {"a": K, "b": 1, "c": 2}
    hidden = {r: mx.random.normal((len(p), HIDDEN)) for r, p in prompts.items()}

    expected = {}
    for req_id, prompt in prompts.items():
        alone = _proposer(drafter)
        expected |= _drafts(
            alone.propose(
                _prefill_ctx(
                    req_id,
                    prompt,
                    0,
                    hidden[req_id],
                    sampled[req_id],
                    draft_caps={req_id: caps[req_id]},
                )
            )
        )

    req_ids = list(prompts)
    cu = [0]
    for req_id in req_ids:
        cu.append(cu[-1] + len(prompts[req_id]))
    together = _proposer(drafter)
    out = together.propose(
        ProposeContext(
            target_hidden_states=mx.concatenate([hidden[r] for r in req_ids]),
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[
                SimpleNamespace(req_id=r, token_ids=prompts[r], start_pos=0)
                for r in req_ids
            ],
            prefill_token_ids=[sampled[r] for r in req_ids],
            prefill_result_modes=["final"] * len(req_ids),
            request_states={r: _request_state() for r in req_ids},
            cu_seqlens=cu,
            num_decode_segments=0,
            num_speculative_tokens=K,
            finished_req_ids=set(),
            draft_caps=caps,
        )
    )
    assert _drafts(out) == expected
    assert {r: len(d) for r, d in expected.items()} == caps


def test_ineligible_request_keeps_no_drafter_cache(drafter) -> None:
    proposer = _proposer(drafter)
    ctx = _prefill_ctx(
        "r",
        [1, 2, 3],
        0,
        mx.zeros((3, HIDDEN)),
        4,
        request_state=_request_state(temperature=1, min_tokens=5),
    )
    assert proposer.propose(replace(ctx, prefill_result_modes=["intermediate"])) is None
    assert proposer.stats_snapshot()["num_sampling_fallback_request_steps"] == 0
    assert proposer.propose(ctx) is None
    assert "r" not in proposer._states
    stats = proposer.stats_snapshot()
    assert stats["num_sampling_fallback_request_steps"] == 1
    assert stats["num_drafted_tokens"] == 0


def test_terminal_step_is_not_sampling_fallback(drafter) -> None:
    proposer = _proposer(drafter)
    request = _request_state(max_tokens=1, generated_tokens=1, temperature=0.7)
    request.sampling_params.presence_penalty = 0.5
    ctx = _prefill_ctx("r", [1, 2], 0, mx.zeros((2, HIDDEN)), 3, request_state=request)
    assert proposer.propose(ctx) is None
    assert proposer.stats_snapshot()["num_sampling_fallback_request_steps"] == 0
    assert proposer.stats_snapshot()["num_drafted_request_steps"] == 0


def test_zero_width_counts_pause_and_ingests_before_resuming(drafter) -> None:
    proposer = _proposer(drafter)
    initial = _prefill_ctx("r", [1, 2], 0, mx.ones((2, HIDDEN)), 3)
    previous_drafts = _drafts(proposer.propose(initial))["r"]
    state = proposer._states["r"]

    paused = _verify_ctx("r", 3, previous_drafts, [4], 2, mx.ones((K + 1, HIDDEN)))
    assert proposer.propose(replace(paused, num_speculative_tokens=0)) is None
    assert proposer._states["r"] is state
    assert state.next_position == 3 and state.round_appended == 0
    assert proposer.stats_snapshot()["num_zero_width_request_steps"] == 1

    resumed = _verify_ctx("r", 4, [], [5], 3, mx.ones((1, HIDDEN)))
    assert (
        len(_drafts(proposer.propose(replace(resumed, num_speculative_tokens=2)))["r"])
        == 2
    )
    assert proposer._states["r"] is state
    stats = proposer.stats_snapshot()
    assert stats["num_drafted_request_steps"] == 2
    assert stats["num_drafted_tokens"] == K + 2
    assert stats["num_zero_width_request_steps"] == 1
    assert stats["num_boundary_clipped_request_steps"] == 0


def test_finished_request_id_starts_fresh(drafter) -> None:
    """vLLM can reuse a finished id in the same step; the new request must
    not inherit the old drafter cache."""
    proposer = _proposer(drafter)
    fresh = _proposer(drafter)
    proposer.propose(_prefill_ctx("r", [1, 2, 3], 0, mx.zeros((3, HIDDEN)), 4))
    reused = proposer.propose(
        _prefill_ctx("r", [7, 8], 0, mx.zeros((2, HIDDEN)), 9, finished={"r"})
    )
    expected = fresh.propose(_prefill_ctx("r", [7, 8], 0, mx.zeros((2, HIDDEN)), 9))
    assert _drafts(reused) == _drafts(expected)
    assert proposer._states["r"].cache[0].offset == fresh._states["r"].cache[0].offset


def test_budget_uses_the_loaded_kv_geometry(drafter):
    proposer = _proposer(drafter)
    row_bytes = proposer._kv_bytes_per_token()
    assert row_bytes == 128  # One layer, K + V, 1 KV head, width 16, FP32.
    assert proposer.cache_budget.used_bytes == 0
    proposer.propose(_prefill_ctx("r", [2, 5], 0, mx.ones((2, HIDDEN)), 3))
    assert proposer.cache_budget.used_bytes == 256 * row_bytes

    # One draft chunk per two target chunks. Increasing the combined
    # budget to protect the target must still honor the probed ceiling.
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        model_config=SimpleNamespace(max_model_len=512),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
    )
    chunk = 256 * row_bytes
    target = proposer.reserve_kv_budget(
        4 * chunk,
        32 * row_bytes,
        config,
        min_target_bytes=4 * chunk,
        max_total_bytes=5 * chunk,
    )
    assert target == 4 * chunk
    assert proposer.cache_budget.limit_bytes == chunk


def test_budget_charges_allocated_buffers_across_growth_and_trim():
    # K and V may have different element sizes or head dimensions.
    budget = QwenMTPKVCacheBudget()
    (cache,) = budget.make_cache(1)
    token_bytes = 2 * (16 * 2 + 8 * 4)
    budget.limit_bytes = 512 * token_bytes

    def append(length):
        return cache.update_and_fetch(
            mx.ones((1, 2, length, 16), mx.bfloat16),
            mx.ones((1, 2, length, 8), mx.float32),
        )

    append(128)
    assert cache.nbytes == budget.used_bytes == 256 * token_bytes
    append(300)  # Native append rounds the input; budgeted growth rounds the total.
    assert cache.offset == 428
    assert cache.nbytes == budget.used_bytes == 512 * token_bytes
    cache.trim(172)
    assert cache.offset == 256 and budget.used_bytes == cache.nbytes
    append(256)
    with pytest.raises(DraftKVFullError):
        append(1)
    assert cache.offset == 512
    assert budget.used_bytes == cache.nbytes == budget.peak_bytes == budget.limit_bytes
    assert budget.denied_growths == 1


def test_prompt_growth_denial_is_visible_even_without_a_proposal(drafter):
    proposer = _proposer(drafter, budget=1)
    prompt = _prefill_ctx("r", [1, 2], 0, mx.ones((2, HIDDEN)), 0, final=False)
    assert proposer.propose(prompt) is None
    stats = proposer.stats_snapshot()
    assert stats["draft_kv_denied_growths"] == 1
    assert stats["num_draft_kv_fallback_request_steps"] == 0
    assert stats["draft_kv_used_bytes"] == 0
    assert not proposer._states


def test_budget_pressure_skips_only_the_affected_request(drafter):
    chunk_bytes = 256 * 2 * 16 * 4  # Tiny drafter uses one FP32 KV head.
    proposer = _proposer(drafter, budget=2 * chunk_bytes)
    ctx = _prefill_ctx("kept", [1, 2], 0, mx.ones((2, HIDDEN)), 3)
    drafts = _drafts(proposer.propose(ctx))["kept"]
    verify = _verify_ctx("kept", 3, drafts, [4], 2, mx.ones((K + 1, HIDDEN)))
    prefill = _prefill_ctx("wide", [5] * 256, 0, mx.ones((256, HIDDEN)), 6)
    mixed = replace(
        verify,
        target_hidden_states=mx.ones((K + 1 + 256, HIDDEN)),
        prefill_reqs=prefill.prefill_reqs,
        prefill_token_ids=prefill.prefill_token_ids,
        prefill_result_modes=prefill.prefill_result_modes,
        request_states={**verify.request_states, **prefill.request_states},
        cu_seqlens=[0, K + 1, K + 1 + 256],
    )
    # The last prefill fits; its very first lookahead would grow a third chunk.
    expected = _proposer(drafter)
    expected.propose(ctx)
    assert _drafts(proposer.propose(mixed)) == _drafts(expected.propose(verify))
    assert set(proposer._states) == {"kept"}
    budget = proposer.cache_budget
    assert budget.denied_growths == 1
    assert budget.used_bytes == chunk_bytes and budget.peak_bytes == 2 * chunk_bytes
    stats = proposer.stats_snapshot()
    assert stats["num_draft_kv_fallback_request_steps"] == 1
    assert stats["num_drafted_request_steps"] == 2
    assert stats["num_drafted_tokens"] == 2 * K
    assert stats["draft_kv_used_bytes"] == chunk_bytes
    for actual, wanted in zip(
        proposer._states["kept"].cache[0].state,
        expected._states["kept"].cache[0].state,
        strict=True,
    ):
        assert mx.array_equal(actual, wanted)

    # The actual runner evicts private KV on preemption. A new row may now
    # draft at its absolute target position, even after a long prefix hit.
    runner = make_stub_runner(_drafter=proposer)
    runner._reconcile_request_lifecycle(set(), preempted_req_ids={"kept"})
    assert budget.used_bytes == 0
    assert proposer.stats_snapshot()["num_draft_kv_fallback_request_steps"] == 1
    resumed = _prefill_ctx("wide", [7, 8], 10000, mx.ones((2, HIDDEN)), 9)
    assert _drafts(proposer.propose(resumed)) == _drafts(
        _proposer(drafter).propose(resumed)
    )
    assert budget.used_bytes == chunk_bytes
    proposer.propose(replace(ctx, finished_req_ids={"wide", "kept"}))
    assert budget.used_bytes == chunk_bytes and set(proposer._states) == {"kept"}
    runner.release_kv_cache_memory()
    assert budget.used_bytes == 0 and not proposer._states
    runner.restore_kv_cache_memory()
    assert _drafts(proposer.propose(ctx))["kept"] == drafts


def test_zero_draft_allowance_uses_target_only(drafter):
    proposer = _proposer(drafter, budget=0)
    ctx = _prefill_ctx("r", [1, 2], 0, None, 3)
    assert not proposer.needs_target_hidden_states(
        decode_segments=[], has_final_prefill=True
    )
    assert proposer.propose(ctx) is None
    assert not proposer._states and proposer.cache_budget.used_bytes == 0
    assert proposer.propose(replace(ctx, num_speculative_tokens=0)) is None
    stats = proposer.stats_snapshot()
    assert stats["num_draft_kv_fallback_request_steps"] == 1
    assert stats["num_zero_width_request_steps"] == 1
    assert stats["num_drafted_tokens"] == 0


def test_partial_multilayer_allocation_releases_its_charge():
    proposer = _proposer(_drafter(layers=2), budget=256 * 2 * 16 * 4)
    ctx = _prefill_ctx("r", [1, 2], 0, mx.ones((2, HIDDEN)), 3)
    assert proposer.propose(ctx) is None
    assert proposer.cache_budget.denied_growths == 1
    assert proposer.cache_budget.peak_bytes == proposer.cache_budget.limit_bytes
    assert proposer.cache_budget.used_bytes == 0 and not proposer._states
    assert proposer.stats_snapshot()["num_draft_kv_fallback_request_steps"] == 1


def test_is_qwen_mtp_matches_draft_model_type() -> None:
    def config(method, model_type):
        return SimpleNamespace(
            method=method,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type=model_type)
            ),
        )

    assert is_qwen_mtp(config("mtp", "qwen3_5_mtp"))
    assert not is_qwen_mtp(config("mtp", "gemma4_assistant"))
    assert not is_qwen_mtp(config("ngram", "qwen3_5_mtp"))
    assert not is_qwen_mtp(None)


@pytest.mark.parametrize(
    ("split", "draft_revision", "use_loaded_target", "expected_revision"),
    [
        (False, None, True, None),
        (False, "target-tag", True, None),
        (False, None, False, "target-tag"),
        (False, "draft-tag", True, "draft-tag"),
        (False, "main", True, "main"),
        (True, None, True, None),
        (True, "draft-tag", True, "draft-tag"),
    ],
)
def test_drafter_loads_requested_snapshot(
    monkeypatch, tmp_path, split, draft_revision, use_loaded_target, expected_revision
):
    target = SimpleNamespace(
        model="org/target", model_weights=None, revision="target-tag", hf_token=None
    )
    # vLLM resolves the configured draft repository even for an omitted revision.
    resolved = ResolvedRevision("b" * 40, initial=draft_revision, repo_id=target.model)
    config = SimpleNamespace(
        model_config=target,
        additional_config={QWEN_MTP_DRAFTER_KEY: "org/split"} if split else {},
        speculative_config=SimpleNamespace(
            revision=draft_revision,
            draft_model_config=SimpleNamespace(model=target.model, revision=resolved),
        ),
    )
    loaded = tmp_path / "loaded" if use_loaded_target else None
    resolve = Mock(return_value=tmp_path / "resolved")
    monkeypatch.setattr("mlx_vlm.utils.get_model_path", resolve)
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "0")

    source = drafter_source(config, loaded)
    if use_loaded_target and not split and draft_revision in (None, target.revision):
        assert source == str(loaded)
        resolve.assert_not_called()
    else:
        assert source == str(tmp_path / "resolved")
        resolve.assert_called_once_with(
            "org/split" if split else target.model, revision=expected_revision
        )
        selected_revision = resolve.call_args.kwargs["revision"]
        if split:
            assert not isinstance(selected_revision, ResolvedRevision)
        elif draft_revision is not None:
            assert selected_revision.resolved == resolved.resolved


def test_embedded_mtp_completes_the_loaded_hub_snapshot(monkeypatch, tmp_path):
    commit = "a" * 40
    folder = tmp_path / "models--org--target" / "snapshots" / commit
    target = SimpleNamespace(
        model="org/target", model_weights=None, revision="tag", hf_token=None
    )
    config = SimpleNamespace(
        model_config=target,
        additional_config={},
        speculative_config=SimpleNamespace(
            revision=None,
            draft_model_config=SimpleNamespace(model=target.model, revision=None),
        ),
    )
    download = Mock(return_value=str(folder))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert drafter_source(config, folder) == str(folder)
    download.assert_called_once_with(
        target.model,
        revision=commit,
        cache_dir=tmp_path,
        token=None,
        allow_patterns=["*.safetensors"],
    )


@pytest.mark.parametrize(
    ("kind", "model_type"), [("dflash", "dspark"), ("mtp", "gemma4_assistant")]
)
def test_wrong_split_drafter_fails_before_binding(
    monkeypatch, tmp_path, kind, model_type
):
    metadata = (
        {"model_type": model_type}
        if kind == "dflash"
        else SimpleNamespace(model_type=model_type)
    )
    drafter = SimpleNamespace(config=metadata, bind=Mock())
    config = SimpleNamespace(
        model_config=SimpleNamespace(),
        additional_config={QWEN_MTP_DRAFTER_KEY: str(tmp_path)},
        speculative_config=SimpleNamespace(
            revision=None,
            draft_model_config=SimpleNamespace(model="target", revision=None),
        ),
    )
    monkeypatch.setattr(
        "mlx_vlm.speculative.drafters.load_drafter", Mock(return_value=(drafter, kind))
    )
    runner = SimpleNamespace(
        vllm_config=config,
        _model_lifecycle=SimpleNamespace(checkpoint_dir=None),
        model=None,
    )
    with pytest.raises(ValueError, match=f"kind='{kind}', model_type='{model_type}'"):
        QwenMTPProposer.build(runner)
    drafter.bind.assert_not_called()


@pytest.fixture
def make_qwen4_proposer():
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig

    from tests.attention.test_qwen4_paged_state import _tiny_qwen4_config

    mx.random.seed(37)
    cfg = _tiny_qwen4_config()
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=cfg))
    head.eval()
    head._input_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    head._lm_head_fn = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def make(max_num_seqs=1, *, method="greedy"):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = method
        proposer = Qwen4MTPProposer(
            drafter=head,
            controller=SpeculativeDecodeController(spec, max_num_seqs=max_num_seqs),
        )
        proposer._kv_bytes_per_token()
        proposer.cache_budget.limit_bytes = 1 << 20
        return proposer

    return make


@pytest.mark.parametrize(
    ("depth", "accepted", "async_single"),
    [
        (1, 0, False),
        (1, 1, False),
        (1, 1, True),
        (2, 0, False),
        (2, 1, False),
        (2, 2, False),
    ],
)
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("prefix_len", [0, 6336])
def test_qwen4_drafts_match_committed_history(
    make_qwen4_proposer,
    depth,
    accepted,
    async_single,
    prefix_len,
    temperature,
    monkeypatch,
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", str(int(async_single)))
    incremental, reference = make_qwen4_proposer(), make_qwen4_proposer()
    cfg = incremental._drafter.args

    def propose(proposer, ctx):
        ctx.request_states["r"].sampling_params = SamplingParams(
            temperature=temperature
        )
        out = proposer.propose(replace(ctx, num_speculative_tokens=depth))
        assert proposer._states["r"].draft_feedback_hc is None
        if ctx.prefill_reqs:
            assert out is None
            return None
        assert isinstance(out, PendingDraftIds) == (depth == 2 or async_single)
        runner = make_stub_runner()
        runner._draft_token_ids = out
        drafts = _drafts(runner.take_draft_token_ids())["r"]
        assert runner.take_draft_token_ids() is None
        assert len(drafts) == depth
        return drafts

    hidden = mx.random.normal((10, cfg.hidden_size * cfg.hc_count))

    def replay(proposer, tokens, sampled):
        # Replay all committed rows with a target-only handoff to decode.
        n = len(tokens) - 1
        propose(
            proposer, _prefill_ctx("r", tokens[:-1], prefix_len, hidden[:n], tokens[-1])
        )
        return propose(
            proposer,
            _verify_ctx(
                "r", tokens[-1], [], [sampled], prefix_len + n, hidden[n : n + 1]
            ),
        )

    prompt = [1, 2, 3, 4, 5, 6, 7]
    drafts = replay(incremental, prompt, 8)
    last = (drafts[accepted] + 1) % cfg.vocab_size if accepted < depth else 9
    result = propose(
        incremental,
        _verify_ctx(
            "r",
            8,
            drafts,
            [*drafts[:accepted], last],
            prefix_len + len(prompt),
            hidden[7 : 8 + depth],
        ),
    )
    committed = [*prompt, 8, *drafts[:accepted]]
    assert result == replay(reference, committed, last)
    for proposer in (incremental, reference):
        state = proposer._states["r"]
        (cache,) = state.cache
        assert proposer.cache_budget.used_bytes == cache.nbytes
        assert cache.offset == len(committed) + state.round_appended
        assert state.next_position == prefix_len + cache.offset
        positions = cache.index_position_ids.reshape(-1, cache.offset)
        assert mx.all(positions == mx.arange(prefix_len, state.next_position)).item()
        proposer.release_requests({"r"})
        assert proposer.cache_budget.used_bytes == 0


@pytest.mark.parametrize("mode", ["per_row", "common_prefix"])
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("width", [1, 2])
def test_qwen4_drafts_and_caches_follow_each_committed_prefix(
    monkeypatch, make_qwen4_proposer, mode, defer, width
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", str(int(defer)))
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", mode)
    from vllm_metal.v1 import qwen4_mtp
    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention

    proposer = make_qwen4_proposer(max_num_seqs=3)
    install_draft_attention(proposer._drafter)
    cfg = proposer._drafter.args
    hidden = mx.random.normal((5, cfg.hidden_size * cfg.hc_count))
    # The middle request has no draft and is at a state-block boundary.
    rows = [
        _verify_ctx("reject", 5, [6], [7], 6, hidden[:2]),
        _verify_ctx("plain", 8, [], [9], 7, hidden[2:3]),
        _verify_ctx("accept", 10, [11], [11, 12], 6, hidden[3:]),
    ]
    requests = [row.decode_reqs[0] for row in rows]
    ctx = replace(
        rows[0],
        target_hidden_states=hidden,
        decode_reqs=requests,
        request_states=dict(requests),
        decode_segments=[
            replace(row.decode_segments[0], start_row=start)
            for row, start in zip(rows, (0, 2, 3), strict=True)
        ],
        decode_token_ids=[row.decode_token_ids[0] for row in rows],
        cu_seqlens=[0, 2, 3, 5],
        num_decode_segments=3,
        num_speculative_tokens=width,
        draft_caps={"plain": 0, "accept": 1},
        verify_state_roots=(mx.arange(3) + 2,),
    )
    # Ingest without reserving drafts before comparing the decode step.
    serial = make_qwen4_proposer(max_num_seqs=3)
    expected = {}
    for row in rows:
        rid, _ = row.decode_reqs[0]
        segment = row.decode_segments[0]
        n = segment.cache_start_pos
        prefix = mx.random.normal((n, hidden.shape[-1]))
        prompt = _prefill_ctx(rid, range(n), 0, prefix, segment.input_token_ids[0])
        for worker in (proposer, serial):
            assert worker.propose(replace(prompt, num_speculative_tokens=0)) is None
        # A common-prefix batch with a capped peer ingests committed rows
        # only. A single isolated draft has no speculative cache append.
        single = replace(
            row,
            num_speculative_tokens=width if mode == "per_row" else 1,
            draft_caps=ctx.draft_caps,
        )
        result = serial.propose(single)
        expected.update(
            _drafts(result.resolve() if isinstance(result, PendingDraftIds) else result)
        )

    with (
        patch.object(
            qwen4_mtp, "forward_packed_head", wraps=qwen4_mtp.forward_packed_head
        ) as packed,
        patch.object(mx, "eval", wraps=mx.eval) as wait,
        patch.object(mx, "async_eval", wraps=mx.async_eval) as submit,
    ):
        result = proposer.propose(ctx)
        packed.assert_called_once()
        if mode == "per_row" and not defer:
            wait.assert_called_once()
            submit.assert_not_called()
        else:
            wait.assert_not_called()
            submit.assert_called_once()
            submitted = submit.call_args.args
            assert any(x is ctx.verify_state_roots[0] for x in submitted)
        if mode == "per_row":
            assert isinstance(result, PendingDraftIds) == defer
            if isinstance(result, PendingDraftIds):
                assert list(result.rows) == ["reject", "accept"]
                for tokens in result.rows.values():
                    assert any(x is tokens for x in submitted)
        else:
            assert result is None
    runner = make_stub_runner()
    runner._draft_token_ids = result
    handoff = runner.take_draft_token_ids()
    assert runner.take_draft_token_ids() is None
    if mode == "per_row":
        assert handoff.req_ids == ["reject", "accept"]
        assert list(map(len, handoff.draft_token_ids)) == [width, 1]
    drafts = _drafts(handoff)
    for rid, reference in serial._states.items():
        actual = proposer._states[rid]
        assert (
            actual.next_position
            == (7 if rid == "reject" else 8) + actual.round_appended
        )
        assert actual.draft_feedback_hc is None
        assert actual.next_position == reference.next_position
        assert actual.cache[0].offset == reference.cache[0].offset
        for value, target in zip(
            actual.cache[0].state, reference.cache[0].state, strict=True
        ):
            if isinstance(target, mx.array):
                assert value.shape == target.shape and value.dtype == target.dtype
                if value.dtype == mx.float32:
                    # Packing changes the FP32 GEMV/GEMM reduction order.
                    # Positions, cache metadata and draft IDs remain exact.
                    assert mx.allclose(value, target, atol=1e-5, rtol=0).item()
                else:
                    assert mx.array_equal(value, target).item()
            else:
                assert value == target
    assert set(expected) == {"reject", "accept"}
    assert drafts == (expected if mode == "per_row" else {})


@pytest.mark.parametrize("remaining", [0, 1, 2, 3])
def test_qwen4_submits_accepted_state_once_even_when_capped(
    remaining, make_qwen4_proposer, monkeypatch
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", "1")
    proposer = make_qwen4_proposer()
    cfg = proposer._drafter.args
    request = _request_state(max_tokens=2 + remaining, generated_tokens=2)
    hidden = mx.ones((3, cfg.hidden_size * cfg.hc_count))
    ctx = _verify_ctx("r", 3, [4, 5], [6], 2, hidden, request_state=request)
    root = mx.arange(2) + 7
    with (
        patch.object(mx, "eval", wraps=mx.eval) as wait,
        patch.object(mx, "async_eval", wraps=mx.async_eval) as submit,
    ):
        out = proposer.propose(
            replace(ctx, num_speculative_tokens=2, verify_state_roots=(root,))
        )
        wait.assert_not_called()
        submit.assert_called_once()
        assert any(x is root for x in submit.call_args.args)
    if remaining < 2:
        assert out is None
    else:
        assert isinstance(out, PendingDraftIds)
        assert len(_drafts(out.resolve())["r"]) == remaining - 1


@pytest.mark.parametrize("depth", [1, 2])
def test_qwen4_probabilistic_proposal_lifetime(make_qwen4_proposer, depth):
    proposer = make_qwen4_proposer(method="probabilistic")
    sampler = proposer._controller.draft_sampler
    cfg = proposer._drafter.args
    hidden = mx.random.normal((1, cfg.hidden_size * cfg.hc_count))
    request = _request_state(generated_tokens=2)
    request.sampling_params = SamplingParams(temperature=0.8, seed=27)
    ctx = replace(
        _verify_ctx("r", 2, [], [3], 6336, hidden, request_state=request),
        num_speculative_tokens=depth,
    )

    def round_trip():
        out = proposer.propose(ctx)
        if isinstance(out, PendingDraftIds):
            out = out.resolve()
        distributions = sampler.roots("r")
        assert len(distributions) == depth
        assert all(
            q.shape == (cfg.vocab_size,) and q.sum().item() == pytest.approx(1)
            for q in distributions
        )
        return _drafts(out)["r"]

    first = round_trip()
    proposer.release_requests({"r"})
    assert not sampler.roots("r")
    assert round_trip() == first
    proposer.clear_cache()
    assert not sampler.roots("r")


def test_qwen4_greedy_pair_handoff_trims_only_rejected_rows(make_qwen4_proposer):
    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention

    worker = make_qwen4_proposer(max_num_seqs=2)
    install_draft_attention(worker._drafter)
    cfg = worker._drafter.args
    hidden = mx.random.normal((4, cfg.hc_count * cfg.hidden_size))
    parts = []
    for i, rid in enumerate(("reject", "accept")):
        assert worker.propose(_prefill_ctx(rid, [1, 2], 0, hidden[:2], 3)) is None
        parts.append(
            _verify_ctx(
                rid, 3, [4], [5] if not i else [4, 5], 2, hidden[2 * i : 2 * i + 2]
            )
        )
    reqs = [part.decode_reqs[0] for part in parts]
    for _, request in reqs:
        request.sampling_params = SamplingParams(temperature=0, ignore_eos=True)
        request.token_ids = [1, 2, 3]
    segments = [
        replace(p.decode_segments[0], start_row=i * 2) for i, p in enumerate(parts)
    ]
    ctx = replace(
        parts[0],
        decode_reqs=reqs,
        request_states=dict(reqs),
        decode_segments=segments,
        decode_token_ids=[[5], [4, 5]],
        target_hidden_states=hidden,
        num_decode_segments=2,
        num_speculative_tokens=1,
        cu_seqlens=[0, 2, 4],
        draft_caps={"reject": 0},
    )
    logits = mx.zeros((1, 4, cfg.vocab_size))
    for i, token in enumerate([5, 6, 4, 5]):
        logits[0, i, token] = 1
    from vllm_metal.v1.qwen4_mtp_policy import BatchDepth

    assert worker.can_overlap(1) and not worker.can_overlap(15)
    policy = worker._policy = BatchDepth(15, scheduled=False, per_row=True)
    policy.depth = 1
    assert worker.can_overlap(15) and not worker.can_overlap(0)
    ctx = replace(ctx, num_speculative_tokens=15)
    decision = worker.dispatch_pairs(segments, reqs, logits, hidden, None)
    assert decision is not None and decision.tolist() == [5, 6, 4, 5]
    pending = worker.propose(ctx)
    assert isinstance(pending, PendingDraftIds)
    assert pending.resolve().req_ids == ["accept"]
    assert policy.depth == 1
    for rid, expected in (("reject", 3), ("accept", 4)):
        state = worker._states[rid]
        assert state.next_position == state.cache[0].offset == expected
        assert not state.round_appended
    # A live request at its last output position has no room for a
    # draft. The other peer still owns a usable proposal and accepted KV.
    segments = [
        replace(seg, cache_start_pos=worker._states[seg.req_id].next_position)
        for seg in segments
    ]
    reqs[0][1].sampling_params.max_tokens = 2
    reqs[0][1].generated_tokens = 1
    sampled_req = reqs[1][1]
    sampled_req.sampling_params = SamplingParams(temperature=0.7, top_k=1)
    sampled_req.token_ids, sampled_req.prompt_len = [1, 2, 3], 2
    assert (
        worker.dispatch_pairs(
            segments, reqs, logits, hidden, None, sampling_vocab_size=cfg.vocab_size
        )
        is None
    )
    sampled_req.sampling_params.seed = 5
    decision = worker.dispatch_pairs(
        segments, reqs, logits, hidden, None, sampling_vocab_size=cfg.vocab_size
    )
    assert decision is not None and decision.tolist() == [5, 6, 4, 5]
    pending = worker.propose(replace(ctx, decode_segments=segments, draft_caps=None))
    assert isinstance(pending, PendingDraftIds)
    assert pending.resolve().req_ids == ["accept"]
    assert worker._states["accept"].next_position == 6
    assert not worker._states["accept"].round_appended

    # After the other request finishes, a random pair still carries two
    # token IDs. A rejected draft must not be interpreted as a length.
    only = [replace(segments[1], start_row=0, cache_start_pos=6)]
    live = reqs[1:]
    decision = worker.dispatch_pairs(
        only, live, logits[:, :2], hidden[:2], None, sampling_vocab_size=cfg.vocab_size
    )
    assert decision is not None
    state = SimpleNamespace(
        decode_reqs=live, decode_segments=only, greedy_verification=decision
    )
    emitted, _, _ = make_stub_runner()._draw_paged_samples(state, logits[:, :2], None)
    assert emitted == [[5]]
    worker.clear_cache()
    assert worker.cache_budget.used_bytes == 0


def _two_draft_window(request, rows, drafts, accepted, correction, vocab_size, start):
    """A lone request's three-row verify step whose first mismatch is at ``accepted``."""
    targets = [*drafts[:accepted], correction, correction][:3]
    sampled = [*drafts[:accepted], correction]
    ctx = _verify_ctx("r", 8, drafts, sampled, start, rows, request_state=request)
    logits = mx.zeros((1, 3, vocab_size))
    for row, token in enumerate(targets):
        logits[0, row, token] = 1
    decision = mx.array([accepted, correction], dtype=mx.int32)
    return replace(ctx, num_speculative_tokens=2), logits, decision


def _generic_two_drafts(worker, request, hidden, *, token_ids):
    """Ingest a prompt and let the generic path draft twice from one decode row."""
    from vllm_metal.v1.qwen4_mtp_policy import BatchDepth

    request.token_ids = token_ids
    assert (
        worker.propose(
            _prefill_ctx("r", [1, 2], 0, hidden[:2], 3, request_state=request)
        )
        is None
    )
    worker._policy = BatchDepth(2, scheduled=True, per_row=True)
    plain = replace(
        _verify_ctx("r", 3, [], [4], 2, hidden[2:3], request_state=request),
        num_speculative_tokens=2,
    )
    drafts = _drafts(worker.propose(plain).resolve())["r"]
    assert len(drafts) == 2
    return drafts


@pytest.mark.parametrize(
    ("accepted", "max_tokens", "width"),
    [(0, None, 2), (1, None, 2), (2, None, 2), (2, 2, 1)],
)
def test_qwen4_greedy_window_handoff_keeps_the_accepted_prefix(
    make_qwen4_proposer, accepted, max_tokens, width
):
    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention

    worker = make_qwen4_proposer()
    install_draft_attention(worker._drafter)
    cfg = worker._drafter.args
    hidden = mx.random.normal((7, cfg.hidden_size * cfg.hc_count))
    request = _request_state()
    request.sampling_params = SamplingParams(temperature=0, ignore_eos=True)
    drafts = _generic_two_drafts(worker, request, hidden, token_ids=[1, 2, 3, 4])
    # An output limit reached at this step clips the submitted window.
    request.sampling_params = SamplingParams(
        temperature=0, ignore_eos=True, max_tokens=max_tokens
    )
    policy = worker._policy
    state = worker._states["r"]
    # The generic chain leaves the feedback row of its second draft behind.
    assert state.next_position == state.cache[0].offset == 4
    assert state.round_appended == 1 and policy.depth == 2
    # Two drafts in flight overlap as a window; one still belongs to the pair.
    assert worker.can_overlap(2) and not worker.can_overlap(0)
    assert not worker.can_overlap(1)
    policy.depth = 1
    assert worker.can_overlap(1) and worker.can_overlap(15)
    policy.depth = 3
    assert not worker.can_overlap(3)
    policy.depth, policy.copying = 2, True
    assert not worker.can_overlap(2)
    policy.copying = False

    ctx, logits, decision = _two_draft_window(
        request, hidden[3:6], drafts, accepted, 9, cfg.vocab_size, 3
    )
    dispatch = (
        ctx.decode_segments,
        ctx.decode_reqs,
        logits,
        ctx.target_hidden_states,
        decision,
    )
    assert worker.dispatch_pairs(*dispatch) is decision
    # Three target rows and one feedback row wait for the acceptance count.
    assert state.next_position == state.cache[0].offset == 7
    assert state.round_appended == 4
    pending = worker.propose(ctx)
    assert isinstance(pending, PendingDraftIds)
    assert len(pending.resolve().draft_token_ids[0]) == width
    # The runner binds a complete window; a clipped one goes through the host.
    assert (pending.packed is not None) == (width == 2)
    assert worker._window_batch is None and policy.depth == 2
    assert state.next_position == state.cache[0].offset == 3 + accepted + 1
    assert not state.round_appended
    worker.clear_cache()
    assert worker.cache_budget.used_bytes == 0


@pytest.mark.parametrize("accepted", [0, 1, 2])
@pytest.mark.parametrize("prefix_len", [0, 6336])
def test_qwen4_window_drafts_match_committed_history(
    make_qwen4_proposer, accepted, prefix_len, monkeypatch
):
    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention
    from vllm_metal.v1.qwen4_mtp_policy import BatchDepth

    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", "per_row")
    worker, reference = make_qwen4_proposer(), make_qwen4_proposer()
    install_draft_attention(worker._drafter)
    cfg = worker._drafter.args
    policy = worker._policy = BatchDepth(2, scheduled=True, per_row=True)
    hidden = mx.random.normal((10, cfg.hidden_size * cfg.hc_count))
    request = _request_state()
    request.sampling_params = SamplingParams(temperature=0)
    request.token_ids = list(range(60))

    def propose(proposer, ctx):
        out = proposer.propose(replace(ctx, num_speculative_tokens=2))
        assert proposer._states["r"].draft_feedback_hc is None
        if ctx.prefill_reqs:
            assert out is None
            return None
        assert isinstance(out, PendingDraftIds)
        runner = make_stub_runner()
        runner._draft_token_ids = out
        drafts = _drafts(runner.take_draft_token_ids())["r"]
        assert runner.take_draft_token_ids() is None and len(drafts) == 2
        return drafts

    def replay(proposer, tokens, sampled):
        # Replay all committed rows with a target-only handoff to decode.
        n = len(tokens) - 1
        propose(
            proposer,
            _prefill_ctx(
                "r",
                tokens[:-1],
                prefix_len,
                hidden[:n],
                tokens[-1],
                request_state=request,
            ),
        )
        return propose(
            proposer,
            _verify_ctx(
                "r",
                tokens[-1],
                [],
                [sampled],
                prefix_len + n,
                hidden[n : n + 1],
                request_state=request,
            ),
        )

    prompt = [1, 2, 3, 4, 5, 6, 7]
    drafts = replay(worker, prompt, 8)
    last = (drafts[accepted] + 1) % cfg.vocab_size if accepted < 2 else 9
    ctx, logits, decision = _two_draft_window(
        request,
        hidden[7:10],
        drafts,
        accepted,
        last,
        cfg.vocab_size,
        prefix_len + len(prompt),
    )
    assert policy.depth == 2 and worker.can_overlap(2)
    assert (
        worker.dispatch_pairs(
            ctx.decode_segments,
            ctx.decode_reqs,
            logits,
            ctx.target_hidden_states,
            decision,
        )
        is decision
    )
    committed = [*prompt, 8, *drafts[:accepted]]
    assert propose(worker, ctx) == replay(reference, committed, last)
    state = worker._states["r"]
    (cache,) = state.cache
    assert worker.cache_budget.used_bytes == cache.nbytes
    # Unlike the generic chain, the window leaves no speculative row behind.
    assert cache.offset == len(committed) and not state.round_appended
    assert state.next_position == prefix_len + cache.offset
    positions = cache.index_position_ids.reshape(-1, cache.offset)
    assert mx.all(positions == mx.arange(prefix_len, state.next_position)).item()
    worker.release_requests({"r"})
    assert worker.cache_budget.used_bytes == 0


@pytest.mark.parametrize("fallback", ["joined_prompt", "zero_width"])
def test_qwen4_window_switch_and_generic_fallback(
    make_qwen4_proposer, monkeypatch, fallback
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_ASYNC_WINDOW", "0")
    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention

    worker = make_qwen4_proposer()
    install_draft_attention(worker._drafter)
    cfg = worker._drafter.args
    hidden = mx.random.normal((7, cfg.hidden_size * cfg.hc_count))
    request = _request_state()
    request.sampling_params = SamplingParams(temperature=0, ignore_eos=True)
    drafts = _generic_two_drafts(worker, request, hidden, token_ids=[1, 2, 3, 4])
    state = worker._states["r"]
    ctx, logits, decision = _two_draft_window(
        request, hidden[3:6], drafts, 1, 9, cfg.vocab_size, 3
    )
    dispatch = (
        ctx.decode_segments,
        ctx.decode_reqs,
        logits,
        ctx.target_hidden_states,
        decision,
    )
    # Disabled: nothing is appended and the next draft waits for the host.
    assert worker.dispatch_pairs(*dispatch) is None
    assert state.next_position == 4 and state.round_appended == 1
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_ASYNC_WINDOW", "1")
    # Rows that this step would not commit where the request sits are refused.
    stale = replace(
        ctx, decode_segments=[replace(ctx.decode_segments[0], cache_start_pos=2)]
    )
    assert (
        worker.dispatch_pairs(
            stale.decode_segments,
            stale.decode_reqs,
            logits,
            stale.target_hidden_states,
            decision,
        )
        is None
    )
    assert state.next_position == 4 and state.round_appended == 1
    assert worker.dispatch_pairs(*dispatch) is decision
    assert state.next_position == state.cache[0].offset == 7

    # A prompt joining the next step, or a step without speculative tokens,
    # sends the request through the generic path, which must trim all four
    # rows before ingesting the committed two.
    if fallback == "joined_prompt":
        joined = SimpleNamespace(req_id="other", token_ids=[1], start_pos=0)
        step = replace(
            ctx,
            target_hidden_states=hidden[:4],
            prefill_reqs=[joined],
            prefill_token_ids=[2],
            prefill_result_modes=["final"],
            request_states={"r": request, "other": _request_state()},
            cu_seqlens=[0, 3, 4],
        )
    else:
        step = replace(ctx, num_speculative_tokens=0)
    assert worker.propose(step) is None
    assert worker._window_batch is None
    assert state.next_position == state.cache[0].offset == 5
    assert not state.round_appended
    worker.clear_cache()
    assert worker.cache_budget.used_bytes == 0


def test_qwen4_copy_keeps_independent_windows_and_uncopied_peers(monkeypatch):
    from vllm_metal.v1.qwen4_mtp_policy import BatchDepth

    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", "per_row")
    worker = Qwen4MTPProposer(
        drafter=SimpleNamespace(),
        controller=SpeculativeDecodeController(qwen_mtp_spec_config()),
    )
    worker.cache_budget.limit_bytes = 1
    policy = worker._policy = BatchDepth(15, scheduled=True, per_row=True)
    ids = ("a", "b", "c")
    phrase = list(range(12))
    parts = [_verify_ctx(rid, 8, [9], [9, 10], 25, None) for rid in ids]
    requests = [part.decode_reqs[0] for part in parts]
    requests[0][1].sampling_params.temperature = 0.7
    for (_, state), offset in zip(requests, (20, 40, 60), strict=True):
        state.token_ids = phrase + list(range(offset, offset + 8)) + phrase
    segments = [
        replace(p.decode_segments[0], start_row=2 * i) for i, p in enumerate(parts)
    ]
    ctx = replace(
        parts[0],
        decode_reqs=requests,
        request_states=dict(requests),
        decode_segments=segments,
        decode_token_ids=[[9, 10]] * 3,
        target_hidden_states=object(),
        num_decode_segments=3,
        num_speculative_tokens=7,
        cu_seqlens=[0, 2, 4, 6],
        draft_caps={"a": 2, "b": 0, "c": 4},
    )
    with (
        mx.stream(mx.cpu),
        patch.object(
            QwenMTPProposer, "_propose", return_value=PendingDraftIds({})
        ) as head,
    ):
        assert _drafts(worker.propose(ctx).resolve()) == {
            "a": [20, 21],
            "c": [60, 61, 62, 63],
        }
        assert head.call_args.args[0].decode_token_ids == [(), [9, 10], ()]
        # A rejects its first draft. B can now copy. C continues its own passage.
        requests[0][1].token_ids.append(97)
        requests[2][1].token_ids.extend([60, 61])
        head.return_value = PendingDraftIds({"a": mx.array([77])})
        result = worker.propose(
            replace(
                ctx,
                draft_caps={"b": 2, "c": 3},
                decode_token_ids=[[97], [9, 10], [60, 61]],
            )
        ).resolve()
        assert result.req_ids == list(ids)
        assert result.draft_token_ids == [[77], [40, 41], [62, 63, 64]]
        worker.release_requests({"a", "c"})
        assert set(policy.histories) == {"b"}

        # A regular match on A must not starve the two later requests.
        worker.release_requests({"b"})
        for (_, state), start, width in zip(
            requests, (40, 80, 120), (12, 7, 6), strict=True
        ):
            state.token_ids = list(range(start, start + 32)) + list(
                range(start, start + width)
            )
            state.generated_tokens = width
            state.sampling_params.max_tokens = 48
        out = worker.propose(replace(ctx, num_speculative_tokens=15, draft_caps=None))
        if isinstance(out, PendingDraftIds):
            out = out.resolve()
        assert _drafts(out) == {
            "a": list(range(52, 67)),
            "b": list(range(87, 102)),
            "c": list(range(126, 141)),
        }


def test_qwen4_finished_corpus_excludes_prompt_and_partial_output():
    from vllm_metal.v1.qwen4_mtp_policy import OutputCorpus

    worker = Qwen4MTPProposer(
        drafter=SimpleNamespace(),
        controller=SpeculativeDecodeController(qwen_mtp_spec_config()),
    )
    corpus = worker._corpus = OutputCorpus(32)
    req = _request_state(max_tokens=15, generated_tokens=14)
    req.prompt_len, req.lora_id = 15, None
    req.copy_hits, req.copy_misses = 12, 0
    req.token_ids = list(range(29))
    req.sampling_params.ignore_eos = True
    req.sampling_params.extra_args = {"qwen4_corpus_scope": "group"}
    worker.finish_output(req)
    assert not corpus.propose("group", list(range(15, 27)), 3)
    req.token_ids.append(29)
    req.generated_tokens += 1
    req.copy_misses = 2
    worker.finish_output(req)
    assert not corpus.propose("group", list(range(15, 27)), 3)
    req.copy_misses = 0
    worker.finish_output(req)
    assert not corpus.propose("group", list(range(12)), 3)
    assert corpus.propose("group", list(range(15, 27)), 3) == [27, 28, 29]
    worker.clear_cache()
    assert not corpus.propose("group", list(range(15, 27)), 3)
    req.sampling_params = SamplingParams(
        temperature=0, max_tokens=32, extra_args={"qwen4_corpus_scope": "group"}
    )
    req.sampling_params.update_from_generation_config({}, eos_token_id=29)
    req.sampling_params.stop = ["private"]
    worker.finish_output(req)
    assert not corpus.propose("group", list(range(15, 27)), 3)
    req.sampling_params.stop = []
    worker.finish_output(req)
    assert corpus.propose("group", list(range(15, 27)), 3) == [27, 28]
