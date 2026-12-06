# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen3.5 MTP proposer's request-local drafter cache."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import mlx.nn as nn
import pytest
from huggingface_hub import ResolvedRevision
from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
    Qwen3_5MTPDraftModel,
)
from vllm import SamplingParams
from vllm.v1.outputs import DraftTokenIds

from tests.stub_runner import make_stub_runner, qwen_mtp_spec_config
from vllm_metal.config import QWEN_MTP_DRAFTER_KEY
from vllm_metal.v1.proposer import ProposeContext
from vllm_metal.v1.qwen_mtp_cache import DraftKVFullError, QwenMTPKVCacheBudget
from vllm_metal.v1.qwen_mtp_proposer import (
    Qwen4MTPProposer,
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
    out = proposer.propose(
        _prefill_ctx(
            "r",
            [1, 2, 3],
            0,
            mx.zeros((3, HIDDEN)),
            4,
            request_state=_request_state(temperature=1, min_tokens=5),
        )
    )
    assert out is None
    assert "r" not in proposer._states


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
    ctx = _prefill_ctx("r", [1, 2], 0, mx.ones((2, HIDDEN)), 3)
    assert not proposer.needs_target_hidden_states(
        decode_segments=[], has_final_prefill=True, num_speculative_tokens=K
    )
    assert proposer.propose(ctx) is None
    assert not proposer._states and proposer.cache_budget.used_bytes == 0


def test_qwen4_zero_depth_releases_draft_cache_for_scheduled_requests(monkeypatch):
    proposer = Qwen4MTPProposer(
        drafter=None, controller=SpeculativeDecodeController(qwen_mtp_spec_config())
    )
    budget = proposer.cache_budget
    budget.limit_bytes = 64

    def allocate():
        budget.charge(16)
        return [SimpleNamespace(charged_bytes=16)]

    monkeypatch.setattr(proposer, "_make_cache", allocate)
    for req_id in ("r", "queued"):
        proposer._state_at(req_id, 4, prefill=False)
    step = _verify_ctx("r", 7, (), [8], 4, None)
    assert proposer.needs_target_hidden_states(
        step.decode_segments, has_final_prefill=False, num_speculative_tokens=1
    )
    assert not proposer.needs_target_hidden_states(
        step.decode_segments, has_final_prefill=False, num_speculative_tokens=0
    )
    assert proposer.propose(replace(step, num_speculative_tokens=0)) is None
    assert set(proposer._states) == {"queued"}
    assert budget.used_bytes == 16


def test_qwen4_pauses_and_retries_drafting_after_low_acceptance(monkeypatch):
    proposer = Qwen4MTPProposer(
        drafter=None, controller=SpeculativeDecodeController(qwen_mtp_spec_config())
    )
    budget = proposer.cache_budget
    budget.limit_bytes = 32
    budget.charge(16)
    monkeypatch.setattr(
        proposer, "_make_cache", lambda: [SimpleNamespace(charged_bytes=16)]
    )
    proposer._state_at("r", 4, prefill=False)
    drafts = DraftTokenIds(["r"], [[4, 5]])
    monkeypatch.setattr(QwenMTPProposer, "_propose", lambda self, ctx: drafts)

    def propose(generated, pending):
        ctx = _verify_ctx(
            "r",
            7,
            pending,
            [8],
            4 + generated,
            None,
            request_state=_request_state(generated_tokens=generated),
        )
        return proposer.propose(replace(ctx, num_speculative_tokens=2))

    for generated in range(1, 8):
        assert propose(generated, (4, 5)) is drafts
    assert propose(8, (4, 5)) is None
    assert budget.used_bytes == 0 and not proposer._states
    assert propose(71, ()) is None
    assert propose(72, ()) is drafts


def test_qwen4_draft_head_scores_full_vocab_when_recent_ids_leave_prefix(
    monkeypatch,
):
    from vllm_metal.v1 import qwen_mtp_proposer as mtp

    monkeypatch.setattr(mtp, "_QWEN4_VOCAB_SIZE", 128)
    monkeypatch.setattr(mtp, "_QWEN4_BASE_VOCAB_SIZE", 112)
    monkeypatch.setattr(mtp, "_QWEN4_DRAFT_VOCAB_PREFIX", 64)
    head = nn.Linear(512, 128, bias=False)
    head.weight = mx.zeros((128, 512), dtype=mx.bfloat16)
    head.weight[4, 0] = 1
    head.weight[90, 0] = 2
    head = head.to_quantized(group_size=64, bits=6)
    proposer = Qwen4MTPProposer(
        drafter=SimpleNamespace(_lm_head_fn=head),
        controller=SpeculativeDecodeController(qwen_mtp_spec_config()),
    )
    hidden = mx.ones((1, 512), dtype=mx.bfloat16)
    request = _request_state(generated_tokens=4)
    request.token_ids = [4] * 256
    ctx = replace(
        _verify_ctx("r", 4, (4, 5), [4], 256, None, request_state=request),
        num_speculative_tokens=2,
    )

    assert proposer._select_draft_tokens(ctx, ("r",))(hidden).tolist() == [4]
    request.token_ids.extend([90, 91, 92, 93])
    assert proposer._select_draft_tokens(ctx, ("r",))(hidden).tolist() == [90]


def test_partial_multilayer_allocation_releases_its_charge():
    proposer = _proposer(_drafter(layers=2), budget=256 * 2 * 16 * 4)
    ctx = _prefill_ctx("r", [1, 2], 0, mx.ones((2, HIDDEN)), 3)
    assert proposer.propose(ctx) is None
    assert proposer.cache_budget.denied_growths == 1
    assert proposer.cache_budget.peak_bytes == proposer.cache_budget.limit_bytes
    assert proposer.cache_budget.used_bytes == 0 and not proposer._states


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
            method="mtp",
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
