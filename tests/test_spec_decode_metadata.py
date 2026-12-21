# SPDX-License-Identifier: Apache-2.0
"""Tests for paged speculative decode metadata helpers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from math import log
from types import SimpleNamespace

import mlx.core as mx
import pytest
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import DraftTokenIds

from tests.stub_runner import qwen_mtp_spec_config
from vllm_metal.v1.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.proposer import PendingDraftIds
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
    bind_async_pairs,
    can_bind_async_pairs,
    greedy_pair_lengths,
    resolve_async_drafts,
)


def _state(token_ids: list[int], block_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(token_ids=token_ids, block_ids=[block_ids])


def _request_state(
    temperature: float = 0.0,
    *,
    max_tokens: int | None = 16,
    generated_tokens: int = 1,
    stop_token_ids: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_params=SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
        ),
        generated_tokens=generated_tokens,
    )


def _scheduler_output(
    *,
    scheduled_spec_decode_tokens: dict[str, list[int]],
    num_scheduled_tokens: dict[str, int] | None = None,
    num_invalid_spec_tokens: dict[str, int] | None = None,
) -> SchedulerOutput:
    num_scheduled = num_scheduled_tokens or {
        req_id: len(tokens) + 1
        for req_id, tokens in scheduled_spec_decode_tokens.items()
    }
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        num_invalid_spec_tokens=num_invalid_spec_tokens,
    )


def _gemma4_mtp_speculative_config() -> SimpleNamespace:
    return SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="gemma4_assistant",
                architectures=["Gemma4AssistantForCausalLM"],
            )
        ),
    )


def _logits(token_ids: list[int], vocab_size: int = 16) -> mx.array:
    rows = []
    for token_id in token_ids:
        row = [0.0] * vocab_size
        row[token_id] = 10.0
        rows.append(row)
    return mx.array([rows])


class TestPagedDecodeSegment:
    def test_freezes_single_row_decode_shape(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(9,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=7,
            block_ids=((11, 12),),
        )

        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.draft_token_ids == ()
        assert segment.draft_verification_rows == ()
        assert segment.bonus_row == 0

        with pytest.raises(FrozenInstanceError):
            segment.start_row = 1  # type: ignore[misc]


class TestBuildPagedDecodeSegments:
    def test_single_row_decode_matches_current_shape(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9], [41, 42]))],
            scheduled_spec_decode_tokens={},
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        segment = segments[0]
        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.start_row == 0
        assert segment.num_query_tokens == 1
        assert segment.draft_token_ids == ()
        assert segment.cache_start_pos == 7
        assert segment.block_ids == ((41, 42),)
        assert segment.draft_verification_rows == ()
        assert segment.bonus_row == 0

    def test_single_row_decode_uses_len_minus_one_fallback(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9, 17], [41, 42]))],
            scheduled_spec_decode_tokens=None,
            paged_request_seq_lens={},
        )

        assert segments[0].cache_start_pos == 2

    def test_draft_tokens_expand_the_row_span(self) -> None:
        class History(list[int]):
            def __iter__(self):
                raise AssertionError("decode must not scan the prompt")

        history = History([5, 9])
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state(history, [41, 42]))],
            scheduled_spec_decode_tokens={"r0": [23, 24]},
            paged_request_seq_lens={"r0": 7},
        )

        history[-1] = 11
        segment = segments[0]
        assert segment.input_token_ids == (9, 23, 24)
        assert segment.num_query_tokens == 3
        assert segment.draft_token_ids == (23, 24)
        assert segment.start_row == 0
        assert segment.draft_verification_rows == (0, 1)
        assert segment.bonus_row == 2

    def test_mixed_batch_uses_cumulative_start_rows(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [
                ("r0", _state([1, 2], [10])),
                ("r1", _state([3, 4, 5], [11])),
                ("r2", _state([6], [12])),
            ],
            scheduled_spec_decode_tokens={
                "r1": [21, 22],
                "r2": [31],
            },
            paged_request_seq_lens={"r0": 1, "r1": 2, "r2": 0},
        )

        assert [segment.start_row for segment in segments] == [0, 1, 4]
        assert [segment.num_query_tokens for segment in segments] == [1, 3, 2]
        assert segments[1].draft_verification_rows == (1, 2)
        assert segments[1].bonus_row == 3
        assert segments[2].draft_verification_rows == (4,)
        assert segments[2].bonus_row == 5

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"missing": [3]},
                paged_request_seq_lens={"r0": 1},
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"r0": [-1]},
                paged_request_seq_lens={"r0": 1},
            )


class TestAsyncNgramDraftSlots:
    def test_worker_compacts_slots_and_scheduler_keeps_reserved_width(self) -> None:
        slots = {"short": [-1, -1, -1], "wide": [-1, -1], "miss": [-1]}
        scheduler_output = _scheduler_output(scheduled_spec_decode_tokens=slots)
        scheduler_output.scheduled_cached_reqs.req_ids = list(slots)

        prepared = resolve_async_drafts(
            scheduler_output, DraftTokenIds(["wide", "short"], [[8, 9, 10], [6]])
        )

        assert prepared.scheduled_spec_decode_tokens == {"short": [6], "wide": [8, 9]}
        assert prepared.num_scheduled_tokens == {"short": 2, "wide": 3, "miss": 1}
        assert prepared.total_num_scheduled_tokens == 6
        assert prepared.num_invalid_spec_tokens is None
        assert scheduler_output.scheduled_spec_decode_tokens == {
            "short": [-1, -1, -1],
            "wide": [-1, -1],
            "miss": [-1],
        }
        assert scheduler_output.num_scheduled_tokens == {
            "short": 4,
            "wide": 3,
            "miss": 2,
        }
        assert scheduler_output.total_num_scheduled_tokens == 9
        assert scheduler_output.num_invalid_spec_tokens == {"short": 2, "miss": 1}

    @pytest.mark.parametrize("lifecycle", ["new", "cancelled", "preempted"])
    def test_does_not_verify_a_draft_from_an_old_request_state(self, lifecycle) -> None:
        scheduler_output = _scheduler_output(scheduled_spec_decode_tokens={"r0": [-1]})
        if lifecycle != "new":
            scheduler_output.scheduled_cached_reqs.req_ids = ["r0"]
        if lifecycle == "cancelled":
            scheduler_output.finished_req_ids = {"r0"}
        elif lifecycle == "preempted":
            scheduler_output.preempted_req_ids = {"r0"}

        prepared = resolve_async_drafts(scheduler_output, DraftTokenIds(["r0"], [[8]]))

        assert prepared.scheduled_spec_decode_tokens == {}
        assert prepared.num_scheduled_tokens == {"r0": 1}
        assert scheduler_output.num_invalid_spec_tokens == {"r0": 1}


class TestSpecDecodePolicy:
    def test_async_pairs_preserve_device_and_host_order(self):
        slots = {"b": [0], "a": [0]}
        reserved = _scheduler_output(
            scheduled_spec_decode_tokens={"b": [-1] * 3, "a": [-1]}
        )
        reserved.scheduled_cached_reqs.req_ids = ["b", "a"]
        assert can_bind_async_pairs(reserved, ("b", "a"))
        schedule = resolve_async_drafts(reserved, DraftTokenIds(["b", "a"], [[0], [0]]))
        assert reserved.num_invalid_spec_tokens == {"b": 2}
        assert reserved.total_num_scheduled_tokens == 6
        assert schedule.total_num_scheduled_tokens == 4
        assert not can_bind_async_pairs(schedule, ("b", "a"))
        segments = SpeculativeDecodeController().build_decode_segments(
            [("b", _state([8], [2])), ("a", _state([9], [5]))], slots, {}
        )
        vector = mx.array([17, 0], dtype=mx.uint32)
        drafts = PendingDraftIds({"b": vector[:1], "a": vector[1:]}, packed=vector)
        inputs, bound, local = bind_async_pairs(drafts, segments, schedule)
        assert inputs.tolist() == [[8, 17, 9, 0]]
        assert [s.input_token_ids for s in bound] == [(8, 17), (9, 0)]
        assert [s.draft_token_ids for s in bound] == [(17,), (0,)]
        assert local.scheduled_spec_decode_tokens == {"b": [17], "a": [0]}
        assert schedule.scheduled_spec_decode_tokens == {"b": [0], "a": [0]}
        with pytest.raises(RuntimeError, match="Invalid resident MTP layout"):
            bind_async_pairs(drafts, segments[::-1], schedule)

    def test_async_window_binds_both_drafts_of_each_request(self):
        reserved = _scheduler_output(
            scheduled_spec_decode_tokens={"b": [-1, -1], "a": [-1, -1]}
        )
        reserved.scheduled_cached_reqs.req_ids = ["b", "a"]
        assert can_bind_async_pairs(reserved, ("b", "a"))
        schedule = resolve_async_drafts(
            reserved, DraftTokenIds(["b", "a"], [[0, 0], [0, 0]])
        )
        segments = SpeculativeDecodeController().build_decode_segments(
            [("b", _state([8], [2])), ("a", _state([9], [5]))],
            {"b": [0, 0], "a": [0, 0]},
            {},
        )
        vector = mx.array([17, 18, 0, 1], dtype=mx.uint32)
        drafts = PendingDraftIds({"b": vector[:2], "a": vector[2:]}, packed=vector)
        assert drafts.width == 2
        resolved = drafts.resolve()
        assert resolved.req_ids == ["b", "a"]
        assert resolved.draft_token_ids == [[17, 18], [0, 1]]
        inputs, bound, local = bind_async_pairs(drafts, segments, schedule)
        assert inputs.tolist() == [[8, 17, 18, 9, 0, 1]]
        assert [s.input_token_ids for s in bound] == [(8, 17, 18), (9, 0, 1)]
        assert [s.draft_token_ids for s in bound] == [(17, 18), (0, 1)]
        assert local.scheduled_spec_decode_tokens == {"b": [17, 18], "a": [0, 1]}
        # Every request must carry as many rows as the vector holds drafts for it.
        narrow = replace(
            segments[1],
            num_query_tokens=2,
            draft_token_ids=(0,),
            input_token_ids=(9, 0),
        )
        for mismatch in ((segments[0], narrow), segments[:1]):
            with pytest.raises(RuntimeError, match="Invalid resident MTP layout"):
                bind_async_pairs(drafts, mismatch, schedule)
        # Three drafts per request are more than a greedy window verifies.
        wide = mx.array([17, 18, 19, 0, 1, 2], dtype=mx.uint32)
        three = SpeculativeDecodeController().build_decode_segments(
            [("b", _state([8], [2])), ("a", _state([9], [5]))],
            {"b": [0, 0, 0], "a": [0, 0, 0]},
            {},
        )
        drafts3 = PendingDraftIds({"b": wide[:3], "a": wide[3:]}, packed=wide)
        assert drafts3.width == 3
        with pytest.raises(RuntimeError, match="Invalid resident MTP layout"):
            bind_async_pairs(drafts3, three, schedule)
        # A vector that cannot be split evenly over its requests is not a layout.
        ragged = mx.array([17, 18, 0, 1, 2], dtype=mx.uint32)
        uneven = PendingDraftIds({"b": ragged[:2], "a": ragged[2:4]}, packed=ragged)
        assert uneven.width == 2
        with pytest.raises(RuntimeError, match="Invalid resident MTP layout"):
            bind_async_pairs(uneven, segments, schedule)
        unpacked = PendingDraftIds({"b": vector[:2]})
        assert unpacked.width == 0
        assert unpacked.resolve().draft_token_ids == [[17, 18]]

    def test_async_qwen4_worker_resolves_hybrid_draft(self):
        config = qwen_mtp_spec_config(qwen4=True)
        config.num_speculative_tokens = 127
        controller = SpeculativeDecodeController(
            config, use_async_scheduling=True, max_num_seqs=4
        )
        raw = _scheduler_output(scheduled_spec_decode_tokens={"r0": [-1] * 127})
        raw.scheduled_cached_reqs.req_ids = ["r0"]
        assert controller.worker_drafts
        resolved = resolve_async_drafts(raw, DraftTokenIds(["r0"], [[6, 7, 8]]))
        controller.validate_supported(
            resolved,
            [("r0", _request_state())],
            is_hybrid=True,
            hybrid_family="gdn",
            use_async_scheduling=True,
            speculative_config=config,
        )
        assert resolved.scheduled_spec_decode_tokens == {"r0": [6, 7, 8]}
        assert resolved.num_scheduled_tokens == {"r0": 4}
        assert raw.num_scheduled_tokens == {"r0": 128}
        assert raw.num_invalid_spec_tokens == {"r0": 124}

    def test_async_ngram_accepts_only_plain_greedy_drafts(self) -> None:
        config = SimpleNamespace(method="ngram")
        controller = SpeculativeDecodeController(config, use_async_scheduling=True)
        greedy = _request_state()
        controller.validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [6, 7]}),
            [("r0", greedy)],
            is_hybrid=False,
            use_async_scheduling=True,
            speculative_config=config,
        )
        assert controller.can_draft(greedy, [5])
        assert not controller.can_draft(_request_state(temperature=0.7), [5])
        greedy.sampling_params.structured_outputs = StructuredOutputsParams(
            choice=["one"]
        )
        assert SpeculativeDecodeController(config).can_draft(greedy, [5])
        assert not controller.can_draft(greedy, [5])

    @pytest.mark.parametrize(
        "generated,max_tokens,eligible",
        [(1, 1, False), (4, 4, False), (4, 2, False), (1, 2, True), (32, None, True)],
    )
    def test_output_budget_controls_draft_eligibility(
        self, generated, max_tokens, eligible
    ) -> None:
        state = _request_state(generated_tokens=generated, max_tokens=max_tokens)
        assert SpeculativeDecodeController().can_draft(state, [1]) is eligible

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=0.0, logit_bias={1: 5.0}),
            SamplingParams(temperature=0.0, min_tokens=2),
        ],
        ids=["logit-bias", "min-tokens"],
    )
    def test_logits_processor_controls_are_not_drafted(
        self, params: SamplingParams
    ) -> None:
        state = SimpleNamespace(sampling_params=params, generated_tokens=1)
        assert not SpeculativeDecodeController().can_draft(state, [1])

    def test_min_tokens_request_is_drafted_once_reached(self) -> None:
        params = SamplingParams(temperature=0.0, min_tokens=2)
        controller = SpeculativeDecodeController()
        pending = SimpleNamespace(sampling_params=params, generated_tokens=1)
        reached = SimpleNamespace(sampling_params=params, generated_tokens=2)
        assert not controller.can_draft(pending, [1])
        assert controller.can_draft(reached, [1])

    @pytest.mark.parametrize(
        "sampled,ignore_eos,stop_tokens,eligible",
        [
            ([2], False, [], False),
            ([2, 8], False, [], False),
            ([2, 8], True, [], True),
            ([2, 8], True, [2], False),
            ([7, 8], True, [7], False),
            ([8], False, [7], True),
        ],
        ids=[
            "eos",
            "eos-before-bonus",
            "ignored-eos",
            "ignored-eos-as-explicit-stop",
            "stop-before-bonus",
            "nonterminal",
        ],
    )
    def test_eos_and_stop_tokens_control_draft_eligibility(
        self, sampled, ignore_eos, stop_tokens, eligible
    ) -> None:
        state = _request_state()
        state.sampling_params = SamplingParams(
            temperature=0, ignore_eos=ignore_eos, stop_token_ids=stop_tokens
        )
        state.sampling_params.update_from_generation_config({}, eos_token_id=2)
        assert SpeculativeDecodeController().can_draft(state, sampled) is eligible

    @pytest.mark.parametrize(
        "token_id,eligible", [(2, False), (8, True)], ids=["eos", "live"]
    )
    def test_prefill_eligibility_uses_current_token(self, token_id, eligible) -> None:
        state = _request_state()
        state.sampling_params.update_from_generation_config({}, eos_token_id=2)
        result = SpeculativeDecodeController().draft_eligible_requests(
            decode_reqs=[],
            decode_token_ids=[],
            prefill_reqs=[SimpleNamespace(req_id="r0")],
            prefill_token_ids=[token_id],
            prefill_result_modes=["final"],
            request_states={"r0": state},
        )
        assert result == ([("r0", state)] if eligible else [])

    def test_empty_scheduled_tokens_are_supported(self) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={}),
            (),
            is_hybrid=True,
        )

    def test_gemma4_mtp_rejects_async_scheduling(self) -> None:
        with pytest.raises(NotImplementedError, match="no-async-scheduling"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={}),
                (),
                is_hybrid=False,
                use_async_scheduling=True,
                speculative_config=_gemma4_mtp_speculative_config(),
            )

    def test_hybrid_scheduled_tokens_are_accepted(self) -> None:
        # Hybrid GDN targets verify n-gram drafts through packed decode spans
        # with a post-verify state fixup (gdn_spec), so the handoff validates.
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
            [("r0", _request_state())],
            is_hybrid=True,
            speculative_config=SimpleNamespace(method="ngram"),
            hybrid_family="gdn",
        )

    def test_hybrid_rejects_non_gdn_state_family(self) -> None:
        # The verify-span staging and acceptance rollback live in the GDN
        # state wrapper only; other hybrid families have no rollback.
        with pytest.raises(NotImplementedError, match="GDN state family only"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
                hybrid_family="mamba2",
            )

    def test_hybrid_accepts_qwen_mtp_speculator(self) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
            [("r0", _request_state())],
            is_hybrid=True,
            speculative_config=SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="qwen3_5_mtp")
                ),
            ),
        )

    def test_hybrid_rejects_non_ngram_speculator(self) -> None:
        with pytest.raises(
            NotImplementedError, match="ngram method and native Qwen MTP"
        ):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="draft_model"),
            )

    def test_hybrid_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
            )

    def test_hybrid_rejects_scheduler_invalid_spec_tokens(self) -> None:
        with pytest.raises(NotImplementedError, match="scheduler-invalid"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(
                    scheduled_spec_decode_tokens={"r0": [-1]},
                    num_invalid_spec_tokens={"r0": 1},
                ),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_scheduler_invalid_spec_tokens(self) -> None:
        with pytest.raises(NotImplementedError, match="scheduler-invalid"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(
                    scheduled_spec_decode_tokens={"r0": [-1]},
                    num_invalid_spec_tokens={"r0": 1},
                ),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": [1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_empty_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": []}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_mismatched_scheduler_token_accounting(self) -> None:
        with pytest.raises(ValueError, match="inconsistent token accounting"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(
                    scheduled_spec_decode_tokens={"r0": [1, 2]},
                    num_scheduled_tokens={"r0": 2},
                ),
                [("r0", _request_state())],
                is_hybrid=False,
            )


class TestGemma4MTPDraftSeeds:
    @pytest.mark.parametrize("skip_reason", ["sampled", "output_budget", "stop_token"])
    def test_decode_seeds_use_last_accepted_target_row(self, skip_reason) -> None:
        seeds = SpeculativeDecodeController().build_gemma4_mtp_draft_seeds(
            decode_reqs=[
                ("r0", _request_state()),
                (
                    "r1",
                    _request_state(
                        temperature=0.7 if skip_reason == "sampled" else 0.0,
                        max_tokens=1 if skip_reason == "output_budget" else 16,
                        stop_token_ids=[9] if skip_reason == "stop_token" else None,
                    ),
                ),
            ],
            decode_segments=[
                PagedDecodeSegment(
                    req_id="r0",
                    input_token_ids=(5, 6),
                    start_row=0,
                    num_query_tokens=2,
                    draft_token_ids=(6,),
                    cache_start_pos=4,
                    block_ids=((1,),),
                ),
                PagedDecodeSegment(
                    req_id="r1",
                    input_token_ids=(7,),
                    start_row=2,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=9,
                    block_ids=((2,),),
                ),
            ],
            decode_token_ids=[[6, 8], [9]],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={},
            cu_seqlens=[0, 2, 3],
            num_decode_segments=2,
        )

        assert seeds == (
            Gemma4MTPDraftSeed(
                req_id="r0",
                token_id=8,
                target_hidden_row=1,
                target_position=5,
                block_ids=((1,),),
            ),
        )

    @pytest.mark.parametrize(
        "skip_reason", ["intermediate", "output_budget", "stop_token"]
    )
    def test_prefill_seeds_skip_ineligible_rows(self, skip_reason) -> None:
        final_prefill = SimpleNamespace(
            req_id="p0",
            token_ids=[1, 2, 3],
            block_ids=[[4]],
            start_pos=10,
        )
        intermediate_prefill = SimpleNamespace(
            req_id="p1",
            token_ids=[4, 5],
            block_ids=[[5]],
            start_pos=20,
        )

        seeds = SpeculativeDecodeController().build_gemma4_mtp_draft_seeds(
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[final_prefill, intermediate_prefill],
            prefill_token_ids=[11, 12],
            prefill_result_modes=[
                "final",
                "intermediate" if skip_reason == "intermediate" else "final",
            ],
            request_states={
                "p0": _request_state(),
                "p1": _request_state(
                    max_tokens=1 if skip_reason == "output_budget" else 16,
                    stop_token_ids=[12] if skip_reason == "stop_token" else None,
                ),
            },
            cu_seqlens=[0, 3, 5],
            num_decode_segments=0,
        )

        assert seeds == (
            Gemma4MTPDraftSeed(
                req_id="p0",
                token_id=11,
                target_hidden_row=2,
                target_position=12,
                block_ids=((4,),),
            ),
        )


@pytest.mark.parametrize("mode", ["per_row", "common_prefix"])
@pytest.mark.parametrize(
    "peers,second,stop,per_row,common_prefix",
    [
        (2, 1, None, [[0, 2], [1, 2]], [[0, 2], [1, 2]]),
        (2, 0, None, [[0, 2], [0]], [[0], [0]]),
        (3, 1, None, [[0, 2], [1, 2]], [[0], [1]]),
        (2, 1, "eos", [[0, 2], [1]], [[0], [1]]),
        (2, 1, "stop", [[0, 2], [1]], [[0], [1]]),
        (2, 1, "ignore", [[0, 2], [1, 2]], [[0, 2], [1, 2]]),
        (2, 1, "budget", [[0, 2], [1]], [[0], [1]]),
    ],
)
def test_qwen4_commit_keeps_verified_logprobs_in_step(
    monkeypatch, mode, peers, second, stop, per_row, common_prefix
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", mode)
    controller = SpeculativeDecodeController(qwen_mtp_spec_config(qwen4=True))
    state = SimpleNamespace(
        sampling_params=SamplingParams(temperature=0.0, logprobs=0), generated_tokens=1
    )
    peer = SimpleNamespace(
        sampling_params=SamplingParams(
            temperature=0.0,
            logprobs=0,
            max_tokens=2 if stop == "budget" else 16,
            ignore_eos=stop == "ignore",
            stop_token_ids=[1] if stop == "stop" else None,
        ),
        generated_tokens=1,
    )
    if stop in ("eos", "ignore"):
        peer.sampling_params.update_from_generation_config({}, eos_token_id=1)
    requests = [("a", state), ("b", peer)]
    segments = [
        PagedDecodeSegment(rid, (0, i), 2 * i, 2, (i,), 1, ((0,),))
        for i, (rid, _) in enumerate(requests)
    ]
    logits = mx.eye(3)[mx.array([0, 2, second, 2])] * mx.arange(1, 5)[:, None]
    tokens, scores = controller.verify(
        logits[None],
        requests,
        segments,
        sampler=Sampler(),
        vocab_size=3,
        next_native_rng_key=None,
        batch_decode_count=peers,
    )
    assert tokens == (per_row if mode == "per_row" else common_prefix)
    for index, ids in enumerate(tokens):
        assert scores[index].logprob_token_ids[:, 0].tolist() == ids
        for j, token in enumerate(ids):
            row = logits[segments[index].start_row + j]
            expected = (row[token] - mx.logsumexp(row)).item()
            assert scores[index].logprobs[j, 0] == pytest.approx(expected, abs=1e-6)


class TestVerifySampledQwen:
    def test_seeded_copy_uses_only_forced_prefix_before_target_correction(self):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = "probabilistic"
        spec.num_speculative_tokens = 2
        controller = SpeculativeDecodeController(spec, use_async_scheduling=True)
        sampler = controller.draft_sampler
        assert sampler is not None
        state = _request_state(temperature=1.0)
        state.sampling_params = SamplingParams(temperature=1, seed=7, top_p=0.9)
        state.token_ids, state.prompt_len, state.generator = [0, 1], 1, None
        requests = [("a", state)]
        segments = [PagedDecodeSegment("a", (1, 0, 0), 0, 3, (0, 0), 1, ((0,),))]
        logits = mx.log(mx.array([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]))
        sampler.record_copy("a", 1, (0, 1))
        with pytest.raises(RuntimeError, match="stale"):
            controller.verify(
                logits,
                requests,
                segments,
                sampler=Sampler(),
                vocab_size=2,
                next_native_rng_key=None,
            )
        sampler.discard("a")
        sampler.record_copy("a", 1, (0, 0))
        rows, _ = controller.verify(
            logits,
            requests,
            segments,
            sampler=Sampler(),
            vocab_size=2,
            next_native_rng_key=None,
        )
        assert rows == [[0, 1]]

    def test_engine_pair_keys_follow_compacted_random_rows(self):
        from vllm_metal.v1.model_runner import MetalModelRunner
        from vllm_metal.v1.sampling_batch import SamplingBatch, native_sampling_key
        from vllm_metal.v1.spec_decode import pair_bonus_drafts

        params = [
            SamplingParams(temperature=t, seed=seed, top_p=p)
            for t, seed, p in [
                (0, None, 1),
                (1, None, 0.9),
                (1, 7, 0.9),
                (1, None, 0.9),
            ]
        ]
        requests = [
            (
                str(i),
                SimpleNamespace(
                    sampling_params=sp,
                    generated_tokens=1,
                    token_ids=[0, 0],
                    prompt_len=1,
                    generator=None,
                ),
            )
            for i, sp in enumerate(params)
        ]
        runner = SimpleNamespace(_native_sampling_step=11)
        logits = mx.random.normal((8, 64), key=mx.random.key(13))
        # Compare against the sequential verifier with the same keys,
        # including a stop, a seeded peer and an unused unseeded bonus.
        ctrl = SpeculativeDecodeController(
            qwen_mtp_spec_config(qwen4=True), max_num_seqs=4
        )
        runner._spec_decode_controller = ctrl
        for finish in (False, True):
            step = runner._native_sampling_step
            # Include a rejected first row. In the second round its greedy
            # replacement does not occupy a random lane.
            params[0] = SamplingParams(
                temperature=0 if finish else 1, seed=6, top_p=0.9
            )
            requests[0][1].sampling_params = params[0]
            params[1].max_tokens = 2
            params[3].max_tokens = 2 if finish else 3
            keys = [
                native_sampling_key(19, step + d, domain="engine") for d in range(2)
            ]
            start = int(finish)
            first = SamplingBatch._draw_native_random(
                logits[2 * start :: 2],
                params[start:],
                [1] * (4 - start),
                iter(keys).__next__,
            ).token_ids.tolist()
            if finish:
                first.insert(0, 0)
            else:
                first[0] = (first[0] + 1) % 64
            segs = [
                PagedDecodeSegment(str(i), (0, d), 2 * i, 2, (d,), 1, ((0,),))
                for i, d in enumerate(first)
            ]
            ref, _ = ctrl.verify(
                logits[None],
                requests,
                segs,
                sampler=Sampler(),
                vocab_size=64,
                next_native_rng_key=iter(keys).__next__,
            )
            draws = SamplingBatch.pair_tokens(
                logits,
                [r for _, r in requests],
                engine_rng=(19, step),
                bonus_drafts=pair_bonus_drafts(requests, segs),
            )
            state = SimpleNamespace(
                decode_reqs=requests, decode_segments=segs, greedy_verification=draws
            )
            actual, _, _ = MetalModelRunner._draw_paged_samples(
                runner, state, logits[None], None
            )
            assert actual == ref
            assert runner._native_sampling_step == step + (1 if finish else 2)

    def test_probability_pair_commits_correction_or_bonus_once(self):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = "probabilistic"
        controller = SpeculativeDecodeController(spec)
        sampler = controller.draft_sampler
        assert sampler is not None
        requests = [
            (
                str(i),
                SimpleNamespace(
                    sampling_params=SamplingParams(temperature=1, seed=seed),
                    generated_tokens=1,
                    token_ids=[1, 0],
                    prompt_len=1,
                    generator=None,
                ),
            )
            for i, seed in enumerate([None, 7, None])
        ]
        q = mx.log(mx.array([[1.0, 0.0, 0.0]] * 3))
        drafts = sampler.propose(q, requests, 0).tolist()
        segments = [
            PagedDecodeSegment(str(i), (0, t), 2 * i, 2, (t,), 1, ((0,),))
            for i, t in enumerate(drafts)
        ]
        x, y, z = mx.eye(3)
        requests[1][1].sampling_params.top_p = 0.8
        logits = mx.log(mx.stack([y, z, x, y, x, z]))[None]
        rows, scores = controller.verify(
            logits,
            requests,
            segments,
            sampler=Sampler(),
            vocab_size=3,
            next_native_rng_key=None,
        )
        assert rows == [[1], [0, 1], [0, 2]]
        assert not scores and all(not sampler.roots(rid) for rid, _ in requests)
        # Two unseeded proposals, two decisions, only one unseeded bonus.
        assert sampler._counter == 5

    def test_pair_correction_preserves_target_outside_draft_shortlist(self):
        from vllm_metal.v1.qwen_mtp_sampling import QwenDraftSampler

        sampler = QwenDraftSampler(19)
        requests = [("a", _request_state(1)), ("b", _request_state(1))]
        for _, state in requests:
            state.sampling_params.top_p = 0.9
        # Token 1 is absent from q. Rejection must restore its mass.
        ids = mx.array([[2, 0], [0, 2]])
        tokens, probs = sampler.propose_after_pairs(
            mx.log(mx.array([[1.0, 0.0], [1.0, 0.0]])),
            ids,
            requests,
            mx.array([0, 1]),
            3,
        )
        assert tokens.tolist() == [2, 0]
        assert probs.tolist() == [[0, 0, 1], [1, 0, 0]]
        segments = []
        for i, (rid, state) in enumerate(requests):
            sampler.retain_pair(rid, state.generated_tokens, tokens[i], probs[i])
            token = 2 if i == 0 else 0
            segments.append(
                PagedDecodeSegment(rid, (0, token), 2 * i, 2, (token,), 1, ((0,),))
            )
        x, y, z = mx.eye(3)
        # The first acceptance coin exceeds p[2]/q[2] = 0.5.
        # Both tokens survive top-p, only token 1 has positive residual.
        logits = mx.log(mx.stack([(y + z) / 2, z, x, y]))
        assert sampler.verify_on_device(logits, requests, segments).tolist() == [
            1,
            2,
            0,
            1,
        ]
        # Reject a mismatched handoff before using the output.
        segments[0] = PagedDecodeSegment("a", (0, 0), 0, 2, (0,), 1, ((0,),))
        assert sampler.verify_on_device(logits, requests, segments).tolist()[:2] == [
            -1,
            -1,
        ]

    def test_probabilistic_qwen_keeps_target_mass_and_scores(self):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = "probabilistic"
        controller = SpeculativeDecodeController(spec, engine_seed=73)
        sampler = controller.draft_sampler
        assert sampler is not None
        n = 512
        state = SimpleNamespace(
            sampling_params=SamplingParams(temperature=1.0, logprobs=0),
            generated_tokens=1,
            token_ids=[1, 0],
            prompt_len=1,
            generator=None,
        )
        requests = [(str(i), state) for i in range(n)]
        p = [0.25, 0.55, 0.2]
        q = [0.65, 0.25, 0.1]
        proposed = sampler.propose(
            mx.tile(mx.log(mx.array(q)), (n, 1)), requests, 0
        ).tolist()
        segments = [
            PagedDecodeSegment(str(i), (0, token), 2 * i, 2, (token,), 1, ((0,),))
            for i, token in enumerate(proposed)
        ]
        # The last column is padding. After acceptance the bonus is always 2.
        logits = mx.tile(mx.log(mx.array([[*p, 99.0], [0.0, 0.0, 1.0, 99.0]])), (n, 1))
        rows, scores = controller.verify(
            logits[None],
            requests,
            segments,
            sampler=Sampler(),
            vocab_size=3,
            next_native_rng_key=None,
        )
        for i, row in enumerate(rows):
            assert not sampler.roots(str(i))
            if len(row) == 2:
                assert row == [proposed[i], 2]
            else:
                assert proposed[i] == 0 and row[0] in (1, 2)
            assert scores[i].logprobs[0, 0] == pytest.approx(log(p[row[0]]))
        for token in range(3):
            assert proposed.count(token) / n == pytest.approx(q[token], abs=0.07)
            assert sum(row[0] == token for row in rows) / n == pytest.approx(
                p[token], abs=0.07
            )
        assert sum(len(row) == 2 for row in rows) / n == pytest.approx(0.60, abs=0.07)

    @pytest.mark.parametrize("mode", ["raw_logprobs", "processed_logprobs"])
    def test_probabilistic_mixed_rows_and_clipped_depth(self, mode):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = "probabilistic"
        controller = SpeculativeDecodeController(spec, max_num_seqs=4)
        sampler = controller.draft_sampler
        assert sampler is not None

        def state(temperature, **kw):
            return SimpleNamespace(
                sampling_params=SamplingParams(
                    temperature=temperature, logprobs=0, **kw
                ),
                generated_tokens=1,
                token_ids=[0, 2],
                prompt_len=1,
                generator=None,
            )

        requests = [
            ("a", state(0.7, seed=123, top_k=1)),
            ("b", state(0.0)),
            ("c", state(0.9, top_p=0.5, seed=5)),
            ("d", state(0.6, seed=9, stop_token_ids=[0])),
        ]
        draft_logits = mx.log(mx.array([[1.0, 0.0, 0.0]] * 4))
        assert sampler.propose(draft_logits, requests, 0).tolist() == [0] * 4
        assert sampler.propose(draft_logits, requests, 1).tolist() == [0] * 4
        assert not sampler.roots("b")
        # Exercise a clipped model distribution and a clipped suffix
        # alongside full proposals without doubling this matrix.
        if mode == "processed_logprobs":
            sampler.discard("c")
            sampler.record_copy("c", 1, (0, 1))
        segments = []
        cursor = 0
        for rid, _ in requests:
            ids = (0,) if rid == "c" else (0, 0)
            segments.append(
                PagedDecodeSegment(
                    rid, (2, *ids), cursor, len(ids) + 1, ids, 1, ((0,),)
                )
            )
            cursor += len(ids) + 1
        logits = mx.log(
            mx.array(
                [
                    [0.8, 0.1, 0.1],
                    [0.1, 0.8, 0.1],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.8, 0.1, 0.1],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                ]
            )
        )
        rows, scores = controller.verify(
            logits[None],
            requests,
            segments,
            sampler=Sampler(logprobs_mode=mode),
            vocab_size=3,
            next_native_rng_key=None,
        )
        assert rows == [[0, 1], [0, 0, 1], [0, 2], [0]]
        expected = 0 if mode == "processed_logprobs" else log(0.8)
        assert scores[0].logprobs[:, 0].tolist() == pytest.approx([expected, expected])
        assert scores[2].logprobs[:, 0].tolist() == pytest.approx([expected, 0])
        assert all(not sampler.roots(rid) for rid, _ in requests)
        assert not sampler.is_copy("c")

    @pytest.mark.parametrize("error", ["position", "token", "missing"])
    def test_probabilistic_rejects_unmatched_draft_state(self, error):
        spec = qwen_mtp_spec_config(qwen4=True)
        spec.draft_sample_method = "probabilistic"
        controller = SpeculativeDecodeController(spec)
        sampler = controller.draft_sampler
        state = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0.5, seed=7),
            generated_tokens=1,
            token_ids=[0, 1],
            prompt_len=1,
            generator=None,
        )
        requests = [("r", state)]
        if error != "missing":
            sampler.propose(mx.log(mx.array([[1.0, 0.0]])), requests, 0)
        if error == "position":
            state.generated_tokens += 1
        d = int(error == "token")
        segment = PagedDecodeSegment("r", (1, d), 0, 2, (d,), 1, ((0,),))
        with pytest.raises(RuntimeError, match="stale|differs"):
            controller.verify(
                mx.ones((1, 2, 2)),
                requests,
                [segment],
                sampler=Sampler(),
                vocab_size=2,
                next_native_rng_key=None,
            )

    @pytest.mark.parametrize("mode", ["per_row", "common_prefix"])
    @pytest.mark.parametrize(
        "event",
        [
            "all",
            "sampled",
            "greedy",
            "plain",
            "no_draft",
            "stop",
            "eos",
            "budget",
            "greedy_budget",
        ],
    )
    def test_qwen4_sampled_commits_and_draws(self, monkeypatch, mode, event):
        monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", mode)
        controller = SpeculativeDecodeController(
            qwen_mtp_spec_config(qwen4=True), max_num_seqs=4
        )
        # Two sampled rows around a greedy peer. An optional fourth peer
        # has no draft. Make all target draws deterministic with top-k=1.
        requests = []
        segments = []
        for i, temperature in enumerate((0.7, 0.0, 0.8)):
            rid = str(i)
            params = SamplingParams(
                temperature=temperature,
                top_k=1,
                logprobs=0,
                stop_token_ids=[2] if i == 2 and event == "stop" else None,
                max_tokens=2
                if (i == 2 and event == "budget")
                or (i == 1 and event == "greedy_budget")
                else 16,
            )
            if event == "eos" and i == 2:
                params.update_from_generation_config({}, eos_token_id=2)
            state = SimpleNamespace(
                sampling_params=params,
                generated_tokens=1,
                token_ids=[1, 0],
                prompt_len=1,
                generator=None,
            )
            requests.append((rid, state))
            drafts = () if i == 2 and event == "no_draft" else (i,)
            segments.append(
                PagedDecodeSegment(
                    rid, (0, *drafts), 2 * i, 1 + len(drafts), drafts, 1, ((0,),)
                )
            )
        targets = [
            0,
            3,
            0 if event == "greedy" else 1,
            3,
            0 if event == "sampled" else 2,
            3,
        ]
        draws = []

        def key():
            draws.append(len(draws))
            return mx.random.key(len(draws))

        tokens, scores = controller.verify(
            _logits(targets, 4),
            requests,
            segments,
            sampler=Sampler(),
            vocab_size=4,
            next_native_rng_key=key,
            batch_decode_count=4 if event == "plain" else 3,
        )
        expected = [[0, 3], [0] if event == "greedy" else [1, 3], [2, 3]]
        if event == "greedy_budget":
            expected[1] = [1]
        elif event in ("stop", "eos", "budget", "no_draft"):
            expected[2] = [2]
        elif event == "sampled":
            expected[2] = [0]
        if mode == "common_prefix" and event != "all":
            expected = [ids[:1] for ids in expected]
        assert tokens == expected
        assert len(draws) == len(expected[0])
        for i, ids in enumerate(expected):
            assert scores[i].logprob_token_ids[:, 0].tolist() == ids

    @pytest.mark.parametrize("qwen4", [False, True])
    def test_sampled_qwen_acceptance_correction_and_bonus_follow_target_mass(
        self, qwen4
    ):
        spec = qwen_mtp_spec_config(qwen4=qwen4)
        controller = SpeculativeDecodeController(spec)
        count = 512
        params = SamplingParams(temperature=1.0)
        state = SimpleNamespace(
            sampling_params=params,
            generated_tokens=1,
            token_ids=[1, 0],
            prompt_len=1,
            generator=None,
        )
        requests = [(str(i), state) for i in range(count)]
        segments = [
            PagedDecodeSegment(rid, (0, 0), 2 * i, 2, (0,), 1, ((0,),))
            for i, (rid, _) in enumerate(requests)
        ]
        # Token 0 is the draft. Rejections must preserve the relative mass of
        # both alternatives, and accepted requests draw from the bonus row.
        # The final column is outside the vocabulary.
        logits = mx.tile(
            mx.log(mx.array([[0.62, 0.26, 0.12, 100], [0.18, 0.24, 0.58, 100]])),
            (count, 1),
        )

        def verify():
            keys = iter([mx.random.key(17), mx.random.key(81)])
            return controller.verify(
                logits[None],
                requests,
                segments,
                sampler=Sampler(),
                vocab_size=3,
                next_native_rng_key=iter(keys).__next__,
            )

        tokens, scores = verify()
        assert not scores
        state.sampling_params = SamplingParams(temperature=1.0, logprobs=0)
        scored_tokens, scores = verify()
        assert scored_tokens == tokens
        probabilities = ((0.62, 0.26, 0.12), (0.18, 0.24, 0.58))
        for i, ids in enumerate(tokens):
            assert scores[i].logprob_token_ids[:, 0].tolist() == ids
            assert scores[i].logprobs[:, 0].tolist() == pytest.approx(
                [log(probabilities[j][token]) for j, token in enumerate(ids)]
            )
        assert all(row in ([1], [2], [0, 0], [0, 1], [0, 2]) for row in tokens)
        accepted = sum(len(row) == 2 for row in tokens)
        assert accepted / count == pytest.approx(0.62, abs=0.08)
        assert tokens.count([2]) / count == pytest.approx(0.12, abs=0.045)
        assert tokens.count([0, 0]) / accepted == pytest.approx(0.18, abs=0.075)
        assert tokens.count([0, 2]) / accepted == pytest.approx(0.58, abs=0.09)

    @pytest.mark.parametrize(
        ("overrides", "eligible"),
        [
            ({}, True),
            ({"seed": 73, "top_k": 7, "top_p": 0.9, "min_p": 0.02}, True),
            ({"temperature": 0.00001, "top_k": 1}, True),
            ({"logprobs": 0}, True),
            ({"logprobs": 5}, True),
            ({"logprobs": -1}, False),
            ({"logprobs": 5, "logprob_token_ids": [3]}, False),
            ({"logprob_token_ids": [3]}, False),
            ({"presence_penalty": 0.5}, False),
            ({"allowed_token_ids": [1, 2]}, False),
            ({"logit_bias": {2: 1.0}}, False),
            ({"min_tokens": 4}, False),
            (
                {"structured_outputs": StructuredOutputsParams(choice=["yes", "no"])},
                False,
            ),
        ],
    )
    @pytest.mark.parametrize("qwen4", [False, True])
    def test_only_plain_sampled_qwen_can_draft(self, qwen4, overrides, eligible):
        spec = qwen_mtp_spec_config(qwen4=qwen4)
        state = _request_state()
        state.sampling_params = SamplingParams(**({"temperature": 0.7} | overrides))
        assert SpeculativeDecodeController(spec).can_draft(state, [1]) is eligible
        for other in (None, _gemma4_mtp_speculative_config()):
            assert not SpeculativeDecodeController(other).can_draft(state, [1])


class TestVerifyGreedySpecDecode:
    def test_pair_lengths_clip_the_bonus_only_on_terminating_rows(self):
        states = [
            _request_state(),
            _request_state(stop_token_ids=[4]),
            _request_state(max_tokens=2),
            _request_state(),
        ]
        requests = [(str(i), r) for i, r in enumerate(states)]
        segments = [
            PagedDecodeSegment(rid, (3, 4), 2 * i, 2, (4,), 1, ((i,),))
            for i, (rid, _) in enumerate(requests)
        ]
        targets = mx.array([4, 5, 4, 5, 4, 5, 6, 4])
        assert greedy_pair_lengths(requests, segments, targets).tolist() == [2, 1, 1, 1]

    @pytest.mark.parametrize(
        "params",
        [
            {"temperature": 0.7},
            {"logprobs": 0},
            {"prompt_logprobs": 0},
            {"logprob_token_ids": [2, 3]},
            {"min_tokens": 2},
            {"structured_outputs": StructuredOutputsParams(choice=["yes", "no"])},
        ],
    )
    def test_qwen4_graph_acceptance_defers_to_sampler(self, params):
        spec = qwen_mtp_spec_config()
        spec.draft_model_config.hf_config.model_type = "qwen4_exp_mtp"
        controller = SpeculativeDecodeController(spec)
        state = _request_state()
        state.sampling_params = SamplingParams(**({"temperature": 0.0} | params))
        segment = PagedDecodeSegment("r", (6, 7), 0, 2, (7,), 1, ((0,),))
        assert (
            controller.prepare_qwen4_greedy(_logits([7, 8]), [("r", state)], [segment])
            is None
        )

    @pytest.mark.parametrize(
        ("overrides", "eligible"),
        [
            ({"logprobs": 0}, True),
            ({"logprobs": 5}, True),
            ({"logprobs": -1}, False),
            ({"logprobs": 2, "logprob_token_ids": [2, 3]}, False),
            ({"logprobs": 0, "repetition_penalty": 1.1}, False),
            (
                {
                    "logprobs": 1,
                    "structured_outputs": StructuredOutputsParams(choice=["yes", "no"]),
                },
                False,
            ),
        ],
    )
    def test_topk_output_logprobs_only_admit_plain_greedy_qwen(
        self, overrides, eligible
    ):
        spec = qwen_mtp_spec_config()
        state = _request_state()
        state.sampling_params = SamplingParams(**({"temperature": 0.0} | overrides))
        assert SpeculativeDecodeController(spec).can_draft(state, [1]) is eligible
        assert not SpeculativeDecodeController().can_draft(state, [1])

    def test_specific_token_logprobs_are_not_draft_eligible(self) -> None:
        state = SimpleNamespace(
            sampling_params=SamplingParams(
                temperature=0.0,
                logprob_token_ids=[0, 3],
            ),
            generated_tokens=1,
        )

        assert not SpeculativeDecodeController().can_draft(state, [1])

    def test_accepts_all_drafts_and_emits_bonus_token(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify_greedy(
            _logits([7, 8, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 8, 9]]

    def test_rejects_first_mismatched_draft_and_stops_before_bonus(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify_greedy(
            _logits([7, 5, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 5]]

    def test_rejects_non_greedy_sampling(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        with pytest.raises(NotImplementedError, match="greedy sampling"):
            SpeculativeDecodeController().verify_greedy(
                _logits([7, 9]),
                [("r0", _request_state(temperature=0.7))],
                (segment,),
            )


class TestSchedulerPaddedDrafts:
    """vLLM 0.25 pads a newly admitted decode request with placeholder drafts."""

    def test_padded_drafts_are_dropped(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {}

    @pytest.mark.parametrize(
        ("spec_tokens", "num_scheduled", "invalid_counts"),
        [
            ([7, 8], None, None),
            ([-1, -1], None, {"r0": 2}),
            ([-2, -2], None, None),
            ([-1, -1], {"r0": 5}, None),
        ],
        ids=[
            "real_drafts",
            "grammar_rejected",
            "foreign_sentinel",
            "mismatched_accounting",
        ],
    )
    def test_non_padding_handoffs_are_kept(
        self,
        spec_tokens: list[int],
        num_scheduled: dict[str, int] | None,
        invalid_counts: dict[str, int] | None,
    ) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": spec_tokens},
            num_scheduled_tokens=num_scheduled,
            num_invalid_spec_tokens=invalid_counts,
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {"r0": tuple(spec_tokens)}

    def test_padded_request_outside_decode_set_is_accepted(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"new": [-1, -1]},
        )

        SpeculativeDecodeController().validate_supported(
            scheduler_output,
            [],
            is_hybrid=False,
        )

    def test_padded_drafts_reach_build_decode_segments_as_zero_drafts(self) -> None:
        controller = SpeculativeDecodeController()
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )
        decode_reqs = [("r0", _state([5, 9], [41, 42]))]

        segments = controller.build_decode_segments(
            decode_reqs,
            controller.active_spec_decode_tokens(scheduler_output),
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        assert segments[0].num_query_tokens == 1
        assert segments[0].input_token_ids == (9,)
        assert segments[0].draft_token_ids == ()
        assert segments[0].bonus_row == 0
