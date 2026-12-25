# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import (
    CachedRequestData,
    SchedulerOutput,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

import vllm_metal.v1.model_runner as mr
from tests.stub_runner import (
    HybridRuntimeStub,
    admit_prefill_request,
    make_state_cache,
    make_stub_runner,
    qwen_mtp_spec_config,
)
from vllm_metal.attention.context import PLE_RESIDENT_HOST_MAX_TOKENS
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.proposer import Gemma4MTPProposer, PendingDraftIds
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier


class TestV1MetalModelRunnerSpecDecodeVerification:
    @staticmethod
    def _capture_forward(monkeypatch, runner, rows, *, hidden=True):
        captured = {}

        def prepare(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            captured.update(
                decode_info=decode_info,
                prefill_info=prefill_info,
                block_size=block_sizes[0],
                merge_verify_windows=merge_verify_windows,
            )

        def forward(input_ids, *, cache, collect_hidden_states, logits_indices=None):
            captured.update(
                input_ids=input_ids.tolist(),
                collect_hidden_states=collect_hidden_states,
                logits_indices=None
                if logits_indices is None
                else logits_indices.tolist(),
            )
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, rows, 16)),
                hidden_states=mx.ones((rows, 4)) if hidden else None,
            )

        monkeypatch.setattr(mr, "prepare_grouped", prepare)
        monkeypatch.setattr(runner, "_target_forward", forward)
        return captured

    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner(
            model_args={"vocab_size": 16},
            _paged_block_size=4,
        )

    def _make_state(
        self,
        token_ids: list[int],
        *,
        temperature: float = 0.0,
    ) -> mr.RequestState:
        return mr.RequestState(
            token_ids=token_ids,
            prompt_len=1,
            sampling_params=SamplingParams(temperature=temperature),
            generator=None,
            generated_tokens=len(token_ids) - 1,
        )

    def _make_logits(self, token_ids: list[int]) -> mx.array:
        rows = []
        for token_id in token_ids:
            row = [0.0] * 16
            row[token_id] = 10.0
            rows.append(row)
        return mx.array([rows])

    def _make_scheduler_output(
        self,
        num_scheduled_tokens: dict[str, int],
        scheduled_spec_decode_tokens: dict[str, list[int]],
        num_invalid_spec_tokens: dict[str, int] | None = None,
        num_spec_tokens_to_schedule: int = 1,
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_invalid_spec_tokens=num_invalid_spec_tokens,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
        )

    def _make_gemma4_mtp_config(self) -> SimpleNamespace:
        return SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend=None),
            speculative_config=SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        model_type="gemma4_assistant",
                        architectures=["Gemma4AssistantForCausalLM"],
                    )
                ),
            ),
        )

    def _make_grammar_output(
        self,
        req_ids: list[str],
        allowed_token_id: int,
    ) -> SimpleNamespace:
        return self._make_grammar_rows(
            req_ids,
            [allowed_token_id for _ in req_ids],
        )

    def _make_grammar_rows(
        self,
        req_ids: list[str],
        allowed_token_ids: list[int],
    ) -> SimpleNamespace:
        bitmask = np.zeros((len(allowed_token_ids), 1), dtype=np.int32)
        for row, allowed_token_id in enumerate(allowed_token_ids):
            bitmask[row, 0] = 1 << allowed_token_id
        return SimpleNamespace(
            structured_output_request_ids=req_ids,
            grammar_bitmask=bitmask,
        )

    def _install_paged_state(
        self,
        runner: mr.MetalModelRunner,
        decode_reqs: list[tuple[str, mr.RequestState]],
        decode_segments: tuple[mr.PagedDecodeSegment, ...],
        logits: mx.array,
        scheduler_output: SimpleNamespace,
        target_hidden_states: mx.array | None = None,
    ) -> None:
        batch = mr._ExecutionBatch()
        batch.paged_decode_reqs = decode_reqs
        runner._execute_model_state = mr._PagedForwardState(
            batch=batch,
            prefill_reqs=[],
            decode_reqs=decode_reqs,
            scheduler_output=scheduler_output,
            logits=logits,
            target_hidden_states=target_hidden_states,
            cu_seqlens=[
                0,
                *[s.start_row + s.num_query_tokens for s in decode_segments],
            ],
            # Decode-only batches need every row, so the logits layout matches
            # the packed one whether or not selection is available.
            logits_cu_seqlens=[
                0,
                *[s.start_row + s.num_query_tokens for s in decode_segments],
            ],
            decode_segments=decode_segments,
            num_decode_tokens=sum(s.num_query_tokens for s in decode_segments),
            mm_prefill_deltas={},
        )

    def test_start_paged_forward_includes_scheduled_drafts(self, monkeypatch) -> None:
        # Opt into window mode so the captured kwarg pins the full
        # flag -> merge_verify_windows -> prepare_grouped chain.
        monkeypatch.setenv("VLLM_METAL_SPEC_VERIFY_WINDOW", "1")
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_request_seq_lens["r0"] = 1

        captured = self._capture_forward(monkeypatch, runner, 3)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6, 7, 8]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == [([[0, 1]], 1, 3)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert captured["merge_verify_windows"] is True
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 3]

    def test_start_paged_forward_drops_scheduler_padded_drafts(
        self, monkeypatch
    ) -> None:
        """vLLM 0.25 pads a newly admitted decode request with placeholder drafts.

        The runner must hand ``build_decode_segments`` the filtered map, so the
        request gets a single query row instead of splicing ``-1`` into the
        embedding lookup.
        """
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_request_seq_lens["r0"] = 1

        captured = self._capture_forward(monkeypatch, runner, 1)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [-1, -1]},
        )

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_skips_hidden_states_without_drafts(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_request_seq_lens["r0"] = 1

        captured = self._capture_forward(monkeypatch, runner, 1, hidden=False)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["collect_hidden_states"] is False
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_applies_cow_before_step_context(
        self, monkeypatch
    ) -> None:
        runtime = Mock()
        runtime.needs_step_context.return_value = True
        runner = self._make_runner()
        runner._paged_attention_runtime = runtime
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_group_block_sizes = (4,)
        runner._paged_request_seq_lens["r0"] = 1
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda *args, **kwargs: mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 1, 16))
            ),
        )

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})
        scheduler_output.kv_cache_block_copies = [KVCacheBlockCopy(2, 6)]

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        runtime.copy_blocks.assert_called_once_with([(2, 6)])
        method_order = [call[0] for call in runtime.mock_calls]
        assert method_order.index("copy_blocks") < method_order.index(
            "populate_step_context"
        )

    def test_start_paged_forward_clears_context_on_gdn_slot_error(self) -> None:
        state_cache = make_state_cache(
            num_layers=1,
            max_seqs=1,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        backend = HybridRuntimeStub(state_cache)
        runner = make_stub_runner(
            tokenizer=object(),
            is_hybrid=True,
            _paged_attention_runtime=backend,
        )
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_group_block_sizes = (4,)
        runner._paged_scheduler_group_indices = (0,)
        scheduler_output = self._make_scheduler_output({"p0": 1, "p1": 1}, {})
        prefill_reqs = [
            mr.PrefillRequest(
                req_id="p0",
                token_ids=[5],
                sampling_params=SamplingParams(),
                block_ids=[[0]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            ),
            mr.PrefillRequest(
                req_id="p1",
                token_ids=[6],
                sampling_params=SamplingParams(),
                block_ids=[[1]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            ),
        ]

        mr.clear_context()
        with pytest.raises(RuntimeError, match="more slots than max_num_seqs"):
            runner._start_paged_forward(
                mr._ExecutionBatch(),
                prefill_reqs=prefill_reqs,
                decode_reqs=[],
                scheduler_output=scheduler_output,
            )

        assert mr.get_context() is None
        assert backend.state_manager.request_slots == {}

    def test_start_paged_forward_collects_hidden_states_for_gemma4_mtp(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_block_size = 4
        runner._paged_request_seq_lens["r0"] = 1

        captured = self._capture_forward(monkeypatch, runner, 1)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_collects_hidden_states_for_gemma4_mtp_prefill(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_block_size = 4

        captured = self._capture_forward(monkeypatch, runner, 2)

        scheduler_output = self._make_scheduler_output({"r0": 2}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="r0",
                    token_ids=[5, 6],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=2,
                    start_pos=0,
                    full_prompt_token_ids=None,
                )
            ],
            decode_reqs=[],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[5, 6]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == []
        assert captured["prefill_info"] == [([[0]], 2, 0)]
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 2]

    def test_start_paged_forward_skips_hidden_states_for_intermediate_prefill(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_block_size = 4

        captured = self._capture_forward(monkeypatch, runner, 2, hidden=False)

        scheduler_output = self._make_scheduler_output({"r0": 2}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="r0",
                    token_ids=[5, 6],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=None,
                    start_pos=0,
                    full_prompt_token_ids=None,
                )
            ],
            decode_reqs=[],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[5, 6]]
        assert captured["collect_hidden_states"] is False
        assert captured["decode_info"] == []
        assert captured["prefill_info"] == [([[0]], 2, 0)]
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is None
        assert runner._execute_model_state.cu_seqlens == [0, 2]

    def test_accepts_all_drafts_and_emits_bonus_token(self) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 8, 9]),
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7, 8, 9]]
        assert req_state.token_ids == [1, 6, 7, 8, 9]
        assert req_state.generated_tokens == 4
        assert runner._paged_request_seq_lens["r0"] == 4

    def test_sample_paged_batch_stashes_gemma4_decode_drafts(self) -> None:
        captured: dict[str, object] = {}

        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                captured["seeds"] = seeds
                captured["hidden_states"] = target_hidden_states.tolist()
                captured["num_speculative_tokens"] = num_speculative_tokens
                input_ids = mx.array(
                    [[seed.token_id for seed in seeds]], dtype=mx.int32
                )
                captured["embeddings"] = embed_target_tokens(input_ids).tolist()
                return [[42, 43, 44]]

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model
                captured["input_ids"] = input_ids.tolist()
                return mx.ones((*input_ids.shape, 4))

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
            num_spec_tokens_to_schedule=3,
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 9]),
            scheduler_output,
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
        )

        output = runner.sample_tokens(grammar_output=None)
        draft_token_ids = runner.take_draft_token_ids()

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7, 9]]
        assert captured["input_ids"] == [[9]]
        assert captured["hidden_states"] == [
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
        ]
        assert captured["embeddings"] == [[[1.0, 1.0, 1.0, 1.0]]]
        seeds = captured["seeds"]
        assert len(seeds) == 1
        assert seeds[0] == Gemma4MTPDraftSeed(
            req_id="r0",
            token_id=9,
            target_hidden_row=1,
            target_position=2,
            block_ids=((0,),),
        )
        assert captured["num_speculative_tokens"] == 3
        assert draft_token_ids == DraftTokenIds(["r0"], [[42, 43, 44]])

    def test_gemma4_mtp_honors_scheduler_selected_zero_drafts(self) -> None:
        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                del seeds, target_hidden_states
                del embed_target_tokens, num_speculative_tokens
                raise AssertionError("assistant should not draft when K=0")

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model, input_ids
                raise AssertionError("draft embeddings should not be requested")

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 1},
            {},
            num_spec_tokens_to_schedule=0,
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([9]),
            scheduler_output,
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0]]),
        )

        output = runner.sample_tokens(grammar_output=None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[9]]
        assert req_state.token_ids == [1, 6, 9]
        assert runner.take_draft_token_ids() is None

    def test_sample_paged_batch_stashes_gemma4_prefill_drafts(self) -> None:
        captured: dict[str, object] = {}

        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                del target_hidden_states, num_speculative_tokens
                embed_target_tokens(
                    mx.array([[seed.token_id for seed in seeds]], dtype=mx.int32)
                )
                captured["seeds"] = seeds
                return [[43]]

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model
                captured["input_ids"] = input_ids.tolist()
                return mx.ones((*input_ids.shape, 4))

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        prefill = mr.PrefillRequest(
            req_id="p0",
            token_ids=[5, 6],
            sampling_params=SamplingParams(temperature=0.0),
            block_ids=[[0]],
            generator=None,
            prompt_len=2,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        batch = mr._ExecutionBatch()
        output_idx = batch.add_output("p0", [])
        batch.paged_prefill_entries = [
            mr._PendingPrefillEntry(output_idx, prefill, "final")
        ]
        admit_prefill_request(runner, prefill)
        runner._execute_model_state = mr._PagedForwardState(
            batch=batch,
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=self._make_scheduler_output({"p0": 2}, {}),
            logits=self._make_logits([0, 7]),
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
            cu_seqlens=[0, 2],
            logits_cu_seqlens=[0, 2],
            decode_segments=(),
            num_decode_tokens=0,
            mm_prefill_deltas={},
        )

        output = runner.sample_tokens(grammar_output=None)
        draft_token_ids = runner.take_draft_token_ids()

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7]]
        assert captured["input_ids"] == [[7]]
        seeds = captured["seeds"]
        assert len(seeds) == 1
        assert seeds[0] == Gemma4MTPDraftSeed(
            req_id="p0",
            token_id=7,
            target_hidden_row=1,
            target_position=1,
            block_ids=((0,),),
        )
        assert draft_token_ids == DraftTokenIds(["p0"], [[43]])

    @pytest.mark.parametrize(
        "mode", ["raw_logprobs", "processed_logprobs", "raw_logits", "processed_logits"]
    )
    def test_qwen_verify_scores_only_emitted_target_rows(self, mode):
        runner = self._make_runner()
        runner._sampler = Sampler(logprobs_mode=mode)
        spec = qwen_mtp_spec_config()
        runner._spec_decode_controller = mr.SpeculativeDecodeController(spec)
        # Consecutive packed windows have different acceptance depths and score widths.
        cases = [
            ("unscored", (2,), [2, 1], None, [2, 1]),
            ("accepted", (7, 8), [7, 8, 9], 5, [7, 8, 9]),
            ("partial", (4, 12), [4, 10, 15], 0, [4, 10]),
            ("rejected", (2,), [3, 1], 5, [3]),
            ("plain", (), [13], 1, [13]),
        ]
        requests, segments, rows = [], [], []
        for rid, drafts, targets, k, _ in cases:
            state = self._make_state([1, 6])
            state.sampling_params = SamplingParams(temperature=0, logprobs=k)
            requests.append((rid, state))
            segments.append(
                mr.PagedDecodeSegment(
                    req_id=rid,
                    input_token_ids=(6, *drafts),
                    start_row=len(rows),
                    num_query_tokens=len(targets),
                    draft_token_ids=drafts,
                    cache_start_pos=1,
                    block_ids=((0,),),
                )
            )
            for token in targets:
                row = np.arange(16, dtype=np.float32) / 16
                row[token] = 3.0 + len(rows) / 4
                rows.append(row)
        scheduler = self._make_scheduler_output(
            {s.req_id: s.num_query_tokens for s in segments},
            {s.req_id: list(s.draft_token_ids) for s in segments if s.draft_token_ids},
        )
        self._install_paged_state(
            runner, requests, tuple(segments), mx.array(np.array(rows)[None]), scheduler
        )
        output = runner.sample_tokens(grammar_output=None)
        assert output is not None and output.logprobs is not None
        assert output.sampled_token_ids == [emitted for _, _, _, _, emitted in cases]
        for i, (_, _, _, k, emitted) in enumerate(cases):
            if k is None:
                continue
            scores = output.logprobs.slice_request(i, len(emitted))
            for j, token in enumerate(emitted):
                row = rows[segments[i].start_row + j].astype(np.float64)
                ids = [token, *np.argsort(-row)[:k]]
                expected = (
                    row if mode.endswith("_logits") else row - np.logaddexp.reduce(row)
                )
                assert scores.logprob_token_ids[j, : k + 1].tolist() == ids
                np.testing.assert_allclose(
                    scores.logprobs[j, : k + 1], expected[ids], atol=1e-6
                )
                assert scores.sampled_token_ranks[j] == 1
                assert np.isneginf(scores.logprobs[j, k + 1 :]).all()

    @pytest.mark.parametrize(
        ("targets", "expected", "stop"),
        [
            ([5, 9], [5], None),
            ([7, 9], [7, 9], None),
            ([5, 8, 9], [5], None),
            ([5, 4, 9], [5], None),
            ([7, 5, 9], [7, 5], None),
            ([7, 8, 9], [7, 8, 9], None),
            ([7, 8, 9], [7], "eos"),
            ([7, 8, 9], [7, 8], "explicit"),
            ([7, 8, 9], [7, 8], "budget"),
        ],
    )
    @pytest.mark.parametrize("enabled", [False, True])
    def test_qwen4_greedy_commit_and_sync_count(
        self, monkeypatch, targets, expected, stop, enabled
    ):
        monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT", str(int(enabled)))
        monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", "per_row")
        runner = self._make_runner()
        spec = qwen_mtp_spec_config(qwen4=True)
        runner._spec_decode_controller = mr.SpeculativeDecodeController(spec)
        runner.num_layers = 0
        runner._drafter = Mock()
        width = len(targets)
        hidden = mx.ones((width, 4))
        runner._target_forward = Mock(
            return_value=mr.TargetModelForwardOutput(
                logits=self._make_logits(targets), hidden_states=hidden
            )
        )
        state = self._make_state([1, 6])
        if stop == "eos":
            state.sampling_params.update_from_generation_config({}, eos_token_id=7)
        elif stop == "explicit":
            state.sampling_params = SamplingParams(temperature=0, stop_token_ids=[8])
        elif stop == "budget":
            state.sampling_params.max_tokens = state.generated_tokens + 2
        state.block_ids = [[0]]
        batch = mr._ExecutionBatch()
        batch.paged_decode_reqs = [("r", state)]
        scheduler = self._make_scheduler_output(
            {"r": width}, {"r": [7, 8][: width - 1]}
        )
        wait = Mock(wraps=mx.eval)
        submit = Mock(wraps=mx.async_eval)
        monkeypatch.setattr(mx, "eval", wait)
        monkeypatch.setattr(mx, "async_eval", submit)
        runner._start_paged_forward(batch, [], batch.paged_decode_reqs, scheduler)
        result, _ = runner._sample_paged_batch()

        assert wait.call_count == (1 if enabled else 2)
        if enabled:
            decision, evaluated_hidden = wait.call_args.args
            submit.assert_called_once()
            assert any(root is decision for root in submit.call_args.args)
            assert evaluated_hidden is hidden
            assert decision.dtype == mx.int32
            # The graph returns raw matches, then the host clips the commit.
            raw = targets if stop else expected
            assert decision.tolist() == [len(raw) - 1, raw[-1]]
        assert result.sampled_tokens == [expected]
        assert state.token_ids == [1, 6, *expected]
        assert (
            state.generated_tokens
            == runner._paged_request_seq_lens["r"]
            == 1 + len(expected)
        )
        assert runner._drafter.propose.call_args.args[0].decode_token_ids == [expected]

    def test_rejects_first_mismatched_draft_and_stops_before_bonus(self) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 5, 9]),
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7, 5]]
        assert req_state.token_ids == [1, 6, 7, 5]
        assert req_state.generated_tokens == 3
        assert runner._paged_request_seq_lens["r0"] == 3

    @pytest.mark.parametrize("native", [True, False], ids=["mlx", "torch"])
    @pytest.mark.parametrize(
        "mode", ["raw_logprobs", "processed_logprobs", "raw_logits", "processed_logits"]
    )
    @pytest.mark.parametrize("qwen4", [False, True])
    def test_sampled_qwen_scores_match_seeded_target_through_rejection_and_bonus(
        self, native, mode, qwen4
    ) -> None:
        runner = self._make_runner()
        runner._native_sampling_enabled = native
        runner.model_config.seed = 91
        runner._sampler = Sampler(logprobs_mode=mode)
        spec = qwen_mtp_spec_config(qwen4=qwen4)
        runner._spec_decode_controller = mr.SpeculativeDecodeController(
            spec, max_num_seqs=4 if qwen4 else 6
        )
        requests, segments, rows, expected, rng_states = [], [], [], [], []
        expected_scores = []
        # Interleave sampled, plain, and scored greedy rows. Each sampled
        # window stops at a different depth. Reference draws are single-token
        # decode calls on the exact same target logits, history and seed.
        draft_width = 1 if qwen4 else 2
        cases = [
            ("sampled", 0, 5),
            ("greedy", draft_width, 0),
            ("plain", 0, 2),
            ("sampled", 1, 5),
        ]
        if not qwen4:
            cases.extend([("sampled", 2, 0), ("sampled", 2, None)])
        for i, (kind, depth, k) in enumerate(cases):
            rid = f"r{i}"
            greedy = kind == "greedy"
            # For the first row both draw backends select outside the top five.
            seed = 2 + i
            params = (
                SamplingParams(temperature=0, logprobs=0)
                if greedy
                else SamplingParams(
                    temperature=0.8, top_k=13, top_p=0.91, seed=seed, logprobs=k
                )
            )
            state = self._make_state([1, 6, 4])
            state.sampling_params = params
            state.generator = mr.create_request_generator(params)
            reference_rng = mr.create_request_generator(params)
            width = 0 if kind == "plain" else draft_width
            span = [
                np.roll(np.linspace(-0.25, 0.25, 16, dtype=np.float32), i + j)
                for j in range(width + 1)
            ]
            emitted = []
            scores = []
            for row in span[: depth + 1]:
                reference_batch = mr.SamplingBatch(
                    [params],
                    [[1]],
                    [[6, 4, *emitted]],
                    vocab_size=16,
                    generators={0: reference_rng} if reference_rng is not None else {},
                )
                result = mr.sample_from_logits(
                    mx.array(row[None]),
                    reference_batch,
                    runner._sampler,
                    next_native_rng_key=runner._next_native_sample_key
                    if native
                    else None,
                )
                token = result.token_ids[0]
                emitted.append(token)
                scores.append(result.logprobs)
            drafts = tuple(
                emitted[j] if j < depth else (emitted[-1] + 1) % 16
                for j in range(width)
            )
            requests.append((rid, state))
            segments.append(
                mr.PagedDecodeSegment(
                    rid, (4, *drafts), len(rows), width + 1, drafts, 2, ((0,),)
                )
            )
            rows.extend(span)
            expected.append(emitted)
            expected_scores.append(scores)
            rng_states.append(
                reference_rng.get_state() if reference_rng is not None else None
            )
        scheduler = self._make_scheduler_output(
            {s.req_id: s.num_query_tokens for s in segments},
            {s.req_id: list(s.draft_token_ids) for s in segments if s.draft_token_ids},
        )
        self._install_paged_state(
            runner, requests, tuple(segments), mx.array(np.stack(rows)[None]), scheduler
        )
        output = runner.sample_tokens(grammar_output=None)
        assert output is not None and output.sampled_token_ids == expected
        assert output.logprobs is not None
        outside_top5 = False
        for i, ((rid, state), emitted, scores, rng) in enumerate(
            zip(requests, expected, expected_scores, rng_states, strict=True)
        ):
            actual = output.logprobs.slice_request(i, len(emitted))
            k = state.sampling_params.logprobs
            if k is None:
                assert np.isneginf(actual.logprobs).all()
            else:
                for j, reference in enumerate(scores):
                    assert reference is not None
                    np.testing.assert_array_equal(
                        actual.logprob_token_ids[j, : k + 1],
                        reference.logprob_token_ids[0],
                    )
                    np.testing.assert_allclose(
                        actual.logprobs[j, : k + 1], reference.logprobs[0], atol=1e-6
                    )
                    assert (
                        actual.sampled_token_ranks[j]
                        == reference.sampled_token_ranks[0]
                    )
                    assert np.isneginf(actual.logprobs[j, k + 1 :]).all()
                    outside_top5 |= k == 5 and actual.sampled_token_ranks[j] > 5
            assert state.token_ids == [1, 6, 4, *emitted]
            assert runner._paged_request_seq_lens[rid] == 2 + len(emitted)
            if rng is not None:
                assert torch.equal(state.generator.get_state(), rng)
        assert outside_top5
        assert runner._native_sampling_step == 0

    @pytest.mark.parametrize("enabled", [False, True])
    def test_qwen4_batch_passes_rescan_roots_at_distinct_accept_depths(
        self, monkeypatch, enabled
    ):
        monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", "per_row")
        monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_BATCH_RESCAN", str(int(enabled)))
        runner = self._make_runner()
        runner._spec_decode_controller = mr.SpeculativeDecodeController(
            qwen_mtp_spec_config(qwen4=True), max_num_seqs=2
        )
        runner._drafter = Mock(spec=mr.Qwen4MTPProposer)
        runtime = Mock(spec=HybridPagedAttentionRuntime, state_checkpoint_stride=None)
        runner._paged_attention_runtime = runtime
        root = mx.array([41])

        def commit(ids, *, draft_roots):
            assert ids == [[7, 9], [4]]
            if enabled:
                draft_roots.append(root)
            else:
                assert draft_roots is None
            return True

        runtime.commit_verify_state.side_effect = commit
        requests = [(rid, self._make_state([1, 6])) for rid in ("accept", "reject")]
        segments = tuple(
            mr.PagedDecodeSegment(
                req_id=rid,
                input_token_ids=(6, 7),
                start_row=i * 2,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((i,),),
            )
            for i, (rid, _) in enumerate(requests)
        )
        self._install_paged_state(
            runner,
            requests,
            segments,
            self._make_logits([7, 9, 4, 3]),
            self._make_scheduler_output(
                {"accept": 2, "reject": 2}, {"accept": [7], "reject": [7]}
            ),
            target_hidden_states=mx.ones((4, 4)),
        )
        batch, _ = runner._sample_paged_batch()
        assert batch.sampled_tokens == [[7, 9], [4]]
        runtime.commit_verify_state.assert_called_once()
        roots = runner._drafter.propose.call_args.args[0].verify_state_roots
        assert len(roots) == int(enabled)
        if enabled:
            assert roots[0] is root

    def test_mixed_batch_keeps_plain_decode_request(self) -> None:
        runner = self._make_runner()
        draft_state = self._make_state([1, 6])
        plain_state = self._make_state([2, 3])
        decode_reqs = [("draft", draft_state), ("plain", plain_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="plain",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "plain": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 4]),
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.req_ids == ["draft", "plain"]
        assert output.sampled_token_ids == [[7, 9], [4]]
        assert draft_state.token_ids == [1, 6, 7, 9]
        assert plain_state.token_ids == [2, 3, 4]

    @pytest.mark.parametrize("native_sampling", [False, True])
    def test_mixed_batch_routes_plain_request_through_sampler(
        self, monkeypatch, native_sampling: bool
    ) -> None:
        runner = self._make_runner()
        runner._native_sampling_enabled = native_sampling
        runner.vllm_config.speculative_config = SimpleNamespace(method="ngram")
        runner._drafter = Mock()
        runner._drafter.propose.return_value = None
        runner._sampler = Mock(spec=Sampler)
        runner._sampler.forward.side_effect = Sampler().forward
        draft_state = self._make_state([1, 6])
        plain_state = self._make_state([2, 3], temperature=0.7)
        plain_state.sampling_params.top_k = 1
        decode_reqs = [("draft", draft_state), ("plain", plain_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="plain",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "plain": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 4]),
            scheduler_output,
        )
        sample_from_logits = mr.sample_from_logits

        def sample_plain(logits, batch, sampler, *, next_native_rng_key=None):
            assert logits.tolist() == [[0.0] * 4 + [10.0] + [0.0] * 11]
            assert batch.sampling_params_list == [plain_state.sampling_params]
            return sample_from_logits(
                logits, batch, sampler, next_native_rng_key=next_native_rng_key
            )

        sample = Mock(side_effect=sample_plain)
        monkeypatch.setattr(mr, "sample_from_logits", sample)

        output = runner.sample_tokens(grammar_output=None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7, 9], [4]]
        sample.assert_called_once()
        assert runner._sampler.forward.call_count == int(not native_sampling)
        assert runner._native_sampling_step == int(native_sampling)

    def test_prompt_logprobs_decode_stays_native(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")
        runner = self._make_runner()
        runner._native_sampling_enabled = True
        runner._paged_attention_runtime = object()
        state = self._make_state([1, 6])
        state.sampling_params = SamplingParams(temperature=0.7, prompt_logprobs=0)
        runner._request_states["r0"] = state
        scheduler_output = self._make_scheduler_output(
            {"r0": 1}, {}, num_spec_tokens_to_schedule=0
        )
        scheduler_output.scheduled_cached_reqs.req_ids = ["r0"]

        decision = runner._evaluate_pipeline_gate(scheduler_output)

        assert decision.eligible

    @pytest.mark.parametrize(
        "blocker",
        [
            "eligible",
            "eligible_mixed",
            "mixed_decode_fallback",
            "mixed_prefill_fallback",
            "speculative_mixed",
            "grammar_output",
            "structured_output",
        ],
    )
    def test_sync_native_sampling_respects_runner_exclusions(self, blocker) -> None:
        """Only native sub-batches consume a key, respecting runner exclusions."""
        runner = self._make_runner()
        runner._native_sampling_enabled = True
        expected_steps = 1
        runner._sampler = Mock(spec=Sampler)
        runner._sampler.forward.side_effect = Sampler().forward
        state = self._make_state([1, 6], temperature=0.7)
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 1}, {}, num_spec_tokens_to_schedule=0
        )
        scheduler_output.has_structured_output_requests = blocker == "structured_output"
        grammar_output = None
        if blocker == "speculative_mixed":
            runner.vllm_config.speculative_config = SimpleNamespace(method="ngram")
            runner._drafter = Mock()
            runner._drafter.propose.return_value = None
        elif blocker == "grammar_output":
            grammar_output = self._make_grammar_output(["r0"], 4)
        self._install_paged_state(
            runner,
            [("r0", state)],
            (segment,),
            self._make_logits([4]),
            scheduler_output,
        )
        mixed = blocker in (
            "eligible_mixed",
            "speculative_mixed",
            "mixed_decode_fallback",
            "mixed_prefill_fallback",
        )
        fully_native = blocker in ("eligible", "eligible_mixed", "speculative_mixed")
        if mixed:
            state.sampling_params.top_k = 1
            # Direct SamplingParams can supply a non-finite bias that
            # must use the Torch sampler.
            if blocker == "mixed_decode_fallback":
                state.sampling_params.logit_bias = {0: -float("inf")}
            prefill = mr.PrefillRequest(
                req_id="p0",
                token_ids=[5],
                sampling_params=SamplingParams(
                    temperature=0.7,
                    top_k=1,
                    logit_bias=(
                        {0: -float("inf")}
                        if blocker == "mixed_prefill_fallback"
                        else None
                    ),
                ),
                block_ids=[[1]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            )
            scheduler_output.num_scheduled_tokens["p0"] = 1
            scheduler_output.total_num_scheduled_tokens += 1
            paged_state = runner._execute_model_state
            assert paged_state is not None
            output_idx = paged_state.batch.add_output("p0", [])
            paged_state.batch.paged_prefill_entries = [
                mr._PendingPrefillEntry(output_idx, prefill, "final")
            ]
            admit_prefill_request(runner, prefill)
            runner._execute_model_state = paged_state._replace(
                prefill_reqs=[prefill],
                logits=self._make_logits([4, 7]),
                cu_seqlens=[0, 1, 2],
                logits_cu_seqlens=[0, 1, 2],
            )
            if fully_native:
                expected_steps = 2

        batch, _ = runner._sample_paged_batch(grammar_output)

        assert len(state.token_ids) == 3
        assert 0 <= state.token_ids[-1] < 16
        if fully_native:
            runner._sampler.forward.assert_not_called()
        else:
            runner._sampler.forward.assert_called_once()
        if blocker == "eligible" or mixed:
            assert runner._native_sampling_step == expected_steps
        else:
            assert runner._native_sampling_step == 0
        if mixed:
            output = batch.to_model_runner_output()
            assert output.req_ids == ["p0", "r0"]
            assert output.sampled_token_ids == [[7], [4]]
            assert state.token_ids == [1, 6, 4]
            assert runner._request_states["p0"].token_ids == [5, 7]
            if not fully_native:
                torch_logits = runner._sampler.forward.call_args.args[0]
                assert torch_logits.argmax(dim=-1).tolist() == [
                    4 if blocker == "mixed_decode_fallback" else 7
                ]

    def test_structured_output_plain_spec_decode_request_is_allowed(self) -> None:
        runner = self._make_runner()
        structured_state = self._make_state([1, 6])
        draft_state = self._make_state([2, 3])
        decode_reqs = [("structured", structured_state), ("draft", draft_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="structured",
                input_token_ids=(6,),
                start_row=0,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(3, 7),
                start_row=1,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"structured": 1, "draft": 2},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([0, 7, 9]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_output(["structured"], 5),
        )

        assert isinstance(output, ModelRunnerOutput)
        assert output.req_ids == ["structured", "draft"]
        assert output.sampled_token_ids == [[5], [7, 9]]
        assert structured_state.token_ids == [1, 6, 5]
        assert draft_state.token_ids == [2, 3, 7, 9]

    def test_structured_output_after_spec_decode_uses_segment_start_row(self) -> None:
        runner = self._make_runner()
        draft_state = self._make_state([1, 6])
        structured_state = self._make_state([2, 3])
        decode_reqs = [("draft", draft_state), ("structured", structured_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="structured",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "structured": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 0]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_output(["structured"], 5),
        )

        assert isinstance(output, ModelRunnerOutput)
        assert output.req_ids == ["draft", "structured"]
        assert output.sampled_token_ids == [[7, 9], [5]]
        assert draft_state.token_ids == [1, 6, 7, 9]
        assert structured_state.token_ids == [2, 3, 5]

    def test_structured_output_masks_same_request_spec_decode_rows(self) -> None:
        runner = self._make_runner()
        # One speculative token: each structured request owns two bitmask rows.
        runner._structured_output_applier = MetalStructuredOutputApplier(mask_stride=2)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([0, 0]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_rows(["r0"], [7, 9]),
        )

        assert isinstance(output, ModelRunnerOutput)
        assert output.sampled_token_ids == [[7, 9]]
        assert req_state.token_ids == [1, 6, 7, 9]

    def test_rejects_non_greedy_spec_decode_verification(self) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6], temperature=0.7)
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 9]),
            scheduler_output,
        )

        with pytest.raises(NotImplementedError, match="greedy sampling"):
            runner.sample_tokens(grammar_output=None)

        assert req_state.token_ids == [1, 6]


class TestResidentWindowBinding:
    """A lone request's two-draft window reaches its next forward like a pair."""

    @staticmethod
    def _schedule(slots: dict[str, list[int]]) -> SchedulerOutput:
        """The scheduler's reservation: every draft slot is still a placeholder."""
        schedule = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={rid: len(row) + 1 for rid, row in slots.items()},
            total_num_scheduled_tokens=sum(len(row) + 1 for row in slots.values()),
            scheduled_spec_decode_tokens=slots,
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_invalid_spec_tokens=None,
            num_spec_tokens_to_schedule=sum(map(len, slots.values())),
        )
        schedule.scheduled_cached_reqs.req_ids = list(slots)
        return schedule

    @staticmethod
    def _segment(req_id: str, drafts: tuple[int, ...], start_row: int = 0):
        return mr.PagedDecodeSegment(
            req_id=req_id,
            input_token_ids=(8, *drafts),
            start_row=start_row,
            num_query_tokens=1 + len(drafts),
            draft_token_ids=drafts,
            cache_start_pos=1,
            block_ids=((0,),),
        )

    @staticmethod
    def _controller() -> SpeculativeDecodeController:
        config = qwen_mtp_spec_config(qwen4=True)
        config.num_speculative_tokens = 127
        controller = SpeculativeDecodeController(
            config, use_async_scheduling=True, max_num_seqs=1
        )
        assert controller.worker_drafts and controller.async_qwen4
        return controller

    @staticmethod
    def _runner(slots: dict[str, list[int]], drafts) -> mr.MetalModelRunner:
        return make_stub_runner(
            _drafter=Mock(spec=mr.Qwen4MTPProposer),
            _spec_decode_controller=TestResidentWindowBinding._controller(),
            _next_pair_schedule=TestResidentWindowBinding._schedule(slots),
            _draft_token_ids=drafts,
            _request_states={
                rid: mr.RequestState(
                    token_ids=[1, 8],
                    prompt_len=1,
                    sampling_params=SamplingParams(temperature=0.0),
                    generator=None,
                    generated_tokens=1,
                )
                for rid in slots
            },
        )

    def test_both_drafts_of_a_lone_request_bind(self):
        vector = mx.array([17, 18], dtype=mx.uint32)
        drafts = PendingDraftIds({"r0": vector}, packed=vector)
        runner = self._runner({"r0": [-1, -1]}, drafts)
        state = SimpleNamespace(
            prefill_reqs=[],
            greedy_verification=mx.array([1, 9]),
            decode_segments=(self._segment("r0", (0, 0)),),
        )
        assert runner._continuing_pairs(state) is drafts

    def test_a_window_the_scheduler_or_segment_does_not_match_stays_on_the_host(self):
        vector = mx.array([17, 18], dtype=mx.uint32)
        drafts = PendingDraftIds({"r0": vector}, packed=vector)

        def binds(slots, segment):
            runner = self._runner(slots, drafts)
            return runner._continuing_pairs(
                SimpleNamespace(
                    prefill_reqs=[],
                    greedy_verification=mx.array([1, 9]),
                    decode_segments=(segment,),
                )
            )

        # The scheduler reserved a slot for one draft, so the forward carries two rows.
        assert binds({"r0": [-1]}, self._segment("r0", (0,))) is None
        assert binds({"r0": [-1, -1]}, self._segment("r0", (0,))) is None
        # Three drafts per request are more than a greedy window verifies.
        wide = mx.array([17, 18, 19], dtype=mx.uint32)
        runner = self._runner(
            {"r0": [-1, -1, -1]}, PendingDraftIds({"r0": wide}, packed=wide)
        )
        assert (
            runner._continuing_pairs(
                SimpleNamespace(
                    prefill_reqs=[],
                    greedy_verification=mx.array([1, 9]),
                    decode_segments=(self._segment("r0", (0, 0, 0)),),
                )
            )
            is None
        )
        # Two three-row windows fit the host-side PLE budget, three do not.
        assert PLE_RESIDENT_HOST_MAX_TOKENS == 8
        ids = ("r0", "r1", "r2")
        rows = tuple(self._segment(rid, (0, 0), 3 * i) for i, rid in enumerate(ids))

        def binds_many(count):
            vector = mx.arange(2 * count, dtype=mx.uint32)
            window = PendingDraftIds(
                dict(zip(ids[:count], vector.reshape(count, 2), strict=True)),
                packed=vector,
            )
            runner = self._runner({rid: [-1, -1] for rid in ids[:count]}, window)
            return runner._continuing_pairs(
                SimpleNamespace(
                    prefill_reqs=[],
                    greedy_verification=mx.array([1, 9]),
                    decode_segments=rows[:count],
                )
            )

        assert binds_many(2) is not None
        assert binds_many(3) is None

    def test_execute_model_holds_every_draft_slot_until_binding(self, monkeypatch):
        vector = mx.array([17, 18], dtype=mx.uint32)
        seen = {}
        resolve = mr.resolve_async_drafts

        def record(scheduler_output, proposals):
            seen["proposals"] = proposals
            seen["schedule"] = resolve(scheduler_output, proposals)
            raise RuntimeError("stop once the draft slots are resolved")

        monkeypatch.setattr(mr, "resolve_async_drafts", record)
        runner = self._runner({"r0": [-1, -1]}, None)
        runner._device_pairs = PendingDraftIds({"r0": vector}, packed=vector)
        with pytest.raises(RuntimeError, match="stop once"):
            runner.execute_model(self._schedule({"r0": [-1, -1]}))
        assert seen["proposals"].draft_token_ids == [[0, 0]]
        assert seen["schedule"].scheduled_spec_decode_tokens == {"r0": [0, 0]}
        assert seen["schedule"].num_scheduled_tokens == {"r0": 3}
        # The handoff lasts one step, whether or not that step completes.
        assert runner._device_pairs is None
