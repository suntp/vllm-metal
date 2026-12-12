# SPDX-License-Identifier: Apache-2.0
"""Exercise the paged runner with deterministic next-token logits and K=1 drafts."""

import mlx.core as mx
from vllm import SamplingParams

from tests.stub_runner import make_stub_runner, qwen_mtp_spec_config
from tests.test_spec_decode_metadata import _scheduler_output
from vllm_metal.attention.context import get_context
from vllm_metal.v1.model_runner import RequestState, _ExecutionBatch
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.spec_decode import SpeculativeDecodeController


def _decode(request_ids: dict[str, int], *, mtp: bool) -> dict[str, list[int]]:
    kv = {}
    num_computed_tokens = dict.fromkeys(request_ids, 3)

    def target(inputs, *, cache):
        ctx = get_context()
        assert ctx is not None
        assert ctx.offsets == [num_computed_tokens[rid] for rid in request_ids]
        kv.update(zip(ctx.slot_mapping, inputs[0].tolist(), strict=True))
        return mx.eye(32)[inputs + 1]

    spec = qwen_mtp_spec_config(qwen4=True) if mtp else None
    runner = make_stub_runner(
        model=target,
        num_layers=0,
        _paged_block_size=4,
        _sampler=Sampler(),
        _spec_decode_controller=SpeculativeDecodeController(spec),
    )
    requests = [
        (
            rid,
            RequestState(
                token_ids=[1, 2, 3, 4 + i],
                prompt_len=3,
                generated_tokens=1,
                sampling_params=SamplingParams(temperature=0, logprobs=0),
                block_ids=[[i * 4 + j for j in range(4)]],
            ),
        )
        for rid, i in request_ids.items()
    ]
    # Rotate rejection, acceptance and plain decode. Each request commits
    # eight tokens in six speculative steps and crosses two page boundaries.
    for step in range(6 if mtp else 8):
        drafts = {}
        accepted = set()
        for rid, state in requests:
            phase = (step + request_ids[rid]) % 3
            if mtp and phase != 2:
                drafts[rid] = [state.token_ids[-1] + (1 if phase == 1 else 2)]
                if phase == 1:
                    accepted.add(rid)
        scheduler = _scheduler_output(
            scheduled_spec_decode_tokens=drafts,
            num_scheduled_tokens={rid: 1 + int(rid in drafts) for rid in request_ids},
        )
        batch = _ExecutionBatch(paged_decode_reqs=requests)
        runner._start_paged_forward(batch, [], requests, scheduler)
        output = runner.sample_tokens(grammar_output=None)
        assert output is not None and output.logprobs is not None
        for i, (rid, state) in enumerate(requests):
            ids = output.sampled_token_ids[i]
            assert len(ids) == 1 + int(rid in accepted)
            scores = output.logprobs.slice_request(i, len(ids))
            assert scores.logprob_token_ids[:, 0].tolist() == ids
            num_computed_tokens[rid] += len(ids)
            end = num_computed_tokens[rid]
            assert (
                runner._paged_request_seq_lens[rid] == end == len(state.token_ids) - 1
            )
            assert state.generated_tokens == end + 1 - state.prompt_len
            base = request_ids[rid] * 16
            assert [kv[base + pos] for pos in range(3, end)] == state.token_ids[3:-1]
    return {rid: state.token_ids for rid, state in requests}


def test_batched_mtp_matches_single_request_mtp_and_plain_greedy(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_LOCKSTEP", "1")
    monkeypatch.setenv("VLLM_METAL_SPEC_VERIFY_WINDOW", "1")
    monkeypatch.delenv("VLLM_METAL_QWEN4_MTP_COMMIT", raising=False)
    requests = {"a": 0, "b": 1, "c": 2}
    batched = _decode(requests, mtp=True)
    assert batched == _decode(requests, mtp=False)
    for rid, i in requests.items():
        assert batched[rid] == _decode({rid: i}, mtp=True)[rid]
