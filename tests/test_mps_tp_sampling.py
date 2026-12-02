# SPDX-License-Identifier: Apache-2.0
"""Ordinary TP sampling ownership and failure propagation on simulated CPU peers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.distributed as vllm_dist

from vllm_metal.distributed import sampling_status
from vllm_metal.pytorch_backend import tp_sampling as tp_sampling_module


def _authority_harness(monkeypatch, rank_in_group, sampler=None):
    """Sequential two-worker CPU simulation of the sampler authority seam."""
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from vllm_metal.pytorch_backend.tp_sampling import TPSamplerAuthority

    draws: list[int] = []
    broadcasts: list[tuple[int, tuple[int, ...]]] = []
    mailbox: list[torch.Tensor] = []
    active = {"group": None}

    class OrdinarySampler:
        penalties_state = SimpleNamespace(output_bin_counts=object())

        def __call__(self, logits, input_batch):
            draws.append(input_batch.rank)
            # Encode the drawing worker in the tokens: a follower that drew
            # anyway would commit visibly different ids.
            tokens = logits.argmax(-1) + 8 * input_batch.rank
            counts = torch.tensor(input_batch.sampled, dtype=torch.int32)
            return SamplerOutput(
                sampled_token_ids=tokens.view(-1, 1).to(torch.int64),
                logprobs_tensors=input_batch.scores,
                num_nans=torch.zeros_like(counts) if input_batch.scores else None,
                num_sampled=counts,
                num_rejected=torch.zeros_like(counts),
            )

    def broadcast(tensor, *, src, group=None):
        assert group is active["group"].cpu_group and src == active["group"].ranks[0]
        assert tensor.device.type == "cpu"
        broadcasts.append((active["group"].rank_in_group, tuple(tensor.shape)))
        if active["group"].rank_in_group == 0:
            mailbox.append(tensor.clone())
        else:
            tensor.copy_(mailbox[-1])

    active["group"] = SimpleNamespace(
        world_size=2,
        rank_in_group=rank_in_group,
        rank=7 + rank_in_group,
        ranks=[7, 9],
        cpu_group=object(),
    )
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: active["group"])
    monkeypatch.setattr(tp_sampling_module.dist, "broadcast", broadcast)
    sampler = sampler or OrdinarySampler()
    return TPSamplerAuthority(sampler), sampler, draws, broadcasts, active


def test_output_rank_draws_once_and_followers_commit_the_same_tokens(monkeypatch):
    adapter, _, draws, broadcasts, active = _authority_harness(monkeypatch, 0)
    scores = SimpleNamespace(logprob_token_ids=object())
    # Row 1 is an intermediate prefill chunk: the authority must keep its
    # no-token marker instead of sampling a token for it.
    logits = torch.tensor([[0.0, 1.0, 9.0], [4.0, 2.0, 1.0], [0.0, 5.0, 1.0]])
    authority_batch = SimpleNamespace(
        rank=0, num_reqs=3, sampled=[1, 0, 1], scores=scores
    )
    output = adapter(logits, authority_batch)
    assert draws == [0]
    assert output.sampled_token_ids.flatten().tolist() == [2, 0, 1]
    # The authority keeps its own scores and NaN counts.
    assert output.logprobs_tensors is scores and output.num_nans is not None

    active["group"].rank_in_group = 1
    active["group"].rank = 9
    follower = adapter(
        logits, SimpleNamespace(rank=1, num_reqs=3, sampled=[1, 0, 1], scores=None)
    )
    assert draws == [0], "the follower must not consume RNG or draw independently"
    # One packed broadcast per worker per step: tokens plus both counts.
    assert broadcasts == [(0, (9,)), (1, (9,))]
    assert follower.sampled_token_ids.dtype == torch.int64
    assert follower.sampled_token_ids.shape == (3, 1)
    assert torch.equal(follower.sampled_token_ids, output.sampled_token_ids)
    assert follower.num_sampled.dtype == torch.int32
    assert follower.num_sampled.tolist() == [1, 0, 1]
    assert follower.num_rejected.dtype == torch.int32
    assert torch.equal(follower.num_rejected, output.num_rejected)
    assert follower.logprobs_tensors is None and follower.num_nans is None

    # Without request rows both ranks still exchange the one marker cell.
    empty_batch = SimpleNamespace(rank=0, num_reqs=0, sampled=[], scores=None)
    empty_logits = torch.empty(0, 3)
    for rank_in_group, rank in ((0, 7), (1, 9)):
        active["group"].rank_in_group, active["group"].rank = rank_in_group, rank
        assert adapter(empty_logits, empty_batch).sampled_token_ids.shape == (0, 1)
    assert broadcasts[-2:] == [(0, (1,)), (1, (1,))]


@pytest.mark.parametrize(
    "failure, error, match",
    [
        ("draw", RuntimeError, "sampler draw failed"),
        ("layout", ValueError, "ordinary sampler output layout"),
        ("extra-token", ValueError, "ordinary sampler counts"),
        ("reserved-marker", ValueError, "ordinary sampler counts"),
    ],
)
def test_output_rank_sample_failure_releases_followers_and_keeps_its_error(
    monkeypatch, failure, error, match
):
    """A failed draw still meets the broadcast its follower already waits in."""
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    class FailingSampler:
        def __call__(self, logits, input_batch):
            draws.append(active["group"].rank_in_group)
            if failure == "draw":
                raise RuntimeError("sampler draw failed")
            tokens = logits.argmax(-1).view(-1, 1)
            counts = torch.ones(input_batch.num_reqs, dtype=torch.int32)
            rejected = torch.zeros_like(counts)
            if failure == "layout":
                tokens = tokens.to(torch.int32)
            elif failure == "extra-token":
                counts[0] = 2
            elif failure == "reserved-marker":
                rejected[-1] = -1
            return SamplerOutput(
                sampled_token_ids=tokens,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=counts,
                num_rejected=rejected,
            )

    adapter, _, draws, broadcasts, active = _authority_harness(
        monkeypatch, 0, sampler=FailingSampler()
    )
    logits = torch.tensor([[1.0, 3.0], [5.0, 2.0]])
    batch = SimpleNamespace(rank=0, num_reqs=2, sampled=[1, 1], scores=None)
    # The output rank keeps its own error after releasing its followers.
    with pytest.raises(error, match=match):
        adapter(logits, batch)
    assert broadcasts == [(0, (6,))]

    active["group"].rank_in_group = 1
    active["group"].rank = 9
    with pytest.raises(RuntimeError, match="output rank 7 failed to sample this step"):
        adapter(logits, batch)
    assert draws == [0], "the follower must not consume RNG or draw independently"
    assert broadcasts == [(0, (6,)), (1, (6,))]


def test_sampler_authority_raises_transport_errors_without_a_retry(monkeypatch):
    adapter, _, _, broadcasts, active = _authority_harness(monkeypatch, 0)
    transport_error = RuntimeError("gloo send failed")

    def broadcast(tensor, *, src, group=None):
        broadcasts.append((active["group"].rank_in_group, tuple(tensor.shape)))
        raise transport_error

    monkeypatch.setattr(tp_sampling_module.dist, "broadcast", broadcast)
    logits = torch.tensor([[1.0, 3.0], [5.0, 2.0]])
    batch = SimpleNamespace(rank=0, num_reqs=2, sampled=[1, 1], scores=None)
    # A healthy broadcast that fails is raised as is, not announced.
    with pytest.raises(RuntimeError) as info:
        adapter(logits, batch)
    assert info.value is transport_error and broadcasts == [(0, (6,))]

    # A failed announcement is reported and does not hide the sampling error,
    # which came first.
    def failing_sampler(logits, batch):
        raise ValueError("sampler draw failed")

    reported = Mock()
    monkeypatch.setattr(adapter, "_sampler", failing_sampler)
    monkeypatch.setattr(sampling_status.logger, "exception", reported)
    with pytest.raises(ValueError, match="sampler draw failed"):
        adapter(logits, batch)
    assert broadcasts == [(0, (6,)), (0, (6,))]
    reported.assert_called_once()


def _sampler_after_load_model(monkeypatch, tensor_parallel_size, sampler):
    """Run the real MPSModelRunner.load_model over a stubbed base loader."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_metal.pytorch_backend.runner import MPSModelRunner

    def stubbed_super_load(self, *args, **kwargs):
        self.sampler = sampler

    monkeypatch.setattr(GPUModelRunner, "load_model", stubbed_super_load)
    runner = MPSModelRunner.__new__(MPSModelRunner)
    runner.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(device="cpu"),
        parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel_size),
    )
    runner.load_model()
    return runner.sampler


def test_mps_runner_wraps_the_sampler_only_for_the_admitted_tp2_path(monkeypatch):
    sampler = SimpleNamespace(penalties_state=object())
    # A TP1 worker keeps the exact sampler the upstream runner constructed.
    assert _sampler_after_load_model(monkeypatch, 1, sampler) is sampler
    wrapped = _sampler_after_load_model(monkeypatch, 2, sampler)
    assert isinstance(wrapped, tp_sampling_module.TPSamplerAuthority)
    assert wrapped.penalties_state is sampler.penalties_state
