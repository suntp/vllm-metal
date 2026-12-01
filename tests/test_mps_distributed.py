# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for MPS communicator binding and rank/axis layout.

Device sharing and stream lifetime require the separate two-host qualification.
Only the native collective and tensor bridges are replaced here.
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest
import torch
import vllm.distributed as vllm_dist

from vllm_metal import tensor_bridge
from vllm_metal.distributed import sampling_status
from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
from vllm_metal.pytorch_backend import tp_sampling as tp_sampling_module
from vllm_metal.pytorch_backend.distributed import MPSDeviceCommunicator


class _ControlGroup:
    def __init__(self, rank=0):
        self._rank = rank

    def rank(self):
        return self._rank

    def size(self):
        return 2


def _communicator(rank=0):
    return MPSDeviceCommunicator(
        _ControlGroup(rank),
        global_ranks=[2, 5],
        global_world_size=8,
        unique_name="tp:unit",
    )


def test_binding_checks_actual_native_membership_and_refuses_cpu_tensors(monkeypatch):
    monkeypatch.setattr(
        mx.distributed, "init", lambda **_: pytest.fail("Communicator initialized MLX")
    )
    communicator = _communicator()
    tensor = torch.ones((2, 3))
    with pytest.raises(RuntimeError, match="before native TP group binding"):
        communicator.all_reduce(tensor)
    with pytest.raises(ValueError, match="identities differ"):
        communicator.bind(TensorParallelGroup(_ControlGroup(), 0, 2, (5, 2)))
    with pytest.raises(RuntimeError, match="rank"):
        communicator.bind(TensorParallelGroup(_ControlGroup(1), 0, 2, (2, 5)))
    tp = TensorParallelGroup(_ControlGroup(), 0, 2, (2, 5))
    communicator.bind(tp)
    communicator.bind(tp)
    with pytest.raises(ValueError, match="MPS tensor"):
        communicator.all_reduce(tensor)
    with pytest.raises(NotImplementedError, match="all_reduce, all_gather and gather"):
        communicator.reduce_scatter(tensor)
    communicator.destroy()
    with pytest.raises(RuntimeError, match="before native TP group binding"):
        communicator.all_reduce(tensor)


@pytest.mark.parametrize("artifacts_available", [False, True])
def test_mps_worker_checks_artifacts_before_binding_group_and_runner(
    monkeypatch, artifacts_available
):
    import vllm.distributed.parallel_state as parallel_state

    import vllm_metal.pytorch_backend.worker as worker_module

    communicator = _communicator()
    tp = TensorParallelGroup(_ControlGroup(), 0, 2, (2, 5))
    monkeypatch.setenv("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.0")
    monkeypatch.setitem(
        sys.modules,
        "vllm_metal.pytorch_backend.rotary",
        ModuleType("vllm_metal.pytorch_backend.rotary"),
    )
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(worker_module, "configure_mps", lambda *a, **k: None)
    monkeypatch.setattr(worker_module, "set_random_seed", lambda *_: None)
    bootstrap_calls = []

    def load_artifacts():
        if not artifacts_available:
            raise RuntimeError("Prebuilt MPS extension is missing")

    def bootstrap(*args, **kwargs):
        bootstrap_calls.append(True)
        return tp

    monkeypatch.setattr(worker_module, "_load_mps_module", load_artifacts)
    monkeypatch.setattr(worker_module, "init_worker_distributed_environment", bootstrap)
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=communicator),
    )
    marker = object()

    def make_runner(config):
        assert communicator._tp is tp
        return marker

    worker = object.__new__(worker_module.MPSWorker)
    worker.vllm_config = SimpleNamespace()
    worker.model_config = SimpleNamespace(seed=0)
    worker.rank = worker.local_rank = 0
    worker.distributed_init_method = "unused"
    worker.model_runner_cls = make_runner
    if artifacts_available:
        worker.init_device()
        assert bootstrap_calls == [True]
        assert worker.model_runner is marker
    else:
        with pytest.raises(RuntimeError, match="Prebuilt MPS extension is missing"):
            worker.init_device()
        assert bootstrap_calls == []


@pytest.fixture
def cpu_transport(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    communicator = _communicator()
    native_group = _ControlGroup()
    communicator.bind(TensorParallelGroup(native_group, 0, 2, (2, 5)))
    monkeypatch.setattr(communicator, "_prepare", lambda tensor: tensor.contiguous())
    copies = []

    def bridge_input(tensor, *, copy):
        copies.append(copy)
        return mx.array(tensor.numpy())

    monkeypatch.setattr(tensor_bridge, "torch_to_mlx", bridge_input)
    monkeypatch.setattr(
        tensor_bridge,
        "mlx_to_torch",
        lambda value, *, device: torch.from_numpy(np.array(value)),
    )

    def gather(value, *, group, stream):
        assert group is native_group
        assert stream == mx.cpu, "JACCL has no GPU collective implementation"
        return mx.concatenate([value, value + 10], axis=0)

    def reduce(value, *, group, stream):
        assert group is native_group
        assert stream == mx.cpu, "JACCL has no GPU collective implementation"
        return value * 2 + 10

    monkeypatch.setattr(mx.distributed, "all_gather", gather)
    monkeypatch.setattr(mx.distributed, "all_sum", reduce)
    yield SimpleNamespace(communicator=communicator, copies=copies)
    mx.set_default_device(previous)


@pytest.mark.parametrize("dim", [0, -1])
def test_gather_preserves_rank_and_requested_axis(cpu_transport, dim):
    communicator = cpu_transport.communicator
    tensor = torch.arange(6, dtype=torch.float32).reshape(3, 2).T
    expected = torch.cat([tensor, tensor + 10], dim=dim)
    assert torch.equal(communicator.all_gather(tensor, dim=dim), expected)
    assert torch.equal(communicator.gather(tensor, dst=0, dim=dim), expected)
    assert communicator.gather(tensor, dst=1, dim=dim) is None
    assert cpu_transport.copies == [False, False, False]


def test_all_reduce_returns_a_result_without_overwriting_the_input(cpu_transport):
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    original = tensor.clone()
    result = cpu_transport.communicator.all_reduce(tensor)
    assert torch.equal(result, tensor * 2 + 10)
    assert torch.equal(tensor, original)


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
            return SamplerOutput(
                sampled_token_ids=logits.argmax(-1).view(-1, 1).to(torch.int32),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=torch.ones(input_batch.num_reqs, dtype=torch.int32),
                num_rejected=torch.zeros(input_batch.num_reqs, dtype=torch.int32),
            )

    adapter, _, draws, broadcasts, active = _authority_harness(
        monkeypatch, 0, sampler=FailingSampler()
    )
    logits = torch.tensor([[1.0, 3.0]])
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
