# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for MPS communicator binding and rank/axis layout.

Device sharing and stream lifetime require the separate two-host qualification.
Only the native collective and tensor bridges are replaced here.
"""

import sys
from types import ModuleType, SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import torch
import vllm.distributed as vllm_dist

from vllm_metal import tensor_bridge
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


def _authority_harness(monkeypatch, rank_in_group):
    """Sequential two-worker CPU simulation of the sampler authority seam."""
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from vllm_metal.pytorch_backend.tp_sampling import TPSamplerAuthority

    draws: list[int] = []
    mailbox: dict[int, torch.Tensor] = {}
    order = {"slot": 0}
    active = {"group": None}

    class OrdinarySampler:
        penalties_state = SimpleNamespace(output_bin_counts=object())

        def __call__(self, logits, input_batch):
            draws.append(input_batch["rank"])
            # Encode the drawing worker in the tokens: a follower that drew
            # anyway would commit visibly different ids.
            tokens = logits.argmax(-1) + 8 * input_batch["rank"]
            counts = torch.tensor(input_batch["sampled"], dtype=torch.int32)
            return SamplerOutput(
                sampled_token_ids=tokens.view(-1, 1).to(torch.int64),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=counts,
                num_rejected=torch.zeros_like(counts),
            )

    def broadcast(tensor, *, src, group=None):
        assert group is active["group"].cpu_group and src == active["group"].ranks[0]
        slot = order["slot"]
        order["slot"] += 1
        if active["group"].rank_in_group == 0:
            mailbox[slot] = tensor.clone()
        else:
            tensor.copy_(mailbox[slot])

    def group_for(rank_in_group_):
        return SimpleNamespace(
            world_size=2,
            rank_in_group=rank_in_group_,
            rank=7 + rank_in_group_,
            ranks=[7, 9],
            cpu_group=object(),
        )

    active["group"] = group_for(rank_in_group)
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: active["group"])
    monkeypatch.setattr(tp_sampling_module.dist, "broadcast", broadcast)
    sampler = OrdinarySampler()
    return TPSamplerAuthority(sampler), sampler, draws, active


def test_output_rank_draws_once_and_followers_commit_the_same_tokens(monkeypatch):
    adapter, _, draws, active = _authority_harness(monkeypatch, rank_in_group=0)
    # Row 1 is an intermediate prefill chunk: the authority must keep its
    # no-token marker instead of sampling a token for it.
    logits = torch.tensor([[0.0, 1.0, 9.0], [4.0, 2.0, 1.0], [0.0, 5.0, 1.0]])
    output = adapter(logits, {"rank": 0, "sampled": [1, 0, 1]})
    assert draws == [0]
    assert output.sampled_token_ids.flatten().tolist() == [2, 0, 1]

    active["group"].rank_in_group = 1
    active["group"].rank = 9
    follower = adapter(logits, {"rank": 1, "sampled": [1, 0, 1]})
    assert draws == [0], "the follower must not consume RNG or draw independently"
    assert torch.equal(follower.sampled_token_ids, output.sampled_token_ids)
    assert torch.equal(follower.num_sampled, output.num_sampled)
    assert follower.num_sampled.tolist() == [1, 0, 1]
    assert torch.equal(follower.num_rejected, output.num_rejected)
    assert follower.logprobs_tensors is None and follower.num_nans is None


def test_sampler_authority_forwards_state_and_passes_single_rank_through(monkeypatch):
    adapter, sampler, draws, active = _authority_harness(monkeypatch, rank_in_group=0)
    assert adapter.penalties_state is sampler.penalties_state

    def refused(*args, **kwargs):
        raise AssertionError("a single-rank group must not broadcast")

    monkeypatch.setattr(tp_sampling_module.dist, "broadcast", refused)
    active["group"] = SimpleNamespace(
        world_size=1, rank_in_group=0, rank=3, ranks=[3], cpu_group=object()
    )
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: active["group"])
    logits = torch.tensor([[3.0, 1.0]])
    output = adapter(logits, {"rank": 0, "sampled": [1]})
    assert draws == [0]
    assert output.sampled_token_ids.flatten().tolist() == [0]
