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

from vllm_metal import tensor_bridge
from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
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
    with pytest.raises(NotImplementedError, match="all_reduce, all_gather and gather"):
        communicator.all_to_all_single(tensor)
    communicator.destroy()
    with pytest.raises(RuntimeError, match="before native TP group binding"):
        communicator.all_reduce(tensor)


@pytest.mark.parametrize(
    ("tp_size", "artifacts_available"),
    [(2, False), (2, True), (1, False)],
    ids=["tp2-missing", "tp2-ready", "tp1-defers-check"],
)
def test_mps_worker_checks_artifacts_before_binding_group_and_runner(
    monkeypatch, tp_size, artifacts_available
):
    import vllm.distributed.parallel_state as parallel_state

    import vllm_metal.pytorch_backend.worker as worker_module

    communicator = _communicator()
    tp = TensorParallelGroup(_ControlGroup(), 0, 2, (2, 5)) if tp_size == 2 else None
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
    monkeypatch.setattr(
        "vllm_metal.v1.worker.init_worker_distributed_environment", bootstrap
    )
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
    worker.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size)
    )
    worker.model_config = SimpleNamespace(seed=0)
    worker.rank = worker.local_rank = 0
    worker.distributed_init_method = "unused"
    worker.model_runner_cls = make_runner
    if tp_size == 1 or artifacts_available:
        worker.init_device()
        assert bootstrap_calls == [True]
        assert worker.model_runner is marker
        assert worker.tp is tp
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
    exports = []
    evaluated_with_input = []
    input_id = None
    evaluate = mx.eval

    def bridge_input(tensor, *, copy):
        nonlocal input_id
        copies.append(copy)
        value = mx.array(tensor.numpy())
        input_id = id(value)
        return value

    monkeypatch.setattr(tensor_bridge, "torch_to_mlx", bridge_input)

    def eval_with_input(*roots):
        evaluated_with_input.append(len(roots) == 2 and id(roots[-1]) == input_id)
        return evaluate(*roots)

    monkeypatch.setattr(mx, "eval", eval_with_input)

    def export(value, *, device):
        exports.append(device)
        return torch.from_numpy(np.array(value))

    monkeypatch.setattr(tensor_bridge, "mlx_to_torch", export)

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
    yield SimpleNamespace(
        communicator=communicator,
        copies=copies,
        exports=exports,
        evaluated_with_input=evaluated_with_input,
    )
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
    assert cpu_transport.evaluated_with_input == [True, True, True]
    assert cpu_transport.exports == [tensor.device, tensor.device]


def test_all_reduce_returns_a_result_without_overwriting_the_input(cpu_transport):
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    original = tensor.clone()
    result = cpu_transport.communicator.all_reduce(tensor)
    assert torch.equal(result, tensor * 2 + 10)
    assert torch.equal(tensor, original)
    assert cpu_transport.evaluated_with_input == [True]


def test_sampling_broadcast_transfers_int64_results_on_the_bound_cpu_stream(
    monkeypatch,
):
    leader, follower = (_communicator(rank) for rank in (0, 1))
    leader_group, follower_group = (_ControlGroup(rank) for rank in (0, 1))
    leader.bind(TensorParallelGroup(leader_group, 0, 2, (2, 5)))
    follower.bind(TensorParallelGroup(follower_group, 1, 2, (2, 5)))
    payload = torch.tensor([2**40, 1, -1], dtype=torch.int64)
    wire = []
    events = []
    original_eval = mx.eval

    def send(array, dst, *, group, stream):
        assert dst == 1 and group is leader_group and stream == mx.cpu
        assert array.dtype == mx.int64
        events.append("send")
        wire.append(array)
        return array

    def recv(shape, dtype, src, *, group, stream):
        assert src == 0 and group is follower_group and stream == mx.cpu
        assert shape == payload.shape and dtype == mx.int64
        events.append("recv")
        return wire.pop()

    def evaluate(*arrays):
        events.append("eval")
        return original_eval(*arrays)

    monkeypatch.setattr(mx.distributed, "send", send)
    monkeypatch.setattr(mx.distributed, "recv", recv)
    monkeypatch.setattr(mx, "eval", evaluate)
    with mx.stream(mx.cpu):
        assert leader.broadcast_sample_payload(payload) is payload
        received = follower.broadcast_sample_payload(torch.zeros_like(payload))
    assert received.dtype == torch.int64 and torch.equal(received, payload)
    assert events == ["send", "eval", "recv", "eval"]
