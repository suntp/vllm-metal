# SPDX-License-Identifier: Apache-2.0
"""Bootstrap contracts with fake MLX/Gloo peers: no GPU, network or model."""

import json
import os
import sys
import tempfile
from contextlib import ExitStack
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_metal.distributed import bootstrap
from vllm_metal.distributed import tensor_parallel as tp_mod
from vllm_metal.distributed import worker as worker_dist


class _FakeGroup:
    def __init__(self, rank=1, size=2):
        self._rank, self._size = rank, size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


@pytest.fixture
def mlx(monkeypatch, tmp_path):
    """Only the external MLX API is replaced; bootstrap code runs unchanged."""
    mx = ModuleType("mlx.core")
    mx.distributed = SimpleNamespace(
        init=Mock(return_value=_FakeGroup()),
        all_gather=Mock(return_value=SimpleNamespace(tolist=lambda: [0, 17, 1, 29])),
    )
    mx.array = Mock(side_effect=lambda value, **_: value)
    mx.eval = Mock()
    mx.int32 = "int32"
    mx.cpu = "cpu"
    mx.random = SimpleNamespace()
    package = ModuleType("mlx")
    package.core = mx
    monkeypatch.setitem(sys.modules, "mlx", package)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(tp_mod, "_bootstrap_attempted", False)
    monkeypatch.setattr(
        bootstrap,
        "tempfile",
        SimpleNamespace(mkstemp=lambda **kw: tempfile.mkstemp(dir=tmp_path, **kw)),
    )
    return mx


@pytest.fixture
def control(monkeypatch):
    """Two nodes, both local_rank=0; rank 1 must still become MLX rank 1."""
    config = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        distributed_timeout_seconds=None,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        distributed_executor_backend="ray",
        world_size=2,
    )
    group = SimpleNamespace(
        rank=1,
        rank_in_group=1,
        local_rank=0,
        world_size=2,
        ranks=[0, 1],
        cpu_group=object(),
    )
    peers = [
        {
            "rank": i,
            "tp_rank": i,
            "ranks": (0, 1),
            "backend": "ring",
            "ip": ip,
            "base_port": 32323,
            "devices": None,
            "nonce": [17, 29][i],
        }
        for i, ip in enumerate(["10.0.0.9", "10.0.0.2"])
    ]

    def gather(output, value, *, group):
        assert group is control_group.cpu_group
        if isinstance(value, dict):
            assert value == peers[1]
            output[:] = deepcopy(peers)
        elif isinstance(value, bytes):
            output[:] = [b"ab", b"cd"]
        else:
            output[:] = [None, value]

    control_group = group
    monkeypatch.setattr(tp_mod.secrets, "randbits", lambda n: 29)
    monkeypatch.setattr(tp_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(tp_mod.dist, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(tp_mod.dist, "get_rank", lambda g=None: 1)
    monkeypatch.setattr(tp_mod.dist, "get_world_size", lambda g=None: 2)
    monkeypatch.setattr(tp_mod.dist, "get_process_group_ranks", lambda g: [0, 1])
    monkeypatch.setattr(tp_mod.dist, "all_gather_object", Mock(side_effect=gather))
    monkeypatch.setattr(tp_mod, "reserve_jaccl_devices", Mock())
    monkeypatch.setenv("VLLM_HOST_IP", "10.0.0.2")
    monkeypatch.delenv("VLLM_METAL_RING_BASE_PORT", raising=False)
    return SimpleNamespace(config=config, group=group, peers=peers)


def _init(control, **kwargs):
    return tp_mod.init_tensor_parallel_group(control.config, control.group, **kwargs)


class TestRingHosts:
    def test_single_node_distinct_ports(self, monkeypatch):
        monkeypatch.delenv("VLLM_METAL_RING_BASE_PORT", raising=False)
        assert bootstrap.ring_hosts(["10.0.0.5", "10.0.0.5"]) == [
            ["10.0.0.5:32323"],
            ["10.0.0.5:32324"],
        ]

    def test_multi_node_env_override(self, monkeypatch):
        monkeypatch.setenv("VLLM_METAL_RING_BASE_PORT", "40000")
        assert bootstrap.ring_hosts(["10.0.0.5", "10.0.0.6"]) == [
            ["10.0.0.5:40000"],
            ["10.0.0.6:40001"],
        ]

    @pytest.mark.parametrize(
        "port, message",
        [("80", "user-port range"), ("65535", "too high for the group size")],
    )
    def test_rejects_invalid_port_range(self, monkeypatch, port, message):
        monkeypatch.setenv("VLLM_METAL_RING_BASE_PORT", port)
        with pytest.raises(ValueError, match=message):
            bootstrap.ring_hosts(["10.0.0.5", "10.0.0.6"])


@pytest.mark.parametrize("fails", [False, True])
def test_ring_restores_environment_and_removes_hostfile(
    mlx, monkeypatch, tmp_path, fails
):
    inherited, unset = (
        ("MLX_HOSTFILE", "MLX_RANK") if fails else ("MLX_RANK", "MLX_HOSTFILE")
    )
    monkeypatch.setenv(inherited, "original")
    monkeypatch.delenv(unset, raising=False)
    error = RuntimeError("missing peer")

    def initialize(*, strict, backend):
        assert strict and backend == "ring"
        assert os.environ["MLX_RANK"] == "1"
        assert json.loads(Path(os.environ["MLX_HOSTFILE"]).read_text()) == [
            ["10.0.0.5:32323"],
            ["10.0.0.6:32324"],
        ]
        if fails:
            raise error
        return _FakeGroup()

    monkeypatch.delenv("VLLM_METAL_RING_BASE_PORT", raising=False)
    mlx.distributed.init.side_effect = initialize
    if fails:
        with pytest.raises(RuntimeError) as raised:
            bootstrap.init_ring_group(1, ["10.0.0.5", "10.0.0.6"])
        assert raised.value is error
    else:
        bootstrap.init_ring_group(1, ["10.0.0.5", "10.0.0.6"])
    assert os.environ[inherited] == "original"
    assert unset not in os.environ
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rank,size", [(0, 1), (0, 2), (1, 3)])
def test_ring_rejects_singleton_wrong_rank_or_size(mlx, rank, size, tmp_path):
    mlx.distributed.init.return_value = _FakeGroup(rank, size)
    with pytest.raises(RuntimeError, match="group identity mismatch"):
        bootstrap.init_ring_group(1, ["10.0.0.5", "10.0.0.6"])
    assert not list(tmp_path.iterdir())


def test_tp_binds_control_and_data_plane_member_order(control, mlx):
    def initialize(*, strict, backend):
        assert strict and backend == "ring"
        assert os.environ["MLX_RANK"] == "1"  # local_rank is 0 on both Macs
        assert json.loads(Path(os.environ["MLX_HOSTFILE"]).read_text()) == [
            ["10.0.0.9:32323"],
            ["10.0.0.2:32324"],
        ]
        return _FakeGroup()

    mlx.distributed.init.side_effect = initialize
    bound = _init(control)
    assert (bound.rank, bound.size, bound.ranks) == (1, 2, (0, 1))
    assert bound.group is mlx.distributed.all_gather.call_args.kwargs["group"]
    assert mlx.distributed.all_gather.call_args.args == ([1, 29],)
    tp_mod.reserve_jaccl_devices.assert_not_called()
    mlx.eval.assert_called_once()
    with pytest.raises(RuntimeError, match="restart worker"):
        _init(control)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("distributed_executor_backend", "uni"),
        ("world_size", 4),
    ],
)
def test_tp_rejects_unsupported_layout_before_collectives(control, mlx, field, value):
    setattr(control.config, field, value)
    with pytest.raises(NotImplementedError):
        _init(control)
    tp_mod.dist.all_gather_object.assert_not_called()
    mlx.distributed.init.assert_not_called()


def test_tp_requires_initialized_parallel_state(control, mlx, monkeypatch):
    monkeypatch.setattr(tp_mod.dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="Initialize vLLM parallel_state"):
        _init(control)
    mlx.distributed.init.assert_not_called()


def test_tp_rejects_control_group_order_mismatch(control, mlx, monkeypatch):
    monkeypatch.setattr(tp_mod.dist, "get_process_group_ranks", lambda g: [1, 0])
    with pytest.raises(RuntimeError, match="member order"):
        _init(control)
    mlx.distributed.init.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("rank", 1),
        ("tp_rank", 1),
        ("ranks", (1, 0)),
        ("backend", "jaccl"),
        ("base_port", 40000),
        ("ip", ""),
    ],
)
def test_tp_rejects_inconsistent_peer_configuration(control, mlx, field, value):
    control.peers[0][field] = value
    with pytest.raises(RuntimeError, match="inconsistent identity or bootstrap"):
        _init(control)
    mlx.distributed.init.assert_not_called()


def test_tp_missing_peer_does_not_fall_back(control, mlx):
    error = RuntimeError("Gloo peer timed out")
    tp_mod.dist.all_gather_object.side_effect = error
    with pytest.raises(RuntimeError, match="every TP peer") as raised:
        _init(control)
    assert raised.value.__cause__ is error
    mlx.distributed.init.assert_not_called()


def test_tp_rejects_colocated_workers(control, mlx):
    control.peers[0]["ip"] = control.peers[1]["ip"]
    with pytest.raises(ValueError, match="one worker per node"):
        _init(control)
    mlx.distributed.init.assert_not_called()


@pytest.mark.parametrize(
    "members", [[1, 29, 0, 17], [0, 18, 1, 29]], ids=["rank-order", "stale-peer"]
)
def test_tp_rejects_wrong_mlx_collective_order(control, mlx, members):
    mlx.distributed.all_gather.return_value.tolist = lambda: members
    with pytest.raises(RuntimeError, match="collective member order"):
        _init(control)
    with pytest.raises(RuntimeError, match="restart worker"):
        _init(control)


def _jaccl_topology(control):
    topology = {
        "10.0.0.2": {"10.0.0.9": "rdma_en7"},
        "10.0.0.9": {"10.0.0.2": "rdma_en5"},
    }
    for peer in control.peers:
        peer.update(backend="jaccl", base_port=None, devices=topology[peer["ip"]])
    return topology


@pytest.mark.parametrize("fails", [False, True])
def test_jaccl_uses_tp_order_gloo_bytes_and_restores_state(
    control, mlx, monkeypatch, tmp_path, fails
):
    topology = _jaccl_topology(control)
    monkeypatch.setenv("VLLM_METAL_RING_BASE_PORT", "unused-by-jaccl")
    names = [
        "MLX_RANK",
        "MLX_IBV_DEVICES",
        "MLX_JACCL_COORDINATOR",
        "JACCL_RANK",
        "JACCL_IBV_DEVICES",
        "JACCL_COORDINATOR",
        "JACCL_RING",
        "MLX_JACCL_RING",
    ]
    for name in names:
        monkeypatch.setenv(name, f"old-{name}")

    def initialize(*, strict, backend, all_gather_factory):
        assert strict and backend == "jaccl"
        assert os.environ["MLX_RANK"] == "1"
        assert all(name not in os.environ for name in names[2:])
        assert json.loads(Path(os.environ["MLX_IBV_DEVICES"]).read_text()) == [
            [None, "rdma_en5"],
            ["rdma_en7", None],
        ]
        with pytest.raises(RuntimeError, match="bootstrap identity"):
            all_gather_factory(0, 2)
        assert all_gather_factory(1, 2)(b"cd", 2) == b"abcd"
        if fails:
            raise RuntimeError("RDMA connection failed")
        return _FakeGroup()

    mlx.distributed.init.side_effect = initialize
    if fails:
        with pytest.raises(RuntimeError, match="RDMA connection failed"):
            _init(control, backend="jaccl", jaccl_devices=topology)
        with pytest.raises(RuntimeError, match="restart worker"):
            _init(control, backend="jaccl", jaccl_devices=topology)
    else:
        assert _init(control, backend="jaccl", jaccl_devices=topology).rank == 1
    assert all(os.environ[name] == f"old-{name}" for name in names)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "first,second",
    [
        (["rdma_en5"], "rdma_en7"),
        (["rdma_en6", "rdma_en1"], ["rdma_en7", "rdma_en2"]),
    ],
    ids=["singleton-list-and-string", "two-ordered-wires"],
)
def test_jaccl_preserves_device_lists_through_native_json(control, mlx, first, second):
    topology = _jaccl_topology(control)
    topology["10.0.0.9"]["10.0.0.2"] = first
    topology["10.0.0.2"]["10.0.0.9"] = second
    expected = [[None, deepcopy(first)], [deepcopy(second), None]]
    backend, devices = tp_mod.tensor_parallel_options(
        {"tensor_parallel": {"backend": "jaccl", "jaccl_devices": topology}}
    )

    def initialize(**kwargs):
        assert json.loads(Path(os.environ["MLX_IBV_DEVICES"]).read_text()) == expected
        return _FakeGroup()

    mlx.distributed.init.side_effect = initialize
    assert _init(control, backend=backend, jaccl_devices=devices).rank == 1
    tp_mod.reserve_jaccl_devices.assert_called_once_with(
        [second] if isinstance(second, str) else second
    )
    mlx.distributed.init.assert_called_once()


def test_jaccl_peer_restart_failure_stops_before_native_init(control, mlx):
    gather = tp_mod.dist.all_gather_object.side_effect

    def peer_rejected(output, value, *, group):
        gather(output, value, group=group)
        if value is None:
            output[0] = "RDMA interface rdma_en5 still has user queue pairs 0x77"

    tp_mod.dist.all_gather_object.side_effect = peer_rejected
    with pytest.raises(RuntimeError, match=r"rank 0 \(10\.0\.0\.9\).*rdma_en5.*0x77"):
        _init(control, backend="jaccl", jaccl_devices=_jaccl_topology(control))

    tp_mod.reserve_jaccl_devices.assert_called_once_with(["rdma_en7"])
    mlx.distributed.init.assert_not_called()
    assert not tp_mod._bootstrap_attempted


def test_jaccl_reports_local_restart_failure_through_gloo(control, mlx):
    tp_mod.reserve_jaccl_devices.side_effect = RuntimeError("TP worker PID 99")
    with pytest.raises(RuntimeError, match=r"rank 1 \(10\.0\.0\.2\).*PID 99"):
        _init(control, backend="jaccl", jaccl_devices=_jaccl_topology(control))

    assert tp_mod.dist.all_gather_object.call_args.args[1] == (
        "RuntimeError: TP worker PID 99"
    )
    mlx.distributed.init.assert_not_called()


@pytest.mark.parametrize(
    "devices",
    [
        None,
        7,
        "",
        " \t",
        "rdma en5",
        "rdma_en5\0",
        [],
        ["rdma_en5", ""],
        ["rdma_en5", 7],
        [["rdma_en5"]],
        ("rdma_en5",),
        ["rdma_en5", "rdma_en5"],
    ],
)
def test_jaccl_rejects_invalid_wires_before_native_init(control, mlx, devices):
    topology = _jaccl_topology(control)
    topology["10.0.0.9"]["10.0.0.2"] = devices
    topology["10.0.0.2"]["10.0.0.9"] = devices
    with pytest.raises(ValueError, match="tensor_parallel.jaccl_devices"):
        tp_mod.tensor_parallel_options(
            {"tensor_parallel": {"backend": "jaccl", "jaccl_devices": topology}}
        )
    with pytest.raises(ValueError, match="tensor_parallel.jaccl_devices"):
        _init(control, backend="jaccl", jaccl_devices=topology)
    mlx.distributed.init.assert_not_called()
    assert not tp_mod._bootstrap_attempted


def test_jaccl_rejects_peer_wire_count_mismatch_before_native_init(control, mlx):
    topology = _jaccl_topology(control)
    topology["10.0.0.9"]["10.0.0.2"] = ["rdma_en6", "rdma_en1"]
    with pytest.raises(ValueError, match="same wire count"):
        tp_mod.tensor_parallel_options(
            {"tensor_parallel": {"backend": "jaccl", "jaccl_devices": topology}}
        )
    with pytest.raises(ValueError, match="same wire count"):
        _init(control, backend="jaccl", jaccl_devices=topology)
    mlx.distributed.init.assert_not_called()


def test_jaccl_rejects_unequal_mesh_edges_even_when_reciprocal_counts_match():
    # MLX takes the minimum across the entire mesh, not just each node pair.
    topology = {
        "a": {"b": ["a1", "a2"], "c": "a3"},
        "b": {"a": ["b1", "b2"], "c": "b3"},
        "c": {"a": "c1", "b": "c2"},
    }
    with pytest.raises(ValueError, match="same wire count"):
        tp_mod.tensor_parallel_options(
            {"tensor_parallel": {"backend": "jaccl", "jaccl_devices": topology}}
        )
    with pytest.raises(ValueError, match="same wire count"):
        tp_mod._jaccl_matrix(
            [{"ip": ip, "devices": row} for ip, row in topology.items()]
        )


def test_jaccl_rejects_missing_device_instead_of_guessing(control, mlx):
    topology = _jaccl_topology(control)
    topology["10.0.0.9"].clear()
    with pytest.raises(ValueError, match="explicit RDMA devices"):
        _init(control, backend="jaccl", jaccl_devices=topology)
    mlx.distributed.init.assert_not_called()


def test_jaccl_rejects_malformed_bootstrap_bytes(control):
    tp_mod.dist.all_gather_object.side_effect = lambda out, value, **_: out.__setitem__(
        slice(None), [b"a", b"cd"]
    )
    with pytest.raises(RuntimeError, match="invalid peer byte lengths"):
        tp_mod._jaccl_all_gather_factory(control.group)(1, 2)(b"cd", 2)


def test_jaccl_rejects_singleton_and_cleans_state(control, mlx, tmp_path):
    topology = _jaccl_topology(control)
    mlx.distributed.init.return_value = _FakeGroup(0, 1)
    with pytest.raises(RuntimeError, match="group identity mismatch"):
        _init(control, backend="jaccl", jaccl_devices=topology)
    assert not list(tmp_path.iterdir())
    mlx.distributed.all_gather.assert_not_called()


@pytest.fixture
def upstream(monkeypatch, control):
    """Mock vLLM lifecycle calls without importing model/device dependencies."""
    events = []
    distributed = ModuleType("vllm.distributed")
    state = ModuleType("vllm.distributed.parallel_state")
    distributed.init_distributed_environment = Mock(
        side_effect=lambda *a, **kw: events.append("gloo")
    )
    distributed.ensure_model_parallel_initialized = Mock(
        side_effect=lambda *a: events.append("parallel_state")
    )
    state.get_tp_group = Mock(return_value=control.group)
    state.model_parallel_is_initialized = lambda: "parallel_state" in events
    monkeypatch.setattr(tp_mod.dist, "is_initialized", lambda: "gloo" in events)
    state.destroy_model_parallel = Mock(
        side_effect=lambda: events.append("destroy_model")
    )
    state.destroy_distributed_environment = Mock(
        side_effect=lambda: events.append("destroy_world")
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", state)
    return SimpleNamespace(events=events, distributed=distributed, state=state)


def _init_worker(control, **kwargs):
    return worker_dist.init_worker_distributed_environment(
        SimpleNamespace(parallel_config=control.config, additional_config={}),
        1,
        "tcp://head:1234",
        0,
        **kwargs,
    )


def test_worker_initializes_vllm_before_mlx(control, mlx, upstream):
    control.config.distributed_timeout_seconds = 17

    def initialize(**kwargs):
        assert upstream.events == ["gloo", "parallel_state"]
        upstream.events.append("mlx")
        return _FakeGroup()

    mlx.distributed.init.side_effect = initialize
    assert _init_worker(control, tensor_parallel_backend="ring").rank == 1
    upstream.distributed.init_distributed_environment.assert_called_once_with(
        2, 1, "tcp://head:1234", 0, backend="gloo", timeout=timedelta(seconds=17)
    )
    upstream.distributed.ensure_model_parallel_initialized.assert_called_once_with(2, 1)
    assert upstream.events == ["gloo", "parallel_state", "mlx"]


@pytest.mark.parametrize("fails_at", ["gloo", "parallel_state", "mlx"])
def test_worker_cleans_partial_startup_and_preserves_error(
    control, mlx, upstream, fails_at
):
    error = RuntimeError("bootstrap failed")
    calls = {
        "gloo": upstream.distributed.init_distributed_environment,
        "parallel_state": upstream.distributed.ensure_model_parallel_initialized,
        "mlx": mlx.distributed.init,
    }
    calls[fails_at].side_effect = error
    # Teardown must continue even when destruction of a partial group fails.
    upstream.state.destroy_model_parallel.side_effect = RuntimeError("partial group")
    with pytest.raises(RuntimeError) as raised:
        _init_worker(control, tensor_parallel_backend="ring")
    assert raised.value is error
    if fails_at == "gloo":
        upstream.state.destroy_model_parallel.assert_not_called()
    else:
        upstream.state.destroy_model_parallel.assert_called_once()
    upstream.state.destroy_distributed_environment.assert_called_once()


def test_worker_serving_defaults_to_ring(control, mlx, upstream):
    assert _init_worker(control).rank == 1
    assert upstream.events == ["gloo", "parallel_state"]
    mlx.distributed.init.assert_called_once_with(strict=True, backend="ring")


def test_failed_worker_rebind_preserves_the_live_control_groups(control, mlx, upstream):
    _init_worker(control)
    with pytest.raises(RuntimeError, match="already attempted"):
        _init_worker(control)
    upstream.state.destroy_model_parallel.assert_not_called()
    upstream.state.destroy_distributed_environment.assert_not_called()


def test_worker_releases_its_model_groups_over_a_borrowed_world(control, mlx, upstream):
    upstream.events.append("gloo")
    with ExitStack() as owner:
        assert _init_worker(control, tp_cleanup=owner).size == 2
        upstream.state.destroy_model_parallel.assert_not_called()
    upstream.state.destroy_model_parallel.assert_called_once()
    upstream.state.destroy_distributed_environment.assert_not_called()


def test_worker_serving_passes_jaccl_topology(control, upstream, monkeypatch):
    topology = {"node-a": {"node-b": "rdma_en6"}, "node-b": {"node-a": "rdma_en6"}}
    initialize = Mock(return_value="bound")
    monkeypatch.setattr(worker_dist, "init_tensor_parallel_group", initialize)
    result = worker_dist.init_worker_distributed_environment(
        SimpleNamespace(
            parallel_config=control.config,
            additional_config={
                "tensor_parallel": {"backend": "jaccl", "jaccl_devices": topology}
            },
        ),
        1,
        "tcp://head:1234",
        0,
    )
    assert result == "bound"
    initialize.assert_called_once_with(
        control.config, control.group, backend="jaccl", jaccl_devices=topology
    )


@pytest.mark.parametrize(
    "options",
    [
        None,
        {"backend": "mpi"},
        {"backend": "jaccl"},
        {"jaccl_devices": {}},
        {"typo": 1},
    ],
)
def test_serving_rejects_invalid_bootstrap_options(options):
    with pytest.raises(ValueError, match="tensor_parallel"):
        tp_mod.tensor_parallel_options({"tensor_parallel": options})


def test_worker_tp1_keeps_existing_control_plane_only(control, mlx, upstream):
    control.config.tensor_parallel_size = control.config.world_size = 1
    assert _init_worker(control) is None
    assert upstream.events == ["gloo", "parallel_state"]
    mlx.distributed.init.assert_not_called()
