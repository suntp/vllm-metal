# SPDX-License-Identifier: Apache-2.0
"""Bootstrap contracts with fake MLX/Gloo peers: no GPU, network or model."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_metal.distributed import bootstrap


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
    monkeypatch.setattr(
        bootstrap,
        "tempfile",
        SimpleNamespace(mkstemp=lambda **kw: tempfile.mkstemp(dir=tmp_path, **kw)),
    )
    return mx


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
