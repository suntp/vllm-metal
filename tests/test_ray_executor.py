# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Metal TP Ray executor integration."""

from __future__ import annotations

import os
from functools import partial
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("override,expected", [(None, 20), ("27", 27)])
def test_ray_tp_shutdown_grace_does_not_change_request_timeout(
    monkeypatch, override, expected
):
    pytest.importorskip("ray")
    pytest.importorskip("vllm")
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    from vllm_metal.distributed.ray_executor import configure_tp_ray_shutdown_grace

    name = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.delenv(name, raising=False)
    if override is not None:
        monkeypatch.setenv(name, override)

    configure_tp_ray_shutdown_grace()

    assert os.environ[name] == str(expected)
    assert get_engine_process_shutdown_timeout(0, 0) == expected
    assert get_engine_process_shutdown_timeout(7, 3) == 3


@pytest.mark.parametrize("bind_ip", [None, "169.254.1.1"])
def test_ray_tp_broadcast_queue_uses_optional_bind_ip(monkeypatch, bind_ip):
    pytest.importorskip("ray")
    pytest.importorskip("vllm")
    from vllm.v1.executor import ray_executor_v2

    from vllm_metal.distributed.ray_executor import MetalTPRayExecutor

    ray_ip = "192.168.1.20"
    name = "VLLM_METAL_TP_RPC_BIND_IP"
    if bind_ip is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, bind_ip)
    monkeypatch.setattr(ray_executor_v2, "initialize_ray_cluster", lambda _: None)
    monkeypatch.setattr(
        ray_executor_v2,
        "get_bundles_sorted_by_node",
        lambda _: [(0, "driver", ray_ip), (1, "peer", "192.168.1.21")],
    )
    monkeypatch.delenv("VLLM_RAY_BUNDLE_INDICES", raising=False)
    ray = ray_executor_v2.ray
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: ray_ip)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "driver"),
    )

    class StopBeforeActorStartupError(Exception):
        pass

    class Queue:
        def __init__(self, n_reader, n_local_reader, *, connect_ip, **kwargs):
            self.binding = (n_reader, n_local_reader, connect_ip)

        def export_handle(self):
            # Stop the genuine vLLM initializer before starting Ray actors.
            raise StopBeforeActorStartupError

    monkeypatch.setattr(ray_executor_v2, "MessageQueue", Queue)
    executor = object.__new__(MetalTPRayExecutor)
    executor.parallel_config = SimpleNamespace(
        placement_group=None,
        world_size=2,
        local_world_size=1,
        nnodes_within_dp=1,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    try:
        with pytest.raises(StopBeforeActorStartupError):
            executor._init_executor()
        assert type(executor.rpc_broadcast_mq) is Queue
        assert executor.rpc_broadcast_mq.binding == (2, 1, bind_ip or ray_ip)
        assert ray_executor_v2.MessageQueue is Queue
        assert ray.util.get_node_ip_address() == ray_ip
    finally:
        executor._finalizer.detach()


@pytest.fixture
def executor_and_events(monkeypatch):
    ray = pytest.importorskip("ray")
    pytest.importorskip("vllm")
    from vllm_metal.distributed.ray_executor import MetalTPRayExecutor

    events = []
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "kill", lambda actor: events.append(("kill", actor)))
    executor = object.__new__(MetalTPRayExecutor)
    executor.shutdown_lock = Lock()
    executor.shutting_down = False
    executor._workers_ready = True
    executor.is_failed = False
    executor.parallel_config = SimpleNamespace(tensor_parallel_size=2)
    executor.ray_worker_handles = [
        SimpleNamespace(actor=rank, rank=rank) for rank in range(2)
    ]
    executor.rpc_broadcast_mq = SimpleNamespace(
        shutdown=lambda: events.append(("close broadcast", None))
    )
    executor.response_mqs = []
    return executor, events


@pytest.mark.parametrize("rank_zero_error", [False, True])
def test_ray_shutdown_waits_for_both_tp_workers(
    executor_and_events, rank_zero_error, caplog
):
    executor, events = executor_and_events

    def worker_shutdown(rank):
        events.append(("cleanup", rank))
        if rank == 0:
            # A concurrent shutdown caller must not begin actor reaping.
            executor.shutdown()
            if rank_zero_error:
                raise RuntimeError("rank zero cleanup error")

    def rpc(method, *, timeout):
        assert 0 < timeout <= 5
        return [
            method(SimpleNamespace(shutdown=partial(worker_shutdown, rank)))
            for rank in range(2)
        ]

    executor.collective_rpc = rpc
    executor.shutdown()
    executor.shutdown()

    assert events == [
        ("cleanup", 0),
        ("cleanup", 1),
        ("kill", 0),
        ("kill", 1),
        ("close broadcast", None),
    ]
    if rank_zero_error:
        assert "Metal TP worker cleanup failed: {0: 'rank zero cleanup error'}" in (
            caplog.text
        )


def test_ray_shutdown_skips_unready_workers(executor_and_events):
    executor, events = executor_and_events
    executor._workers_ready = False
    executor.collective_rpc = Mock()

    executor.shutdown()

    executor.collective_rpc.assert_not_called()
    assert events == [("kill", 0), ("kill", 1), ("close broadcast", None)]


def test_ray_shutdown_reaps_actors_if_cleanup_rpc_times_out(
    executor_and_events, caplog
):
    executor, events = executor_and_events
    executor.collective_rpc = Mock(side_effect=TimeoutError)

    executor.shutdown()

    assert events == [("kill", 0), ("kill", 1), ("close broadcast", None)]
    assert "Metal TP worker cleanup could not be confirmed" in caplog.text
