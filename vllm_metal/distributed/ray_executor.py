# SPDX-License-Identifier: Apache-2.0
"""Ray executor integration for Metal tensor-parallel workers."""

from __future__ import annotations

import logging
import os
import time
import weakref
from concurrent.futures import InvalidStateError
from contextlib import suppress
from math import ceil
from types import FunctionType
from typing import TYPE_CHECKING

from vllm import envs
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.executor.ray_executor_v2 import RayExecutorV2
from vllm.v1.executor.ray_utils import ray

from vllm_metal import envs as metal_envs

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.worker.worker_base import WorkerWrapperBase
    from zmq import Socket

logger = logging.getLogger(__name__)

_WORKER_CLEANUP_TIMEOUT_SECONDS = 5
_RESPONSE_POLL_INTERVAL_MS = 100


def configure_tp_ray_shutdown_grace() -> None:
    """Reserve time for worker teardown when the frontend aborts requests."""
    # vLLM grants a process grace period for immediate request abort only
    # when this variable is set. Leave room for the cleanup RPC, the supported
    # Ray executor's ten-second monitor join, and process/queue teardown.
    os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "20")


def _shutdown_tp_worker(worker: WorkerWrapperBase) -> str | None:
    try:
        worker.shutdown()
    except Exception as error:
        # A failed RPC can return before its peers finish. Report errors as
        # replies so the executor still waits for every rank's cleanup attempt.
        logger.exception("Metal TP worker shutdown failed")
        return str(error)
    return None


class _TPResponseSocket:
    """Recheck Ray's failure state while the response thread owns the socket."""

    def __init__(self, socket: Socket, stopped: Callable[[], bool]) -> None:
        self._socket = socket
        self._stopped = stopped
        self.recv_multipart = socket.recv_multipart

    def poll(self, timeout: int | None = None) -> int:
        deadline = (
            time.monotonic() + timeout / 1000
            if timeout is not None and timeout >= 0
            else None
        )
        while not self._stopped():
            wait_ms = _RESPONSE_POLL_INTERVAL_MS
            if deadline is not None:
                remaining_ms = max(0, ceil((deadline - time.monotonic()) * 1000))
                wait_ms = min(wait_ms, remaining_ms)
            ready = self._socket.poll(timeout=wait_ms)
            if self._stopped():
                break
            if ready or (deadline is not None and time.monotonic() >= deadline):
                return ready

        raise RuntimeError(
            "Metal TP response wait cancelled after executor failure or shutdown"
        )


class MetalTPRayExecutor(RayExecutorV2):
    """Let the workers release native TP groups before Ray reaps the actors."""

    _workers_ready = False
    _worker_shutdown_started = False

    def _init_executor(self) -> None:
        bind_ip = metal_envs.VLLM_METAL_TP_RPC_BIND_IP
        if bind_ip is None:
            super()._init_executor()
        else:
            self._init_executor_with_rpc_bind_ip(bind_ip)
        self._workers_ready = True

    def _init_executor_with_rpc_bind_ip(self, bind_ip: str) -> None:
        # RayExecutorV2 constructs its broadcast queue inline. Give this one
        # initializer a private factory while leaving the module and actor
        # globals alone. Upstream owns placement, handles and reply queues.
        initialize = RayExecutorV2._init_executor
        namespace = initialize.__globals__
        message_queue = namespace["MessageQueue"]
        broadcast_queue = None

        class BroadcastQueueFactory(message_queue):  # type: ignore[valid-type]
            def __new__(cls, n_reader, n_local_reader, **kwargs):
                nonlocal broadcast_queue
                if broadcast_queue is None:
                    kwargs["connect_ip"] = bind_ip
                    broadcast_queue = message_queue(n_reader, n_local_reader, **kwargs)
                    return broadcast_queue
                return message_queue(n_reader, n_local_reader, **kwargs)

        initialize_with_bind_ip = FunctionType(
            initialize.__code__,
            {**namespace, "MessageQueue": BroadcastQueueFactory},
            argdefs=initialize.__defaults__,
            closure=initialize.__closure__,
        )
        initialize_with_bind_ip(self)
        if broadcast_queue is None or self.rpc_broadcast_mq is not broadcast_queue:
            raise RuntimeError("Could not configure the Ray RPC broadcast queue")

    def start_worker_monitor(self, inline=False) -> None:
        executor_ref = weakref.ref(self)

        def stopped() -> bool:
            executor = executor_ref()
            return executor is None or executor.is_failed or executor.shutting_down

        # Reader readiness has completed. Wrap waits for remote replies and
        # for local SHM overflow payloads. Retrying dequeue after a timeout
        # could skip an overflow marker already consumed from the ring.
        for queue in self.response_mqs:
            if queue.remote_socket is not None:
                queue.remote_socket = _TPResponseSocket(queue.remote_socket, stopped)
            if queue.local_socket is not None:
                queue.local_socket = _TPResponseSocket(queue.local_socket, stopped)
        super().start_worker_monitor(inline=inline)

    def collective_rpc(self, *args, **kwargs):
        try:
            result = super().collective_rpc(*args, **kwargs)
        except TimeoutError:
            self._mark_rpc_timeout()
            raise
        if isinstance(result, FutureWrapper):
            result.add_done_callback(self._check_rpc_timeout)
        return result

    def _check_rpc_timeout(self, future: FutureWrapper) -> None:
        if not future.cancelled() and isinstance(future.exception(), TimeoutError):
            self._mark_rpc_timeout()

    def _mark_rpc_timeout(self) -> None:
        # Responses have no call ID. The thread draining replies must stop
        # all pending RPCs before any of them can read this call's late reply.
        self.is_failed = True
        while self.futures_queue:
            future = self.futures_queue.pop()
            with suppress(InvalidStateError):
                future.set_exception(
                    RuntimeError("Metal TP RPC cancelled after a response timeout")
                )

    def shutdown(self) -> None:
        lock = getattr(self, "shutdown_lock", None)
        if lock is None:
            return
        with lock:
            if self.shutting_down or self._worker_shutdown_started:
                return
            self._worker_shutdown_started = True

        try:
            if (
                self._workers_ready
                and not self.is_failed
                and self.parallel_config.tensor_parallel_size > 1
                and ray is not None
                and ray.is_initialized()
            ):
                # The actors are executing run() already. Use the executor's
                # message queues to run cleanup on both worker threads.
                results = self.collective_rpc(
                    _shutdown_tp_worker,
                    timeout=min(
                        _WORKER_CLEANUP_TIMEOUT_SECONDS,
                        envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS,
                    ),
                )
                failures = {
                    rank: error
                    for rank, error in enumerate(results)
                    if error is not None
                }
                if failures:
                    logger.error("Metal TP worker cleanup failed: %s", failures)
                else:
                    logger.info("Metal TP worker cleanup acknowledged by every rank")
        except Exception:
            logger.exception("Metal TP worker cleanup could not be confirmed")
        finally:
            super().shutdown()
