# SPDX-License-Identifier: Apache-2.0
"""Ray executor teardown for Metal tensor-parallel workers."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from vllm import envs
from vllm.v1.executor.ray_executor_v2 import RayExecutorV2
from vllm.v1.executor.ray_utils import ray

if TYPE_CHECKING:
    from vllm.v1.worker.worker_base import WorkerWrapperBase

logger = logging.getLogger(__name__)

_WORKER_CLEANUP_TIMEOUT_SECONDS = 5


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


class MetalTPRayExecutor(RayExecutorV2):
    """Let the workers release native TP groups before Ray reaps the actors."""

    _workers_ready = False
    _worker_shutdown_started = False

    def _init_executor(self) -> None:
        super()._init_executor()
        self._workers_ready = True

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
