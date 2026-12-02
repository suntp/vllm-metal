# SPDX-License-Identifier: Apache-2.0
"""Control-plane initialization shared by Metal workers and group-only tests."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING

from vllm_metal.distributed.tensor_parallel import (
    TensorParallelGroup,
    init_tensor_parallel_group,
    tensor_parallel_options,
    validate_tensor_parallel_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)


def _release_group(
    destroy: Callable[[], None], exc_type: type[BaseException] | None, *_: object
) -> None:
    """ExitStack callback: report cleanup errors without masking a worker failure."""
    try:
        destroy()
    except Exception:
        if exc_type is None:
            raise
        logger.exception("Distributed cleanup failed while handling a worker error")


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str,
    local_rank: int,
    *,
    tensor_parallel_backend: str | None = None,
    jaccl_devices: Mapping[str, Mapping[str, str | list[str]]] | None = None,
    tp_cleanup: ExitStack | None = None,
) -> TensorParallelGroup | None:
    """Initialize control groups and bind TP using the admitted serving options.

    On success, transfer newly created TP control groups to the worker's cleanup
    stack. Callers without a stack retain responsibility for ordinary teardown.
    """
    import torch.distributed as dist
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        model_parallel_is_initialized,
    )

    parallel_config = vllm_config.parallel_config
    use_tp = parallel_config.tensor_parallel_size > 1
    if use_tp:
        validate_tensor_parallel_config(parallel_config)
        if tensor_parallel_backend is None:
            tensor_parallel_backend, jaccl_devices = tensor_parallel_options(
                vllm_config.additional_config
            )
        if tensor_parallel_backend not in ("ring", "jaccl"):
            raise ValueError("tensor_parallel_backend must be 'ring' or 'jaccl'")
    elif tensor_parallel_backend is not None:
        raise ValueError("tensor_parallel_backend requires tensor_parallel_size > 1")

    with ExitStack() as rollback:
        if not dist.is_initialized():
            rollback.push(partial(_release_group, destroy_distributed_environment))
        init_distributed_environment(
            parallel_config.world_size,
            rank,
            distributed_init_method,
            local_rank,
            backend="gloo",
            timeout=(
                timedelta(seconds=parallel_config.distributed_timeout_seconds)
                if parallel_config.distributed_timeout_seconds is not None
                else None
            ),
        )
        if not model_parallel_is_initialized():
            rollback.push(partial(_release_group, destroy_model_parallel))
        ensure_model_parallel_initialized(
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
        )
        tp = None
        if use_tp:
            tp = init_tensor_parallel_group(
                parallel_config,
                get_tp_group(),
                backend=tensor_parallel_backend,
                jaccl_devices=jaccl_devices,
            )
        owned = rollback.pop_all()
        if tp is not None and tp_cleanup is not None:
            tp_cleanup.enter_context(owned)
        return tp
