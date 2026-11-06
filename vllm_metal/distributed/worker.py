# SPDX-License-Identifier: Apache-2.0
"""Control-plane initialization shared by Metal workers and group-only tests."""

from __future__ import annotations

import logging
from collections.abc import Mapping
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


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str,
    local_rank: int,
    *,
    tensor_parallel_backend: str | None = None,
    jaccl_devices: Mapping[str, Mapping[str, str | list[str]]] | None = None,
) -> TensorParallelGroup | None:
    """Initialize control groups and bind TP using the admitted serving options.

    An explicit backend also supports group-only diagnostics without a runner.
    """
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.distributed.parallel_state import get_tp_group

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

    try:
        init_distributed_environment(
            parallel_config.world_size,
            rank,
            distributed_init_method,
            local_rank,
            backend="gloo",
        )
        ensure_model_parallel_initialized(
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
        )
        if use_tp:
            return init_tensor_parallel_group(
                parallel_config,
                get_tp_group(),
                backend=tensor_parallel_backend,
                jaccl_devices=jaccl_devices,
            )
    except BaseException:
        # Preserve the bootstrap failure even if a partly initialized control
        # group also fails teardown. Native MLX resources end with the worker.
        shutdown_distributed_environment()
        raise
    return None


def shutdown_distributed_environment() -> None:
    """Release vLLM groups without masking an earlier worker failure."""
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    for destroy in (destroy_model_parallel, destroy_distributed_environment):
        try:
            destroy()
        except Exception:
            logger.exception("Distributed worker cleanup failed; continuing teardown")
