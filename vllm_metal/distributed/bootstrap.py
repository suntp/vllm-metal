# SPDX-License-Identifier: Apache-2.0
"""Shared MLX bootstrap state for the existing worker processes."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import vllm_metal.envs as envs

if TYPE_CHECKING:
    from mlx.core.distributed import Group

logger = logging.getLogger(__name__)


def ring_hosts(peer_ips: list[str]) -> list[list[str]]:
    """Use the existing PP port convention, in communication-group order."""
    base_port = envs.VLLM_METAL_RING_BASE_PORT
    max_port = base_port + len(peer_ips) - 1
    if not peer_ips or any(not ip for ip in peer_ips):
        raise ValueError("MLX ring requires a nonempty IP for every peer")
    if max_port > 65535:
        raise ValueError(
            "VLLM_METAL_RING_BASE_PORT is too high for the group size: "
            f"base {base_port} with {len(peer_ips)} ranks would use port {max_port}"
        )
    return [[f"{ip}:{base_port + r}"] for r, ip in enumerate(peer_ips)]


@contextmanager
def bootstrap_environment(
    file_variable: str, contents: Any, variables: dict[str, str | None]
) -> Iterator[None]:
    """Restore the environment and remove the JSON file even if init fails."""
    previous = {name: os.environ.get(name) for name in (*variables, file_variable)}
    fd, path = tempfile.mkstemp(prefix="mlx_group_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(contents, f)
        for name, value in {**variables, file_variable: path}.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def validate_group(group: Group, rank: int, size: int, backend: str) -> None:
    if (group.rank(), group.size()) != (rank, size):
        raise RuntimeError(
            f"MLX {backend} group identity mismatch: got rank={group.rank()}, "
            f"size={group.size()}; expected rank={rank}, size={size}. "
            "Check peer connectivity and bootstrap configuration; restart workers "
            "in fresh processes (MLX caches backend groups)."
        )


def init_ring_group(rank: int, peer_ips: list[str]) -> Group:
    """Bootstrap PP or TP through the same ring hostfile path."""
    import mlx.core as mx

    hosts = ring_hosts(peer_ips)
    if not 0 <= rank < len(peer_ips):
        raise ValueError(
            f"MLX ring rank {rank} is outside the group of {len(peer_ips)}"
        )
    with bootstrap_environment("MLX_HOSTFILE", hosts, {"MLX_RANK": str(rank)}):
        logger.info(
            "MLX ring bootstrap: rank=%d/%d hosts=%s hostfile=%s",
            rank,
            len(hosts),
            [host[0] for host in hosts],
            os.environ["MLX_HOSTFILE"],
        )
        group = mx.distributed.init(strict=True, backend="ring")
        validate_group(group, rank, len(peer_ips), "ring")
        return group
