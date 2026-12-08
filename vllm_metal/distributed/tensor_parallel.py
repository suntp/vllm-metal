# SPDX-License-Identifier: Apache-2.0
"""Bind an MLX group to an initialized vLLM TP group."""

from __future__ import annotations

import faulthandler
import logging
import secrets
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch.distributed as dist

import vllm_metal.envs as envs
from vllm_metal.distributed.bootstrap import (
    bootstrap_environment,
    init_ring_group,
    validate_group,
)
from vllm_metal.distributed.rdma_restart import reserve_jaccl_devices

if TYPE_CHECKING:
    import torch
    from mlx.core.distributed import Group
    from vllm.config import ParallelConfig
    from vllm.distributed.parallel_state import GroupCoordinator

# MLX caches native backend groups. After a native initialization attempt,
# the next bootstrap requires a fresh worker, including on failure.
_bootstrap_attempted = False
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorParallelGroup:
    group: Group
    rank: int
    size: int
    ranks: tuple[int, ...]
    backend: str = "ring"

    def broadcast_sample_payload(self, payload: torch.Tensor) -> torch.Tensor:
        """Exchange a packed CPU sampling payload on the bound JACCL stream."""
        import mlx.core as mx
        import torch

        from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

        if self.size != 2:
            raise RuntimeError("Native sampling broadcast requires a bound TP2 group")
        if (
            payload.device.type != "cpu"
            or payload.dtype != torch.int64
            or payload.ndim != 1
            or payload.numel() == 0
            or not payload.is_contiguous()
        ):
            raise ValueError(
                "Native sampling broadcast requires a contiguous CPU int64 row"
            )
        if self.rank == 0:
            shared = torch_to_mlx(payload)
            sent = mx.distributed.send(shared, 1, group=self.group, stream=mx.cpu)
            mx.eval(sent, shared)
            return payload

        received = mx.distributed.recv(
            payload.shape, mx.int64, 0, group=self.group, stream=mx.cpu
        )
        mx.eval(received)
        return mlx_to_torch(received, device="cpu")


def _validate_jaccl_wires(rows: Iterable[Mapping[str, str | list[str]]]) -> None:
    """Reject invalid wires and counts that MLX's mesh would silently truncate."""
    wire_count = None
    for row in rows:
        for devices in row.values():
            names = [devices] if isinstance(devices, str) else devices
            if (
                not isinstance(names, list)
                or not names
                or any(
                    not isinstance(name, str)
                    or not name
                    or any(char.isspace() or char == "\0" for char in name)
                    for name in names
                )
            ):
                raise ValueError(
                    "tensor_parallel.jaccl_devices entries must be nonempty RDMA "
                    "device-name strings or nonempty lists of such strings; "
                    "names cannot contain whitespace or NUL"
                )
            if len(set(names)) != len(names):
                raise ValueError(
                    "tensor_parallel.jaccl_devices cannot contain duplicate "
                    "RDMA devices for a source/destination pair"
                )
            if wire_count is None:
                wire_count = len(names)
            elif len(names) != wire_count:
                raise ValueError(
                    "tensor_parallel.jaccl_devices requires the same wire count "
                    "for every source/destination pair"
                )


def tensor_parallel_options(
    additional_config: dict[str, Any],
) -> tuple[str, dict[str, dict[str, str | list[str]]] | None]:
    """Read the shared platform/worker bootstrap options; ring is the default."""
    options = additional_config.get("tensor_parallel", {})
    if not isinstance(options, dict) or options.keys() - {"backend", "jaccl_devices"}:
        raise ValueError("tensor_parallel options are backend and jaccl_devices")
    backend = options.get("backend", "ring")
    if backend not in ("ring", "jaccl"):
        raise ValueError("tensor_parallel.backend must be 'ring' or 'jaccl'")
    devices = options.get("jaccl_devices")
    if backend == "jaccl":
        if (
            not isinstance(devices, dict)
            or not devices
            or any(
                not isinstance(ip, str)
                or not isinstance(row, dict)
                or not row
                or any(not isinstance(peer, str) for peer in row)
                for ip, row in devices.items()
            )
        ):
            raise ValueError(
                "tensor_parallel.jaccl_devices requires source/destination IP "
                "mappings to RDMA device names or ordered lists of names"
            )
        _validate_jaccl_wires(devices.values())
    elif devices is not None:
        raise ValueError("tensor_parallel.jaccl_devices requires backend='jaccl'")
    return backend, devices


def validate_tensor_parallel_config(parallel_config: ParallelConfig) -> None:
    """Reject unsupported layouts before entering any rendezvous."""
    if parallel_config.tensor_parallel_size <= 1:
        raise ValueError(
            "MLX TP group initialization requires tensor_parallel_size > 1"
        )
    if parallel_config.distributed_executor_backend == "uni":
        raise NotImplementedError(
            "Metal tensor parallelism requires 'mp' or 'ray'; 'uni' runs a "
            "single process and cannot place TP workers."
        )
    executor = parallel_config.distributed_executor_backend
    if executor not in ("mp", "ray") and not (
        isinstance(executor, type) and parallel_config.use_ray
    ):
        raise NotImplementedError("MLX TP group initialization requires 'mp' or 'ray'")
    if (
        parallel_config.pipeline_parallel_size != 1
        or parallel_config.data_parallel_size != 1
        or parallel_config.prefill_context_parallel_size != 1
        or parallel_config.decode_context_parallel_size != 1
        or parallel_config.world_size != parallel_config.tensor_parallel_size
    ):
        raise NotImplementedError(
            "MLX TP requires PP=DP=PCP=DCP=1 and world_size=TP: "
            "MLX ring/jaccl do not support Group.split()."
        )


def _gather(value: Any, tp: GroupCoordinator) -> list[Any]:
    values: list[Any] = [None] * tp.world_size
    try:
        dist.all_gather_object(values, value, group=tp.cpu_group)
    except Exception as exc:
        raise RuntimeError(
            "MLX TP bootstrap failed on the vLLM TP Gloo group; "
            "check that every TP peer is running and reachable."
        ) from exc
    return values


def _jaccl_all_gather_factory(
    tp: GroupCoordinator,
) -> Callable[[int, int], Callable[[bytes, int], bytes]]:
    def factory(rank: int, size: int) -> Callable[[bytes, int], bytes]:
        if (rank, size) != (tp.rank_in_group, tp.world_size):
            raise RuntimeError(
                "JACCL bootstrap identity does not match the vLLM TP group"
            )

        def all_gather(src: bytes, n_bytes: int) -> bytes:
            parts = _gather(src, tp)
            if any(not isinstance(p, bytes) or len(p) != n_bytes for p in parts):
                raise RuntimeError("JACCL bootstrap received invalid peer byte lengths")
            return b"".join(parts)

        return all_gather

    return factory


@contextmanager
def _tp_init_watchdog(
    *,
    backend: str,
    rank: int,
    peer_ips: list[str],
    coordinator: str,
) -> Iterator[None]:
    """Kill the worker if native MLX TP init blocks past the timeout.

    Native JACCL/ring ``mx.distributed.init`` holds the GIL, so this arms
    ``faulthandler.dump_traceback_later`` (a C thread) to dump stacks and
    ``_exit(1)``. The membership ``all_gather`` is lazy; ``mx.eval`` on that
    array releases the GIL while the collective runs. Timeout ``_exit(1)``
    skips Python ``finally`` handlers, so ``mlx_group_*.json`` cleanup is
    guaranteed only for normal completion and exceptions. That call is
    process-global; this overrides any outer arming for the init window
    only and does not restore it.
    """
    timeout = envs.VLLM_METAL_TP_INIT_TIMEOUT
    if timeout <= 0:
        yield
        return

    logger.info(
        "MLX TP native init watchdog armed for %ds: backend=%s rank=%d "
        "peers=%s coordinator=%s. Check for stale peers or a down RDMA "
        "link, then restart workers in fresh processes.",
        timeout,
        backend,
        rank,
        peer_ips,
        coordinator,
    )
    for log in (logger, logging.getLogger()):
        for handler in log.handlers:
            handler.flush()
    sys.stderr.flush()
    faulthandler.dump_traceback_later(timeout, exit=True, file=sys.stderr)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def _jaccl_matrix(peers: list[dict[str, Any]]) -> list[list[str | list[str] | None]]:
    """Order host-addressed RDMA devices by the actual vLLM worker ranks."""
    ips = [p["ip"] for p in peers]
    matrix: list[list[str | list[str] | None]] = []
    for peer in peers:
        devices = peer["devices"]
        destinations = set(ips) - {peer["ip"]}
        if not isinstance(devices, dict) or set(devices) != destinations:
            raise ValueError(
                f"JACCL requires explicit RDMA devices from {peer['ip']} to each "
                f"other TP node {sorted(destinations)}; device names cannot be "
                "inferred from IP addresses."
            )
        matrix.append([None if ip == peer["ip"] else devices[ip] for ip in ips])
    _validate_jaccl_wires(peer["devices"] for peer in peers)
    return matrix


def _check_jaccl_restart(
    row: list[str | list[str] | None], peer_ips: list[str], tp: GroupCoordinator
) -> None:
    devices = [
        name
        for devices in row
        if devices is not None
        for name in ([devices] if isinstance(devices, str) else devices)
    ]
    error = None
    try:
        reserve_jaccl_devices(devices)
    except Exception as exc:
        # Report local failures through Gloo so no peer enters native JACCL.
        error = f"{type(exc).__name__}: {exc}"
    failures = [
        f"rank {rank} ({peer_ips[rank]}): {failure}"
        for rank, failure in enumerate(_gather(error, tp))
        if failure is not None
    ]
    if failures:
        raise RuntimeError(
            "JACCL TP startup blocked until every RDMA interface can be reserved. "
            + " | ".join(failures)
        )


def init_tensor_parallel_group(
    parallel_config: ParallelConfig,
    tp: GroupCoordinator,
    *,
    backend: str = "ring",
    jaccl_devices: Mapping[str, Mapping[str, str | list[str]]] | None = None,
) -> TensorParallelGroup:
    """Initialize once, after vLLM parallel_state.

    ``tp`` is ``get_tp_group()``. For JACCL, ``jaccl_devices[src_ip][dst_ip]``
    names the source node's RDMA device or ordered list of devices connected to
    that destination. List positions pair corresponding wires on both nodes;
    every edge must have the same wire count. Each node contributes its own row
    over TP Gloo; no launcher rank is trusted.
    The worker owner must tear down vLLM groups and exit on failure. Native
    MLX groups are process-lived, so retry requires fresh worker processes.
    """
    global _bootstrap_attempted

    validate_tensor_parallel_config(parallel_config)
    if _bootstrap_attempted:
        raise RuntimeError(
            "MLX TP bootstrap already attempted; restart worker processes"
        )
    if backend not in ("ring", "jaccl"):
        raise ValueError(
            "MLX TP backend must be 'ring' or 'jaccl' (no automatic fallback)"
        )
    if not dist.is_initialized():
        raise RuntimeError("Initialize vLLM parallel_state before the MLX TP group")
    ranks = tuple(tp.ranks)
    if (
        tp.world_size != parallel_config.tensor_parallel_size
        or ranks != tuple(range(tp.world_size))
        or dist.get_world_size() != tp.world_size
        or dist.get_backend(tp.cpu_group) != "gloo"
        or tuple(dist.get_process_group_ranks(tp.cpu_group)) != ranks
        or dist.get_world_size(tp.cpu_group) != tp.world_size
        or dist.get_rank(tp.cpu_group) != tp.rank_in_group
        or not 0 <= tp.rank_in_group < tp.world_size
        or ranks[tp.rank_in_group] != tp.rank
        or dist.get_rank() != tp.rank
    ):
        raise RuntimeError(
            "vLLM TP rank, size or member order does not match its Gloo group"
        )

    from vllm.utils.network_utils import get_ip

    ip = get_ip()
    peer = {
        "rank": tp.rank,
        "tp_rank": tp.rank_in_group,
        "ranks": ranks,
        "backend": backend,
        "ip": ip,
        "base_port": envs.VLLM_METAL_RING_BASE_PORT if backend == "ring" else None,
        "devices": dict(jaccl_devices.get(ip, {})) if jaccl_devices else None,
        "nonce": secrets.randbits(31),
    }
    peers = _gather(peer, tp)
    for index, other in enumerate(peers):
        if (
            not isinstance(other, dict)
            or other.get("rank") != ranks[index]
            or other.get("tp_rank") != index
            or any(
                other.get(key) != peer[key] for key in ("ranks", "backend", "base_port")
            )
            or not isinstance(other.get("ip"), str)
            or not other["ip"]
            or not isinstance(other.get("nonce"), int)
        ):
            raise RuntimeError(
                f"MLX TP peer {index} has inconsistent identity or bootstrap configuration"
            )
    peer_ips = [p["ip"] for p in peers]
    if len(set(peer_ips)) != tp.world_size:
        raise ValueError("MLX TP requires one worker per node with distinct node IPs")
    devices = _jaccl_matrix(peers) if backend == "jaccl" else None
    if devices is not None:
        _check_jaccl_restart(devices[tp.rank_in_group], peer_ips, tp)

    import mlx.core as mx

    _bootstrap_attempted = True
    coordinator = (
        f"{peer_ips[0]}:{peer['base_port']}" if backend == "ring" else "vLLM TP Gloo"
    )
    with _tp_init_watchdog(
        backend=backend,
        rank=tp.rank_in_group,
        peer_ips=peer_ips,
        coordinator=coordinator,
    ):
        if backend == "ring":
            group = init_ring_group(tp.rank_in_group, peer_ips)
        else:
            with bootstrap_environment(
                "MLX_IBV_DEVICES",
                devices,
                {
                    "MLX_RANK": str(tp.rank_in_group),
                    # The vLLM TP Gloo group supplies JACCL's side channel.
                    "MLX_JACCL_COORDINATOR": None,
                    # Standalone JACCL aliases take precedence over MLX_*.
                    "JACCL_RANK": None,
                    "JACCL_IBV_DEVICES": None,
                    "JACCL_COORDINATOR": None,
                    # This entry point supplies a full mesh. Inherited launcher
                    # flags must not select different JACCL algorithms per rank.
                    "JACCL_RING": None,
                    "MLX_JACCL_RING": None,
                },
            ):
                group = mx.distributed.init(
                    strict=True,
                    backend="jaccl",
                    all_gather_factory=_jaccl_all_gather_factory(tp),
                )
                validate_group(group, tp.rank_in_group, tp.world_size, backend)

        # The nonce binds each native peer to this Gloo bootstrap, rather than a
        # cached group from a different worker cohort with the same rank numbers.
        members = mx.distributed.all_gather(
            mx.array([tp.rank, peer["nonce"]], dtype=mx.int32),
            group=group,
            stream=mx.cpu,
        )
        mx.eval(members)
    expected_members = [value for p in peers for value in (p["rank"], p["nonce"])]
    if members.tolist() != expected_members:
        raise RuntimeError(
            "MLX TP collective member order does not match vLLM TP ranks"
        )
    logger.info(
        "MLX TP initialized: backend=%s rank=%d/%d members=%s nodes=%s",
        backend,
        tp.rank_in_group,
        tp.world_size,
        ranks,
        peer_ips,
    )
    return TensorParallelGroup(
        group, tp.rank_in_group, tp.world_size, ranks, backend=backend
    )
