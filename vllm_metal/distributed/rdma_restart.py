# SPDX-License-Identifier: Apache-2.0
"""Prevent JACCL bootstrap on ports still owned by an earlier worker."""

from __future__ import annotations

import fcntl
import json
import os
import plistlib
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from typing import Any, TypedDict

_RDMA_INTERFACE = "AppleThunderboltRDMAInterface"
_USER_QUEUE_PAIR = "AppleThunderboltRDMAQueuePair"


class _WorkerIdentity(TypedDict):
    boot_id: str
    pid: int
    start_time: str


def _boot_id() -> str:
    return subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], text=True, timeout=5
    ).strip()


def _state_dir() -> Path:
    return Path.home() / "Library" / "Application Support" / "vllm-metal" / "tp-rdma"


def _descendants(entry: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for child in entry.get("IORegistryEntryChildren", ()):
        yield child
        yield from _descendants(child)


def _user_queue_pairs(devices: Iterable[str]) -> dict[str, set[int]]:
    requested = set(devices)
    snapshot = subprocess.check_output(
        ["/usr/sbin/ioreg", "-a", "-r", "-c", _RDMA_INTERFACE, "-w", "0"],
        timeout=5,
    )
    entries = plistlib.loads(snapshot) if snapshot.strip() else []
    queues: dict[str, set[int]] = {}
    for entry in entries:
        name = entry.get("IORegistryEntryName")
        if name in requested and entry.get("IOObjectClass") == _RDMA_INTERFACE:
            queues.setdefault(name, set()).update(
                child["IORegistryEntryID"]
                for child in _descendants(entry)
                if child.get("IOObjectClass") == _USER_QUEUE_PAIR
            )
    if missing := requested - queues.keys():
        raise RuntimeError(
            f"RDMA interfaces missing from IORegistry: {sorted(missing)}"
        )
    return queues


def _process_start_time(pid: int) -> str | None:
    # Darwin ps reports the kernel's recorded start time without applying
    # psutil's wall-clock changes. Pin formatting across worker environments.
    result = subprocess.run(
        ["/bin/ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
        env=dict(os.environ, LC_ALL="C", TZ="UTC"),
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode == 1 and not (result.stdout.strip() or result.stderr):
        return None
    result.check_returncode()
    status, start_time = result.stdout.strip().split(maxsplit=1)
    return None if status.startswith("Z") else start_time


def _read_owner(path: Path) -> _WorkerIdentity | None:
    try:
        owner = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise RuntimeError(f"Invalid TP worker record {path}") from exc
    if (
        not isinstance(owner, dict)
        or type(owner.get("pid")) is not int
        or owner["pid"] <= 0
        or not isinstance(owner.get("boot_id"), str)
        or not owner["boot_id"]
        or not isinstance(owner.get("start_time"), str)
        or not owner["start_time"]
    ):
        raise RuntimeError(f"Invalid TP worker record {path}")
    return _WorkerIdentity(
        boot_id=owner["boot_id"], pid=owner["pid"], start_time=owner["start_time"]
    )


def _worker_is_alive(previous: _WorkerIdentity, current: _WorkerIdentity) -> bool:
    return (
        previous != current
        and previous["boot_id"] == current["boot_id"]
        and _process_start_time(previous["pid"]) == previous["start_time"]
    )


def _write_owner(path: Path, owner: _WorkerIdentity) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as temporary:
        pending = Path(temporary.name)
        try:
            json.dump(owner, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def reserve_jaccl_devices(devices: Iterable[str]) -> None:
    """Check then claim this worker's local RDMA ports before native init.

    Keep the last owner record even after worker shutdown. A Ray actor can
    disappear before its system process exits, and the driver can retain a
    user queue pair after that process is gone.
    """
    root = _state_dir()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    pid = os.getpid()
    start_time = _process_start_time(pid)
    if start_time is None:
        raise RuntimeError(f"Could not identify current TP worker PID {pid}")
    current = _WorkerIdentity(boot_id=_boot_id(), pid=pid, start_time=start_time)
    ports = {
        name: root / sha256(name.encode()).hexdigest() for name in sorted(set(devices))
    }
    # Lock in port order so overlapping launches cannot check and claim the
    # same port concurrently. Keep lock files separate from the replaced records.
    with ExitStack() as locks:
        for name, key in ports.items():
            lock = locks.enter_context(key.with_suffix(".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"Another TP worker is reserving RDMA interface {name}"
                ) from exc
        for name, key in ports.items():
            previous = _read_owner(key.with_suffix(".json"))
            if previous is not None and _worker_is_alive(previous, current):
                raise RuntimeError(
                    f"RDMA interface {name} still has TP worker PID {previous['pid']}"
                )
        for name, queues in _user_queue_pairs(ports).items():
            if queues:
                ids = ", ".join(hex(queue) for queue in sorted(queues))
                raise RuntimeError(
                    f"RDMA interface {name} still has user queue pairs {ids}"
                )
        for key in ports.values():
            _write_owner(key.with_suffix(".json"), current)
