# SPDX-License-Identifier: Apache-2.0
"""JACCL port ownership and kernel queue checks without RDMA hardware."""

import fcntl
import plistlib
import subprocess
from hashlib import sha256
from types import SimpleNamespace

import pytest

from vllm_metal.distributed import rdma_restart as restart


def _entry(name, cls, entry_id, *children):
    return {
        "IORegistryEntryName": name,
        "IOObjectClass": cls,
        "IORegistryEntryID": entry_id,
        "IORegistryEntryChildren": list(children),
    }


@pytest.fixture
def local_state(monkeypatch, tmp_path):
    kernel_queue = _entry("KernelQP", "AppleThunderboltRDMAKernelQP", 1)
    first = _entry("rdma_en1", "AppleThunderboltRDMAInterface", 2, kernel_queue)
    second = _entry("rdma_en6", "AppleThunderboltRDMAInterface", 3)
    state = SimpleNamespace(
        boot_id="boot-1", pid=7, processes={7: "old"}, ports=[first, first, second]
    )

    def ioreg(command, *, timeout):
        assert "-a" in command and timeout > 0
        return plistlib.dumps(state.ports) if state.ports else b""

    monkeypatch.setattr(restart, "_state_dir", lambda: tmp_path)
    monkeypatch.setattr(restart, "_boot_id", lambda: state.boot_id)
    monkeypatch.setattr(
        restart, "os", SimpleNamespace(getpid=lambda: state.pid, fsync=restart.os.fsync)
    )
    monkeypatch.setattr(restart, "_process_start_time", state.processes.get)
    monkeypatch.setattr(restart.subprocess, "check_output", ioreg)
    return state


def test_replacement_waits_for_worker_and_user_queue_retirement(local_state):
    restart.reserve_jaccl_devices(["rdma_en1"])
    local_state.pid = 8
    local_state.processes[8] = "new"

    # A worker can still hold the reservation before or after opening queues.
    with pytest.raises(RuntimeError, match="rdma_en1.*PID 7"):
        restart.reserve_jaccl_devices(["rdma_en1"])

    del local_state.processes[7]
    queue = _entry("QueuePair", "AppleThunderboltRDMAQueuePair", 0x77)
    local_state.ports[0]["IORegistryEntryChildren"].append(queue)
    # The driver can retain a user queue even after its process disappears.
    with pytest.raises(RuntimeError, match="rdma_en1.*queue pairs 0x77$"):
        restart.reserve_jaccl_devices(["rdma_en1"])

    restart.reserve_jaccl_devices(["rdma_en6"])
    local_state.ports[0]["IORegistryEntryChildren"].remove(queue)
    restart.reserve_jaccl_devices(["rdma_en1", "rdma_en6"])


@pytest.mark.parametrize("change", ["boot", "pid-reuse"])
def test_old_worker_identity_can_be_reused_safely(local_state, change):
    restart.reserve_jaccl_devices(["rdma_en1"])
    local_state.pid = 8
    local_state.processes[8] = "new"
    if change == "boot":
        local_state.boot_id = "boot-2"
    else:
        local_state.processes[7] = "reused"
    restart.reserve_jaccl_devices(["rdma_en1"])


def test_no_reservation_when_a_selected_interface_is_missing(local_state):
    with pytest.raises(RuntimeError, match=r"missing from IORegistry: \['rdma_en9'\]"):
        restart.reserve_jaccl_devices(["rdma_en1", "rdma_en9"])

    local_state.pid = 8
    local_state.processes[8] = "new"
    restart.reserve_jaccl_devices(["rdma_en1"])


def test_empty_ioreg_output_reports_missing_interface(local_state):
    local_state.ports.clear()
    with pytest.raises(RuntimeError, match=r"missing from IORegistry: \['rdma_en1'\]"):
        restart.reserve_jaccl_devices(["rdma_en1"])


@pytest.mark.parametrize("contents", ["{", '{"boot_id": null}'])
def test_invalid_owner_record_reports_path(local_state, tmp_path, contents):
    key = sha256(b"rdma_en1").hexdigest()
    owner = tmp_path / f"{key}.json"
    owner.write_text(contents)

    with pytest.raises(RuntimeError, match="Invalid TP worker record") as error:
        restart.reserve_jaccl_devices(["rdma_en1"])
    assert str(owner) in str(error.value)


def test_process_in_kernel_exit_is_still_live_until_zombie(monkeypatch):
    start = "Mon Dec  7 15:17:59 2026"
    states = iter(["UE", "Z"])

    def ps(command, *, env, **kwargs):
        assert env["TZ"] == "UTC" and env["LC_ALL"] == "C"
        return subprocess.CompletedProcess(command, 0, f"{next(states)} {start}\n", "")

    monkeypatch.setattr(restart.subprocess, "run", ps)
    assert restart._process_start_time(7) == start
    assert restart._process_start_time(7) is None


def test_overlapping_port_reservation_fails_promptly(local_state, tmp_path):
    key = sha256(b"rdma_en6").hexdigest()
    with (tmp_path / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="reserving RDMA interface rdma_en6"):
            restart.reserve_jaccl_devices(["rdma_en1", "rdma_en6"])

    restart.reserve_jaccl_devices(["rdma_en1", "rdma_en6"])
