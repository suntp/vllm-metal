# SPDX-License-Identifier: Apache-2.0
"""Native MLX TP init watchdog: fail fast when JACCL/ring init hangs."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm_metal.distributed import tensor_parallel as tp_mod

pytest_plugins = ["tests.test_distributed_bootstrap"]

_WATCHDOG = {
    "backend": "jaccl",
    "rank": 0,
    "peer_ips": ["10.0.0.9", "10.0.0.2"],
    "coordinator": "10.0.0.9:32323",
}
_ARMED_300 = {"timeout": 300, "repeat": False, "file": sys.stderr, "exit": True}


def _install_faulthandler(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict], list[bool]]:
    armed: list[dict] = []
    cancelled: list[bool] = []

    def dump_traceback_later(timeout, repeat=False, file=None, exit=False):
        armed.append({"timeout": timeout, "repeat": repeat, "file": file, "exit": exit})

    def cancel_dump_traceback_later():
        cancelled.append(True)

    monkeypatch.setattr(
        tp_mod.faulthandler, "dump_traceback_later", dump_traceback_later
    )
    monkeypatch.setattr(
        tp_mod.faulthandler,
        "cancel_dump_traceback_later",
        cancel_dump_traceback_later,
    )
    return armed, cancelled


def _assert_context_logged(text: str, *, timeout: int = 300, rank: int = 0) -> None:
    assert f"armed for {timeout}s" in text
    assert "backend=jaccl" in text
    assert f"rank={rank}" in text
    assert "10.0.0.9" in text
    assert "10.0.0.2" in text
    assert "coordinator=10.0.0.9:32323" in text
    assert "stale peers" in text
    assert "RDMA" in text
    assert "restart workers" in text


def test_watchdog_arms_faulthandler_and_logs_context(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "300")
    armed, cancelled = _install_faulthandler(monkeypatch)

    with caplog.at_level(logging.INFO, logger="vllm_metal.distributed.tensor_parallel"):
        with tp_mod._tp_init_watchdog(**_WATCHDOG):
            assert armed == [_ARMED_300]
            assert cancelled == []

    assert cancelled == [True]
    _assert_context_logged(caplog.text)


def test_watchdog_success_cancels(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "300")
    armed, cancelled = _install_faulthandler(monkeypatch)

    with tp_mod._tp_init_watchdog(**_WATCHDOG):
        assert armed == [_ARMED_300]
        assert cancelled == []

    assert cancelled == [True]


def test_watchdog_cancels_on_exception(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "300")
    armed, cancelled = _install_faulthandler(monkeypatch)

    with pytest.raises(RuntimeError, match="native failed"):
        with tp_mod._tp_init_watchdog(**_WATCHDOG):
            raise RuntimeError("native failed")

    assert armed == [_ARMED_300]
    assert cancelled == [True]


def test_watchdog_zero_disables(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "0")
    armed, cancelled = _install_faulthandler(monkeypatch)

    with tp_mod._tp_init_watchdog(**_WATCHDOG):
        pass

    assert armed == []
    assert cancelled == []


def test_init_arms_watchdog_before_jaccl_native_init(control, mlx, monkeypatch, caplog):
    from tests.test_distributed_bootstrap import _init, _jaccl_topology

    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "300")
    armed, cancelled = _install_faulthandler(monkeypatch)

    def hang(**kwargs):
        assert armed == [_ARMED_300]
        assert cancelled == []
        raise AssertionError("native init continued after watchdog arm")

    mlx.distributed.init.side_effect = hang
    with caplog.at_level(logging.INFO, logger="vllm_metal.distributed.tensor_parallel"):
        with pytest.raises(AssertionError, match="after watchdog arm"):
            _init(control, backend="jaccl", jaccl_devices=_jaccl_topology(control))

    assert cancelled == [True]
    _assert_context_logged(caplog.text, rank=1)


def test_init_cancels_watchdog_after_native_success(control, mlx, monkeypatch):
    from tests.test_distributed_bootstrap import _init, _jaccl_topology

    monkeypatch.setenv("VLLM_METAL_TP_INIT_TIMEOUT", "300")
    armed, cancelled = _install_faulthandler(monkeypatch)

    assert (
        _init(control, backend="jaccl", jaccl_devices=_jaccl_topology(control)).rank
        == 1
    )
    assert armed == [_ARMED_300]
    assert cancelled == [True]


def test_watchdog_fires_while_gil_is_held():
    """C watchdog must dump stacks and exit even when the main thread holds the GIL."""
    env = os.environ.copy()
    env["VLLM_METAL_TP_INIT_TIMEOUT"] = "1"
    repo = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([repo, env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    script = """
import ctypes
from vllm_metal.distributed.tensor_parallel import _tp_init_watchdog

with _tp_init_watchdog(
    backend="jaccl",
    rank=0,
    peer_ips=["10.0.0.9", "10.0.0.2"],
    coordinator="10.0.0.9:32323",
):
    ctypes.PyDLL(None).sleep(30)  # keeps the GIL; CDLL.sleep would not
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        _, stderr = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, stderr = proc.communicate()
        pytest.fail(
            "watchdog did not kill the GIL-holding subprocess within 10s: "
            f"stderr={stderr!r}"
        )
    assert proc.returncode != 0
    assert "Timeout" in stderr


def test_bootstrap_removes_group_file_on_exception():
    from vllm_metal.distributed.bootstrap import bootstrap_environment

    with pytest.raises(RuntimeError, match="init failed"):
        with bootstrap_environment("MLX_IBV_DEVICES", [["gpu"]], {"MLX_RANK": "0"}):
            path = Path(os.environ["MLX_IBV_DEVICES"])
            assert path.name.startswith("mlx_group_")
            assert path.exists()
            raise RuntimeError("init failed")
    assert not path.exists()


def test_exit_skips_bootstrap_group_file_cleanup():
    repo = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([repo, env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    script = """
import os
import sys
from vllm_metal.distributed.bootstrap import bootstrap_environment
with bootstrap_environment("MLX_IBV_DEVICES", [["gpu"]], {"MLX_RANK": "0"}):
    sys.stdout.write(os.environ["MLX_IBV_DEVICES"])
    sys.stdout.flush()
    os._exit(1)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    path = Path(proc.stdout.strip())
    try:
        assert proc.returncode == 1
        assert path.name.startswith("mlx_group_")
        assert path.exists()
    finally:
        path.unlink(missing_ok=True)
