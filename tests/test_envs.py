# SPDX-License-Identifier: Apache-2.0
"""Parsing and the startup check of the vllm-metal environment variables."""

from __future__ import annotations

import logging
import os
import re
import sys

import pytest

import vllm_metal.envs as envs


@pytest.mark.parametrize(
    "tp_size, explicit, expected",
    [(2, None, "1"), (1, None, None), (1, "0", "0"), (2, "0", "0"), (2, "1", "1")],
)
def test_fast_synch_defaults_only_for_tp(
    monkeypatch, caplog, tp_size, explicit, expected
):
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    if explicit is not None:
        monkeypatch.setenv("MLX_METAL_FAST_SYNCH", explicit)
    with caplog.at_level(logging.INFO, logger="vllm_metal.envs"):
        envs.configure_mlx_fast_synch(tp_size)

    assert os.environ.get("MLX_METAL_FAST_SYNCH") == expected
    assert "mlx.core" not in sys.modules
    assert ("defaulting MLX_METAL_FAST_SYNCH=1" in caplog.text) == (
        tp_size > 1 and explicit is None
    )
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert bool(warnings) == (tp_size > 1 and explicit == "0")
    if warnings:
        assert "will be slow" in warnings[0]


def test_fast_synch_warns_when_mlx_may_have_cached_the_old_value(monkeypatch, caplog):
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)
    monkeypatch.setitem(sys.modules, "mlx.core", object())

    envs.configure_mlx_fast_synch(2)

    assert os.environ["MLX_METAL_FAST_SYNCH"] == "1"
    assert "may already be cached" in caplog.text
    assert "Restart with MLX_METAL_FAST_SYNCH=1" in caplog.text


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        (
            "VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK",
            "0",
            "VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK must be at least 1, got '0'",
        ),
        (
            "VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE",
            "-1",
            "VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE must be at least 0, got '-1'",
        ),
        (
            "VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS",
            "0",
            "VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS must be at least 1, got '0'",
        ),
        (
            "VLLM_METAL_QWEN4_SUBMIT_WARMUP",
            "-1",
            "VLLM_METAL_QWEN4_SUBMIT_WARMUP must be at least 0, got '-1'",
        ),
        (
            "VLLM_METAL_QWEN4_SUBMIT_INTERVAL",
            "0",
            "VLLM_METAL_QWEN4_SUBMIT_INTERVAL must be at least 1, got '0'",
        ),
        (
            "VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE",
            "100k",
            "VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE must be an integer, got '100k'",
        ),
        (
            "VLLM_METAL_SPEC_INGEST_CHUNK",
            "1k",
            "VLLM_METAL_SPEC_INGEST_CHUNK must be an integer, got '1k'",
        ),
        (
            "VLLM_METAL_SPEC_INGEST_CHUNK",
            "-1",
            "VLLM_METAL_SPEC_INGEST_CHUNK must be at least 0 "
            "(0 means single-forward ingest), got '-1'",
        ),
        (
            "VLLM_METAL_RING_BASE_PORT",
            "port",
            "VLLM_METAL_RING_BASE_PORT must be an integer, got 'port'",
        ),
        (
            "VLLM_METAL_RING_BASE_PORT",
            "1023",
            "VLLM_METAL_RING_BASE_PORT must be in [1024, 65535] "
            "(the user-port range), got '1023'",
        ),
        (
            "VLLM_METAL_RING_BASE_PORT",
            "65536",
            "VLLM_METAL_RING_BASE_PORT must be in [1024, 65535] "
            "(the user-port range), got '65536'",
        ),
        (
            "VLLM_METAL_TP_INIT_TIMEOUT",
            "timeout",
            "VLLM_METAL_TP_INIT_TIMEOUT must be an integer, got 'timeout'",
        ),
        (
            "VLLM_METAL_TP_INIT_TIMEOUT",
            "-1",
            "VLLM_METAL_TP_INIT_TIMEOUT must be at least 0 "
            "(0 disables the native TP init watchdog), got '-1'",
        ),
        (
            "VLLM_METAL_TP_RPC_BIND_IP",
            "0.0.0.0",
            "VLLM_METAL_TP_RPC_BIND_IP must be a unicast IPv4 address, got '0.0.0.0'",
        ),
        (
            "VLLM_METAL_MM_PREFIX_PATH",
            "kernle",
            "VLLM_METAL_MM_PREFIX_PATH must be one of kernel, recompute, got 'kernle'",
        ),
        (
            "VLLM_METAL_QWEN4_MTP_COMMIT",
            "batch",
            "VLLM_METAL_QWEN4_MTP_COMMIT must be one of per_row, common_prefix, got 'batch'",
        ),
        (
            "VLLM_METAL_MULTIMODAL_MODE",
            "vlm",
            "VLLM_METAL_MULTIMODAL_MODE must be one of auto, multimodal-native, "
            "text-only, got 'vlm'",
        ),
        (
            "VLLM_MLX_DEVICE",
            "GPU",
            "VLLM_MLX_DEVICE must be one of gpu, cpu, got 'GPU'",
        ),
        (
            "VLLM_METAL_TQ_PREFILL",
            "AUTO",
            "VLLM_METAL_TQ_PREFILL must be one of auto, 0, 1, got 'AUTO'",
        ),
        (
            "VLLM_METAL_TQ_PREFILL_MAX_MIB",
            "64MiB",
            "VLLM_METAL_TQ_PREFILL_MAX_MIB must be auto or a nonnegative integer "
            "in MiB, got '64MiB'",
        ),
        (
            "VLLM_METAL_TQ_PREFILL_MAX_MIB",
            "-1",
            "VLLM_METAL_TQ_PREFILL_MAX_MIB must be auto or a nonnegative integer "
            "in MiB, got '-1'",
        ),
    ],
)
def test_a_bad_value_names_the_variable_and_the_value(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=re.escape(message)):
        getattr(envs, name)


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK", "512", 512),
        ("VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE", "0", 0),
        ("VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS", "128", 128),
        ("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", "-1", -1),
        ("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", "8192", 8192),
        ("VLLM_METAL_SPEC_INGEST_CHUNK", "0", 0),
        ("VLLM_METAL_SPEC_INGEST_CHUNK", "16", 16),
        ("VLLM_METAL_RING_BASE_PORT", "40000", 40000),
        ("VLLM_METAL_RING_BASE_PORT", "1024", 1024),
        ("VLLM_METAL_RING_BASE_PORT", "65535", 65535),
        ("VLLM_METAL_TP_INIT_TIMEOUT", "0", 0),
        ("VLLM_METAL_TP_INIT_TIMEOUT", "60", 60),
        ("VLLM_METAL_TP_INIT_TIMEOUT", "300", 300),
        ("VLLM_METAL_MM_PREFIX_PATH", "recompute", "recompute"),
        ("VLLM_METAL_QWEN4_MTP_COMMIT", "per_row", "per_row"),
        ("VLLM_METAL_QWEN4_MTP_COMMIT", "common_prefix", "common_prefix"),
        ("VLLM_METAL_MULTIMODAL_MODE", "text-only", "text-only"),
        ("VLLM_MLX_DEVICE", "cpu", "cpu"),
        ("VLLM_METAL_KV_OFFLOAD_DIR", "/tmp/kv", "/tmp/kv"),
        ("VLLM_METAL_TQ_PREFILL", "1", "1"),
        ("VLLM_METAL_TQ_PREFILL_MAX_MIB", "auto", "auto"),
        ("VLLM_METAL_TQ_PREFILL_MAX_MIB", "0", 0),
        ("VLLM_METAL_TQ_PREFILL_MAX_MIB", "256", 256),
        # Boolean switches: "1" on, anything else off (documented contract).
        ("VLLM_METAL_DECODE_PIPELINE", "1", True),
        ("VLLM_METAL_DECODE_PIPELINE", "0", False),
        ("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK", "1", True),
        ("VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK", "0", False),
        ("VLLM_METAL_QWEN4_GDN_DECODE_GATES", "0", False),
        ("VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK", "0", False),
        ("VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED", "0", False),
        ("VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK", "0", False),
        ("VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION", "0", False),
        ("VLLM_METAL_QWEN4_HC_DECODE_DOWN", "0", False),
        ("VLLM_METAL_QWEN4_HC_DECODE_UP_MIX", "0", False),
        ("VLLM_METAL_QWEN4_HC_FINAL", "0", False),
        ("VLLM_METAL_QWEN4_SUBMIT_WARMUP", "0", 0),
        ("VLLM_METAL_QWEN4_SUBMIT_INTERVAL", "1", 1),
        ("VLLM_METAL_QWEN4_MIXED_HC", "0", False),
        ("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", "0", False),
        ("VLLM_METAL_QWEN4_VERIFY_GDN_FUSED", "0", False),
        ("VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", "0", False),
        ("VLLM_METAL_QWEN4_VERIFY_QSA_FUSED", "0", False),
        ("VLLM_METAL_QWEN4_VERIFY_HC_FUSED", "0", False),
        ("VLLM_METAL_QSA_VARLEN_DECODE", "0", False),
        ("VLLM_METAL_QSA_VARLEN_PROJECTIONS", "0", False),
        ("VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK", "0", False),
        ("VLLM_METAL_QWEN4_PLE_VARLEN", "0", False),
        ("VLLM_METAL_QWEN4_MTP_BATCH_RESCAN", "0", False),
        ("VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", "0", False),
        ("VLLM_METAL_QWEN4_MTP_ASYNC_WINDOW", "0", False),
        ("VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT", "0", False),
        ("VLLM_METAL_QWEN4_MTP_SLIM_GRAPH", "0", False),
        ("VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", "0", False),
        ("VLLM_METAL_QWEN4_MTP_INDEX_PLE", "0", False),
        ("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", "0", False),
        ("VLLM_METAL_KV_OFFLOAD", "1", True),
        ("VLLM_METAL_KV_OFFLOAD", "false", False),
        ("VLLM_METAL_NGRAM_INTERLEAVE", "1", True),
        ("VLLM_METAL_MLA_KERNEL", "1", True),
        ("VLLM_METAL_NATIVE_SAMPLING", "0", False),
        ("VLLM_METAL_NAX_GQA_PREFILL", "1", True),
        ("VLLM_METAL_NAX_GQA_PREFILL", "0", False),
        ("VLLM_METAL_NAX_GQA_PREFILL", "yes", False),
        ("VLLM_METAL_BUILD_FROM_SOURCE", "yes", False),
    ],
)
def test_a_good_value_parses(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, expected: object
) -> None:
    monkeypatch.setenv(name, value)

    assert getattr(envs, name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAL_TP_INIT_TIMEOUT", 300),
        ("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", 100_352),
        ("VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK", 256),
        ("VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE", 1),
        ("VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS", 1024),
    ],
)
def test_integer_defaults(
    monkeypatch: pytest.MonkeyPatch, name: str, expected: int
) -> None:
    monkeypatch.delenv(name, raising=False)

    assert getattr(envs, name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAL_GDN_LAZY_KERNELS", True),
        ("VLLM_METAL_QSA_VARLEN_DECODE", True),
        ("VLLM_METAL_QSA_VARLEN_PROJECTIONS", True),
        ("VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK", True),
        ("VLLM_METAL_QWEN4_PLE_VARLEN", True),
        ("VLLM_METAL_QWEN4_GDN_DECODE_COMPACT", True),
        ("VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK", True),
        ("VLLM_METAL_QWEN4_GDN_DECODE_GATES", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_INDICES", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_QK", True),
        ("VLLM_METAL_QWEN4_QSA_DECODE_GATE", True),
        ("VLLM_METAL_QWEN4_COMPILED_HC", True),
        ("VLLM_METAL_QWEN4_HC_DECODE_NORM", True),
        ("VLLM_METAL_QWEN4_HC_DECODE_DOWN", True),
        ("VLLM_METAL_QWEN4_HC_DECODE_UP_MIX", True),
        ("VLLM_METAL_QWEN4_HC_FINAL", True),
        ("VLLM_METAL_QWEN4_STAGED_SUBMIT", True),
        ("VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION", True),
        ("VLLM_METAL_QWEN4_MIXED_HC", True),
        ("VLLM_METAL_QWEN4_FAST_HOST", True),
        ("VLLM_METAL_QWEN4_PLE_ASYNC_ROWS", True),
        ("VLLM_METAL_KV_OFFLOAD", True),
        ("VLLM_METAL_DECODE_PIPELINE", True),
        ("VLLM_METAL_ADAPTIVE_PREFILL_CHUNK", False),
        ("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", True),
        ("VLLM_METAL_QWEN4_VERIFY_GDN_FUSED", True),
        ("VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", True),
        ("VLLM_METAL_QWEN4_VERIFY_QSA_FUSED", True),
        ("VLLM_METAL_QWEN4_VERIFY_HC_FUSED", True),
        ("VLLM_METAL_QWEN4_MTP_BATCH_RESCAN", True),
        ("VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", True),
        ("VLLM_METAL_QWEN4_MTP_ASYNC_WINDOW", True),
        ("VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT", True),
        ("VLLM_METAL_QWEN4_MTP_SLIM_GRAPH", True),
        ("VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", True),
        ("VLLM_METAL_QWEN4_MTP_INDEX_PLE", True),
        ("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", True),
        ("VLLM_METAL_NGRAM_INTERLEAVE", False),
        ("VLLM_METAL_COMPILED_MLP", False),
        ("VLLM_METAL_NATIVE_SAMPLING", True),
        ("VLLM_METAL_MLA_KERNEL", False),
        ("VLLM_METAL_DISABLE_NAX", False),
        ("VLLM_METAL_NAX_GQA_PREFILL", True),
        ("VLLM_METAL_SPEC_VERIFY_WINDOW", False),
        ("VLLM_METAL_BUILD_FROM_SOURCE", False),
    ],
)
def test_boolean_defaults(
    monkeypatch: pytest.MonkeyPatch, name: str, expected: bool
) -> None:
    monkeypatch.delenv(name, raising=False)

    assert getattr(envs, name) is expected


def test_validate_environment_accepts_the_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in envs.environment_variables:
        monkeypatch.delenv(name, raising=False)

    envs.validate_environment()
    assert envs.VLLM_METAL_QWEN4_MTP_COMMIT == "per_row"


def test_validate_environment_reports_every_bad_value_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "1k")
    monkeypatch.setenv("VLLM_MLX_DEVICE", "GPU")

    with pytest.raises(ValueError) as excinfo:
        envs.validate_environment()

    message = str(excinfo.value)
    assert "VLLM_METAL_SPEC_INGEST_CHUNK must be an integer, got '1k'" in message
    assert "VLLM_MLX_DEVICE must be one of gpu, cpu, got 'GPU'" in message
