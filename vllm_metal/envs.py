# SPDX-License-Identifier: Apache-2.0
"""Environment variable definitions for the vLLM Metal plugin.

This module is the single source of truth for all ``VLLM_METAL_*`` (and
``VLLM_MLX_*``) environment variables.  It mirrors the lazy-evaluation
pattern used by ``vllm/envs.py``: each variable is read from
``os.environ`` on access via ``__getattr__``, so values are never stale
and ``monkeypatch.setenv`` works in tests without extra resets.

During plugin registration (``vllm_metal._register``), the
``environment_variables`` dict is merged into
``vllm.envs.environment_variables`` so that ``validate_environ()``
recognises our variables and does not emit spurious "Unknown vLLM
environment variable" warnings.

``validate_environment`` parses every variable once at startup (from
``MetalPlatform.check_and_update_config``) and reports every bad value
together, so a typo fails the startup rather than the first request that
reads it.  Boolean switches treat ``"1"`` as on and anything else as off.
"""

import logging
import os
import sys
from collections.abc import Callable
from ipaddress import IPv4Address
from typing import TYPE_CHECKING, Any

MLX_DEVICES = ("gpu", "cpu")
MULTIMODAL_MODES = ("auto", "multimodal-native", "text-only")
MM_PREFIX_PATHS = ("kernel", "recompute")
QWEN4_MTP_COMMIT_MODES = ("per_row", "common_prefix")
TQ_PREFILL_MODES = ("auto", "0", "1")
logger = logging.getLogger(__name__)


def configure_mlx_fast_synch(
    tensor_parallel_size: int, *, warn_if_imported: bool = True
) -> str | None:
    """Default Metal TP's CPU/GPU fence mode before worker/device startup."""
    if tensor_parallel_size <= 1:
        return None
    name = "MLX_METAL_FAST_SYNCH"
    value = os.environ.get(name)
    if value is None:
        # MLX caches this on the first Metal fence. An import is only an
        # indication that it may already have happened.
        if warn_if_imported and "mlx.core" in sys.modules:
            logger.warning(
                "Metal TP: MLX is already imported; its Metal synchronization "
                "mode may already be cached. Setting %s now may be too late "
                "for this process. Restart with %s=1 before importing MLX.",
                name,
                name,
            )
        value = os.environ.setdefault(name, "1")
        logger.info("Metal TP: defaulting %s=%s", name, value)
    elif value == "0":
        logger.warning(
            "Metal TP: %s=0 disables fast CPU/GPU synchronization; "
            "tensor-parallel collectives will be slow. Keeping the explicit value.",
            name,
        )
    return value


def _choice(
    name: str, default: str | None, choices: tuple[str, ...]
) -> Callable[[], str | None]:
    """A variable limited to ``choices``; a bad value lists them."""

    def parse() -> str | None:
        raw = os.getenv(name)
        if raw is None:
            return default
        if raw not in choices:
            raise ValueError(f"{name} must be one of {', '.join(choices)}, got {raw!r}")
        return raw

    return parse


def _int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    note: str = "",
) -> Callable[[], int]:
    """An integer variable; a bad value names the variable and the value."""

    def parse() -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from None
        too_low = minimum is not None and value < minimum
        too_high = maximum is not None and value > maximum
        if too_low or too_high:
            if maximum is None:
                bound = f"at least {minimum}"
            elif minimum is None:
                bound = f"at most {maximum}"
            else:
                bound = f"in [{minimum}, {maximum}]"
            raise ValueError(f"{name} must be {bound}{note}, got {raw!r}")
        return value

    return parse


def _bool(name: str, default: bool) -> Callable[[], bool]:
    """A switch: ``"1"`` is on, anything else is off; unset is ``default``."""

    def parse() -> bool:
        raw = os.getenv(name)
        if raw is None:
            return default
        return raw == "1"

    return parse


def _tp_rpc_bind_ip() -> str | None:
    name = "VLLM_METAL_TP_RPC_BIND_IP"
    value = os.getenv(name)
    if value is None:
        return None
    try:
        address = IPv4Address(value)
    except ValueError:
        raise ValueError(
            f"{name} must be a unicast IPv4 address, got {value!r}"
        ) from None
    if address.is_unspecified or address.is_multicast or int(address) == 0xFFFFFFFF:
        raise ValueError(f"{name} must be a unicast IPv4 address, got {value!r}")
    return str(address)


def _auto_or_nonnegative_int(name: str, *, unit: str) -> Callable[[], int | str]:
    """``auto`` (the default) or an integer of at least 0, in ``unit``."""

    def parse() -> int | str:
        raw = os.getenv(name, "auto")
        if raw == "auto":
            return raw
        try:
            value: int | None = int(raw)
        except ValueError:
            value = None
        if value is None or value < 0:
            raise ValueError(
                f"{name} must be auto or a nonnegative integer in {unit}, got {raw!r}"
            )
        return value

    return parse


if TYPE_CHECKING:
    VLLM_METAL_BACKEND: str = "mlx"
    VLLM_MLX_DEVICE: str = "gpu"
    VLLM_METAL_MULTIMODAL_MODE: str = "auto"
    VLLM_METAL_MM_PREFIX_PATH: str | None = None
    VLLM_METAL_MODELSCOPE_CACHE: str | None = None
    VLLM_METAL_QSA_PAGED_INDEX: bool = True
    VLLM_METAL_QSA_BATCH_INDEX: bool = True
    VLLM_METAL_QSA_PACK_INDEX_PAGES: bool = True
    VLLM_METAL_QSA_PAIRED_ATTN: bool = True
    VLLM_METAL_QSA_VARLEN_DECODE: bool = True
    VLLM_METAL_QSA_VARLEN_PROJECTIONS: bool = True
    VLLM_METAL_GDN_LAZY_KERNELS: bool = True
    VLLM_METAL_QWEN4_QK_FUSION: bool = True
    VLLM_METAL_QWEN4_MIXED_HC: bool = True
    VLLM_METAL_QWEN4_STAGED_SUBMIT: bool = True
    VLLM_METAL_QWEN4_SUBMIT_WARMUP: int = 6
    VLLM_METAL_QWEN4_SUBMIT_INTERVAL: int = 3
    VLLM_METAL_QWEN4_FAST_HOST: bool = True
    VLLM_METAL_QWEN4_PLE_ASYNC_ROWS: bool = True
    VLLM_METAL_QWEN4_GDN_DECODE_PREWORK: bool = True
    VLLM_METAL_QWEN4_GDN_DECODE_COMPACT: bool = True
    VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK: bool = True
    VLLM_METAL_QWEN4_PLE_VARLEN: bool = True
    VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK: bool = True
    VLLM_METAL_QWEN4_GDN_DECODE_GATES: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_INDICES: bool = True
    VLLM_METAL_QWEN4_QSA_PAGED_DECODE: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_QK: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK: bool = True
    VLLM_METAL_QWEN4_QSA_DECODE_GATE: bool = True
    VLLM_METAL_QWEN4_COMPILED_HC: bool = True
    VLLM_METAL_QWEN4_HC_DECODE_NORM: bool = True
    VLLM_METAL_QWEN4_HC_DECODE_DOWN: bool = True
    VLLM_METAL_QWEN4_HC_DECODE_UP_MIX: bool = True
    VLLM_METAL_QWEN4_HC_FINAL: bool = True
    VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION: bool = True
    VLLM_METAL_QWEN4_PREFILL_HC: bool = True
    VLLM_METAL_QWEN4_HC_UP_MIX: bool = True
    VLLM_METAL_QWEN4_MOE_PREFILL: bool = True
    VLLM_METAL_QWEN4_MOE_DECODE_FUSED: bool = True
    VLLM_METAL_QWEN4_VERIFY_GDN_FUSED: bool = True
    VLLM_METAL_QWEN4_VERIFY_MOE_FUSED: bool = True
    VLLM_METAL_QWEN4_VERIFY_QSA_FUSED: bool = True
    VLLM_METAL_QWEN4_VERIFY_HC_FUSED: bool = True
    VLLM_METAL_EXPERIMENT_QWEN4_MTP: bool = False
    VLLM_METAL_QWEN4_MTP_BATCH_RESCAN: bool = True
    VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE: bool = False
    VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT: bool = True
    VLLM_METAL_QWEN4_MTP_SLIM_GRAPH: bool = True
    VLLM_METAL_QWEN4_MTP_CACHE_VERIFY: bool = True
    VLLM_METAL_QWEN4_MTP_INDEX_PLE: bool = True
    VLLM_METAL_QWEN4_MTP_LOCKSTEP: bool = False
    VLLM_METAL_QWEN4_MTP_COMMIT: str = "per_row"
    VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB: bool = True
    VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE: int = 100_352
    VLLM_METAL_DECODE_PIPELINE: bool = True
    VLLM_METAL_ADAPTIVE_PREFILL_CHUNK: bool = False
    VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK: int = 256
    VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE: int = 1
    VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS: int = 1024
    VLLM_METAL_NGRAM_INTERLEAVE: bool = False
    VLLM_METAL_COMPILED_MLP: bool = False
    VLLM_METAL_NATIVE_SAMPLING: bool = True
    VLLM_METAL_MLA_KERNEL: bool = False
    VLLM_METAL_DISABLE_NAX: bool = False
    VLLM_METAL_QWEN4_QSA_NAX: bool = True
    VLLM_METAL_NAX_GQA_PREFILL: bool = True
    VLLM_METAL_DISABLE_GQA_DECODE: bool = False
    VLLM_METAL_TQ_PREFILL: str = "auto"
    VLLM_METAL_TQ_PREFILL_MAX_MIB: int | str = "auto"
    VLLM_METAL_SPEC_VERIFY_WINDOW: bool = False
    VLLM_METAL_SPEC_INGEST_CHUNK: int = 1024
    VLLM_METAL_BUILD_FROM_SOURCE: bool = False
    VLLM_METAL_VISIBLE_DEVICES: str | None = None
    VLLM_METAL_RING_BASE_PORT: int = 32323
    VLLM_METAL_TP_INIT_TIMEOUT: int = 300
    VLLM_METAL_TP_RPC_BIND_IP: str | None = None
    VLLM_METAL_KV_OFFLOAD: bool = True
    VLLM_METAL_KV_OFFLOAD_DIR: str | None = None
    VLLM_METAL_KV_COMMIT_PROBE: bool = True
    VLLM_METAL_PLE_ROW_CACHE_MB: int = 128

environment_variables: dict[str, Callable[[], Any]] = {
    # Opt-in PyTorch MPS backend; model capabilities are checked by the worker.
    "VLLM_METAL_BACKEND": _choice("VLLM_METAL_BACKEND", "mlx", ("mlx", "mps")),
    # MLX device type: "gpu" (default) or "cpu".
    "VLLM_MLX_DEVICE": _choice("VLLM_MLX_DEVICE", "gpu", MLX_DEVICES),
    # Packed hot-row L1 per offloaded quantized PLE table (128 MiB; 0 disables it).
    "VLLM_METAL_PLE_ROW_CACHE_MB": _int("VLLM_METAL_PLE_ROW_CACHE_MB", 128, minimum=0),
    # Multimodal serving mode:
    # - "auto": known-incompatible multimodal checkpoints fall back to the
    #   text-only compatibility path; Gemma 4 serves images through the
    #   vision sidecar on the mlx_lm text backbone when the checkpoint allows.
    # - "multimodal-native": keep native multimodal loading enabled.
    # - "text-only": force the text-only path for every multimodal checkpoint.
    "VLLM_METAL_MULTIMODAL_MODE": _choice(
        "VLLM_METAL_MULTIMODAL_MODE", "auto", MULTIMODAL_MODES
    ),
    # Gemma 4 vision image-block attention path: "kernel" (default) hands the
    # per-row block ranges to the tiled Metal prefill kernel; "recompute"
    # keeps the MLX SDPA recompute of the block rows after the kernel
    # (the reference path).  Read per forward.
    "VLLM_METAL_MM_PREFIX_PATH": _choice(
        "VLLM_METAL_MM_PREFIX_PATH", None, MM_PREFIX_PATHS
    ),
    # Custom cache directory for ModelScope downloads (None if unset).
    "VLLM_METAL_MODELSCOPE_CACHE": lambda: os.getenv("VLLM_METAL_MODELSCOPE_CACHE"),
    "VLLM_METAL_QSA_PACK_INDEX_PAGES": _bool("VLLM_METAL_QSA_PACK_INDEX_PAGES", True),
    "VLLM_METAL_QSA_PAIRED_ATTN": _bool("VLLM_METAL_QSA_PAIRED_ATTN", True),
    "VLLM_METAL_QSA_VARLEN_DECODE": _bool("VLLM_METAL_QSA_VARLEN_DECODE", True),
    "VLLM_METAL_QSA_VARLEN_PROJECTIONS": _bool(
        "VLLM_METAL_QSA_VARLEN_PROJECTIONS", True
    ),
    "VLLM_METAL_QSA_PAGED_INDEX": _bool("VLLM_METAL_QSA_PAGED_INDEX", True),
    "VLLM_METAL_QSA_BATCH_INDEX": _bool("VLLM_METAL_QSA_BATCH_INDEX", True),
    # Enable lazy GDN kernels by default.
    # Set to "0" to force the eager conv / C++ recurrent fallback path.
    "VLLM_METAL_GDN_LAZY_KERNELS": _bool("VLLM_METAL_GDN_LAZY_KERNELS", True),
    "VLLM_METAL_QWEN4_QK_FUSION": _bool("VLLM_METAL_QWEN4_QK_FUSION", True),
    "VLLM_METAL_QWEN4_MIXED_HC": _bool("VLLM_METAL_QWEN4_MIXED_HC", True),
    # Submit early Qwen4 decoder layers during small-step graph construction.
    "VLLM_METAL_QWEN4_STAGED_SUBMIT": _bool("VLLM_METAL_QWEN4_STAGED_SUBMIT", True),
    "VLLM_METAL_QWEN4_SUBMIT_WARMUP": _int(
        "VLLM_METAL_QWEN4_SUBMIT_WARMUP", 6, minimum=0
    ),
    "VLLM_METAL_QWEN4_SUBMIT_INTERVAL": _int(
        "VLLM_METAL_QWEN4_SUBMIT_INTERVAL", 3, minimum=1
    ),
    # Independent host optimizations for single-request Qwen4 text decode.
    "VLLM_METAL_QWEN4_FAST_HOST": _bool("VLLM_METAL_QWEN4_FAST_HOST", True),
    "VLLM_METAL_QWEN4_PLE_ASYNC_ROWS": _bool("VLLM_METAL_QWEN4_PLE_ASYNC_ROWS", True),
    # Fuse Qwen4 GDN decode conv, Q/K L2 norm and the gated output norm.
    "VLLM_METAL_QWEN4_GDN_DECODE_PREWORK": _bool(
        "VLLM_METAL_QWEN4_GDN_DECODE_PREWORK", True
    ),
    # Independent one-token text decode paths.
    "VLLM_METAL_QWEN4_GDN_DECODE_COMPACT": _bool(
        "VLLM_METAL_QWEN4_GDN_DECODE_COMPACT", True
    ),
    "VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK": _bool(
        "VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK", True
    ),
    "VLLM_METAL_QWEN4_PLE_VARLEN": _bool("VLLM_METAL_QWEN4_PLE_VARLEN", True),
    "VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK": _bool(
        "VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK", True
    ),
    "VLLM_METAL_QWEN4_GDN_DECODE_GATES": _bool(
        "VLLM_METAL_QWEN4_GDN_DECODE_GATES", True
    ),
    "VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK": _bool(
        "VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK", True
    ),
    "VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED": _bool(
        "VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED", True
    ),
    "VLLM_METAL_QWEN4_QSA_DECODE_INDICES": _bool(
        "VLLM_METAL_QWEN4_QSA_DECODE_INDICES", True
    ),
    "VLLM_METAL_QWEN4_QSA_PAGED_DECODE": _bool(
        "VLLM_METAL_QWEN4_QSA_PAGED_DECODE", True
    ),
    "VLLM_METAL_QWEN4_QSA_DECODE_QK": _bool("VLLM_METAL_QWEN4_QSA_DECODE_QK", True),
    "VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK": _bool(
        "VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK", True
    ),
    "VLLM_METAL_QWEN4_QSA_DECODE_GATE": _bool("VLLM_METAL_QWEN4_QSA_DECODE_GATE", True),
    "VLLM_METAL_QWEN4_COMPILED_HC": _bool("VLLM_METAL_QWEN4_COMPILED_HC", True),
    "VLLM_METAL_QWEN4_HC_DECODE_NORM": _bool("VLLM_METAL_QWEN4_HC_DECODE_NORM", True),
    "VLLM_METAL_QWEN4_HC_DECODE_DOWN": _bool("VLLM_METAL_QWEN4_HC_DECODE_DOWN", True),
    "VLLM_METAL_QWEN4_HC_DECODE_UP_MIX": _bool(
        "VLLM_METAL_QWEN4_HC_DECODE_UP_MIX", True
    ),
    "VLLM_METAL_QWEN4_HC_FINAL": _bool("VLLM_METAL_QWEN4_HC_FINAL", True),
    "VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION": _bool(
        "VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION", True
    ),
    "VLLM_METAL_QWEN4_PREFILL_HC": _bool("VLLM_METAL_QWEN4_PREFILL_HC", True),
    "VLLM_METAL_QWEN4_MOE_PREFILL": _bool("VLLM_METAL_QWEN4_MOE_PREFILL", True),
    "VLLM_METAL_QWEN4_MOE_DECODE_FUSED": _bool(
        "VLLM_METAL_QWEN4_MOE_DECODE_FUSED", True
    ),
    "VLLM_METAL_QWEN4_HC_UP_MIX": _bool("VLLM_METAL_QWEN4_HC_UP_MIX", True),
    "VLLM_METAL_QWEN4_MTP_BATCH_RESCAN": _bool(
        "VLLM_METAL_QWEN4_MTP_BATCH_RESCAN", True
    ),
    "VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE": _bool(
        "VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE", False
    ),
    "VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT": _bool(
        "VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT", True
    ),
    "VLLM_METAL_QWEN4_MTP_SLIM_GRAPH": _bool("VLLM_METAL_QWEN4_MTP_SLIM_GRAPH", True),
    "VLLM_METAL_QWEN4_MTP_CACHE_VERIFY": _bool(
        "VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", True
    ),
    "VLLM_METAL_QWEN4_MTP_INDEX_PLE": _bool("VLLM_METAL_QWEN4_MTP_INDEX_PLE", True),
    "VLLM_METAL_QWEN4_MTP_LOCKSTEP": _bool("VLLM_METAL_QWEN4_MTP_LOCKSTEP", False),
    "VLLM_METAL_QWEN4_MTP_COMMIT": _choice(
        "VLLM_METAL_QWEN4_MTP_COMMIT", "per_row", QWEN4_MTP_COMMIT_MODES
    ),
    # Restrict eligible single-request Qwen4 proposals to a prefix of the LM head.
    "VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB": _bool("VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB", True),
    "VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE": _int(
        "VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE", 100_352
    ),
    # Single-request BF16 verification windows in the Qwen4 MTP experiment.
    "VLLM_METAL_QWEN4_VERIFY_GDN_FUSED": _bool(
        "VLLM_METAL_QWEN4_VERIFY_GDN_FUSED", True
    ),
    "VLLM_METAL_QWEN4_VERIFY_MOE_FUSED": _bool(
        "VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", True
    ),
    "VLLM_METAL_QWEN4_VERIFY_QSA_FUSED": _bool(
        "VLLM_METAL_QWEN4_VERIFY_QSA_FUSED", True
    ),
    "VLLM_METAL_QWEN4_VERIFY_HC_FUSED": _bool("VLLM_METAL_QWEN4_VERIFY_HC_FUSED", True),
    "VLLM_METAL_EXPERIMENT_QWEN4_MTP": _bool("VLLM_METAL_EXPERIMENT_QWEN4_MTP", False),
    # One-step-ahead decode pipelining (default on). Eligible pure-decode
    # native samples (including seeded requests) defer the sync one step so the
    # next graph build and submit overlap the in-flight GPU forward.
    # Set to "0" to force synchronous sampling.
    "VLLM_METAL_DECODE_PIPELINE": _bool("VLLM_METAL_DECODE_PIPELINE", True),
    "VLLM_METAL_ADAPTIVE_PREFILL_CHUNK": _bool(
        "VLLM_METAL_ADAPTIVE_PREFILL_CHUNK", False
    ),
    "VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK": _int(
        "VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK", 256, minimum=1
    ),
    "VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE": _int(
        "VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE", 1, minimum=0
    ),
    "VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS": _int(
        "VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS", 1024, minimum=1
    ),
    "VLLM_METAL_NGRAM_INTERLEAVE": _bool("VLLM_METAL_NGRAM_INTERLEAVE", False),
    # Compiled stateless-MLP dispatch (opt-in): decode-shaped MLP/MoE
    # block calls run through an mx.compile trace, fusing the per-layer
    # elementwise glue. Bitwise-identical on the quantized serving path;
    # set to "1" to enable, the default keeps the eager per-op dispatch.
    "VLLM_METAL_COMPILED_MLP": _bool("VLLM_METAL_COMPILED_MLP", False),
    # MLX-native random sampling (default on); greedy behavior is unchanged.
    # Seeded requests use per-request MLX keys in sync and deferred sampling.
    # Eligible Qwen MTP requests use the same sampler during verification.
    # Set to "0" to sample every non-greedy step with the torch sampler.
    "VLLM_METAL_NATIVE_SAMPLING": _bool("VLLM_METAL_NATIVE_SAMPLING", True),
    # Experimental MLA Metal decode kernel (RFC #360). Off by default —
    # the MLA wrapper uses the MLX SDPA per-request slow path unless
    # this opt-in is set. Set to "1" to route absorbed-MLA decode
    # through the single-pass Metal kernel when the workload matches
    # the kernel's instantiated specialization (kv_lora_rank=512,
    # qk_rope_head_dim=64, block_size ∈ {16, 32}, fp16/bf16,
    # decode-only).
    "VLLM_METAL_MLA_KERNEL": _bool("VLLM_METAL_MLA_KERNEL", False),
    # Emergency override for automatic M5 NAX prefill attention.
    "VLLM_METAL_DISABLE_NAX": _bool("VLLM_METAL_DISABLE_NAX", False),
    # Allow tensor-unit sparse prefill on supported Qwen4 layouts.
    "VLLM_METAL_QWEN4_QSA_NAX": _bool("VLLM_METAL_QWEN4_QSA_NAX", True),
    # Automatic grouped NAX prefill admission; set to "0" for upstream only.
    # The native module reads this once at load, so restart workers to change it.
    "VLLM_METAL_NAX_GQA_PREFILL": _bool("VLLM_METAL_NAX_GQA_PREFILL", True),
    # Emergency override for the GQA-shared flash-decode dispatch gate
    # (issue #713): force long-context decode back to the established
    # per-token / split-KV kernels. Mainly a benchmarking/A-B escape
    # hatch so controlled comparisons can run under the server topology.
    "VLLM_METAL_DISABLE_GQA_DECODE": _bool("VLLM_METAL_DISABLE_GQA_DECODE", False),
    # TQ materialized prefill: auto enables only when NAX is available;
    # 1 explicitly opts into tiled prefill on older GPUs, 0 disables it.
    "VLLM_METAL_TQ_PREFILL": _choice("VLLM_METAL_TQ_PREFILL", "auto", TQ_PREFILL_MODES),
    # Temporary-workspace allowance, deducted before KV sizing. Auto takes
    # 2% of the recommended working set (256 MiB to 2 GiB). A numeric value
    # sets an explicit MiB limit; 0 disables. Set before worker startup.
    "VLLM_METAL_TQ_PREFILL_MAX_MIB": _auto_or_nonnegative_int(
        "VLLM_METAL_TQ_PREFILL_MAX_MIB", unit="MiB"
    ),
    # Spec-decode verification window mode (issue #465). Off by default —
    # verify windows keep the expanded per-token layout (main behavior)
    # unless this opt-in is set. Set to "1" to merge K+1 verify windows
    # into one segment and share each KV block load across the window
    # rows. Profitability is chip- and shape-dependent: measured wins at
    # conc >= 4 with 8k+ context (M2 Ultra / M3 Ultra / M4 Pro, up to
    # +40% e2e at conc 16-32), measured losses single-stream on M4 Pro
    # and at conc 32 on M2 Max. Outputs are bitwise identical either way.
    "VLLM_METAL_SPEC_VERIFY_WINDOW": _bool("VLLM_METAL_SPEC_VERIFY_WINDOW", False),
    # Max tokens of cold draft KV ingested per forward (issue #482,
    # direction 3). The first propose of a fresh prefix ingests the whole
    # prompt into the draft model's KV in one tiled prefill forward;
    # chunking bounds the stall at any single dispatch and the logits peak
    # allocation (draft_vocab x chunk instead of x prompt length). 1024
    # tokens is ~2 ms of draft-model work on a modern M-series chip; a
    # multiple of the block size is recommended. Set to "0" to restore the
    # single-forward behavior.
    "VLLM_METAL_SPEC_INGEST_CHUNK": _int(
        "VLLM_METAL_SPEC_INGEST_CHUNK",
        1024,
        minimum=0,
        note=" (0 means single-forward ingest)",
    ),
    # When set, compile the native _paged_ops extension from source at runtime
    # instead of loading the prebuilt artifact shipped in the wheel. Intended
    # for kernel developers / source installs; requires Xcode command-line
    # tools (clang++). Default off — release wheels ship the .so prebuilt.
    "VLLM_METAL_BUILD_FROM_SOURCE": _bool("VLLM_METAL_BUILD_FROM_SOURCE", False),
    # Per-worker visible-device list set by vLLM's Ray executor (the
    # CUDA_VISIBLE_DEVICES analog for Metal; see MetalPlatform.device_control_env_var).
    # Registered here only so validate_environ() does not warn — vLLM reads it
    # from os.environ directly.
    "VLLM_METAL_VISIBLE_DEVICES": lambda: os.getenv("VLLM_METAL_VISIBLE_DEVICES"),
    # Base TCP port for PP and TP MLX ring bootstrap;
    # group rank r binds base + r (default 32323/32324 for two ranks). Set the same
    # value on every node to move the ring off a busy port. Default matches
    # mlx.launch's starting_port. See distributed.md#pipeline-parallelism.
    "VLLM_METAL_RING_BASE_PORT": _int(
        "VLLM_METAL_RING_BASE_PORT",
        32323,
        minimum=1024,
        maximum=65535,
        note=" (the user-port range)",
    ),
    # Seconds to wait for native MLX TP init (ring/JACCL mx.distributed.init
    # plus mx.eval of the membership all_gather). Only native init holds the
    # GIL; mx.eval releases it. Timeout uses _exit(1), which skips Python
    # finally handlers and can leave mlx_group_*.json behind. Cleanup is
    # guaranteed for normal completion and exceptions only. 0 disables.
    "VLLM_METAL_TP_INIT_TIMEOUT": _int(
        "VLLM_METAL_TP_INIT_TIMEOUT",
        300,
        minimum=0,
        note=" (0 disables the native TP init watchdog)",
    ),
    # Optional driver-side address for the Ray TP RPC broadcast TCP socket.
    "VLLM_METAL_TP_RPC_BIND_IP": _tp_rpc_bind_ip,
    # Automatic host pool and disk tier. Explicit offloading flags take precedence.
    "VLLM_METAL_KV_OFFLOAD": _bool("VLLM_METAL_KV_OFFLOAD", True),
    # Override the automatic disk store under VLLM_CACHE_ROOT.
    "VLLM_METAL_KV_OFFLOAD_DIR": lambda: os.getenv("VLLM_METAL_KV_OFFLOAD_DIR"),
    # Startup commit probe for the lazily allocated KV pool (default on).
    # Requesting Metal residency can back the whole pool at startup.
    # Before allocating it, the planner forces a bounded sample of the
    # planned pool resident at startup, drops it again, and reports what the
    # machine had free; if the kernel had to page memory out to back the
    # sample, the pool is sized down to what is free. Set to "0" to skip the
    # touch (no sample, no sizing change).
    "VLLM_METAL_KV_COMMIT_PROBE": _bool("VLLM_METAL_KV_COMMIT_PROBE", True),
}


def validate_environment() -> None:
    """Parse every variable once and report all bad values together."""
    errors = []
    for name, parse in environment_variables.items():
        try:
            parse()
        except ValueError as exc:
            message = str(exc)
            errors.append(message if message.startswith(name) else f"{name}: {message}")
    if errors:
        raise ValueError("Invalid vllm-metal environment: " + "; ".join(errors))


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # Mirrors vllm/envs.py; enables tab-completion and introspection.
    return list(environment_variables.keys())
