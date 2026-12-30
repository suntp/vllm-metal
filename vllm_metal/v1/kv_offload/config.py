# SPDX-License-Identifier: Apache-2.0
"""Config hook for KV offloading on Metal.

No mlx import here: the engine-core process loads this module.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import vllm.envs as vllm_envs
from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

import vllm_metal.envs as envs

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.v1.kv_offload.config import OffloadingConfig

logger = init_logger(__name__)


def _configure_kv_events(vllm_config: VllmConfig, extra: dict[str, Any]) -> None:
    """Set each tier's ``enable_kv_events`` when KV cache events are on.

    A tier emits events only when its own switch and the global
    ``enable_kv_cache_events`` are both set. Upstream's tier warns when only
    its own switch is set.
    """
    events_config = vllm_config.kv_events_config
    globally_on = bool(events_config and events_config.enable_kv_cache_events)
    for tier in extra.get("secondary_tiers") or []:
        if not isinstance(tier, dict):
            continue
        if globally_on:
            tier.setdefault("enable_kv_events", True)


def _kv_dtype_bytes(cache_dtype: str, model_dtype: Any) -> int:
    """Bytes per KV element for ``--kv-cache-dtype``; ``auto`` follows the model."""
    if cache_dtype == "auto":
        return int(model_dtype.itemsize)
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

    return int(STR_DTYPE_TO_TORCH_DTYPE[cache_dtype].itemsize)


# Measured in #1037: two full-length requests is the smallest RAM cache with no
# store retries on Mistral-7B and Qwen3-32B at concurrency 4. A store that
# does not fit is retried on the next step. In a pool smaller than one request
# every retry can fail, so the tiering spec warns at startup.
_DEFAULT_POOL_REQUESTS = 2

# Copy of MLA_DEFAULT_QK_ROPE_HEAD_DIM. Its module imports mlx.
_MLA_DEFAULT_QK_ROPE_HEAD_DIM = 64

# Internal: set when this hook chose the pool size, so the memory planner may
# shrink it to fit. The hook runs again in the engine core, where the size
# alone would look user-set. Users must not set it.
AUTO_POOL_KEY = "_metal_auto_pool"
# Also remember the decision on CacheConfig, outside the user-supplied JSON.
# False preserves an explicit zero after vLLM's size flag has been cleared.
AUTO_OFFLOAD_KEY = "_metal_auto_offload"
_OFFLOAD_CONNECTORS = ("OffloadingConnector", "MetalOffloadingConnector")
_FS_TIER_TYPES = ("fs", "MetalFileSystemTierManager")

# Bound SSD use on both large and nearly full volumes, and skip tiny stores.
_GIB = 1 << 30
_AUTO_MAX_BYTES = 32 * _GIB
_AUTO_VOLUME_SHARE = 0.10
_AUTO_FREE_SHARE = 0.50
_AUTO_MIN_BYTES = 2 * _GIB


def uses_staging(extra: Mapping[str, Any]) -> bool:
    """Whether the host pool releases persisted chunks after transfer."""
    keep_host_cache = extra.get("keep_host_cache", False)
    if not isinstance(keep_host_cache, bool):
        raise ValueError("keep_host_cache must be a boolean")
    return not keep_host_cache and any(
        isinstance(tier, dict) and tier.get("type") in _FS_TIER_TYPES
        for tier in extra.get("secondary_tiers") or ()
    )


def aligned_chunk_bytes(per_block_bytes: int, blocks_per_chunk: int) -> int:
    """Match the shared offload region's per-chunk padding."""
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    return round_up(
        per_block_bytes * blocks_per_chunk, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    )


def request_chunk_count(config: OffloadingConfig, tokens: int) -> int:
    """Chunks for one prefix, including one boundary chunk per Mamba group."""
    chunks = 0
    for group in config.groups:
        count = -(-tokens // (group.tokens_per_block * config.cache.blocks_per_chunk))
        chunks += min(count, group.sliding_window_size_in_chunks or count)
    return chunks


def hybrid_pool_bytes(
    vllm_config: VllmConfig, config: OffloadingConfig, *, prefill_only: bool = False
) -> int:
    """Two prefixes floored at one prefill step, or just that floor."""
    tokens_per_chunk = config.groups[0].tokens_per_block * config.cache.blocks_per_chunk
    tokens = vllm_config.scheduler_config.max_num_batched_tokens
    chunks = -(-tokens // tokens_per_chunk) * len(config.groups)
    if not prefill_only:
        prefix = request_chunk_count(config, vllm_config.model_config.max_model_len)
        chunks = max(chunks, _DEFAULT_POOL_REQUESTS * prefix)
    return chunks * aligned_chunk_bytes(
        config.worker_kv_bytes_per_block, config.cache.blocks_per_chunk
    )


def default_host_pool_bytes(vllm_config: VllmConfig) -> int:
    """Initial estimate for two ``max_model_len`` requests of KV.

    The planner sizes staging separately once it knows the chunk layout.
    Full-attention models use ``2 * kv_heads * head_size`` elements per token
    and layer. MLA keeps one latent row of
    ``kv_lora_rank + qk_rope_head_dim``. A compressed layout only lets the
    same bytes hold more blocks. The token count rounds up to whole blocks
    once the block size is known.
    """
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    cache_config = vllm_config.cache_config
    text_config = model_config.hf_text_config
    # Metal runs MLA whenever the checkpoint has kv_lora_rank
    # (MetalModelRunner.is_mla). vLLM's use_mla can be False for those, e.g.
    # MiniCPM3, and then reports the per-head K/V shape.
    kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
    if kv_lora_rank is not None:
        per_layer = int(kv_lora_rank) + int(
            getattr(text_config, "qk_rope_head_dim", _MLA_DEFAULT_QK_ROPE_HEAD_DIM)
        )
    else:
        per_layer = (
            2
            * model_config.get_num_kv_heads(parallel_config)
            * model_config.get_head_size()
        )
    per_token = (
        per_layer
        * model_config.get_num_layers_by_block_type(parallel_config)
        * _kv_dtype_bytes(cache_config.cache_dtype, model_config.dtype)
    )
    tokens = int(model_config.max_model_len)
    block_size = cache_config.block_size
    if block_size:
        tokens = -(-tokens // block_size) * block_size
    return per_token * tokens * _DEFAULT_POOL_REQUESTS


def _validate_offloading(vllm_config: VllmConfig, *, auto: bool) -> None:
    cache_config = vllm_config.cache_config
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        auto or cache_config.kv_offloading_size is not None
    ) and cache_config.kv_offloading_backend != "native":
        raise NotImplementedError(
            "Metal supports only --kv-offloading-backend native; "
            f"'{cache_config.kv_offloading_backend}' is not supported."
        )
    if vllm_envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
        raise NotImplementedError(
            "VLLM_USE_SIMPLE_KV_OFFLOAD is not supported on Metal; "
            "unset it to use the native KV offloading connector."
        )
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size != 1:
        raise NotImplementedError(
            "KV offloading on Metal does not support pipeline "
            "parallelism yet; run with pipeline_parallel_size=1."
        )
    # Each DP engine would cap the same disk root and evict the others' files.
    if parallel_config.data_parallel_size != 1:
        raise NotImplementedError(
            "KV offloading on Metal does not support data parallelism; "
            "run with data_parallel_size=1."
        )
    # Refused before the weights load. The connector checks the KV cache spec
    # later, before the KV cache is allocated.
    model_config = vllm_config.model_config
    if model_config.runner_type == "pooling":
        raise NotImplementedError(
            "KV offloading on Metal does not support pooling models."
        )
    if model_config.is_hybrid:
        for supported, requirement in (
            (cache_config.enable_prefix_caching, "--enable-prefix-caching"),
            (cache_config.mamba_cache_mode == "align", "mamba_cache_mode='align'"),
            (parallel_config.tensor_parallel_size == 1, "tensor_parallel_size=1"),
        ):
            if not supported:
                raise NotImplementedError(
                    f"Hybrid KV offloading on Metal requires {requirement}."
                )
        if (
            kv_transfer_config is not None
            and kv_transfer_config.kv_load_failure_policy != "fail"
        ):
            raise ValueError(
                "Hybrid KV offloading requires kv_load_failure_policy='fail'; "
                "'recompute' cannot restore recurrent boundary states."
            )
    speculative_config = vllm_config.speculative_config
    from vllm_metal.patches.qwen4_registry import is_qwen4_dflash

    if (
        not is_qwen4_dflash(speculative_config)
        and speculative_config is not None
        and speculative_config.method
        in (
            "dflash",
            "dspark",
        )
    ):
        # Block drafters require a separate target/draft restore protocol.
        raise NotImplementedError(
            "KV offloading on Metal does not support "
            f"{speculative_config.method} target/draft cache groups; remove "
            "--kv-offloading-size and any offloading connector from "
            "--kv-transfer-config."
        )
    # Read as upstream's build_offloading_config does. Metal skips the
    # per-layer canonical check, so the disk tier would file uncertified
    # pages under a canonical namespace.
    if kv_transfer_config is not None and bool(
        kv_transfer_config.kv_connector_extra_config.get("canonical_layout", False)
    ):
        raise NotImplementedError(
            "KV offloading on Metal does not support canonical_layout; remove "
            "it from kv_connector_extra_config."
        )

    # The host pool is shared in-process. See shared_region.py.
    if parallel_config.distributed_executor_backend != "uni":
        raise NotImplementedError(
            "KV offloading on Metal requires the single-process executor "
            "(--distributed-executor-backend uni); got "
            f"'{parallel_config.distributed_executor_backend}'."
        )


def supports_async_mtp_transfer(vllm_config: VllmConfig) -> bool:
    """Only the local offloader shares Metal's before-gather state fence."""
    transfer = vllm_config.kv_transfer_config
    return (
        transfer is None
        or getattr(transfer, "kv_connector", None) in _OFFLOAD_CONNECTORS
    )


def _async_qwen4_offload(vllm_config: VllmConfig) -> bool:
    if not vllm_config.model_config.is_hybrid:
        return False
    from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier

    return (
        uses_qwen4_verifier(vllm_config.speculative_config)
        and vllm_config.scheduler_config.async_scheduling
    )


def _auto_offload_skip_reason(vllm_config: VllmConfig) -> str | None:
    """Routine exclusions from automatic offloading, before any disk access."""
    model = vllm_config.model_config
    cache = vllm_config.cache_config
    if envs.VLLM_METAL_BACKEND != "mlx":
        return "The MPS backend does not support KV transfer."
    if cache.enable_prefix_caching is not True:
        return "Prefix caching is disabled."
    if model is None or model.runner_type != "generate":
        return "Automatic offloading requires a generation model."
    if vllm_config.speculative_config is not None and not _async_qwen4_offload(
        vllm_config
    ):
        return "Speculative decoding is enabled."
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        return "Automatic offloading requires tensor_parallel_size=1."
    if (
        model.is_attention_free
        or model.is_encoder_decoder
        or vllm_config.is_mm_encoder_only
    ):
        return "Automatic offloading requires a decoder KV cache."
    # vLLM can clear sliding_window while MLX still reads per-layer windows.
    if model.get_sliding_window() is not None or "sliding_attention" in (
        getattr(model.hf_text_config, "layer_types", None) or ()
    ):
        return "Sliding-window KV groups are unsupported."
    if cache.prefix_caching_hash_algo not in ("sha256", "sha256_cbor"):
        return (
            f"Hash algorithm {cache.prefix_caching_hash_algo!r} has no fixed default "
            "seed for reuse across restarts."
        )
    return None


def _auto_disk_tier(root_dir: str) -> dict[str, Any]:
    from vllm_metal.v1.kv_offload.fs_tier import prepare_root_dir

    store_dir = prepare_root_dir(root_dir)
    with tempfile.NamedTemporaryFile(dir=store_dir) as probe:
        probe.write(b"kv")
        probe.flush()
        os.fsync(probe.fileno())

    # Counting existing blocks would duplicate the tier's recursive startup scan.
    usage = shutil.disk_usage(store_dir)
    cap = min(
        _AUTO_MAX_BYTES,
        int(usage.total * _AUTO_VOLUME_SHARE),
        int(usage.free * _AUTO_FREE_SHARE),
    )
    if min(usage.free, cap) < _AUTO_MIN_BYTES:
        raise ValueError(
            f"Insufficient disk space ({usage.free / _GIB:.2f} GiB free, "
            f"{cap / _GIB:.2f} GiB cap, {_AUTO_MIN_BYTES / _GIB:g} GiB minimum)."
        )
    return {"type": "fs", "root_dir": root_dir, "max_size_gib": cap / _GIB}


def _configure_connector(
    vllm_config: VllmConfig, kv_transfer_config: KVTransferConfig
) -> None:
    cache_config = vllm_config.cache_config
    kv_offloading_size = cache_config.kv_offloading_size
    model_config = vllm_config.model_config
    kv_transfer_config.kv_connector = "MetalOffloadingConnector"
    kv_transfer_config.kv_connector_module_path = "vllm_metal.v1.kv_offload.connector"
    # Upstream forces kv_both for offloading. kv_producer would disable the
    # scheduler's defer_block_free protection.
    if kv_transfer_config.kv_role not in (None, "kv_both"):
        logger.warning(
            "KV offloading on Metal overrides kv_role=%r to 'kv_both'.",
            kv_transfer_config.kv_role,
        )
    kv_transfer_config.kv_role = "kv_both"
    extra = kv_transfer_config.kv_connector_extra_config
    if model_config.is_hybrid:
        kv_transfer_config.kv_load_failure_policy = "fail"
        extra["sync_load_budget_bytes"] = 0  # vLLM #72696
    if kv_offloading_size is not None:
        extra["cpu_bytes_to_use"] = int(kv_offloading_size * _GIB)
        extra.pop(AUTO_POOL_KEY, None)  # a user-set size is never capped
        cache_config.kv_offloading_size = None
    elif model_config.is_hybrid and "cpu_bytes_to_use" not in extra:
        extra[AUTO_POOL_KEY] = True  # Sized after KV groups are resolved.
    elif "cpu_bytes_to_use" not in extra:
        extra["cpu_bytes_to_use"] = default_host_pool_bytes(vllm_config)
        extra[AUTO_POOL_KEY] = True
        if not uses_staging(extra):
            logger.info_once(
                "KV offloading on Metal: no --kv-offloading-size given, so the host "
                "pool defaults to %.2f GiB, two --max-model-len requests (%d tokens "
                "each) of KV; it may be capped to fit the budget.",
                extra["cpu_bytes_to_use"] / _GIB,
                model_config.max_model_len,
            )
    # Only "fs" works here; "obj" needs NIXL, which has no macOS build.
    # The spec renames "fs" to MetalFileSystemTierManager. This hook runs again
    # in the engine core and sees that name.
    tiers = extra.get("secondary_tiers") or []
    for tier in tiers:
        tier_type = tier.get("type") if isinstance(tier, dict) else None
        if tier_type not in _FS_TIER_TYPES:
            raise NotImplementedError(
                f"Secondary KV tier type '{tier_type}' is not "
                "supported on Metal; only 'fs' (filesystem) is "
                "available (the 'obj' tier requires NIXL, which has "
                "no macOS build)."
            )
    _configure_kv_events(vllm_config, extra)
    # One Metal spec serves the host pool and secondary tiers. Unknown names
    # fail here, not as a CUDA-bound spec deep inside engine start.
    spec_name = extra.get("spec_name")
    if spec_name not in (
        None,
        "CPUOffloadingSpec",
        "TieringOffloadingSpec",
        "MetalTieringOffloadingSpec",
    ):
        raise NotImplementedError(
            f"Offloading spec '{spec_name}' is not supported on Metal."
        )
    extra["spec_name"] = "MetalTieringOffloadingSpec"
    extra["spec_module_path"] = "vllm_metal.v1.kv_offload.spec"


def _try_auto_offloading(vllm_config: VllmConfig) -> None:
    from vllm.config import KVTransferConfig

    hint = "Request it explicitly with --kv-offloading-size or --kv-transfer-config."
    root_dir = envs.VLLM_METAL_KV_OFFLOAD_DIR
    if root_dir is None:
        root_dir = os.path.join(vllm_envs.VLLM_CACHE_ROOT, "metal_kv_offload")
    try:
        if reason := _auto_offload_skip_reason(vllm_config):
            logger.info(
                "Skipping automatic KV offloading on Metal. %s %s", reason, hint
            )
            return
        _validate_offloading(vllm_config, auto=True)
        tier = _auto_disk_tier(root_dir)
        async_mtp = _async_qwen4_offload(vllm_config)
        if async_mtp:
            # Limit concurrent reads of resident pages on the shared memory bus.
            tier["n_write_threads"] = 2
        transfer = KVTransferConfig(
            kv_connector_extra_config={
                AUTO_OFFLOAD_KEY: True,
                "secondary_tiers": [tier],
            }
        )
        _configure_connector(vllm_config, transfer)
    except (NotImplementedError, ValueError, OSError) as exc:
        logger.warning(
            "Skipping automatic KV offloading on Metal at %s. %s %s",
            root_dir,
            exc,
            hint,
        )
        return
    vllm_config.kv_transfer_config = transfer
    vllm_config.cache_config._metal_auto_offload = True
    if async_mtp:
        # vLLM only grants the worker teardown window when the setting
        # is explicit. Keep its own default and any operator override.
        os.environ.setdefault(
            "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS",
            str(vllm_envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS),
        )
    logger.info(
        "Enabled automatic KV offloading on Metal with root_dir=%s and a %.2f GiB cap. "
        "Disable with VLLM_METAL_KV_OFFLOAD=0 or --kv-offloading-size 0. "
        "Customize with VLLM_METAL_KV_OFFLOAD_DIR or an explicit fs tier in "
        "--kv-transfer-config.",
        root_dir,
        tier["max_size_gib"],
    )


def configure_kv_offloading(vllm_config: VllmConfig) -> None:
    """Resolve Metal offloading before vLLM translates --kv-offloading-size."""
    cache = vllm_config.cache_config
    size = cache.kv_offloading_size
    transfer = vllm_config.kv_transfer_config
    connector = transfer.kv_connector if transfer is not None else None
    if size == 0:
        if connector in _OFFLOAD_CONNECTORS:
            raise ValueError(
                f"--kv-offloading-size 0 disables offloading and conflicts with "
                f"the explicit {connector} connector."
            )
        cache.kv_offloading_size = None
        cache._metal_auto_offload = False
        logger.info_once("KV offloading on Metal disabled by --kv-offloading-size 0.")
        return

    if transfer is None and size is None:
        # Never install a connector after the cache was sized without one.
        if (
            envs.VLLM_METAL_KV_OFFLOAD
            and getattr(cache, AUTO_OFFLOAD_KEY, None) is not False
            and cache.num_gpu_blocks is None
        ):
            _try_auto_offloading(vllm_config)
        return

    if connector not in _OFFLOAD_CONNECTORS:
        if size is None:
            return  # Other connectors and inert transfer configs belong to vLLM.
        if connector is not None:
            raise NotImplementedError(
                f"--kv-offloading-size cannot be combined with KV connector "
                f"'{connector}' on Metal."
            )
    if transfer is not None and AUTO_OFFLOAD_KEY in transfer.kv_connector_extra_config:
        # Only a config we generated may bypass explicit validation on re-entry.
        if size is not None or getattr(cache, AUTO_OFFLOAD_KEY, None) is not True:
            raise ValueError(f"{AUTO_OFFLOAD_KEY} is reserved for Metal.")
        return

    _validate_offloading(vllm_config, auto=False)
    if transfer is None:
        from vllm.config import KVTransferConfig

        transfer = KVTransferConfig()
    _configure_connector(vllm_config, transfer)
    vllm_config.kv_transfer_config = transfer
