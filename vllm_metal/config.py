# SPDX-License-Identifier: Apache-2.0
"""Configuration for vLLM Metal plugin via environment variables."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import vllm_metal.envs as envs

# The Qwen4 GDN prefill scan can publish state at each complete tile.
QWEN4_GDN_SCAN_ROWS = 16

# Use the qualified name so loading platform config does not import the scheduler.
ADAPTIVE_CHUNK_SCHEDULER = (
    "vllm_metal.v1.adaptive_chunk_scheduler.AdaptiveChunkScheduler"
)
ASYNC_ADAPTIVE_CHUNK_SCHEDULER = (
    "vllm_metal.v1.adaptive_chunk_scheduler.AsyncAdaptiveChunkScheduler"
)
ASYNC_MTP_CHUNK_SCHEDULER = (
    "vllm_metal.v1.adaptive_chunk_scheduler.AsyncMTPChunkScheduler"
)
INTERLEAVED_NGRAM_SCHEDULER = "vllm_metal.v1.ngram_scheduler.InterleavedNgramScheduler"

# Per-runner DSpark weight conversion, selected through additional_config.
DSPARK_DRAFT_QUANTIZATION_KEY = "dspark_draft_quantization"
DSPARK_DRAFT_QUANTIZATION_Q4 = "q4"
DSPARK_Q4_GROUP_SIZE = 64

# Split Qwen3.5 MTP drafter (mlx-vlm ``qwen3_5_mtp`` repo or path) for targets
# whose checkpoint dropped its ``mtp.*`` tensors, selected through
# additional_config with ``method="mtp"``.
QWEN_MTP_DRAFTER_KEY = "qwen_mtp_drafter"

# Valid key quantization types for TurboQuant (mirrors QUANT_PARAMS in turboquant.py).
# Kept here as a plain set so config can be imported without MLX.
TURBOQUANT_VALID_K_QUANTS: frozenset[str] = frozenset(
    {"q8_0", "int8", "uint8", "q5_0", "q4_0", "int4", "uint4", "int2", "uint2"}
)

# Valid value quantization types for TurboQuant.
# V uses Lloyd-Max quantization with FWHT rotation.
TURBOQUANT_VALID_V_QUANTS: frozenset[str] = frozenset(
    {"q2_0", "q3_0", "q4_0", "q5_0", "q8_0"}
)

MultimodalMode = Literal["auto", "multimodal-native", "text-only"]
VALID_MULTIMODAL_MODES: frozenset[MultimodalMode] = frozenset(
    cast(tuple[MultimodalMode, ...], envs.MULTIMODAL_MODES)
)


def non_affine_quantization_paths(quantization: Mapping[str, Any]) -> tuple[str, ...]:
    """mlx-lm stores per-module overrides under path keys in ``quantization``.

    Mapping-only: import-safe for TP admission before ``mlx.core`` loads.
    """
    paths: list[str] = []
    if quantization.get("mode", "affine") != "affine":
        paths.append("quantization.mode")
    for key, value in quantization.items():
        if isinstance(value, Mapping) and value.get("mode", "affine") != "affine":
            paths.append(key)
    return tuple(paths)


@dataclass(frozen=True)
class PleOffloadOptions:
    mode: Literal["auto", "on", "off"] = "auto"
    cache_rows: int = 0
    # External views retain their cache setting unless explicitly overridden.
    cache_rows_explicit: bool = False
    io: Literal["parallel", "mmap"] = "parallel"
    io_threads: int = 32
    prefetch: bool = True
    windowed_lookup: bool = True
    row_cache_mb: int = 128


@dataclass
class MetalConfig:
    """Configuration for vLLM Metal plugin."""

    mlx_device: Literal["gpu", "cpu"]
    multimodal_mode: MultimodalMode = "auto"
    turboquant: bool = False  # Enable TurboQuant KV cache compression
    k_quant: str = "q8_0"  # Key quantization type: q8_0, q4_0, int8, uint8, etc.
    v_quant: str = "q3_0"  # Value quantization type: q2_0, q3_0, q4_0, q5_0 (Lloyd-Max)
    # >0 streams MoE experts from the checkpoint through a cache of this size.
    moe_expert_cache_bytes: int = 0
    ple_offload: PleOffloadOptions = PleOffloadOptions()

    def __post_init__(self) -> None:
        if self.multimodal_mode not in VALID_MULTIMODAL_MODES:
            available = ", ".join(sorted(VALID_MULTIMODAL_MODES))
            raise ValueError(
                f"Invalid VLLM_METAL_MULTIMODAL_MODE={self.multimodal_mode!r}. "
                f"Available modes: {available}."
            )

        self._validate_turboquant()

    def _validate_turboquant(self) -> None:
        """Validate TurboQuant configuration."""
        if self.turboquant:
            if self.k_quant not in TURBOQUANT_VALID_K_QUANTS:
                available = ", ".join(sorted(TURBOQUANT_VALID_K_QUANTS))
                raise ValueError(
                    f"Invalid k_quant={self.k_quant!r}. "
                    f"Available quantization types: {available}"
                )
            if self.v_quant not in TURBOQUANT_VALID_V_QUANTS:
                available = ", ".join(sorted(TURBOQUANT_VALID_V_QUANTS))
                raise ValueError(
                    f"Invalid v_quant={self.v_quant!r}. "
                    f"Available quantization types: {available}"
                )

    def apply_moe_expert_offload(self, additional_config: Any) -> None:
        """Read ``{"moe_expert_offload": {"cache_gb": <float>}}`` from --additional-config."""
        if not isinstance(additional_config, dict):
            return
        options = additional_config.get("moe_expert_offload")
        if options is None:
            return
        if not isinstance(options, dict) or set(options) != {"cache_gb"}:
            raise ValueError(
                "moe_expert_offload takes exactly one key, cache_gb, e.g. "
                '--additional-config \'{"moe_expert_offload": {"cache_gb": 2}}\''
            )
        cache_gb = options["cache_gb"]
        if isinstance(cache_gb, bool) or not isinstance(cache_gb, int | float):
            raise ValueError(
                f"moe_expert_offload.cache_gb must be a number, got {cache_gb!r}"
            )
        if cache_gb <= 0:
            raise ValueError(
                f"moe_expert_offload.cache_gb must be positive, got {cache_gb!r}"
            )
        self.moe_expert_cache_bytes = int(cache_gb * 2**30)

    def apply_ple_offload(self, additional_config: Any) -> None:
        """Read PLE storage options from --additional-config."""
        if (
            not isinstance(additional_config, dict)
            or "ple_offload" not in additional_config
        ):
            return
        options = additional_config["ple_offload"]
        example = '--additional-config \'{"ple_offload": {"mode": "auto"}}\''
        allowed = {
            "mode",
            "cache_rows",
            "io",
            "io_threads",
            "prefetch",
            "windowed_lookup",
            "row_cache_mb",
        }
        if not isinstance(options, dict) or options.keys() - allowed:
            raise ValueError(
                f"ple_offload must be a dict with only {sorted(allowed)}, e.g. {example}"
            )
        # Lookup/reader tuning alone must not force a resident table to SSD.
        default_mode = (
            "auto"
            if options
            and not (
                options.keys()
                - {"io", "io_threads", "prefetch", "windowed_lookup", "row_cache_mb"}
            )
            else "on"
        )
        parsed = PleOffloadOptions(
            cache_rows_explicit="cache_rows" in options,
            **{
                "mode": default_mode,
                "row_cache_mb": envs.VLLM_METAL_PLE_ROW_CACHE_MB,
                **options,
            },
        )
        for name in ("prefetch", "windowed_lookup"):
            value = getattr(parsed, name)
            if not isinstance(value, bool):
                raise ValueError(
                    f"ple_offload.{name} must be a boolean, got {value!r}, e.g. {example}"
                )
        for name, choices in (
            ("mode", ("auto", "on", "off")),
            ("io", ("parallel", "mmap")),
        ):
            value = getattr(parsed, name)
            if value not in choices:
                raise ValueError(
                    f"ple_offload.{name} must be one of {choices}, got {value!r}, e.g. {example}"
                )
        for name, minimum, maximum, requirement in (
            ("cache_rows", 0, None, "a non-negative integer"),
            ("row_cache_mb", 0, None, "a non-negative integer"),
            ("io_threads", 1, 256, "a positive integer at most 256"),
        ):
            value = getattr(parsed, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                raise ValueError(
                    f"ple_offload.{name} must be {requirement}, got {value!r}, e.g. {example}"
                )
        self.ple_offload = parsed

    @classmethod
    def from_env(cls) -> "MetalConfig":
        """Load configuration from environment variables."""
        # TurboQuant config is set via --additional-config, not env vars.
        # See MetalPlatform.check_and_update_config() for how it's applied.
        return cls(
            mlx_device=envs.VLLM_MLX_DEVICE,  # type: ignore[arg-type]
            multimodal_mode=envs.VLLM_METAL_MULTIMODAL_MODE,  # type: ignore[arg-type]
            ple_offload=PleOffloadOptions(
                row_cache_mb=envs.VLLM_METAL_PLE_ROW_CACHE_MB
            ),
        )


# Global config instance
_config: MetalConfig | None = None


def get_config() -> MetalConfig:
    """Get the global Metal configuration."""
    global _config
    if _config is None:
        _config = MetalConfig.from_env()
    return _config


def reset_config() -> None:
    """Reset the global config (useful for testing)."""
    global _config
    _config = None
