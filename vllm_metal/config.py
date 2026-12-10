# SPDX-License-Identifier: Apache-2.0
"""Configuration for vLLM Metal plugin via environment variables."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import vllm_metal.envs as envs

# Use the qualified name so loading platform config does not import the scheduler.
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
    store_dir: str | None = None
    # External views retain their cache setting unless explicitly overridden.
    cache_rows_explicit: bool = False
    io: Literal["parallel", "mmap"] = "parallel"
    io_threads: int = 32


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
        example = (
            '--additional-config \'{"ple_offload": {"mode": "auto", '
            '"cache_rows": 65536, "io": "parallel", "io_threads": 32}}\''
        )
        if not isinstance(options, dict) or set(options) - {
            "mode",
            "cache_rows",
            "store_dir",
            "io",
            "io_threads",
        }:
            raise ValueError(
                "ple_offload must be a dict with only the optional keys "
                "mode, cache_rows, store_dir, io, io_threads, "
                f"e.g. {example}"
            )
        # Reader tuning alone must not force an otherwise resident table to SSD.
        default_mode = (
            "auto" if options and not (options.keys() - {"io", "io_threads"}) else "on"
        )
        mode = options.get("mode", default_mode)
        if mode not in ("auto", "on", "off"):
            raise ValueError(
                "ple_offload.mode must be 'auto', 'on', or 'off', "
                f"got {mode!r}, e.g. {example}"
            )
        cache_rows = options.get("cache_rows", 0)
        if (
            isinstance(cache_rows, bool)
            or not isinstance(cache_rows, int)
            or cache_rows < 0
        ):
            raise ValueError(
                "ple_offload.cache_rows must be a non-negative integer, "
                f"got {cache_rows!r}, e.g. {example}"
            )
        io = options.get("io", "parallel")
        if io not in ("parallel", "mmap"):
            raise ValueError(
                "ple_offload.io must be 'parallel' or 'mmap', "
                f"got {io!r}, e.g. {example}"
            )
        io_threads = options.get("io_threads", 32)
        if (
            isinstance(io_threads, bool)
            or not isinstance(io_threads, int)
            or not 1 <= io_threads <= 256
        ):
            raise ValueError(
                "ple_offload.io_threads must be a positive integer at most 256, "
                f"got {io_threads!r}, e.g. {example}"
            )
        store_dir = options.get("store_dir")
        if "store_dir" in options:
            if not isinstance(store_dir, str) or not store_dir.strip():
                raise ValueError(
                    "ple_offload.store_dir must be a non-empty string path, "
                    f"got {store_dir!r}, e.g. {example}"
                )
            if mode == "off":
                raise ValueError(
                    "ple_offload.store_dir cannot be used with mode 'off', "
                    f"e.g. {example}"
                )
            mode = "on"
        self.ple_offload = PleOffloadOptions(
            mode=mode,
            cache_rows=cache_rows,
            store_dir=store_dir,
            cache_rows_explicit="cache_rows" in options,
            io=io,
            io_threads=io_threads,
        )

    @classmethod
    def from_env(cls) -> "MetalConfig":
        """Load configuration from environment variables."""
        # TurboQuant config is set via --additional-config, not env vars.
        # See MetalPlatform.check_and_update_config() for how it's applied.
        return cls(
            mlx_device=envs.VLLM_MLX_DEVICE,  # type: ignore[arg-type]
            multimodal_mode=envs.VLLM_METAL_MULTIMODAL_MODE,  # type: ignore[arg-type]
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
