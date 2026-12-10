# SPDX-License-Identifier: Apache-2.0
"""Tests for vLLM Metal configuration."""

import pytest

import vllm_metal.envs as envs
from vllm_metal.config import (
    MetalConfig,
    PleOffloadOptions,
    get_config,
    reset_config,
)
from vllm_metal.v1.ple_offload import (
    PleCheckpointFacts,
    PleOffloadDecision,
    decide_ple_offload,
)


class TestMetalConfig:
    """Tests for MetalConfig class."""

    @pytest.fixture(autouse=True)
    def _reset(self, monkeypatch):
        """Reset config singleton before and after each test."""
        for var in envs.environment_variables:
            monkeypatch.delenv(var, raising=False)
        reset_config()
        yield
        reset_config()

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = MetalConfig.from_env()

        assert config.mlx_device == "gpu"
        assert config.multimodal_mode == "auto"

    def test_custom_config_from_env(self, monkeypatch) -> None:
        """Test configuration from environment variables."""
        monkeypatch.setenv("VLLM_MLX_DEVICE", "cpu")
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")

        config = MetalConfig.from_env()

        assert config.mlx_device == "cpu"
        assert config.multimodal_mode == "multimodal-native"

    def test_get_config_singleton(self) -> None:
        """Test that get_config returns a singleton."""
        config1 = get_config()
        config2 = get_config()

        assert config1 is config2

    def test_reset_config(self) -> None:
        """Test that reset_config clears the singleton."""
        config1 = get_config()
        reset_config()
        config2 = get_config()

        # After reset, we get a new config instance
        # (but with same values since env vars haven't changed)
        assert config1 is not config2

    def test_turboquant_defaults(self) -> None:
        """Test default TurboQuant config values."""
        config = MetalConfig.from_env()
        assert config.turboquant is False
        assert config.k_quant == "q8_0"
        assert config.v_quant == "q3_0"

    @pytest.mark.parametrize("additional_config", [None, {}, {"turboquant": True}])
    def test_ple_offload_defaults_to_auto_without_option(self, additional_config):
        config = MetalConfig.from_env()
        config.apply_ple_offload(additional_config)
        assert config.ple_offload == PleOffloadOptions(mode="auto")

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ({}, PleOffloadOptions(mode="on")),
            ({"mode": "auto"}, PleOffloadOptions(mode="auto")),
            ({"mode": "on"}, PleOffloadOptions(mode="on")),
            ({"mode": "off"}, PleOffloadOptions(mode="off")),
            (
                {"cache_rows": 0},
                PleOffloadOptions(mode="on", cache_rows=0, cache_rows_explicit=True),
            ),
            (
                {"cache_rows": 65536},
                PleOffloadOptions(
                    mode="on", cache_rows=65536, cache_rows_explicit=True
                ),
            ),
            (
                {"store_dir": "~/ple", "mode": "auto"},
                PleOffloadOptions(mode="on", store_dir="~/ple"),
            ),
            ({"store_dir": "./ple"}, PleOffloadOptions(mode="on", store_dir="./ple")),
            ({"io": "mmap"}, PleOffloadOptions(io="mmap")),
            ({"io": "parallel"}, PleOffloadOptions()),
            ({"io_threads": 1}, PleOffloadOptions(io_threads=1)),
            ({"io_threads": 256}, PleOffloadOptions(io_threads=256)),
            (
                {"io": "mmap", "io_threads": 16},
                PleOffloadOptions(io="mmap", io_threads=16),
            ),
        ],
    )
    def test_ple_offload_parses_options(self, options, expected):
        config = MetalConfig.from_env()
        config.apply_ple_offload({"ple_offload": options})
        assert config.ple_offload == expected

    @pytest.mark.parametrize(
        "options",
        [None, True, 0, "offload", [], {"cache_gb": 1}, {"cache_rows": 0, "extra": 1}],
    )
    def test_ple_offload_rejects_invalid_options(self, options):
        with pytest.raises(
            ValueError, match="ple_offload must be a dict.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload({"ple_offload": options})

    @pytest.mark.parametrize("cache_rows", [-1, True, False, 1.5, "2", None, []])
    def test_ple_offload_rejects_invalid_row_cache(self, cache_rows):
        with pytest.raises(
            ValueError,
            match="ple_offload.cache_rows must be a non-negative integer.*--additional-config",
        ):
            MetalConfig.from_env().apply_ple_offload(
                {"ple_offload": {"cache_rows": cache_rows}}
            )

    @pytest.mark.parametrize("mode", [None, True, 0, "AUTO", "enabled", [], {}])
    def test_ple_offload_rejects_invalid_mode(self, mode):
        with pytest.raises(
            ValueError, match="ple_offload.mode must be.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload({"ple_offload": {"mode": mode}})

    @pytest.mark.parametrize("mode", ["auto", "on", "off"])
    @pytest.mark.parametrize("io", ["parallel", "mmap"])
    def test_ple_reader_options_preserve_explicit_mode(self, mode, io):
        config = MetalConfig.from_env()
        config.apply_ple_offload(
            {"ple_offload": {"mode": mode, "io": io, "io_threads": 7}}
        )
        assert config.ple_offload == PleOffloadOptions(mode=mode, io=io, io_threads=7)

    @pytest.mark.parametrize("io", [None, True, 0, "pread", "PARALLEL", [], {}])
    def test_ple_offload_rejects_invalid_reader(self, io):
        with pytest.raises(
            ValueError, match="ple_offload.io must be.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload({"ple_offload": {"io": io}})

    @pytest.mark.parametrize(
        "io_threads", [0, -1, 257, True, False, 1.5, "32", None, [], {}]
    )
    def test_ple_offload_rejects_invalid_io_threads(self, io_threads):
        with pytest.raises(
            ValueError,
            match="ple_offload.io_threads must be a positive integer at most 256.*--additional-config",
        ):
            MetalConfig.from_env().apply_ple_offload(
                {"ple_offload": {"io_threads": io_threads}}
            )

    @pytest.mark.parametrize("store_dir", [None, "", "  ", False, 1, [], {}])
    def test_ple_offload_rejects_invalid_store_dir(self, store_dir):
        with pytest.raises(
            ValueError, match="ple_offload.store_dir must be.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload(
                {"ple_offload": {"store_dir": store_dir}}
            )

    def test_ple_offload_rejects_store_when_off(self):
        with pytest.raises(
            ValueError,
            match="store_dir cannot be used with mode 'off'.*--additional-config",
        ):
            MetalConfig.from_env().apply_ple_offload(
                {"ple_offload": {"mode": "off", "store_dir": "/ssd/ple"}}
            )

    @pytest.mark.parametrize("mode", ["text-only-compat", "vlm"])
    def test_invalid_multimodal_mode_rejected(self, mode: str) -> None:
        with pytest.raises(ValueError, match="Invalid VLLM_METAL_MULTIMODAL_MODE"):
            MetalConfig(
                mlx_device="gpu",
                multimodal_mode=mode,  # type: ignore[arg-type]
            )

    def test_turboquant_invalid_k_quant_rejected(self) -> None:
        """Test that invalid k_quant values are rejected."""
        with pytest.raises(ValueError, match="Invalid k_quant"):
            MetalConfig(
                mlx_device="gpu",
                turboquant=True,
                k_quant="fp16",
            )

    def test_turboquant_invalid_v_quant_rejected(self) -> None:
        """Test that invalid v_quant values are rejected."""
        with pytest.raises(ValueError, match="Invalid v_quant"):
            MetalConfig(
                mlx_device="gpu",
                turboquant=True,
                k_quant="q8_0",
                v_quant="fp16",
            )

    def test_text_only_multimodal_mode_is_accepted(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "text-only")
        reset_config()
        try:
            assert get_config().multimodal_mode == "text-only"
        finally:
            reset_config()


class TestPleOffloadDecision:
    @pytest.mark.parametrize(
        ("resident_bytes", "action"),
        [(89, "unchanged"), (90, "unchanged"), (91, "offload")],
    )
    def test_auto_requires_strict_memory_overflow(self, resident_bytes, action):
        decision = decide_ple_offload(
            PleOffloadOptions(),
            PleCheckpointFacts(kind="quantized", resident_bytes=resident_bytes),
            working_set_bytes=100,
        )
        assert decision == PleOffloadDecision(
            action, 0 if action == "offload" else None
        )

    @pytest.mark.parametrize(
        ("mode", "kind", "action"),
        [
            ("on", "quantized", "offload"),
            ("off", "quantized", "unchanged"),
            *[(mode, "float", "native_float") for mode in ("auto", "on", "off")],
            *[(mode, "none", "unchanged") for mode in ("auto", "on", "off")],
        ],
    )
    def test_explicit_modes_and_native_storage(self, mode, kind, action):
        decision = decide_ple_offload(
            PleOffloadOptions(mode=mode, cache_rows=7),
            PleCheckpointFacts(kind=kind, resident_bytes=100),
            working_set_bytes=1000 if mode == "on" else 1,
        )
        assert decision == PleOffloadDecision(
            action, 7 if action == "offload" else None
        )

    @pytest.mark.parametrize("mode", ["auto", "on", "off"])
    @pytest.mark.parametrize("cache_rows", [None, 0, 7])
    def test_external_view_preserves_storage_and_only_explicitly_overrides_cache(
        self, mode, cache_rows
    ):
        config = MetalConfig.from_env()
        options = {"mode": mode}
        if cache_rows is not None:
            options["cache_rows"] = cache_rows
        config.apply_ple_offload({"ple_offload": options})
        decision = decide_ple_offload(
            config.ple_offload,
            PleCheckpointFacts(external_storage={"manifest": "existing.json"}),
            working_set_bytes=1,
        )
        assert decision == PleOffloadDecision("external", cache_rows)
