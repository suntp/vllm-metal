# SPDX-License-Identifier: Apache-2.0
"""Tests for vLLM Metal configuration."""

from dataclasses import replace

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

    @pytest.mark.parametrize("mode", [None, "auto", "on", "off"])
    @pytest.mark.parametrize(
        "options, expected",
        [
            ({}, ("on", 0, False, "parallel", 32)),
            ({"cache_rows": 0}, ("on", 0, True, "parallel", 32)),
            ({"cache_rows": 65536}, ("on", 65536, True, "parallel", 32)),
            ({"io": "mmap"}, ("auto", 0, False, "mmap", 32)),
            ({"io": "parallel"}, ("auto", 0, False, "parallel", 32)),
            ({"io_threads": 1}, ("auto", 0, False, "parallel", 1)),
            ({"io_threads": 256}, ("auto", 0, False, "parallel", 256)),
            ({"io": "mmap", "io_threads": 16}, ("auto", 0, False, "mmap", 16)),
        ],
    )
    @pytest.mark.parametrize(
        "resident, auto_action", [(89, "unchanged"), (90, "unchanged"), (91, "offload")]
    )
    def test_ple_options(self, options, expected, mode, resident, auto_action):
        expected = PleOffloadOptions(*expected)
        if mode:
            options, expected = options | {"mode": mode}, replace(expected, mode=mode)
        config = MetalConfig.from_env()
        for additional in (None, {}, {"turboquant": True}):
            config.apply_ple_offload(additional)
            assert config.ple_offload == PleOffloadOptions()
        config.apply_ple_offload({"ple_offload": options})
        assert config.ple_offload == expected
        actions = {"auto": auto_action, "on": "offload", "off": "unchanged"}
        for kind, action in (
            ("quantized", actions[expected.mode]),
            ("float", "native_float"),
            ("none", "unchanged"),
        ):
            facts = PleCheckpointFacts(kind=kind, resident_bytes=resident)
            assert decide_ple_offload(config.ple_offload, facts, 100) == action

    @pytest.mark.parametrize(
        "options, field",
        [(value, "") for value in (None, True, 0, "offload", [])]
        + [({"cache_gb": 1}, ""), ({"cache_rows": 0, "extra": 1}, "")]
        + [
            ({key: value}, f".{key}")
            for key, values in {
                "mode": [None, True, 0, "AUTO", "enabled", [], {}],
                "cache_rows": [-1, True, False, 1.5, "2", None, [], {}],
                "io": [None, True, 0, "pread", "PARALLEL", [], {}],
                "io_threads": [0, -1, 257, True, False, 1.5, "32", None, [], {}],
            }.items()
            for value in values
        ],
    )
    def test_ple_offload_rejects_invalid_options(self, options, field):
        with pytest.raises(
            ValueError, match=rf"ple_offload{field} must be.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload({"ple_offload": options})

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
