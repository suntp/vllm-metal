# SPDX-License-Identifier: Apache-2.0
"""Tests for vLLM Metal configuration."""

import json
import struct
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
    inspect_ple_checkpoint,
    ple_auto_budget,
)


@pytest.mark.parametrize(
    "working_set, fraction, cap, length, reserve, offload, kv_layers",
    [
        (24.960, 0.9, 0, 32768, 4.996, True, 40),
        (36, 0.9, 0, 32768, 6.1, True, 40),
        (48, 0.9, 0, 32768, 7.3, False, 40),
        (96, 0.9, 0, 32768, 12.1, False, 40),
        (48, 0.7, 0, 32768, 7.3, True, 40),
        (36, 0.9, 4, 32768, 6.1, False, 40),
        (36, 0.9, 40, 32768, 6.1, True, 40),
        (48, 0.9, 0, 131072, 14.8, True, 40),
        (8, 0.9, 0, 0, 1, True, 40),
        pytest.param(48, 0.9, 0, 131072, 7.3, False, 10, id="hybrid-attention"),
    ],
)
def test_ple_auto_budget_preserves_request_room(
    working_set, fraction, cap, length, reserve, offload, kv_layers
):
    gib = 1 << 30
    facts = PleCheckpointFacts(
        kind="quantized",
        resident_bytes=int(32.322 * gib),
        expert_bytes=20 * gib,
        text_config={
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "num_attention_heads": 32,
            "hidden_size": 8192,
        },
    )
    if kv_layers != 40:
        facts.text_config["layer_types"] = ["full_attention"] * kv_layers + [
            "linear_attention"
        ] * (40 - kv_layers)
    budget = ple_auto_budget(
        facts,
        int(working_set * gib),
        memory_fraction=fraction,
        max_model_len=length,
        moe_expert_cache_bytes=cap * gib,
    )
    removed = {0: 0, 4: 16, 40: 0}[cap] * gib
    assert budget.weights_bytes == facts.resident_bytes - removed
    assert budget.request_kv_bytes == 2048 * kv_layers * length
    assert budget.kv_reserve_bytes / gib == pytest.approx(reserve)
    assert budget.offload is offload


def test_ple_auto_accounts_for_explicit_pool_once():
    gib = 1 << 30
    facts = PleCheckpointFacts(
        kind="quantized",
        resident_bytes=32 * gib,
        text_config={
            "num_hidden_layers": 10,
            "num_key_value_heads": 2,
            "head_dim": 256,
        },
    )

    def plan(pool):
        return ple_auto_budget(
            facts, 52 * gib, max_model_len=131072, kv_cache_memory_bytes=pool * gib
        )

    assert not plan(10).offload
    assert plan(12).offload
    assert plan(12).kv_reserve_bytes == 12 * gib + (52 * gib) // 16
    assert plan(1).kv_reserve_bytes == plan(0).kv_reserve_bytes


@pytest.mark.parametrize("layout", ["switch_mlp", "experts.0"])
def test_ple_expert_accounting_reads_only_headers(tmp_path, layout):
    sizes = {
        "ple.ple_embedding.ngram_embedding.shards.0.weight": 32,
        f"mlp.{layout}.gate_proj.weight": 64,
        f"mlp.{layout}.up_proj.scales": 8,
        f"mlp.{layout}.down_proj.biases": 8,
        f"mlp.{layout}.down_proj.bias": 4,
        "mlp.shared_expert.up_proj.weight": 16,
        "mlp.gate.weight": 128,
        f"mtp.mlp.{layout}.gate_proj.weight": 256,
    }
    header, offset = {}, 0
    for name, size in sizes.items():
        header[f"model.layers.0.{name}"] = {
            "dtype": "U32",
            "shape": [size // 4],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded
    )
    facts = inspect_ple_checkpoint(tmp_path)
    assert (facts.ple_bytes, facts.expert_bytes, facts.resident_bytes) == (32, 84, 260)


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
        assert config.ple_offload == PleOffloadOptions()
        assert config.ple_offload.mode == "auto"
        assert config.ple_offload.row_cache_mb == 128
        assert envs.VLLM_METAL_PLE_ROW_CACHE_MB == 128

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
            (
                {"row_cache_mb": 0},
                ("auto", 0, False, "parallel", 32, True, True, 0),
            ),
            (
                {"row_cache_mb": 128},
                ("auto", 0, False, "parallel", 32, True, True, 128),
            ),
            (
                {"row_cache_mb": 256},
                ("auto", 0, False, "parallel", 32, True, True, 256),
            ),
            ({"prefetch": False}, ("auto", 0, False, "parallel", 32, False)),
            ({"prefetch": True}, ("auto", 0, False, "parallel", 32, True)),
            ({"io": "mmap", "io_threads": 16}, ("auto", 0, False, "mmap", 16)),
            ({"windowed_lookup": True}, ("auto", 0, False, "parallel", 32, True, True)),
            (
                {"windowed_lookup": False},
                ("auto", 0, False, "parallel", 32, True, False),
            ),
            (
                {"io": "mmap", "io_threads": 16, "windowed_lookup": False},
                ("auto", 0, False, "mmap", 16, True, False),
            ),
            (
                {
                    "io": "mmap",
                    "io_threads": 16,
                    "prefetch": False,
                    "windowed_lookup": False,
                    "row_cache_mb": 256,
                },
                ("auto", 0, False, "mmap", 16, False, False, 256),
            ),
            (
                {"cache_rows": 0, "windowed_lookup": False},
                ("on", 0, True, "parallel", 32, True, False),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "resident, auto_action", [(79, "unchanged"), (80, "unchanged"), (81, "offload")]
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
            facts = PleCheckpointFacts(kind=kind, resident_bytes=resident << 30)
            budget = ple_auto_budget(facts, 100 << 30)
            assert decide_ple_offload(config.ple_offload, facts, budget) == action

    @pytest.mark.parametrize(
        "options, field",
        [(value, "") for value in (None, True, 0, "offload", [])]
        + [({"cache_gb": 1}, ""), ({"cache_rows": 0, "extra": 1}, "")]
        + [
            ({key: value}, f".{key}")
            for key, values in {
                "mode": [None, True, 0, "AUTO", "enabled", [], {}],
                "cache_rows": [-1, True, False, 1.5, "2", None, [], {}],
                "row_cache_mb": [-1, True, False, 1.5, "2", None, [], {}],
                "io": [None, True, 0, "pread", "PARALLEL", [], {}],
                "io_threads": [0, -1, 257, True, False, 1.5, "32", None, [], {}],
                "prefetch": [0, 1, "true", "false", None, [], {}],
                "windowed_lookup": [0, 1, 0.0, "false", None, [], {}],
            }.items()
            for value in values
        ],
    )
    def test_ple_offload_rejects_invalid_options(self, options, field):
        with pytest.raises(
            ValueError, match=rf"ple_offload{field} must be.*--additional-config"
        ):
            MetalConfig.from_env().apply_ple_offload({"ple_offload": options})

    @pytest.mark.parametrize("value", ["-1", "true", "1.5", "", "256", "0"])
    def test_ple_row_cache_environment_and_precedence(self, monkeypatch, value):
        monkeypatch.setenv("VLLM_METAL_PLE_ROW_CACHE_MB", value)
        if value not in {"0", "256"}:
            with pytest.raises(ValueError, match="VLLM_METAL_PLE_ROW_CACHE_MB"):
                MetalConfig.from_env()
            return
        config = MetalConfig.from_env()
        assert config.ple_offload == PleOffloadOptions(row_cache_mb=int(value))
        config.apply_ple_offload({"ple_offload": {"io_threads": 2}})
        assert config.ple_offload == PleOffloadOptions(
            io_threads=2, row_cache_mb=int(value)
        )
        for row_cache_mb in (0, 128):
            config.apply_ple_offload({"ple_offload": {"row_cache_mb": row_cache_mb}})
            assert config.ple_offload == PleOffloadOptions(row_cache_mb=row_cache_mb)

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
