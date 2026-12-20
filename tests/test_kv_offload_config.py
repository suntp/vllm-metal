# SPDX-License-Identifier: Apache-2.0
"""Config-time tests for the KV offloading platform wiring.

MetalPlatform.check_and_update_config performs the --kv-offloading-size ->
kv_transfer_config translation itself (it runs before vLLM's own translation,
which would force-set a connector this platform cannot serve) and routes the
connector/spec lookups to the Metal classes.
"""

import logging
import os
import stat
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import AuxOutputConfig, CacheConfig, KVTransferConfig

from vllm_metal.config import reset_config
from vllm_metal.platform import MetalPlatform
from vllm_metal.v1.kv_offload.config import (  # noqa: E402
    AUTO_OFFLOAD_KEY,
    AUTO_POOL_KEY,
    configure_kv_offloading,
)

_CONFIG_LOGGER = "vllm_metal.v1.kv_offload.config"


def _base_config(**cache_overrides) -> SimpleNamespace:
    cache_config = SimpleNamespace(
        # What vLLM fills for an unset --block-size before the platform hook.
        block_size=CacheConfig.DEFAULT_BLOCK_SIZE,
        user_specified_block_size=False,
        mamba_block_size=None,
        num_gpu_blocks=None,
        enable_prefix_caching=False,
        kv_offloading_size=None,
        kv_offloading_backend="native",
        prefix_caching_hash_algo="sha256",
        cache_dtype="auto",
        # Read by _pick_mb_buffer_default (#637).
        resolved_gpu_memory_utilization=0.9,
        # Populated by --kv-cache-dtype turboquant_*; Metal rejects it up
        # front (TurboQuant runs off --additional-config).
        kv_cache_dtype_skip_layers=[],
    )
    for key, value in cache_overrides.items():
        setattr(cache_config, key, value)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="auto",
            distributed_executor_backend="auto",
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            disable_custom_all_reduce=False,
        ),
        cache_config=cache_config,
        speculative_config=None,
        model_config=SimpleNamespace(
            model="test-model",
            revision=None,
            disable_cascade_attn=False,
            tokenizer=None,
            max_model_len=4096,
            multimodal_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            is_hybrid=False,
            runner_type="generate",
            use_mla=False,
            quantization=None,
            enable_sleep_mode=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=2048,
            max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,
        ),
        lora_config=None,
        aux_output_config=AuxOutputConfig(),
        watermark_config=None,
        kv_transfer_config=None,
        # Real VllmConfig always carries this; the events path reads it.
        kv_events_config=None,
        # The platform hook reads this directly (vllm-metal #604 dropped the
        # getattr fallback in favour of trusting vLLM's typed config).
        additional_config=None,
    )


@pytest.fixture(autouse=True)
def _offline_platform(monkeypatch: pytest.MonkeyPatch):
    # No local checkpoint to inspect for speech-to-text support.
    monkeypatch.setattr(
        "vllm_metal.utils.get_model_download_path",
        lambda model, *, revision: None,
    )
    # Below the MLX_MAX_MB_PER_BUFFER threshold, so the hook leaves the
    # environment alone on any host.
    monkeypatch.setattr(
        "vllm_metal.platform.psutil.virtual_memory",
        lambda: SimpleNamespace(total=64 * (1 << 30), available=48 * (1 << 30)),
    )
    reset_config()
    yield
    reset_config()


def test_offloading_size_drops_a_user_set_auto_pool_marker() -> None:
    """The marker is internal; an explicit size is never capped."""
    vllm_config = _base_config(kv_offloading_size=2.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={AUTO_POOL_KEY: True},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert AUTO_POOL_KEY not in vllm_config.kv_transfer_config.kv_connector_extra_config


def test_offloading_size_translates_to_metal_connector() -> None:
    vllm_config = _base_config(kv_offloading_size=2.0)
    MetalPlatform.check_and_update_config(vllm_config)

    ktc = vllm_config.kv_transfer_config
    assert ktc is not None
    assert ktc.kv_connector == "MetalOffloadingConnector"
    assert ktc.kv_connector_module_path == "vllm_metal.v1.kv_offload.connector"
    assert ktc.kv_role == "kv_both"
    extra = ktc.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * (1 << 30)
    assert AUTO_POOL_KEY not in extra
    assert "secondary_tiers" not in extra
    # One spec serves both the plain host pool and secondary tiers.
    assert extra["spec_name"] == "MetalTieringOffloadingSpec"
    assert extra["spec_module_path"] == "vllm_metal.v1.kv_offload.spec"
    # Upstream translation must be disarmed (it would force-set a connector
    # name after this hook has run).
    assert vllm_config.cache_config.kv_offloading_size is None


@pytest.mark.parametrize("method", ["dflash", "dspark"])
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize(
    "source", [None, "size", "OffloadingConnector", "MetalOffloadingConnector"]
)
def test_block_drafting_rejects_kv_offloading(method, prefix_caching, source):
    vllm_config = _base_config(
        enable_prefix_caching=prefix_caching,
        kv_offloading_size=1.0 if source == "size" else None,
    )
    vllm_config.speculative_config = SimpleNamespace(
        method=method, custom_method=None, num_speculative_tokens=3
    )
    if source not in (None, "size"):
        vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=source,
            kv_connector_module_path=None,
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 1 << 30},
        )

    if source is None:
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.kv_transfer_config is None
        assert vllm_config.cache_config.enable_prefix_caching is prefix_caching
    else:
        with pytest.raises(NotImplementedError, match="(?i)KV offloading.*" + method):
            MetalPlatform.check_and_update_config(vllm_config)


def test_secondary_tiers_select_tiering_spec() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={
            "secondary_tiers": [{"type": "fs", "root_dir": "/tmp/kv"}]
        },
    )
    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["spec_name"] == "MetalTieringOffloadingSpec"


def test_offloading_requires_uni_executor() -> None:
    """The host pool is anonymous RAM shared within one process, so a
    multi-process executor would give the worker a disjoint pool."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.parallel_config.distributed_executor_backend = "mp"
    with pytest.raises(NotImplementedError, match="single-process executor"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_offloading_refuses_data_parallelism() -> None:
    """Each DP engine would cap the same disk root and evict the others' files."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    # The dense DP over Ray shape Metal otherwise admits.
    vllm_config.model_config.is_moe = False
    vars(vllm_config.parallel_config).update(
        data_parallel_size=2,
        data_parallel_backend="ray",
        data_parallel_size_local=1,
        data_parallel_external_lb=False,
        data_parallel_hybrid_lb=False,
    )
    with pytest.raises(NotImplementedError, match="data parallelism"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_inert_kv_transfer_config_passes_through() -> None:
    """A kv_transfer_config with no connector and no offloading request was
    inert upstream and must stay untouched (no guards, no spec injection)."""
    vllm_config = _base_config()
    inert = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    vllm_config.kv_transfer_config = inert
    MetalPlatform.check_and_update_config(vllm_config)

    assert vllm_config.kv_transfer_config is inert
    assert inert.kv_connector is None
    assert inert.kv_connector_module_path is None
    assert inert.kv_connector_extra_config == {}


def _nixl_config() -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector="NixlConnector",
        kv_connector_module_path=None,
        kv_role="kv_both",
        kv_connector_extra_config={},
    )


def test_other_connector_without_offloading_is_left_alone() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _nixl_config()
    vllm_config.kv_transfer_config.kv_connector_extra_config["canonical_layout"] = True
    before = vars(vllm_config.kv_transfer_config).copy()
    MetalPlatform.check_and_update_config(vllm_config)
    assert vars(vllm_config.kv_transfer_config) == before


def test_other_connector_with_offloading_rejected() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _nixl_config()
    vllm_config.cache_config.kv_offloading_size = 4
    with pytest.raises(NotImplementedError, match="NixlConnector"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_unknown_spec_name_rejected() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"spec_name": "ARCOffloadingSpec"},
    )
    with pytest.raises(NotImplementedError, match="ARCOffloadingSpec"):
        MetalPlatform.check_and_update_config(vllm_config)


def _canonical_config(connector, size, value) -> SimpleNamespace:
    vllm_config = _base_config(kv_offloading_size=size)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"canonical_layout": value},
    )
    return vllm_config


@pytest.mark.parametrize(
    "connector,size,value",
    [
        (None, 1.0, True),
        ("OffloadingConnector", None, True),
        ("MetalOffloadingConnector", None, True),
        (None, 1.0, "false"),
    ],
)
def test_canonical_layout_rejected(connector, size, value) -> None:
    """Reject every entry path using upstream's truthiness rules."""
    vllm_config = _canonical_config(connector, size, value)
    with pytest.raises(NotImplementedError, match="canonical_layout"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_canonical_layout_off_is_accepted() -> None:
    vllm_config = _canonical_config(None, 1.0, False)
    MetalPlatform.check_and_update_config(vllm_config)
    assert vllm_config.kv_transfer_config.kv_connector == "MetalOffloadingConnector"


def test_simple_kv_offload_env_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", True, raising=False)
    vllm_config = _base_config(kv_offloading_size=1.0)
    with pytest.raises(NotImplementedError, match="VLLM_USE_SIMPLE_KV_OFFLOAD"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_lmcache_backend_rejected() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0, kv_offloading_backend="lmcache")
    with pytest.raises(NotImplementedError, match="lmcache"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_validate_metal_support_guards(hybrid_kv_config) -> None:
    """Only supported prefix-cacheable groups reach the offload path."""
    import torch
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        HiddenStateCacheSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    from vllm_metal.v1.kv_offload.connector import validate_metal_support

    dims = {
        "block_size": 16,
        "num_kv_heads": 2,
        "head_size": 64,
        "dtype": torch.float16,
    }
    full = FullAttentionSpec(**dims)

    def check(spec, layer_names=("layer0",)):
        group = KVCacheGroupSpec(layer_names=list(layer_names), kv_cache_spec=spec)
        validate_metal_support(KVCacheConfig(8, [], [group]))

    with pytest.raises(NotImplementedError, match="SlidingWindowSpec"):
        check(SlidingWindowSpec(**dims, sliding_window=128))
    # MLA keeps one latent head per token and offloads like full attention.
    check(MLAAttentionSpec(**{**dims, "num_kv_heads": 1}))
    with pytest.raises(NotImplementedError, match="HiddenStateCacheSpec"):
        check(HiddenStateCacheSpec(**{**dims, "num_kv_heads": 1}))
    # Draft-model spec decode shares the full-attention group; point the user
    # at the flag.
    with pytest.raises(NotImplementedError, match="--speculative-config"):
        check(full, ("layer0", "draft_layers.0.self_attn"))

    check(full)  # no raise
    validate_metal_support(hybrid_kv_config)
    group = hybrid_kv_config.kv_cache_groups[1]
    original = group.kv_cache_spec
    for changes, match in (
        ({"page_size_padded": 2_228_224}, "page_size_bytes"),
        ({"block_size": 1088}, "block_size"),
        ({"mamba_cache_mode": "none"}, "mamba_cache_mode='align'"),
    ):
        group.kv_cache_spec = replace(original, **changes)
        with pytest.raises(NotImplementedError, match=match):
            validate_metal_support(hybrid_kv_config)


def test_secondary_tier_gate_is_idempotent() -> None:
    """check_and_update_config runs again in the engine core process, on a
    config MetalTieringOffloadingSpec has already rewritten to name the Metal
    tier class. The gate has to accept its own rewrite or the engine dies at
    startup with 'tier type MetalFileSystemTierManager is not supported'."""
    from vllm_metal.v1.kv_offload.spec import route_fs_tiers_to_metal

    tiers = [{"type": "fs", "root_dir": "/tmp/unused"}]
    config = _base_config(
        kv_offloading_size=8,
    )
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="OffloadingConnector",
        kv_role=None,
        kv_connector_module_path=None,
        kv_connector_extra_config={"secondary_tiers": tiers},
    )
    MetalPlatform.check_and_update_config(config)

    # The spec rewrites the tier in place, exactly as it does at runtime.
    route_fs_tiers_to_metal(config.kv_transfer_config.kv_connector_extra_config)
    assert tiers[0]["type"] == "MetalFileSystemTierManager"

    # Second pass over the rewritten config must not raise.
    MetalPlatform.check_and_update_config(config)


def test_kv_events_enable_the_tier_switch() -> None:
    """A KV-aware router consumes the BlockStored events the tier emits, and
    the tier only emits them when its own enable_kv_events is set AND events
    are on globally. Set them up for the user rather than making them line up
    two switches by hand."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    tiers = [{"type": "fs", "root_dir": "/tmp/kv"}]
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"secondary_tiers": tiers},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert tiers[0]["enable_kv_events"] is True


def test_tier_events_without_global_events_are_accepted() -> None:
    """The reverse combination emits nothing. Upstream's tier warns; the
    config is accepted and left as given."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_events_config = None
    tier = {"type": "fs", "root_dir": "/tmp/kv", "enable_kv_events": True}
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"secondary_tiers": [tier]},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert tier["enable_kv_events"] is True


def test_pooling_rejected_at_config_time() -> None:
    """Shapes the offload path does not serve fail before the weights load,
    not at KV cache registration after them."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.model_config.runner_type = "pooling"
    with pytest.raises(NotImplementedError, match="pooling"):
        MetalPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("cache", "enable_prefix_caching", True, None),
        ("cache", "enable_prefix_caching", False, "enable-prefix-caching"),
        ("cache", "mamba_cache_mode", "none", "mamba_cache_mode='align'"),
        ("parallel", "tensor_parallel_size", 2, "tensor_parallel_size=1"),
        ("parallel", "distributed_executor_backend", "mp", "uni"),
        ("kv_transfer", "kv_load_failure_policy", "recompute", "recompute"),
    ],
)
def test_hybrid_gate_and_load_policy(section, field, value, match):
    config = _base_config(
        kv_offloading_size=1.0, enable_prefix_caching=True, mamba_cache_mode="align"
    )
    config.model_config.is_hybrid = True
    config.parallel_config.distributed_executor_backend = "uni"
    transfer = config.kv_transfer_config = KVTransferConfig(
        kv_connector_extra_config={"sync_load_budget_bytes": 1024}
    )
    setattr(getattr(config, f"{section}_config"), field, value)
    if match:
        with pytest.raises((NotImplementedError, ValueError), match=match):
            configure_kv_offloading(config)
    else:
        configure_kv_offloading(config)
        assert transfer.kv_connector_extra_config["sync_load_budget_bytes"] == 0
        assert transfer.kv_load_failure_policy == "fail"


def test_mla_accepted_at_config_time() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.model_config.use_mla = True
    MetalPlatform.check_and_update_config(vllm_config)
    assert vllm_config.kv_transfer_config.kv_connector == "MetalOffloadingConnector"


def _tiered(kv_offloading_size: float = 1.0) -> SimpleNamespace:
    vllm_config = _base_config(kv_offloading_size=kv_offloading_size)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={
            "secondary_tiers": [{"type": "fs", "root_dir": "/tmp/kv"}]
        },
    )
    return vllm_config


@pytest.mark.parametrize("hash_algo", ["sha256", "sha256_cbor"])
def test_fixed_seed_hash_algo_without_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, hash_algo: str
) -> None:
    """vLLM gives the sha256 family a fixed seed, so a restarted Metal
    server finds the disk tier's blocks. The hook must not set PYTHONHASHSEED:
    that would override the fixed seed."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    env_before = dict(os.environ)
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = hash_algo
    with caplog.at_level("WARNING", logger=_CONFIG_LOGGER):
        MetalPlatform.check_and_update_config(vllm_config)
    assert "PYTHONHASHSEED" not in caplog.text
    assert "PYTHONHASHSEED" not in os.environ
    assert dict(os.environ) == env_before


@pytest.mark.parametrize("hash_algo", ["xxhash", "xxhash_cbor"])
def test_random_seed_hash_algo_without_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch, hash_algo: str
) -> None:
    """Upstream warns that the hashes are not reproducible. The config is
    accepted and no seed is set for the user."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    env_before = dict(os.environ)
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = hash_algo
    MetalPlatform.check_and_update_config(vllm_config)
    assert dict(os.environ) == env_before


def test_random_seed_hash_algo_with_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "42")
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = "xxhash"
    MetalPlatform.check_and_update_config(vllm_config)
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_random_seed_hash_algo_without_a_disk_tier_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host pool lives and dies with the process, so the seed is moot."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    vllm_config = _base_config(
        kv_offloading_size=1.0, prefix_caching_hash_algo="xxhash"
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert "PYTHONHASHSEED" not in os.environ


def test_no_offloading_leaves_the_config_as_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without offloading the hook must do exactly what it did before the
    offload wiring. Settings the offload path would refuse are set here to
    prove it is not consulted."""
    import vllm_metal.v1.kv_offload.config as config_module

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", True, raising=False)

    def build() -> SimpleNamespace:
        reset_config()
        vllm_config = _base_config(
            prefix_caching_hash_algo="xxhash", kv_offloading_backend="lmcache"
        )
        vllm_config.parallel_config.distributed_executor_backend = "mp"
        vllm_config.model_config.use_mla = True
        return vllm_config

    env_before = dict(os.environ)
    with_offload_hook = build()
    MetalPlatform.check_and_update_config(with_offload_hook)
    assert dict(os.environ) == env_before

    monkeypatch.setattr(config_module, "configure_kv_offloading", lambda _: None)
    without_offload_hook = build()
    MetalPlatform.check_and_update_config(without_offload_hook)

    assert with_offload_hook == without_offload_hook
    assert with_offload_hook.kv_transfer_config is None


def _metal_connector_without_size() -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector="MetalOffloadingConnector",
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={},
    )


def _uniform_model(vllm_config, *, layers=36, kv_heads=8, head_size=128) -> None:
    model_config = vllm_config.model_config
    model_config.dtype = torch.float16
    model_config.get_num_layers_by_block_type = (
        lambda parallel_config, block_type="attention": layers
    )
    model_config.get_num_kv_heads = lambda parallel_config: kv_heads
    model_config.get_head_size = lambda: head_size


@pytest.fixture
def disk_usage(monkeypatch):
    usage = SimpleNamespace(total=1000 << 30, free=100 << 30)
    monkeypatch.setattr("shutil.disk_usage", lambda _: usage)
    return usage


@pytest.fixture
def auto_config(monkeypatch, tmp_path, disk_usage):
    monkeypatch.delenv("VLLM_METAL_KV_OFFLOAD")
    monkeypatch.delenv("VLLM_METAL_KV_OFFLOAD_DIR", raising=False)
    monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
    monkeypatch.setattr(logging.getLogger("vllm_metal"), "propagate", True)
    monkeypatch.setattr("vllm.envs.VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", False)
    config = _base_config(enable_prefix_caching=True, mamba_cache_mode="none")
    config.parallel_config.distributed_executor_backend = "uni"
    config.is_mm_encoder_only = False
    config.model_config.is_encoder_decoder = False
    config.model_config.is_attention_free = False
    config.model_config.get_sliding_window = lambda: None
    _uniform_model(config)
    return config


@pytest.mark.parametrize("stt", [False, True])
def test_auto_offload_follows_resolved_prefix_caching(auto_config, monkeypatch, stt):
    monkeypatch.setattr(
        "vllm_metal.utils.get_model_download_path", lambda model, **_: model
    )
    monkeypatch.setattr(
        "vllm_metal.stt.detection.is_stt_model", lambda model, *, revision: stt
    )
    auto_config.parallel_config.distributed_executor_backend = "auto"
    MetalPlatform.check_and_update_config(auto_config)
    assert auto_config.cache_config.enable_prefix_caching is not stt
    assert (auto_config.kv_transfer_config is None) is stt


@pytest.mark.parametrize(
    "total,free,cap", [(1000, 100, 32), (200, 100, 20), (1000, 9, 4.5), (40, 4, 2)]
)
def test_default_disk_and_pool(
    auto_config, tmp_path, disk_usage, caplog, total, free, cap
):
    disk_usage.total, disk_usage.free = total << 30, free << 30
    with caplog.at_level("INFO", logger=_CONFIG_LOGGER):
        configure_kv_offloading(auto_config)

    root = tmp_path / "metal_kv_offload"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert not list((root / "blocks.noindex").iterdir())
    transfer = auto_config.kv_transfer_config
    assert transfer.kv_connector == "MetalOffloadingConnector"
    extra = transfer.kv_connector_extra_config
    assert extra[AUTO_OFFLOAD_KEY] is True
    assert extra[AUTO_POOL_KEY] is True
    assert extra["cpu_bytes_to_use"] > 0
    assert extra["secondary_tiers"] == [
        {"type": "fs", "root_dir": str(root), "max_size_gib": cap}
    ]
    assert str(root) in caplog.text
    assert "VLLM_METAL_KV_OFFLOAD=0" in caplog.text
    assert "--kv-offloading-size 0" in caplog.text


@pytest.mark.parametrize("simple_on_rerun", [False, True])
def test_auto_offload_handshake_keeps_routed_tier_and_budget(
    auto_config, monkeypatch, simple_on_rerun
):
    from vllm_metal.v1.kv_offload.spec import route_fs_tiers_to_metal

    configure_kv_offloading(auto_config)
    extra = auto_config.kv_transfer_config.kv_connector_extra_config
    route_fs_tiers_to_metal(extra)
    extra["cpu_bytes_to_use"] //= 2  # Planner capped the pool.
    before = deepcopy(extra)
    monkeypatch.setattr("shutil.disk_usage", lambda _: pytest.fail("probed twice"))
    # A different engine environment must not trigger explicit validation.
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", simple_on_rerun)
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config.kv_connector_extra_config == before


def test_auto_hybrid_async_qwen4_mtp(auto_config, monkeypatch):
    from vllm_metal.patches.qwen4_registry import QWEN4_MTP_DRAFT_TYPE

    auto_config.model_config.is_hybrid = True
    auto_config.cache_config.mamba_cache_mode = "align"
    auto_config.scheduler_config.async_scheduling = True
    auto_config.scheduler_config.scheduler_cls = None
    auto_config.speculative_config = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=1,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=QWEN4_MTP_DRAFT_TYPE)
        ),
    )
    import os

    timeout = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.setenv(timeout, "13")
    configure_kv_offloading(auto_config)
    assert os.environ[timeout] == "13"
    transfer = auto_config.kv_transfer_config
    assert transfer.kv_connector == "MetalOffloadingConnector"
    assert MetalPlatform._supports_async_qwen4_mtp(auto_config)
    transfer.kv_connector = "OtherConnector"
    assert not MetalPlatform._supports_async_qwen4_mtp(auto_config)


def test_auto_hybrid_defers_pool_sizing_and_honors_store_override(
    auto_config, monkeypatch, tmp_path
):
    root = tmp_path / "custom"
    monkeypatch.setenv("VLLM_METAL_KV_OFFLOAD_DIR", str(root))
    auto_config.model_config.is_hybrid = True
    auto_config.cache_config.mamba_cache_mode = "align"
    auto_config.cache_config.prefix_caching_hash_algo = "sha256_cbor"
    configure_kv_offloading(auto_config)

    transfer = auto_config.kv_transfer_config
    extra = transfer.kv_connector_extra_config
    assert transfer.kv_load_failure_policy == "fail"
    assert extra["sync_load_budget_bytes"] == 0
    assert extra[AUTO_POOL_KEY] is True
    assert "cpu_bytes_to_use" not in extra
    assert extra["secondary_tiers"][0]["root_dir"] == str(root)
    assert root.is_dir()


@pytest.mark.parametrize("opt_out", ["env", "size"])
def test_auto_opt_out_survives_handshake(auto_config, monkeypatch, tmp_path, opt_out):
    if opt_out == "env":
        monkeypatch.setenv("VLLM_METAL_KV_OFFLOAD", "0")
    else:
        auto_config.cache_config.kv_offloading_size = 0
    configure_kv_offloading(auto_config)
    assert auto_config.cache_config.kv_offloading_size is None
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is None
    assert not (tmp_path / "metal_kv_offload").exists()


@pytest.mark.parametrize(
    "connector", ["OffloadingConnector", "MetalOffloadingConnector"]
)
def test_zero_size_conflicts_with_offloading_connector(auto_config, connector):
    auto_config.cache_config.kv_offloading_size = 0
    auto_config.kv_transfer_config = KVTransferConfig(
        kv_connector=connector, kv_role="kv_both"
    )
    with pytest.raises(ValueError, match="--kv-offloading-size 0.*" + connector):
        configure_kv_offloading(auto_config)


def test_zero_size_leaves_another_connector_untouched(auto_config):
    transfer = auto_config.kv_transfer_config = _nixl_config()
    auto_config.cache_config.kv_offloading_size = 0
    configure_kv_offloading(auto_config)
    assert auto_config.cache_config.kv_offloading_size is None
    assert auto_config.kv_transfer_config is transfer
    assert transfer == _nixl_config()


@pytest.mark.parametrize("connector", [None, "NixlConnector", "OffloadingConnector"])
def test_transfer_config_preempts_auto_offload(auto_config, tmp_path, connector):
    transfer = KVTransferConfig(kv_connector=connector, kv_role="kv_both")
    auto_config.kv_transfer_config = transfer
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is transfer
    if connector == "OffloadingConnector":
        assert transfer.kv_connector == "MetalOffloadingConnector"
        assert transfer.kv_connector_extra_config[AUTO_POOL_KEY] is True
        assert "secondary_tiers" not in transfer.kv_connector_extra_config
    else:
        assert transfer.kv_connector == connector
        assert transfer.kv_connector_extra_config == {}
    assert not (tmp_path / "metal_kv_offload").exists()


def test_explicit_connector_cannot_claim_auto_mode(auto_config):
    auto_config.kv_transfer_config = KVTransferConfig(
        kv_connector="MetalOffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={AUTO_OFFLOAD_KEY: True},
    )
    with pytest.raises(ValueError, match=AUTO_OFFLOAD_KEY):
        configure_kv_offloading(auto_config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("cache_config.enable_prefix_caching", False),
        ("cache_config.prefix_caching_hash_algo", "xxhash"),
        ("cache_config.prefix_caching_hash_algo", "xxhash_cbor"),
        ("cache_config.kv_offloading_backend", "lmcache"),
        ("model_config.runner_type", "pooling"),
        ("model_config.is_hybrid", True),  # mamba_cache_mode=none
        ("model_config.is_attention_free", True),
        ("model_config.is_encoder_decoder", True),
        ("is_mm_encoder_only", True),
        ("model_config.get_sliding_window", lambda: 512),
        ("parallel_config.pipeline_parallel_size", 2),
        ("parallel_config.data_parallel_size", 2),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.distributed_executor_backend", "mp"),
        ("speculative_config", SimpleNamespace(method="ngram")),
        ("speculative_config", SimpleNamespace(method="mtp")),
    ],
)
def test_ineligible_auto_offload_skips_disk(
    auto_config, tmp_path, caplog, field, value
):
    parent = auto_config
    *parts, name = field.split(".")
    for part in parts:
        parent = getattr(parent, part)
    setattr(parent, name, value)
    before = deepcopy(auto_config)
    with caplog.at_level("INFO", logger=_CONFIG_LOGGER):
        configure_kv_offloading(auto_config)
    assert auto_config == before
    assert not (tmp_path / "metal_kv_offload").exists()
    assert caplog.text.count("--kv-transfer-config") == 1


@pytest.mark.parametrize("backend", ["mps", "simple"])
def test_unsupported_backend_skips_auto_offload(auto_config, monkeypatch, backend):
    if backend == "mps":
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mps")
    else:
        monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", True)
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is None


def test_auto_disk_probe_failure_cleans_up_and_warns(
    auto_config, tmp_path, monkeypatch, caplog
):
    def fail_sync(_fd):
        raise PermissionError("cannot sync probe")

    monkeypatch.setattr(os, "fsync", fail_sync)
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is None
    assert not list((tmp_path / "metal_kv_offload" / "blocks.noindex").iterdir())
    assert "cannot sync probe" in caplog.text


def test_store_creation_failure_stays_off_after_cache_allocation(
    auto_config, monkeypatch, tmp_path, caplog
):
    root = tmp_path / "file"
    root.touch()
    monkeypatch.setenv("VLLM_METAL_KV_OFFLOAD_DIR", str(root))
    configure_kv_offloading(auto_config)
    assert str(root) in caplog.text
    assert auto_config.kv_transfer_config is None

    root.unlink()
    auto_config.cache_config.num_gpu_blocks = 100
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is None
    assert not root.exists()


@pytest.mark.parametrize("total,free", [(1000, 1), (1000, 3), (16, 12)])
def test_insufficient_disk_skips_auto_offload(
    auto_config, disk_usage, caplog, total, free
):
    disk_usage.total, disk_usage.free = total << 30, free << 30
    configure_kv_offloading(auto_config)
    assert auto_config.kv_transfer_config is None
    assert "Insufficient disk space" in caplog.text


def test_connector_without_size_defaults_the_pool_to_two_requests() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config)

    MetalPlatform.check_and_update_config(vllm_config)

    ktc = vllm_config.kv_transfer_config
    assert ktc.kv_connector == "MetalOffloadingConnector"
    assert ktc.kv_role == "kv_both"
    # 2 * layers * kv_heads * head_size * float16 bytes, for two 4096-token requests.
    expected = 2 * 36 * 8 * 128 * 2 * 4096 * 2
    extra = ktc.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == expected
    # Marked so the memory planner may cap it to the budget.
    assert extra[AUTO_POOL_KEY] is True

    # The engine core runs the hook again; size and marker survive.
    MetalPlatform.check_and_update_config(vllm_config)
    assert extra["cpu_bytes_to_use"] == expected
    assert extra[AUTO_POOL_KEY] is True


def test_default_pool_rounds_the_request_up_to_whole_blocks() -> None:
    vllm_config = _base_config(block_size=16)
    vllm_config.model_config.max_model_len = 4100
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=1, kv_heads=1, head_size=1)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * 2 * 4112 * 2


@pytest.mark.parametrize("use_mla", [False, True])
def test_default_pool_for_mla_holds_one_latent_row_per_token(use_mla: bool) -> None:
    """Metal runs MLA whenever the checkpoint has kv_lora_rank. vLLM 0.32
    reports MiniCPM3 as use_mla=False, with 40 KV heads of 32, which would
    size the pool 8.9x too big."""
    vllm_config = _base_config()
    vllm_config.model_config.use_mla = use_mla
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="minicpm3", kv_lora_rank=256, qk_rope_head_dim=32
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=62, kv_heads=40, head_size=32)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    # layers * (kv_lora_rank + qk_rope_head_dim) * fp16, two 4096-token requests.
    assert extra["cpu_bytes_to_use"] == 62 * 288 * 2 * 4096 * 2 == 292_552_704


def test_default_pool_for_mla_without_rope_dim_uses_the_runtime_default() -> None:
    vllm_config = _base_config()
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v2", kv_lora_rank=512
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=2, kv_heads=1, head_size=576)
    vllm_config.model_config.dtype = torch.float32

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    # layers * (kv_lora_rank + default rope 64) * fp32, two 4096-token requests.
    assert extra["cpu_bytes_to_use"] == 2 * 576 * 4 * 4096 * 2


def test_default_pool_for_null_kv_lora_rank_holds_k_and_v() -> None:
    vllm_config = _base_config()
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="qwen3", kv_lora_rank=None
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=2, kv_heads=4, head_size=64)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * 2 * 4 * 64 * 2 * 4096 * 2


def test_mla_pool_rope_default_matches_the_runtime() -> None:
    from vllm_metal.attention.impls.mla import MLA_DEFAULT_QK_ROPE_HEAD_DIM
    from vllm_metal.v1.kv_offload import config

    assert config._MLA_DEFAULT_QK_ROPE_HEAD_DIM == MLA_DEFAULT_QK_ROPE_HEAD_DIM


def test_explicit_pool_bytes_in_the_connector_config_are_kept() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    vllm_config.kv_transfer_config.kv_connector_extra_config["cpu_bytes_to_use"] = 123

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 123
    # A user-set size is never capped.
    assert AUTO_POOL_KEY not in extra


@pytest.mark.parametrize(
    ("cache_dtype", "expected"), [("auto", 2), ("bfloat16", 2), ("fp8", 1)]
)
def test_default_pool_follows_the_kv_cache_dtype(cache_dtype, expected) -> None:
    from vllm_metal.v1.kv_offload.config import _kv_dtype_bytes

    assert _kv_dtype_bytes(cache_dtype, torch.float16) == expected
