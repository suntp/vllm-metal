# SPDX-License-Identifier: Apache-2.0
"""The scheduler-visible spec must describe the pool that was allocated."""

from __future__ import annotations

import copy
from math import prod
from types import SimpleNamespace

import mlx.core as mx
import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, MLAAttentionSpec

from tests.kv_cache_helpers import layer_specs
from tests.stub_runner import (
    _grouping_config,
    make_bailing_hybrid_plan,
    make_gdn_hybrid_plan,
    make_nemotron_hybrid_plan,
    make_stub_runner,
)
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.runtime.families.gdn import build_gdn_hybrid_plan
from vllm_metal.config import MetalConfig
from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
from vllm_metal.v1.cache_policy import (
    TurboQuantAttentionSpec,
    turboquant_page_size_bytes,
)
from vllm_metal.v1.model_lifecycle import ModelLifecycle

BLOCK_SIZE = 16
DTYPE = torch.bfloat16
POOL_BLOCKS = 1000


def _engine_blocks(specs: dict, metal_per_block: int) -> int:
    """Replicate vLLM's sizing: available_memory // page_size // group_size."""
    available = POOL_BLOCKS * metal_per_block
    page_sizes = {spec.page_size_bytes for spec in specs.values()}
    assert len(page_sizes) == 1
    return available // page_sizes.pop() // len(specs)


def _policy(
    *,
    num_layers,
    is_mla=False,
    yoco=None,
    num_kv_heads=4,
    head_dim=256,
    sliding_window_per_layer=None,
):
    # ``is_mla`` derives from model args; ``is_hybrid`` comes from the model config.
    model_args = {"kv_lora_rank": head_dim} if is_mla else {}
    runner = make_stub_runner(
        model_args=model_args,
        num_layers=num_layers,
        _yoco_cache_mapping=yoco,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_cache_dtype=mx.bfloat16,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        kv_heads_per_layer=None,
        head_dim_per_layer=None,
        sliding_window_per_layer=sliding_window_per_layer,
    )
    return runner._cache_policy


def test_mla_spec_matches_single_latent_cache() -> None:
    """MLA stores one latent tensor, so its spec must not bill K and V."""
    layers, latent = 61, 576
    policy = _policy(num_layers=layers, is_mla=True, head_dim=latent, num_kv_heads=1)
    specs = layer_specs(policy)

    # Exact type: KV offloading refuses MLAAttentionSpec subclasses.
    assert all(type(s) is MLAAttentionSpec for s in specs.values())

    # _kv_factor() == 1 for MLA
    metal_per_block = 1 * BLOCK_SIZE * DTYPE.itemsize * layers * 1 * latent
    assert _engine_blocks(specs, metal_per_block) == POOL_BLOCKS


def test_mla_reports_layout_budget_with_and_without_drafting() -> None:
    """Every generate config binds vLLM's shared allocation, draft included."""
    policy = _policy(num_layers=2, is_mla=True, head_dim=576, num_kv_heads=1)
    assert policy.scheduler_memory_reporting_mode() == "paged_attention_layout_budget"

    policy._runner._draft_dims = SimpleNamespace(num_layers=1)
    assert policy.scheduler_memory_reporting_mode() == "paged_attention_layout_budget"


def test_yoco_shared_layers_get_no_spec() -> None:
    """Only the layers that own a cache may appear in the spec."""
    layers, owned = 35, 15
    policy = _policy(
        num_layers=layers,
        yoco=(owned, list(range(owned))),
        sliding_window_per_layer=[512] * owned,
    )
    specs = layer_specs(policy)

    assert len(specs) == owned
    assert all(type(s) is AttentionSpec for s in specs.values())

    metal_per_block = 2 * BLOCK_SIZE * DTYPE.itemsize * owned * 4 * 256
    assert _engine_blocks(specs, metal_per_block) == POOL_BLOCKS


def test_plain_attention_spec_is_unchanged() -> None:
    """Non-MLA, non-YOCO models keep emitting one AttentionSpec per layer."""
    layers = 36
    policy = _policy(num_layers=layers)
    specs = layer_specs(policy)

    assert len(specs) == layers
    assert all(type(s) is AttentionSpec for s in specs.values())

    metal_per_block = 2 * BLOCK_SIZE * DTYPE.itemsize * layers * 4 * 256
    assert _engine_blocks(specs, metal_per_block) == POOL_BLOCKS


def test_hybrid_spec_omits_stateless_layers() -> None:
    runner = make_stub_runner(
        model_config=SimpleNamespace(
            runner_type="generate",
            get_head_size=lambda: 128,
            max_model_len=2048,
            is_hybrid=True,
        ),
        num_layers=4,
        hybrid_runtime_plan=make_nemotron_hybrid_plan("M-*M"),
        num_kv_heads=1,
        head_dim=128,
        kv_cache_dtype=mx.float16,
        cache_config=SimpleNamespace(
            block_size=544,
            mamba_page_size_padded=None,
            mamba_block_size=2048,
            enable_prefix_caching=False,
        ),
    )

    specs = layer_specs(runner._cache_policy)

    assert set(specs) == {
        "layers.0.mixer",
        "layers.2.self_attn",
        "layers.3.mixer",
    }


def test_hybrid_mamba_spec_reserves_one_state_block_per_request() -> None:
    attention_block_size = 544
    max_model_len = 2048
    runner = make_stub_runner(
        model_config=SimpleNamespace(
            runner_type="generate",
            get_head_size=lambda: 128,
            max_model_len=max_model_len,
            is_hybrid=True,
        ),
        num_layers=2,
        hybrid_runtime_plan=make_gdn_hybrid_plan(
            2,
            [1],
            conv_kernel_dim=4,
            conv_dim=64,
            num_v_heads=1,
            value_head_dim=64,
            key_head_dim=64,
        ),
        num_kv_heads=1,
        head_dim=128,
        kv_cache_dtype=mx.float16,
        cache_config=SimpleNamespace(
            block_size=attention_block_size,
            mamba_page_size_padded=None,
            mamba_block_size=max_model_len,
            enable_prefix_caching=False,
        ),
    )

    spec = layer_specs(runner._cache_policy)["layers.0.linear_attn"]
    prompt_tokens = 1301
    assert isinstance(spec, MambaSpec)
    assert cdiv(prompt_tokens, attention_block_size) == 3
    assert spec.block_size == max_model_len
    assert cdiv(prompt_tokens, spec.block_size) == 1


def test_bailing_hybrid_emits_mla_and_kda_specs() -> None:
    runner = make_stub_runner(
        model_args={"model_type": "bailing_hybrid", "kv_lora_rank": 512},
        is_hybrid=True,
        num_layers=2,
        hybrid_runtime_plan=make_bailing_hybrid_plan(
            2,
            num_attention_heads=16,
            head_dim=128,
            short_conv_kernel_size=4,
        ),
        num_kv_heads=1,
        head_dim=576,
        kv_cache_dtype=mx.bfloat16,
        cache_config=SimpleNamespace(
            block_size=BLOCK_SIZE,
            mamba_page_size_padded=None,
            mamba_block_size=2048,
            enable_prefix_caching=False,
        ),
    )

    specs = layer_specs(runner._cache_policy)

    assert isinstance(specs["layers.0.linear_attn"], MambaSpec)
    assert isinstance(specs["layers.1.self_attn"], MLAAttentionSpec)


def _qwen35_cache_runner(tp_size, **overrides):
    """Target-sized metadata only; no weights, model loading or forward."""
    args = {
        "model_type": "qwen3_5",
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "hidden_size": 5120,
        "vocab_size": 248320,
        "tie_word_embeddings": False,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    } | overrides
    layers = []
    for index in range(args["num_hidden_layers"]):
        linear = (index + 1) % args["full_attention_interval"] != 0
        if linear:
            module = SimpleNamespace(
                num_k_heads=args["linear_num_key_heads"] // tp_size,
                num_v_heads=args["linear_num_value_heads"] // tp_size,
                head_k_dim=args["linear_key_head_dim"],
                head_v_dim=args["linear_value_head_dim"],
                conv_kernel_size=args["linear_conv_kernel_dim"],
                conv_dim=(
                    2 * args["linear_num_key_heads"] * args["linear_key_head_dim"]
                    + args["linear_num_value_heads"] * args["linear_value_head_dim"]
                )
                // tp_size,
            )
        else:
            module = SimpleNamespace(
                num_attention_heads=args["num_attention_heads"] // tp_size,
                num_key_value_heads=args["num_key_value_heads"] // tp_size,
                head_dim=args["head_dim"],
            )
        layers.append(
            SimpleNamespace(
                is_linear=linear, **{"linear_attn" if linear else "self_attn": module}
            )
        )
    model_cls = SimpleNamespace(
        get_mamba_state_dtype_from_config=lambda _: (torch.float16, torch.float32)
    )
    runner = make_stub_runner(
        model_args=copy.deepcopy(args),
        model=SimpleNamespace(
            layers=layers, language_model=SimpleNamespace(args=SimpleNamespace(**args))
        ),
        tp=TensorParallelGroup(None, 0, tp_size, tuple(range(tp_size))),
        kv_cache_dtype=mx.float16,
        model_config=SimpleNamespace(
            is_hybrid=True,
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(**copy.deepcopy(args)),
            architecture="Qwen3_5ForCausalLM",
            registry=SimpleNamespace(
                resolve_model_cls=lambda *_, **__: (model_cls, "")
            ),
        ),
    )
    runner.vllm_config.parallel_config.tensor_parallel_size = tp_size
    if tp_size > 1:
        # This fixture describes already-sharded modules without loading weights.
        from vllm_metal.distributed.models import _Qwen35TensorParallelModelAdapter

        runner._model_adapter._tp_model = _Qwen35TensorParallelModelAdapter(
            runner.model, runner.tp
        )
    return runner


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    "overrides,mode,conv_width,value_heads,state_bytes,block_size,page_bytes",
    [
        pytest.param({}, "align", 10240, 48, 3207168, 784, 3211264, id="27b"),
        pytest.param(
            {
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "hidden_size": 1024,
                "linear_num_value_heads": 16,
                "tie_word_embeddings": True,
            },
            "none",
            6144,
            16,
            1085440,
            544,
            1114112,
            id="0.8b",
        ),
    ],
)
def test_tp_hybrid_specs_match_local_allocated_views(
    monkeypatch,
    tp_size,
    overrides,
    mode,
    conv_width,
    value_heads,
    state_bytes,
    block_size,
    page_bytes,
):
    runner = _qwen35_cache_runner(tp_size, **overrides)
    original_args = copy.deepcopy(runner.model_args)
    original_hf = copy.deepcopy(vars(runner.model_config.hf_text_config))
    ModelLifecycle(runner, runner._model_adapter).resolve_model_dims()

    # Use upstream's TP-aware state sizing to reproduce its page alignment.
    args = runner.model_args
    upstream_shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size,
        args["linear_num_key_heads"],
        args["linear_num_value_heads"],
        args["linear_key_head_dim"],
        args["linear_value_head_dim"],
        args["linear_conv_kernel_dim"],
    )
    upstream_bytes = sum(
        prod(shape) * dtype.itemsize
        for shape, dtype in zip(
            upstream_shapes, (torch.float16, torch.float32), strict=True
        )
    )
    per_token = 2 * (args["num_key_value_heads"] // tp_size) * 256 * 2
    assert 16 * cdiv(upstream_bytes, 16 * per_token) == block_size
    cache_config = runner.cache_config
    cache_config.block_size = block_size
    cache_config.enable_prefix_caching = mode == "align"
    cache_config.mamba_block_size = block_size if mode == "align" else 2048
    cache_config.mamba_page_size_padded = block_size * per_token
    specs = layer_specs(runner._cache_policy)
    attention = specs["layers.3.self_attn"]
    state = specs["layers.0.linear_attn"]
    assert isinstance(attention, AttentionSpec)
    assert isinstance(state, MambaSpec)
    assert len(specs) == args["num_hidden_layers"]
    assert (
        sum(isinstance(spec, AttentionSpec) for spec in specs.values())
        == len(specs) // 4
    )
    assert runner.num_attention_heads == args["num_attention_heads"] // tp_size
    assert attention.num_kv_heads == args["num_key_value_heads"] // tp_size
    assert attention.head_size == 256
    assert state.shapes == (
        (3, conv_width // tp_size),
        (value_heads // tp_size, 128, 128),
    )
    assert state.real_page_size_bytes == state_bytes // tp_size == upstream_bytes
    assert state.page_size_bytes == attention.page_size_bytes == page_bytes // tp_size
    assert state.block_size == (block_size if mode == "align" else 2048)
    assert runner.scheduler_memory_reporting_mode() == "paged_attention_layout_budget"
    assert runner.model_args == original_args
    assert vars(runner.model_config.hf_text_config) == original_hf
    assert vars(runner.model.language_model.args) == original_args

    # Bind one representative layer per type through real upstream planning and
    # allocation. Use copied CPU imports and MLX's CPU as_strided; native
    # Metal aliasing and kernel writes have separate integration coverage.
    # This keeps the largest backing allocation below 7 MiB.
    layers = runner.get_kv_cache_layer_configs()
    selected = {
        name: layers[name] for name in ("layers.3.self_attn", "layers.0.linear_attn")
    }
    config = _grouping_config(block_size, 2)
    groups = get_kv_cache_groups(config, selected)
    layout = get_kv_cache_config_from_groups(config, groups, num_blocks=2)
    layout.kv_cache_layout = "LBNHC"
    monkeypatch.setattr(
        "vllm_metal.metal.get_ops",
        lambda: SimpleNamespace(
            as_strided=mx.as_strided,
            KVCacheResidency=lambda _: SimpleNamespace(
                allocation_count=0, creation_error="CPU test"
            ),
        ),
    )
    monkeypatch.setattr(
        "vllm_metal.attention.caches.storage.torch_to_mlx",
        lambda tensor: mx.from_dlpack(tensor, copy=True),
    )
    with mx.stream(mx.cpu):
        storage = KVCacheStorage(layout)
        kv = MetalPagedKVCache.from_upstream(storage, ["layers.3.self_attn"])
        states = PagedStateCache(storage.state_views(["layers.0.linear_attn"]))
        for view in (kv.key_caches[0], kv.value_caches[0]):
            assert view.shape == (2, block_size, attention.num_kv_heads, 256)
            assert view.nbytes == attention.real_page_size_bytes
        for view, shape, dtype in zip(
            (states.conv_states[0], states.recurrent_states[0]),
            state.shapes,
            state.dtypes,
            strict=True,
        ):
            assert view.shape == (2, *shape)
            assert view.nbytes == 2 * prod(shape) * dtype.itemsize
        assert storage.nbytes == 2 * attention.page_size_bytes
        assert all(offset % 16 == 0 for offset in storage.region_offsets)
        assert all(
            tensor.block_stride == attention.page_size_bytes
            for tensor in layout.kv_cache_tensors
        )


@pytest.mark.parametrize("tp_size", [1, 2])
def test_tp_turboquant_page_bytes_use_local_kv_heads(tp_size):
    """Packed TQ pages must follow local KV heads, not the global HF count."""
    from unittest.mock import patch

    runner = _qwen35_cache_runner(tp_size)
    ModelLifecycle(runner, runner._model_adapter).resolve_model_dims()
    local_kv = 4 // tp_size
    block_size = 16
    runner.cache_config.block_size = block_size
    runner.cache_config.enable_prefix_caching = False
    runner.cache_config.mamba_block_size = 2048
    tq = MetalConfig(mlx_device="cpu", turboquant=True, k_quant="q8_0", v_quant="q3_0")
    expected = turboquant_page_size_bytes(
        block_size=block_size,
        num_kv_heads=local_kv,
        head_dim=256,
        k_quant="q8_0",
        v_quant="q3_0",
    )
    global_page = turboquant_page_size_bytes(
        block_size=block_size,
        num_kv_heads=4,
        head_dim=256,
        k_quant="q8_0",
        v_quant="q3_0",
    )
    with patch("vllm_metal.v1.cache_policy.get_config", return_value=tq):
        specs = layer_specs(runner._cache_policy)
        per_block = runner._cache_policy.get_cache_block_size_bytes()
    attention = specs["layers.3.self_attn"]
    assert isinstance(attention, TurboQuantAttentionSpec)
    assert runner.num_kv_heads == local_kv
    assert attention.num_kv_heads == local_kv
    assert attention.page_size_bytes == expected
    assert attention.page_size_bytes * tp_size == global_page
    sdpa_layers = sum(
        isinstance(spec, TurboQuantAttentionSpec) for spec in specs.values()
    )
    assert sdpa_layers == runner.model_args["num_hidden_layers"] // 4
    assert per_block == sdpa_layers * expected


@pytest.mark.parametrize("kind", ["attention", "state"])
def test_tp_cache_rejects_modules_with_global_heads(kind):
    runner = _qwen35_cache_runner(2)
    if kind == "attention":
        runner.model.layers[3].self_attn.num_key_value_heads = 4
    else:
        runner.model.layers[0].linear_attn.num_v_heads = 48
    with pytest.raises(ValueError, match="SDPA layout|local geometry"):
        ModelLifecycle(runner, runner._model_adapter).resolve_model_dims()


def test_tp_cache_requires_local_modules():
    runner = _qwen35_cache_runner(2)
    with pytest.raises(ValueError, match="local layers"):
        build_gdn_hybrid_plan(
            runner.model_args, 64, (torch.float16, torch.float32), tp_size=2
        )
