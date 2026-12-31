# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the hybrid runtime plan, its GDN family owner and the
state-family factory."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch
from mlx_lm.models.bailing_moe_v3 import (
    BailingKDA,
    BailingMLA,
)
from mlx_lm.models.bailing_moe_v3 import (
    ModelArgs as BailingModelArgs,
)
from mlx_lm.models.nemotron_h import (
    Model,
    ModelArgs,
    NemotronHMamba2Mixer,
    NemotronHMLP,
)
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.kv_cache_helpers import layer_specs
from tests.stub_runner import (
    NEMOTRON_H_TINY_ARGS,
    initialize_hybrid_runtime,
    make_bailing_hybrid_plan,
    make_gdn_hybrid_plan,
    make_nemotron_hybrid_plan,
    make_stub_runner,
)
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.impls.kda import KDAPagedAttentionWrapper
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.attention.impls.mamba2 import Mamba2PagedStateWrapper
from vllm_metal.attention.impls.mla import MLAPagedAttentionWrapper
from vllm_metal.attention.impls.sdpa_wrapper import SDPAPagedAttentionWrapper
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import build_gdn_hybrid_plan
from vllm_metal.attention.runtime.families.nemotron_h import (
    build_nemotron_h_hybrid_plan,
)
from vllm_metal.attention.runtime.families.qwen4 import build_qwen4_hybrid_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    STATELESS_LAYER,
    HybridRuntimePlan,
)

STATE_DTYPES = (torch.float16, torch.float32)

NEMOTRON_H_ARGS = {
    "model_type": "nemotron_h",
    "hybrid_override_pattern": ["M", "E", "M", "*", "-", "M"],
    "mamba_num_heads": 4,
    "mamba_head_dim": 8,
    "ssm_state_size": 32,
    "n_groups": 2,
    "conv_kernel": 4,
}

GDN_ARGS = {
    "model_type": "qwen3_5",
    "full_attention_interval": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
}


def _qwen4_args():
    return GDN_ARGS | {
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "model_type": "qwen4_moe",
        # The declared QSA position can differ from full_attention_interval.
        "layer_types": [
            "linear_attention",
            "qwen_sparse_attention",
            "linear_attention",
        ],
        "ple_layer_ids": [3],
        "hidden_size": 32,
        "hc_count": 4,
        "ngram_size": 3,
        "ple_conv_kernel_size": 4,
        "indexer_head_dim": 16,
        "indexer_compress_ratio": 4,
    }


def test_qwen4_mtp_policy_follows_each_engine():
    from unittest.mock import Mock

    from tests.stub_runner import qwen_mtp_spec_config
    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.v1.spec_decode import SpeculativeDecodeController

    plan = build_hybrid_runtime_plan(_qwen4_args(), 3, STATE_DTYPES)

    def runtime(spec, limit):
        controller = SpeculativeDecodeController(spec, max_num_seqs=limit)
        runner = make_stub_runner(
            is_hybrid=True,
            hybrid_runtime_plan=plan,
            kv_cache_dtype=mx.float16,
            _spec_decode_controller=controller,
        )
        backend = runner._cache_policy._build_hybrid_backend()
        backend._state_manager = Mock()
        return backend

    plain = runtime(None, 4)
    single = runtime(qwen_mtp_spec_config(qwen4=True), 1)
    batch = runtime(qwen_mtp_spec_config(qwen4=True), 4)
    other = runtime(qwen_mtp_spec_config(), 4)
    ctx = PagedAttentionContext(slot_mapping=[], offsets=[0])
    for backend, expected in (
        (batch, 4),
        (single, 1),
        (plain, 0),
        (batch, 4),
        (other, 0),
    ):
        backend.populate_step_context(req_ids=["r"], ctx=ctx)
        assert ctx.qwen4_mtp_max_seqs == expected


@pytest.mark.parametrize("mode", ["packed", "prefix", "transfer", "disabled"])
def test_qwen4_declares_qsa_gdn_and_ple_cache_specs(monkeypatch, mode) -> None:
    args = _qwen4_args()
    plan = build_hybrid_runtime_plan(args, 3, STATE_DTYPES)
    runner = make_stub_runner(
        is_hybrid=True,
        hybrid_runtime_plan=plan,
        model_args=args,
        num_layers=3,
        head_dim=32,
        num_kv_heads=1,
        kv_cache_dtype=mx.float16,
    )

    runner.cache_config.enable_prefix_caching = mode == "prefix"
    if mode == "transfer":
        runner.vllm_config.kv_transfer_config = object()
    monkeypatch.setenv("VLLM_METAL_QSA_PACK_INDEX_PAGES", str(int(mode != "disabled")))
    specs = layer_specs(runner._cache_policy)

    assert set(specs) == {
        "layers.0.linear_attn",
        "layers.1.self_attn",
        "layers.1.self_attn.indexer.raw_key_cache",
        "layers.1.self_attn.indexer.compressed_key_cache",
        "layers.2.linear_attn",
        "layers.2.ple",
    }
    assert specs["layers.2.ple"].mamba_type == MambaAttentionBackendEnum.SHORT_CONV
    assert specs["layers.2.ple"].shapes == ((9, 128),)
    assert specs["layers.2.ple"].dtypes == (torch.float16,)
    assert (
        specs["layers.2.linear_attn"].mamba_type == MambaAttentionBackendEnum.GDN_ATTN
    )
    attention = specs["layers.1.self_attn"]
    raw = specs["layers.1.self_attn.indexer.raw_key_cache"]
    compressed = specs["layers.1.self_attn.indexer.compressed_key_cache"]
    # Include both growing attention specs at their true block cost.
    # The raw ring remains scheduled, once per request, in every layout.
    assert runner.get_cache_block_size_bytes() == (
        attention.page_size_bytes + compressed.page_size_bytes
    )
    layers = runner.get_kv_cache_layer_configs()
    ring = layers["layers.1.self_attn.indexer.raw_key_cache"]
    assert (
        ring.manager_cls.max_allocated_blocks_per_request(
            ring.manager_config, raw.block_size, False, runner.vllm_config
        )
        == 1
    )
    assert not ring.manager_cls.uses_slot_mapping
    assert raw.num_states == 4
    assert compressed.tokens_per_state == 4
    if mode == "packed":
        from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size

        assert compressed.page_size_padded is None
        aligned = unify_kv_cache_spec_page_size(
            {k: v for k, v in layers.items() if k.startswith("layers.1.self_attn")}
        )
        compressed = aligned["layers.1.self_attn.indexer.compressed_key_cache"].spec
        assert compressed.unpadded_page_size_bytes == attention.page_size_bytes
        assert compressed.block_size > attention.block_size
    else:
        assert compressed.num_states == attention.block_size // 4
    assert (
        raw.page_size_bytes == compressed.page_size_bytes == attention.page_size_bytes
    )


def test_qwen4_mtp_retains_a_full_long_prompt_in_the_shared_allowance(monkeypatch):
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_metal.attention.caches.qsa import QSAIndexerConfig
    from vllm_metal.v1.qwen_mtp_cache import QwenMTPKVCacheBudget

    # Use the actual 35B attention layout without allocating model weights.
    kv = AttentionSpec(
        block_size=1056, num_kv_heads=2, head_size=256, dtype=torch.bfloat16
    )
    index = QSAIndexerConfig(head_dim=128, compress_ratio=4)
    specs = {}
    for i in range(10):
        name = f"layers.{i}.self_attn"
        specs[name] = kv
        specs.update(index.cache_specs(name, kv, pack_index=True))
    runner = make_stub_runner()
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
    )

    layers = {
        key: (
            CircularBufferManager
            if key.endswith(".raw_key_cache")
            else FullAttentionManager
        ).layer_config(spec)
        for key, spec in specs.items()
    }
    monkeypatch.setattr(
        runner._cache_policy, "get_kv_cache_layer_configs", lambda: layers
    )
    per_block = runner.get_cache_block_size_bytes()
    assert per_block == kv.block_size * 10 * (2048 + 64)
    budget = QwenMTPKVCacheBudget()
    total = 3456 << 20
    target = budget.plan(
        total,
        target_block_bytes=per_block,
        block_size=kv.block_size,
        draft_token_bytes=2372,
        max_model_len=135168,
        max_num_seqs=1,
        lookahead=0,
    )
    assert budget.limit_bytes >= (131072 + 128) * 2372
    assert target + budget.limit_bytes == total
    # A larger physical target allocation still takes precedence.
    budget.bind_target(target + kv.page_size_bytes)
    assert target + kv.page_size_bytes + budget.limit_bytes == total


def test_qsa_keeps_index_alignment_for_nondivisible_pages():
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_metal.attention.caches.qsa import QSAIndexerConfig

    attention = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16
    )
    specs = QSAIndexerConfig(head_dim=24, compress_ratio=4).cache_specs(
        "layer", attention, pack_index=True
    )
    index = specs["layer.indexer.compressed_key_cache"]
    assert attention.page_size_bytes % index.unpadded_page_size_bytes
    assert index.page_size_bytes == attention.page_size_bytes
    assert index.block_size == attention.block_size


def test_qwen4_tp_planner_and_local_layers_agree(monkeypatch):
    from vllm_metal.patches.qwen4_model import Qwen4MoeForConditionalGeneration as Model

    args = _qwen4_args()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=3, to_dict=lambda: args)
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    monkeypatch.setattr(
        Model, "get_mamba_state_dtype_from_config", lambda _: STATE_DTYPES
    )
    gdn, ple = Model.get_mamba_specs_from_config(config)
    assert gdn.shapes == ((2, 96), (2, 16, 32)) and not gdn.tp_replicated
    assert ple.shapes == ((9, 128),) and ple.tp_replicated

    linear = SimpleNamespace(
        is_linear=True,
        linear_attn=SimpleNamespace(
            num_k_heads=1,
            num_v_heads=2,
            head_k_dim=32,
            head_v_dim=16,
            conv_kernel_size=3,
            conv_dim=96,
        ),
    )
    indexer = SimpleNamespace(n_heads=4, kv_heads=1, head_dim=16, compress_ratio=4)
    attn = SimpleNamespace(
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, indexer=indexer
    )
    layers = [linear, SimpleNamespace(is_linear=False, self_attn=attn), linear]

    def worker_plan():
        return build_qwen4_hybrid_plan(
            args, 3, STATE_DTYPES, tp_size=2, local_layers=layers
        )

    plan = worker_plan()
    assert [c.geometry.state_shapes for c in plan.state_components] == [
        gdn.shapes,
        ple.shapes,
    ]
    assert plan.ngram_context_len == 2
    indexer.n_heads //= 2
    with pytest.raises(ValueError, match="replicated indexer"):
        worker_plan()
    indexer.n_heads *= 2
    attn.num_key_value_heads = 2
    with pytest.raises(ValueError, match="QSA layer 1"):
        worker_plan()


class _FakeSDPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.o_proj = nn.Linear(4, 4)


class _FakeGDN(nn.Module):
    num_k_heads = 1
    num_v_heads = 1

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(4, 4)
        self.conv1d = nn.Conv1d(4, 4, 2)


class _Layer(nn.Module):
    def __init__(self, attn: nn.Module, linear: bool) -> None:
        super().__init__()
        if linear:
            self.linear_attn = attn
        else:
            self.self_attn = attn


class _FakeModel(nn.Module):
    def __init__(self, roles: str) -> None:
        super().__init__()
        self.layers = [
            _Layer(_FakeGDN() if role == "s" else _FakeSDPA(), linear=(role == "s"))
            for role in roles
        ]


def _make_tiny_plan(state_dtypes=STATE_DTYPES) -> HybridRuntimePlan:
    """Four layers, attention at 1 and 3, geometry sized for the fakes."""
    return make_gdn_hybrid_plan(
        4,
        [1, 3],
        conv_kernel_dim=2,
        conv_dim=4,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=32,
        state_dtypes=state_dtypes,
    )


def _make_nemotron_runtime() -> HybridPagedAttentionRuntime:
    """Four real Nemotron-H blocks (M-*M) on an fp32 pool sized for the tiny args."""
    return HybridPagedAttentionRuntime(
        hybrid_plan=make_nemotron_hybrid_plan(
            "M-*M", state_dtypes=(torch.float32, torch.float32)
        ),
        dtype=mx.float32,
    )


def _make_runtime(state_dtypes=STATE_DTYPES) -> HybridPagedAttentionRuntime:
    return HybridPagedAttentionRuntime(
        hybrid_plan=_make_tiny_plan(state_dtypes),
        dtype=mx.float32,
    )


class TestGdnPlanDecision:
    def test_topology_follows_the_interval_rule(self) -> None:
        plan = build_gdn_hybrid_plan(GDN_ARGS, 8, STATE_DTYPES)

        assert plan.layers.attention_indices == (3, 7)
        assert plan.layers.state_indices == (0, 1, 2, 4, 5, 6)
        assert plan.layers.num_attention == 2
        assert plan.layers.num_state == 6
        assert plan.layers.layer_roles == (
            STATE_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
        )

    def test_geometry_packs_qk_and_v_into_the_conv_stream(self) -> None:
        plan = build_gdn_hybrid_plan(GDN_ARGS, 8, STATE_DTYPES)

        # conv_dim = 2*32*2 + 4*16 = 192, hand-written.
        assert plan.geometry.conv_kernel_dim == 3
        assert plan.geometry.conv_dim == 192
        assert plan.geometry.num_v_heads == 4
        assert plan.geometry.value_head_dim == 16
        assert plan.geometry.key_head_dim == 32


class TestGdnPlanRejection:
    @pytest.mark.parametrize(
        "missing", ["linear_num_key_heads", "linear_conv_kernel_dim"]
    )
    def test_omitted_linear_dim_rejects_with_the_key_name(self, missing: str) -> None:
        args = {k: v for k, v in GDN_ARGS.items() if k != missing}
        expected = f"GDN hybrid model args are missing required {missing!r}."

        with pytest.raises(ValueError) as excinfo:
            build_gdn_hybrid_plan(args, 8, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(
        ("interval", "num_layers"),
        [(1, 8), (9, 8)],
        ids=["no_state_layers", "no_attention_layers"],
    )
    def test_interval_dropping_a_layer_role_rejects(
        self, interval: int, num_layers: int
    ) -> None:
        args = {**GDN_ARGS, "full_attention_interval": interval}
        expected = (
            "GDN hybrid requires 2 <= full_attention_interval <= num_layers so "
            "the model keeps both attention and state layers, got "
            f"full_attention_interval={interval} with num_layers={num_layers}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_gdn_hybrid_plan(args, num_layers, STATE_DTYPES)
        assert str(excinfo.value) == expected


class TestStateFamilyFactory:
    @pytest.mark.parametrize(
        "model_type",
        [
            "prism_hadamard_qwen35",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
            "qwen3_next",
        ],
    )
    def test_routes_gdn_model_types_to_the_gdn_family(self, model_type: str) -> None:
        plan = build_hybrid_runtime_plan(
            {**GDN_ARGS, "model_type": model_type}, 8, STATE_DTYPES
        )

        assert plan.family.label == "gdn"
        assert plan.layers.attention_indices == (3, 7)

    def test_overlapping_fields_of_an_unsupported_hybrid_still_reject(self) -> None:
        args = {**GDN_ARGS, "model_type": "falcon_h1", "mamba_num_heads": 8}
        expected = (
            "Metal hybrid runtime has no state family for model_type='falcon_h1'."
        )

        with pytest.raises(NotImplementedError) as excinfo:
            build_hybrid_runtime_plan(args, 8, STATE_DTYPES)
        assert str(excinfo.value) == expected

    def test_routes_nemotron_args_to_the_nemotron_family(self) -> None:
        plan = build_hybrid_runtime_plan(NEMOTRON_H_ARGS, 6, STATE_DTYPES)

        assert plan.family.label == "nemotron_h"
        assert plan.layers.layer_roles == (
            STATE_LAYER,
            STATELESS_LAYER,
            STATE_LAYER,
            ATTENTION_LAYER,
            STATELESS_LAYER,
            STATE_LAYER,
        )

    def test_malformed_interval_is_a_gdn_error_not_a_miss(self) -> None:
        args = {**GDN_ARGS, "full_attention_interval": "4"}

        with pytest.raises(ValueError, match="must be positive integers"):
            build_hybrid_runtime_plan(args, 8, STATE_DTYPES)

    def test_routes_bailing_v3_to_the_kda_family(self) -> None:
        plan = make_bailing_hybrid_plan(5)

        assert plan.family.label == "kda"
        assert plan.layers.attention_indices == (1, 3, 4)
        assert plan.layers.state_indices == (0, 2)
        assert plan.geometry.state_shapes == ((2, 24), (2, 4, 4))


class TestNemotronHPlanDecision:
    def test_string_pattern_reads_as_characters(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            {**NEMOTRON_H_ARGS, "hybrid_override_pattern": "M*E"}, 3, STATE_DTYPES
        )

        assert plan.layers.layer_roles == (
            STATE_LAYER,
            ATTENTION_LAYER,
            STATELESS_LAYER,
        )

    def test_spec_is_mamba2_typed_with_fp32_state(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            NEMOTRON_H_ARGS, 6, (torch.bfloat16, torch.float32)
        )
        expected = MambaSpec(
            shapes=((3, 160), (4, 8, 32)),
            dtypes=(torch.bfloat16, torch.float32),
            block_size=2048,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.MAMBA2,
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
        )

        assert spec == expected

    def test_geometry_matches_the_built_mixer(self) -> None:
        plan = build_nemotron_h_hybrid_plan(NEMOTRON_H_TINY_ARGS, 2, STATE_DTYPES)
        mixer = NemotronHMamba2Mixer(ModelArgs(**NEMOTRON_H_TINY_ARGS))

        geometry = plan.geometry

        assert geometry.conv_kernel_dim == mixer.conv_kernel_size
        assert geometry.conv_dim == mixer.conv_dim
        assert geometry.num_v_heads == mixer.num_heads
        assert geometry.value_head_dim == mixer.head_dim
        assert geometry.key_head_dim == mixer.ssm_state_size

    def test_spec_shapes_match_vllm_mamba2_calculator(self) -> None:
        plan = build_nemotron_h_hybrid_plan(
            NEMOTRON_H_ARGS, 6, (torch.bfloat16, torch.float32)
        )
        expected = MambaStateShapeCalculator.mamba2_state_shape(
            tp_world_size=1,
            intermediate_size=32,
            n_groups=2,
            num_heads=4,
            head_dim=8,
            state_size=32,
            conv_kernel=4,
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
        )

        assert spec.shapes == expected


class TestNemotronHPlanRejection:
    @pytest.mark.parametrize("missing", ["hybrid_override_pattern", "n_groups"])
    def test_omitted_key_rejects_with_the_key_name(self, missing: str) -> None:
        args = {k: v for k, v in NEMOTRON_H_ARGS.items() if k != missing}
        expected = f"Nemotron-H hybrid model args are missing required {missing!r}."

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 6, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(("value", "shown"), [(0, "0"), ("32", "'32'")])
    def test_non_positive_or_non_int_dim_rejects(self, value, shown: str) -> None:
        args = {**NEMOTRON_H_ARGS, "ssm_state_size": value}
        expected = (
            "Nemotron-H hybrid model args must be positive integers; invalid "
            f"ssm_state_size={shown}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 6, STATE_DTYPES)
        assert str(excinfo.value) == expected

    def test_unknown_block_token_rejects(self) -> None:
        args = {**NEMOTRON_H_ARGS, "hybrid_override_pattern": "M*Z"}
        expected = "Nemotron-H hybrid_override_pattern must use M, *, - or E; got 'Z'."

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, 3, STATE_DTYPES)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize(
        "pattern", ["MEME", "*E*"], ids=["no_attention", "no_state"]
    )
    def test_pattern_missing_a_role_rejects(self, pattern: str) -> None:
        args = {**NEMOTRON_H_ARGS, "hybrid_override_pattern": pattern}
        expected = (
            "Nemotron-H hybrid requires both Mamba-2 ('M') and attention ('*') "
            f"blocks, got hybrid_override_pattern={pattern!r}."
        )

        with pytest.raises(ValueError) as excinfo:
            build_nemotron_h_hybrid_plan(args, len(pattern), STATE_DTYPES)
        assert str(excinfo.value) == expected


class TestStateCacheSpec:
    def test_spec_threads_geometry_and_family(self) -> None:
        plan = make_gdn_hybrid_plan(
            4,
            [1, 3],
            conv_kernel_dim=3,
            conv_dim=192,
            num_v_heads=4,
            value_head_dim=16,
            key_head_dim=32,
        )
        expected = MambaSpec(
            shapes=((2, 192), (4, 16, 32)),
            dtypes=(torch.float16, torch.float32),
            block_size=2048,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

        spec = plan.state_cache_spec(
            mamba_block_size=2048,
            page_size_padded=None,
        )

        assert spec == expected


class TestRuntimeUsesThePlan:
    def test_prefix_caching_rejects_a_family_without_it(self) -> None:
        expected = (
            "hybrid paged attention does not support prefix caching for "
            "the 'nemotron_h' state family"
        )

        with pytest.raises(NotImplementedError) as excinfo:
            HybridPagedAttentionRuntime(
                hybrid_plan=make_nemotron_hybrid_plan(
                    "M-*M", state_dtypes=(torch.float32, torch.float32)
                ),
                dtype=mx.float32,
                prefix_caching=True,
            )
        assert str(excinfo.value) == expected

    def test_state_cache_is_sized_from_the_plan_geometry(self) -> None:
        runtime = _make_runtime((torch.float32, torch.bfloat16))

        initialize_hybrid_runtime(runtime, 2)

        state_cache = runtime.state_cache
        assert state_cache.conv_states[0].dtype == mx.float32
        assert state_cache.recurrent_states[0].dtype == mx.bfloat16
        assert state_cache.num_layers == 2
        assert state_cache.conv_states[0].shape == (2, 1, 4)
        assert state_cache.recurrent_states[0].shape == (2, 1, 4, 32)


class TestHybridPatchModel:
    def test_installs_family_wrappers_at_plan_cache_indices(self) -> None:
        runtime = _make_runtime()
        initialize_hybrid_runtime(runtime, 2)
        model = _FakeModel("sasa")

        patched = runtime.patch_model(model)

        assert patched == 4
        sdpa_1 = model.layers[1].self_attn
        sdpa_3 = model.layers[3].self_attn
        gdn_0 = model.layers[0].linear_attn
        gdn_2 = model.layers[2].linear_attn
        assert isinstance(sdpa_1, SDPAPagedAttentionWrapper)
        assert isinstance(sdpa_3, SDPAPagedAttentionWrapper)
        assert isinstance(gdn_0, GDNPagedAttentionWrapper)
        assert isinstance(gdn_2, GDNPagedAttentionWrapper)
        assert sdpa_1._mk_cache_idx == 0
        assert sdpa_3._mk_cache_idx == 1
        assert gdn_0._gdn_cache_idx == 0
        assert gdn_2._gdn_cache_idx == 1
        assert gdn_0._gdn_state_cache is runtime.state_cache
        assert gdn_2._gdn_state_cache is runtime.state_cache

    def test_bailing_patches_mla_and_kda_on_shared_storage(self) -> None:
        args = BailingModelArgs(
            hidden_size=16,
            num_hidden_layers=2,
            layer_group_size=2,
            num_attention_heads=2,
            head_dim=4,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            short_conv_kernel_size=3,
            max_position_embeddings=32,
        )
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=make_bailing_hybrid_plan(
                2, state_dtypes=(torch.float32, torch.float32)
            ),
            dtype=mx.float32,
        )
        initialize_hybrid_runtime(
            runtime, 2, head_dim=args.kv_lora_rank + args.qk_rope_head_dim, mla=True
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(attention=BailingKDA(args)),
                    SimpleNamespace(attention=BailingMLA(args)),
                ]
            )
        )

        assert runtime.patch_model(model) == 2

        kda = model.model.layers[0].attention
        mla = model.model.layers[1].attention
        assert isinstance(kda, KDAPagedAttentionWrapper)
        assert isinstance(mla, MLAPagedAttentionWrapper)
        assert isinstance(runtime.kv_cache, MLAPagedLatentCache)
        assert kda._kda_cache_idx == 0
        assert mla._mla_layer_idx == 0
        assert runtime.kv_cache.latent_caches.storage is runtime.storage
        assert runtime.state_cache.conv_states.storage is runtime.storage
        assert runtime.state_cache.recurrent_states.storage is runtime.storage

    def test_repatch_rebinds_cached_wrappers_through_owner_methods(self) -> None:
        runtime_a = _make_runtime()
        initialize_hybrid_runtime(runtime_a, 2)
        model = _FakeModel("sasa")
        runtime_a.patch_model(model)
        wrapper_before = model.layers[0].linear_attn
        runtime_b = _make_runtime()
        initialize_hybrid_runtime(runtime_b, 2)

        patched = runtime_b.patch_model(model)

        assert patched == 4
        assert model.layers[0].linear_attn is wrapper_before
        assert wrapper_before._gdn_state_cache is runtime_b.state_cache
        assert wrapper_before._gdn_state_cache is not runtime_a.state_cache
        assert wrapper_before._gdn_cache_idx == 0

    def test_nemotron_layout_wraps_only_attention_and_mixers(self) -> None:
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        runtime = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime, 2, num_kv_heads=2, head_dim=8)

        patched = runtime.patch_model(model)

        assert patched == 3
        assert isinstance(model.layers[0].mixer, Mamba2PagedStateWrapper)
        assert isinstance(model.layers[1].mixer, NemotronHMLP)
        assert isinstance(model.layers[2].mixer, SDPAPagedAttentionWrapper)
        assert isinstance(model.layers[3].mixer, Mamba2PagedStateWrapper)
        assert model.layers[0].mixer._mamba2_cache_idx == 0
        assert model.layers[3].mixer._mamba2_cache_idx == 1
        assert model.layers[3].mixer._mamba2_state_cache is runtime.state_cache

    def test_nemotron_repatch_rebinds_the_mixer_wrappers(self) -> None:
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        runtime_a = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime_a, 2, num_kv_heads=2, head_dim=8)
        runtime_a.patch_model(model)
        wrapper_before = model.layers[3].mixer
        runtime_b = _make_nemotron_runtime()
        initialize_hybrid_runtime(runtime_b, 2, num_kv_heads=2, head_dim=8)

        patched = runtime_b.patch_model(model)

        assert patched == 3
        assert model.layers[3].mixer is wrapper_before
        assert wrapper_before._mamba2_state_cache is runtime_b.state_cache
        assert wrapper_before._mamba2_cache_idx == 1

    def test_nemotron_state_pool_dtype_mismatch_rejects_at_patch_time(self) -> None:
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=make_nemotron_hybrid_plan(
                "M-*M", state_dtypes=(torch.bfloat16, torch.float32)
            ),
            dtype=mx.bfloat16,
        )
        initialize_hybrid_runtime(runtime, 2, num_kv_heads=2, head_dim=8)
        model = Model(
            ModelArgs(**{**NEMOTRON_H_TINY_ARGS, "hybrid_override_pattern": "M-*M"})
        )
        expected = (
            "state pool dtype mlx.core.bfloat16 does not match the layer 0 mixer "
            "dtype mlx.core.float32; pass --dtype matching the checkpoint so "
            "state and activations keep one dtype."
        )

        with pytest.raises(ValueError) as excinfo:
            runtime.patch_model(model)
        assert str(excinfo.value) == expected

    def test_unclassifiable_layer_rejects_with_the_family_label(self) -> None:
        runtime = _make_runtime()
        initialize_hybrid_runtime(runtime, 2)

        class _Mystery(nn.Module):
            pass

        model = _FakeModel("sasa")
        model.layers[2] = _Layer(_Mystery(), linear=True)

        with pytest.raises(RuntimeError, match="is not a 'gdn' state module"):
            runtime.patch_model(model)
