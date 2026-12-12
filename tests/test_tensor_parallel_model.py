# SPDX-License-Identifier: Apache-2.0
"""Tiny Qwen model math on CPU, with only the communication simulated."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Condition
from types import MappingProxyType, SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3 import Model as Qwen3Model
from mlx_lm.models.qwen3 import ModelArgs as Qwen3Args
from mlx_lm.models.qwen3_5 import Model, ModelArgs
from mlx_lm.models.qwen3_5_moe import Model as MoeModel

from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.attention.runtime.families.gdn import build_gdn_hybrid_plan
from vllm_metal.compiled_mlp import CompiledMLPBlocks
from vllm_metal.config import non_affine_quantization_paths
from vllm_metal.distributed.models import (
    tensor_parallel_model_adapter,
    validate_tp_quantization,
)
from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
from vllm_metal.v1.model_adapter import DefaultModelAdapter


class _Group:
    def __init__(self, rank: int, size: int):
        self._rank, self._size = rank, size
        self.step = 0

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class _Collectives:
    """Bounded rendezvous of real lazy arrays; no sockets or native groups."""

    def __init__(self, monkeypatch, size):
        self.groups = [_Group(rank, size) for rank in range(size)]
        self.condition = Condition()
        self.rounds = {}
        # Build graphs in workers, evaluate them sequentially on the caller.
        # MLX's ordinary streams cannot cross the creating thread.
        self.stream = mx.new_thread_unsafe_stream(mx.cpu)
        monkeypatch.setattr(mx.distributed, "all_sum", self.all_sum)
        monkeypatch.setattr(mx.distributed, "all_gather", self.all_gather)

    def exchange(self, x, group, kind):
        step = group.step
        group.step += 1
        with self.condition:
            round_ = self.rounds.setdefault(step, {"kind": kind, "inputs": {}})
            assert round_["kind"] == kind, "Ranks disagree on collective order"
            round_["inputs"][group.rank()] = x
            if len(round_["inputs"]) == group.size():
                parts = [round_["inputs"][rank] for rank in range(group.size())]
                assert all(part.shape == x.shape for part in parts)
                round_["result"] = (
                    sum(parts[1:], parts[0])
                    if kind == "sum"
                    else mx.concatenate(parts, axis=0)
                )
                self.condition.notify_all()
            assert self.condition.wait_for(lambda: "result" in round_, timeout=10), (
                "Missing TP peer/collective"
            )
            return round_["result"]

    def all_sum(self, x, *, group, **_):
        return self.exchange(x, group, "sum")

    def all_gather(self, x, *, group, **_):
        return self.exchange(x, group, "gather")

    def run(self, fn):
        def on_cpu(rank):
            with mx.stream(self.stream):
                return fn(rank)

        with ThreadPoolExecutor(max_workers=len(self.groups)) as executor:
            return list(executor.map(on_cpu, range(len(self.groups))))


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _model(*, moe=False, tied=False, **overrides):
    config = {
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 4,
        "vocab_size": 32,
        "full_attention_interval": 2,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 12,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "rope_parameters": {"type": "default", "partial_rotary_factor": 1.0},
        "tie_word_embeddings": tied,
        "num_experts": 4 if moe else 0,
        "num_experts_per_tok": 2 if moe else 0,
        "moe_intermediate_size": 32 if moe else 0,
        "shared_expert_intermediate_size": 32 if moe else 0,
    }
    config.update(overrides)
    cls = MoeModel if moe else Model
    model = cls(
        ModelArgs(model_type="qwen3_5_moe" if moe else "qwen3_5", text_config=config)
    )
    model.eval()
    return model


def _tp(group):
    return TensorParallelGroup(
        group, group.rank(), group.size(), tuple(range(group.size()))
    )


def _shards(model, world):
    shards = [copy.deepcopy(model) for _ in world.groups]
    world.adapters = [DefaultModelAdapter() for _ in world.groups]
    for shard, group, adapter in zip(shards, world.groups, world.adapters, strict=True):
        adapter.configure_tensor_parallel(shard, _tp(group), provider="mlx-lm")
    return shards


def _close(actual, expected):
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=2e-5, atol=2e-6
    )


def _assert_tp_startup_is_inert(monkeypatch, shards, world):
    from vllm_metal.v1.model_lifecycle import ModelLifecycle

    def unexpected_collective(*_, **__):
        pytest.fail("TP capability query entered a collective")

    monkeypatch.setattr(mx.distributed, "all_sum", unexpected_collective)
    monkeypatch.setattr(mx.distributed, "all_gather", unexpected_collective)
    monkeypatch.setattr(
        mx, "eval", lambda *_: pytest.fail("TP capability probe evaluated a forward")
    )
    monkeypatch.setattr(
        CompiledMLPBlocks,
        "install",
        lambda *_: pytest.fail("TP lifecycle attempted collective MLP compilation"),
    )
    for shard, group, adapter in zip(shards, world.groups, world.adapters, strict=True):
        assert adapter.supports_selective_logits(shard)
        runner = SimpleNamespace(
            tp=_tp(group),
            _is_pooling=False,
            vllm_config=SimpleNamespace(lora_config=None),
            _forward_model=shard,
        )
        ModelLifecycle(runner, adapter).install_decode_dispatch()


def _qwen3_model(**overrides):
    args = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "vocab_size": 33,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
    }
    return Qwen3Model(Qwen3Args(**(args | overrides)))


def test_qwen3_reuses_tp_contract_with_replicated_quantized_head(monkeypatch):
    """Qwen3 has different head fields and keeps even an untied odd vocabulary whole."""
    reference = _qwen3_model()
    nn.quantize(reference, group_size=32, bits=4)
    world = _Collectives(monkeypatch, 2)
    shards = _shards(reference, world)
    reference_cache = [KVCache() for _ in reference.layers]
    caches = [[KVCache() for _ in shard.layers] for shard in shards]
    for tokens in (mx.array([[1, 5, 3]]), mx.array([[2]])):
        expected = reference(tokens, cache=reference_cache)
        outputs = world.run(
            lambda rank, tokens=tokens: (
                world.adapters[rank]
                .target_forward(shards[rank], tokens, cache=caches[rank])
                .logits
            )
        )
        for rank, output in enumerate(outputs):
            _close(output, expected)
            contract = world.adapters[rank].tensor_parallel_model(shards[rank])
            assert contract.local_attention_dims() == (4, 2, 8)
            assert shards[rank].args.num_key_value_heads == 4
            for i, cache in enumerate(caches[rank]):
                _close(cache.keys, mx.split(reference_cache[i].keys, 2, axis=1)[rank])
    assert [entry["kind"] for entry in world.rounds.values()] == ["sum"] * 8
    hidden = mx.random.normal((1, 3, 64))
    rows = mx.array([2, 0])
    expected = DefaultModelAdapter().project_logits(
        reference, hidden, logits_indices=rows
    )
    for rank, shard in enumerate(shards):
        _close(
            world.adapters[rank].project_logits(shard, hidden, logits_indices=rows),
            expected,
        )
    _assert_tp_startup_is_inert(monkeypatch, shards, world)


def test_qwen3_rejects_zero_kv_head_split_before_mutation():
    model = _qwen3_model(num_key_value_heads=2)
    weight = model.layers[0].self_attn.q_proj.weight
    with pytest.raises(ValueError, match="num_key_value_heads"):
        tensor_parallel_model_adapter(model, _tp(_Group(0, 4))).shard()
    assert model.layers[0].self_attn.q_proj.weight is weight
    assert model.layers[0].self_attn.n_heads == 8


def test_tp_contract_is_rebound_and_cleared_for_a_new_model(monkeypatch):
    adapter = DefaultModelAdapter()
    tp = _tp(_Group(0, 2))
    old_model = _model()
    adapter.configure_tensor_parallel(old_model, tp, provider="mlx-lm")
    bound = adapter.tensor_parallel_model(old_model)
    assert bound is not None
    with pytest.raises(ValueError, match="already"):
        adapter.configure_tensor_parallel(old_model, tp, provider="mlx-lm")
    assert adapter.tensor_parallel_model(old_model) is bound
    with pytest.raises(ValueError, match="unsharded"):
        adapter.configure_tensor_parallel(old_model, None, provider="mlx-lm")
    assert adapter.tensor_parallel_model(old_model) is bound
    new_model = _qwen3_model()
    adapter.configure_tensor_parallel(new_model, tp, provider="mlx-lm")
    with pytest.raises(ValueError, match="different loaded model"):
        adapter.supports_selective_logits(old_model)
    monkeypatch.setattr(
        mx.distributed,
        "all_gather",
        lambda *a, **k: pytest.fail(
            "Qwen3 inherited the previous model's vocab gather"
        ),
    )
    hidden = mx.zeros((1, 1, 64))
    _close(adapter.project_logits(new_model, hidden), new_model.lm_head(hidden))
    fresh_model = _qwen3_model()
    adapter.configure_tensor_parallel(fresh_model, None, provider="mlx-lm")
    assert adapter.tensor_parallel_model(fresh_model) is None


@pytest.mark.parametrize(
    "size,moe,tied,kv_heads",
    [(2, False, False, 4), (4, True, False, 4), (2, False, True, 1)],
)
def test_sharded_forward_and_states_match_unsharded(
    monkeypatch, size, moe, tied, kv_heads
):
    """Exercise GQA6, GDN V/K=3, routed/shared experts and residual reductions."""
    reference = _model(
        moe=moe, tied=tied, attention_bias=True, num_key_value_heads=kv_heads
    )
    world = _Collectives(monkeypatch, size)
    shards = _shards(reference, world)
    caches = [shard.make_cache() for shard in shards]
    plans = [
        build_gdn_hybrid_plan(
            asdict(reference.language_model.args),
            2,
            (torch.float32, torch.float32),
            tp_size=size,
            local_layers=shard.layers,
        )
        for shard in shards
    ]
    reference_cache = reference.make_cache()
    for tokens in (mx.array([[1, 5, 3]]), mx.array([[2]])):
        expected = reference(tokens, cache=reference_cache)
        outputs = world.run(
            lambda rank, tokens=tokens: shards[rank](tokens, cache=caches[rank])
        )
        for rank, output in enumerate(outputs):
            _close(output, expected)
            assert plans[rank].geometry.state_shapes == tuple(
                caches[rank][0][component].shape[1:] for component in (0, 1)
            )
            _close(
                caches[rank][0][1], mx.split(reference_cache[0][1], size, axis=1)[rank]
            )
            local_kv_heads = max(1, kv_heads // size)
            first_kv_head = rank * kv_heads // size
            _close(
                caches[rank][1].keys,
                reference_cache[1].keys[
                    :, first_kv_head : first_kv_head + local_kv_heads
                ],
            )
            key_dim = reference.layers[0].linear_attn.key_dim
            conv_parts = mx.split(
                reference_cache[0][0], [key_dim, 2 * key_dim], axis=-1
            )
            _close(
                caches[rank][0][0],
                mx.concatenate(
                    [mx.split(part, size, axis=-1)[rank] for part in conv_parts],
                    axis=-1,
                ),
            )
            assert world.adapters[rank].tensor_parallel_model(
                shards[rank]
            ).local_attention_dims() == (
                24 // size,
                local_kv_heads,
                4,
            )
            assert shards[rank].language_model.args.num_key_value_heads == kv_heads
    # Four row reductions per forward; only untied heads gather vocabulary.
    assert [entry["kind"] for entry in world.rounds.values()] == (
        ["sum"] * 4 + ([] if tied else ["gather"])
    ) * 2


def _qwen4_body():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpModel
    from mlx_vlm.models.qwen4_moe.config import TextConfig

    args = TextConfig(
        hidden_size=64,
        vocab_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_parameters={"partial_rotary_factor": 1.0, "mrope_section": [6, 5, 5]},
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        hc_lowrank=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    body = Qwen4ExpModel(args)
    body.eval()
    return body


def _qwen4_shards(body, world):
    from vllm_metal.distributed.qwen4 import shard_qwen4_layers

    shards = [copy.deepcopy(body) for _ in world.groups]
    for shard, group in zip(shards, world.groups, strict=True):
        shard_qwen4_layers(shard, _tp(group))
    return shards


def test_qwen4_reduces_shared_and_routed_experts_together(monkeypatch):
    body = _qwen4_body()
    mlp = body.layers[0].mlp
    nn.quantize(mlp.switch_mlp, bits=4, group_size=32)
    nn.quantize(mlp.shared_expert, bits=8, group_size=32)
    world = _Collectives(monkeypatch, 2)
    shards = _qwen4_shards(body, world)
    x = mx.random.normal((1, 3, 64))
    for model in shards:
        local = model.layers[0].mlp
        assert local.switch_mlp.gate_proj.weight.shape[:2] == (4, 32)
        assert local.shared_expert.down_proj.scales.shape == (64, 1)
        _close(local.gate(x), mlp.gate(x))
    expected = mlp(x)
    for output in world.run(lambda rank: shards[rank].layers[0].mlp(x)):
        _close(output, expected)
    assert [r["kind"] for r in world.rounds.values()] == ["sum"]


def test_qwen4_rejects_a_bad_last_expert_before_mutation():
    from vllm_metal.distributed.qwen4 import shard_qwen4_layers

    body = _qwen4_body()
    first = body.layers[0].mlp.switch_mlp.gate_proj.weight
    body.layers[-1].mlp.shared_expert.down_proj = nn.Linear(32, 64, bias=False)
    with pytest.raises(ValueError, match="shared_expert.down_proj"):
        shard_qwen4_layers(body, _tp(_Group(0, 2)))
    assert body.layers[0].mlp.switch_mlp.gate_proj.weight is first


def test_qwen4_gdn_splits_each_conv_segment_and_reduces_once(monkeypatch):
    body = _qwen4_body()
    full = body.layers[0].linear_attn
    nn.quantize(
        full, group_size=32, bits=8, class_predicate=lambda _, m: type(m) is nn.Linear
    )
    world = _Collectives(monkeypatch, 2)
    shards = _qwen4_shards(body, world)
    x = mx.random.normal((1, 3, 64))
    parts = mx.split(full.in_proj_qkv(x), [full.key_dim, 2 * full.key_dim], axis=-1)
    kernels = mx.split(full.conv1d.weight, [full.key_dim, 2 * full.key_dim])
    for rank, shard in enumerate(shards):
        local = shard.layers[0].linear_attn
        _close(
            local.in_proj_qkv(x),
            mx.concatenate([mx.split(p, 2, axis=-1)[rank] for p in parts], axis=-1),
        )
        _close(
            local.conv1d.weight, mx.concatenate([mx.split(k, 2)[rank] for k in kernels])
        )
        _close(local.A_log, mx.split(full.A_log, 2)[rank])
        assert local.conv1d.groups == full.conv_dim // 2

    _check_paged_gdn_projection(full, shards, world)


def test_qwen4_qsa_keeps_selected_blocks_and_query_gate_pairs(monkeypatch):
    body = _qwen4_body()
    full = body.layers[1].self_attn
    nn.quantize(
        full, group_size=32, bits=8, class_predicate=lambda _, m: type(m) is nn.Linear
    )
    world = _Collectives(monkeypatch, 2)
    shards = _qwen4_shards(body, world)
    # Three complete groups exceed the tiny two-block budget.
    x = mx.random.normal((1, 12, 64))
    pos = mx.broadcast_to(mx.arange(12)[None, None], (3, 1, 12))
    selected = full.indexer.select(x, None, pos).selected_blocks
    expected = full(x, mask="causal", position_ids=pos)
    local = [model.layers[1].self_attn for model in shards]
    for rank, attn in enumerate(local):
        assert (attn.num_attention_heads, attn.num_key_value_heads) == (2, 1)
        _close(attn.q_proj(x), mx.split(full.q_proj(x), 2, axis=-1)[rank])
        np.testing.assert_array_equal(
            attn.indexer.select(x, None, pos).selected_blocks, selected
        )
    # Keep the provider's attention graph on its creating thread. Capture
    # the two contributions at the collective boundary and sum them here.
    calls = []

    def local_partial(x, *, group):
        calls.append(group)
        return x

    monkeypatch.setattr(mx.distributed, "all_sum", local_partial)
    parts = [attn(x, mask="causal", position_ids=pos) for attn in local]
    assert calls == world.groups
    _close(parts[0] + parts[1], expected)


def test_quantized_experts_and_projections_match_unsharded(monkeypatch):
    reference = _model(
        moe=True,
        hidden_size=64,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_value_heads=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    nn.quantize(reference, group_size=32, bits=4)
    world = _Collectives(monkeypatch, 2)
    shards = _shards(reference, world)
    tokens = mx.array([[1, 5, 3]])
    expected = reference(tokens)
    for output in world.run(lambda rank: shards[rank](tokens)):
        _close(output, expected)


def test_singleton_sharding_preserves_weights_and_forward():
    model = _model()
    weight = model.layers[1].self_attn.q_proj.weight
    tokens = mx.array([[1, 2]])
    expected = model(tokens)
    tensor_parallel_model_adapter(model, _tp(_Group(0, 1))).shard()
    assert model.layers[1].self_attn.q_proj.weight is weight
    _close(model(tokens), expected)


def test_safetensors_load_shards_without_evaluating_full_weights(monkeypatch, tmp_path):
    from vllm_metal.v1.model_lifecycle import LoadedGenerationModel, ModelLifecycle

    reference = _model()
    (tmp_path / "config.json").write_text(json.dumps(asdict(reference.args)))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(reference.parameters()))
    )
    runner = SimpleNamespace(tp=_tp(_Group(1, 2)))
    adapter = DefaultModelAdapter()
    lifecycle = ModelLifecycle(runner, adapter)
    with monkeypatch.context() as patch:
        patch.setattr(
            mx, "eval", lambda *_: pytest.fail("Loader evaluated full weights")
        )
        loaded = lifecycle._load_mlx_lm_text_model(str(tmp_path), lazy=False)
        lifecycle._install_generation_model(
            LoadedGenerationModel(loaded, asdict(reference.language_model.args)),
            SimpleNamespace(is_vlm=False, provider="mlx-lm"),
        )
    assert adapter.tensor_parallel_model(loaded).local_attention_dims() == (12, 2, 4)
    _close(
        loaded.layers[1].self_attn.q_proj.weight,
        mx.split(reference.layers[1].self_attn.q_proj.weight, 2)[1],
    )
    _close(
        loaded.language_model.lm_head.weight,
        mx.split(reference.language_model.lm_head.weight, 2)[1],
    )


def test_paged_gdn_projection_reduces_head_shards_once(monkeypatch):
    reference = _model()
    world = _Collectives(monkeypatch, 2)
    shards = _shards(reference, world)
    _check_paged_gdn_projection(reference.layers[0].linear_attn, shards, world)


def _check_paged_gdn_projection(inner, shards, world):
    y = mx.random.normal((1, 3, inner.num_v_heads, inner.head_v_dim))
    z = mx.random.normal(y.shape)
    expected = inner.out_proj(inner.norm(y, z).reshape(1, 3, -1))

    def project(rank):
        wrapper = GDNPagedAttentionWrapper(
            shards[rank].layers[0].linear_attn, 0, 0, None
        )
        return wrapper._project_output(
            mx.split(y, 2, axis=2)[rank],
            mx.split(z, 2, axis=2)[rank],
            SimpleNamespace(
                total_tokens=3, exact_verify_projection=False, slim_qwen4=False
            ),
        )

    for output in world.run(project):
        _close(output, expected)
    assert len(world.rounds) == 1


@pytest.mark.parametrize(
    "tied,quantized", [(False, False), (False, True), (True, False)]
)
def test_split_head_gathers_selected_rows_in_vocab_order(monkeypatch, tied, quantized):
    reference = _model(tied=tied, vocab_size=33 if tied else 32, hidden_size=128)
    if quantized:
        # Match the target's affine 4-bit/gs64 head, with two scale groups.
        reference.language_model.lm_head = nn.QuantizedLinear.from_linear(
            reference.language_model.lm_head, group_size=64, bits=4, mode="affine"
        )
    world = _Collectives(monkeypatch, 2)
    shards = _shards(reference, world)
    if not tied:
        for rank, shard in enumerate(shards):
            for name, parameter in tree_flatten(
                reference.language_model.lm_head.parameters()
            ):
                actual = dict(tree_flatten(shard.language_model.lm_head.parameters()))[
                    name
                ]
                np.testing.assert_array_equal(
                    np.asarray(actual), np.asarray(mx.split(parameter, 2, axis=0)[rank])
                )
    adapter = DefaultModelAdapter()
    hidden = mx.random.normal((1, 3, 128))
    rows = mx.array([2, 0])
    expected = adapter.project_logits(reference, hidden, logits_indices=rows)
    outputs = world.run(
        lambda rank: world.adapters[rank].project_logits(
            shards[rank], hidden, logits_indices=rows
        )
    )
    for output in outputs:
        _close(output, expected)
    assert len(world.rounds) == (0 if tied else 1)

    # Exercise both entry points, including hidden-state collection and the
    # no-cache profiling path. Each peer must run the same collective sequence.
    tokens = mx.array([[1, 5, 3]])
    expected_full = reference(tokens)
    for indices in (None, rows):
        start = len(world.rounds)
        outputs = world.run(
            lambda rank, indices=indices: world.adapters[rank].target_forward(
                shards[rank],
                tokens,
                logits_indices=indices,
                collect_hidden_states=indices is not None,
            )
        )
        expected = (
            expected_full
            if indices is None
            else mx.take(expected_full, indices, axis=1)
        )
        for output in outputs:
            _close(output.logits, expected)
            if indices is not None:
                assert output.hidden_states.shape == (3, 128)
        # Two blocks each reduce attention and MLP outputs; untied heads gather.
        assert len(world.rounds) - start == (4 if tied else 5)
        assert len({group.step for group in world.groups}) == 1

    _assert_tp_startup_is_inert(monkeypatch, shards, world)


@pytest.mark.parametrize(
    "config,field",
    [
        ({"num_attention_heads": 6}, "num_attention_heads"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
        ({"linear_num_key_heads": 2}, "linear_num_key_heads"),
        ({"vocab_size": 31}, "vocab_size"),
        ({"intermediate_size": 30}, "intermediate_size"),
        (
            {"moe": True, "shared_expert_intermediate_size": 30},
            "shared_expert_intermediate_size",
        ),
    ],
)
def test_admission_rejects_before_sharding(config, field):
    model = _model(**config)
    head = model.language_model.lm_head
    with pytest.raises(ValueError, match=field):
        tensor_parallel_model_adapter(model, _tp(_Group(0, 4))).shard()
    assert model.language_model.lm_head is head
    assert model.layers[0].linear_attn.sharding_group is None


def test_inconsistent_loaded_attention_heads_fail_before_sharding():
    model = _model()
    head = model.language_model.lm_head
    model.layers[1].self_attn.num_attention_heads -= 2
    with pytest.raises(ValueError, match="SDPA"):
        DefaultModelAdapter().configure_tensor_parallel(
            model, _tp(_Group(0, 2)), provider="mlx-lm"
        )
    assert model.language_model.lm_head is head
    assert model.layers[0].linear_attn.sharding_group is None


def test_admission_rejects_quantization_group_split():
    model = _model(intermediate_size=64)
    # The down projection has two groups: TP=4 would split a scale group.
    model.layers[0].mlp.down_proj = nn.QuantizedLinear.from_linear(
        model.layers[0].mlp.down_proj, group_size=32, bits=4
    )
    with pytest.raises(ValueError, match="down_proj.scales"):
        tensor_parallel_model_adapter(model, _tp(_Group(0, 4))).shard()
    assert model.layers[0].linear_attn.sharding_group is None


def test_tp_mixed_affine_checks_local_weight_and_group_alignment():
    def projection(bits, groups):
        def tensor(width):
            return SimpleNamespace(shape=(2, 8, width))

        return SimpleNamespace(
            mode="affine",
            group_size=32,
            bits=bits,
            weight=tensor(bits * groups),
            scales=tensor(groups),
            biases=tensor(groups),
        )

    expert = projection(4, 4)
    model = SimpleNamespace(
        named_modules=lambda: [
            ("switch_mlp.down_proj", expert),
            ("self_attn.o_proj", projection(8, 2)),
            ("lm_head", projection(6, 1)),
        ]
    )
    validate_tp_quantization(model, 2)
    # Still divisible by two, but the scale groups no longer cover the input.
    expert.scales.shape = expert.biases.shape = (2, 8, 2)
    with pytest.raises(ValueError, match="down_proj.*affine groups"):
        validate_tp_quantization(model, 2)


def test_admission_rejects_mismatched_identity_and_double_sharding():
    model = _model()
    group = _Group(0, 2)
    with pytest.raises(ValueError, match="identity"):
        tensor_parallel_model_adapter(
            model, TensorParallelGroup(group, 1, 2, (0, 1))
        ).shard()
    tensor_parallel_model_adapter(model, _tp(group)).shard()
    with pytest.raises(ValueError, match="already"):
        tensor_parallel_model_adapter(model, _tp(group)).shard()


def test_admission_rejects_activation_quantization_before_sharding():
    model = _model()
    model.layers[1].self_attn.q_proj = nn.QQLinear(32, 192)
    with pytest.raises(NotImplementedError, match="QQLinear"):
        tensor_parallel_model_adapter(model, _tp(_Group(0, 2))).shard()
    assert model.layers[0].linear_attn.sharding_group is None


def test_non_affine_quantization_paths_reads_layer_overrides():
    assert (
        non_affine_quantization_paths({"mode": "affine", "bits": 4, "group_size": 64})
        == ()
    )
    assert non_affine_quantization_paths({"mode": "mxfp4"}) == ("quantization.mode",)
    assert non_affine_quantization_paths(
        {
            "mode": "affine",
            "bits": 4,
            "group_size": 64,
            "lm_head": MappingProxyType({"mode": "mxfp4", "bits": 4, "group_size": 32}),
        }
    ) == ("lm_head",)


@pytest.mark.parametrize("site", ["q_proj", "lm_head"])
def test_admission_rejects_non_affine_layer_before_sharding(site):
    model = _model()
    head = model.language_model.lm_head
    if site == "q_proj":
        model.layers[1].self_attn.q_proj = nn.QuantizedLinear.from_linear(
            model.layers[1].self_attn.q_proj, group_size=32, bits=4, mode="mxfp4"
        )
    else:
        model.language_model.lm_head = nn.QuantizedLinear.from_linear(
            model.language_model.lm_head, group_size=32, bits=4, mode="mxfp4"
        )
    with pytest.raises(NotImplementedError, match="affine quantized modules"):
        tensor_parallel_model_adapter(model, _tp(_Group(0, 2))).shard()
    assert model.layers[0].linear_attn.sharding_group is None
    if site == "q_proj":
        assert model.language_model.lm_head is head
