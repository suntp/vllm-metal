# SPDX-License-Identifier: Apache-2.0
"""Qwen4 layer parity across scheduler cache allocation and reuse."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.language import (
    LanguageModel,
    QSAKVCache,
    Qwen4ExpAttention,
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedDeltaNet,
    Qwen4ExpModel,
)
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.request import Request

from tests.stub_runner import (
    initialize_hybrid_runtime,
    make_gdn_hybrid_plan,
    make_state_cache,
    make_stub_runner,
)
from vllm_metal.attention.caches.qsa import QSAMRoPE, QSAPageView, QSARawVerifyTail
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    get_context,
    prepare_grouped,
    set_context,
)
from vllm_metal.attention.impls import qsa, qsa_selection
from vllm_metal.attention.impls.gdn_spec import apply_spec_decode_acceptance
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper, _GDNForwardState
from vllm_metal.attention.impls.qsa_prefill import try_grouped_qsa_prefill
from vllm_metal.attention.impls.qwen4_prefill import (
    _PackedProjection,
    _PrefillLinear,
    _project_narrow_prefill,
    install_qwen4_prefill,
    needs_sparse_tail_padding,
    project_prefill_tile,
)
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.model_adapter import DefaultModelAdapter
from vllm_metal.v1.qwen4_mtp import forward_qwen4_mtp_head
from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer


def _tiny_qwen4_config() -> TextConfig:
    return TextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        indexer_head_dim=64,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [6, 5, 5]},
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        vocab_size=64,
        hc_count=4,
        hc_lowrank=8,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        heads_per_ngram=1,
        ngram_vocab_size_base=19,
        split_ngram_parts=1,
        eos_token_id=2,
    )


@pytest.mark.parametrize("kind", ["QSA", "GDN"])
def test_decode_input_bank_preserves_linears_and_shares_each_row(monkeypatch, kind):
    from vllm_metal.attention.impls import qwen4_decode_input as bank

    cfg = TextConfig(indexer_head_dim=128, output_gate_type="sigmoid")
    if kind == "QSA":
        inner = Qwen4ExpAttention(cfg)
        targets = [(inner, name) for name in ("q_proj", "k_proj", "v_proj")]
        targets.append((inner.indexer, "index_qk_proj"))
        check = bank._qsa
    else:
        inner = Qwen4ExpGatedDeltaNet(cfg)
        targets = [(inner, f"in_proj_{name}") for name in ("qkv", "z", "a", "b")]
        check = bank._gdn
    monkeypatch.setattr(check, "ready", {})
    rng = np.random.default_rng(34)
    linears = []
    for module, name in targets:
        # Sample packed rows directly, avoiding a full FP32 quantization.
        rows, width = module[name].weight.shape
        linear = nn.QuantizedLinear(64, 8, bias=False, bits=8, group_size=64)
        linear.weight = mx.array(
            rng.integers(2**32, size=(rows, width // 4), dtype=np.uint32)
        )
        linear.scales = mx.random.uniform(0, 0.001, (rows, width // 64), mx.bfloat16)
        linear.biases = mx.random.uniform(-0.1, 0, linear.scales.shape, mx.bfloat16)
        if name in ("in_proj_qkv", "in_proj_z"):
            module[name] = _PackedProjection(linear)
        elif name in ("k_proj", "v_proj", "index_qk_proj"):
            module[name] = _PrefillLinear(linear)
        else:
            module[name] = linear
        linears.append(linear)
    inner.eval()
    x = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
    pair = mx.concatenate([x, -x], axis=1)
    flag = f"VLLM_METAL_QWEN4_{kind}_DECODE_INPUT_BANK"
    monkeypatch.setenv(flag, "0")
    assert bank.try_input_bank(inner, x) is None
    monkeypatch.setenv(flag, "1")
    assert not bank.supports_decode_input(inner, pair)
    assert not bank.supports_decode_input(inner, x.astype(mx.float16))
    linears[-1].bits = 4
    assert bank.try_input_bank(inner, x) is None
    linears[-1].bits = 8
    expected = [linear(x) for linear in linears]
    expected_pair = [linear(pair) for linear in linears]
    mx.eval(*expected, *expected_pair)

    # The bank itself uses only native MLX operations and can run on CPU.
    result = bank.try_input_bank(inner, x)
    assert result is not None and check.ready[1]
    for got, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(got.view(mx.uint16), want.view(mx.uint16))
    packed = inner._decode_input_bank
    for name, array in zip(("weight", "scales", "biases"), packed.arrays, strict=True):
        storage = np.asarray(array.view(mx.uint16))
        row = 0
        for linear in linears:
            part = np.asarray(linear[name].view(mx.uint16))
            assert part.ctypes.data == storage[row:].ctypes.data
            row += part.shape[0]
        assert row == storage.shape[0]
    for linear, want in zip(linears, expected_pair, strict=True):
        np.testing.assert_array_equal(
            linear(pair).view(mx.uint16), want.view(mx.uint16)
        )
    assert bank.try_input_bank(inner, x) is not None
    assert inner._decode_input_bank is packed
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        for width in (2, 3):
            window = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
            for _ in range(2):
                got_rows = bank.try_input_bank(inner, window)
                assert got_rows is not None and check.ready[width]
                for layer, actual in zip(linears, got_rows, strict=True):
                    reference = mx.concatenate(
                        [layer(row) for row in mx.split(window, width, axis=1)], axis=1
                    )
                    np.testing.assert_array_equal(
                        actual.view(mx.uint16), reference.view(mx.uint16)
                    )
        assert inner._decode_input_bank is packed
    if kind == "GDN":
        # Verification metadata changes module attributes, not the weights.
        object.__setattr__(linears[0], "_qwen4_verify_binding", object())
        assert bank.gdn_prefill_bank(inner) is packed
    linears[-1].scales = mx.zeros_like(linears[-1].scales)
    if kind == "GDN":
        assert bank.gdn_prefill_bank(inner) is None
    assert bank.try_input_bank(inner, x) is None


def test_qwen4_mtp_target_capture_leaves_target_logits_unchanged() -> None:
    mx.random.seed(49)
    cfg = _tiny_qwen4_config()
    model = LanguageModel(cfg)
    model.eval()
    ids = mx.array([[7, 8, 9, 10]])
    expected = model(
        ids,
        cache=model.make_cache(),
        return_hidden=True,
        position_ids=mx.arange(4)[None],
    )
    adapter = DefaultModelAdapter()
    indices = mx.array([1, 3], dtype=mx.int32)
    actual = adapter.target_forward(
        model, ids, collect_hidden_states=True, logits_indices=indices
    )
    hidden = expected.hidden_states[0]
    assert hidden.shape == (1, 4, cfg.hc_count * cfg.hidden_size)
    np.testing.assert_array_equal(actual.hidden_states, hidden[0])
    np.testing.assert_allclose(
        actual.logits, expected.logits[:, indices], atol=1e-6, rtol=1e-6
    )


def test_qwen4_mtp_head_uses_each_requests_position_and_cache() -> None:
    mx.random.seed(83)
    cfg = _tiny_qwen4_config()
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=cfg))
    head.eval()
    head._next_position = 77
    ids = mx.array([[5, 7, 9, 11, 13]])
    emb = mx.random.normal((1, ids.size, cfg.hidden_size))
    hc = mx.random.normal((1, ids.size, cfg.hc_count * cfg.hidden_size))
    serial = head.make_cache()
    expected, expected_hc = forward_qwen4_mtp_head(head, emb, hc, ids, serial, 0)
    split = head.make_cache()
    forward_qwen4_mtp_head(head, emb[:, :4], hc[:, :4], ids[:, :4], split, 0)
    other = head.make_cache()
    forward_qwen4_mtp_head(head, emb[:, :1], hc[:, :1], ids[:, :1], other, 191)
    last, last_hc = forward_qwen4_mtp_head(
        head, emb[:, 4:], hc[:, 4:], ids[:, 4:], split, 4
    )
    np.testing.assert_allclose(last, expected[:, -1:], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(last_hc, expected_hc[:, -1:], atol=1e-5, rtol=1e-5)
    assert split[0].offset == 5 and other[0].offset == 1
    assert head._next_position == 77


def test_qwen4_mtp_draft_budget_includes_raw_and_pooled_indices() -> None:
    cfg = _tiny_qwen4_config()
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=cfg))
    head._input_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    proposer = Qwen4MTPProposer(drafter=head, controller=Mock())
    proposer._kv_bytes_per_token()
    kv, raw, pooled, ratio = proposer._qsa_bytes
    state = proposer._state_at("a", 0, prefill=False)
    (cache,) = state.cache
    h = mx.zeros((ratio, cfg.hc_count * cfg.hidden_size))
    tokens = list(range(ratio))
    cost = cache.step * kv + ratio * raw + pooled
    proposer.cache_budget.limit_bytes = cost - 1
    assert proposer._forward(state, tokens, h) is None
    assert cache.offset == 0 and proposer.cache_budget.used_bytes == 0

    proposer.cache_budget.limit_bytes = cost
    result = proposer._forward(state, tokens, h)
    assert result is not None and state.next_position == ratio
    mx.eval(result, cache.state)
    assert proposer.cache_budget.used_bytes == cache.nbytes == cost
    proposer.cache_budget.limit_bytes = 4 * cache.step * (kv + raw + pooled)
    remaining = cache.step - ratio
    assert (
        proposer._forward(state, [1] * remaining, mx.zeros((remaining, h.shape[-1])))
        is not None
    )
    assert cache.offset == cache.step
    assert proposer._forward(state, [2], h[:1]) is not None
    assert cache.offset == cache.step + 1
    assert proposer.cache_budget.used_bytes == cache.nbytes
    proposer.release_requests({"a"})
    assert proposer.cache_budget.used_bytes == 0


def test_narrow_prefill_preserves_rows_across_a_partial_tile() -> None:
    # One channel suffices to catch leaked padding and changes to row order.
    rows = mx.arange(2049).reshape(1, -1, 1)
    project = Mock(side_effect=lambda x: x + 1)
    actual = _project_narrow_prefill(project, rows)
    assert [c.args[0].shape[1] for c in project.call_args_list] == [2048, 1025]
    np.testing.assert_array_equal(actual, rows + 1)


def test_qwen4_hc_prefill_keeps_low_bits_at_split_boundary() -> None:
    # Direct K reduction cancels the two large terms before adding the last
    # channel. In a split projection the second half loses that channel.
    if not mx.metal.is_available() or not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    bank = nn.QuantizedLinear(8192, 256, bias=False, group_size=64, bits=8)
    bank.weight = mx.zeros_like(bank.weight)
    bank.scales = mx.ones(bank.scales.shape, mx.bfloat16)
    bank.biases = mx.ones_like(bank.scales)
    bank.eval()
    values = np.zeros(8192, dtype=np.float32)
    values[[0, 4096, -1]] = [2048, -2048, 2**-15]
    row = mx.array(values, mx.bfloat16)
    # One full span between two one-row tails. Only the full span should
    # switch to the single-pass reduction used by a longer prompt.
    n = 1025
    x = mx.broadcast_to(row, (1, n + 2, row.size))
    set_context(
        PagedAttentionContext(
            slot_mapping=[], offsets=[0, 0, 0], cu_seqlens=[0, 1, n + 1, n + 2]
        )
    )
    try:
        y = _project_narrow_prefill(bank, x)
        assert y.shape == (1, n + 2, 256)
        assert mx.all(y[:, 1:-1] == 2**-15).item()
        assert mx.all(y[:, :: n + 1] == 0).item()
    finally:
        clear_context()


def test_sparse_tail_uses_the_same_projection_for_a_tile_and_its_fragments() -> None:
    for budget in (900, 2048):
        assert not needs_sparse_tail_padding(1, budget - 1, budget)
        assert not needs_sparse_tail_padding(0, budget, budget)
        for rows in (1, 31, 32, 33, 48, 63, 64):
            assert needs_sparse_tail_padding(rows, budget, budget)
        assert not needs_sparse_tail_padding(65, budget + 1, budget)


def test_qsa_tail_projects_only_real_rows_when_tile_matches_packed_length() -> None:
    # A leading decode and two prefill segments pack to exactly one tile.
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[8192, 8191, 0],
        cu_seqlens=[0, 1, 2, 64],
        num_decode_tokens=1,
        num_decode_requests=1,
    )
    with mx.stream(mx.cpu):
        x = mx.array([[[3.0, 7.0]]])
        linear = nn.Linear(2, 2, bias=False)
        linear.weight = mx.eye(2)
        set_context(ctx)
        try:
            with patch.object(mx, "gather_mm", wraps=mx.gather_mm) as gather:
                q, k = project_prefill_tile(x, linear, _PrefillLinear(linear))
            assert gather.call_args.args[0].shape[1] == 64
            np.testing.assert_array_equal(q, x)
            np.testing.assert_array_equal(k, x)

            # A separate one-row suffix must use the same matrix path.
            ctx.cu_seqlens = [0, 1, 2]
            ctx.offsets = [8192, 8191]
            project = Mock(side_effect=lambda rows: rows)
            packed = _PackedProjection(project)
            object.__setattr__(packed, "_sparse_budget", 8191)
            pair = mx.concatenate([x, x + 1], axis=1).astype(mx.bfloat16)
            y = packed(pair)
            sizes = [call.args[0].shape[1] for call in project.call_args_list]
            assert sorted(sizes) == [1, 64]
            # Earlier hits remain dense even if their offset is positive.
            ctx.offsets[-1] -= 1
            project.reset_mock()
            packed(pair)
            assert [call.args[0].shape[1] for call in project.call_args_list] == [1, 1]
            np.testing.assert_array_equal(y.view(mx.uint16), pair.view(mx.uint16))
        finally:
            clear_context()


def test_qwen4_prefill_q8_preserves_gathered_reduction_at_split_boundary():
    from vllm_metal.attention.impls.qwen4_prefill import _project_matrix

    if not mx.metal.is_available() or not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    linear = nn.Linear(128, 512, bias=False)
    linear.set_dtype(mx.bfloat16)
    bank = linear.to_quantized(group_size=64, bits=8)
    bank.eval()
    x = mx.random.normal((1, 1025, 128), dtype=mx.bfloat16, key=mx.random.key(7))
    expected = mx.gather_qmm(
        x,
        bank.weight[None],
        bank.scales[None],
        bank.biases[None],
        rhs_indices=mx.zeros((1,), mx.uint32),
        transpose=True,
        group_size=64,
        bits=8,
    )
    with patch.object(mx, "gather_qmm", wraps=mx.gather_qmm) as gather:
        short = _project_matrix(bank, x[:, :1024])
        gather.assert_called_once()
        gather.reset_mock()
        full = _project_matrix(bank, x)
        gather.assert_not_called()
    np.testing.assert_array_equal(
        short.view(mx.uint16), expected[:, :1024].view(mx.uint16)
    )
    np.testing.assert_array_equal(full.view(mx.uint16), expected.view(mx.uint16))


def test_qwen4_prefill_keeps_tail_rows_on_matrix_kernels() -> None:
    model = Qwen4ExpModel(replace(_tiny_qwen4_config(), num_experts=16))
    layer = model.layers[0]
    hc = layer.attn_hyper_connection
    hc.input_mix_weight_down = hc.input_mix_weight_down.to_quantized(group_size=32)
    mlp = layer.mlp
    nn.quantize(mlp.switch_mlp, group_size=32)
    model.eval()
    # One route short of both the 64-route sort and four routes per expert.
    x = mx.ones((1, 63, 32))
    choices = (mx.arange(63) % 16).reshape(1, 63, 1)

    # The stock 63-route call selects a vector reduction. Use a full
    # sorted matrix as the independent reference for prompt rows only.
    def reference(first):
        inputs = mx.concatenate([x[:, first:], x[:, : first + 1]], axis=1)
        routes = mx.concatenate([choices[:, first:], choices[:, : first + 1]], axis=1)
        return mlp.switch_mlp(inputs, routes)[:, : 63 - first]

    expected = reference(0)
    mixed_expected = mx.concatenate(
        [mlp.switch_mlp(x[:, :1], choices[:, :1]), reference(1)], axis=1
    )
    install_qwen4_prefill(model)
    gate = mlp.gate
    install_qwen4_prefill(model)
    assert mlp.gate is gate
    ctx = PagedAttentionContext(slot_mapping=[], offsets=[0])
    set_context(ctx)
    try:
        with (
            patch.object(mx, "gather_mm", wraps=mx.gather_mm) as mm,
            patch.object(mx, "gather_qmm", wraps=mx.gather_qmm) as qmm,
        ):
            mlp.gate(x)
            hc.input_mix_weight_down(mx.tile(x, (1, 1, 4)))
            mm.assert_called_once()
            qmm.assert_called_once()
            result = mlp.switch_mlp(x, choices)
            assert qmm.call_args.kwargs["rhs_indices"].size == 64
            ctx.offsets = [63, 0]
            ctx.cu_seqlens = [0, 1, 63]
            ctx.num_decode_requests = ctx.num_decode_tokens = 1
            mixed = mlp.switch_mlp(x, choices)
            mlp.gate(x)
            assert mm.call_args.args[0].shape[1] == 62
            np.testing.assert_allclose(mixed, mixed_expected, atol=1e-4, rtol=1e-4)

            ctx.offsets = [63, 63]
            ctx.cu_seqlens = [0, 1, 2]
            ctx.num_decode_requests = ctx.num_decode_tokens = 2
            mm.reset_mock()
            mlp.gate(x[:, :2])
            mm.assert_not_called()
        np.testing.assert_allclose(result, expected, atol=1e-4, rtol=1e-4)
    finally:
        clear_context()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
def test_qwen4_segmented_experts_preserve_quantized_topk_sum(monkeypatch) -> None:
    from mlx_vlm.models.switch_layers import SwitchGLU

    from vllm_metal.attention.impls import qwen4_moe as moe
    from vllm_metal.metal import get_ops

    if not get_ops().nax_supported():
        pytest.skip("Requires Metal tensor units")
    monkeypatch.setattr(moe, "_ready", None)
    mx.random.seed(123)
    experts = SwitchGLU(2048, 512, 10)
    experts.set_dtype(mx.bfloat16)
    nn.quantize(experts, group_size=64, bits=4)
    experts.eval()
    # Force the segmented path without growing the test to a full prompt.
    monkeypatch.setattr(moe, "REGISTER_TOKEN_LIMIT", 0)
    # Experts 1–7 cross both the 96- and 128-row tile boundaries. Expert 9
    # is empty. Reverse the top-k order to exercise the inverse permutation.
    x = mx.random.normal((1, 129, 2048), dtype=mx.bfloat16)
    indices = mx.arange(7, -1, -1) + mx.arange(129)[None, :, None] % 2
    scores = mx.softmax(mx.random.normal(indices.shape, dtype=mx.bfloat16), axis=-1)
    reference = (experts(x, indices) * scores[..., None]).sum(axis=-2)
    actual = moe.try_fused_experts(experts, x, indices, scores)
    assert actual is not None
    np.testing.assert_array_equal(actual.view(mx.uint16), reference.view(mx.uint16))


def test_qwen4_final_moe_crops_only_the_marked_layer(monkeypatch) -> None:
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

    from vllm_metal.attention.impls.qwen4_prefill import _FinalPrefillMoE

    model = Qwen4ExpModel(_tiny_qwen4_config())
    model.eval()
    model.set_dtype(mx.bfloat16)
    first, last = model.layers
    original = last.mlp
    install_qwen4_prefill(model)
    assert type(last.mlp) is Qwen4ExpSparseMoeBlock
    # Exercise installation with checkpoint metadata, keeping the toy weights.
    with monkeypatch.context() as metadata:
        metadata.setattr(original, "num_experts", 256)
        metadata.setattr(original, "top_k", 8)
        metadata.setattr(last.attn_hyper_connection, "hidden_size", 2048)
        install_qwen4_prefill(model)
        install_qwen4_prefill(model)
    assert last.mlp is original and type(last.mlp) is _FinalPrefillMoE
    assert (
        type(first.mlp) is Qwen4ExpSparseMoeBlock
        and last.self_attn._sampled_prefill_tail
    )
    x = mx.broadcast_to(mx.arange(8, dtype=mx.bfloat16).reshape(1, 8, 1), (1, 8, 32))
    ctx = PagedAttentionContext(slot_mapping=[], offsets=[0], cu_seqlens=[0, 8])
    set_context(ctx)
    try:
        stock = Qwen4ExpSparseMoeBlock.__call__
        with patch.object(
            Qwen4ExpSparseMoeBlock, "__call__", autospec=True, side_effect=stock
        ) as call:
            full = last.mlp(x)
            ctx.qwen4_final_tail_rows = 4
            tail = last.mlp(x)
        assert [c.args[1].shape[1] for c in call.call_args_list] == [8, 4]
        np.testing.assert_array_equal(
            call.call_args.args[1].view(mx.uint16), x[:, -4:].view(mx.uint16)
        )
        assert tail.shape == full.shape
        np.testing.assert_array_equal(tail[:, :-4].astype(mx.float32), 0)
        np.testing.assert_array_equal(
            tail[:, -4:].view(mx.uint16), full[:, -4:].view(mx.uint16)
        )
    finally:
        clear_context()


def test_qwen4_final_qsa_tail_preserves_partial_compression_and_kv() -> None:
    mx.random.seed(71)
    config = _tiny_qwen4_config()
    plan = build_hybrid_runtime_plan(
        asdict(config), config.num_hidden_layers, (torch.bfloat16, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.bfloat16)
    cache_config = initialize_hybrid_runtime(
        runtime, 32, block_size=16, head_dim=config.head_dim
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=4096,
        scheduler_block_size=4096,
        hash_block_size=4096,
        enable_caching=False,
    )
    model = Qwen4ExpModel(config)
    model.eval()
    model.set_dtype(mx.bfloat16)
    runtime.patch_model(model)
    attention = model.layers[-1].self_attn
    bank = attention._layer_cache
    hidden = mx.random.normal(
        (1, 25, config.hidden_size), key=mx.random.key(71)
    ).astype(mx.bfloat16)

    def run(request_id: str, tail_rows: int, marked: bool):
        object.__setattr__(attention._inner, "_sampled_prefill_tail", marked)
        block_sizes = runtime.kv_group_block_sizes()
        request = Request(
            request_id, list(range(25)), SamplingParams(max_tokens=1), None
        )
        snapshots = []
        with patch.object(
            qsa, "try_grouped_qsa_prefill", wraps=qsa.try_grouped_qsa_prefill
        ) as sparse:
            # Each chunk ends inside a compression group. Both the carried key
            # from position 12 and the new unfinished group must survive.
            for past, end in ((0, 13), (13, 25)):
                request.num_computed_tokens = past
                assert manager.allocate_slots(request, end - past) is not None
                ids = manager.get_block_ids(request_id)
                tables = [ids[i] for i in runtime.kv_scheduler_group_indices()]
                prepare_grouped(
                    [],
                    [(tables, end - past, past)],
                    block_sizes,
                    slotless_groups=runtime.slotless_kv_groups,
                )
                try:
                    ctx = get_context()
                    assert ctx is not None
                    ctx.qwen4_final_tail_rows = tail_rows
                    result = attention(hidden[:, past:end])
                    assert result.shape == (1, end - past, config.hidden_size)
                    writes = [result]
                    runtime.extend_forward_eval_outputs(writes)
                    mx.eval(*writes)
                    raw = bank.raw_keys.read_prefix(
                        tables[bank.raw_keys.group_index], end % 4
                    )
                    indexer = attention._inner.indexer
                    projected = indexer.index_qk_proj(hidden[:, past:end]).reshape(
                        end - past, indexer.n_heads + 1, indexer.head_dim
                    )
                    expected_raw = projected[-(end % 4) :, -1]
                    np.testing.assert_array_equal(
                        raw.view(mx.uint16),
                        expected_raw.view(mx.uint16),
                        err_msg="raw keys",
                    )
                    buffers = [result[:, -4:], raw]
                    for cache, length in (
                        (bank.kv, end),
                        (bank.compressed_keys, end // 4),
                    ):
                        buffers.append(
                            cache.read_prefix(tables[cache.group_index], length)
                        )
                    mx.eval(*buffers)
                    snapshots.append([np.array(x.view(mx.uint16)) for x in buffers])
                finally:
                    clear_context()
        return [call.args[0].shape[2] for call in sparse.call_args_list], snapshots

    full_rows, expected = run("full", 0, True)
    tail_rows, cropped = run("tail", 4, True)
    unmarked_rows, _ = run("unmarked", 4, False)
    assert full_rows == unmarked_rows == [5, 12]
    assert tail_rows == [4, 4]
    for left, right in zip(expected, cropped, strict=True):
        for name, ref, got in zip(
            ("last rows", "raw keys", "KV", "compressed keys"), left, right, strict=True
        ):
            np.testing.assert_array_equal(got, ref, err_msg=name)


def test_qwen4_state_survives_interleaved_chunks_and_resets_on_slot_reuse() -> None:
    mx.random.seed(0)
    config = _tiny_qwen4_config()
    layer = Qwen4ExpDecoderLayer(config, 0)
    layer.eval()
    plan = build_hybrid_runtime_plan(
        asdict(config), config.num_hidden_layers, (torch.float32, torch.float32)
    )
    generated_token = 23
    inputs = {
        "a": [5, 3, 4, 2, 8, 9, 14, 16, 18, 19, 21, 22, generated_token],
        "b": [7, 5, 10, 14, 20, 11],
        "c": [13, 5, 7, 11, 17],
        "d": [6, 8, 10, 12, 20],
    }
    prompts = {**inputs, "a": inputs["a"][:-1]}
    params = SamplingParams(max_tokens=1)
    requests = {
        name: Request(name, tokens, params, None) for name, tokens in prompts.items()
    }
    runner = make_stub_runner(
        _request_states={
            name: SimpleNamespace(token_ids=tokens.copy())
            for name, tokens in prompts.items()
        }
    )
    hidden = {
        name: mx.random.normal((1, len(tokens), config.hc_count * config.hidden_size))
        for name, tokens in inputs.items()
    }
    expected = {
        name: layer(
            hidden[name],
            mx.array([tokens], dtype=mx.int32),
            None,
            ArraysCache(4),
            None,
        )
        for name, tokens in inputs.items()
    }
    mx.eval(*expected.values())

    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=replace(plan, qsa_indexer=None), dtype=mx.float32
    )
    # Two live requests occupy one block each in the attention, GDN and PLE
    # groups. With the null block reserved, C must reuse the blocks A frees.
    cache_config = initialize_hybrid_runtime(runtime, 7, block_size=16, head_dim=32)
    # With prefix caching disabled, vLLM uses the LCM of the group sizes
    # (16 for attention and 4096 for the state groups) for both granularities.
    max_model_len = 4096
    scheduler_cache = KVCacheManager(
        cache_config,
        max_model_len=max_model_len,
        scheduler_block_size=max_model_len,
        hash_block_size=max_model_len,
        enable_caching=False,
    )
    assert runtime.patch_state_layers(SimpleNamespace(layers=[layer])) == 2
    state_groups = runtime.state_scheduler_group_indices()
    assert len(state_groups) == 2

    def step(*chunks: tuple[str, int], decode: bool = False) -> list[mx.array]:
        req_ids = []
        tables = []
        positions = []
        boundaries = [0]
        token_ids = []
        hidden_rows = []
        for name, count in chunks:
            request = requests[name]
            start = request.num_computed_tokens
            end = start + count
            assert scheduler_cache.allocate_slots(request, count) is not None
            blocks = scheduler_cache.get_block_ids(name)
            tables.append([blocks[i] for i in state_groups])
            req_ids.append(name)
            positions.append((start, count))
            boundaries.append(boundaries[-1] + count)
            token_ids.extend(inputs[name][start:end])
            hidden_rows.append(hidden[name][:, start:end])
            request.num_computed_tokens = end

        ctx = PagedAttentionContext(
            slot_mapping=[],
            cu_seqlens=boundaries,
            num_decode_requests=len(req_ids) if decode else 0,
            num_decode_tokens=len(token_ids) if decode else 0,
            ngram_context=runner._prepare_ngram_context(
                req_ids, positions, runtime.ngram_context_len
            ),
        )
        set_context(ctx)
        try:
            runtime.populate_step_context(
                req_ids=req_ids,
                ctx=ctx,
                state_block_ids=tables,
                step_positions=positions,
            )
            output = layer(
                mx.concatenate(hidden_rows, axis=1),
                mx.array([token_ids], dtype=mx.int32),
                None,
                None,
                None,
            )
            outputs_to_eval = [output]
            runtime.extend_forward_eval_outputs(outputs_to_eval)
            mx.eval(*outputs_to_eval)
        finally:
            clear_context()
        return mx.split(output, boundaries[1:-1], axis=1)

    (a_first,) = step(("a", 5))
    (b_first,) = step(("b", 3))
    b_last, a_last = step(("b", 3), ("a", 7))
    requests["a"].append_output_token_ids(generated_token)
    runner._request_states["a"].token_ids.append(generated_token)
    (a_decode,) = step(("a", 1), decode=True)
    np.testing.assert_allclose(
        mx.concatenate([a_first, a_last, a_decode], axis=1),
        expected["a"],
        atol=2e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        mx.concatenate([b_first, b_last], axis=1), expected["b"], atol=2e-5, rtol=1e-5
    )

    def finish(name: str) -> tuple[list[int], ...]:
        blocks = scheduler_cache.get_block_ids(name)
        scheduler_cache.free(requests[name])
        runtime.release_requests({name})
        runtime.materialize_pending_state()
        return blocks

    released = finish("a")
    # Freed blocks can move between groups. With B still live, the two
    # admissions exercise reuse of both of A's original state slots.
    reused_state_groups = set()
    for name in ("c", "d"):
        (output,) = step((name, len(inputs[name])))
        np.testing.assert_allclose(output, expected[name], atol=2e-5, rtol=1e-5)
        blocks = finish(name)
        reused_state_groups.update(
            group for group in state_groups if blocks[group] == released[group]
        )
    assert reused_state_groups == set(state_groups)


def _qwen4_gdn_cache(inner, dtype):
    return make_state_cache(
        num_layers=1,
        max_seqs=5,
        conv_kernel_dim=inner.conv_kernel_size,
        conv_dim=inner.conv_dim,
        num_v_heads=inner.num_v_heads,
        value_head_dim=inner.head_v_dim,
        key_head_dim=inner.head_k_dim,
        dtype=dtype,
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels required")
def test_qwen4_mixed_verify_gdn_state_matches_individual_decode():
    inner = Qwen4ExpGatedDeltaNet(_tiny_qwen4_config())
    tokens = mx.random.normal((1, 5, inner.hidden_size))

    def run(x, slots, cu, committed):
        cache = _qwen4_gdn_cache(inner, mx.float32)
        layer = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        set_context(
            PagedAttentionContext(
                slot_mapping=[],
                offsets=[0] * len(slots),
                state_slot_mapping=slots,
                cu_seqlens=cu,
                num_decode_requests=len(slots),
                num_decode_tokens=cu[-1],
                verify_window_q=int(max(np.diff(cu))),
            )
        )
        try:
            layer(x)
            apply_spec_decode_acceptance(cache, layer._gdn_lazy, committed)
            cache.apply_pending_states()
            return cache.recurrent_states[0], cache.conv_states[0]
        finally:
            clear_context()

    # Rejection and full acceptance straddle a plain decode row. The slot
    # order differs from both packed token order and compact verify order.
    slots, cu, counts = [4, 1, 3], [0, 2, 3, 5], [1, 1, 2]
    batched = run(tokens, slots, cu, counts)
    for i, (slot, count) in enumerate(zip(slots, counts, strict=True)):
        prefix = tokens[:, cu[i] : cu[i] + count]
        alone = run(prefix, [0], [0, count], [count])
        for actual, expected in zip(batched, alone, strict=True):
            np.testing.assert_allclose(actual[slot], expected[0], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels required")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "window,committed", [(None, None), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
)
def test_qwen4_fused_gdn_preserves_packed_rows_and_conv_tails(
    dtype: mx.Dtype,
    window: int | None,
    committed: int | None,
) -> None:
    mx.random.seed(19)
    inner = Qwen4ExpGatedDeltaNet(
        replace(
            _tiny_qwen4_config(),
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_value_heads=2,
            output_gate_type="sigmoid",
        )
    )
    # The mixed path checks the inference layout at every span length.
    inner.eval()
    inner.set_dtype(dtype)
    inner.norm.weight = mx.random.normal(inner.norm.weight.shape).astype(dtype)
    caches = [_qwen4_gdn_cache(inner, dtype) for _ in range(2)]
    # Exercise mixed prefill and all possible accepted prefixes of a single
    # verification window, including the full pending convolution tail.
    slots = [4, 1, 3]
    history = mx.random.normal((3, 3, inner.conv_dim)).astype(dtype)
    for cache in caches:
        # A previous step left compact rows in a different request order.
        cache.set_pending_conv_state(0, [3, 4, 1], history)
    reference, candidate = [GDNPagedAttentionWrapper(inner, 0, 0, c) for c in caches]
    if window:
        slots = [4]
    tokens = mx.random.normal((1, window or 67, inner.hidden_size)).astype(dtype)
    set_context(
        PagedAttentionContext(
            slot_mapping=[],
            offsets=[0] * len(slots),
            state_slot_mapping=slots,
            cu_seqlens=[0, window] if window else [0, 1, 65, 67],
            num_decode_requests=1,
            num_decode_tokens=window or 1,
        )
    )
    try:
        with patch.object(
            reference._gdn_lazy, "try_qwen4_prefill_prework", return_value=None
        ):
            expected = reference(tokens)
        with patch.object(
            candidate._gdn_lazy,
            "qwen4_prefill_norm_gate",
            wraps=candidate._gdn_lazy.qwen4_prefill_norm_gate,
        ) as gate:
            actual = candidate(tokens)
            if window == 3:
                gate.assert_not_called()
            else:
                gate.assert_called_once()
        if window and committed:
            for cache in caches:
                rescanned = apply_spec_decode_acceptance(
                    cache, candidate._gdn_lazy, [committed]
                )
                assert rescanned == (committed < window)
        expected_tail, actual_tail = [c.pending_conv_state(0, slots) for c in caches]
        assert expected_tail is not None and actual_tail is not None
        np.testing.assert_array_equal(
            actual_tail.astype(mx.float32), expected_tail.astype(mx.float32)
        )
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )
        for cache in caches:
            cache.apply_pending_recurrent_state(0)
        reference_state, candidate_state = (c.recurrent_states[0] for c in caches)
        assert candidate_state.dtype == reference_state.dtype == mx.float32
        np.testing.assert_array_equal(candidate_state, reference_state)
    finally:
        clear_context()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("query_heads", [4, 8])
def test_grouped_qsa_prefill_keeps_the_causal_tail_and_head_mapping(
    query_heads: int,
) -> None:
    mx.random.seed(0)
    queries = mx.random.normal((1, query_heads, 3, 256), dtype=mx.bfloat16)
    keys = mx.random.normal((1, 2, 15, 256), dtype=mx.bfloat16)
    values = mx.random.normal(keys.shape, dtype=mx.bfloat16)
    blocks = mx.array([[[0, -1, -1], [1, 0, -1], [2, 0, 1]]], dtype=mx.int32)
    ends = mx.array([[6, 11, 15]], dtype=mx.int32)
    kwargs = {"scale": 256**-0.5, "block_size": 4}
    # Unsupported inputs can have no KV head axis.
    assert (
        try_grouped_qsa_prefill(
            queries, keys.reshape(-1), values, blocks, ends, **kwargs
        )
        is None
    )
    expected = qsa_sparse_attention(queries, keys, values, blocks, ends, **kwargs)
    actual = try_grouped_qsa_prefill(queries, keys, values, blocks, ends, **kwargs)
    assert actual is not None
    np.testing.assert_array_equal(
        actual.astype(mx.float32), expected.astype(mx.float32)
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
def test_grouped_qsa_prefill_reuses_ordered_blocks_across_head_groups() -> None:
    # Two groups per KV head. Strided block IDs exercise both halves of
    # the selection, and the four rows have zero to three tail tokens.
    q_key, k_key, v_key = mx.random.split(mx.random.key(110), 3)
    q = mx.random.normal((1, 16, 4, 256), dtype=mx.bfloat16, key=q_key)
    k = mx.random.normal((1, 2, 4099, 256), dtype=mx.bfloat16, key=k_key)
    v = mx.random.normal(k.shape, dtype=mx.bfloat16, key=v_key)
    ends = mx.arange(4096, 4100, dtype=mx.int32)[None]
    blocks = mx.broadcast_to(mx.arange(0, 1024, 2, dtype=mx.int32), (1, 4, 512))
    kwargs = {"scale": 256**-0.5, "block_size": 4}
    expected = qsa_sparse_attention(q, k, v, blocks, ends, **kwargs)
    actual = try_grouped_qsa_prefill(
        q, k, v, blocks, ends, indices_in_position_order=True, **kwargs
    )
    assert actual is not None
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("pack_index", [False, True])
def test_qsa_prefill_and_decode_cross_compression_groups_and_pages(
    with_image: bool,
    pack_index: bool,
) -> None:
    mx.random.seed(0)
    config = _tiny_qwen4_config()
    layers = [Qwen4ExpDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    layer = layers[1]
    layer.eval()
    layer.set_dtype(mx.float16)
    plan = build_hybrid_runtime_plan(
        asdict(config), config.num_hidden_layers, (torch.float16, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float16)
    cache_config = initialize_hybrid_runtime(
        runtime, 48, block_size=16, head_dim=config.head_dim, pack_index=pack_index
    )
    index_group = next(
        i
        for i, group in enumerate(cache_config.kv_cache_groups)
        if "layers.1.self_attn.indexer.compressed_key_cache" in group.layer_names
    )
    index_block = cache_config.kv_cache_groups[index_group].block_size
    # Exercise the same LCM resolution and divisibility checks as EngineCore.
    engine = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=None,
    )
    scheduler_block, hash_block = resolve_kv_cache_block_sizes(
        kv_cache_config=cache_config, vllm_config=engine
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=4096,
        scheduler_block_size=scheduler_block,
        hash_block_size=hash_block,
        enable_caching=False,
    )
    # Keep the split image fixture and cross both logical page boundaries on text.
    prompt_len = 23 if with_image else index_block + 7
    hidden = mx.random.normal((1, prompt_len + 2, config.hidden_size)).astype(
        mx.float16
    )
    positions = None
    if with_image:
        # A 4 x 5 image starts after two text tokens. Both the chunk at 9
        # and the prompt end at 23 split a group that starts inside the image.
        image = np.indices((1, 4, 5)).reshape(3, -1) + 2
        positions = mx.array(
            np.column_stack(([0] * 3, [1] * 3, image, [7] * 3, [8] * 3, [9] * 3)),
            dtype=mx.int32,
        )[:, None, :]
    expected = layer.self_attn(
        hidden, mask="causal", cache=QSAKVCache(), position_ids=positions
    )
    mx.eval(expected)

    assert runtime.patch_model(SimpleNamespace(layers=layers)) == 3
    params = SamplingParams(max_tokens=2)
    request = Request("a", [3] * prompt_len, params, None)
    ratio = config.indexer_compress_ratio
    mrope = QSAMRoPE(positions[..., :prompt_len], -15, ratio) if with_image else None

    def step(count: int, *, decode: bool = False) -> mx.array:
        start = request.num_computed_tokens
        assert manager.allocate_slots(request, count) is not None
        block_ids = manager.get_block_ids("a")
        tables = [block_ids[i] for i in runtime.kv_scheduler_group_indices()]
        prepare_grouped(
            [(tables, start)] if decode else [],
            [] if decode else [(tables, count, start)],
            runtime.kv_group_block_sizes(),
            slotless_groups=runtime.slotless_kv_groups,
        )
        try:
            if positions is not None:
                ctx = get_context()
                assert ctx is not None
                assert mrope is not None
                if decode:
                    segment = positions[..., start : start + count]
                    groups = mrope.decode_groups(start, start + count)
                else:
                    segment, groups = mrope.prefill_chunk(start, start + count)
                ctx.segment_positions = [segment]
                ctx.qsa_group_positions = [groups]
                first = start // ratio * ratio
                stop = (start + count) // ratio * ratio
                if first < stop:
                    np.testing.assert_array_equal(
                        groups, positions[..., first:stop:ratio]
                    )
            output = layer.self_attn(hidden[:, start : start + count])
            outputs = [output]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs)
        finally:
            clear_context()
        request.num_computed_tokens += count
        return output

    # The ninth token is a one-row indexed suffix even though its block
    # isn't complete. The first eight tokens still use dense attention.
    with patch.object(
        qsa, "dispatch_qsa_attention", wraps=qsa.dispatch_qsa_attention
    ) as dispatch:
        first = step(9)
        dispatch.assert_called_once()
        assert dispatch.call_args.args[4].tolist() == [[9]]
        assert dispatch.call_args.kwargs["allow_sparse_decode"]
    # Give B its own allocation before A crosses the logical page boundary.
    other = Request("b", [3, 1], SamplingParams(max_tokens=1), None)
    assert manager.allocate_slots(other, 2) is not None
    rest = step(prompt_len - 9)
    attention_group = next(
        i
        for i, group in enumerate(cache_config.kv_cache_groups)
        if "layers.1.self_attn" in group.layer_names
    )
    blocks = manager.get_block_ids("a")
    if not with_image:
        index_first, index_second = blocks[index_group]
        assert index_second != index_first + 1
    first_block, second_block = blocks[attention_group][:2]
    assert second_block != first_block + 1
    outputs = [first, rest]
    for token in (4, 5):
        request.append_output_token_ids(token)
        outputs.append(step(1, decode=True))
    np.testing.assert_allclose(
        mx.concatenate(outputs, axis=1), expected, atol=1e-3, rtol=2e-3
    )


@pytest.mark.parametrize(
    "keys, window",
    [
        (0, 0),
        (8192, 4096),
        (8193, 4032),
        (16384, 2048),
        (16385, 1984),
        (32768, 1024),
        (32769, 960),
        (524288, 64),
        (524289, 0),
    ],
)
def test_qsa_score_windows_bound_fp32_scratch(keys, window):
    assert qsa_selection.score_window_rows(keys) == window
    assert keys * window * 4 <= 128 * 1024**2


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize(
    "columns, offset", [(101, 258), (8193, 32705), (16385, 65473), (32768, 131005)]
)
def test_qsa_multirow_scores_cover_ragged_tiles_and_causal_offset(
    monkeypatch, columns, offset
):
    from vllm_metal.attention.impls.qsa_prefill_scores import try_qsa_nax_index_scores
    from vllm_metal.metal import get_ops

    if not mx.metal.is_available() or not get_ops().nax_supported():
        pytest.skip("QSA index scoring requires tensor units")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    q = mx.random.randint(-3, 4, (1, 4, 67, 128), key=mx.random.key(39))
    k = mx.random.randint(-3, 4, (columns, 128), key=mx.random.key(48))
    q, k = q.astype(mx.bfloat16), k.astype(mx.bfloat16)
    dots = q.astype(mx.float32) @ k.astype(mx.float32).T
    expected = mx.maximum(dots, 0).sum(axis=1) / (128**0.5)
    visible = (mx.arange(67) + offset + 1) // 4
    expected = mx.where(mx.arange(columns) < visible[:, None], expected, -mx.inf)
    with mx.config.scoped_update(MLX_ENABLE_TF32=0):
        assert try_qsa_nax_index_scores(q, k, offset=offset, block_size=4) is None
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        got = try_qsa_nax_index_scores(q, k, offset=offset, block_size=4)
    assert got is not None
    np.testing.assert_array_equal(got, expected)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize(
    "width", [513, 8191, 8192, 8193, 16384, 16385, 24577, 32768, 32769]
)
def test_qsa_radix_prefill_preserves_order_ties_and_invisible_blocks(
    monkeypatch, width
):
    from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    # Cross word boundaries and keep a ragged last thread in the same launch.
    columns = mx.arange(width, dtype=mx.int32)
    scores = ((columns * 197 + mx.arange(64)[:, None] * 7) % 57).astype(mx.float32)[
        None
    ]
    visible = mx.array(
        [[497, 512, 513, width - 1, width, 8191, width - 31, width] * 8],
        dtype=mx.int32,
    )
    # The threshold tie can cover several words of the same thread.
    scores = mx.where(mx.arange(64)[None, :, None] >= 32, 0.0, scores)
    masked = mx.where(columns < visible[..., None], scores, -mx.inf)
    expected = mx.argpartition(masked, kth=-512, axis=-1)[..., -512:].astype(mx.int32)
    expected = mx.where(expected < visible[..., None], expected, -1)
    selected = try_qsa_radix_topk(scores, visible, topk=512)
    assert selected is not None
    np.testing.assert_array_equal(selected, mx.sort(expected, axis=-1))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_qsa_radix_refines_boundary_without_losing_ties(monkeypatch):
    from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    n = 8193
    x = mx.arange(n)
    # The last 512 winners span two bins. Values in the boundary bin
    # differ only at low bits. Row 1 overflows the local candidate buffer.
    low = 1.0 + ((x * 71) % 601).astype(mx.float32) * (2.0**-22)
    scores = mx.stack(
        [
            mx.where(x < 37, 2.0, mx.where(x < 900, low, 0.0)),
            low,
            low * (2.0**24),
        ]
    )[None]
    visible = mx.array([[n, n - 1, n]], dtype=mx.int32)
    result = try_qsa_radix_topk(scores, visible, topk=512)
    assert result is not None
    masked = mx.where(x < visible[..., None], scores, -mx.inf)
    expected = mx.argpartition(masked, kth=-512)[..., -512:].astype(mx.int32)
    np.testing.assert_array_equal(result, mx.sort(expected, axis=-1))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_qsa_radix_wide_failure_keeps_the_short_path(monkeypatch):
    from vllm_metal.attention.impls import qsa_prefill_topk as topk

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setattr(topk, "_topk_ready", {})
    visible = mx.full((1, 64), 1024, dtype=mx.int32)

    def run(width):
        return topk.try_qsa_radix_topk(mx.zeros((1, 64, width)), visible, topk=512)

    assert run(8192) is not None
    with patch.object(topk, "_radix_topk_kernel", side_effect=RuntimeError("wide")):
        assert run(8193) is None
    assert run(8193) is None
    assert run(8192) is not None
    assert run(32769) is not None


@pytest.fixture
def prefill_indexer(monkeypatch):
    from vllm_metal.metal import get_ops

    if not get_ops().nax_supported():
        pytest.skip("QSA index scoring requires tensor units")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    return SimpleNamespace(
        head_dim=128,
        block_topk=512,
        compress_ratio=4,
        q_layernorm=lambda x: x,
        _apply_rope=lambda x, positions: x,
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize(
    "offset, rows, expected_windows",
    [
        (4030, 129, [128, 1]),
        (4 * 8193 - 4033, 4033, [4032, 1]),
        (4 * 16385 - 2113, 2113, [1984, 129]),
    ],
)
def test_qsa_windowed_topk_preserves_absolute_causal_boundary(
    monkeypatch, prefill_indexer, offset, rows, expected_windows
) -> None:
    if rows == 129:
        # A one-row last window must use the original absolute position.
        monkeypatch.setattr(qsa_selection, "score_window_rows", lambda count: 128)
    end = offset + rows
    query = mx.ones((rows, 4, 128), dtype=mx.bfloat16)
    keys = mx.ones((end // 4, 128), dtype=mx.bfloat16)
    ends = mx.arange(offset + 1, end + 1, dtype=mx.int32)[None]
    positions = qsa._positions(offset, end)
    with (
        mx.config.scoped_update(MLX_ENABLE_TF32=1),
        patch.object(
            qsa_selection, "try_qsa_radix_topk", wraps=qsa_selection.try_qsa_radix_topk
        ) as radix,
    ):
        selected = qsa_selection.select_blocks(
            prefill_indexer, query, keys, positions, ends, key_len=end, offset=offset
        )
    assert [call.args[0].shape[1] for call in radix.call_args_list] == expected_windows
    # Equal scores retain the last 512 complete blocks, in position order.
    expected = (ends // 4)[..., None] + mx.arange(-512, 0, dtype=mx.int32)
    assert selected.in_position_order
    np.testing.assert_array_equal(selected.selected_blocks, expected)
    np.testing.assert_array_equal(selected.query_ends, ends)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("failure", [None, "scores", "topk"])
def test_qsa_split_and_failed_window_match_single_pass(
    monkeypatch, prefill_indexer, failure
):
    # Vary the rows so repeating a slice or returning only the first window fails.
    end, rows = 4096, 193
    start = end - rows
    query = mx.random.randint(-3, 4, (rows, 4, 128), key=mx.random.key(11)).astype(
        mx.bfloat16
    )
    keys = mx.random.randint(-3, 4, (end // 4, 128), key=mx.random.key(12)).astype(
        mx.bfloat16
    )
    positions = qsa._positions(start, end)
    ends = mx.arange(start + 1, end + 1, dtype=mx.int32)[None]

    def select():
        return qsa_selection.select_blocks(
            prefill_indexer, query, keys, positions, ends, key_len=end, offset=start
        ).selected_blocks

    score = qsa_selection.try_qsa_nax_index_scores

    def maybe_fail(q, k, *, offset, block_size):
        if failure == "scores" and offset != start:
            return None
        return score(q, k, offset=offset, block_size=block_size)

    radix = qsa_selection.try_qsa_radix_topk

    def pick(scores, visible, *, topk):
        if failure == "topk" and scores.shape[1] != 128:
            return None
        return radix(scores, visible, topk=topk)

    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        expected = select()
        monkeypatch.setattr(qsa_selection, "score_window_rows", lambda count: 128)
        monkeypatch.setattr(qsa_selection, "try_qsa_nax_index_scores", maybe_fail)
        monkeypatch.setattr(qsa_selection, "try_qsa_radix_topk", pick)
        with (
            patch.object(
                qsa_selection, "index_scores", wraps=qsa_selection.index_scores
            ) as fallback,
            patch.object(
                qsa_selection, "visible_topk", wraps=qsa_selection.visible_topk
            ) as sort,
        ):
            actual = select()
        for operation, name in ((fallback, "scores"), (sort, "topk")):
            assert operation.call_count == int(failure == name)
            if failure == name:
                assert operation.call_args.args[0].shape[-2] == rows - 128
        np.testing.assert_array_equal(actual, expected)


def test_qsa_decode_selection_preserves_rank_across_a_full_tile():
    scores = mx.broadcast_to(mx.arange(1024, dtype=mx.float32), (1, 65, 1024))
    ends = mx.full((1, 65), 4096, dtype=mx.int32)
    indexer = SimpleNamespace(block_topk=512, compress_ratio=4)
    selected = qsa_selection.pick_blocks(indexer, scores, ends, key_len=4096)
    assert not selected.in_position_order
    np.testing.assert_array_equal(
        selected.selected_blocks, qsa_selection.index_topk(scores, 512)
    )


def _index_pages(raw: torch.Tensor) -> QSAPageView:
    from vllm_metal.attention.caches.storage import CacheViews
    from vllm_metal.tensor_bridge import torch_to_mlx

    pages = QSAPageView.__new__(QSAPageView)
    pages._views = CacheViews(
        SimpleNamespace(region_offsets=[0], buffers=[torch_to_mlx(raw)]),
        [raw[:, :, :128]],
    )
    pages._rows_per_page = raw.shape[1]
    return pages


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_index_layer_packing_keeps_independent_rows_and_history_pages():
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_metal.attention.caches.qsa import (
        QSAIndexerConfig,
        _index_views,
        pack_index_layers,
    )
    from vllm_metal.attention.caches.storage import CacheViews
    from vllm_metal.tensor_bridge import torch_to_mlx

    kv = AttentionSpec(block_size=8, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    index = QSAIndexerConfig(head_dim=8, compress_ratio=4)
    specs = {}
    for i in range(4):
        specs.update(index.cache_specs(str(i), kv, pack_index=False))
    names = sorted(n for n in specs if n.endswith(".compressed_key_cache"))
    pack_index_layers(specs, reserved=2)
    assert [specs[n].num_kv_heads for n in names if n in specs] == [1, 1, 2]
    # LBNHC presents an interleaved head axis in each [B,H,N,C] view.
    raw = torch.zeros((4, 2, 2, 8), dtype=torch.bfloat16)
    storage = SimpleNamespace(
        specs=specs, region_offsets=[0], buffers=[torch_to_mlx(raw)]
    )
    storage.tensors = {
        n: raw.transpose(1, 2)[:, : specs[n].num_kv_heads] for n in names[:3]
    }
    storage.views = lambda tensors: CacheViews(storage, tensors)
    views = _index_views(storage, names, {n: i for i, n in enumerate(names[:3])})
    for i, name in enumerate(names[2:]):
        views[name].write([3, 1], 1, mx.full((2, 8), i + 1, dtype=mx.bfloat16))
    mx.eval(*storage.buffers)
    for i in range(2):
        assert raw[3, i, 1].tolist() == raw[1, i, 0].tolist() == [float(i + 1)] * 8
    assert not raw[0].any()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("single_decode", [False, True])
def test_packed_index_fills_qwen4_page_and_crosses_nonadjacent_pages(single_decode):
    from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_metal.attention.caches.qsa import QSAIndexerConfig

    kv = AttentionSpec(
        block_size=1056, num_kv_heads=2, head_size=256, dtype=torch.bfloat16
    )
    specs = QSAIndexerConfig(head_dim=128, compress_ratio=4).cache_specs(
        "layer", kv, pack_index=True
    )
    assert specs["layer.indexer.compressed_key_cache"].page_size_bytes == 67584
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
    )

    aligned = unify_kv_cache_spec_page_size(
        {
            name: (
                CircularBufferManager
                if name.endswith(".raw_key_cache")
                else FullAttentionManager
            ).layer_config(spec)
            for name, spec in {"layer": kv, **specs}.items()
        }
    )
    compressed = aligned["layer.indexer.compressed_key_cache"].spec
    assert (
        compressed.page_size_bytes
        == compressed.unpadded_page_size_bytes
        == kv.page_size_bytes
    )
    assert compressed.block_size == 33792
    assert compressed.num_states == 8448
    boundary = compressed.num_states
    pages = _index_pages(torch.zeros((4, boundary, 128), dtype=torch.bfloat16))
    table = [3, 1]
    rows = mx.broadcast_to(mx.arange(1, 4)[:, None], (3, 128)).astype(mx.bfloat16)
    pages.write(table, boundary - 1, rows, single_decode=single_decode)
    actual = pages.read_prefix(table, boundary + 2)[:, 0]
    np.testing.assert_array_equal(actual[-3:].astype(mx.float32), [1, 2, 3])
    np.testing.assert_array_equal(pages.read_pages(mx.array([2])).astype(mx.float32), 0)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
@pytest.mark.parametrize("length,tf32", [(513, 0), (2048, 1), (2049, 1)])
def test_decode_index_scores_and_ordered_topk_are_bit_exact(monkeypatch, length, tf32):
    from vllm_metal.metal import get_ops

    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED", "1")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    nax = bool(tf32) and get_ops().nax_supported()
    indexer = SimpleNamespace(head_dim=128, compress_ratio=4, block_topk=512)
    pages = _index_pages(torch.randn((length // 32 + 3, 32, 144), dtype=torch.bfloat16))
    table = list(range(1 + length // 32, 0, -1))
    bank, ids, stride, row_stride = pages.index_prefix_view(
        table, length, single_decode=True
    )
    check = qsa_selection.decode_score_check(length, 32, stride, row_stride, nax)
    monkeypatch.setattr(check, "ready", {})
    with mx.config.scoped_update(MLX_ENABLE_TF32=tf32):
        keys = pages.read_prefix(table, length, single_decode=True)
        # Make every score equal on the second use. Ties must have the
        # same order even at the first sparse group and across a page tail.
        query = mx.random.normal((1, 4, 1, 128), dtype=mx.bfloat16)
        for q in (query, mx.zeros_like(query)):
            expected = qsa_selection.index_scores(q, keys) / (128**0.5)
            scores = qsa_selection.score_decode_index(q, bank, ids, length, nax)
            np.testing.assert_array_equal(
                scores.view(mx.uint32), expected.view(mx.uint32)
            )
            blocks = qsa_selection.decode_index_blocks(indexer, q, pages, table, length)
            np.testing.assert_array_equal(
                blocks, mx.argpartition(expected, kth=-512)[..., -512:]
            )
            assert check.ready[1]


def test_decode_index_bounds_first_use_checks_from_2k_to_8k():
    def check(length, nax, stride=128, rows=32):
        return qsa_selection.decode_score_check(
            length, rows, rows * stride, stride, nax
        )

    # A cold 128-token decode crosses up to 32 compressed lengths.
    for nax in (False, True):
        assert len({check(n, nax) for n in range(513, 545)}) <= 3
        checks = {check(n, nax) for n in range(513, 2049)}
        assert len(checks) == (5 if nax else 4)
        assert check(513, nax) is check(515, nax)
        assert check(544, nax) is not check(576, nax)  # Different GEMM alignment.
        assert check(513, nax, 144) not in checks
        # Seven vs eight page IDs change the Metal address space.
        assert check(896, nax, rows=128) is not check(1024, nax, rows=128)
    assert check(513, False) is not check(513, True)
    assert check(527, True) is not check(528, True)
    assert check(576, True) is not check(640, True)


def test_decode_index_declines_inexact_scores_even_if_the_blocks_match(monkeypatch):
    indexer = SimpleNamespace(head_dim=128, compress_ratio=4, block_topk=512)
    query = mx.zeros((1, 4, 1, 128), mx.bfloat16)
    keys = mx.zeros((1024, 128), mx.bfloat16)
    pages = Mock()
    pages.read_prefix.side_effect = lambda table, length, **kw: keys[:length]
    pages.index_prefix_view.return_value = (keys[None], mx.array([0]), keys.size, 128)
    check = qsa_selection.decode_score_check(513, keys.shape[0], keys.size, 128, False)
    monkeypatch.setattr(check, "ready", {})
    # The sign of zero changes the FP32 bits but leaves argpartition unchanged.
    scored = Mock(return_value=mx.full((1, 1, 513), -0.0))
    monkeypatch.setattr(qsa_selection, "score_decode_index", scored)
    flag = "VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED"
    monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    qsa_selection.decode_index_blocks(indexer, query, pages, [0], 513)
    # Exercise the Metal admission path with a CPU scorer stub.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    with (
        mx.config.scoped_update(MLX_ENABLE_TF32=1),
        patch.object(qsa_selection, "get_ops") as ops,
    ):
        monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "1")
        ops.return_value.nax_supported.return_value = True
        qsa_selection.decode_index_blocks(indexer, query, pages, [0], 513)
        monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
        ops.side_effect = RuntimeError("Metal unavailable")
        qsa_selection.decode_index_blocks(indexer, query, pages, [0], 513)
    with mx.config.scoped_update(MLX_ENABLE_TF32=0):
        qsa_selection.decode_index_blocks(
            indexer, query.astype(mx.float16), pages, [0], 513
        )
        pages.index_prefix_view.assert_not_called()
        # The failed class must stay on stock as the prefix grows.
        for length in (513, 515):
            monkeypatch.setenv(flag, "0")
            expected = qsa_selection.decode_index_blocks(
                indexer, query, pages, [0], length
            )
            monkeypatch.setenv(flag, "1")
            actual = qsa_selection.decode_index_blocks(
                indexer, query, pages, [0], length
            )
            np.testing.assert_array_equal(actual, expected)
    assert check.ready[1] is False
    scored.assert_called_once()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_decode_packed_qk_writes_the_same_cache_and_gate(monkeypatch):
    from vllm_metal.attention.impls import qsa_qk

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_DECODE_QK", "1")
    monkeypatch.setattr(qsa_qk._verify_qk, "ready", {})
    monkeypatch.setattr(qsa_qk._packed_qk, "ready", {})
    cfg = replace(
        _tiny_qwen4_config(),
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        indexer_head_dim=128,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    inner = Qwen4ExpAttention(cfg).eval()
    inner.set_dtype(mx.bfloat16)
    q, k, v = [mx.random.normal((1, 1, n), dtype=mx.bfloat16) for n in (8192, 512, 512)]
    positions = qsa._decode_position(8192)
    args = (inner, q, k, v, positions)
    flag = "VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK"
    monkeypatch.setenv(flag, "0")
    ref_q, ref_k = qsa_qk.try_decode_qk(*args, pack=True)
    expected = (
        ref_q,
        mx.concatenate([ref_k.reshape(1, 2, 256), v.reshape(1, 2, 256)], axis=-1),
        q.reshape(1, 1, 16, 2, 256)[:, :, :, 1].reshape(1, 1, -1),
    )
    monkeypatch.setenv(flag, "1")
    actual = qsa_qk.try_decode_qk(*args, pack=True)
    assert qsa_qk._packed_qk.ready[1]
    for got, want in zip(actual, expected, strict=True):
        _assert_same_bits(got, want)
    # A bad packed gate must return the stock result and retire only packing.
    qsa_qk._packed_qk.ready.clear()
    bad = actual._replace(gate=-actual.gate)
    with patch.object(qsa_qk, "_text_qk", return_value=bad):
        fallback = qsa_qk.try_decode_qk(*args, pack=True)
    for got, want in zip(fallback, expected, strict=True):
        _assert_same_bits(got, want)
    assert not qsa_qk._packed_qk.ready[1] and qsa_qk._verify_qk.ready.get(1)


def test_gdn_flat_decode_gate_keeps_metal_layout_and_restores_grouped_norm():
    y = mx.arange(8).reshape(1, 2, 4)
    z = mx.arange(8).reshape(1, 1, 8)
    grouped = (1, 1, 2, 4)

    def norm(out, gate):
        assert out.shape == gate.shape == grouped
        return out + gate

    def fused(out, gate, weight, *, compact_decode):
        assert out is y and gate is z and compact_decode
        return out.reshape(z.shape) + gate

    wrapper = SimpleNamespace(
        _inner=SimpleNamespace(num_v_heads=2, head_v_dim=4, norm=norm, out_proj=None),
        _gdn_lazy=SimpleNamespace(qwen4_prefill_norm_gate=fused),
        _project=lambda proj, x, state: x,
    )
    state = SimpleNamespace(total_tokens=1, compact_decode=True)
    for prework in (True, False):
        result = GDNPagedAttentionWrapper._project_output(
            wrapper, y, z, state, fused_prework=prework
        )
        np.testing.assert_array_equal(result, z * 2)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Metal")
def test_decode_gates_preserve_fp32_decay_and_bf16_beta(monkeypatch):
    from vllm_metal.attention.impls import gdn_lazy

    a, b = [mx.random.normal((1, 1, 32), dtype=mx.bfloat16) for _ in range(2)]
    a[..., :4] = mx.array([-16.0, -8.0, 0.0, 16.0], mx.bfloat16)
    b[..., :4] = a[..., :4]
    for dtype in (mx.bfloat16, mx.float32):
        log = mx.random.normal((32,), dtype=mx.float32)
        bias = mx.random.normal((32,), dtype=dtype)
        check = gdn_lazy._gate_check(log.dtype, dtype)
        monkeypatch.setattr(check, "ready", {})
        assert gdn_lazy.qwen4_decode_gates(log, a.astype(mx.float16), bias, b) is None
        assert gdn_lazy.qwen4_decode_gates(log, a, bias[:16], b) is None
        wrapper = SimpleNamespace(_inner=SimpleNamespace(A_log=log, dt_bias=bias))
        state = _GDNForwardState(a, [0, 1], 1, 1, [0], 1, single_decode=True)
        flag = "VLLM_METAL_QWEN4_GDN_DECODE_GATES"
        monkeypatch.setenv(flag, "0")
        ref_g, ref_beta = GDNPagedAttentionWrapper._compute_gates(wrapper, a, b, state)
        assert not check.ready
        monkeypatch.setenv(flag, "1")
        g, beta = GDNPagedAttentionWrapper._compute_gates(wrapper, a, b, state)
        assert check.ready[1]
        np.testing.assert_array_equal(g.view(mx.uint32), ref_g.view(mx.uint32))
        np.testing.assert_array_equal(beta.view(mx.uint16), ref_beta.view(mx.uint16))


def test_qsa_paged_index_scores_keep_logical_order_and_partial_page() -> None:
    from vllm_metal.attention.impls.qsa_paged_scores import score_paged_index

    torch.manual_seed(13)
    pages = _index_pages(torch.randn((9, 8, 144), dtype=torch.bfloat16))
    table = [6, 2, 5]
    length = 21
    bank = pages.index_prefix_view(table, length)
    assert bank is not None
    assert pages.index_prefix_view([6, -1, 5], length) is None
    assert pages.index_prefix_view(table[:2], length) is None
    q = mx.arange(512).reshape(1, 4, 1, 128).astype(mx.bfloat16) / 512
    score = score_paged_index(q, *bank, length)
    keys = pages.read_prefix(table, length)
    reference = mx.sum(
        mx.maximum(q.astype(mx.float32) @ keys.astype(mx.float32).T, 0), axis=1
    ) / (128**0.5)
    np.testing.assert_allclose(score, reference, atol=2e-6, rtol=1e-6)
    np.testing.assert_array_equal(
        mx.argpartition(score, kth=-4)[..., -4:],
        mx.argpartition(reference, kth=-4)[..., -4:],
    )


def test_qsa_decode_gathers_512_blocks_in_selection_order_with_each_tail():
    pages = QSAPageView.__new__(QSAPageView)
    pages._rows_per_page = 16
    # Observe the physical row ids supplied to the gather, including repeats
    # of shared physical pages and negative displacements.
    pages._views = SimpleNamespace(gather_rows=lambda _, ids, *, paged: ids)
    table = [(31 * i + 7) % 131 for i in range(133)]
    chosen = np.random.default_rng(8).choice(531, 512, replace=False)
    blocks = mx.array(chosen[None, None], dtype=mx.int32)
    tokens = (chosen[:, None] * 4 + np.arange(4)).reshape(-1)
    for tail in range(4):
        end = 531 * 4 + tail
        positions = np.concatenate([tokens, np.arange(end - tail, end)])
        expected = pages.read(table, mx.array(positions, dtype=mx.int32))
        actual = pages.read_decode_blocks(table, blocks, 4, end)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
def test_qsa_single_decode_gate_preserves_bf16_before_projection():
    output = mx.random.normal((1, 1, 4096), dtype=mx.bfloat16)
    gate = mx.linspace(-12, 12, 8192).astype(mx.bfloat16).reshape(1, 1, -1)
    for x in (gate[..., ::2], gate[..., 1::2]):
        expected = output * mx.sigmoid(x)
        got = qsa._decode_gate(output, x)
        np.testing.assert_array_equal(got.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("rows", [1, 16])
def test_qsa_text_qk_matches_the_mlx_row_reduction_and_rotary_positions(rows):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5RotaryEmbedding
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm

    from vllm_metal import envs
    from vllm_metal.attention.impls.qsa_qk import _normalize_and_rotate

    if envs.VLLM_METAL_DISABLE_NAX:
        pytest.skip("Q/K fusion disabled")
    # One SIMD lane reads two four-value blocks. Summing each separately
    # crosses a BF16 rounding boundary on channel 2 after normalization.
    row = np.zeros(256, dtype=np.float32)
    row[:4] = [0.251953125, -0.73046875, -1.8359375, -0.12158203125]
    row[128:132] = [-0.9140625, 0.267578125, -0.42578125, 0.11376953125]
    x = mx.array(row, dtype=mx.bfloat16)
    q = mx.broadcast_to(x, (1, rows, 16, 2, 256))
    k = mx.broadcast_to(x, (1, rows, 2, 256))
    norm = Qwen4ExpRMSNorm(256)
    norm.weight = mx.full((256,), 0.125, dtype=x.dtype)
    rotary = Qwen3_5RotaryEmbedding(64, base=10000000, mrope_section=[11, 11, 10])
    positions = mx.arange(2044, 2044 + rows, dtype=mx.int32)
    expected = rotary.apply_rotary(
        norm(mx.contiguous(q[:, :, :, 0, :])).transpose(0, 2, 1, 3),
        norm(mx.contiguous(k)).transpose(0, 2, 1, 3),
        mx.broadcast_to(positions[None, None], (3, 1, rows)),
        unsqueeze_dim=1,
    )
    actual = _normalize_and_rotate(
        q.reshape(1, rows, -1),
        k.reshape(1, rows, -1),
        norm.weight,
        norm.weight,
        norm.eps,
        positions,
        rotary.inv_freq,
    )
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result.view(mx.uint16), reference.view(mx.uint16))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("rows", [1, 2048, 8201])
def test_qsa_prefill_qk_fusion_defaults_on_with_explicit_rollback(monkeypatch, rows):
    from vllm_metal.attention.impls import qsa_qk
    from vllm_metal.attention.impls.qsa_qk import try_prefill_qk

    monkeypatch.setattr(qsa_qk._prefill_qk, "ready", {})
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    cfg = replace(
        _tiny_qwen4_config(),
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    attn = Qwen4ExpAttention(cfg)
    attn.eval()
    attn.set_dtype(mx.bfloat16)
    q = mx.zeros((1, rows, 8192), dtype=mx.bfloat16)
    k = mx.zeros((1, rows, 512), dtype=mx.bfloat16)
    positions = mx.broadcast_to(mx.arange(rows, dtype=mx.int32), (3, 1, rows))
    monkeypatch.delenv("VLLM_METAL_QWEN4_QK_FUSION", raising=False)
    fused = try_prefill_qk(attn, q, k, k, positions)
    assert fused is not None
    mx.eval(*fused)
    assert qsa_qk._prefill_qk.ready[1]
    if rows == 1:
        qsa_qk._prefill_qk.ready.clear()
        bad = fused[0] + 1, fused[1]
        with patch.object(qsa_qk, "_text_qk", return_value=bad):
            recovered = try_prefill_qk(attn, q, k, k, positions)
        assert not qsa_qk._prefill_qk.ready[1]
        _assert_same_bits(recovered[0], fused[0])
        assert try_prefill_qk(attn, q, k, k, positions) is None
        qsa_qk._prefill_qk.ready.clear()
    monkeypatch.setenv("VLLM_METAL_QWEN4_QK_FUSION", "0")
    assert try_prefill_qk(attn, q, k, k, positions) is None
    monkeypatch.delenv("VLLM_METAL_QWEN4_QK_FUSION")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "1")
    assert try_prefill_qk(attn, q, k, k, positions) is None


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("count", [7, 2048])
def test_qsa_fused_prefill_writes_stock_kv_at_nonzero_offset(
    monkeypatch, count
) -> None:
    from vllm_metal.attention.impls import qsa_qk

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_DECODE_QK", "0")
    monkeypatch.setattr(qsa_qk._prefill_qk, "ready", {})
    config = replace(
        _tiny_qwen4_config(),
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        indexer_budget=512,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    mx.random.seed(17)
    start = 7
    end = start + count
    hidden = mx.random.normal((1, end + 1, config.hidden_size), dtype=mx.bfloat16)

    def run(enabled: bool):
        monkeypatch.setenv("VLLM_METAL_QWEN4_QK_FUSION", "1" if enabled else "0")
        mx.random.seed(11)
        layers = [Qwen4ExpDecoderLayer(config, i) for i in range(2)]
        layer = layers[1]
        layer.eval()
        layer.set_dtype(mx.bfloat16)
        norm = layer.self_attn.k_norm
        norm.weight = mx.linspace(-0.2, 0.2, 256).astype(mx.bfloat16)
        plan = build_hybrid_runtime_plan(
            asdict(config), 2, (torch.bfloat16, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.bfloat16)
        cache_config = initialize_hybrid_runtime(
            runtime, 320, block_size=16, num_kv_heads=2, head_dim=256
        )
        manager = KVCacheManager(
            cache_config,
            max_model_len=4096,
            scheduler_block_size=4096,
            hash_block_size=4096,
            enable_caching=False,
        )
        runtime.patch_model(SimpleNamespace(layers=layers))
        request = Request("qk", list(range(end)), SamplingParams(max_tokens=1), None)
        cache = layer.self_attn._layer_cache.kv

        def step(offset: int, length: int, *, decode: bool = False):
            request.num_computed_tokens = offset
            assert manager.allocate_slots(request, length) is not None
            block_ids = manager.get_block_ids("qk")
            tables = [block_ids[i] for i in runtime.kv_scheduler_group_indices()]
            prepare_grouped(
                [(tables, offset)] if decode else [],
                [] if decode else [(tables, length, offset)],
                runtime.kv_group_block_sizes(),
                slotless_groups=runtime.slotless_kv_groups,
            )
            try:
                y = layer.self_attn(hidden[:, offset : offset + length])
                outputs = [y]
                runtime.extend_forward_eval_outputs(outputs)
                mx.eval(*outputs)
            finally:
                clear_context()
            return y, tuple(tables[cache.group_index])

        step(0, start)
        with patch.object(qsa, "try_prefill_qk", wraps=qsa.try_prefill_qk) as prep:
            y, pages = step(start, count)
            prep.assert_called_once()
        kv = cache.read_prefix(list(pages), end)[start:]
        mx.eval(kv)
        request.append_output_token_ids(3)
        y_decode, _ = step(end, 1, decode=True)
        return [np.array(a.view(mx.uint16)) for a in (kv, y, y_decode)]

    baseline = run(False)
    with patch.object(
        qsa_qk, "_normalize_and_rotate", wraps=qsa_qk._normalize_and_rotate
    ) as fused:
        candidate = run(True)
        assert [call.args[0].shape[1] for call in fused.call_args_list] == [
            start,
            count,
        ]
    for actual, reference in zip(candidate, baseline, strict=True):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
def test_qsa_single_decode_preserves_dense_sparse_and_paged_state(monkeypatch):
    from vllm_metal.attention.impls import qsa_qk

    # Exercise the gather fallback and its decode-index optimization.
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_PAGED_DECODE", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "1")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    mx.random.seed(173)
    cfg = replace(
        _tiny_qwen4_config(),
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        indexer_n_heads=4,
        indexer_head_dim=128,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    inner = Qwen4ExpAttention(cfg).eval()
    inner.set_dtype(mx.bfloat16)
    for norm in (inner.q_norm, inner.k_norm):
        norm.weight = mx.random.normal((256,), dtype=mx.bfloat16)
    hidden = mx.random.normal((1, 20, cfg.hidden_size), dtype=mx.bfloat16)
    plan = build_hybrid_runtime_plan(asdict(cfg), 2, (torch.bfloat16, torch.float32))

    def run(enabled):
        for name in ("INDICES", "GATE", "QK"):
            key = "VLLM_METAL_QWEN4_QSA_DECODE_" + name
            if name in enabled:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, "0")
        monkeypatch.setattr(qsa_qk._verify_qk, "ready", {})
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.bfloat16)
        initialize_hybrid_runtime(
            runtime, 16, block_size=16, num_kv_heads=2, head_dim=256
        )
        bank = runtime.kv_cache.layers[0]
        wrapper = qsa.QSAPagedAttentionWrapper(inner, bank)
        sizes = runtime.kv_group_block_sizes()
        # Reverse physical pages so even a negative logical-to-physical
        # displacement is exercised at the page boundary.
        tables = [[9 + i, 3 + i] for i in range(len(sizes))]
        tables[bank.kv.group_index][1] = 0
        snapshots = []
        with (
            patch.object(qsa, "_decode_gate", wraps=qsa._decode_gate) as gate,
            patch.object(
                bank.kv, "read_decode_blocks", wraps=bank.kv.read_decode_blocks
            ) as blocks,
        ):
            # Eight dense prefill rows, then all tail lengths on both sides
            # of the sparse crossover (12) and a KV page boundary (16).
            for start, end in [(0, 8), *((i, i + 1) for i in range(8, 20))]:
                if start == 8:
                    gate.reset_mock()  # Count decode calls separately from prefill.
                prepare_grouped(
                    [(tables, start)] if start else [],
                    [] if start else [(tables, end, 0)],
                    sizes,
                    slotless_groups=runtime.slotless_kv_groups,
                )
                try:
                    if enabled and start:
                        ctx = get_context()
                        assert ctx is not None
                        ctx.prepare_qwen4_decode()
                    roots = [wrapper(hidden[:, start:end])]
                    runtime.extend_forward_eval_outputs(roots)
                    mx.eval(*roots)
                    state = [roots[0]]
                    for cache, count in (
                        (bank.kv, end),
                        (bank.raw_keys, end % 4),
                        (bank.compressed_keys, end // 4),
                    ):
                        if count:
                            state.append(
                                cache.read_prefix(tables[cache.group_index], count)
                            )
                    snapshots.extend(np.array(a.view(mx.uint16)) for a in state)
                finally:
                    clear_context()
        assert gate.call_count == (12 if "GATE" in enabled else 0)
        assert blocks.call_count == (9 if "INDICES" in enabled else 0)
        assert qsa_qk._verify_qk.ready.get(1) is (True if "QK" in enabled else None)
        return snapshots

    expected = run(())
    for enabled in (("INDICES",), ("GATE",), ("QK",), ("INDICES", "GATE", "QK")):
        for got, ref in zip(run(enabled), expected, strict=True):
            np.testing.assert_array_equal(got, ref, err_msg=str(enabled))


@pytest.mark.parametrize(
    ("verify_counts", "lengths"),
    [
        ((1, 1), (10, 11)),
        ((2, 1), (10, 11)),
        ((1, 2), (10, 11)),
        ((2, 2), (10, 11)),
        # The rejected draft closes a group. The accepted draft starts one.
        pytest.param((1, None, 2), (10, 9, 11), id="mixed-widths"),
        pytest.param(
            (1, 2),
            (2053, 2054),
            id="paged",
            marks=pytest.mark.skipif(
                not mx.metal.is_available(), reason="requires Metal"
            ),
        ),
        pytest.param(
            (1, 2, 1, 2),
            (2051, 2052, 2053, 2054),
            id="paired",
            marks=pytest.mark.skipif(
                not mx.metal.is_available(), reason="requires Metal"
            ),
        ),
    ],
)
def test_qsa_verify_raw_tail_matches_serial_decode(
    verify_counts, lengths, monkeypatch
) -> None:
    from vllm_metal.attention.impls import qsa

    # None marks an ordinary decode row, whose raw tail updates immediately.
    committed = [1 if count is None else count for count in verify_counts]
    paged = min(lengths) >= 2051
    # In the sparse case only the last row closes a group on its draft.
    dtype = mx.bfloat16 if paged else mx.float16
    cfg = replace(_tiny_qwen4_config(), ple_layer_ids=[])
    if paged:
        cfg = replace(
            cfg,
            head_dim=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            indexer_head_dim=128,
            indexer_n_heads=4,
            indexer_budget=2048,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
        )
        monkeypatch.setenv("VLLM_METAL_QSA_PAGED_INDEX", "1")
        monkeypatch.setenv("VLLM_METAL_QSA_PAIRED_ATTN", "1")
    mx.random.seed(81)
    hidden = [
        mx.random.normal((1, n + 4, cfg.hidden_size)).astype(dtype) for n in lengths
    ]

    def run(verify: bool, alternate: bool = False):
        mx.random.seed(11)
        layers = [Qwen4ExpDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        layers[1].set_dtype(dtype)
        plan = build_hybrid_runtime_plan(
            asdict(cfg),
            cfg.num_hidden_layers,
            (torch.bfloat16 if paged else torch.float16, torch.float32),
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=dtype)
        cache_config = initialize_hybrid_runtime(
            runtime,
            1280 if paged else 16,
            block_size=16,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
        )
        manager = KVCacheManager(
            cache_config,
            max_model_len=4096,
            scheduler_block_size=4096,
            hash_block_size=4096,
            enable_caching=False,
        )
        runtime.patch_model(SimpleNamespace(layers=layers))
        wrapper = layers[1].self_attn
        pool = runtime.kv_cache.layers[0]
        tables = []
        for i, n in enumerate(lengths):
            request = Request(
                str(i), list(range(n + 4)), SamplingParams(max_tokens=1), None
            )
            assert manager.allocate_slots(request, n + 4) is not None
            block_ids = manager.get_block_ids(str(i))
            tables.append([block_ids[j] for j in runtime.kv_scheduler_group_indices()])

        def forward(chunks, *, past=None, prefill=False, block_tables=tables):
            if past is None:
                past = (0,) * len(lengths)
            runtime.clear_verify_state()
            args = [
                (table, x.shape[1], offset) if prefill else (table, offset, x.shape[1])
                for table, x, offset in zip(block_tables, chunks, past, strict=True)
            ]
            prepare_grouped(
                [] if prefill else args,
                args if prefill else [],
                runtime.kv_group_block_sizes(),
                merge_verify_windows=True,
                slotless_groups=runtime.slotless_kv_groups,
            )
            try:
                value = wrapper(mx.concatenate(chunks, axis=1))
                roots = [value]
                runtime.extend_forward_eval_outputs(roots)
                mx.eval(*roots)
                return np.asarray(value.astype(mx.float32))
            finally:
                clear_context()

        def read_keys(view, ends, *, raw):
            counts = [end % 4 if raw else end // 4 for end in ends]
            return [
                np.asarray(
                    view.read_prefix(table[view.group_index], count).astype(mx.float32)
                ).copy()
                if count
                else np.empty((0, cfg.indexer_head_dim), np.float16)
                for table, count in zip(tables, counts, strict=True)
            ]

        def single(row, position):
            return forward(
                [hidden[row][:, position : position + 1]],
                past=[position],
                block_tables=[tables[row]],
            )

        forward([x[:, :n] for x, n in zip(hidden, lengths, strict=True)], prefill=True)
        anchors = [x[:, n : n + 1] for x, n in zip(hidden, lengths, strict=True)]
        if verify:
            before = read_keys(pool.raw_keys, lengths, raw=True)
            chunks = list(anchors)
            for i, count in enumerate(verify_counts):
                if count is not None:
                    start = lengths[i] + 1 + (alternate and count == 1)
                    draft = hidden[i][:, start : start + 1]
                    chunks[i] = mx.concatenate((anchors[i], draft), axis=1)
            verify_output = forward(chunks, past=lengths)
            starts = np.cumsum([0, *(x.shape[1] for x in chunks[:-1])])
            first = verify_output[:, starts]
            for count, old, live in zip(
                verify_counts,
                before,
                read_keys(pool.raw_keys, lengths, raw=True),
                strict=True,
            ):
                if count is not None:
                    np.testing.assert_array_equal(old, live)
            runtime.commit_verify_state([[0] * count for count in committed])
        else:
            first = (
                np.concatenate([single(i, n) for i, n in enumerate(lengths)], axis=1)
                if None in verify_counts
                else forward(anchors, past=lengths)
            )
            for row, count in enumerate(committed):
                if count > 1:
                    single(row, lengths[row] + 1)
        ends = tuple(n + count for n, count in zip(lengths, committed, strict=True))
        raw = read_keys(pool.raw_keys, ends, raw=True)
        pooled = read_keys(pool.compressed_keys, ends, raw=False)
        continuation = forward(
            [x[:, n + 3 : n + 4] for x, n in zip(hidden, lengths, strict=True)],
            past=ends,
        )
        if None in verify_counts:
            # The continuation must replace the group closed by the rejected draft.
            pooled.extend(
                read_keys(pool.compressed_keys, [end + 1 for end in ends], raw=False)
            )
        return first, raw, pooled, continuation

    def check_rows(actual, expected):
        if paged:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=2e-3)

    reference = run(False)
    for alternate in (False, True):
        with patch.object(qsa.logger, "info_once", wraps=qsa.logger.info_once) as route:
            first, raw, pooled, next_row = run(True, alternate)
            if paged:
                route.assert_any_call("Qwen4 batched MTP native paired QSA active")
        check_rows(first, reference[0])
        for observed, expected in zip(
            raw + pooled, reference[1] + reference[2], strict=True
        ):
            check_rows(observed, expected)
        check_rows(next_row, reference[3])


@pytest.mark.parametrize("count", [0, 3])
def test_qsa_tail_refuses_an_invalid_prefix(count):
    view = Mock()
    tail = QSARawVerifyTail(0, view, [0], mx.zeros((5, 1)), 3, 4)
    with pytest.raises(ValueError, match="within the verify span"):
        tail.commit(count)
    view.write.assert_not_called()


@pytest.mark.parametrize("rescanned", [False, True])
@pytest.mark.parametrize("batch_rescan", [False, True])
def test_hybrid_commit_propagates_the_same_prefix_to_all_caches(
    rescanned, batch_rescan
):
    from vllm_metal.attention.runtime import hybrid

    cfg = _tiny_qwen4_config()
    plan = build_hybrid_runtime_plan(
        asdict(cfg), cfg.num_hidden_layers, (torch.float16, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float16)
    initialize_hybrid_runtime(runtime, 16, block_size=16, head_dim=cfg.head_dim)
    gdn, ple = runtime._state_caches
    gdn.spec_verify_stash = Mock()
    ple.ple_verify_stash.append(Mock())
    tail = Mock(row=1)
    runtime.kv_cache.verify_tails.append(tail)
    counts = [2, 1 if rescanned else 2]
    draft_roots = [] if batch_rescan else None
    before = runtime.storage.buffers[0]
    corrected = before + 1

    def rescan(cache, lazy, rows, *, rescan_roots):
        assert cache is gdn and lazy is hybrid.GDNLazyKernels.shared()
        assert rows == counts and (rescan_roots is not None) == batch_rescan
        if batch_rescan and rescanned:
            rescan_roots.append(corrected)
        return rescanned

    def write_tail(cache, rows):
        # The first write must already use the dependency on the rescan.
        current = runtime.storage.buffers[0]
        assert (current is not before) == (batch_rescan and rescanned)
        if batch_rescan and rescanned:
            submit.assert_called_once_with(corrected)
        runtime.storage.buffers[0] = current + 2

    with (
        patch.object(hybrid, "apply_spec_decode_acceptance", side_effect=rescan),
        patch.object(
            hybrid, "apply_ple_verify_acceptance", side_effect=write_tail
        ) as commit_ple,
        patch.object(mx, "async_eval", wraps=mx.async_eval) as submit,
    ):
        result = runtime.commit_verify_state(
            [[0] * n for n in counts], draft_roots=draft_roots
        )
        assert result is rescanned
        commit_ple.assert_called_once_with(ple, counts)
        tail.commit.assert_called_once_with(counts[1])
        if batch_rescan and rescanned:
            submit.assert_called_once_with(corrected)
            assert draft_roots == runtime.storage.buffers
        else:
            assert not draft_roots
            submit.assert_called_once_with(*runtime.storage.buffers)
    if draft_roots:
        mx.async_eval(*draft_roots)
    assert gdn.spec_verify_stash is None
    assert not ple.ple_verify_stash and not runtime.kv_cache.verify_tails


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels required")
def test_qwen4_compact_decode_chains_and_drains_the_right_slot(monkeypatch):
    mx.random.seed(190)
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "1")
    monkeypatch.setenv("VLLM_METAL_GDN_LAZY_KERNELS", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_GDN_DECODE_PREWORK", "1")
    cfg = replace(
        _tiny_qwen4_config(),
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_value_heads=2,
        output_gate_type="sigmoid",
    )
    inner = Qwen4ExpGatedDeltaNet(cfg).eval()
    inner.set_dtype(mx.bfloat16)
    # The direct launch must still handle non-contiguous operands.
    inner.conv1d.weight = mx.random.normal((inner.conv_dim, 4, 2), dtype=mx.bfloat16)[
        ..., ::2
    ]
    inner.norm.weight = mx.random.normal((256,), dtype=mx.bfloat16)[::2]
    slots = [2, 2, 2, 0, 0, 2]
    tokens = mx.random.normal((1, len(slots), cfg.hidden_size), dtype=mx.bfloat16)

    def run(compact):
        key = "VLLM_METAL_QWEN4_GDN_DECODE_COMPACT"
        if compact:
            monkeypatch.delenv(key)
        else:
            monkeypatch.setenv(key, "0")
        cache = make_state_cache(
            num_layers=1,
            max_seqs=3,
            conv_kernel_dim=4,
            conv_dim=inner.conv_dim,
            num_v_heads=inner.num_v_heads,
            value_head_dim=128,
            key_head_dim=128,
            dtype=mx.bfloat16,
        )
        wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        outputs = []
        with patch.object(
            cache, "write_conv_rows", wraps=cache.write_conv_rows
        ) as scatter:
            for i, slot in enumerate(slots):
                set_context(
                    PagedAttentionContext(
                        slot_mapping=[],
                        offsets=[i],
                        state_slot_mapping=[slot],
                        cu_seqlens=[0, 1],
                        num_decode_requests=1,
                        num_decode_tokens=1,
                    )
                )
                try:
                    if compact:
                        ctx = get_context()
                        assert ctx is not None
                        ctx.prepare_qwen4_decode()
                    y = wrapper(tokens[:, i : i + 1])
                    mx.eval(y, *cache.updated_state_arrays())
                    outputs.append(y)
                finally:
                    clear_context()
            # Only the two slot switches should publish a previous tail.
            assert scatter.call_count == (2 if compact else len(slots) - 1)
        cache.apply_pending_states()
        return (
            mx.concatenate(outputs, axis=1),
            cache.conv_states[0],
            cache.recurrent_states[0],
        )

    reference = run(False)
    candidate = run(True)
    for got, ref in zip(candidate, reference, strict=True):
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got.view(mx.uint16), ref.view(mx.uint16))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels required")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "slots", [[4], [4, 1, 3], list(reversed(range(65)))], ids=["c1", "c3", "c65"]
)
@pytest.mark.parametrize("pending", [False, True], ids=["pool", "pending"])
def test_qwen4_fused_gdn_decode_matches_unfused_decode(
    dtype: mx.Dtype, slots: list[int], pending: bool, monkeypatch
) -> None:
    mx.random.seed(23)
    inner = Qwen4ExpGatedDeltaNet(
        replace(
            _tiny_qwen4_config(),
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_value_heads=2,
            output_gate_type="sigmoid",
        )
    )
    inner.set_dtype(dtype)
    inner.norm.weight = mx.random.normal(inner.norm.weight.shape).astype(dtype)
    caches = [
        make_state_cache(
            num_layers=1,
            max_seqs=max(slots) + 1,
            conv_kernel_dim=4,
            conv_dim=inner.conv_dim,
            num_v_heads=inner.num_v_heads,
            value_head_dim=128,
            key_head_dim=128,
            dtype=dtype,
        )
        for _ in range(2)
    ]
    history = mx.random.normal((len(slots), 3, inner.conv_dim)).astype(dtype)
    for cache in caches:
        # The scatter mutates its destination. Use identical, independent pools.
        for seed, pool in enumerate((cache.conv_states, cache.recurrent_states)):
            pool[0] = mx.random.normal(pool[0].shape, key=mx.random.key(seed)).astype(
                pool[0].dtype
            )
        if pending:
            # The previous step left compact rows for exactly these slots.
            cache.set_pending_conv_state(0, slots, history)
    reference, candidate = [GDNPagedAttentionWrapper(inner, 0, 0, c) for c in caches]
    n = len(slots)
    compact_key = "VLLM_METAL_QWEN4_GDN_DECODE_COMPACT"
    monkeypatch.delenv(compact_key, raising=False)
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[5] * n,
        state_slot_mapping=slots,
        cu_seqlens=list(range(n + 1)),
        num_decode_requests=n,
        num_decode_tokens=n,
    )
    try:
        for _step in range(3):
            tokens = mx.random.normal((1, n, inner.hidden_size)).astype(dtype)
            set_context(ctx)
            with (
                monkeypatch.context() as baseline,
                patch.object(
                    reference._gdn_lazy, "try_qwen4_prefill_prework", return_value=None
                ),
            ):
                baseline.setenv(compact_key, "0")
                expected = reference(tokens)
            with patch.object(
                candidate._gdn_lazy,
                "qwen4_prefill_norm_gate",
                wraps=candidate._gdn_lazy.qwen4_prefill_norm_gate,
            ) as gate:
                actual = candidate(tokens)
                gate.assert_called_once()
                assert gate.call_args.kwargs["compact_decode"] is (n == 1)
            clear_context()
            np.testing.assert_array_equal(
                actual.astype(mx.float32), expected.astype(mx.float32)
            )
            for cache in caches:
                cache.apply_pending_conv_state(0)
                cache.apply_pending_recurrent_state(0)
            for name in ("conv_states", "recurrent_states"):
                ref_state, cand_state = (getattr(c, name)[0] for c in caches)
                np.testing.assert_array_equal(
                    cand_state.astype(mx.float32), ref_state.astype(mx.float32)
                )
    finally:
        clear_context()


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("use_bank", [False, True])
def test_qwen4_verify_gdn_stages_exact_rows_and_commits_only_the_prefix(
    width, monkeypatch, use_bank
):
    from vllm_metal.attention.impls import linear, qwen4_decode_input
    from vllm_metal.attention.impls.qwen4_verify import prepare_verify_window

    # Keep a direct exercise of the separate scan fallback. The input
    # bank case also checks the joint verification and its rollback inputs.
    monkeypatch.setattr(linear._verify_pair, "ready", {} if use_bank else {2: False})
    # The serial oracle must expose q/k/v to try_recurrent_decode even
    # when an earlier case has warmed the one-token fused kernel.
    monkeypatch.setattr(linear._single_step, "ready", {1: False})
    bank = qwen4_decode_input._gdn
    monkeypatch.setattr(bank, "ready", {})
    monkeypatch.setenv("VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK", str(int(use_bank)))
    monkeypatch.setenv("VLLM_METAL_GDN_LAZY_KERNELS", "1")
    monkeypatch.setattr(linear._verify_gdn, "ready", {})
    key = "VLLM_METAL_QWEN4_VERIFY_GDN_FUSED"
    mx.random.seed(103)
    inner = Qwen4ExpGatedDeltaNet(TextConfig(output_gate_type="sigmoid"))
    inner.set_dtype(mx.bfloat16)
    inner.norm.weight = mx.random.normal((128,), dtype=mx.bfloat16)
    # oQ4e uses affine8/64 on all five GDN projections, including a and b.
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        layer = inner[name].to_quantized(bits=8, group_size=64)
        if name in ("in_proj_qkv", "in_proj_z"):
            layer = _PackedProjection(layer)
        elif name == "out_proj":
            layer = _PrefillLinear(layer)
        inner[name] = layer
    inner.eval()
    slots = [2]
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[27],
        state_slot_mapping=slots,
        cu_seqlens=[0, width],
        num_decode_requests=1,
        num_decode_tokens=width,
        verify_window_q=width,
        qwen4_mtp_max_seqs=1,
    )

    geometry = {
        "conv_kernel_dim": 4,
        "conv_dim": inner.conv_dim,
        "num_v_heads": 32,
        "value_head_dim": 128,
        "key_head_dim": 128,
    }
    plan = make_gdn_hybrid_plan(
        2, [1], state_dtypes=(torch.bfloat16, torch.float32), **geometry
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.bfloat16)
    initialize_hybrid_runtime(runtime, 4, block_size=16, head_dim=128)

    def make_wrapper(conv, recurrent, *, paged=False):
        cache = (
            runtime.state_cache
            if paged
            else make_state_cache(
                num_layers=1, max_seqs=3, dtype=mx.bfloat16, **geometry
            )
        )
        # A matching pending slab must become the depth-zero rollback point.
        cache.set_pending_conv_state(0, slots, conv)
        cache.set_pending_recurrent_state(0, slots, recurrent)
        return GDNPagedAttentionWrapper(inner, 0, 0, cache), cache

    try:
        set_context(ctx)
        # Reject only after the initial shadow scan, exercising steady-state rollback.
        for committed in range(width, 0, -1):
            mx.random.seed(31 + committed)
            x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
            conv = mx.random.normal((1, 3, inner.conv_dim), dtype=mx.bfloat16)
            recurrent = mx.random.normal((1, 32, 128, 128))
            ref, old = make_wrapper(conv, recurrent)
            fast, new = make_wrapper(conv, recurrent, paged=True)
            monkeypatch.setenv(key, "0")
            set_context(replace(ctx))
            expected = ref(x)
            monkeypatch.setenv(key, "1")
            prepare_verify_window(ctx)
            set_context(ctx)
            lazy = fast._gdn_lazy
            with (
                patch.object(
                    lazy,
                    "_recurrent_prefill_kernel",
                    wraps=lazy._recurrent_prefill_kernel,
                ) as scan,
                patch.object(
                    lazy, "qwen4_prefill_norm_gate", wraps=lazy.qwen4_prefill_norm_gate
                ) as gate,
                patch.object(
                    linear, "affine_q8_verify", wraps=linear.affine_q8_verify
                ) as qmv,
            ):
                actual = fast(x)
            assert linear._verify_gdn.ready[width]
            assert scan.call_args.kwargs["compact_decode"]
            assert gate.call_args.kwargs["compact_decode"]
            if committed < width:
                # The pair's first shadow comparison runs both projections.
                assert gate.call_count == scan.call_count == 1
                expected_calls = 2 if use_bank and width == 2 else 1
                assert qmv.call_count == (expected_calls if use_bank else 5)
                if use_bank:
                    assert bank.ready[width]
            roots = [actual]
            runtime.extend_forward_eval_outputs(roots)
            mx.eval(*roots)
            _assert_same_bits(actual, expected)
            if width == 3 and committed == 1:
                # Only the candidate runs the fused norm at q=3. A late
                # failure must leave exactly one usable reference stash.
                monkeypatch.setattr(linear._verify_gdn, "ready", {})
                retry, fallback = make_wrapper(conv, recurrent)
                with patch.object(
                    lazy,
                    "qwen4_prefill_norm_gate",
                    side_effect=RuntimeError("norm failed"),
                ):
                    _assert_same_bits(retry(x), expected)
                assert linear._verify_gdn.ready == {3: False}
                assert len(fallback.spec_verify_stash.layers) == 1
                assert apply_spec_decode_acceptance(fallback, lazy, [committed])
            _assert_same_bits(new.conv_states[0][2:3], conv)
            _assert_same_bits(new.recurrent_states[0][2:3], recurrent)
            (saved,) = new.spec_verify_stash.layers
            (original,) = old.spec_verify_stash.layers
            for name in ("mixed_qkv", "q", "k", "v", "g", "beta"):
                _assert_same_bits(getattr(saved, name), getattr(original, name))
            # The packed scan has its own reduction. Compare its inputs to
            # the actual serial decode chain, including the rolling conv tail.
            serial, _ = make_wrapper(conv, recurrent)
            set_context(
                replace(ctx, cu_seqlens=[0, 1], num_decode_tokens=1, verify_window_q=1)
            )
            with patch.object(
                lazy, "try_recurrent_decode", wraps=lazy.try_recurrent_decode
            ) as decode:
                for j in range(width):
                    row = mx.contiguous(x[:, j : j + 1])
                    serial(row)
                    request = decode.call_args.args[0]
                    _assert_same_bits(
                        saved.mixed_qkv[:, j : j + 1], inner.in_proj_qkv(row)
                    )
                    for name in ("q", "k", "v", "g", "beta"):
                        _assert_same_bits(
                            getattr(saved, name)[:, j : j + 1], getattr(request, name)
                        )
            set_context(ctx)
            for cache, roots in ((old, None), (new, [])):
                assert apply_spec_decode_acceptance(
                    cache, fast._gdn_lazy, [committed], rescan_roots=roots
                ) == (committed < width)
                assert cache.spec_verify_stash is None
                if roots:
                    mx.async_eval(*roots)
            # Drain immediately without a host read of the corrected state.
            new.apply_pending_states()
            _assert_same_bits(new.conv_states[0][2:3], old.pending_conv_state(0, slots))
            _assert_same_bits(
                new.recurrent_states[0][2:3],
                old.pending_recurrent_state(0, slots),
            )
    finally:
        clear_context()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Requires a Metal GPU")
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("use_bank", [False, True])
def test_qwen4_verify_qsa_matches_each_visible_prefix_and_raw_tail(
    width, monkeypatch, use_bank
):
    from vllm_metal.attention.impls import qsa_qk, qwen4_decode_input
    from vllm_metal.attention.impls.qwen4_verify import prepare_verify_window
    from vllm_metal.metal import get_ops

    # Isolate the bitwise projection check from the independent NAX
    # attention reduction, which rounds only after merging FP32 partials.
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_NAX", "0")
    bank = qwen4_decode_input._qsa
    monkeypatch.setattr(bank, "ready", {})
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK", str(int(use_bank)))
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    for check in (
        qsa._verify_inputs,
        qsa._verify_dense,
        qsa._verify_sparse,
        qsa_qk._verify_qk,
    ):
        monkeypatch.setattr(check, "ready", {})
    mx.random.seed(711)
    cfg = replace(
        _tiny_qwen4_config(),
        hidden_size=2048,
        ple_layer_ids=[],
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    )
    inner = Qwen4ExpAttention(cfg)
    inner.set_dtype(mx.bfloat16)
    for norm in (inner.q_norm, inner.k_norm):
        norm.weight = mx.random.normal((256,), dtype=mx.bfloat16)
    nn.quantize(inner, group_size=64, bits=8)
    inner.k_proj = _PrefillLinear(inner.k_proj)
    inner.v_proj = _PrefillLinear(inner.v_proj)
    inner.o_proj = _PrefillLinear(inner.o_proj)
    inner.indexer.index_qk_proj = _PrefillLinear(inner.indexer.index_qk_proj)
    inner.eval()
    plan = build_hybrid_runtime_plan(asdict(cfg), 2, (torch.bfloat16, torch.float32))

    def run(past, committed, *, serial=False, enabled=False):
        monkeypatch.setenv("VLLM_METAL_QWEN4_VERIFY_QSA_FUSED", str(int(enabled)))
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.bfloat16)
        pages = (past + width + 15) // 16
        initialize_hybrid_runtime(
            runtime, 4 * pages, block_size=16, num_kv_heads=2, head_dim=256
        )
        bank = runtime.kv_cache.layers[0]
        wrapper = qsa.QSAPagedAttentionWrapper(inner, bank)
        sizes = runtime.kv_group_block_sizes()
        # Disjoint, descending block tables exercise a nonadjacent page crossing.
        tables = [
            list(reversed(range(i * pages, (i + 1) * pages))) for i in range(len(sizes))
        ]
        mx.random.seed(past)
        x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
        for view, shape in (
            (bank.kv, (past, 2, 512)),
            (bank.raw_keys, (past % 4, 128)),
            (bank.compressed_keys, (past // 4, 128)),
        ):
            if shape[0]:
                view.write(
                    tables[view.group_index],
                    0,
                    mx.random.normal(shape, dtype=mx.bfloat16),
                )

        def forward(j, count):
            prepare_grouped(
                [(tables, past + j, count)],
                [],
                sizes,
                merge_verify_windows=True,
                slotless_groups=runtime.slotless_kv_groups,
            )
            try:
                ctx = get_context()
                assert ctx is not None
                ctx.qwen4_mtp_max_seqs = 1
                if enabled:
                    prepare_verify_window(ctx)
                out = wrapper(x[:, j : j + count])
                roots = [out]
                runtime.extend_forward_eval_outputs(roots)
                mx.eval(*roots)
                return out
            finally:
                clear_context()

        if serial:
            output = mx.concatenate([forward(j, 1) for j in range(width)], axis=1)
        else:
            output = forward(0, width)
            assert len(bank.verify_tails) == 1
            runtime.commit_verify_state([[0] * committed])
            assert not bank.verify_tails
        result = [
            output,
            bank.kv.read(
                tables[bank.kv.group_index],
                mx.arange(past, past + width, dtype=mx.int32),
            ),
        ]
        end = past + committed
        for view, count in ((bank.compressed_keys, end // 4), (bank.raw_keys, end % 4)):
            if count:
                result.append(view.read_prefix(tables[view.group_index], count))
        return [np.array(a.view(mx.uint16)) for a in result]

    # Dense, dense-to-sparse, sparse page crossing and a shared score span.
    for past, committed in ((2047, width), (2050, 1), (2063, width), (8192, width)):
        expected = run(past, committed)
        monkeypatch.setenv("VLLM_METAL_QSA_PAIRED_ATTN", "1")
        with (
            patch.object(qsa, "affine_q8_verify", wraps=qsa.affine_q8_verify) as qmv,
            patch.object(
                qsa, "run_paged_head_pairs", wraps=qsa.run_paged_head_pairs
            ) as pairs,
        ):
            actual = run(past, committed, enabled=True)
        if (past + 1) // 4 > 512:
            assert pairs.call_count == 1
            assert pairs.call_args.args[3] == list(range(past + 1, past + width + 1))
        else:
            assert not pairs.called
        assert qmv.call_count == (1 if use_bank else 5)
        check = qsa._verify_dense if past + width < 2052 else qsa._verify_sparse
        inputs = bank if use_bank else qsa._verify_inputs
        assert inputs.ready[width] and check.ready[width]
        if get_ops().nax_supported():
            assert qsa_qk._verify_qk.ready[width]
        for got, ref in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, ref)
        if committed == width:
            for got, ref in zip(actual, run(past, width, serial=True), strict=True):
                np.testing.assert_array_equal(got, ref)


def test_qsa_sparse_probe_and_cached_dispatch_use_the_same_reduction(monkeypatch):
    """Loading a disk prefix can make the first sparse verify a cold probe."""
    monkeypatch.setattr(qsa._verify_sparse, "ready", {})
    monkeypatch.setattr(qsa, "_verify_projection", lambda _, value: value)
    monkeypatch.setattr(qsa, "_gate_attention", lambda value, *a, **kw: value)
    with mx.stream(mx.cpu):
        x = mx.zeros((1, 2, 1))
        packed = mx.ones_like(x)
        probe = Mock(return_value=x)
        wrapper = SimpleNamespace(
            _inner=SimpleNamespace(
                indexer=SimpleNamespace(compress_ratio=4, block_topk=512), o_proj=None
            ),
            _layer_cache=None,
            _single_packed_attention=Mock(return_value=packed),
            _attend_verify_window=probe,
            _gather_decode=lambda row, verify: row.gate,
        )
        for _ in range(2):
            result = qsa.QSAPagedAttentionWrapper._verify_row(
                wrapper,
                ctx=None,
                x=x,
                q=x[:, None],
                gate=x,
                index_query=x,
                positions=None,
                past=4096,
                dense=0,
                kv_table=[],
                compressed_table=[],
                project=lambda y: y,
                verify_blocks=[None, None],
                verify_deferred=None,
                fused_verify=True,
            )
            assert result is packed
        probe.assert_called_once()


def test_gdn_checkpoint_slots_follow_scan_planes():
    from vllm_metal.attention.impls.qwen4_gdn_prefill import _checkpoint_layout

    cuts = [(1, 16, (8,)), (0, 16, (3,))]
    # Convolution gathers in input order, but each scan emits its live row first.
    assert _checkpoint_layout(cuts, [6, 2], 32, 0) == ([16], [8, 3], [6, 3, 2, 8])
    assert _checkpoint_layout(cuts[:1], [6, 2], 32, 0) is None


def test_gdn_prompt_checkpoint_matches_standalone_prefix():
    """Stop inside a scan without changing the live rows or checkpoint decay."""
    if mx.default_device() != mx.gpu or not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    from vllm_metal.attention.impls.qwen4_gdn_prefill import _run_blocks

    def sample(shape, key):
        return mx.random.normal(shape, key=mx.random.key(key))

    # Three 16-row tiles give two distinct interior checkpoints.
    qk = (sample((3, 16, 32, 128), 0) / 16).astype(mx.bfloat16)
    v = sample((1, 48, 32, 128), 1).astype(mx.bfloat16)
    g = mx.sigmoid(sample((1, 48, 32), 2))
    beta = mx.sigmoid(sample((1, 48, 32), 3)).astype(mx.bfloat16)
    state = sample((1, 32, 128, 128), 4)
    out, states = _run_blocks(qk, v, g, beta, state, 48, (16, 32))
    for index, end in enumerate((48, 16, 32)):
        prefix, stop = _run_blocks(
            qk[: end // 16], v[:, :end], g[:, :end], beta[:, :end], state, end
        )
        assert mx.array_equal(out[:, :end], prefix).item()
        assert mx.array_equal(states[index : index + 1], stop).item()

    # A neighboring sequence must not consume the first lane's history
    # or overwrite either of its checkpoints.
    joint, saved = _run_blocks(
        mx.concatenate([qk, qk]),
        mx.concatenate([v, v], axis=1),
        mx.concatenate([g, g], axis=1),
        mx.concatenate([beta, beta], axis=1),
        mx.concatenate([-state, state]),
        96,
        (16, 32),
    )
    assert mx.array_equal(joint[:, 48:], out).item()
    assert mx.array_equal(saved[3:], states).item()


def test_ple_prompt_preserves_dilated_history_and_silu_rounding():
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires a Metal GPU")
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm

    from vllm_metal.attention.impls.ple import _try_prompt_conv
    from vllm_metal.attention.impls.qwen4_hc_up_mix import prefill_group_norm
    from vllm_metal.metal import get_ops

    norm = Qwen4ExpRMSNorm(4096, group_size=2048)
    conv = nn.Conv1d(4096, 4096, 4, dilation=3, groups=4096, bias=False)
    layer = SimpleNamespace(conv1d=conv, short_conv_state_len=9)

    def sample(shape, key):
        return mx.random.normal(shape, key=mx.random.key(key)).astype(mx.bfloat16)

    norm.weight = sample((4096,), 1)
    conv.weight = sample(conv.weight.shape, 2)
    history, gated = sample((1, 9, 4096), 3), sample((1, 16, 4096), 4)
    actual = prefill_group_norm(norm, gated)
    expected = norm(gated)
    assert mx.array_equal(actual, expected).item()
    ref = gated + nn.silu(conv(mx.concatenate([history, expected], axis=1)))
    # A sibling can submit the state pool before this layer's output.
    pool = mx.concatenate([mx.zeros_like(history), history])
    ids = mx.array([1], mx.int32)
    prompt = _try_prompt_conv(layer, actual, pool[ids], gated)
    assert prompt is not None
    result, tail = prompt
    written = get_ops().gdn_state_scatter(pool, tail, ids)
    mx.eval(written)
    assert mx.array_equal(written[ids], actual[:, -history.shape[1] :]).item()
    assert mx.array_equal(result, ref).item()
