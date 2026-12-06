# SPDX-License-Identifier: Apache-2.0
"""Qwen4 layer parity across scheduler cache allocation and reuse."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
from mlx_vlm.models.qwen4_exp.language import (
    QSAKVCache,
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedDeltaNet,
)
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.models.switch_layers import SwitchGLU
from mlx_vlm.speculative.ops.linear import _target_verify_linear
from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.request import Request

from tests.stub_runner import initialize_hybrid_runtime, make_stub_runner
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    get_context,
    prepare_grouped,
    set_context,
)
from vllm_metal.attention.impls.affine_q4_moe import affine_q4_switch_glu
from vllm_metal.attention.impls.affine_q6 import affine_q6_verify
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper, _GDNForwardState
from vllm_metal.attention.impls.qsa import _positions, _select_blocks
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime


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


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal affine kernels")
def test_q6_verify_head_matches_one_row_projections() -> None:
    mx.random.seed(13)
    linear = nn.Linear(2048, 128, bias=False)
    linear.set_dtype(mx.bfloat16)
    head = linear.to_quantized(group_size=64, bits=6)
    rows = mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)

    expected = mx.concatenate([head(rows[:, i : i + 1]) for i in range(3)], axis=1)
    actual = affine_q6_verify(head, rows)
    assert actual is not None
    np.testing.assert_array_equal(
        actual.astype(mx.float32), expected.astype(mx.float32)
    )
    np.testing.assert_array_equal(
        actual.astype(mx.float32), _target_verify_linear(head, rows).astype(mx.float32)
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal affine kernels")
def test_q4_routed_verify_matches_unsorted_gather() -> None:
    mx.random.seed(15)
    switch = SwitchGLU(512, 512, 4)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=64, bits=4)
    x = mx.random.normal((1, 3, 512)).astype(mx.bfloat16)
    indices = mx.array([[[2, 0], [3, 2], [0, 2]]], dtype=mx.uint32)

    actual = affine_q4_switch_glu(switch, x, indices)
    assert actual is not None
    expected = Qwen3_5BatchInvariantForward()._switch_glu(switch, x, indices)
    np.testing.assert_array_equal(
        actual.astype(mx.float32), expected.astype(mx.float32)
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal affine kernels")
@pytest.mark.parametrize(
    "cu_seqlens", [(0, 3), (0, 4, 8, 12, 15)], ids=["short", "ragged"]
)
def test_qwen4_verify_projections_preserve_row_order(
    cu_seqlens: tuple[int, ...],
) -> None:
    mx.random.seed(12)
    config = replace(
        _tiny_qwen4_config(),
        hidden_size=512,
        linear_num_value_heads=4,
        linear_value_head_dim=128,
    )
    inner = Qwen4ExpGatedDeltaNet(config)
    inner.set_dtype(mx.bfloat16)
    for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
        setattr(inner, name, getattr(inner, name).to_quantized(group_size=64, bits=8))
    cache = PagedStateCache(([mx.zeros((4, 3, inner.conv_dim))],))
    wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
    rows = cu_seqlens[-1]
    requests = len(cu_seqlens) - 1
    x = mx.random.normal((1, rows, config.hidden_size)).astype(mx.bfloat16)
    state = _GDNForwardState(
        x=x,
        cu_seqlens=list(cu_seqlens),
        num_requests=requests,
        total_tokens=rows,
        slot_ids=list(range(requests)),
        num_decode_requests=requests,
        is_spec_verify=True,
    )
    assert (
        wrapper._project_verify(state, x, inner.in_proj_qkv, inner.in_proj_z)
        is not None
    )
    qkv, z, _, _ = wrapper._project_inputs(state)
    expected_qkv = _target_verify_linear(inner.in_proj_qkv, x)
    expected_z = _target_verify_linear(inner.in_proj_z, x).reshape(z.shape)
    y = mx.random.normal((rows, inner.num_v_heads, inner.head_v_dim)).astype(
        mx.bfloat16
    )
    out = wrapper._project_output(y, z, state)
    normed = inner.norm(y[None], expected_z).reshape(1, rows, -1)
    expected_out = _target_verify_linear(inner.out_proj, normed)
    for actual, expected in ((qkv, expected_qkv), (z, expected_z), (out, expected_out)):
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )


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


def test_qsa_prefill_and_decode_cross_compression_groups_and_pages() -> None:
    mx.random.seed(0)
    config = _tiny_qwen4_config()
    layers = [Qwen4ExpDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    layer = layers[1]
    layer.eval()
    layer.set_dtype(mx.float16)
    hidden = mx.random.normal((1, 25, config.hidden_size)).astype(mx.float16)
    expected = layer.self_attn(hidden, mask="causal", cache=QSAKVCache())
    mx.eval(expected)

    plan = build_hybrid_runtime_plan(
        asdict(config), config.num_hidden_layers, (torch.float16, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float16)
    cache_config = initialize_hybrid_runtime(
        runtime, 16, block_size=16, head_dim=config.head_dim
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=4096,
        scheduler_block_size=4096,
        hash_block_size=4096,
        enable_caching=False,
    )
    assert runtime.patch_model(SimpleNamespace(layers=layers)) == 3
    request = Request("a", list(range(23)), SamplingParams(max_tokens=2), None)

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
            output = layer.self_attn(hidden[:, start : start + count])
            outputs = [output]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs)
        finally:
            clear_context()
        request.num_computed_tokens += count
        return output

    first = step(5)
    # Give B its own allocation before A crosses the logical page boundary.
    other = Request("b", [3, 1], SamplingParams(max_tokens=1), None)
    assert manager.allocate_slots(other, 2) is not None
    rest = step(18)
    attention_group = next(
        i
        for i, group in enumerate(cache_config.kv_cache_groups)
        if "layers.1.self_attn" in group.layer_names
    )
    first_block, second_block = manager.get_block_ids("a")[attention_group]
    assert second_block != first_block + 1
    outputs = [first, rest]
    for token in (23, 24):
        request.append_output_token_ids(token)
        outputs.append(step(1, decode=True))
    np.testing.assert_allclose(
        mx.concatenate(outputs, axis=1), expected, atol=1e-3, rtol=2e-3
    )


def test_qsa_batched_scoring_preserves_decode_block_order() -> None:
    mx.random.seed(34)
    config = replace(
        _tiny_qwen4_config(),
        indexer_head_dim=128,
        indexer_n_heads=4,
        indexer_budget=2048,
    )
    indexer = Qwen4ExpDecoderLayer(config, 1).self_attn.indexer
    past = 2176
    queries = mx.random.normal((3, 4, 128)).astype(mx.bfloat16)
    keys = mx.random.normal((past // indexer.compress_ratio, 128)).astype(mx.bfloat16)
    positions = _positions(past, past + queries.shape[0])
    batched = _select_blocks(
        indexer,
        queries,
        keys,
        positions,
        positions[0] + 1,
        key_len=past + queries.shape[0],
        batch_single_queries=True,
    ).selected_blocks
    serial = []
    for i in range(queries.shape[0]):
        row = positions[..., i : i + 1]
        serial.append(
            _select_blocks(
                indexer, queries[i : i + 1], keys, row, row[0] + 1, key_len=past + i + 1
            ).selected_blocks
        )
    np.testing.assert_array_equal(batched, mx.concatenate(serial, axis=1))


def test_qwen4_partial_accept_keeps_only_committed_state() -> None:
    mx.random.seed(8)
    # Verify the accepted prefix in two scheduler-backed GDN layers.
    config = replace(
        _tiny_qwen4_config(),
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
    )
    layers = [Qwen4ExpDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    for layer in layers:
        layer.eval()
    plan = build_hybrid_runtime_plan(
        asdict(config), config.num_hidden_layers, (torch.float32, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
    cache_config = initialize_hybrid_runtime(
        runtime, 20, block_size=16, head_dim=config.head_dim, lookahead=3
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=4096,
        scheduler_block_size=4096,
        hash_block_size=4096,
        enable_caching=False,
    )
    assert runtime.patch_model(SimpleNamespace(layers=layers)) == 4
    prompt = list(range(17))
    verified = Request("verified", prompt, SamplingParams(max_tokens=8), None)
    replay = Request("replay", prompt, SamplingParams(max_tokens=8), None)
    embeddings = mx.random.normal(
        (config.vocab_size, config.hc_count * config.hidden_size)
    )

    def step(
        request: Request,
        tokens: list[int],
        *,
        decode: bool = False,
        keep: int | None = None,
    ) -> mx.array:
        start = request.num_computed_tokens
        count = len(tokens)
        assert manager.allocate_slots(request, count) is not None
        blocks = manager.get_block_ids(request.request_id)
        tables = [blocks[i] for i in runtime.kv_scheduler_group_indices()]
        prepare_grouped(
            [(tables, start, count)] if decode else [],
            [] if decode else [(tables, count, start)],
            runtime.kv_group_block_sizes(),
            merge_verify_windows=True,
            slotless_groups=runtime.slotless_kv_groups,
        )
        ctx = get_context()
        assert ctx is not None
        ctx.ngram_context = [
            list(
                request.all_token_ids[max(0, start - runtime.ngram_context_len) : start]
            )
        ]
        runtime.begin_speculative_step()
        runtime.populate_step_context(
            req_ids=[request.request_id],
            ctx=ctx,
            state_block_ids=[
                [blocks[i] for i in runtime.state_scheduler_group_indices()]
            ],
            step_positions=[(start, count)],
        )
        try:
            ids = mx.array([tokens], dtype=mx.int32)
            hidden = embeddings[ids]
            for layer in layers:
                hidden = layer(hidden, ids, None, None, None)
            outputs = [hidden]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs)
        finally:
            clear_context()
        if decode:
            runtime.commit_speculative_step([count if keep is None else keep])
        request.num_computed_tokens += count if keep is None else keep
        return hidden

    for request in (verified, replay):
        step(request, prompt[:8])
        step(request, prompt[8:])
        request.append_output_token_ids([17, 18, 19])

    # The current input and the first draft commit. Drafts at 19 and 20
    # are discarded. At length 19 the open QSA group still needs row 16,
    # which a four-row ring would have overwritten with row 20.
    proposed = step(verified, [17, 18, 55, 56], decode=True, keep=2)
    replayed = mx.concatenate(
        [step(replay, [token], decode=True) for token in (17, 18)], axis=1
    )
    np.testing.assert_allclose(proposed[:, :2], replayed, atol=3e-5, rtol=3e-5)
    # In per-request mode GDN can keep compact updates until the next
    # forward. Flush them before inspecting the physical scheduler slabs.
    runtime.state_manager.apply_pending_states()
    blocks = [
        manager.get_block_ids(request.request_id) for request in (verified, replay)
    ]
    groups = runtime.state_scheduler_group_indices()
    for cache, kind in (
        (runtime.state_cache, "GDN"),
        (runtime._state_caches[1], "PLE"),
    ):
        for states in (cache.conv_states, cache.recurrent_states):
            for layer, state in enumerate(states):
                group = groups[cache.layer_group_ordinal(layer)]
                left, right = (ids[group][0] for ids in blocks)
                np.testing.assert_allclose(
                    state[left],
                    state[right],
                    atol=3e-5,
                    rtol=3e-5,
                    err_msg=f"{kind} state",
                )

    qsa = runtime.kv_cache.layers[0]

    def table(view, ids):
        return ids[runtime.kv_scheduler_group_indices()[view.group_index]]

    raw = [
        qsa.raw_keys.read(table(qsa.raw_keys, ids), mx.arange(16, 19)) for ids in blocks
    ]
    np.testing.assert_allclose(*raw, atol=3e-5, rtol=3e-5, err_msg="QSA raw tail")

    # The replacement closes the open group. Compare both index and attention
    # caches as well as outputs after the rejected K/V has been overwritten.
    np.testing.assert_allclose(
        step(verified, [19], decode=True),
        step(replay, [19], decode=True),
        atol=3e-5,
        rtol=3e-5,
        err_msg="output after replacing a rejected draft",
    )
    for cache, length in ((qsa.compressed_keys, 5), (qsa.kv, 20)):
        rows = [cache.read_prefix(table(cache, ids), length) for ids in blocks]
        np.testing.assert_allclose(
            *rows, atol=3e-5, rtol=3e-5, err_msg="QSA committed rows"
        )
