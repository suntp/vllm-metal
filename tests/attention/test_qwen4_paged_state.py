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
    QSAKVCache,
    Qwen4ExpDecoderLayer,
    Qwen4ExpModel,
)
from mlx_vlm.models.qwen4_moe.config import TextConfig
from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.request import Request

from tests.stub_runner import initialize_hybrid_runtime, make_stub_runner
from vllm_metal.attention.caches.qsa import QSAMRoPE
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    get_context,
    prepare_grouped,
    set_context,
)
from vllm_metal.attention.impls import qsa
from vllm_metal.attention.impls.qwen4_prefill import (
    _PackedProjection,
    _project_narrow_prefill,
    install_qwen4_prefill,
)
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


def test_narrow_prefill_preserves_rows_across_a_partial_tile() -> None:
    # One channel suffices to catch leaked padding and changes to row order.
    rows = mx.arange(2049).reshape(1, -1, 1)
    project = Mock(side_effect=lambda x: x + 1)
    actual = _project_narrow_prefill(project, rows)
    assert [c.args[0].shape[1] for c in project.call_args_list] == [2048, 1025]
    np.testing.assert_array_equal(actual, rows + 1)


def test_qwen4_packed_decode_projection_matches_singleton_rows() -> None:
    # Model a projection whose original arithmetic depends on the input width.
    project = _PackedProjection(Mock(side_effect=lambda rows: rows + rows.shape[1]))
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[10, 11, 12, 13],
        cu_seqlens=[0, 1, 2, 3, 4],
        num_decode_requests=4,
        num_decode_tokens=4,
    )
    set_context(ctx)
    try:
        with (
            mx.stream(mx.cpu),
            patch(
                "vllm_metal.attention.impls.qwen4_prefill._target_verify_linear",
                side_effect=lambda _linear, x: x + 1,
            ),
        ):
            rows = mx.arange(4).reshape(1, 4, 1)
            np.testing.assert_array_equal(project(rows), rows + 1)

            ctx.offsets = [10, 11, 0]
            ctx.cu_seqlens = [0, 1, 2, 4]
            ctx.num_decode_requests = ctx.num_decode_tokens = 2
            np.testing.assert_array_equal(
                project(rows), rows + mx.array([1, 1, 2, 2])[None, :, None]
            )
    finally:
        clear_context()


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
    expected = mlp.switch_mlp(x, choices)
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
            np.testing.assert_allclose(mixed, expected, atol=1e-4, rtol=1e-4)

            ctx.offsets = [63, 63]
            ctx.cu_seqlens = [0, 1, 2]
            ctx.num_decode_requests = ctx.num_decode_tokens = 2
            mm.reset_mock()
            mlp.gate(x[:, :2])
            mm.assert_not_called()
        np.testing.assert_allclose(result, expected, atol=1e-4, rtol=1e-4)
    finally:
        clear_context()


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


@pytest.mark.parametrize("with_image", [False, True])
def test_qsa_prefill_and_decode_cross_compression_groups_and_pages(
    with_image: bool,
) -> None:
    mx.random.seed(0)
    config = _tiny_qwen4_config()
    layers = [Qwen4ExpDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    layer = layers[1]
    layer.eval()
    layer.set_dtype(mx.float16)
    hidden = mx.random.normal((1, 25, config.hidden_size)).astype(mx.float16)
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
    params = SamplingParams(max_tokens=2)
    request = Request("a", list(range(23)), params, None)
    ratio = config.indexer_compress_ratio
    mrope = QSAMRoPE(positions[..., :23], -15, ratio) if with_image else None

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
    rest = step(14)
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
