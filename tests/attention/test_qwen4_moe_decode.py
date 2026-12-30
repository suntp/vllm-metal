# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity with ordinary decode and original MTP MoE paths."""

from dataclasses import replace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpModel, Qwen4ExpSparseMoeBlock
from mlx_vlm.models.qwen4_moe.config import TextConfig

from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_moe_decode as decode
from vllm_metal.attention.impls.qwen4_prefill import (
    _unwrap_projection,
    _VerifyMoe,
    install_qwen4_prefill,
)
from vllm_metal.attention.impls.qwen4_verify import prepare_verify_window

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Requires a Metal GPU"
)


@pytest.fixture(scope="module")
def moe():
    mx.random.seed(41)
    model = Qwen4ExpModel(
        TextConfig(
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            vocab_size=64,
            num_experts=16,
            num_experts_per_tok=8,
        )
    )
    block = model.layers[0].mlp
    block.gate = nn.Linear(2048, 256, bias=False)
    block.set_dtype(mx.bfloat16)
    nn.quantize(block.switch_mlp, group_size=64, bits=4)
    nn.quantize(block.shared_expert, group_size=128, bits=8)
    block.shared_expert_gate = block.shared_expert_gate.to_quantized(
        group_size=64, bits=8
    )
    # Tile after mx.quantize to avoid constructing 256 dense experts. Vary
    # the scales so each expert still has distinct weights at the real strides.
    switch = block.switch_mlp
    block.num_experts = switch.num_experts = 256
    for proj in (switch.gate_proj, switch.up_proj, switch.down_proj):
        for key in ("weight", "scales", "biases"):
            proj[key] = mx.tile(proj[key], (16, 1, 1))
        proj.scales = proj.scales * mx.random.uniform(
            low=0.75, high=1.25, shape=(256, 1, 1), dtype=mx.bfloat16
        )
    model.eval()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("VLLM_METAL_QWEN4_MOE_PREFILL", "0")
        env.delenv("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", raising=False)
        install_qwen4_prefill(model)
    return block


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.delenv("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", raising=False)
    monkeypatch.setattr(decode, "_ready", None)
    context = PagedAttentionContext(
        slot_mapping=[17],
        offsets=[17],
        cu_seqlens=[0, 1],
        num_decode_requests=1,
        num_decode_tokens=1,
    )
    set_context(context)
    try:
        yield context
    finally:
        clear_context()


def test_decode_is_bitwise_equal_to_composed_block(moe, ctx):
    # Exercise both the first-call check and subsequent asynchronous launches.
    with patch.object(decode, "_decode", wraps=decode._decode) as launch:
        for seed in (3, 79, 2026):
            mx.random.seed(seed)
            x = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
            expected = Qwen4ExpSparseMoeBlock.__call__(moe, x)
            actual = moe(x)
            assert decode._ready is True
            np.testing.assert_array_equal(
                actual.view(mx.uint16), expected.view(mx.uint16)
            )
            logits = decode._router(x, moe.gate.inner.weight)
            np.testing.assert_array_equal(
                logits.view(mx.uint16), moe.gate(x).view(mx.uint16)
            )
        assert launch.call_count == 3  # Stock fallback would mask a broken kernel.


def _router_reference(logits):
    probs = mx.softmax(logits, axis=-1, precise=True)
    ids = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
    scores = mx.take_along_axis(probs, ids, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    return ids, scores


@pytest.mark.parametrize("ties", [False, True])
def test_folded_router_keeps_argpartition_order_and_bf16_scores(
    moe, ctx, monkeypatch, ties
):
    # Eight distinct winners in one SIMD lane, or a tie across the cutoff.
    logits = np.zeros(256, dtype=np.float32)
    if not ties:
        logits[[0, 1, 2, 3, 128, 129, 130, 131]] = [1, 4, 2, 3, 2.5, 1.5, 3.5, 0.5]
    logits = mx.array(logits, dtype=mx.bfloat16).reshape(1, 1, 256)
    ids, scores = _router_reference(logits)

    plan = decode._build_plan(moe, _unwrap_projection)
    assert plan is not None
    x = mx.ones((1, 1, 2048), dtype=mx.bfloat16)
    _, selected, normalized = decode._gate_up(plan, x, logits)
    np.testing.assert_array_equal(selected, ids)
    np.testing.assert_array_equal(normalized.view(mx.uint16), scores.view(mx.uint16))

    # Force the same logits through the complete block, including the
    # independent selection performed by each routed SIMD group.
    weight = mx.pad(logits.reshape(256, 1), [(0, 0), (0, 2047)])
    # The fixture is module scoped; restore the parameter item explicitly
    # (monkeypatch would delete the MLX module item on undo).
    router = moe.gate.inner
    original = router["weight"]
    router["weight"] = weight
    try:
        expected = Qwen4ExpSparseMoeBlock.__call__(moe, x)
        actual = moe(x)
    finally:
        router["weight"] = original
    assert decode._ready is True
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.parametrize("width", [2, 3, 4, 5, 8])
def test_batch_decode_matches_packed_router_experts_and_scores(
    moe, ctx, width, monkeypatch
):
    monkeypatch.setattr(decode._batch, "ready", {})
    batch = replace(
        ctx,
        slot_mapping=list(range(width)),
        offsets=list(range(15, 15 + width)),
        num_decode_requests=width,
        num_decode_tokens=width,
        cu_seqlens=list(range(width + 1)),
    )
    set_context(batch)
    plan = decode._plan_for(moe, _unwrap_projection)
    with patch.object(decode, "_batch_decode", wraps=decode._batch_decode) as launch:
        for seed in (3, 79, 2026):
            mx.random.seed(seed)
            x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
            ref = Qwen4ExpSparseMoeBlock.__call__(moe, x)
            actual = moe(x)
            assert decode._batch.ready[width]
            np.testing.assert_array_equal(actual.view(mx.uint16), ref.view(mx.uint16))
            logits = moe.gate(x)
            _, indices, scores = decode._gate_up(plan, x, logits, decode._TOP_K)
            expected_ids, expected_scores = _router_reference(logits)
            np.testing.assert_array_equal(indices, expected_ids)
            np.testing.assert_array_equal(
                scores.view(mx.uint16), expected_scores.view(mx.uint16)
            )
        assert launch.call_count == 3
        for other in (
            replace(batch, verify_window_q=2),
            replace(batch, num_decode_requests=width - 1),
            replace(batch, segment_positions=[]),
        ):
            set_context(other)
            moe(x)
        set_context(replace(batch, qwen4_mtp_max_seqs=width + 1))
        moe(x)
        set_context(batch)
        monkeypatch.setenv("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", "0")
        moe(x)
        assert launch.call_count == 4


@pytest.mark.parametrize("prompt", [1, 3, 129])
def test_packed_prefill_moe_matches_reference(moe, ctx, monkeypatch, prompt):
    from vllm_metal.attention.impls import qwen4_prefill
    from vllm_metal.metal import get_ops

    if not get_ops().nax_supported():
        pytest.skip("Requires tensor units")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MOE_PREFILL", "1")
    monkeypatch.setattr(qwen4_prefill._matrix_experts, "ready", {})
    monkeypatch.setattr(qwen4_prefill._vector_experts, "ready", {})
    step = replace(ctx, offsets=[17, 0], cu_seqlens=[0, 1, prompt + 1])
    set_context(step)
    x = mx.random.normal(
        (1, prompt + 1, 2048), dtype=mx.bfloat16, key=mx.random.key(929)
    )
    expected = Qwen4ExpSparseMoeBlock.__call__(moe, x)
    with patch.object(
        qwen4_prefill, "try_fused_experts", wraps=qwen4_prefill.try_fused_experts
    ) as launch:
        result = moe(x)
    launch.assert_called_once()
    if prompt > 1:
        assert qwen4_prefill._matrix_experts.ready == {8: True}
        assert not qwen4_prefill._vector_experts.ready
    else:
        assert 8 in qwen4_prefill._vector_experts.ready
        assert not qwen4_prefill._matrix_experts.ready
    for out in (result, moe(x)):
        np.testing.assert_array_equal(out.view(mx.uint16), expected.view(mx.uint16))


def test_mixed_and_verify_steps_keep_the_stock_call(moe, ctx, monkeypatch):
    # Isolate decode eligibility. A prompt slice can use prefill fusion.
    monkeypatch.setenv("VLLM_METAL_QWEN4_MOE_PREFILL", "0")
    x = mx.ones((1, 1, 2048), dtype=mx.bfloat16)
    mixed = replace(ctx, offsets=[17, 0], cu_seqlens=[0, 1, 2])
    with (
        patch.object(Qwen4ExpSparseMoeBlock, "__call__", return_value=x) as stock,
        patch.object(
            decode, "_decode", side_effect=AssertionError("unexpected fusion")
        ),
    ):
        for context, inputs in (
            (replace(ctx, num_decode_tokens=0, num_decode_requests=0), x),
            (mixed, x),  # A singleton slice of a mixed step.
            (
                replace(ctx, num_decode_tokens=3, cu_seqlens=[0, 3], verify_window_q=3),
                x,
            ),
            (
                replace(ctx, num_decode_tokens=2, cu_seqlens=[0, 2]),
                mx.tile(x, (1, 2, 1)),
            ),
            (
                replace(
                    mixed,
                    num_decode_tokens=2,
                    num_decode_requests=2,
                    offsets=[17, 19, 0],
                    cu_seqlens=[0, 1, 2, 3],
                ),
                mx.tile(x, (1, 2, 1)),
            ),
            (ctx, x.astype(mx.float16)),
            (ctx, mx.tile(x, (4, 1, 1))),
        ):
            set_context(context)
            assert moe(inputs) is x
            stock.assert_called_once_with(inputs)
            stock.reset_mock()
        set_context(ctx)
        monkeypatch.setenv("VLLM_METAL_QWEN4_MOE_DECODE_FUSED", "0")
        assert moe(x) is x


@pytest.mark.parametrize("fast_host", ["0", "1"])
def test_cached_plan_does_not_bypass_changed_quantization(
    moe, ctx, monkeypatch, fast_host
):
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", fast_host)
    ctx.prepare_qwen4_decode()
    x = mx.ones((1, 1, 2048), dtype=mx.bfloat16)
    monkeypatch.setattr(decode, "_ready", True)
    with (
        patch.object(Qwen4ExpSparseMoeBlock, "__call__", return_value=x) as stock,
        patch.object(decode, "_decode", return_value=x) as launch,
    ):
        moe(x)
        launch.assert_called_once()
        stock.assert_not_called()
        monkeypatch.setattr(moe.shared_expert_gate, "group_size", 128)
        moe(x)
        stock.assert_called_once_with(x)
        launch.assert_called_once()


@pytest.mark.parametrize("failure", ["runtime", "mismatch"])
def test_first_call_failure_disables_decode_and_returns_stock(moe, ctx, failure):
    x = mx.ones((1, 1, 2048), dtype=mx.bfloat16)
    expected = Qwen4ExpSparseMoeBlock.__call__(moe, x)
    with patch.object(decode, "_decode", return_value=expected + 1) as launch:
        if failure == "runtime":
            launch.side_effect = RuntimeError("build failed")
        for _ in range(2):
            np.testing.assert_array_equal(
                moe(x).view(mx.uint16), expected.view(mx.uint16)
            )
        assert launch.call_count == 1
    assert decode._ready is False


@pytest.fixture
def verify_moe(moe, ctx, monkeypatch):
    # Reuse the quantized 256-expert banks with the MTP installation class.
    monkeypatch.setattr(moe, "__class__", _VerifyMoe)
    ctx.qwen4_mtp_max_seqs = 1
    monkeypatch.setenv("VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", "1")
    monkeypatch.setattr(decode._verify, "ready", {})
    for width in (2, 3):
        monkeypatch.setattr(decode._batch_verify(width), "ready", {})
    return moe


@pytest.mark.parametrize("width", [2, 3])
def test_verify_moe_matches_original_window_and_serial_decode(
    verify_moe, ctx, width, monkeypatch
):
    block = verify_moe
    window = replace(
        ctx, num_decode_tokens=width, cu_seqlens=[0, width], verify_window_q=width
    )
    key = "VLLM_METAL_QWEN4_VERIFY_MOE_FUSED"
    for seed in (53, 86, 227):
        mx.random.seed(seed)
        x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
        set_context(ctx)
        serial = mx.concatenate([block(x[:, j : j + 1]) for j in range(width)], axis=1)
        set_context(replace(window))
        monkeypatch.setenv(key, "0")
        expected = block(x)
        monkeypatch.setenv(key, "1")
        prepare_verify_window(window)
        set_context(window)
        with patch.object(decode, "_decode", wraps=decode._decode) as launch:
            actual = block(x)
        launch.assert_called_once()
        assert decode._verify.ready[width]
        for ref in (expected, serial):
            np.testing.assert_array_equal(actual.view(mx.uint16), ref.view(mx.uint16))

        # Check routing independently, including each row's BF16 normalization.
        plan = decode._plan_for(block, _unwrap_projection)
        logits = decode._router(x, plan.router)
        _, selected, normalized = decode._gate_up(plan, x, logits)
        for j in range(width):
            row = block.gate(mx.contiguous(x[:, j : j + 1]))
            np.testing.assert_array_equal(
                logits[:, j : j + 1].view(mx.uint16), row.view(mx.uint16)
            )
            ids, scores = _router_reference(row)
            np.testing.assert_array_equal(selected[:, j : j + 1], ids)
            np.testing.assert_array_equal(
                normalized[:, j : j + 1].view(mx.uint16), scores.view(mx.uint16)
            )


@pytest.mark.parametrize("failure", ["runtime", "mismatch"])
def test_verify_failure_keeps_old_router_and_does_not_disable_decode(
    verify_moe, ctx, failure
):
    x = mx.random.normal((1, 2, 2048), dtype=mx.bfloat16)
    set_context(replace(ctx, num_decode_tokens=2, cu_seqlens=[0, 2], verify_window_q=2))
    expected = verify_moe._route_verify_window(x)
    with patch.object(decode, "_decode", return_value=expected + 1) as launch:
        if failure == "runtime":
            launch.side_effect = RuntimeError("build failed")
        for _ in range(2):
            np.testing.assert_array_equal(
                verify_moe(x).view(mx.uint16), expected.view(mx.uint16)
            )
        launch.assert_called_once()
    assert decode._verify.ready == {2: False}
    assert decode._ready is None


@pytest.fixture
def paired_window(ctx):
    return replace(
        ctx,
        offsets=[13, 31, 57, 92],
        slot_mapping=list(range(8)),
        num_decode_requests=4,
        num_decode_tokens=8,
        verify_window_q=2,
        cu_seqlens=[0, 2, 4, 6, 8],
        qwen4_mtp_max_seqs=4,
    )


@pytest.mark.parametrize(
    ("requests", "width"), [(2, 3), (3, 2), (4, 2), (5, 2), (5, 3)]
)
def test_verify_pairs_preserve_depth_projections_and_request_order(
    verify_moe, paired_window, monkeypatch, requests, width
):
    total = requests * width
    window = replace(
        paired_window,
        offsets=list(range(requests)),
        slot_mapping=list(range(total)),
        num_decode_requests=requests,
        num_decode_tokens=total,
        verify_window_q=width,
        cu_seqlens=list(range(0, total + 1, width)),
        qwen4_mtp_max_seqs=requests + 2,
    )
    set_context(window)
    key = "VLLM_METAL_QWEN4_VERIFY_MOE_FUSED"
    for seed in (53, 86, 227):
        mx.random.seed(seed)
        x = mx.random.normal((1, total, 2048), dtype=mx.bfloat16)
        with patch.object(decode, "_gate_up", wraps=decode._gate_up) as gate:
            monkeypatch.setenv(key, "0")
            expected = verify_moe(x)
            gate.assert_not_called()
            monkeypatch.setenv(key, "1")
            actual = verify_moe(x)
            gate.assert_called_once()
        assert decode._batch_verify(width).ready[total]
        np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
        plan, inputs, logits, slots = gate.call_args.args
        assert slots == decode._TOP_K and inputs is x
        _, ids, scores = decode._gate_up(plan, x, logits, slots)
        for depth in range(width):
            rows = mx.take(x, mx.arange(depth, total, width), axis=1)
            ref = verify_moe.gate(rows)
            ref_ids, ref_scores = _router_reference(ref)
            np.testing.assert_array_equal(
                logits[:, depth::width].view(mx.uint16), ref.view(mx.uint16)
            )
            np.testing.assert_array_equal(ids[:, depth::width], ref_ids)
            np.testing.assert_array_equal(
                scores[:, depth::width].view(mx.uint16), ref_scores.view(mx.uint16)
            )


def test_verify_pairs_require_a_complete_text_window(verify_moe, paired_window):
    x = mx.random.normal((1, 8, 2048), dtype=mx.bfloat16)
    with patch.object(
        decode, "_verify_by_depth", side_effect=AssertionError("unexpected fusion")
    ):
        for ctx in (
            replace(paired_window, cu_seqlens=[0, 1, 4, 6, 8]),
            replace(paired_window, offsets=[13, 31, 57, 92, 0]),
            replace(paired_window, segment_positions=[]),
            replace(paired_window, qwen4_mtp_max_seqs=0),
            replace(paired_window, all_rows_consumed=True),
            replace(paired_window, qwen4_final_tail_rows=1),
        ):
            set_context(ctx)
            verify_moe(x)
    assert not decode._batch_verify(2).ready


def test_verify_pair_mismatch_disables_only_that_width(
    verify_moe, paired_window, monkeypatch
):
    x = mx.random.normal((1, 8, 2048), dtype=mx.bfloat16)
    set_context(paired_window)
    with monkeypatch.context() as env:
        env.setenv("VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", "0")
        expected = verify_moe(x)
    with patch.object(decode, "_verify_by_depth", return_value=expected + 1) as launch:
        for _ in range(2):
            np.testing.assert_array_equal(
                verify_moe(x).view(mx.uint16), expected.view(mx.uint16)
            )
        launch.assert_called_once()
    assert decode._batch_verify(2).ready == {8: False}


def test_shared_projection_matches_mlx_across_split_k_boundary(moe):
    if not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    plan = decode._build_plan(moe, _unwrap_projection)
    assert plan is not None
    expert = moe.shared_expert
    # A partial second tile still uses the vector projection. At 32 rows
    # MLX dispatches split-K QMM, with consecutive 16-channel fragments.
    x = mx.random.normal((1, 33, 2048), key=mx.random.key(913)).astype(mx.bfloat16)
    for rows in (31, 32, 33):
        part = x[:, :rows]
        expected = decode.swiglu(expert.gate_proj(part), expert.up_proj(part))
        actual = decode._shared_activation(plan, part, expert)
        np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


def test_clipped_tree_writes_every_shared_down_channel(moe):
    if not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    from vllm_metal.attention.impls.qwen4_verify import verification_plan
    from vllm_metal.metal import get_ops

    plan = decode._build_plan(moe, _unwrap_projection)
    assert plan is not None
    # A clipped tree can leave one anchor and a single child. Its routed
    # grid has fewer groups than one complete shared output stripe.
    matrix = verification_plan(2, get_ops().detected_gpu_core_count(), True)
    x = mx.random.normal((1, 2, 2048), key=mx.random.key(291)).astype(mx.bfloat16)
    indices = mx.arange(16, dtype=mx.uint32).reshape(1, 2, 8)
    scores = mx.full(indices.shape, 0.125, mx.bfloat16)
    activation = mx.contiguous(x[:, :, :512])
    _, shared = decode._route_passes(
        plan, x, indices, scores, activation, replace(matrix, joint_down=True), None
    )
    # Repeat complete input rows to use the full NAX projection as reference.
    padded = mx.tile(activation, (1, 8, 1))
    expected = mx.quantized_matmul(padded, *plan.down[3:], group_size=128, bits=8)
    np.testing.assert_array_equal(
        shared.view(mx.uint16), expected[:, :2].view(mx.uint16)
    )


def test_grouped_and_chained_experts_keep_route_order(moe):
    from vllm_metal.attention.impls.qwen4_route_tiles import grouped

    plan = decode._build_plan(moe, _unwrap_projection)
    assert plan is not None
    # Odd multiplicity requires a pair and a singleton. Rotate the slots
    # so treating sorted output as router order cannot pass by accident.
    ids = mx.arange(24, dtype=mx.uint32).reshape(1, 3, 8) % 8
    ids = (ids + mx.arange(3, dtype=mx.uint32)[None, :, None]) % 8
    x = mx.random.normal((1, 3, 2048), dtype=mx.bfloat16)
    scores = mx.softmax(mx.random.normal(ids.shape, dtype=mx.bfloat16), axis=-1)
    mid = decode._selected_activation(plan, x, ids, 8)
    expected = decode._project_down(plan, x, mid, ids, scores, 8, 16, paired=True)
    for chain in (False, True):
        out = grouped(plan, x, ids, scores, chain=chain)
        assert mx.array_equal(out, expected).item()


def test_affine4_nax_layout_preserves_all_codes_and_metadata():
    from vllm_metal.attention.impls.qwen4_moe_layout import Bank, Layout, reorder

    # More than one expert, column tile and input stripe. Check physical
    # offsets independently of the packing transpose and Metal consumers.
    rng = np.random.default_rng(37)
    codes = rng.integers(0, 65536, (2, 64, 64), dtype=np.uint16)
    meta = np.arange(2 * 64 * 4, dtype=np.uint16).reshape(2, 64, 4)
    with mx.stream(mx.cpu):
        bank = Bank(
            mx.array(codes).view(mx.uint32),
            mx.array(meta).view(mx.bfloat16),
            mx.array(meta + 512).view(mx.bfloat16),
        )
        for layout in (Layout.STRIPE, Layout.LANE):
            result = reorder(bank, layout)
            e, n, k = np.indices(codes.shape)
            column_tile = e * 2 + n // 32
            if layout is Layout.STRIPE:
                slot = ((column_tile * 2 + k // 32) * 32 + n % 32) * 32 + k % 32
                group = slot[:, :, ::16] // 16
            else:
                # One aligned 64-bit read supplies the four adjacent channels.
                channel = e * 64 + n
                slot = ((channel // 4) * 64 + k) * 4 + channel % 4
                group = ((channel // 4) * 4 + k // 16) * 4 + channel % 4
                group = group[:, :, ::16]
            np.testing.assert_array_equal(
                np.asarray(result.weight.view(mx.uint16)).ravel()[slot], codes
            )
            for x, expected in ((result.scales, meta), (result.biases, meta + 512)):
                np.testing.assert_array_equal(
                    np.asarray(x.view(mx.uint16)).ravel()[group], expected
                )


def test_wide_verify_before_sorted_gather(verify_moe, paired_window, monkeypatch):
    if not mx.metal.is_nax_available():
        pytest.skip("Requires Metal tensor units")
    # The first row in the next tile can change Down's split-K reduction
    # while the routed projection is still below the sorted gather threshold.
    window = replace(
        paired_window,
        offsets=list(range(5)),
        slot_mapping=list(range(65)),
        num_decode_requests=5,
        num_decode_tokens=65,
        verify_window_q=13,
        cu_seqlens=list(range(0, 66, 13)),
        qwen4_mtp_max_seqs=5,
    )
    set_context(window)
    prepare_verify_window(window)
    check = decode._batch_verify(window.verify_window_q)
    monkeypatch.setattr(check, "ready", {})
    x = mx.random.normal((1, 65, 2048), key=mx.random.key(802)).astype(mx.bfloat16)
    with monkeypatch.context() as env:
        env.setenv("VLLM_METAL_QWEN4_VERIFY_MOE_FUSED", "0")
        expected = verify_moe(x)
    actual = verify_moe(x)
    assert check.ready.get(65) is True
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
