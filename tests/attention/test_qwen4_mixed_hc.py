# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedResidual

from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls import qwen4_mixed_hc as hc

requires_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Requires a Metal GPU"
)


@requires_metal
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8])
def test_mixed_hc_preserves_raw_rounding_grouped_norm_and_affine8_gate(
    monkeypatch, rows
):
    monkeypatch.setattr(hc, "_ready", {})
    mx.random.seed(2026)
    module = Qwen4ExpGatedResidual(
        SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=16, rms_norm_eps=1e-6)
    )
    module.block_inject_weight = module.block_inject_weight.to_quantized(
        group_size=64, bits=8
    )
    module.set_dtype(mx.bfloat16)
    module.hc_norm.weight = mx.linspace(-0.125, 0.125, 8192).astype(mx.bfloat16)
    assert hc._can_fuse(module)

    branch = np.full((1, rows, 2048), 0.5, dtype=np.float32)
    residual = (np.arange(rows * 8192, dtype=np.float32) % 47 / 64).reshape(
        1, rows, 8192
    )
    gate = np.full((1, rows, 4), 1.0078125, dtype=np.float32)
    branch[0, 0, 0] = 1.0078125
    residual[0, 0, 0] = -1.015625
    branch, residual, gate = (
        mx.array(x, dtype=mx.bfloat16) for x in (branch, residual, gate)
    )
    expected_raw = hc.write_residual(residual, branch, gate)
    assert expected_raw[0, 0, 0].item() == 0
    expected_mix, _, expected_gate = module(expected_raw)
    raw, norm, actual_gate = hc._try_hc_norm_inject(module, residual, branch, gate)
    mixed, _, _ = hc._from_normalized(module, raw, norm, actual_gate)
    for got, expected in (
        (raw, expected_raw),
        (norm, module.hc_norm(expected_raw)),
        (actual_gate, expected_gate),
        (mixed, expected_mix),
    ):
        np.testing.assert_array_equal(got.view(mx.uint16), expected.view(mx.uint16))


@requires_metal
@pytest.mark.parametrize("rows", [2, 3, 4, 5, 8, 11])
def test_packed_decode_requires_one_token_per_request(monkeypatch, rows):
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=list(range(13, 13 + rows)),
        cu_seqlens=list(range(rows + 1)),
        num_decode_requests=rows,
        num_decode_tokens=rows,
    )
    hidden = mx.zeros((1, rows, 8192), dtype=mx.bfloat16)
    ids = mx.zeros((1, rows), dtype=mx.int32)
    assert hc._packed_hc_eligible(ctx, hidden, ids)
    for other in (
        replace(ctx, cu_seqlens=[0, 0, *range(2, rows + 1)]),
        replace(ctx, num_decode_requests=rows - 1),
        replace(ctx, verify_window_q=2),
        replace(ctx, qwen4_final_tail_rows=1),
    ):
        assert not hc._packed_hc_eligible(other, hidden, ids)
    assert hc._packed_hc_eligible(
        replace(ctx, qwen4_mtp_max_seqs=rows + 2), hidden, ids
    )


@requires_metal
def test_four_verify_pairs_only_fuse_residuals_for_complete_windows(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    ctx = PagedAttentionContext(
        qwen4_mtp_max_seqs=4,
        slot_mapping=[],
        offsets=[2051, 2054, 4095, 4099],
        cu_seqlens=[0, 2, 4, 6, 8],
        num_decode_requests=4,
        num_decode_tokens=8,
        verify_window_q=2,
    )
    hidden = mx.zeros((1, 8, 8192), dtype=mx.bfloat16)
    ids = mx.zeros((1, 8), dtype=mx.int32)
    assert hc._packed_hc_eligible(ctx, hidden, ids)
    assert not hc.hc_rows_eligible(ctx, hidden)
    for other in (
        replace(ctx, cu_seqlens=[0, 1, 4, 6, 8]),
        replace(ctx, num_decode_requests=3),
        replace(ctx, offsets=[*ctx.offsets, 0]),
        replace(ctx, num_decode_tokens=7),
        replace(ctx, verify_window_q=3),
        replace(ctx, all_rows_consumed=True),
        replace(ctx, qwen4_final_tail_rows=1),
    ):
        assert not hc._packed_hc_eligible(other, hidden, ids)
    for count in (0, 1, 3):
        assert not hc._packed_hc_eligible(
            replace(ctx, qwen4_mtp_max_seqs=count), hidden, ids
        )
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "0")
    assert not hc._packed_hc_eligible(ctx, hidden, ids)


@requires_metal
def test_gate_uses_scheduler_metadata_and_supports_rollback(monkeypatch):
    monkeypatch.delenv("VLLM_METAL_QWEN4_MIXED_HC", raising=False)
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    tokens = mx.zeros((1, 2050), dtype=mx.int32)
    hidden = mx.zeros((1, 2050, 8192), dtype=mx.bfloat16)
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[10, 11, 100],
        cu_seqlens=[0, 1, 2, 2050],
        num_decode_requests=2,
        num_decode_tokens=2,
    )
    assert hc._packed_hc_eligible(ctx, hidden, tokens)
    assert not hc._packed_hc_eligible(
        replace(ctx, num_decode_requests=0), hidden, tokens
    )
    assert not hc._packed_hc_eligible(replace(ctx, verify_window_q=2), hidden, tokens)
    assert not hc._packed_hc_eligible(
        replace(ctx, all_rows_consumed=True), hidden, tokens
    )
    assert not hc._packed_hc_eligible(
        replace(ctx, segment_positions=[]), hidden, tokens
    )
    pure = replace(
        ctx,
        offsets=[0],
        cu_seqlens=[0, 2050],
        num_decode_requests=0,
        num_decode_tokens=0,
    )
    monkeypatch.setenv("VLLM_METAL_QWEN4_PREFILL_HC", "0")
    assert not hc._packed_hc_eligible(pure, hidden, tokens)
    assert hc._packed_hc_eligible(ctx, hidden, tokens)
    monkeypatch.setenv("VLLM_METAL_QWEN4_PREFILL_HC", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "0")
    assert not hc._packed_hc_eligible(ctx, hidden, tokens)
    assert hc._packed_hc_eligible(pure, hidden, tokens)
    assert not hc._packed_hc_eligible(replace(pure, cu_seqlens=[]), hidden, tokens)


@pytest.mark.parametrize(
    "same_hc,same_tensor", [(True, False), (False, True), (True, True)]
)
def test_transition_checks_exact_source_and_consumes_once(same_hc, same_tensor):
    ctx = PagedAttentionContext(slot_mapping=[])
    owner = object()
    raw, norm, gate = (mx.array([x]) for x in range(3))
    low = mx.array([3])
    ctx.qwen4_mixed_hc_transition = (owner, raw, norm, gate, low)
    pulled = hc.take_transition(
        ctx, owner if same_hc else object(), raw if same_tensor else mx.array([0])
    )
    if same_hc and same_tensor:
        assert pulled is not None and pulled[0] is norm and pulled[1] is gate
        assert pulled[2] is low
    else:
        assert pulled is None
    assert ctx.qwen4_mixed_hc_transition is None


@requires_metal
@pytest.mark.parametrize("width", [1, 2, 3])
def test_singleton_decode_and_verify_require_one_packed_request(width, monkeypatch):
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    tokens = mx.zeros((1, width), dtype=mx.int32)
    hidden = mx.zeros((1, width, 8192), dtype=mx.bfloat16)
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[17],
        cu_seqlens=[0, width],
        num_decode_requests=1,
        num_decode_tokens=width,
        verify_window_q=width,
    )
    monkeypatch.setenv("VLLM_METAL_QWEN4_PREFILL_HC", "0")
    # Plain one-row decode fuses without MTP; verify windows still need it.
    assert hc._packed_hc_eligible(ctx, hidden, tokens) == (width == 1)
    ctx.qwen4_mtp_max_seqs = 1
    assert not hc.hc_rows_eligible(ctx, hidden)
    assert not hc._packed_hc_eligible(ctx, hidden, None)
    assert hc._packed_hc_eligible(ctx, hidden, tokens)
    assert not hc._packed_hc_eligible(replace(ctx, offsets=[17, 0]), hidden, tokens)
    assert not hc._packed_hc_eligible(
        replace(ctx, num_decode_requests=0, num_decode_tokens=0), hidden, tokens
    )
    if width > 1:
        assert not hc._packed_hc_eligible(
            replace(ctx, verify_window_q=1), hidden, tokens
        )
    if width == 2:
        # Both rows can be ordinary requests in a multi-slot server.
        assert hc._packed_hc_eligible(
            replace(
                ctx,
                offsets=[17, 19],
                qwen4_mtp_max_seqs=3,
                cu_seqlens=[0, 1, 2],
                num_decode_requests=2,
                verify_window_q=1,
            ),
            hidden,
            tokens,
        )
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "0")
    assert not hc._packed_hc_eligible(ctx, hidden, tokens)


def test_singleton_hc_rejects_four_rows(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[17],
        cu_seqlens=[0, 4],
        num_decode_requests=1,
        num_decode_tokens=4,
        verify_window_q=4,
        qwen4_mtp_max_seqs=1,
    )
    assert not hc._packed_hc_eligible(
        ctx, mx.zeros((1, 4, 8192), dtype=mx.bfloat16), mx.zeros((1, 4), dtype=mx.int32)
    )


def test_staged_submit_schedule_matches_warmup_then_every_third_layer(monkeypatch):
    monkeypatch.delenv("VLLM_METAL_QWEN4_SUBMIT_WARMUP", raising=False)
    monkeypatch.delenv("VLLM_METAL_QWEN4_SUBMIT_INTERVAL", raising=False)
    picked = [i for i in range(40) if hc._submits_after(i, 40)]
    assert (
        picked == [0, 1, 2, 3, 4, 5, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39][:-1]
    )
    assert not hc._submits_after(39, 40)
    monkeypatch.setenv("VLLM_METAL_QWEN4_SUBMIT_WARMUP", "2")
    monkeypatch.setenv("VLLM_METAL_QWEN4_SUBMIT_INTERVAL", "4")
    assert [i for i in range(9) if hc._submits_after(i, 9)] == [0, 1, 4]


def test_staged_submit_keeps_layer_output_exact(monkeypatch):
    calls = []
    monkeypatch.setattr(hc.mx, "async_eval", lambda *a: calls.append(len(a)))
    layer = hc._MixedHCDecoderLayer.__new__(hc._MixedHCDecoderLayer)
    object.__setattr__(layer, "_training", False)
    object.__setattr__(layer, "_submit_after", True)
    out = mx.ones((1, 1, 8))
    ctx = hc.PagedAttentionContext(slot_mapping=[], num_decode_tokens=1)
    monkeypatch.setattr(hc, "get_context", lambda: ctx)
    monkeypatch.setattr(hc, "_packed_hc_eligible", lambda *a: False)
    monkeypatch.setattr(
        hc.Qwen4ExpDecoderLayer, "__call__", lambda self, *a: out, raising=True
    )
    assert layer(mx.zeros((1, 1, 8)), None, None, None, None) is out
    assert calls == [1]
    ctx.qwen4_mixed_hc_transition = (layer, out, out, out, out)
    assert layer(mx.zeros((1, 1, 8)), None, None, None, None) is out
    assert calls == [1, 4]
    calls.clear()
    assert layer(mx.zeros((1, 65, 8)), None, None, None, None) is out
    assert calls == [4]
    ctx.num_decode_tokens = 0
    assert layer(mx.zeros((1, 1, 8)), None, None, None, None) is out
    assert calls == [4]


@requires_metal
@pytest.mark.parametrize("suffix", [1, 31, 2051, 8193])
def test_hc_and_expert_prefill_use_the_same_packed_spans(suffix, monkeypatch):
    from vllm_metal.attention.impls import qwen4_moe

    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MOE_PREFILL", "1")
    monkeypatch.setattr(qwen4_moe, "_ready", True)
    monkeypatch.setattr(
        qwen4_moe, "_supported_experts", lambda experts, *, int8: not int8
    )
    rows = suffix + 1
    hidden = mx.zeros((1, rows, 8192), mx.bfloat16)
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[9, 11],
        num_decode_requests=1,
        num_decode_tokens=1,
        cu_seqlens=[0, 1, rows],
    )
    for current, expected in (
        (ctx, True),
        (replace(ctx, cu_seqlens=[0, 0, rows]), False),
        (replace(ctx, offsets=[9, 11, 13], cu_seqlens=[0, 1, rows, rows]), False),
        (replace(ctx, verify_window_q=2), False),
        (replace(ctx, segment_positions=[]), False),
    ):
        assert hc.hc_rows_eligible(current, hidden) is expected
        assert qwen4_moe.can_fuse_experts(None, hidden[..., :2048], current) is expected
