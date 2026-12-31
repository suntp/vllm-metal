# SPDX-License-Identifier: Apache-2.0
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    _qwen4_hyper_pointwise,
    _row_invariant_quantized_projection,
)

from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_hc_decode as decode
from vllm_metal.attention.impls import qwen4_hc_projection as projection
from vllm_metal.attention.impls import qwen4_hc_up_mix as up_mix
from vllm_metal.attention.impls import qwen4_mixed_hc as mixed_hc
from vllm_metal.attention.impls.qwen4_prefill import install_qwen4_prefill
from vllm_metal.attention.impls.qwen4_verify import prepare_verify_window

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Requires a Metal GPU"
)
_HYBRID = "VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION"


def _affine8(linear):
    linear.weight = linear.weight.astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8).eval()


def _affine8_hc(inject):
    cfg = SimpleNamespace(
        hc_count=4,
        hidden_size=2048,
        hc_lowrank=256,
        rms_norm_eps=1e-6,
        num_hidden_layers=0,
        vocab_size=4,
    )
    body = Qwen4ExpModel(cfg)
    if inject:
        body.hyper_connection_mixer = Qwen4ExpGatedResidual(cfg)
    hc = body.hyper_connection_mixer
    hc.input_mix_weight_down = _affine8(hc.input_mix_weight_down)
    hc.input_mix_weight_up = _affine8(hc.input_mix_weight_up)
    if inject:
        hc.block_inject_weight = _affine8(hc.block_inject_weight)
    hc.set_dtype(mx.bfloat16)
    hc.hc_norm.weight = mx.random.normal((8192,), dtype=mx.bfloat16)
    body.eval()
    return body, hc


def _hc_body(inject=True):
    return _affine8_hc(inject)[0]


def _single_request(q):
    return PagedAttentionContext(
        slot_mapping=[],
        offsets=[19],
        cu_seqlens=[0, q],
        num_decode_tokens=q,
        num_decode_requests=1,
        verify_window_q=q,
    )


def _assert_hc_bits(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got.view(mx.uint16), want.view(mx.uint16))


def _set_decode_fusions(monkeypatch, value):
    for flag in ("HC_DECODE_DOWN", "HC_DECODE_UP_MIX", "HC_FINAL"):
        monkeypatch.setenv(f"VLLM_METAL_QWEN4_{flag}", value)


@pytest.fixture
def decode_ctx(monkeypatch):
    _set_decode_fusions(monkeypatch, "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", "1")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    for check in (*decode._down_checks.values(), decode._up_check):
        monkeypatch.setattr(check, "ready", {})
    ctx = _single_request(1)
    set_context(ctx)
    try:
        yield ctx
    finally:
        clear_context()


def test_decode_transition_preserves_bf16_intermediates_and_100k_channels(decode_ctx):
    mx.random.seed(341)
    body, hc = _affine8_hc(True)
    # Bring the initialized Q8 scales near the checkpoint's RMS (down and
    # injection ~0.001, up ~0.003), without loading a checkpoint in CI.
    for bank, factor in (
        (hc.input_mix_weight_down, 16),
        (hc.input_mix_weight_up, 6),
        (hc.block_inject_weight, 16),
    ):
        bank.scales = bank.scales * factor
        bank.biases = bank.biases * factor
    install_qwen4_prefill(body)
    activate, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    gate = mx.full((1, 1, 4), 1.0078125, dtype=mx.bfloat16)
    # Keep each QMV at M=1. Compare 50 * 2048 independently mixed channels.
    for scale in (0.001, 0.25, 1.0, 4.0, 16.0):
        residuals = mx.random.normal((1, 10, 8192), dtype=mx.bfloat16) * scale
        branch = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
        branch[..., 0] = 1.0078125
        residuals[..., 0] = -1.015625
        comparisons = []
        for residual in mx.split(residuals, 10, axis=1):
            raw = decode.write_residual(residual, branch, gate)
            normed = hc.hc_norm(raw)
            low = activate(hc.input_mix_weight_down(normed))
            expected = (
                raw,
                normed,
                projection.stock_injection_gate(hc, normed),
                low,
                mix(hc.input_mix_weight_up(low), normed),
            )
            prepared = decode.try_decode_down(hc, decode_ctx, residual, branch, gate)
            assert prepared is not None
            mixed, _, _ = mixed_hc._from_normalized(hc, *prepared, ctx=decode_ctx)
            comparisons.extend(zip((*prepared, mixed), expected, strict=True))
        # The injected product must round before cancellation with the residual.
        assert comparisons[0][0][0, 0, 0].item() == 0
        actual, expected = zip(*comparisons, strict=True)
        _assert_hc_bits((mx.concatenate(actual, -1),), (mx.concatenate(expected, -1),))
    assert decode._down_checks[True, True].ready == {1: True}
    assert decode._up_check.ready == {1: True}


def test_decode_final_mixer_consumes_last_write_and_preserves_raw_state(decode_ctx):
    # Exercise a complete HC layer without allocating GDN or MoE weights.
    body, final = _affine8_hc(False)
    layer = mixed_hc.Qwen4ExpDecoderLayer.__new__(mixed_hc.Qwen4ExpDecoderLayer)
    nn.Module.__init__(layer)
    layer.is_linear = True
    layer.linear_attn = lambda x, **kwargs: x
    layer.mlp = nn.Identity()
    layer.attn_hyper_connection = _affine8_hc(True)[1]
    layer.mlp_hyper_connection = _affine8_hc(True)[1]
    body.layers = [layer]
    body.eval()
    x = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
    ids = mx.zeros((1, 1), dtype=mx.int32)
    raw = layer(x, ids, None, None, None)
    expected = final(raw)
    install_qwen4_prefill(body)
    decode_ctx.prepare_qwen4_decode()
    actual = layer(x, ids, None, None, None)
    assert decode_ctx.qwen4_mixed_hc_transition is not None
    _assert_hc_bits((actual, final(actual)), (raw, expected))
    assert decode_ctx.qwen4_mixed_hc_transition is None
    assert all(check.ready == {1: True} for check in decode._down_checks.values())
    assert decode._up_check.ready == {1: True}


def test_decode_up_rounds_each_stream_sum_and_rejects_stale_weights(decode_ctx):
    body, hc = _affine8_hc(False)
    install_qwen4_prefill(body)
    low = mx.zeros((1, 1, 256), dtype=mx.bfloat16)
    # sigmoid(0) = 1/2. The first addition ties at 1 + 2^-8 and rounds
    # back to 1 before cancellation. An FP32 accumulation doubles the result.
    streams = mx.array([2, 2**-7, -2, 2**-7], dtype=mx.bfloat16)
    normed = mx.repeat(streams, 2048).reshape(1, 1, 8192)
    _, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    expected = mix(hc.input_mix_weight_up(low), normed)
    assert expected[0, 0, 0].item() == 2**-10
    actual = decode.try_decode_up(hc, decode_ctx, low, normed)
    _assert_hc_bits((actual,), (expected,))
    assert decode._up_check.ready == {1: True}
    hc.input_mix_weight_up.inner.biases = mx.zeros((8192, 4), dtype=mx.bfloat16)
    assert decode.try_decode_up(hc, decode_ctx, low, normed) is None


def test_decode_up_bit_mismatch_disables_only_this_stage(decode_ctx):
    body, hc = _affine8_hc(True)
    x = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
    expected = hc(x)
    install_qwen4_prefill(body)
    bad = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    with patch.object(decode, "_up_kernel", return_value=lambda **kw: [bad]) as kernel:
        _assert_hc_bits(hc(x), expected)
        _assert_hc_bits(hc(x), expected)
        kernel.assert_called_once()
    assert decode._up_check.ready == {1: False}
    assert decode._down_checks[False, True].ready == {1: True}


def test_decode_snapshot_refreshes_between_forwards(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "1")
    monkeypatch.setenv(_HYBRID, "1")
    row = mx.zeros((1, 1, 8192), dtype=mx.bfloat16)
    ctx = _single_request(1)
    ctx.prepare_qwen4_decode()
    monkeypatch.setenv(_HYBRID, "0")
    assert projection.can_project_hc(ctx, row)
    ctx.prepare_qwen4_decode()
    assert not projection.can_project_hc(ctx, row)
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "0")
    ctx.prepare_qwen4_decode()
    monkeypatch.setenv(_HYBRID, "1")
    assert projection.can_project_hc(ctx, row)


@pytest.mark.parametrize("mixed,nax", [(True, True), (False, True), (True, False)])
def test_cached_hc_routes_match_live_checks(monkeypatch, mixed, nax):
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MIXED_HC", str(int(mixed)))
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", str(int(not nax)))
    ctx = _single_request(1)
    cached = replace(ctx)
    cached.prepare_qwen4_decode()
    row = mx.zeros((1, 1, 8192), dtype=mx.bfloat16)
    for x in (row, row.astype(mx.float16), row[..., :256]):
        for allow_decode in (True, False):
            assert up_mix.hc_rows_eligible(
                cached, x, allow_decode=allow_decode
            ) == up_mix.hc_rows_eligible(ctx, x, allow_decode=allow_decode)
        assert projection.can_project_hc(cached, x) == projection.can_project_hc(ctx, x)


@pytest.mark.parametrize("inject", [False, True], ids=["mixer", "attention"])
def test_single_decode_hc_matches_stock_with_independent_switches(monkeypatch, inject):
    mx.random.seed(705)
    body, hc = _affine8_hc(inject)
    x = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
    ref = hc(x)
    expected = ref if inject else (ref,)
    ctx = _single_request(1)
    mix_key = "VLLM_METAL_QWEN4_COMPILED_HC"
    norm_key = "VLLM_METAL_QWEN4_HC_DECODE_NORM"
    monkeypatch.delenv(mix_key, raising=False)
    monkeypatch.delenv(norm_key, raising=False)
    monkeypatch.setenv("VLLM_METAL_QWEN4_HC_UP_MIX", "0")
    _set_decode_fusions(monkeypatch, "0")
    install_qwen4_prefill(body)
    try:
        for mix, norm in ((True, True), (True, False), (False, True), (False, False)):
            for key, enabled in ((mix_key, mix), (norm_key, norm)):
                if enabled:
                    monkeypatch.delenv(key, raising=False)
                else:
                    monkeypatch.setenv(key, "0")
            monkeypatch.setattr(up_mix, "_decode_mix_ready", None)
            monkeypatch.setattr(up_mix, "_decode_norm_ready", None)
            set_context(replace(ctx, num_decode_requests=0, num_decode_tokens=0))
            hc(x)
            assert up_mix._decode_mix_ready is up_mix._decode_norm_ready is None
            set_context(ctx)
            result = hc(x)
            _assert_hc_bits(result if inject else (result,), expected)
            assert up_mix._decode_mix_ready is (True if mix else None)
            assert up_mix._decode_norm_ready is (True if norm else None)
            if inject:
                carried = up_mix.mix_normalized(hc, hc.hc_norm(x), decode_rows=1)
                np.testing.assert_array_equal(
                    carried.view(mx.uint16), ref[0].view(mx.uint16)
                )
    finally:
        clear_context()


def test_single_decode_hc_reuses_trace_with_new_weights_and_rounded_streams():
    mx.random.seed(71)
    hc = Qwen4ExpGatedResidual(
        SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=16, rms_norm_eps=1e-6)
    )
    _, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    for scale in (0.001, 0.25, 1.0, 8.0):
        x = (mx.random.normal((1, 1, 16384)) * scale).astype(mx.bfloat16)[..., ::2]
        hc.hc_norm.weight = mx.random.normal((8192,), dtype=mx.bfloat16)
        ref = hc.hc_norm(x)
        normed = up_mix._decode_norm(x, hc.hc_norm.weight)
        np.testing.assert_array_equal(normed.view(mx.uint16), ref.view(mx.uint16))
        projected = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
        actual = up_mix._decode_mix(projected, normed)
        np.testing.assert_array_equal(
            actual.view(mx.uint16), mix(projected, ref).view(mx.uint16)
        )


def test_interleaved_up_mix_preserves_channel_and_stream_order():
    if not up_mix.get_ops().nax_supported():
        pytest.skip("Requires NAX")
    mx.random.seed(41)
    up = _affine8(nn.Linear(256, 8192, bias=False))
    low = mx.random.normal((1, 16, 256), dtype=mx.bfloat16)
    normed = mx.random.normal((1, 16, 8192), dtype=mx.bfloat16)
    _, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    # Cover the second half of a partial tile as well as the full tile.
    # Reuse the same weights and inputs for both shapes.
    for n in (12, 16):
        expected = mix(up(low[:, :n]), normed[:, :n])
        actual = up_mix._interleaved_up_mix(up, low[:, :n], normed[:, :n])
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


@pytest.mark.parametrize("scale", [0.25, 1.0, 4.0])
def test_affine8_up_mix_preserves_stock_packed_bf16_bits(scale):
    mx.random.seed(605)
    up = _affine8(nn.Linear(256, 8192, bias=False))
    _, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    assert up_mix.supports_hc_up_mix(up)
    for rows in (2, 3, 4, 5, 7, 8, 13):
        low = mx.random.normal((1, rows, 256), dtype=mx.bfloat16) * scale
        normed = mx.random.normal((1, rows, 8192), dtype=mx.bfloat16)
        actual = up_mix.try_hc_up_mix(up, low, normed)
        if (
            rows >= up_mix.Q8_TILE_ROWS
            and not up_mix.envs.VLLM_METAL_DISABLE_NAX
            and up_mix.get_ops().nax_supported()
        ):
            # Returning the reference on the first invocation hides a bad
            # dispatch unless we also check the qualification result.
            assert up_mix._decode_nax_mix.ready.get(rows) is True
        if actual is None:
            assert up_mix._packed_mix.ready[rows] is False
            continue
        expected = mix(up(low), normed)
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()
    assert up_mix._packed_mix.ready[4]
    assert up_mix.try_hc_up_mix(up, low[:, :3], normed[:, :2]) is None


def test_same_packed_width_changes_only_pure_decode_and_preserves_mixed_path(
    monkeypatch,
):
    cfg = SimpleNamespace(
        hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6
    )
    mx.random.seed(124)
    hc = Qwen4ExpGatedResidual(cfg).eval()
    hc.input_mix_weight_up = _affine8(hc.input_mix_weight_up)
    hc.block_inject_weight = _affine8(hc.block_inject_weight)
    hc.set_dtype(mx.bfloat16)
    hidden = mx.random.normal((1, 4, 8192), dtype=mx.bfloat16)
    ref = hc(hidden)
    assert mixed_hc._can_fuse(hc)
    object.__setattr__(hc, "_up_mix_linear", hc.input_mix_weight_up)
    hc.__class__ = up_mix.FusedHCUpMix
    assert mixed_hc._can_fuse(hc)

    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[20, 21, 22, 23],
        cu_seqlens=[0, 1, 2, 3, 4],
        num_decode_requests=4,
        num_decode_tokens=4,
    )

    calls = 0
    original = up_mix.try_hc_up_mix

    def traced(*args):
        nonlocal calls
        out = original(*args)
        calls += int(out is not None)
        return out

    monkeypatch.setattr(up_mix, "try_hc_up_mix", traced)
    monkeypatch.delenv("VLLM_METAL_QWEN4_HC_UP_MIX", raising=False)
    try:
        for mode in (
            ctx,
            replace(ctx, num_decode_requests=3, num_decode_tokens=3),
            replace(ctx, num_decode_requests=0, num_decode_tokens=0),
            replace(
                ctx,
                offsets=[10, 20],
                cu_seqlens=[0, 2, 4],
                num_decode_requests=2,
                verify_window_q=2,
            ),
        ):
            set_context(mode)
            assert all(
                mx.array_equal(a, b).item()
                for a, b in zip(hc(hidden), ref, strict=True)
            )
        assert calls == 1
        set_context(ctx)
        monkeypatch.setenv("VLLM_METAL_QWEN4_HC_UP_MIX", "0")
        assert all(
            mx.array_equal(a, b).item() for a, b in zip(hc(hidden), ref, strict=True)
        )
        assert calls == 1
    finally:
        clear_context()


@pytest.mark.parametrize(
    "rows,offset",
    [
        (1, 0),
        (1, 901),
        (31, 901),
        (32, 901),
        (33, 901),
        (48, 901),
        (63, 901),
        (64, 901),
        (65, 0),
        (513, 0),
        (8193, 0),
    ],
)
def test_prefill_up_mix_keeps_decode_prefix_and_partial_tile(monkeypatch, rows, offset):
    from vllm_metal.attention.impls.qwen4_prefill import _PackedProjection

    if not up_mix.get_ops().nax_supported():
        pytest.skip("Requires Metal tensor units")
    monkeypatch.setenv("VLLM_METAL_QWEN4_HC_UP_MIX", "1")
    monkeypatch.setattr(up_mix._prefill_mix, "ready", {})
    monkeypatch.setattr(up_mix._tiled_prefill_mix, "ready", {})
    mx.random.seed(93)
    cfg = SimpleNamespace(
        hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6
    )
    hc = up_mix.FusedHCUpMix(cfg).eval()
    hc.input_mix_weight_up = _affine8(hc.input_mix_weight_up)
    hc.set_dtype(mx.bfloat16)
    up = hc.input_mix_weight_up
    object.__setattr__(hc, "_up_mix_linear", up)
    # Keep the decode prefix separate even when QMM changes reduction.
    normed = mx.random.normal((1, 3 + rows, 8192), dtype=mx.bfloat16)
    activate, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    low = activate(hc.input_mix_weight_down(normed))
    hc.input_mix_weight_up = _PackedProjection(up, verify_by_depth=True)
    object.__setattr__(hc.input_mix_weight_up, "_sparse_budget", 900)
    set_context(
        PagedAttentionContext(
            slot_mapping=[],
            offsets=[7, 13, 29, offset],
            cu_seqlens=[0, 1, 2, 3, 3 + rows],
            num_decode_requests=3,
            num_decode_tokens=3,
        )
    )
    try:
        expected = mix(hc.input_mix_weight_up(low), normed)
        actual = up_mix.mix_normalized(hc, normed, decode_rows=3)
        if offset and rows <= up_mix.PREFILL_TILE_ROWS:
            assert not up_mix._prefill_mix.ready
            assert up_mix.PREFILL_TILE_ROWS in up_mix._tiled_prefill_mix.ready
        else:
            assert not up_mix._tiled_prefill_mix.ready
            assert min(65, rows) in up_mix._prefill_mix.ready
            if rows >= 65:
                assert up_mix._prefill_mix.ready == {65: True}
    finally:
        clear_context()
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.parametrize("width", [2, 3])
def test_verify_hc_matches_wrapped_projections_and_serial_mixing(monkeypatch, width):
    monkeypatch.setattr(up_mix._verify_mix, "ready", {})
    monkeypatch.setattr(up_mix._verify_norm, "ready", {})
    monkeypatch.setattr(mixed_hc._stream_check, "ready", {})
    mx.random.seed(483)
    body, hc = _affine8_hc(inject=True)
    install_qwen4_prefill(body, mtp=True)
    ctx = PagedAttentionContext(
        qwen4_mtp_max_seqs=1,
        slot_mapping=[],
        offsets=[17],
        cu_seqlens=[0, width],
        num_decode_tokens=width,
        num_decode_requests=1,
        verify_window_q=width,
    )
    key = "VLLM_METAL_QWEN4_VERIFY_HC_FUSED"
    try:
        for seed in (8, 61, 179):
            mx.random.seed(seed)
            x = mx.random.normal((1, width, 8192), dtype=mx.bfloat16)
            set_context(replace(ctx))
            monkeypatch.setenv(key, "0")
            expected = hc(x)
            monkeypatch.setenv(key, "1")
            prepare_verify_window(ctx)
            set_context(ctx)
            actual = hc(x)
            if seed == 8:
                branch, gate = x[..., :2048], x[..., -4:]
                transition = mixed_hc._prepare_transition(ctx, hc, x, branch, gate)
                assert mixed_hc._stream_check.ready[width]
                _assert_hc_bits(
                    mixed_hc._from_normalized(hc, *transition, ctx=ctx),
                    hc(mixed_hc.write_residual(x, branch, gate)),
                )
            assert up_mix._verify_norm.ready[width] and up_mix._verify_mix.ready[width]
            carried = up_mix.mix_normalized(hc, hc.hc_norm(x), decode_rows=width)
            np.testing.assert_array_equal(
                carried.view(mx.uint16), expected[0].view(mx.uint16)
            )
            set_context(
                replace(ctx, cu_seqlens=[0, 1], num_decode_tokens=1, verify_window_q=1)
            )
            serial = [hc(x[:, j : j + 1]) for j in range(width)]
            for got, ref in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(got.view(mx.uint16), ref.view(mx.uint16))
            # The four-output injector keeps mlx-vlm's gathered projection.
            mixed = mx.concatenate([row[0] for row in serial], axis=1)
            np.testing.assert_array_equal(
                actual[0].view(mx.uint16), mixed.view(mx.uint16)
            )
    finally:
        clear_context()


@pytest.mark.parametrize(
    ("requests", "width"), [(2, 2), (2, 3), (3, 2), (5, 3), (4, 2), (8, 3)]
)
def test_packed_hc_verify_preserves_per_depth_projection_and_request_order(
    monkeypatch, requests, width
):
    mx.random.seed(853)
    body, hc = _affine8_hc(inject=True)
    install_qwen4_prefill(body, mtp=True)
    rows = requests * width
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[17 + 127 * i for i in range(requests)],
        cu_seqlens=list(range(0, rows + 1, width)),
        num_decode_tokens=rows,
        num_decode_requests=requests,
        verify_window_q=width,
        qwen4_mtp_max_seqs=requests,
    )
    check = up_mix._batch_mix(width, up_mix._matrix_up(requests))
    monkeypatch.setattr(check, "ready", {})
    flag = "VLLM_METAL_QWEN4_VERIFY_HC_FUSED"
    try:
        set_context(ctx)
        for _ in range(2):
            x = mx.random.normal((1, rows, 8192), dtype=mx.bfloat16)
            monkeypatch.setenv(flag, "0")
            expected = hc(x)
            monkeypatch.setenv(flag, "1")
            _assert_hc_bits(hc(x), expected)
            # Warm and cold calls must exercise the kernel, not just the fallback.
            assert check.ready[rows]
        if rows == 8:
            monkeypatch.setattr(mixed_hc._stream_check, "ready", {})
            prepare_verify_window(ctx)
            branch, gate = x[..., :2048], x[..., -4:]
            transition = mixed_hc._prepare_transition(ctx, hc, x, branch, gate)
            assert mixed_hc._stream_check.ready[rows]
            _assert_hc_bits(
                mixed_hc._from_normalized(hc, *transition, ctx=ctx),
                hc(mixed_hc.write_residual(x, branch, gate)),
            )
    finally:
        clear_context()


@pytest.fixture
def hybrid_hc(monkeypatch):
    _set_decode_fusions(monkeypatch, "0")
    monkeypatch.delenv(_HYBRID, raising=False)
    monkeypatch.setattr(projection, "_ready", {})
    monkeypatch.setattr(mixed_hc, "_ready", {})
    body = _hc_body()
    install_qwen4_prefill(body)
    try:
        yield body.hyper_connection_mixer
    finally:
        clear_context()


@pytest.mark.parametrize("seed", [3, 71, 2026])
def test_hybrid_raw_banks_match_singleton_down_and_row_invariant_injection(seed):
    mx.random.seed(seed)
    body = _hc_body()
    install_qwen4_prefill(body)
    hc = body.hyper_connection_mixer
    plan = hc._hc_projection
    assert plan is not None
    down = hc.input_mix_weight_down.inner
    inject = hc.block_inject_weight
    activate, _, _ = _qwen4_hyper_pointwise(4, 2048)
    for q in (1, 2, 3):
        x = mx.random.normal((1, 64 * q, 8192), dtype=mx.bfloat16)
        windows = mx.split(x, 64, axis=1)
        # _PrefillLinear projects down by depth. The four-output injector
        # instead uses a single gathered QMV for a multi-row window.
        expected = mx.concatenate(
            [down(row) for row in mx.split(x, x.shape[1], axis=1)], axis=1
        )
        expected_inject = mx.concatenate(
            [_row_invariant_quantized_projection(inject, w) for w in windows], axis=1
        )
        pairs = [projection._project(plan, w, gate_ready=False) for w in windows]
        low, injection = (
            mx.concatenate(parts, axis=1) for parts in zip(*pairs, strict=True)
        )
        activated = mx.concatenate(
            [projection._project(plan, w, gate_ready=True)[0] for w in windows], axis=1
        )
        _assert_hc_bits(
            (low, injection, activated), (expected, expected_inject, activate(expected))
        )


@pytest.mark.parametrize("q", [1, 2, 3])
def test_injection_cancellation_changes_the_rounded_gate(monkeypatch, q):
    body, hc = _affine8_hc(True)
    inject = hc.block_inject_weight
    hc.hc_norm.weight = mx.zeros_like(hc.hc_norm.weight)
    # Four values/lane lose -2^-20 between -32 and +32 in lane 0. Eight
    # values/lane keep it in lane 16 until simd_sum, breaking the BF16 tie
    # at -8.03125. The difference survives the gate's second BF16 rounding.
    cols = np.array([0, 128, 256, 512, 8192 - 256])
    packed = np.zeros(inject.weight.shape, dtype=np.uint32)
    packed[:, cols // 4] = 1
    scales = np.zeros(inject.scales.shape, dtype=np.float32)
    scales[:, cols // 64] = (-32, -(2**-20), 32, -8, -(2**-5))
    inject.weight = mx.array(packed)
    inject.scales = mx.array(scales, dtype=mx.bfloat16)
    inject.biases = mx.zeros_like(inject.biases)
    monkeypatch.setenv("VLLM_METAL_QWEN4_HC_DECODE_DOWN", "1")
    monkeypatch.setattr(mixed_hc, "_ready", {})
    install_qwen4_prefill(body)

    residual = mx.ones((1, q, 8192), dtype=mx.bfloat16)
    branch = mx.zeros((1, q, 2048), dtype=mx.bfloat16)
    gate = mx.ones((1, q, 4), dtype=mx.bfloat16)
    normed = hc.hc_norm(residual)
    expected = _row_invariant_quantized_projection(inject, normed)
    assert expected[0, 0, 0].item() == (-8.0625 if q == 1 else -8.0)
    _, _, injection_gate = _qwen4_hyper_pointwise(4, 2048)
    prepared = mixed_hc._try_hc_norm_inject(hc, residual, branch, gate)
    assert prepared is not None
    plan = hc._hc_projection
    assert plan is not None
    _, actual = projection._project(plan, normed, gate_ready=False)
    _assert_hc_bits((actual, prepared[2]), (expected, injection_gate(expected)))
    if q == 1:
        check = decode._down_checks[True, True]
        monkeypatch.setattr(check, "ready", {})
        deep = decode.try_decode_down(hc, _single_request(1), residual, branch, gate)
        assert deep is not None and check.ready == {1: True}
        _assert_hc_bits((deep[2],), (injection_gate(expected),))


def test_hybrid_preserves_affine_contraction_in_last_pack(hybrid_hc):
    hc = hybrid_hc
    down = hc.input_mix_weight_down
    inject = hc.block_inject_weight
    for bank in (down.inner, inject):
        bank.weight = mx.array(np.full(bank.weight.shape, 0xC0C0C0C0, dtype=np.uint32))
        bank.scales = mx.full_like(bank.scales, 1.5)
        bank.biases = mx.full_like(bank.biases, -288)
    plan = projection.prepare_hc_projection(down, inject)
    assert plan is not None
    # Rounding scale * dot before adding sum * bias cancels to zero.
    for q in (1, 2, 3):
        values = np.zeros((1, q, 8192), dtype=np.float32)
        values[..., -4:-2] = (1, 2**-21)
        x = mx.array(values, dtype=mx.bfloat16)
        expected = mx.tile(down.inner(x[:, :1]), (1, q, 1))
        actual = projection._project(plan, x, gate_ready=False)
        _assert_hc_bits(
            actual, (expected, _row_invariant_quantized_projection(inject, x))
        )


def test_singleton_injection_stress_matches_stock_one_row_calls(hybrid_hc):
    hc = hybrid_hc
    hc.hc_norm.weight = mx.linspace(-0.125, 0.125, 8192).astype(mx.bfloat16)
    branch = mx.random.normal((1, 1, 2048), dtype=mx.bfloat16)
    gate = mx.ones((1, 1, 4), dtype=mx.bfloat16)
    _, _, injection_gate = _qwen4_hyper_pointwise(4, 2048)
    # 100,000 outputs. Batch evaluation, but keep every projection M=1.
    for _ in range(50):
        residuals = mx.random.normal((1, 500, 8192), dtype=mx.bfloat16)
        gates, projections = [], []
        for row in mx.split(residuals, 500, axis=1):
            prepared = mixed_hc._try_hc_norm_inject(hc, row, branch, gate)
            assert prepared is not None
            _, normed, actual = prepared
            gates.append(actual)
            # Isolate injection from any differences in the grouped norm.
            projections.append(hc.block_inject_weight(normed))
        expected = injection_gate(mx.concatenate(projections, axis=1))
        _assert_hc_bits((mx.concatenate(gates, axis=1),), (expected,))


@pytest.mark.parametrize("q", [1, 2, 3])
@pytest.mark.parametrize("carried", [False, True], ids=["direct", "residual"])
def test_hybrid_switch_preserves_full_hc_and_uses_one_dispatch(
    hybrid_hc, monkeypatch, q, carried
):
    hc = hybrid_hc
    ctx = _single_request(q)
    set_context(ctx)
    x = mx.random.normal((1, q, 8192), dtype=mx.bfloat16)
    if carried:
        branch = mx.random.normal((1, q, 2048), dtype=mx.bfloat16)
        gate = mx.random.normal((1, q, 4), dtype=mx.bfloat16)
        prepared = mixed_hc._try_hc_norm_inject(hc, x, branch, gate)
        assert prepared is not None

    def run():
        if carried:
            return mixed_hc._from_normalized(hc, *prepared, ctx=ctx)
        return hc(x)

    with patch.object(projection, "_project", wraps=projection._project) as launch:
        monkeypatch.setenv(_HYBRID, "0")
        expected = run()
        if carried:
            _assert_hc_bits(expected, hc(mixed_hc.write_residual(x, branch, gate)))
        launch.assert_not_called()
        monkeypatch.setenv(_HYBRID, "1")
        first = run()
        # Only the first call may also evaluate the original down projection.
        with patch.object(
            type(hc.input_mix_weight_down),
            "__call__",
            side_effect=AssertionError("unexpected split down projection"),
        ):
            warm = run()
        _assert_hc_bits(first, expected)
        _assert_hc_bits(warm, expected)
        assert launch.call_count == 2
        assert projection._ready == {(q, carried): True}


def test_hybrid_rejects_prefill_other_requests_and_wrong_shapes(hybrid_hc):
    hc = hybrid_hc
    ctx = _single_request(2)
    x = mx.zeros((1, 2, 8192), dtype=mx.bfloat16)
    with patch.object(projection, "_project") as launch:
        for other in (
            replace(ctx, num_decode_requests=0, num_decode_tokens=0, verify_window_q=1),
            replace(
                ctx,
                cu_seqlens=[0, 1, 2],
                offsets=[19, 0],
                num_decode_tokens=1,
                verify_window_q=1,
            ),
            replace(
                ctx,
                cu_seqlens=[0, 1, 2],
                offsets=[19, 23],
                num_decode_requests=2,
                verify_window_q=1,
            ),
            replace(ctx, verify_window_q=1),
            replace(ctx, segment_positions=[]),
            replace(ctx, all_rows_consumed=True),
            replace(ctx, cu_seqlens=[0, 1]),
            replace(ctx, qwen4_final_tail_rows=1),
        ):
            assert projection.try_hc_projection(hc, x, other) is None
        for invalid in (
            x.astype(mx.float16),
            x[:, :1],
            x[..., :2048],
            mx.tile(x, (2, 1, 1)),
        ):
            assert projection.try_hc_projection(hc, invalid, ctx) is None
        for gate in (x[..., :3], x[..., :4].astype(mx.float16)):
            assert projection.try_hc_projection(hc, x, ctx, gate) is None
        four = mx.tile(x, (1, 2, 1))
        c4 = replace(
            ctx,
            cu_seqlens=[0, 1, 2, 3, 4],
            offsets=[19] * 4,
            num_decode_requests=4,
            num_decode_tokens=4,
            verify_window_q=1,
        )
        for other in (_single_request(4), c4):
            assert projection.try_hc_projection(hc, four, other) is None
        hc.train()
        assert projection.try_hc_projection(hc, x, ctx) is None
        launch.assert_not_called()


def test_hybrid_rejects_incompatible_and_replaced_banks(hybrid_hc, monkeypatch):
    hc = hybrid_hc
    down = hc.input_mix_weight_down
    inject = hc.block_inject_weight
    x = mx.zeros((1, 1, 8192), dtype=mx.bfloat16)
    ctx = _single_request(1)
    for name, value in (("bits", 4), ("group_size", 32), ("mode", "mxfp8")):
        with monkeypatch.context() as change:
            change.setattr(down.inner, name, value)
            assert projection.prepare_hc_projection(down, inject) is None
            assert projection.try_hc_projection(hc, x, ctx) is None
    for name, value in (
        ("bias", mx.zeros((4,), dtype=mx.bfloat16)),
        ("weight", inject.weight[:3]),
        ("scales", inject.scales.astype(mx.float16)),
        ("biases", inject.biases[:, :-1]),
    ):
        with monkeypatch.context() as change:
            change.setitem(inject, name, value)
            assert projection.prepare_hc_projection(down, inject) is None
            assert projection.try_hc_projection(hc, x, ctx) is None
            assert (
                mixed_hc._try_hc_norm_inject(hc, x, x[..., :2048], x[..., :4]) is None
            )
    hc.block_inject_weight = _affine8(nn.Linear(8192, 4, bias=False))
    assert projection.try_hc_projection(hc, x, ctx) is None


def test_fast_host_revalidates_hc_after_parameter_update(hybrid_hc, monkeypatch):
    hc = hybrid_hc
    monkeypatch.setenv("VLLM_METAL_QWEN4_FAST_HOST", "1")
    ctx = _single_request(1)
    ctx.prepare_qwen4_decode()
    x = mx.ones((1, 1, 8192), dtype=mx.bfloat16)
    branch, gate = x[..., :2048], x[..., :4]
    assert projection.try_hc_projection(hc, x, ctx) is not None
    assert mixed_hc._try_hc_norm_inject(hc, x, branch, gate, fast_host=True) is not None
    replacement = mx.zeros_like(hc.block_inject_weight.weight)
    hc.update({"block_inject_weight": {"weight": replacement}})
    assert hc.parameters()["block_inject_weight"]["weight"] is replacement
    assert projection.try_hc_projection(hc, x, ctx) is None
    expected = mixed_hc._try_hc_norm_inject(hc, x, branch, gate)
    actual = mixed_hc._try_hc_norm_inject(hc, x, branch, gate, fast_host=True)
    _assert_hc_bits(actual, expected)

    # Both native snapshots held the old norm. Neither can retain it on fallback.
    previous_norm = weakref.ref(hc.hc_norm)
    hc.hc_norm = nn.Identity()
    assert mixed_hc._try_hc_norm_inject(hc, x, branch, gate, fast_host=True) is None
    assert previous_norm() is None


@pytest.mark.parametrize("failure", ["launch", "mismatch"])
def test_hybrid_first_call_failure_falls_back_once(hybrid_hc, monkeypatch, failure):
    hc = hybrid_hc
    set_context(_single_request(1))
    x = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
    monkeypatch.setenv(_HYBRID, "0")
    expected = hc(x)
    monkeypatch.setenv(_HYBRID, "1")
    with patch.object(projection, "_project") as launch:
        if failure == "launch":
            launch.side_effect = RuntimeError("kernel unavailable")
        else:
            normed = hc.hc_norm(x)
            launch.return_value = [
                hc.input_mix_weight_down(normed),
                mx.zeros((1, 1, 4), dtype=x.dtype),
            ]
        for _ in range(2):
            _assert_hc_bits(hc(x), expected)
        launch.assert_called_once()


@pytest.mark.parametrize("failure", ["launch", "mismatch"])
def test_verify_warmup_cannot_bypass_singleton_gate_check(hybrid_hc, failure):
    hc = hybrid_hc
    x = mx.ones((1, 2, 8192), dtype=mx.bfloat16)
    branch = mx.zeros((1, 2, 2048), dtype=mx.bfloat16)
    gate = mx.ones((1, 2, 4), dtype=mx.bfloat16)
    assert mixed_hc._try_hc_norm_inject(hc, x, branch, gate) is not None
    row = x[:, :1]
    with patch.object(mixed_hc, "_kernel") as kernel:
        launch = kernel.return_value
        if failure == "launch":
            launch.side_effect = RuntimeError("kernel unavailable")
        else:
            launch.return_value = row, hc.hc_norm(row), -gate[:, :1]
        for _ in range(2):
            assert (
                mixed_hc._try_hc_norm_inject(hc, row, branch[:, :1], gate[:, :1])
                is None
            )
        launch.assert_called_once()
    assert mixed_hc._try_hc_norm_inject(hc, x, branch, gate) is not None


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_expert_residual_preserves_bfloat_rounding():
    mx.random.seed(205)

    def sample(channels):
        return mx.random.normal((1, 2, channels)).astype(mx.bfloat16)

    residual = sample(8192)
    routed, shared = sample(2048), sample(2048)
    scale, gate = sample(1), sample(4)
    weight = sample(8192)[0, 0]

    def apply(experts):
        branch = routed if experts else routed + scale * shared
        return mixed_hc._stream_norm_kernel(experts)(
            inputs=[residual, branch, gate, mx.array([1e-6]), weight]
            + ([scale, shared] if experts else []),
            template=[("T", mx.bfloat16)],
            grid=(512, 4, 2),
            threadgroup=(512, 1, 1),
            output_shapes=[residual.shape] * 2,
            output_dtypes=[mx.bfloat16] * 2,
        )

    for a, b in zip(apply(True), apply(False), strict=True):
        np.testing.assert_array_equal(a.view(mx.uint16), b.view(mx.uint16))
