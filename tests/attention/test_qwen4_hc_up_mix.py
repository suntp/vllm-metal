# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    _qwen4_hyper_pointwise,
)

from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_hc_up_mix as up_mix
from vllm_metal.attention.impls.qwen4_mixed_hc import _can_fuse
from vllm_metal.attention.impls.qwen4_prefill import install_qwen4_prefill

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Requires a Metal GPU"
)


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


@pytest.mark.parametrize("inject", [False, True], ids=["mixer", "attention"])
def test_single_decode_hc_matches_stock_with_independent_switches(monkeypatch, inject):
    mx.random.seed(705)
    body, hc = _affine8_hc(inject)
    x = mx.random.normal((1, 1, 8192), dtype=mx.bfloat16)
    ref = hc(x)
    expected = ref if inject else (ref,)
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[19],
        cu_seqlens=[0, 1],
        num_decode_tokens=1,
        num_decode_requests=1,
    )
    mix_key = "VLLM_METAL_QWEN4_COMPILED_HC"
    norm_key = "VLLM_METAL_QWEN4_HC_DECODE_NORM"
    monkeypatch.delenv(mix_key, raising=False)
    monkeypatch.delenv(norm_key, raising=False)
    monkeypatch.setenv("VLLM_METAL_QWEN4_HC_UP_MIX", "0")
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
            for got, want in zip(
                result if inject else (result,), expected, strict=True
            ):
                np.testing.assert_array_equal(got.view(mx.uint16), want.view(mx.uint16))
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


@pytest.mark.parametrize("scale", [0.25, 1.0, 4.0])
def test_affine8_up_mix_preserves_stock_packed_bf16_bits(scale):
    mx.random.seed(605)
    up = _affine8(nn.Linear(256, 8192, bias=False))
    _, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    assert up_mix.supports_hc_up_mix(up)
    for _ in range(4):
        low = mx.random.normal((1, 4, 256), dtype=mx.bfloat16) * scale
        normed = mx.random.normal((1, 4, 8192), dtype=mx.bfloat16)
        actual = up_mix.try_hc_up_mix(up, low, normed)
        assert actual is not None
        expected = mix(up(low), normed)
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()
    assert up_mix.try_hc_up_mix(up, low[:, :3], normed[:, :3]) is None


def test_same_packed_width_changes_only_pure_c4_and_preserves_mixed_path(monkeypatch):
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
    assert _can_fuse(hc)
    object.__setattr__(hc, "_up_mix_linear", hc.input_mix_weight_up)
    hc.__class__ = up_mix.FusedHCUpMix
    assert _can_fuse(hc)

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


def test_prefill_up_mix_keeps_decode_prefix_and_partial_tile(monkeypatch):
    if not up_mix.get_ops().nax_supported():
        pytest.skip("Requires Metal tensor units")
    monkeypatch.setenv("VLLM_METAL_QWEN4_HC_UP_MIX", "1")
    monkeypatch.setattr(up_mix, "_prefill_ready", None)
    mx.random.seed(93)
    cfg = SimpleNamespace(
        hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6
    )
    hc = up_mix.FusedHCUpMix(cfg).eval()
    hc.input_mix_weight_up = _affine8(hc.input_mix_weight_up)
    hc.set_dtype(mx.bfloat16)
    up = hc.input_mix_weight_up
    object.__setattr__(hc, "_up_mix_linear", up)
    # Three decode rows and 65 prefill rows exercise both sides of the split.
    normed = mx.random.normal((1, 68, 8192), dtype=mx.bfloat16)
    activate, mix, _ = _qwen4_hyper_pointwise(4, 2048)
    low = activate(hc.input_mix_weight_down(normed))
    projected = mx.concatenate([up(low[:, :3]), up(low[:, 3:])], axis=1)
    expected = mix(projected, normed)
    actual = up_mix.mix_normalized(hc, normed, decode_rows=3)
    assert up_mix._prefill_ready is True
    np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.parametrize("width", [2, 3])
def test_verify_hc_matches_wrapped_projections_and_serial_mixing(monkeypatch, width):
    monkeypatch.setenv("VLLM_METAL_EXPERIMENT_QWEN4_MTP", "1")
    monkeypatch.setattr(up_mix._verify_mix, "ready", {})
    monkeypatch.setattr(up_mix._verify_norm, "ready", {})
    mx.random.seed(483)
    body, hc = _affine8_hc(inject=True)
    install_qwen4_prefill(body)
    ctx = PagedAttentionContext(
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
            set_context(ctx)
            monkeypatch.setenv(key, "0")
            expected = hc(x)
            monkeypatch.setenv(key, "1")
            actual = hc(x)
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
