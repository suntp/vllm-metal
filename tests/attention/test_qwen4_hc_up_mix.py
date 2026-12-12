# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    _qwen4_hyper_pointwise,
)

from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_hc_up_mix as up_mix
from vllm_metal.attention.impls.qwen4_mixed_hc import _can_fuse

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Requires a Metal GPU"
)


def _affine8(linear):
    linear.weight = linear.weight.astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8).eval()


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
