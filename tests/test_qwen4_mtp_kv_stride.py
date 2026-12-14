# SPDX-License-Identifier: Apache-2.0
"""Validate the draft attention stride, including a poisoned unused tail."""

from copy import deepcopy
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

from tests.attention.test_qwen4_paged_state import _tiny_qwen4_config
from vllm_metal.v1 import qwen4_draft_attention as draft


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_native_draft_attention_uses_backing_only_for_indexed_rows(monkeypatch, dtype):
    cfg = _tiny_qwen4_config()
    cfg.num_key_value_heads = 2
    cfg.num_attention_heads = 4
    ref = Qwen4ExpAttention(cfg)
    ref.set_dtype(dtype)
    opt = deepcopy(ref)
    draft.install_draft_attention(
        SimpleNamespace(layers=[SimpleNamespace(self_attn=opt)])
    )
    assert type(ref) is Qwen4ExpAttention
    assert type(opt) is draft.DraftAttention
    native, fast = QSAKVCache(), QSAKVCache()
    shapes = []

    def trace(q, k, v, *args, **kw):
        shapes.append((k.shape[2], v.shape[2]))
        return dispatch(q, k, v, *args, **kw)

    dispatch = draft.dispatch_qsa_attention
    monkeypatch.setattr(draft, "dispatch_qsa_attention", trace)
    indexed = (
        dtype != mx.float32
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )
    for step, width in enumerate([9, 2, 1, 2, 3, 241, 2]):
        if step == 4:
            native.trim(1)
            fast.trim(1)
        before = native.offset
        for cache in (native, fast):
            cache.prefix_cache_reserve(before + width)
            if cache.keys is not None:
                cache.keys[:, :, before:, :] = float("nan")
                cache.values[:, :, before:, :] = float("nan")
        x = mx.random.normal(
            (1, width, cfg.hidden_size), key=mx.random.key(step)
        ).astype(dtype)
        positions = mx.arange(before + 6300, before + 6300 + width)[None]
        mask = "causal" if width > 1 else None
        expected = ref(x, mask, native, positions)
        actual = opt(x, mask, fast, positions)
        assert mx.array_equal(actual, expected).item()
        assert fast.offset == native.offset == before + width
        for left, right in zip(native.state, fast.state, strict=True):
            if isinstance(left, mx.array):
                assert mx.array_equal(left, right).item()
            else:
                assert left == right
        if width > 1:
            stride = fast.keys.shape[2] if indexed else fast.offset
            assert shapes.pop() == (stride, stride)
        assert not shapes
