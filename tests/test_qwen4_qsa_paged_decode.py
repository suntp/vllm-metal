# SPDX-License-Identifier: Apache-2.0
"""Single-row QSA parity with MLX attention on gathered cache rows."""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_metal import envs

_SWITCH = "VLLM_METAL_QWEN4_QSA_PAGED_DECODE"


@pytest.fixture(scope="module", autouse=True)
def metal():
    # Check before the per-test RNG fixture. A failed MLX native import
    # cannot be retried safely in the same process on headless macOS.
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Requires a Metal GPU")
    return mx


def test_paged_decode_defaults_on_with_rollback(monkeypatch):
    monkeypatch.delenv(_SWITCH, raising=False)
    assert envs.VLLM_METAL_QWEN4_QSA_PAGED_DECODE
    monkeypatch.setenv(_SWITCH, "0")
    assert not envs.VLLM_METAL_QWEN4_QSA_PAGED_DECODE


def _case(mx, end, rows, heads, kv_heads, dim, dtype, topk):
    from vllm_metal.attention.caches.qsa import QSAPageView

    rng = np.random.default_rng(31)
    pages = (end + rows - 1) // rows
    table = rng.permutation(np.arange(1, pages + 1)).tolist()
    table.append(-1)  # Unused scheduler capacity is outside the visible prefix.
    width = 2 * dim + 8
    raw = mx.random.normal(
        (pages + 1, rows + 1, kv_heads, width), dtype=dtype, key=mx.random.key(8)
    )
    bank = raw[:, :rows, :, : 2 * dim]
    strides = ((rows + 1) * kv_heads * width, kv_heads * width, width, 1)

    def gather(_, ids, *, paged=False):
        return bank[ids // rows, ids % rows] if paged else bank[ids]

    kv = QSAPageView.__new__(QSAPageView)
    kv._rows_per_page = rows
    kv._views = SimpleNamespace(
        descriptors=[(0, bank.shape, strides, 0, dtype)],
        block_range=lambda _, first, stop: bank[first:stop],
        gather_rows=gather,
    )
    q = mx.random.normal((1, heads, 1, dim), dtype=dtype, key=mx.random.key(9))
    blocks = None
    if topk:
        chosen = rng.choice(end // 4, topk, replace=False)
        blocks = mx.array(chosen[None, None], dtype=mx.int32)
    return q, kv, table, blocks


def _assert_close(mx, actual, expected):
    assert actual is not None
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    got = np.asarray(actual.astype(mx.float32))
    ref = np.asarray(expected.astype(mx.float32))
    rtol = 1e-2 if actual.dtype == mx.bfloat16 else 2e-3
    np.testing.assert_allclose(got, ref, atol=0.2 * rtol, rtol=rtol)
    assert np.max(np.abs(got - ref)) <= rtol * np.max(np.abs(ref))


@pytest.mark.parametrize(
    "end,rows,heads,kv_heads,dim,dtype,topk",
    [
        (1, 16, 8, 1, 128, "float16", 0),
        (3, 16, 4, 4, 128, "bfloat16", 0),
        (17, 16, 4, 4, 128, "bfloat16", 0),
        (256, 16, 16, 4, 256, "float16", 0),
        # Metal aligns the hybrid GDN page to a multiple of 16 K/V rows.
        (2047, 544, 16, 2, 256, "bfloat16", 0),
        (2049, 1056, 16, 2, 256, "bfloat16", 0),
        (2051, 16, 16, 2, 256, "bfloat16", 0),
        (2060, 16, 16, 2, 256, "bfloat16", 512),
        (4097, 16, 8, 1, 128, "float16", 512),
        (8194, 1056, 16, 2, 256, "bfloat16", 512),
        (4099, 544, 16, 4, 256, "bfloat16", 512),
    ],
)
def test_paged_decode_matches_gather(
    metal, end, rows, heads, kv_heads, dim, dtype, topk
):
    from vllm_metal.attention.impls.qsa_paged_decode import try_paged_decode

    mx = metal
    q, kv, table, blocks = _case(
        mx, end, rows, heads, kv_heads, dim, getattr(mx, dtype), topk
    )
    packed = (
        kv.read_prefix(table, end, single_decode=True)
        if blocks is None
        else kv.read_decode_blocks(table, blocks, 4, end)
    )
    k, v = mx.split(packed.transpose(1, 0, 2)[None], 2, axis=-1)
    expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5)
    actual = try_paged_decode(
        q, kv, table, end, scale=dim**-0.5, blocks=blocks, ratio=4
    )
    _assert_close(mx, actual, expected)


@pytest.mark.parametrize("topk,single_decode", [(0, False), (2, True), (2, False)])
def test_decode_switch_preserves_gate_and_bypasses_gather(
    metal, monkeypatch, topk, single_decode
):
    from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper, _DecodeRow

    mx = metal
    q, kv, table, blocks = _case(mx, 19, 16, 4, 4, 128, mx.bfloat16, topk)
    inner = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=4, head_dim=128),
        rotary_emb=SimpleNamespace(dim=64),
        scale=0.125,
    )
    wrapper = QSAPagedAttentionWrapper(inner, SimpleNamespace(kv=kv))
    gate = mx.linspace(-4, 4, q.size).astype(q.dtype).reshape(1, 1, -1)
    row = _DecodeRow(q, gate, table, 19, blocks)
    kwargs = {"single_decode": single_decode, "compile_gate": single_decode}
    with monkeypatch.context() as baseline:
        baseline.setattr(kv, "decode_view", lambda *a: pytest.fail("paged decode"))
        baseline.setenv(_SWITCH, "0")
        reference = wrapper._gather_decode(row, **kwargs)
        assert reference.shape == gate.shape
        if topk:
            baseline.setenv(_SWITCH, "1")
            _assert_close(mx, wrapper._gather_decode(row, verify=True), reference)
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setattr(
        kv._views, "gather_rows", lambda *a, **kw: pytest.fail("gather")
    )
    _assert_close(mx, wrapper._gather_decode(row, **kwargs), reference)


def test_unsupported_decode_view_falls_back(metal):
    from vllm_metal.attention.impls.qsa_paged_decode import try_paged_decode

    mx = metal
    q, kv, table, _ = _case(mx, 17, 16, 4, 4, 128, mx.bfloat16, 0)
    assert try_paged_decode(q, kv, table[:1], 17, scale=0.1) is None
    assert try_paged_decode(q, kv, [1, -1], 17, scale=0.1) is None
    assert try_paged_decode(q.astype(mx.float16), kv, table, 17, scale=0.1) is None
    _, shape, strides, _, dtype = kv._views.descriptors[0]
    kv._views.descriptors[0] = (0, shape, strides, 1, dtype)
    assert try_paged_decode(q, kv, table, 17, scale=0.1) is None


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([1, 1, 1, 1, 1, 1, 1], (32, "float32")),
        ([1, 0, 0, 0, 0, 0, 1], (64, "bfloat16")),
        ([1, 1, 0, 0, 0, 0, 1], (128, "bfloat16")),
        ([1, 0, 1, 0, 0, 0, 1], None),
        ([0, 0, 0, 0, 0, 0, 0], None),
    ],
)
def test_reduction_is_cached_without_device_names(metal, monkeypatch, flags, expected):
    from vllm_metal.attention.impls import qsa_paged_decode as paged

    mx = metal
    calls = []

    def reference(q, k, v, *, scale):
        calls.append((q.shape, k.shape))
        return mx.array(flags, dtype=q.dtype)[None, None, None]

    monkeypatch.setattr(mx, "device_info", lambda: pytest.fail("chip lookup"))
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", reference)
    paged._sdpa_reduction.cache_clear()
    try:
        for visible in (2048, 2048):
            result = paged._sdpa_reduction(
                8, 128, mx.bfloat16, paged._reduction_size(visible)
            )
            if expected is None:
                assert result is None
            else:
                assert result == (expected[0], getattr(mx, expected[1]))
        assert calls == [((1, 8, 1, 128), (1, 1, 2048, 128))]
    finally:
        paged._sdpa_reduction.cache_clear()


@pytest.mark.parametrize("count", [1023, 1024, 1025, 2047, 2048, 2051])
@pytest.mark.parametrize("heads,kv_heads,dim", [(4, 1, 128), (8, 1, 128), (16, 2, 256)])
def test_reduction_matches_mlx_rounding_on_uniform_attention(
    metal, count, heads, kv_heads, dim
):
    from vllm_metal.attention.impls.qsa_paged_decode import try_paged_decode

    mx = metal
    q, kv, table, _ = _case(mx, count, 256, heads, kv_heads, dim, mx.bfloat16, 0)
    packed = kv.read_prefix(table, count, single_decode=True)
    k, v = mx.split(packed.transpose(1, 0, 2)[None], 2, axis=-1)
    q = mx.zeros_like(q)
    expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)
    y = try_paged_decode(q, kv, table, count, scale=1.0)
    assert y is not None
    np.testing.assert_array_equal(y.view(mx.uint16), expected.view(mx.uint16))
