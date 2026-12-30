# SPDX-License-Identifier: Apache-2.0
"""Parity of the tensor-unit Qwen4 QSA sparse prefill kernel."""

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention

from vllm_metal import envs
from vllm_metal.attention.impls.qsa_nax import try_qsa_nax_prefill, try_qsa_nax_verify
from vllm_metal.attention.impls.qsa_prefill import try_grouped_qsa_prefill
from vllm_metal.metal import get_ops

_SCALE = 256**-0.5


def _requires_nax() -> None:
    if not mx.metal.is_available():
        pytest.skip("Requires a Metal GPU")
    if envs.VLLM_METAL_DISABLE_NAX or not get_ops().nax_supported():
        pytest.skip("Requires Metal tensor units")


def _inputs(offset: int, length: int, seed: int, *, packed: bool, qmul: float = 1.0):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    total = offset + length
    queries = (mx.random.normal((1, 16, length, 256)) * qmul).astype(mx.bfloat16)
    if packed:
        # The paged wrapper splits one [tokens, heads, K | V] gather.
        rows = mx.random.normal((total, 2, 512)).astype(mx.bfloat16)
        keys, values = mx.split(rows.transpose(1, 0, 2)[None], 2, axis=-1)
    else:
        keys = mx.random.normal((1, 2, total, 256)).astype(mx.bfloat16)
        values = mx.random.normal((1, 2, total, 256)).astype(mx.bfloat16)
    picks = [
        rng.choice((offset + t + 1) // 4, 512, replace=False) for t in range(length)
    ]
    blocks = mx.array(np.stack(picks)[None].astype(np.int32))
    ends = mx.arange(offset + 1, total + 1, dtype=mx.int32)[None]
    return queries, keys, values, blocks, ends


def _pages(k, v):
    """Use reversed pages with a partial last page and physical padding."""
    rows = mx.concatenate([k, v], axis=-1).transpose(0, 2, 1, 3)
    rows = mx.pad(rows, [(0, 0), (0, -rows.shape[1] % 128), (0, 0), (0, 0)])
    physical = mx.contiguous(rows.reshape(-1, 128, 2, 512)[::-1])
    pages = mx.arange(physical.shape[0] - 1, -1, -1, dtype=mx.int32)
    return mx.pad(physical, [(0, 0), (0, 1), (0, 0), (0, 0)])[:, :128], pages


def _f32(x: mx.array) -> np.ndarray:
    return np.array(x.astype(mx.float32))


@pytest.mark.parametrize(
    ("offset", "length", "packed", "qmul"),
    [
        (2047, 2, True, 1.0),
        (2050, 23, False, 1.0),
        (2047, 24, False, 1.0),
        (2052, 37, True, 1.0),
        (2049, 64, True, 6.0),
        (4101, 33, True, 1.0),
        (8190, 24, False, 6.0),
        (2048, 512, True, 1.0),
    ],
)
def test_nax_qsa_prefill_matches_reference_and_grouped(offset, length, packed, qmul):
    _requires_nax()
    q, k, v, blocks, ends = _inputs(offset, length, 0, packed=packed, qmul=qmul)
    kwargs = {"scale": _SCALE, "block_size": 4}
    actual = try_qsa_nax_prefill(q, *_pages(k, v), blocks, q_offset=offset, **kwargs)
    assert actual is not None
    expected = qsa_sparse_attention(q, k, v, blocks, ends, **kwargs)
    grouped = try_grouped_qsa_prefill(q, k, v, blocks, ends, **kwargs)
    a, e, g = _f32(actual), _f32(expected), _f32(grouped)
    assert np.isfinite(a).all()
    # Within one BF16 rounding of the reference everywhere.
    np.testing.assert_allclose(a, e, atol=2e-3, rtol=8e-3)
    # Only the last bit of rare elements may differ from the grouped kernel.
    assert np.mean(a != g) < 1e-3
    np.testing.assert_allclose(a, g, atol=2e-3, rtol=8e-3)


def test_qsa_pair_keeps_disjoint_lists_and_a_partly_visible_last_block():
    from vllm_metal.attention.impls import qsa_nax

    _requires_nax()
    # The union fills all 1024 slots. Block 1023 is a tail of query 0
    # and a full selected block of query 1. Zero logits give exact means.
    q = mx.zeros((1, 16, 2, 256), mx.bfloat16)
    k = mx.zeros((1, 2, 4096, 256), mx.bfloat16)
    v = mx.ones_like(k)
    v[:, :, 2048:] = -1
    v[:, :, -4:] = 64
    blocks = mx.arange(1024, dtype=mx.int32).reshape(1, 2, 512)
    out = try_qsa_nax_prefill(
        q,
        *_pages(k, v),
        blocks,
        q_offset=4094,
        scale=_SCALE,
        block_size=4,
        indices_in_position_order=True,
    )
    assert out is not None and qsa_nax._union_ready
    expected = mx.array([(2048 + 3 * 64) / 2051, (-2044 + 4 * 64) / 2048], mx.bfloat16)
    assert mx.all(out == expected[None, None, :, None]).item()


def test_nax_qsa_prefill_ignores_selection_order(monkeypatch):
    from vllm_metal.attention.impls import qsa_nax

    _requires_nax()
    q, k, v, blocks, _ = _inputs(2052, 24, 1, packed=True)
    view = _pages(k, v)
    shuffled = mx.array(np.random.default_rng(2).permuted(np.array(blocks), axis=-1))
    kwargs = {"q_offset": 2052, "scale": _SCALE, "block_size": 4}
    a = try_qsa_nax_prefill(q, *view, blocks, **kwargs)
    b = try_qsa_nax_prefill(q, *view, shuffled, **kwargs)
    ordered = mx.sort(blocks, axis=-1)
    c = try_qsa_nax_prefill(q, *view, ordered, indices_in_position_order=True, **kwargs)
    assert a is not None and b is not None and c is not None
    assert mx.array_equal(a, b).item()
    assert mx.array_equal(a, c).item()
    # Updating softmax on union boundaries instead of the row's own
    # 32-token boundaries changes BF16 results even with correct masks.
    monkeypatch.setattr(qsa_nax, "_union_ready", False)
    single = try_qsa_nax_prefill(
        q, *view, ordered, indices_in_position_order=True, **kwargs
    )
    assert single is not None and mx.array_equal(c, single).item()


@pytest.mark.parametrize("length", [1, 24])
def test_nax_qsa_prefill_keeps_the_causal_tail(length):
    _requires_nax()
    offset = 2052
    q, k, v, _, ends = _inputs(offset, length, 0, packed=False)
    # Make dropping a tail token visible after the softmax over 2,048 keys.
    v[:, :, offset:, :] *= 32
    blocks = (ends[..., None] // 4 - 512) + mx.arange(511, -1, -1, dtype=mx.int32)
    kwargs = {"scale": _SCALE, "block_size": 4}
    # The reference otherwise classifies the one-row prefill tail as decode.
    expected = qsa_sparse_attention(
        q, k, v, blocks, ends, allow_sparse_decode=True, **kwargs
    )
    actual = try_qsa_nax_prefill(q, *_pages(k, v), blocks, q_offset=offset, **kwargs)
    assert actual is not None
    np.testing.assert_allclose(_f32(actual), _f32(expected), atol=1e-3, rtol=1e-2)


def test_nax_qsa_prefill_declines_unsupported_inputs(monkeypatch):
    _requires_nax()
    q, k, v, blocks, _ = _inputs(2052, 24, 0, packed=False)
    bank, pages = _pages(k, v)
    kwargs = {"scale": _SCALE, "block_size": 4}
    # Empty input, incomplete selection budget, FP16 and block 8.
    assert (
        try_qsa_nax_prefill(
            q[:, :, :0], bank, pages, blocks[:, :0], q_offset=2052, **kwargs
        )
        is None
    )
    assert try_qsa_nax_prefill(q, bank, pages, blocks, q_offset=2046, **kwargs) is None
    assert (
        try_qsa_nax_prefill(q, bank, pages[:-1], blocks, q_offset=2052, **kwargs)
        is None
    )
    half = (q.astype(mx.float16), bank.astype(mx.float16), pages)
    assert try_qsa_nax_prefill(*half, blocks, q_offset=2052, **kwargs) is None
    assert (
        try_qsa_nax_prefill(
            q, bank, pages, blocks, q_offset=2052, scale=_SCALE, block_size=8
        )
        is None
    )
    monkeypatch.setenv("VLLM_METAL_QWEN4_QSA_NAX", "0")
    assert try_qsa_nax_prefill(q, bank, pages, blocks, q_offset=2052, **kwargs) is None


def test_qsa_verify_uses_each_rows_sparse_pages_and_causal_tail():
    _requires_nax()
    q, k, v, blocks, ends = _inputs(2078, 2, 17, packed=True)
    # Row 0 sees three tail tokens. Row 1 closes a group and uses a different
    # selection. Reverse the two physical pages, with the tail on the second.
    v[:, :, -4:] *= 32
    bank = mx.concatenate([k, v], axis=-1).transpose(0, 2, 1, 3)
    bank = mx.contiguous(bank.reshape(2, 1040, 2, 512)[::-1])
    tables = mx.array([[1, 0], [1, 0]], dtype=mx.int32)
    query = mx.contiguous(q.swapaxes(0, 2))
    args = (query, bank, blocks[0], [2079, 2080], tables, _SCALE)
    expected = qsa_sparse_attention(q, k, v, blocks, ends, scale=_SCALE, block_size=4)
    actual = try_qsa_nax_verify(*args)
    assert actual is not None
    np.testing.assert_allclose(
        _f32(actual.swapaxes(0, 2)), _f32(expected), atol=2e-3, rtol=8e-3
    )


def test_verify_parts_follow_available_parallelism():
    from vllm_metal.attention.impls.qsa_nax import _verify_parts

    assert _verify_parts(20, 2, 2) == 32
    assert _verify_parts(20, 8, 2) == 16
    assert _verify_parts(40, 8, 2) == _verify_parts(20, 8, 1) == 32
    assert _verify_parts(10, 40, 2) == 1
    assert _verify_parts(0, 8, 2) == 32


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
def test_short_verify_reduction_excludes_inactive_lanes():
    from vllm_metal.attention.impls.qsa_paged_decode import merge_paged_partials

    # Adjacent heads have different peaks. Reading the next head underflows
    # the first one even if the out-of-range lanes skip the summation.
    q = mx.zeros((1, 2, 1, 4), dtype=mx.bfloat16)
    partials = mx.arange(64, dtype=mx.float32).reshape(2, 8, 4)
    peaks = mx.broadcast_to(mx.array([0.0, 200.0])[:, None], (2, 8))
    stats = mx.stack([peaks, mx.ones_like(peaks)], axis=-1)
    output = merge_paged_partials(q, partials, stats)
    assert mx.array_equal(output.reshape(2, 4), mx.mean(partials, axis=1)).item()
