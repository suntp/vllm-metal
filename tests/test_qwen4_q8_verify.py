# SPDX-License-Identifier: Apache-2.0
"""Shared-weight Q8 must retain the corresponding singleton qmv arithmetic."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vllm_metal.attention.impls.affine_q8_verify import affine_q8_verify


def test_verify_binding_rechecks_weights_format_and_width(monkeypatch):
    from vllm_metal.attention.context import (
        PagedAttentionContext,
        clear_context,
        set_context,
    )
    from vllm_metal.attention.impls import affine_q8_verify as q8
    from vllm_metal.attention.impls.qwen4_verify import prepare_verify_window

    linear = nn.Linear(512, 8, bias=False)
    linear.set_dtype(mx.bfloat16)
    head = linear.to_quantized(group_size=64, bits=8)
    x = mx.zeros((1, 3, 512), dtype=mx.bfloat16)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", "1")
    builds = []

    def kernel():
        builds.append(True)

        def launch(*, inputs, output_shapes, **kwargs):
            assert output_shapes == [(1, inputs[0].shape[1], 8)]
            return [inputs[1]]

        return launch

    monkeypatch.setattr(q8, "_kernel", kernel)
    try:
        for rows in (2, 3):
            ctx = PagedAttentionContext(
                slot_mapping=[],
                offsets=[1],
                num_decode_requests=1,
                num_decode_tokens=rows,
                cu_seqlens=[0, rows],
                verify_window_q=rows,
                qwen4_mtp_max_seqs=1,
            )
            prepare_verify_window(ctx)
            set_context(ctx)
            for _ in range(2):
                assert affine_q8_verify(head, x[:, :rows]) is head.weight
        assert len(builds) == 2
        head.weight = head.weight + 1
        assert affine_q8_verify(head, x) is head.weight
        head.bits = 4
        assert affine_q8_verify(head, x) is None
        head.bits = 8
        head.scales = head.scales[:, :-1]
        assert affine_q8_verify(head, x) is None
    finally:
        clear_context()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_nax_q8_unpack_preserves_each_byte():
    from vllm_metal.metal import _read_v2_metal_source, get_ops

    if not get_ops().nax_supported():
        pytest.skip("requires NAX")
    unpack = mx.fast.metal_kernel(
        name="verify_qwen4_unpack_q8",
        input_names=["words"],
        output_names=["values"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source="""
            uint i = thread_position_in_grid.x;
            ((device float4*)values)[i] = qwen4_unpack_q8(words[i]);
        """,
    )
    # Exercise every code in every byte position, with distinct neighbors.
    codes = np.arange(256, dtype=np.uint8)[:, None] + np.array(
        [0, 1, 127, 255], dtype=np.uint8
    )
    (actual,) = unpack(
        inputs=[mx.array(codes.view(np.uint32).ravel())],
        grid=(256, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[codes.shape],
        output_dtypes=[mx.float32],
    )
    np.testing.assert_array_equal(np.asarray(actual), codes)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(("k", "n"), [(2048, 32), (2048, 128), (4096, 256)])
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_q8_verify_matches_native_singletons(k: int, n: int, width: int, dtype) -> None:
    mx.random.seed(27)
    linear = nn.Linear(k, n, bias=False)
    linear.set_dtype(dtype)
    head = linear.to_quantized(group_size=64, bits=8)
    x = mx.random.normal((1, width, k)).astype(dtype)

    expected = mx.concatenate(
        [head(mx.contiguous(x[:, j : j + 1])) for j in range(width)], axis=1
    )
    actual = affine_q8_verify(head, x)
    if width == 3 or dtype == mx.bfloat16:
        assert actual is not None
        np.testing.assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
    else:
        assert actual is None
    assert affine_q8_verify(head, x[:, :1]) is None

    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm_metal.attention.impls import linear as gdn
    from vllm_metal.attention.impls.qwen4_prefill import (
        _PackedProjection,
        _PrefillLinear,
    )

    state = SimpleNamespace(
        exact_verify_projection=True,
        fused_verify=False,
        num_decode_requests=1,
        cu_seqlens=[0, width],
    )
    with patch.object(gdn, "affine_q8_verify", wraps=affine_q8_verify) as use_q8:
        routed = gdn.GDNPagedAttentionWrapper._project(
            (_PackedProjection if dtype == mx.float16 else _PrefillLinear)(head),
            x,
            state,
        )
        if width == 3:
            use_q8.assert_called_once_with(head, x)
        else:
            use_q8.assert_not_called()
    np.testing.assert_array_equal(routed.view(mx.uint16), expected.view(mx.uint16))

    state.cu_seqlens = [0, width - 1, width]
    with patch.object(gdn, "affine_q8_verify") as bypassed:
        gdn.GDNPagedAttentionWrapper._project(head, x, state)
        bypassed.assert_not_called()


@pytest.mark.parametrize(
    ("k", "bits", "bias"), [(768, 8, False), (2048, 4, False), (2048, 8, True)]
)
def test_ineligible_affine_projection_falls_back(k, bits, bias):
    linear = nn.Linear(k, 128, bias=bias)
    linear.set_dtype(mx.bfloat16)
    layer = linear.to_quantized(group_size=64, bits=bits)
    assert affine_q8_verify(layer, mx.zeros((1, 3, k), dtype=mx.bfloat16)) is None
