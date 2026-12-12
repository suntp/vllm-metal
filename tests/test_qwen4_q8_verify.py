# SPDX-License-Identifier: Apache-2.0
"""Shared-weight Q8 must retain the corresponding singleton qmv arithmetic."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vllm_metal.attention.impls.affine_q8_verify import affine_q8_verify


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
