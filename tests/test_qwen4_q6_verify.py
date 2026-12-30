# SPDX-License-Identifier: Apache-2.0
"""The shared affine Q6 verifier must reproduce the singleton reduction."""

from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vllm_metal.attention.impls.affine_q6 import affine_q6_verify, indexed_q6_scores


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal affine kernels")
def test_shortlist_ties_tail_and_indexed_rescore():
    from vllm_metal.v1.native_logprobs import _topk_token_ids

    # A repeated maximum overflows the fast list, whereas the best
    # candidate of the other row is in a partial tile.
    logits = mx.zeros((2, 8193), mx.bfloat16)
    logits[1, -1] = 3
    logits[1, :8] = 2
    ids = _topk_token_ids(logits, 8, shortlist=True)
    assert ids.tolist() == [list(range(8)), [8192, *range(7)]]
    linear = nn.Linear(256, 16, bias=False)
    linear.set_dtype(mx.bfloat16)
    head = linear.to_quantized(group_size=64, bits=6)
    rows = mx.stack([mx.ones((256,), mx.bfloat16), -mx.ones((256,), mx.bfloat16)])
    ids = mx.array([list(range(8)), list(range(15, 7, -1))], mx.int32)
    ref = mx.take_along_axis(head(rows), ids, axis=1)
    assert mx.array_equal(indexed_q6_scores(head, rows, ids), ref).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal affine kernels")
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_q6_head_matches_singleton_outputs(width: int, dtype) -> None:
    mx.random.seed(13)
    linear = nn.Linear(2048, 128, bias=False)
    linear.set_dtype(dtype)
    head = linear.to_quantized(group_size=64, bits=6)
    rows = mx.random.normal((1, width, 2048)).astype(dtype)
    expected = mx.concatenate(
        [head(mx.contiguous(rows[:, i : i + 1])) for i in range(width)], axis=1
    )
    actual = affine_q6_verify(head, rows)
    assert actual is not None
    np.testing.assert_array_equal(
        actual.astype(mx.float32), expected.astype(mx.float32)
    )
    assert affine_q6_verify(head, rows[:, :1]) is None

    assert affine_q6_verify(head, mx.concatenate([rows, rows], axis=1)) is None
    assert affine_q6_verify(linear.to_quantized(group_size=64, bits=4), rows) is None

    biased = nn.Linear(2048, 128, bias=True)
    biased.set_dtype(dtype)
    assert affine_q6_verify(biased.to_quantized(group_size=64, bits=6), rows) is None


def test_only_single_request_qwen4_verify_uses_shared_head():
    from vllm_metal.v1 import model_adapter

    adapter = model_adapter.DefaultModelAdapter()
    head = nn.Linear(2048, 128, bias=False).to_quantized(group_size=64, bits=6)
    model = SimpleNamespace(
        lm_head=head, args=SimpleNamespace(model_type="qwen4_moe_text")
    )
    rows = mx.zeros((1, 2, 2048))
    ctx = SimpleNamespace(
        num_decode_requests=1, offsets=[0], num_decode_tokens=2, cu_seqlens=[0, 2]
    )
    with (
        patch.object(model_adapter, "get_context", return_value=ctx),
        patch.object(model_adapter, "affine_q6_verify", return_value=None) as route,
        patch.object(
            model_adapter,
            "project_verify_decode_rows",
            wraps=model_adapter.project_verify_decode_rows,
        ) as fallback,
    ):
        result = adapter._compute_target_logits(model, rows)
        route.assert_called_once_with(head, rows)
        fallback.assert_called_once_with(head, rows, [0, 2], 1)
        np.testing.assert_array_equal(result, head(rows))
        for requests, offsets in [(2, [0, 0]), (1, [0, 0]), (0, [0])]:
            ctx.num_decode_requests, ctx.offsets = requests, offsets
            np.testing.assert_array_equal(
                adapter._compute_target_logits(model, rows), result
            )
        route.assert_called_once()
        fallback.assert_called_once()
