# SPDX-License-Identifier: Apache-2.0
import mlx.core as mx
import pytest

from vllm_metal import envs
from vllm_metal.attention.impls.qsa_paged_scores import (
    score_paged_index,
    score_paged_index_batch,
)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("zero_scores", [False, True])
def test_batched_index_preserves_scores_and_ordered_topk(zero_scores):
    # Padded underlying row strides and separate permutations per request.
    rows, stride = 16, 144
    keys = mx.random.normal((40, rows, stride), key=mx.random.key(44)).astype(
        mx.bfloat16
    )[..., :128]
    query = mx.random.normal((4, 4, 1, 128), key=mx.random.key(45)).astype(mx.bfloat16)
    if zero_scores:
        query = mx.zeros_like(query)
    offsets = mx.arange(40, dtype=mx.int32)
    pages = mx.stack([(offsets * 7 + 3 * i) % 40 for i in range(4)])
    lengths = [513, 544, 575, 608]
    batched = score_paged_index_batch(
        query, keys, pages, rows * stride, stride, lengths
    )
    chosen = mx.argpartition(batched, kth=-512)[..., -512:]
    for i, length in enumerate(lengths):
        independent = score_paged_index(
            query[i : i + 1], keys, pages[i], rows * stride, stride, length
        )
        assert mx.array_equal(batched[i : i + 1, :, :length], independent).item()
        assert mx.all(batched[i, :, length:] == -mx.inf).item()
        expected = mx.argpartition(independent, kth=-512)[..., -512:]
        assert mx.array_equal(chosen[i : i + 1], expected).item()


def test_batched_index_defaults_on_with_rollback(monkeypatch):
    key = "VLLM_METAL_QSA_BATCH_INDEX"
    monkeypatch.delenv(key, raising=False)
    assert envs.environment_variables[key]() is True
    monkeypatch.setenv(key, "0")
    assert envs.environment_variables[key]() is False
