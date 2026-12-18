# SPDX-License-Identifier: Apache-2.0
"""Batch short-window one-query score products without changing index selection."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.attention.impls.qsa import (
    _dense_prefix_length,
    _verify_score_end,
)
from vllm_metal.attention.impls.qsa_selection import select_blocks


@pytest.mark.skipif(
    not mx.metal.is_available(), reason="checks Metal matvec arithmetic"
)
@pytest.mark.parametrize("complete", [513, 2048, 8192])
@pytest.mark.parametrize("width", [2, 3])
def test_grouped_single_query_indexes_match_singletons(
    complete: int, width: int
) -> None:
    mx.random.seed(31)
    indexer = SimpleNamespace(
        head_dim=128,
        compress_ratio=4,
        block_topk=512,
        q_layernorm=lambda x: x,
        _apply_rope=lambda x, p: x,
    )
    query = mx.random.normal((width, 4, 128)).astype(mx.bfloat16)
    keys = mx.random.normal((complete, 128)).astype(mx.bfloat16)
    positions = mx.arange(complete * 4, complete * 4 + width)[None]
    ends = positions + 1
    result = select_blocks(
        indexer,
        query,
        keys,
        positions,
        ends,
        key_len=complete * 4 + width,
        batch_single_queries=True,
    ).selected_blocks
    expected = mx.concatenate(
        [
            select_blocks(
                indexer,
                query[j : j + 1],
                keys,
                positions[:, j : j + 1],
                ends[:, j : j + 1],
                key_len=complete * 4 + j + 1,
            ).selected_blocks
            for j in range(width)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("past", range(2049, 2057))
def test_sparse_spans_do_not_cross_key_or_dense_boundaries(past, share):
    length = 3
    dense = _dense_prefix_length(past, length, 4, 512, decode=True)
    visible = [(past + i + 1) // 4 for i in range(length)]
    assert dense == sum(groups <= 512 for groups in visible)
    start = dense
    while start < length:
        end = _verify_score_end(past, start, length, 4, share=share)
        assert start < end <= length
        assert all(n == visible[start] for n in visible[start:end])
        if not share:
            assert end == start + 1
        elif end < length:
            assert visible[end] > visible[start]
        start = end


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("width", [2, 3])
def test_qwen4_verify_scores_depend_on_the_local_query_window(width):
    from vllm_metal.attention.impls.qsa import _share_verify_scores

    query = mx.zeros((width, 4, 128), dtype=mx.bfloat16)
    indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
    assert _share_verify_scores(indexer, query)
    assert not _share_verify_scores(indexer, query[:1])
    assert not _share_verify_scores(indexer, query[:, :2])
    assert not _share_verify_scores(indexer, query.astype(mx.float16))
    indexer.compress_ratio = 8
    assert not _share_verify_scores(indexer, query)
