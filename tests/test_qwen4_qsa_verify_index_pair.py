# SPDX-License-Identifier: Apache-2.0
"""Batch short-window one-query score products without changing index selection."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.attention.impls.qsa import (
    _dense_prefix_length,
    _select_blocks,
    _verify_score_end,
)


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
    result = _select_blocks(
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
            _select_blocks(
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
def test_only_long_qwen4_three_row_verification_can_share_index_scores():
    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.attention.impls.qsa import _share_verify_scores

    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[8192],
        num_decode_requests=1,
        cu_seqlens=[0, 3],
        num_decode_tokens=3,
        verify_window_q=3,
    )
    query = mx.zeros((3, 4, 128), dtype=mx.bfloat16)
    indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
    assert _share_verify_scores(ctx, indexer, query, 8192)
    assert not _share_verify_scores(ctx, indexer, query, 8191)
    assert not _share_verify_scores(ctx, indexer, query.astype(mx.float16), 8192)
    ctx.cu_seqlens = [0, 2]
    assert not _share_verify_scores(ctx, indexer, query[:2], 32768)
    ctx.offsets = [8192, 8192]
    ctx.num_decode_requests = 2
    ctx.cu_seqlens = [0, 3, 6]
    assert not _share_verify_scores(ctx, indexer, query, 8192)
