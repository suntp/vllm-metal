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


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("completed_row", [0, 3])
def test_batched_index_reads_the_key_completed_by_this_step(completed_row):
    from types import SimpleNamespace

    import torch

    from vllm_metal.attention.caches.qsa import QSAPageView
    from vllm_metal.attention.caches.storage import CacheViews
    from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper
    from vllm_metal.tensor_bridge import torch_to_mlx

    # All rows have 516 complete keys. Only one row appends key 515 this step.
    length, page_size = 516, 16
    per_request = (length + page_size - 1) // page_size
    storage = torch.ones((4 * per_request, page_size, 128), dtype=torch.bfloat16)
    tables = [
        list(range(i * per_request, (i + 1) * per_request))[::-1] for i in range(4)
    ]
    page, row = divmod(length - 1, page_size)
    for table in tables:
        storage[table[page], row].zero_()
    pages = QSAPageView.__new__(QSAPageView)
    pages._views = CacheViews(
        SimpleNamespace(region_offsets=[0], buffers=[torch_to_mlx(storage)]), [storage]
    )
    pages._rows_per_page = page_size
    pages.group_index = 0
    offsets = list(range(length * 4 - 1, length * 4 + 3))
    offsets[0], offsets[completed_row] = offsets[completed_row], offsets[0]
    q = mx.ones((1, 4, 128), dtype=mx.bfloat16)
    new_key = mx.full((1, 128), 2, dtype=mx.bfloat16)

    def append(x, past, raw_table, table, positions):
        if (past + 1) % 4 == 0:
            pages.write(table, length - 1, new_key)
        return q

    indexer = SimpleNamespace(
        n_heads=4,
        head_dim=128,
        compress_ratio=4,
        block_topk=512,
        q_layernorm=lambda x: x,
        _apply_rope=lambda x, pos: x,
    )
    wrapper = SimpleNamespace(
        _inner=SimpleNamespace(indexer=indexer),
        _layer_cache=SimpleNamespace(compressed_keys=pages, raw_keys=pages),
        _update_indexer=append,
    )
    ctx = SimpleNamespace(
        offsets=offsets, kv_groups=[SimpleNamespace(block_tables=tables)]
    )
    _, picked = QSAPagedAttentionWrapper._prepare_batched_index(
        wrapper, ctx, mx.zeros((1, 4, 1), dtype=mx.bfloat16), length
    )
    # No eval between the append and Top-K: the batch view must keep the
    # latest storage dependency, even when the completed row is last.
    mx.eval(picked)
    for i, table in enumerate(tables):
        score = score_paged_index(
            q.transpose(1, 0, 2)[None], *pages.index_prefix_view(table, length), length
        )
        expected = mx.argpartition(score, kth=-512)[..., -512:]
        assert mx.array_equal(picked[i : i + 1], expected).item()
        assert mx.any(picked[i] == length - 1).item() == (i == completed_row)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("batch_index", [True, False])
@pytest.mark.parametrize("width", [2, 3])
def test_verify_span_keeps_paged_score_reduction(monkeypatch, batch_index, width):
    from types import SimpleNamespace

    from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper

    monkeypatch.setenv("VLLM_METAL_QSA_PAGED_INDEX", "1")
    monkeypatch.setenv("VLLM_METAL_QSA_BATCH_INDEX", str(int(batch_index)))
    rows, stride = 16, 144
    keys = mx.random.normal((40, rows, stride), key=mx.random.key(45)).astype(
        mx.bfloat16
    )[..., :128]
    pages = (mx.arange(40, dtype=mx.int32) * 7) % 40
    length = 515
    indexer = SimpleNamespace(
        block_topk=512, q_layernorm=lambda x: x, _apply_rope=lambda x, positions: x
    )

    def view(table, n):
        assert n == length and table == [2]
        return keys, pages, rows * stride, stride

    obj = SimpleNamespace(
        _inner=SimpleNamespace(indexer=indexer),
        _layer_cache=SimpleNamespace(
            compressed_keys=SimpleNamespace(index_prefix_view=view)
        ),
    )
    ctx = SimpleNamespace(
        num_decode_requests=3, offsets=[2060] * 3, segment_positions=None
    )
    query = mx.random.normal((width, 4, 128), key=mx.random.key(44)).astype(mx.bfloat16)
    result = QSAPagedAttentionWrapper._paged_decode_scores(
        obj, ctx, [2], query, mx.arange(2060, 2060 + width)[None], length
    )
    reference = mx.concatenate(
        [
            score_paged_index(
                q[:, :, None, :], keys, pages, rows * stride, stride, length
            )
            for q in mx.split(query, width, axis=0)
        ],
        axis=1,
    )
    assert result is not None
    assert result.shape == reference.shape == (1, width, length)
    assert mx.array_equal(result, reference).item()
    assert mx.array_equal(
        mx.argpartition(result, kth=-512, axis=-1),
        mx.argpartition(reference, kth=-512, axis=-1),
    ).item()
