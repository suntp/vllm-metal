# SPDX-License-Identifier: Apache-2.0
"""Check causality, route guards and request order for four QSA verify pairs."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper


def test_qsa_pairs_verify_at_distinct_offsets_in_request_order():
    tables = [[7], [5], [2], [3]]
    offsets = [2051, 2054, 4095, 4099]
    keys = SimpleNamespace(group_index=0)
    ctx = SimpleNamespace(
        is_qwen4_verify_batch=False,
        cu_seqlens=[0, 2, 4, 6, 8],
        verify_window_q=2,
        offsets=offsets,
        kv_groups=[SimpleNamespace(block_tables=tables)],
    )
    visits = []

    def update(
        part,
        past,
        raw,
        compressed,
        positions,
        *,
        verify_row,
        projected=None,
        single_decode=False,
        compact_tail=False,
    ):
        assert not single_decode and not compact_tail
        assert projected is None
        assert raw == compressed == tables[verify_row]
        assert past == offsets[verify_row] and positions is None
        visits.append(verify_row)
        return part[0]

    def pick(context, queries, pasts, compressed):
        assert context is ctx
        assert visits == list(range(4))
        assert compressed == tables
        return [q + p for p, q in zip(pasts, queries, strict=True)]

    def forward(
        part, ctx, row, past, *, verify_index_query, verify_blocks, verify_deferred
    ):
        for d in range(2):
            assert verify_index_query[d, 0].item() == 2 * row + d
            assert verify_blocks[d].item() == past + d + 2 * row + d
            verify_deferred[d].append(part[:, d : d + 1])

    def finish(rows, pasts, *, verify):
        assert verify
        depth = rows[0].item()
        assert pasts == [p + depth for p in offsets]
        return mx.concatenate(rows, axis=1)

    wrapper = SimpleNamespace(
        _layer_cache=SimpleNamespace(raw_keys=keys, compressed_keys=keys),
        _can_pack_verify=lambda ctx, x: False,
        _update_indexer=update,
        _verify_index_picks=pick,
        _forward_row=forward,
        _finish_paired_rows=finish,
    )
    tokens = mx.arange(8).reshape(1, 8, 1)
    y = QSAPagedAttentionWrapper._forward_paired_verify(wrapper, ctx, tokens)
    assert y.tolist() == tokens.tolist()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qsa_pair_route_rejects_mixed_and_dense_windows(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_QSA_PAIRED_ATTN", "1")
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[2051, 2052, 2053, 2054],
        num_decode_tokens=8,
        num_decode_requests=4,
        cu_seqlens=[0, 2, 4, 6, 8],
        verify_window_q=2,
    )
    x = mx.zeros((1, 8, 2), dtype=mx.bfloat16)
    inner = SimpleNamespace(
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer=SimpleNamespace(compress_ratio=4, block_topk=512),
    )
    kv = SimpleNamespace(layout=((20, 16, 2, 512), (16384, 1024, 512, 1), mx.bfloat16))
    wrapper = SimpleNamespace(
        _can_pack_verify=lambda ctx, x: False,
        _inner=inner,
        _layer_cache=SimpleNamespace(kv=kv),
    )
    route = QSAPagedAttentionWrapper._pairs_enabled
    assert route(wrapper, ctx, x)
    ctx.offsets[0] -= 1
    assert not route(wrapper, ctx, x)
    ctx.offsets[0] += 1
    ctx.cu_seqlens = [0, 1, 4, 6, 8]
    assert not route(wrapper, ctx, x)
    ctx.cu_seqlens = [0, 2, 3, 5, 6]
    ctx.num_decode_tokens = 6
    assert not route(wrapper, ctx, x[:, :6])

    ctx.num_decode_tokens = 8
    ctx.cu_seqlens = [0, 2, 4, 6, 8]
    ctx.verify_window_q = 3
    assert not route(wrapper, ctx, x)
    ctx.verify_window_q = 2
    ctx.num_decode_requests = 3
    assert not route(wrapper, ctx, x)
    ctx.num_decode_requests = 4
    monkeypatch.setenv("VLLM_METAL_QSA_PAIRED_ATTN", "0")
    assert not route(wrapper, ctx, x)
