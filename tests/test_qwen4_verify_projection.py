# SPDX-License-Identifier: Apache-2.0
"""Check speculative row grouping without changing committed decode."""

import mlx.core as mx

from vllm_metal.attention.impls.linear import (
    GDNPagedAttentionWrapper,
    _GDNForwardState,
)


def _make_state(x, cu, decode, exact):
    return _GDNForwardState(
        x=x,
        cu_seqlens=cu,
        num_requests=len(cu) - 1,
        total_tokens=x.shape[1],
        slot_ids=list(range(len(cu) - 1)),
        num_decode_requests=decode,
        is_spec_verify=exact,
        exact_verify_projection=exact,
    )


def test_verify_projects_each_depth_then_restores_packed_order():
    """Rows 1 and 4 are second-token drafts; rows 5–7 belong to prefill."""
    x = mx.arange(8, dtype=mx.int32).reshape(1, 8, 1)
    trace = []

    def projection(part):
        trace.append(part.flatten().tolist())
        return part * 10

    state = _make_state(x, [0, 2, 3, 5, 8], 3, True)
    result = GDNPagedAttentionWrapper._project(projection, x, state)
    assert trace == [[0, 2, 3], [1, 4], [5, 6, 7]]
    assert result.flatten().tolist() == [i * 10 for i in range(8)]


def test_ordinary_qwen4_and_other_routes_keep_one_projection():
    x = mx.arange(4).reshape(1, 4, 1)
    trace = []

    def projection(part):
        trace.append(part.shape)
        return part

    result = GDNPagedAttentionWrapper._project(
        projection, x, _make_state(x, [0, 1, 2, 4], 2, False)
    )
    assert result is x
    assert trace == [(1, 4, 1)]


def test_hc_projection_splits_verify_but_keeps_prefill_suffix(monkeypatch):
    from types import SimpleNamespace

    import mlx.nn as nn

    from vllm_metal.attention.impls import qwen4_prefill

    calls = []

    class Record(nn.Module):
        def __call__(self, x):
            calls.append(x.flatten().tolist())
            return x + 1

    ctx = SimpleNamespace(
        cu_seqlens=[0, 2, 3, 5],
        num_decode_tokens=3,
        num_decode_requests=2,
        offsets=[2048, 2048, 0],
    )
    monkeypatch.setattr(qwen4_prefill, "get_context", lambda: ctx)
    x = mx.arange(5).reshape(1, 5, 1)
    layer = qwen4_prefill._PackedProjection(Record(), verify_by_depth=True)
    assert layer(x).flatten().tolist() == [1, 2, 3, 4, 5]
    assert calls == [[0, 2], [1], [3, 4]]
    calls.clear()

    # Opt-out for other projections retains the established mixed path.
    ordinary = qwen4_prefill._PackedProjection(Record())
    assert ordinary(x).flatten().tolist() == [1, 2, 3, 4, 5]
    assert calls == [[0, 1, 2], [3, 4]]
    calls.clear()

    ctx.cu_seqlens = [0, 1, 2, 5]
    ctx.num_decode_tokens = 2
    assert layer(x).flatten().tolist() == [1, 2, 3, 4, 5]
    assert calls == [[0, 1], [2, 3, 4]]


def test_qsa_verify_uses_the_same_dense_boundary_as_individual_decode_rows():
    from vllm_metal.attention.impls.qsa import _dense_prefix_length

    ratio, topk = 4, 512
    past = 2048
    assert _dense_prefix_length(past, 4, ratio, topk, decode=True) == 3
    assert _dense_prefix_length(past, 4, ratio, topk, decode=False) == 0
    for past in range(2044, 2056):
        for length in (1, 2, 4):
            assert _dense_prefix_length(past, length, ratio, topk, decode=True) == sum(
                (past + depth + 1) // ratio <= topk for depth in range(length)
            )


def test_verify_head_uses_single_row_reductions(monkeypatch):
    from types import SimpleNamespace

    from vllm_metal.v1 import model_adapter

    visited = []

    def project(part):
        visited.append(part.shape)
        return part + 1

    adapter = model_adapter.DefaultModelAdapter()
    model = SimpleNamespace(
        lm_head=project, args=SimpleNamespace(model_type="qwen4_moe_text")
    )
    ctx = SimpleNamespace(
        num_decode_requests=1, offsets=[12], num_decode_tokens=2, cu_seqlens=[0, 2]
    )
    monkeypatch.setattr(model_adapter, "get_context", lambda: ctx)
    x = mx.arange(8).reshape(1, 2, 4)
    assert mx.array_equal(adapter._compute_target_logits(model, x), x + 1).item()
    assert visited == [(1, 1, 4), (1, 1, 4)]


def test_qwen4_verify_head_projects_equal_depths_in_request_order(monkeypatch):
    from types import SimpleNamespace

    from vllm_metal.v1 import model_adapter

    seen = []

    def project(part):
        seen.append(part.flatten().tolist())
        return part + 1

    adapter = model_adapter.DefaultModelAdapter()
    model = SimpleNamespace(
        lm_head=project, args=SimpleNamespace(model_type="qwen4_moe_text")
    )
    ctx = SimpleNamespace(
        num_decode_requests=3,
        offsets=[12, 15, 23],
        num_decode_tokens=5,
        cu_seqlens=[0, 2, 3, 5],
    )
    monkeypatch.setattr(model_adapter, "get_context", lambda: ctx)
    x = mx.arange(5).reshape(1, 5, 1)
    assert mx.array_equal(adapter._compute_target_logits(model, x), x + 1).item()
    assert seen == [[0, 2, 3], [1, 4]]
