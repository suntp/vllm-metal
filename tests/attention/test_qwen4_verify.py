# SPDX-License-Identifier: Apache-2.0
"""Common eligibility and first-use fallback for Qwen4 verify fusions."""

from dataclasses import replace
from unittest.mock import Mock

import mlx.core as mx
import pytest

from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_verify import (
    VerifyFusion,
    is_verify_window,
    prepare_verify_window,
)


def test_verify_metadata_expires_with_each_forward(monkeypatch):
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[8192],
        num_decode_requests=1,
        num_decode_tokens=3,
        cu_seqlens=[0, 3],
        verify_window_q=3,
    )
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("VLLM_METAL_EXPERIMENT_QWEN4_MTP", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_LOCKSTEP", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_SLIM_GRAPH", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_INDEX_PLE", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_VERIFY_GDN_FUSED", "1")
    prepare_verify_window(ctx)
    graph = ctx.qwen4_verify_graph
    slots = [7]
    ids = graph.slot_ids(slots)
    slots[0] = 3
    assert graph.slot_ids(slots).tolist() == [3]
    assert graph.slot_ids([7]) is ids and ids.tolist() == [7]
    positions = mx.arange(8192, 8195)[None, None]
    span = graph.position_span(positions, 1, 3)
    assert span.tolist() == [[[8193, 8194]]]
    assert graph.position_span(positions, 1, 3) is span

    monkeypatch.setenv("VLLM_METAL_QWEN4_VERIFY_GDN_FUSED", "0")
    assert ctx.qwen4_verify_policy.fuse_gdn
    prepare_verify_window(ctx)
    assert not ctx.qwen4_verify_policy.fuse_gdn
    assert ctx.qwen4_verify_graph.slot_ids([7]) is not ids
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_CACHE_VERIFY", "0")
    prepare_verify_window(ctx)
    assert ctx.qwen4_verify_policy is None and ctx.qwen4_verify_graph is not None
    assert ctx.qwen4_verify_index_ple
    for other in (replace(ctx, offsets=[1, 2]), replace(ctx, all_rows_consumed=True)):
        prepare_verify_window(other)
        assert other.qwen4_verify_graph is None and not other.qwen4_verify_index_ple
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_SLIM_GRAPH", "0")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_INDEX_PLE", "0")
    prepare_verify_window(ctx)
    assert ctx.qwen4_verify_graph is None and not ctx.qwen4_verify_index_ple


@pytest.mark.parametrize("width", [2, 3])
def test_admit_only_the_complete_single_text_window(monkeypatch, width):
    ctx = PagedAttentionContext(
        slot_mapping=[],
        offsets=[13],
        num_decode_requests=1,
        num_decode_tokens=width,
        cu_seqlens=[0, width],
        verify_window_q=width,
    )
    x = mx.zeros((1, width, 2048), dtype=mx.bfloat16)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("VLLM_METAL_EXPERIMENT_QWEN4_MTP", "0")
    assert not is_verify_window(ctx, x)
    monkeypatch.setenv("VLLM_METAL_EXPERIMENT_QWEN4_MTP", "1")
    assert is_verify_window(ctx, x)
    for rejected in (
        None,
        replace(ctx, num_decode_requests=0),
        replace(ctx, num_decode_tokens=1),
        replace(ctx, verify_window_q=1),
        replace(ctx, offsets=[13, 1]),
        replace(ctx, cu_seqlens=[0, 1, width]),
        replace(ctx, offsets=[13, 0], cu_seqlens=[0, width, width + 1]),
        replace(ctx, segment_positions=[None]),
        replace(ctx, all_rows_consumed=True),
        replace(ctx, qwen4_final_tail_rows=1),
    ):
        assert not is_verify_window(rejected, x)
    for other in (x[:, :1], x[0], x.astype(mx.float16), mx.tile(x, (2, 1, 1))):
        assert not is_verify_window(ctx, other)
    for n in (1, 4):
        other = replace(ctx, verify_window_q=n, num_decode_tokens=n, cu_seqlens=[0, n])
        assert not is_verify_window(other, mx.zeros((1, n, 2048), dtype=mx.bfloat16))
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not is_verify_window(ctx, x)


@pytest.mark.parametrize(
    "failure",
    [
        None,
        RuntimeError("compilation failed"),
        ValueError("maximum allowed threads per threadgroup exceeded"),
    ],
)
def test_first_use_checks_all_outputs_and_disables_only_the_failed_width(failure):
    check = VerifyFusion("test")
    zero = mx.array([0.0], dtype=mx.bfloat16)
    # A mismatch in the second output, visible only through its sign bit.
    candidate = Mock(return_value=(zero, mx.array([-0.0], dtype=mx.bfloat16)))
    candidate.side_effect = failure
    reference = Mock(return_value=(zero, zero))
    for _ in range(2):
        assert check.run(2, candidate, reference) is reference.return_value
    candidate.assert_called_once()
    assert reference.call_count == 2

    candidate.side_effect = None
    candidate.return_value = (zero, zero)
    for _ in range(2):
        assert check.run(3, candidate, reference) is candidate.return_value
    assert reference.call_count == 3
    assert check.ready == {2: False, 3: True}


def test_first_use_surfaces_invalid_arguments_without_disabling_fusion():
    check = VerifyFusion("test")
    candidate = Mock(side_effect=ValueError("incorrect shape"))
    with pytest.raises(ValueError, match="incorrect shape"):
        check.run(1, candidate, lambda: mx.zeros((1,), dtype=mx.bfloat16))
    assert check.ready == {}
