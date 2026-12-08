# SPDX-License-Identifier: Apache-2.0
"""Native NAX prefill dispatch, metadata, and numerical parity."""

import os

import mlx.core as mx
import numpy as np
import pytest

from tests.gqa_test_utils import (
    _assert_close,
    _grouped_paged_reference,
    _mixed_call,
    _mixed_inputs,
    _primitive,
)
from vllm_metal.attention.nax_split import (
    nax_split_kwargs,
    nax_tile_work_views,
)


def _grouped_inputs(q, prefix, geometry, cache_page):
    inputs = _mixed_inputs(
        [1],
        prefill_kv=prefix + q,
        geometry=geometry,
        cache_block=cache_page,
    )
    inputs.update(
        query=mx.random.normal((q, geometry[0], geometry[2])).astype(mx.bfloat16),
        block_tables=inputs["block_tables"][-1:],
        seq_lens=mx.array([prefix + q], mx.int32),
        cu_seqlens_q=mx.array([0, q], mx.int32),
        num_decode_requests=0,
        num_decode_tokens=0,
        max_decode_context_len=0,
    )
    return inputs


@pytest.fixture(
    params=[
        # Q, split hint, (heads, KV heads, D, kernel page), physical page,
        # prefix, GPU cores, expected width and compiled shader suffix.
        *(
            pytest.param(
                (
                    q,
                    0,
                    (16, 4, 256, page),
                    physical,
                    31680,
                    cores,
                    width,
                    f"_gqa4_h{width}_full",
                ),
                id=f"gqa4-page{page}-h{width}",
            )
            for page, physical in ((16, 528), (32, 544))
            for q, cores, width in ((16, 40, 2), (128, 10, 4))
        ),
        pytest.param(
            (144, 0, (24, 4, 256, 16), 784, 31360, 20, 3, "_gqa6_h3_full"),
            id="gqa6-h3",
        ),
        pytest.param(
            (1328, 1, (24, 4, 256, 16), 784, 31360, 10, 6, "_gqa6_h6_full"),
            id="gqa6-h6",
        ),
        pytest.param(
            (64, 0, (24, 4, 256, 16), 784, 31360, 20, 2, "_gqa6_h2_full"), id="gqa6-h2"
        ),
        pytest.param(
            (16, 0, (16, 2, 256, 32), 1056, 31680, 40, 2, "_gqa8_h2_full"), id="gqa8-h2"
        ),
        pytest.param(
            (128, 0, (16, 2, 256, 32), 544, 31681, 10, 4, "_gqa8_h4_full"),
            id="gqa8-h4-kv-tail",
        ),
        pytest.param(
            (2048, 1, (64, 8, 256, 32), 1056, 17, 10, 8, "_gqa8_h8_full"), id="gqa8-h8"
        ),
    ]
)
def grouped_prefill_inputs(nax_prefill, request):
    """Exercise grouped layouts with shuffled, interleaved physical pages."""
    if os.environ.get("VLLM_METAL_NAX_GQA_PREFILL", "1") != "1":
        pytest.skip("Grouped layout coverage requires GQA prefill enabled")
    ops = nax_prefill
    q, hint, geometry, cache_page, prefix, cores, width, suffix = request.param
    ops._override_detected_gpu_core_count_for_test(cores)
    try:
        inputs = _grouped_inputs(q, prefix, geometry, cache_page)
        yield (
            ops,
            inputs,
            hint,
            (f"nax_gqa{geometry[0] // geometry[1]}_prefill", width),
            suffix,
        )
    finally:
        mx.synchronize()
        ops._override_detected_gpu_core_count_for_test(-1)


def test_nax_grouped_translated_pages_match_compact_cache(grouped_prefill_inputs):
    """Each selected width must execute and preserve logical-page attention."""
    ops, inputs, hint, route, _ = grouped_prefill_inputs
    head_size = inputs["query"].shape[2]
    kv_heads, page = inputs["num_kv_heads"], inputs["block_size"]
    assert inputs["key_cache"].shape[1] > page
    translated = _mixed_call(inputs, nax_split_hint=hint)
    assert (ops.last_paged_dispatch(), ops.last_nax_heads_per_threadgroup()) == route

    # Independent contiguous kernel-page storage removes physical-page and
    # interleaved-head strides while preserving logical tokens/block IDs.
    compact = inputs | {
        "key_cache": mx.contiguous(inputs["key_cache"]).reshape(
            -1, page, kv_heads, head_size
        ),
        "value_cache": mx.contiguous(inputs["value_cache"]).reshape(
            -1, page, kv_heads, head_size
        ),
    }
    direct = _mixed_call(compact, nax_split_hint=hint)
    assert (
        ops.last_paged_dispatch(),
        ops.last_nax_heads_per_threadgroup(),
    ) == route
    assert mx.array_equal(translated, direct)

    ops._override_detected_gpu_core_count_for_test(0)
    # A fresh input forces a new encode after changing the host override.
    compact["query"] = mx.array(
        np.array(inputs["query"].astype(mx.float32)), mx.bfloat16
    )
    upstream = _mixed_call(compact, nax_split_hint=hint)
    assert ops.last_paged_dispatch() == "nax_prefill"
    assert ops.last_nax_heads_per_threadgroup() == 1
    assert mx.all(mx.isfinite(translated)) and mx.array_equal(translated, upstream)
    ops._set_paged_dispatch_diagnostics(False)
    assert ops.last_nax_heads_per_threadgroup() == 0
    ops._set_paged_dispatch_diagnostics(True)


def test_grouped_prefill_loose_kv_bound_preserves_output(nax_prefill):
    """A loose cost estimate may select h3, but the shader still reads 65 tokens."""
    ops = nax_prefill
    inputs = _grouped_inputs(64, 1, (24, 4, 256, 16), 784)
    ops._override_detected_gpu_core_count_for_test(10)
    try:
        reference = _mixed_call(inputs, nax_split_hint=0)
        tight_width = ops.last_nax_heads_per_threadgroup()
        loose = _mixed_call(inputs | {"max_seq_len": 130}, nax_split_hint=0)
        assert mx.array_equal(loose, reference)
        expected = (
            (2, 3) if os.getenv("VLLM_METAL_NAX_GQA_PREFILL", "1") == "1" else (1, 1)
        )
        assert (tight_width, ops.last_nax_heads_per_threadgroup()) == expected
    finally:
        ops._override_detected_gpu_core_count_for_test(-1)


@pytest.fixture(
    params=[((24, 4, 256, 16), 784), ((16, 2, 256, 32), 1056)], ids=["gqa6", "gqa8"]
)
def grouped_kv_geometry(request):
    if os.environ.get("VLLM_METAL_NAX_GQA_PREFILL", "1") != "1":
        pytest.skip("Requires grouped NAX prefill")
    return request.param


def _cached_batch_inputs(qs, lengths, geometry, cache_page, mixed):
    q0, q1 = qs
    kv0, kv1 = lengths
    inputs = _mixed_inputs(
        [kv0], prefill_kv=kv1, geometry=geometry, cache_block=cache_page
    )
    inputs.update(
        query=mx.random.normal((q0 + q1, geometry[0], 256)).astype(mx.bfloat16),
        cu_seqlens_q=mx.array([0, q0, q0 + q1], mx.int32),
        num_decode_requests=int(mixed),
        num_decode_tokens=int(mixed),
        max_decode_context_len=kv0 if mixed else 0,
    )
    return inputs


@pytest.mark.parametrize(
    ("mixed", "kv0", "kv1", "bound", "with_gqa"),
    [
        (False, 8193, 16385, 16385, False),
        (True, 64, 16385, 16385, False),
        (True, 8193, 16385, 16385, False),
        (True, 8193, 8193, 8193, False),
        (True, 16385, 8193, 8193, False),
        (True, 16385, 8193, 4097, False),
        (True, 16385, 8193, 8193, True),
    ],
    ids=[
        "packed",
        "mixed-single-pass",
        "mixed",
        "mixed-equal",
        "mixed-decode-longer",
        "mixed-underestimate",
        "mixed-gqa-decode",
    ],
)
def test_grouped_kv_split_preserves_causal_rows(
    nax_prefill, grouped_kv_geometry, mixed, kv0, kv1, bound, with_gqa
):
    ops = nax_prefill
    # Both totals are divisible by BQ16, with a partial partitioned Q tile.
    q0, q1 = (1 if mixed else 17), 31
    inputs = _cached_batch_inputs((q0, q1), (kv0, kv1), *grouped_kv_geometry, mixed)
    if with_gqa:
        inputs["gqa_length_plan"] = ops.gqa_decode_length_plan([kv0])
    # Fix the selector's inputs so both geometries exercise a split on every
    # NAX-capable test machine.
    ops._override_detected_gpu_core_count_for_test(20)
    ops._start_nax_prefill_dispatch_trace()
    try:
        if mixed:
            decode = _primitive(
                inputs["query"][:1],
                inputs["key_cache"],
                inputs["value_cache"],
                inputs["block_tables"][:1],
                inputs["seq_lens"][:1],
                inputs["block_size"],
                kv0,
                [kv0],
                gqa_disabled=not with_gqa,
            )
            mx.eval(decode)
            if with_gqa:
                assert ops.last_paged_dispatch() == "gqa_decode"
        reference = _mixed_call(inputs)
        assert ops.last_paged_dispatch() == (
            "mixed_nax_prefill_decode" if mixed else "nax_prefill"
        )
        output = _mixed_call(inputs, nax_max_prefill_kv=bound)
    finally:
        trace = ops._take_nax_prefill_dispatch_trace()
        ops._override_detected_gpu_core_count_for_test(-1)
    family = "mixed_nax_grouped_split_kv" if mixed else "nax_grouped_split_kv"
    assert ops.last_paged_dispatch() == family
    assert ops.last_gqa_num_requests() == int(with_gqa)
    assert ops.last_nax_heads_per_threadgroup() == 2
    span = ops.last_gqa_partition_size()
    assert span > 0 and span % 32 == 0
    partitions = (bound + span - 1) // span
    assert 2 <= partitions <= 8

    assert trace["dispatch_count"] == 2 and not trace["overflow"]
    unsplit, partitioned = trace["events"]
    assert unsplit["kv_partitions"] == 1 and unsplit["scratch_bytes"] == 0
    assert partitioned["family"] == family
    assert partitioned["function"].endswith(
        f"_gqa{inputs['query'].shape[1] // inputs['num_kv_heads']}_h2_full"
    )
    assert partitioned["HEADS_PER_TG"] == 2
    assert partitioned["gridz"] == partitioned["kv_partitions"] == partitions
    assert partitioned["kv_partition_size"] == span
    assert partitioned["extend_tail"] == (partitions * span < max(kv0, kv1))
    q, heads, dim = inputs["query"].shape
    prefill_rows = q - int(mixed)
    assert partitioned["scratch_bytes"] == prefill_rows * heads * partitions * (
        2 * dim + 8
    )
    for event in (unsplit, partitioned):
        assert event["q"] == q
        assert event["q_block_offset"] == event["decode_rows"] == int(mixed)
        assert event["prefill_rows"] == prefill_rows
        assert event["gridy"] == (q - 1) // event["BQ"] + 2 - int(mixed)
    _assert_close(output, reference, mx.bfloat16)
    if mixed:
        assert mx.array_equal(output[:1], decode).item()


@pytest.mark.parametrize(
    ("decode_rows", "full_batch_exceeds_budget"),
    [(17, False), (384, True)],
    ids=["cross-bq16", "scratch-budget"],
)
def test_grouped_kv_split_compacts_mixed_scratch(
    nax_prefill, grouped_kv_geometry, decode_rows, full_batch_exceeds_budget
):
    ops = nax_prefill
    geometry, physical_page = grouped_kv_geometry
    heads, _, dim, _ = geometry
    prefill_rows, prefill_kv, decode_kv = 16, 32768, 64
    total_rows = decode_rows + prefill_rows
    inputs = _mixed_inputs(
        [decode_kv],
        prefill_kv=prefill_kv,
        geometry=geometry,
        cache_block=physical_page,
    )
    # Share one decode page so the budget case exercises hundreds of rows
    # without allocating a large cache. Each decode row has its own query.
    tables = inputs["block_tables"]
    inputs.update(
        query=mx.random.normal((total_rows, heads, dim)).astype(mx.bfloat16),
        block_tables=mx.concatenate(
            (mx.repeat(tables[:1], decode_rows, axis=0), tables[1:])
        ),
        seq_lens=mx.array([decode_kv] * decode_rows + [prefill_kv], mx.int32),
        cu_seqlens_q=mx.array([*range(decode_rows + 1), total_rows], mx.int32),
        num_decode_requests=decode_rows,
        num_decode_tokens=decode_rows,
    )
    ops._override_detected_gpu_core_count_for_test(40)
    try:
        reference = _mixed_call(inputs)
        ops._start_nax_prefill_dispatch_trace()
        try:
            result = _mixed_call(inputs, nax_max_prefill_kv=prefill_kv)
        finally:
            trace = ops._take_nax_prefill_dispatch_trace()
    finally:
        ops._override_detected_gpu_core_count_for_test(-1)

    assert mx.array_equal(result[:decode_rows], reference[:decode_rows])
    _assert_close(result[decode_rows:], reference[decode_rows:], mx.bfloat16)
    assert trace["dispatch_count"] == 1 and not trace["overflow"]
    (event,) = trace["events"]
    assert event["family"] == "mixed_nax_grouped_split_kv"
    assert event["decode_rows"] == decode_rows
    assert event["prefill_rows"] == prefill_rows
    assert event["q_block_offset"] == decode_rows + decode_rows // 16
    assert event["kv_partitions"] == 7
    bytes_per_row = heads * event["kv_partitions"] * (2 * dim + 8)
    assert event["scratch_bytes"] == prefill_rows * bytes_per_row
    assert (total_rows * bytes_per_row > 16 * 1024**2) == full_batch_exceeds_budget


@pytest.mark.parametrize("mixed", [False, True], ids=["packed", "mixed"])
def test_grouped_kv_split_keeps_the_full_tile_pipeline(
    nax_prefill, grouped_kv_geometry, mixed
):
    ops = nax_prefill
    q0, q1 = (1, 256) if mixed else (128, 128)
    kv0 = 8192 if mixed else 32768
    cu, kv = [0, q0, q0 + q1], [kv0, 32768]
    inputs = _cached_batch_inputs((q0, q1), kv, *grouped_kv_geometry, mixed)
    whole, suffix = nax_tile_work_views(cu, kv, prefill_start=1 if mixed else None)
    hints = nax_split_kwargs(whole, 256, prefill_work=suffix)
    _mixed_call(inputs, **hints)
    assert ops.last_paged_dispatch() == (
        "mixed_nax_prefill_decode" if mixed else "nax_prefill"
    )
    assert ops.last_nax_split_pipeline() == 1


@pytest.mark.parametrize(
    ("q", "geometry", "page", "family", "width"),
    [
        (16, (16, 4, 256, 32), 544, "nax_gqa4_prefill", 2),
        (144, (24, 4, 256, 16), 784, "nax_gqa6_prefill", 3),
    ],
    ids=["gqa4", "gqa6-h3"],
)
def test_grouped_kv_split_preserves_other_incumbents(
    nax_prefill, q, geometry, page, family, width
):
    if os.environ.get("VLLM_METAL_NAX_GQA_PREFILL", "1") != "1":
        pytest.skip("Requires grouped NAX prefill")
    ops = nax_prefill
    ops._override_detected_gpu_core_count_for_test(20)
    try:
        prefix = 31360
        _mixed_call(
            _grouped_inputs(q, prefix, geometry, page),
            nax_split_hint=0,
            nax_max_prefill_kv=prefix + q,
        )
        assert ops.last_paged_dispatch() == family
        assert ops.last_nax_heads_per_threadgroup() == width
    finally:
        ops._override_detected_gpu_core_count_for_test(-1)


@pytest.mark.parametrize("head_size", [128, 512])
def test_native_hint_does_not_change_outputs(head_size):
    from vllm_metal.metal import get_ops

    ops = get_ops()
    inputs = _mixed_inputs(
        [1], prefill_kv=256, geometry=(8, 2, head_size, 16), dtype=mx.float16
    )
    inputs.update(
        query=mx.random.normal((256, 8, head_size)).astype(mx.float16),
        cu_seqlens_q=mx.array([0, 1, 256], mx.int32),
        num_decode_requests=0,
        num_decode_tokens=0,
        max_decode_context_len=0,
    )
    nax = ops.nax_supported() and ops.nax_ready()
    previous = ops._set_paged_dispatch_diagnostics(True)
    outs, pipelines = [], []
    ops._start_nax_prefill_dispatch_trace()
    try:
        for hint in (-1, 0, 1):
            outs.append(_mixed_call(inputs, nax_split_hint=hint))
            pipelines.append(ops.last_nax_split_pipeline())
    finally:
        trace = ops._take_nax_prefill_dispatch_trace()
        ops._set_paged_dispatch_diagnostics(previous)
    assert mx.array_equal(outs[0], outs[1]) and mx.array_equal(outs[0], outs[2])
    # Legacy callers retain the D512 fallback without per-sequence metadata.
    expected = [int(head_size < 512), 0, 1] if nax else [-1, -1, -1]
    assert pipelines == expected
    if nax:
        # The one-row sequence needs its own group even when total Q is aligned.
        assert [event["gridy"] for event in trace["events"]] == [5, 5, 5]
        assert [event["gridz"] for event in trace["events"]] == [
            1,
            1,
            2 if head_size == 512 else 1,
        ]
        assert all(event["kv_partitions"] == 1 for event in trace["events"])


@pytest.mark.parametrize("name", ["nax_split_hint", "nax_prefill_split_hint"])
def test_native_rejects_invalid_hints_before_evaluation(name):
    """Public argument validation also runs on machines without NAX."""
    inputs = _mixed_inputs([2], prefill_kv=2, geometry=(8, 2, 128, 16))
    for invalid in (-2, 2):
        with pytest.raises(ValueError, match=name):
            _mixed_call(inputs, **{name: invalid})


@pytest.mark.parametrize(
    "decode_kv,decode_rows,metadata,separated,head_size",
    [
        (4096, 1, True, True, 256),
        (128, 1, True, True, 256),
        (4096, 1, False, False, 256),
        (4096, 3, True, False, 256),
        (4096, 1, True, True, 512),
    ],
    ids=[
        "ordinary-split",
        "short-decode",
        "missing-metadata",
        "expanded-verify",
        "d512-output-slices",
    ],
)
def test_native_prefill_hint_only_applies_after_decode_separation(
    nax_prefill, decode_kv, decode_rows, metadata, separated, head_size
):
    """Conflicting hints expose the native subset choice and preserve row ownership."""
    ops = nax_prefill
    inputs = _mixed_inputs(
        [decode_kv], prefill_kv=256, geometry=(8, 2, head_size, 16), dtype=mx.float16
    )
    inputs.update(
        query=mx.random.normal((decode_rows + 255, 8, head_size)).astype(mx.float16),
        cu_seqlens_q=mx.array([0, decode_rows, decode_rows + 255], mx.int32),
        num_decode_tokens=decode_rows,
        nax_split_hint=0,
    )
    if decode_rows > 1:
        inputs.update(
            cu_seqlens_q=mx.array(
                [*range(decode_rows + 1), decode_rows + 255], mx.int32
            ),
            block_tables=inputs["block_tables"][mx.array([0] * decode_rows + [1])],
            seq_lens=mx.array(
                [*range(decode_kv - decode_rows + 1, decode_kv + 1), 256], mx.int32
            ),
        )
    if not metadata:
        for name in (
            "num_decode_requests",
            "num_decode_tokens",
            "max_decode_context_len",
        ):
            inputs.pop(name)
    whole = _mixed_call(
        inputs, num_decode_requests=0, num_decode_tokens=0, max_decode_context_len=0
    )
    assert ops.last_paged_dispatch() == "nax_prefill"
    assert ops.last_nax_split_pipeline() == 0
    decode = None
    if separated:
        decode = _primitive(
            inputs["query"][:1],
            inputs["key_cache"],
            inputs["value_cache"],
            inputs["block_tables"][:1],
            inputs["seq_lens"][:1],
            inputs["block_size"],
            decode_kv,
            [decode_kv],
            gqa_disabled=True,
        )
        mx.eval(decode)
    ops._start_nax_prefill_dispatch_trace()
    try:
        actual = _mixed_call(inputs, nax_prefill_split_hint=1)
    finally:
        trace = ops._take_nax_prefill_dispatch_trace()
    assert ops.last_paged_dispatch() == (
        "mixed_nax_prefill_decode" if separated else "nax_prefill"
    )
    assert ops.last_nax_split_pipeline() == int(separated)
    assert ops.last_nax_heads_per_threadgroup() == 1
    if separated:
        (event,) = trace["events"]
        assert event["gridy"] == 4 and event["q_block_offset"] == 1
        assert event["prefill_rows"] == 255
        assert mx.array_equal(actual[:1], decode).item()
        assert mx.array_equal(actual[1:], whole[1:]).item()
        # Omitted and explicit -1 hints retain the whole-batch choice.
        for defaults in ({}, {"nax_prefill_split_hint": -1}):
            fallback = _mixed_call(inputs, **defaults)
            assert ops.last_paged_dispatch() == "mixed_nax_prefill_decode"
            assert ops.last_nax_split_pipeline() == 0
            assert ops.last_nax_heads_per_threadgroup() == 1
            assert mx.array_equal(fallback, actual).item()
    else:
        assert mx.array_equal(actual, whole).item()


def test_nax_trace_reports_executed_layout(grouped_prefill_inputs):
    """Trace fields describe the encoded layout without changing its output."""
    ops, inputs, hint, (family, width), suffix = grouped_prefill_inputs
    query_tokens = inputs["query"].shape[0]
    ops._take_nax_prefill_dispatch_trace()
    plain = _mixed_call(inputs, nax_split_hint=hint)
    inputs["query"] = mx.array(
        np.array(inputs["query"].astype(mx.float32)), dtype=mx.bfloat16
    )
    try:
        ops._start_nax_prefill_dispatch_trace()
        observed = _mixed_call(inputs, nax_split_hint=hint)
        trace = ops._take_nax_prefill_dispatch_trace()
        assert mx.array_equal(plain, observed)
        assert not trace["overflow"] and trace["dropped_events"] == 0
        assert trace["dispatch_count"] == len(trace["events"]) == 1
        event = trace["events"][0]
        heads = inputs["query"].shape[1]
        assert event["function"].endswith(suffix)
        assert event["family"] == family
        assert event["grouped_skip_bounds"] == 1
        assert event["HEADS_PER_TG"] == width and event["threads"] == width * 32
        assert (event["gridx"], event["gridy"], event["BQ"]) == (
            heads // width,
            (query_tokens + 15) // 16,
            16,
        )
        assert event["max_seq_len"] == inputs["max_seq_len"]
        assert event["q_block_offset"] == 0
        assert event["prefill_rows"] == query_tokens and event["decode_rows"] == 0
        assert event["gridz"] == event["kv_partitions"] == 1
        assert event["kv_partition_size"] == event["scratch_bytes"] == 0
        assert not event["extend_tail"]
        assert event["key_page_tokens"] == inputs["key_cache"].shape[1]
        assert event["key_block_stride"] == inputs["block_size"] * event["key_stride1"]
        assert event["key_head_stride"] == event["key_stride2"] == 512
    finally:
        ops._take_nax_prefill_dispatch_trace()


def test_nax_trace_restart_and_drain(nax_prefill):
    """Connect the production trace store to the native dispatch and Python API."""
    ops = nax_prefill
    empty = ops._take_nax_prefill_dispatch_trace()
    capacity = empty["capacity"]
    assert capacity == 8192
    inputs = _mixed_inputs([1], prefill_kv=2, geometry=(8, 2, 128, 16))

    def encode():
        # Each fresh lazy node must encode; re-evaluating one output would not.
        inputs["query"] = mx.array(np.zeros((3, 8, 128)), mx.bfloat16)
        _mixed_call(inputs, nax_split_hint=0)

    def assert_empty(trace):
        assert trace["capacity"] == capacity
        assert (
            trace["events"],
            trace["overflow"],
            trace["dropped_events"],
            trace["dispatch_count"],
            trace["append_time_ns"],
        ) == ([], False, 0, 0, 0)

    try:
        ops._start_nax_prefill_dispatch_trace()
        encode()
        ops._start_nax_prefill_dispatch_trace()
        assert_empty(ops._take_nax_prefill_dispatch_trace())

        encode()
        assert_empty(ops._take_nax_prefill_dispatch_trace())
        ops._start_nax_prefill_dispatch_trace()
        encode()
        trace = ops._take_nax_prefill_dispatch_trace()
        assert trace["dispatch_count"] == len(trace["events"]) == 1
        assert not trace["overflow"] and trace["dropped_events"] == 0
        assert trace["events"][0]["event_index"] == 0
        assert trace["events"][0]["grouped_skip_bounds"] == -1
        assert_empty(ops._take_nax_prefill_dispatch_trace())
    finally:
        ops._take_nax_prefill_dispatch_trace()


@pytest.mark.parametrize(
    ("geometry", "cache_block", "width"),
    [((7, 1, 128, 16), None, 3), ((24, 4, 256, 32), 96, 4), ((16, 2, 256, 16), 48, 4)],
    ids=["d128", "d256-page32", "d256-page16"],
)
def test_packed_verify_preserves_causal_rows_across_kv_partition(
    nax_prefill, geometry, cache_block, width
):
    heads, kv_heads, dim, page = geometry
    inputs = _mixed_inputs(
        [511], prefill_kv=513, geometry=geometry, cache_block=cache_block
    )
    inputs.update(
        query=mx.random.normal((1 + width, heads, dim)).astype(mx.bfloat16),
        cu_seqlens_q=mx.array([0, 1, 1 + width]),
        num_decode_requests=2,
        num_decode_tokens=1 + width,
        window_seqlen_q=width,
    )
    # The CPU reference indexes the translated table in units of kernel pages.
    ref_key = inputs["key_cache"].reshape(-1, page, kv_heads, dim)
    ref_value = inputs["value_cache"].reshape(-1, page, kv_heads, dim)
    for length, family in ((512, "nax_verify_direct"), (513, "nax_verify_split_kv")):
        lengths = [511, length]
        out = _mixed_call(
            inputs,
            seq_lens=mx.array(lengths),
            max_seq_len=length,
            max_decode_context_len=length,
            packed_verify_partition=0 if length == 512 else 512,
        )
        assert nax_prefill.last_paged_dispatch() == family
        reference = _grouped_paged_reference(
            query=inputs["query"],
            key_cache=ref_key,
            value_cache=ref_value,
            query_lens=[1, width],
            kv_lens=lengths,
            block_tables=np.array(inputs["block_tables"]),
            scale=inputs["scale"],
        )
        _assert_close(out, reference, mx.bfloat16)


def test_packed_verify_mixed_prefix(nax_prefill):
    """Ragged verification and a longer prefill share tables but not grids."""
    lengths = [513, 511, 1025]
    inputs = _mixed_inputs(lengths[:2], prefill_kv=lengths[2], geometry=(8, 2, 128, 16))
    inputs.update(
        query=mx.random.normal((10, 8, 128)).astype(mx.bfloat16),
        cu_seqlens_q=mx.array([0, 4, 5, 10]),
        num_decode_tokens=5,
        window_seqlen_q=4,
    )
    reference = _grouped_paged_reference(
        query=inputs["query"],
        key_cache=inputs["key_cache"],
        value_cache=inputs["value_cache"],
        query_lens=[4, 1, 5],
        kv_lens=lengths,
        block_tables=np.array(inputs["block_tables"]),
        scale=inputs["scale"],
    )
    for partition in (0, 512):
        out = _mixed_call(inputs, packed_verify_partition=partition)
        assert nax_prefill.last_paged_dispatch() == "mixed_nax_prefill_decode"
        assert nax_prefill.last_packed_verify_partition() == partition
        _assert_close(out, reference, mx.bfloat16)

    with pytest.raises(ValueError, match="prefix metadata"):
        _mixed_call(inputs, packed_verify_partition=0, num_decode_tokens=4)
    with pytest.raises(ValueError, match="prefix KV bound"):
        _mixed_call(inputs, packed_verify_partition=512, max_decode_context_len=512)
