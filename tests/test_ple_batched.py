# SPDX-License-Identifier: Apache-2.0
"""CPU packing/hash tests and MLX parity tests."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from vllm_metal.attention.impls.ple_batch import (
    next_prefill_chunk,
    ngram_ids,
    pack_with_prefixes,
    packed_conv_tail_positions,
    packed_ngram_ids,
)
from vllm_metal.attention.impls.ple_decode import DecodeRows

_LENGTHS = [(1, 1, 1, 1), (5, 1, 1, 1), (3, 7)]


def test_decode_rows_publish_token_before_io_and_bound_outstanding_reads():
    release = Event()

    def read(ids):
        assert release.wait(5)
        return (ids.copy(),)

    rows = DecodeRows(SimpleNamespace(_shards=[], _cache={}, _read_rows=read))
    params = (np.array([3, 5]), np.array([97]), np.array([0]))

    def submit():
        return rows.submit(lambda: 7, [4], params, 2, 1, 1)

    try:
        assert submit().result(timeout=5) == 7
        assert submit() is None
        release.set()
        ids = np.array([(7 * 3) ^ (4 * 5)])
        assert_array_equal(rows.take(ids)[0], ids)
        assert rows.take(ids) is None

        error = SystemExit("worker stopped during token readback")
        token = rows.submit(Mock(side_effect=error), [4], params, 2, 1, 1)
        assert token.exception(timeout=5) is error
    finally:
        release.set()
        rows.close()
    assert submit() is None


@pytest.mark.parametrize(
    "start, scheduled, width, budget, expected",
    [
        (0, 1, 2, 1, ([1], [0])),
        (0, 1, 2, 4, ([1, 2, 3, 4], [0])),
        (1, 3, 2, 3, ([4, 5, 6], [2, 3])),
        (1, 3, 2, 1, ([4], [2, 3])),
        (3, 3, 2, 4, ([6], [4, 5])),
        (3, 4, 2, 4, None),
        (0, 0, 2, 4, None),
        (0, 2, 2, 0, None),
        (0, 2, 0, 2, ([2, 3], [])),
    ],
)
def test_next_chunk_uses_budget_prompt_boundary_and_history(
    start, scheduled, width, budget, expected
):
    assert (
        next_prefill_chunk(list(range(9)), 7, start, scheduled, width, budget=budget)
        == expected
    )
    assert next_prefill_chunk([0], 7, start, scheduled, width, budget=budget) is None


def _inputs(lengths, width, seed=0):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, 64, (1, sum(lengths)), dtype=np.int64)
    history = [
        rng.integers(0, 64, (0, width, 1, width)[i % 4]).tolist()
        for i in range(len(lengths))
    ]
    if seed:
        tokens[:, ::seed] = 2
        history[1][::seed] = [2] * len(history[1][::seed])
    prefixes = np.array([[2] * (width - len(tail)) + tail for tail in history])
    return tokens, history, prefixes, np.cumsum([0, *lengths]).tolist()


def _scalar_hash(tokens, multipliers, sizes, offsets, heads):
    rows = []
    for i, token in enumerate(tokens):
        mixed, row = int(token) * int(multipliers[0]), []
        for shift in range(1, len(multipliers)):
            source = i - shift
            previous = 2 if source < 0 or 2 in tokens[source:i] else tokens[source]
            mixed ^= int(previous) * int(multipliers[shift])
            for head in range((shift - 1) * heads, shift * heads):
                row.append(mixed % int(sizes[head]) + int(offsets[head]))
        rows.append(row)
    return np.array(rows, dtype=np.int64)[None]


@pytest.mark.parametrize("lengths", _LENGTHS)
@pytest.mark.parametrize("ngram_size, heads", [(2, 1), (3, 2), (5, 3)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_packed_hash_matches_isolated_requests_and_scalar_eos_rules(
    lengths, ngram_size, heads, seed
):
    tokens, history, prefixes, boundaries = _inputs(lengths, ngram_size - 1, seed)
    multipliers = np.random.default_rng(seed).integers(
        1, ((1 << 63) - 1) // 64, ngram_size, dtype=np.int64
    )
    sizes = np.arange((ngram_size - 1) * heads, dtype=np.int64) + 19
    offsets = np.cumsum(sizes) - sizes
    params = multipliers, sizes, offsets
    actual = packed_ngram_ids(
        tokens, history, boundaries, params, 2, heads, ngram_size - 1
    )
    isolated, expected = [], []
    for r, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        ext = np.concatenate((prefixes[r : r + 1], tokens[:, start:end]), axis=1)
        isolated.append(ngram_ids(ext, *params, 2, heads)[:, ngram_size - 1 :])
        expected.append(_scalar_hash(ext[0], *params, heads)[:, ngram_size - 1 :])
    assert actual.dtype == np.int64
    assert_array_equal(actual, np.concatenate(isolated, axis=1))
    assert_array_equal(actual, np.concatenate(expected, axis=1))


@pytest.mark.parametrize("lengths", _LENGTHS)
@pytest.mark.parametrize("dilation", [1, 3, 5])
def test_packed_convolution_windows_never_cross_requests(lengths, dilation):
    width = 2 * dilation
    rng = np.random.default_rng(4)
    states = rng.normal(size=(len(lengths), width, 4))
    values = rng.normal(size=(1, sum(lengths), 4))
    boundaries = np.cumsum([0, *lengths]).tolist()
    packed, positions = pack_with_prefixes(values, states, boundaries)

    def windows(x):
        return np.lib.stride_tricks.sliding_window_view(x, width + 1, axis=1)[
            ..., ::dilation
        ]

    expected = [
        windows(np.concatenate((states[r : r + 1], values[:, start:end]), axis=1))
        for r, (start, end) in enumerate(
            zip(boundaries[:-1], boundaries[1:], strict=True)
        )
    ]
    assert_array_equal(
        windows(packed)[:, positions - width], np.concatenate(expected, axis=1)
    )


@pytest.mark.parametrize(
    "lengths, committed",
    [(lengths, None) for lengths in _LENGTHS]
    + [((2, 2, 1, 4), (1, 2, 1)), ((2,), (1,)), ((3,), (2,))],
)
@pytest.mark.parametrize("storage", ["resident", "mmap", "parallel"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("ngram_size", [2, 3])
def test_batched_layer_matches_native_requests(
    tmp_path, monkeypatch, lengths, committed, storage, masked, ngram_size
):
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp import ple_storage
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
    from mlx_vlm.models.qwen4_moe.config import TextConfig

    from tests.test_ple_reader import build_ple_checkpoint
    from vllm_metal.attention.caches.state_cache import PagedStateCache
    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.attention.impls import ple
    from vllm_metal.attention.impls.qwen4_verify import VerifyGraph
    from vllm_metal.v1.ple_reader import ParallelPleReader

    mx.random.seed(3)
    layer = Qwen4ExpPLELayer(
        TextConfig(
            hidden_size=16,
            hc_count=2,
            num_hidden_layers=1,
            ple_layer_ids=[1],
            vocab_size=64,
            eos_token_id=2,
            ngram_size=ngram_size,
            heads_per_ngram=2,
            ple_embed_dim=(ngram_size - 1) * 64,
            ngram_vocab_size_base=19,
            split_ngram_parts=1,
            ple_conv_kernel_size=3,
        ),
        0,
        0,
    )
    embedding = layer.ple_embedding
    if storage != "resident":
        build_ple_checkpoint(tmp_path, rows=128)
        manifest = tmp_path / "ple.json"
        ple_storage.build_quantized_ple_manifest(tmp_path, manifest)
        table = ple_storage.QuantizedMMapNGramEmbedding(manifest)
        if storage == "parallel":
            table = ParallelPleReader.adopt(table, io_threads=2)
        embedding.ngram_embedding = table
    table = embedding.ngram_embedding
    calls = []
    original_call = type(table).__call__

    def record(self, ids):
        rows = original_call(self, ids)
        calls.append((ids, rows))
        return rows

    monkeypatch.setattr(type(table), "__call__", record)
    tokens, history, prefixes, boundaries = _inputs(
        lengths, ngram_size - 1, 2 if len(lengths) > 1 else 0
    )
    inputs = mx.array(tokens)
    hidden = mx.random.normal((1, tokens.size, 32))
    states = mx.random.normal((len(lengths), layer.short_conv_state_len, 32))
    mask = mx.array(tokens != 2) if masked else None
    expected, tails = [], []
    # The former wrapper: one native layer call with an isolated cache per request.
    for r, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        cache = ArraysCache(4)
        cache[2], cache[3] = states[r : r + 1], mx.array(prefixes[r : r + 1])
        expected.append(
            layer(
                hidden[:, start:end],
                inputs[:, start:end],
                cache,
                mask[:, start:end] if masked else None,
            )
        )
        tails.append(cache[2])
    expected_ids = np.concatenate([np.asarray(ids) for ids, _ in calls], axis=1)
    expected_rows = mx.concatenate([rows for _, rows in calls], axis=1)
    if committed is not None:
        for row, accepted in enumerate(committed):
            if accepted == lengths[row]:
                continue
            start = boundaries[row]
            end = start + accepted
            cache = ArraysCache(4)
            cache[2], cache[3] = (
                states[row : row + 1],
                mx.array(prefixes[row : row + 1]),
            )
            serial = layer(
                hidden[:, start:end],
                inputs[:, start:end],
                cache,
                mask[:, start:end] if masked else None,
            )
            assert_allclose(expected[row][:, :accepted], serial, atol=2e-5, rtol=2e-5)
            tails[row] = cache[2]
    calls.clear()
    slots = [4, 1, 5, 2][: len(lengths)]
    ctx = PagedAttentionContext(
        slot_mapping=[],
        cu_seqlens=boundaries,
        ngram_context=history,
        num_decode_requests=len(committed) if committed else lengths.count(1),
        num_decode_tokens=sum(lengths[: len(committed)])
        if committed
        else lengths.count(1),
    )
    if len(lengths) == 1:
        ctx.verify_window_q = lengths[0]
        ctx.qwen4_verify_graph = VerifyGraph()
        ctx.qwen4_verify_index_ple = True
    if storage == "parallel":
        # Already resolved verification IDs must not trigger another GPU read.
        ctx.qwen4_ple_tokens = inputs, tokens[0].tolist()
        asarray = np.asarray

        def no_readback(value, *args, **kwargs):
            assert value is not inputs, "unexpected PLE token readback"
            return asarray(value, *args, **kwargs)

        monkeypatch.setattr(np, "asarray", no_readback)
    elif storage == "mmap":
        ctx.qwen4_ple_tokens = mx.zeros_like(inputs), [0] * tokens.size
    monkeypatch.setattr(ple, "get_context", lambda: ctx)
    state_cache = Mock(spec=PagedStateCache)
    state_cache.ple_verify_stash = []
    state_cache.step_slot_ids.return_value = slots
    state_cache.gather_conv_rows.return_value = states
    conv = Mock(wraps=layer.conv1d)
    monkeypatch.setattr(layer, "conv1d", conv)
    wrapper = ple.PLEPagedWrapper(layer, 0, 0, state_cache)
    if storage != "resident":
        read_rows = Mock(wraps=table._read_rows)
        dequantize = Mock(wraps=mx.dequantize)
        monkeypatch.setattr(type(table), "_read_rows", read_rows)
        monkeypatch.setattr(mx, "dequantize", dequantize)
    try:
        chunks = [
            (tokens[0, start:end].tolist(), tail)
            for start, end, tail in zip(
                boundaries[:-1], boundaries[1:], history, strict=True
            )
        ]
        if storage == "parallel" and committed is not None:
            wrapper.stage_verification(ctx)
            monkeypatch.setattr(
                wrapper,
                "_hash_ids",
                Mock(side_effect=AssertionError("rehashed staged IDs")),
            )
        else:
            wrapper.prefetch(chunks)
        assert wrapper.prefetch_enabled == (storage == "parallel")
        if storage == "parallel":
            assert_array_equal(table._io_state.stages[0].ids, np.unique(expected_ids))
            table._io_state.stages[0].future.result(timeout=5)
            monkeypatch.setattr(
                table,
                "_read_rows_sync",
                Mock(side_effect=AssertionError("staged rows reread")),
            )
        stage_next = storage == "parallel" and committed is None
        if stage_next:
            # Staging must follow consumption, before the next layers run.
            staged = []
            ctx.ple_after_lookup = lambda: staged.append((len(calls), conv.called))
        actual = wrapper(hidden, inputs, None, mask)
        if stage_next:
            if ctx.num_decode_requests:
                assert staged == [(1, False)]
                assert ctx.ple_after_lookup is None
            else:
                # Pure prefill defers staging until the first attention submission.
                assert not staged
                assert ctx.ple_after_lookup is not None
        conv.assert_called_once()
        assert len(calls) == 1
        ids, rows = calls[0]
        assert_array_equal(ids, expected_ids)
        assert_array_equal(rows.astype(mx.float32), expected_rows.astype(mx.float32))
        if storage != "resident":
            assert isinstance(ids, np.ndarray) and ids.dtype == np.int64
            if ctx.qwen4_verify_index_ple and storage == "mmap":
                read_rows.assert_not_called()
            else:
                read_rows.assert_called_once()
            dequantize.assert_called_once()
        assert_allclose(actual, mx.concatenate(expected, axis=1), atol=2e-5, rtol=2e-5)
        if committed is not None:
            state_cache.write_conv_rows.assert_not_called()
            ple.apply_ple_verify_acceptance(state_cache, list(committed))
            assert not state_cache.ple_verify_stash
        state_cache.write_conv_rows.assert_called_once()
        index, written, written_slots = state_cache.write_conv_rows.call_args.args
        assert index == 0
        assert_array_equal(written_slots, slots)
        assert_allclose(written, mx.concatenate(tails), atol=2e-5, rtol=2e-5)
    finally:
        if storage == "parallel":
            table.close()


@pytest.mark.parametrize("width", [2, 6, 10])
@pytest.mark.parametrize("committed", [(1, 2, 1, 4), (2, 1, 1, 4), (2, 2, 1, 4)])
def test_packed_ple_convolution_tail_matches_only_committed_rows(width, committed):
    # Two K=1 verify spans, one ordinary decode and one prefill; give each
    # request history/token row unique values to detect span contamination.
    lengths = (2, 2, 1, 4)
    boundaries = np.cumsum([0, *lengths]).tolist()
    old = np.arange(4 * width).reshape(4, width, 1)
    rows = (100 + np.arange(sum(lengths))).reshape(1, -1, 1)
    packed, _ = pack_with_prefixes(rows, old, boundaries)
    positions = packed_conv_tail_positions(boundaries, width, committed_rows=committed)
    actual = packed[:, positions].reshape(old.shape)
    expected = np.stack(
        [
            np.concatenate((old[r], rows[0, start : start + kept]), axis=0)[-width:]
            for r, (start, kept) in enumerate(
                zip(boundaries[:-1], committed, strict=True)
            )
        ]
    )
    assert_array_equal(actual, expected)
    assert packed_conv_tail_positions(boundaries, width) == packed_conv_tail_positions(
        boundaries, width, committed_rows=lengths
    )


def test_packed_ple_convolution_tail_rejects_commit_past_the_verify_span():
    with pytest.raises(ValueError, match="Committed PLE rows"):
        packed_conv_tail_positions([0, 2, 4], 2, committed_rows=(3, 1))
