# SPDX-License-Identifier: Apache-2.0
"""PLE row I/O and parity with mlx-vlm's cache and dequantization contract."""

import gc
import json
import mmap
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, current_thread
from threading import enumerate as enumerate_threads
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from vllm_metal.config import PleOffloadOptions
from vllm_metal.v1 import ple_reader
from vllm_metal.v1.ple_reader import plan_row_runs, read_row_runs


@pytest.mark.parametrize("budget, capacity", [(0, 0), (767, 0), (768, 8), (1631, 16)])
def test_row_cache_budget(budget, capacity):
    cache = ple_reader._RowCache(budget, 80)
    stats = cache.stats()
    assert stats["capacity_rows"] == capacity
    assert stats["row_bytes"] == 80
    assert stats["footprint_bytes"] == capacity * 96 <= budget
    assert (
        sum(a.nbytes for a in (cache.data, cache.tags, cache.stamps)) == capacity * 96
    )
    assert not cache.contains(np.array([0])).any()


def test_row_cache_collisions_lru_and_gather_counters():
    cache = ple_reader._RowCache(2 * (3 + 16), 3, ways=2)
    rows = np.arange(65 * 3, dtype=np.uint8).reshape(65, 3)
    cache.insert(np.array([1, 1, 2]), rows[[1, 1, 2]])
    hits, packed = cache.lookup(np.array([1, 2, 1]))
    assert_array_equal(hits, [True, False, True])
    assert_array_equal(packed, rows[[1, 1]])
    cache.insert(np.array([2]), rows[[2]])
    before, stamps = cache.stats(), cache.stamps.copy()
    assert_array_equal(cache.contains(np.array([1, 3])), [True, False])
    cache.insert(np.array([1, 2]), rows[[1, 2]])
    assert cache.stats() == before
    assert_array_equal(cache.stamps, stamps)
    # Duplicates do not turn a decode gather into a prefill gather.
    cache.lookup(np.ones(65, dtype=np.int64))
    cache.insert(np.array([3]), rows[[3]])
    assert_array_equal(cache.contains(np.array([1, 2, 3])), [True, False, True])
    hits, packed = cache.lookup(np.arange(65))
    assert_array_equal(packed, rows[hits])
    assert cache.stats() == before | {
        "decode_hits": 67,
        "decode_misses": 1,
        "prefill_hits": 2,
        "prefill_misses": 63,
        "inserts": 3,
        "evictions": 1,
    }


@pytest.fixture
def mmap_advice(monkeypatch):
    advice = []

    class RecordingMMap(mmap.mmap):
        def madvise(self, option, *args):
            advice.append((option, *args))
            return super().madvise(option, *args)

    monkeypatch.setattr(ple_reader.mmap, "mmap", RecordingMMap)
    return advice


@pytest.fixture
def mapped_rows(tmp_path):
    state = ple_reader._ReaderState(io_threads=2)

    def create(values, offset=7):
        path = tmp_path / "rows"
        path.write_bytes(b"\0" * offset + values.tobytes())
        source = np.memmap(
            path, mode="r", dtype=values.dtype, offset=offset, shape=values.shape
        )
        return state.wrap(source, 0, len(values))

    yield state, create
    state.close()


@pytest.mark.parametrize("read_mode", ["full", "short", "truncated"])
@pytest.mark.parametrize(
    "rows, gap, cap, expected",
    [
        ([9, 3, 0, 3, 6], 8, 256, [(0, 4, 7, 40)]),
        ([9, 3, 0, 3, 6], 7, 256, [(i, i + 1, 7 + i * 12, 4) for i in range(4)]),
        (
            [10, 1, 2, 0, 10, 12, 11],
            0,
            2,
            [(0, 2, 7, 8), (2, 3, 15, 4), (3, 5, 47, 8), (5, 6, 55, 4)],
        ),
        ([], 0, 2, []),
    ],
)
def test_plan_scatter_short_reads_and_eof(
    tmp_path, monkeypatch, rows, gap, cap, expected, read_mode
):
    unique, inverse, runs = plan_row_runs(rows, 7, 4, max_gap=gap, max_rows=cap)
    assert runs == expected
    assert_array_equal(unique[inverse], rows)
    values = np.arange(64, dtype=np.uint8).reshape(16, 4)
    path = tmp_path / "rows"
    path.write_bytes(
        b"padding" + values.tobytes()[: 17 if read_mode == "truncated" else 64]
    )
    pread = os.pread
    if read_mode == "short":
        monkeypatch.setattr(
            ple_reader.os,
            "pread",
            lambda fd, size, offset: pread(fd, min(size, 3), offset),
        )
    with path.open("rb") as stream:
        if read_mode == "truncated" and rows:
            with pytest.raises(EOFError, match="Truncated PLE"):
                read_row_runs(stream.fileno(), unique, 4, runs)
        else:
            assert_array_equal(
                read_row_runs(stream.fileno(), unique, 4, runs)[inverse],
                values[rows],
            )


@pytest.mark.parametrize("threshold", [0, 10000])
@pytest.mark.parametrize("count, width", [(3, mmap.PAGESIZE + 3), (640, 7)])
def test_unseen_pages_and_warm_gathers(
    mapped_rows, mmap_advice, monkeypatch, threshold, count, width
):
    state, create = mapped_rows
    advice = mmap_advice
    monkeypatch.setattr(
        ple_reader._ReaderState, "fits_mmap_read", lambda self, n: n <= threshold
    )
    read = Mock(wraps=os.pread)
    monkeypatch.setattr(ple_reader.os, "pread", read)
    values = np.arange(count * width, dtype=np.uint16).reshape(count, width)
    region = create(values, mmap.PAGESIZE - 7)
    state.wrap(region.source, 0, count)
    rows = np.concatenate((np.arange(count)[::-1], [2, 0, 2]))
    assert advice == [(mmap.MADV_RANDOM,)]
    for cold_pages in (list(range(len(region.file.seen))), [], [1]):
        advice.clear()
        read.reset_mock()
        for page in cold_pages:
            region.file.seen[page] = 0
        before = bytes(region.file.seen)
        state.prepare(rows)
        expected = []
        if threshold:
            for page in cold_pages:
                offset = page * mmap.PAGESIZE
                length = min(mmap.PAGESIZE, len(region.file.mapping) - offset)
                expected.append((mmap.MADV_WILLNEED, offset, length))
        assert advice == expected and bytes(region.file.seen) == before
        assert_array_equal(region[rows], values[rows])
        assert all(region.file.seen)
        assert bool(read.call_count) == (bool(cold_pages) and threshold == 0)


@pytest.mark.parametrize("threshold", [0, 10000])
@pytest.mark.parametrize("resident", [False, True, None])
def test_evicted_pages_rearm_prefetch_with_bounded_probes(
    mapped_rows, mmap_advice, monkeypatch, threshold, resident
):
    state, create = mapped_rows
    probe = Mock(return_value=resident)
    clock = Mock(return_value=0)
    read = Mock(wraps=os.pread)
    monkeypatch.setattr(ple_reader, "_MINCORE", None if resident is None else object())
    monkeypatch.setattr(ple_reader, "_pages_resident", probe)
    monkeypatch.setattr(ple_reader.time, "monotonic", clock)
    monkeypatch.setattr(ple_reader.os, "pread", read)
    monkeypatch.setattr(
        ple_reader._ReaderState, "fits_mmap_read", lambda self, n: n <= threshold
    )
    values = np.arange(32 * mmap.PAGESIZE, dtype=np.uint8).reshape(32, -1)
    region, rows = create(values), np.arange(32)
    state.prepare(rows)
    assert_array_equal(region[rows], values)
    interval = ple_reader.RESIDENCY_PROBE_INTERVAL
    for now, probes in [(0, 1), (interval / 2, 1), (interval, 2)]:
        clock.return_value = now
        mmap_advice.clear()
        read.reset_mock()
        state.prepare(rows)
        assert_array_equal(region[rows], values)
        rearmed = resident is False and now != interval / 2
        assert bool(mmap_advice) == (rearmed and threshold != 0)
        assert bool(read.call_count) == (rearmed and threshold == 0)
        assert probe.call_count == (0 if resident is None else probes)
        assert region.file.rearm_count == (probes if resident is False else 0)
    if resident is not None:
        address, pages = probe.call_args.args
        assert address == region.view.ctypes.data - region.offset
        assert len(pages) <= 8 and (pages[0], pages[-1]) == (0, 32)


@pytest.mark.parametrize("error", [None, AttributeError, OSError])
def test_mincore_errors_disable_probing(monkeypatch, error):
    monkeypatch.setattr(
        ple_reader.ctypes, "CDLL", Mock(side_effect=error or AttributeError)
    )
    assert ple_reader._load_mincore() is None
    monkeypatch.setattr(
        ple_reader, "_MINCORE", Mock(return_value=-1, side_effect=error)
    )
    assert ple_reader._pages_resident(0, np.array([0]))
    assert ple_reader._MINCORE is None


def test_prepare_touches_only_relevant_regions(mapped_rows, monkeypatch):
    state, create = mapped_rows
    source = create(np.zeros((3, 16), dtype=np.uint8)).source
    regions = [
        (i, state.wrap(source, i * 3, (i + 1) * 3))
        for i in reversed(range(8))
        for _ in range(3)
    ]
    for _, region in regions:
        monkeypatch.setattr(region, "pages", Mock(wraps=region.pages))
    state.prepare(np.array([23, 9, 1, 9]))
    for shard, region in regions:
        expected = {0: [1], 3: [0], 7: [2]}.get(shard)
        assert region.pages.call_count == (expected is not None)
        if expected is not None:
            assert_array_equal(np.unique(region.pages.call_args.args[0]), expected)


def build_ple_checkpoint(
    path, dtype=None, naming="shards.", rows=2, width=32, mode="affine"
):
    import mlx.core as mx

    rng = np.random.default_rng(5)
    prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding"
    quant = {"bits": 4, "group_size": 16 if mode == "nvfp4" else 32, "mode": mode}
    overrides = {"language_model.model.layers.0.mlp": {"bits": 8}}
    weights = {
        "embed_tokens.weight": mx.ones((1, 1)),
        "mtp.embed_tokens.weight": mx.ones((100, 100)),
        prefix + ".weight_scale": mx.ones((1,), dtype=mx.bfloat16),
    }
    for shard in range(0 if dtype == "none" else 3 if naming else 1):
        name = f"{prefix}.{naming}{shard}" if naming else prefix
        scales, biases = mx.array(
            rng.random((2, rows, width // 32), dtype=np.float32)
        ).astype(mx.bfloat16)
        tensors = {
            "weight": mx.array(
                rng.integers(0, 2**32, (rows, width // 8), dtype=np.uint32)
            ),
            "scales": scales,
            "biases": biases,
        }
        if mode == "nvfp4":
            tensors["scales"] = mx.array(
                rng.integers(0, 256, (rows, width // 16), dtype=np.uint8)
            )
            del tensors["biases"]
        if dtype:
            tensors = {"weight": mx.ones((rows, width), dtype=getattr(mx, dtype))}
        weights.update({f"{name}.{key}": value for key, value in tensors.items()})
        overrides[name] = quant
    weight_map = {name: f"model-{i % 2}.safetensors" for i, name in enumerate(weights)}
    for file in set(weight_map.values()):
        mx.save_safetensors(
            str(path / file),
            {k: v for k, v in weights.items() if weight_map[k] == file},
        )
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"ple_embed_dim": width, "ngram_size": 2, "heads_per_ngram": 1},
        "quantization": quant | overrides,
        "quantization_config": quant | overrides,
    }
    (path / "config.json").write_text(json.dumps(config))
    return config


@pytest.fixture(
    params=[
        (builder, mode)
        for builder in (
            "build_quantized_ple_manifest",
            "materialize_interleaved_ple_store",
        )
        for mode in ("affine", "nvfp4")
    ]
)
def table_manifest(tmp_path, request):
    from mlx_vlm.models.qwen4_exp import ple_storage

    builder, mode = request.param
    build_ple_checkpoint(
        tmp_path, rows=97, width=32 if mode == "nvfp4" else 256, mode=mode
    )
    path = tmp_path / "ple.json"
    getattr(ple_storage, builder)(tmp_path, path)
    return path


@pytest.mark.parametrize(
    "table_manifest",
    [
        ("build_quantized_ple_manifest", "affine"),
        ("materialize_interleaved_ple_store", "nvfp4"),
    ],
    indirect=True,
)
def test_decode_prefetch_uses_exact_mmap_bytes_or_retries(table_manifest, monkeypatch):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    from vllm_metal.attention.impls.ple import PLEPagedWrapper
    from vllm_metal.attention.impls.ple_decode import DecodeRows

    base = QuantizedMMapNGramEmbedding(table_manifest)
    table = QuantizedMMapNGramEmbedding(table_manifest)
    embedding = SimpleNamespace(
        ngram_embedding=table,
        layer_multipliers=np.array([3, 5]),
        ngram_heads_vocab_sizes=np.array([97, 97]),
        ngram_heads_offsets=np.array([0, 194]),
        context_len=1,
        heads_per_ngram=2,
        eos_token_id=2,
    )
    wrapper = PLEPagedWrapper(SimpleNamespace(ple_embedding=embedding), 0, 0, None)
    hashed = wrapper._hash_ids(np.array([[7]]), [[4]], [0, 1], xp=np)
    original = QuantizedMMapNGramEmbedding._read_rows
    threads = []

    def record(reader, ids):
        threads.append(current_thread())
        return original(reader, ids)

    expected = base(hashed)
    monkeypatch.setattr(QuantizedMMapNGramEmbedding, "_read_rows", record)
    try:
        for case in ("hit", "different_history", "failure"):
            threads.clear()
            if case == "failure":
                monkeypatch.setattr(
                    DecodeRows, "_read", Mock(side_effect=OSError("I/O"))
                )
            history = [6] if case == "different_history" else [4]
            assert wrapper.prefetch_decode(lambda: 7, history).result(timeout=5) == 7
            actual = table(hashed)
            assert_array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
            assert (current_thread() in threads) == (case != "hit")
            if case == "hit":
                assert len(threads) == 1
                worker = threads[0]
    finally:
        wrapper.close_decode_rows()
    assert not worker.is_alive()
    assert type(table) is QuantizedMMapNGramEmbedding
    assert_array_equal(table(hashed).view(mx.uint16), expected.view(mx.uint16))


def assert_same_rows(base, reader, ids):
    actual_rows, expected_rows = reader._read_rows(ids), base._read_rows(ids)
    for actual, expected in zip(actual_rows, expected_rows, strict=True):
        assert actual.dtype == expected.dtype
        assert_array_equal(actual, expected)
    expected_stats = replace(base.stats, elapsed_seconds=0)
    assert replace(reader.stats, elapsed_seconds=0) == expected_stats


@pytest.mark.parametrize("mode", ["affine", "nvfp4"])
def test_verify_lookup_preserves_mmap_bytes_order_duplicates_and_stats(tmp_path, mode):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import ple_storage

    from vllm_metal.attention.impls.ple import _VerifyMMapLookup

    build_ple_checkpoint(tmp_path, rows=7, mode=mode)
    path = tmp_path / "ple.json"
    ple_storage.build_quantized_ple_manifest(tmp_path, path)
    base = ple_storage.QuantizedMMapNGramEmbedding(path)
    table = ple_storage.QuantizedMMapNGramEmbedding(path)
    lookup = _VerifyMMapLookup(table)
    assert_same_rows(base, lookup, np.array([0, 6, 7, 13, 14, 20]))
    for ids in (np.array([[20, 0, 7], [14, 7, 6]]), np.array([[13, 14, 13]])):
        assert_array_equal(lookup(ids).view(mx.uint16), base(ids).view(mx.uint16))
        assert replace(table.stats, elapsed_seconds=0) == replace(
            base.stats, elapsed_seconds=0
        )
    with pytest.raises(IndexError):
        lookup(np.array([21]))


@pytest.fixture
def readers(table_manifest):
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    states = []

    def create(cache_rows=0, *, prefetch=True, row_cache_bytes=0):
        base, original = [
            QuantizedMMapNGramEmbedding(table_manifest, cache_rows=cache_rows)
            for _ in range(2)
        ]
        assert_same_rows(base, original, [9, 2, 9, 100])
        table_manifest.unlink()
        model = nn.Module()
        model.layers = [nn.Module(), nn.Module()]
        for layer in model.layers:
            layer.ple = nn.Module()
            layer.ple.ngram_embedding = original
        assert (
            ple_reader.install_parallel_ple_readers(
                model, io_threads=3, prefetch=prefetch, row_cache_bytes=row_cache_bytes
            )
            == 2
        )
        assert ple_reader.install_parallel_ple_readers(model, io_threads=3) == 0
        states.extend(layer.ple.ngram_embedding._io_state for layer in model.layers)
        return base, model.layers[0].ple.ngram_embedding

    yield create
    for state in states:
        state.close()


@pytest.mark.parametrize(
    "table_manifest",
    [
        ("build_quantized_ple_manifest", "affine"),
        ("build_quantized_ple_manifest", "nvfp4"),
        ("materialize_interleaved_ple_store", "affine"),
    ],
    indirect=True,
)
def test_mapped_shard_gather_marks_only_requested_pages(readers):
    base, reader = readers()
    state = reader._io_state
    for file in state.files.values():
        file.seen[:] = bytes(len(file.seen))
    ids = np.array([194, 96, 97, 0, 97, 290], dtype=np.int64)
    assert_same_rows(base, reader, ids)
    expected = {file: set() for file in state.files.values()}
    for start, end, regions in state.region_groups:
        local = ids[(ids >= start) & (ids < end)] - start
        for region in regions:
            expected[region.file].update(region.pages(local).ravel())
    for file, pages in expected.items():
        assert set(np.flatnonzero(np.frombuffer(file.seen, dtype=np.uint8))) == pages
    with pytest.raises(IndexError):
        reader._read_rows(np.array([291]))


@pytest.mark.parametrize("row_cache_mb", [None, 0])
def test_l1_default_budget_and_opt_out(readers, monkeypatch, row_cache_mb):
    options = PleOffloadOptions()
    if row_cache_mb is not None:
        options = replace(options, row_cache_mb=row_cache_mb)
    allocate = Mock(wraps=ple_reader._RowCache)
    monkeypatch.setattr(ple_reader, "_RowCache", allocate)
    base, reader = readers(row_cache_bytes=options.row_cache_mb << 20)
    if row_cache_mb == 0:
        assert reader._row_cache is None
        allocate.assert_not_called()
    else:
        assert 127 << 20 < reader._row_cache.stats()["footprint_bytes"] <= 128 << 20
    assert_same_rows(base, reader, [9, 2, 9, 100])


@pytest.mark.parametrize("storage", ["resident", "bfloat16", "float16", "float32"])
def test_l1_does_not_allocate_for_resident_or_float_tables(
    tmp_path, monkeypatch, storage
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding

    if storage == "resident":
        table = nn.QuantizedEmbedding(8, 32, group_size=32, bits=4)
    else:
        weight = mx.zeros((8, 32), dtype=getattr(mx, storage))
        path = tmp_path / "rows"
        path.write_bytes(bytes(weight.nbytes))
        tensor = {
            "dtype": {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}[storage],
            "shape": list(weight.shape),
            "data_offsets": [0, weight.nbytes],
        }
        table = OffloadedNGramEmbedding(weight, path, tensor, 0)
    model = nn.Module()
    model.ngram_embedding = table
    allocate = Mock(side_effect=AssertionError("Unexpected L1 allocation"))
    monkeypatch.setattr(ple_reader, "_RowCache", allocate)
    assert (
        ple_reader.install_parallel_ple_readers(
            model, io_threads=1, row_cache_bytes=PleOffloadOptions().row_cache_mb << 20
        )
        == 0
    )
    assert model.ngram_embedding is table
    assert getattr(table, "_row_cache", None) is None
    allocate.assert_not_called()


@pytest.mark.parametrize("width", [16, 80, 256])
@pytest.mark.parametrize("extra", [0, 1])
def test_gather_uses_packed_payload_across_columns(
    mapped_rows, monkeypatch, width, extra
):
    state, create = mapped_rows
    count = mmap.PAGESIZE // (2 * width) + extra
    values = np.arange(count * width, dtype=np.uint8).reshape(count, width)
    region = create(values)
    state.wrap(region.source, 0, count)
    read = Mock(wraps=os.pread)
    monkeypatch.setattr(ple_reader.os, "pread", read)
    rows = np.arange(count)[::-1]
    state.prepare(rows)
    assert_array_equal(region[rows], values[rows])
    assert read.called is bool(extra)


def test_duplicates_keep_a_page_of_distinct_rows_on_mmap(readers, monkeypatch):
    base, reader = readers()
    read = Mock(wraps=ple_reader.os.pread)
    monkeypatch.setattr(ple_reader.os, "pread", read)
    assert_same_rows(base, reader, np.tile([17, 3, 5], mmap.PAGESIZE // 3))
    read.assert_not_called()


@pytest.mark.parametrize("count", [4, 130])
@pytest.mark.parametrize("cache_rows", [0, 5])
def test_l1_exact_misses_hits_and_filtered_prefetch(
    readers, monkeypatch, count, cache_rows
):
    base, reader = readers(cache_rows, row_cache_bytes=1 << 20)
    cache = reader._row_cache
    # Distinct sets make the expected hits independent of batch collision policy.
    _, rows = np.unique(
        cache._set_indices(np.arange(base.row_count)), return_index=True
    )
    ids, new = np.r_[rows[:count][::-1], rows[0]], rows[count]
    sync = Mock(wraps=reader._read_rows_sync)
    monkeypatch.setattr(reader, "_read_rows_sync", sync)
    for gather in (ids, ids[::-1]):
        for actual, expected in zip(
            reader._read_rows(gather), base._read_rows(gather), strict=True
        ):
            assert actual.dtype == expected.dtype
            assert_array_equal(actual, expected)
    sync.assert_called_once()
    assert_array_equal(sync.call_args.args[0], ids)
    kind = "decode" if count <= ple_reader.DECODE_COUNTER_ROWS else "prefill"
    assert cache.stats()[f"{kind}_hits"] == cache.stats()[f"{kind}_misses"] == len(ids)
    reader.prefetch(ids)
    assert not reader._io_state.stages
    reader.prefetch(np.r_[ids, new, new])
    stage = reader._io_state.stages[0]
    assert_array_equal(stage.ids, [new])
    stage.future.result(timeout=5)
    before = reader.stats
    sync.reset_mock()
    partial = np.r_[new, ids, new]
    for actual, expected in zip(
        reader._read_rows(partial),
        base._read_rows(partial),
        strict=True,
    ):
        assert_array_equal(actual, expected)
    sync.assert_not_called()
    assert reader.stats.bytes_read == before.bytes_read
    assert cache.stats()[f"{kind}_misses"] == len(ids) + 2
    assert cache.stats()[f"{kind}_hits"] == len(ids) * 2
    assert not reader._io_state.stages
    data = weakref.ref(cache.data)
    del cache
    reader.close()
    assert reader._row_cache is None and data() is None


def test_l1_hits_discard_pending_stages_without_waiting(readers, monkeypatch):
    base, reader = readers(row_cache_bytes=1 << 20)
    reader._read_rows([0])
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(reader, "_prefetch_rows", blocked)
    reader.prefetch(np.array([98]))
    assert entered.wait(5)
    with ThreadPoolExecutor(max_workers=1) as callers:
        future = callers.submit(reader._read_rows, [0, 0])
        try:
            for actual, expected in zip(
                future.result(timeout=1), base._read_rows([0, 0]), strict=True
            ):
                assert_array_equal(actual, expected)
            assert not reader._io_state.stages and not release.is_set()
        finally:
            release.set()
            reader.close()


def test_l1_logs_are_rate_limited_and_close_reports_totals(readers, monkeypatch):
    _, reader = readers(row_cache_bytes=1 << 20)
    clock, log = Mock(return_value=0), Mock()
    monkeypatch.setattr(ple_reader.time, "monotonic", clock)
    monkeypatch.setattr(ple_reader.logger, "info", log)
    reader._read_rows([0])
    reader._read_rows([0])
    assert log.call_count == 1
    clock.return_value = 10
    reader._log_row_cache()
    clock.return_value = 20
    reader._log_row_cache()
    assert log.call_count == 2
    reader.close()
    assert log.call_count == 3
    assert (
        "decode hit=1 miss=1 (50.0%)" in log.call_args.args[0] % log.call_args.args[1:]
    )


@pytest.mark.parametrize("threshold", [0, 10000])
@pytest.mark.parametrize("cache_rows", [0, 5])
def test_bit_exact_gathers_cache_and_dequantization(
    readers, monkeypatch, threshold, cache_rows
):
    import mlx.core as mx

    base, reader = readers(cache_rows)
    monkeypatch.setattr(
        ple_reader._ReaderState, "fits_mmap_read", lambda self, n: n <= threshold
    )
    large = np.random.default_rng(3).permutation(base.row_count)[:130]
    small = np.array([200, 3, 98, 3, 0, 200])
    for ids in (small, large, large, large[::-1], large[:0]):
        assert_same_rows(base, reader, ids)
        shaped = mx.array(np.tile(ids, (2, 1)))
        actual, expected = reader(shaped), base(shaped)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert_array_equal(
            np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )
        assert_same_rows(base, reader, ids)
    for ids, error in [
        ([[1, 2]], ValueError),
        ([base.row_count], IndexError),
        ([-base.row_count - 1], IndexError),
    ]:
        with pytest.raises(error):
            reader._read_rows(ids)
    for ids in ([-1], [base.row_count]):
        with pytest.raises(IndexError):
            reader(ids)
    if base._interleaved is not None:
        assert_same_rows(base, reader, [-1, 0, -1])


@pytest.mark.parametrize("cache_rows", [0, 5])
@pytest.mark.parametrize(
    "ids, misses",
    [([200, 0, 98, 0], []), ([200, 101, 0, 101], [101, 101]), ([8, 7], [8, 7])],
)
def test_staged_rows_are_exact_and_only_misses_are_read(
    readers, monkeypatch, cache_rows, ids, misses
):
    base, reader = readers(cache_rows)
    staged_ids = [0, 98, 200, 0]
    before = reader.stats
    reader.prefetch(np.array(staged_ids))
    reader._io_state.stages[0].future.result(timeout=5)
    after = reader.stats
    assert after.cache_misses - before.cache_misses == 3
    sync = Mock(wraps=reader._read_rows_sync)
    monkeypatch.setattr(reader, "_read_rows_sync", sync)
    for actual, expected in zip(
        reader._read_rows(ids), base._read_rows(ids), strict=True
    ):
        assert actual.dtype == expected.dtype
        assert_array_equal(actual, expected)
    assert sync.call_count == bool(misses)
    if misses:
        assert_array_equal(sync.call_args.args[0], misses)
    assert reader.stats.cache_misses - after.cache_misses == len(misses)
    assert reader.stats.bytes_read - after.bytes_read == (
        (after.bytes_read - before.bytes_read) // 3 * len(misses)
    )
    assert not reader._io_state.stages


def test_exact_prefetch_reuses_staged_columns(readers):
    base, reader = readers()
    ids = np.array([0, 98, 200])
    reader.prefetch(ids)
    staged = reader._io_state.stages[0].future.result(timeout=5)
    actual = reader._read_rows(ids)
    assert actual is staged
    for got, expected in zip(actual, base._read_rows(ids), strict=True):
        assert_array_equal(got, expected)


def test_prompt_prefetch_uses_only_matching_columns(readers):
    base, reader = readers(row_cache_bytes=1 << 20)
    ids = np.array([0, 98, 200])
    reader.prefetch_prompt(ids)
    stage = reader._io_state.stages[0]
    assert reader._read_rows(ids) is stage.future.result(timeout=5)
    reader.prefetch_prompt(ids)
    other = np.array([0, 98, 201])
    for actual, expected in zip(
        reader._read_rows(other), base._read_rows(other), strict=True
    ):
        assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "table_manifest", [("build_quantized_ple_manifest", "affine")], indirect=True
)
def test_tree_prefetch_keeps_io_concurrency_across_page_boundary(readers, monkeypatch):
    base, reader = readers(row_cache_bytes=1 << 20)
    state = reader._io_state
    monkeypatch.setattr(state, "mmap_workers", 1)
    monkeypatch.setattr(state, "max_row_bytes", mmap.PAGESIZE)
    native = Mock()
    native.read.side_effect = lambda ids, workers: base._read_rows(ids)
    native.read_initial.side_effect = native.read.side_effect
    state.native_reader = native
    for stage, start, expected, method in (
        (reader.prefetch_initial, 10, 1, native.read_initial),
        (reader.prefetch_prompt, 20, 1, native.read_initial),
        (reader.prefetch_verification, 30, state.io_threads, native.read),
        (None, 40, 1, native.read_initial),
    ):
        ids = np.arange(start, start + 3, dtype=np.int64)
        if stage is not None:
            stage(ids)
        values = reader._read_rows(ids)
        assert method.call_args.args[1] == expected
        assert len(native.method_calls) == 1
        native.reset_mock()
        for actual, original in zip(values, base._read_rows(ids), strict=True):
            assert_array_equal(actual, original)


def test_failed_prefetch_falls_back_to_sync(readers, monkeypatch):
    base, reader = readers()
    fail = Mock(side_effect=OSError("prefetch failed"))
    monkeypatch.setattr(reader, "_prefetch_rows", fail)
    reader.prefetch(np.array([0, 98]))
    assert_same_rows(base, reader, [0, 98])
    fail.assert_called_once()


@pytest.mark.parametrize("action", ["lookup", "close"])
def test_pending_prefetch_is_nonblocking_bounded_and_drained(
    readers, monkeypatch, action
):
    base, reader = readers()
    state = reader._io_state
    entered, release = Event(), Event()
    read = type(reader)._read_rows_sync

    def blocked(owner, ids):
        entered.set()
        assert release.wait(5)
        return read(owner, ids)

    monkeypatch.setattr(type(reader), "_read_rows_sync", blocked)
    reader.prefetch(np.array([0, 98]))
    assert entered.wait(5)
    first = state.stages[0].future
    try:
        if action == "close":
            for row in [1, 2, 3]:
                reader.prefetch(np.array([row]))
                assert len(state.stages) <= 2
                assert state.stages[0].future is first
        else:
            reader.prefetch(np.array([5]))
        with ThreadPoolExecutor(max_workers=1) as callers:
            operation = (
                reader.close
                if action == "close"
                else lambda: reader._read_rows([98, 0, 5, 6])
            )
            future = callers.submit(operation)
            release.set()
            result = future.result(timeout=5)
            if action == "lookup":
                for actual, expected in zip(
                    result, base._read_rows([98, 0, 5, 6]), strict=True
                ):
                    assert_array_equal(actual, expected)
                # Four fixture rows + 3 staged + 1 miss.
                assert reader.stats.cache_misses == 8
    finally:
        release.set()
        reader.close()
    reader.close()
    assert first.done() and not state.stages
    assert not any(t.name.startswith("ple-prefetch") for t in enumerate_threads())


@pytest.mark.parametrize("action", ["disabled", "fork", "finalizer"])
def test_prefetch_disabled_and_resource_fallback(readers, monkeypatch, action):
    base, reader = readers(prefetch=action != "disabled", row_cache_bytes=1 << 20)
    data = weakref.ref(reader._row_cache.data)
    state = reader._io_state
    reader.prefetch(np.array([0, 98]))
    if action == "disabled":
        assert state.prefetch_pool is None and not state.stages
        assert_same_rows(base, reader, [0, 98])
        return
    state.stages[0].future.result(timeout=5)
    if action == "fork":
        with monkeypatch.context() as patch:
            patch.setattr(ple_reader.os, "getpid", lambda: state.pid + 1)
            patch.setattr(state, "lock", None)
            patch.setattr(state, "prefetch_lock", None)
            patch.setattr(reader._row_cache, "lock", None)
            shutdown = Mock(side_effect=AssertionError("inherited executor touched"))
            patch.setattr(state.prefetch_pool, "shutdown", shutdown)
            reader.prefetch(np.array([1]))
            assert not state.stages and not reader.prefetch_enabled
            for actual, expected in zip(
                reader._read_rows([0, 99]), base._read_rows([0, 99]), strict=True
            ):
                assert_array_equal(actual, expected)
            shutdown.assert_not_called()
    else:
        reference = weakref.ref(reader)
        del reader
        gc.collect()
        assert reference() is None and not state.stages
        assert not any(t.name.startswith("ple-prefetch") for t in enumerate_threads())
    assert data() is None


@pytest.mark.parametrize("release", ["close", "fork", "finalizer"])
def test_resource_release_and_base_fallback(readers, monkeypatch, release):
    base, reader = readers(row_cache_bytes=1)
    assert reader._row_cache is None
    # Exercise the pread executor even on builds with native mmap gather.
    reader._io_state.native_reader = None
    monkeypatch.setattr(
        ple_reader._ReaderState, "fits_mmap_read", lambda self, n: False
    )
    ids = np.arange(base.row_count)
    assert_same_rows(base, reader, ids)
    state = reader._io_state
    files = list(state.files.values())
    shutdown = Mock(wraps=state.pool.shutdown)
    monkeypatch.setattr(state.pool, "shutdown", shutdown)
    monkeypatch.setattr(
        ple_reader.os, "pread", Mock(side_effect=AssertionError("unexpected pread"))
    )
    assert_same_rows(base, reader, ids[::-1])
    with monkeypatch.context() as patch:
        if release == "fork":
            patch.setattr(ple_reader.os, "getpid", lambda: state.pid + 1)
            assert_same_rows(base, reader, [2, 99, 201])
        if release == "finalizer":
            reference = weakref.ref(reader)
            del reader
            gc.collect()
            assert reference() is None
        else:
            reader.close()
            reader.close()
            assert_same_rows(base, reader, ids)
        assert shutdown.call_count == (release != "fork")
        for file in files:
            assert file.mapping.closed == (release != "fork")
            if release == "fork":
                os.fstat(file.fd)
            else:
                with pytest.raises(OSError):
                    os.fstat(file.fd)
