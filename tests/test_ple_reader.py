# SPDX-License-Identifier: Apache-2.0
"""PLE row I/O and parity with mlx-vlm's cache and dequantization contract."""

from __future__ import annotations

import gc
import json
import mmap
import os
import struct
import weakref
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from vllm_metal.v1 import ple_reader
from vllm_metal.v1.ple_reader import plan_row_runs, read_row_runs


class TestRowIO:
    """Pure numpy/file tests; no MLX import or device is needed."""

    @pytest.fixture
    def wide_rows(self, tmp_path):
        row_bytes = 2 * mmap.PAGESIZE + 3
        offset = mmap.PAGESIZE - 7
        path = tmp_path / "wide-rows"
        values = np.arange(3 * row_bytes, dtype=np.uint8).reshape(3, row_bytes)
        path.write_bytes(b"\0" * offset + values.tobytes())
        source = np.memmap(
            path, mode="r", dtype=np.uint8, offset=offset, shape=values.shape
        )
        return source, values

    def test_gap_limit_counts_bytes_between_rows_and_restores_input_order(self):
        rows = np.array([9, 3, 0, 3, 6])
        unique, inverse, runs = plan_row_runs(rows, 7, 4, max_gap=8)
        np.testing.assert_array_equal(unique, [0, 3, 6, 9])
        np.testing.assert_array_equal(unique[inverse], rows)
        assert runs == [(0, 4, 7, 40)]
        assert plan_row_runs(rows, 7, 4, max_gap=7)[2] == [
            (0, 1, 7, 4),
            (1, 2, 19, 4),
            (2, 3, 31, 4),
            (3, 4, 43, 4),
        ]

    def test_run_cap_counts_unique_rows_and_restarts_after_a_gap(self):
        rows = np.array([10, 1, 2, 0, 10, 12, 11, 13, 14])
        unique, inverse, runs = plan_row_runs(rows, 5, 8, max_gap=0, max_rows=2)
        np.testing.assert_array_equal(unique[inverse], rows)
        assert runs == [
            (0, 2, 5, 16),
            (2, 3, 21, 8),
            (3, 5, 85, 16),
            (5, 7, 101, 16),
            (7, 8, 117, 8),
        ]

    def test_empty_rows_need_no_io(self, monkeypatch):
        unique, inverse, runs = plan_row_runs(np.array([], dtype=np.int64), 0, 4)
        pread = Mock(side_effect=AssertionError("empty read"))
        monkeypatch.setattr(ple_reader.os, "pread", pread)
        assert not unique.size and not inverse.size and runs == []
        assert read_row_runs(-1, unique, 4, runs).shape == (0, 4)
        pread.assert_not_called()

    @pytest.mark.parametrize("short_read", [False, True])
    def test_pread_scatter_preserves_bytes_across_gaps_and_short_reads(
        self, tmp_path, monkeypatch, short_read
    ):
        values = np.arange(80, dtype=np.uint8).reshape(10, 8)
        path = tmp_path / "rows"
        path.write_bytes(b"start" + values.tobytes())
        rows = np.array([8, 1, 4, 1, 9])
        unique, inverse, runs = plan_row_runs(rows, 5, 8, max_gap=16, max_rows=3)
        pread = os.pread
        read = Mock(
            side_effect=lambda fd, size, offset: pread(
                fd, min(size, 3) if short_read else size, offset
            )
        )
        monkeypatch.setattr(ple_reader.os, "pread", read)
        with path.open("rb") as stream:
            packed = read_row_runs(stream.fileno(), unique, 8, runs)
        assert packed.dtype == np.uint8
        np.testing.assert_array_equal(packed[inverse], values[rows])
        assert (
            read.call_count > len(runs) if short_read else read.call_count == len(runs)
        )

    def test_pread_raises_on_truncated_rows(self, tmp_path):
        path = tmp_path / "truncated"
        path.write_bytes(b"12345")
        unique, _, runs = plan_row_runs(np.array([1]), 0, 4)
        with path.open("rb") as stream, pytest.raises(EOFError, match="Truncated PLE"):
            read_row_runs(stream.fileno(), unique, 4, runs)

    def test_small_gather_advises_only_unseen_covering_pages_once_per_file(
        self, wide_rows, monkeypatch
    ):
        source, values = wide_rows
        advice = []

        class RecordingMMap(mmap.mmap):
            def madvise(self, option, *args):
                advice.append((option, *args))
                return super().madvise(option, *args)

        monkeypatch.setattr(ple_reader.mmap, "mmap", RecordingMMap)
        state = ple_reader._ReaderState(io_threads=2)
        try:
            region = state.wrap(source, 0, 3)
            state.wrap(source, 0, 3)  # The same file/page may serve multiple tensors.
            rows = np.array([0, 1, 2])
            state.prepare(rows)
            assert not any(region.file.seen)
            np.testing.assert_array_equal(region[rows], values)
            assert len(state.files) == 1
            assert state.pool is None
            assert advice.count((mmap.MADV_RANDOM,)) == 1
            advised = [
                args[1] // mmap.PAGESIZE
                for args in advice
                if args[0] == mmap.MADV_WILLNEED
            ]
            first = source.offset // mmap.PAGESIZE
            last = (source.offset + values.nbytes - 1) // mmap.PAGESIZE
            assert advised == list(range(first, last + 1))
            assert all(region.file.seen[first : last + 1])

            advice.clear()
            state.prepare(rows)
            assert advice == []

            middle = first + 1
            region.file.seen[middle] = 0
            state.prepare(rows)
            assert advice == [
                (mmap.MADV_WILLNEED, middle * mmap.PAGESIZE, mmap.PAGESIZE)
            ]
            assert region.file.seen[middle] == 0
            np.testing.assert_array_equal(region[rows], values)
            assert region.file.seen[middle] == 1
        finally:
            state.close()

    def test_prepare_accesses_only_shards_containing_missing_rows(
        self, wide_rows, monkeypatch
    ):
        source, _ = wide_rows
        state = ple_reader._ReaderState(io_threads=2)
        try:
            shards = {}
            for shard in reversed(range(8)):
                shards[shard] = [
                    state.wrap(source, shard * 3, (shard + 1) * 3) for _ in range(3)
                ]
                for region in shards[shard]:
                    monkeypatch.setattr(region, "pages", Mock(wraps=region.pages))
            tracked = MagicMock(wraps=state.region_groups)
            tracked.__getitem__.side_effect = state.region_groups.__getitem__
            tracked.__iter__.side_effect = AssertionError("prepare scanned every shard")
            with monkeypatch.context() as patch:
                patch.setattr(state, "region_groups", tracked)
                state.prepare(np.array([23, 9, 1, 9]))
            accessed = [call.args[0] for call in tracked.__getitem__.call_args_list]
            assert sorted(accessed) == [0, 3, 7]
            expected = {0: [1], 3: [0], 7: [2]}
            for shard, regions in shards.items():
                for region in regions:
                    if shard in expected:
                        region.pages.assert_called_once()
                        np.testing.assert_array_equal(
                            np.unique(region.pages.call_args.args[0]), expected[shard]
                        )
                    else:
                        region.pages.assert_not_called()
        finally:
            state.close()

    @pytest.mark.parametrize("rows", [[0, 1, 2], [2, 0, 2, 1]])
    def test_small_gather_preserves_row_order_and_duplicates(self, wide_rows, rows):
        source, values = wide_rows
        state = ple_reader._ReaderState(io_threads=2)
        try:
            region = state.wrap(source, 0, len(values))
            rows = np.array(rows)
            state.prepare(rows)
            np.testing.assert_array_equal(region[rows], values[rows])
            assert state.pool is None
        finally:
            state.close()

    def test_unseen_middle_page_requires_pread_before_rows_are_warm(
        self, wide_rows, monkeypatch
    ):
        source, values = wide_rows
        state = ple_reader._ReaderState(io_threads=2)
        try:
            region = state.wrap(source, 0, 3)
            monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", 0)
            region.file.seen[:] = b"\1" * len(region.file.seen)
            middle = source.offset // mmap.PAGESIZE + 1
            region.file.seen[middle] = 0
            pread = Mock(wraps=os.pread)
            monkeypatch.setattr(ple_reader.os, "pread", pread)
            rows = np.array([0, 1, 2])
            state.prepare(rows)
            np.testing.assert_array_equal(region[rows], values)
            assert pread.call_count > 0
            assert region.file.seen[middle] == 1
            pread.reset_mock()
            np.testing.assert_array_equal(region[rows], values)
            pread.assert_not_called()
        finally:
            state.close()

    def test_parallel_run_groups_share_output_without_losing_rows(self, tmp_path):
        values = np.arange(640 * 7, dtype=np.uint16).reshape(640, 7)
        path = tmp_path / "rows"
        path.write_bytes(b"header!" + values.tobytes())
        source = np.memmap(
            path, mode="r", offset=7, dtype=values.dtype, shape=values.shape
        )
        state = ple_reader._ReaderState(io_threads=2)
        try:
            region = state.wrap(source, 0, len(values))
            rows = np.concatenate((np.arange(len(values))[::-1], [4, 4]))
            state.prepare(np.unique(rows))
            np.testing.assert_array_equal(region[rows], values[rows])
            assert state.pool is not None
        finally:
            state.close()


@pytest.fixture(params=["safetensors_ranges", "interleaved_q4"])
def table_manifest(tmp_path: Path, request) -> Path:
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    row_width, shard_rows = 256, 97
    names = ("weight", "scales", "biases")
    files: list[dict] = [{}, {}]
    rng = np.random.default_rng(5)
    for shard in range(3):
        weights = mx.array(
            rng.normal(size=(shard_rows, row_width)).astype(np.float32)
        ).astype(mx.bfloat16)
        for index, (name, tensor) in enumerate(
            zip(names, mx.quantize(weights, group_size=32, bits=4), strict=True)
        ):
            files[(shard + index) % 2][f"shard{shard}.{name}"] = tensor
    descriptors = {}
    for index, tensors in enumerate(files):
        path = tmp_path / f"table-{index}.safetensors"
        mx.save_safetensors(str(path), tensors)
        with path.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        for name in tensors:
            entry = header[name]
            descriptors[name] = {
                "file": path.name,
                "offset": 8 + length + entry["data_offsets"][0],
                "dtype": entry["dtype"],
                "shape": entry["shape"],
            }
    manifest = {
        "version": 2,
        "source_root": ".",
        "row_width": row_width,
        "quantization": {"bits": 4, "group_size": 32, "mode": "affine"},
        "layout": "safetensors_ranges",
        "shards": [
            {
                "row_start": shard * shard_rows,
                "row_count": shard_rows,
                **{name: descriptors[f"shard{shard}.{name}"] for name in names},
            }
            for shard in range(3)
        ],
    }
    path = tmp_path / "ple.json"
    path.write_text(json.dumps(manifest))
    if request.param == "interleaved_q4":
        base = QuantizedMMapNGramEmbedding(path)
        columns = base._read_rows(np.arange(base.row_count))
        raw = np.concatenate([column.view(np.uint8) for column in columns], axis=1)
        raw.tofile(tmp_path / "ple.rows")
        manifest.pop("shards")
        manifest.update(
            layout="interleaved_q4",
            data_file="ple.rows",
            row_count=base.row_count,
            row_stride=raw.shape[1],
        )
        path.write_text(json.dumps(manifest))
    return path


@pytest.fixture
def readers(table_manifest, request):
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    cache_rows = getattr(request, "param", 0)
    base = QuantizedMMapNGramEmbedding(table_manifest, cache_rows=cache_rows)
    reader = ple_reader.ParallelPleReader.adopt(
        QuantizedMMapNGramEmbedding(table_manifest, cache_rows=cache_rows), io_threads=3
    )
    try:
        yield base, reader
    finally:
        reader.close()


def assert_same_rows(base, reader, ids) -> None:
    expected = base._read_rows(ids)
    actual = reader._read_rows(ids)
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected, strict=True):
        assert left.dtype == right.dtype and left.shape == right.shape
        np.testing.assert_array_equal(left, right)


def assert_same_cache_stats(base, reader) -> None:
    for name in ("lookups", "rows", "cache_hits", "cache_misses", "bytes_read"):
        assert getattr(reader.stats, name) == getattr(base.stats, name)
    assert list(reader._cache) == list(base._cache)
    for key in base._cache:
        for left, right in zip(reader._cache[key], base._cache[key], strict=True):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("threshold", [0, 10000])
@pytest.mark.parametrize("readers", [0, 5], indirect=True)
def test_gathers_and_dequantization_match_for_duplicates_shards_and_warm_pages(
    readers, monkeypatch, threshold
):
    import mlx.core as mx

    base, reader = readers
    monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", threshold)
    large = np.random.default_rng(3).permutation(base.row_count)[:130]
    for ids in (np.array([200, 3, 98, 3, 0, 200]), large, large, large[::-1]):
        assert_same_rows(base, reader, ids)
        assert_same_cache_stats(base, reader)
        shaped = np.tile(ids, (2, 1))
        expected, actual = base(mx.array(shaped)), reader(mx.array(shaped))
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(
            np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )
        assert_same_cache_stats(base, reader)
    assert (reader._io_state.pool is None) == (threshold > 0)


def test_adoption_preserves_existing_cache_without_the_manifest(table_manifest):
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    base = QuantizedMMapNGramEmbedding(table_manifest, cache_rows=3)
    original = QuantizedMMapNGramEmbedding(table_manifest, cache_rows=3)
    assert_same_rows(base, original, [9, 2, 9, 100])
    table_manifest.unlink()
    reader = ple_reader.ParallelPleReader.adopt(original, io_threads=2)
    try:
        assert_same_cache_stats(base, reader)
        assert_same_rows(base, reader, [2, 100, 4, 2, 9])
        assert_same_cache_stats(base, reader)
    finally:
        reader.close()


def test_empty_and_invalid_ids_preserve_base_behavior(readers):
    import mlx.core as mx

    base, reader = readers
    assert_same_rows(base, reader, [])
    for table in (base, reader):
        empty = table(np.empty((2, 0), dtype=np.int64))
        assert empty.shape == (2, 0, base.row_width) and empty.dtype == mx.bfloat16
    for ids in (
        np.array([[1, 2]]),
        np.array([base.row_count]),
        np.array([-base.row_count - 1]),
    ):
        error = ValueError if ids.ndim != 1 else IndexError
        for table in (base, reader):
            with pytest.raises(error):
                table._read_rows(ids)
        assert_same_cache_stats(base, reader)
    for ids in ([-1], [base.row_count]):
        for table in (base, reader):
            with pytest.raises(IndexError):
                table(ids)
    # The base _read_rows accepts numpy negative indices only for interleaved rows.
    if base._interleaved is not None:
        assert_same_rows(base, reader, [-1, 0, -1])
        assert_same_cache_stats(base, reader)


def test_warm_pages_avoid_pread(readers, monkeypatch):
    base, reader = readers
    monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", 0)
    ids = np.arange(base.row_count)
    assert_same_rows(base, reader, ids)
    pread = Mock(side_effect=AssertionError("warm reads must use mmap"))
    monkeypatch.setattr(ple_reader.os, "pread", pread)
    assert_same_rows(base, reader, ids[::-1])
    assert_same_cache_stats(base, reader)
    pread.assert_not_called()


def test_close_releases_resources_and_falls_back_to_base(readers, monkeypatch):
    base, reader = readers
    monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", 0)
    ids = np.arange(base.row_count)
    assert_same_rows(base, reader, ids)
    files = list(reader._io_state.files.values())
    reader.close()
    reader.close()
    for file in files:
        assert file.mapping.closed
        with pytest.raises(OSError):
            os.fstat(file.fd)
    assert_same_rows(base, reader, ids)
    assert_same_cache_stats(base, reader)


def test_pid_change_forgets_io_without_closing_inherited_resources(
    readers, monkeypatch
):
    base, reader = readers
    monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", 0)
    assert_same_rows(base, reader, [1, 98, 200])
    state = reader._io_state
    shutdown = Mock(wraps=state.pool.shutdown)
    monkeypatch.setattr(state.pool, "shutdown", shutdown)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(ple_reader.os, "getpid", lambda: state.pid + 1)
            patch.setattr(
                ple_reader.os,
                "pread",
                Mock(side_effect=AssertionError("inherited pool")),
            )
            assert_same_rows(base, reader, [2, 99, 201])
            reader.close()
            shutdown.assert_not_called()
            assert reader._io_state is None and not reader._finalizer.alive
            for file in state.files.values():
                assert not file.mapping.closed
                os.fstat(file.fd)
    finally:
        state.close()  # This is a simulated fork; reclaim resources in the owner.


def test_finalizer_releases_resources(table_manifest, monkeypatch):
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    monkeypatch.setattr(ple_reader, "SMALL_GATHER_ROWS", 0)
    reader = ple_reader.ParallelPleReader.adopt(
        QuantizedMMapNGramEmbedding(table_manifest), io_threads=2
    )
    reader._read_rows(np.array([0, 100, 200]))
    files = list(reader._io_state.files.values())
    reference = weakref.ref(reader)
    del reader
    gc.collect()
    assert reference() is None
    for file in files:
        assert file.mapping.closed
        with pytest.raises(OSError):
            os.fstat(file.fd)


def test_installer_walks_nested_modules_and_does_not_readopt(table_manifest):
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    model = nn.Module()
    model.layers = [nn.Module(), nn.Module()]
    for layer in model.layers:
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = QuantizedMMapNGramEmbedding(
            table_manifest
        )
    try:
        assert ple_reader.install_parallel_ple_readers(model, io_threads=2) == 2
        assert ple_reader.install_parallel_ple_readers(model, io_threads=2) == 0
        for layer in model.layers:
            assert isinstance(
                layer.ple.ple_embedding.ngram_embedding, ple_reader.ParallelPleReader
            )
    finally:
        for layer in model.layers:
            table = layer.ple.ple_embedding.ngram_embedding
            if isinstance(table, ple_reader.ParallelPleReader):
                table.close()
