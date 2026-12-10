# SPDX-License-Identifier: Apache-2.0
"""Parallel row I/O for mlx-vlm PLE tables, following oMLX's SSD reader design.

Only requesting ParallelPleReader imports mlx-vlm; planning and pread helpers
remain usable without MLX or a Metal device.
"""

from __future__ import annotations

import mmap
import os
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock
from typing import Any

import numpy as np

SMALL_GATHER_ROWS = 64
RowRun = tuple[int, int, int, int]


def plan_row_runs(
    rows: np.ndarray,
    base_offset: int,
    row_bytes: int,
    *,
    max_gap: int = 65536,
    max_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[RowRun]]:
    """Coalesce sorted unique rows; low/high index that array, high exclusive."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or np.any(rows < 0):
        raise ValueError("rows must be a one-dimensional array of non-negative IDs")
    if base_offset < 0 or row_bytes <= 0 or max_gap < 0 or max_rows <= 0:
        raise ValueError("invalid row-run offset, width, gap, or row limit")
    unique, inverse = np.unique(rows, return_inverse=True)
    if not unique.size:
        return unique, inverse, []
    index = np.arange(unique.size)
    first = np.ones(unique.size, dtype=bool)
    first[1:] = (np.diff(unique) - 1) * row_bytes > max_gap
    starts = np.maximum.accumulate(np.where(first, index, 0))
    first |= (index - starts) % max_rows == 0
    starts = np.flatnonzero(first)
    stops = np.append(starts[1:], unique.size)
    runs = list(
        zip(
            starts.tolist(),
            stops.tolist(),
            (base_offset + unique[starts] * row_bytes).tolist(),
            ((unique[stops - 1] - unique[starts] + 1) * row_bytes).tolist(),
            strict=True,
        )
    )
    return unique, inverse, runs


def read_row_runs(
    fd: int,
    unique: np.ndarray,
    row_bytes: int,
    runs: Sequence[RowRun],
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """pread runs into packed rows; disjoint run groups may share ``out``."""
    if out is None:
        out = np.empty((unique.size, row_bytes), dtype=np.uint8)
    for low, high, offset, length in runs:
        data = os.pread(fd, length, offset)
        if len(data) < length:
            parts = [data]
            received = len(data)
            while received < length:
                part = os.pread(fd, length - received, offset + received)
                if not part:
                    raise EOFError("Truncated PLE row read")
                parts.append(part)
                received += len(part)
            data = b"".join(parts)
        block = np.frombuffer(data, dtype=np.uint8).reshape(-1, row_bytes)
        out[low:high] = block[unique[low:high] - unique[low]]
    return out


class _MappedFile:
    def __init__(self, path: str) -> None:
        self.fd = os.open(path, os.O_RDONLY)
        try:
            self.mapping = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(self.fd)
            raise
        self.seen = bytearray((len(self.mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE)
        try:
            self.mapping.madvise(mmap.MADV_RANDOM)
        except (AttributeError, OSError):
            pass


class _MappedRows:
    """Replace only indexed miss gathers, retaining the original memmap."""

    def __init__(
        self, source: np.memmap, file: _MappedFile, state: _ReaderState
    ) -> None:
        self.source = source
        self.file = file
        self.state = state
        self.offset = source.offset
        self.shape = source.shape
        self.dtype = source.dtype
        self.row_bytes = source.shape[1] * source.dtype.itemsize
        self.view: np.ndarray | None = np.ndarray(
            source.shape, dtype=source.dtype, buffer=file.mapping, offset=source.offset
        )

    def pages(self, rows: np.ndarray) -> np.ndarray:
        offsets = self.offset + rows * self.row_bytes
        first = offsets // mmap.PAGESIZE
        last = (offsets + self.row_bytes - 1) // mmap.PAGESIZE
        # Repeat the last page for shorter spans, including unaligned wide rows.
        steps = np.arange((last - first).max(initial=0) + 1)
        return np.minimum(first[:, None] + steps, last[:, None])

    def __getitem__(self, rows: Any) -> np.ndarray:
        if (
            not isinstance(rows, np.ndarray)
            or rows.ndim != 1
            or not rows.size
            or rows.min() < 0
            or rows.max() >= self.shape[0]
        ):
            # Preserve scalar access and numpy's negative-index/error semantics.
            return self.source[rows]
        return self.state.gather(self, rows)


class _ReaderState:
    def __init__(self, io_threads: int) -> None:
        self.pid = os.getpid()
        self.io_threads = io_threads
        self.lock = Lock()
        self.pool: ThreadPoolExecutor | None = None
        self.files: dict[str, _MappedFile] = {}
        self.region_groups: list[tuple[int, int, list[_MappedRows]]] = []
        self.region_starts = np.empty(0, dtype=np.int64)
        self.small = True

    def wrap(self, source: np.memmap, start: int, end: int) -> _MappedRows:
        path = os.path.realpath(source.filename)
        if path not in self.files:
            self.files[path] = _MappedFile(path)
        region = _MappedRows(source, self.files[path], self)
        index = int(np.searchsorted(self.region_starts, start))
        if index < len(self.region_groups) and self.region_groups[index][0] == start:
            self.region_groups[index][2].append(region)
        else:
            self.region_groups.insert(index, (start, end, [region]))
            self.region_starts = np.insert(self.region_starts, index, start)
        return region

    def prepare(self, missing: np.ndarray) -> None:
        self.small = missing.size <= SMALL_GATHER_ROWS
        if not self.small or not missing.size:
            return
        needed: dict[_MappedFile, list[np.ndarray]] = {}
        indices = np.searchsorted(self.region_starts, missing, side="right") - 1
        for index in dict.fromkeys(indices.tolist()):
            if index < 0:
                continue
            start, end, regions = self.region_groups[index]
            local = missing[(indices == index) & (missing < end)] - start
            if local.size:
                for region in regions:
                    needed.setdefault(region.file, []).append(
                        region.pages(local).ravel()
                    )
        for file, spans in needed.items():
            pages = spans[0] if len(spans) == 1 else np.concatenate(spans)
            seen = np.frombuffer(file.seen, dtype=np.uint8)
            unseen = pages[seen[pages] == 0]
            if not unseen.size:
                continue
            for page in np.unique(unseen).tolist():
                offset = page * mmap.PAGESIZE
                try:
                    file.mapping.madvise(
                        mmap.MADV_WILLNEED,
                        offset,
                        min(mmap.PAGESIZE, len(file.mapping) - offset),
                    )
                except (AttributeError, OSError):
                    pass

    def gather(self, region: _MappedRows, rows: np.ndarray) -> np.ndarray:
        seen = np.frombuffer(region.file.seen, dtype=np.uint8)
        assert region.view is not None
        if self.small:
            copied = region.view[rows]
            seen[region.pages(rows)] = 1
            return copied
        unique, inverse = np.unique(rows, return_inverse=True)
        pages = region.pages(unique)
        warm = seen[pages].all(axis=1)
        copied = np.empty((unique.size, region.shape[1]), dtype=region.dtype)
        copied[warm] = region.view[unique[warm]]
        if not warm.all():
            cold, _, runs = plan_row_runs(
                unique[~warm], region.offset, region.row_bytes
            )
            packed = np.empty((cold.size, region.row_bytes), dtype=np.uint8)
            if self.pool is None:
                self.pool = ThreadPoolExecutor(
                    max_workers=self.io_threads, thread_name_prefix="ple-io"
                )
            group_size = (len(runs) + self.io_threads - 1) // self.io_threads
            futures = []
            try:
                for start in range(0, len(runs), group_size):
                    futures.append(
                        self.pool.submit(
                            read_row_runs,
                            region.file.fd,
                            cold,
                            region.row_bytes,
                            runs[start : start + group_size],
                            out=packed,
                        )
                    )
                for future in futures:
                    future.result()
            finally:
                # Drain even failed/partially submitted batches before close.
                wait(futures)
            copied[~warm] = packed.view(region.dtype)
        seen[pages] = 1
        return copied[inverse]

    def close(self) -> None:
        if os.getpid() != self.pid:
            return
        with self.lock:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
                self.pool = None
            for _, _, regions in self.region_groups:
                for region in regions:
                    region.view = None
            self.region_groups.clear()
            self.region_starts = np.empty(0, dtype=np.int64)
            for file in self.files.values():
                try:
                    file.mapping.close()
                finally:
                    os.close(file.fd)
            self.files.clear()


def __getattr__(name: str) -> Any:
    if name != "ParallelPleReader":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    class ParallelPleReader(QuantizedMMapNGramEmbedding):
        """Reuse mlx-vlm's cache, accounting and dequantization unchanged."""

        @classmethod
        def adopt(
            cls, embedding: QuantizedMMapNGramEmbedding, *, io_threads: int
        ) -> ParallelPleReader:
            if (
                isinstance(io_threads, bool)
                or not isinstance(io_threads, int)
                or not 1 <= io_threads <= 256
            ):
                raise ValueError("io_threads must be a positive integer at most 256")
            if isinstance(embedding, cls):
                return embedding
            reader = cls.__new__(cls)
            reader.__dict__.update(embedding.__dict__)
            reader._original_shards = embedding._shards
            reader._original_interleaved = embedding._interleaved
            state = _ReaderState(io_threads)
            reader._io_state = state
            reader._finalizer = weakref.finalize(reader, state.close)
            try:
                if embedding._interleaved is not None:
                    reader._interleaved = state.wrap(
                        embedding._interleaved, 0, embedding.row_count
                    )
                else:
                    reader._shards = [
                        (
                            start,
                            end,
                            {
                                name: state.wrap(array, start, end)
                                for name, array in arrays.items()
                            },
                        )
                        for start, end, arrays in embedding._shards
                    ]
            except BaseException:
                reader.close()
                raise
            return reader

        def _forget_io(self) -> None:
            self._shards = self._original_shards
            self._interleaved = self._original_interleaved
            self._io_state = None

        def _read_rows(self, row_ids: np.ndarray) -> tuple[np.ndarray, ...]:
            state = self._io_state
            if state is None:
                return super()._read_rows(row_ids)
            if os.getpid() != state.pid:
                # Never acquire inherited locks, shut down a pool, or close its FDs.
                self._finalizer.detach()
                self._forget_io()
                return super()._read_rows(row_ids)
            with state.lock:
                ids = np.asarray(row_ids, dtype=np.int64)
                if self._io_state is not None and ids.ndim == 1:
                    missing = ids if ids.size <= SMALL_GATHER_ROWS else np.unique(ids)
                    if self._cache:
                        missing = np.asarray(
                            [row for row in missing if row not in self._cache],
                            dtype=np.int64,
                        )
                    state.prepare(missing)
                return super()._read_rows(ids)

        def close(self) -> None:
            state = self._io_state
            if state is None:
                return
            if os.getpid() != state.pid:
                self._finalizer.detach()
                self._forget_io()
                return
            with state.lock:
                self._forget_io()
            self._finalizer()

    globals()[name] = ParallelPleReader
    return ParallelPleReader


def install_parallel_ple_readers(model: Any, *, io_threads: int) -> int:
    """Replace quantized mmap tables in an MLX module tree, including views."""
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    if not isinstance(model, nn.Module):
        return 0
    reader_type = globals().get("ParallelPleReader") or __getattr__("ParallelPleReader")
    count = 0
    for module in model.modules():
        embedding = getattr(module, "ngram_embedding", None)
        if isinstance(embedding, QuantizedMMapNGramEmbedding) and not isinstance(
            embedding, reader_type
        ):
            module.ngram_embedding = reader_type.adopt(embedding, io_threads=io_threads)
            count += 1
    return count
