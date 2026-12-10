# SPDX-License-Identifier: Apache-2.0
"""Parallel PLE row I/O; MLX imports are deferred until reader installation."""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import time
import weakref
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from threading import Lock
from typing import Any

import numpy as np

SMALL_GATHER_ROWS = 64
# Bound warm-gather overhead to eight syscalls per mapping per minute.
RESIDENCY_PROBE_INTERVAL = 60.0
RESIDENCY_PROBE_PAGES = 8
RowRun = tuple[int, int, int, int]
logger = logging.getLogger(__name__)


def _load_mincore() -> Any:
    try:
        if sys.platform not in {"darwin", "linux"}:
            return None
        mincore = ctypes.CDLL(None).mincore
        mincore.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        mincore.restype = ctypes.c_int
        return mincore
    except Exception:
        return None


_MINCORE = _load_mincore()


def _pages_resident(address: int, pages: np.ndarray) -> bool:
    """Disable optional probing on any libc error; never change row reads."""
    global _MINCORE
    if _MINCORE is None:
        return True
    try:
        vec = (ctypes.c_ubyte * 1)()
        for page in pages:
            if _MINCORE(address + int(page) * mmap.PAGESIZE, mmap.PAGESIZE, vec):
                _MINCORE = None
                return True
            if not vec[0] & 1:
                return False
    except Exception:
        _MINCORE = None
    return True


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
    offsets = base_offset + unique[starts] * row_bytes
    lengths = (unique[stops - 1] - unique[starts] + 1) * row_bytes
    runs = list(
        zip(*(a.tolist() for a in (starts, stops, offsets, lengths)), strict=True)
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
        parts = []
        while length:
            part = os.pread(fd, length, offset)
            if not part:
                raise EOFError("Truncated PLE row read")
            parts.append(part)
            offset += len(part)
            length -= len(part)
        block = np.frombuffer(b"".join(parts), dtype=np.uint8).reshape(-1, row_bytes)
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
        # Keep only the address, so no exported buffer prevents close().
        self.address = np.frombuffer(self.mapping, dtype=np.uint8, count=1).ctypes.data
        self.next_probe = 0.0
        self.rearm_count = 0
        with suppress(AttributeError, OSError):
            self.mapping.madvise(mmap.MADV_RANDOM)

    def rearm_if_evicted(self, pages: np.ndarray) -> None:
        if _MINCORE is None:
            return
        now = time.monotonic()
        if now < self.next_probe:
            return
        seen = np.frombuffer(self.seen, dtype=np.uint8)
        if not seen[pages].all():
            return
        self.next_probe = now + RESIDENCY_PROBE_INTERVAL
        pages = pages.ravel()
        samples = np.linspace(
            0, pages.size - 1, min(pages.size, RESIDENCY_PROBE_PAGES), dtype=int
        )
        if not _pages_resident(self.address, np.unique(pages[samples])):
            seen[:] = 0
            self.rearm_count += 1
            logger.info("PLE re-armed: fd=%d, count=%d", self.fd, self.rearm_count)


class _MappedRows:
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
        state = self.state
        seen = np.frombuffer(self.file.seen, dtype=np.uint8)
        assert self.view is not None
        if state.small:
            copied = self.view[rows]
            seen[self.pages(rows)] = 1
            return copied
        unique, inverse = np.unique(rows, return_inverse=True)
        pages = self.pages(unique)
        self.file.rearm_if_evicted(pages)
        warm = seen[pages].all(axis=1)
        copied = np.empty((unique.size, self.shape[1]), dtype=self.dtype)
        copied[warm] = self.view[unique[warm]]
        if not warm.all():
            cold, _, runs = plan_row_runs(unique[~warm], self.offset, self.row_bytes)
            packed = np.empty((cold.size, self.row_bytes), dtype=np.uint8)
            if state.pool is None:
                state.pool = ThreadPoolExecutor(
                    max_workers=state.io_threads, thread_name_prefix="ple-io"
                )
            read = partial(
                read_row_runs, self.file.fd, cold, self.row_bytes, out=packed
            )
            group_size = (len(runs) + state.io_threads - 1) // state.io_threads
            futures = []
            try:
                for start in range(0, len(runs), group_size):
                    futures.append(
                        state.pool.submit(read, runs[start : start + group_size])
                    )
                for future in futures:
                    future.result()
            finally:
                # Drain even failed/partially submitted batches before close.
                wait(futures)
            copied[~warm] = packed.view(self.dtype)
        seen[pages] = 1
        return copied[inverse]


class _ReaderState:
    def __init__(self, io_threads: int, prefetch: bool = True) -> None:
        self.pid = os.getpid()
        self.io_threads = io_threads
        self.lock = Lock()
        self.pool: ThreadPoolExecutor | None = None
        self.prefetch_enabled = prefetch
        self.prefetch_lock = Lock()
        self.prefetch_pool: ThreadPoolExecutor | None = None
        self.stages: list[_StagedRows] = []
        self.closed = False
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
            file.rearm_if_evicted(pages)
            unseen = pages[seen[pages] == 0]
            for page in np.unique(unseen).tolist():
                offset = page * mmap.PAGESIZE
                with suppress(AttributeError, OSError):
                    file.mapping.madvise(
                        mmap.MADV_WILLNEED,
                        offset,
                        min(mmap.PAGESIZE, len(file.mapping) - offset),
                    )

    def close_prefetch(self) -> None:
        # Workers only acquire lock, never prefetch_lock.
        with self.prefetch_lock:
            self.closed = True
            for stage in self.stages:
                stage.future.cancel()
            if self.prefetch_pool is not None:
                self.prefetch_pool.shutdown(wait=True, cancel_futures=True)
                self.prefetch_pool = None
            self.stages.clear()

    def close(self) -> None:
        if os.getpid() != self.pid:
            return
        self.close_prefetch()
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


@dataclass
class _StagedRows:
    ids: np.ndarray
    future: Future[tuple[np.ndarray, ...] | None] = field(init=False)


def __getattr__(name: str) -> Any:
    if name != "ParallelPleReader":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    class ParallelPleReader(QuantizedMMapNGramEmbedding):
        """Stage packed rows while retaining mlx-vlm's reads and dequantization."""

        @classmethod
        def adopt(
            cls,
            embedding: QuantizedMMapNGramEmbedding,
            *,
            io_threads: int,
            prefetch: bool = True,
        ) -> ParallelPleReader:
            if isinstance(embedding, cls):
                return embedding
            reader = cls.__new__(cls)
            reader.__dict__.update(embedding.__dict__)
            reader._original_storage = embedding._shards, embedding._interleaved
            state = _ReaderState(io_threads, prefetch)
            reader._io_state = state
            reader._finalizer = weakref.finalize(reader, state.close)
            try:
                if embedding._interleaved is not None:
                    reader._interleaved = state.wrap(
                        embedding._interleaved, 0, embedding.row_count
                    )
                else:
                    reader._shards = []
                    for start, end, arrays in embedding._shards:
                        wrapped = {
                            name: state.wrap(array, start, end)
                            for name, array in arrays.items()
                        }
                        reader._shards.append((start, end, wrapped))
            except BaseException:
                reader.close()
                raise
            return reader

        def _forget_io(self) -> None:
            self._shards, self._interleaved = self._original_storage
            self._io_state = None

        @property
        def prefetch_enabled(self) -> bool:
            state = self._io_state
            return (
                state is not None
                and os.getpid() == state.pid
                and state.prefetch_enabled
                and not state.closed
            )

        @staticmethod
        def _prefetch_rows(
            reader: ParallelPleReader,
            stage_ref: weakref.ReferenceType[_StagedRows],
        ) -> tuple[np.ndarray, ...] | None:
            stage = stage_ref()
            if stage is not None:
                return ParallelPleReader._read_rows_sync(reader, stage.ids)
            return None

        def prefetch(self, row_ids: np.ndarray) -> None:
            state = self._io_state
            if state is not None and os.getpid() != state.pid:
                self.close()
                return
            if not self.prefetch_enabled:
                return
            ids = np.unique(np.asarray(row_ids, dtype=np.int64))
            if not ids.size:
                return
            with state.prefetch_lock:
                if state.closed:
                    return
                if state.prefetch_pool is None:
                    state.prefetch_pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="ple-prefetch"
                    )
                while len(state.stages) >= 2:
                    # Keep a running read available to overlapping lookups;
                    # evict the oldest completed or still-queued batch.
                    for index, old in enumerate(state.stages):
                        if old.future.cancel() or old.future.done():
                            state.stages.pop(index)
                            break
                stage = _StagedRows(ids)
                # Cancelled work items must not retain large batches or keep the
                # reader alive until its finalizer runs on the worker itself.
                stage.future = state.prefetch_pool.submit(
                    self._prefetch_rows, weakref.proxy(self), weakref.ref(stage)
                )
                state.stages.append(stage)

        def _read_rows_sync(self, row_ids: np.ndarray) -> tuple[np.ndarray, ...]:
            state = self._io_state
            if state is None or os.getpid() != state.pid:
                self.close()
                return QuantizedMMapNGramEmbedding._read_rows(self, row_ids)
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
                return QuantizedMMapNGramEmbedding._read_rows(self, ids)

        def _read_rows(self, row_ids: np.ndarray) -> tuple[np.ndarray, ...]:
            state = self._io_state
            if state is None or os.getpid() != state.pid:
                return self._read_rows_sync(row_ids)
            ids = np.asarray(row_ids, dtype=np.int64)
            if ids.ndim != 1 or not ids.size:
                return self._read_rows_sync(ids)
            with state.prefetch_lock:
                stages, state.stages = state.stages, []
            if not stages:
                return self._read_rows_sync(ids)
            found = np.zeros(ids.size, dtype=bool)
            result = None
            for stage in stages:
                positions = np.searchsorted(stage.ids, ids)
                positions = np.minimum(positions, stage.ids.size - 1)
                hits = (stage.ids[positions] == ids) & ~found
                if not hits.any():
                    stage.future.cancel()
                    continue
                # Neither lock may be held while a worker needs state.lock.
                try:
                    columns = stage.future.result()
                except Exception:
                    logger.debug(
                        "PLE prefetch failed; reading synchronously", exc_info=True
                    )
                    continue
                assert columns is not None
                if result is None:
                    result = tuple(
                        np.empty((ids.size, column.shape[1]), dtype=column.dtype)
                        for column in columns
                    )
                for out, column in zip(result, columns, strict=True):
                    out[hits] = column[positions[hits]]
                found |= hits
            if result is None:
                return self._read_rows_sync(ids)
            with state.lock:
                self._hits += int(found.sum())
            if not found.all():
                columns = self._read_rows_sync(ids[~found])
                for out, column in zip(result, columns, strict=True):
                    out[~found] = column
            return result

        def close(self) -> None:
            state = self._io_state
            if state is None:
                return
            if os.getpid() != state.pid:
                # Never acquire inherited locks or release parent I/O resources.
                self._finalizer.detach()
                state.stages = []
                self._forget_io()
                return
            state.close_prefetch()
            with state.lock:
                self._forget_io()
            self._finalizer()

    globals()[name] = ParallelPleReader
    return ParallelPleReader


def install_parallel_ple_readers(
    model: Any, *, io_threads: int, prefetch: bool = True
) -> int:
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
            module.ngram_embedding = reader_type.adopt(
                embedding, io_threads=io_threads, prefetch=prefetch
            )
            count += 1
    return count
