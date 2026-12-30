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

# Preserve the existing cache counter buckets independently of I/O policy.
DECODE_COUNTER_ROWS = 64
# Bound warm-gather overhead to eight syscalls per mapping per minute.
RESIDENCY_PROBE_INTERVAL = 60.0
RESIDENCY_PROBE_PAGES = 8
RowRun = tuple[int, int, int, int]
logger = logging.getLogger(__name__)


class _RowCache:
    """Bounded packed rows with vectorized, set-associative LRU replacement."""

    def __init__(self, budget_bytes: int, row_bytes: int, ways: int = 8) -> None:
        self.row_bytes = row_bytes
        self.capacity_rows = budget_bytes // (row_bytes + 16) // ways * ways
        sets = self.capacity_rows // ways
        self.data = np.empty((sets, ways, row_bytes), dtype=np.uint8)
        self.tags = np.full((sets, ways), -1, dtype=np.int64)
        self.stamps = np.zeros((sets, ways), dtype=np.uint64)
        self.lock = Lock()
        self.clock = 0
        self.counters = dict.fromkeys(
            (
                "decode_hits",
                "decode_misses",
                "prefill_hits",
                "prefill_misses",
                "inserts",
                "evictions",
            ),
            0,
        )

    def _set_indices(self, ids: np.ndarray) -> np.ndarray:
        # SplitMix64's finalizer mixes high bits too, including strided row IDs.
        hashed = ids.astype(np.uint64)
        hashed ^= hashed >> 30
        hashed *= np.uint64(0xBF58476D1CE4E5B9)
        hashed ^= hashed >> 27
        hashed *= np.uint64(0x94D049BB133111EB)
        hashed ^= hashed >> 31
        return (hashed % len(self.tags)).astype(np.intp)

    def _probe(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sets = self._set_indices(ids)
        return sets, (self.tags[sets] == ids[:, None]) & (ids[:, None] >= 0)

    def contains(self, ids: np.ndarray) -> np.ndarray:
        with self.lock:
            if not self.capacity_rows:
                return np.zeros(ids.size, dtype=bool)
            return self._probe(ids)[1].any(axis=1)

    def lookup(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a mask and packed hits in input order; count requested rows."""
        with self.lock:
            if not self.capacity_rows:
                return np.zeros(ids.size, dtype=bool), np.empty(
                    (0, self.row_bytes), dtype=np.uint8
                )
            sets, matches = self._probe(ids)
            hits = matches.any(axis=1)
            slots = sets[hits], matches[hits].argmax(axis=1)
            # Preserve input recency even when a hit occurs more than once.
            np.maximum.at(self.stamps, slots, self.clock + np.flatnonzero(hits) + 1)
            self.clock += ids.size
            small = (
                ids.size <= DECODE_COUNTER_ROWS
                or np.unique(ids).size <= DECODE_COUNTER_ROWS
            )
            kind = "decode" if small else "prefill"
            hit_count = int(hits.sum())
            self.counters[f"{kind}_hits"] += hit_count
            self.counters[f"{kind}_misses"] += ids.size - hit_count
            return hits, self.data[slots]

    def insert(self, ids: np.ndarray, packed: np.ndarray) -> None:
        with self.lock:
            if not self.capacity_rows or not ids.size:
                return
            sets, matches = self._probe(ids)
            missing = np.flatnonzero(~matches.any(axis=1) & (ids >= 0))
            # One new row per set avoids conflicting tag/data writes in a batch.
            sets, first = np.unique(sets[missing], return_index=True)
            selected = missing[first]
            slots = sets, self.stamps[sets].argmin(axis=1)
            self.counters["evictions"] += int((self.tags[slots] != -1).sum())
            self.counters["inserts"] += selected.size
            self.clock += 1
            self.data[slots] = packed[selected]
            self.tags[slots] = ids[selected]
            self.stamps[slots] = self.clock

    def stats(self) -> dict[str, int]:
        with self.lock:
            return self.counters | {
                "resident_rows": self.counters["inserts"] - self.counters["evictions"],
                "capacity_rows": self.capacity_rows,
                "row_bytes": self.row_bytes,
                "footprint_bytes": self.capacity_rows * (self.row_bytes + 16),
            }


def _pack_rows(columns: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.concatenate(
        [np.ascontiguousarray(column).view(np.uint8) for column in columns], axis=1
    )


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
        if state.use_mmap:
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
        # Mapped fault handling shares cores with command encoding and
        # driver submissions, unlike the blocking pread path.
        self.mmap_workers = min(io_threads, max(1, (os.cpu_count() or 2) // 2))
        self.lock = Lock()
        self.pool: ThreadPoolExecutor | None = None
        self.prefetch_enabled = prefetch
        self.prefetch_lock = Lock()
        self.prefetch_pool: ThreadPoolExecutor | None = None
        self.stages: list[_StagedRows] = []
        self.proposed: _StagedRows | None = None
        self.closed = False
        self.files: dict[str, _MappedFile] = {}
        self.region_groups: list[tuple[int, int, list[_MappedRows]]] = []
        self.region_starts = np.empty(0, dtype=np.int64)
        self.native_reader: Any = None
        self.max_row_bytes = 0
        self.use_mmap = True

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
        # Separate weight, scale and bias mappings contribute to one row.
        width = sum(r.row_bytes for r in self.region_groups[index][2])
        self.max_row_bytes = max(self.max_row_bytes, width)
        return region

    def fits_mmap_read(self, count: int) -> bool:
        """Avoid dispatching worker jobs for a page or less of packed output."""
        return count * self.max_row_bytes <= mmap.PAGESIZE

    def prepare(self, missing: np.ndarray) -> None:
        self.use_mmap = self.fits_mmap_read(missing.size)
        if not self.use_mmap or not missing.size:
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
            self._advise(file, pages)

    @staticmethod
    def _advise(file: _MappedFile, pages: np.ndarray) -> None:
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

    def bind_native_reader(self) -> None:
        # NumPy holds buffer exports for the lifetime of the native reader.
        # Use the same mapping and page bitmap as the large pread path.
        if self.io_threads <= 1 or not self.region_groups or sys.platform != "darwin":
            return
        from vllm_metal.metal import _load_native_module
        from vllm_metal.metal.build import output_path

        if not output_path().is_file():
            return
        reader_type = getattr(_load_native_module(), "MappedPLEReader", None)
        if reader_type is None:
            return

        def column(region: _MappedRows) -> tuple[np.ndarray, np.ndarray, int]:
            rows = np.frombuffer(
                region.file.mapping,
                dtype=np.uint8,
                offset=region.offset,
                count=region.shape[0] * region.row_bytes,
            ).reshape(region.shape[0], region.row_bytes)
            seen = np.frombuffer(region.file.seen, dtype=np.uint8)
            return rows, seen, region.offset

        self.native_reader = reader_type(
            [
                (start, [column(r) for r in regions])
                for start, _, regions in self.region_groups
            ]
        )

        logger.info(
            "PLE parallel mmap gather active with up to %d workers", self.io_threads
        )

    def read_mapped_rows(
        self, ids: np.ndarray, *, stage: _StagedRows | None = None
    ) -> tuple[np.ndarray, ...]:
        """Resolve each packed miss once, including pages crossing a boundary."""
        if self.native_reader is not None:
            # A new admission can invalidate the staged prompt. Treat bulk
            # synchronous misses like predicted ones. The native reader checks
            # residency before issuing any page hints.
            read = self.native_reader.read
            if self.fits_mmap_read(ids.size) or (stage and stage.verification):
                workers = self.io_threads
            else:
                workers = self.mmap_workers
                read = getattr(self.native_reader, "read_initial", read)
            # The staged lookup and the native copy share one frozen miss list.
            pending = stage.pending if stage is not None else None
            raw = pending.result() if pending is not None else read(ids, workers)
            return tuple(
                np.frombuffer(buf, dtype=region.dtype).reshape(
                    ids.size, region.shape[1]
                )
                for buf, region in zip(raw, self.region_groups[0][2], strict=True)
            )
        indices = np.searchsorted(self.region_starts, ids, side="right") - 1
        sources = []
        needed: dict[_MappedFile, list[int]] = {}
        for index, row in zip(indices.tolist(), ids.tolist(), strict=True):
            start, end, regions = self.region_groups[index]
            if not start <= row < end:
                raise IndexError("n-gram row outside mmap table")
            local = row - start
            sources.append((regions, local))
            for region in regions:
                offset = region.offset + local * region.row_bytes
                first = offset // mmap.PAGESIZE
                last = (offset + region.row_bytes - 1) // mmap.PAGESIZE
                pages = needed.setdefault(region.file, [])
                pages.append(first)
                if last != first:
                    pages.append(last)
        touched = {
            file: np.asarray(spans, dtype=np.int64) for file, spans in needed.items()
        }
        for file, indices in touched.items():
            self._advise(file, indices)
        output = tuple(
            np.empty((ids.size, region.shape[1]), dtype=region.dtype)
            for region in sources[0][0]
        )
        for i, (regions, local) in enumerate(sources):
            for column, region in zip(output, regions, strict=True):
                assert region.view is not None
                column[i] = region.view[local]
        for file, indices in touched.items():
            np.frombuffer(file.seen, dtype=np.uint8)[indices] = 1
        return output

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
            self.proposed = None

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
            self.native_reader = None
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
    prompt: bool = False
    verification: bool = False
    initial: bool = False
    future: Future[tuple[np.ndarray, ...] | None] = field(init=False)
    lookup: tuple[np.ndarray, np.ndarray] | None = None
    pending: Any = None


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
            row_cache_bytes: int = 0,
        ) -> ParallelPleReader:
            if isinstance(embedding, cls):
                return embedding
            reader = cls.__new__(cls)
            reader.__dict__.update(embedding.__dict__)
            reader._original_storage = embedding._shards, embedding._interleaved
            state = _ReaderState(io_threads, prefetch)
            reader._io_state = state
            reader._finalizer = weakref.finalize(reader, state.close)
            reader._row_cache = None
            reader._row_cache_layout = []
            reader._row_cache_next_log = 0.0
            reader._row_cache_last_stats = None
            try:
                if row_cache_bytes or embedding._interleaved is not None:
                    # Empty base reads expose the exact layout without any I/O.
                    columns = QuantizedMMapNGramEmbedding._read_rows(
                        reader, np.empty(0, dtype=np.int64)
                    )
                    offset = 0
                    for column in columns:
                        end = offset + column.shape[1] * column.dtype.itemsize
                        reader._row_cache_layout.append(
                            (slice(offset, end), column.dtype)
                        )
                        offset = end
                    if row_cache_bytes:
                        cache = _RowCache(row_cache_bytes, offset)
                        if cache.capacity_rows:
                            reader._row_cache = cache
                if embedding._interleaved is not None:
                    reader._interleaved = state.wrap(
                        embedding._interleaved, 0, embedding.row_count
                    )
                else:
                    reader._shards = []
                    for start, end, arrays in embedding._shards:
                        wrapped = {
                            name: state.wrap(arrays[name], start, end)
                            for name in reader._tensor_names
                        }
                        reader._shards.append((start, end, wrapped))
                if not reader.cache_rows:
                    state.bind_native_reader()
            except BaseException:
                reader.close()
                raise
            return reader

        def _forget_io(self) -> None:
            self._shards, self._interleaved = self._original_storage
            self._io_state = None
            self._row_cache = None

        def _log_row_cache(self, *, force: bool = False) -> None:
            cache = self._row_cache
            if cache is None:
                return
            now = time.monotonic()
            if not force and now < self._row_cache_next_log:
                return
            stats = cache.stats()
            if not force and stats == self._row_cache_last_stats:
                return
            self._row_cache_next_log = now + 10.0
            self._row_cache_last_stats = stats
            logger.info(
                "PLE row cache: capacity=%d rows (%.1f MiB, %d B/row) resident=%d "
                "decode hit=%d miss=%d (%.1f%%) prefill hit=%d miss=%d (%.1f%%) "
                "inserts=%d evictions=%d",
                stats["capacity_rows"],
                stats["footprint_bytes"] / 2**20,
                stats["row_bytes"],
                stats["resident_rows"],
                stats["decode_hits"],
                stats["decode_misses"],
                100
                * stats["decode_hits"]
                / max(1, stats["decode_hits"] + stats["decode_misses"]),
                stats["prefill_hits"],
                stats["prefill_misses"],
                100
                * stats["prefill_hits"]
                / max(1, stats["prefill_hits"] + stats["prefill_misses"]),
                stats["inserts"],
                stats["evictions"],
            )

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
                if stage.prompt:
                    # This runs on the prefetch worker. Never consume another
                    # stage or wait for the prefetch lock during shutdown.
                    return reader._gather_cached(stage.ids, stage=stage)
                if stage.initial:
                    return reader._read_rows_sync(stage.ids, stage=stage)
                return ParallelPleReader._read_rows_sync(reader, stage.ids)
            return None

        def prefetch_initial(self, row_ids: np.ndarray) -> None:
            self.prefetch(row_ids, prompt=True, initial=True)

        def prefetch_prompt(self, row_ids: np.ndarray) -> None:
            self.prefetch(row_ids, prompt=True)

        def stage_proposal(self, row_ids: np.ndarray) -> None:
            """Start one read-only gather while the scheduler binds the actual tree."""
            state = self._io_state
            cache = self._row_cache
            if (
                not self.prefetch_enabled
                or cache is None
                or self.cache_rows
                or state.prefetch_pool is None
                or not hasattr(state.native_reader, "submit")
            ):
                return
            ids = np.unique(row_ids)
            if not ids.size or ids[0] < 0 or ids[-1] >= self.row_count:
                return
            with state.prefetch_lock:
                if state.closed or state.stages:
                    return
                stage = _StagedRows(ids, prompt=True, verification=True)
                stage.lookup = cache.lookup(ids)
                missing = ids[~stage.lookup[0]]
                if missing.size:
                    stage.pending = state.native_reader.submit(
                        missing, state.io_threads
                    )
                state.proposed = stage

        def prefetch_verification(self, row_ids: np.ndarray) -> None:
            state = self._io_state
            if self.prefetch_enabled and state.proposed is not None:
                if np.array_equal(state.proposed.ids, np.unique(row_ids)):
                    return
                state.proposed = None
            self.prefetch(row_ids, verification=True)

        def prefetch(
            self,
            row_ids: np.ndarray,
            *,
            prompt: bool = False,
            verification: bool = False,
            initial: bool = False,
        ) -> None:
            state = self._io_state
            if state is not None and os.getpid() != state.pid:
                self.close()
                return
            if not self.prefetch_enabled:
                return
            ids = np.unique(np.asarray(row_ids, dtype=np.int64))
            cache = self._row_cache
            prompt = (
                (prompt or verification)
                and cache is not None
                and bool(ids.size)
                and ids[0] >= 0
                and ids[-1] < self.row_count
            )
            if cache is not None and not prompt:
                ids = ids[~cache.contains(ids)]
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
                stage = _StagedRows(ids, prompt, verification, initial)
                # Cancelled work items must not retain large batches or keep the
                # reader alive until its finalizer runs on the worker itself.
                stage.future = state.prefetch_pool.submit(
                    self._prefetch_rows, weakref.proxy(self), weakref.ref(stage)
                )
                state.stages.append(stage)

        def tree_embeddings(self, hashes):
            """Read mapped verification rows in request order, including duplicates.

            Small speculative reads are short-lived. Avoid sorting, cache
            insertion and a device gather on the scheduler handoff.
            """
            started = time.perf_counter()
            state = self._io_state
            if (
                state is None
                or state.native_reader is None
                or self.quantization["mode"] != "affine"
                or self.cache_rows
                or os.getpid() != state.pid
                or state.closed
            ):
                return self(hashes)
            import mlx.core as mx

            ids = np.ascontiguousarray(hashes.reshape(-1), np.int64)
            if not ids.size or ids.min() < 0 or ids.max() >= self.row_count:
                return self(hashes)
            w, s, b = self._read_rows_sync(ids)
            if s.dtype != np.uint16 or b.dtype != np.uint16:
                return self(hashes)
            values = mx.dequantize(
                mx.array(w, mx.uint32),
                mx.array(s, mx.uint16).view(mx.bfloat16),
                mx.array(b, mx.uint16).view(mx.bfloat16),
                group_size=self._group_size,
                bits=self._bits,
            ).reshape(*hashes.shape, self.row_width)
            self._rows += ids.size
            self._lookups += 1
            self._elapsed += time.perf_counter() - started
            return values

        def _read_rows_sync(
            self, row_ids: np.ndarray, *, stage: _StagedRows | None = None
        ) -> tuple[np.ndarray, ...]:
            state = self._io_state
            if state is None or os.getpid() != state.pid:
                self.close()
                return QuantizedMMapNGramEmbedding._read_rows(self, row_ids)
            with state.lock:
                ids = np.asarray(row_ids, dtype=np.int64)
                if self._io_state is not None and ids.ndim == 1:
                    # Private interleaved reads retain NumPy negative indexing.
                    # The public embedding API validates IDs before dispatch.
                    if self._interleaved is not None and ids.size and ids.min() < 0:
                        return QuantizedMMapNGramEmbedding._read_rows(self, ids)
                    # The row cache and prefetch paths already removed hits.
                    # Keep mlx-vlm's ordered LRU intact.
                    if (
                        ids.size
                        and not self.cache_rows
                        and (
                            state.native_reader is not None
                            or state.fits_mmap_read(ids.size)
                        )
                    ):
                        columns = state.read_mapped_rows(ids, stage=stage)
                        self._misses += ids.size
                        self._bytes += sum(c.nbytes for c in columns)
                        if self._interleaved is not None:
                            return self._unpack_rows(columns[0])
                        return columns
                    missing = ids if state.fits_mmap_read(ids.size) else np.unique(ids)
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
            cache = self._row_cache
            if cache is None or ids.min() < 0 or ids.max() >= self.row_count:
                return self._read_rows_uncached(ids)
            if state.proposed is not None:
                candidate, state.proposed = state.proposed, None
                # The embedding supplies sorted unique IDs. Request order may
                # change, but a clipped or replaced tree cannot consume stale rows.
                if np.array_equal(candidate.ids, ids):
                    return self._gather_cached(ids, stage=candidate)
            if state.stages and state.stages[0].prompt:
                with state.prefetch_lock:
                    staged = (
                        state.stages.pop(0)
                        if state.stages and state.stages[0].prompt
                        else None
                    )
                if staged is not None:
                    if np.array_equal(staged.ids, ids):
                        try:
                            result = staged.future.result()
                            if result is not None:
                                return result
                        except Exception:
                            logger.debug("PLE staged prompt failed", exc_info=True)
                    else:
                        staged.future.cancel()
            return self._gather_cached(ids)

        def _gather_cached(self, ids, *, stage: _StagedRows | None = None):
            cache = self._row_cache
            snapshot = stage.lookup if stage is not None else None
            hits, packed_hits = snapshot if snapshot is not None else cache.lookup(ids)
            # Even an all-hit gather discards unused stages, without waiting.
            missing = ids[~hits]
            if stage is not None:
                columns = (
                    self._read_rows_sync(missing, stage=stage) if missing.size else ()
                )
            else:
                columns = self._read_rows_uncached(missing)
            packed = packed_hits
            if missing.size:
                packed_misses = _pack_rows(columns)
                if stage is not None and missing.size == ids.size:
                    # Nothing to merge: the caller can consume the columns now.
                    # The packed copy has independent storage. Fill the L1 on
                    # the same single worker before the next staged read.
                    state = self._io_state
                    if not state.closed:
                        try:
                            state.prefetch_pool.submit(
                                cache.insert, missing, packed_misses
                            )
                        except RuntimeError:
                            if not state.closed:
                                raise
                    return columns
                cache.insert(missing, packed_misses)
                if missing.size == ids.size:
                    self._log_row_cache()
                    return columns
                packed = np.empty((ids.size, cache.row_bytes), dtype=np.uint8)
                packed[hits] = packed_hits
                packed[~hits] = packed_misses
            self._log_row_cache()
            return self._unpack_rows(packed)

        def _unpack_rows(self, packed):
            """The interleaved file and packed host cache share column order."""
            return tuple(
                np.ascontiguousarray(packed[:, span]).view(dtype)
                for span, dtype in self._row_cache_layout
            )

        def _read_rows_uncached(self, ids: np.ndarray) -> tuple[np.ndarray, ...]:
            state = self._io_state
            with state.prefetch_lock:
                stages, state.stages = state.stages, []
            if not stages and ids.size:
                return self._read_rows_sync(ids)
            # A full match is already in lookup order. Consume the worker's
            # owned arrays directly, without building a second gather map.
            if len(stages) == 1 and np.array_equal(stages[0].ids, ids):
                try:
                    columns = stages[0].future.result()
                except Exception:
                    logger.debug(
                        "PLE prefetch failed; reading synchronously", exc_info=True
                    )
                    return self._read_rows_sync(ids)
                if columns is not None:
                    with state.lock:
                        self._hits += ids.size
                    return columns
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
                return self._read_rows_sync(ids) if ids.size else ()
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
            self._log_row_cache(force=True)
            with state.lock:
                self._forget_io()
            self._finalizer()

    globals()[name] = ParallelPleReader
    return ParallelPleReader


def install_parallel_ple_readers(
    model: Any, *, io_threads: int, prefetch: bool = True, row_cache_bytes: int = 0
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
                embedding,
                io_threads=io_threads,
                prefetch=prefetch,
                row_cache_bytes=row_cache_bytes,
            )
            count += 1
    return count
