# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned K/V, compressed index keys and raw key tails for QSA."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import groupby

import mlx.core as mx
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_metal.attention.caches.qsa_batch import QSAPageBatch, prefix_pages
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.metal import get_ops


@lru_cache(maxsize=32)
def _decode_ids(ids: tuple[int, ...]) -> mx.array:
    """Reuse immutable scheduler indices across layers, never cache page contents."""
    return mx.array(ids, dtype=mx.int32)


@lru_cache(maxsize=32)
def _decode_pages(
    table: tuple[int, ...], capacity: int
) -> tuple[int, int, mx.array] | None:
    first, stop = min(table), max(table) + 1
    if first < 0 or stop > capacity:
        return None
    return first, stop, mx.array([p - first for p in table], dtype=mx.int32)


@lru_cache(maxsize=8)
def _page_offsets(table: tuple[int, ...], page_size: int) -> mx.array:
    return mx.array(
        [(page - i) * page_size for i, page in enumerate(table)], dtype=mx.int32
    )


@mx.compile
def _block_slots(blocks: mx.array, offsets: mx.array, lanes: mx.array) -> mx.array:
    return (blocks * lanes.size + offsets + lanes).reshape(-1)


def _indexer_names(layer_name: str) -> tuple[str, str]:
    return (
        f"{layer_name}.indexer.raw_key_cache",
        f"{layer_name}.indexer.compressed_key_cache",
    )


@dataclass(slots=True)
class QSAMRoPE:
    """Request-local QSA positions for one scheduler admission."""

    positions: mx.array | None
    delta: int
    ratio: int
    # Only the group spanning prefill and decode can start inside the image.
    prompt_tail: tuple[int, mx.array] | None = None

    def prefill_chunk(self, start: int, end: int) -> tuple[mx.array, mx.array]:
        """Select newly completed groups by physical offset, even on replay."""
        positions = self.positions
        if positions is None:
            raise RuntimeError("QSA prefill positions already released")
        if not 0 <= start < end <= positions.shape[-1]:
            raise ValueError(
                f"Invalid QSA prefill range [{start}, {end}) for {positions.shape[-1]} positions"
            )
        first = start - start % self.ratio
        stop = end - end % self.ratio
        if end == positions.shape[-1]:
            self.finish_prefill(end)
        return positions[..., start:end], positions[..., first : stop : self.ratio]

    def finish_prefill(self, end: int) -> None:
        """Keep the unfinished group's anchor when switching to decode."""
        if self.positions is None:
            return
        if not 0 < end <= self.positions.shape[-1]:
            raise ValueError(f"Invalid QSA prompt end {end}")
        stop = end - end % self.ratio
        if stop < end:
            self.prompt_tail = (
                stop,
                mx.contiguous(self.positions[..., stop : stop + 1]),
            )
        self.positions = None

    def decode_groups(self, start: int, end: int) -> mx.array | None:
        """Only a group starting before decode needs a saved grid position."""
        first = start - start % self.ratio
        stop = end - end % self.ratio
        if first == stop:
            return None
        anchor = None
        if self.prompt_tail is not None and self.prompt_tail[0] == first:
            anchor = self.prompt_tail[1]
            first += self.ratio
            if first == stop:
                return anchor
        starts = mx.arange(first, stop, self.ratio, dtype=mx.int32) + self.delta
        groups = mx.broadcast_to(starts[None, None], (3, 1, starts.size))
        if anchor is not None:
            groups = mx.concatenate([anchor, groups], axis=-1)
        return groups


@dataclass(frozen=True, slots=True)
class QSAIndexerConfig:
    head_dim: int
    compress_ratio: int

    def cache_specs(
        self, name: str, kv_spec: KVCacheSpec, *, pack_index: bool
    ) -> dict[str, KVCacheSpec]:
        if not isinstance(kv_spec, FullAttentionSpec) or isinstance(
            kv_spec, MLAAttentionSpec
        ):
            raise ValueError("QSA requires a full-attention K/V cache")
        if (
            kv_spec.state_content_bytes is not None
            or kv_spec.kv_quant_mode != KVQuantMode.NONE
        ):
            raise NotImplementedError("Paged QSA requires an unquantized K/V cache")
        ratio = self.compress_ratio
        if self.head_dim < 1 or ratio < 1 or kv_spec.block_size % ratio:
            raise ValueError("QSA requires a whole number of index groups per KV page")
        raw_name, compressed_name = _indexer_names(name)
        compressed = MLAAttentionSpec(
            block_size=kv_spec.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=kv_spec.dtype,
            tokens_per_state=ratio,
            cache_role=SparseCacheRole.INDEXER,
        )
        # Expose the real index size so vLLM's page unification can grow
        # its logical block. MLA needs an exact divisor of the hybrid page.
        if not pack_index or kv_spec.page_size_bytes % compressed.page_size_bytes:
            compressed = replace(compressed, page_size_padded=kv_spec.page_size_bytes)
        # A raw ring must retain exactly one compression group.
        return {
            raw_name: CircularBufferSpec(
                block_size=ratio,
                num_kv_heads=1,
                head_size=self.head_dim,
                head_size_v=0,
                dtype=kv_spec.dtype,
                page_size_padded=kv_spec.page_size_bytes,
            ),
            compressed_name: compressed,
        }


def pack_index_layers(specs: dict[str, KVCacheSpec], *, reserved: int) -> None:
    """Use separate heads in a padded MLA page for independent layer keys.

    The owner keeps the original token block, hash and lifetime. Keep the
    leading history shards intact, including their unused padding.
    """
    names = sorted(
        name for name in specs if name.endswith(".indexer.compressed_key_cache")
    )
    pending = names[reserved:]
    if len(pending) < 2:
        return
    spec = specs[pending[0]]
    if (
        not isinstance(spec, MLAAttentionSpec)
        or not spec.page_size_padded
        or any(specs[name] != spec for name in pending)
    ):
        return
    capacity = spec.page_size_bytes // spec.real_page_size_bytes
    if capacity < 2:
        return
    for start in range(0, len(pending), capacity):
        group = pending[start : start + capacity]
        specs[group[0]] = replace(spec, num_kv_heads=len(group))
        for name in group[1:]:
            del specs[name]


def _index_views(storage: KVCacheStorage, names: list[str], ordinals: dict[str, int]):
    views = {}
    ordered = sorted(names)
    start = 0
    while start < len(ordered):
        owner = ordered[start]
        heads = storage.specs[owner].num_kv_heads
        for head, name in enumerate(ordered[start : start + heads]):
            views[name] = QSAPageView(storage, owner, ordinals[owner], head=head)
        start += heads
    return views


class QSAPageView:
    """Read and write addressed rows of a single upstream cache view."""

    def __init__(
        self, storage: KVCacheStorage, name: str, group_index: int, *, head: int = 0
    ):
        spec = storage.specs[name]
        tensor = storage.tensors[name].transpose(1, 2)
        if isinstance(spec, MLAAttentionSpec):
            # vLLM copies whole blocks. Give each layer consecutive keys
            # within the block rather than an interleaved index stride.
            blocks, rows, heads, dim = tensor.shape
            if heads > 1:
                tensor = tensor.view(blocks, heads, rows, dim)[:, head]
            else:
                tensor = tensor.squeeze(2)
        elif isinstance(spec, CircularBufferSpec):
            tensor = tensor.squeeze(2)
        self._views = storage.views([tensor])
        self._rows_per_page = tensor.shape[1]
        self.group_index = group_index

    def resident_bank(self) -> mx.array:
        """Alias all currently bound pages, preserving global block IDs."""
        return self._views[0]

    def read_bank(self, first: int, stop: int) -> mx.array:
        """Alias physical pages after prior writes to the shared cache."""
        return self._views.block_range(0, first, stop)

    @property
    def layout(self):
        _, shape, strides, _, dtype = self._views.descriptors[0]
        return shape, strides, dtype

    def supports_vector_loads(self, width: int) -> bool:
        """Check alignment of the view and every physical K/V row."""
        _, _, strides, offset, _ = self._views.descriptors[0]
        return (
            strides[-1] == 1
            and (offset | strides[0] | strides[1] | strides[2]) % width == 0
        )

    def decode_view(
        self, table: list[int], end: int
    ) -> tuple[mx.array, mx.array] | None:
        """Alias the live packed K/V span with aligned four-element loads."""
        _, shape, strides, _, dtype = self._views.descriptors[0]
        if (
            len(shape) != 4
            or dtype not in (mx.bfloat16, mx.float16)
            or not self.supports_vector_loads(4)
            or strides[2] < shape[3]
            or strides[1] < shape[2] * strides[2]
            or strides[0] < shape[1] * strides[1]
        ):
            return None
        count = (end + self._rows_per_page - 1) // self._rows_per_page
        if not 0 < count <= len(table):
            return None
        pages = tuple(table if count == len(table) else table[:count])
        span = _decode_pages(pages, shape[0])
        if span is None:
            return None
        first, stop, ids = span
        return self.read_bank(first, stop), ids

    def index_prefix_view(
        self, table: list[int], length: int, *, single_decode: bool = False
    ) -> tuple[mx.array, mx.array, int, int] | None:
        _, shape, strides, _, dtype = self._views.descriptors[0]
        if (
            len(shape) != 3
            or shape[-1] != 128
            or strides[-1] != 1
            or dtype != mx.bfloat16
        ):
            return None
        pages_needed = (length + self._rows_per_page - 1) // self._rows_per_page
        pages = table[:pages_needed]
        if not pages or len(pages) != pages_needed:
            return None
        if single_decode:
            span = _decode_pages(tuple(pages), shape[0])
            if span is None:
                return None
            first, stop, ids = span
            return self.read_bank(first, stop), ids, strides[0], strides[1]
        first, last = min(pages), max(pages)
        if first < 0 or last >= shape[0]:
            return None
        keys = self._views.block_range(0, first, last + 1)
        ids = mx.array([p - first for p in pages], dtype=mx.int32)
        return keys, ids, strides[0], strides[1]

    def index_batch_prefix_view(
        self, batch: QSAPageBatch | None
    ) -> tuple[mx.array, mx.array, int, int] | None:
        """Bind the page bank after any compressed-key scatters for this step."""
        shape, strides, dtype = self.layout
        if (
            batch is None
            or not batch.pages.size
            or len(shape) != 3
            or shape[-1] != 128
            or strides[-1] != 1
            or dtype != mx.bfloat16
        ):
            return None
        pages = batch.pages
        first, last = int(pages.min()), int(pages.max())
        return (
            self.read_bank(first, last + 1),
            mx.array(pages - first, dtype=mx.int32),
            strides[0],
            strides[1],
        )

    def batch_pages(
        self,
        tables: list[list[int]],
        lengths: list[int],
        *,
        writing: list[int] | None = None,
    ) -> QSAPageBatch | None:
        return prefix_pages(tables, lengths, self.layout[0], writing=writing)

    def _slot_ids(self, table: list[int], positions: mx.array) -> mx.array:
        page_size = self._rows_per_page
        pages = mx.array(table, dtype=mx.int32)
        return pages[positions // page_size] * page_size + positions % page_size

    def _decode_slots(self, table: list[int], start: int, count: int) -> mx.array:
        return _decode_ids(self.decode_slot_ids(table, start, count))

    def decode_slot_ids(
        self, table: list[int], start: int, count: int
    ) -> tuple[int, ...]:
        size = self._rows_per_page
        page, offset = divmod(start, size)
        if offset + count > size:
            # A verify window can cross into a nonadjacent physical page.
            return tuple(
                table[i // size] * size + i % size for i in range(start, start + count)
            )
        first = table[page] * size + offset
        return tuple(range(first, first + count))

    def write(
        self,
        table: list[int],
        start: int,
        rows: mx.array,
        *,
        single_decode: bool = False,
    ) -> None:
        if rows.shape[0] == 0:
            return
        if single_decode and rows.shape[0] <= 3:
            slots = self._decode_slots(table, start, rows.shape[0])
        else:
            positions = mx.arange(start, start + rows.shape[0], dtype=mx.int32)
            slots = self._slot_ids(table, positions)
        self._scatter(slots, rows)

    def write_batch(self, batch: QSAPageBatch, rows: mx.array) -> None:
        """Scatter one new row per writing request, in batch order."""
        self.write_slots(batch.write_slots, rows)

    def write_slots(self, slots: tuple[int, ...], rows: mx.array) -> None:
        """Scatter request-major rows into distinct scheduler-owned slots."""
        if len(slots) != rows.shape[0] or len(set(slots)) != len(slots):
            raise ValueError("QSA writes need one unique destination per row")
        self._scatter(_decode_ids(slots), rows)

    def _scatter(self, slots: mx.array, rows: mx.array) -> None:
        pool = self._views[0]
        if rows.dtype != pool.dtype:
            rows = rows.astype(pool.dtype)
        self._views[0] = get_ops().gdn_state_scatter(pool, rows, slots, paged=True)

    def read(self, table: list[int], positions: mx.array) -> mx.array:
        return self._views.gather_rows(0, self._slot_ids(table, positions), paged=True)

    def read_batch(self, batch: QSAPageBatch, positions: mx.array) -> mx.array:
        """Translate request-local [B, L] tokens and gather just those KV rows."""
        size = self._rows_per_page
        ids = mx.take_along_axis(mx.array(batch.pages), positions // size, axis=1)
        # Flattening a strided page bank can materialize the entire KV pool.
        return self._views[0][ids, positions % size]

    def read_pages(self, ids: mx.array) -> mx.array:
        return self._views.gather_rows(0, ids)

    def read_decode_blocks(
        self, table: list[int], blocks: mx.array, ratio: int, end: int
    ) -> mx.array:
        """Expand in argpartition order, translating each complete block once."""
        # QSA requires whole compression groups per page. The unfinished
        # group also fits in one page, and follows all selected groups.
        page_size = self._rows_per_page
        blocks = blocks.reshape(-1, 1)
        offsets = _page_offsets(tuple(table), page_size)[blocks // (page_size // ratio)]
        slots = _block_slots(blocks, offsets, _decode_ids(tuple(range(ratio))))
        if tail := end % ratio:
            slots = mx.concatenate([slots, self._decode_slots(table, end - tail, tail)])
        return self._views.gather_rows(0, slots, paged=True)

    def read_prefix(
        self, table: list[int], length: int, *, single_decode: bool = False
    ) -> mx.array:
        # Gather request pages before flattening, so padding in the shared
        # storage does not materialize a copy of the entire cache allocation.
        pages_needed = (length + self._rows_per_page - 1) // self._rows_per_page
        ids = table[:pages_needed]
        page_ids = (
            _decode_ids(tuple(ids)) if single_decode else mx.array(ids, dtype=mx.int32)
        )
        pages = self.read_pages(page_ids)
        return pages.reshape(pages.shape[0] * pages.shape[1], *pages.shape[2:])[:length]


@dataclass(frozen=True, slots=True)
class QSARawVerifyTail:
    row: int
    view: QSAPageView
    table: list[int]
    raw_keys: mx.array
    previous_tail_length: int
    ratio: int
    compact_tail: bool = False

    def accepted_rows(self, count: int) -> mx.array:
        end = self.previous_tail_length + count
        if not self.previous_tail_length < end <= self.raw_keys.shape[0]:
            raise ValueError("Committed QSA rows must be within the verify span")
        start = end - end % self.ratio
        return self.raw_keys[start:end]

    def commit(self, count: int) -> None:
        self.view.write(
            self.table, 0, self.accepted_rows(count), single_decode=self.compact_tail
        )


@lru_cache(maxsize=128)
def _pair_indices(lengths: tuple[int, ...], counts: tuple[int, ...]):
    """Rows of the accepted depth and their offsets within raw-key pages."""
    src, dst = [], []
    for i, (length, count) in enumerate(zip(lengths, counts, strict=True)):
        if count not in (1, 2):
            raise ValueError("Committed QSA rows must be within the verify pair")
        end = (length + count) % 4
        start = (2 * i + count - 1) * 3
        src.extend(range(start, start + end))
        dst.extend((i, j) for j in range(end))
    return tuple(src), tuple(dst)


@dataclass(frozen=True, slots=True)
class QSAPairTails:
    """Three raw slots per query, already in post-compression order."""

    view: QSAPageView
    pages: tuple[int, ...]
    lengths: tuple[int, ...]
    raw_keys: mx.array

    def commit(self, counts: list[int]) -> None:
        src, dst = _pair_indices(self.lengths, tuple(counts))
        if not src:
            return
        slots = tuple(self.pages[i] * 4 + j for i, j in dst)
        picked = mx.take(self.raw_keys.reshape(-1, 128), _decode_ids(src), axis=0)
        self.view.write_slots(slots, picked)


def commit_verify_tails(
    tails: Sequence[QSARawVerifyTail | QSAPairTails], counts: list[int]
) -> None:
    """Use one scatter per layer over distinct, accepted raw ring rows."""
    if any(isinstance(t, QSAPairTails) for t in tails):
        rest = []
        for t in tails:
            if isinstance(t, QSAPairTails):
                t.commit(counts)
            else:
                rest.append(t)
        if not rest:
            return
        tails = rest
    if len(counts) == 1 or len(tails) < 2:
        for tail in tails:
            tail.commit(counts[tail.row])
        return
    for view, group in groupby(tails, key=lambda t: t.view):
        pieces = []
        slots = []
        for tail in group:
            rows = tail.accepted_rows(counts[tail.row])
            if rows.shape[0]:
                slots.extend(view.decode_slot_ids(tail.table, 0, rows.shape[0]))
                pieces.append(rows)
        if pieces:
            view.write_slots(
                tuple(slots),
                mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0],
            )


@dataclass(frozen=True, slots=True)
class QSAPagedLayerCache:
    kv: QSAPageView
    raw_keys: QSAPageView
    compressed_keys: QSAPageView
    verify_tails: list[QSARawVerifyTail | QSAPairTails] = field(default_factory=list)


class QSAPagedCache:
    def __init__(self, storage: KVCacheStorage, names: list[str]):
        layer_names = [(name, *_indexer_names(name)) for name in names]
        owners = {name for layer in layer_names for name in layer}
        groups = storage.config.kv_cache_groups
        self.scheduler_groups = tuple(
            i
            for i, group in enumerate(groups)
            if owners.intersection(group.layer_names)
        )
        ordinals = {
            name: ordinal
            for ordinal, group in enumerate(self.scheduler_groups)
            for name in groups[group].layer_names
        }
        self.slotless_groups = frozenset(
            ordinals[raw_name] for _, raw_name, _ in layer_names
        )
        self.verify_tails: list[QSARawVerifyTail | QSAPairTails] = []
        index_views = _index_views(storage, [c for _, _, c in layer_names], ordinals)
        self.layers = tuple(
            QSAPagedLayerCache(
                kv=QSAPageView(storage, kv, ordinals[kv]),
                raw_keys=QSAPageView(storage, raw, ordinals[raw]),
                compressed_keys=index_views[compressed],
                verify_tails=self.verify_tails,
            )
            for kv, raw, compressed in layer_names
        )
        self.num_blocks = storage.config.num_blocks
