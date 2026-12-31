# SPDX-License-Identifier: Apache-2.0
"""Execute vLLM's physical cache layout on MLX; Torch is used only at init."""

from __future__ import annotations

import mmap
from bisect import bisect_right
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING

import mlx.core as mx
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_metal.tensor_bridge import (
    TORCH_TO_MLX_DTYPE,
    torch_to_mlx,
)

_INT32_MAX = 2**31 - 1
if TYPE_CHECKING:
    from vllm_metal.metal._paged_ops import KVCacheResidency

logger = init_logger(__name__)


def gather_cache_rows(cache: mx.array, ids: mx.array, block_stride: int) -> mx.array:
    """Read rows from ``(blocks, rows_per_block, ...)``; stride is in elements."""
    # MLX selects offset width from logical size, which misses wide pool strides
    # (#1081). Slice before flattening so each gather's offsets fit in 32 bits.
    blocks_per_take = max(_INT32_MAX // block_stride, 1)
    row_shape = cache.shape[2:]
    if cache.shape[0] <= blocks_per_take:
        return cache.reshape(-1, *row_shape)[ids]

    rows = None
    for first in range(0, cache.shape[0], blocks_per_take):
        part = cache[first : first + blocks_per_take].reshape(-1, *row_shape)
        local = ids - first * cache.shape[1]
        inside = (local >= 0) & (local < part.shape[0])
        taken = mx.take(part, mx.where(inside, local, 0), axis=0)
        mask = inside.reshape(-1, *([1] * len(row_shape)))
        rows = taken if rows is None else mx.where(mask, taken, rows)
    assert rows is not None
    return rows


def allocate_kv_cache_lazily(
    config: KVCacheConfig,
    layout: KVCacheLayout,
) -> dict[str, torch.Tensor]:
    """Allocate the KV backing store without committing its pages.

    ``vllm.v1.worker.utils.allocate_kv_cache`` fills the whole backing buffer
    with zeros (``torch.zeros``). Metal runs on unified memory, so that memset
    writes every page of a multi-GB pool and the entire pool becomes resident
    from the first step — even though a serving run only ever touches the
    blocks it actually allocates (a 16 GB Mac serving a 0.6B model pays ~5 GB
    of RSS for a pool that is ~90% unused). After import, Metal can also make
    the full pool resident even when the CPU zero fill was skipped.

    The zero fill is only load-bearing where vLLM says it is:
    ``KVCacheConfig.needs_kv_cache_zeroing`` marks Mamba state (read before it
    is written) and mixed-precision caches (a block reinterpreted under another
    precision would decode stale bytes as NaN/Inf). Uniform-precision attention
    caches skip per-block zeroing upstream, and their kernels mask every slot
    past the sequence length, so unwritten memory never reaches an output. Keep
    vLLM's zero-filled allocation verbatim in that case.

    Otherwise vLLM's ``allocate`` callback replaces the filled backing buffer
    with an uninitialized one, so the allocation and its layer views stay
    entirely upstream; ``tests/attention/test_lazy_kv_allocation.py`` pins that
    layout.
    """
    if config.needs_kv_cache_zeroing:
        return allocate_kv_cache(config, torch.device("cpu"), layout)
    return allocate_kv_cache(
        config,
        torch.device("cpu"),
        layout,
        allocate=lambda size: torch.empty(size, dtype=torch.int8, device="cpu"),
    )


class CacheViews(Sequence[mx.array]):
    """Layer views following the latest native write to their shared backing."""

    def __init__(self, storage: KVCacheStorage, tensors: Sequence[torch.Tensor]):
        self.storage = storage
        self.descriptors = []
        for t in tensors:
            byte_offset = t.storage_offset() * t.element_size()
            region = bisect_right(storage.region_offsets, byte_offset) - 1
            self.descriptors.append(
                (
                    region,
                    tuple(t.shape),
                    tuple(t.stride()),
                    (byte_offset - storage.region_offsets[region]) // t.element_size(),
                    TORCH_TO_MLX_DTYPE[t.dtype],
                )
            )

    def __len__(self) -> int:
        return len(self.descriptors)

    def shape(self, index: int) -> tuple[int, ...]:
        """Read immutable layout metadata without creating a live buffer alias."""
        return self.descriptors[index][1]

    def backing(self, index: int) -> mx.array:
        """Current buffer identity for validating speculative reads across rebinds."""
        return self.storage.buffers[self.descriptors[index][0]]

    def __getitem__(self, index: int) -> mx.array:
        return self._view(index)

    def block_range(self, index: int, start: int, stop: int) -> mx.array:
        """Alias the specified physical pages without materializing an MLX slice."""
        return self._view(index, (start, stop))

    def _view(self, index: int, bounds: tuple[int, int] | None = None) -> mx.array:
        from vllm_metal.metal import get_ops

        region, shape, strides, offset, dtype = self.descriptors[index]
        rows = self.storage.buffers[region].shape[0]
        if rows < shape[0]:
            shape = (rows, *shape[1:])
        if bounds is not None:
            start, stop = bounds
            if not 0 <= start < stop <= shape[0]:
                raise ValueError("Page range is outside the cache view")
            offset += start * strides[0]
            shape = (stop - start, *shape[1:])
        return get_ops().as_strided(
            self.storage.buffers[region].view(dtype), shape, strides, offset
        )

    def __setitem__(self, index: int, value: mx.array) -> None:
        # Native writes alias their input. Track the write on its region so
        # sibling views, including aliases with a different dtype, see it.
        region = self.descriptors[index][0]
        self.storage.buffers[region] = mx.depends(self.storage.buffers[region], [value])

    def gather_rows(
        self,
        index: int,
        ids: mx.array,
        *,
        paged: bool = False,
        width: int | None = None,
    ) -> mx.array:
        """Read selected rows, optionally just a prefix of the last dimension."""
        _, _, strides, _, _ = self.descriptors[index]
        rows = self[index]
        # Direct CacheViews retain the physical span in data_size(). MLX
        # 0.32.5 uses it to choose 64-bit offsets (ml-explore/mlx#4724).
        # Avoid slicing or reshaping the source before this gather.
        if not paged and width is None:
            return rows[ids]
        if width is not None:
            rows = rows[..., :width]
        return gather_cache_rows(rows if paged else rows[:, None], ids, strides[0])


class KVCacheStorage:
    """Consume vLLM's resolved cache layout and scheduler-owned block IDs."""

    def __init__(
        self, config: KVCacheConfig, *, residency: tuple[int, int] | None = None
    ):
        self._residency: KVCacheResidency | None
        self.buffers: list[mx.array]
        self.resident_blocks = config.num_blocks
        self._mapping = None
        self.growth_blocks = 0
        if residency and config.kv_cache_tensors:
            initial_bytes, growth_bytes = residency
            stride = config.kv_cache_tensors[0].block_stride
            if (
                stride
                and not stride % mmap.PAGESIZE
                and all(
                    t.block_stride == stride
                    and not t.offset
                    and t.size == config.num_blocks * stride
                    and (len(t.layers) == 1 or not t.layer_stride)
                    for t in config.kv_cache_tensors
                )
            ):
                self.resident_blocks = min(
                    config.num_blocks, -(-initial_bytes // stride)
                )
                self.growth_blocks = max(1, -(-growth_bytes // stride))
        self.initial_blocks = self.resident_blocks
        self._high_water = self.initial_blocks
        self.elastic = self.initial_blocks < config.num_blocks
        self.config = config
        self.specs = {
            name: (
                group.kv_cache_spec.kv_cache_specs[name]
                if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
                else group.kv_cache_spec
            )
            for group in config.kv_cache_groups
            for name in group.layer_names
        }
        self._growth_limit = 0
        self._prepared: tuple[int, mx.array] | None = None
        self._bind()

    def _bind(self) -> None:
        config = self.config
        layout = KVCacheLayout[config.kv_cache_layout]
        if self.elastic:
            # Anonymous VM supplies initial zeros. Keep stable host aliases for
            # SSD transfers and change only the no-copy Metal view.
            self.tensors = allocate_kv_cache(
                config, torch.device("cpu"), layout, allocate=self._reserve
            )
        else:
            self.tensors = allocate_kv_cache_lazily(config, layout)
        first = next(iter(self.tensors.values()))
        self._backing = first.untyped_storage()
        self._raw = torch.empty(0, dtype=torch.uint8).set_(self._backing)
        self.nbytes = self._backing.nbytes()
        # Metal advertises LBNHC: each distinct layer address starts a compact
        # region. Import views of those regions from vLLM's one allocation, so
        # the full cache need not fit in a single Metal buffer.
        self.region_offsets = sorted(
            {
                tensor.offset + i * tensor.layer_stride
                for tensor in config.kv_cache_tensors
                for i in range(len(tensor.layers))
            }
        )
        self._wrap_buffers()
        # CoW/zeroing cover physical bytes exactly once. Layer-outer layouts
        # place a logical block in disjoint regions of this one allocation.
        regions = {}
        for tensor in config.kv_cache_tensors:
            for i, name in enumerate(tensor.layers):
                offset = tensor.offset + i * tensor.layer_stride
                size = self.specs[name].page_size_bytes
                regions[(offset, tensor.block_stride, size)] = torch.as_strided(
                    self._raw,
                    (config.num_blocks, size),
                    (tensor.block_stride, 1),
                    offset,
                )
        self.pages = CacheViews(self, list(regions.values()))

    def _reserve(self, size: int) -> torch.Tensor:
        self._mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
        return torch.frombuffer(self._mapping, dtype=torch.int8)

    def _growth_view(self, blocks: int) -> mx.array:
        stride = self.nbytes // self.config.num_blocks
        return torch_to_mlx(self._raw[: blocks * stride].view(blocks, stride))

    def prepare_growth(self, blocks: int) -> None:
        """Stage a fresh tail without publishing it to scheduled page views."""
        if (
            not self.elastic
            or self.released
            or self._prepared is not None
            or self.resident_blocks < self._high_water
            or not self.resident_blocks < blocks <= self.config.num_blocks
        ):
            return
        # Registration covers the tail, but Metal sees two overlapping
        # full-prefix buffers until the next growth is published. Keep
        # room for the current step's reusable workspace. Under pressure
        # let ensure_resident grow synchronously when the page is needed.
        limit = int(mx.device_info().get("max_recommended_working_set_size", 0))
        if limit:
            view_bytes = blocks * (self.nbytes // self.config.num_blocks)
            if mx.get_active_memory() + mx.get_cache_memory() + view_bytes > limit:
                return
        assert self._residency is not None
        buffer = self._growth_view(blocks)
        self._residency.extend(buffer, True)
        self._prepared = blocks, buffer

    def ensure_resident(self, blocks: int, *, pending: int = 0) -> None:
        if blocks > self.resident_blocks:
            if blocks > self.config.num_blocks:
                raise ValueError("KV page outside allocated storage")
            # A staged prefix pays for part of the same growth window.
            # Finish that window on the next miss instead of stacking
            # another full allowance on top of the prepared pages.
            limit = self._growth_limit
            if blocks + pending > limit:
                limit = min(
                    self.config.num_blocks,
                    blocks + max(self.growth_blocks, pending),
                )
            if self._prepared and blocks <= self._prepared[0]:
                self.resize_residency(self._prepared[0])
                self._growth_limit = limit
            else:
                self.resize_residency(limit)

    def resize_residency(self, blocks: int) -> None:
        if not self.elastic or blocks == self.resident_blocks:
            return
        if not self.initial_blocks <= blocks <= self.config.num_blocks:
            raise ValueError("KV residency outside allocated storage")
        assert self._residency is not None
        self._growth_limit = 0
        mx.eval(*self.buffers)
        mx.synchronize()
        if self._prepared:
            self._residency.finish_growth()
            ready, buffer = self._prepared
            self._prepared = None
            self._resize_mapping(ready)
            self.buffers = [buffer]
            if blocks == ready:
                return
        if blocks > self.resident_blocks:
            self._resize_mapping(blocks)
            buffer = self._growth_view(blocks)
            self._residency.extend(buffer, False)
            self.buffers = [buffer]
            return
        self.buffers = []
        self._residency = None
        self._resize_mapping(blocks)
        self._wrap_buffers()

    def _resize_mapping(self, blocks: int) -> None:
        assert self._mapping is not None
        stride = self.nbytes // self.config.num_blocks
        old, new = self.resident_blocks * stride, blocks * stride
        if new < old:
            self._mapping.madvise(mmap.MADV_FREE_REUSABLE, new, old - new)
        elif new > old:
            # FREE_REUSABLE can leave old contents intact. Restore the
            # zero-filled allocation contract only for recycled ranges.
            recycled = min(self._high_water * stride, new)
            if recycled > old:
                self._mapping.madvise(mmap.MADV_FREE_REUSE, old, recycled - old)
                if self.config.needs_kv_cache_zeroing:
                    self._raw[old:recycled].zero_()
            self._high_water = max(self._high_water, blocks)
        self.resident_blocks = blocks

    def _wrap_buffers(self) -> None:
        from vllm_metal.metal import get_ops

        size = (
            self.nbytes // self.config.num_blocks * self.resident_blocks
            if self.elastic
            else self.nbytes
        )
        ends = [*self.region_offsets[1:], size]
        buffers = [
            torch_to_mlx(self._raw[start:end].view(self.resident_blocks, -1))
            for start, end in zip(self.region_offsets, ends, strict=True)
        ]
        self._residency = get_ops().KVCacheResidency(buffers)
        self.buffers = buffers
        if self._residency.allocation_count:
            logger.info(
                "Requested Metal residency for %d KV cache regions (%.2f GiB)",
                self._residency.allocation_count,
                size / 2**30,
            )
        else:
            logger.warning(
                "Using shared KV cache buffers without explicit Metal residency (%s)",
                self._residency.creation_error or "no residency set available",
            )

    @property
    def released(self) -> bool:
        return not self.buffers

    def release(self) -> None:
        """Free the backing memory in place. Its contents are discarded.

        The tensors keep their identity, so views registered elsewhere (the KV
        offload connector's) see the memory ``reallocate`` brings back. No MLX
        array built from ``buffers`` may outlive this call: the pages go back
        to the OS even while such an array still points at them.
        """
        self._growth_limit = 0
        self.buffers = []
        mx.synchronize()
        self._residency = None
        if self._prepared:
            # The native owner joined its job above. Discard the staged
            # pages as well, even if the anticipated request was cancelled.
            self._resize_mapping(self._prepared[0])
            self._prepared = None
        if self.elastic:
            self._resize_mapping(0)
        else:
            self._backing.resize_(0)

    def reallocate(self) -> None:
        """Bring the backing memory back with the layout vLLM scheduled against."""
        if self.elastic:
            self._resize_mapping(self.initial_blocks)
            self._wrap_buffers()
            return
        self._backing.resize_(self.nbytes)
        if self.config.needs_kv_cache_zeroing:
            self._raw.zero_()
        self._wrap_buffers()

    def depend(self, arrays: Sequence[mx.array]) -> None:
        if arrays:
            self.buffers = mx.depends(self.buffers, list(arrays))

    def views(self, tensors: Sequence[torch.Tensor]) -> CacheViews:
        return CacheViews(self, tensors)

    def host_page_rows(self, index: int) -> torch.Tensor:
        """A stable tensor view whose storage follows the KV allocation across sleep."""
        region, shape, strides, offset, dtype = self.pages.descriptors[index]
        if dtype != mx.uint8:
            raise ValueError("host page transfer requires byte views")
        return torch.as_strided(
            self._raw, shape, strides, self.region_offsets[region] + offset
        )

    def padding_views(self, widths: dict[str, int]) -> CacheViews:
        """Bind auxiliary rows in the tail of each selected physical page."""
        offsets = {
            name: (tensor.offset + i * tensor.layer_stride, tensor.block_stride)
            for tensor in self.config.kv_cache_tensors
            for i, name in enumerate(tensor.layers)
        }
        rows = []
        for name, width in widths.items():
            spec = self.specs[name]
            if width < 1 or width > spec.page_size_bytes - spec.real_page_size_bytes:
                raise ValueError(f"Invalid auxiliary page width for {name}")
            offset, stride = offsets[name]
            rows.append(
                torch.as_strided(
                    self._raw,
                    (self.config.num_blocks, width),
                    (stride, 1),
                    offset + spec.real_page_size_bytes,
                )
            )
        return self.views(rows)

    def state_views(self, names: Sequence[str]) -> list[CacheViews]:
        states = []
        for name in names:
            spec = self.specs[name]
            binding = SimpleNamespace(
                get_state_shape=lambda spec=spec: spec.shapes,
                get_state_dtype=lambda spec=spec: spec.dtypes,
                state_alignment=spec.state_alignment,
            )
            MambaBase.bind_kv_cache(binding, self.tensors[name])
            states.append(binding.kv_cache)
        return [self.views(component) for component in zip(*states, strict=True)]

    def copy_blocks(self, pairs: Sequence[tuple[int, int]]) -> None:
        if not pairs:
            return
        from vllm_metal.metal import get_ops

        src, dst = zip(*pairs, strict=True)
        src_ids, dst_ids = mx.array(src, dtype=mx.int32), mx.array(dst, dtype=mx.int32)
        # Snapshot all sources before any destination writes, including cycles.
        sources = [page[src_ids] for page in self.pages]
        self.depend(sources)
        for i, rows in enumerate(sources):
            self.pages[i] = get_ops().gdn_state_scatter(self.pages[i], rows, dst_ids)

    def zero_blocks(self, ids: Sequence[int]) -> None:
        if not ids:
            return
        from vllm_metal.metal import get_ops

        ids = sorted(set(ids))
        indices = mx.array(ids, dtype=mx.int32)
        for i, page in enumerate(self.pages):
            self.pages[i] = get_ops().gdn_state_scatter(page, page, indices, zero=True)

    def scatter_rows(
        self,
        rows: Sequence[mx.array],
        block_ids: Sequence[int],
        page_indices: Sequence[int] | None = None,
    ) -> None:
        """Scatter one row array per selected page, defaulting to all pages.

        An MLX index-assign on a page view would never reach the backing
        buffer, so use the native scatter as in ``copy_blocks``.
        """
        if page_indices is None:
            page_indices = range(len(self.pages))
        if len(rows) != len(page_indices):
            raise ValueError(
                f"scatter_rows takes one row array per page: got {len(rows)} "
                f"for {len(page_indices)} pages"
            )
        if not rows:
            return
        from vllm_metal.metal import get_ops

        dst = mx.array(block_ids, dtype=mx.int32)
        for i, page_rows in zip(page_indices, rows, strict=True):
            self.pages[i] = get_ops().gdn_state_scatter(self.pages[i], page_rows, dst)
