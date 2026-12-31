# SPDX-License-Identifier: Apache-2.0
"""OffloadingWorker moving KV chunks between ``KVCacheStorage`` and the host pool.

For single-page hybrid staging, verified file reads target the shared
allocation after zeroing and CoW. Resident stores go directly through the
filesystem tier. Regular stores retain the upstream worker contract.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait

import mlx.core as mx
import numpy as np
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.v1.kv_offload import block_io
from vllm_metal.v1.kv_offload.fs_tier import HybridPageLayout
from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion

logger = init_logger(__name__)

# Caps the transient one gather or scatter holds.
_SLICE_BYTES = 256 << 20
_READ_THREADS = 4


def _gather_host_rows(
    host: np.ndarray, chunks: np.ndarray, subs: np.ndarray, page_bytes: int
) -> np.ndarray:
    width = host.shape[2]
    if width == page_bytes:
        return host[chunks, subs]

    # Indexing the packed rows as a batch would allocate another full prefix
    # buffer. Copy each prefix directly into the scatter input instead.
    rows = np.empty((len(chunks), page_bytes), dtype=np.uint8)
    for row, chunk, sub in zip(rows[:, :width], chunks, subs, strict=True):
        row[:] = host[chunk, sub]
    rows[:, width:] = 0
    return rows


class MetalKVOffloadWorker(OffloadingWorker):
    """Moves KV chunks between the MLX-backed KV storage and the host pool."""

    def __init__(
        self,
        storage: KVCacheStorage,
        kv_caches: CanonicalKVCaches,
        *,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        region: MetalSharedOffloadRegion,
        kv_bytes_per_chunk: int,
        stream_pages: bool = False,
        before_gather: Callable[[Sequence[int]], None] | None = None,
        page_layout: HybridPageLayout | None = None,
    ) -> None:
        if region.num_chunks != num_cpu_chunks:
            raise ValueError(
                f"region has {region.num_chunks} chunks, expected {num_cpu_chunks}"
            )
        self.storage = storage
        # The caches upstream resolves this worker's device pointers against.
        self.kv_caches = kv_caches
        self._before_gather = before_gather
        self.blocks_per_chunk = blocks_per_chunk
        self.num_cpu_chunks = num_cpu_chunks
        self.region: MetalSharedOffloadRegion | None = region
        self._finished: list[TransferResult] = []
        self._reads = (
            ThreadPoolExecutor(
                max_workers=_READ_THREADS, thread_name_prefix="metal-kv-read"
            )
            if stream_pages
            else None
        )
        if stream_pages:
            region.bind_rows(storage.host_page_rows(0))
        self._sub_slots = np.arange(blocks_per_chunk)
        self._num_gpu_blocks = int(storage.config.num_blocks)

        # The pool lives in the shared region so the disk tier reads the same
        # bytes. Each page takes its slice of every row, in page order.
        self._host: list[np.ndarray] = []
        for page in storage.pages:
            page_bytes = int(page.shape[1])
            view = region.create_next_worker_view(page_bytes * blocks_per_chunk)
            host = (
                view.numpy()
                .view(np.uint8)
                .reshape(num_cpu_chunks, blocks_per_chunk, page_bytes)
            )
            # A silent numpy copy would hide stores from the disk tier.
            if host.ctypes.data != view.data_ptr():
                raise RuntimeError("host pool view is not zero-copy")
            self._host.append(host)

        page_sizes = [host.shape[2] for host in self._host]
        self._group_hosts: list[dict[int, np.ndarray]] = []
        if page_layout is not None:
            # DevicePointers and group_data_refs follow the selected group order.
            group_ids = [str(i) for i in get_offloading_group_ids(storage.config)]
            valid = page_layout["valid_bytes"]
            if page_layout["page_bytes"] != page_sizes:
                raise ValueError("hybrid page sizes do not match KV storage")
            num_groups = len(kv_caches.group_data_refs)
            if len(group_ids) != num_groups or set(group_ids) != valid.keys():
                raise ValueError("hybrid page layout does not match offloaded groups")
            self._group_hosts = [self._packed_views(valid[i]) for i in group_ids]

        block_bytes = sum(page_sizes)
        self._blocks_per_slice = max(1, _SLICE_BYTES // max(block_bytes, 1))

        # The spec rounds each chunk up to BLOCK_SIZE_ALIGNMENT. Anything
        # beyond that padding means the two sides disagree on the layout.
        carved = block_bytes * blocks_per_chunk
        padding = kv_bytes_per_chunk - carved
        if not 0 <= padding < MetalSharedOffloadRegion.BLOCK_SIZE_ALIGNMENT:
            raise ValueError(
                f"host pool carves {carved} bytes per chunk but the spec sized "
                f"{kv_bytes_per_chunk}"
            )
        logger.info(
            "KV offloading host pool: %.1f MB (%d chunks x %d blocks, %d pages)",
            carved * num_cpu_chunks / 1e6,
            num_cpu_chunks,
            blocks_per_chunk,
            len(self._host),
        )

    def _packed_views(self, valid_bytes: list[int]) -> dict[int, np.ndarray]:
        """Pack sub-slots only for pages with a layer in this group."""
        views = {}
        for i, (host, width) in enumerate(zip(self._host, valid_bytes, strict=True)):
            chunks, blocks, page_bytes = host.shape
            if not 0 <= width <= page_bytes:
                raise ValueError(f"invalid prefix {width} for {page_bytes}-byte page")
            if not width:
                continue
            flat = host.reshape(chunks, -1)
            views[i] = flat[:, : blocks * width].reshape(chunks, blocks, width)
        return views

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        if not isinstance(device_ptrs, DevicePointers) or not isinstance(
            dst_spec, CPULoadStoreSpec
        ):
            raise ValueError(
                f"unexpected store spec types {type(device_ptrs).__name__} -> "
                f"{type(dst_spec).__name__}"
            )
        self._submit(job_id, device_ptrs, dst_spec, store=True)
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        # Transfers finish inside submission, so an expedited load never queues.
        if not isinstance(src_spec, CPULoadStoreSpec) or not isinstance(
            device_ptrs, DevicePointers
        ):
            raise ValueError(
                f"unexpected load spec types {type(src_spec).__name__} -> "
                f"{type(device_ptrs).__name__}"
            )
        try:
            self._submit(job_id, device_ptrs, src_spec, store=False)
        except OSError:
            # A file removed or changed externally since promotion must not
            # kill the engine or let a partial destination reach attention.
            if expedited or self._reads is None:
                raise
            logger.warning(
                "KV restore failed after promotion (job %d)", job_id, exc_info=True
            )
            self._finished.append(TransferResult(job_id=job_id, success=False))
        return True

    def _submit(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: CPULoadStoreSpec,
        *,
        store: bool,
    ) -> None:
        start = time.perf_counter()
        num_bytes = 0
        if not store and self._reads is not None:
            # Complete pending writes (including scheduler zero/CoW) before
            # updating the same physical pages through their CPU alias.
            mx.eval(*self.storage.buffers)
        transfer = self._store if store else self._load
        for batch in self._slices(device_ptrs, cpu_spec, store=store):
            num_bytes += transfer(*batch)
        self._finished.append(
            TransferResult(
                job_id=job_id,
                success=True,
                transfer_size=num_bytes,
                transfer_time=time.perf_counter() - start,
            )
        )

    def _slices(self, device_ptrs: DevicePointers, cpu_spec, *, store: bool):
        """Yield a group's host views and slices of (gpu, chunk, sub-slot).

        The first chunk may be entered mid-chunk: ``block_indices[0] %
        blocks_per_chunk`` sub-slots are skipped, as in upstream's CUDA worker.
        """
        # Raise, not assert: bad ids corrupt silently and must fail under -O.
        if self.region is None:
            raise RuntimeError("KV offloading worker is shut down")
        group_sizes = device_ptrs.group_block_counts
        if len(group_sizes) != len(self.kv_caches.group_data_refs):
            raise ValueError("device pointer groups do not match registered KV groups")
        # Upstream asserts this while resolving; asserts vanish under -O.
        if len(device_ptrs.block_indices) != len(group_sizes):
            raise ValueError(
                f"block_indices must have one entry per KV cache group, got "
                f"{device_ptrs.block_indices!r} for {group_sizes!r}"
            )
        if any(index < 0 for index in device_ptrs.block_indices):
            raise ValueError("block indices must be non-negative")
        cpu_offset = 0
        for group in iter_pointer_groups(device_ptrs, self.blocks_per_chunk):
            gpu_ids = self._block_ids(
                device_ptrs.ptrs[
                    group.dev_ptr_offset : group.dev_ptr_offset + group.group_size
                ],
                group.group_idx,
            )
            cpu_ids = cpu_spec.block_ids[cpu_offset : cpu_offset + group.n_chunks]
            cpu_offset += group.n_chunks
            hosts = (
                self._group_hosts[group.group_idx]
                if self._group_hosts
                else dict(enumerate(self._host))
            )
            for batch in self._group_slices(gpu_ids, cpu_ids, group.skip, store=store):
                yield hosts, *batch

    def _group_slices(self, gpu_ids, cpu_ids, skip: int, *, store: bool):
        group_size = len(gpu_ids)
        if int(gpu_ids.min()) < 0 or int(gpu_ids.max()) >= self._num_gpu_blocks:
            raise ValueError(
                f"GPU block ids out of range [{int(gpu_ids.min())}, "
                f"{int(gpu_ids.max())}] for {self._num_gpu_blocks} blocks"
            )
        # The scatter writes destinations in parallel; repeats would race.
        if not store and len(np.unique(gpu_ids)) != len(gpu_ids):
            raise ValueError("duplicate GPU block ids in a load")
        factor = self.blocks_per_chunk
        if len(cpu_ids) and (
            int(cpu_ids.min()) < 0 or int(cpu_ids.max()) >= self.num_cpu_chunks
        ):
            raise ValueError(
                f"CPU chunk ids out of range [{int(cpu_ids.min())}, "
                f"{int(cpu_ids.max())}] for {self.num_cpu_chunks} chunks"
            )
        if len(cpu_ids) * factor < skip + group_size:
            raise ValueError(
                f"CPU chunks too few: {len(cpu_ids)} x {factor} < {skip} + {group_size}"
            )
        chunks = np.repeat(cpu_ids, factor)[skip : skip + group_size]
        subs = np.tile(self._sub_slots, len(cpu_ids))[skip : skip + group_size]
        step = self._blocks_per_slice
        for lo in range(0, group_size, step):
            yield gpu_ids[lo : lo + step], chunks[lo : lo + step], subs[lo : lo + step]

    def _block_ids(self, ptrs: np.ndarray, group_idx: int) -> np.ndarray:
        """Invert ``resolve_device_pointers`` for the group's first data ref.

        Every data ref of a group addresses the same blocks.
        """
        ref = self.kv_caches.group_data_refs[group_idx][0]
        tensor = self.kv_caches.tensors[ref.tensor_idx].tensor
        # A pointer below the base wraps outside the range _slices accepts.
        offsets = ptrs - np.uint64(tensor.data_ptr())
        if np.any(offsets % np.uint64(tensor.stride(0))):
            raise ValueError("Device pointer does not address a KV block boundary")
        return (offsets // np.uint64(tensor.stride(0))).astype(np.int64)

    def _store(self, hosts, gpu_ids, chunks, subs) -> int:
        if self._before_gather is not None:
            self._before_gather(gpu_ids.tolist())
        src = mx.array(gpu_ids, dtype=mx.int32)
        rows = []
        for i, host in hosts.items():
            width = host.shape[2]
            if width < self._host[i].shape[2]:
                # A narrow prefix can still have a multi-GiB address span.
                rows.append(self.storage.pages.gather_rows(i, src, width=width))
            else:
                rows.append(self.storage.pages[i][src])
        mx.eval(*rows)
        moved = 0
        for host, page_rows in zip(hosts.values(), rows, strict=True):
            data = np.frombuffer(memoryview(page_rows), dtype=np.uint8)
            host[chunks, subs] = data.reshape(page_rows.shape)
            moved += data.nbytes
        return moved

    def _load(self, hosts, gpu_ids, chunks, subs) -> int:
        """Scatter host rows into the pages.

        The scatter reads the current page view, so it runs after any pending
        native write to these blocks, including stale zeroing.
        """
        if not hosts:
            return 0
        if self.storage.elastic and len(gpu_ids):
            self.storage.ensure_resident(int(max(gpu_ids)) + 1)
        if self._reads is not None:
            assert self.region is not None
            paths = self.region.file_slots
            pages = self.region.page_rows
            if pages is None:
                raise RuntimeError("Cannot restore into a released KV cache")
            host = hosts[0]
            width = host.shape[2]

            draft = getattr(self.region, "draft", None)
            extra = draft.max_snapshot_bytes if draft is not None else 0
            restored = []

            def read(first):
                for i in range(first, len(chunks), count):
                    row = pages[gpu_ids[i]]
                    chunk = chunks[i]
                    path = paths.get(int(chunk))
                    if path is None:
                        row[:width] = host[chunk, 0]
                    else:
                        if extra:
                            data = block_io.read_page(
                                path, memoryview(row[:width]), max_extra=extra
                            )
                            if data is not None:
                                restored.append((path, data))
                        else:
                            block_io.read_page(path, memoryview(row[:width]))
                    row[width:] = 0

            count = min(len(chunks), _READ_THREADS)
            pending = [self._reads.submit(read, i) for i in range(count)]
            wait(pending)
            for task in pending:
                task.result()
            if restored:
                assert draft is not None
                from vllm_metal.v1.kv_offload.fs_tier import _block_hash

                for path, data in restored:
                    draft.import_snapshot(_block_hash(path), data)
            return width * len(chunks)
        moved = 0
        rows = []
        for i, host in hosts.items():
            page_bytes = self._host[i].shape[2]
            rows.append(mx.array(_gather_host_rows(host, chunks, subs, page_bytes)))
            moved += len(chunks) * host.shape[2]
        page_indices = list(hosts)
        self.storage.scatter_rows(rows, gpu_ids, page_indices=page_indices)
        mx.eval(*(self.storage.pages[i] for i in page_indices))
        return moved

    def has_transfers(self) -> bool:
        return bool(self._finished)

    def get_finished(self) -> list[TransferResult]:
        finished = self._finished
        self._finished = []
        return finished

    def wait(self, job_ids: set[int]) -> None:
        pass  # transfers complete in submit_*

    def make_compute_wait(self, job_ids: set[int]) -> None:
        pass  # transfers complete in submit_*

    def release_host_pool(self) -> None:
        if self.region is not None:
            self.region.release_pages()

    def restore_host_pool(self) -> None:
        if self.region is not None:
            self.region.reuse_pages()

    def shutdown(self) -> None:
        if self._reads is not None:
            self._reads.shutdown()
        self._group_hosts.clear()
        self._host.clear()
        if self.region is not None:
            self.region.bind_rows(None)
            self.region.cleanup()
            self.region = None
