# SPDX-License-Identifier: Apache-2.0
"""Metal fs tier with checksummed blocks, a disk cap and a private root.

Upstream maps keys to filenames and tracks job completion. KV blocks are
conversation-derived, and with the sha256 default (fixed seed) their filenames
are predictable, so the store lives under a 0o700 root that other users cannot
list. Blocks sit under a ``.noindex`` directory so Spotlight skips them.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import stat
import time
from collections.abc import Iterable
from dataclasses import asdict
from itertools import accumulate, groupby
from typing import TYPE_CHECKING, TypedDict

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, iter_layer_specs
from vllm.v1.kv_offload.base import (
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

from vllm_metal.config import get_config
from vllm_metal.v1.kv_offload import block_io

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob

logger = init_logger(__name__)

NOINDEX_DIRNAME = "blocks.noindex"
FORMAT_DIRNAME = f"framed-v{block_io.FORMAT_VERSION}"
HYBRID_LAYOUT_KEY = "_metal_hybrid_layout_signature"
HYBRID_PAGE_BYTES_KEY = "_metal_hybrid_page_valid_bytes"

# Reported through upstream's tier stats, beside the CPU tier's metrics.
STORE_BYTES_METRIC = "vllm:kv_offload_fs_store_bytes"
EVICTED_BLOCKS_METRIC = "vllm:kv_offload_fs_evicted_blocks"
CORRUPT_BLOCKS_METRIC = "vllm:kv_offload_fs_corrupt_blocks"

# A block write takes milliseconds. A younger temp file may belong to another
# live instance sharing the store, so only older ones are reaped.
TMP_REAP_AGE_S = 600


def _make_private_dir(path: str) -> None:
    """mkdir with mode 0o700. Refuse a directory another user owns."""
    if os.path.isdir(path):
        st = os.stat(path)
        # Its owner could pre-place a block file that dedup keeps and a load
        # restores.
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f"KV store directory {path} is owned by uid {st.st_uid}, not "
                f"this process (uid {os.geteuid()}). Use a directory you own."
            )
        # Do not chmod a directory this process did not create (e.g. /tmp).
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            logger.warning(
                "KV store directory %s is group/world-accessible (%o); "
                "consider chmod 700.",
                path,
                mode,
            )
        return
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o700)


def prepare_root_dir(root_dir: str) -> str:
    """Create the private root and return the ``.noindex`` dir to store under."""
    _make_private_dir(root_dir)
    if os.path.basename(os.path.normpath(root_dir)).endswith(".noindex"):
        return root_dir
    nested = os.path.join(root_dir, NOINDEX_DIRNAME)
    _make_private_dir(nested)
    return nested


class HybridPageLayout(TypedDict):
    page_bytes: list[int]
    valid_bytes: dict[str, list[int]]


def hybrid_page_layout(config: KVCacheConfig) -> HybridPageLayout:
    """Page widths and valid prefixes by KV group, in KVCacheStorage._bind order."""
    from vllm.v1.worker.utils import layer_spec_for_tensor

    # vLLM places layers of one spec per tensor. Groups can alias a region.
    regions: dict[tuple[int, int, int], dict[int, int]] = {}
    for tensor in config.kv_cache_tensors:
        group_id, spec = layer_spec_for_tensor(config, tensor)
        for i in range(len(tensor.layers)):
            offset = tensor.offset + i * tensor.layer_stride
            key = (offset, tensor.block_stride, spec.page_size_bytes)
            regions.setdefault(key, {})[group_id] = spec.real_page_size_bytes
    return HybridPageLayout(
        page_bytes=[size for _, _, size in regions],
        valid_bytes={
            str(group_id): [page.get(group_id, 0) for page in regions.values()]
            for group_id in get_offloading_group_ids(config)
        },
    )


def _hybrid_payload_sizes(
    layout: HybridPageLayout | None, blocks_per_chunk: int
) -> dict[int, int]:
    """End of each group's last packed segment, including any earlier gaps."""
    if layout is None:
        return {}
    offsets = list(accumulate(layout["page_bytes"], initial=0))[:-1]
    sizes = {}
    for group_id, widths in layout["valid_bytes"].items():
        pages = zip(offsets, widths, strict=True)
        end = max(offset + width for offset, width in pages if width)
        sizes[int(group_id)] = end * blocks_per_chunk
    return sizes


def layout_signature(kv_cache_config: KVCacheConfig | None = None) -> str:
    """Fingerprint Metal formats missing from upstream's file identity."""
    if kv_cache_config is not None:
        groups = [
            kv_cache_config.kv_cache_groups[i]
            for i in get_offloading_group_ids(kv_cache_config)
        ]
        specs = [
            spec for group in groups for spec in iter_layer_specs(group.kv_cache_spec)
        ]
        if any(isinstance(spec, MambaSpec) for spec in specs):
            layout = [
                "metal-pages-v2",
                layout_signature(),
                [asdict(group) for group in groups],
                [
                    (type(spec), spec.page_size_bytes, spec.real_page_size_bytes)
                    for spec in specs
                ],
            ]
            payload = json.dumps(layout, sort_keys=True, default=str).encode()
            return "hybrid-" + hashlib.sha256(payload).hexdigest()
    cfg = get_config()
    if not cfg.turboquant:
        return ""
    return f"tq-{cfg.k_quant}-{cfg.v_quant}"


def _weights_namespace(gguf_weights_path: str | None) -> str:
    """Separate weights that upstream's mapper sees as the same companion model."""
    if gguf_weights_path is None:
        return "native"
    path = os.path.realpath(gguf_weights_path, strict=True)
    st = os.stat(path)
    identity = json.dumps(
        [path, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns]
    ).encode()
    return "gguf-" + hashlib.sha256(identity).hexdigest()


class MetalFileSystemTierManager(FileSystemTierManager):
    """``FileSystemTierManager`` with a store cap and LRU eviction.

    Upstream's store grows with the working set. ``max_size_gib`` caps it
    (default 10% of the volume, 0 disables).
    Oldest blocks go first, by store order with a touch on each load. Files
    an in-flight job reads or writes are never evicted.
    """

    def __init__(
        self,
        offloading_spec,
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        max_size_gib: float | None = None,
        *,
        gguf_weights_path: str | None = None,
        **kwargs,
    ) -> None:
        # The factory passes the class name; report "fs" like the CUDA path.
        tier_type = "fs"
        store_dir = prepare_root_dir(root_dir)
        extra = offloading_spec.config.extra_config
        self._payload_sizes = _hybrid_payload_sizes(
            extra.get(HYBRID_PAGE_BYTES_KEY), offloading_spec.blocks_per_chunk
        )
        self._job_bytes: dict[int, int] = {}
        # Like _load_progress, written before the worker publishes completion
        # and read only for finished jobs on the scheduler thread.
        self._corrupt_loads: dict[int, str] = {}
        signature = extra.get(HYBRID_LAYOUT_KEY, layout_signature())
        if signature:
            store_dir = os.path.join(store_dir, signature)
        _make_private_dir(store_dir)
        if store_dir != root_dir:
            logger.info("KV store blocks live under %s (Spotlight-excluded)", store_dir)
        super().__init__(
            offloading_spec,
            primary_kv_view,
            tier_type,
            os.path.join(
                store_dir, FORMAT_DIRNAME, _weights_namespace(gguf_weights_path)
            ),
            **kwargs,
        )
        # Scheduler-thread bookkeeping. Paths of in-flight jobs pin their files.
        # path -> (size, key); key is None if the path does not map back to one.
        self._store_index: collections.OrderedDict[
            str, tuple[int, OffloadKey | None]
        ] = collections.OrderedDict()
        self._store_bytes = 0
        self._store_job_paths: dict[int, dict[str, OffloadKey]] = {}
        self._load_job_paths: dict[int, list[str]] = {}
        self._cap_announced = False
        self._evicted_since_stats = 0
        self._corrupt_since_stats = 0
        self._index_existing_store(store_dir)
        self._max_store_bytes = self._resolve_store_cap(
            store_dir, max_size_gib, self._store_bytes
        )
        self._evict_to(self._max_store_bytes)

    @staticmethod
    def _resolve_store_cap(
        store_dir: str, max_size_gib: float | None, existing_bytes: int
    ) -> int:
        """Cap in bytes; 0 means unbounded.

        The default is 10% of the volume. If the disk cannot hold that, fail at
        startup rather than fill it. The store's own files count as free.
        """
        if max_size_gib is None:
            usage = shutil.disk_usage(store_dir)
            cap = usage.total // 10
            available = usage.free + existing_bytes
            if available < cap:
                raise ValueError(
                    f"The KV store's default cap is {cap / (1 << 30):.1f} GiB "
                    f"(10% of the volume), but only {available / (1 << 30):.1f} "
                    f"GiB is free for {store_dir}. Set max_size_gib on the fs "
                    "tier to a size the disk can hold."
                )
            logger.info(
                "KV store cap defaulting to %.1f GiB, 10%% of the volume; set "
                "max_size_gib on the tier to change it (0 disables the cap)",
                cap / (1 << 30),
            )
            return cap
        if max_size_gib <= 0:
            logger.warning(
                "KV store cap disabled (max_size_gib=%s); the store grows with "
                "the working set",
                max_size_gib,
            )
            return 0
        return int(max_size_gib * (1 << 30))

    def _index_existing_store(self, store_dir: str) -> None:
        """Seed the LRU from files on disk and reap stale temp files."""
        found: list[tuple[float, str, int]] = []
        reaped = 0
        cutoff = time.time() - TMP_REAP_AGE_S
        for dirpath, _dirnames, filenames in os.walk(store_dir):
            for name in filenames:
                path = os.path.join(dirpath, name)
                try:
                    st = os.stat(path)
                    if name.endswith(".tmp"):
                        if st.st_mtime < cutoff:
                            os.remove(path)
                            reaped += 1
                        continue
                except OSError:
                    continue
                if name.endswith(".bin"):
                    found.append((st.st_mtime, path, st.st_size))
        found.sort()
        for _mtime, path, size in found:
            self._store_index[path] = (size, self._key_from_path(path))
            self._store_bytes += size
        if found:
            logger.info(
                "KV store holds %d block files, %.1f GiB",
                len(found),
                self._store_bytes / (1 << 30),
            )
        if reaped:
            logger.info("KV store: removed %d stale temp file(s)", reaped)

    def _key_from_path(self, path: str) -> OffloadKey | None:
        """Invert ``FileMapper.get_file_name``. None for another layout's file."""
        stem = os.path.splitext(os.path.basename(path))[0]
        group = os.path.basename(os.path.dirname(path)).rpartition("_g")[2]
        try:
            key = make_offload_key(bytes.fromhex(stem), int(group))
        except (ValueError, OverflowError):
            return None
        return key if self.file_mapper.get_file_name(key) == path else None

    def _on_removed(self, keys: list[OffloadKey]) -> None:
        """Report removed blocks to KV event consumers and the lookup cache."""
        if not keys:
            return
        if self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=keys,
                    medium=self.medium,
                    removed=True,
                    locality=self.locality,
                )
            )
        # Override cached HITs only. Pending probes must keep their phase, and
        # they check the disk after this.
        states = self._lookup_manager._lookup_state
        self._lookup_manager.mark_miss(
            [k for k in keys if (s := states.get(k)) is not None and s.result]
        )

    def _pinned_paths(self) -> set[str]:
        pinned: set[str] = set()
        for paths in self._store_job_paths.values():
            pinned.update(paths)
        for paths in self._load_job_paths.values():
            pinned.update(paths)
        return pinned

    def _evict_to(self, target_bytes: int) -> None:
        """Delete oldest block files until the store is at or under target."""
        if not self._max_store_bytes or self._store_bytes <= target_bytes:
            return
        pinned = self._pinned_paths()
        evicted = 0
        removed: list[OffloadKey] = []
        skipped: list[tuple[str, tuple[int, OffloadKey | None]]] = []
        while self._store_bytes > target_bytes and self._store_index:
            path, entry = self._store_index.popitem(last=False)
            if path in pinned:
                skipped.append((path, entry))
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("KV store eviction of %s failed: %s", path, exc)
                # The file still occupies the store; keep it indexed so the
                # accounting stays honest and a later pass retries it.
                skipped.append((path, entry))
                continue
            size, key = entry
            self._store_bytes -= size
            evicted += 1
            if key is not None:
                removed.append(key)
        self._evicted_since_stats += evicted
        self._on_removed(removed)
        # Pinned files go back at the head, still the oldest.
        for path, entry in reversed(skipped):
            self._store_index[path] = entry
            self._store_index.move_to_end(path, last=False)
        if evicted and not self._cap_announced:
            self._cap_announced = True
            logger.info(
                "KV store reached its %.1f GiB cap; evicting oldest blocks "
                "(%d this step). Raise max_size_gib on the tier for more "
                "persistence.",
                self._max_store_bytes / (1 << 30),
                evicted,
            )

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict
    ) -> dict[str, OffloadingMetricMetadata]:
        definitions = dict(super().build_metric_definitions(extra_config))
        definitions[STORE_BYTES_METRIC] = OffloadingGaugeMetadata(
            documentation="Bytes of KV block files in the fs tier store."
        )
        definitions[EVICTED_BLOCKS_METRIC] = OffloadingCounterMetadata(
            documentation="KV block files evicted from the fs tier store by its cap."
        )
        definitions[CORRUPT_BLOCKS_METRIC] = OffloadingCounterMetadata(
            documentation="Corrupt KV block files detected on fs tier loads."
        )
        return definitions

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = super().get_stats() or OffloadingConnectorStats()
        stats.set_gauge(STORE_BYTES_METRIC, self._store_bytes)
        if self._evicted_since_stats:
            stats.increase_counter(EVICTED_BLOCKS_METRIC, self._evicted_since_stats)
            self._evicted_since_stats = 0
        if self._corrupt_since_stats:
            stats.increase_counter(CORRUPT_BLOCKS_METRIC, self._corrupt_since_stats)
            self._corrupt_since_stats = 0
        return stats

    def _payload_size(self, key: OffloadKey) -> int:
        if self._payload_sizes:
            return self._payload_sizes[get_offload_group_idx(key)]
        return self.block_size_bytes

    def _file_size(self, key: OffloadKey) -> int:
        return block_io.HEADER_BYTES + self._payload_size(key)

    def _account_store(self, paths: dict[str, OffloadKey]) -> None:
        for path, key in paths.items():
            if path in self._store_index:
                self._store_index.move_to_end(path)
            else:
                size = self._file_size(key)
                self._store_index[path] = (size, key)
                self._store_bytes += size

    def _on_loaded(self, paths: list[str]) -> None:
        for path in paths:
            if path in self._store_index:
                self._store_index.move_to_end(path)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = list(super().get_finished_jobs())
        for result in results:
            result.transfer_bytes = self._job_bytes.pop(result.job_id) or None
            store_paths = self._store_job_paths.pop(result.job_id, None)
            if store_paths is not None:
                if not result.success:
                    # A failed batch stops at the first bad block. Count the
                    # files it did write so they stay under the cap.
                    store_paths = {
                        p: k for p, k in store_paths.items() if os.path.exists(p)
                    }
                self._account_store(store_paths)
                continue
            load_paths = self._load_job_paths.pop(result.job_id, None)
            if load_paths is None:
                continue
            # Upstream keeps the blocks loaded before a failure
            # (successful_keys); the rest are a miss.
            n_loaded = len(load_paths)
            if not result.success:
                n_loaded = len(result.successful_keys or ())
                reason = self._corrupt_loads.pop(result.job_id, None)
                if reason is not None:
                    self._corrupt_since_stats += 1
                    logger.warning(
                        "Corrupt KV block %s: %s", load_paths[n_loaded], reason
                    )
                # Stop counting missing files, including corrupt blocks we deleted.
                removed: list[OffloadKey] = []
                for path in load_paths[n_loaded:]:
                    if path in self._store_index and not os.path.exists(path):
                        size, key = self._store_index.pop(path)
                        self._store_bytes -= size
                        if key is not None:
                            removed.append(key)
                self._on_removed(removed)
            self._on_loaded(load_paths[:n_loaded])
        return results

    def submit_store(self, job_metadata: TransferJob) -> None:
        paths = [self.file_mapper.get_file_name(key) for key in job_metadata.keys]
        by_path = dict(zip(paths, job_metadata.keys, strict=True))
        self._store_job_paths[job_metadata.job_id] = by_path
        # Make room first so the store never crosses the cap. Deduped files
        # over-reserve by their size for one step.
        if self._max_store_bytes:
            reserve = sum(self._file_size(key) for key in by_path.values())
            self._evict_to(self._max_store_bytes - reserve)
        self._submit_io(job_metadata, paths, store=True)

    def submit_load(self, job_metadata: TransferJob) -> None:
        paths = [self.file_mapper.get_file_name(key) for key in job_metadata.keys]
        self._load_job_paths[job_metadata.job_id] = paths
        self._submit_io(job_metadata, paths, store=False)

    def _submit_io(self, job: TransferJob, paths: list[str], *, store: bool) -> None:
        """Mirror upstream's job tracking so it still handles completion and misses.

        Its block count assumes fixed-size files, so track transfer bytes directly.
        One pool task keeps partial loads in key order across size changes.
        """
        job_id = job.job_id
        keys = list(job.keys)
        sizes = [self._payload_size(key) for key in keys]
        offsets = [int(cid) * self.block_size_bytes for cid in job.chunk_ids]
        transfer = block_io.store_blocks if store else block_io.load_blocks

        def task() -> None:
            start = 0
            for size, run in groupby(sizes):
                end = start + len(list(run))
                try:
                    transfer(
                        paths[start:end],
                        self._primary_kv_view,
                        offsets[start:end],
                        size,
                    )
                except OSError as exc:
                    if not store:
                        succeeded = getattr(exc, "num_succeeded", 0)
                        self._load_progress[job_id] = start + succeeded
                        if isinstance(exc, block_io.CorruptBlockError):
                            self._corrupt_loads[job_id] = str(exc)
                    raise
                start = end

        self._job_bytes[job_id] = sum(sizes)
        if store:
            self._store_jobs[job_id] = job
            self._pool.enqueue_store(job_id, 1, [task])
        else:
            self._load_job_keys[job_id] = keys
            self._pool.enqueue_load(job_id, 1, [task])
