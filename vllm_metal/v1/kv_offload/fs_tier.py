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
import threading
import time
from collections.abc import Iterable, Iterator, Reversible
from copy import copy
from dataclasses import asdict
from functools import partial
from itertools import accumulate, groupby, pairwise
from typing import TYPE_CHECKING, TypedDict

from vllm import envs as vllm_envs
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.manager import TieringTransferJob

from vllm_metal import envs
from vllm_metal.config import get_config
from vllm_metal.v1.kv_offload import block_io

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import (
        JobResult,
        ParentContext,
        TransferJob,
    )

logger = init_logger(__name__)

NOINDEX_DIRNAME = "blocks.noindex"
# Keep the original directory for v1 and v2. Drafts have a separate signature.
FORMAT_DIRNAME = "framed-v1"
HYBRID_LAYOUT_KEY = "_metal_hybrid_layout_signature"
HYBRID_PAGE_BYTES_KEY = "_metal_hybrid_page_valid_bytes"

# Reported through upstream's tier stats, beside the CPU tier's metrics.
STORE_BYTES_METRIC = "vllm:kv_offload_fs_store_bytes"
EVICTED_BLOCKS_METRIC = "vllm:kv_offload_fs_evicted_blocks"
CORRUPT_BLOCKS_METRIC = "vllm:kv_offload_fs_corrupt_blocks"

# A block write takes milliseconds. A younger temp file may belong to another
# live instance sharing the store, so only older ones are reaped.
TMP_REAP_AGE_S = 600

_MIN_BLOCKS_PER_TASK = 16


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
    num_blocks: int
    page_bytes: list[int]
    valid_bytes: dict[str, list[int]]


def hybrid_page_layout(
    config: KVCacheConfig, extra_bytes: dict[str, int] | None = None
) -> HybridPageLayout:
    """Page widths and valid prefixes by KV group, in KVCacheStorage._bind order."""
    from vllm.v1.worker.utils import layer_spec_for_tensor

    # vLLM places layers of one spec per tensor. Groups can alias a region.
    regions: dict[tuple[int, int, int], dict[int, int]] = {}
    for tensor in config.kv_cache_tensors:
        group_id, spec = layer_spec_for_tensor(config, tensor)
        for i in range(len(tensor.layers)):
            offset = tensor.offset + i * tensor.layer_stride
            key = (offset, tensor.block_stride, spec.page_size_bytes)
            regions.setdefault(key, {})[group_id] = spec.real_page_size_bytes + (
                extra_bytes or {}
            ).get(tensor.layers[i], 0)
    return HybridPageLayout(
        num_blocks=config.num_blocks,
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
        specs = [spec for group in groups for spec in group.kv_cache_specs.values()]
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
            # A fast-path checkpoint can already contain batch-dependent
            # recurrent state. Keep the default namespace backwards compatible.
            if vllm_envs.VLLM_BATCH_INVARIANT:
                layout.append("batch-invariant-v1")
            payload = json.dumps(layout, sort_keys=True, default=str).encode()
            return "hybrid-" + hashlib.sha256(payload).hexdigest()
    cfg = get_config()
    signature = f"tq-{cfg.k_quant}-{cfg.v_quant}" if cfg.turboquant else ""
    # Low-precision prompt projections change the cached model state even
    # when the storage format and the input tokens are unchanged.
    if envs.VLLM_METAL_INT8_PREFILL and not envs.VLLM_METAL_DISABLE_NAX:
        return f"{signature}-a8g64-moe-v2" if signature else "a8g64-moe-v2"
    return signature


def draft_signature(model: str) -> str:
    """Keep draft revisions and their local checkpoint format isolated."""
    from pathlib import Path

    root = Path(model).resolve()
    files = [root / "config.json", *sorted(root.glob("*.safetensors"))]
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(str((path, stat.st_size, stat.st_mtime_ns)).encode())
    return "-df2-" + digest.hexdigest()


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


def _block_hash(path: str) -> bytes:
    return bytes.fromhex(os.path.splitext(os.path.basename(path))[0])


class _PageRead(threading.Event):
    """BlockPool invokes this callback only if the source is reassigned."""

    def __call__(self, _block):
        self.wait()


class MetalFileSystemTierManager(FileSystemTierManager):
    """``FileSystemTierManager`` with a store cap and LRU eviction.

    Upstream's store grows with the working set. ``max_size_gib`` caps it
    (default 10% of the volume, 0 disables).
    Touching a prefix block also touches its ancestors so eviction trims
    the tail first. In-flight transfers pin their own files.
    """

    def __init__(
        self,
        offloading_spec,
        parent_ctx: ParentContext,
        tier_type: str,
        root_dir: str,
        max_size_gib: float | None = None,
        *,
        io_tasks_per_job: int = 8,
        gguf_weights_path: str | None = None,
        **kwargs,
    ) -> None:
        if type(io_tasks_per_job) is not int or io_tasks_per_job < 1:
            raise ValueError("io_tasks_per_job must be a positive integer")
        self._io_tasks_per_job = io_tasks_per_job
        self._direct_writes: set[int] = set()
        # The factory passes the class name; report "fs" like the CUDA path.
        tier_type = "fs"
        store_dir = prepare_root_dir(root_dir)
        extra = offloading_spec.config.extra_config
        self._payload_sizes = _hybrid_payload_sizes(
            extra.get(HYBRID_PAGE_BYTES_KEY), offloading_spec.blocks_per_chunk
        )
        self._job_payloads: dict[int, tuple[int, list[OffloadKey]]] = {}
        self.persisted_staging_keys: set[OffloadKey] | None = None
        # Workers update the prefix and its failure reason together before
        # the pool publishes completion to the scheduler.
        self._load_failure_lock = threading.Lock()
        self._corrupt_loads: dict[int, str] = {}
        signature = extra.get(HYBRID_LAYOUT_KEY, layout_signature())
        if signature:
            store_dir = os.path.join(store_dir, signature)
        _make_private_dir(store_dir)
        if store_dir != root_dir:
            logger.info("KV store blocks live under %s (Spotlight-excluded)", store_dir)
        if getattr(offloading_spec.config, "groups", None) is None:
            # FileMapper needs an iterable even when group metadata is absent.
            offloading_spec = copy(offloading_spec)
            offloading_spec.config = copy(offloading_spec.config)
            offloading_spec.config.groups = ()
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type=tier_type,
            root_dir=os.path.join(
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
        self._store_job_paths: dict[int, dict[str, tuple[int, OffloadKey]]] = {}
        self._load_job_paths: dict[int, list[str]] = {}
        self._load_req_ids: dict[int, str] = {}
        # The scheduler uses original group IDs, which can be sparse on hybrids.
        self._prefix_groups = {
            getattr(group, "group_id", i)
            for i, group in enumerate(offloading_spec.config.groups)
            if getattr(group, "sliding_window_size_in_chunks", ...) is None
        }
        self._last_paths: dict[str, dict[int, str]] = {}
        self._parents: dict[str, str] = {}
        self._children: dict[str, set[str]] = {}
        self._orphans: set[str] = set()
        self._cap_announced = False
        self._evicted_since_stats = 0
        self._corrupt_since_stats = 0
        self._index_existing_store(store_dir)
        self._max_store_bytes = self._resolve_store_cap(
            store_dir, max_size_gib, self._store_bytes
        )
        if self._max_store_bytes:
            if self._payload_sizes and self._prefix_groups:
                self._touch_checkpoints(len(offloading_spec.config.groups))
            self._evict_to(self._max_store_bytes)

    def _touch_checkpoints(self, group_count: int) -> None:
        """Replay interleaved file timestamps as complete hybrid checkpoints."""
        # A hybrid hit requires all groups at one hash. File workers can
        # finish different groups of unrelated requests in any order.
        # Keep each checkpoint and its ancestors together in the existing LRU.
        groups: dict[bytes, list[str]] = {}
        for path, (_, key) in self._store_index.items():
            if key is not None:
                digest = get_offload_block_hash(key)
                groups.setdefault(digest, []).append(path)
        self._touch(
            [
                path
                for group in groups.values()
                if len(group) == group_count
                for path in group
            ]
        )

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
        framed_dir = os.path.join(store_dir, FORMAT_DIRNAME, "")
        found: list[tuple[bool, int, str, int]] = []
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
                    found.append(
                        (path.startswith(framed_dir), st.st_mtime_ns, path, st.st_size)
                    )
        found.sort()
        for _framed, _mtime, path, size in found:
            self._store_index[path] = (size, self._key_from_path(path))
            self._store_bytes += size
        for path, (_, key) in self._store_index.items():
            if (
                key is None
                or (group := get_offload_group_idx(key)) not in self._prefix_groups
            ):
                continue
            try:
                parent_hash = block_io.read_parent(path)
            except OSError as exc:
                logger.warning("KV store could not read header of %s: %s", path, exc)
                continue
            if parent_hash is not None:
                parent = self.file_mapper.get_file_name(
                    make_offload_key(parent_hash, group)
                )
                if parent in self._store_index:
                    self._link(path, parent)
                else:
                    self._orphans.add(path)
        if self._orphans:
            self._evict_to(self._store_bytes)
            logger.info(
                "KV store: removed %d orphaned prefix blocks", self._evicted_since_stats
            )
        # Replay mtime order, giving ancestors the newest touch in their subtree.
        if self._parents:
            self._touch(self._store_index)
        if found:
            logger.info(
                "KV store holds %d block files, %.1f GiB",
                len(self._store_index),
                self._store_bytes / (1 << 30),
            )
        if reaped:
            logger.info("KV store: removed %d stale temp file(s)", reaped)

    def _key_from_path(self, path: str) -> OffloadKey | None:
        """Invert ``FileMapper.get_file_name``. None for another layout's file."""
        group = os.path.basename(os.path.dirname(path)).rpartition("_g")[2]
        try:
            key = make_offload_key(_block_hash(path), int(group))
        except (ValueError, OverflowError):
            return None
        return key if self.file_mapper.get_file_name(key) == path else None

    def _link(self, path: str, parent: str) -> None:
        if path != parent and path not in self._parents:
            self._parents[path] = parent
            self._children.setdefault(parent, set()).add(path)

    file_slots: dict[int, str] | None = None
    stream_region = None

    def missing_store_keys(self, keys, req_id: str) -> list[OffloadKey]:
        """Skip published prefixes before staging, preserving the parent of each suffix."""
        missing = []
        touched = []
        incomplete = set()
        for key in keys:
            group = get_offload_group_idx(key)
            if group not in incomplete:
                path = self.file_mapper.get_file_name(key)
                if path in self._store_index and path not in self._orphans:
                    touched.append(path)
                    if group in self._prefix_groups:
                        self._last_paths.setdefault(req_id, {})[group] = path
                    continue
                incomplete.add(group)
            missing.append(key)
        self._touch(touched)
        return missing

    def _job_blocks(self, job: TieringTransferJob) -> Iterator[tuple[str, OffloadKey]]:
        """Record prefix order at submission, before workers can finish out of order."""
        for key in job.requested_keys:
            path = self.file_mapper.get_file_name(key)
            group = get_offload_group_idx(key)
            if group in self._prefix_groups:
                last = self._last_paths.setdefault(job.req_context.req_id, {})
                if group in last:
                    self._link(path, last[group])
                last[group] = path
            yield path, key

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._last_paths.pop(req_context.req_id, None)
        super().on_request_finished(req_context)

    def _touch(self, paths: Reversible[str]) -> set[str]:
        """Build MRU-first order, walking each shared ancestor only once."""
        seen: set[str] = set()
        newest: list[str] = []
        for path in reversed(paths):
            chain = []
            while path not in seen:
                seen.add(path)
                if path in self._store_index:
                    chain.append(path)
                if path not in self._parents:
                    break
                path = self._parents[path]
            newest.extend(reversed(chain))
        for path in reversed(newest):
            self._store_index.move_to_end(path)
        return seen

    def _on_removed(self, keys: list[OffloadKey]) -> None:
        """Invalidate staging reports, KV events and cached hits."""
        if not keys:
            return
        if self.persisted_staging_keys is not None:
            self.persisted_staging_keys.difference_update(keys)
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
        if self.file_slots:
            pinned.update(self.file_slots.values())
        for paths in self._store_job_paths.values():
            pinned.update(paths)
        for paths in self._load_job_paths.values():
            pinned.update(paths)
        return pinned

    def _unlink(self, path: str) -> None:
        parent = self._parents.pop(path, None)
        if parent is not None:
            siblings = self._children[parent]
            siblings.remove(path)
            if not siblings:
                del self._children[parent]
        for child in self._children.pop(path, ()):
            del self._parents[child]
            self._orphans.add(child)

    def _forget(self, path: str, removed: list[OffloadKey]) -> None:
        self._orphans.discard(path)
        self._unlink(path)
        entry = self._store_index.pop(path, None)
        if entry is not None:
            size, key = entry
            self._store_bytes -= size
            if key is not None:
                removed.append(key)

    def _evict_to(self, target_bytes: int, protected: set[str] | None = None) -> None:
        """Trim the LRU and drain unreachable subtrees, even below the cap."""
        over_cap = self._store_bytes > target_bytes
        if not over_cap and not self._orphans:
            return
        pinned = self._pinned_paths()
        if protected:
            pinned.update(protected)
        evicted = 0
        removed: list[OffloadKey] = []
        skipped: list[str] = []
        deferred: set[str] = set()
        while self._orphans or (
            self._store_bytes > target_bytes and len(skipped) < len(self._store_index)
        ):
            orphan = bool(self._orphans)
            path = self._orphans.pop() if orphan else next(iter(self._store_index))
            if path not in pinned:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning("KV store eviction of %s failed: %s", path, exc)
                    # Keep counting the file and retry on a later pass.
                    pinned.add(path)
            if path in pinned:
                if orphan:
                    # Its children can go now. Retry this file after the job.
                    self._unlink(path)
                    deferred.add(path)
                else:
                    self._store_index.move_to_end(path)
                    skipped.append(path)
                continue
            self._forget(path, removed)
            evicted += 1
        self._orphans = deferred
        self._evicted_since_stats += evicted
        self._on_removed(removed)
        # Pinned files go back at the head, still the oldest.
        for path in reversed(skipped):
            self._store_index.move_to_end(path, last=False)
        if evicted and over_cap and not self._cap_announced:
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
            documentation="KV block files evicted by the fs tier, including orphaned blocks."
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

    def _file_size(self, key: OffloadKey, parent: bytes | None) -> int:
        return block_io.HEADER_BYTES + len(parent or b"") + self._payload_size(key)

    def _account_store(
        self, paths: dict[str, tuple[int, OffloadKey]], success: bool
    ) -> None:
        removed: list[OffloadKey] = []
        for path, entry in paths.items():
            # Other tasks may have published files beyond a failed block.
            if not success and not os.path.exists(path):
                self._forget(path, removed)
            elif path not in self._store_index:
                self._store_index[path] = entry
                self._store_bytes += entry[0]
        self._on_removed(removed)
        self._touch(paths)

    def _on_load_failure(self, req_id: str, paths: list[str]) -> None:
        # Recomputed chunks must extend the verified prefix.
        last = self._last_paths.get(req_id, {})
        failed = set(paths)
        for group, path in list(last.items()):
            while path in failed:
                failed.remove(path)
                if path not in self._parents:
                    del last[group]
                    break
                path = self._parents[path]
                last[group] = path
        removed: list[OffloadKey] = []
        for path in paths:
            if not os.path.exists(path):
                self._forget(path, removed)
        self._on_removed(removed)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = list(super().get_finished_jobs())
        for result in results:
            size, keys = self._job_payloads.pop(result.job_id)
            result.transfer_bytes = size or None
            if (
                result.job_id not in self._direct_writes
                and self.persisted_staging_keys is not None
            ):
                # Only submitted keys count. The cap may trim a store before
                # submission or revoke a report during eviction below.
                self.persisted_staging_keys.update(
                    keys if result.success else result.successful_keys or ()
                )
            store_paths = self._store_job_paths.pop(result.job_id, None)
            if store_paths is not None:
                self._account_store(store_paths, result.success)
                continue
            load_paths = self._load_job_paths.pop(result.job_id, None)
            if load_paths is None:
                continue
            req_id = self._load_req_ids.pop(result.job_id)
            # Upstream keeps the blocks loaded before a failure
            # (successful_keys); the rest are a miss.
            if not result.success:
                loaded = {
                    self.file_mapper.get_file_name(key)
                    for key in result.successful_keys or ()
                }
                # Only materialized keys can fail. Other requests may own
                # the skipped pages, so never invalidate them.
                load_paths = [self.file_mapper.get_file_name(key) for key in keys]
                failed = [path for path in load_paths if path not in loaded]
                reason = self._corrupt_loads.pop(result.job_id, None)
                if reason is not None:
                    self._corrupt_since_stats += 1
                    logger.warning("Corrupt KV block %s: %s", failed[0], reason)
                self._on_load_failure(req_id, failed)
                load_paths = [path for path in load_paths if path in loaded]
            self._touch(load_paths)
        if results:
            # Reservations may have been blocked by pins or a job larger than the cap.
            self._evict_to(self._max_store_bytes or self._store_bytes)
        if self._direct_writes:
            # These writes bypass the primary tier and have no staging pins.
            forwarded = [r for r in results if r.job_id not in self._direct_writes]
            self._direct_writes.difference_update(r.job_id for r in results)
            return forwarded
        return results

    def _stored_or_pending(self, path: str) -> bool:
        return path in self._store_index or any(
            path in job for job in self._store_job_paths.values()
        )

    def archive_resident(self, jid, pool, rows, full, boundaries, hashes) -> bool:
        """Write immutable cached pages using the regular file format and eviction policy."""
        import numpy as np
        from vllm.v1.kv_offload.base import ReqContext, make_offload_key

        keys, ids = [], []
        retained = {}
        context = ReqContext(req_id=f"metal-evict-{jid}")
        try:
            for group in full + boundaries:
                source = hashes if group in full else hashes[-1:]
                extending = False
                for h in source:
                    key = make_offload_key(h, group)
                    path = self.file_mapper.get_file_name(key)
                    if self._stored_or_pending(path):
                        # Do not link an earlier gap to its own descendant.
                        if extending or path in self._orphans:
                            return False
                        if path in self._store_index:
                            retained[path] = (self._store_index[path][0], key)
                        self._last_paths.setdefault(context.req_id, {})[group] = path
                        continue
                    hit = pool.get_cached_block(h, [group])
                    if not hit or hit[0].ref_cnt:
                        return False
                    # A completed read may still have a reuse callback.
                    # Never replace another owner's callback.
                    watcher = pool._reuse_watchers.get(hit[0].block_id)
                    if watcher is not None and not (
                        isinstance(watcher, _PageRead) and watcher.is_set()
                    ):
                        return False
                    extending = True
                    keys.append(key)
                    ids.append(hit[0].block_id)
            if keys:
                job = TieringTransferJob(
                    jid, context, keys, False, chunk_ids=np.asarray(ids, dtype=np.int64)
                )
                trailers: dict[str, tuple[bytes, memoryview]] = {}
                draft = self.stream_region.draft if self.stream_region else None
                if draft is not None and boundaries:
                    # Store once, on the first terminal state page. A full KV
                    # group has one file per block and must stay unchanged.
                    key = make_offload_key(hashes[-1], boundaries[0])
                    if key in keys:
                        blob = draft.export_snapshot(hashes[-1])
                        if blob is not None:
                            trailers[self.file_mapper.get_file_name(key)] = blob
                self._store_pages(
                    job, resident=(pool, rows), trailers=trailers, retained=retained
                )
                logger.info("Resident prefix archive pages=%d", len(keys))
            return True
        finally:
            self._last_paths.pop(context.req_id, None)

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._store_pages(job_metadata)

    def _store_pages(
        self, job_metadata: TransferJob, *, resident=None, trailers=None, retained=None
    ) -> None:
        paths = []
        parents = []
        by_path = {}
        indices = []
        for i, (path, key) in enumerate(self._job_blocks(job_metadata)):
            parent = self._parents.get(path)
            # Once an earlier job's tail has been trimmed, writing its extension
            # would evict useful blocks to make room for an unreachable file.
            if (
                parent is not None
                and parent not in by_path
                and (parent in self._orphans or not self._stored_or_pending(parent))
            ):
                if self._stored_or_pending(path):
                    self._orphans.add(path)
                else:
                    self._unlink(path)
                continue
            parent_hash = _block_hash(parent) if parent is not None else None
            indices.append(i)
            paths.append(path)
            parents.append(parent_hash)
            size = self._file_size(key, parent_hash)
            if trailers:
                size += sum(map(len, trailers.get(path, ())))
            by_path[path] = (size, key)
        if len(paths) != len(job_metadata.keys):
            # Only publish stored events and lookup hits for the retained keys.
            job_metadata = TieringTransferJob(
                job_metadata.job_id,
                job_metadata.req_context,
                is_promotion=False,
                keys=[by_path[path][1] for path in paths],
                chunk_ids=job_metadata.chunk_ids[indices],
            )
        # Pin and refresh the entire checkpoint through completion, including
        # unchanged groups. Reserve and write only the missing files.
        self._store_job_paths[job_metadata.job_id] = (
            {**retained, **by_path} if retained else by_path
        )
        if self._max_store_bytes:
            reserve = sum(size for size, _ in by_path.values())
            target = self._max_store_bytes - reserve
            if self._store_bytes > target:
                # Don't evict the prefix to make room for its own extension.
                self._evict_to(target, protected=self._touch(paths))
        self._submit_store_io(
            job_metadata, paths, parents=parents, resident=resident, trailers=trailers
        )

    def submit_load(self, job_metadata: TransferJob) -> None:
        # vLLM claims a promotion's chunks on the load thread, so its keys
        # are known only then. Pin every requested key until the job finishes;
        # a key the claim drops only gets an LRU touch.
        paths = [path for path, _ in self._job_blocks(job_metadata)]
        self._load_job_paths[job_metadata.job_id] = paths
        self._load_req_ids[job_metadata.job_id] = job_metadata.req_context.req_id
        job_id = job_metadata.job_id
        # A promotion may lose some claims. Allocate once on a load worker,
        # then share its compact offsets across all tasks for this job.
        n_tasks = min(
            self._io_tasks_per_job, max(1, len(paths) // _MIN_BLOCKS_PER_TASK)
        )
        lock = threading.Lock()
        plan = None

        def load(index: int) -> None:
            nonlocal plan
            with lock:
                if plan is None:
                    try:
                        ready = self._materialize_under_lock(job_metadata)
                        keys = list(job_metadata.keys) if ready else []
                        actual = [self.file_mapper.get_file_name(key) for key in keys]
                        offsets = (
                            [
                                int(cid) * self.block_size_bytes
                                for cid in job_metadata.chunk_ids
                            ]
                            if ready
                            else []
                        )
                        sizes = [self._payload_size(key) for key in keys]
                        self._load_job_keys[job_id] = keys
                        self._job_payloads[job_id] = sum(sizes), keys
                        plan = actual, offsets, sizes
                    except Exception as exc:
                        self._job_errors[job_id] = exc
                        plan = ([], [], [])
                        raise
                actual, offsets, sizes = plan
            start = index * len(actual) // n_tasks
            stop = (index + 1) * len(actual) // n_tasks
            for size, run in groupby(sizes[start:stop]):
                end = start + len(list(run))
                self._load_run(
                    job_metadata, start, actual[start:end], offsets[start:end], size
                )
                start = end

        self._pool.enqueue_load(
            job_id, n_tasks, [partial(load, i) for i in range(n_tasks)]
        )

    def _record_load_failure(self, job_id: int, index: int, exc: Exception) -> None:
        """Only the earliest failed block ends the verified prefix."""
        with self._load_failure_lock:
            previous = self._load_progress.get(job_id)
            if previous is not None and previous <= index:
                return
            self._load_progress[job_id] = index
            if isinstance(exc, block_io.CorruptBlockError):
                self._corrupt_loads[job_id] = str(exc)
            else:
                self._corrupt_loads.pop(job_id, None)

    def _load_run(self, job, start, paths, offsets, size):
        """Publish a verified prefix even when one file in the run fails."""
        try:
            if self.file_slots is None:
                block_io.load_blocks(paths, self._primary_kv_view, offsets, size)
                return
            draft = self.stream_region.draft if self.stream_region else None
            for path in paths:
                slot = int(job.chunk_ids[start])
                if draft is not None:
                    self.file_slots[slot] = block_io.verify_file(
                        path, size, max_extra=draft.max_snapshot_bytes
                    )
                else:
                    self.file_slots[slot] = block_io.verify_file(path, size)
                start += 1
        except Exception as exc:
            failed = start + getattr(exc, "num_succeeded", 0)
            self._record_load_failure(job.job_id, failed, exc)
            raise

    def _submit_store_io(
        self,
        job: TransferJob,
        paths: list[str],
        *,
        parents: list[bytes | None],
        resident=None,
        trailers=None,
    ) -> None:
        """Mirror upstream's job tracking so it still handles completion and misses.

        Its block count assumes fixed-size files, so track transfer bytes directly.
        Each task handles size runs within a contiguous range of keys.
        """
        job_id = job.job_id
        keys = list(job.keys)
        sizes = [self._payload_size(key) for key in keys]
        view = self._primary_kv_view
        stride = self.block_size_bytes
        if resident is not None:
            pool, rows = resident
            stride = rows.strides[0]
            view = memoryview(rows)
        offsets = [int(cid) * stride for cid in job.chunk_ids]

        def task(start: int, stop: int) -> None:
            for size, run in groupby(sizes[start:stop]):
                end = start + len(list(run))
                block_io.store_blocks(
                    paths[start:end],
                    view,
                    offsets[start:end],
                    size,
                    parents=parents[start:end],
                    streaming=self.file_slots is not None,
                    **({"trailers": trailers} if trailers else {}),
                )
                start = end

        # Even a fully trimmed store needs one task to publish completion.
        n_tasks = min(self._io_tasks_per_job, max(1, len(keys) // _MIN_BLOCKS_PER_TASK))
        bounds = [i * len(keys) // n_tasks for i in range(n_tasks + 1)]
        tasks = []
        if resident is not None:
            self._direct_writes.add(job_id)
            # A page stays readable after unpinning until BlockPool reassigns
            # it. The file worker only sees immutable bytes, never MLX objects.
            for start, stop in pairwise(bounds):
                blocks = [pool.blocks[int(i)] for i in job.chunk_ids[start:stop]]
                done = _PageRead()
                pool.touch(blocks)
                pool.unpin_blocks(blocks, done)

                def write(start=start, stop=stop, done=done):
                    try:
                        task(start, stop)
                    finally:
                        done.set()

                tasks.append(write)
        else:
            tasks = [partial(task, start, stop) for start, stop in pairwise(bounds)]
        extra = (
            sum(sum(map(len, trailers.get(path, ()))) for path in paths)
            if trailers
            else 0
        )
        self._job_payloads[job_id] = sum(sizes) + extra, keys
        self._store_jobs[job_id] = job
        self._pool.enqueue_store(job_id, n_tasks, tasks)
