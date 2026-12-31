# SPDX-License-Identifier: Apache-2.0
"""TieringOffloadingSpec with the Metal shared region and worker.

Upstream owns tiering and pool sizing. Its private _manager cache lets us
wire the staging reports only once, when the tiers are created.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, override

import vllm.v1.kv_offload.tiering.spec as _tiering_spec_module
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingManager,
    OffloadingMetricMetadata,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from vllm_metal.v1.kv_offload.config import (
    AUTO_OFFLOAD_KEY,
    AUTO_POOL_KEY,
    request_chunk_count,
    uses_staging,
)
from vllm_metal.v1.kv_offload.fs_tier import HYBRID_LAYOUT_KEY, HYBRID_PAGE_BYTES_KEY
from vllm_metal.v1.kv_offload.primary_tier import MetalCPUPrimaryTierOffloadingManager

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion
    from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker


def route_fs_tiers_to_metal(extra_config: dict[str, Any]) -> None:
    """Point ``fs`` tier configs at the Metal subclass, in place.

    Uses upstream's ``module_path`` hook in ``SecondaryTierFactory``.
    """
    for tier in extra_config.get("secondary_tiers") or []:
        if isinstance(tier, dict) and tier.get("type") == "fs":
            tier["type"] = "MetalFileSystemTierManager"
            tier["module_path"] = "vllm_metal.v1.kv_offload.fs_tier"


class MetalTieringManager(TieringOffloadingManager):
    metal_config: OffloadingConfig

    @property
    def page_rows(self):
        return self.primary_tier._mmap_region.page_rows

    def archive_resident(self, pool, full, boundaries, hashes) -> bool:
        """Allocate a unique ID without reserving any primary slots."""
        rows = self.page_rows
        if rows is None:
            return False
        return self.secondary_tiers[0].archive_resident(
            self._next_job_id(), pool, rows, full, boundaries, hashes
        )

    @override
    def prepare_store(self, keys, req_context, *, trigger, drain=False):
        # Persisted chunks no longer occupy transient host slots. Don't
        # gather them from the GPU again on every in-memory prefix hit.
        # Promotions bypass this method and still allocate real slots.
        if len(self.secondary_tiers) == 1:
            keys = self.secondary_tiers[0].missing_store_keys(keys, req_context.req_id)
        return super().prepare_store(keys, req_context, trigger=trigger, drain=drain)


@contextmanager
def _metal_tiering(*, staging: bool) -> Iterator[None]:
    """Swap in the Metal region and optional staging primary during get_manager.

    Not re-entrant. The platform requires the uni executor for offloading, so
    only one engine runs per process.
    """
    from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion

    original_manager = _tiering_spec_module.TieringOffloadingManager
    original_region = _tiering_spec_module.SharedOffloadRegion
    original_primary = _tiering_spec_module.CPUPrimaryTierOffloadingManager
    _tiering_spec_module.SharedOffloadRegion = MetalSharedOffloadRegion
    if staging:
        _tiering_spec_module.TieringOffloadingManager = MetalTieringManager
        _tiering_spec_module.CPUPrimaryTierOffloadingManager = (
            MetalCPUPrimaryTierOffloadingManager
        )
    try:
        yield
    finally:
        _tiering_spec_module.TieringOffloadingManager = original_manager
        _tiering_spec_module.CPUPrimaryTierOffloadingManager = original_primary
        _tiering_spec_module.SharedOffloadRegion = original_region


class MetalTieringOffloadingSpec(TieringOffloadingSpec):
    """Host pool plus optional ``fs`` disk tiers, on Metal."""

    extra_config_keys = TieringOffloadingSpec.extra_config_keys | {
        AUTO_POOL_KEY,
        AUTO_OFFLOAD_KEY,
        HYBRID_LAYOUT_KEY,
        HYBRID_PAGE_BYTES_KEY,
    }

    _storage: KVCacheStorage | None = None
    _metal_worker: MetalKVOffloadWorker | None = None
    _before_gather: Callable[[Sequence[int]], None] | None = None

    def __init__(self, config: OffloadingConfig):
        self._staging = uses_staging(config.extra_config)
        route_fs_tiers_to_metal(config.extra_config)
        super().__init__(config)
        if self.stream_pages and self.extra_config.get(AUTO_POOL_KEY):
            # Concurrent promotions pin one file reference per destination
            # page until the worker completes the read. No host KV copy is
            # needed, so cover the shared target pool, not just one prefix.
            layout = self.extra_config[HYBRID_PAGE_BYTES_KEY]
            self.num_chunks = max(self.num_chunks, layout["num_blocks"])

    @property
    def stream_pages(self) -> bool:
        layout = self.config.extra_config.get(HYBRID_PAGE_BYTES_KEY)
        return bool(
            self._staging
            and len(self.secondary_tier_configs) == 1
            and layout
            and len(layout["page_bytes"]) == 1
            and self.blocks_per_chunk == 1
        )

    def _make_region(self, rank: int | None) -> MetalSharedOffloadRegion:
        from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion

        return MetalSharedOffloadRegion(
            engine_id=self.config.engine_id,
            num_chunks=self.num_chunks,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
        )

    def bind_storage(
        self,
        storage: KVCacheStorage,
        *,
        before_gather: Callable[[Sequence[int]], None] | None = None,
    ) -> None:
        """Bind the storage the worker copies, before its tensors register."""
        if self._storage is not None and self._storage is not storage:
            raise RuntimeError("KV offloading worker is bound to another KV storage")
        self._storage = storage
        self._before_gather = before_gather

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        """The bound storage's worker, resolving pointers in ``kv_caches``."""
        if self._storage is None:
            raise NotImplementedError(
                "Metal builds its worker from KVCacheStorage via "
                "MetalOffloadingConnector.register_kv_caches"
            )
        if self._metal_worker is None:
            # Imported here so the scheduler side never imports mlx.
            from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker

            self._metal_worker = MetalKVOffloadWorker(
                self._storage,
                kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                # One process, one worker rank (uni executor).
                region=self._make_region(rank=0),
                kv_bytes_per_chunk=self.kv_bytes_per_chunk,
                before_gather=self._before_gather,
                stream_pages=self.stream_pages,
                page_layout=self.config.extra_config.get(HYBRID_PAGE_BYTES_KEY),
            )
        return self._metal_worker

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager
        self._warn_if_pool_under_one_request()
        with _metal_tiering(staging=self._staging):
            manager = super().get_manager()
        if self._staging:
            assert isinstance(manager, MetalTieringManager)
            assert isinstance(
                manager.primary_tier, MetalCPUPrimaryTierOffloadingManager
            )
            manager.metal_config = self.config
            manager.primary_tier.track_persistence(manager.secondary_tiers)
            if self.stream_pages:
                tier = manager.secondary_tiers[0]
                tier.stream_region = manager.primary_tier._mmap_region
                tier.file_slots = tier.stream_region.file_slots
                logger.info("Streaming verified KV files into shared Metal pages")
            logger.info("KV offloading host pool runs in staging mode")
        elif self.secondary_tier_configs:
            logger.info(
                "KV offloading host pool keeps a RAM cache (keep_host_cache=true)"
            )
        return manager

    def _warn_if_pool_under_one_request(self) -> None:
        """Warn when the host pool holds less than one full-length request.

        vLLM stores a prefill step's chunks all or nothing, so a longer
        prompt may never be stored. With a disk tier, restoring a longer
        prompt stalled the request in testing. Related: vllm#62931.
        """
        if self.num_chunks <= 0:
            return
        request_chunks = request_chunk_count(
            self.config, self.config.model.max_model_len
        )
        if self.num_chunks >= request_chunks:
            return
        # Hundredths of a GiB, rounded up.
        min_size = -(-request_chunks * self.kv_bytes_per_chunk * 100 // 2**30)
        size = f"--kv-offloading-size to {min_size // 100}.{min_size % 100:02d} GiB"
        if self.extra_config.get(AUTO_POOL_KEY) is True:
            fix = (
                "This is the default pool. Use a shorter --max-model-len, or "
                f"set {size} or more if memory allows."
            )
        else:
            fix = f"Set {size} or more, or use a shorter --max-model-len."
        effect = "Prompts longer than the pool may not be stored."
        if self.secondary_tier_configs:
            effect += " A request restoring a longer prompt from disk can stall."
        logger.warning(
            "KV offloading host pool holds %d chunks, one --max-model-len "
            "request needs %d. %s %s",
            self.num_chunks,
            request_chunks,
            effect,
            fix,
        )

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        """Resolve tier metrics against the Metal fs tier.

        Upstream resolves tier classes here, outside ``get_manager``, so
        without this the Metal tier's metrics would not be registered.
        """
        route_fs_tiers_to_metal(extra_config)
        return super().build_metric_definitions(extra_config)
