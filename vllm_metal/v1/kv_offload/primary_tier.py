# SPDX-License-Identifier: Apache-2.0
"""Release persisted Metal host chunks after their last reader finishes.

Upstream private dependencies: _mmap_region for page advice, _policy,
_free_chunk and _num_evictable_cache_chunks for targeted eviction.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, override

from vllm.v1.kv_offload.base import (
    OffloadingEvent,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager

from vllm_metal.v1.kv_offload.fs_tier import MetalFileSystemTierManager

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager

    from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion


class MetalCPUPrimaryTierOffloadingManager(CPUPrimaryTierOffloadingManager):
    """A staging pool with ordinary cache retention for unpersisted chunks."""

    _mmap_region: MetalSharedOffloadRegion
    _persisted: tuple[set[OffloadKey], ...] = ()

    def track_persistence(self, tiers: list[SecondaryTierManager]) -> None:
        # Each tier adds its own completed keys and revokes them on file removal.
        # The tiering manager serializes both sides under its lock.
        self._persisted = tuple(set() for _ in tiers)
        for tier, persisted in zip(tiers, self._persisted, strict=True):
            assert isinstance(tier, MetalFileSystemTierManager)
            tier.persisted_staging_keys = persisted

    def _forget(self, keys: Collection[OffloadKey]) -> None:
        for persisted in self._persisted:
            persisted.difference_update(keys)

    @override
    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        # Also prepare_write for promotions. Neither writer sees the slots yet.
        result = super().prepare_store(keys, req_context)
        if result is not None and result.keys_to_store:
            self._forget(result.evicted_keys)
            assert isinstance(result.store_spec, CPULoadStoreSpec)
            self._mmap_region.reuse_chunks(result.store_spec.chunk_ids)
        return result

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        super().complete_store(keys, req_context, success)
        if not success:
            self._forget(keys)

    @override
    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        # Also complete_read for cascades. A promotion's complete_write reaches
        # zero before its first reader can pin it, so only release here.
        super().complete_load(keys, req_context)
        if not self._persisted:
            return
        removed = []
        chunk_ids = []
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.ref_cnt != 0:
                continue
            if not all(key in persisted for persisted in self._persisted):
                continue
            self._policy.remove(key)
            self._free_chunk(chunk)
            removed.append(key)
            chunk_ids.append(chunk.chunk_id)

        if not removed:
            return
        self._num_evictable_cache_chunks -= len(removed)
        self._forget(removed)
        if self.events is not None:
            self.events.append(
                OffloadingEvent(keys=removed, medium=self.medium, removed=True)
            )
        self._mmap_region.release_chunks(chunk_ids)

    @override
    def reset_cache(self) -> None:
        super().reset_cache()
        self._mmap_region.file_slots.clear()
        for persisted in self._persisted:
            persisted.clear()
