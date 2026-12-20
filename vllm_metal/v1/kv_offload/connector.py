# SPDX-License-Identifier: Apache-2.0
"""OffloadingConnector that registers Metal's ``KVCacheStorage``.

Upstream's worker copies through a CUDA-only engine, so the Metal spec
supplies the worker that upstream's registration builds; the scheduler side
is inherited. No mlx import here: the scheduler process loads this module.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, ClassVar

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    MambaSpec,
    iter_layer_specs,
)

from vllm_metal.v1.kv_offload.config import AUTO_OFFLOAD_KEY
from vllm_metal.v1.kv_offload.fs_tier import (
    HYBRID_LAYOUT_KEY,
    HYBRID_PAGE_BYTES_KEY,
    hybrid_page_layout,
    layout_signature,
)
from vllm_metal.v1.kv_offload.persistence import PrefixPersistence
from vllm_metal.v1.kv_offload.spec import (
    MetalTieringManager,
    MetalTieringOffloadingSpec,
)

if TYPE_CHECKING:
    from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker


def validate_metal_support(kv_cache_config: KVCacheConfig) -> None:
    pages, blocks = set(), set()
    for group_id in get_offloading_group_ids(kv_cache_config):
        group = kv_cache_config.kv_cache_groups[group_id]
        if any(name.startswith("draft_layers.") for name in group.layer_names):
            raise NotImplementedError("Cannot offload draft KV (--speculative-config)")
        blocks.add(group.kv_cache_spec.block_size)
        for spec in iter_layer_specs(group.kv_cache_spec):
            if isinstance(spec, MambaSpec):
                if spec.mamba_cache_mode != "align":
                    raise NotImplementedError("Mamba requires mamba_cache_mode='align'")
            elif not isinstance(spec, FullAttentionSpec) or isinstance(
                spec, HiddenStateCacheSpec
            ):
                raise NotImplementedError(f"Metal cannot offload {type(spec).__name__}")
            pages.add(spec.page_size_bytes)
            blocks.add(spec.block_size)
    for values, field in ((pages, "page_size_bytes"), (blocks, "block_size")):
        if len(values) != 1:
            raise NotImplementedError(f"Require uniform {field}; got {sorted(values)}")


class MetalOffloadingConnector(OffloadingConnector):
    # The uni executor runs these in the worker's process, one per engine id.
    _scheduler_connectors: ClassVar[
        weakref.WeakValueDictionary[str, MetalOffloadingConnector]
    ] = weakref.WeakValueDictionary()

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        from vllm_metal.patches.qwen4_registry import is_qwen4_mtp
        from vllm_metal.v1.kv_offload.mtp_history import HistoryLayout

        self._persistence: PrefixPersistence | None = None
        self.history_layout = None
        # The worker builds the connector before it allocates the KV cache.
        if role == KVConnectorRole.WORKER:
            validate_metal_support(kv_cache_config)
            if vllm_config.model_config.is_hybrid:
                # Scheduler specs lose per-layer state dtypes when flattened.
                extra = vllm_config.kv_transfer_config.kv_connector_extra_config
                layout = HistoryLayout.plan(vllm_config, kv_cache_config)
                self.history_layout = layout
                signature = layout_signature(kv_cache_config)
                if layout is not None:
                    signature += f"-mtp1-{layout.heads}-{layout.dim}-{layout.raw}-{layout.hidden}"
                extra[HYBRID_LAYOUT_KEY] = signature
                extra[HYBRID_PAGE_BYTES_KEY] = hybrid_page_layout(
                    kv_cache_config, layout.extra if layout else None
                )
        self._before_gather: Callable[[Sequence[int]], None] | None = None
        super().__init__(vllm_config, role, kv_cache_config)
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        assert kv_transfer_config.engine_id is not None
        self._engine_id = kv_transfer_config.engine_id
        if role == KVConnectorRole.SCHEDULER:
            if is_qwen4_mtp(vllm_config.speculative_config):
                # Local CoW may reuse sub-page prefixes. Only a complete
                # page has a committed draft history and boundary HC. Keep
                # the scheduler's aligned recurrent hand-offs enabled.
                scheduler = self.connector_scheduler
                assert scheduler is not None
                scheduler.config = scheduler.config._replace(
                    supports_partial_tail=False
                )
                if (
                    kv_transfer_config.kv_connector_extra_config.get(AUTO_OFFLOAD_KEY)
                    and isinstance(scheduler.manager, MetalTieringManager)
                    and len(scheduler.manager.secondary_tiers) == 1
                    and scheduler.manager.secondary_tiers[0].file_slots is not None
                ):
                    # Only publish complete terminal checkpoints on disk.
                    scheduler.config = scheduler.config._replace(retention_interval=0)
                    self._persistence = PrefixPersistence(scheduler)
            self._scheduler_connectors[self._engine_id] = self

    def reset_cache(self):
        if self._persistence is not None:
            self._persistence.reset()
        return super().reset_cache()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        policy = self._persistence
        if policy is not None and policy.local_only(request, num_computed_tokens):
            return 0, False
        result = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if policy is not None and result[0] is not None:
            policy.before_alloc(request, num_computed_tokens)
        return result

    def drain_archive(self, *, persist: bool = False) -> None:
        """Fence reads of resident KV before releasing its backing storage."""
        owner = self._scheduler_connectors.get(self._engine_id)
        if owner is not None and owner._persistence is not None:
            scheduler = owner.connector_scheduler
            with scheduler._manager_locked():
                if persist:
                    owner._persistence.persist()
                scheduler.manager.secondary_tiers[0].drain_jobs()

    def shutdown(self):
        self.drain_archive(persist=True)
        super().shutdown()

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        if self._persistence is not None:
            self._persistence.pool = kv_cache_manager.block_pool

    def build_connector_meta(self, scheduler_output):
        build = super().build_connector_meta
        if self._persistence is None:
            return build(scheduler_output)
        return self._persistence.build(scheduler_output, build)

    def register_kv_caches(self, kv_caches) -> None:
        from vllm_metal.attention.caches.storage import KVCacheStorage

        assert self.connector_worker is not None
        if not isinstance(kv_caches, KVCacheStorage):
            raise TypeError(
                "MetalOffloadingConnector.register_kv_caches expects the "
                f"runtime's KVCacheStorage, got {type(kv_caches).__name__}"
            )
        spec = self.connector_worker.spec
        if not isinstance(spec, MetalTieringOffloadingSpec):
            raise TypeError(
                "MetalOffloadingConnector requires MetalTieringOffloadingSpec "
                f"(got {type(spec).__name__}); check kv_connector_extra_config"
            )
        spec.bind_storage(kv_caches, before_gather=self._before_gather)
        self.connector_worker.register_kv_caches(kv_caches.tensors)

    def idle_step(self, output) -> bool:
        """A missing job on the current step alone does not imply an idle worker."""
        meta = output.kv_connector_metadata
        if (
            not isinstance(meta, OffloadingConnectorMetadata)
            or meta.load_jobs
            or meta.store_jobs
            or meta.jobs_to_flush
            or output.finished_req_ids
            or output.preempted_req_ids
        ):
            return False
        wrapper = self.connector_worker
        if wrapper is None or wrapper._unsubmitted_store_jobs or wrapper._load_jobs:
            return False
        worker = self._metal_worker()
        return worker is not None and not worker.has_transfers()

    def set_before_gather(self, callback: Callable[[Sequence[int]], None]) -> None:
        self._before_gather = callback

    def release_host_pool(self) -> None:
        """Free the host pool for sleep mode.

        vLLM resets the connector first only with ``reset_connector=True``.
        Reset it here either way, so no offload hit outlives the freed pages.
        This departs from upstream, which keeps the offloaded blocks with
        ``False``: on unified memory the pool shares the RAM that sleep frees.
        Disk tiers keep their blocks either way.
        """
        if (worker := self._metal_worker()) is not None:
            self._scheduler_connectors[self._engine_id].reset_cache()
            worker.release_host_pool()

    def restore_host_pool(self) -> None:
        if (worker := self._metal_worker()) is not None:
            worker.restore_host_pool()

    def _metal_worker(self) -> MetalKVOffloadWorker | None:
        # Worker side only, so importing mlx here is fine.
        from vllm_metal.v1.kv_offload.worker import MetalKVOffloadWorker

        if self.connector_worker is None:
            return None
        worker = self.connector_worker.worker
        return worker if isinstance(worker, MetalKVOffloadWorker) else None
