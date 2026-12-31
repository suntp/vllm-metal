# SPDX-License-Identifier: Apache-2.0
"""OffloadingConnector that registers Metal's ``KVCacheStorage``.

Upstream's worker copies through a CUDA-only engine, so the Metal spec
supplies the worker that upstream's registration builds; the scheduler side
is inherited. No mlx import here: the scheduler process loads this module.
"""

from __future__ import annotations

import sys
import time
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
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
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


def _distinct_specs(group: KVCacheGroup) -> tuple[KVCacheSpec, ...]:
    """The group's distinct specs, in layer order."""
    return tuple(dict.fromkeys(group.kv_cache_specs.values()))


def validate_metal_support(kv_cache_config: KVCacheConfig) -> None:
    pages, blocks = set(), set()
    for group_id in get_offloading_group_ids(kv_cache_config):
        group = kv_cache_config.kv_cache_groups[group_id]
        if any(name.startswith("draft_layers.") for name in group.layer_names):
            raise NotImplementedError("Cannot offload draft KV (--speculative-config)")
        blocks.add(group.block_size)
        for spec in _distinct_specs(group):
            if isinstance(spec, MambaSpec):
                if (
                    group.manager_cls is not MambaManager
                    or not group.manager_config.params.enable_prefix_caching
                ):
                    raise NotImplementedError("Mamba requires prefix caching")
            elif (
                group.manager_cls is not FullAttentionManager
                or not isinstance(spec, AttentionSpec)
                or isinstance(spec, HiddenStateCacheSpec)
            ):
                raise NotImplementedError(
                    f"Metal cannot offload {group.manager_cls.__name__} with {type(spec).__name__}"
                )
            pages.add(spec.page_size_bytes)
            blocks.add(spec.block_size)
    for values, field in ((pages, "page_size_bytes"), (blocks, "block_size")):
        if len(values) != 1:
            raise NotImplementedError(f"Require uniform {field}; got {sorted(values)}")


def _private_tail_pages(config, storage) -> int:
    """One writable page per prefix-cacheable group for each follower."""
    followers = config.scheduler_config.max_num_seqs - 1
    return followers * len(storage.config.prefix_cacheable_group_ids)


def _stage_next_pages(storage, owner, demand: int) -> None:
    """Peek at vLLM's actual allocation order without claiming any blocks."""
    manager = getattr(owner, "_kv_cache_manager", None)
    if (
        manager is None
        or not demand
        or storage.resident_blocks >= storage.config.num_blocks
    ):
        return
    pool = manager.block_pool
    block = pool.free_block_queue.fake_free_list_head.next_free_block
    high = -1
    for _ in range(min(pool.get_num_free_blocks(), demand)):
        high = max(high, block.block_id)
        block = block.next_free_block
    # Do not pin a distant, isolated free page or a second growth window.
    if (
        storage.resident_blocks
        <= high
        < storage.resident_blocks + storage.growth_blocks
    ):
        storage.prepare_growth(high + 1)


class _ColdPrefills:
    """Coalesce cold misses without waiting on a hit or sleeping in the scheduler."""

    def __init__(self) -> None:
        self._group: set[str] = set()
        self._pending: set[str] = set()
        self._deadline: float | None = None
        self._hold = False

    def join_misses(self, group: set[str]) -> None:
        # Defer only the first step with a completed miss. Asynchronous
        # partial-tail probes may span several otherwise empty steps.
        if group != self._group:
            self._pending = group.copy() if group.isdisjoint(self._group) else set()
            self._group = group
        self._hold = len(group) > 1 and self._pending == group

    def begin_step(self, group: set[str]) -> None:
        # Freeze eligibility for the whole step, including reordered queues.
        if group != self._group:
            self._hold = len(group) > 1 and group.isdisjoint(self._group)
            self._group = group
            self._pending = group.copy()
            # All peers can return pending on their first probe. Bound the
            # retry window from dispatch, even if no miss is ready yet.
            self._deadline = (
                time.monotonic() + sys.getswitchinterval() if self._hold else None
            )
        else:
            self._hold = (
                bool(self._pending)
                and self._deadline is not None
                and time.monotonic() < self._deadline
            )

    def defer(self, request_id: str) -> bool:
        if not self._hold or request_id not in self._group:
            return False
        self._pending.discard(request_id)
        return True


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
        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
        from vllm_metal.v1.kv_offload.mtp_history import HistoryLayout

        self._persistence: PrefixPersistence | None = None
        self._cold_prefills = _ColdPrefills()
        self._finishing: set[str] = set()
        self._joining: set[str] = set()
        self.history_layout = None
        # The worker builds the connector before it allocates the KV cache.
        if role == KVConnectorRole.WORKER:
            validate_metal_support(kv_cache_config)
            if vllm_config.model_config.is_hybrid:
                # Scheduler specs lose per-layer state dtypes when flattened.
                assert vllm_config.kv_transfer_config is not None
                extra = vllm_config.kv_transfer_config.kv_connector_extra_config
                layout = HistoryLayout.plan(vllm_config, kv_cache_config)
                self.history_layout = layout
                signature = layout_signature(kv_cache_config)
                from vllm_metal.patches.qwen4_registry import is_qwen4_dflash

                spec = vllm_config.speculative_config
                if spec is not None and is_qwen4_dflash(spec):
                    from vllm_metal.v1.kv_offload.fs_tier import draft_signature

                    signature += draft_signature(spec.model)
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
            scheduler = self.connector_scheduler
            assert scheduler is not None
            verifier = uses_qwen4_verifier(vllm_config.speculative_config)
            if verifier:
                # Only whole pages carry committed draft history.
                scheduler.config = scheduler.config._replace(
                    supports_partial_tail=False
                )
            # Plain async prefill may export several partial checkpoints
            # together. Reuse the resident archive instead of immediately
            # gathering every handoff in front of the first decode.
            plain_tails = (
                vllm_config.speculative_config is None
                and vllm_config.scheduler_config.async_scheduling
                and scheduler.config.supports_partial_tail
                and not scheduler.config.num_hash_lookahead_tokens
                and scheduler.config.cache_hit_alignment_tokens
                == scheduler.config.tokens_per_hash
            )
            if (
                (verifier or plain_tails)
                and kv_transfer_config.kv_connector_extra_config.get(AUTO_OFFLOAD_KEY)
                and isinstance(scheduler.manager, MetalTieringManager)
                and len(scheduler.manager.secondary_tiers) == 1
                and scheduler.manager.secondary_tiers[0].file_slots is not None
            ):
                if verifier:
                    scheduler.config = scheduler.config._replace(retention_interval=0)
                self._persistence = PrefixPersistence(
                    scheduler,
                    batch_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                )
            self._scheduler_connectors[self._engine_id] = self

    @property
    def _whole_page_policy(self) -> PrefixPersistence | None:
        policy = self._persistence
        return (
            policy
            if policy and not policy.scheduler.config.supports_partial_tail
            else None
        )

    @property
    def requires_full_checkpoint(self) -> bool:
        return self._whole_page_policy is not None

    def reset_cache(self):
        self._cold_prefills.begin_step(set())
        self._joining = set()
        self._finishing.clear()
        if self._persistence is not None:
            self._persistence.reset()
        return super().reset_cache()

    def plan_idle_prefills(self, requests) -> None:
        if self.requires_full_checkpoint:
            self._cold_prefills.begin_step({r.request_id for r in requests})
        else:
            self._joining = set()

    def plan_finishing_prefills(self, group: set[str]) -> None:
        self._joining = group
        self._cold_prefills.join_misses(group)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        policy = self._persistence
        whole_pages = self._whole_page_policy
        if whole_pages and whole_pages.local_only(request, num_computed_tokens):
            return 0, False
        result = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if result[0] is None:
            return result

        rid = request.request_id
        cold = not num_computed_tokens and not result[0]
        joining = cold and rid in self._joining
        if cold and (whole_pages or joining) and self._cold_prefills.defer(rid):
            return None, False
        if policy is not None:
            if joining and not request.resumable:
                self._finishing.add(rid)
            elif self._finishing:
                self._finishing.discard(rid)
            policy.before_alloc(request, num_computed_tokens)
        return result

    def drain_archive(self, *, persist: bool = False) -> None:
        """Fence reads of resident KV before releasing its backing storage."""
        owner = self._scheduler_connectors.get(self._engine_id)
        if owner is not None and owner._persistence is not None:
            scheduler = owner.connector_scheduler
            assert scheduler is not None
            manager = scheduler.manager
            assert isinstance(manager, MetalTieringManager)
            with scheduler._manager_locked():
                if persist:
                    owner._persistence.persist()
                manager.secondary_tiers[0].drain_jobs()
                if persist:
                    # Waiting for the I/O pool doesn't publish completions.
                    # No next scheduler step will charge the last archives
                    # and enforce the disk cap after shutdown.
                    manager._process_finished_jobs()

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
        if self.requires_full_checkpoint:
            return self._persistence.build(scheduler_output, build)
        if not self._finishing:
            return build(scheduler_output)
        try:
            return self._persistence.build(scheduler_output, build, self._finishing)
        finally:
            self._finishing.difference_update(scheduler_output.finished_req_ids)
            self._finishing.difference_update(scheduler_output.preempted_req_ids or ())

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

    def _stage_decode_pages(self, storage, output) -> None:
        """Stage only on real admissions and transitions to generation."""
        owner = self._scheduler_connectors.get(self._engine_id)
        if owner is None or owner.connector_scheduler is None:
            return
        statuses = owner.connector_scheduler._req_status
        stride = storage.config.kv_cache_groups[0].block_size
        arriving = {r.req_id for r in output.scheduled_new_reqs}
        demand = 0
        for rid, rows in output.num_scheduled_tokens.items():
            state = statuses.get(rid)
            if rows <= 1 or state is None:
                continue
            req = state.req
            # Include outstanding prompt pages only on admission. Repeating
            # the lookahead on every chunk would advance the window forever.
            if rid in arriving and req.num_computed_tokens < req.num_prompt_tokens:
                demand += cdiv(req.num_prompt_tokens, stride) - cdiv(
                    req.num_computed_tokens, stride
                )
            # The first sampled token needs no additional KV slot.
            elif (
                req.num_computed_tokens == req.num_prompt_tokens
                and req.max_tokens - 1 > -req.num_prompt_tokens % stride
            ):
                demand += 1
        _stage_next_pages(
            storage,
            owner,
            min(
                storage.growth_blocks,
                demand * len(storage.config.prefix_cacheable_group_ids),
            ),
        )

    def prepare_residency(self, runtime, output) -> None:
        """Apply the scheduler's actual page demand before CoW and zeroing."""
        storage = runtime.storage
        if not storage.elastic:
            return
        high = max(output.new_block_ids_to_zero or (), default=-1)
        # Detached state blocks need residency even when zeroing is elided.
        for group in (output.mamba_prefill_checkpoints or {}).values():
            for _, target in group.values():
                high = max(high, target)
        for cuts in getattr(output, "metal_prompt_checkpoints", {}).values():
            for _, targets in cuts:
                high = max(high, max(targets))
        for src, dst in output.kv_cache_block_copies or ():
            high = max(high, src, dst)
        for req in output.scheduled_new_reqs:
            for ids in req.block_ids:
                high = max(high, max(ids, default=-1))
        for groups in output.scheduled_cached_reqs.new_block_ids:
            for ids in groups or ():
                high = max(high, max(ids, default=-1))
        if high >= storage.resident_blocks:
            # The issued IDs are authoritative. Use the remaining prompt
            # only as lookahead to amortize imports during long prefills.
            owner = self._scheduler_connectors.get(self._engine_id)
            policy = owner._whole_page_policy if owner is not None else None
            pending = (
                policy.pending_pages(
                    output.num_scheduled_tokens,
                    window=storage.growth_blocks,
                    copy_pages=_private_tail_pages(self._vllm_config, storage),
                )
                if policy
                else 0
            )
            storage.ensure_resident(high + 1, pending=pending)
        elif high >= 0 and output.total_num_scheduled_tokens > len(
            output.num_scheduled_tokens
        ):
            self._stage_decode_pages(storage, output)
        if (
            not output.finished_req_ids
            or output.total_num_scheduled_tokens
            or high >= 0
        ):
            return
        owner = self._scheduler_connectors.get(self._engine_id)
        policy = owner._whole_page_policy if owner is not None else None
        if policy is None:
            return
        pool = policy.pool
        if pool is None or policy.scheduler._req_status:
            return
        # Preserve all local prefix matches, including partial hash aliases.
        keep = storage.resident_blocks
        while keep > 0:
            block = pool.blocks[keep - 1]
            if (
                block.ref_cnt
                or block.block_hash is not None
                or block.block_id in pool.cached_block_hashes_by_block
                or block.block_id in pool._reuse_watchers
            ):
                break
            keep -= 1
        # A partial checkpoint needs a private tail in each cache group
        # for each follower. Only restore the existing growth window if
        # even that initial wave would run into a residency change.
        target = min(
            storage.config.num_blocks,
            max(storage.initial_blocks, keep + storage.growth_blocks),
        )
        if target > storage.resident_blocks:
            copies = _private_tail_pages(self._vllm_config, storage)
            if storage.resident_blocks - keep >= copies:
                return
        elif target == storage.resident_blocks or pool.get_usage():
            # Never release pages still fenced by asynchronous copies.
            return
        runtime.materialize_pending_state()
        storage.resize_residency(target)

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

    def bind_draft_snapshots(self, proposer) -> None:
        worker = self._metal_worker()
        if (
            worker is not None
            and worker.region is not None
            and worker._reads is not None
        ):
            worker.region.bind_draft(proposer)
            proposer.archive_prefixes = True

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
