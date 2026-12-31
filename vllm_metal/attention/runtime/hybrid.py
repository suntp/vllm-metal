# SPDX-License-Identifier: Apache-2.0
"""Paged attention and state-family execution for hybrid models.

The family plan supplies layer roles and wrappers. vLLM supplies the shared
physical allocation and scheduler-owned block IDs for both state and KV.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.caches.qsa import QSAPagedCache, commit_verify_tails
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
from vllm_metal.attention.impls.gdn_spec import (
    apply_spec_decode_acceptance,
    commit_gdn_pairs,
)
from vllm_metal.attention.impls.mla import (
    MLAPagedAttentionWrapper,
    is_mla_attention,
)
from vllm_metal.attention.impls.ple import PLEPagedWrapper, apply_ple_verify_acceptance
from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper
from vllm_metal.attention.impls.qwen4_prefill import install_qwen4_prefill
from vllm_metal.attention.impls.sdpa import is_sdpa
from vllm_metal.attention.impls.sdpa_wrapper import (
    SDPAPagedAttentionWrapper,
)
from vllm_metal.attention.patching import DEFAULT_ATTN_ATTR_NAMES, walk_and_wrap
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.attention.runtime.hybrid_plan import (
    HybridRuntimePlan,
    StateComponentPlan,
)
from vllm_metal.attention.state import AlignStateManager

if TYPE_CHECKING:
    from vllm_metal.v1.spec_decode import PagedDecodeSegment

logger = init_logger(__name__)


class HybridPagedAttentionRuntime(PagedAttentionRuntimeBase):
    """Execute attention and state layers through their registered wrappers."""

    def __init__(
        self,
        *,
        hybrid_plan: HybridRuntimePlan,
        dtype: mx.Dtype,
        prefix_caching: bool = False,
        qwen4_mtp_max_seqs: int = 0,
        kv_residency: tuple[int, int] | None = None,
    ) -> None:
        self._hybrid_plan = hybrid_plan
        self._kv_residency = kv_residency
        self._qwen4_mtp_max_seqs = qwen4_mtp_max_seqs
        self._retained_rows: tuple[tuple[str, int, int], ...] = ()
        self._dtype = dtype
        self._prefix_caching = prefix_caching
        for component in hybrid_plan.state_components:
            family = component.family
            if prefix_caching and not family.supports_prefix_caching:
                raise NotImplementedError(
                    "hybrid paged attention does not support prefix caching for "
                    f"the {family.label!r} state family"
                )
        self._cache = None
        self._state_caches: tuple[PagedStateCache, ...] = ()
        self._state_manager: AlignStateManager | None = None
        self._scheduler_group_indices: tuple[int, ...] = ()
        self._group_block_sizes: tuple[int, ...] = ()
        self.ple_prefetchers: list[PLEPagedWrapper] = []
        self.ple_decode: PLEPagedWrapper | None = None

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        """Use the upstream allocation for both KV and recurrent state."""
        self.storage = KVCacheStorage(config, residency=self._kv_residency)
        layer_plan = self._hybrid_plan.layers
        attention_names = [
            f"layers.{i}.self_attn" for i in layer_plan.attention_indices
        ]
        if self._hybrid_plan.qsa_indexer is not None:
            self._cache = QSAPagedCache(self.storage, attention_names)
            self._scheduler_group_indices = self._cache.scheduler_groups
        else:
            self._bind_attention_cache(attention_names)
            self._scheduler_group_indices = tuple(
                i
                for i, group in enumerate(config.kv_cache_groups)
                if any(name in attention_names for name in group.layer_names)
            )
        self._group_block_sizes = tuple(
            config.kv_cache_groups[i].block_size for i in self._scheduler_group_indices
        )

        self._bind_state_caches(config)
        logger.info(
            "Hybrid shared cache: %d blocks, %.2f GiB backing for KV and state",
            config.num_blocks,
            self.storage.nbytes / (1 << 30),
        )

    @property
    def cache_binding_limit(self) -> int:
        """Cover the shared backing and a small amount of per-step metadata.

        MLX counts the full span of each first binding, even for sparse
        access. Use the pool's byte size as an upper bound on the element
        count. This is a submission threshold, not an allocation.
        """
        return (self.storage.nbytes >> 20) + 64

    def _bind_attention_cache(self, names: list[str]) -> None:
        mla_layers = [
            isinstance(self.storage.specs[name], MLAAttentionSpec) for name in names
        ]
        if all(mla_layers):
            self._cache = MLAPagedLatentCache.from_upstream(self.storage, names)
        elif any(mla_layers):
            raise NotImplementedError(
                "hybrid models mixing MLA and standard attention are not supported"
            )
        else:
            self._cache = MetalPagedKVCache.from_upstream(
                self.storage, names, dtype=self._dtype
            )

    def _bind_state_caches(self, config: KVCacheConfig) -> None:
        component_names = [
            component.cache_names for component in self._hybrid_plan.state_components
        ]
        state_names = {name for names in component_names for name in names}
        self._state_group_indices = tuple(
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(name in state_names for name in group.layer_names)
        )
        group_ordinals = {
            name: ordinal
            for ordinal, group_id in enumerate(self._state_group_indices)
            for name in config.kv_cache_groups[group_id].layer_names
        }
        state_specs = [self.storage.specs[name] for name in state_names]
        if any(not isinstance(spec, MambaSpec) for spec in state_specs):
            raise ValueError("Hybrid state components require MambaSpec cache groups")
        layouts = {spec.block_size for spec in state_specs}
        if len(layouts) != 1:
            raise ValueError("Hybrid state groups must share block size")
        (block_size,) = layouts
        self._state_caches = tuple(
            PagedStateCache(
                self.storage.state_views(names),
                [group_ordinals[name] for name in names],
            )
            for names in component_names
        )
        self._state_manager = AlignStateManager(
            self._state_caches[0],
            block_size,
            prefix_caching=self._prefix_caching,
            auxiliary_caches=self._state_caches[1:],
        )

    def prefill_checkpoint(
        self, checkpoints: dict[int, dict[str, tuple[int, int]]], req_id: str
    ) -> tuple[int, tuple[int, ...]] | None:
        """Use the detached blocks reserved by the scheduler in state-group order."""
        rows = [
            checkpoints[group][req_id]
            for group in self._state_group_indices
            if req_id in checkpoints.get(group, {})
        ]
        if not rows:
            return None
        offset = rows[0][0]
        if len(rows) != len(self._state_group_indices) or any(
            position != offset or block <= 0 for position, block in rows
        ):
            raise RuntimeError("Inconsistent state groups for a prompt checkpoint")
        return offset, tuple(block for _, block in rows)

    def prefill_checkpoints(
        self,
        req_id: str,
        start: int,
        length: int,
        detached: dict[int, dict[str, tuple[int, int]]] | None,
        previous: tuple[int, tuple[int, ...]] | None,
    ) -> list[tuple[int, tuple[int, ...]]]:
        """Return the preceding hash and the final detached state in scan order."""
        cuts = []
        if previous is not None:
            boundary, targets = previous
            cuts.append((boundary - start, targets))
        if detached and (tail := self.prefill_checkpoint(detached, req_id)):
            cuts.append(tail)
        last = 0
        for offset, targets in cuts:
            if not last < offset < length or len(targets) != len(
                self._state_group_indices
            ):
                raise RuntimeError("Invalid prompt checkpoint order or layout")
            last = offset
        return cuts

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        """Return scheduler KV groups consumed by attention layers."""
        self._require_initialized("kv_scheduler_group_indices")
        return self._scheduler_group_indices

    def kv_group_block_sizes(self) -> tuple[int, ...]:
        """Return attention scheduler group page sizes."""
        self._require_initialized("kv_group_block_sizes")
        return self._group_block_sizes

    @property
    def _primary_layer_attr_names(self) -> tuple[str, ...]:
        # Some hybrids use the same mixer attribute for attention and state.
        return (*DEFAULT_ATTN_ATTR_NAMES, self._hybrid_plan.family.layer_name)

    def patch_state_layers(self, model: nn.Module) -> int:
        """Bind state modules independently of their attention siblings."""
        patched = 0
        self.ple_prefetchers.clear()
        if self.ple_decode is not None:
            self.ple_decode.close_decode_rows()
            self.ple_decode = None
        for index, (component, cache) in enumerate(
            zip(self._hybrid_plan.state_components, self._state_caches, strict=True)
        ):
            # Additional state can sit alongside the primary mixer.
            attr_names = (
                (component.family.layer_name,)
                if index
                else self._primary_layer_attr_names
            )
            patched += self._patch_state_component(model, component, cache, attr_names)
        return patched

    def _patch_state_component(
        self,
        model: nn.Module,
        component: StateComponentPlan,
        state_cache: PagedStateCache,
        attr_names: tuple[str, ...],
    ) -> int:
        family = component.family

        def wrap_state(layer_idx: int, module: Any) -> Any:
            cache_idx = component.layer_indices.index(layer_idx)
            if isinstance(module, family.wrapper_cls):
                module.rebind_state_cache(state_cache, cache_idx=cache_idx)
            elif family.is_state_module(module):
                module = family.wrapper_cls(module, layer_idx, cache_idx, state_cache)
            else:
                raise RuntimeError(
                    f"Hybrid patch_model: layer {layer_idx}.{family.layer_name} "
                    f"is planned as state but {type(module).__name__} is not a "
                    f"{family.label!r} state module."
                )
            if isinstance(module, PLEPagedWrapper):
                if module.prefetch_enabled:
                    self.ple_prefetchers.append(module)
                elif module.can_prefetch_decode and len(component.layer_indices) == 1:
                    self.ple_decode = module
            return module

        patched = walk_and_wrap(
            model,
            wrap_state,
            only_layers=list(component.layer_indices),
            attr_names=attr_names,
        )
        if patched != len(component.layer_indices):
            raise RuntimeError(
                f"Hybrid model is missing planned {family.label!r} modules"
            )
        # mlx-vlm's batch-invariant decode (Qwen4) reads the layer weights
        # directly, so single-token steps would bypass these wrappers.
        text_model: Any = getattr(model, "language_model", model)
        if callable(getattr(text_model, "_batch_invariant_decode", None)):
            text_model._batch_invariant_decode = None
        return patched

    def patch_model(self, model: nn.Module) -> int:
        attention_cache = self._require_initialized("patch_model")
        layer_plan = self._hybrid_plan.layers
        if isinstance(attention_cache, QSAPagedCache):
            install_qwen4_prefill(model, mtp=self._qwen4_mtp_max_seqs > 0)
        patched = self.patch_state_layers(model)

        def wrap_layer(layer_idx: int, attn: Any) -> Any:
            cache_idx = layer_plan.attention_cache_index(layer_idx)
            if isinstance(attention_cache, QSAPagedCache):
                layer_cache = attention_cache.layers[cache_idx]
                if isinstance(attn, QSAPagedAttentionWrapper):
                    attn.rebind_cache(layer_cache)
                    return attn
                if isinstance(attn, Qwen4ExpAttention):
                    return QSAPagedAttentionWrapper(attn, layer_cache)
                raise RuntimeError(
                    f"Hybrid patch_model: layer {layer_idx} needs Qwen4 QSA attention"
                )
            if isinstance(attention_cache, MLAPagedLatentCache):
                if isinstance(attn, MLAPagedAttentionWrapper):
                    attn.rebind_cache(attention_cache, cache_idx=cache_idx)
                    return attn
                if is_mla_attention(attn):
                    return MLAPagedAttentionWrapper(attn, cache_idx, attention_cache)
                raise RuntimeError(
                    f"Hybrid patch_model: layer {layer_idx} is an MLA layer in "
                    f"the hybrid plan but {type(attn).__name__} does not expose "
                    "the supported MLA interface."
                )
            if isinstance(attn, SDPAPagedAttentionWrapper):
                attn.rebind_cache(
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
                return attn
            if is_sdpa(attn):
                return SDPAPagedAttentionWrapper(
                    attn,
                    layer_idx,
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
            raise RuntimeError(
                f"Hybrid patch_model: layer {layer_idx} is an attention layer in "
                f"the hybrid plan but {type(attn).__name__} is not SDPA."
            )

        # Stateless layers keep their module; only plan-owned layers are probed.
        return patched + walk_and_wrap(
            model,
            wrap_layer,
            only_layers=list(layer_plan.attention_indices),
            attr_names=self._primary_layer_attr_names,
        )

    @property
    def kv_cache(self) -> MetalPagedKVCache | MLAPagedLatentCache | QSAPagedCache:
        return self._require_initialized("kv_cache")

    @property
    def slotless_kv_groups(self) -> frozenset[int]:
        cache = self.kv_cache
        return (
            cache.slotless_groups if isinstance(cache, QSAPagedCache) else frozenset()
        )

    @property
    def state_cache(self) -> PagedStateCache:
        if not self._state_caches:
            raise RuntimeError("state_cache accessed before initialize()")
        storage = self._state_caches[0]
        return storage.compact_input or storage

    def retain_decode_state(
        self,
        segments: Sequence[PagedDecodeSegment],
        next_positions: dict[str, int],
        *,
        retained: list[mx.array] | None = None,
    ) -> bool:
        """Fence compact state inside a block. Always publish checkpoints."""
        stride = self.state_checkpoint_stride
        from vllm_metal.v1.mtp_tree.scan import TreeTape

        tree = isinstance(self.state_cache.pending_replay.get(0), TreeTape)
        if (
            not stride
            or not segments
            or any(
                (
                    not tree
                    and (
                        s.num_query_tokens not in (1, 2)
                        or s.num_query_tokens != segments[0].num_query_tokens
                    )
                )
                or s.cache_start_pos % stride + s.num_query_tokens >= stride
                for s in segments
            )
        ):
            return False
        # Only interior steps, never a prefix checkpoint. The next scheduler
        # decision can always force the pending writes via the ordinary path.
        self._retained_rows = tuple(
            (s.req_id, next_positions[s.req_id], 0 if tree else s.num_query_tokens)
            for s in segments
        )
        outputs = list(self.storage.buffers)
        self.state_manager.extend_forward_eval_outputs(outputs, include_pools=False)
        if retained is None:
            mx.eval(*outputs)
        else:
            # Same-stream consumer only. Keep all roots alive and fence
            # them before execute_model exits, including exceptional exits.
            mx.async_eval(*outputs)
            retained.extend(outputs)
        return True

    def _consume_retained_state(
        self,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None,
        positions: list[tuple[int, int]] | None,
    ) -> None:
        last, self._retained_rows = self._retained_rows, ()
        stride = self.state_checkpoint_stride
        prior_width = last[0][2] if last else 0
        if (
            not last
            or not positions
            or not state_block_ids
            or not stride
            or len(req_ids) != ctx.num_decode_requests
            or len(last) != len(req_ids)
            or len(positions) != len(last)
            or len(state_block_ids) != len(last)
            or any(
                (req_ids[i], pos, prior_width) != last[i]
                or (ctx.draft_tree is None if prior_width == 0 else n != prior_width)
                or not pos % stride
                or pos % stride + n >= stride
                for i, (pos, n) in enumerate(positions)
            )
        ):
            return
        rows = [
            [group[pos // stride] for group in tables]
            for tables, (pos, _) in zip(state_block_ids, positions, strict=True)
        ]
        mapping = [list(group) for group in zip(*rows, strict=True)]
        if self.state_cache.begin_compact_step(mapping):
            if positions[0][1] == 1:
                logger.info_once("Qwen4 compact ordinary GDN carry active")
            else:
                logger.info_once("Qwen4 compact GDN carry active")

    def clear_verify_state(self) -> None:
        """Drop uncommitted verify spans before preparing a new forward."""
        self.state_cache.spec_verify_stash = None
        self._state_caches[0].compact_input = None
        for cache in self._state_caches:
            cache.ple_verify_stash.clear()
        kv_cache = self.kv_cache
        if isinstance(kv_cache, QSAPagedCache):
            kv_cache.verify_tails.clear()

    def submit_compact_acceptance(
        self, counts: mx.array, *, pending: list[Any] | None = None
    ) -> None:
        """Resolve device-side pairs only while the prior state is compact."""
        cache = self._state_caches[0].compact_input
        if cache is None:
            if pending:
                mx.async_eval(*pending)
            return
        step = cache.spec_verify_stash
        roots: list[mx.array] = []
        if step and commit_gdn_pairs(cache, step.layers, counts, roots):
            # Both input and output are compact tensors. No shared pages
            # can be overwritten before the caller submits the raw tails.
            cache.spec_verify_stash = None
            logger.info_once("Qwen4 compact acceptance active")
            if pending:
                logger.info_once("Qwen4 joint proposal and GDN submission active")
        if pending or roots:
            mx.async_eval(*(pending or ()), *roots)

    def commit_verify_state(
        self,
        decode_token_ids: list[list[int]],
        *,
        draft_roots: list[mx.array] | None = None,
    ) -> bool:
        """Return whether GDN needed a rescan at the accepted depth.

        When collecting draft roots, the caller submits the resulting cache
        writes with the proposal, including when no draft is issued.
        """
        state_cache = self.state_cache
        kv_cache = self.kv_cache
        tails = kv_cache.verify_tails if isinstance(kv_cache, QSAPagedCache) else ()
        ple_caches = tuple(
            cache for cache in self._state_caches if cache.ple_verify_stash
        )
        if state_cache.spec_verify_stash is None and not (
            ple_caches or tails or self._state_caches[0].compact_input
        ):
            return False
        counts = [len(ids) for ids in decode_token_ids]
        try:
            rescan_roots: list[mx.array] | None = (
                [] if draft_roots is not None else None
            )
            rescanned = (
                state_cache.spec_verify_stash is not None
                and apply_spec_decode_acceptance(
                    state_cache,
                    GDNLazyKernels.shared(),
                    counts,
                    rescan_roots=rescan_roots,
                )
            )
            if rescan_roots:
                # Start all corrected rows together while the host builds the
                # tail writes and draft graph. Keep the pool dependency below.
                if len(counts) > 1:
                    mx.async_eval(*rescan_roots)
                # Every cache view follows its region's current buffer. Fence
                # depth-zero reads before even the first in-place tail write.
                self.storage.depend(rescan_roots)
            for cache in ple_caches:
                apply_ple_verify_acceptance(cache, counts)
            commit_verify_tails(tails, counts)
            if rescanned and draft_roots is not None:
                draft_roots.extend(self.storage.buffers)
            elif ple_caches or tails:
                # Submit the accepted scatters now. Otherwise lazy pool writes
                # retain the verify inputs and charge their time to the next step.
                if (
                    self._state_caches[0].compact_input is not None
                    and tails
                    and not rescanned
                    and "MLX_MAX_MB_PER_BUFFER" not in os.environ
                ):
                    # A scatter binds the entire backing store even though
                    # it writes just the committed tail. Let those writes
                    # share a command buffer. Keep the operator limit intact.
                    with mx.config.scoped_update(
                        MLX_MAX_MB_PER_BUFFER=self.cache_binding_limit
                    ):
                        mx.async_eval(*self.storage.buffers)
                    logger.info_once("Qwen4 grouped tail submission active")
                else:
                    mx.async_eval(*self.storage.buffers)
            self._state_caches[0].finish_compact_step()
            return rescanned
        finally:
            self.clear_verify_state()

    @property
    def ngram_context_len(self) -> int:
        return self._hybrid_plan.ngram_context_len

    @property
    def state_manager(self) -> AlignStateManager:
        if self._state_manager is None:
            raise RuntimeError("state_manager accessed before initialize()")
        return self._state_manager

    def needs_step_context(self) -> bool:
        return True

    @property
    def state_checkpoint_stride(self) -> int | None:
        """Stride of align-mode state checkpoints; None for per-request states."""
        return self.state_manager.checkpoint_stride

    def zero_blocks(self, block_ids: Sequence[int]) -> None:
        self.state_manager.apply_pending_states(block_ids)
        self.storage.zero_blocks(block_ids)

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        """Apply scheduler CoW copies to attention KV and align-mode state."""
        self.state_manager.apply_pending_states(
            [slot for pair in block_copies for slot in pair]
        )
        self.storage.copy_blocks(block_copies)

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        ctx.qwen4_mtp_max_seqs = self._qwen4_mtp_max_seqs
        self._consume_retained_state(req_ids, ctx, state_block_ids, step_positions)
        self.state_manager.populate_step_context(
            req_ids=req_ids,
            ctx=ctx,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
        )

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        cache = self.kv_cache
        if isinstance(cache, QSAPagedCache) and cache.verify_tails:
            outputs.extend(tail.raw_keys for tail in cache.verify_tails)
        self.storage.depend(outputs)
        outputs.extend(self.storage.buffers)
        # Each pool is a CacheViews alias of the buffers just submitted.
        # Pending slabs, rollback inputs and PLE tails remain separate roots.
        pair = self._state_caches[0].compact_input
        if pair is not None:
            outputs.extend(pair.updated_state_arrays(include_pools=False))
        stash = self.state_cache.spec_verify_stash
        self.state_manager.extend_forward_eval_outputs(
            outputs, include_pools=not (stash and stash.slim_qwen4)
        )

    def release_requests(self, req_ids: set[str]) -> None:
        if req_ids:
            self._retained_rows = ()
        self.state_manager.release_requests(req_ids)

    def materialize_pending_state(self) -> None:
        self.state_manager.materialize_pending_state()

    def release_kv_memory(self) -> None:
        self.clear_verify_state()
        self._retained_rows = ()
        self.state_manager.discard_pending_state()
        self.storage.release()

    def restore_kv_memory(self) -> None:
        self.storage.reallocate()
