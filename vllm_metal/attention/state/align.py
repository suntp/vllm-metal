# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned operator-state lifecycle for none and align modes.

With ``mamba_cache_mode="align"`` the scheduler's mamba cache groups carry a
position-indexed block table per request, exactly like upstream: the state
slab for a request is the block covering its last token, and prefix caching
checkpoints a slab whenever a scheduler step ends on a block boundary.  The
state pool is therefore indexed directly by scheduler block id (one slab id
per pool block in the shared allocation), and this
manager owns the two per-step motions
upstream runs in ``preprocess_state`` (vllm's Triton
``preprocess_mamba_align_fused_kernel`` + pre-copy):

- **copy-forward**: when a request's step moves it into a new block, copy its
  state from the previous block's slab into the new block's slab *before* the
  forward, leaving the previous slab untouched — that slab may be a cached
  checkpoint another request will restore from.
- **zero-init**: a fresh request (``num_computed == 0``) starts from zero
  state; its block may hold a previous life's bytes.

Restore-on-hit needs no extra motion: a prefix hit admits the request with
``num_computed = hit_length`` and a block table whose hit block holds the
checkpointed slab, so the first copy-forward reads the restored state.

Requests never own slabs here — the scheduler's block lifecycle does — so
release/materialize become no-ops apart from keeping the lazy pending-state
machinery drained.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext


class AlignStateManager:
    """Drive block-indexed state for align-mode prefix caching."""

    def __init__(
        self,
        state_cache: PagedStateCache,
        block_size: int,
        *,
        mamba_cache_mode: str = "align",
        auxiliary_caches: tuple[PagedStateCache, ...] = (),
    ) -> None:
        self._state_caches = (state_cache, *auxiliary_caches)
        self._block_size = block_size
        self._mamba_cache_mode = mamba_cache_mode
        self._needs_materialize = False

    @property
    def needs_materialize(self) -> bool:
        return self._needs_materialize

    @property
    def checkpoint_stride(self) -> int | None:
        """State-checkpoint block stride, or None for per-request states."""
        return self._block_size if self._mamba_cache_mode == "align" else None

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        """Plan one step's state motion and attach per-group slab mappings.

        ``state_block_ids[i][g]`` is request *i*'s block-id row for mamba
        group *g* (position-indexed); ``step_positions[i]`` is its
        ``(num_computed, num_scheduled)`` for this step.  Both arguments are
        required by this runtime. None mode uses the same lifecycle with one
        state block covering the request.
        """
        if state_block_ids is None or step_positions is None:
            raise RuntimeError(
                "align-mode state requires per-request mamba block ids "
                "and (num_computed, num_scheduled) step positions"
            )
        if not (len(state_block_ids) == len(step_positions) == len(req_ids)):
            raise RuntimeError(
                "align state manager requires block ids and step positions "
                f"for every request (got {len(state_block_ids)} tables / "
                f"{len(step_positions)} positions for {len(req_ids)} requests)"
            )
        num_groups = len(state_block_ids[0]) if state_block_ids else 0

        # Align mode materializes prefix checkpoints. On release a block can
        # also move between components (e.g. GDN to PLE) in the same step.
        # Drain the old owner's writes before the new owner zeroes the block.
        if self._mamba_cache_mode == "align" or (
            self._needs_materialize and len(self._state_caches) > 1
        ):
            self.apply_pending_states()

        group_mappings: list[list[int]] = []
        for group in range(num_groups):
            dst_ids: list[int] = []
            copy_src: list[int] = []
            copy_dst: list[int] = []
            zero_ids: list[int] = []
            for req_idx, (num_computed, num_scheduled) in enumerate(step_positions):
                row = state_block_ids[req_idx][group]
                if num_scheduled <= 0:
                    raise RuntimeError(
                        f"align state manager: request "
                        f"{req_ids[req_idx]!r} scheduled {num_scheduled} tokens"
                    )
                dst_idx = (num_computed + num_scheduled - 1) // self._block_size
                if dst_idx >= len(row):
                    raise RuntimeError(
                        f"align state manager: request "
                        f"{req_ids[req_idx]!r} needs state block index "
                        f"{dst_idx} but its mamba block table has {len(row)} "
                        "entries"
                    )
                dst = row[dst_idx]
                dst_ids.append(dst)
                if num_computed == 0:
                    zero_ids.append(dst)
                    continue
                src_idx = (num_computed - 1) // self._block_size
                src = row[src_idx]
                if src != dst:
                    copy_src.append(src)
                    copy_dst.append(dst)

            for cache in self._state_caches:
                layer_indices = cache.layers_for_group_ordinal(group)
                cache.zero_slots(zero_ids, layer_indices)
                cache.copy_slots(copy_src, copy_dst, layer_indices)
            group_mappings.append(dst_ids)

        ctx.state_group_slot_mappings = tuple(group_mappings)
        self._needs_materialize |= self._mamba_cache_mode == "align"

    def extend_forward_eval_outputs(
        self, outputs: list[mx.array], *, include_pools: bool = True
    ) -> None:
        """Append authoritative state arrays that the forward mutates."""
        for cache in self._state_caches:
            outputs.extend(cache.updated_state_arrays(include_pools=include_pools))

    def apply_pending_states(self, slot_ids: Sequence[int] | None = None) -> None:
        for cache in self._state_caches:
            cache.apply_pending_states(slot_ids)

    def release_requests(self, req_ids: set[str]) -> None:
        """Materialize deferred updates at a request lifecycle boundary."""
        self._needs_materialize |= bool(req_ids)

    def discard_pending_state(self) -> None:
        """Drop deferred updates whose state is being discarded."""
        for cache in self._state_caches:
            cache.discard_pending_states()
        self._needs_materialize = False

    def materialize_pending_state(self) -> None:
        """Force stable state arrays out of the lazy graph between steps."""
        if not self._needs_materialize:
            return
        self.apply_pending_states()
        outputs: list[mx.array] = []
        self.extend_forward_eval_outputs(outputs)
        mx.eval(*outputs)
        self._needs_materialize = False
