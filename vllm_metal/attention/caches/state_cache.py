# SPDX-License-Identifier: Apache-2.0
"""Operator-state views and deferred MLX updates over scheduler-owned pages."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.context import get_context

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.attention.impls.gdn_spec import GDNSpecVerifyStep
    from vllm_metal.attention.impls.ple import PLEVerifyLayer
    from vllm_metal.attention.impls.qwen4_gdn_step import PairReplay
    from vllm_metal.v1.mtp_tree.scan import TreeTape


@functools.cache
def _native_row_scatter() -> Callable[..., mx.array]:
    """Return the required in-place row-scatter primitive."""
    from vllm_metal.metal import get_ops

    return get_ops().gdn_state_scatter


def _pending_indices(slots: list[int]) -> mx.array:
    # The pending row may belong to the previous step, even after a slot
    # change. Key by its actual mapping, never the current request number.
    ctx = get_context()
    if ctx is not None and ctx.qwen4_verify_graph is not None:
        return ctx.qwen4_verify_graph.slot_ids(slots)
    return mx.array(slots, dtype=mx.int32)


@dataclass(frozen=True)
class GDNDecodeStateView:
    """State array and slot mappings for one lazy decode kernel launch."""

    state: mx.array
    state_slot_ids: mx.array
    cache_slot_ids: mx.array
    uses_compact_state: bool


class PagedStateCache:
    """Bind state components; allocation and block lifetime belong to vLLM."""

    def __init__(self, states, group_ordinals=None):
        if len(states) not in (1, 2):
            raise ValueError("state cache requires conv and optional recurrent views")
        self.conv_states = states[0]
        self.recurrent_states = states[1] if len(states) > 1 else []
        self.num_layers = len(self.conv_states)
        from vllm_metal.attention.caches.storage import CacheViews

        self.max_seqs = (
            self.conv_states.shape(0)[0]
            if isinstance(self.conv_states, CacheViews)
            else self.conv_states[0].shape[0]
        )
        self.conv_dim = self.conv_states[0].shape[2]
        self.dtype = self.conv_states[0].dtype
        self._layer_group_ordinals = group_ordinals or [0] * self.num_layers
        self.pending_conv_states = [None] * self.num_layers
        self.pending_conv_slot_ids = [None] * self.num_layers
        self.pending_recurrent_states = [None] * self.num_layers
        self.pending_recurrent_slot_ids = [None] * self.num_layers
        # Verify-span activations staged for the post-verification state
        # fixup (speculative decode on hybrid GDN models); None off the
        # speculative path. Owned by gdn_spec, cleared every step.
        self.spec_verify_stash: GDNSpecVerifyStep | None = None
        self.ple_verify_stash: list[PLEVerifyLayer] = []

        self.compact_input: _CompactStepInput | None = None
        # The pending state always remains a valid lazy tensor. An interior
        # batch can additionally consume its last accepted update in registers.
        self.pending_replay: dict[int, PairReplay | TreeTape] = {}
        self.input_replay: dict[int, PairReplay | TreeTape] | None = None

    def begin_compact_step(self, mappings: list[list[int]]) -> bool:
        """Use accepted compact slabs as the next decode or verification input."""
        # Validate every layer before consuming even one pending slab.
        if not self.num_layers or not mappings or not mappings[0]:
            return False
        slots = [mappings[self.layer_group_ordinal(i)] for i in range(self.num_layers)]
        if (
            self.pending_conv_slot_ids != slots
            or self.pending_recurrent_slot_ids != slots
            or any(x is None for x in self.pending_conv_states)
            or any(x is None for x in self.pending_recurrent_states)
        ):
            return False
        self.compact_input = _CompactStepInput(self, slots)
        for i in range(self.num_layers):
            self.clear_pending_conv_state(i)
            self.clear_pending_recurrent_state(i)
        return True

    def finish_compact_step(self) -> None:
        """Restore physical slot ownership only after acceptance is known."""
        src = self.compact_input
        if src is None:
            return
        self.compact_input = None
        rows = list(range(src.max_seqs))
        for i, slots in enumerate(src.physical_slots):
            conv = src.pending_conv_state(i, rows)
            recurrent = src.pending_recurrent_state(i, rows)
            if conv is None or recurrent is None:
                raise RuntimeError("Missing local GDN state updates")
            self.set_pending_conv_state(i, slots, conv)
            self.set_pending_recurrent_state(
                i, slots, recurrent, replay=src.pending_replay.get(i)
            )

    def store_conv_state(self, layer_idx: int, array: mx.array) -> None:
        """Store a layer's updated conv pool, keeping pool siblings aliased."""
        self.conv_states[layer_idx] = array

    def store_recurrent_state(self, layer_idx: int, array: mx.array) -> None:
        """Store a layer's updated recurrent pool, keeping siblings aliased."""
        self.recurrent_states[layer_idx] = array

    def require_mixer_dtype(self, mixer_dtype: mx.Dtype, *, layer_idx: int) -> None:
        """Reject a conv pool whose dtype differs from the mixer feeding it."""
        if mixer_dtype != self.dtype:
            raise ValueError(
                f"state pool dtype {self.dtype} does not match the layer "
                f"{layer_idx} mixer dtype {mixer_dtype}; pass --dtype matching "
                "the checkpoint so state and activations keep one dtype."
            )

    def step_slot_ids(
        self, ctx: PagedAttentionContext, cache_idx: int, num_requests: int
    ) -> list[int]:
        """Return this step's state slot per request for ``cache_idx``."""
        if ctx.state_group_slot_mappings is not None:
            slot_ids = ctx.state_group_slot_mappings[
                self.layer_group_ordinal(cache_idx)
            ]
        elif ctx.state_slot_mapping is not None:
            slot_ids = ctx.state_slot_mapping
        else:
            raise RuntimeError("state cache requires state_slot_mapping in context")
        if len(slot_ids) != num_requests:
            raise RuntimeError("state cache requires one slot per request")
        if len(set(slot_ids)) != len(slot_ids):
            raise RuntimeError("state cache requires unique slots per request")
        self.require_allocated_slots(slot_ids)
        return slot_ids

    def require_allocated_slots(self, slot_ids: list[int]) -> None:
        """Validate slots against both the scheduler cap and allocated rows."""
        if any(slot < 0 or slot >= self.max_seqs for slot in slot_ids):
            raise RuntimeError("state cache received out-of-range slot mapping")

    def layer_group_ordinal(self, cache_idx: int) -> int:
        """Return the mamba-cache-group ordinal for one linear layer."""
        return self._layer_group_ordinals[cache_idx]

    def layers_for_group_ordinal(self, ordinal: int) -> list[int]:
        """Return the cache indices of layers in one mamba cache group."""
        return [idx for idx, o in enumerate(self._layer_group_ordinals) if o == ordinal]

    def gather_conv_rows(self, layer_idx: int, ids: mx.array) -> mx.array:
        """Read selected rows from a layer's conv pool."""
        return self.conv_states.gather_rows(layer_idx, ids)

    def gather_recurrent_rows(self, layer_idx: int, ids: mx.array) -> mx.array:
        """Read selected rows from a layer's recurrent pool."""
        return self.recurrent_states.gather_rows(layer_idx, ids)

    def copy_slots(
        self, src_ids: list[int], dst_ids: list[int], layer_indices: list[int]
    ) -> None:
        """Copy state slabs ``src → dst`` for the given layers (batched, lazy).

        Sources are left untouched — align-mode prefix caching relies on a
        checkpointed block's slab staying immutable once the request advances
        to its next block.
        """
        if not src_ids or not layer_indices:
            return
        self.require_allocated_slots(src_ids)
        self.require_allocated_slots(dst_ids)
        self.apply_pending_states([*src_ids, *dst_ids])
        src = mx.array(src_ids, dtype=mx.int32)
        dst = mx.array(dst_ids, dtype=mx.int32)
        for layer_idx in layer_indices:
            # Gather first (its output is O(rows)), then write the rows back.
            # Reading the sources into their own array keeps the copy atomic
            # when one pair's destination is another pair's source.
            self.write_conv_rows(layer_idx, self.gather_conv_rows(layer_idx, src), dst)
            if self.recurrent_states:
                self.write_recurrent_rows(
                    layer_idx, self.gather_recurrent_rows(layer_idx, src), dst
                )

    def zero_slots(self, slot_ids: list[int], layer_indices: list[int]) -> None:
        """Zero state slabs for the given layers (batched, lazy).

        Align-mode slabs are addressed by scheduler block id, so a freshly
        allocated block may carry a previous request's bytes; fresh requests
        must start from zero state.
        """
        if not slot_ids or not layer_indices:
            return
        self.require_allocated_slots(slot_ids)
        self.apply_pending_states(slot_ids)
        ids = mx.array(slot_ids, dtype=mx.int32)
        for layer_idx in layer_indices:
            for states in (self.conv_states, self.recurrent_states):
                if states:
                    pool = states[layer_idx]
                    states[layer_idx] = _native_row_scatter()(
                        pool, pool, ids, zero=True
                    )

    def set_pending_conv_state(
        self, layer_idx: int, slot_ids: list[int], state_updates: mx.array
    ) -> None:
        """Store compact conv updates to be consumed by the next decode."""
        self.require_allocated_slots(slot_ids)
        if self.has_pending_conv_state(layer_idx):
            self.apply_pending_conv_state(layer_idx)
        self.pending_conv_states[layer_idx] = state_updates
        self.pending_conv_slot_ids[layer_idx] = list(slot_ids)

    def pending_conv_state(
        self, layer_idx: int, slot_ids: list[int]
    ) -> mx.array | None:
        """Return pending compact conv state when it exactly matches *slot_ids*."""
        pending_slots = self.pending_conv_slot_ids[layer_idx]
        if pending_slots != slot_ids:
            return None
        return self.pending_conv_states[layer_idx]

    def clear_pending_conv_state(self, layer_idx: int) -> None:
        """Drop compact conv updates after they have been consumed."""
        self.pending_conv_states[layer_idx] = None
        self.pending_conv_slot_ids[layer_idx] = None

    def has_pending_conv_state(self, layer_idx: int) -> bool:
        """Return whether a layer has deferred conv updates."""
        return self.pending_conv_states[layer_idx] is not None

    def conv_state_for_decode(
        self, layer_idx: int, slot_ids: list[int]
    ) -> GDNDecodeStateView:
        """Return authoritative conv state and slot ids for a decode kernel."""
        self.require_allocated_slots(slot_ids)
        if not self.has_pending_conv_state(layer_idx):
            return self._decode_state_view(
                self.conv_states[layer_idx], slot_ids, uses_compact_state=False
            )
        pending_state = self.pending_conv_state(layer_idx, slot_ids)
        if pending_state is not None:
            return self._decode_state_view(
                pending_state, slot_ids, uses_compact_state=True
            )
        self.apply_pending_conv_state(layer_idx)
        return self._decode_state_view(
            self.conv_states[layer_idx], slot_ids, uses_compact_state=False
        )

    def set_pending_recurrent_state(
        self,
        layer_idx: int,
        slot_ids: list[int],
        state_updates: mx.array,
        *,
        replay: PairReplay | TreeTape | None = None,
    ) -> None:
        """Store compact recurrent updates to be consumed by the next decode."""
        self.require_allocated_slots(slot_ids)
        if self.has_pending_recurrent_state(layer_idx):
            self.apply_pending_recurrent_state(layer_idx)
        self.pending_recurrent_states[layer_idx] = state_updates
        self.pending_recurrent_slot_ids[layer_idx] = list(slot_ids)
        if replay is not None:
            self.pending_replay[layer_idx] = replay

    def pending_recurrent_state(
        self, layer_idx: int, slot_ids: list[int]
    ) -> mx.array | None:
        """Return pending compact state when it exactly matches *slot_ids*."""
        pending_slots = self.pending_recurrent_slot_ids[layer_idx]
        if pending_slots != slot_ids:
            return None
        return self.pending_recurrent_states[layer_idx]

    def recurrent_state_for_decode(
        self, layer_idx: int, slot_ids: list[int]
    ) -> GDNDecodeStateView:
        """Return authoritative recurrent state and slot ids for a decode kernel."""
        self.require_allocated_slots(slot_ids)
        if not self.has_pending_recurrent_state(layer_idx):
            return self._decode_state_view(
                self.recurrent_states[layer_idx], slot_ids, uses_compact_state=False
            )
        pending_state = self.pending_recurrent_state(layer_idx, slot_ids)
        if pending_state is not None:
            return self._decode_state_view(
                pending_state, slot_ids, uses_compact_state=True
            )
        self.apply_pending_recurrent_state(layer_idx)
        return self._decode_state_view(
            self.recurrent_states[layer_idx], slot_ids, uses_compact_state=False
        )

    def _decode_state_view(
        self,
        state: mx.array,
        slot_ids: list[int],
        *,
        uses_compact_state: bool,
    ) -> GDNDecodeStateView:
        cache_slot_ids = mx.array(slot_ids, dtype=mx.int32)
        compact_order = list(range(len(slot_ids)))
        state_slot_ids = (
            mx.arange(len(slot_ids), dtype=mx.int32)
            if uses_compact_state and slot_ids != compact_order
            else cache_slot_ids
        )
        return GDNDecodeStateView(
            state=state,
            state_slot_ids=state_slot_ids,
            cache_slot_ids=cache_slot_ids,
            uses_compact_state=uses_compact_state,
        )

    def clear_pending_recurrent_state(self, layer_idx: int) -> None:
        """Drop compact recurrent updates after they have been consumed."""
        self.pending_replay.pop(layer_idx, None)
        self.pending_recurrent_states[layer_idx] = None
        self.pending_recurrent_slot_ids[layer_idx] = None

    def has_pending_recurrent_state(self, layer_idx: int) -> bool:
        """Return whether a layer has deferred recurrent updates."""
        return self.pending_recurrent_states[layer_idx] is not None

    def updated_state_arrays(self, *, include_pools: bool = True) -> list[mx.array]:
        """Return state views and deferred updates needed by this forward."""
        arrays = list(self.conv_states) if include_pools else []
        arrays.extend(p for p in self.pending_conv_states if p is not None)
        if include_pools:
            arrays.extend(self.recurrent_states)
        for i, pending in enumerate(self.pending_recurrent_states):
            if pending is None:
                continue
            replay = self.pending_replay.get(i)
            # An interior step only needs the compact inputs. Evaluating the
            # resolved state here would force a separate full-slab write.
            if replay is not None and not include_pools:
                arrays.extend(replay.inputs)
            else:
                arrays.append(pending)
        if self.spec_verify_stash is not None:
            # Materialize compact gathers with the forward so they release
            # their full-batch inputs before acceptance, even on full accept.
            for layer in self.spec_verify_stash.layers:
                arrays.extend(
                    (layer.q, layer.k, layer.v, layer.g, layer.beta, layer.mixed_qkv)
                )
        arrays.extend(layer.conv_input for layer in self.ple_verify_stash)
        return arrays

    def _scatter_rows(self, pool: mx.array, rows: mx.array, ids: mx.array) -> mx.array:
        """Write distinct rows in place and return the rebound pool handle."""
        # MLX's indexed assignment converts the source implicitly and callers
        # rely on it; the primitive requires an exact match.  ``astype`` is a
        # no-op when the dtypes already agree, and O(rows) otherwise.
        return _native_row_scatter()(pool, rows.astype(pool.dtype), ids)

    def write_conv_rows(self, layer_idx: int, rows: mx.array, ids: mx.array) -> None:
        """Write conv rows and rebind every sibling to the returned handle."""
        self.store_conv_state(
            layer_idx, self._scatter_rows(self.conv_states[layer_idx], rows, ids)
        )

    def write_recurrent_rows(
        self, layer_idx: int, rows: mx.array, ids: mx.array
    ) -> None:
        """Write recurrent rows and rebind siblings to the returned handle."""
        self.store_recurrent_state(
            layer_idx,
            self._scatter_rows(self.recurrent_states[layer_idx], rows, ids),
        )

    def apply_pending_conv_state(self, layer_idx: int) -> None:
        """Scatter deferred conv updates into the stable state pool."""
        pending_state = self.pending_conv_states[layer_idx]
        pending_slots = self.pending_conv_slot_ids[layer_idx]
        if pending_state is None or pending_slots is None:
            return
        self.require_allocated_slots(pending_slots)

        self.write_conv_rows(layer_idx, pending_state, _pending_indices(pending_slots))
        self.clear_pending_conv_state(layer_idx)

    def apply_pending_conv_states(self) -> None:
        """Scatter all deferred conv updates into stable state pools."""
        for layer_idx in range(self.num_layers):
            self.apply_pending_conv_state(layer_idx)

    def apply_pending_recurrent_state(self, layer_idx: int) -> None:
        """Scatter deferred recurrent updates into the stable state pool."""
        pending_state = self.pending_recurrent_states[layer_idx]
        pending_slots = self.pending_recurrent_slot_ids[layer_idx]
        if pending_state is None or pending_slots is None:
            return
        self.require_allocated_slots(pending_slots)

        self.write_recurrent_rows(
            layer_idx, pending_state, _pending_indices(pending_slots)
        )
        self.clear_pending_recurrent_state(layer_idx)

    def apply_pending_recurrent_states(self) -> None:
        """Scatter all deferred recurrent updates into stable state pools."""
        for layer_idx in range(self.num_layers):
            self.apply_pending_recurrent_state(layer_idx)

    def discard_pending_states(self) -> None:
        self.pending_replay.clear()
        self.spec_verify_stash = None
        self.ple_verify_stash.clear()
        for pending in (
            self.pending_conv_states,
            self.pending_conv_slot_ids,
            self.pending_recurrent_states,
            self.pending_recurrent_slot_ids,
        ):
            pending[:] = [None] * self.num_layers

    def apply_pending_states(self, slot_ids: Sequence[int] | None = None) -> None:
        """Flush pending components touching these slots, or all when omitted."""
        slots = None if slot_ids is None else set(slot_ids)
        for layer_idx in range(self.num_layers):
            if slots is None or slots.intersection(
                self.pending_conv_slot_ids[layer_idx] or ()
            ):
                self.apply_pending_conv_state(layer_idx)
            if slots is None or slots.intersection(
                self.pending_recurrent_slot_ids[layer_idx] or ()
            ):
                self.apply_pending_recurrent_state(layer_idx)


class _CompactStepInput(PagedStateCache):
    """View of existing slabs in request order. No scheduler blocks are allocated."""

    def __init__(self, owner: PagedStateCache, slots: list[list[int]]):
        super().__init__(
            (owner.pending_conv_states.copy(), owner.pending_recurrent_states.copy())
        )
        self.physical_slots = slots
        self.input_replay = owner.pending_replay.copy()

    def step_slot_ids(self, ctx, cache_idx, num_requests) -> list[int]:
        if num_requests != self.max_seqs:
            raise RuntimeError("Mismatched GDN verify batch")
        return list(range(num_requests))


class StateSlotArraysCache:
    """MLX-LM ``ArraysCache`` view over scheduler-owned state rows."""

    __slots__ = (
        "_cache_idx",
        "_conv_states",
        "_recurrent_state",
        "_slot_ids",
        "_state_cache",
    )
    # Packed request slices are unpadded, so MLX-LM needs no length metadata.
    lengths = None

    def __init__(
        self,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: mx.array,
        *,
        conv_widths: tuple[int, ...] | None = None,
    ) -> None:
        if not state_cache.recurrent_states:
            raise ValueError("ArraysCache requires a recurrent state pool")

        self._state_cache = state_cache
        self._cache_idx = cache_idx
        self._slot_ids = slot_ids
        packed_conv = state_cache.gather_conv_rows(cache_idx, slot_ids)
        if conv_widths is None:
            self._conv_states = [packed_conv]
        else:
            if not conv_widths or any(width <= 0 for width in conv_widths):
                raise ValueError("conv_widths must contain positive integers")
            total_width = sum(conv_widths)
            if total_width != packed_conv.shape[-1]:
                raise ValueError(
                    f"conv_widths total {total_width} does not match packed "
                    f"state width {packed_conv.shape[-1]}"
                )
            split_points = []
            offset = 0
            for width in conv_widths[:-1]:
                offset += width
                split_points.append(offset)
            self._conv_states = list(mx.split(packed_conv, split_points, axis=-1))
        self._recurrent_state = state_cache.gather_recurrent_rows(cache_idx, slot_ids)

    def __getitem__(self, idx: int) -> mx.array:
        if 0 <= idx < len(self._conv_states):
            return self._conv_states[idx]
        if idx == len(self._conv_states):
            return self._recurrent_state
        raise IndexError(idx)

    def __setitem__(self, idx: int, value: mx.array) -> None:
        if 0 <= idx < len(self._conv_states):
            self._conv_states[idx] = value
            return
        if idx == len(self._conv_states):
            self._recurrent_state = value
            return
        raise IndexError(idx)

    def advance(self, num_tokens: int) -> None:
        """Only length metadata advances, and packed slices carry none."""

    def flush(self) -> None:
        """Write the updated cache rows back to their scheduler-owned slots."""
        conv_state = (
            self._conv_states[0]
            if len(self._conv_states) == 1
            else mx.concatenate(self._conv_states, axis=-1)
        )
        self._state_cache.write_conv_rows(self._cache_idx, conv_state, self._slot_ids)
        self._state_cache.write_recurrent_rows(
            self._cache_idx, self._recurrent_state, self._slot_ids
        )
