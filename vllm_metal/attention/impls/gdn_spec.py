# SPDX-License-Identifier: Apache-2.0
"""Speculative-verify state staging and acceptance fixup for GDN layers.

A hybrid verification forward packs ``[last_token, *drafts]`` per decode
request, so every GDN layer's recurrent scan advances the request's state
``num_query_tokens`` steps in one shot. The deferred-update path parks that
span-final state as *pending* instead of scattering it into the stable pool,
which keeps the pre-forward state (the depth-0 rollback point) intact.

When every request accepts its scheduled drafts, the pending updates are
already correct and no re-scan runs. When a request rejects a draft, its
committed prefix ends ``accepted + 1`` rows into the span, so
:func:`apply_spec_decode_acceptance` re-scans only those partial verify
prefixes and replaces their pending updates. Other requests keep the forward's
state. The re-scan reads the untouched depth-0 state and reuses compact
verify-only projections stashed during the forward.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.impls.gdn_lazy import (
    GDNLazyKernels,
    GDNRecurrentDecodeRequest,
    GDNRecurrentPrefillRequest,
)
from vllm_metal.attention.impls.qwen4_gdn_step import _select_pair

logger = init_logger(__name__)


@dataclass(slots=True)
class GDNSpecVerifyStash:
    """One GDN layer's verify-span activations, held until acceptance."""

    cache_idx: int
    request_indices: list[int]
    slot_ids: list[int]
    cu_seqlens: list[int]
    span_lengths: tuple[int, ...]
    compute_dtype: mx.Dtype | None
    decode_threadgroup_dv: int
    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    mixed_qkv: mx.array


@dataclass(slots=True)
class GDNSpecVerifyStep:
    """The stash for one forward; owned by the state cache, cleared per step."""

    layers: list[GDNSpecVerifyStash] = field(default_factory=list)
    slim_qwen4: bool = False

    def __bool__(self) -> bool:
        return bool(self.layers)


def stash_spec_verify_layer(
    stash: GDNSpecVerifyStep,
    *,
    cache_idx: int,
    slot_ids: list[int],
    cu_seqlens: list[int],
    num_decode_requests: int,
    compute_dtype: mx.Dtype | None,
    decode_threadgroup_dv: int,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    mixed_qkv: mx.array,
) -> None:
    request_indices = [
        i for i in range(num_decode_requests) if cu_seqlens[i + 1] - cu_seqlens[i] > 1
    ]
    if not request_indices:
        return
    lengths = tuple(cu_seqlens[i + 1] - cu_seqlens[i] for i in request_indices)
    compact_cu = [0]
    for length in lengths:
        compact_cu.append(compact_cu[-1] + length)
    # Reuse inputs for full-batch verification; otherwise gather into owned
    # buffers so a subset does not retain the full packed allocation.
    rows = None
    if compact_cu[-1] != q.shape[1]:
        rows = mx.array(
            [
                row
                for i in request_indices
                for row in range(cu_seqlens[i], cu_seqlens[i + 1])
            ],
            dtype=mx.int32,
        )

    def _stash_rows(x: mx.array) -> mx.array:
        return x if rows is None else mx.take(x, rows, axis=1)

    stash.layers.append(
        GDNSpecVerifyStash(
            cache_idx=cache_idx,
            request_indices=request_indices,
            slot_ids=[slot_ids[i] for i in request_indices],
            cu_seqlens=compact_cu,
            span_lengths=lengths,
            compute_dtype=compute_dtype,
            decode_threadgroup_dv=decode_threadgroup_dv,
            q=_stash_rows(q),
            k=_stash_rows(k),
            v=_stash_rows(v),
            g=_stash_rows(g),
            beta=_stash_rows(beta),
            mixed_qkv=_stash_rows(mixed_qkv),
        )
    )


def is_spec_verify_batch(num_decode_requests: int, cu_seqlens: list[int]) -> bool:
    """Whether the packed batch carries any multi-token decode (verify) span.

    Packed decode segments come first, followed by prefill segments. Plain
    decode packs one token per decode segment; a speculative verification
    batch packs ``[last_token, *drafts]`` per drafting request, so any decode
    segment longer than one row means this step must stage its GDN state for
    the acceptance fixup. Mixed spec-decode + prefill steps qualify too.
    """
    return any(
        cu_seqlens[i + 1] - cu_seqlens[i] > 1 for i in range(num_decode_requests)
    )


@cache
def _pair_kernel():
    from vllm_metal.metal import _read_v2_metal_source

    return GDNLazyKernels._make_kernel(
        "gdn_commit_pair",
        [
            "k",
            "v",
            "g",
            "beta",
            "state_in",
            "conv_state_in",
            "slot_mapping",
            "num_requests",
            "keep",
            "full_state",
            "full_conv",
            "mixed",
        ],
        ["state_out", "conv_out"],
        "#define VERIFY_PAIR 1\n" + _read_v2_metal_source("gdn_recurrent_decode.metal"),
    )


@cache
def _accepted_pair_tail():
    """Keep the old middle row on rejection, without materializing a prefix."""
    return mx.fast.metal_kernel(
        name="qwen4_gdn_pair_tail",
        input_names=["prior", "full", "keep"],
        output_names=["tail"],
        ensure_row_contiguous=False,
        source="""
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        const bool drop = keep[b] != 2;
        const uint from = drop && !row ? 1 : row - uint(drop);
        const bool old = drop && !row;
        tail[(b * 3 + row) * 8192 + col] = old
            ? prior[b*prior_strides[0]+from*prior_strides[1]+col*prior_strides[2]]
            : full[b*full_strides[0]+from*full_strides[1]+col*full_strides[2]];
        """,
    )


def commit_gdn_pairs(
    pool: PagedStateCache,
    layers: list[GDNSpecVerifyStash],
    counts: list[int] | mx.array,
    roots: list[mx.array],
) -> bool:
    """Fold a one-token rejection into the pending rows in one dispatch per layer."""
    n = len(counts)
    if (
        n < 2
        or layers[0].span_lengths != (2,) * n
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return False
    args = []
    for layer in layers:
        i = layer.cache_idx
        recurrent_pool, conv_pool = pool.recurrent_states[i], pool.conv_states[i]
        state = pool.pending_recurrent_states[i]
        conv = pool.pending_conv_states[i]
        if (
            state is None
            or conv is None
            or not (
                pool.pending_recurrent_slot_ids[i]
                == pool.pending_conv_slot_ids[i]
                == layer.slot_ids
            )
            or len(layer.slot_ids) != n
            or layer.span_lengths != (2,) * n
            or layer.request_indices != list(range(n))
            or recurrent_pool.shape[1:] != (32, 128, 128)
            or recurrent_pool.dtype != mx.float32
            or conv_pool.shape[1:] != (3, 8192)
            or conv_pool.dtype != mx.bfloat16
            or state.shape != (n, 32, 128, 128)
            or state.dtype != mx.float32
            or conv.shape != (n, 3, 8192)
            or conv.dtype != mx.bfloat16
            or layer.k.shape != (1, 2 * n, 16, 128)
            or layer.v.shape != (1, 2 * n, 32, 128)
            or layer.g.size != layer.beta.size
            or layer.g.size != 2 * n * 32
            or layer.mixed_qkv.shape != (1, 2 * n, 8192)
            or layer.mixed_qkv.dtype != conv.dtype
        ):
            return False
        args.append((i, state, conv, layer, recurrent_pool, conv_pool))
    keep = counts if isinstance(counts, mx.array) else mx.array(counts, dtype=mx.int32)
    group_ids: dict[tuple[int, ...], mx.array] = {}
    kernel = _pair_kernel()
    if kernel is None:
        return False

    def commit_layer(i, state, conv, layer, recurrent_pool, conv_pool):
        # Align mode allocates the same requests in different physical
        # slots in each state group. Only the acceptance counts are shared.
        slots = layer.slot_ids
        record = pool.pending_replay.get(i) if pool.input_replay is not None else None

        def scan():
            key = tuple(slots)
            if key not in group_ids:
                group_ids[key] = mx.array(slots, dtype=mx.int32)
            return tuple(
                kernel(
                    inputs=[
                        layer.k,
                        layer.v,
                        layer.g,
                        layer.beta,
                        recurrent_pool,
                        conv_pool,
                        group_ids[key],
                        n,
                        keep,
                        state,
                        conv,
                        layer.mixed_qkv,
                    ],
                    template=[
                        ("Dk", 128),
                        ("Dv", 128),
                        ("Hk", 16),
                        ("Hv", 32),
                        ("StT", mx.float32),
                        ("C", 8192),
                    ],
                    grid=(32, 128, n * 32),
                    threadgroup=(32, 4, 1),
                    output_shapes=[state.shape, conv.shape],
                    output_dtypes=[state.dtype, conv.dtype],
                )
            )

        if record is None:
            out, tail = scan()
        else:
            # Only a compact input has conv_pool in request order. The old
            # tail is [a,b,c] and the full tail [c,x0,x1], so keep [b,c,x0]
            # on rejection. The ordinary path still owns all physical writes.
            record = replace(record, keep=keep)

            def select():
                (tail,) = _accepted_pair_tail()(
                    inputs=[conv_pool, conv, mx.contiguous(keep)],
                    grid=(8192, 3, n),
                    threadgroup=(256, 1, 1),
                    output_shapes=[conv.shape],
                    output_dtypes=[conv.dtype],
                )
                return record.resolve(), tail

            out, tail = _select_pair.run(2 * n, select, scan, phase="verify")
            if not _select_pair.ready[2 * n]:
                record = None
        pool.clear_pending_recurrent_state(i)
        pool.clear_pending_conv_state(i)
        pool.set_pending_recurrent_state(i, slots, out, replay=record)
        pool.set_pending_conv_state(i, slots, tail)
        roots.extend((out if record is None else keep, tail))

    for layer_args in args:
        commit_layer(*layer_args)
    logger.info_once("Qwen4 paired GDN commit active")
    return True


def apply_spec_decode_acceptance(
    state_cache: PagedStateCache,
    lazy: GDNLazyKernels,
    committed_rows: list[int],
    *,
    rescan_roots: list[mx.array] | None = None,
) -> bool:
    """Rewrite pending GDN state to the accepted depth after verification.

    ``committed_rows[i]`` is the number of span rows decode request ``i`` committed
    (accepted drafts plus the residual/bonus row). An all-full-span batch keeps
    its pending state; only partial verify requests need a re-scan in each
    layer. Returns whether a re-scan ran. A caller collecting roots must
    order pool writes after these reads and submit them in this step.
    """
    stash = state_cache.spec_verify_stash
    if stash is None or not stash.layers:
        return False
    try:
        first = stash.layers[0]
        if any(
            not 1 <= committed_rows[i] <= length
            for i, length in zip(first.request_indices, first.span_lengths, strict=True)
        ):
            raise ValueError("committed rows must be within the GDN verify span")
        if all(
            committed_rows[i] == length
            for i, length in zip(first.request_indices, first.span_lengths, strict=True)
        ):
            return False
        if rescan_roots is not None and commit_gdn_pairs(
            state_cache, stash.layers, committed_rows, rescan_roots
        ):
            return True
        plan = _rescan_plan(first, committed_rows)
        for layer_stash in stash.layers:
            _rescan_layer_to_accepted(
                state_cache,
                lazy,
                layer_stash,
                plan,
                rescan_roots,
                slim_qwen4=stash.slim_qwen4,
            )
        return True
    finally:
        state_cache.spec_verify_stash = None


def _merge_state_rows(
    state: mx.array,
    state_slots: list[int],
    updates: mx.array,
    update_slots: list[int],
) -> mx.array:
    """Replace selected rows without changing the saved forward state."""
    rows = mx.array([state_slots.index(slot) for slot in update_slots], mx.int32)
    merged = mx.array(state)
    merged[rows] = updates
    return merged


@dataclass(slots=True)
class _RescanPlan:
    partial: list[int]
    lengths: list[int]
    starts: list[int]
    cu: list[int]
    indices: mx.array | None


def _rescan_plan(first: GDNSpecVerifyStash, counts: list[int]) -> _RescanPlan:
    """All layers stash the same packed spans, even for a mixed batch."""
    partial, lengths, starts, cu = [], [], [], [0]
    for i, req in enumerate(first.request_indices):
        keep = counts[req]
        if keep < first.span_lengths[i]:
            partial.append(i)
            lengths.append(keep)
            starts.append(first.cu_seqlens[i])
            cu.append(cu[-1] + keep)
    indices = None
    if len(partial) > 1:
        indices = mx.array(
            [
                row
                for start, n in zip(starts, lengths, strict=True)
                for row in range(start, start + n)
            ],
            dtype=mx.int32,
        )
    return _RescanPlan(partial, lengths, starts, cu, indices)


def _rescan_layer_to_accepted(
    state_cache: PagedStateCache,
    lazy: GDNLazyKernels,
    layer_stash: GDNSpecVerifyStash,
    plan: _RescanPlan,
    rescan_roots: list[mx.array] | None,
    *,
    slim_qwen4: bool,
) -> None:
    slot_ids = [layer_stash.slot_ids[i] for i in plan.partial]
    committed_rows = plan.lengths
    original_starts = plan.starts
    cu = plan.cu
    total = cu[-1]
    # Preserve forward results for all other requests, but do not scatter:
    # the re-scan must still read the partial requests' depth-0 pool state.
    recurrent = state_cache.pending_recurrent_states[layer_stash.cache_idx]
    recurrent_slots = state_cache.pending_recurrent_slot_ids[layer_stash.cache_idx]
    conv = state_cache.pending_conv_states[layer_stash.cache_idx]
    conv_slots = state_cache.pending_conv_slot_ids[layer_stash.cache_idx]
    state_cache.clear_pending_recurrent_state(layer_stash.cache_idx)
    state_cache.clear_pending_conv_state(layer_stash.cache_idx)
    if rescan_roots is not None and recurrent_slots == conv_slots == slot_ids:
        # Every staged row is being replaced. Drop the rejected slabs now
        # instead of retaining one copy per layer for a redundant row merge.
        recurrent = conv = None

    def slice_span(arr: mx.array) -> mx.array:
        if plan.indices is None:
            return arr[:, original_starts[0] : original_starts[0] + total]
        return mx.take(arr, plan.indices, axis=1)

    num_requests = len(committed_rows)
    if total > num_requests:
        request: GDNRecurrentPrefillRequest | GDNRecurrentDecodeRequest = (
            GDNRecurrentPrefillRequest(
                q=slice_span(layer_stash.q),
                k=slice_span(layer_stash.k),
                v=slice_span(layer_stash.v),
                g=slice_span(layer_stash.g),
                beta=slice_span(layer_stash.beta),
                state_cache=state_cache,
                cache_idx=layer_stash.cache_idx,
                slot_ids=slot_ids,
                output_dtype=layer_stash.q.dtype,
                cu_seqlens=cu,
                compute_dtype=layer_stash.compute_dtype,
                defer_state_scatter=True,
            )
        )
        rescan = lazy.try_recurrent_prefill(request)
    else:
        # Every request rejected its first draft: the accepted state is one
        # row per request, which is exactly the T=1 decode-kernel batch shape.
        request = GDNRecurrentDecodeRequest(
            q=slice_span(layer_stash.q),
            k=slice_span(layer_stash.k),
            v=slice_span(layer_stash.v),
            g=slice_span(layer_stash.g),
            beta=slice_span(layer_stash.beta),
            state_cache=state_cache,
            cache_idx=layer_stash.cache_idx,
            slot_ids=slot_ids,
            output_dtype=layer_stash.q.dtype,
            threadgroup_dv=layer_stash.decode_threadgroup_dv,
            compact_decode=slim_qwen4,
        )
        rescan = lazy.try_recurrent_decode(request)
    if rescan is None:
        raise RuntimeError(
            "spec-decode GDN acceptance re-scan was ineligible; the verify "
            "forward must constrain spans so acceptance fixups stay "
            "kernel-eligible"
        )

    if recurrent is not None:
        assert recurrent_slots is not None
        recurrent = _merge_state_rows(
            recurrent,
            recurrent_slots,
            state_cache.pending_recurrent_states[layer_stash.cache_idx],
            slot_ids,
        )
        state_cache.clear_pending_recurrent_state(layer_stash.cache_idx)
        state_cache.set_pending_recurrent_state(
            layer_stash.cache_idx, recurrent_slots, recurrent
        )

    # The conv tail at the accepted depth is the last (kernel - 1) rows of
    # (depth-0 conv state + accepted span prefix) — pure slicing, no kernel.
    conv_state = state_cache.conv_states[layer_stash.cache_idx]
    state_len = conv_state.shape[1]
    tails = []
    for req_idx, (slot, start) in enumerate(
        zip(slot_ids, original_starts, strict=True)
    ):
        prefix = layer_stash.mixed_qkv[0, start : start + committed_rows[req_idx]]
        window = mx.concatenate([conv_state[slot], prefix], axis=0)
        tails.append(window[-state_len:])
    updated_conv = (
        tails[0][None] if len(tails) == 1 else mx.stack(tails, axis=0)
    ).astype(conv_state.dtype)
    if conv is not None:
        assert conv_slots is not None
        updated_conv = _merge_state_rows(conv, conv_slots, updated_conv, slot_ids)
        slot_ids = conv_slots
    state_cache.set_pending_conv_state(layer_stash.cache_idx, slot_ids, updated_conv)
    roots = (
        state_cache.pending_recurrent_states[layer_stash.cache_idx],
        updated_conv,
    )
    if rescan_roots is None:
        mx.eval(*roots)
    else:
        rescan_roots.extend(roots)
