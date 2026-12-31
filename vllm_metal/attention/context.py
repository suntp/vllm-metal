# SPDX-License-Identifier: Apache-2.0
"""Per-step paged-attention context.

The thread-local ``PagedAttentionContext`` carries per-request metadata
(slot_mapping, block_tables, cu_seqlens, …) to the attention wrappers buried
inside the model; ``OffsetCache`` is the shim that keeps mlx_lm's RoPE and
masking working with no real K/V; ``prepare_grouped`` stages the context before
a forward pass.

Usage:
    1. Before each forward pass call ``prepare_grouped()``
    2. Run ``model(input_ids, cache=offset_caches)`` as normal
    3. The attention wrapper reads ``get_context()`` for paged metadata
    4. Call ``clear_context()`` after the forward pass
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mlx_lm.models.base import create_causal_mask

from vllm_metal import envs

if TYPE_CHECKING:
    import numpy as np

    from vllm_metal.attention.impls.mla import MLAForwardMetadata
    from vllm_metal.attention.impls.qwen4_verify import (
        VerificationPlan,
        VerifyGraph,
        VerifyPolicy,
    )
    from vllm_metal.attention.nax_split import NaxTileWork
    from vllm_metal.v1.decode_pipeline import PreparedDecodeInput

# ---------------------------------------------------------------------------
# Global context (thread-local)
# ---------------------------------------------------------------------------

# Existing budget for the resident table's Python gather and paired handoff.
# Mapped tables already consume host IDs regardless of the lookup length.
PLE_RESIDENT_HOST_MAX_TOKENS = 8

# Thread-local storage used to pass per-request metadata (slot_mapping,
# block_tables, etc.) to attention wrappers buried inside the model.
# We cannot add extra arguments to the mlx_lm forward signature, so
# instead: prepare_grouped() stashes context here before the
# forward pass, each attention wrapper reads it via get_context(), and
# clear_context() cleans up afterwards.
_thread_local = threading.local()


@dataclass(frozen=True, slots=True)
class Qwen4Decode:
    """Host decisions shared by every layer of one ordinary GPU decode row."""

    mixed_hc: bool
    project_hc: bool
    compiled_hc: bool
    hc_norm: bool
    hc_up_mix: bool
    moe: bool
    gdn_prework: bool
    gdn_compact: bool
    qsa_indices: bool
    qsa_gate: bool
    qsa_qk: bool
    qsa_paged: bool

    @classmethod
    def snapshot(cls) -> Qwen4Decode:
        nax = not envs.VLLM_METAL_DISABLE_NAX
        return cls(
            mixed_hc=envs.VLLM_METAL_QWEN4_MIXED_HC and nax,
            project_hc=envs.VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION,
            compiled_hc=envs.VLLM_METAL_QWEN4_COMPILED_HC,
            hc_norm=envs.VLLM_METAL_QWEN4_HC_DECODE_NORM,
            hc_up_mix=envs.VLLM_METAL_QWEN4_HC_UP_MIX,
            moe=envs.VLLM_METAL_QWEN4_MOE_DECODE_FUSED,
            gdn_prework=envs.VLLM_METAL_QWEN4_GDN_DECODE_PREWORK,
            gdn_compact=envs.VLLM_METAL_QWEN4_GDN_DECODE_COMPACT,
            qsa_indices=envs.VLLM_METAL_QWEN4_QSA_DECODE_INDICES,
            qsa_gate=envs.VLLM_METAL_QWEN4_QSA_DECODE_GATE,
            qsa_qk=envs.VLLM_METAL_QWEN4_QSA_DECODE_QK and nax,
            qsa_paged=envs.VLLM_METAL_QWEN4_QSA_PAGED_DECODE,
        )


class PageRevision(tuple):
    """Read-only table for a scheduler-owned request, replaced on append."""

    def __new__(cls, blocks, previous=None):
        row = super().__new__(cls, blocks)
        row.revision = object()
        row.parent = previous.revision if previous is not None else None
        row.shared = len(previous) if previous is not None else 0
        row.device = None
        row.batch = None
        return row

    def device_row(self):
        if self.device is None:
            import mlx.core as mx

            self.device = mx.array(self, mx.int32)
        return self.device

    @staticmethod
    def device_batch(rows):
        """Keep one ordered batch on its first request, with no reference cycle.

        A page append creates a revision. A request exiting or a scheduler
        reorder also changes the key. The matrix contains only page IDs.
        """
        import mlx.core as mx

        first = rows[0]
        if len(rows) == 1:
            return first.device_row()[None]
        key = tuple(row.revision for row in rows)
        cached = first.batch
        if cached is None or cached[0] != key:
            size = max(map(len, rows))
            table = mx.stack(
                [
                    mx.pad(row.device_row(), (0, size - len(row)))
                    if len(row) < size
                    else row.device_row()
                    for row in rows
                ]
            )
            first.batch = (key, table)
            return table
        return cached[1]

    def extend_snapshot(self, blocks):
        if not blocks:
            return self
        out = PageRevision(self + tuple(blocks), self)
        if self.device is not None:
            import mlx.core as mx

            out.device = mx.concatenate([self.device, mx.array(blocks, mx.int32)])
        return out


@dataclass
class PagedKVGroupContext:
    """Per-cache-group paged metadata for one packed forward pass."""

    slot_mapping: list[int]
    block_tables: list[list[int]]
    block_size: int


@dataclass
class PagedAttentionContext:
    """Context set before each forward pass, read by patched attention.

    All forward passes use the varlen kernel with ``cu_seqlens`` to handle
    variable-length subsequences (both prefill and decode tokens packed
    into a single flat sequence).
    """

    slot_mapping: list[int]
    block_tables: list[list[int]] = field(default_factory=list)
    context_lens: list[int] = field(default_factory=list)
    # Per-segment RoPE offsets: 0 for fresh prefill, seq_len for decode.
    offsets: list[int] = field(default_factory=list)
    # Cumulative sequence length array: [0, len0, len0+len1, ...]
    # (length = num_requests + 1).
    cu_seqlens: list[int] | None = None
    # State slots are scheduler block IDs, one row per state cache group.
    # The ungrouped form is also accepted by the state wrappers.
    state_slot_mapping: list[int] | None = None
    state_group_slot_mappings: tuple[list[int], ...] | None = None
    # Committed token IDs before each packed request slice, in row order.
    ngram_context: list[list[int]] | None = None
    draft_tree: Any = None
    # Number of decode requests packed at the front of the batch.
    # This lets attention wrappers distinguish pure prefill from mixed prefill+decode
    # without reverse-engineering one-token segments from ``cu_seqlens``.
    num_decode_requests: int = 0
    # Number of query rows contributed by the decode prefix. This differs from
    # ``num_decode_requests`` for speculative verification windows.
    num_decode_tokens: int = 0
    # Longest decode context length after this step's tokens land, i.e. the
    # maximum over decode rows of (pre-step cached KV length from
    # ``seq_lens`` + query rows scheduled this step). Not the pre-step
    # ``seq_lens`` value alone.
    max_decode_context_len: int = 0
    # Per-segment caller-supplied M-RoPE positions: each entry is either
    # ``None`` (use ``offsets[i]`` with sequential arange) or an
    # ``(3, 1, seg_len)`` array.  ``None`` for the whole field skips
    # per-segment handling entirely.
    segment_positions: list[Any] | None = None
    # Positions of the first tokens of QSA groups completed in each segment.
    # The first group may have started in a previous prefill chunk.
    qsa_group_positions: list[Any] | None = None
    # Per-segment half-open absolute prompt ranges [start, end) of image soft
    # tokens, aligned with ``cu_seqlens`` (decode segments and text prefill
    # are ``None``).  ``None`` for the whole field: no segment needs
    # bidirectional attention this forward.
    segment_bidi_ranges: list[list[tuple[int, int]] | None] | None = None
    # Layer kinds ("sliding", "full") on which the ranges apply; empty = never.
    bidi_layer_kinds: frozenset[str] = frozenset()
    # Anchor the sliding window at each block's first position rather than at
    # each query row: every row of a block sees the same ``window - 1`` keys
    # before the block plus the whole block (DiffusionGemma's decoder canvas).
    # ``False`` keeps Gemma 4 vision's per-row ``(causal OR block) AND window``.
    # The tiled kernel only applies the per-row rule, so sliding layers take
    # the recompute path when this is set.
    bidi_window_at_block_start: bool = False
    # Set by the first layer that handled image-block rows this forward
    # (either path), so the info line is emitted once per forward.
    bidi_logged: bool = False
    # Kernel path: the ``(L, 2)`` int32 per-query-row image-block
    # ranges (``impls.mm_prefix.build_mm_prefix_rows``), built lazily on the
    # first layer that needs them this forward and shared by every KV group
    # and layer afterwards (they do not depend on the block size).
    # ``mm_prefix_rows_built`` separates "not built yet" from "built, and no
    # row lies inside a block" (``None``); ``mm_prefix_row_count`` feeds the
    # once-per-forward info line.
    mm_prefix_rows: Any = None
    mm_prefix_rows_built: bool = False
    mm_prefix_row_count: int = 0
    # Longest spec-decode verification window in this batch, or 1.  Set
    # above 1 only when every multi-token segment is a decode window (no
    # prefill segments), so the kernel dispatcher may route the batch to
    # the per-token kernel's window mode; prefill batches keep the tiled
    # kernel and stay numerically identical to the non-speculative path.
    verify_window_q: int = 1
    # Per scheduler KV-cache-group slot mappings and block tables.
    # ``slot_mapping`` / ``block_tables`` above mirror group zero for the
    # legacy single-group path.
    kv_groups: tuple[PagedKVGroupContext, ...] | None = None
    # Fixed at worker startup and deducted before scheduler KV allocation.
    tq_prefill_workspace_bytes: int = 0
    # The caller reads (prompt logprobs) or routes (LoRA) every packed row's
    # output, so no fast path may reduce rows.
    all_rows_consumed: bool = False

    # Last-layer rows needed for a terminal Qwen4 text prefill (zero means all).
    qwen4_final_tail_rows: int = field(default=0, kw_only=True)
    # Kernel-format metadata memo, keyed by (KV group index, cache block
    # size).  The context lives for exactly one forward pass, so entries
    # never go stale; every layer of a group reuses the first layer's
    # conversion instead of re-serializing the Python lists above (see
    # ``impls.sdpa._kernel_metadata``).
    kernel_metadata_cache: dict[tuple[int | None, int], Any] = field(
        default_factory=dict
    )
    # MLA kernel-format metadata memo (``impls.mla.MLAForwardMetadata``);
    # same one-forward lifetime as ``kernel_metadata_cache``.
    mla_metadata: MLAForwardMetadata | None = None
    # Snapshot once per forward, rather than reading the environment in every
    # layer. A subsequent forward sees updates to the operational kill switch.
    gqa_disabled: bool = field(
        default_factory=lambda: envs.VLLM_METAL_DISABLE_GQA_DECODE
    )
    # Immutable native length statistics, shared by all KV groups/layers.
    gqa_length_plan: Any = None
    # Per-window whole-batch and optional prefill-suffix counts for this forward.
    nax_tile_work: dict[int, tuple[NaxTileWork, NaxTileWork | None]] | None = None
    # Per-row Llama 4 query scale memo keyed by (beta, original_max); every
    # scaled layer of this forward shares it (``impls.sdpa.llama4_query_scale``).
    llama4_query_scales: dict[tuple[float, int], Any] = field(default_factory=dict)
    # Next HC, raw state, norm, injection gate (absent for the final mixer),
    # and optional activated down projection.
    qwen4_mixed_hc_transition: tuple[Any, Any, Any, Any, Any] | None = None
    # Lazy combined result and its routed, scale, shared operands. Consumed
    # only if the following HC receives this exact result in this forward.
    qwen4_expert_transition: tuple[Any, Any, Any, Any] | None = field(
        default=None, init=False
    )

    # Bound only across the immediately following prefill residual update.
    qwen4_prefill_experts: tuple[Any, ...] | None = field(default=None, init=False)
    # At most one source tensor, its INT8 codes and per-group statistics.
    qwen4_int8_input: tuple[Any, Any, Any] | None = field(default=None, init=False)

    finishing_prefills: bool = field(default=False, init=False)
    # (batch row, query offset, one slot per state group), in scan order.
    prompt_checkpoints: list[tuple[int, int, tuple[int, ...]]] = field(
        default_factory=list, init=False
    )

    # QSA page addresses only. Never retain cache contents or a layer view.
    qsa_verify_pages: dict[tuple, tuple[int, int, Any, Any]] = field(
        default_factory=dict, init=False
    )

    # Sequence limit of the active Qwen4 drafter, zero without Qwen4 MTP.
    qwen4_mtp_max_seqs: int = 0
    # Installed only for a complete Qwen4 MTP text window. A replaced
    # context must revalidate its layout before reusing any step metadata.
    qwen4_verify_policy: VerifyPolicy | None = field(default=None, init=False)
    qwen4_verify_graph: VerifyGraph | None = field(default=None, init=False)
    qwen4_verify_index_ple: bool = field(default=False, init=False)
    # One-shot prefetch hook, local to this forward.
    ple_after_lookup: Callable[[], None] | None = field(default=None, init=False)
    # Keep IDs paired with their exact MLX input, never a deferred placeholder.
    qwen4_ple_tokens: tuple[Any, list[int]] | None = field(default=None, init=False)
    # Per-layer hashes belong to this forward and the original token tensor.
    qwen4_ple_hashes: dict[int, tuple[Any, Any, np.ndarray]] | None = field(
        default=None, init=False
    )
    qwen4_matrix_plan: VerificationPlan | None = field(default=None, init=False)
    qwen4_matrix_rows: int = field(default=0, init=False)
    qwen4_decode: Qwen4Decode | None = field(default=None, init=False)
    qwen4_input: PreparedDecodeInput | None = field(default=None, init=False)

    def prepare_qwen4_decode(self) -> None:
        """Called after the runner has finalized positions and row consumption."""
        import mlx.core as mx

        self.qwen4_decode = None
        if (
            self.is_single_text_decode
            and not self.qwen4_final_tail_rows
            and envs.VLLM_METAL_QWEN4_FAST_HOST
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            self.qwen4_decode = Qwen4Decode.snapshot()

    @property
    def has_text_prefill_suffix(self) -> bool:
        """Ordinary one-token decodes followed by nonempty text prompt spans."""
        n = self.num_decode_requests
        cu = self.cu_seqlens
        return (
            self.verify_window_q == 1
            and self.segment_positions is None
            and not self.all_rows_consumed
            and 0 <= n == self.num_decode_tokens < len(self.offsets)
            and cu is not None
            and len(cu) == len(self.offsets) + 1
            and cu[: n + 1] == list(range(n + 1))
            and all(cu[i] < cu[i + 1] for i in range(n, len(self.offsets)))
        )

    def is_text_decode_batch(self, rows: int) -> bool:
        """One text token per request, without a prefill tail or verification."""
        return (
            rows > 0
            and self.num_decode_requests
            == self.num_decode_tokens
            == len(self.offsets)
            == rows
            and self.cu_seqlens == list(range(rows + 1))
            and self.verify_window_q == 1
            and self.segment_positions is None
            and not self.all_rows_consumed
        )

    @property
    def is_qwen4_verify_batch(self) -> bool:
        """Multiple complete text verification windows in request-major order."""
        width = self.verify_window_q
        n = self.num_decode_requests
        return (
            self.qwen4_mtp_max_seqs >= n
            and width > 1
            and n == len(self.offsets) > 1
            and self.num_decode_tokens == n * width
            and self.cu_seqlens == list(range(0, n * width + 1, width))
            and not self.qwen4_final_tail_rows
            and not self.all_rows_consumed
            and self.segment_positions is None
        )

    @property
    def is_qwen4_hc_batch(self) -> bool:
        """HC can process unequal short windows without assuming a row stride."""
        return self.is_qwen4_verify_batch or (
            self.qwen4_matrix_rows > 0
            and (self.draft_tree is not None or self.verify_window_q <= 3)
        )

    @property
    def is_single_text_decode(self) -> bool:
        """One ordinary text decode row, excluding prefill and verify windows."""
        return self.qwen4_decode is not None or self.is_text_decode_batch(1)


def set_context(ctx: PagedAttentionContext) -> None:
    _thread_local.paged_ctx = ctx


def get_context() -> PagedAttentionContext | None:
    return getattr(_thread_local, "paged_ctx", None)


def clear_context() -> None:
    _thread_local.paged_ctx = None


# ---------------------------------------------------------------------------
# OffsetCache — thin shim so the model's create_attention_mask / RoPE work
# ---------------------------------------------------------------------------


class OffsetCache:
    """Fake KV cache that stores no data — only satisfies mlx_lm's protocol.

    The mlx_lm model expects ``cache=`` to be a list of cache objects (one
    per layer) and reads two things from each:
    - ``cache.offset``: RoPE position index for the current token(s).
    - ``cache.make_mask(N)``: attention mask (``"causal"`` for multi-token
      prefill, ``None`` for single-token decode where no mask is needed).

    With paged attention, real K/V lives in the MPS paged cache (managed by
    the attention wrapper), NOT in these objects.  OffsetCache is a shim so
    that mlx_lm's RoPE and masking logic work without changes.

    Note: during batched decode the model runner passes a single shared
    ``OffsetCache(max_offset)`` per layer.  The actual per-request RoPE
    offsets come from ``ctx.offsets`` inside the attention wrapper, not
    from this object.
    """

    def __init__(self, offset: int, index: int | None = None) -> None:
        self.offset = offset
        # Position in the cache list passed to the model. A looped model hands
        # each loop of a layer its own entry, so this names that loop's KV layer.
        self.index = index

    # --- satisfy KVCache protocol expected by create_attention_mask ---------

    def make_mask(
        self,
        N: int,  # noqa: N803
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Any:
        if N == 1:
            return None
        if return_array:
            return create_causal_mask(N, self.offset, window_size=window_size)
        return "causal"


# ---------------------------------------------------------------------------
# Prepare functions — called before each forward pass
# ---------------------------------------------------------------------------


def prepare_grouped(
    decode_requests: Sequence[
        tuple[Sequence[Sequence[int]], int] | tuple[Sequence[Sequence[int]], int, int]
    ],
    prefill_requests: Sequence[tuple[Sequence[Sequence[int]], int, int]],
    block_sizes: Sequence[int],
    merge_verify_windows: bool = False,
    *,
    slotless_groups: frozenset[int] = frozenset(),
    tq_prefill_workspace_bytes: int = 0,
    all_rows_consumed: bool = False,
) -> None:
    """Compute metadata for every scheduler KV-cache group in one forward pass.

    Packs decode tokens followed by prefill tokens into a single flattened
    sequence. ``cu_seqlens`` marks attention segments so the varlen kernel
    handles decode and prefill subsequences in one dispatch.

    Args:
        decode_requests: list of ``(block_ids, seq_len)`` or
            ``(block_ids, seq_len, num_tokens)`` for decode requests.
            ``block_ids`` carries one list per scheduler cache group.
            ``seq_len`` = tokens already cached before this step. ``num_tokens``
            defaults to 1; a larger value is a speculative-verification
            window, kept as one multi-token segment.
        prefill_requests: list of ``(block_ids, num_tokens, start_pos)`` for
            prefill.  ``start_pos`` is the position of the first token in this
            chunk (0 for a fresh prefill, >0 for continuation chunks).
        block_sizes: tokens per KV cache block, ordered by scheduler group.
        slotless_groups: groups such as circular buffers whose consumers use
            the block table with their own row addressing.
        merge_verify_windows: keep a multi-token decode request as ONE
            cu_seqlens segment (the window-mode layout).  Defaults to
            False — the expanded per-token layout — because window mode
            is opt-in runtime policy (the runner passes its
            merge_verify_windows property); a caller must ask for the
            merged shape explicitly.  Keep False for models the window
            path does not serve: MLA native decode and the GDN layers of
            hybrids admit only one-row decode segments, and heads past
            PA_WINDOW_MAX_HEAD_SIZE would leave the decode kernel for
            the tiled one.
        tq_prefill_workspace_bytes: allowance already reserved by the worker
            before KV allocation. Defaults to zero, disabling materialization.
        all_rows_consumed: the caller reads (prompt logprobs) or routes (LoRA)
            every packed row's output, so row-reducing fast paths must keep
            every row. Defaults to False.
    """
    group_slot_mappings: list[list[int]] = [[] for _ in block_sizes]
    group_block_tables: list[list[list[int]]] = [[] for _ in block_sizes]
    cu_seqlens: list[int] = [0]
    context_lens: list[int] = []
    offsets: list[int] = []

    max_decode_window = 1
    num_decode_tokens = 0
    max_decode_context_len = 0

    # Decode requests first.  Multi-token decode requests are speculative
    # verification windows.  The default expanded layout keeps one segment
    # per row; the window-mode layout keeps one segment per request.
    for decode_request in decode_requests:
        if len(decode_request) == 2:
            block_ids_by_group, seq_len = decode_request
            num_tokens = 1
        else:
            block_ids_by_group, seq_len, num_tokens = decode_request
        num_decode_tokens += num_tokens
        max_decode_context_len = max(max_decode_context_len, seq_len + num_tokens)

        for group_index, block_size in enumerate(block_sizes):
            block_ids = block_ids_by_group[group_index]
            block_table = (
                block_ids if isinstance(block_ids, PageRevision) else list(block_ids)
            )
            if group_index not in slotless_groups:
                for pos in range(seq_len, seq_len + num_tokens):
                    block_idx = block_ids[pos // block_size]
                    group_slot_mappings[group_index].append(
                        block_idx * block_size + (pos % block_size)
                    )
            if num_tokens > 1 and not merge_verify_windows:
                group_block_tables[group_index].extend(
                    block_table for _ in range(num_tokens)
                )
            else:
                group_block_tables[group_index].append(block_table)

        if num_tokens > 1 and not merge_verify_windows:
            # Expanded layout: one single-token segment per window row,
            # byte-for-byte the pre-window-mode metadata.
            for pos in range(seq_len, seq_len + num_tokens):
                cu_seqlens.append(cu_seqlens[-1] + 1)
                context_lens.append(pos + 1)  # including this decode token
                offsets.append(pos)  # RoPE position
            continue
        cu_seqlens.append(cu_seqlens[-1] + num_tokens)
        context_lens.append(seq_len + num_tokens)  # including window tokens
        offsets.append(seq_len)  # RoPE position of the first window token
        max_decode_window = max(max_decode_window, num_tokens)

    # Prefill requests (variable tokens each, starting at start_pos)
    for block_ids_by_group, num_tokens, start_pos in prefill_requests:
        for group_index, block_size in enumerate(block_sizes):
            block_ids = block_ids_by_group[group_index]
            block_table = list(block_ids)
            if group_index not in slotless_groups:
                for pos in range(start_pos, start_pos + num_tokens):
                    block_idx = block_ids[pos // block_size]
                    group_slot_mappings[group_index].append(
                        block_idx * block_size + (pos % block_size)
                    )
            group_block_tables[group_index].append(block_table)

        cu_seqlens.append(cu_seqlens[-1] + num_tokens)
        context_lens.append(start_pos + num_tokens)
        offsets.append(start_pos)

    kv_groups = tuple(
        PagedKVGroupContext(
            slot_mapping=group_slot_mappings[group_index],
            block_tables=group_block_tables[group_index],
            block_size=block_size,
        )
        for group_index, block_size in enumerate(block_sizes)
    )

    set_context(
        PagedAttentionContext(
            slot_mapping=kv_groups[0].slot_mapping,
            block_tables=kv_groups[0].block_tables,
            context_lens=context_lens,
            cu_seqlens=cu_seqlens,
            offsets=offsets,
            num_decode_requests=len(decode_requests),
            num_decode_tokens=num_decode_tokens,
            max_decode_context_len=max_decode_context_len,
            # Window routing applies only to pure-verification batches. Any
            # prefill segment keeps the whole batch on a prefill kernel (tiled,
            # or NAX on M5), never the verification-window kernel.
            verify_window_q=1 if prefill_requests else max_decode_window,
            kv_groups=kv_groups,
            tq_prefill_workspace_bytes=tq_prefill_workspace_bytes,
            all_rows_consumed=all_rows_consumed,
        )
    )


def prepare_unified(
    decode_requests: list[tuple[list[int], int] | tuple[list[int], int, int]],
    prefill_requests: list[tuple[list[int], int, int]],
    block_size: int,
    *,
    merge_verify_windows: bool = False,
    tq_prefill_workspace_bytes: int = 0,
) -> None:
    """Prepare one legacy KV-cache group through :func:`prepare_grouped`."""
    grouped_decode: list[
        tuple[list[list[int]], int] | tuple[list[list[int]], int, int]
    ] = []
    for decode_request in decode_requests:
        if len(decode_request) == 2:
            block_ids, seq_len = decode_request
            grouped_decode.append(([block_ids], seq_len))
        else:
            block_ids, seq_len, num_tokens = decode_request
            grouped_decode.append(([block_ids], seq_len, num_tokens))

    grouped_prefill = [
        ([block_ids], num_tokens, start_pos)
        for block_ids, num_tokens, start_pos in prefill_requests
    ]
    prepare_grouped(
        grouped_decode,
        grouped_prefill,
        (block_size,),
        merge_verify_windows=merge_verify_windows,
        tq_prefill_workspace_bytes=tq_prefill_workspace_bytes,
    )
