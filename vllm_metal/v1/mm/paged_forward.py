# SPDX-License-Identifier: Apache-2.0
"""Pack vision features and per-segment positions for paged multimodal forward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx
import numpy as np
from vllm.logger import init_logger

from vllm_metal.attention.caches.qsa import QSAMRoPE
from vllm_metal.attention.context import get_context
from vllm_metal.multimodal import merge_multimodal_embeddings
from vllm_metal.v1.qwen_mtp_proposer import QwenMTPProposer

if TYPE_CHECKING:
    from vllm_metal.attention.context import OffsetCache
    from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
    from vllm_metal.v1.mm import EncoderCache
    from vllm_metal.v1.model_runner import MetalModelRunner, PrefillRequest
    from vllm_metal.v1.spec_decode import PagedDecodeSegment

logger = init_logger(__name__)


@dataclass
class MMBidiState:
    """Image-block ranges of one multimodal request (bidirectional image attention)."""

    ranges: list[tuple[int, int]]  # half-open absolute soft-token ranges
    first_prefill_start: int  # start_pos of the request's first chunk on this engine
    # A block did not fit one step: the whole request stays causal.
    causal_only: bool = False


class _VisualRows:
    """Collect the same live rows for the token mask and every visual layer."""

    def __init__(self, length: int) -> None:
        self.mask = np.zeros(length, dtype=bool)
        self.embeddings: list[mx.array] = []
        self.layers: list[list[mx.array]] = []
        self.has_deepstack: bool | None = None

    def append_chunk(
        self,
        encoder_cache: EncoderCache,
        pr: PrefillRequest,
        cursor: int,
        sorted_features: list[MultiModalFeatureSpec],
    ) -> None:
        n = len(pr.token_ids)
        for feature in sorted_features:
            position = feature.mm_position
            f_start = position.offset
            f_end = f_start + position.length
            chunk_start = pr.start_pos
            chunk_end = pr.start_pos + n
            inter_start = max(f_start, chunk_start)
            inter_end = min(f_end, chunk_end)
            if inter_start >= inter_end:
                continue  # feature doesn't overlap this chunk
            length = inter_end - inter_start
            chunk_local = inter_start - chunk_start
            feature_local = inter_start - f_start

            # ``is_embed`` marks which placeholder positions take an
            # encoder row: Gemma 4 wraps its image tokens in boi/eoi
            # text tokens, so the encoder emits fewer rows than the
            # placeholder is long.  ``None`` means every position.
            embed_start, embed_end = position.get_embeds_indices_in_range(
                feature_local, feature_local + length
            )
            if embed_start == embed_end:
                continue  # only marker tokens landed in this chunk

            result = encoder_cache.encoder_outputs.get(feature.identifier)
            if result is None:
                raise RuntimeError(
                    f"Encoder output for feature {feature.identifier!r} "
                    f"of request {pr.req_id!r} is missing; the encoder "
                    f"gate should have populated it before prefill."
                )

            packed_start = cursor + chunk_local
            is_embed = position.is_embed
            if is_embed is None:
                self.mask[packed_start : packed_start + length] = True
            else:
                self.mask[packed_start : packed_start + length] = (
                    is_embed[feature_local : feature_local + length].cpu().numpy()
                )

            self.embeddings.append(result.hidden_states[embed_start:embed_end])

            # Deepstack: same embed-aware slice per layer.
            layers = result.deepstack_visual_embeds
            this_has = layers is not None
            if self.has_deepstack is None:
                self.has_deepstack = this_has
            elif self.has_deepstack != this_has:
                raise RuntimeError(
                    f"Mixed deepstack presence across features for "
                    f"request {pr.req_id!r}: either all features must "
                    f"carry ``deepstack_visual_embeds`` or none.  "
                    f"Partial deepstack would leave the LM with mask "
                    f"positions that out-number the concatenated "
                    f"residual rows."
                )
            if not this_has:
                continue
            assert layers is not None
            if not self.layers:
                self.layers = [[layer[embed_start:embed_end]] for layer in layers]
            elif len(self.layers) != len(layers):
                raise RuntimeError(
                    f"Inconsistent deepstack layer count across "
                    f"features for request {pr.req_id!r}: expected "
                    f"{len(self.layers)}, got {len(layers)}."
                )
            else:
                for layer_idx, layer in enumerate(layers):
                    self.layers[layer_idx].append(layer[embed_start:embed_end])


def _bidi_ranges_for_chunk(
    states: dict[str, MMBidiState],
    pr: PrefillRequest,
    features: list[MultiModalFeatureSpec],
) -> list[tuple[int, int]] | None:
    """Image-block ranges this chunk may attend bidirectionally.

    A block is kept only when it is fully available to this step: it ends
    inside the chunk, still has rows to compute, and either starts inside
    the chunk or started before this request's first chunk (a cross-request
    prefix hit whose head is already in the cache).  A block that reaches
    this chunk but does not fit switches the whole request to causal
    attention (the pre-sidecar semantics) with one warning — decided before any
    K/V of the block is written.
    """
    state = states.get(pr.req_id)
    if state is None:
        ranges: list[tuple[int, int]] = []
        for feature in features:
            for start, end in feature.mm_position.extract_embeds_range():
                ranges.append((int(start), int(end) + 1))
        state = MMBidiState(ranges=ranges, first_prefill_start=pr.start_pos)
        states[pr.req_id] = state
    if state.causal_only:
        return None
    chunk_end = pr.start_pos + len(pr.token_ids)
    kept: list[tuple[int, int]] = []
    for r0, r1 in state.ranges:
        if r1 <= pr.start_pos or r0 >= chunk_end:
            continue  # already computed, or not reached yet
        fits = r1 <= chunk_end and (
            r0 >= pr.start_pos or r0 < state.first_prefill_start
        )
        if not fits:
            state.causal_only = True
            logger.warning(
                "Metal: image block %s of request %s does not fit one prefill "
                "step; falling back to causal attention for the rest of the "
                "request (raise --max-num-batched-tokens or lower --max-num-seqs)",
                (r0, r1),
                pr.req_id,
            )
            return None
        kept.append((r0, r1))
    return kept or None


def run_paged_forward(
    runner: MetalModelRunner,
    input_ids: mx.array,
    offset_caches: list[OffsetCache],
    prefill_reqs: list[PrefillRequest],
    decode_segments: tuple[PagedDecodeSegment, ...],
    *,
    hidden_states_only: bool = False,
) -> tuple[Any, dict[str, int]]:
    """Run paged forward through ``adapter.call_lm`` with packed splice.

    ``hidden_states_only`` calls ``adapter.call_lm_hidden_states`` instead
    and returns the final hidden states, for the caller's selective head.

    Builds per-segment M-RoPE positions (sliced out of the full-prompt
    positions for mm prefill chunks, computed as ``cache_start_pos +
    delta + arange(num_query_tokens)`` for mm decode), splices vision
    embeds into the packed text embeds at placeholder positions
    flagged by ``mm_position.is_embed`` (all positions when the mask
    is absent), chunk-aware: each feature only contributes the
    encoder rows whose placeholders land in *this* chunk, and
    concatenates per-layer deepstack residual arrays across all mm
    prefill segments in packed order.

    Sets ``ctx.segment_positions`` so ``apply_packed_rope`` reads
    caller-supplied positions on mm segments and falls back to the
    int-offset arange path on text segments.

    Qwen MTP verifies one merged window per request. Each window takes
    one position array spanning its anchor and all scheduled draft rows.
    """
    adapter = runner._multimodal_adapter
    assert adapter is not None and adapter.forward_ready
    encoder_cache = runner.encoder_cache
    assert encoder_cache is not None

    if any(segment.num_query_tokens > 1 for segment in decode_segments) and not (
        isinstance(runner._drafter, QwenMTPProposer) and runner.merge_verify_windows
    ):
        raise NotImplementedError(
            "Speculative decode on the multimodal paged path requires "
            "Qwen MTP with merged verification windows."
        )

    plan = runner.hybrid_runtime_plan
    qsa = plan.qsa_indexer if plan is not None else None
    qsa_groups: list[mx.array | None] = []
    mm_prefill_deltas: dict[str, int] = {}
    visual = _VisualRows(int(input_ids.shape[1]))
    ctx_segment_positions: list[Any] = []
    ctx_segment_bidi: list[list[tuple[int, int]] | None] = []
    kinds = frozenset(getattr(adapter, "bidirectional_layer_kinds", frozenset()))
    position_ids_parts: list[mx.array] = []
    cursor = 0

    for segment in decode_segments:
        n = segment.num_query_tokens
        state = runner._request_states.get(segment.req_id)
        is_mm_decode = state is not None and state.mrope_position_delta is not None
        start = segment.cache_start_pos
        offset_arr = np.arange(start, start + n, dtype=np.int32)
        if is_mm_decode:
            assert state is not None and state.mrope_position_delta is not None
            offset_arr += state.mrope_position_delta
        seg_positions = mx.broadcast_to(mx.array(offset_arr)[None, None, :], (3, 1, n))
        ctx_segment_positions.append(seg_positions if is_mm_decode else None)
        if qsa is not None:
            groups = None
            if is_mm_decode:
                assert state is not None and state.qsa_mrope is not None
                groups = state.qsa_mrope.decode_groups(start, start + n)
            qsa_groups.append(groups)
        ctx_segment_bidi.append(None)
        position_ids_parts.append(seg_positions)
        cursor += n

    for pr in prefill_reqs:
        n = len(pr.token_ids)
        if runner._is_mm_request(pr.req_id):
            full_prompt = pr.full_prompt_token_ids
            if full_prompt is None:
                raise RuntimeError(
                    f"mm prefill request {pr.req_id!r} reached paged forward "
                    f"without full_prompt_token_ids; _build_prefill_pack bug."
                )
            sorted_features = sorted(
                encoder_cache.mm_features[pr.req_id],
                key=lambda f: f.mm_position.offset,
            )
            end = pr.start_pos + n
            if qsa is None:
                positions, delta = adapter.get_mrope_input_positions(
                    full_prompt, sorted_features
                )
                seg_positions = positions[..., pr.start_pos : end]
            else:
                state = runner._request_states[pr.req_id]
                if state.qsa_mrope is None:
                    positions, delta = adapter.get_mrope_input_positions(
                        full_prompt, sorted_features
                    )
                    state.qsa_mrope = QSAMRoPE(positions, delta, qsa.compress_ratio)
                seg_positions, groups = state.qsa_mrope.prefill_chunk(pr.start_pos, end)
                qsa_groups.append(groups)
                delta = state.qsa_mrope.delta
            mm_prefill_deltas[pr.req_id] = int(delta)
            ctx_segment_positions.append(seg_positions)
            ctx_segment_bidi.append(
                _bidi_ranges_for_chunk(runner._mm_bidi_states, pr, sorted_features)
                if kinds
                else None
            )
            position_ids_parts.append(seg_positions)

            visual.append_chunk(encoder_cache, pr, cursor, sorted_features)
        else:
            # text prefill: mark segment as None so attention uses the
            # int-offset arange path.
            offset_arr = np.arange(pr.start_pos, pr.start_pos + n, dtype=np.int32)
            seg_positions = mx.broadcast_to(
                mx.array(offset_arr)[None, None, :], (3, 1, n)
            )
            if qsa is not None:
                qsa_groups.append(None)
            ctx_segment_positions.append(None)
            ctx_segment_bidi.append(None)
            position_ids_parts.append(seg_positions)
        cursor += n

    inputs_embeds_text = adapter.embed_tokens(input_ids)
    visual_pos_masks = mx.array(visual.mask)[None, :]
    if visual.embeddings:
        inputs_embeds = merge_multimodal_embeddings(
            inputs_embeds_text, visual.embeddings, visual_pos_masks
        )
    else:
        inputs_embeds = inputs_embeds_text

    deepstack_visual_embeds: Any | None = None
    if visual.layers:
        deepstack_visual_embeds = [
            mx.concatenate(layer_parts, axis=0) for layer_parts in visual.layers
        ]

    position_ids = mx.concatenate(position_ids_parts, axis=2)

    # Hand per-segment positions to ``apply_packed_rope`` via the paged
    # context, unless the adapter's LM derives positions from
    # ``ctx.offsets`` (mlx_lm ``rope(x, offset=)`` rejects explicit
    # positions, and a list of ``None`` would also defeat the batched
    # decode RoPE path).
    ctx = get_context()
    if ctx is not None:
        ctx.segment_positions = (
            ctx_segment_positions
            if getattr(adapter, "supplies_segment_positions", True)
            else None
        )
        ctx.qsa_group_positions = qsa_groups if qsa is not None else None
        ctx.bidi_layer_kinds = kinds
        ctx.segment_bidi_ranges = (
            ctx_segment_bidi if kinds and any(ctx_segment_bidi) else None
        )

    call_lm = (
        cast(Any, adapter).call_lm_hidden_states
        if hidden_states_only
        else adapter.call_lm
    )
    model_output = call_lm(
        input_ids,
        inputs_embeds,
        offset_caches,
        position_ids,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
    )
    return model_output, mm_prefill_deltas
