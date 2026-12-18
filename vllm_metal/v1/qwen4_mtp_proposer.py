# SPDX-License-Identifier: Apache-2.0
"""Qwen4 worker drafts, recursive verification and prefix-copy handoff."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal import envs
from vllm_metal.attention.impls.affine_q6 import is_affine_q6_head
from vllm_metal.v1.proposer import DraftEligibility, PendingDraftIds
from vllm_metal.v1.qwen4_draft_vocab import (
    coarse_candidates,
    make_coarse,
)
from vllm_metal.v1.qwen_mtp_proposer import (
    QwenMTPProposer,
    _DraftInput,
    _DraftSeed,
    _RequestDraftState,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.spec_decode import (
        SpeculativeDecodeController,
    )

    _DraftSelector = Callable[[mx.array], mx.array]

logger = init_logger(__name__)

_QWEN4_VOCAB_SIZE = 248_320
_QWEN4_TEXT_VOCAB_SIZE = 248_044
_QWEN4_DRAFT_HISTORY = 256


class Qwen4MTPProposer(QwenMTPProposer):
    """Embedded native MTP using the model's QSA-aware request caches."""

    _defer_drafts = True
    _coarse: tuple[mx.array, ...] | None = None
    _qsa_bytes: tuple[int, int, int, int] | None = None

    def __init__(
        self, *, drafter: Any, controller: SpeculativeDecodeController
    ) -> None:
        super().__init__(drafter=drafter, controller=controller)
        self._draft_vocab_size = envs.VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE
        self._shortlist = self._build_draft_shortlist()

    @classmethod
    def build(cls, runner: MetalModelRunner) -> Qwen4MTPProposer:
        from vllm_metal.v1.qwen4_mtp import load_qwen4_mtp_head

        spec = runner.vllm_config.speculative_config
        if spec is None or spec.num_speculative_tokens not in (1, 2):
            raise ValueError("Qwen4 MTP requires a supported draft depth")
        checkpoint = runner._model_lifecycle.checkpoint_dir
        if checkpoint is None:
            raise ValueError("Qwen4 MTP requires the local target checkpoint")
        drafter = load_qwen4_mtp_head(checkpoint)
        args = runner._model_adapter.text_model(runner.model).args
        if (args.hc_count, args.hidden_size) != (
            drafter.args.hc_count,
            drafter.args.hidden_size,
        ):
            raise ValueError("Qwen4 target and draft HC geometry do not match")
        drafter.bind(runner.model)
        worker = cls(drafter=drafter, controller=runner._spec_decode_controller)
        if (
            worker._shortlist is not None
            and worker._controller.draft_sampler is None
            and drafter.args.hidden_size % 128 == 0
            and mx.default_device() == mx.gpu
        ):
            worker._coarse = make_coarse(drafter._lm_head_fn)
        return worker

    def _greedy(
        self, hidden: mx.array, *, skip: tuple[int, int] | None = None
    ) -> mx.array:
        if self._coarse is None or hidden.shape[0] == 0:
            return super()._greedy(hidden)
        ids, scores = coarse_candidates(
            self._drafter._lm_head_fn,
            hidden,
            self._coarse,
            skip=skip,
            candidates=32 if skip is not None else 64,
        )
        best = mx.argmax(scores, axis=-1, keepdims=True)
        logger.info_once(
            "Qwen4 draft coarse candidate rescore active for %d rows", hidden.shape[0]
        )
        return mx.take_along_axis(ids, best, axis=1)[:, 0]

    def _build_draft_shortlist(self) -> _DraftSelector | None:
        prefix = self._draft_vocab_size
        head = getattr(self._drafter, "_lm_head_fn", None)
        if (
            not envs.VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB
            or not 0 < prefix < _QWEN4_VOCAB_SIZE
            or head is None
            or not is_affine_q6_head(head)
            or head.weight.shape[0] != _QWEN4_VOCAB_SIZE
            or head.scales.ndim != 2
            or head.scales.shape[0] != _QWEN4_VOCAB_SIZE
        ):
            return None

        # Keep views for proposals only. The target still verifies with the full head.
        weight = head.weight[:prefix]
        scales = head.scales[:prefix]
        biases = head.biases[:prefix]
        group_size, bits, mode = head.group_size, head.bits, head.mode

        def select(hidden: mx.array) -> mx.array:
            logits = mx.quantized_matmul(
                hidden,
                weight,
                scales,
                biases,
                transpose=True,
                group_size=group_size,
                bits=bits,
                mode=mode,
            )
            # A row prefix starts at zero, so every index is already a full-vocab ID.
            return mx.argmax(logits, axis=-1).astype(mx.int32)

        return select

    def _within_draft_vocabulary(self, request: RequestState) -> bool:
        history = request.token_ids
        size = min(len(history), _QWEN4_DRAFT_HISTORY)
        if request.generated_tokens < 2 or not size:
            return False
        # Use the same maximum out-of-prefix fraction for shorter histories.
        limit = 3 * size // _QWEN4_DRAFT_HISTORY
        outside = 0
        for token in islice(reversed(history), size):
            if self._draft_vocab_size <= token < _QWEN4_TEXT_VOCAB_SIZE:
                outside += 1
                if outside > limit:
                    return False
        return True

    def _draft_selector(
        self, ctx: ProposeContext, seeds: Sequence[_DraftSeed]
    ) -> _DraftSelector:
        if self._shortlist is None or not seeds or ctx.prefill_reqs:
            return self._greedy

        # The output head projects active seeds together. A paused peer
        # contributes no row and cannot veto the other requests' shortlist.
        requests = dict(ctx.decode_reqs)
        for state, _, _ in seeds:
            request = requests.get(state.req_id)
            if request is None or not self._within_draft_vocabulary(request):
                return self._greedy
        if self._stats.num_draft_vocab_shortlist_request_steps == 0:
            logger.info_once(
                "Qwen4 MTP draft vocabulary shortlist active (%d rows)",
                self._draft_vocab_size,
            )
        self._stats.num_draft_vocab_shortlist_request_steps += len(seeds)
        return self._shortlist

    def _trim_draft_cache(self, cache: Any, count: int) -> None:
        # Pinned mlx-vlm invalidates every index block on trim. A native
        # Qwen4 text draft cache has no left padding: whole groups ending
        # before the new offset retain identical raw keys and positions.
        before = cache.nbytes
        keys = cache.index_block_keys
        ratio = cache.index_block_ratio
        cache.trim(count)
        if isinstance(keys, mx.array) and keys.ndim == 4 and ratio:
            keep = min(keys.shape[2], cache.offset // ratio)
            if keep:
                cache.index_block_keys = keys[:, :, :keep]
                cache.index_block_ratio = ratio
        # QSA trims the index tensors even when the KV backing stays allocated.
        self.cache_budget.used_bytes += cache.nbytes - before

    def _can_issue_batch(
        self,
        ctx: ProposeContext,
        seeds: Sequence[_DraftSeed],
    ) -> bool:
        if envs.VLLM_METAL_QWEN4_MTP_COMMIT == "per_row" or len(ctx.decode_reqs) < 2:
            return True
        # Don't force all peers through a verification and rollback when
        # a surviving request cannot advance by more than one token.
        issued = {state.req_id for state, _, _ in seeds}
        return all(
            rid in issued
            or self._controller.draft_eligibility(request, sampled)
            is DraftEligibility.FINISHED
            for (rid, request), sampled in zip(
                ctx.decode_reqs, ctx.decode_token_ids, strict=True
            )
        )

    def _propose(self, ctx: ProposeContext) -> DraftTokenIds | PendingDraftIds | None:
        # A peer can join on the very next scheduler tick, even after an
        # isolated prefill. Ingest the prompt but leave the first decode
        # row unexpanded so it cannot change a peer's packed prefill.
        if ctx.prefill_reqs:
            ctx = replace(ctx, num_speculative_tokens=0)
        try:
            result = super()._propose(ctx)
            if result is None:
                return None
            issued = (
                result.rows if isinstance(result, PendingDraftIds) else result.req_ids
            )
            if len(issued) > 1:
                logger.info_once(
                    "Qwen4 multi-request drafts issued (commit=%s)",
                    envs.VLLM_METAL_QWEN4_MTP_COMMIT,
                )
            return result
        finally:
            # Feedback is consumed within a single round. A slice of the last
            # prompt row must not pin an entire prefill tensor across rounds.
            for state in self._states.values():
                state.draft_feedback_hc = None

    @staticmethod
    def _draft_feedback(state: _RequestDraftState, head_input: mx.array) -> mx.array:
        del head_input
        if state.draft_feedback_hc is None:
            raise RuntimeError("Qwen4 MTP has no draft feedback HC state")
        return state.draft_feedback_hc

    def _new_request_cache(self) -> list[Any]:
        return self._drafter.make_cache()

    def _kv_bytes_per_token(self) -> int:
        from vllm_metal.v1.qwen4_mtp import forward_qwen4_mtp_head

        d = self._drafter
        ratio = d.layers[0].self_attn.indexer.compress_ratio
        ids = mx.zeros((1, ratio), dtype=mx.int32)
        embed = d._input_embed(ids)
        hc = mx.zeros((*ids.shape, d.args.hc_count * d.args.hidden_size), embed.dtype)
        (cache,) = d.make_cache()
        forward_qwen4_mtp_head(d, embed, hc, ids, [cache], 0)
        k, v, raw, positions, blocks, _ = cache.state
        kv = (k.nbytes + v.nbytes) // ratio
        raw_and_position = (raw.nbytes + positions.nbytes) // ratio
        pooled = blocks.nbytes
        self._qsa_bytes = kv, raw_and_position, pooled, ratio
        return kv + raw_and_position + (pooled + ratio - 1) // ratio

    def _reservation(self, state: _RequestDraftState, n: int) -> int:
        if self._qsa_bytes is None:
            raise RuntimeError("Qwen4 MTP cache bytes were not profiled")
        kv, raw, pooled, ratio = self._qsa_bytes
        (cache,) = state.cache
        end = cache.offset + n
        capacity = max(
            (end + cache.step - 1) // cache.step * cache.step,
            cache.keys.shape[2] if cache.keys is not None else 0,
        )
        upper_bytes = capacity * kv + end * raw + end // ratio * pooled
        return upper_bytes

    def _forward_many(self, jobs: list[_DraftInput]) -> list[mx.array | None]:
        if len(jobs) < 2:
            return super()._forward_many(jobs)
        from vllm_metal.v1.qwen4_draft_attention import DraftAttention
        from vllm_metal.v1.qwen4_mtp import forward_packed_head

        if not isinstance(self._drafter.layers[0].self_attn, DraftAttention):
            return super()._forward_many(jobs)
        budget = self.cache_budget
        bounds = [self._reservation(state, len(tokens)) for state, tokens, _ in jobs]
        before = sum(state.cache[0].nbytes for state, _, _ in jobs)
        if budget.used_bytes + sum(bounds) - before > budget.limit_bytes:
            # Preserve per-request admission order and allow partial success.
            return super()._forward_many(jobs)
        spans = [(st, len(tokens)) for st, tokens, _ in jobs]
        mixed = self._packed_rows(
            spans,
            bounds,
            before,
            lambda: forward_packed_head(self._drafter, jobs, spans),
        )
        return [mixed[i : i + 1] for i in range(len(jobs))]

    def _packed_rows(self, spans, bounds, before, forward) -> mx.array:
        # Both callers checked the combined reservation before mutating caches.
        budget = self.cache_budget
        try:
            for state, n in spans:
                cache = state.cache[0]
                cache.prefix_cache_reserve(cache.offset + n)
            mixed, feedback = forward()
        finally:
            budget.used_bytes += (
                sum(state.cache[0].nbytes for state, _ in spans) - before
            )
            budget.peak_bytes = max(budget.peak_bytes, budget.used_bytes)
        for i, ((state, count), bound) in enumerate(zip(spans, bounds, strict=True)):
            if state.cache[0].nbytes > bound:
                raise RuntimeError("Qwen4 MTP cache exceeded its profiled reservation")
            state.next_position += count
            state.draft_feedback_hc = feedback[i : i + 1]
        logger.info_once("Qwen4 packed MTP head active")
        return mixed

    def _forward(
        self,
        state: _RequestDraftState,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
    ) -> mx.array | None:
        from vllm_metal.v1.qwen4_mtp import forward_qwen4_mtp_head

        (cache,) = state.cache
        ids = mx.array(tokens, dtype=mx.int32).reshape(1, -1)
        n = ids.shape[1]
        end = cache.offset + n
        upper_bytes = self._reservation(state, n)
        before = cache.nbytes
        budget = self.cache_budget
        if budget.used_bytes + upper_bytes - before > budget.limit_bytes:
            budget.denied_growths += 1
            self._over_budget.add(state.req_id)
            return None
        try:
            cache.prefix_cache_reserve(end)
            embed = self._drafter._input_embed(ids)
            mixed, feedback = forward_qwen4_mtp_head(
                self._drafter,
                embed,
                hidden.reshape(1, n, -1),
                ids,
                state.cache,
                state.next_position,
            )
        finally:
            budget.used_bytes += cache.nbytes - before
            budget.peak_bytes = max(budget.peak_bytes, budget.used_bytes)
        if cache.nbytes > upper_bytes:
            raise RuntimeError("Qwen4 MTP cache exceeded its profiled reservation")
        state.next_position += n
        state.draft_feedback_hc = feedback[0, -1:]
        return mixed[0, -1:]
