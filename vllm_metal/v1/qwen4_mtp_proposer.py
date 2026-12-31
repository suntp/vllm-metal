# SPDX-License-Identifier: Apache-2.0
"""Qwen4 worker drafts, recursive verification and prefix-copy handoff."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import islice
from time import perf_counter
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal import envs
from vllm_metal.attention.impls.affine_q6 import is_affine_q6_head
from vllm_metal.v1.proposer import DraftEligibility, PendingDraftIds
from vllm_metal.v1.qwen4_draft_vocab import (
    coarse_candidates,
    draft_prefix,
    make_coarse,
    proposal_skip,
)
from vllm_metal.v1.qwen4_mtp_policy import (
    BatchDepth,
    OutputCorpus,
    SuffixHistory,
)
from vllm_metal.v1.qwen_mtp_proposer import (
    QwenMTPProposer,
    _DraftInput,
    _DraftSeed,
    _RequestDraftState,
)
from vllm_metal.v1.sampling_policy import is_greedy_temperature, is_nucleus_only

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_metal.v1.kv_offload.mtp_history import DraftHistory
    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    _DraftSelector = Callable[[mx.array], mx.array]

logger = init_logger(__name__)

_QWEN4_VOCAB_SIZE = 248_320
_QWEN4_TEXT_VOCAB_SIZE = 248_044
_QWEN4_DRAFT_HISTORY = 256


class Qwen4MTPProposer(QwenMTPProposer):
    """Embedded native MTP using the model's QSA-aware request caches."""

    history: DraftHistory | None = None
    _can_stream_prompt = False
    _defer_drafts = True
    _policy: BatchDepth | None = None
    _corpus: OutputCorpus | None = None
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
        if spec is None or (spec.num_speculative_tokens or 0) < 1:
            raise ValueError("Qwen4 MTP requires a positive draft count")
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
        ceiling = spec.num_speculative_tokens
        scheduled = bool(spec.num_speculative_tokens_per_batch_size)
        # Upstream supplies nonzero defaults for method=suffix. Do not
        # silently activate a shared corpus for ordinary MTP services.
        from vllm.config import SpeculativeConfig

        defaults = SpeculativeConfig.__dataclass_fields__
        capacity = spec.suffix_decoding_corpus_tokens
        requests = spec.suffix_decoding_max_cached_requests
        if capacity < 0 or requests < 0:
            raise ValueError("Suffix corpus limits must be nonnegative")
        if (
            capacity
            and requests
            and (
                capacity != defaults["suffix_decoding_corpus_tokens"].default
                or requests != defaults["suffix_decoding_max_cached_requests"].default
            )
        ):
            if ceiling < 2 or worker._controller.draft_sampler is not None:
                raise ValueError("Output reuse needs greedy MTP and at least two slots")
            worker._corpus = OutputCorpus(capacity, max_requests=requests)
        if ceiling > 1:
            worker._policy = BatchDepth(
                ceiling,
                scheduled=scheduled,
                per_row=envs.VLLM_METAL_QWEN4_MTP_COMMIT == "per_row",
            )
        if (
            worker._shortlist is not None
            and drafter.args.hidden_size % 128 == 0
            and mx.default_device() == mx.gpu
        ):
            worker._coarse = make_coarse(drafter._lm_head_fn)
        if (
            ceiling >= 2
            and not scheduled
            and worker._coarse is not None
            and envs.VLLM_METAL_QWEN4_QSA_NAX
            and not envs.VLLM_METAL_DISABLE_NAX
            and str(runner.vllm_config.cache_config.mamba_ssm_cache_dtype) == "float32"
            and str(runner.vllm_config.model_config.dtype)
            in ("torch.bfloat16", "bfloat16")
            and args.linear_num_value_heads == 32
            and args.linear_num_key_heads == 16
            and args.linear_key_head_dim == args.linear_value_head_dim == 128
            and args.linear_conv_kernel_dim == 4
            and args.num_key_value_heads == 2
            and args.head_dim == 256
            and args.num_attention_heads == 16
            and args.indexer_compress_ratio == 4
            and args.indexer_head_dim == 128
            and args.indexer_budget == 2048
            and worker._controller.draft_sampler is None
            and worker._controller.async_qwen4
            and envs.VLLM_METAL_QWEN4_MTP_COMMIT == "per_row"
            and (runner.tp is None or runner.tp.size == 1)
        ):
            import atexit

            from vllm_metal.metal import get_ops

            from .mtp_tree.cost import Budget, cost_key

            signature = cost_key(checkpoint, args, mx.device_info(), runner.vllm_config)
            worker.tree_budget = Budget(signature)
            worker.tree_budget.timer = getattr(get_ops(), "VerificationClock", None)
            atexit.register(worker.tree_budget.save)
        return worker

    def bind_tree(self, segments, reqs, enabled):
        expected, self._tree_next = self._tree_next, ()
        self.tree_current = None
        pending = self.tree_budget.pending
        if (
            enabled
            and not expected
            and pending is not None
            and (pending[2] == 2 or self.tree_budget.linear_three)
            and pending[0] == tuple(s.req_id for s in segments)
            and all(len(s.draft_token_ids) == pending[2] for s in segments)
        ):
            from .mtp_tree.verify import TreeBatch

            # A straight chain uses the original attention and state commit.
            # Only target sampling and draft-ahead share the tree machinery.
            self.tree_current = TreeBatch(segments, reqs, branched=False)
            return None
        if (
            not expected
            or not enabled
            or expected != tuple(s.req_id for s in segments)
            or any(
                len(s.draft_token_ids) != 3
                or s.draft_token_ids[self._parents[i]] == s.draft_token_ids[2]
                for i, s in enumerate(segments)
            )
        ):
            return None
        from .mtp_tree.verify import TreeBatch

        self.tree_current = TreeBatch(segments, reqs, parents=self._parents)
        self.tree_current.scores = self._tree_scores
        self.tree_current.history = self._tree_history
        logger.info_once("Qwen4 MTP target-sampled tree active")
        return self.tree_current

    def _draft(self, seeds, ctx):
        if self._branches is None:
            if (
                self._ahead is not None
                and self._pair_batch is not None
                and ctx.decode_segments is self._pair_batch[0]
                and len(seeds) == len(ctx.decode_segments)
                and all(
                    s.req_id == seg.req_id and k in (1, 2)
                    for (s, _, k), seg in zip(seeds, ctx.decode_segments, strict=True)
                )
            ):
                # The first output head was submitted with pair acceptance.
                # Reuse its IDs. Only the funded lanes need recursive work.
                primary = self._pair_batch[1]
                rows = {
                    state.req_id: primary[i : i + 1]
                    for i, (state, _, _) in enumerate(seeds)
                }
                extend = [
                    (state, rows[state.req_id], self._draft_feedback(state, h))
                    for state, h, k in seeds
                    if k == 2
                ]
                next_rows = []
                for (state, _, _), hidden in zip(
                    extend, self._forward_many(extend), strict=True
                ):
                    if hidden is not None:
                        state.round_appended += 1
                        next_rows.append((state, hidden, 1))
                if next_rows:
                    inputs = mx.concatenate([h for _, h, _ in next_rows], axis=0)
                    if self._coarse is not None:
                        continuation = self._greedy(
                            inputs, skip=proposal_skip(draft_prefix(ctx.decode_reqs))
                        )
                    else:
                        continuation = self._draft_selector(ctx, next_rows)(inputs)
                    for i, (state, _, _) in enumerate(next_rows):
                        rows[state.req_id] = mx.concatenate(
                            [rows[state.req_id], continuation[i : i + 1]]
                        )
                self.tree_budget.stats["head_reuse"] += 1
                return rows
            return super()._draft(seeds, ctx)
        self._parents = tuple(
            0 if st.req_id in self._branches else self.tree_budget.parent(st.req_id)
            for st, _, _ in seeds
        )
        alternatives = []
        self._runner_up = []
        rows = super()._draft(seeds, ctx)
        if (
            len(self._runner_up) == 2
            and len(rows) == len(seeds)
            and all(x.size == 2 for x in rows.values())
        ):
            for i, (state, _, _) in enumerate(seeds):
                rid = state.req_id
                seq = rows[rid]
                ids, mass = self._runner_up[self._parents[i]]
                alternative = ids[i : i + 1]
                alternatives.append(mass[i : i + 1])
                if rid in self._branches:
                    copy = self._branches[rid][0]
                    # Keep high-confidence alternatives when their calibrated
                    # hit rate exceeds the suffix predictor's empirical rate.
                    keep = self.tree_budget.keep_model(mass[i])
                    alternative = mx.where((seq[:1] == copy) | keep, alternative, copy)
                rows[rid] = mx.concatenate((seq, alternative))
            self._tree_next = tuple(rows)
            self._tree_scores = mx.concatenate(alternatives, axis=0)
            self._tree_history = self._branches
        self._runner_up = None
        return rows

    def _rank_candidates(
        self, hidden: mx.array, skip: tuple[int, int] | None
    ) -> tuple[mx.array, mx.array]:
        assert self._coarse is not None
        return coarse_candidates(
            self._drafter._lm_head_fn,
            hidden,
            self._coarse,
            skip=skip,
            candidates=32 if skip is not None else 64,
        )

    def _greedy(
        self, hidden: mx.array, *, skip: tuple[int, int] | None = None
    ) -> mx.array:
        if self._coarse is None or hidden.shape[0] == 0:
            return super()._greedy(hidden)
        ids, scores = self._rank_candidates(hidden, skip)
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
        if self._branches is not None:
            skip = proposal_skip(draft_prefix(ctx.decode_reqs))

            def select(hidden):
                if (
                    not self._runner_up
                    and self._ahead_ranks is not None
                    and self._pair_batch is not None
                    and self._pair_batch[0] is ctx.decode_segments
                ):
                    ids, scores = self._ahead_ranks
                    self.tree_budget.stats["rank_reuse"] += 1
                else:
                    ids, scores = self._rank_candidates(hidden, skip)
                first = mx.argmax(scores, axis=-1, keepdims=True)
                primary = mx.take_along_axis(ids, first, axis=1)
                runner = mx.argmax(
                    mx.where(ids == primary, -mx.inf, scores),
                    axis=-1,
                    keepdims=True,
                )
                mass = mx.softmax(scores.astype(mx.float32), axis=-1)
                self._runner_up.append(
                    (
                        mx.take_along_axis(ids, runner, axis=1)[:, 0],
                        mx.take_along_axis(mass, runner, axis=1),
                    )
                )
                return primary[:, 0]

            return select
        if (
            self.tree_budget is not None
            and self.tree_budget.linear_three
            and self._coarse is not None
        ):
            skip = proposal_skip(draft_prefix(ctx.decode_reqs))
            return lambda h: self._greedy(h, skip=skip)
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

    tree_budget = None
    tree_current = None
    _tree_next = ()
    _branches = None
    _ahead = None
    _parents = ()
    _tree_scores = None
    _tree_history = None
    _ahead_ranks = None
    _pair_probs: mx.array | None = None
    _pair_batch: (
        tuple[Sequence[PagedDecodeSegment], mx.array, mx.array | None] | None
    ) = None

    def release_requests(self, req_ids: set[str]) -> None:
        if self.tree_budget is not None:
            for rid in req_ids:
                self.tree_budget.lanes.pop(rid, None)
        if self._policy is not None:
            for rid in req_ids:
                self._policy.histories.pop(rid, None)
        super().release_requests(req_ids)

    @staticmethod
    def _corpus_scope(request: RequestState) -> str | None:
        from vllm_metal.v1.sampling_policy import has_structured_outputs

        params = request.sampling_params
        scope = (params.extra_args or {}).get("qwen4_corpus_scope")
        if (
            not isinstance(scope, str)
            or not 1 <= len(scope) <= 128
            or request.lora_id is not None
            or not is_greedy_temperature(params)
            or params.stop
            or has_structured_outputs(params)
        ):
            return None
        return scope

    def finish_output(self, request: RequestState) -> None:
        """Only index a full output ending at a length or token boundary."""
        if self._corpus is None or request.generated_tokens <= 0:
            return
        end = len(request.token_ids)
        if end != request.prompt_len + request.generated_tokens:
            return
        scope = self._corpus_scope(request)
        if scope is None:
            return
        params = request.sampling_params
        last = request.token_ids[-1]
        if last == params.eos_token_id or last in (params.stop_token_ids or ()):
            end -= 1
        elif request.generated_tokens != params.max_tokens:
            return
        if not self._corpus.reliable(request.copy_hits, request.copy_misses):
            return
        start = max(request.prompt_len, end - self._corpus.capacity)
        self._corpus.add(scope, request.token_ids[start:end])

    def clear_cache(self) -> None:
        if self.tree_budget is not None:
            self.tree_budget.lanes.clear()
            self.tree_budget.pending = None
        if self._corpus is not None:
            self._corpus.clear()
        if self._policy is not None:
            self._policy.interrupt()
        super().clear_cache()

    @property
    def parked(self) -> bool:
        """Only a live adaptive batch parked at zero has no next draft."""
        policy = self._policy
        return (
            policy is not None
            and policy.verification is not None
            and bool(policy.batch)
            and policy.depth == 0
            and not policy.copying
        )

    def can_overlap(self, scheduled: int) -> bool:
        if self._policy is None:
            return scheduled == 1
        return scheduled > 0 and self._policy.depth == 1 and not self._policy.copying

    def dispatch_pairs(
        self,
        segments: Sequence[PagedDecodeSegment],
        reqs: Sequence[tuple[str, RequestState]],
        logits: mx.array,
        hidden: mx.array,
        decision: mx.array | None,
        *,
        pending: list[Any] | None = None,
        sampling_vocab_size: int | None = None,
        engine_rng: tuple[int, int] | None = None,
    ) -> mx.array | None:
        """Submit draft pairs or append all their roots to the caller's acceptance batch."""
        from vllm_metal.v1.qwen4_draft_attention import DraftAttention
        from vllm_metal.v1.sampling_policy import (
            has_structured_outputs,
            params_allow_native_greedy,
            params_allow_native_random,
        )

        sampler = self._controller.draft_sampler
        if (
            self._pair_batch is not None
            or not segments
            or (len(segments) == 1 and decision is None and sampler is not None)
            or len(segments) != len(reqs)
            or logits.shape[:2] != (1, len(segments) * 2)
            or not envs.VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE
            or envs.VLLM_METAL_QWEN4_MTP_COMMIT != "per_row"
            or not isinstance(self._drafter.layers[0].self_attn, DraftAttention)
        ):
            return None
        states = []
        bounds = []
        before = 0
        random_targets = False
        shared_rng = False
        for i, (segment, (rid, request)) in enumerate(zip(segments, reqs, strict=True)):
            state = self._states.get(rid)
            if (
                state is None
                or state.round_appended
                or state.pending_hidden is not None
                or state.next_position != segment.cache_start_pos
                or segment.req_id != rid
                or segment.num_query_tokens != 2
                or segment.start_row != 2 * i
                or request.sampling_params.prompt_logprobs is not None
                or has_structured_outputs(request.sampling_params)
            ):
                return None
            params = request.sampling_params
            if sampler is not None and (
                self._coarse is None
                or sampling_vocab_size != self._drafter.args.vocab_size
                or not is_nucleus_only(params)
                or sampler.is_copy(rid)
            ):
                return None
            if not params_allow_native_greedy([params], [request.generated_tokens]):
                if (
                    sampling_vocab_size is None
                    or decision is not None
                    or (
                        params.seed is None
                        and (engine_rng is None or request.generator is not None)
                    )
                    or is_greedy_temperature(params)
                    or not params_allow_native_random(
                        [params], [request.generated_tokens], allow_seed=True
                    )
                ):
                    return None
                random_targets = True
                shared_rng |= params.seed is None
            states.append(state)
            bounds.append(self._reservation(state, 2))
            before += state.cache[0].nbytes
        if (
            self.cache_budget.used_bytes + sum(bounds) - before
            > self.cache_budget.limit_bytes
        ):
            return None
        # A singleton greedy decision uses [accepted length, next id].
        # The native random path consumes two target draws just like a batch.
        if len(segments) == 1 and decision is None and not random_targets:
            return None
        targets = self._pair_targets(
            logits,
            segments,
            reqs,
            decision,
            sampling_vocab_size if random_targets else None,
            engine_rng if shared_rng else None,
        )
        # Publish the small target decision before submitting the MTP
        # head so the host can handle acceptance while the draft runs.
        if decision is None:
            mx.async_eval(targets)
        draft = mx.array([s.draft_token_ids[0] for s in segments], dtype=mx.int32)
        accept = (targets[::2] == draft).astype(mx.int32)
        selected = mx.arange(len(segments), dtype=mx.int32) * 2 + accept
        from vllm_metal.v1.qwen4_mtp import forward_head_rows

        spans = [(st, 2) for st in states]
        matrix = self._packed_rows(
            spans,
            bounds,
            before,
            lambda: forward_head_rows(
                self._drafter,
                spans,
                mx.maximum(targets, 0)[None] if sampler is not None else targets[None],
                hidden[: 2 * len(states)][None],
                selected,
            ),
        )
        if self.tree_budget is not None:
            self._ahead = segments, matrix, 2
        proposals = self._pair_proposals(matrix, reqs, accept)
        for st in states:
            st.round_appended = 2
        roots = [proposals, *(st.cache[0].state for st in states)]
        next_rows = None
        # Only greedy batches benefit consistently from staging the next
        # input alongside the draft. Keep native sampling on its current path.
        if (
            pending is not None
            and not random_targets
            and len(states) > 1
            and self._controller.async_qwen4
        ):
            # Lanes clipped by an EOS or by the output limit are discarded
            # in _resolve_batch before any successor can use this matrix.
            next_rows = mx.stack(
                (targets[selected], proposals.astype(mx.int32)), axis=1
            ).reshape(1, -1)
            roots.append(next_rows)
        if self._pair_probs is not None:
            roots.append(self._pair_probs)
        if pending is None:
            mx.async_eval(*roots)
        else:
            pending.extend(roots)
        self._pair_batch = segments, proposals, next_rows
        logger.info_once("Qwen4 overlapping packed pair proposals active")
        return targets if decision is None else decision

    def _pair_targets(
        self,
        logits: mx.array,
        segments: Sequence[PagedDecodeSegment],
        reqs: Sequence[tuple[str, RequestState]],
        decision: mx.array | None,
        vocab_size: int | None,
        engine_rng: tuple[int, int] | None,
    ) -> mx.array:
        sampler = self._controller.draft_sampler
        # Two causally ordered rows per request. A rejected second row
        # remains speculative until the host trims it below. Reuse the
        # existing singleton decision to avoid a second vocabulary scan.
        if sampler is not None:
            targets = sampler.verify_on_device(
                logits[0, :, :vocab_size], reqs, segments
            )
            logger.info_once("Qwen4 fused probability verification active")
        elif vocab_size is not None:
            from vllm_metal.v1.sampling_batch import SamplingBatch
            from vllm_metal.v1.spec_decode import pair_bonus_drafts

            targets = SamplingBatch.pair_tokens(
                logits[0, :, :vocab_size],
                [r for _, r in reqs],
                engine_rng=engine_rng,
                bonus_drafts=pair_bonus_drafts(reqs, segments)
                if engine_rng is not None
                else None,
            )
            if engine_rng is not None:
                logger.info_once("Qwen4 unseeded target pairs active")
            logger.info_once("Qwen4 sampled target pairs active")
        elif decision is None:
            targets = mx.argmax(logits[0], axis=-1).astype(mx.int32)
        else:
            first = mx.where(
                decision[:1] == 0, decision[1:], segments[0].draft_token_ids[0]
            )
            targets = mx.concatenate((first, decision[1:]))
        return targets

    def _pair_proposals(
        self,
        matrix: mx.array,
        reqs: Sequence[tuple[str, RequestState]],
        accept: mx.array,
    ) -> mx.array:
        sampler = self._controller.draft_sampler
        select = (
            self._shortlist
            if self._shortlist is not None
            and all(self._within_draft_vocabulary(r) for _, r in reqs)
            else self._greedy
        )
        if select is self._shortlist:
            self._stats.num_draft_vocab_shortlist_request_steps += len(reqs)
        if self._coarse is not None and len(reqs) > 1:
            # Narrow only the proposal. Rescore with the original weights,
            # then verify all draft tokens against the full target vocabulary.
            skip = (
                (self._draft_vocab_size, _QWEN4_VOCAB_SIZE)
                if select is self._shortlist
                else proposal_skip(draft_prefix(reqs))
            )
            if sampler is not None:
                ids, scores = self._rank_candidates(matrix, skip)
                proposals, self._pair_probs = sampler.propose_after_pairs(
                    scores, ids, reqs, accept, self._drafter.args.vocab_size
                )
            elif self.tree_budget is not None:
                self._ahead_ranks = self._rank_candidates(matrix, skip)
                ids, scores = self._ahead_ranks
                proposals = mx.take_along_axis(
                    ids, mx.argmax(scores, axis=-1, keepdims=True), axis=-1
                )[:, 0]
            else:
                proposals = self._greedy(matrix, skip=skip)
        else:
            proposals = select(matrix)
        return proposals

    def dispatch_tree_ahead(self, tree, hidden, reqs):
        """Run the MTP layers from the target's compact path before host acceptance."""
        from .qwen4_draft_attention import DraftAttention
        from .qwen4_mtp import forward_head_rows

        if not isinstance(self._drafter.layers[0].self_attn, DraftAttention):
            return
        states = []
        for seg in tree.segments:
            st = self._states.get(seg.req_id)
            if (
                st is None
                or st.pending_hidden is not None
                or st.next_position - st.round_appended != seg.cache_start_pos
            ):
                return
            states.append(st)
        for st in states:
            self._rewind_feedback(st)
        # A sibling cannot be on the path alongside the competing edge.
        # A full chain, in contrast, can accept every row.
        width = tree.max_rows - int(tree.branched)
        bounds = [self._reservation(st, width) for st in states]
        before = sum(st.cache[0].nbytes for st in states)
        if (
            self.cache_budget.used_bytes + sum(bounds) - before
            > self.cache_budget.limit_bytes
        ):
            return
        spans = [(st, width) for st in states]
        selected = (
            mx.arange(len(states), dtype=mx.int32) * width + tree.result[:, 0] - 1
        )
        ids = mx.maximum(tree.result[:, 1 : width + 1], 0).reshape(1, -1)
        rows = tree.rows.reshape(-1, tree.max_rows)[:, :width].reshape(-1)
        target = hidden.reshape(-1, hidden.shape[-1])[rows][None]
        matrix = self._packed_rows(
            spans,
            bounds,
            before,
            lambda: forward_head_rows(self._drafter, spans, ids, target, selected),
        )
        for st in states:
            st.round_appended = width
        # This is a proposal only. The next full target draw is untouched.
        # Submit the first candidates while the CPU processes acceptance.
        early = ()
        if self._coarse is not None and self._controller.draft_sampler is None:
            self._ahead_ranks = self._rank_candidates(
                matrix, proposal_skip(draft_prefix(reqs))
            )
            ids, scores = self._ahead_ranks
            primary = mx.take_along_axis(
                ids, mx.argmax(scores, axis=-1, keepdims=True), axis=-1
            )[:, 0]
            self._pair_batch = tree.segments, primary, None
            early = (primary,)
        mx.async_eval(matrix, *early, *(st.cache[0].state for st in states))
        self._ahead = tree.segments, matrix, width
        self.tree_budget.stats["tree_ahead" if tree.branched else "chain_ahead"] += 1

    def _continue_ahead(self, ctx, depth):
        """Keep the partial draft across budget changes. Price only the extra layers."""
        segments, matrix, width = self._ahead
        if ctx.decode_segments is not segments:
            return super()._propose(ctx)
        seeds = []
        for i, (seg, sampled) in enumerate(
            zip(segments, ctx.decode_token_ids, strict=True)
        ):
            state = self._states[seg.req_id]
            state.round_appended = width - len(sampled)
            self._rewind_feedback(state)
            seeds.append(
                (
                    state,
                    matrix[i : i + 1],
                    min(depth, self._draft_length(seg.req_id, ctx)),
                )
            )
        rows = self._draft(seeds, ctx)
        self._stats.num_drafted_tokens += sum(x.size for x in rows.values())
        self._stats.num_drafted_request_steps += len(rows)
        mx.async_eval(
            *rows.values(),
            *(st.cache[0].state for st, _, _ in seeds),
            *(ctx.verify_state_roots or ()),
        )
        self.tree_budget.stats["ahead_consumed"] += 1
        return PendingDraftIds(rows)

    def _resolve_batch(
        self, ctx: ProposeContext
    ) -> PendingDraftIds | DraftTokenIds | None:
        assert self._pair_batch is not None
        segments, proposals, next_rows = self._pair_batch
        if (
            ctx.prefill_reqs
            or ctx.decode_segments is not segments
            or not all(ctx.decode_token_ids)
        ):
            return super()._propose(ctx)
        active = {}
        for i, ((rid, request), sampled) in enumerate(
            zip(ctx.decode_reqs, ctx.decode_token_ids, strict=True)
        ):
            state = self._states[rid]
            state.round_appended = (
                self._ahead[2] if self._ahead is not None else 2
            ) - len(sampled)
            self._rewind_feedback(state)
            if self._next_draft_width(ctx, rid, request, sampled, has_output=True):
                active[rid] = proposals[i : i + 1]
                if self._pair_probs is not None:
                    sampler = self._controller.draft_sampler
                    assert sampler is not None
                    sampler.retain_pair(
                        rid, request.generated_tokens, proposals[i], self._pair_probs[i]
                    )
        if ctx.verify_state_roots:
            mx.async_eval(*ctx.verify_state_roots)
        self._stats.num_drafted_request_steps += len(active)
        self._stats.num_drafted_tokens += len(active)
        if not active:
            return None
        # Reuse the vector already submitted by dispatch_pairs. A clipped
        # batch must preserve the individual slices and their request IDs.
        packed = proposals if len(active) == len(segments) else None
        return PendingDraftIds(
            active, packed, next_rows=next_rows if packed is not None else None
        )

    def _lookup(self, ctx: ProposeContext, policy: BatchDepth):
        ids = policy.batch
        histories = policy.histories
        copies = {}
        from_corpus = set()
        if len(ids) == 1 or envs.VLLM_METAL_QWEN4_MTP_COMMIT == "per_row":
            # A positive Dynamic SD entry sets the recurrent depth. Copies
            # use the separately reserved global window, still clipped by
            # output length and the next hybrid checkpoint. Zero parks both.
            lookup_ctx = (
                replace(ctx, num_speculative_tokens=policy.copy_limit)
                if policy.copy_limit
                else ctx
            )
            for (rid, request), tokens in zip(
                ctx.decode_reqs, ctx.decode_token_ids, strict=True
            ):
                if rid not in histories:
                    histories[rid] = SuffixHistory()
                lookup = histories[rid]
                limit = self._draft_length(rid, lookup_ctx)
                row = lookup.propose(request.token_ids, limit, len(tokens))
                if not row and self._corpus and not lookup.quiet:
                    scope = self._corpus_scope(request)
                    if scope is not None:
                        row = self._corpus.propose(scope, request.token_ids, limit)
                        if row:
                            from_corpus.add(rid)
                            logger.info_once("Qwen4 scoped completion copy active")
                if row:
                    copies[rid] = row

            # A full suffix match on one stream must not suppress a
            # high-confidence startup match on a slightly later stream.
            # Stage short keys until every non-copying peer corroborates
            # its own prompt. Preserve every existing long/corpus match.
            if len(ids) > 1 and len(copies) < len(ids):
                startup_matches = {}
                for rid, request in ctx.decode_reqs:
                    if rid in copies:
                        continue
                    limit = self._draft_length(rid, lookup_ctx)
                    history = histories[rid]
                    start = history.startup_match(
                        request.token_ids, request.generated_tokens, limit
                    )
                    if not start:
                        break
                    end = min(
                        start + limit, len(request.token_ids) - request.generated_tokens
                    )
                    startup_matches[rid] = (
                        start,
                        len(request.token_ids),
                        request.token_ids[start:end],
                    )
                else:
                    for rid, (start, length, row) in startup_matches.items():
                        history = histories[rid]
                        history.cursor = start
                        history.matched_length = length
                        copies[rid] = row
                    logger.info_once("Qwen4 aligned prompt copies active")

        return copies, from_corpus

    def _propose_with_lookup(self, ctx: ProposeContext, policy: BatchDepth):
        if (
            not ctx.decode_reqs
            or ctx.prefill_reqs
            or not ctx.num_speculative_tokens
            or not self.cache_budget.limit_bytes
            or ctx.target_hidden_states is None
            or any(
                not tokens or not self._controller.can_draft(req, tokens)
                for (_, req), tokens in zip(
                    ctx.decode_reqs, ctx.decode_token_ids, strict=True
                )
            )
        ):
            # A finishing peer must not send all remaining requests through
            # as many serial head evaluations as the copy ceiling allows.
            policy.interrupt(
                tuple(
                    rid for rid, _ in ctx.decode_reqs if rid not in ctx.finished_req_ids
                )
            )
            ctx = replace(
                ctx,
                num_speculative_tokens=min(
                    ctx.num_speculative_tokens,
                    1 if policy.verification is not None else policy.depth_limit,
                ),
            )
            if self._pair_batch is not None and ctx.num_speculative_tokens == 1:
                return self._resolve_batch(ctx)
            return super()._propose(ctx)
        if self._corpus is not None:
            for (_, req), segment, tokens in zip(
                ctx.decode_reqs, ctx.decode_segments, ctx.decode_token_ids, strict=True
            ):
                if segment.draft_token_ids:
                    if len(tokens) > 1:
                        req.copy_hits += 1
                    else:
                        req.copy_misses += 1
        ids = tuple(rid for rid, _ in ctx.decode_reqs)
        if ctx.finished_req_ids.intersection(ids):
            policy.interrupt()
        depth = policy.begin(ids, ctx.num_speculative_tokens)
        copies, from_corpus = self._lookup(ctx, policy)
        if self.tree_budget is not None:
            from .sampling_policy import params_allow_native_random

            params = [r.sampling_params for _, r in ctx.decode_reqs]
            caps = [self._draft_length(r, ctx) for r in ids]
            cap = min(caps)
            if (
                cap >= 2
                and not from_corpus
                and len(copies) < len(ids)
                and all(p.seed is None and not is_greedy_temperature(p) for p in params)
                and params_allow_native_random(
                    params, [r.generated_tokens for _, r in ctx.decode_reqs]
                )
                and min(s.cache_start_pos for s in ctx.decode_segments) >= 2048
                and (not copies or (cap >= 3 and max(map(len, copies.values())) <= 3))
            ):
                width = self.tree_budget.select(
                    ids,
                    [s.cache_start_pos for s in ctx.decode_segments],
                    cap,
                    "random",
                    mixed=bool(copies),
                )
                if not copies and width <= 2:
                    allocation = self.tree_budget.allocate(ids, caps, width)
                    if allocation is not None:
                        ctx = replace(
                            ctx, draft_caps=dict(zip(ids, allocation, strict=True))
                        )
                        width = max(allocation)
                if width == 3 and not self.tree_budget.linear_three:
                    self._branches = dict(copies)
                    # A shorter, request-local suffix can compete for an existing
                    # sibling slot. It never replaces a committed long copy.
                    for rid, r in ctx.decode_reqs:
                        if rid not in copies:
                            candidate = self.tree_budget.suffix(
                                r.token_ids, r.generated_tokens
                            )
                            if candidate is not None:
                                self._branches[rid] = [candidate]
                    self.tree_budget.stats["history_candidates"] += len(self._branches)
                elif copies:
                    self.tree_budget.pending = None
                if not copies or width == 3:
                    depth = policy.depth = (
                        width if self.tree_budget.linear_three else min(width, 2)
                    )
                    if depth == 1 and self._pair_batch is not None:
                        return self._resolve_batch(
                            replace(ctx, num_speculative_tokens=1)
                        )
                    work = replace(ctx, num_speculative_tokens=depth)
                    if self._ahead is not None:
                        return self._continue_ahead(work, depth)
                    return super()._propose(work)

        if policy.verification is not None:
            sources = tuple(
                "corpus" if rid in from_corpus else "own" if rid in copies else "mtp"
                for rid in ids
            )
            limits = tuple(
                len(copies[rid])
                if rid in copies
                else min(self._draft_length(rid, ctx), depth)
                for rid in ids
            )
            chosen = policy.verification.plan(
                ids,
                sources,
                limits,
                tuple(len(s.draft_token_ids) for s in ctx.decode_segments),
                tuple(map(len, ctx.decode_token_ids)),
                perf_counter(),
            )
            if chosen != limits:
                logger.info_once("Qwen4 verification budget trimmed")
            if len(set(chosen)) > 1:
                logger.info_once("Qwen4 verification budget variable lengths")
            # Preserve the original checkpoint caps on a full pair batch.
            if not copies and all(k == 1 for k in chosen):
                depth = policy.depth = 1
            else:
                caps = dict(zip(ids, chosen, strict=True))
                copies = {
                    rid: row[: caps[rid]] for rid, row in copies.items() if caps[rid]
                }
                depth = policy.depth = max(
                    (k for rid, k in caps.items() if rid not in copies), default=0
                )
                ctx = replace(ctx, draft_caps=caps)
        if not copies and depth:
            if depth == 1 and self._pair_batch is not None:
                return self._resolve_batch(replace(ctx, num_speculative_tokens=1))
            if policy.verification is not None:
                logger.info_once("Qwen4 adaptive MTP active, K=%d", depth)
            return super()._propose(replace(ctx, num_speculative_tokens=depth))

        return self._merge_copies(ctx, policy, ids, copies, depth)

    def _merge_copies(self, ctx, policy, ids, copies, depth):
        # A parked or copied request has no draft-layer history. Leave the
        # target's full hidden layout intact so uncopied peers keep their offsets.
        super().release_requests(set(copies) if depth else set(ids))
        if not depth:
            self._stats.num_zero_width_request_steps += len(ids) - len(copies)
        if depth and len(copies) < len(ids):
            sampled = [
                () if rid in copies else row
                for rid, row in zip(ids, ctx.decode_token_ids, strict=True)
            ]
            pending = super()._propose(
                replace(ctx, num_speculative_tokens=depth, decode_token_ids=sampled)
            )
        else:
            if ctx.verify_state_roots:
                mx.async_eval(*ctx.verify_state_roots)
            pending = None
        if not copies:
            logger.info_once("Qwen4 adaptive MTP parked")
            return None

        sampler = self._controller.draft_sampler
        if sampler is not None:
            for rid, row in copies.items():
                sampler.record_copy(rid, ctx.request_states[rid].generated_tokens, row)
        policy.copying = True
        logger.info_once("Qwen4 context-copy proposal active")
        if len(copies) > 1:
            logger.info_once("Qwen4 concurrent context-copy active")
        self._stats.num_drafted_request_steps += len(copies)
        self._stats.num_drafted_tokens += sum(map(len, copies.values()))
        if isinstance(pending, PendingDraftIds):
            rows = dict(pending.rows)
            rows.update(
                (rid, mx.array(row, dtype=mx.int32)) for rid, row in copies.items()
            )
            return PendingDraftIds({rid: rows[rid] for rid in ids if rid in rows})
        if pending is not None:
            copies.update(zip(pending.req_ids, pending.draft_token_ids, strict=True))
        issued = [rid for rid in ids if rid in copies]
        return DraftTokenIds(
            req_ids=issued, draft_token_ids=[copies[rid] for rid in issued]
        )

    def bind_history(self, history: DraftHistory) -> None:
        from vllm_metal.v1.qwen4_mtp import supports_prompt_kv

        self.history = history
        self._can_stream_prompt = supports_prompt_kv(self._drafter)

    def _propose(self, ctx: ProposeContext) -> DraftTokenIds | PendingDraftIds | None:
        self._tree_next = ()
        self._tree_scores = None
        self._tree_history = None
        if self.tree_budget is not None:
            self.tree_budget.observe(ctx)
        self.tree_current = None
        if self.history is None:
            return self._propose_next(ctx)
        for pr in ctx.prefill_reqs:
            self.history.restore(pr, self)
        result = self._propose_next(ctx)
        self.history.publish(ctx, self._states)
        return result

    def _propose_next(
        self, ctx: ProposeContext
    ) -> DraftTokenIds | PendingDraftIds | None:
        # A peer can join on the very next scheduler tick, even after an
        # isolated prefill. Ingest the prompt but leave the first decode
        # row unexpanded so it cannot change a peer's packed prefill.
        if ctx.prefill_reqs:
            ctx = replace(ctx, num_speculative_tokens=0)
        try:
            if self._pair_batch is not None and self._policy is None:
                return self._resolve_batch(ctx)
            result = (
                super()._propose(ctx)
                if self._policy is None
                else self._propose_with_lookup(ctx, self._policy)
            )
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
            self._branches = None
            self._ahead = None
            self._ahead_ranks = None
            self._pair_batch = None
            self._pair_probs = None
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
        from vllm_metal.v1.qwen4_mtp import append_prompt_kv, forward_qwen4_mtp_head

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
            target_hc = hidden.reshape(1, n, -1)
            cache_only = self._can_stream_prompt and state.pending_hidden is not None
            if cache_only:
                append_prompt_kv(
                    self._drafter, embed, target_hc, cache, state.next_position
                )
            else:
                mixed, feedback = forward_qwen4_mtp_head(
                    self._drafter,
                    embed,
                    target_hc,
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
        if cache_only:
            logger.info_once("Intermediate MTP chunk appended to cache")
            return None
        state.draft_feedback_hc = feedback[0, -1:]
        return mixed[0, -1:]
