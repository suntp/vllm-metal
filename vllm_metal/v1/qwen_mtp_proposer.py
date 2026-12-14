# SPDX-License-Identifier: Apache-2.0
"""Native MTP drafting for Qwen hybrid GDN targets (vLLM ``method="mtp"``).

Qwen4 binds an embedded head to the target and collects its pre-mixer state.
The Qwen3.5-family drafter loads through mlx-vlm's
``Qwen3_5MTPDraftModel`` with ``--speculative-config '{"method": "mtp", ...}'``:
from the target checkpoint when it still carries its ``mtp.*`` tensors, or from
a split drafter (``model_type`` ``qwen3_5_mtp``, e.g. for MLX conversions that
dropped them) named by ``--additional-config '{"qwen_mtp_drafter": "<repo>"}'``.
It shares the target's embedding and LM head.

Each request keeps its own MTP attention cache within the shared service KV
budget. An entry pairs token
``t[i + 1]`` with the target's hidden state at ``i``:

- prefill: every prompt chunk feeds the cache. Qwen4 adds the sampled token
  on the final chunk and starts drafting on the first decode-only step.
- verify: entries appended while drafting are trimmed; the accepted drafts and
  the bonus token are appended from the target's verify rows, which seeds the
  next draft. The cache therefore always equals one pass over the committed
  tokens and the target's hidden states;
- draft: the seed plus ``k - 1`` recurrent MTP steps give ``k`` tokens.

Verification, GDN state staging and rollback are the shared hybrid path
(``gdn_spec``); drafts respect ``ProposeContext.draft_caps`` so align-mode
prefix-cache checkpoints stay exact. After a prefix-cache hit or late admission
the drafter starts at the first available target row.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal import envs
from vllm_metal.attention.impls.affine_q6 import is_affine_q6_head
from vllm_metal.config import QWEN_MTP_DRAFTER_KEY
from vllm_metal.patches.qwen4_registry import is_qwen4_mtp
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.proposer import DraftEligibility, NoOwnKVProposer, PendingDraftIds
from vllm_metal.v1.sampling_policy import is_greedy_temperature

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vllm.config import SpeculativeConfig, VllmConfig

    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

    _DraftSelector = Callable[[mx.array], mx.array]

logger = init_logger(__name__)

QWEN_MTP_DRAFT_MODEL_TYPE = "qwen3_5_mtp"
_QWEN4_VOCAB_SIZE = 248_320
_QWEN4_TEXT_VOCAB_SIZE = 248_044
_QWEN4_DRAFT_HISTORY = 256


def is_qwen_mtp(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether the config asks for a supported native Qwen MTP drafter."""
    if speculative_config is None or speculative_config.method != "mtp":
        return False
    draft_model_config = speculative_config.draft_model_config
    if draft_model_config is None:
        return False
    model_type = getattr(draft_model_config.hf_config, "model_type", None)
    return model_type == QWEN_MTP_DRAFT_MODEL_TYPE or is_qwen4_mtp(speculative_config)


def _embedded_snapshot(source: str, directory: Path, token: str | bool | None) -> str:
    """Keep MLX-LM's loaded commit when its text-only file filters omit MTP shards."""
    if (
        Path(source).exists()
        or directory.parent.name != "snapshots"
        or not directory.parent.parent.name.startswith("models--")
    ):
        return str(directory)

    from huggingface_hub import snapshot_download
    from transformers.utils.hub import extract_commit_hash

    commit = extract_commit_hash(str(directory / "config.json"), None)
    if commit is None:
        return str(directory)
    return str(
        snapshot_download(
            source,
            revision=commit,
            cache_dir=directory.parents[2],
            token=token,
            allow_patterns=["*.safetensors"],
        )
    )


def drafter_source(vllm_config: VllmConfig, target_dir: Path | None = None) -> str:
    """Resolve the draft revision, reusing the loaded snapshot for embedded MTP."""
    from mlx_vlm.utils import get_model_path

    spec = vllm_config.speculative_config
    assert spec is not None and spec.draft_model_config is not None
    draft = spec.draft_model_config
    target = vllm_config.model_config
    source = draft.model
    revision = draft.revision
    additional = vllm_config.additional_config
    if isinstance(additional, dict) and QWEN_MTP_DRAFTER_KEY in additional:
        source = additional[QWEN_MTP_DRAFTER_KEY]
        if source != draft.model:
            # A commit resolved for the configured model belongs to that repository.
            revision = spec.revision
    elif source in (target.model, target.model_weights) and spec.revision in (
        None,
        target.revision,
    ):
        # The draft ModelConfig can resolve "main" even when no revision was requested.
        revision = target.revision
        if target_dir is not None:
            return _embedded_snapshot(source, target_dir, target.hf_token)
    path = get_model_download_path(source, revision=revision)
    return str(get_model_path(path, revision=revision))


@dataclass
class _RequestDraftState:
    req_id: str
    cache: list[Any]  # one mlx KVCache per MTP layer
    next_position: int
    # Entries appended while drafting, not yet confirmed by the target.
    round_appended: int = 0
    # Last row of an intermediate prompt chunk, waiting for the next chunk's
    # first token.
    pending_hidden: mx.array | None = None
    # Qwen4 draft feedback is the wider HC state, not its LM-head input.
    draft_feedback_hc: mx.array | None = None


_DraftSeed = tuple[_RequestDraftState, mx.array, int]


@dataclass(slots=True)
class _DraftStats:
    num_drafted_request_steps: int = 0
    num_drafted_tokens: int = 0
    num_draft_vocab_shortlist_request_steps: int = 0
    num_sampling_fallback_request_steps: int = 0
    num_zero_width_request_steps: int = 0
    num_boundary_clipped_request_steps: int = 0
    num_boundary_fallback_request_steps: int = 0
    num_draft_kv_fallback_request_steps: int = 0


class QwenMTPProposer(NoOwnKVProposer):
    """:class:`vllm_metal.v1.proposer.MetalProposer` backed by Qwen's MTP layer."""

    _defer_drafts = False

    def __init__(
        self,
        *,
        drafter: Any,
        controller: SpeculativeDecodeController,
    ) -> None:
        from vllm_metal.v1.qwen_mtp_cache import QwenMTPKVCacheBudget

        self.cache_budget = QwenMTPKVCacheBudget()
        self._over_budget: set[str] = set()
        self._drafter = drafter
        self._controller = controller
        self._states: dict[str, _RequestDraftState] = {}
        self._stats = _DraftStats()

    @classmethod
    def build(cls, runner: MetalModelRunner) -> QwenMTPProposer:
        from mlx_vlm.speculative.drafters import (
            load_drafter,
            validate_drafter_compatibility,
        )

        source = drafter_source(
            runner.vllm_config, runner._model_lifecycle.checkpoint_dir
        )
        drafter, kind = load_drafter(source, kind="mtp")
        config = drafter.config
        model_type = (
            config.get("model_type")
            if isinstance(config, dict)
            else getattr(config, "model_type", None)
        )
        if kind != "mtp" or model_type != QWEN_MTP_DRAFT_MODEL_TYPE:
            raise ValueError(
                f"Qwen MTP requires a {QWEN_MTP_DRAFT_MODEL_TYPE!r} drafter. "
                f"Loaded {source!r} with kind={kind!r}, model_type={model_type!r}."
            )
        validate_drafter_compatibility(runner.model, drafter, kind)
        drafter.bind(runner.model)
        logger.info(
            "Qwen MTP drafter loaded from %s (%d layer(s))",
            source,
            len(drafter.layers),
        )
        return cls(drafter=drafter, controller=runner._spec_decode_controller)

    def _kv_bytes_per_token(self) -> int:
        # Build one lazy row with the loaded drafter. Its valid K/V views give
        # the projection dtypes and shapes, including for quantized checkpoints.
        ids = mx.zeros((1, 1), dtype=mx.int32)
        embed = self._drafter._input_embed(ids) * self._drafter._input_embed_scale
        caches = self._drafter.make_cache()
        self._drafter._forward_hidden(embed, mx.zeros_like(embed), caches, ids)
        return sum(array.nbytes for cache in caches for array in cache.state)

    def reserve_kv_budget(
        self, total_bytes: int, target_block_bytes: int, vllm_config: VllmConfig
    ) -> int:
        spec = vllm_config.speculative_config
        assert spec is not None and spec.num_speculative_tokens is not None
        return self.cache_budget.plan(
            total_bytes,
            target_block_bytes=target_block_bytes,
            block_size=vllm_config.cache_config.block_size,
            draft_token_bytes=self._kv_bytes_per_token(),
            max_model_len=vllm_config.model_config.max_model_len,
            max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
            lookahead=spec.num_speculative_tokens - 1,
        )

    # -- MetalProposer protocol ---------------------------------------------

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        # Intermediate prompt chunks feed the drafter cache too.
        return self.cache_budget.limit_bytes > 0

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            if self._controller.draft_sampler is not None:
                self._controller.draft_sampler.discard(req_id)
            state = self._states.pop(req_id, None)
            if state is not None:
                self.cache_budget.used_bytes -= sum(
                    cache.nbytes for cache in state.cache
                )

    def clear_cache(self) -> None:
        self.release_requests(set(self._states))

    def stats_snapshot(self) -> dict[str, int]:
        """Return cumulative drafting counters and the current draft KV usage."""
        return {
            **asdict(self._stats),
            "draft_kv_limit_bytes": self.cache_budget.limit_bytes,
            "draft_kv_used_bytes": self.cache_budget.used_bytes,
            "draft_kv_denied_growths": self.cache_budget.denied_growths,
        }

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | PendingDraftIds | None:
        self.release_requests(ctx.finished_req_ids)
        if self._controller.draft_sampler is not None:
            # A scheduler can skip or clip the previous proposal.
            for req_id, _ in ctx.decode_reqs:
                self._controller.draft_sampler.discard(req_id)
        try:
            return self._propose(ctx)
        finally:
            # A layer may have grown before a later layer hit the limit. Keep
            # its backing charged until all other requests in this step are done.
            self.release_requests(self._over_budget)
            self._over_budget.clear()

    def _propose(self, ctx: ProposeContext) -> DraftTokenIds | PendingDraftIds | None:
        hidden = ctx.target_hidden_states
        if self.cache_budget.limit_bytes:
            if hidden is None:
                return None
            hidden = hidden.reshape(-1, hidden.shape[-1])

        # Keep cache ingestion on paused and boundary-limited steps so later
        # proposals start from the newest committed token.
        seeds: list[_DraftSeed] = []
        touched: list[_RequestDraftState] = []
        draft_requests: set[str] = set()

        for (req_id, request), segment, sampled in zip(
            ctx.decode_reqs, ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            if not sampled:
                continue
            width = self._next_draft_width(
                ctx, req_id, request, sampled, has_output=True
            )
            if width is None:
                continue
            if width > 0:
                draft_requests.add(req_id)
            assert hidden is not None
            state = self._state_at(req_id, segment.cache_start_pos, prefill=False)
            rows = hidden[
                segment.start_row : segment.start_row + segment.num_query_tokens
            ]
            out = self._ingest_verified(state, segment.draft_token_ids, sampled, rows)
            if out is not None:
                touched.append(state)
                if width > 0:
                    seeds.append((state, out, width))

        num_decode = ctx.num_decode_segments
        for i, (prefill, sampled_token, mode) in enumerate(
            zip(
                ctx.prefill_reqs,
                ctx.prefill_token_ids,
                ctx.prefill_result_modes,
                strict=True,
            )
        ):
            final = mode != "intermediate"
            request = ctx.request_states.get(prefill.req_id)
            if request is None:
                continue
            width = self._next_draft_width(
                ctx,
                prefill.req_id,
                request,
                (sampled_token,) if final else (),
                has_output=final,
            )
            if width is None:
                continue
            if width > 0:
                draft_requests.add(prefill.req_id)
            assert hidden is not None
            state = self._state_at(prefill.req_id, prefill.start_pos, prefill=True)
            rows = hidden[
                ctx.cu_seqlens[num_decode + i] : ctx.cu_seqlens[num_decode + i + 1]
            ]
            out = self._ingest_prompt_chunk(
                state, prefill.token_ids, rows, int(sampled_token) if final else None
            )
            if out is None:
                continue
            touched.append(state)
            if width > 0:
                seeds.append((state, out, width))

        drafts = (
            self._draft(seeds, ctx)
            if seeds and self._can_issue_batch(ctx, seeds)
            else {}
        )
        self._stats.num_draft_kv_fallback_request_steps += len(
            draft_requests & self._over_budget
        )
        roots = [layer.state for state in touched for layer in state.cache]
        if self._controller.draft_sampler is not None:
            for req_id in drafts:
                roots.extend(self._controller.draft_sampler.roots(req_id))
        roots.extend(ctx.verify_state_roots)
        self._stats.num_drafted_request_steps += len(drafts)
        self._stats.num_drafted_tokens += sum(row.size for row in drafts.values())
        if self._defer_drafts and len(drafts) == 1:
            ((req_id, tokens),) = drafts.items()
            if tokens.size == 2 or (
                tokens.size == 1
                and len(ctx.decode_reqs) + len(ctx.prefill_reqs) == 1
                and self._controller.qwen4_mtp_max_seqs > 0
                and envs.VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE
            ):
                mx.async_eval(*roots, tokens)
                logger.info_once(
                    "Qwen4 asynchronous draft handoff active (width=%d)", tokens.size
                )
                return PendingDraftIds(req_id, tokens)
        if ctx.verify_state_roots and not drafts:
            # A stop, pause or budget miss still owns the accepted state.
            mx.async_eval(*roots)
        elif roots or drafts:
            mx.eval(*roots, *drafts.values())
        if not drafts:
            return None
        return DraftTokenIds(
            req_ids=list(drafts), draft_token_ids=[t.tolist() for t in drafts.values()]
        )

    def _can_issue_batch(
        self,
        ctx: ProposeContext,
        seeds: Sequence[_DraftSeed],
    ) -> bool:
        return True

    def _next_draft_width(
        self,
        ctx: ProposeContext,
        req_id: str,
        request: RequestState,
        sampled: Sequence[int],
        *,
        has_output: bool,
    ) -> int | None:
        """Resolve the draft width, or skip ingestion when it returns None."""
        eligibility = self._controller.draft_eligibility(request, sampled)
        if eligibility is not DraftEligibility.ELIGIBLE:
            if has_output and eligibility is DraftEligibility.UNSUPPORTED_SAMPLING:
                self._stats.num_sampling_fallback_request_steps += 1
            return None

        width = 0
        if has_output:
            scheduled_width = ctx.num_speculative_tokens
            if scheduled_width == 0:
                self._stats.num_zero_width_request_steps += 1
            else:
                width = self._draft_length(req_id, ctx)
                if width < scheduled_width:
                    self._stats.num_boundary_clipped_request_steps += 1
                    if width == 0:
                        self._stats.num_boundary_fallback_request_steps += 1
        if self.cache_budget.limit_bytes == 0:
            if width > 0:
                self._stats.num_draft_kv_fallback_request_steps += 1
            return None
        return width

    # -- drafter cache ---------------------------------------------------------

    def _new_request_cache(self) -> list[Any]:
        return self.cache_budget.make_cache(len(self._drafter.layers))

    def _state_at(
        self, req_id: str, position: int, *, prefill: bool
    ) -> _RequestDraftState:
        state = self._states.get(req_id)
        if state is not None:
            if prefill and state.pending_hidden is not None:
                # The last hidden row awaits the first token of this chunk.
                if position == state.next_position + 1:
                    return state
            elif not prefill and state.pending_hidden is None:
                if position == state.next_position - state.round_appended:
                    return state
            self.release_requests({req_id})
        state = _RequestDraftState(req_id, self._new_request_cache(), position)
        self._states[req_id] = state
        return state

    def _trim_draft_cache(self, cache: Any, count: int) -> None:
        cache.trim(count)

    def _ingest_verified(
        self,
        state: _RequestDraftState,
        draft_token_ids: Sequence[int],
        sampled: Sequence[int],
        rows: mx.array,
    ) -> mx.array | None:
        """Commit a verify step from the target's rows.

        Entries appended while drafting paired drafts with the drafter's own
        hidden states; they are all replaced, so the cache always matches a
        single pass over the committed tokens.
        """
        if state.round_appended:
            for layer_cache in state.cache:
                self._trim_draft_cache(layer_cache, state.round_appended)
            state.next_position -= state.round_appended
            state.round_appended = 0
        accepted = len(sampled) - 1
        tokens = [*draft_token_ids[:accepted], int(sampled[-1])]
        return self._forward(state, tokens, rows[: accepted + 1])

    def _ingest_prompt_chunk(
        self,
        state: _RequestDraftState,
        chunk: Sequence[int],
        rows: mx.array,
        sampled_token: int | None,
    ) -> mx.array | None:
        """Pair each prompt token with the previous position's hidden state."""
        tokens: list[int] = []
        parts: list[mx.array] = []
        n = len(chunk)
        if state.pending_hidden is not None and n:
            tokens.append(chunk[0])
            parts.append(state.pending_hidden)
        if n > 1:
            tokens.extend(chunk[1:])
            parts.append(rows[: n - 1])
        if sampled_token is None:
            state.pending_hidden = rows[n - 1 : n]
        else:
            tokens.append(sampled_token)
            parts.append(rows[n - 1 : n])
            state.pending_hidden = None
        if not tokens:
            return None
        return self._forward(state, tokens, mx.concatenate(parts, axis=0))

    def _forward(
        self,
        state: _RequestDraftState,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
    ) -> mx.array | None:
        """Run the MTP layer over ``tokens`` paired with ``hidden`` rows.

        Appends to the request's cache and returns the last output row (1, H),
        post-norm.
        """
        from vllm_metal.v1.qwen_mtp_cache import DraftKVFullError

        drafter = self._drafter
        ids = mx.array(tokens, dtype=mx.int32).reshape(1, -1)
        n = ids.shape[1]
        token_embed = drafter._input_embed(ids) * drafter._input_embed_scale
        positions = mx.arange(
            state.next_position, state.next_position + n, dtype=mx.int32
        )
        try:
            out = drafter._forward_hidden(
                token_embed, hidden.reshape(1, n, -1), state.cache, positions[None]
            )
        except DraftKVFullError:
            self._over_budget.add(state.req_id)
            return None
        state.next_position += n
        return out[0, -1:]

    # -- drafting ------------------------------------------------------------

    def _draft_selector(
        self, ctx: ProposeContext, seeds: Sequence[_DraftSeed]
    ) -> _DraftSelector:
        return self._greedy

    def _draft(
        self, seeds: Sequence[_DraftSeed], ctx: ProposeContext
    ) -> dict[str, mx.array]:
        # The MTP layer runs per request (each has its own KV cache); the LM
        # head, the costliest part of a draft step, runs once per step over
        # every request still drafting.
        hidden = [seed_hidden for _, seed_hidden, _ in seeds]
        tokens: dict[str, list[mx.array]] = {state.req_id: [] for state, _, _ in seeds}
        active = list(range(len(seeds)))
        sampler = self._controller.draft_sampler
        if sampler is not None and all(
            is_greedy_temperature(ctx.request_states[s.req_id].sampling_params)
            for s, _, _ in seeds
        ):
            sampler = None
        select = self._draft_selector(ctx, seeds) if sampler is None else None
        for step in range(max(k for _, _, k in seeds)):
            inputs = mx.concatenate([hidden[i] for i in active], axis=0)
            if sampler is not None:
                requests = [
                    (seeds[i][0].req_id, ctx.request_states[seeds[i][0].req_id])
                    for i in active
                ]
                logits = self._drafter._lm_head_fn(inputs)
                step_tokens = sampler.propose(
                    logits[:, : self._drafter.args.vocab_size], requests, step
                )
            else:
                assert select is not None
                step_tokens = select(inputs)
            next_active = []
            for j, i in enumerate(active):
                state, _, k = seeds[i]
                token = step_tokens[j : j + 1]
                tokens[state.req_id].append(token)
                if step + 1 < k:
                    out = self._forward(
                        state, token, self._draft_feedback(state, hidden[i])
                    )
                    if out is not None:
                        hidden[i] = out
                        state.round_appended += 1
                        next_active.append(i)
            if not next_active:
                break
            active = next_active
        return {
            req_id: mx.concatenate(parts)
            for req_id, parts in tokens.items()
            if req_id not in self._over_budget
        }

    @staticmethod
    def _draft_feedback(state: _RequestDraftState, head_input: mx.array) -> mx.array:
        return head_input

    def _draft_length(self, req_id: str, ctx: ProposeContext) -> int:
        request_state = ctx.request_states[req_id]
        k = ctx.num_speculative_tokens
        cap = ctx.draft_caps.get(req_id) if ctx.draft_caps is not None else None
        max_tokens = request_state.sampling_params.max_tokens
        if max_tokens is not None:
            # Verification also emits a correction or bonus token (#1078).
            remaining = max(0, max_tokens - request_state.generated_tokens - 1)
            cap = remaining if cap is None else min(cap, remaining)
        return k if cap is None else min(k, cap)

    def _greedy(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._drafter._lm_head_fn(hidden), axis=-1).astype(mx.int32)


class Qwen4MTPProposer(QwenMTPProposer):
    """Embedded native MTP using the model's QSA-aware request caches."""

    _defer_drafts = True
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
        return cls(drafter=drafter, controller=runner._spec_decode_controller)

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
            if isinstance(result, DraftTokenIds) and len(result.req_ids) > 1:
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

    def _forward(
        self,
        state: _RequestDraftState,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
    ) -> mx.array | None:
        from vllm_metal.v1.qwen4_mtp import forward_qwen4_mtp_head

        if self._qsa_bytes is None:
            raise RuntimeError("Qwen4 MTP cache bytes were not profiled")
        kv, raw, pooled, ratio = self._qsa_bytes
        (cache,) = state.cache
        ids = mx.array(tokens, dtype=mx.int32).reshape(1, -1)
        n = ids.shape[1]
        end = cache.offset + n
        capacity = max(
            (end + cache.step - 1) // cache.step * cache.step,
            cache.keys.shape[2] if cache.keys is not None else 0,
        )
        upper_bytes = capacity * kv + end * raw + end // ratio * pooled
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
