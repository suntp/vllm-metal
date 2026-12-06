# SPDX-License-Identifier: Apache-2.0
"""Native MTP drafting for Qwen hybrid GDN targets (vLLM ``method="mtp"``).

The drafter is the checkpoint's own MTP layer, loaded through mlx-vlm's
native MTP models. Qwen4 takes the embedded weights from the loaded target
checkpoint. Qwen3.5 can also use a split drafter with
``--additional-config '{"qwen_mtp_drafter": "<repo>"}'``. Both share the
target's embedding and LM head.

Each request keeps its own MTP attention cache within the shared service KV
budget. An entry pairs token
``t[i + 1]`` with the target's hidden state at ``i``:

- prefill: every prompt chunk feeds the cache, the final chunk adds the sampled
  token and seeds the first draft;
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

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.config import QWEN_MTP_DRAFTER_KEY
from vllm_metal.patches.qwen4_registry import is_qwen4_moe, is_qwen4_mtp
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.proposer import NoOwnKVProposer
from vllm_metal.v1.sampling_policy import is_greedy_temperature

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vllm.config import SpeculativeConfig, VllmConfig

    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

logger = init_logger(__name__)

QWEN_MTP_DRAFT_MODEL_TYPE = "qwen3_5_mtp"
_QWEN4_VOCAB_SIZE = 248_320
_QWEN4_BASE_VOCAB_SIZE = 248_044
_QWEN4_DRAFT_VOCAB_PREFIX = 100_352
_QWEN4_DRAFT_HISTORY = 256
_QWEN4_DRAFT_MAX_OUTSIDE = 3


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


@dataclass(frozen=True)
class _DraftSeed:
    logits_hidden: mx.array
    recurrent_hidden: mx.array


class QwenMTPProposer(NoOwnKVProposer):
    """:class:`vllm_metal.v1.proposer.MetalProposer` backed by Qwen's MTP layer."""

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

    @classmethod
    def build(cls, runner: MetalModelRunner) -> QwenMTPProposer:
        from mlx_vlm.speculative.drafters import (
            load_drafter,
            validate_drafter_compatibility,
        )

        config = runner.vllm_config
        target_dir = runner._model_lifecycle.checkpoint_dir
        if is_qwen4_mtp(config.speculative_config):
            return Qwen4MTPProposer.from_checkpoint(runner, target_dir)
        source = drafter_source(config, target_dir)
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

    def _make_cache(self) -> list[Any]:
        return self.cache_budget.make_cache(len(self._drafter.layers))

    def reserve_kv_budget(
        self, total_bytes: int, target_block_bytes: int, vllm_config: VllmConfig
    ) -> int:
        spec = vllm_config.speculative_config
        assert spec is not None and spec.num_speculative_tokens is not None
        self._draft_token_bytes = self._kv_bytes_per_token()
        return self.cache_budget.plan(
            total_bytes,
            target_block_bytes=target_block_bytes,
            block_size=vllm_config.cache_config.block_size,
            draft_token_bytes=self._draft_token_bytes,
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
        num_speculative_tokens: int,
    ) -> bool:
        # Intermediate prompt chunks feed the drafter cache too.
        return self.cache_budget.limit_bytes > 0

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            state = self._states.pop(req_id, None)
            if state is not None:
                self.cache_budget.used_bytes -= sum(
                    cache.charged_bytes for cache in state.cache
                )

    def clear_cache(self) -> None:
        self.release_requests(set(self._states))

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        self.release_requests(ctx.finished_req_ids)
        try:
            return self._propose(ctx)
        finally:
            # A layer may have grown before a later layer hit the limit. Keep
            # its backing charged until all other requests in this step are done.
            self.release_requests(self._over_budget)
            self._over_budget.clear()

    def _propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        hidden = ctx.target_hidden_states
        if hidden is None or not self.cache_budget.limit_bytes:
            return None
        hidden = hidden.reshape(-1, hidden.shape[-1])

        # (req_id, state, last output row) for each request whose cache now
        # ends at its newest committed token.
        seeds: list[tuple[str, _RequestDraftState, _DraftSeed]] = []
        touched: list[_RequestDraftState] = []

        for (req_id, request), segment, sampled in zip(
            ctx.decode_reqs, ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            if not sampled or not self._controller.can_draft(request, sampled):
                continue
            state = self._state_at(req_id, segment.cache_start_pos, prefill=False)
            rows = hidden[
                segment.start_row : segment.start_row + segment.num_query_tokens
            ]
            out = self._ingest_verified(state, segment.draft_token_ids, sampled, rows)
            if out is not None:
                seeds.append((req_id, state, out))
                touched.append(state)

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
            if request is None or not self._controller.can_draft(
                request, (sampled_token,) if final else ()
            ):
                continue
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
            if final:
                seeds.append((prefill.req_id, state, out))

        drafts = self._draft(seeds, ctx) if ctx.num_speculative_tokens > 0 else {}
        if touched or drafts:
            mx.eval(
                *[
                    layer_cache.state
                    for state in touched
                    for layer_cache in state.cache
                ],
                *drafts.values(),
            )
        if not drafts:
            return None
        req_ids = list(drafts)
        return DraftTokenIds(
            req_ids=req_ids,
            draft_token_ids=[drafts[req_id].tolist() for req_id in req_ids],
        )

    # -- drafter cache ---------------------------------------------------------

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
        state = _RequestDraftState(req_id, self._make_cache(), position)
        self._states[req_id] = state
        return state

    def _ingest_verified(
        self,
        state: _RequestDraftState,
        draft_token_ids: Sequence[int],
        sampled: Sequence[int],
        rows: mx.array,
    ) -> _DraftSeed | None:
        """Commit a verify step from the target's rows.

        Entries appended while drafting paired drafts with the drafter's own
        hidden states; they are all replaced, so the cache always matches a
        single pass over the committed tokens.
        """
        if state.round_appended:
            for layer_cache in state.cache:
                layer_cache.trim(state.round_appended)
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
    ) -> _DraftSeed | None:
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
    ) -> _DraftSeed | None:
        """Run the MTP layer over ``tokens`` paired with ``hidden`` rows.

        Returns the final LM-head input and the hidden state for the next draft.
        """
        from vllm_metal.v1.qwen_mtp_cache import DraftKVFullError

        ids = mx.array(tokens, dtype=mx.int32).reshape(1, -1)
        n = ids.shape[1]
        try:
            logits_hidden, recurrent_hidden = self._run_drafter(
                ids, hidden.reshape(1, n, -1), state
            )
        except DraftKVFullError:
            self._over_budget.add(state.req_id)
            return None
        state.next_position += n
        return _DraftSeed(logits_hidden[0, -1:], recurrent_hidden[0, -1:])

    def _run_drafter(
        self, ids: mx.array, hidden: mx.array, state: _RequestDraftState
    ) -> tuple[mx.array, mx.array]:
        drafter = self._drafter
        embed = drafter._input_embed(ids) * drafter._input_embed_scale
        positions = mx.arange(
            state.next_position, state.next_position + ids.shape[1], dtype=mx.int32
        )
        out = drafter._forward_hidden(embed, hidden, state.cache, positions[None])
        return out, out

    # -- drafting ------------------------------------------------------------

    def _draft(
        self,
        seeds: Sequence[tuple[str, _RequestDraftState, _DraftSeed]],
        ctx: ProposeContext,
    ) -> dict[str, mx.array]:
        rows: list[tuple[str, _RequestDraftState, int]] = []
        hidden: list[_DraftSeed] = []
        for req_id, state, seed in seeds:
            k = self._draft_length(req_id, ctx)
            if k > 0:
                rows.append((req_id, state, k))
                hidden.append(seed)
        if not rows:
            return {}

        # The MTP layer runs per request (each has its own KV cache); the LM
        # head, the costliest part of a draft step, runs once per step over
        # every request still drafting.
        tokens: dict[str, list[mx.array]] = {req_id: [] for req_id, _, _ in rows}
        active = list(range(len(rows)))
        select = self._select_draft_tokens(ctx, tuple(tokens))
        step_tokens = select(
            mx.concatenate([seed.logits_hidden for seed in hidden], axis=0)
        )
        for step in range(max(k for _, _, k in rows)):
            next_active = []
            for j, i in enumerate(active):
                req_id, state, k = rows[i]
                token = step_tokens[j : j + 1]
                tokens[req_id].append(token)
                if step + 1 < k:
                    out = self._forward(state, token, hidden[i].recurrent_hidden)
                    if out is not None:
                        hidden[i] = out
                        state.round_appended += 1
                        next_active.append(i)
            if not next_active:
                break
            active = next_active
            step_tokens = select(
                mx.concatenate([hidden[i].logits_hidden for i in active], axis=0)
            )
        return {
            req_id: mx.concatenate(parts)
            for req_id, parts in tokens.items()
            if req_id not in self._over_budget
        }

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

    def _select_draft_tokens(
        self, ctx: ProposeContext, req_ids: Sequence[str]
    ) -> Callable[[mx.array], mx.array]:
        return self._greedy


@dataclass(slots=True)
class _Qwen4DraftTrial:
    req_id: str
    rounds: int = 0
    accepted: int = 0
    resume_at: int = 0

    def should_pause(self, draft_count: int, accepted: int, generated: int) -> bool:
        if generated < self.resume_at:
            return True
        if draft_count != 2:
            return False
        self.rounds += 1
        self.accepted += accepted
        if self.rounds < 8:
            return False
        # At K=2, fewer than two emitted tokens per verify round makes
        # drafting a clear loss on the calibrated singleton serving path.
        if self.accepted < self.rounds:
            self.resume_at = generated + 64
        self.rounds = self.accepted = 0
        return generated < self.resume_at


class Qwen4MTPProposer(QwenMTPProposer):
    def __init__(
        self, *, drafter: Any, controller: SpeculativeDecodeController
    ) -> None:
        super().__init__(drafter=drafter, controller=controller)
        self._draft_trial: _Qwen4DraftTrial | None = None

    def _select_draft_tokens(
        self, ctx: ProposeContext, req_ids: Sequence[str]
    ) -> Callable[[mx.array], mx.array]:
        head = self._drafter._lm_head_fn
        if (
            len(req_ids) != 1
            or len(ctx.decode_reqs) != 1
            or ctx.prefill_reqs
            or ctx.num_speculative_tokens != 2
            or type(head) is not nn.QuantizedLinear
            or head.mode != "affine"
            or head.bits != 6
            or head.group_size != 64
            or head.biases is None
            or "bias" in head
            or head.weight.shape[0] != _QWEN4_VOCAB_SIZE
        ):
            return self._greedy

        request = ctx.request_states[req_ids[0]]
        if (
            request.generated_tokens < 2
            or not is_greedy_temperature(request.sampling_params)
            or len(request.token_ids) < _QWEN4_DRAFT_HISTORY
        ):
            return self._greedy
        prefix = _QWEN4_DRAFT_VOCAB_PREFIX
        recent = request.token_ids[-_QWEN4_DRAFT_HISTORY:]
        outside = sum(prefix <= token < _QWEN4_BASE_VOCAB_SIZE for token in recent)
        if outside > _QWEN4_DRAFT_MAX_OUTSIDE:
            return self._greedy

        # A proposal may miss an ID outside this slice. Verification still
        # computes all target logits and emits the target's greedy correction.
        weight = head.weight[:prefix]
        scales = head.scales[:prefix]
        biases = head.biases[:prefix]

        def select(hidden: mx.array) -> mx.array:
            logits = mx.quantized_matmul(
                hidden,
                weight,
                scales,
                biases,
                transpose=True,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )
            return mx.argmax(logits, axis=-1).astype(mx.int32)

        return select

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
        num_speculative_tokens: int,
    ) -> bool:
        return num_speculative_tokens > 0 and self.cache_budget.limit_bytes > 0

    def _propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        if ctx.num_speculative_tokens > 0:
            if self._pause_single_request(ctx):
                return None
            return super()._propose(ctx)
        # The target committed this step already. Draft cache entries cannot
        # span unobserved target rows, so resume from a fresh draft cache.
        req_ids = {req_id for req_id, _ in ctx.decode_reqs}
        req_ids.update(prefill.req_id for prefill in ctx.prefill_reqs)
        self.release_requests(req_ids)
        return None

    def _pause_single_request(self, ctx: ProposeContext) -> bool:
        if (
            ctx.num_speculative_tokens != 2
            or len(ctx.decode_reqs) != 1
            or ctx.prefill_reqs
        ):
            self._draft_trial = None
            return False
        ((req_id, request),) = ctx.decode_reqs
        if not is_greedy_temperature(request.sampling_params):
            self._draft_trial = None
            return False
        if self._draft_trial is None or self._draft_trial.req_id != req_id:
            self._draft_trial = _Qwen4DraftTrial(req_id)
        (segment,) = ctx.decode_segments
        (tokens,) = ctx.decode_token_ids
        if not tokens or not self._draft_trial.should_pause(
            len(segment.draft_token_ids), len(tokens) - 1, request.generated_tokens
        ):
            return False
        # Expect a gap in the draft KV when ordinary decode is active.
        # Keep the acceptance trial while freeing the request's backing.
        super().release_requests({req_id})
        return True

    def release_requests(self, req_ids: set[str]) -> None:
        super().release_requests(req_ids)
        if self._draft_trial is not None and self._draft_trial.req_id in req_ids:
            self._draft_trial = None

    def clear_cache(self) -> None:
        super().clear_cache()
        self._draft_trial = None

    @classmethod
    def from_checkpoint(
        cls, runner: MetalModelRunner, checkpoint_dir: Path | None
    ) -> Qwen4MTPProposer:
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter

        if checkpoint_dir is None:
            raise ValueError(
                "Qwen4 MTP requires a loaded checkpoint with embedded MTP weights"
            )
        target = getattr(runner.model, "language_model", runner.model)
        target_args = target.args
        if not is_qwen4_moe(target_args):
            raise ValueError("Qwen4 MTP requires a Qwen4 MoE target")
        drafter = Qwen4ExpMTPSplitter().load(checkpoint_dir)
        # The mlx-vlm family check still recognizes only the Qwen4-Exp alias.
        for field in ("hc_count", "hidden_size", "vocab_size"):
            if getattr(target_args, field) != getattr(drafter.args, field):
                raise ValueError(f"Qwen4 MTP {field} does not match the target")
        drafter.bind(runner.model)
        logger.info("Loaded Qwen4's embedded MTP head")
        return cls(drafter=drafter, controller=runner._spec_decode_controller)

    def _kv_bytes_per_token(self) -> int:
        drafter = self._drafter
        ids = mx.zeros((1, 1), dtype=mx.int32)
        embed = drafter._input_embed(ids)
        width = drafter.args.hidden_size * drafter.args.hc_count
        caches = drafter.make_cache()
        drafter._next_position = 0
        drafter._forward_hidden(
            embed, mx.zeros((1, 1, width), dtype=embed.dtype), ids, caches
        )
        (cache,) = caches
        keys, values, raw_keys, positions, _, _ = cache.state
        # At most one compressed key per row, with the raw key's shape and dtype.
        return keys.nbytes + values.nbytes + 2 * raw_keys.nbytes + positions.nbytes

    def _make_cache(self) -> list[Any]:
        from vllm_metal.v1.qwen_mtp_cache import BudgetedQSAKVCache

        return [BudgetedQSAKVCache(self.cache_budget, self._draft_token_bytes)]

    def _run_drafter(
        self, ids: mx.array, hidden: mx.array, state: _RequestDraftState
    ) -> tuple[mx.array, mx.array]:
        (cache,) = state.cache
        cache.reserve_append(ids.shape[1])
        drafter = self._drafter
        drafter._next_position = state.next_position
        return drafter._forward_hidden(
            drafter._input_embed(ids), hidden, ids, state.cache
        )
