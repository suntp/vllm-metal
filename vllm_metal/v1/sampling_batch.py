# SPDX-License-Identifier: Apache-2.0
"""Sampling batch ownership and token sampling for the Metal runners.

Logits in, token IDs out, with optional TP synchronization of sampled rows.
No model runner state accessed.
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, ClassVar, Literal

import mlx.core as mx
import numpy as np
import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsLists, LogprobsTensors, SamplerOutput

from vllm_metal.distributed.sampling_status import (
    raise_if_sample_failed,
    reporting_sample_failure,
)
from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.logits_processors import (
    BatchMinPLogitsProcessor,
    BatchUpdate,
    LogitsProcessor,
    LogitsProcessors,
)
from vllm_metal.v1.native_constraints import (
    apply_native_constraints,
    apply_native_logit_bias,
)
from vllm_metal.v1.native_logprobs import NativeLogprobs, gather_native_logprobs
from vllm_metal.v1.native_penalties import apply_native_penalties
from vllm_metal.v1.sampling import Sampler, SamplingMetadata
from vllm_metal.v1.sampling.builtin_logits_processors import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm_metal.v1.sampling.torch_utils import make_tensor_with_pad
from vllm_metal.v1.sampling_policy import (
    any_min_tokens_pending,
    has_logit_bias,
    has_penalties,
    has_token_constraints,
    is_greedy_temperature,
    is_nucleus_only,
    needs_full_vocab_sample_logprobs,
    needs_sample_logprobs,
    params_allow_native_greedy,
    params_allow_native_random,
    returns_logits,
    uses_processed_scores,
)

if TYPE_CHECKING:
    from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
    from vllm_metal.v1.model_runner import RequestState


_EMPTY_LOGITSPROCS = LogitsProcessors()


@dataclass(frozen=True)
class _SamplingResult:
    """Sampled token ids plus optional vLLM logprobs rows."""

    token_ids: list[int]
    logprobs: LogprobsLists | None = None


@dataclass(frozen=True)
class _NativeSample:
    token_ids: mx.array
    processed_logits: mx.array | None = None


def _broadcast_token_rows(
    rows: torch.Tensor, tp: GroupCoordinator, native_tp: "TensorParallelGroup | None"
) -> torch.Tensor:
    if native_tp is not None and native_tp.backend == "jaccl":
        return native_tp.broadcast_sample_payload(rows.view(-1)).view_as(rows)
    dist.broadcast(rows, src=tp.ranks[0], group=tp.cpu_group)
    return rows


def announce_sample_failure(
    num_rows: int, *, native_tp: "TensorParallelGroup | None" = None
) -> None:
    """Meet the token broadcast that followers already wait on; never raise.

    The TP output rank calls this when its sampler failed, then re-raises that
    error, which came first. A failed exchange carries -1 as the last row's
    valid length, which is otherwise 0 or 1.
    """
    with reporting_sample_failure():
        tp = get_tp_group()
        _broadcast_token_rows(
            torch.full((num_rows or 1, 2), -1, dtype=torch.int64, device="cpu"),
            tp,
            native_tp,
        )


def broadcast_sampled_tokens(
    token_ids: list[list[int]], *, native_tp: "TensorParallelGroup | None" = None
) -> list[list[int]]:
    """Share one token and its valid length per row after the forward completes.

    The admitted synchronous, non-speculative path emits zero or one token per
    request. All ranks already have the row order from the executor. With PP=1,
    upstream RayExecutorV2's output_rank is TP rank 0. A follower raises on a
    failed exchange instead of committing tokens.
    """
    tp = get_tp_group()
    # Without rows both ranks still exchange one sentinel row.
    rows = torch.zeros((len(token_ids) or 1, 2), dtype=torch.int64, device="cpu")
    if tp.rank_in_group == 0:
        try:
            for i, tokens in enumerate(token_ids):
                if len(tokens) > 1:
                    raise ValueError("TP sampling does not support speculative tokens")
                if tokens:
                    rows[i, 0] = tokens[0]
                    rows[i, 1] = 1
        except Exception:
            # Followers already wait on these rows.
            with reporting_sample_failure():
                rows[-1, 1] = -1
                _broadcast_token_rows(rows, tp, native_tp)
            raise
    rows = _broadcast_token_rows(rows, tp, native_tp)
    raise_if_sample_failed(rows, src=tp.ranks[0])
    sampled = rows[: len(token_ids)].tolist()
    return [[token] if length else [] for token, length in sampled]


class SamplingBatch:
    """Sampling-side state for one step of one batch.

    Both the generation runner and the one-shot STT decode build one of these
    per step and hand it to :func:`sample_from_logits`.
    """

    # The torch sampler always runs on CPU. ``Tensor.exponential_()`` on MPS
    # can return exact zeros, and the Gumbel-style ``probs.div(q).argmax()``
    # in vLLM's sampler maps a zero draw to an inf/NaN row whose argmax picks
    # an arbitrary vocab id (issue #622).
    SAMPLER_DEVICE: ClassVar[torch.device] = torch.device("cpu")

    def __init__(
        self,
        sampling_params_list: Sequence[SamplingParams],
        prompt_token_id_lists: Sequence[list[int]],
        output_token_id_lists: Sequence[list[int]],
        *,
        vocab_size: int,
        generators: dict[int, torch.Generator] | None = None,
    ) -> None:
        batch_size = len(sampling_params_list)
        if len(prompt_token_id_lists) != batch_size:
            raise ValueError(
                "Expected prompt token ids for each request in the batch "
                f"(len(prompt_token_id_lists)={len(prompt_token_id_lists)} "
                f"!= batch_size={batch_size})."
            )
        if len(output_token_id_lists) != batch_size:
            raise ValueError(
                "Expected output token ids for each request in the batch "
                f"(len(output_token_id_lists)={len(output_token_id_lists)} "
                f"!= batch_size={batch_size})."
            )

        self.sampling_params_list = list(sampling_params_list)
        self.prompt_token_id_lists = list(prompt_token_id_lists)
        self.output_token_id_lists = list(output_token_id_lists)
        self.vocab_size = vocab_size
        self.generators = {} if generators is None else generators
        self.all_greedy = all(map(is_greedy_temperature, self.sampling_params_list))
        self.all_random = not self.all_greedy and not any(
            map(is_greedy_temperature, self.sampling_params_list)
        )
        self.no_top_p = all(
            sampling_params.top_p == 1.0
            for sampling_params in self.sampling_params_list
        )
        self.no_top_k = all(
            sampling_params.top_k <= 0 for sampling_params in self.sampling_params_list
        )
        self.no_penalties = not any(map(has_penalties, self.sampling_params_list))

    @classmethod
    def from_decode_states(
        cls,
        states: Sequence["RequestState"],
        *,
        vocab_size: int,
        accepted_prefixes: Sequence[list[int]] | None = None,
        include_prompt: bool = True,
    ) -> "SamplingBatch":
        """Build ordinary decode histories, including any drafts accepted this step."""
        outputs = [state.token_ids[state.prompt_len :] for state in states]
        if accepted_prefixes is not None:
            for history, prefix in zip(outputs, accepted_prefixes, strict=True):
                history.extend(prefix)
        return cls(
            [state.sampling_params for state in states],
            [
                state.token_ids[: state.prompt_len] if include_prompt else []
                for state in states
            ],
            outputs,
            vocab_size=vocab_size,
            generators={
                i: state.generator
                for i, state in enumerate(states)
                if state.generator is not None
            },
        )

    @property
    def max_num_logprobs(self) -> int | None:
        """Return the batch-wide sample-logprobs request, if any."""
        requested = [
            sampling_params.logprobs
            for sampling_params in self.sampling_params_list
            if sampling_params.logprobs is not None
        ]
        if any(map(needs_full_vocab_sample_logprobs, self.sampling_params_list)):
            raise NotImplementedError("Metal runner does not support logprobs=-1 yet")
        return max(requested) if requested else None

    @property
    def needs_logprobs(self) -> bool:
        return any(map(needs_sample_logprobs, self.sampling_params_list))

    @staticmethod
    def merge_logprobs_rows(
        rows: Sequence[LogprobsLists | None],
        sampled_tokens: Sequence[Sequence[int]] | None = None,
    ) -> LogprobsLists | None:
        """Pack score rows for vLLM's per-request slice, including unscored slots."""
        present_rows = [row for row in rows if row is not None]
        if not present_rows:
            return None

        max_width = max(row.logprob_token_ids.shape[1] for row in present_rows)
        token_rows: list[np.ndarray] = []
        logprob_rows: list[np.ndarray] = []
        rank_rows: list[np.ndarray] = []

        lengths = (
            [len(ids) for ids in sampled_tokens]
            if sampled_tokens is not None
            else [row.logprobs.shape[0] if row is not None else 1 for row in rows]
        )
        # Ordinary decode uses request indices, including one placeholder for
        # each intermediate prefill. A verify step needs true token offsets.
        offsets = (
            list(accumulate(lengths, initial=0))
            if any(n > 1 for n in lengths)
            else None
        )
        for row, length in zip(rows, lengths, strict=True):
            if row is None:
                count = length if offsets is not None else 1
                token_rows.append(np.zeros((count, max_width), dtype=np.int32))
                logprob_rows.append(
                    np.full((count, max_width), float("-inf"), dtype=np.float32)
                )
                rank_rows.append(np.zeros(count, dtype=np.int32))
                continue

            if row.logprobs.shape[0] != length:
                raise ValueError("Score rows must match the number of generated tokens")
            token_ids = row.logprob_token_ids
            logprobs = row.logprobs
            if token_ids.shape[1] < max_width:
                pad_width = max_width - token_ids.shape[1]
                token_ids = np.pad(
                    token_ids,
                    ((0, 0), (0, pad_width)),
                    mode="constant",
                    constant_values=0,
                )
                logprobs = np.pad(
                    logprobs,
                    ((0, 0), (0, pad_width)),
                    mode="constant",
                    constant_values=float("-inf"),
                )

            token_rows.append(token_ids.astype(np.int32, copy=False))
            logprob_rows.append(logprobs.astype(np.float32, copy=False))
            rank_rows.append(row.sampled_token_ranks.astype(np.int32, copy=False))

        return LogprobsLists(
            logprob_token_ids=np.concatenate(token_rows, axis=0),
            logprobs=np.concatenate(logprob_rows, axis=0),
            sampled_token_ranks=np.concatenate(rank_rows, axis=0),
            cu_num_generated_tokens=offsets,
        )

    @property
    def output_lengths(self) -> list[int]:
        return [len(token_ids) for token_ids in self.output_token_id_lists]

    def generators_are_seeded(self) -> bool:
        """Whether every torch generator belongs to a seeded row.

        Seeded rows get their generator from :func:`create_request_generator`;
        on the native path the seed-derived MLX key replaces it. Any other
        generator is an explicit caller RNG that only torch can honor.
        """
        return all(
            0 <= i < len(self.sampling_params_list)
            and self.sampling_params_list[i].seed is not None
            for i in self.generators
        )

    def can_use_native_greedy(
        self,
        *,
        allow_constraints: bool = False,
        allow_penalties: bool = False,
        allow_logprobs: bool = False,
        allow_controls: bool = False,
    ) -> bool:
        """Return whether MLX argmax matches the requested sampling behavior."""
        return params_allow_native_greedy(
            self.sampling_params_list,
            self.output_lengths,
            allow_constraints=allow_constraints,
            allow_penalties=allow_penalties,
            allow_logprobs=allow_logprobs,
            allow_controls=allow_controls,
        )

    @classmethod
    def native_sample(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        *,
        vocab_size: int,
        next_native_rng_key: Callable[[], mx.array] | None,
        output_lengths: Sequence[int],
        allow_seed: bool = False,
        allow_logprobs: bool = False,
        return_processed_logits: bool = False,
    ) -> _NativeSample:
        """Build the lazy native sample for an eligible batch.

        ``output_lengths`` holds the tokens already generated per row. With
        ``allow_seed`` each seeded row draws from :func:`native_sampling_key`
        instead of the shared step key; without it, seeded rows are rejected
        as a gate desync.

        Uses greedy argmax when the batch allows it. Otherwise the shared Metal
        sampler draws from the first ``vocab_size`` logits to exclude padded
        LM-head columns. The caller owns evaluation and RNG state.
        ``next_native_rng_key`` advances the engine counter only when an unseeded
        random row needs a draw.
        Apply allowlists and logit bias before selecting a token.
        With ``return_processed_logits`` the result also carries the scores
        after those controls, temperature and candidate filters from the same draw.
        Raises when neither native path admits the batch.
        """
        native_greedy = params_allow_native_greedy(
            sampling_params_list,
            output_lengths,
            allow_logprobs=allow_logprobs,
            deferred_vocab_size=vocab_size,
        )
        if not native_greedy:
            random_eligible = params_allow_native_random(
                sampling_params_list,
                output_lengths,
                allow_seed=allow_seed,
                allow_logprobs=allow_logprobs,
                deferred_vocab_size=vocab_size,
            )
            if next_native_rng_key is None or not random_eligible:
                key_state = "live" if next_native_rng_key is not None else "absent"
                raise RuntimeError(
                    "Deferred sampling requires a native-greedy or native-random "
                    f"eligible batch (native sample key {key_state}, random-eligible="
                    f"{random_eligible}) — gate desync."
                )

        allowlisted = any(sp.allowed_token_ids for sp in sampling_params_list)
        biased = any(map(has_logit_bias, sampling_params_list))
        if allowlisted or biased or not native_greedy:
            logits_2d = logits_2d[..., :vocab_size]
        if allowlisted:
            masked_logits = apply_native_constraints(
                logits_2d, sampling_params_list, None
            )
            if masked_logits is None:
                raise RuntimeError(
                    "Deferred allowlist does not fit logits — gate desync."
                )
            logits_2d = masked_logits
        if biased:
            biased_logits = apply_native_logit_bias(logits_2d, sampling_params_list)
            if biased_logits is None:
                raise RuntimeError(
                    "Deferred logit bias does not fit logits — gate desync."
                )
            logits_2d = biased_logits
        if native_greedy:
            processed = logits_2d if return_processed_logits else None
            return _NativeSample(mlx_greedy_tokens(logits_2d), processed)

        assert next_native_rng_key is not None
        return cls._draw_native_random(
            logits_2d,
            sampling_params_list,
            output_lengths,
            next_native_rng_key,
            return_processed_logits=return_processed_logits,
        )

    @classmethod
    def _draw_native_random(
        cls,
        logits: mx.array,
        params: Sequence[SamplingParams],
        output_lengths: Sequence[int],
        next_native_rng_key: Callable[[], mx.array],
        *,
        return_processed_logits: bool = False,
    ) -> _NativeSample:
        """Derive the native draw keys after eligibility and masking."""
        row_keys = None
        if any(sp.seed is not None for sp in params):
            row_keys = [
                None if sp.seed is None else native_sampling_key(sp.seed, n)
                for sp, n in zip(params, output_lengths, strict=True)
            ]
        needs_engine_key = any(
            sp.seed is None and not is_greedy_temperature(sp) for sp in params
        )
        return cls._native_random_sample(
            logits,
            params,
            next_native_rng_key() if needs_engine_key else None,
            row_keys=row_keys,
            return_processed_logits=return_processed_logits,
        )

    @staticmethod
    def _sorted_candidate_logits(
        scaled_logits: mx.array,
        top_k: Sequence[int],
        top_p: Sequence[float],
        min_p: Sequence[float],
    ) -> tuple[mx.array, mx.array]:
        """Per-row top-k/min-p/top-p masking in descending-sorted order.

        ``top_k``/``top_p``/``min_p`` hold one host value per row
        (``top_k <= 0`` means no top-k), so the graph stays lazy: nothing
        here evaluates an array. Returns ``(sorted_logits, sorted_token_ids)``:
        every row's candidate logits in descending order with masked positions
        at ``-inf``, and the vocab ids at those positions.

        The whole vocabulary is sorted, not just the ``max(top_k)`` largest
        logits: top-k masks by value, so a row whose k-th largest logit is
        tied keeps every token sharing that value, and a candidate set cut to
        ``max(top_k)`` would drop the ones past it.
        """
        vocab_size = int(scaled_logits.shape[-1])
        effective_k = [k if 0 < k < vocab_size else vocab_size for k in top_k]
        sorted_idx = mx.argsort(scaled_logits, axis=-1)[..., ::-1]
        sorted_desc = mx.take_along_axis(scaled_logits, sorted_idx, axis=-1)

        if any(k < vocab_size for k in effective_k):
            # Value threshold (not rank) so boundary ties survive like vLLM's
            # top-k mask keeps every logit >= the k-th largest.
            kth_pos = mx.array([k - 1 for k in effective_k], dtype=mx.int32)[:, None]
            kth_value = mx.take_along_axis(sorted_desc, kth_pos, axis=-1)
            sorted_desc = mx.where(sorted_desc < kth_value, -mx.inf, sorted_desc)
        if any(p > 0.0 for p in min_p):
            min_p_col = mx.array(min_p, dtype=mx.float32)[:, None]
            sorted_probs = mx.softmax(sorted_desc, axis=-1)
            keep = sorted_probs >= min_p_col * sorted_probs[..., :1]
            sorted_desc = mx.where(keep, sorted_desc, -mx.inf)
        if any(p < 1.0 for p in top_p):
            top_p_col = mx.array(top_p, dtype=mx.float32)[:, None]
            sorted_probs = mx.softmax(sorted_desc, axis=-1)
            leading_mass = mx.cumsum(sorted_probs, axis=-1) - sorted_probs
            sorted_desc = mx.where(leading_mass < top_p_col, sorted_desc, -mx.inf)
        return sorted_desc, sorted_idx

    @classmethod
    def pair_tokens(
        cls,
        logits: mx.array,
        states: Sequence["RequestState"],
        *,
        engine_rng: tuple[int, int] | None = None,
        bonus_drafts: Sequence[int] | None = None,
    ) -> mx.array:
        """Preview engine keys. Bonus row positions depend on first-row matches."""
        params = []
        keys = []
        shared = []
        if engine_rng is not None:
            seed, step = engine_rng
            shared = [
                native_sampling_key(seed, step + d, domain="engine") for d in range(2)
            ]
        for state in states:
            sp = state.sampling_params
            for offset in (0, 1):
                params.append(sp)
                if is_greedy_temperature(sp):
                    keys.append(None)
                elif sp.seed is None:
                    keys.append(shared[offset])
                else:
                    pos = len(state.token_ids) - state.prompt_len
                    keys.append(native_sampling_key(sp.seed, pos + offset))
        from vllm_metal.v1.compact_nucleus import (
            draw_nucleus,
            supports_compact_topk,
            topk_mask,
        )

        filter_topk = all(
            not is_greedy_temperature(sp)
            and supports_compact_topk(logits.shape[-1], sp.top_k)
            and sp.top_p < 1
            and not sp.min_p
            for sp in params
        )
        if mx.default_device() == mx.gpu and (
            filter_topk or all(is_nucleus_only(sp) for sp in params)
        ):
            # Each first row owns a lane. Defer unseeded bonuses until
            # the first draw gives their compacted positions.
            lanes = [
                0 if sp.seed is not None else (-1 if i % 2 else i // 2)
                for i, sp in enumerate(params)
            ]
            temps = mx.array([sp.temperature for sp in params], mx.float32)
            scaled = logits.astype(mx.float32) / temps[:, None]
            if filter_topk:
                scaled = topk_mask(scaled, [sp.top_k for sp in params])
            seeds = mx.stack(keys).view(mx.int64).reshape(-1)
            return draw_nucleus(
                scaled,
                [sp.top_p for sp in params],
                seeds,
                mx.array(lanes, mx.int32),
                bonus_drafts,
            )[2]

        sample = cls._native_random_sample(
            logits,
            params,
            None,
            row_keys=keys,
            bonus_drafts=bonus_drafts,
        )
        return sample.token_ids.astype(mx.int32)

    @classmethod
    def _native_random_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        key: mx.array | None,
        *,
        row_keys: Sequence[mx.array | None] | None = None,
    ) -> mx.array:
        """Build a token-only draw for the supplied keys."""
        return cls._native_random_sample(
            logits_2d, sampling_params_list, key, row_keys=row_keys
        ).token_ids

    @classmethod
    def _native_random_sample(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        key: mx.array | None,
        *,
        row_keys: Sequence[mx.array | None] | None = None,
        return_processed_logits: bool = False,
        bonus_drafts: Sequence[int] | None = None,
    ) -> _NativeSample:
        """Native per-row temperature/top-k/top-p/min-p token ids.

        Rows with an entry in ``row_keys`` (seeded requests) draw over their
        own row with an MLX key derived from the seed and output position.
        Draws are reproducible for identical logits, sampling params, seed
        and position. End-to-end tokens also require a compatible execution
        environment and batching: batch shape can change logits numerics,
        and native and torch-fallback paths use different random streams.
        Other rows share one batched draw with ``key``. Its derivation is
        stateless, but the runner keeps a global counter, so unseeded draws
        depend on scheduling, sub-batch order and batch composition and are
        reproducible only for a fixed request schedule.
        ``key`` may be ``None`` if no unseeded row needs a random draw.
        Greedy rows use zero temperature and break ties by vocabulary ID.
        """
        from vllm_metal.metal import get_ops

        temperatures: list[float] = []
        top_k: list[int] = []
        top_p: list[float] = []
        min_p: list[float] = []
        filter_greedy_scores = return_processed_logits and any(
            not is_greedy_temperature(sp) for sp in sampling_params_list
        )
        for sp in sampling_params_list:
            greedy = is_greedy_temperature(sp)
            temperatures.append(0.0 if greedy else sp.temperature)
            if greedy and not filter_greedy_scores:
                top_k.append(0)
                top_p.append(1.0)
                min_p.append(0.0)
            else:
                top_k.append(sp.top_k)
                top_p.append(sp.top_p)
                min_p.append(sp.min_p)
        # Keep request-key ownership above the lazy primitive. Seeded rows use
        # their own key; unseeded rows retain their position in the batch draw.
        fallback_key = key if key is not None else mx.zeros((2,), dtype=mx.uint32)
        row_keys = row_keys if row_keys is not None else [None] * len(temperatures)
        keys = mx.stack([k if k is not None else fallback_key for k in row_keys])
        seeds = keys.view(mx.int64).reshape(-1)
        positions = mx.array(
            [0 if k is not None else i for i, k in enumerate(row_keys)], dtype=mx.int64
        )
        values = logits_2d.astype(mx.float32)
        token_ids = None
        filtered_rows = [
            0 < k < logits_2d.shape[1] or p != 1.0 or m != 0.0
            for k, p, m in zip(top_k, top_p, min_p, strict=True)
        ]
        if any(filtered_rows):
            # Filters consume scaled logits. Preserve zero for the final greedy draw.
            scales = mx.array(
                [t if t != 0 else 1.0 for t in temperatures], dtype=mx.float32
            )
            scaled = values / scales[:, None]
            values, token_ids = cls._sorted_candidate_logits(
                scaled, top_k, top_p, min_p
            )
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        draw = get_ops().gumbel_sample
        temps = mx.array(temperatures, dtype=mx.float32)
        if bonus_drafts is None:
            tokens = draw(values, seeds, positions, temps, token_ids)
        else:
            # The ordinary verifier removes greedy rows before drawing.
            # Seeded peers occupy a lane but use position zero themselves.
            params = sampling_params_list[::2]
            random = [not is_greedy_temperature(sp) for sp in params]
            unseeded = mx.array([sp.seed is None for sp in params])

            def ranks(active):
                rank = mx.cumsum(active.astype(mx.int32)) - 1
                return mx.where(active & unseeded, rank, 0).astype(mx.int64)

            active = mx.array(random)

            def draw_depth(offset, mask):
                return draw(
                    values[offset::2],
                    seeds[offset::2],
                    ranks(mask),
                    temps[offset::2],
                    None if token_ids is None else token_ids[offset::2],
                )

            first = draw_depth(0, active)
            bonus = draw_depth(1, active & (first == mx.array(bonus_drafts)))
            tokens = mx.stack([first, bonus], axis=1).reshape(-1)
        processed = None
        if return_processed_logits:
            if token_ids is None:
                scales = mx.array(
                    [t if t != 0 else 1.0 for t in temperatures], dtype=mx.float32
                )
                processed = values / scales[:, None]
            else:
                processed = mx.put_along_axis(
                    mx.full(values.shape, -mx.inf), token_ids, values, axis=-1
                )
            if filter_greedy_scores:
                greedy_rows = [
                    t == 0.0 and filtered
                    for t, filtered in zip(temperatures, filtered_rows, strict=True)
                ]
                if any(greedy_rows):
                    # The compatibility sampler chooses greedy IDs before
                    # filtering, but returns filtered scores for mixed batches.
                    greedy_tokens = mlx_greedy_tokens(logits_2d).astype(tokens.dtype)
                    tokens = mx.where(mx.array(greedy_rows), greedy_tokens, tokens)
        return _NativeSample(tokens, processed)

    def _make_temperature(self) -> torch.Tensor | None:
        if self.all_greedy:
            return None

        return torch.tensor(
            [
                sampling_params.temperature
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_top_p(self) -> torch.Tensor | None:
        if self.no_top_p:
            return None

        return torch.tensor(
            [sampling_params.top_p for sampling_params in self.sampling_params_list],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_top_k(self) -> torch.Tensor | None:
        if self.no_top_k:
            return None

        # Match vLLM's per-row convention: top_k <= 0 (or >= vocab_size)
        # disables top-k, and the sentinel is vocab_size, not 0. The PyTorch
        # top-k path computes a gather index of vocab_size - top_k, so a 0
        # sentinel indexes out of bounds (issue #646). GPUInputBatch and the
        # v1 sampler states normalize the same way.
        return torch.tensor(
            [
                sampling_params.top_k
                if 0 < sampling_params.top_k < self.vocab_size
                else self.vocab_size
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.int32,
            device=self.SAMPLER_DEVICE,
        )

    def _make_prompt_token_ids(self) -> torch.Tensor | None:
        if self.no_penalties:
            return None

        return make_tensor_with_pad(
            self.prompt_token_id_lists,
            pad=self.vocab_size,
            device=self.SAMPLER_DEVICE,
            dtype=torch.int64,
            pin_memory=False,
        )

    def _make_penalty_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build per-request penalty tensors.

        When the batch has no penalties, the vLLM ``Sampler`` and
        ``RejectionSampler`` short-circuit on ``no_penalties=True`` before
        touching these tensors, so we can return zero-length placeholders and
        avoid allocating ``batch_size`` tensors three times every step.
        """
        if self.no_penalties:
            empty = torch.empty(0, dtype=torch.float32, device=self.SAMPLER_DEVICE)
            return empty, empty, empty

        frequency_penalties = torch.tensor(
            [
                sampling_params.frequency_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        presence_penalties = torch.tensor(
            [
                sampling_params.presence_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        repetition_penalties = torch.tensor(
            [
                sampling_params.repetition_penalty
                for sampling_params in self.sampling_params_list
            ],
            dtype=torch.float32,
            device=self.SAMPLER_DEVICE,
        )
        return frequency_penalties, presence_penalties, repetition_penalties

    def _make_allowed_token_ids_mask(self) -> torch.Tensor | None:
        """Build allowed_token_ids_mask from SamplingParams.

        Mask convention: True -> disallowed.
        Unconstrained request keeps all-False rows so they can sample any token.
        """
        if not any(sp.allowed_token_ids for sp in self.sampling_params_list):
            return None
        mask = torch.zeros(
            len(self.sampling_params_list),
            self.vocab_size,
            dtype=torch.bool,
            device=self.SAMPLER_DEVICE,
        )
        for i, sp in enumerate(self.sampling_params_list):
            if sp.allowed_token_ids:
                mask[i] = True
                mask[i, sp.allowed_token_ids] = False
        return mask

    def _make_bad_words_token_ids(self) -> dict[int, list[list[int]]]:
        """Build bad_words_token_ids from SamplingParams."""
        result: dict[int, list[list[int]]] = {}
        for i, sp in enumerate(self.sampling_params_list):
            if sp.bad_words_token_ids:
                result[i] = sp.bad_words_token_ids
        return result

    @staticmethod
    def _split_logprob_requests(
        sampling_params_list: Sequence[SamplingParams],
    ) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
        """Split rows into specific-token requests and top-k requests.

        A row that sets ``logprob_token_ids`` counts only as specific-token,
        matching vLLM, which prefers the specific IDs over ``logprobs``.
        """
        token_ids_by_row: dict[int, list[int]] = {}
        for i, sampling_params in enumerate(sampling_params_list):
            if sampling_params.logprob_token_ids:
                token_ids_by_row[i] = list(sampling_params.logprob_token_ids)
        topk_requests = [
            (i, sampling_params.logprobs)
            for i, sampling_params in enumerate(sampling_params_list)
            if i not in token_ids_by_row and sampling_params.logprobs is not None
        ]
        return token_ids_by_row, topk_requests

    @classmethod
    def gather_native_scores(
        cls,
        logits: mx.array,
        tokens: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        *,
        logits_mode: bool,
    ) -> NativeLogprobs:
        """Build the lazy score graph for selected tokens and alternatives."""
        requested, topk_requests = cls._split_logprob_requests(sampling_params_list)
        counts = [0] * len(sampling_params_list)
        for row, count in topk_requests:
            counts[row] = count
        return gather_native_logprobs(
            logits,
            tokens,
            counts,
            logits_mode=logits_mode,
            requested_token_ids=requested,
        )

    @property
    def mixes_topk_and_specific_logprobs(self) -> bool:
        """Whether rows asking for top-k logprobs share the batch with rows
        asking for specific token IDs.

        Such a batch needs :meth:`gather_mixed_logprobs` after sampling.
        """
        token_ids_by_row, topk_requests = self._split_logprob_requests(
            self.sampling_params_list
        )
        return bool(token_ids_by_row) and any(
            num_logprobs > 0 for _, num_logprobs in topk_requests
        )

    def _make_logprob_args(self) -> tuple[int | None, dict[int, list[int]] | None]:
        """Build mutually exclusive logprob arguments for vLLM's sampler.

        vLLM's compatibility sampler treats any ``logprob_token_ids`` mapping
        as a batch-wide override of ``max_num_logprobs``. A batch that
        :attr:`mixes_topk_and_specific_logprobs` asks for the full-vocab
        logprobs (``-1``) instead; :meth:`gather_mixed_logprobs` then picks
        each row's token IDs from them, so top-k rows rank the values
        ``--logprobs-mode`` selects.
        """
        max_num_logprobs = self.max_num_logprobs
        if self.mixes_topk_and_specific_logprobs:
            return -1, None
        token_ids_by_row, topk_requests = self._split_logprob_requests(
            self.sampling_params_list
        )
        if not token_ids_by_row:
            return max_num_logprobs, None
        for i, _ in topk_requests:
            token_ids_by_row[i] = []
        return None, token_ids_by_row

    def gather_mixed_logprobs(
        self,
        sampler: Sampler,
        output: SamplerOutput,
    ) -> LogprobsTensors:
        """Gather per-row logprobs for a batch that mixes both request types.

        ``output`` comes from sampling with ``max_num_logprobs=-1``, so its
        logprobs are the full-vocab tensor: raw or processed, per the
        sampler's logprobs mode.
        """
        if output.logprobs_tensors is None:
            raise RuntimeError(
                "Sampler returned no logprobs for a mixed logprobs batch."
            )
        logprobs = output.logprobs_tensors.logprobs
        sampled = output.sampled_token_ids[:, 0]
        token_ids_by_row, topk_requests = self._split_logprob_requests(
            self.sampling_params_list
        )
        max_topk = max(num_logprobs for _, num_logprobs in topk_requests)
        topk_token_ids = torch.topk(logprobs, max_topk, dim=-1).indices
        for i, num_logprobs in topk_requests:
            token_ids_by_row[i] = topk_token_ids[i, :num_logprobs].tolist()
        tensors = sampler.gather_specific_token_logprobs(
            logprobs, token_ids_by_row, sampled.long()
        )
        if tensors is None:
            raise RuntimeError(
                "Sampler gathered no logprobs for a mixed logprobs batch."
            )
        return tensors

    def _make_logitsprocs(self) -> LogitsProcessors:
        processors: list[LogitsProcessor] = []
        min_p_vals = [sp.min_p for sp in self.sampling_params_list]
        if any(min_p > 0.0 for min_p in min_p_vals):
            processors.append(
                BatchMinPLogitsProcessor(
                    torch.tensor(
                        min_p_vals,
                        dtype=torch.float32,
                        device=self.SAMPLER_DEVICE,
                    )
                )
            )
        builtin_processor_classes = [
            processor_cls
            for processor_cls, needed in (
                (
                    LogitBiasLogitsProcessor,
                    any(map(has_logit_bias, self.sampling_params_list)),
                ),
                (
                    MinTokensLogitsProcessor,
                    any_min_tokens_pending(
                        self.sampling_params_list, self.output_lengths
                    ),
                ),
            )
            if needed
        ]
        if builtin_processor_classes:
            # These vendored vLLM processors track rows of a persistent batch; adding
            # every row rebuilds that state for this step's batch.
            batch_update = BatchUpdate(
                batch_size=len(self.sampling_params_list),
                removed=(),
                added=list(
                    zip(
                        range(len(self.sampling_params_list)),
                        self.sampling_params_list,
                        self.prompt_token_id_lists,
                        self.output_token_id_lists,
                        strict=True,
                    )
                ),
                moved=(),
            )
            for processor_cls in builtin_processor_classes:
                processor = processor_cls(None, self.SAMPLER_DEVICE, False)
                processor.update_state(batch_update)
                processors.append(processor)
        if not processors:
            return _EMPTY_LOGITSPROCS
        return LogitsProcessors(processors)

    def make_sampling_metadata(self) -> SamplingMetadata:
        """Create vLLM ``SamplingMetadata`` for this batch."""
        (
            frequency_penalties,
            presence_penalties,
            repetition_penalties,
        ) = self._make_penalty_tensors()
        max_num_logprobs, logprob_token_ids = self._make_logprob_args()

        return SamplingMetadata(
            temperature=self._make_temperature(),
            all_greedy=self.all_greedy,
            all_random=self.all_random,
            top_p=self._make_top_p(),
            top_k=self._make_top_k(),
            generators=self.generators,
            max_num_logprobs=max_num_logprobs,
            prompt_token_ids=self._make_prompt_token_ids(),
            output_token_ids=self.output_token_id_lists,
            frequency_penalties=frequency_penalties,
            presence_penalties=presence_penalties,
            repetition_penalties=repetition_penalties,
            no_penalties=self.no_penalties,
            allowed_token_ids_mask=self._make_allowed_token_ids_mask(),
            bad_words_token_ids=self._make_bad_words_token_ids(),
            logitsprocs=self._make_logitsprocs(),
            logprob_token_ids=logprob_token_ids,
        )


# ---------------------------------------------------------------------------
# Pure sampling functions
# ---------------------------------------------------------------------------


def create_request_generator(
    sampling_params: SamplingParams,
) -> torch.Generator | None:
    """Create a per-request generator for seeded sampling.

    vLLM uses a per-request generator only when an explicit seed is provided.
    For unseeded sampling, vLLM relies on the global RNG state.
    """
    if sampling_params.seed is None:
        return None
    if is_greedy_temperature(sampling_params):
        return None
    generator = torch.Generator(device=SamplingBatch.SAMPLER_DEVICE)
    generator.manual_seed(sampling_params.seed)
    return generator


def native_sampling_key(
    seed: int,
    step: int,
    *,
    domain: Literal["seed", "engine", "mtp_engine", "mtp_draft", "mtp_verify"] = "seed",
) -> mx.array:
    """Stateless MLX key from a seed and zero-based sampling position.

    Seeded rows use the request seed and output length; unseeded rows share
    the engine seed and runner's native sampling counter in the "engine"
    domain. The default "seed" domain preserves seeded request keys.
    """
    digest = hashlib.blake2b(
        f"vllm-metal-{domain}:{int(seed)}:{int(step)}".encode(),
        digest_size=8,
    ).digest()
    return mx.random.key(int.from_bytes(digest, "little"))


def mlx_greedy_tokens(logits_2d: mx.array) -> mx.array:
    """Lazy native-greedy token ids for pre-sliced 2D logits.

    Pure graph construction — callers own evaluation, which lets the decode
    pipeline submit the argmax asynchronously and defer the sync one step.
    """
    return mx.argmax(logits_2d, axis=-1)


def sample_from_logits(
    logits_2d: mx.array,
    batch: SamplingBatch,
    sampler: Sampler,
    *,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample tokens from pre-sliced 2D logits ``(batch_size, vocab)``.

    Chooses native MLX greedy or random sampling for eligible requests.
    Synchronous sampling applies token masks and logit bias before
    penalties, using committed histories. Raw scores use the sampler input.
    Processed scores use the logits from the same native draw, in vocabulary
    order.
    Other requests use the vLLM torch sampler on ``SamplingBatch.SAMPLER_DEVICE``.

    The bridged tensor aliases ``logits_2d``, so a penalized call rewrites the
    caller's array; callers pass logits they do not read again.
    """
    params = batch.sampling_params_list
    native_greedy = batch.can_use_native_greedy(
        allow_constraints=True,
        allow_penalties=True,
        allow_logprobs=True,
        allow_controls=True,
    )
    native_random = (
        not native_greedy
        and next_native_rng_key is not None
        and batch.generators_are_seeded()
        and params_allow_native_random(
            params,
            batch.output_lengths,
            allow_seed=True,
            allow_constraints=True,
            allow_penalties=True,
            allow_logprobs=True,
            allow_controls=True,
        )
    )
    if native_greedy or native_random:
        constrained = any(map(has_token_constraints, params)) or any_min_tokens_pending(
            params, batch.output_lengths
        )
        biased = any(map(has_logit_bias, params))
        penalized = not batch.no_penalties
        wants_scores = batch.needs_logprobs
        raw_logits = logits_2d
        if constrained or biased or penalized or native_random or wants_scores:
            raw_logits = raw_logits[..., : batch.vocab_size]
        native_logits: mx.array | None = raw_logits
        if constrained:
            native_logits = apply_native_constraints(
                native_logits, params, batch.output_token_id_lists
            )
        if biased and native_logits is not None:
            # Finite bias preserves the masks, including the min-tokens mask.
            native_logits = apply_native_logit_bias(native_logits, params)
        if penalized and native_logits is not None:
            native_logits = apply_native_penalties(
                native_logits,
                params,
                batch.prompt_token_id_lists,
                batch.output_token_id_lists,
            )
        if native_logits is not None:
            mode = sampler.logprobs_mode if wants_scores else None
            processed = uses_processed_scores(mode)
            if native_greedy:
                sample = _NativeSample(mlx_greedy_tokens(native_logits), native_logits)
            else:
                assert next_native_rng_key is not None
                sample = SamplingBatch._draw_native_random(
                    native_logits,
                    params,
                    batch.output_lengths,
                    next_native_rng_key,
                    return_processed_logits=processed,
                )
            tokens = sample.token_ids
            if mode is not None:
                scores = sample.processed_logits if processed else raw_logits
                assert scores is not None
                logprobs = SamplingBatch.gather_native_scores(
                    scores, tokens, params, logits_mode=returns_logits(mode)
                ).tolists()
                return _SamplingResult(
                    logprobs.logprob_token_ids[:, 0].tolist(), logprobs
                )
            mx.eval(tokens)
            if tokens.ndim == 0:
                return _SamplingResult([int(tokens.item())])
            return _SamplingResult(tokens.tolist())  # type: ignore[arg-type]

    mx.eval(logits_2d)
    logits_torch = mlx_to_torch(
        logits_2d.astype(mx.float32), device=SamplingBatch.SAMPLER_DEVICE
    )
    metadata = batch.make_sampling_metadata()
    output = sampler.forward(logits_torch, metadata)
    logprobs_tensors = (
        batch.gather_mixed_logprobs(sampler, output)
        if batch.mixes_topk_and_specific_logprobs
        else output.logprobs_tensors
    )
    logprobs = logprobs_tensors.tolists() if logprobs_tensors is not None else None
    return _SamplingResult(output.sampled_token_ids[:, 0].tolist(), logprobs)


def sample_decode_tokens(
    logits: mx.array,
    decode_reqs: Sequence[tuple[str, "RequestState"]],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample one token per decode request from evaluated logits.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        decode_reqs: ``(req_id, RequestState)`` pairs for decode requests.
        num_decode: Number of decode requests (prefix of the token dimension).
        sampler: vLLM Sampler instance.
        vocab_size: Model vocabulary size.
    Returns:
        Sampled token IDs and optional logprobs, one row per decode request.
    """
    if not decode_reqs:
        return _SamplingResult([])

    decode_logits = logits[0, :num_decode, :]  # (num_decode, vocab)

    batch = SamplingBatch.from_decode_states(
        [state for _, state in decode_reqs], vocab_size=vocab_size
    )
    return sample_from_logits(
        decode_logits, batch, sampler, next_native_rng_key=next_native_rng_key
    )


def sample_prefill_tokens(
    logits: mx.array,
    prefill_reqs: list,
    cu_seqlens: list[int],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample from the last logit position of each completed prefill.

    Args:
        logits: Full logits array, shape ``(1, total_tokens, vocab)``.
        prefill_reqs: List of ``PrefillRequest`` objects.
        cu_seqlens: Cumulative sequence lengths for logit position lookup.
        num_decode: Number of decode requests (offset into cu_seqlens).
        sampler: vLLM Sampler instance.
        vocab_size: Model vocabulary size.
    Returns:
        Sampled token IDs and optional logprobs, aligned to ``prefill_reqs``.
        Intermediate chunks have an unused zero token placeholder; they must
        not consume RNG state or emit sample logprobs.
    """
    final_indices = [
        i for i, pr in enumerate(prefill_reqs) if pr.prompt_len is not None
    ]
    if not final_indices:
        return _SamplingResult([0] * len(prefill_reqs))
    final_reqs = [prefill_reqs[i] for i in final_indices]

    prompt_token_id_lists: list[list[int]] = []
    output_token_id_lists: list[list[int]] = []
    for pr in final_reqs:
        token_ids = (
            pr.full_prompt_token_ids
            if pr.full_prompt_token_ids is not None
            else pr.token_ids
        )
        prompt_len = pr.prompt_len if pr.prompt_len is not None else len(token_ids)
        prompt_token_id_lists.append(token_ids[:prompt_len])
        output_token_id_lists.append(token_ids[prompt_len:])

    last_logits = mx.stack(
        [logits[0, cu_seqlens[num_decode + j + 1] - 1, :] for j in final_indices]
    )
    batch = SamplingBatch(
        [pr.sampling_params for pr in final_reqs],
        prompt_token_id_lists,
        output_token_id_lists,
        vocab_size=vocab_size,
        generators={
            j: pr.generator
            for j, pr in enumerate(final_reqs)
            if pr.generator is not None
        },
    )
    result = sample_from_logits(
        last_logits, batch, sampler, next_native_rng_key=next_native_rng_key
    )
    if len(final_reqs) == len(prefill_reqs):
        return result

    # Restore the packed prefill order consumed by postprocessing and the
    # drafter. Only completed rows own actual sampled tokens and logprobs.
    token_ids = [0] * len(prefill_reqs)
    logprobs_rows: list[LogprobsLists | None] = [None] * len(prefill_reqs)
    for sampled_index, prefill_index in enumerate(final_indices):
        token_ids[prefill_index] = result.token_ids[sampled_index]
        if result.logprobs is not None:
            logprobs_rows[prefill_index] = result.logprobs.slice_request(
                sampled_index, 1
            )
    return _SamplingResult(token_ids, SamplingBatch.merge_logprobs_rows(logprobs_rows))
