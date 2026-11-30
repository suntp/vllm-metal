# SPDX-License-Identifier: Apache-2.0
"""Sampling batch ownership and token sampling for the Metal runners.

Pure functions: logits in, token IDs out.  No model runner state accessed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import mlx.core as mx
import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsLists, LogprobsTensors, SamplerOutput

from vllm_metal.tensor_bridge import mlx_to_torch
from vllm_metal.v1.logits_processors import (
    BatchMinPLogitsProcessor,
    BatchUpdate,
    LogitsProcessor,
    LogitsProcessors,
)
from vllm_metal.v1.native_constraints import apply_native_constraints
from vllm_metal.v1.native_logprobs import gather_native_logprobs
from vllm_metal.v1.native_penalties import apply_native_penalties
from vllm_metal.v1.sampling import Sampler, SamplingMetadata
from vllm_metal.v1.sampling.builtin_logits_processors import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm_metal.v1.sampling.torch_utils import make_tensor_with_pad
from vllm_metal.v1.sampling_policy import (
    any_min_tokens_pending,
    has_penalties,
    has_token_constraints,
    is_greedy_temperature,
    needs_full_vocab_sample_logprobs,
    needs_sample_logprobs,
    params_allow_native_greedy,
    params_allow_native_random,
    returns_logits,
)

_EMPTY_LOGITSPROCS = LogitsProcessors()


class NativeSamplingRow(NamedTuple):
    """Request seed and absolute sequence position of the sampled logits row."""

    seed: int | None
    position: int


@dataclass(frozen=True)
class _SamplingResult:
    """Sampled token ids plus optional vLLM logprobs rows."""

    token_ids: list[int]
    logprobs: LogprobsLists | None = None


@dataclass(frozen=True)
class _NativeSample:
    token_ids: mx.array
    processed_logits: mx.array | None = None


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
    ) -> LogprobsLists | None:
        """Merge per-request sample logprobs from sampling calls."""
        present_rows = [row for row in rows if row is not None]
        if not present_rows:
            return None

        max_width = max(row.logprob_token_ids.shape[1] for row in present_rows)
        token_rows: list[np.ndarray] = []
        logprob_rows: list[np.ndarray] = []
        rank_rows: list[np.ndarray] = []

        for row in rows:
            if row is None:
                token_rows.append(np.zeros((1, max_width), dtype=np.int32))
                logprob_rows.append(
                    np.full((1, max_width), float("-inf"), dtype=np.float32)
                )
                rank_rows.append(np.zeros((1,), dtype=np.int32))
                continue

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
            cu_num_generated_tokens=None,
        )

    @property
    def output_lengths(self) -> list[int]:
        return [len(token_ids) for token_ids in self.output_token_id_lists]

    def generators_are_seeded(self) -> bool:
        """Whether every torch generator belongs to a seeded row.

        Seeded rows get their generator from :func:`create_request_generator`;
        on the native path the Metal sampler uses the request seed. Any other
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
    ) -> bool:
        """Return whether MLX argmax matches the requested sampling behavior."""
        return params_allow_native_greedy(
            self.sampling_params_list,
            self.output_lengths,
            allow_constraints=allow_constraints,
            allow_penalties=allow_penalties,
            allow_logprobs=allow_logprobs,
        )

    @classmethod
    def native_sample_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        *,
        vocab_size: int,
        native_rng: Sequence[NativeSamplingRow] | None,
        output_lengths: Sequence[int],
        allow_seed: bool = False,
    ) -> mx.array:
        """Build the lazy native token graph for an eligible batch.

        Greedy rows use argmax. A random batch needs the runner's request
        seeds and logits positions. The shared Metal draw excludes padded
        LM-head columns. The caller owns evaluation.
        """
        if params_allow_native_greedy(sampling_params_list, output_lengths):
            return mlx_greedy_tokens(logits_2d)
        random_eligible = params_allow_native_random(
            sampling_params_list, output_lengths, allow_seed=allow_seed
        )
        if native_rng is not None and random_eligible:
            return cls._native_random_sample(
                logits_2d[..., :vocab_size],
                sampling_params_list,
                native_rng,
            ).token_ids
        rng_available = native_rng is not None
        raise RuntimeError(
            "Deferred sampling requires a native-greedy or native-random "
            f"eligible batch (native RNG available={rng_available}, random-eligible="
            f"{random_eligible}) — gate desync."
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
    def _native_random_tokens(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        native_rng: Sequence[NativeSamplingRow],
    ) -> mx.array:
        """Build a token-only draw for the supplied request RNG rows."""
        return cls._native_random_sample(
            logits_2d, sampling_params_list, native_rng
        ).token_ids

    @classmethod
    def _native_random_sample(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        native_rng: Sequence[NativeSamplingRow],
        *,
        return_processed_logits: bool = False,
    ) -> _NativeSample:
        """Lazy per-row temperature/top-k/top-p/min-p token ids.

        MRv2's draw is keyed by the request's signed seed, the logits row's
        absolute sequence position and the vocabulary token ID. Batch order
        does not enter the RNG. End-to-end tokens still depend on logits
        numerics and the backend used for the draw.
        Greedy rows use zero temperature and break ties by vocabulary ID.
        """
        from vllm_metal.metal import get_ops

        temperatures: list[float] = []
        top_k: list[int] = []
        top_p: list[float] = []
        min_p: list[float] = []
        seeds: list[int] = []
        positions: list[int] = []
        filter_greedy_scores = return_processed_logits and any(
            not is_greedy_temperature(sp) for sp in sampling_params_list
        )
        for sp, row in zip(sampling_params_list, native_rng, strict=True):
            greedy = is_greedy_temperature(sp)
            if not greedy and (row.seed is None or row.position < 0):
                raise RuntimeError(
                    "Native random sampling requires a seed and position"
                )
            seeds.append(0 if row.seed is None else row.seed)
            positions.append(row.position)
            temperatures.append(0.0 if greedy else sp.temperature)
            if greedy and not filter_greedy_scores:
                top_k.append(0)
                top_p.append(1.0)
                min_p.append(0.0)
            else:
                top_k.append(sp.top_k)
                top_p.append(sp.top_p)
                min_p.append(sp.min_p)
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
            values, token_ids = cls._sorted_candidate_logits(
                values / scales[:, None], top_k, top_p, min_p
            )
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        tokens = get_ops().gumbel_sample(
            values,
            mx.array(seeds, dtype=mx.int64),
            mx.array(positions, dtype=mx.int64),
            mx.array(temperatures, dtype=mx.float32),
            token_ids,
        )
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

    def _split_logprob_requests(
        self,
    ) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
        """Split rows into specific-token requests and top-k requests.

        A row that sets ``logprob_token_ids`` counts only as specific-token,
        matching vLLM, which prefers the specific IDs over ``logprobs``.
        """
        token_ids_by_row: dict[int, list[int]] = {}
        for i, sampling_params in enumerate(self.sampling_params_list):
            if sampling_params.logprob_token_ids:
                token_ids_by_row[i] = list(sampling_params.logprob_token_ids)
        topk_requests = [
            (i, sampling_params.logprobs)
            for i, sampling_params in enumerate(self.sampling_params_list)
            if i not in token_ids_by_row and sampling_params.logprobs is not None
        ]
        return token_ids_by_row, topk_requests

    def gather_native_scores(
        self, logits: mx.array, tokens: mx.array, *, logits_mode: bool
    ) -> LogprobsLists:
        """Gather the selected token and each row's requested alternatives."""
        requested, topk_requests = self._split_logprob_requests()
        counts = [0] * len(self.sampling_params_list)
        for row, count in topk_requests:
            counts[row] = count
        return gather_native_logprobs(
            logits,
            tokens,
            counts,
            logits_mode=logits_mode,
            requested_token_ids=requested,
        ).tolists()

    @property
    def mixes_topk_and_specific_logprobs(self) -> bool:
        """Whether rows asking for top-k logprobs share the batch with rows
        asking for specific token IDs.

        Such a batch needs :meth:`gather_mixed_logprobs` after sampling.
        """
        token_ids_by_row, topk_requests = self._split_logprob_requests()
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
        token_ids_by_row, topk_requests = self._split_logprob_requests()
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
        token_ids_by_row, topk_requests = self._split_logprob_requests()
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
                    any(sp.logit_bias for sp in self.sampling_params_list),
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
    native_rng: Sequence[NativeSamplingRow] | None = None,
) -> _SamplingResult:
    """Sample tokens from pre-sliced 2D logits ``(batch_size, vocab)``.

    Chooses native MLX greedy or random sampling for eligible requests.
    Synchronous sampling applies token constraints before penalties, using
    committed histories. Raw scores use the sampler input. Processed scores
    use the logits from the same native draw, in vocabulary order.
    Other requests use the vLLM torch sampler on ``SamplingBatch.SAMPLER_DEVICE``.

    The bridged tensor aliases ``logits_2d``, so a penalized call rewrites the
    caller's array; callers pass logits they do not read again.
    """
    params = batch.sampling_params_list
    native_greedy = batch.can_use_native_greedy(
        allow_constraints=True, allow_penalties=True, allow_logprobs=True
    )
    native_random = (
        not native_greedy
        and native_rng is not None
        and batch.generators_are_seeded()
        and params_allow_native_random(
            params,
            batch.output_lengths,
            allow_seed=True,
            allow_constraints=True,
            allow_penalties=True,
            allow_logprobs=True,
        )
    )
    if native_greedy or native_random:
        constrained = any(map(has_token_constraints, params))
        penalized = not batch.no_penalties
        wants_scores = batch.needs_logprobs
        raw_logits = logits_2d
        if constrained or penalized or native_random or wants_scores:
            raw_logits = raw_logits[..., : batch.vocab_size]
        native_logits: mx.array | None = raw_logits
        if constrained:
            native_logits = apply_native_constraints(
                native_logits, params, batch.output_token_id_lists
            )
        if penalized and native_logits is not None:
            native_logits = apply_native_penalties(
                native_logits,
                params,
                batch.prompt_token_id_lists,
                batch.output_token_id_lists,
            )
        if native_logits is not None:
            mode = sampler.logprobs_mode if wants_scores else None
            processed = mode is not None and mode.startswith("processed_")
            if native_greedy:
                sample = _NativeSample(mlx_greedy_tokens(native_logits), native_logits)
            else:
                assert native_rng is not None
                sample = SamplingBatch._native_random_sample(
                    native_logits,
                    params,
                    native_rng,
                    return_processed_logits=processed,
                )
            tokens = sample.token_ids
            if mode is not None:
                scores = sample.processed_logits if processed else raw_logits
                assert scores is not None
                logprobs = batch.gather_native_scores(
                    scores, tokens, logits_mode=returns_logits(mode)
                )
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
    decode_reqs: list[tuple[str, object]],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    native_rng: Sequence[NativeSamplingRow] | None = None,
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

    sampling_params_list = [state.sampling_params for _, state in decode_reqs]
    prompt_token_ids_list = [
        state.token_ids[: state.prompt_len] for _, state in decode_reqs
    ]
    output_tokens_list = [
        state.token_ids[state.prompt_len :] for _, state in decode_reqs
    ]
    generators = {
        i: state.generator
        for i, (_, state) in enumerate(decode_reqs)
        if state.generator is not None
    }

    batch = SamplingBatch(
        sampling_params_list,
        prompt_token_ids_list,
        output_tokens_list,
        vocab_size=vocab_size,
        generators=generators,
    )
    return sample_from_logits(decode_logits, batch, sampler, native_rng=native_rng)


def sample_prefill_tokens(
    logits: mx.array,
    prefill_reqs: list,
    cu_seqlens: list[int],
    num_decode: int,
    sampler: Sampler,
    *,
    vocab_size: int,
    allow_native_random: bool = False,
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
    native_rng = (
        [
            NativeSamplingRow(pr.native_seed, pr.start_pos + len(pr.token_ids) - 1)
            for pr in final_reqs
        ]
        if allow_native_random
        else None
    )
    result = sample_from_logits(last_logits, batch, sampler, native_rng=native_rng)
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
