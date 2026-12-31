# SPDX-License-Identifier: Apache-2.0
"""
MLX model runner for vLLM's V2 scheduler contract.

Orchestration only: coordinates scheduling, dispatch, and output assembly.
Model-specific behavior belongs in adapters; backend-specific kernels live in
backend modules. Keep this file thin and stable.

Key contracts:
- execute_model()/sample_tokens() handoff remains unchanged.
- Outputs align with scheduler expectations for paged prefill and decode.
"""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, cast

import mlx.core as mx
import torch
from vllm.config import LoRAConfig, VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.tasks import SupportedTask
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    ActiveKVConnector,
    KVConnector,
)
from vllm.v1.worker.gpu.sample.logits_processor.loader import LOGITSPROCS_GROUP

from vllm_metal import envs
from vllm_metal.attention.caches.qsa import QSAMRoPE
from vllm_metal.attention.context import (
    PLE_RESIDENT_HOST_MAX_TOKENS,
    OffsetCache,
    PagedAttentionContext,
    clear_context,
    get_context,
    prepare_grouped,
)
from vllm_metal.attention.impls.mla import MLA_DEFAULT_QK_ROPE_HEAD_DIM
from vllm_metal.attention.impls.mm_prefix import image_block_path
from vllm_metal.attention.impls.ple_batch import next_prefill_chunk
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.attention.runtime.hybrid_plan import HybridRuntimePlan
from vllm_metal.attention.runtime.protocol import PagedAttentionRuntime
from vllm_metal.config import (
    ASYNC_MTP_CHUNK_SCHEDULER,
    INTERLEAVED_NGRAM_SCHEDULER,
    get_config,
)
from vllm_metal.distributed import (
    PipelinedModel,
    PipelineGroup,
    is_non_last_stage,
    pipeline_send,
)
from vllm_metal.metal import get_ops
from vllm_metal.metal.constants import PA_WINDOW_MAX_HEAD_SIZE
from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
from vllm_metal.patches.qwen4_registry import is_qwen4_dflash, is_qwen4_mtp
from vllm_metal.v1.cache_policy import ModelCachePolicy
from vllm_metal.v1.decode_pipeline import (
    PENDING_TOKEN_PLACEHOLDER,
    DecodePipeline,
    DeferredSamplingOutput,
    MetalAsyncModelRunnerOutput,
    PendingBackfillEntry,
    PendingSampleStep,
    PipelineGateDecision,
    PreparedDecodeInput,
    RunnerCapabilities,
    SamplingShape,
    SchedulerStepShape,
)
from vllm_metal.v1.diffusion import DiffusionGemmaRuntime, validate_diffusion_model
from vllm_metal.v1.draft_model_proposer import (
    DraftDims,
    DraftModelProposer,
    resolve_draft_dims,
)
from vllm_metal.v1.gemma4_mtp import (
    Gemma4MTPAssistantRuntime,
    Gemma4MTPAssistantSource,
)
from vllm_metal.v1.lora import EncoderLoRATarget, MetalLoRARuntime
from vllm_metal.v1.mm import EncoderCache
from vllm_metal.v1.mm.paged_forward import MMBidiState, run_paged_forward
from vllm_metal.v1.model_adapter import (
    DefaultModelAdapter,
    ModelAdapter,
    MultimodalRuntimeAdapter,
    TargetModelForwardOutput,
)
from vllm_metal.v1.model_lifecycle import ModelLifecycle
from vllm_metal.v1.pooling.contract import (
    DecoderPoolingBackend,
    DecoderPoolingBatch,
    DecoderPoolingSpan,
    EncoderPoolingBackend,
    ExecutablePoolingBackend,
)
from vllm_metal.v1.pooling.validation import validate_pooling_request
from vllm_metal.v1.prompt_logprobs import (
    PromptLogprobsTracker,
    prompt_logprobs_window,
)
from vllm_metal.v1.proposer import (
    Gemma4MTPProposer,
    MetalProposer,
    PendingDraftIds,
    ProposeContext,
)
from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer
from vllm_metal.v1.qwen4_replay import (
    AlignedReplayState,
    forward_prompt_parts,
    forward_qwen4_replay,
    independent_greedy_tails,
)
from vllm_metal.v1.qwen_mtp_proposer import (
    QwenMTPProposer,
    is_qwen_mtp,
)
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    _SamplingResult,
    announce_sample_failure,
    broadcast_sampled_tokens,
    create_request_generator,
    native_sampling_key,
    sample_decode_tokens,
    sample_from_logits,
    sample_prefill_tokens,
)
from vllm_metal.v1.sampling_policy import (
    is_greedy_temperature,
    needs_sample_logprobs,
    params_allow_native_greedy,
    params_allow_native_random,
    returns_logits,
    uses_processed_scores,
)
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
    bind_async_pairs,
    can_bind_async_pairs,
    committed_greedy_ids,
    greedy_pair_lengths,
    resolve_async_drafts,
)
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier

if TYPE_CHECKING:
    from vllm_metal.distributed.tensor_parallel import TensorParallelGroup
    from vllm_metal.moe_offload import ExpertStore
    from vllm_metal.patches.aux_hidden_states import AuxHiddenStateCapture
    from vllm_metal.v1.kv_offload.connector import MetalOffloadingConnector

logger = init_logger(__name__)

# Long, per-request prefills can spend seconds in MLX submission.
_ASYNC_NGRAM_MIN_DEFERRED_PREFILL_TOKENS = 4096
_MIN_DEFERRED_INTERLEAVED_CHUNK = 512


SchedulerMemoryReportingMode: TypeAlias = Literal[
    "stt_nominal",
    "paged_attention_layout_budget",
    "pooling_no_kv",
]


def _lora_id_from_request_data(new_req: NewRequestData) -> int | None:
    """Pull the int LoRA ID off a `NewRequestData` record."""
    if new_req.lora_request is None:
        return None
    return int(new_req.lora_request.lora_int_id)


def _build_kv_connector_driver(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig | None, kv_caches: Any
) -> ActiveKVConnector:
    """MRv2's connector driver, without an output copy stream.

    Only KV checksums read the stream, and vLLM refuses KV checksums off CUDA,
    ROCm and XPU.
    """
    return ActiveKVConnector(vllm_config, kv_cache_config, kv_caches, None)


@dataclass
class RequestState:
    """State for an ongoing request with KV cache."""

    token_ids: list[int]
    # Length of the original prompt (prefix) within `token_ids`.
    # vLLM applies repetition penalties to both prompt+output tokens, but applies
    # presence/frequency penalties only to generated (output) tokens.
    prompt_len: int
    sampling_params: SamplingParams  # Sampling parameters for this request
    pooling_params: PoolingParams | None = None
    generator: torch.Generator | None = None
    generated_tokens: int = 0
    block_ids: list[list[int]] = field(
        default_factory=list
    )  # Scheduler-assigned paged KV blocks
    lora_id: int | None = None
    # Decode reconstructs M-RoPE positions as
    # ``len(token_ids) - 1 + mrope_position_delta``; ``None`` for text-only.
    mrope_position_delta: int | None = None
    # Scheduler-reconciled prefix-cache-hit boundary (the same value used to
    # resume the target's own paged prefill, see `_admit_request`).
    # DraftModelProposer reuses this as the draft cache's ingest
    # boundary instead of self-tracking it, so a cache hit shared across
    # requests skips re-ingest for the draft's KV too (#482).
    num_computed_tokens: int = 0
    qsa_mrope: QSAMRoPE | None = None
    # First-position evidence for optional Qwen4 completed-output reuse.
    copy_hits: int = 0
    copy_misses: int = 0
    page_revisions: tuple | None = None
    draft_prefix_hashes: tuple[int, tuple[bytes, ...]] | None = None


class PrefillRequest(NamedTuple):
    """Packed prefill request passed to ``_start_paged_forward``."""

    req_id: str
    token_ids: list[int]  # suffix slice forwarded through the model
    sampling_params: SamplingParams
    block_ids: list[list[int]]
    generator: torch.Generator | None
    prompt_len: int | None  # full prompt length (None for intermediate chunks)
    start_pos: int  # RoPE / slot offset (0 = fresh, >0 = continuation)
    full_prompt_token_ids: list[int] | None  # full prompt for sampling metadata
    lora_id: int | None = None  # None = no LoRA adapter for this request
    pooling_params: PoolingParams | None = None


@dataclass
class _PendingPrefillEntry:
    """Paged prefill work plus the metadata needed for post-processing."""

    output_idx: int
    prefill: PrefillRequest
    result_mode: Literal["intermediate", "final"]


@dataclass
class _ExecutionBatch:
    """Typed accumulator for one ``execute_model()`` call."""

    req_ids: list[str] = field(default_factory=list)
    req_id_to_index: dict[str, int] = field(default_factory=dict)
    sampled_tokens: list[list[int]] = field(default_factory=list)
    sample_logprobs: list[LogprobsLists | None] = field(default_factory=list)
    pooler_outputs: list[torch.Tensor | None] = field(default_factory=list)
    paged_prefill_entries: list[_PendingPrefillEntry] = field(default_factory=list)
    paged_decode_reqs: list[tuple[str, RequestState]] = field(default_factory=list)
    # Outstanding async anchors that have already exhausted the output budget.
    completed_async: set[str] = field(default_factory=set)
    # Completed prompt-logprobs tensors, delivered on the step that finishes
    # each requesting prompt (the vLLM v1 ``prompt_logprobs_dict`` contract).
    prompt_logprobs_dict: dict[str, LogprobsTensors] = field(default_factory=dict)

    # Async slots are reservations. Report actual proposals and verification
    # widths in output order, which can differ from proposal and schedule order.
    draft_counts: dict[str, tuple[int, int]] | None = None

    def add_output(
        self,
        req_id: str,
        token_ids: list[int],
        logprobs: LogprobsLists | None = None,
        pooler_output: torch.Tensor | None = None,
    ) -> int:
        """Append one output slot and return its index."""
        self.req_ids.append(req_id)
        output_idx = len(self.req_ids) - 1
        self.req_id_to_index[req_id] = output_idx
        self.sampled_tokens.append(token_ids)
        self.sample_logprobs.append(logprobs)
        self.pooler_outputs.append(pooler_output)
        return output_idx

    def set_output(
        self,
        output_idx: int,
        token_ids: list[int],
        logprobs: LogprobsLists | None = None,
        pooler_output: torch.Tensor | None = None,
    ) -> None:
        """Set tokens and logprobs for an existing output slot."""
        self.sampled_tokens[output_idx] = token_ids
        self.sample_logprobs[output_idx] = logprobs
        self.pooler_outputs[output_idx] = pooler_output

    def merged_logprobs(self) -> LogprobsLists | None:
        """Merge per-output-slot logprobs for ``ModelRunnerOutput``."""
        return SamplingBatch.merge_logprobs_rows(
            self.sample_logprobs, self.sampled_tokens
        )

    def has_paged_work(self) -> bool:
        """Return whether this step has any paged execution work."""
        return bool(self.paged_prefill_entries or self.paged_decode_reqs)

    def to_model_runner_output(self) -> ModelRunnerOutput:
        """Build ``ModelRunnerOutput`` from this completed batch."""
        drafted = verified = None
        if self.draft_counts:
            drafted, verified = [], []
            for req_id in self.req_ids:
                proposed, used = self.draft_counts.get(req_id, (0, 0))
                drafted.append(proposed)
                verified.append(used)
        return ModelRunnerOutput(
            req_ids=self.req_ids,
            num_drafted_tokens_per_req=drafted,
            num_verified_tokens_per_req=verified,
            sampled_token_ids=self.sampled_tokens,
            logprobs=self.merged_logprobs(),
            prompt_logprobs_dict=dict(self.prompt_logprobs_dict),
            pooler_output=self.pooler_outputs,
        )

    def decoder_pooling_batch(
        self,
        cu_seqlens: list[int],
        num_decode_segments: int,
    ) -> DecoderPoolingBatch:
        """Build decoder pooling spans for this step."""
        spans: list[DecoderPoolingSpan] = []
        for index, entry in enumerate(self.paged_prefill_entries):
            pooling_params = entry.prefill.pooling_params
            if pooling_params is None:
                raise RuntimeError(
                    "Paged pooling batch contained a non-pooling prefill request."
                )
            start = cu_seqlens[num_decode_segments + index]
            end = cu_seqlens[num_decode_segments + index + 1]
            spans.append(
                DecoderPoolingSpan(
                    start_row=start,
                    num_tokens=end - start,
                    is_complete=entry.result_mode != "intermediate",
                    pooling_params=pooling_params,
                )
            )
        return DecoderPoolingBatch(tuple(spans))


class _PagedLogitsLayout(NamedTuple):
    """How the head projects this step's packed rows.

    ``indices`` is None when every packed row gets projected: unsupported
    models and steps with nothing to drop both keep the model's own
    ``__call__``. ``cu_seqlens`` always describes the resulting logits.
    """

    indices: mx.array | None
    cu_seqlens: list[int]


def text_path_selective_logits_allowed(is_vlm: bool, adapter: Any | None) -> bool:
    """Whether the split backbone/head path may serve this model's text batches.

    Text-only models always qualify.  A VLM qualifies only when its adapter
    declares ``text_path_selective_logits_ok``: its text batches run the
    plain text path on the very object ``runner.model`` refers to, so the
    bit-exactness probe in ``supports_selective_logits`` applies.  The mm
    forward selects rows only when the adapter also provides
    ``call_lm_hidden_states``.
    """
    if not is_vlm:
        return True
    return bool(getattr(adapter, "text_path_selective_logits_ok", False))


class _PagedForwardState(NamedTuple):
    """State stashed by ``_start_paged_forward`` for ``_sample_paged_batch``."""

    batch: _ExecutionBatch
    prefill_reqs: list[PrefillRequest]
    decode_reqs: list[tuple[str, RequestState]]
    scheduler_output: SchedulerOutput
    logits: mx.array | None
    target_hidden_states: mx.array | None
    cu_seqlens: list[int]
    decode_segments: tuple[PagedDecodeSegment, ...]
    num_decode_tokens: int
    # Boundaries in ``logits``; equals ``cu_seqlens`` unless the forward
    # projected only the sampled rows.
    logits_cu_seqlens: list[int]
    # ``{req_id: mrope_position_delta}`` from paged mm prefill;
    # ``_sample_paged_batch`` stashes each onto ``RequestState``.
    mm_prefill_deltas: dict[str, int]
    pooling_hidden_states: mx.array | None = None
    target_aux_hidden_states: tuple[mx.array, ...] = ()
    # Every prefill row is an intermediate chunk and no decode rows exist:
    # the step samples nothing, regardless of whether the projection-free
    # forward was available (skip-sampling is decoupled from skip-projection
    # so unsupported models cannot advance seeded RNG on a discarded token).
    intermediate_only: bool = False
    # Singleton [accepted count, correction or bonus], or packed pairs
    # of native target decisions (greedy or position-keyed sampling).
    greedy_verification: mx.array | None = None
    # The decode graph owns KV and recurrent writes on the same stream.
    state_submitted: bool = False

    def with_prompt_suffix(self, *parts: "_PagedForwardState") -> "_PagedForwardState":
        """Join independent forwards in scheduler order with one concat per tensor."""
        assert self.logits is not None
        assert not self.target_aux_hidden_states
        prompts = self.prefill_reqs.copy()
        boundaries = self.cu_seqlens.copy()
        bounds = self.logits_cu_seqlens.copy()
        logits = [self.logits]
        hidden = (
            [] if self.target_hidden_states is None else [self.target_hidden_states]
        )
        for part in parts:
            assert not part.target_aux_hidden_states and not part.decode_reqs
            prompts.extend(part.prefill_reqs)
            offset = boundaries[-1]
            boundaries.extend(offset + n for n in part.cu_seqlens[1:])
            if part.logits is None:
                assert part.intermediate_only
                bounds.extend([bounds[-1]] * len(part.prefill_reqs))
            else:
                logits.append(part.logits)
                base = bounds[-1]
                bounds.extend(base + n for n in part.logits_cu_seqlens[1:])
            if hidden:
                assert part.target_hidden_states is not None
                hidden.append(part.target_hidden_states)
            else:
                assert part.target_hidden_states is None
        return self._replace(
            prefill_reqs=prompts,
            logits=logits[0] if len(logits) == 1 else mx.concatenate(logits, axis=-2),
            target_hidden_states=mx.concatenate(hidden, axis=-2) if hidden else None,
            cu_seqlens=boundaries,
            logits_cu_seqlens=bounds,
        )


class MetalModelRunner:
    """Model runner for MLX-based inference on Metal.

    Implements the vLLM model runner interface for Apple Silicon.
    """

    # Class-level defaults so stub runners built via __new__ are safe on
    # paths that check connector state.
    _kv_connector_driver: KVConnector | None = None
    kv_residency: tuple[int, int] | None = None
    _archive_connector: "MetalOffloadingConnector | None" = None
    _kv_step_finished_req_ids: set[str] | None = None
    _block_updates_applied_to: SchedulerOutput | None = None
    ple_mapped_bytes: int = 0
    _expert_store: "ExpertStore | None" = None
    _pending_draft_sample: DeferredSamplingOutput | None = None
    _next_pair_schedule: SchedulerOutput | None = None
    _device_pairs: PendingDraftIds | None = None
    _held_roots: list[mx.array] | None = None
    _pending_draft_forward: Callable[[], None] | None = None

    def __init__(self, vllm_config: VllmConfig):
        """Initialize model runner.

        Args:
            vllm_config: vLLM configuration
        """
        if vllm_config.model_config.logits_processors or entry_points(
            group=LOGITSPROCS_GROUP
        ):
            raise NotImplementedError(
                "vllm-metal does not support custom logits processors."
            )

        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.scheduler_config = vllm_config.scheduler_config
        self.use_async_scheduling = bool(self.scheduler_config.async_scheduling)
        self.metal_config = get_config()
        self._native_sampling_enabled = envs.VLLM_METAL_NATIVE_SAMPLING
        self._native_sampling_step = 0
        self._model_adapter: ModelAdapter = DefaultModelAdapter()
        self._cache_policy = ModelCachePolicy(self, self._model_adapter)
        self._model_lifecycle = ModelLifecycle(self, self._model_adapter)
        self._lora = MetalLoRARuntime()
        self._spec_decode_controller = SpeculativeDecodeController(
            vllm_config.speculative_config,
            engine_seed=getattr(self.model_config, "seed", 0),
            max_num_seqs=self.scheduler_config.max_num_seqs,
            use_async_scheduling=self.use_async_scheduling,
        )

        self.model: Any = None
        self.model_args: dict[str, Any] = {}
        self._is_vlm: bool = False  # Will be set during model loading
        self._is_pooling: bool = (
            getattr(self.model_config, "runner_type", None) == "pooling"
        )
        self._pooling_backend: ExecutablePoolingBackend | None = None
        self._multimodal_adapter: MultimodalRuntimeAdapter | None = None
        self._supports_mm_inputs: bool = self.model_config.supports_multimodal_inputs
        self._gemma4_mtp_assistant: Gemma4MTPAssistantRuntime | None = None
        self._drafter: MetalProposer | None = None
        # Block-diffusion LMs run their own step protocol (v1/diffusion.py).
        self._diffusion: DiffusionGemmaRuntime | None = (
            DiffusionGemmaRuntime(self)
            if getattr(self.model_config, "is_diffusion", False)
            else None
        )
        self._aux_capture: AuxHiddenStateCapture | None = None
        # Cache planning needs the draft shape before weights load.
        # The paged cache binds after planning.
        self._draft_dims: DraftDims | None = None
        spec = vllm_config.speculative_config
        if spec is not None and spec.method == "draft_model":
            self._draft_dims = resolve_draft_dims(spec, vllm_config.parallel_config)
        self.encoder_cache: EncoderCache | None = None

        # Request state cache for incremental decoding
        self._request_states: dict[str, RequestState] = {}
        self._awaiting_readmission: set[str] = set()

        # Image-block state; lives outside RequestState because a
        # one-step prefill has no RequestState during its forward.
        self._mm_bidi_states: dict[str, MMBidiState] = {}

        # vLLM Sampler for token sampling with temperature, top_k, top_p support.
        # It takes the configured logprobs mode, as vLLM's GPU runner does.
        self._sampler = Sampler(logprobs_mode=self.model_config.logprobs_mode)

        self._draft_token_ids: DraftTokenIds | PendingDraftIds | None = None
        # KV connector driver, built by register_kv_connector_caches.
        self._kv_connector_driver: KVConnector | None = None
        # KV connector step, open across the execute_model / sample_tokens
        # split (see _kv_connector_start_step). Not None while a step is open.
        self._kv_step_finished_req_ids: set[str] | None = None

        # Paged attention state (set by worker during cache initialization)
        self._paged_attention_runtime: PagedAttentionRuntime | None = None
        self._paged_block_size: int = 0
        self._paged_scheduler_group_indices: tuple[int, ...] = ()
        self._paged_group_block_sizes: tuple[int, ...] = ()
        self._paged_state_group_indices: tuple[int, ...] = ()
        self._paged_request_seq_lens: dict[str, int] = {}  # req_id → seq_len
        # req_id → per-mamba-group scheduler block ids; keys GDN state slabs
        # for hybrid models (empty for runtimes without state groups).  Not a
        # RequestState field: align populate needs these before the forward,
        # and a single-chunk request's RequestState exists only after it —
        # this dict spans admission through completion for every shape.
        self._state_block_ids_by_req: dict[str, list[list[int]]] = {}
        self.kv_cache_dtype: mx.Dtype | None = None

        # Layer counts derived from the model config by ModelLifecycle after
        # load (declared here so the type is fixed; apply_pipeline_split resets
        # both to this stage's local slice under pipeline parallelism).
        self.num_layers: int = 0
        self.num_kv_cache_layers: int = 0

        # Per-layer KV cache shapes (None = uniform across layers)
        self.kv_heads_per_layer: list[int] | None = None
        self.head_dim_per_layer: list[int] | None = None
        # Per-layer attention metadata (None = enforcement disabled)
        self.sliding_window_per_layer: list[int] | None = None

        # Async forward state: stashed by execute_model, consumed by
        # sample_tokens (mirrors upstream's execute_model_state pattern).
        self._execute_model_state: _PagedForwardState | None = None
        # What a failed sample_tokens call raised (type and message); the next
        # execute_model raises on it.
        self._sample_failure: str | None = None

        # Resolved in load_model by probing the output head; False until then so
        # a partially initialized runner keeps full logits.
        self._selective_logits_supported: bool = False

        # Pipeline-parallel group (set by the worker when pipeline_parallel_size
        # > 1). None means single-stage: the forward and sampling paths run
        # exactly as before, with no cross-stage send/recv.
        self.pp: PipelineGroup | None = None
        self.tp: TensorParallelGroup | None = None
        # PP-aware forward wrapper for this stage, built in apply_pipeline_split
        # when pp.size > 1; stays None on the single-stage path.
        self._pp_model: PipelinedModel | None = None

        # Structured-output bitmask applier for the paged path.
        self._structured_output_applier = MetalStructuredOutputApplier(
            mask_stride=vllm_config.num_speculative_tokens
            + (0 if self.model_config.is_diffusion else 1)
        )

        # Per-request prompt-logprobs accumulation across prefill chunks
        # (populated only for requests whose SamplingParams ask for it).
        self._prompt_logprobs_tracker = PromptLogprobsTracker()

        # Defer the sampling sync so the next graph build overlaps the forward.
        self._decode_pipeline = DecodePipeline(
            build_output=_ExecutionBatch.to_model_runner_output,
            validate=self._validate_scheduled_outputs,
        )

        # YOCO layer->cache mapping, replaced by _install_yoco_cache_mapping
        # during model load.  Declared here so readers can treat it as always
        # present: it is consulted on the KV-sizing path, which runs for every
        # model, not only the YOCO ones that install a real mapping.
        self._yoco_cache_mapping: tuple[int, dict[int, int]] | None = None
        # Resolved by ModelLifecycle at load; None for non-hybrid models.
        self.hybrid_runtime_plan: HybridRuntimePlan | None = None

        # Whether the adapter can run projection-free intermediate forwards
        # for the loaded model; resolved once in load_model().
        self._intermediate_forward_supported = False

    @property
    def is_mla(self) -> bool:
        """Whether the model uses Multi-head Latent Attention (MLA).

        MLA models (GLM/DeepSeek lineage) have no q_proj/k_proj/v_proj and
        cannot use the standard Metal kernel. Worker uses this to select the
        appropriate paged attention backend for PR2.
        """
        # mlx-vlm's mistral3 config declares kv_lora_rank=None for non-MLA text.
        return self.model_args.get("kv_lora_rank") is not None

    @property
    def is_hybrid(self) -> bool:
        """Whether the model mixes attention layers with recurrent state layers."""
        return self.model_config.is_hybrid

    @property
    def merge_verify_windows(self) -> bool:
        """Whether spec-verify windows stay one cu_seqlens segment.

        Non-hybrid models opt into window mode with
        VLLM_METAL_SPEC_VERIFY_WINDOW; unsupported shapes keep the expanded
        per-token layout. Hybrid GDN speculation requires one segment per
        request for state rollback, so an unsupported window layout must
        fail instead. The head bound uses the resolved per-layer maximum,
        since every layer shares the same verify layout.
        """
        mismatch = self._verify_window_mismatch()
        if (
            mismatch is not None
            and self.is_hybrid
            and self.vllm_config.speculative_config is not None
        ):
            raise NotImplementedError(
                "Speculative decoding on hybrid models requires the GDN "
                f"window layout: {mismatch}. The expanded per-token layout "
                "cannot preserve per-request recurrent state."
            )
        return mismatch is None

    def _verify_window_mismatch(self) -> str | None:
        """Why spec-verify windows stay expanded, or ``None`` when they merge."""
        if self.is_hybrid and self.vllm_config.speculative_config is not None:
            # Hybrid GDN speculative verification REQUIRES the window layout:
            # the GDN state scan needs one segment per request (the expanded
            # layout splits a verify window into per-row segments, so request
            # boundaries — and with them the per-request state slots — are
            # unrecoverable from cu_seqlens). The forced window mode is a
            # GDN-family capability: the other hybrid state families have no
            # span staging, and the head bound below applies to the forced
            # mode just as it does to the opt-in one. The opt-in stays for
            # non-hybrid models.
            family = (
                self.hybrid_runtime_plan.family.label
                if self.hybrid_runtime_plan is not None
                else None
            )
            if family != "gdn":
                return (
                    "window mode does not support non-GDN hybrid state "
                    f"families (this target is {family!r})"
                )
        else:
            if not envs.VLLM_METAL_SPEC_VERIFY_WINDOW:
                return "VLLM_METAL_SPEC_VERIFY_WINDOW is off"
            if self.is_mla:
                return "window mode does not support MLA models"
            if self.is_hybrid:
                return "window mode does not support hybrid models"
        head_dims = self.head_dim_per_layer
        max_head_dim = (
            max(head_dims) if head_dims else self.model_config.get_head_size()
        )
        if max_head_dim > PA_WINDOW_MAX_HEAD_SIZE:
            return (
                f"head size {max_head_dim} exceeds the window mode's "
                f"{PA_WINDOW_MAX_HEAD_SIZE}"
            )
        return None

    @property
    def _forward_model(self) -> Any:
        """The model object to use for forward passes.

        For VLMs loaded via mlx-vlm, the top-level ``Model.__call__`` requires
        ``pixel_values`` and ``mask`` arguments that are absent in text-only
        requests.  Routing through ``model.language_model`` bypasses the vision
        encoder and uses the standard ``(input_ids, cache=...)`` signature.

        NOTE: scheduled multimodal encoder inputs fail fast until the runner
        wires decomposed encode → feature-fusion → forward execution.
        """
        if self._is_vlm:
            if self._multimodal_adapter is not None:
                return self._multimodal_adapter.text_model()
            return self._model_adapter.text_model(self.model)
        return self.model

    @property
    def mla_latent_dim(self) -> int:
        """Combined latent dimension for MLA cache: kv_lora_rank + qk_rope_head_dim.

        Only valid when is_mla is True. Derived directly from model_args so
        callers do not depend on resolved runtime head_dim overrides.
        """
        if not self.is_mla:
            raise AttributeError("mla_latent_dim is only valid for MLA models")
        return int(self.model_args["kv_lora_rank"]) + int(
            self.model_args.get("qk_rope_head_dim", MLA_DEFAULT_QK_ROPE_HEAD_DIM)
        )

    def validate_paged_attention_support(self) -> None:
        """Validate that the loaded model can run on the paged-attention path."""
        self._cache_policy.validate_paged_attention_support()

    def scheduler_memory_reporting_mode(self) -> SchedulerMemoryReportingMode:
        """Return which scheduler memory-reporting mode worker should use.

        Worker delegates this decision to the runner so STT-specific policy is
        not open-coded in `worker.py`.
        """
        return self._cache_policy.scheduler_memory_reporting_mode()

    def supported_worker_tasks(self) -> tuple[SupportedTask, ...]:
        """Return worker task capabilities for the loaded model."""
        if self._is_pooling:
            pooling_backend = self._pooling_backend
            if pooling_backend is None:
                return ()
            if (
                pooling_backend.capabilities.requires_paged_attention
                and self._paged_attention_runtime is None
            ):
                return ()
            return pooling_backend.supported_tasks()
        return ("generate",)

    def _uses_encoder_pooling_backend(self) -> bool:
        return (
            self._pooling_backend is not None
            and self._pooling_backend.capabilities.execution_kind == "encoder"
        )

    def _has_paged_pooling_work(
        self,
        prefill_reqs: list[PrefillRequest],
        decode_reqs: list[tuple[str, RequestState]],
    ) -> bool:
        pooling_prefills = [pr for pr in prefill_reqs if pr.pooling_params is not None]
        has_pooling_work = bool(pooling_prefills)
        if has_pooling_work and (
            len(pooling_prefills) != len(prefill_reqs) or decode_reqs
        ):
            raise NotImplementedError(
                "Metal pooling batches cannot mix pooling requests with "
                "generation prefill/decode requests."
            )
        return has_pooling_work

    def load_model(self) -> None:
        """Load the configured model and derive runtime metadata."""
        self._model_lifecycle.load()
        if self._uses_encoder_pooling_backend():
            return
        if self._diffusion is not None:
            validate_diffusion_model(self.model)
        # Prune non-owned layers adjacent to the (lazy) load, before LoRA setup or
        # cache profiling materialize weights. No-op on the single-stage path.
        if self.pp is not None:
            self.apply_pipeline_split(self.pp)
        # Wraps modules in place, so it runs after the split prunes
        # non-owned layers (load -> split -> install; ordering test pins it).
        self._model_lifecycle.install_decode_dispatch()
        # Resolve the intermediate-forward capability once; unsupported
        # models keep the full-logits forward on every step.
        self._intermediate_forward_supported = (
            self._model_adapter.supports_intermediate_forward(self._forward_model)
        )
        text_config = getattr(self.model_config.hf_config, "get_text_config", None)
        max_position_embeddings = None
        if callable(text_config):
            cfg = text_config()
            max_position_embeddings = getattr(cfg, "max_position_embeddings", None)
        lora_config = self.vllm_config.lora_config
        self._lora.setup(
            model=self._forward_model,
            lora_config=lora_config,
            is_stt=False,
            speculative_decode_enabled=self.vllm_config.speculative_config is not None,
            max_num_seqs=self.scheduler_config.max_num_seqs,
            max_num_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            max_position_embeddings=max_position_embeddings,
            encoder=self._lora_encoder_target(lora_config),
            weights_mapper=getattr(
                self._multimodal_adapter, "lora_weights_mapper", None
            ),
        )
        # Probed here because it runs an isolated one-token forward, which is
        # only safe before a paged context is installed. PP takes another
        # forward branch that never requests selection.
        self._selective_logits_supported = (
            self.pp is None
            and text_path_selective_logits_allowed(
                self._is_vlm, self._multimodal_adapter
            )
            and not self._lora.enabled
            and self._model_adapter.supports_selective_logits(self._forward_model)
        )
        if self._is_pooling:
            self._model_lifecycle.install_pooling_backend()

        spec = self.vllm_config.speculative_config
        if is_qwen4_dflash(spec):
            from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

            self._drafter = Qwen4DFlashProposer.build(self)
        elif is_qwen4_mtp(spec):
            self._drafter = Qwen4MTPProposer.build(self)
        elif is_qwen_mtp(spec):
            self._drafter = QwenMTPProposer.build(self)
        elif spec is not None and spec.method in ("dflash", "dspark"):
            from vllm_metal.v1.dflash_proposer import DFlashProposer
            from vllm_metal.v1.dspark_proposer import DSparkProposer

            # Load before memory profiling so draft weights count against the
            # same device budget. Cache views bind after scheduler planning.
            proposer = DFlashProposer if spec.method == "dflash" else DSparkProposer
            self._drafter = proposer.build(self)
            self._aux_capture = self._drafter.target_capture(self._forward_model)
        elif spec is not None and spec.method == "draft_model":
            self._drafter = DraftModelProposer.build(
                speculative_config=spec,
                parallel_config=self.vllm_config.parallel_config,
                controller=self._spec_decode_controller,
                model_adapter=self._model_adapter,
                max_model_len=spec.draft_model_config.max_model_len,
                max_num_seqs=self.scheduler_config.max_num_seqs,
                block_size=self.cache_config.block_size,
                allow_deferred_zero_k_ingest=(
                    not self.vllm_config.cache_config.enable_prefix_caching
                ),
            )

    def _lora_encoder_target(
        self, lora_config: LoRAConfig | None
    ) -> EncoderLoRATarget | None:
        """Resolve the encoder for tower/connector LoRA, as upstream's
        ``LoRAModelManager._maybe_init_mm`` gates it."""
        if lora_config is None:
            return None
        adapter = self._multimodal_adapter
        if adapter is None:
            # Metal serves this model without its vision encoder: a text
            # model, a VLM forced text-only (``multimodal_config`` cleared, so
            # ``is_multimodal_model`` is false) or a language-model-only load.
            if lora_config.enable_tower_connector_lora:
                logger.warning(
                    "`enable_tower_connector_lora` has no effect: %s is served "
                    "without a vision encoder on Metal, so LoRA applies to the "
                    "language model only.",
                    self.model_config.model,
                )
            return None
        target = getattr(adapter, "lora_encoder_target", None)
        if not lora_config.enable_tower_connector_lora:
            if target is not None:
                logger.info(
                    "%s supports adding LoRA to the tower modules. If needed, "
                    "please set `enable_tower_connector_lora=True`.",
                    self.model_config.model,
                )
            return None
        if target is None:
            logger.warning(
                "LoRA with tower connector is enabled, but the model %s "
                "does not support it on Metal. This will be ignored.",
                self.model_config.model,
            )
            return None
        logger.warning(
            "LoRA for the tower and connector of multimodal models is "
            "experimental and may contain bugs. Please report any related issues on "
            "GitHub if you encounter them."
        )
        return target()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self._lora.add_adapter(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self._lora.remove_adapter(lora_id)

    def pin_lora(self, lora_id: int) -> bool:
        return self._lora.pin_adapter(lora_id)

    def list_loras(self) -> set[int]:
        return self._lora.list_adapters()

    def _paged_lora_routing(
        self,
        decode_reqs: list[tuple[str, RequestState]],
        prefill_pack: list[PrefillRequest],
    ) -> list[tuple[int | None, int]]:
        entries: list[tuple[int | None, int]] = []
        for _, state in decode_reqs:
            entries.append((state.lora_id, 1))
        for pr in prefill_pack:
            entries.append((pr.lora_id, len(pr.token_ids)))
        return entries

    def apply_pipeline_split(self, pp: PipelineGroup) -> None:
        """Slice the loaded model to this pipeline stage and fix layer counts.

        Runs inside ``load_model`` right after the (lazy) weight load, before LoRA
        setup and cache profiling, so the stage's non-owned layers are pruned
        before anything materializes them.
        Delegates the in-place backbone slice to the adapter, then resets the
        runner's layer accounting to the LOCAL slice so per-layer offset caches
        (``_start_paged_forward``) and the KV-cache spec size only this stage's
        layers — not the full model.

        Only the validated path (uniform SDPA attention, e.g. Qwen3) is supported under
        pipeline parallelism: fail loud on YOCO / hybrid / MLA models whose
        KV-cache layer accounting does not map cleanly onto a contiguous layer
        slice yet.
        """
        if pp.size == 1:
            return

        unsupported = (
            self._yoco_cache_mapping is not None
            or self.is_hybrid
            or self.is_mla
            or self._is_pooling
            or self._is_vlm
        )
        if unsupported:
            raise NotImplementedError(
                "Pipeline parallelism on Metal is validated only for uniform-"
                "attention generation on the paged path (e.g. Qwen3 with "
                "paged attention); YOCO / hybrid / MLA / "
                "pooling / VLM (multimodal) configs are not "
                "supported under PP yet."
            )

        self._model_adapter.apply_pipeline_split(self.model, pp)
        # Mirror the sliced backbone's local layer count onto the runner so
        # offset_caches and KV-cache sizing cover only this stage's layers.
        local_num_layers = len(self._forward_model.model.layers)
        self.num_layers = local_num_layers
        self.num_kv_cache_layers = local_num_layers

        # Install the PP-aware forward wrapper for this stage. It owns the stage
        # forward (recv -> local layers -> final norm + head on the last stage);
        # the runner owns the downstream send (see the PP branch in the forward).
        self._pp_model = PipelinedModel(self._forward_model, pp)

    def _plain_decode_runtime(self, count: int) -> HybridPagedAttentionRuntime | None:
        """Allow same-stream state handoff only with a fenced cache reader."""
        runtime = self._paged_attention_runtime
        if (
            count > 1
            and self._decode_pipeline.step_eligible
            and isinstance(runtime, HybridPagedAttentionRuntime)
            and self.hybrid_runtime_plan is not None
            and self.hybrid_runtime_plan.qsa_indexer is not None
            and self.vllm_config.speculative_config is None
            and (self.tp is None or self.tp.size == 1)
            and (
                not has_kv_transfer_group()
                or (
                    self._archive_connector is not None
                    and get_kv_transfer_group() is self._archive_connector
                )
            )
        ):
            return runtime
        return None

    def _submit_paged_forward_outputs(
        self,
        *outputs: mx.array,
    ) -> None:
        """Submit caller outputs first, then runtime-owned side effects."""
        eval_outputs = list(outputs)
        runtime = self._paged_attention_runtime
        if runtime is not None:
            runtime.extend_forward_eval_outputs(eval_outputs)
        if self.tp is not None and self.tp.size > 1:
            # Drain native collectives and local cache writes on both ranks
            # before sending the sampling payload on the same JACCL group.
            mx.eval(*eval_outputs)
        else:
            mx.async_eval(*eval_outputs)

    def _extract_logits(self, model_output: Any) -> mx.array:
        """Extract logits from model output.

        Handles both mlx-lm (returns array directly) and mlx-vlm
        (returns LanguageModelOutput with .logits attribute).

        Args:
            model_output: Output from model forward pass

        Returns:
            Logits array
        """
        return self._model_adapter.extract_logits(model_output)

    def _target_forward(
        self,
        input_ids: mx.array,
        *,
        cache: Any | None = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
    ) -> TargetModelForwardOutput:
        capture: dict[str, Any] = (
            {"aux_capture": self._aux_capture} if self._aux_capture is not None else {}
        )
        return self._model_adapter.target_forward(
            self._forward_model,
            input_ids,
            cache=cache,
            collect_hidden_states=collect_hidden_states,
            logits_indices=logits_indices,
            **capture,
        )

    def _can_limit_qwen4_final_rows(
        self,
        ctx: PagedAttentionContext,
        prefill_reqs: list[PrefillRequest],
        decode_reqs: list[tuple[str, RequestState]],
        collect_target_hidden_states: bool,
    ) -> bool:
        """Check for a sole terminal tile after the logits layout selects its row."""
        return (
            not decode_reqs
            and len(prefill_reqs) == 1
            and prefill_reqs[0].prompt_len is not None
            and ctx.cu_seqlens == [0, 8192]
            and not ctx.all_rows_consumed
            and ctx.segment_positions is None
            and not collect_target_hidden_states
            and self._aux_capture is None
            and self.hybrid_runtime_plan is not None
            and self.hybrid_runtime_plan.qsa_indexer is not None
            and self.vllm_config.speculative_config is None
            and self.vllm_config.lora_config is None
            and not self.vllm_config.cache_config.enable_prefix_caching
            and not self._is_mm_request(prefill_reqs[0].req_id)
            and self.vllm_config.parallel_config.world_size_across_dp == 1
            and not has_kv_transfer_group()
        )

    def _paged_logits_layout(
        self,
        cu_seqlens: list[int],
        *,
        num_decode_segments: int,
    ) -> _PagedLogitsLayout:
        """Pick the rows the sampler reads, and the boundaries they land on.

        The packed order is ``[decode/spec rows][prefill 0 rows]...``. Every
        decode row is consumed (spec verification reads its whole span), but
        prefill sampling only ever reads each segment's last row, so the head
        need not project the rest.

        No ``indices`` means every row is already needed — a pure-decode step,
        or one whose prefill segments are all single-token — so those keep the
        model's own ``__call__``, pay no gather, and keep the packed
        boundaries.
        """
        decode_bounds = cu_seqlens[: num_decode_segments + 1]
        # Boundaries past the decode prefix are the prefill segment ends; the
        # row before each is the one prefill sampling reads.
        prefill_ends = cu_seqlens[num_decode_segments + 1 :]
        num_decode_rows = decode_bounds[-1]
        num_selected = num_decode_rows + len(prefill_ends)
        if not self._selective_logits_supported or num_selected == cu_seqlens[-1]:
            return _PagedLogitsLayout(None, cu_seqlens)
        return _PagedLogitsLayout(
            mx.array(
                [*range(num_decode_rows), *(end - 1 for end in prefill_ends)],
                dtype=mx.int32,
            ),
            # The decode/spec prefix keeps its boundaries; every prefill
            # segment collapses to the single row that was projected.
            [*decode_bounds, *range(num_decode_rows + 1, num_selected + 1)],
        )

    def _needs_prompt_logprob_rows(self, prefill_reqs: list[PrefillRequest]) -> bool:
        """Whether a prompt-logprobs request needs every packed prompt row."""
        needed = self._prompt_logprobs_tracker.wants_any(
            pr.req_id for pr in prefill_reqs
        )
        if needed:
            # The profiled activation allowance covers the rows the
            # sampler reads (see _profile_logits_indices); this step
            # projects every packed prompt position instead, so say so
            # once rather than letting the KV budget look inclusive.
            logger.warning_once(
                "A step with prompt logprobs projects a logits row for every "
                "packed prompt position — up to max_num_batched_tokens x vocab "
                "— which the profiled activation allowance does not reserve. "
                "Lower --gpu-memory-utilization if these requests share a "
                "large KV cache."
            )
        return needed

    def _target_input_embeddings(self, input_ids: mx.array) -> mx.array:
        return self._model_adapter.target_input_embeddings(
            self._forward_model, input_ids
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        """Return and clear draft tokens generated by the last sampled step."""
        draft_token_ids = self._draft_token_ids
        self._draft_token_ids = None
        if isinstance(draft_token_ids, PendingDraftIds):
            result = draft_token_ids.resolve()
            from .mtp_tree.forest import PendingForest

            if isinstance(draft_token_ids, PendingForest):
                draft_token_ids.stage_embeddings(
                    self._paged_attention_runtime, self._request_states
                )
            return result
        return draft_token_ids

    @property
    def tq_prefill_workspace_bytes(self) -> int:
        return self._cache_policy.tq_prefill_workspace_bytes

    @property
    def moe_expert_reserved_bytes(self) -> int:
        return 0 if self._expert_store is None else self._expert_store.reserved_bytes

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """Return each cache layer's layout and allocation policy."""
        return self._cache_policy.get_kv_cache_layer_configs()

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Initialize runtime caches from the engine's KV cache config."""
        self._cache_policy.initialize_kv_cache(kv_cache_config)

    def register_kv_connector_caches(self) -> None:
        """Register runtime storage, flushing hybrid state before store gathers."""
        from vllm_metal.attention.runtime.mla import MLAPagedAttentionRuntime
        from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime

        runtime = self._paged_attention_runtime
        storage = None
        if isinstance(
            runtime,
            (
                SDPAPagedAttentionRuntime,
                MLAPagedAttentionRuntime,
                HybridPagedAttentionRuntime,
            ),
        ):
            try:
                storage = runtime.storage
            except RuntimeError:
                storage = None
        if storage is None:
            raise NotImplementedError(
                "KV offloading on Metal requires the SDPA, MLA or hybrid paged attention "
                "runtime with storage bound from the KV cache config; "
                f"{type(runtime).__name__} provides none."
            )
        connector = None
        if isinstance(runtime, HybridPagedAttentionRuntime):
            connector = self._offloading_connector()
            if connector is None:
                raise NotImplementedError(
                    "Hybrid KV offloading requires MetalOffloadingConnector"
                )
            connector.set_before_gather(runtime.state_manager.apply_pending_states)
            self._archive_connector = connector
            if (
                isinstance(self._drafter, Qwen4MTPProposer)
                and connector.history_layout is not None
            ):
                from vllm_metal.v1.kv_offload.mtp_history import DraftHistory

                self._drafter.bind_history(
                    DraftHistory(
                        connector.history_layout,
                        storage,
                        runtime.kv_scheduler_group_indices(),
                    )
                )
        # MRv2's driver registers the caches it is given. The Metal connector
        # takes KVCacheStorage where upstream annotates a torch tensor dict.
        self._kv_connector_driver = _build_kv_connector_driver(
            self.vllm_config, storage.config, storage
        )

        if connector is not None:
            from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

            if isinstance(self._drafter, Qwen4DFlashProposer):
                connector.bind_draft_snapshots(self._drafter)

    def _kv_connector(self) -> KVConnector:
        """The connector driver, in MRv2's shape; a no-op without a connector.

        Raises if a connector is configured but its caches are not registered.
        """
        if self._kv_connector_driver is not None:
            return self._kv_connector_driver
        if has_kv_transfer_group():
            raise RuntimeError("KV connector step before register_kv_connector_caches")
        return NO_OP_KV_CONNECTOR

    def _kv_connector_start_step(self, scheduler_output: SchedulerOutput) -> None:
        """Open this step's connector step: preemptions, metadata, sync loads.

        Stays open across execute_model and sample_tokens. Must run before the
        forward, so sync loads land before attention reads.
        """
        self._close_leaked_kv_connector_step()
        archive = self._archive_connector
        if archive is not None and archive.idle_step(scheduler_output):
            return
        connector = self._kv_connector()
        connector.handle_preemptions(scheduler_output)
        connector.pre_forward(scheduler_output)
        self._kv_step_finished_req_ids = scheduler_output.finished_req_ids

    def _apply_kv_block_updates(self, scheduler_output: SchedulerOutput) -> None:
        """Apply scheduler zero/CoW operations before loads or state reads."""
        runtime = self._paged_attention_runtime
        if runtime is not None:
            if self.kv_residency and self._archive_connector is not None:
                self._archive_connector.prepare_residency(runtime, scheduler_output)
            if scheduler_output.new_block_ids_to_zero:
                runtime.zero_blocks(scheduler_output.new_block_ids_to_zero)
            if scheduler_output.kv_cache_block_copies:
                runtime.copy_blocks(scheduler_output.kv_cache_block_copies)

    def _close_leaked_kv_connector_step(self) -> None:
        """Close a step a previous execute_model left open when it raised.

        Runs before the next step handles preemptions: a step left open breaks
        the store-flush ordering and writes the wrong KV into the offload pool.
        """
        if self._kv_step_finished_req_ids is not None:
            logger.error("Closing leaked KV connector step.")
            self._close_kv_connector_step()

    def _close_kv_connector_step(self) -> KVConnectorOutput | None:
        finished_req_ids = self._kv_step_finished_req_ids
        self._kv_step_finished_req_ids = None
        if finished_req_ids is None:
            return None
        connector = self._kv_connector()
        connector.finish_forward()
        return connector.post_forward(finished_req_ids)

    def finish_kv_connector_step(self) -> KVConnectorOutput | None:
        """Close this step's connector step, if one is open.

        Idempotent. Every exit that ends a step goes through here, including
        worker shutdown. A no-op without a KV connector.
        """
        if self._kv_step_finished_req_ids is None or not has_kv_transfer_group():
            return None
        return self._close_kv_connector_step()

    @property
    def _is_tp_output_rank(self) -> bool:
        # RayExecutorV2 inherits world_size - TP * PCP from MultiprocExecutor.
        # Admission fixes PP=DP=PCP=1, so this is the first TP rank.
        return self.tp is None or self.tp.rank == 0

    def _finalize_model_runner_output(
        self, batch: _ExecutionBatch
    ) -> ModelRunnerOutput | None:
        take_results = self._kv_connector().transfer_results_taker()
        kv_connector_output = self.finish_kv_connector_step()
        if not self._is_tp_output_rank:
            return None
        output = batch.to_model_runner_output()
        if kv_connector_output is not None:
            output.kv_connector_output = kv_connector_output
        if take_results is not None:
            take_results(output)
        return output

    def release_kv_cache_memory(self) -> None:
        """Free the paged KV cache for sleep mode; its contents are discarded."""
        if self._execute_model_state is not None or self._decode_pipeline.has_pending:
            raise RuntimeError("Cannot release the KV cache while a step is in flight.")
        connector = self._offloading_connector()
        if connector is not None:
            connector.drain_archive()
        # A runtime that cannot sleep must keep both host and draft caches.
        if self._paged_attention_runtime is not None:
            self._paged_attention_runtime.release_kv_memory()
        if isinstance(self._drafter, QwenMTPProposer):
            self._drafter.clear_cache()
        if connector is not None:
            connector.release_host_pool()

    def restore_kv_cache_memory(self) -> None:
        """Re-create the KV cache freed by ``release_kv_cache_memory``."""
        if (connector := self._offloading_connector()) is not None:
            connector.restore_host_pool()
        if self._paged_attention_runtime is not None:
            self._paged_attention_runtime.restore_kv_memory()

    @staticmethod
    def _offloading_connector() -> "MetalOffloadingConnector | None":
        if not has_kv_transfer_group():
            return None
        from vllm_metal.v1.kv_offload.connector import MetalOffloadingConnector

        connector = get_kv_transfer_group()
        return connector if isinstance(connector, MetalOffloadingConnector) else None

    def reset_mm_cache(self) -> None:
        """Reset profiling-time multimodal cache state when present."""
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        """Clear cached multimodal encoder outputs when present."""
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()

    def get_cache_block_size_bytes(self) -> int:
        """Get the size of a single cache block in bytes.

        Returns:
            Block size in bytes
        """
        return self._cache_policy.get_cache_block_size_bytes()

    def profile_run(self) -> int:
        """Measure MLX buffer-cache footprint of one forward pass and cap the allocator.

        Called from ``MetalWorker.determine_available_memory`` before KV cache
        sizing so the measured overhead replaces the historical 800 MB
        placeholder. ``mx.set_cache_limit`` prevents unbounded buffer-cache
        growth during serving (issue #234).
        """
        from vllm_metal.attention.impls.qwen4_hc_up_mix import profile_group_norms

        warmup_len = self.scheduler_config.max_num_batched_tokens
        if self._uses_encoder_pooling_backend():
            warmup_len = min(warmup_len, self.model_config.max_model_len)
        # Released buffers return to the cache asynchronously, so settle
        # before each reading or the result depends on timing (#835).
        mx.synchronize()
        mx.clear_cache()
        cache_before = mx.get_cache_memory()
        dummy_tokens = mx.zeros((1, warmup_len), dtype=mx.int32)
        with profile_group_norms(self.model):
            target_outputs = self._dummy_forward_outputs(dummy_tokens)
        mx.eval(*target_outputs)
        retain_target_outputs = self._aux_capture is None
        if not retain_target_outputs:
            # DFlash profiles its captured target forward below.
            del target_outputs
        if self._drafter is not None:
            self._drafter.profile_warmup(self, dummy_tokens)
        if retain_target_outputs:
            del target_outputs
        # The vision encoder runs outside the text forward; profile it too so
        # the buffer-cache cap covers one encoder pass (the runner encodes
        # features one adapter call per step, so one maximal feature is the
        # peak).
        mx.eval(*self._dummy_encoder_outputs())
        mx.synchronize()
        overhead = mx.get_cache_memory() - cache_before
        mx.set_cache_limit(overhead)
        if self._expert_store is not None:
            # The dummy batch routes every token to the same top_k experts,
            # so profiling sees little of the expert memory. The plan reserves
            # it instead; start serving from an empty cache.
            self._expert_store.clear()
        return overhead

    def _mm_step_can_run(self, adapter: MultimodalRuntimeAdapter) -> bool:
        """Whether the model takes mm inputs or the adapter needs explicit
        positions even for text-only batches.

        Does not check ``adapter.forward_ready``; callers do that.
        """
        return self._supports_mm_inputs or adapter.requires_explicit_positions

    def _mm_forward_selects_rows(self, adapter: MultimodalRuntimeAdapter) -> bool:
        """Whether the mm forward projects only the rows the sampler reads."""
        return self._selective_logits_supported and callable(
            getattr(adapter, "call_lm_hidden_states", None)
        )

    @staticmethod
    def _mm_forward_forced(adapter: MultimodalRuntimeAdapter | None) -> bool:
        """Whether a forward-ready adapter routes text batches through the
        mm forward (``requires_explicit_positions``)."""
        return (
            adapter is not None
            and adapter.forward_ready
            and adapter.requires_explicit_positions
        )

    def _dummy_encoder_outputs(self) -> list[mx.array]:
        """Encoder outputs for one profiling feature, when the adapter offers one."""
        adapter = self._multimodal_adapter
        if adapter is None or not adapter.forward_ready:
            return []
        # When no mm step can run, profiling a maximal encoder pass would
        # only inflate the measured overhead.
        if not self._mm_step_can_run(adapter):
            return []
        profile_features = getattr(adapter, "profile_features", None)
        if profile_features is None:
            return []
        features = profile_features()
        if not features:
            return []
        # Deepstack residuals are separate encoder outputs that the mm forward
        # consumes, so they belong in the measured peak too.
        outputs: list[mx.array] = []
        for result in adapter.encode_multimodal(features):
            outputs.append(result.hidden_states)
            if result.deepstack_visual_embeds is not None:
                outputs.extend(result.deepstack_visual_embeds)
        return outputs

    def _dummy_forward_outputs(self, input_ids: mx.array) -> list[mx.array]:
        if self._is_pooling:
            assert self._pooling_backend is not None
            return [self._pooling_backend.profile_forward(input_ids)]

        if self.pp is not None and self.pp.size > 1:
            # Profile the PP stage shape: non-first stages never embed and
            # non-last stages never compute logits, in profiling as in serving.
            assert self._pp_model is not None
            output = self._pp_model.dummy_forward(input_ids)
            if not self.pp.is_last:
                return [output]
            return [self._extract_logits(output)]

        logits_indices = self._profile_logits_indices(input_ids)
        if logits_indices is None:
            return [self._extract_logits(self._forward_model(input_ids))]
        return [self._target_forward(input_ids, logits_indices=logits_indices).logits]

    def _profile_logits_indices(self, input_ids: mx.array) -> mx.array | None:
        """Rows a maximal serving step projects logits for, or ``None`` for all.

        The paged forward projects only the rows
        :meth:`_paged_logits_layout` selects: every decode row (one per
        request, ``1 + num_speculative_tokens`` when drafting) plus one row per
        prompt that completes prefill in the step. Profiling the whole packed
        batch instead reserves a vocabulary-sized tensor for every packed row —
        ``max_num_batched_tokens x vocab`` bf16 is ~2.5 GB at the 8192-token
        default — out of the KV budget, halving the capacity the engine can
        actually use.

        ``None`` keeps the full-row projection whenever selection cannot apply
        (pipeline parallel, LoRA, an adapter that rejects it), whenever a
        multimodal step can run without selecting rows, or when the batch is
        smaller than the rows a step can sample. An mm forward without
        ``call_lm_hidden_states`` projects every packed row, so such a
        forward-ready adapter keeps the full reserve when vLLM accepts
        multimodal inputs or the adapter requires explicit positions.

        This is the *sampler's* worst case. A step whose batch carries a
        prompt-logprobs request projects a logits row for every packed prompt
        position instead — steps where :meth:`_needs_prompt_logprob_rows` holds
        skip every pruning path — so those steps can exceed the profiled
        allowance by up to ``max_num_batched_tokens x vocab x dtype size`` (the
        whole-batch logits tensor). That path is opt-in per request and cannot
        be disabled by configuration: vLLM caps ``prompt_logprobs`` at
        ``max_logprobs``, but ``prompt_logprobs=0`` is still accepted.
        :meth:`_needs_prompt_logprob_rows` warns once when a step first takes it.
        """
        adapter = self._multimodal_adapter
        if not self._selective_logits_supported or (
            adapter is not None
            and adapter.forward_ready
            and self._mm_step_can_run(adapter)
            and not self._mm_forward_selects_rows(adapter)
        ):
            return None
        rows = int(input_ids.shape[-1])
        speculative = self.vllm_config.speculative_config
        num_speculative_tokens = (
            0 if speculative is None else int(speculative.num_speculative_tokens)
        )
        max_sampled_rows = self.scheduler_config.max_num_seqs * (
            1 + num_speculative_tokens
        )
        if max_sampled_rows >= rows:
            return None
        return mx.arange(rows - max_sampled_rows, rows, dtype=mx.int32)

    @property
    def paged_attention_runtime(self) -> PagedAttentionRuntime | None:
        """Return the installed paged-attention backend, if any."""
        return self._paged_attention_runtime

    def install_paged_attention_runtime(
        self,
        backend: PagedAttentionRuntime,
        *,
        block_size: int,
    ) -> None:
        """Record the initialized paged-attention backend owned by this runner."""
        self._paged_attention_runtime = backend
        self._paged_block_size = block_size
        self._paged_scheduler_group_indices = backend.kv_scheduler_group_indices()
        self._paged_group_block_sizes = backend.kv_group_block_sizes()
        self._paged_state_group_indices = backend.state_scheduler_group_indices()

    def _copy_paged_block_ids(
        self, block_ids: Sequence[Sequence[int]]
    ) -> list[list[int]]:
        """Copy scheduler cache groups owned by the installed paged runtime."""
        return self._copy_group_block_ids(
            block_ids, self._paged_scheduler_group_indices
        )

    def _copy_state_block_ids(
        self, block_ids: Sequence[Sequence[int]]
    ) -> list[list[int]]:
        """Copy scheduler state (mamba) groups owned by the paged runtime."""
        return self._copy_group_block_ids(block_ids, self._paged_state_group_indices)

    def _copy_group_block_ids(
        self,
        block_ids: Sequence[Sequence[int]],
        group_indices: tuple[int, ...],
    ) -> list[list[int]]:
        missing_group_indices = [
            index for index in group_indices if index >= len(block_ids)
        ]
        if missing_group_indices:
            raise ValueError(
                "scheduler block_ids does not include required cache groups "
                f"{missing_group_indices}"
            )
        return [list(block_ids[index]) for index in group_indices]

    def install_gemma4_mtp_kv_sharing(
        self,
        backend: PagedAttentionRuntime,
        *,
        block_size: int,
    ) -> None:
        """Wire Gemma4 MTP assistant sharing after paged cache initialization."""
        self._cache_policy.install_gemma4_mtp_kv_sharing(
            backend,
            block_size=block_size,
        )

    def install_drafter(self) -> None:
        """Install or bind the configured drafter after cache planning."""
        spec = self.vllm_config.speculative_config
        if spec is None:
            return
        if Gemma4MTPAssistantSource.is_gemma4_mtp(spec):
            self._drafter = Gemma4MTPProposer(self)
        elif is_qwen_mtp(spec) or is_qwen4_dflash(spec):
            if not isinstance(self._drafter, QwenMTPProposer):
                raise RuntimeError(
                    "Qwen MTP drafter was not loaded before KV profiling"
                )
        elif spec.method in ("dflash", "dspark"):
            from vllm_metal.v1.block_draft_proposer import BlockDraftProposer

            if (
                not isinstance(self._drafter, BlockDraftProposer)
                or self._drafter.cache is None
            ):
                raise RuntimeError(
                    f"{spec.method} was not loaded and bound to scheduler KV"
                )
        elif spec.method == "draft_model":
            # Bound to the shared KV storage by _initialize_upstream_storage,
            # immediately before this call.
            pass
        elif spec.method == "ngram":
            from vllm_metal.v1.ngram_proposer import NgramProposer

            # N-gram drafts from token history alone.
            self._drafter = NgramProposer.build(
                vllm_config=self.vllm_config,
                controller=self._spec_decode_controller,
            )
        else:
            raise NotImplementedError(
                f"Speculative method {spec.method!r} is not supported on Metal "
                "(supported: Gemma4 MTP, Qwen3.5 MTP, draft_model, ngram, dflash, "
                "dspark)."
            )

    def get_draft_model_stats(self) -> dict[str, int] | None:
        """Return ordinary draft-model statistics, or None for other methods."""
        get_stats = getattr(self._drafter, "get_stats", None)
        return get_stats() if callable(get_stats) else None

    def probe_forward(self) -> None:
        """Run a small uncached forward without changing serving cache state."""
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        with self._lora.dummy_mapping():
            mx.eval(*self._dummy_forward_outputs(mx.zeros((1, 1), dtype=mx.int32)))

    def get_qwen_mtp_stats(self) -> dict[str, int] | None:
        """Return this worker's Qwen MTP drafting statistics."""
        if isinstance(self._drafter, QwenMTPProposer):
            return self._drafter.stats_snapshot()
        return None

    def warm_up(self) -> None:
        """Warm up the model with a dummy forward pass, then load the kernels.

        For a model whose image blocks attend bidirectionally, also resolve
        and log the image-block attention path (``_log_image_block_path``),
        and with speculative decoding, log the verify layout
        (``_log_verify_layout``).
        """
        if self.model is None:
            logger.warning("Model not loaded, skipping warm-up")
            return

        if (
            self._paged_attention_runtime is not None
            and self.vllm_config.speculative_config is not None
        ):
            self._log_verify_layout()

        logger.info("Warming up model...")

        dummy_tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
        mx.eval(*self._dummy_forward_outputs(dummy_tokens))
        logger.info("Model warm-up complete")

        if self._paged_attention_runtime is not None:
            self._paged_attention_runtime.warm_up()
            if is_qwen4_dflash(self.vllm_config.speculative_config):
                from .mtp_tree.warmup import warm_forest

                warm_forest(
                    self._drafter,
                    self._vocab_size,
                    self.scheduler_config.max_num_batched_tokens,
                    self.model_config.max_model_len,
                    self._paged_block_size,
                    list(self._forward_model.modules()),
                )
            elif is_qwen4_mtp(self.vllm_config.speculative_config):
                from .mtp_tree.warmup import warm_mtp_projections

                warm_mtp_projections(
                    self._drafter,
                    self.scheduler_config,
                    self.vllm_config.speculative_config,
                )
            if getattr(self._multimodal_adapter, "bidirectional_layer_kinds", None):
                self._log_image_block_path()

    def _log_verify_layout(self) -> None:
        """Validate and log the startup layout for speculative verification."""
        if self.merge_verify_windows:
            logger.info("Metal: spec-decode verify uses the window layout")
        else:
            logger.info(
                "Metal: spec-decode verify uses the expanded per-token layout (%s)",
                self._verify_window_mismatch(),
            )

    def _log_image_block_path(self) -> None:
        """Say at startup which path image blocks take, as the forward will.

        Resolving it here also warns about a build without mm_prefix support
        before the first image request.
        """
        dtype = self.kv_cache_dtype
        path = image_block_path(get_ops(), float32_cache=dtype == mx.float32)
        logger.info(
            "Metal: image blocks attend through the %s "
            "(VLLM_METAL_MM_PREFIX_PATH=%s, %s KV cache)",
            "tiled prefill kernel" if path == "kernel" else "MLX recompute",
            envs.VLLM_METAL_MM_PREFIX_PATH or "kernel",
            str(dtype).rsplit(".", 1)[-1],
        )

    # ------------------------------------------------------------------
    # Paged prefill and decode within one scheduler step
    # ------------------------------------------------------------------

    def _split_int8_prompt(self, prefill_reqs: list[PrefillRequest]) -> bool:
        """Keep single-prompt INT8, recurrent scan and routed expert dispatch."""
        from vllm_metal.attention.impls.qwen4_int8 import INT8_PREFILL_MIN_ROWS

        return (
            self.vllm_config.speculative_config is None
            and envs.VLLM_METAL_INT8_PREFILL
            and not envs.VLLM_METAL_DISABLE_NAX
            and len(prefill_reqs) == 1
            and len(prefill_reqs[0].token_ids) >= INT8_PREFILL_MIN_ROWS
            and get_ops().nax_supported()
        )

    def _paged_buffer_scope(
        self,
        prefill_reqs: list[PrefillRequest],
        decode_reqs: list[tuple[str, RequestState]],
        scheduler_output: SchedulerOutput,
    ) -> AbstractContextManager[object]:
        # Sparse routes reference entire banks. MLX counts the byte extent
        # of each binding, including unused pages. Scope the submission
        # limit to this forward and respect explicit environment settings.
        if "MLX_MAX_MB_PER_BUFFER" in os.environ:
            return nullcontext()
        if isinstance(self._drafter, Qwen4MTPProposer):
            runtime = self._paged_attention_runtime
            budget = self._drafter.tree_budget
            limit = None
            if prefill_reqs:
                from vllm_metal.attention.impls.qwen4_moe import sparse_route_batch

                if (
                    budget is not None
                    and isinstance(runtime, HybridPagedAttentionRuntime)
                    and all(p.start_pos for p in prefill_reqs)
                    and sparse_route_batch(sum(len(p.token_ids) for p in prefill_reqs))
                ):
                    limit = runtime.cache_binding_limit
            elif decode_reqs:
                widths = {
                    len(scheduler_output.scheduled_spec_decode_tokens.get(rid, ()))
                    for rid, _ in decode_reqs
                }
                # A lane with only its root can share an in-flight tree.
                tree = budget is not None and budget.pending is not None and any(widths)
                if tree or widths == {1}:
                    limit = 2000
                    if tree and isinstance(runtime, HybridPagedAttentionRuntime):
                        limit = max(limit, runtime.cache_binding_limit)
            if limit is not None:
                logger.info_once("Qwen4 scoped command buffer limit %d", limit)
                return mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=limit)
        elif (
            not prefill_reqs
            and self._drafter is None
            and (plain := self._plain_decode_runtime(len(decode_reqs))) is not None
        ):
            return mx.config.scoped_update(
                MLX_MAX_MB_PER_BUFFER=plain.cache_binding_limit
            )
        return nullcontext()

    def _start_paged_forward(
        self,
        batch: _ExecutionBatch,
        prefill_reqs: list[PrefillRequest],
        decode_reqs: list[tuple[str, RequestState]],
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Submit the scheduled forward work and stash its sampling state."""
        split_prompt = False
        plan = self.hybrid_runtime_plan if prefill_reqs else None
        if plan is not None and plan.qsa_indexer is not None and self._drafter is None:
            replay = forward_qwen4_replay(
                self, batch, prefill_reqs, decode_reqs, scheduler_output
            )
            if replay is not None:
                self._execute_model_state = replay
                return
            split_prompt = bool(decode_reqs) and self._split_int8_prompt(prefill_reqs)
        with self._paged_buffer_scope(prefill_reqs, decode_reqs, scheduler_output):
            # An unrelated cache hit must not move a prompt across a Q8,
            # activation-quantization or recurrent-scan dispatch boundary.
            independent = (
                plan is not None
                and plan.qsa_indexer is not None
                and not decode_reqs
                and independent_greedy_tails(prefill_reqs)
            )
            split_tree = (
                prefill_reqs
                and decode_reqs
                and getattr(self._drafter, "forest", None)
                and is_qwen4_dflash(self.vllm_config.speculative_config)
                and self._native_sampling_enabled
                and self.merge_verify_windows
                and any(
                    scheduler_output.scheduled_spec_decode_tokens.get(rid)
                    for rid, _ in decode_reqs
                )
            )
            if (
                (independent or split_prompt or split_tree)
                and not scheduler_output.has_structured_output_requests
                and not self._is_pooling
                and not self._lora.step_uses_adapter
                and self._aux_capture is None
                and (self.pp is None or self.pp.size == 1)
                and (self.tp is None or self.tp.size == 1)
                and all(
                    not self._is_mm_request(p.req_id)
                    and not self._prompt_logprobs_tracker.wants(p.req_id)
                    for p in prefill_reqs
                )
                and all(state.mrope_position_delta is None for _, state in decode_reqs)
            ):
                self._execute_model_state = forward_prompt_parts(
                    self, batch, prefill_reqs, decode_reqs, scheduler_output
                )
                return
            self._execute_model_state = self._forward_paged(
                batch, prefill_reqs, decode_reqs, scheduler_output
            )

    def _populate_paged_step(
        self,
        ctx: PagedAttentionContext,
        runtime: PagedAttentionRuntime,
        decode_reqs: list[tuple[str, RequestState]],
        decode_segments: tuple[PagedDecodeSegment, ...],
        prefill_reqs: list[PrefillRequest],
        aligned_replay: AlignedReplayState | None,
    ) -> None:
        step_req_ids = [req_id for req_id, _ in decode_reqs]
        step_req_ids.extend(pr.req_id for pr in prefill_reqs)
        step_state_ids: list[list[list[int]]] | None = None
        step_positions: list[tuple[int, int]] | None = None
        if self._paged_state_group_indices:
            try:
                step_state_ids = [
                    self._state_block_ids_by_req[req_id] for req_id in step_req_ids
                ]
            except KeyError as exc:
                raise RuntimeError(
                    f"no mamba block ids tracked for request {exc}; "
                    "scheduler admission and state tracking are out "
                    "of sync"
                ) from exc
            # (num_computed, num_scheduled) per request, decode rows
            # first — same order as step_req_ids (decode_segments is
            # built by iterating decode_reqs).
            step_positions = [
                (segment.cache_start_pos, segment.num_query_tokens)
                for segment in decode_segments
            ]
            step_positions.extend(
                (pr.start_pos, len(pr.token_ids)) for pr in prefill_reqs
            )
            if isinstance(runtime, HybridPagedAttentionRuntime):
                context_len = runtime.ngram_context_len
                if context_len:
                    ctx.ngram_context = self._prepare_ngram_context(
                        step_req_ids, step_positions, context_len
                    )
        if aligned_replay is None:
            runtime.populate_step_context(
                req_ids=step_req_ids,
                ctx=ctx,
                state_block_ids=step_state_ids,
                step_positions=step_positions,
            )
        else:
            assert isinstance(runtime, HybridPagedAttentionRuntime)
            assert step_state_ids is not None and step_positions is not None
            aligned_replay.populate(
                runtime, ctx, step_req_ids, step_state_ids, step_positions
            )

    def _bind_paged_inputs(
        self,
        ctx: PagedAttentionContext | None,
        decode_segments: tuple[PagedDecodeSegment, ...],
        scheduler_output: SchedulerOutput,
        all_token_ids: list[int],
        *,
        has_prefill: bool,
        replay: bool,
        has_pooling_work: bool,
        use_mm_forward: bool,
    ) -> tuple[mx.array, tuple[PagedDecodeSegment, ...], SchedulerOutput]:
        # On a pipeline-eligible step with a pending deferred sample, the
        # decode inputs are the previous step's lazy tokens (device
        # gather) — the host list still ends in placeholders there.
        pipeline_input_ids = self._decode_pipeline.assemble_decode_input_ids(
            decode_segments
        )
        device_pairs = self._device_pairs
        if device_pairs is not None:
            if (
                pipeline_input_ids is not None
                or has_prefill
                or replay
                or has_pooling_work
                or use_mm_forward
                or ctx is None
            ):
                raise RuntimeError("Invalid resident MTP layout")
            if device_pairs.next_rows is not None:
                if (
                    tuple(device_pairs.rows)
                    != tuple(seg.req_id for seg in decode_segments)
                    or any(seg.num_query_tokens != 2 for seg in decode_segments)
                    or device_pairs.next_rows.shape != (1, 2 * len(decode_segments))
                ):
                    raise RuntimeError("Invalid prebound MTP rows")
                pipeline_input_ids = device_pairs.next_rows
            else:
                pipeline_input_ids, decode_segments, scheduler_output = (
                    bind_async_pairs(device_pairs, decode_segments, scheduler_output)
                )
                all_token_ids = [t for s in decode_segments for t in s.input_token_ids]
            logger.info_once("Qwen4 GPU resident pair handoff active")
        if pipeline_input_ids is not None and has_prefill:
            raise RuntimeError(
                "Pipelined decode input assembled on a step with prefill "
                "work — the pipeline gate desynced from the batch."
            )
        input_ids = (
            pipeline_input_ids
            if pipeline_input_ids is not None
            else mx.array([all_token_ids], dtype=mx.int32)
        )
        if (
            ctx is not None
            and ctx.qwen4_mtp_max_seqs
            and (pipeline_input_ids is None or device_pairs is not None)
            and not has_prefill
            and len(all_token_ids) > len(decode_segments)
        ):
            if (
                isinstance(self._drafter, Qwen4MTPProposer)
                and self._drafter.tree_budget is not None
            ):
                input_ids = self._drafter.tree_budget.mark(input_ids, start=True)
            if device_pairs is not None and device_pairs.next_rows is not None:
                # The host span still contains placeholders. Mapped PLE reads
                # the already submitted device vector at its first consumer.
                logger.info_once("Qwen4 deferred device pair receipt active")
                return input_ids, decode_segments, scheduler_output
            ctx.qwen4_ple_tokens = input_ids, all_token_ids
            for wrapper in getattr(
                self._paged_attention_runtime, "ple_prefetchers", ()
            ):
                wrapper.stage_verification(ctx)
        return input_ids, decode_segments, scheduler_output

    def _submit_pair_drafts(
        self,
        decode_segments: tuple[PagedDecodeSegment, ...],
        decode_reqs: list[tuple[str, RequestState]],
        scheduler_output: SchedulerOutput,
        logits: mx.array,
        target_hidden_states: mx.array | None,
        greedy_verification: mx.array | None,
    ) -> mx.array | None:
        runtime = self._paged_attention_runtime
        if (
            isinstance(self._drafter, Qwen4MTPProposer)
            and target_hidden_states is not None
            and decode_reqs
            and (self.tp is None or self.tp.size == 1)
            and self._drafter.can_overlap(scheduler_output.num_spec_tokens_to_schedule)
            and not scheduler_output.has_structured_output_requests
            and not scheduler_output.finished_req_ids
        ):
            # Keep one default-stream submission for the speculative
            # head and the target's independent accepted GDN suffix.
            pair_runtime = (
                runtime
                if len(decode_reqs) > 1
                and isinstance(runtime, HybridPagedAttentionRuntime)
                and envs.VLLM_METAL_QWEN4_MTP_BATCH_RESCAN
                else None
            )
            pending_pairs: list[Any] | None = [] if pair_runtime is not None else None
            early = self._drafter.dispatch_pairs(
                decode_segments,
                decode_reqs,
                logits,
                target_hidden_states,
                greedy_verification,
                pending=pending_pairs,
                engine_rng=(self.model_config.seed, self._native_sampling_step)
                if self._native_sampling_enabled
                else None,
                sampling_vocab_size=self._vocab_size
                if self._native_sampling_enabled
                else None,
            )
            if early is not None:
                greedy_verification = early
                if pair_runtime is not None:
                    keep = greedy_pair_lengths(decode_reqs, decode_segments, early)
                    pair_runtime.submit_compact_acceptance(keep, pending=pending_pairs)
        return greedy_verification

    def _forward_paged(
        self,
        batch: _ExecutionBatch,
        prefill_reqs: list[PrefillRequest],
        decode_reqs: list[tuple[str, RequestState]],
        scheduler_output: SchedulerOutput,
        *,
        replay_segment: PagedDecodeSegment | None = None,
        aligned_replay: AlignedReplayState | None = None,
        skip_logits: bool = False,
        apply_block_updates: bool = True,
        split_mixed: bool = False,
    ) -> _PagedForwardState:
        """Run one packed forward without sampling or advancing history."""
        if replay_segment is not None:
            decode_segments = (replay_segment,)
        elif split_mixed and prefill_reqs:
            decode_segments = ()
        else:
            decode_segments = self._spec_decode_controller.build_decode_segments(
                decode_reqs,
                self._spec_decode_controller.active_spec_decode_tokens(
                    scheduler_output
                ),
                self._paged_request_seq_lens,
            )
        # No uncommitted verify inputs may outlive their forward.
        hybrid_runtime = self._paged_attention_runtime
        if isinstance(hybrid_runtime, HybridPagedAttentionRuntime):
            hybrid_runtime.clear_verify_state()
        num_decode_tokens = sum(segment.num_query_tokens for segment in decode_segments)
        has_pooling_work = self._has_paged_pooling_work(prefill_reqs, decode_reqs)

        # prompt_len=None marks an intermediate prefill chunk; only final
        # prefill rows can seed the next Gemma4 MTP draft step. Pooling batches
        # do not sample or draft tokens, so they never request target hidden
        # states here.
        collect_target_hidden_states = (
            not has_pooling_work
            and self._drafter is not None
            and self._drafter.needs_target_hidden_states(
                decode_segments,
                has_final_prefill=any(pr.prompt_len is not None for pr in prefill_reqs),
            )
        )

        # Fail fast on mm requests reaching the paged path without a
        # forward-ready adapter: continuation chunks whose vision features
        # were encoded earlier have no scheduled encoder input and would
        # otherwise slip through to the text path.
        has_mm_prefill = any(self._is_mm_request(pr.req_id) for pr in prefill_reqs)
        has_mm_decode = any(
            state.mrope_position_delta is not None for _, state in decode_reqs
        )
        has_mm = has_mm_prefill or has_mm_decode
        adapter = self._multimodal_adapter
        if has_mm and (adapter is None or not adapter.forward_ready):
            raise RuntimeError(
                "Paged forward saw a multimodal request but the adapter is "
                "not forward_ready; this indicates a misconfigured adapter "
                "or a bookkeeping bug — only forward-ready adapters should "
                "let mm requests reach paged forward."
            )

        # Some VLM LMs derive RoPE from model-level position state.  On the
        # text path they would re-derive positions against zero-offset paged
        # caches, corrupting decode/packed/chunked text batches.  Adapters flag
        # ``requires_explicit_positions`` so text-only batches also run the mm
        # forward, which always passes position_ids.
        use_mm_forward = has_mm or self._mm_forward_forced(adapter)

        all_token_ids: list[int] = []
        decode_info = []
        prefill_info = []
        cu_seqlens = [0]
        for segment in decode_segments:
            all_token_ids.extend(segment.input_token_ids)
            cu_seqlens.append(len(all_token_ids))
            decode_info.append(
                (
                    segment.block_ids,
                    segment.cache_start_pos,
                    segment.num_query_tokens,
                )
            )
        for pr in prefill_reqs:
            all_token_ids.extend(pr.token_ids)
            cu_seqlens.append(len(all_token_ids))
            prefill_info.append((pr.block_ids, len(pr.token_ids), pr.start_pos))

        logits: mx.array | None = None
        # Overwritten by the branch that runs the target forward; the other
        # branches project nothing, so the packed boundaries stand.
        logits_layout = _PagedLogitsLayout(None, cu_seqlens)
        target_hidden_states: mx.array | None = None
        target_aux_hidden_states: tuple[mx.array, ...] = ()
        pooling_hidden_states: mx.array | None = None
        intermediate_hidden: mx.array | None = None
        intermediate_only = False
        mm_prefill_deltas: dict[str, int] = {}
        # Lazy send op for the non-last pipeline stage (None otherwise).
        pp_send_handle: mx.array | None = None
        # Prompt logprobs read every prompt row, so no forward path may prune rows.
        needs_prompt_logprob_rows = self._needs_prompt_logprob_rows(prefill_reqs)

        runtime = self._paged_attention_runtime
        prepare_grouped(
            decode_info,
            prefill_info,
            self._paged_group_block_sizes,
            merge_verify_windows=self.merge_verify_windows,
            slotless_groups=(
                runtime.slotless_kv_groups
                if isinstance(runtime, HybridPagedAttentionRuntime)
                else frozenset()
            ),
            tq_prefill_workspace_bytes=self.tq_prefill_workspace_bytes,
            # LoRA routing covers every packed row, so pruning rows (Gemma 4
            # YOCO) would leave the adapter layers with fewer rows than routes.
            all_rows_consumed=(
                needs_prompt_logprob_rows or self._lora.step_uses_adapter
            ),
        )
        try:
            ctx = get_context()
            if (
                apply_block_updates
                and self._block_updates_applied_to is not scheduler_output
            ):
                self._apply_kv_block_updates(scheduler_output)
            if ctx is not None and runtime is not None and runtime.needs_step_context():
                if (
                    isinstance(self._drafter, Qwen4MTPProposer)
                    and self._drafter.tree_budget is not None
                    and not (split_mixed and prefill_reqs)
                ):
                    ctx.draft_tree = self._drafter.bind_tree(
                        decode_segments,
                        decode_reqs,
                        not prefill_reqs
                        and self._native_sampling_enabled
                        and self.merge_verify_windows
                        and aligned_replay is None
                        and not scheduler_output.has_structured_output_requests
                        and envs.VLLM_METAL_QWEN4_QSA_NAX
                        and not envs.VLLM_METAL_DISABLE_NAX
                        and get_ops().nax_supported(),
                    )
                ctx.finishing_prefills = getattr(
                    scheduler_output, "metal_finishing_prefills", False
                )
                detached = scheduler_output.mamba_prefill_checkpoints
                extra = getattr(scheduler_output, "metal_prompt_checkpoints", None)
                if detached or extra:
                    if not isinstance(runtime, HybridPagedAttentionRuntime):
                        raise RuntimeError("Mamba checkpoints require hybrid attention")
                    for j, pr in enumerate(prefill_reqs, start=len(decode_reqs)):
                        for offset, targets in runtime.prefill_checkpoints(
                            pr.req_id,
                            pr.start_pos,
                            len(pr.token_ids),
                            detached,
                            extra.get(pr.req_id) if extra else None,
                        ):
                            ctx.prompt_checkpoints.append((j, offset, targets))
                self._populate_paged_step(
                    ctx,
                    runtime,
                    decode_reqs,
                    decode_segments,
                    prefill_reqs,
                    aligned_replay,
                )

            # A single PLE table can start the next read as soon as it consumes
            # this batch. Multiple tables must all finish before staging again.
            stage_early = (
                prefill_reqs
                and ctx is not None
                and isinstance(runtime, HybridPagedAttentionRuntime)
                and len(getattr(runtime, "ple_prefetchers", ())) == 1
            )
            if stage_early:
                ctx.ple_after_lookup = partial(self._stage_next_ple, prefill_reqs)
                # The first prompt chunk has no predecessor to issue its read.
                # Start it before the leading layers, using the same request-local
                # row hashes as the normal one-chunk lookahead.
                if (
                    not decode_reqs
                    and not use_mm_forward
                    and all(pr.start_pos == 0 for pr in prefill_reqs)
                ):
                    try:
                        runtime.ple_prefetchers[0].prefetch(
                            [(pr.token_ids, []) for pr in prefill_reqs]
                        )
                    except Exception:
                        logger.warning("PLE initial gather failed", exc_info=True)

            # ---- forward (lazy graph + async submit) ----
            offset_caches = [OffsetCache(0, index=i) for i in range(self.num_layers)]
            input_ids, decode_segments, scheduler_output = self._bind_paged_inputs(
                ctx,
                decode_segments,
                scheduler_output,
                all_token_ids,
                has_prefill=bool(prefill_reqs),
                replay=replay_segment is not None,
                has_pooling_work=has_pooling_work,
                use_mm_forward=use_mm_forward,
            )
            # The async pair planner can replace placeholder segments with
            # device-resident draft IDs. Bind the sampler after that handoff.
            if (
                isinstance(self._drafter, Qwen4MTPProposer)
                and not prefill_reqs
                and self._native_sampling_enabled
                and aligned_replay is None
                and not scheduler_output.has_structured_output_requests
                and is_qwen4_dflash(self.vllm_config.speculative_config)
            ):
                self._drafter.bind_pair(decode_segments, decode_reqs)
            if has_pooling_work:
                assert self._pooling_backend is not None
                decoder_pooling_backend = cast(
                    DecoderPoolingBackend,
                    self._pooling_backend,
                )
                # A checkpoint whose model config is not causal (d3's
                # noncausal_full_attention) scores the prompt with the whole
                # input in view: one bidirectional block per prefill segment.
                # Linear (GDN) layers keep their recurrence, so only
                # full-attention layers take the block.
                hf_config = getattr(self.model_config, "hf_config", None)
                if ctx is not None and not getattr(hf_config, "is_causal", True):
                    ctx.bidi_layer_kinds = frozenset({"full"})
                    ctx.segment_bidi_ranges = [
                        [(pr.start_pos, pr.start_pos + len(pr.token_ids))]
                        for pr in prefill_reqs
                    ]
                pooling_hidden_states = decoder_pooling_backend.forward_packed(
                    input_ids,
                    offset_caches,
                )
            elif use_mm_forward:
                assert adapter is not None
                selects = self._mm_forward_selects_rows(adapter)
                collect_mm_hidden = collect_target_hidden_states and isinstance(
                    self._drafter, QwenMTPProposer
                )
                if collect_mm_hidden and not selects:
                    raise NotImplementedError(
                        "Multimodal Qwen MTP requires a backbone with a verified "
                        "output-head projection on Metal."
                    )
                if selects and not needs_prompt_logprob_rows:
                    logits_layout = self._paged_logits_layout(
                        cu_seqlens,
                        num_decode_segments=len(decode_segments),
                    )
                hidden_states_only = (
                    (skip_logits and selects)
                    or collect_mm_hidden
                    or logits_layout.indices is not None
                )
                model_output, mm_prefill_deltas = run_paged_forward(
                    self,
                    input_ids,
                    offset_caches,
                    prefill_reqs,
                    decode_segments,
                    hidden_states_only=hidden_states_only,
                )
                if hidden_states_only and skip_logits:
                    intermediate_hidden = model_output
                elif hidden_states_only:
                    logits = self._model_adapter.project_logits(
                        self._forward_model,
                        model_output,
                        logits_indices=logits_layout.indices,
                    )
                    if collect_mm_hidden:
                        target_hidden_states = model_output.reshape(
                            -1, model_output.shape[-1]
                        )
                else:
                    logits = self._extract_logits(model_output)
                del model_output
            elif self.pp is not None and self.pp.size > 1:
                # Pipeline-parallel stage. The PP-aware wrapper owns the forward
                # (recv the upstream hidden state if not first -> this stage's
                # layer slice -> final norm + head on the last stage). The runner
                # owns the downstream send: only the last stage has logits; every
                # other stage hands its raw hidden state to pipeline_send, whose
                # lazy op is forced by the async_eval below.
                assert self._pp_model is not None
                stage_output = self._pp_model(input_ids, cache=offset_caches)
                if self.pp.is_last:
                    logits = self._extract_logits(stage_output)
                else:
                    logits = None
                    pp_send_handle = pipeline_send(stage_output, self.pp)
                target_hidden_states = None
            else:
                # Intermediate-only prefill steps sample nothing: no chunk of
                # theirs contributes a token, so the lm_head projection over
                # the whole chunk (and the sampling sync) is pure waste. The
                # adapter runs the model without the projection — the KV and
                # GDN cache writes are the step's real output. Any installed
                # drafter is excluded outright: propose() runs unconditional
                # per-step bookkeeping (finished-id pruning, pending-draft
                # resolution) that the no-logits short-circuit would skip.
                intermediate_only = (
                    not decode_reqs
                    and bool(prefill_reqs)
                    and all(pr.prompt_len is None for pr in prefill_reqs)
                    and self._drafter is None
                )
                tp_model = (
                    self._model_adapter.tensor_parallel_model(self._forward_model)
                    if not self._is_tp_output_rank
                    else None
                )
                # Only the output rank consumes logits. A sharded head still
                # needs both ranks to participate in the vocabulary gather.
                skip_replicated_head = (
                    tp_model is not None and not tp_model.vocabulary_is_sharded
                )
                if self._intermediate_forward_supported and (
                    skip_replicated_head
                    or (
                        (intermediate_only or skip_logits)
                        and not needs_prompt_logprob_rows
                    )
                ):
                    intermediate_hidden = self._model_adapter.intermediate_forward(
                        self._forward_model, input_ids, cache=offset_caches
                    ).hidden_states
                    logits = None
                    target_hidden_states = None
                else:
                    if not needs_prompt_logprob_rows:
                        logits_layout = self._paged_logits_layout(
                            cu_seqlens,
                            num_decode_segments=len(decode_segments),
                        )
                    if (
                        logits_layout.indices is not None
                        and ctx is not None
                        and self._can_limit_qwen4_final_rows(
                            ctx, prefill_reqs, decode_reqs, collect_target_hidden_states
                        )
                    ):
                        ctx.qwen4_final_tail_rows = 256
                    if (
                        ctx is not None
                        and self.hybrid_runtime_plan is not None
                        and self.hybrid_runtime_plan.qsa_indexer is not None
                        and self.vllm_config.speculative_config is None
                        and self._drafter is None
                        and ctx.is_single_text_decode
                    ):
                        ctx.prepare_qwen4_decode()
                        ctx.qwen4_input = self._decode_pipeline.prepared_input
                    if (
                        ctx is not None
                        and logits_layout.indices is not None
                        and not ctx.all_rows_consumed
                        and not decode_reqs
                        and len(prefill_reqs) == 1
                        and ctx.segment_positions is None
                        and is_qwen4_dflash(self.vllm_config.speculative_config)
                        and getattr(self._model_adapter, "dflash_layers", ())
                        and max(self._model_adapter.dflash_layers) < self.num_layers - 1
                        and self.hybrid_runtime_plan is not None
                        and self.hybrid_runtime_plan.qsa_indexer is not None
                        and not self._is_mm_request(prefill_reqs[0].req_id)
                        and not self._lora.step_uses_adapter
                        and ctx.cu_seqlens[-1] > 256
                    ):
                        ctx.qwen4_final_tail_rows = 256
                    target_output = self._target_forward(
                        input_ids,
                        cache=offset_caches,
                        collect_hidden_states=collect_target_hidden_states,
                        logits_indices=logits_layout.indices,
                    )
                    logits = target_output.logits
                    if (
                        not prefill_reqs
                        and isinstance(self._drafter, Qwen4MTPProposer)
                        and self._drafter.tree_budget is not None
                    ):
                        logits = self._drafter.tree_budget.mark(logits, start=False)
                    target_hidden_states = target_output.hidden_states
                    target_aux_hidden_states = target_output.aux_hidden_states
                    del target_output
        finally:
            clear_context()

        if self._device_pairs is not None and self._device_pairs.next_rows is not None:
            _, decode_segments, scheduler_output = bind_async_pairs(
                self._device_pairs, decode_segments, scheduler_output
            )
        if prefill_reqs and (not stage_early or ctx.ple_after_lookup is not None):
            self._stage_next_ple(prefill_reqs)

        state_submitted = False
        greedy_verification = None
        if has_pooling_work:
            assert pooling_hidden_states is not None
            self._submit_paged_forward_outputs(pooling_hidden_states)
        elif intermediate_hidden is not None:
            # Force backbone collectives and KV/GDN writes even without logits.
            self._submit_paged_forward_outputs(intermediate_hidden)
        elif pp_send_handle is not None:
            # Non-last pipeline stage: no logits, just push the hidden state to
            # the next stage, plus any runtime-owned forward side effects.
            self._submit_paged_forward_outputs(pp_send_handle)
        else:
            assert logits is not None
            # Runtime-owned forward side effects may not be forced by
            # evaluating logits alone, so submit the complete output set.
            forward_outputs = [logits]
            forward_outputs.extend(target_aux_hidden_states)
            if target_hidden_states is not None:
                forward_outputs.append(target_hidden_states)
                if (
                    not prefill_reqs
                    and not split_mixed
                    and (ctx is None or ctx.draft_tree is None)
                    and not scheduler_output.has_structured_output_requests
                    and (self.tp is None or self.tp.size == 1)
                ):
                    greedy_verification = (
                        self._spec_decode_controller.prepare_qwen4_greedy(
                            logits, decode_reqs, decode_segments
                        )
                    )
                    if greedy_verification is not None:
                        forward_outputs.append(greedy_verification)
            decision_tree = (
                self._drafter.tree_current
                if isinstance(self._drafter, Qwen4MTPProposer)
                and not (split_mixed and prefill_reqs)
                else None
            )
            if decision_tree is not None:
                greedy_verification = decision_tree.submit(
                    logits, decode_reqs, self._vocab_size, self._next_native_sample_key
                )
                forward_outputs.append(greedy_verification)
            if (
                not prefill_reqs
                and not split_mixed
                and (plain := self._plain_decode_runtime(len(decode_reqs))) is not None
            ):
                # Write deferred GDN and PLE rows before submission. CacheViews
                # track these writes on the shared region, so exporting each
                # layer alias again would only fragment command buffers.
                plain.state_manager.apply_pending_states()
                plain.storage.depend(forward_outputs)
                mx.async_eval(*forward_outputs, *plain.storage.buffers)
                state_submitted = True
            else:
                self._submit_paged_forward_outputs(*forward_outputs)
            if decision_tree is not None and not split_mixed:
                self._drafter.dispatch_tree_ahead(
                    decision_tree, target_hidden_states, decode_reqs
                )
            elif not prefill_reqs and not split_mixed:
                greedy_verification = self._submit_pair_drafts(
                    decode_segments,
                    decode_reqs,
                    scheduler_output,
                    logits,
                    target_hidden_states,
                    greedy_verification,
                )

        # `cu_seqlens` keeps describing the packed hidden states, which the
        # pooler and the Gemma4 MTP proposer index; `logits_layout.cu_seqlens`
        # describes the tensor the head actually produced.
        return _PagedForwardState(
            batch=batch,
            prefill_reqs=prefill_reqs,
            decode_reqs=decode_reqs,
            scheduler_output=scheduler_output,
            logits=logits,
            target_hidden_states=target_hidden_states,
            target_aux_hidden_states=target_aux_hidden_states,
            pooling_hidden_states=pooling_hidden_states,
            cu_seqlens=cu_seqlens,
            logits_cu_seqlens=logits_layout.cu_seqlens,
            decode_segments=decode_segments,
            num_decode_tokens=num_decode_tokens,
            mm_prefill_deltas=mm_prefill_deltas,
            intermediate_only=intermediate_only,
            greedy_verification=greedy_verification,
            state_submitted=state_submitted,
        )

    def _stage_next_ple(self, prefill_reqs: list[PrefillRequest]) -> None:
        try:
            self._prefetch_ple_chunks(prefill_reqs)
        except Exception:
            logger.warning(
                "PLE gather-ahead failed; using synchronous reads", exc_info=True
            )

    def _prefetch_ple_chunks(self, prefill_reqs: list[PrefillRequest]) -> None:
        """Gather predicted prompt rows before submitting this step to the GPU."""
        runtime = self._paged_attention_runtime
        if (
            not prefill_reqs
            or self._is_pooling
            or not isinstance(runtime, HybridPagedAttentionRuntime)
            or (self.pp is not None and self.pp.size > 1)
            or (self.tp is not None and self.tp.size > 1)
        ):
            return
        prefetchers = getattr(runtime, "ple_prefetchers", ())
        if not prefetchers:
            return
        budget_left = self.scheduler_config.max_num_batched_tokens
        share = budget_left
        if (
            getattr(self.scheduler_config, "scheduler_cls", None)
            == ASYNC_MTP_CHUNK_SCHEDULER
        ):
            # Mirror the prompt split so one long prefix cannot consume all
            # staged rows. Predictions are checked by row ID on consumption.
            share = max(1, budget_left // len(prefill_reqs))
        chunks = []
        for pr in prefill_reqs:
            if budget_left <= 0:
                break
            if self._is_mm_request(pr.req_id):
                continue
            state = self._request_states[pr.req_id]
            chunk = next_prefill_chunk(
                state.token_ids,
                state.prompt_len,
                pr.start_pos,
                len(pr.token_ids),
                runtime.ngram_context_len,
                budget=min(share, budget_left),
            )
            if chunk is not None:
                chunks.append(chunk)
                budget_left -= len(chunk[0])
        if chunks:
            for wrapper in prefetchers:
                wrapper.prefetch(chunks)

    def _can_prefetch_ple_decode(self) -> bool:
        runtime = self._paged_attention_runtime
        return (
            isinstance(runtime, HybridPagedAttentionRuntime)
            and getattr(runtime, "ple_decode", None) is not None
            and self.vllm_config.speculative_config is None
            and self._drafter is None
            and (self.tp is None or self.tp.size == 1)
            and (self.pp is None or self.pp.size == 1)
            and envs.VLLM_METAL_QWEN4_PLE_ASYNC_ROWS
        )

    def _prefetch_ple_decode(
        self, state: RequestState, read_token: Callable[[], int]
    ) -> Future[int] | None:
        runtime = self._paged_attention_runtime
        assert isinstance(runtime, HybridPagedAttentionRuntime)
        assert runtime.ple_decode is not None
        # The last slot is the new token or its placeholder. The previous
        # pipeline slot has already been backfilled by submit().
        history = state.token_ids[-runtime.ngram_context_len - 1 : -1]
        try:
            return runtime.ple_decode.prefetch_decode(read_token, history)
        except Exception:
            logger.warning(
                "PLE decode prefetch unavailable, using synchronous reads",
                exc_info=True,
            )
            return None

    def _prepare_ngram_context(
        self,
        req_ids: list[str],
        step_positions: list[tuple[int, int]],
        context_len: int,
    ) -> list[list[int]]:
        """Read the committed token tail before each packed query."""
        return [
            self._request_states[req_id].token_ids[max(0, start - context_len) : start]
            for req_id, (start, _) in zip(req_ids, step_positions, strict=True)
        ]

    def _evaluate_pipeline_gate(
        self, scheduler_output: SchedulerOutput
    ) -> PipelineGateDecision:
        """Collect value-independent step facts and gate the decode pipeline."""
        cached_reqs = scheduler_output.scheduled_cached_reqs
        has_prefill_phase = False
        has_mm_decode = False
        states_missing = False
        decode_req_ids: list[str] = []
        decode_params: list[SamplingParams] = []
        decode_output_lengths: list[int] = []
        for req_id in cached_reqs.req_ids:
            state = self._request_states.get(req_id)
            if state is None:
                states_missing = True
                break
            if state.generated_tokens == 0:
                has_prefill_phase = True
                continue
            if state.mrope_position_delta is not None:
                has_mm_decode = True
            decode_req_ids.append(req_id)
            if state.sampling_params is not None:
                decode_params.append(state.sampling_params)
                decode_output_lengths.append(len(state.token_ids) - state.prompt_len)

        adapter = self._multimodal_adapter
        mm_forward_forced = self._mm_forward_forced(adapter)
        spec = self.vllm_config.speculative_config
        dynamic_ngram = (
            self._spec_decode_controller.async_ngram
            and self._drafter is not None
            and spec is not None
            and bool(spec.num_speculative_tokens_per_batch_size)
        )
        if dynamic_ngram:
            # K controls the next proposal. Even when it is zero, this step
            # may own unresolved slots from the last proposal, or need the
            # proposer's finished-request cleanup.
            has_spec_work = bool(
                scheduler_output.num_spec_tokens_to_schedule
                or scheduler_output.scheduled_spec_decode_tokens
                or scheduler_output.finished_req_ids
            )
        else:
            has_spec_work = bool(
                self._spec_decode_controller.active_spec_decode_tokens(scheduler_output)
            )
        capabilities = RunnerCapabilities(
            pipeline_enabled=envs.VLLM_METAL_DECODE_PIPELINE,
            use_async_scheduling=self.use_async_scheduling,
            paged_runtime_active=self._paged_attention_runtime is not None,
            is_pooling=self._is_pooling,
            pp_active=self.pp is not None and self.pp.size > 1,
            hybrid_without_lazy_gdn=(
                self.hybrid_runtime_plan is not None
                and self.hybrid_runtime_plan.family.label == "gdn"
                and not envs.VLLM_METAL_GDN_LAZY_KERNELS
            ),
            spec_decode_always_active=(spec is not None or self._drafter is not None)
            and not dynamic_ngram,
            uniproc_executor=(
                self.vllm_config.parallel_config.distributed_executor_backend == "uni"
            ),
        )
        step = SchedulerStepShape(
            has_new_requests=(
                bool(scheduler_output.scheduled_new_reqs) or states_missing
            ),
            has_prefill_phase_requests=has_prefill_phase,
            has_preempted_requests=bool(scheduler_output.preempted_req_ids),
            has_encoder_inputs=bool(scheduler_output.scheduled_encoder_inputs),
            has_spec_work=has_spec_work,
            has_structured_output=scheduler_output.has_structured_output_requests,
            has_mm_decode=has_mm_decode or mm_forward_forced,
            decode_req_ids=tuple(decode_req_ids),
        )
        allow_logprobs = not dynamic_ngram
        deferred_vocab_size = None if dynamic_ngram else self._vocab_size
        sampling = SamplingShape(
            native_greedy=(
                not states_missing
                and params_allow_native_greedy(
                    decode_params,
                    decode_output_lengths,
                    allow_logprobs=allow_logprobs,
                    deferred_vocab_size=deferred_vocab_size,
                )
            ),
            native_random=(
                self._native_sampling_enabled
                and not dynamic_ngram
                and not states_missing
                and params_allow_native_random(
                    decode_params,
                    decode_output_lengths,
                    allow_seed=True,
                    allow_logprobs=allow_logprobs,
                    deferred_vocab_size=deferred_vocab_size,
                )
            ),
        )
        return self._decode_pipeline.evaluate_gate(capabilities, step, sampling)

    def _next_native_sample_key(self) -> mx.array:
        """Derive a fresh key without retaining a lazy MLX RNG dependency.

        The zero-based counter advances per native sampling sub-batch with
        unseeded random rows (decode and prefill count separately). Greedy,
        seeded-only and torch calls do not advance it. Deferred sampling
        advances at graph construction, never again at resolution. Qwen4
        pairs instead preview keys and advance once at commit.
        """
        if not self._native_sampling_enabled:
            raise RuntimeError(
                "native sampling key requested while native sampling is disabled "
                "— gate desync."
            )
        key = native_sampling_key(
            self.model_config.seed, self._native_sampling_step, domain="engine"
        )
        self._native_sampling_step += 1
        return key

    def _draw_paged_samples(
        self,
        state: _PagedForwardState,
        logits: mx.array,
        grammar_output: GrammarOutput | None,
    ) -> tuple[list[list[int]], dict[int, LogprobsLists], _SamplingResult]:
        """Draw for the output rank, preserving the singleton verifier path."""
        decode_reqs = state.decode_reqs
        decode_segments = state.decode_segments
        if (
            isinstance(self._drafter, Qwen4MTPProposer)
            and self._drafter.tree_current is not None
        ):
            tree = self._drafter.tree_current
            if grammar_output is not None or tree.segments is not decode_segments:
                raise RuntimeError("Mismatched MTP tree verification")
            emitted = tree.accepted()
            if tree.branched and not tree.dynamic:
                self._drafter.tree_budget.calibrate(tree, emitted)
            if state.prefill_reqs:
                return (
                    emitted,
                    {},
                    sample_prefill_tokens(
                        logits,
                        state.prefill_reqs,
                        state.logits_cu_seqlens,
                        len(decode_segments),
                        self._sampler,
                        vocab_size=self._vocab_size,
                        next_native_rng_key=self._next_native_sample_key,
                    ),
                )
            return emitted, {}, _SamplingResult([])
        if state.greedy_verification is not None and grammar_output is None:
            if len(decode_reqs) > 1 or not is_greedy_temperature(
                decode_reqs[0][1].sampling_params
            ):
                values = state.greedy_verification.tolist()
                if -1 in values:
                    raise RuntimeError(
                        "Scheduled Qwen MTP token differs from the proposal"
                    )
                emitted = []
                for i, ((_, request), segment) in enumerate(
                    zip(decode_reqs, decode_segments, strict=True)
                ):
                    ids = values[2 * i : 2 * i + 2]
                    if ids[0] != segment.draft_token_ids[0]:
                        ids = ids[:1]
                    emitted.append(committed_greedy_ids(request, ids, "per_row"))
                # Pair draws preview two keys. Only a committed unseeded
                # bonus occupies the second sub-batch in the engine stream.
                draws = max(
                    (
                        len(row)
                        for row, (_, req) in zip(emitted, decode_reqs, strict=True)
                        if req.sampling_params.seed is None
                        and not is_greedy_temperature(req.sampling_params)
                    ),
                    default=0,
                )
                if draws and self._spec_decode_controller.draft_sampler is None:
                    self._native_sampling_step += draws
                return emitted, {}, _SamplingResult([])
            accepted, token = cast(list[int], state.greedy_verification.tolist())
            drafts = decode_segments[0].draft_token_ids
            ids = committed_greedy_ids(
                decode_reqs[0][1],
                [*drafts[:accepted], token],
                envs.VLLM_METAL_QWEN4_MTP_COMMIT,
            )
            return [ids], {}, _SamplingResult([])
        num_decode_tokens = state.num_decode_tokens
        num_decode_segments = len(decode_segments)
        prefill_reqs = state.prefill_reqs
        logits_cu_seqlens = state.logits_cu_seqlens
        scheduler_output = state.scheduler_output
        has_scheduled_drafts = any(
            segment.draft_token_ids for segment in decode_segments
        )
        vocab_size = self._vocab_size
        # Sampled verification follows the same backend choice as ordinary decode.
        next_native_rng_key = (
            self._next_native_sample_key
            if self._native_sampling_enabled
            and grammar_output is None
            and not scheduler_output.has_structured_output_requests
            else None
        )
        decode_token_ids: list[list[int]] = [[] for _ in decode_reqs]
        decode_logprobs_rows: dict[int, LogprobsLists] = {}
        if has_scheduled_drafts:
            spec_items = [
                (i, req, segment)
                for i, (req, segment) in enumerate(
                    zip(decode_reqs, decode_segments, strict=True)
                )
                if segment.draft_token_ids
            ]
            if spec_items:
                spec_token_ids, spec_scores = self._spec_decode_controller.verify(
                    logits,
                    [req for _, req, _ in spec_items],
                    [segment for _, _, segment in spec_items],
                    batch_decode_count=len(decode_reqs),
                    sampler=self._sampler,
                    vocab_size=vocab_size,
                    next_native_rng_key=next_native_rng_key,
                )
                for spec_index, ((decode_index, _, _), sampled_ids) in enumerate(
                    zip(spec_items, spec_token_ids, strict=True)
                ):
                    decode_token_ids[decode_index] = sampled_ids
                    if spec_index in spec_scores:
                        decode_logprobs_rows[decode_index] = spec_scores[spec_index]

            plain_items = [
                (i, req, segment)
                for i, (req, segment) in enumerate(
                    zip(decode_reqs, decode_segments, strict=True)
                )
                if not segment.draft_token_ids
            ]
            if plain_items:
                plain_logits = mx.stack(
                    [logits[0, segment.start_row, :] for _, _, segment in plain_items]
                )
                plain_batch = SamplingBatch.from_decode_states(
                    [state for _, (_, state), _ in plain_items], vocab_size=vocab_size
                )
                plain_result = sample_from_logits(
                    plain_logits,
                    plain_batch,
                    self._sampler,
                    next_native_rng_key=next_native_rng_key,
                )
                for plain_index, (decode_index, _, _) in enumerate(plain_items):
                    decode_token_ids[decode_index] = [
                        plain_result.token_ids[plain_index]
                    ]
                    if plain_result.logprobs is not None:
                        decode_logprobs_rows[decode_index] = (
                            plain_result.logprobs.slice_request(plain_index, 1)
                        )
        else:
            decode_result = sample_decode_tokens(
                logits,
                decode_reqs,
                num_decode_tokens,
                self._sampler,
                vocab_size=vocab_size,
                next_native_rng_key=next_native_rng_key,
            )
            decode_token_ids = [[token_id] for token_id in decode_result.token_ids]
            if decode_result.logprobs is not None:
                decode_logprobs_rows = {
                    i: decode_result.logprobs.slice_request(i, 1)
                    for i in range(len(decode_reqs))
                }
        prefill_result = sample_prefill_tokens(
            logits,
            prefill_reqs,
            logits_cu_seqlens,
            num_decode_segments,
            self._sampler,
            vocab_size=vocab_size,
            next_native_rng_key=next_native_rng_key,
        )

        return decode_token_ids, decode_logprobs_rows, prefill_result

    def _sample_paged_batch(
        self,
        grammar_output: GrammarOutput | None = None,
    ) -> tuple[_ExecutionBatch, SchedulerOutput]:
        """Eval logits, sample tokens, and postprocess paged batch.

        Consumes state stashed by ``_start_paged_forward``.
        Returns ``(batch, scheduler_output)`` for the caller to finalize.
        """
        paged_state = self._execute_model_state
        assert paged_state is not None
        self._execute_model_state = None
        batch = paged_state.batch
        prefill_reqs = paged_state.prefill_reqs
        decode_reqs = paged_state.decode_reqs
        scheduler_output = paged_state.scheduler_output
        logits = paged_state.logits
        target_hidden_states = paged_state.target_hidden_states
        pooling_hidden_states = paged_state.pooling_hidden_states
        cu_seqlens = paged_state.cu_seqlens
        # Everything indexing `logits` uses these; `cu_seqlens` stays the packed
        # hidden-state layout the pooler and MTP proposer index.
        logits_cu_seqlens = paged_state.logits_cu_seqlens
        decode_segments = paged_state.decode_segments
        num_decode_segments = len(decode_segments)
        mm_prefill_deltas = paged_state.mm_prefill_deltas
        self._draft_token_ids = None

        if pooling_hidden_states is not None:
            assert self._pooling_backend is not None
            decoder_pooling_backend = cast(
                DecoderPoolingBackend,
                self._pooling_backend,
            )
            mx.eval(pooling_hidden_states)
            pooling_batch = batch.decoder_pooling_batch(
                cu_seqlens,
                num_decode_segments,
            )
            pooler_outputs = decoder_pooling_backend.pool_packed(
                pooling_hidden_states,
                pooling_batch,
            )
            for entry, pooler_output in zip(
                batch.paged_prefill_entries,
                pooler_outputs,
                strict=True,
            ):
                batch.set_output(entry.output_idx, [], None, pooler_output)
            return batch, scheduler_output

        if paged_state.intermediate_only:
            # Intermediate-only prefill step: nothing to sample — outputs were
            # pre-filled empty, and skipping the sample applies even when the
            # full forward ran (unsupported adapter), so seeded RNG never
            # advances on a discarded token.
            if decode_reqs or any(
                entry.result_mode != "intermediate"
                for entry in batch.paged_prefill_entries
            ):
                raise RuntimeError(
                    "Intermediate-only step has rows that must sample — "
                    "routing desynced."
                )
            self._gather_prefill_prompt_logprobs(
                batch,
                prefill_reqs,
                logits,
                logits_cu_seqlens,
                num_decode_segments,
            )
            for pr in prefill_reqs:
                self._paged_request_seq_lens[pr.req_id] = pr.start_pos + len(
                    pr.token_ids
                )
            return batch, scheduler_output

        tp_active = self.tp is not None and self.tp.size > 1
        num_rows = len(decode_reqs) + len(prefill_reqs)
        offered_rows: list[list[int]] = []
        if self._is_tp_output_rank:
            try:
                assert logits is not None
                # An intermediate chunk consumes its hidden rows on the same
                # stream. The draft projections are the first consumer.
                defer_prompt = (
                    not decode_reqs
                    and prefill_reqs
                    and not tp_active
                    and grammar_output is None
                    and isinstance(self._drafter, Qwen4MTPProposer)
                    and self._drafter._can_stream_prompt
                    and all(pr.prompt_len is None for pr in prefill_reqs)
                )
                if target_hidden_states is not None and not defer_prompt:
                    decision = paged_state.greedy_verification
                    mx.eval(
                        decision
                        if decision is not None and grammar_output is None
                        else logits,
                        target_hidden_states,
                    )
                elif grammar_output is not None:
                    mx.eval(logits)
                if grammar_output is not None:
                    logits = self._structured_output_applier.apply_paged(
                        scheduler_output,
                        grammar_output,
                        decode_reqs,
                        prefill_reqs,
                        logits_cu_seqlens,
                        num_decode_segments,
                        logits,
                        decode_segments=decode_segments,
                    )
                decode_token_ids, decode_logprobs_rows, prefill_result = (
                    self._draw_paged_samples(paged_state, logits, grammar_output)
                )
                self._gather_prefill_prompt_logprobs(
                    batch, prefill_reqs, logits, logits_cu_seqlens, num_decode_segments
                )
                if tp_active:
                    if len(decode_token_ids) != len(decode_reqs):
                        raise ValueError(
                            "TP sampler returned the wrong decode row count"
                        )
                    offered_rows = decode_token_ids + [
                        [token] if pr.prompt_len is not None else []
                        for token, pr in zip(
                            prefill_result.token_ids, prefill_reqs, strict=True
                        )
                    ]
            except Exception:
                if tp_active:
                    announce_sample_failure(num_rows, native_tp=self.tp)
                raise
        else:
            decode_logprobs_rows = {}
            prefill_result = _SamplingResult([])
            offered_rows = [[]] * num_rows

        if tp_active:
            # Packing errors already report failure. A transport error must not
            # trigger a second collective on the same group.
            token_rows = broadcast_sampled_tokens(offered_rows, native_tp=self.tp)
            decode_token_ids = token_rows[: len(decode_reqs)]
            prefill_result = _SamplingResult(
                [row[0] if row else 0 for row in token_rows[len(decode_reqs) :]],
                prefill_result.logprobs,
            )
            if not self._is_tp_output_rank:
                self._gather_prefill_prompt_logprobs(
                    batch, prefill_reqs, logits, logits_cu_seqlens, num_decode_segments
                )

        if (
            isinstance(self._drafter, Qwen4MTPProposer)
            and self._drafter.tree_current is not None
        ):
            # Ingest the hidden states and tokens along the selected path,
            # including a non-contiguous sibling, never the flattened tree.
            tree = self._drafter.tree_current
            packed = target_hidden_states.reshape(-1, target_hidden_states.shape[-1])
            target_hidden_states = packed[tree.rows]
            if prefill_reqs:
                target_hidden_states = mx.concatenate(
                    [target_hidden_states, packed[paged_state.num_decode_tokens :]],
                    axis=0,
                )
        # ---- update decode state ----
        for i, (req_id, state) in enumerate(decode_reqs):
            sampled_ids = decode_token_ids[i]
            state.token_ids.extend(sampled_ids)
            state.generated_tokens += len(sampled_ids)
            self._paged_request_seq_lens[req_id] = self._paged_request_seq_lens.get(
                req_id,
                len(state.token_ids) - len(sampled_ids) - 1,
            ) + len(sampled_ids)

        # ---- update prefill seq lens ----
        for pr in prefill_reqs:
            self._paged_request_seq_lens[pr.req_id] = pr.start_pos + len(pr.token_ids)

        # ---- commit hybrid operator state at the accepted depth ----
        hybrid_runtime = self._paged_attention_runtime
        verify_state_roots: list[mx.array] | None = None
        if isinstance(hybrid_runtime, HybridPagedAttentionRuntime):
            if (
                isinstance(self._drafter, Qwen4MTPProposer)
                and target_hidden_states is not None
                and decode_reqs
                and not prefill_reqs
                and envs.VLLM_METAL_QWEN4_MTP_BATCH_RESCAN
            ):
                # Each row keeps its own accepted depth. Only the submission of
                # corrected state and the next proposal is shared across rows.
                verify_state_roots = []
            hybrid_runtime.commit_verify_state(
                decode_token_ids, draft_roots=verify_state_roots
            )

        # ---- postprocess: write results back into batch ----
        for i, entry in enumerate(batch.paged_prefill_entries):
            if entry.result_mode == "intermediate":
                batch.set_output(entry.output_idx, [])
                continue

            next_token = prefill_result.token_ids[i]
            logprobs = (
                prefill_result.logprobs.slice_request(i, 1)
                if prefill_result.logprobs is not None
                else None
            )
            prefill = prefill_reqs[i]

            batch.set_output(entry.output_idx, [next_token], logprobs)
            mm_delta = mm_prefill_deltas.get(prefill.req_id)
            req_state = self._request_states[prefill.req_id]
            req_state.token_ids.append(next_token)
            req_state.generated_tokens = len(req_state.token_ids) - req_state.prompt_len
            if mm_delta is not None:
                # Stash the freshly computed delta so the next decode round
                # routes through the mm path.
                req_state.mrope_position_delta = mm_delta

        for i, (req_id, _) in enumerate(batch.paged_decode_reqs):
            batch.add_output(req_id, decode_token_ids[i], decode_logprobs_rows.get(i))

        if (
            len(batch.req_ids) == 1
            and len(batch.sampled_tokens[0]) == 1
            and self._can_prefetch_ple_decode()
        ):
            token = batch.sampled_tokens[0][0]
            self._prefetch_ple_decode(
                self._request_states[batch.req_ids[0]], lambda: token
            )

        num_speculative_tokens = scheduler_output.num_spec_tokens_to_schedule
        prompt_checkpoints = getattr(scheduler_output, "metal_prompt_checkpoints", None)
        draft_ctx = ProposeContext(
            prompt_checkpoints={
                rid: cuts[-1][0] for rid, cuts in prompt_checkpoints.items()
            }
            if prompt_checkpoints
            else None,
            target_hidden_states=target_hidden_states,
            target_aux_hidden_states=paged_state.target_aux_hidden_states,
            decode_reqs=decode_reqs,
            decode_segments=decode_segments,
            decode_token_ids=decode_token_ids,
            prefill_reqs=prefill_reqs,
            prefill_token_ids=prefill_result.token_ids,
            prefill_result_modes=[
                entry.result_mode for entry in batch.paged_prefill_entries
            ],
            request_states=self._request_states,
            cu_seqlens=cu_seqlens,
            num_decode_segments=num_decode_segments,
            num_speculative_tokens=num_speculative_tokens,
            finished_req_ids=scheduler_output.finished_req_ids,
            draft_caps=self._hybrid_draft_caps(
                decode_segments, decode_token_ids, prefill_reqs
            ),
            verify_state_roots=verify_state_roots or (),
        )
        self._draft_token_ids = (
            self._drafter.propose(draft_ctx) if self._drafter is not None else None
        )

        return batch, scheduler_output

    def _hybrid_draft_caps(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        decode_token_ids: Sequence[Sequence[int]],
        prefill_reqs: Sequence[PrefillRequest],
    ) -> dict[str, int] | None:
        """Cap each request's next draft length at the state-block boundary.

        Under align-mode state caching a verify span that crosses into the
        next state block parks its span-final state on the block crossed
        INTO, leaving the crossed (now full) block's checkpoint at its
        pre-span depth, so a later prefix hit would restore stale GDN state.
        Keeping the span inside the block that starts it makes every
        checkpoint exact by construction. Per-request state modes (``none``)
        have no checkpoints to protect and return ``None``.
        """
        hybrid_runtime = self._paged_attention_runtime
        if not isinstance(hybrid_runtime, HybridPagedAttentionRuntime):
            return None
        stride = hybrid_runtime.state_checkpoint_stride
        if not stride or stride <= 1:
            return None
        caps: dict[str, int] = {}
        for segment, committed in zip(decode_segments, decode_token_ids, strict=True):
            next_span_start = segment.cache_start_pos + len(committed)
            caps[segment.req_id] = max(stride - (next_span_start % stride) - 1, 0)
        for pr in prefill_reqs:
            # The first verify span's rows start one past the prompt's last
            # row: the sampled token sits at start_pos + len(token_ids)
            # (mirroring _paged_request_seq_lens), so the boundary anchor is
            # that position, not the prompt's last row.
            next_span_start = pr.start_pos + len(pr.token_ids)
            caps[pr.req_id] = max(stride - (next_span_start % stride) - 1, 0)
        return caps or None

    def _gather_prefill_prompt_logprobs(
        self,
        batch: _ExecutionBatch,
        prefill_reqs: list[PrefillRequest],
        logits: mx.array | None,
        logits_cu_seqlens: list[int],
        num_decode_segments: int,
    ) -> None:
        """Score this step's prefill chunks for prompt-logprobs requests.

        Feeds each requesting chunk's logits rows to the tracker; a request's
        completed tensors land in ``batch.prompt_logprobs_dict`` on the chunk
        that finishes its prompt, which is the step the engine expects them
        (``ModelRunnerOutput.prompt_logprobs_dict``).
        """
        for i, prefill in enumerate(prefill_reqs):
            if not self._prompt_logprobs_tracker.wants(prefill.req_id):
                continue
            if not self._is_tp_output_rank:
                # Retire tracked prompt scores on the follower when the prompt ends.
                window = prompt_logprobs_window(
                    prefill.start_pos,
                    len(prefill.token_ids),
                    self._request_states[prefill.req_id].prompt_len,
                )
                if window.completes:
                    self._prompt_logprobs_tracker.discard([prefill.req_id])
                continue
            if logits is None:
                raise RuntimeError(
                    "Prompt logprobs requested but the forward produced no "
                    "logits — the intermediate-forward gate desynced."
                )
            full_prompt = prefill.full_prompt_token_ids
            if full_prompt is None:
                raise RuntimeError(
                    f"Prompt logprobs requested for {prefill.req_id!r} but "
                    "the prefill pack carries no full prompt — "
                    "_build_prefill_pack gating desynced."
                )
            seg_start = logits_cu_seqlens[num_decode_segments + i]
            seg_end = logits_cu_seqlens[num_decode_segments + i + 1]
            if seg_end - seg_start != len(prefill.token_ids):
                raise RuntimeError(
                    "Prompt logprobs requested but the head projected only "
                    f"{seg_end - seg_start} of {len(prefill.token_ids)} chunk "
                    "rows — the selective-logits gate desynced."
                )
            state = self._request_states[prefill.req_id]
            prompt_token_ids = full_prompt[: state.prompt_len]
            tensors = self._prompt_logprobs_tracker.observe_chunk(
                prefill.req_id,
                prompt_token_ids=prompt_token_ids,
                start_pos=prefill.start_pos,
                num_tokens=len(prefill.token_ids),
                chunk_logits=logits[0, seg_start:seg_end, :],
                logprobs_mode=self.model_config.logprobs_mode,
            )
            if tensors is not None:
                batch.prompt_logprobs_dict[prefill.req_id] = tensors

    def _register_new_request_mm_features(
        self, req_id: str, new_req: NewRequestData
    ) -> None:
        """Store scheduler-provided multimodal features for future encoder use."""
        if self.encoder_cache is None:
            return
        self.encoder_cache.remove_request(req_id)
        self.encoder_cache.add_request(req_id, new_req.mm_features)
        self.encoder_cache.set_lora_request(req_id, new_req.lora_request)

    def _pre_register_new_request_mm_features(
        self, new_reqs: list[NewRequestData]
    ) -> None:
        """Register mm_features for new requests before encoder dispatch.

        The vLLM scheduler can place a brand-new multimodal request and its
        first ``scheduled_encoder_inputs`` in the same ``SchedulerOutput``.
        Encoder dispatch looks the request's mm_features up by ``req_id``,
        so registration must happen before
        :meth:`_reject_scheduled_encoder_inputs`, not later inside
        :meth:`_handle_new_requests`.  Only the lightweight mm-features
        bookkeeping is moved up; per-request prefill scheduling remains in
        ``_handle_new_requests`` so the fail-fast checks still guard the
        real model work.
        """
        if self.encoder_cache is None:
            return
        for new_req in new_reqs:
            self._register_new_request_mm_features(new_req.req_id, new_req)

    def _remove_request_mm_features(self, req_id: str) -> None:
        """Drop request-scoped multimodal feature metadata."""
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)

    def _free_encoder_outputs(self, mm_hashes: list[str]) -> None:
        """Drop encoder outputs released by the scheduler."""
        if self.encoder_cache is None:
            return
        for mm_hash in mm_hashes:
            self.encoder_cache.free_encoder_cache(mm_hash)

    @staticmethod
    def _finished_req_ids(
        scheduler_output: SchedulerOutput,
    ) -> set[str]:
        """Return request ids whose runner-owned state should be evicted."""
        return scheduler_output.finished_req_ids

    def _reject_scheduled_encoder_inputs(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> None:
        """Dispatch to vision encoders or fail fast based on adapter state.

        Scheduled encoder inputs require a ready adapter and initialized
        paged attention runtime before the vision encoder runs.
        """
        if not scheduled_encoder_inputs:
            return
        adapter = self._multimodal_adapter
        if adapter is None or not adapter.forward_ready:
            raise RuntimeError(
                "Multimodal encoder dispatch requested but adapter is missing "
                "or not forward_ready; mm requests cannot run on this "
                "configuration."
            )
        if self._paged_attention_runtime is None:
            raise RuntimeError("Paged attention runtime is not initialized.")
        self._run_vision_encoders(scheduled_encoder_inputs)

    def _spec_decode_preflight_reqs(
        self,
        scheduler_output: SchedulerOutput,
    ) -> tuple[tuple[str, RequestState], ...]:
        """Return current decode requests without mutating runner state."""
        if self._paged_attention_runtime is None:
            return ()

        decode_reqs: list[tuple[str, RequestState]] = []
        for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
            state = self._request_states.get(req_id)
            if state is not None and state.generated_tokens > 0:
                decode_reqs.append((req_id, state))
        return tuple(decode_reqs)

    def _validate_spec_decode_supported(
        self,
        scheduler_output: SchedulerOutput,
    ) -> None:
        self._spec_decode_controller.validate_supported(
            scheduler_output,
            self._spec_decode_preflight_reqs(scheduler_output),
            is_hybrid=self.is_hybrid,
            use_async_scheduling=self.use_async_scheduling,
            speculative_config=self.vllm_config.speculative_config,
            hybrid_family=(
                self.hybrid_runtime_plan.family.label
                if self.hybrid_runtime_plan is not None
                else None
            ),
        )

    def _run_vision_encoders(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> None:
        """Run the vision encoder for scheduled features, stash by identifier.

        Skips features whose ``identifier`` already lives in
        ``encoder_cache.encoder_outputs`` (cache hit; the scheduler may
        re-list a feature across chunks).  Uncached features are batched into
        one ``adapter.encode_multimodal`` call so adapters can handle the
        scheduled encoder work for the whole step.
        """
        adapter = self._multimodal_adapter
        cache = self.encoder_cache
        if adapter is None or cache is None:
            return

        features_to_encode: list[MultiModalFeatureSpec] = []
        feature_req_ids: list[str] = []
        identifiers_to_encode: set[str] = set()
        for req_id, feature_indices in scheduled_encoder_inputs.items():
            mm_features = cache.mm_features.get(req_id)
            if mm_features is None:
                raise RuntimeError(
                    f"Scheduled encoder input for unregistered request "
                    f"{req_id!r}; encoder cache mm_features missing."
                )
            for idx in feature_indices:
                if idx < 0 or idx >= len(mm_features):
                    raise IndexError(
                        f"Encoder feature index {idx} out of range for "
                        f"request {req_id!r} with {len(mm_features)} features."
                    )
                feature = mm_features[idx]
                if (
                    feature.identifier in cache.encoder_outputs
                    or feature.identifier in identifiers_to_encode
                ):
                    continue
                features_to_encode.append(feature)
                feature_req_ids.append(req_id)
                identifiers_to_encode.add(feature.identifier)

        if not features_to_encode:
            return

        if not self._lora.encoder_enabled:
            self._encode_features(features_to_encode)
            return

        # Each request's features run through its own adapter's tower and
        # connector weights; the scheduler already keys their identifiers by
        # LoRA name, so cached outputs never cross adapters.
        groups: dict[int, tuple[LoRARequest | None, list[MultiModalFeatureSpec]]] = {}
        for feature, req_id in zip(features_to_encode, feature_req_ids, strict=True):
            lora_request = cache.lora_requests[req_id]
            lora_id = 0 if lora_request is None else lora_request.lora_int_id
            groups.setdefault(lora_id, (lora_request, []))[1].append(feature)
        for lora_request, features in groups.values():
            with self._lora.encoder_adapter(lora_request):
                # Evaluate before the slot changes: the outputs are lazy.
                self._encode_features(features, evaluate=True)

    def _encode_features(
        self, features: list[MultiModalFeatureSpec], *, evaluate: bool = False
    ) -> None:
        adapter = self._multimodal_adapter
        cache = self.encoder_cache
        assert adapter is not None and cache is not None
        outputs = adapter.encode_multimodal(features)
        if len(outputs) != len(features):
            raise RuntimeError(
                f"encode_multimodal returned {len(outputs)} outputs for "
                f"{len(features)} features; adapter must return one "
                "result per feature."
            )
        if evaluate:
            mx.eval(
                [
                    (output.hidden_states, output.deepstack_visual_embeds or [])
                    for output in outputs
                ]
            )
        for feature, output in zip(features, outputs, strict=True):
            cache.encoder_outputs[feature.identifier] = output

    def _admit_request(self, new_req: NewRequestData) -> RequestState:
        """Install scheduler history for a fresh or preempted request."""
        req_id = new_req.req_id
        validate_pooling_request(
            new_req,
            self.model_config,
            pooling_backend=self._pooling_backend,
        )
        sampling_params = new_req.sampling_params or SamplingParams()
        if new_req.lora_request is not None:
            self._lora.add_adapter(new_req.lora_request)

        mrope_position_delta = None
        if req_id in self._awaiting_readmission:
            # Preemption retains the old state for in-flight sampling. Only
            # readmission replaces its history with the scheduler's snapshot.
            preempted = self._request_states[req_id]
            generator = preempted.generator
            mrope_position_delta = preempted.mrope_position_delta
            self._awaiting_readmission.remove(req_id)
            self._paged_request_seq_lens.pop(req_id, None)
            self._mm_bidi_states.pop(req_id, None)
        else:
            generator = create_request_generator(sampling_params)

        state = RequestState(
            token_ids=list(new_req.prefill_token_ids),
            prompt_len=new_req.prompt_len,
            sampling_params=sampling_params,
            pooling_params=new_req.pooling_params,
            generator=generator,
            block_ids=self._copy_paged_block_ids(new_req.block_ids),
            lora_id=_lora_id_from_request_data(new_req),
            mrope_position_delta=mrope_position_delta,
            draft_prefix_hashes=getattr(new_req, "metal_prefix_hashes", None),
            num_computed_tokens=new_req.num_computed_tokens,
        )
        # generated_tokens stays zero until prefill completes, including when
        # replaying committed outputs, so cached chunks keep taking prefill.
        self._request_states[req_id] = state
        if self._paged_state_group_indices:
            self._state_block_ids_by_req[req_id] = self._copy_state_block_ids(
                new_req.block_ids
            )
        # Prompt logprobs are still owed only while no output exists.
        if (
            sampling_params.prompt_logprobs is not None
            and len(state.token_ids) == state.prompt_len
        ):
            self._prompt_logprobs_tracker.register(
                req_id, sampling_params.prompt_logprobs
            )
        return state

    def _handle_new_requests(
        self,
        batch: _ExecutionBatch,
        new_reqs: list[NewRequestData],
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Register new requests and collect their scheduled prefill chunks."""
        for new_req in new_reqs:
            req_id = new_req.req_id
            # mm_features were pre-registered before encoder dispatch in
            # ``execute_model``; no further bookkeeping needed here.
            state = self._admit_request(new_req)
            if not state.token_ids:
                batch.add_output(req_id, [0])
                continue
            self._collect_prefill_chunk(
                batch,
                req_id,
                state,
                new_req.num_computed_tokens,
                scheduler_output.num_scheduled_tokens[req_id],
            )

    def _update_pp_stage_states(self, scheduler_output: SchedulerOutput) -> None:
        """Advance cached request histories on a non-last pipeline stage.

        Non-last stages do not sample, so they mirror the scheduler token stream
        to keep cached steps able to run forward and send activations downstream.
        Cached-state presence is checked before model work; block ids are
        updated later from cached scheduler metadata.
        """
        cached = scheduler_output.scheduled_cached_reqs
        if not cached.new_token_ids:
            return
        for i, req_id in enumerate(cached.req_ids):
            state = self._request_states[req_id]
            new_token_ids = cached.new_token_ids[i]
            # Append only the tokens not already reflected in token_ids (mirrors
            # upstream's num_new_tokens; tolerates >1 sampled token per step).
            num_new = (
                cached.num_computed_tokens[i]
                + len(new_token_ids)
                - len(state.token_ids)
            )
            if num_new > 0:
                state.token_ids.extend(new_token_ids[-num_new:])
                state.generated_tokens = len(state.token_ids) - state.prompt_len

    def _update_cached_request_blocks(
        self,
        cached_reqs: CachedRequestData,
    ) -> None:
        """Apply scheduler-provided block updates for paged cached requests."""
        if self._paged_attention_runtime is None:
            return

        for i, req_id in enumerate(cached_reqs.req_ids):
            state = self._request_states[req_id]

            new_block_ids = cached_reqs.new_block_ids[i]
            if new_block_ids is not None:
                for group_index, group_block_ids in enumerate(
                    self._copy_paged_block_ids(new_block_ids)
                ):
                    state.block_ids[group_index].extend(group_block_ids)
                    if group_block_ids and state.page_revisions is not None:
                        snapshots = list(state.page_revisions)
                        snapshots[group_index] = snapshots[group_index].extend_snapshot(
                            group_block_ids
                        )
                        state.page_revisions = tuple(snapshots)
                if self._paged_state_group_indices:
                    req_state_ids = self._state_block_ids_by_req[req_id]
                    for group_index, group_block_ids in enumerate(
                        self._copy_state_block_ids(new_block_ids)
                    ):
                        req_state_ids[group_index].extend(group_block_ids)

    def _collect_prefill_chunk(
        self,
        batch: _ExecutionBatch,
        req_id: str,
        state: RequestState,
        computed_tokens: int,
        scheduled_tokens: int,
    ) -> None:
        """Queue the scheduled prefill chunk for an admitted request."""
        target_len = computed_tokens + scheduled_tokens
        is_intermediate = target_len < len(state.token_ids)
        output_idx = batch.add_output(req_id, [])
        batch.paged_prefill_entries.append(
            _PendingPrefillEntry(
                output_idx=output_idx,
                prefill=PrefillRequest(
                    req_id=req_id,
                    token_ids=state.token_ids[computed_tokens:target_len],
                    sampling_params=state.sampling_params,
                    pooling_params=state.pooling_params,
                    block_ids=state.block_ids,
                    generator=state.generator,
                    prompt_len=state.prompt_len if not is_intermediate else None,
                    start_pos=computed_tokens,
                    full_prompt_token_ids=None,
                    lora_id=state.lora_id,
                ),
                result_mode="intermediate" if is_intermediate else "final",
            )
        )

    def _collect_cached_requests(
        self,
        batch: _ExecutionBatch,
        cached_reqs: CachedRequestData,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Classify cached requests into prefill continuation or decode work."""
        if not cached_reqs.req_ids:
            return

        for idx, req_id in enumerate(cached_reqs.req_ids):
            state = self._request_states[req_id]

            if state.generated_tokens == 0:
                self._collect_prefill_chunk(
                    batch,
                    req_id,
                    state,
                    cached_reqs.num_computed_tokens[idx],
                    scheduler_output.num_scheduled_tokens[req_id],
                )
                continue

            # A previous verify can consume the final two output positions
            # after the scheduler has queued another anchor. Preserve its
            # output slot and lifecycle, but do not run a phantom query or
            # mix it with the remaining requests' paired verification.
            if (
                self._spec_decode_controller.async_qwen4
                and state.sampling_params is not None
                and state.sampling_params.max_tokens is not None
                and state.generated_tokens >= state.sampling_params.max_tokens
                and scheduler_output.num_scheduled_tokens[req_id] == 1
                # AsyncScheduler still expects sample_tokens when it has
                # reserved slots. A real peer must own a draft, so at
                # least one query remains in the forward after filtering.
                and scheduler_output.scheduled_spec_decode_tokens
                and req_id not in scheduler_output.scheduled_spec_decode_tokens
                and not scheduler_output.has_structured_output_requests
            ):
                batch.completed_async.add(req_id)
                batch.add_output(req_id, [])
                logger.info_once("Qwen4 skipped completed asynchronous anchor")
                continue
            batch.paged_decode_reqs.append((req_id, state))

    def _is_mm_request(self, req_id: str) -> bool:
        """Whether the request has multimodal features registered."""
        if self.encoder_cache is None:
            return False
        return bool(self.encoder_cache.mm_features.get(req_id))

    def _defer_draft_prefill(self, prefill: PrefillRequest) -> bool:
        # A hybrid cache hit can still leave almost a full state block
        # of work. Return the previous tokens before submitting that batch.
        if self._spec_decode_controller.async_qwen4:
            return True
        size = len(prefill.token_ids)
        if size >= _ASYNC_NGRAM_MIN_DEFERRED_PREFILL_TOKENS:
            return True
        # Submitting an interleaved chunk can still block delivery for
        # hundreds of milliseconds. Keep ordinary short prompts unchanged.
        return (
            size >= _MIN_DEFERRED_INTERLEAVED_CHUNK
            and (prefill.prompt_len is None or prefill.start_pos > 0)
            and self.scheduler_config.scheduler_cls == INTERLEAVED_NGRAM_SCHEDULER
        )

    def _build_prefill_pack(
        self,
        batch: _ExecutionBatch,
    ) -> list[PrefillRequest]:
        """Reconstruct full prompt context for paged prefill requests.

        Only the last text chunk samples. Qwen4 MTP consumes every
        intermediate chunk directly, so it needs no history copy. A
        separate draft model may need a snapshot to catch up.
        Multimodal requests need it at every chunk including the first —
        ``adapter.get_mrope_input_positions`` must see the whole prompt
        to compute correct M-RoPE positions for image placeholders before
        slicing the chunk-relevant range. Prompt-logprobs
        requests need it at every chunk too: each chunk's last row scores
        the first token of the *next* chunk, so the targets always reach
        one past this chunk's own tokens. Admission has already installed
        the full history in RequestState for every path.
        """
        prefill_pack: list[PrefillRequest] = []
        for entry in batch.paged_prefill_entries:
            prefill = entry.prefill
            full_prompt = None

            needs_full_prompt = (
                (
                    prefill.start_pos > 0
                    and (
                        prefill.prompt_len is not None
                        or not isinstance(self._drafter, Qwen4MTPProposer)
                    )
                )
                or self._is_mm_request(prefill.req_id)
                or self._prompt_logprobs_tracker.wants(prefill.req_id)
            )
            if needs_full_prompt:
                state = self._request_states.get(prefill.req_id)
                if state is None:
                    raise RuntimeError(
                        f"Need full prompt (start_pos={prefill.start_pos}, "
                        f"mm={self._is_mm_request(prefill.req_id)}) for "
                        f"request {prefill.req_id!r} but it has no "
                        f"RequestState. This is a state tracking bug."
                    )
                full_prompt = list(state.token_ids)

            prefill_pack.append(prefill._replace(full_prompt_token_ids=full_prompt))

        return prefill_pack

    def _run_encoder_pooling_batch(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput:
        assert self._pooling_backend is not None
        pooling_backend = cast(EncoderPoolingBackend, self._pooling_backend)
        batch = _ExecutionBatch()
        for output in pooling_backend.pool_scheduler_output(
            scheduler_output,
            self.model_config,
        ):
            batch.add_output(output.req_id, [], None, output.pooler_output)
        self._validate_scheduled_outputs(batch, scheduler_output)
        return batch.to_model_runner_output()

    def _validate_scheduled_outputs(
        self,
        batch: _ExecutionBatch,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Check that every scheduled request has a valid output slot."""
        if scheduler_output.total_num_scheduled_tokens <= 0:
            return

        missing_req_ids: list[str] = []
        unexpected_empty_req_ids: list[str] = []
        intermediate_req_ids = {
            entry.prefill.req_id
            for entry in batch.paged_prefill_entries
            if entry.result_mode == "intermediate"
        }
        for req_id in scheduler_output.num_scheduled_tokens:
            output_idx = batch.req_id_to_index.get(req_id)
            if output_idx is None:
                missing_req_ids.append(req_id)
                continue

            if (
                batch.sampled_tokens[output_idx]
                or batch.pooler_outputs[output_idx] is not None
            ):
                continue

            if (
                req_id not in intermediate_req_ids
                and req_id not in batch.completed_async
            ):
                unexpected_empty_req_ids.append(req_id)

        if missing_req_ids or unexpected_empty_req_ids:
            logger.error(
                "ModelRunner scheduled/output mismatch: scheduled=%d emitted=%d "
                "missing=%d unexpected_empty=%d",
                len(scheduler_output.num_scheduled_tokens),
                len(batch.req_ids),
                len(missing_req_ids),
                len(unexpected_empty_req_ids),
            )
            if missing_req_ids:
                logger.error("Missing scheduled req ids: %s", missing_req_ids[:16])
            if unexpected_empty_req_ids:
                logger.error(
                    "Unexpected empty outputs for req ids: %s",
                    unexpected_empty_req_ids[:16],
                )

    def _reconcile_request_lifecycle(
        self,
        evicted_req_ids: set[str],
        *,
        preempted_req_ids: set[str] | None = None,
        materialize_runtime_state: bool = True,
    ) -> None:
        """Reconcile runner metadata and runtime-owned recurrent state."""
        runtime = self._paged_attention_runtime

        for req_id in sorted(evicted_req_ids):
            finished = self._request_states.pop(req_id, None)
            if finished is not None and isinstance(self._drafter, Qwen4MTPProposer):
                self._drafter.finish_output(finished)

            self._remove_request_mm_features(req_id)

            # Block freeing is handled by the scheduler's kv_cache_manager.
            self._paged_request_seq_lens.pop(req_id, None)
            self._state_block_ids_by_req.pop(req_id, None)
            self._mm_bidi_states.pop(req_id, None)

        # In-progress prompt-logprobs state survives preemption (a resumed
        # request re-runs its prompt chunks over the same positions) and is
        # dropped only when the engine finishes the request.
        self._prompt_logprobs_tracker.discard(evicted_req_ids)

        if preempted_req_ids:
            self._awaiting_readmission.update(preempted_req_ids)
            # Keep sampling history until readmission, but release the position
            # grid. The next admission may replay a different token prefix.
            for req_id in preempted_req_ids:
                if (state := self._request_states.get(req_id)) is not None:
                    state.qsa_mrope = None
        self._awaiting_readmission -= evicted_req_ids

        invalidated = set(evicted_req_ids)
        if preempted_req_ids:
            invalidated.update(preempted_req_ids)

        # Discard draft KV validity tracking before eviction or recompute.
        if invalidated and self._drafter is not None:
            self._drafter.release_requests(invalidated)

        if runtime is not None:
            if invalidated:
                runtime.release_requests(invalidated)
            if materialize_runtime_state:
                runtime.materialize_pending_state()

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | None:
        """Fence local pair handoff even on failure or early exit."""
        try:
            return self._execute_with_pairs(scheduler_output)
        finally:
            held = self._held_roots
            self._next_pair_schedule = None
            self._held_roots = None
            self._device_pairs = None
            if held:
                mx.eval(*held)

    def _execute_with_pairs(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | None:
        """Execute model forward pass and submit to GPU.

        Paged sampling is deferred to ``sample_tokens``. A TP worker completes
        its distributed forward and cache writes here before host-side sampling.
        """
        if self._sample_failure is not None:
            raise RuntimeError(
                f"sample_tokens failed on the previous step ({self._sample_failure}), "
                "so its requests never received their sampled tokens; no further "
                "step can run"
            )
        unread_output = None
        pending = self._pending_draft_sample
        if pending is not None:
            self._pending_draft_sample = None
            # The next packed span needs the previous committed tokens and
            # their proposals before it can build its forward.
            self._next_pair_schedule = scheduler_output
            output = pending.resolve()
            self._next_pair_schedule = None
            if not pending.output_read:
                unread_output = output
        if self._pending_draft_forward is not None:
            raise RuntimeError("Deferred prefill reached the next step unsampled")
        if self.model is None:
            raise RuntimeError("Model not loaded")
        if self._uses_encoder_pooling_backend():
            return self._run_encoder_pooling_batch(scheduler_output)
        if self._diffusion is not None:
            return self._diffusion.execute_model(scheduler_output)

        # Gate the decode pipeline for this step BEFORE any state mutation:
        # an ineligible step must resolve the pending deferred sample first so
        # the synchronous path never observes a pending token placeholder.
        self._decode_pipeline.begin_step(self._evaluate_pipeline_gate(scheduler_output))

        self._free_encoder_outputs(scheduler_output.free_encoder_mm_hashes)
        evicted_req_ids = self._finished_req_ids(scheduler_output)
        cached_reqs = scheduler_output.scheduled_cached_reqs
        missing_cached_state_req_ids = [
            req_id
            for req_id in cached_reqs.req_ids
            if req_id in evicted_req_ids or req_id not in self._request_states
        ]
        has_scheduled_encoder_inputs = bool(scheduler_output.scheduled_encoder_inputs)
        draft_counts: dict[str, tuple[int, int]] | None = None
        spec_decode_error: Exception | None = None
        try:
            if self._spec_decode_controller.worker_drafts:
                if self._device_pairs is None:
                    proposals = self.take_draft_token_ids()
                else:
                    # Only lengths matter during layout. bind_async_pairs
                    # restores real draft IDs before any forward or sampling.
                    ids = list(self._device_pairs.rows)
                    proposals = DraftTokenIds(
                        req_ids=ids, draft_token_ids=[[0] for _ in ids]
                    )
                draft_counts = {}
                scheduler_output = resolve_async_drafts(
                    scheduler_output, proposals, draft_counts=draft_counts
                )
            self._validate_spec_decode_supported(scheduler_output)
        except (NotImplementedError, ValueError) as exc:
            spec_decode_error = exc
        will_fail_fast_before_model_work = (
            has_scheduled_encoder_inputs
            or spec_decode_error is not None
            or bool(missing_cached_state_req_ids)
        )

        # Scheduler cleanup is independent of whether this step's work is
        # supported. If the next check raises, old request state must still be
        # evicted and any pending GDN release must be materialized now.
        self._reconcile_request_lifecycle(
            evicted_req_ids,
            preempted_req_ids=scheduler_output.preempted_req_ids,
            materialize_runtime_state=will_fail_fast_before_model_work,
        )
        if missing_cached_state_req_ids:
            raise RuntimeError(
                "Scheduled cached request(s) have no RequestState: "
                f"{missing_cached_state_req_ids[:16]}. "
                "This is a scheduler/runner state desync."
            )
        # Pre-register mm_features so a new request whose first encoder input
        # lands in the same SchedulerOutput is already known to the encoder
        # cache when dispatch runs.
        self._pre_register_new_request_mm_features(scheduler_output.scheduled_new_reqs)
        self._reject_scheduled_encoder_inputs(scheduler_output.scheduled_encoder_inputs)
        if spec_decode_error is not None:
            raise spec_decode_error

        if has_kv_transfer_group():
            self._close_leaked_kv_connector_step()
            # Zero/CoW after connector loads would overwrite the loaded KV.
            self._apply_kv_block_updates(scheduler_output)
            self._block_updates_applied_to = scheduler_output
            if scheduler_output.total_num_scheduled_tokens == 0:
                # KV transfers must progress even on steps with no forward.
                # Apply the runtime releases queued by the reconcile above, as
                # every other execute_model exit does.
                runtime = self._paged_attention_runtime
                if runtime is not None:
                    runtime.materialize_pending_state()
                connector = self._kv_connector()
                connector.handle_preemptions(scheduler_output)
                return connector.no_forward(scheduler_output)
            # Handles preemptions before opening the step.
            self._kv_connector_start_step(scheduler_output)

        batch = _ExecutionBatch(draft_counts=draft_counts)
        self._handle_new_requests(
            batch, scheduler_output.scheduled_new_reqs, scheduler_output
        )

        # Non-last PP stages do not sample. Advance admitted histories from
        # the scheduler's broadcast before collecting cached work.
        if is_non_last_stage(self.pp):
            self._update_pp_stage_states(scheduler_output)

        self._update_cached_request_blocks(cached_reqs)
        self._collect_cached_requests(batch, cached_reqs, scheduler_output)

        if self._paged_attention_runtime is not None and batch.has_paged_work():
            prefill_pack = self._build_prefill_pack(batch)
            self._lora.prepare_step(
                self._paged_lora_routing(batch.paged_decode_reqs, prefill_pack)
            )
            forward_args = (
                batch,
                prefill_pack,
                batch.paged_decode_reqs,
                scheduler_output,
            )
            if (
                prefill_pack
                and unread_output is not None
                and any(unread_output.sampled_token_ids)
                and any(self._defer_draft_prefill(pr) for pr in prefill_pack)
            ):
                # UniProc dispatches the next batch inline before reading the
                # queued output. Keep prefill work out of that delivery path.
                if self._device_pairs is not None:
                    raise RuntimeError("Invalid resident MTP layout at prefill")
                self._pending_draft_forward = partial(
                    self._start_paged_forward, *forward_args
                )
                return None
            self._start_paged_forward(*forward_args)
            if self._is_pooling:
                batch, scheduler_output = self._sample_paged_batch(None)
                runtime = self._paged_attention_runtime
                if runtime is not None:
                    runtime.materialize_pending_state()
                self._validate_scheduled_outputs(batch, scheduler_output)
                return self._finalize_model_runner_output(batch)
            return None

        # Defensive invariant: the vLLM scheduler sets has_structured_output_requests
        # only when at least one SO request is present in the *current* scheduled
        # batch (not the global queue). Any such request on the paged path must
        # contribute a paged decode or prefill entry, so has_paged_work() must be
        # True. If this fires, a scheduler change broke that contract and the
        # bitmask would have been silently skipped on the synchronous tail.
        if (
            self._paged_attention_runtime is not None
            and scheduler_output.has_structured_output_requests
        ):
            raise RuntimeError(
                "Structured-output request present but no paged work was scheduled — "
                "invariant violated."
            )

        runtime = self._paged_attention_runtime
        if runtime is not None:
            runtime.materialize_pending_state()
        self._validate_scheduled_outputs(batch, scheduler_output)
        return self._finalize_model_runner_output(batch)

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Wait for GPU forward, sample tokens, and postprocess.

        Called by the vLLM v1 engine after ``execute_model`` returns ``None``.
        For the paged path, this is where the actual GPU synchronization,
        token sampling, and request state updates happen — allowing the
        scheduler to run while the GPU was computing the forward pass.
        On pipeline-eligible steps the sync itself is deferred one step:
        a lazy native sample is submitted and an async output is returned.
        """
        if (
            self._spec_decode_controller.worker_drafts
            and not self._decode_pipeline.step_eligible
            and envs.VLLM_METAL_DECODE_PIPELINE
            and (
                self._execute_model_state is not None
                or self._pending_draft_forward is not None
            )
        ):
            if self._pending_draft_sample is not None:
                raise RuntimeError("Async draft sampling was already submitted")
            # Let EngineCore deliver the previous batch while this forward is
            # still running. UniProc would otherwise sample this batch inline.
            output = DeferredSamplingOutput(
                partial(self._sample_tokens_with_failure_tracking, grammar_output)
            )
            self._pending_draft_sample = output
            return output
        return self._sample_tokens_with_failure_tracking(grammar_output)

    def _sample_tokens_with_failure_tracking(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        try:
            forward = self._pending_draft_forward
            if forward is not None:
                self._pending_draft_forward = None
                forward()
            return self._sample_tokens(grammar_output)
        except Exception as exc:
            # Under async scheduling the engine dispatches the next
            # execute_model before it reads this failure; that step raises it
            # instead of running on request state the sample never updated.
            # Store diagnostic text without retaining traceback frames.
            self._sample_failure = f"{type(exc).__name__}: {exc}"
            raise

    def _sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        # Paged path: wait for MLX forward, apply grammar bitmask, sample tokens.
        if self._execute_model_state is not None:
            # Pipeline parallelism: only the last stage holds logits and samples.
            # Non-last stages produced no logits (they piped their hidden state
            # downstream), so clear the stash and return an empty output — the
            # engine collects results from the last stage only.
            if is_non_last_stage(self.pp):
                # KV offloading with PP is rejected at config time. If that
                # is relaxed, this exit must also finish the connector step.
                assert self._kv_step_finished_req_ids is None
                self._execute_model_state = None
                runtime = self._paged_attention_runtime
                if runtime is not None:
                    runtime.materialize_pending_state()
                return EMPTY_MODEL_RUNNER_OUTPUT
            if self._decode_pipeline.step_eligible:
                if grammar_output is not None:
                    raise RuntimeError(
                        "Grammar output arrived on a pipeline-eligible step; "
                        "the gate must block structured-output steps."
                    )
                return self._submit_deferred_decode_sample()
            state = self._execute_model_state
            batch, scheduler_output = self._sample_paged_batch(grammar_output)
            runtime = self._paged_attention_runtime
            if runtime is not None and not self._retain_local_decode_state(
                runtime, state
            ):
                runtime.materialize_pending_state()
            self._validate_scheduled_outputs(batch, scheduler_output)
            return self._finalize_model_runner_output(batch)

        # Async scheduling: execute_model may have failed; return None so
        # vLLM can surface the original exception. It may have failed after
        # opening the connector step, so end that step here.
        self.finish_kv_connector_step()
        logger.error("sample_tokens called with no pending _execute_model_state.")
        return None

    def _continuing_pairs(self, state: _PagedForwardState) -> PendingDraftIds | None:
        nxt = self._next_pair_schedule
        drafts = self._draft_token_ids
        if (
            nxt is None
            or not self._spec_decode_controller.worker_drafts
            or not self._spec_decode_controller.async_qwen4
            or not isinstance(drafts, PendingDraftIds)
            or drafts.packed is None
            or state.greedy_verification is None
            or state.prefill_reqs
            or nxt.scheduled_new_reqs
            or nxt.finished_req_ids
            or nxt.preempted_req_ids
            or nxt.scheduled_encoder_inputs
            or nxt.has_structured_output_requests
            or nxt.new_block_ids_to_zero
            or nxt.kv_cache_block_copies
            or any(r in self._awaiting_readmission for r in drafts.rows)
            or any(
                blocks and any(blocks)
                for blocks in nxt.scheduled_cached_reqs.new_block_ids
            )
            or self._mm_forward_forced(self._multimodal_adapter)
        ):
            return None
        ids = tuple(drafts.rows)
        if (
            not ids
            or 2 * len(ids) > PLE_RESIDENT_HOST_MAX_TOKENS
            or drafts.packed.size != len(ids)
            or ids != tuple(nxt.scheduled_cached_reqs.req_ids)
            or ids != tuple(s.req_id for s in state.decode_segments)
            or not can_bind_async_pairs(nxt, ids)
            or any(
                self._request_states[r].mrope_position_delta is not None
                or self._is_mm_request(r)
                for r in ids
            )
        ):
            return None
        return drafts

    def _retain_local_decode_state(
        self, runtime: PagedAttentionRuntime, state: _PagedForwardState
    ) -> bool:
        if not isinstance(self._drafter, Qwen4MTPProposer):
            return False
        pairs = self._continuing_pairs(state)
        held = [] if pairs is not None else None
        success = (
            isinstance(runtime, HybridPagedAttentionRuntime)
            and not state.prefill_reqs
            and (
                state.greedy_verification is not None
                or (self._drafter.parked and envs.VLLM_METAL_GDN_LAZY_KERNELS)
            )
            and (
                not self.use_async_scheduling
                or self._spec_decode_controller.async_qwen4
            )
            # Only the connector bound to this runtime flushes pending
            # rows before gathering them. Other readers require a fence.
            and (
                not has_kv_transfer_group()
                or (
                    self._archive_connector is not None
                    and get_kv_transfer_group() is self._archive_connector
                )
            )
            and (self.tp is None or self.tp.size == 1)
            and (self.pp is None or self.pp.size == 1)
            and runtime.retain_decode_state(
                state.decode_segments,
                self._paged_request_seq_lens,
                retained=held,
            )
        )
        if success and pairs is not None:
            self._held_roots = held
            self._device_pairs = pairs
            self._draft_token_ids = None
        return success

    def _submit_deferred_decode_sample(self) -> MetalAsyncModelRunnerOutput:
        """Submit a lazy sample and defer its sync one step.

        All value-independent bookkeeping happens here so the next step's
        ``execute_model`` sees advanced ``generated_tokens`` / seq lens; the
        token VALUES land later via ``DecodePipeline.resolve`` through direct
        ``RequestState`` references (never through runner dicts).
        Seeded keys use the pre-increment ``generated_tokens`` count, matching
        the synchronous path's output length even before token backfill.
        """
        paged_state = self._execute_model_state
        assert paged_state is not None
        self._execute_model_state = None
        batch = paged_state.batch
        decode_reqs = paged_state.decode_reqs
        if paged_state.prefill_reqs or paged_state.num_decode_tokens != len(
            decode_reqs
        ):
            raise RuntimeError(
                "Deferred sampling requires a pure single-token decode batch "
                f"(prefills={len(paged_state.prefill_reqs)}, "
                f"decode_tokens={paged_state.num_decode_tokens}, "
                f"decode_reqs={len(decode_reqs)}) — gate desync."
            )
        logits = paged_state.logits
        assert logits is not None
        self._draft_token_ids = None

        params = [state.sampling_params for _, state in decode_reqs]
        mode = self.model_config.logprobs_mode
        scored_rows = [
            row for row, sp in enumerate(params) if needs_sample_logprobs(sp)
        ]
        runtime = self._paged_attention_runtime
        logits_2d = logits[0, : len(decode_reqs)]
        if scored_rows:
            # Match synchronous sampling when scores exclude padded LM-head columns.
            logits_2d = logits_2d[..., : self._vocab_size]
        processed = bool(scored_rows) and uses_processed_scores(mode)
        sample = SamplingBatch.native_sample(
            logits_2d,
            params,
            vocab_size=self._vocab_size,
            next_native_rng_key=(
                self._next_native_sample_key if self._native_sampling_enabled else None
            ),
            output_lengths=[state.generated_tokens for _, state in decode_reqs],
            allow_seed=True,
            allow_logprobs=True,
            return_processed_logits=processed,
        )
        tokens = sample.token_ids
        next_input = None
        # Queue scores from this draw before preparing the next forward.
        # Only the sampled IDs feed that forward's input.
        scores = None
        if scored_rows:
            score_logits = sample.processed_logits if processed else logits_2d
            assert score_logits is not None
            score_tokens = tokens
            if len(scored_rows) != len(params):
                rows = mx.array(scored_rows, dtype=mx.int32)
                score_logits = score_logits[rows]
                score_tokens = score_tokens[rows]
            scores = SamplingBatch.gather_native_scores(
                score_logits,
                score_tokens,
                [params[row] for row in scored_rows],
                logits_mode=returns_logits(mode),
            )
            mx.async_eval(tokens, scores.token_ids, scores.scores, scores.ranks)
        elif (
            len(params) == 1
            and self._can_prefetch_ple_decode()
            and is_greedy_temperature(params[0])
            and tokens.dtype == mx.uint32
        ):
            # Submit the existing device cast now. Subsequent graph construction
            # consumes only this row while the worker waits on the argmax.
            next_input = PreparedDecodeInput.from_tokens(tokens)
            mx.async_eval(tokens, next_input.ids)
        elif paged_state.state_submitted:
            # Submit the next input before the CPU publishes this batch.
            # The sampled row order stays immutable until output backfill.
            next_input = PreparedDecodeInput.from_tokens(tokens)
            mx.async_eval(tokens, next_input.ids)
        else:
            mx.async_eval(tokens)

        logprobs_rows = {row: index for index, row in enumerate(scored_rows)}

        entries: list[PendingBackfillEntry] = []
        for row, (req_id, state) in enumerate(decode_reqs):
            state.token_ids.append(PENDING_TOKEN_PLACEHOLDER)
            state.generated_tokens += 1
            # Same seq-len advance as the synchronous path (one new token);
            # the .get default matches its post-append equation.
            self._paged_request_seq_lens[req_id] = (
                self._paged_request_seq_lens.get(req_id, len(state.token_ids) - 2) + 1
            )
            output_idx = batch.add_output(req_id, [])
            entries.append(
                PendingBackfillEntry(
                    req_id=req_id,
                    state=state,
                    row=row,
                    token_index=len(state.token_ids) - 1,
                    output_idx=output_idx,
                    logprobs_row=logprobs_rows.get(row),
                )
            )

        if runtime is not None and not paged_state.state_submitted:
            runtime.materialize_pending_state()
        # Close the connector step at submit, not resolve. The close queues this
        # step's stores, and the next step submits them before their blocks are
        # reused. See tests/test_kv_offload_connector_step_order.py.
        take_results = self._kv_connector().transfer_results_taker()
        output = self._decode_pipeline.submit(
            PendingSampleStep(
                tokens=tokens,
                entries=tuple(entries),
                batch=batch,
                scheduler_output=paged_state.scheduler_output,
                kv_connector_output=self.finish_kv_connector_step(),
                take_kv_transfer_results=take_results,
                logprobs=scores,
                next_input=next_input,
            )
        )
        if next_input is not None and len(params) == 1:
            next_input.host_token = self._prefetch_ple_decode(
                decode_reqs[0][1], partial(get_ops().read_decode_token, tokens)
            )
        return output
