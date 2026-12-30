# SPDX-License-Identifier: Apache-2.0
"""Metal options, distributed layout validation and modality-specific scheduler policy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.config import (
    DSPARK_DRAFT_QUANTIZATION_KEY,
    DSPARK_DRAFT_QUANTIZATION_Q4,
    QWEN_MTP_DRAFTER_KEY,
    MetalConfig,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _apply_vision_sidecar_scheduler_policy(vllm_config: Any, model_config: Any) -> None:
    """Gemma 4 sidecar: keep an image block inside one prefill step."""
    from vllm_metal.multimodal.gemma4.geometry import effective_image_soft_tokens

    scheduler_config = vllm_config.scheduler_config
    # Same gate as upstream (vllm/platforms/cuda.py): only a prefix-LM
    # multimodal model needs its image block kept whole. vLLM derives the flag
    # for Gemma 4 from ``text_config.use_bidirectional_attention == "vision"``.
    if (
        getattr(model_config, "is_mm_prefix_lm", False)
        and getattr(vllm_config.cache_config, "mamba_cache_mode", None) != "align"
    ):
        scheduler_config.disable_chunked_mm_input = True
        logger.info(
            "Metal: Gemma 4 vision sidecar keeps each image block inside one "
            "prefill step where the scheduler allows (disable_chunked_mm_input)"
        )
    soft_tokens = effective_image_soft_tokens(model_config)
    needed = soft_tokens + 2
    if scheduler_config.max_num_batched_tokens < needed:
        raise RuntimeError(
            f"Gemma 4 vision sidecar needs --max-num-batched-tokens >= {needed} "
            f"so an image block ({soft_tokens} soft tokens plus boi/eoi) fits one "
            "prefill step"
        )


def configure_metal_options(vllm_config: VllmConfig, config: MetalConfig) -> None:
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    # vLLM fills an unset block size with its own default before this hook;
    # Metal's drafters and the MPS backend read it before
    # update_block_size_for_backend runs, so set Metal's size now. The engine
    # reruns this hook after sizing the KV cache, and that size must stay.
    cache_config = vllm_config.cache_config
    if (
        not cache_config.user_specified_block_size
        and cache_config.num_gpu_blocks is None
    ):
        from vllm_metal.attention.synthetic_backend import MetalBackend

        # With prefix caching on, vLLM fills an unset mamba_block_size with it too.
        if (
            cache_config.enable_prefix_caching
            and cache_config.mamba_block_size == cache_config.block_size
        ):
            cache_config.mamba_block_size = MetalBackend.PREFERRED_BLOCK_SIZE
        cache_config.block_size = MetalBackend.PREFERRED_BLOCK_SIZE

    if parallel_config.prefill_context_parallel_size > 1:
        raise NotImplementedError(
            "Prefill context parallelism (prefill_context_parallel_size > 1) "
            "is not supported on Metal."
        )
    unsupported = [
        name
        for name in (
            "enable_trace_replay",
            "return_sampling_mask",
            # MLX ignores the embeds; MPS hits MRv2's Triton overlay kernel.
            "enable_prompt_embeds",
        )
        if getattr(model_config, name, False)
    ]
    if unsupported:
        raise NotImplementedError(f"Metal does not support {', '.join(unsupported)}.")
    if vllm_config.watermark_config is not None:
        raise NotImplementedError("watermark_config is not supported on Metal.")

    add = vllm_config.additional_config
    if isinstance(add, dict) and DSPARK_DRAFT_QUANTIZATION_KEY in add:
        if add[DSPARK_DRAFT_QUANTIZATION_KEY] != DSPARK_DRAFT_QUANTIZATION_Q4:
            raise ValueError(
                f"{DSPARK_DRAFT_QUANTIZATION_KEY} must be "
                f"{DSPARK_DRAFT_QUANTIZATION_Q4!r}, got "
                f"{add[DSPARK_DRAFT_QUANTIZATION_KEY]!r}"
            )
        if (
            vllm_config.speculative_config is None
            or vllm_config.speculative_config.method != "dspark"
        ):
            raise ValueError(
                f"{DSPARK_DRAFT_QUANTIZATION_KEY} requires method='dspark'"
            )

    if isinstance(add, dict) and QWEN_MTP_DRAFTER_KEY in add:
        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
        from vllm_metal.v1.qwen_mtp_proposer import is_qwen_mtp

        drafter = add[QWEN_MTP_DRAFTER_KEY]
        if not isinstance(drafter, str) or not drafter:
            raise ValueError(
                f"{QWEN_MTP_DRAFTER_KEY} must be a repo id or path, got {drafter!r}"
            )
        if not is_qwen_mtp(vllm_config.speculative_config) or uses_qwen4_verifier(
            vllm_config.speculative_config
        ):
            raise ValueError(
                f"{QWEN_MTP_DRAFTER_KEY} requires method='mtp' on a Qwen3.5 "
                "family target"
            )

    # Apply TurboQuant config from --additional-config
    # Example: --additional-config '{"turboquant": true, "k_quant": "q4_0"}'
    if isinstance(add, dict) and add.get("turboquant"):
        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier

        if uses_qwen4_verifier(vllm_config.speculative_config):
            raise NotImplementedError("Qwen4 MTP requires floating-point KV.")
        config.turboquant = True
        config.k_quant = add.get("k_quant", "q8_0")
        config.v_quant = add.get("v_quant", "q3_0")
        config._validate_turboquant()
        logger.info(
            f"TurboQuant enabled via --additional-config: "
            f"k_quant={config.k_quant}, v_quant={config.v_quant}"
        )

    config.apply_moe_expert_offload(add)
    config.apply_ple_offload(add)

    logger.debug("Metal config: %s", config)


def validate_parallel_layout(vllm_config: VllmConfig) -> None:
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    # Pipeline parallelism is supported on Metal/MLX: each stage runs in its
    # own worker process and the inter-stage activations cross the
    # mx.distributed data plane (point-to-point send/recv), wired in the
    # model runner (see MetalModelRunner._start_paged_forward). The control
    # plane stays on vLLM's gloo group; the two transports coexist.
    if parallel_config.pipeline_parallel_size > 1:
        base_port = envs.VLLM_METAL_RING_BASE_PORT
        max_port = base_port + parallel_config.pipeline_parallel_size - 1
        if max_port > 65535:
            raise ValueError(
                "VLLM_METAL_RING_BASE_PORT is too high for "
                "pipeline_parallel_size: "
                f"base {base_port} with pipeline_parallel_size="
                f"{parallel_config.pipeline_parallel_size} would use port "
                f"{max_port}"
            )

    # Data parallelism (dense models, one full replica per Mac via the Ray DP
    # backend). DP replicas are independent engines, not part of a single
    # engine's world_size, so the tensor-parallel checks above do not cover
    # them. Dense DP needs NO cross-device collective: upstream runs each
    # replica as an independent
    # EngineCoreActor (data_parallel_size reset to 1, no dp_group — see
    # vllm/v1/engine/core.py), placed on the "mlx" resource, and each replica
    # spawns the same RayExecutorV2/RayWorkerProc, so the Ray worker hook
    # installed above covers it unchanged. We only relax admission: allow that
    # validated dense-DP-over-Ray shape and fail fast on every other DP
    # combination this reachability newly admits (guard-widening audit).
    if parallel_config.data_parallel_size > 1:
        # MoE DP routes to DPMoEEngineCoreActor + an expert-parallel all-to-all
        # that mx.distributed has no equivalent for; only dense DP is validated.
        if model_config is not None and model_config.is_moe:
            raise NotImplementedError(
                "Metal supports data parallelism for dense models only; MoE "
                "data parallelism (expert-parallel all-to-all) is not supported."
            )
        # The 'mp' DP backend spawns local subprocesses only and cannot place a
        # replica on a second Mac — it would silently overcommit one node.
        # Cross-Mac DP requires the Ray DP backend.
        if parallel_config.data_parallel_backend != "ray":
            raise NotImplementedError(
                "Metal data parallelism across Macs requires the Ray DP "
                "backend; re-run with --data-parallel-backend ray (the default "
                "'mp' backend spawns local subprocesses and cannot place "
                "replicas on other nodes)."
            )
        # One Apple GPU per node: exactly one full-model replica per node.
        # Reject != 1, not just > 1: upstream treats data_parallel_size_local==0
        # as a sentinel for externally-specified (headless / front-end-only) DP
        # (see ParallelConfig.data_parallel_size_local), a topology Metal never
        # validated and which the > 1 check alone would silently admit.
        if parallel_config.data_parallel_size_local != 1:
            raise NotImplementedError(
                "Metal allows exactly one data-parallel replica per node (one "
                "Apple GPU per Mac); set --data-parallel-size-local 1 "
                "(the external-DP sentinel 0 and values > 1 are not supported)."
            )
        # External/hybrid LB change the front-end topology (a per-rank API
        # server) and are documented for MoE / wide-EP serving; only the
        # default internal load balancer is validated.
        if (
            parallel_config.data_parallel_external_lb
            or parallel_config.data_parallel_hybrid_lb
        ):
            raise NotImplementedError(
                "Metal data parallelism supports only the default internal load "
                "balancer; --data-parallel-external-lb / --data-parallel-hybrid-lb "
                "are not supported."
            )
        # DP+PP (each replica its own PP group) needs the mx.distributed ring
        # bootstrap scoped per-replica and per-replica ring ports; never
        # validated. (DP+TP is already rejected by the tensor-parallel guard.)
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "Metal does not support combining data parallelism with "
                "pipeline parallelism yet; use --data-parallel-size or "
                "--pipeline-parallel-size > 1, not both."
            )
        # DP + speculative decoding / LoRA were never validated under data
        # parallelism (each replica is an independent dense engine); mirror the
        # pipeline-parallel rejections below rather than run an untested path.
        # (DP + multimodal and DP + STT are rejected later, after the model
        # config is normalized / the STT model is detected.)
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Metal does not support data parallelism with speculative "
                "decoding; remove --speculative-config or use "
                "--data-parallel-size 1."
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError(
                "Metal does not support data parallelism with LoRA; remove "
                "--enable-lora or use --data-parallel-size 1."
            )


def configure_model_modalities(
    vllm_config: VllmConfig, config: MetalConfig, backend: str
) -> bool:
    scheduler_config = vllm_config.scheduler_config
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    # STT model detection. Lazy imports to avoid circular import: platform.py
    # is loaded during vllm.config init, and stt.detection imports from
    # vllm.config.
    from vllm_metal.stt.detection import is_stt_model
    from vllm_metal.stt.policy import apply_stt_scheduler_policy
    from vllm_metal.utils import get_model_download_path

    resolved_model = (
        get_model_download_path(model_config.model, revision=model_config.revision)
        if model_config is not None
        else None
    )
    serves_stt_model = resolved_model is not None and is_stt_model(
        resolved_model, revision=model_config.revision
    )

    # Let the adapter apply any model-specific normalisations (e.g. clearing
    # ``multimodal_config`` for model types served on the text-only
    # backbone — see ``DefaultModelAdapter.normalize_model_config``).
    if model_config is not None:
        from vllm_metal.v1.model_adapter import DefaultModelAdapter

        if backend == "mlx":
            # The STT runner owns the audio input of STT checkpoints.
            if not serves_stt_model:
                DefaultModelAdapter().normalize_model_config(
                    model_config,
                    speculative_config=vllm_config.speculative_config,
                )
        elif (
            config.multimodal_mode == "text-only"
            and model_config.multimodal_config is not None
        ):
            model_config.multimodal_config.language_model_only = True

        # Backbone-mode resolution below inspects hf_config fields (e.g.
        # architectures) that only genuinely multimodal checkpoints carry;
        # skip it for text-only models so a bare hf_config doesn't crash
        # config-time checks that never touch vision at all.
        if model_config.multimodal_config is not None:
            if model_config.multimodal_config.is_multimodal_pruning_enabled():
                raise NotImplementedError(
                    "Video token pruning is not supported on Metal. "
                    "Remove --video-pruning-rate."
                )
            # MLX vision towers take the processor's normalized pixels;
            # vLLM's device-side normalization only runs in its own models.
            model_config.multimodal_config.mm_device_do_normalize = False
            mode = DefaultModelAdapter().multimodal_backbone_mode(
                model_config, speculative_config=vllm_config.speculative_config
            )
            if mode == "text_sidecar":
                _apply_vision_sidecar_scheduler_policy(vllm_config, model_config)

        if (
            parallel_config.tensor_parallel_size > 1
            and model_config.multimodal_config is not None
        ):
            raise NotImplementedError(
                "Metal TP does not support multimodal inputs; use "
                "--language-model-only to serve the Qwen3.5 text backbone."
            )

        # DP + multimodal: the multimodal tensor-IPC queue only supports DP=1
        # (vllm/v1/engine/utils.py). Checked AFTER normalize_model_config so a
        # model served on the text-only backbone (multimodal_config cleared by
        # the adapter) is not wrongly rejected — only a genuine multimodal model.
        if (
            parallel_config.data_parallel_size > 1
            and model_config.multimodal_config is not None
        ):
            raise NotImplementedError(
                "Metal does not support data parallelism for multimodal models "
                "(the multimodal tensor-IPC path is DP=1 only)."
            )

    if serves_stt_model:
        # STT checkpoints use a dedicated STTModelRunner with no pipeline-
        # split path. Reject PP here, with the other config-time PP guards,
        # before any worker spawns.
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "Pipeline parallelism (pipeline_parallel_size > 1) is not "
                "supported for speech-to-text models."
            )
        if parallel_config.data_parallel_size > 1:
            raise NotImplementedError(
                "Data parallelism (data_parallel_size > 1) is not "
                "supported for speech-to-text models."
            )
        cache_config = vllm_config.cache_config
        was_async_scheduling = bool(scheduler_config.async_scheduling)
        was_prefix_caching = bool(cache_config.enable_prefix_caching)
        apply_stt_scheduler_policy(model_config, scheduler_config, cache_config)
        if was_async_scheduling and not scheduler_config.async_scheduling:
            logger.info("STT: disabled async_scheduling")
        if was_prefix_caching and not cache_config.enable_prefix_caching:
            logger.info("STT: disabled prefix caching (no KV cache to reuse)")
        logger.info("STT model detected")
    return serves_stt_model
