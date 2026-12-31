# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE metadata for the Metal frontend."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from transformers import Qwen4ExpConfig
from vllm.config import SpeculativeConfig
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

from vllm_metal import envs
from vllm_metal.v1.model_provider import QWEN4_MOE_ARCHITECTURE, is_qwen4_moe

if TYPE_CHECKING:
    from transformers import PreTrainedConfig
    from vllm.config import ModelConfig, VllmConfig

QWEN4_MTP_DRAFT_TYPE = "qwen4_exp_mtp"


def is_qwen4_mtp(spec: object) -> bool:
    draft = getattr(spec, "draft_model_config", None)
    return (
        getattr(spec, "method", None) == "mtp"
        and getattr(getattr(draft, "hf_config", None), "model_type", None)
        == QWEN4_MTP_DRAFT_TYPE
    )


def is_qwen4_dflash(spec: object) -> bool:
    if getattr(spec, "method", None) != "dflash":
        return False
    target = getattr(spec, "target_model_config", None)
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    return is_qwen4_moe(getattr(target, "hf_config", None)) and "DFlash2DraftModel" in (
        getattr(draft, "architectures", None) or ()
    )


def uses_qwen4_verifier(spec: object) -> bool:
    return is_qwen4_mtp(spec) or is_qwen4_dflash(spec)


_original_draft_override = SpeculativeConfig.hf_config_override


def _qwen4_draft_override(hf_config: PreTrainedConfig, transformers_mtp_overrides=None):
    # vLLM serializes this callable into the spawned engine configuration.
    if is_qwen4_moe(hf_config) and transformers_mtp_overrides is None:
        hf_config = copy.deepcopy(hf_config)
        hf_config.model_type = "qwen4_exp"
    return _original_draft_override(hf_config, transformers_mtp_overrides)


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"


class MetalMTPSpeculatorConfig(MTPSpeculatorConfig):
    # Only target state enters the shared KV pool. The draft has private KV.
    draft_kv_depends_on_lookahead = False


_LOCAL_MTP = "metal_private_mtp"


def uses_private_mtp(spec: object) -> bool:
    return is_qwen4_mtp(spec) and getattr(spec, "custom_method", None) == _LOCAL_MTP


class Qwen4MoeModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        if model_config.tokenizer_mode == "auto":
            model_config.tokenizer_mode = "qwen4"

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        spec = vllm_config.speculative_config
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if spec is not None:
            if not uses_qwen4_verifier(spec):
                raise NotImplementedError(
                    "Qwen4 MoE supports native MTP or a Qwen4 DFlash2 checkpoint."
                )
            method = getattr(spec, "rejection_sample_method", "standard")
            if method != "standard" and not (
                method == "block"
                and is_qwen4_dflash(spec)
                and spec.draft_sample_method == "probabilistic"
            ):
                raise NotImplementedError(
                    f"Unsupported Qwen4 rejection_sample_method={method!r}. "
                    "Use 'standard' or select 'block' with a probabilistic DFlash2 draft."
                )
            if (spec.num_speculative_tokens or 0) < 1 or (
                is_qwen4_mtp(spec) and spec.model != model_config.model
            ):
                raise NotImplementedError(
                    "Qwen4 MTP requires a positive draft count from the embedded target head."
                )
            if is_qwen4_mtp(spec) and getattr(spec, "revision", None) not in (
                None,
                getattr(model_config, "revision", None),
            ):
                raise NotImplementedError("Qwen4 MTP requires the target revision.")
            mm = model_config.multimodal_config
            if mm is not None and any(
                mm.get_limit_per_prompt(modality) for modality in ("image", "video")
            ):
                raise NotImplementedError("Qwen4 MTP currently serves text only.")
            if (
                envs.VLLM_METAL_BACKEND == "mlx"
                and is_qwen4_dflash(spec)
                and getattr(spec, "enable_adaptive_verification", False)
            ):
                # The MLX worker budgets proposals before scheduling. The
                # upstream CUDA worker instead trims captured decode graphs.
                parallel = vllm_config.parallel_config
                if (
                    vllm_config.lora_config is not None
                    or parallel.pipeline_parallel_size != 1
                    or parallel.tensor_parallel_size != 1
                    or getattr(model_config, "return_sampling_mask", False)
                    or getattr(vllm_config.aux_output_config, "enabled", False)
                ):
                    raise ValueError(
                        "Adaptive Qwen4 DFlash2 requires single-device text generation without LoRA, sampling replay or auxiliary output"
                    )
                spec = copy.copy(spec)
                spec._metal_adaptive_verification = True
                spec.enable_adaptive_verification = False
                vllm_config.speculative_config = spec
        if not cache_config.enable_prefix_caching:
            return
        # The raw index ring belongs to the current request. A cached prefix
        # can restore only whole groups from the paged compressed index.
        unit = cache_config.prefix_match_unit
        if (
            unit is not None
            and unit % model_config.hf_text_config.indexer_compress_ratio
        ):
            raise ValueError(
                "Qwen4 prefix caching requires --prefix-match-unit to be a "
                "multiple of the QSA compression ratio."
            )

        # Only target state is paged here. The Metal drafter starts a private
        # cache at the hit, so the next token cannot invalidate a target page.
        # Leave shared hash formats and explicit upstream fallbacks alone.
        if (
            spec is not None
            and is_qwen4_mtp(spec)
            and vllm_config.kv_transfer_config is None
            # Metal consumes an explicit zero before vLLM creates a connector.
            and cache_config.kv_offloading_size in (None, 0)
            and vllm_config.kv_events_config is None
        ):
            local_spec = copy.copy(spec)
            local_spec.custom_method = _LOCAL_MTP
            vllm_config.speculative_config = local_spec


def register_qwen4_moe() -> None:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    # The draft override runs only when vLLM constructs a speculative
    # configuration. Registering this alias does not enable a draft head.
    if SpeculativeConfig.hf_config_override is _original_draft_override:
        SpeculativeConfig.hf_config_override = staticmethod(_qwen4_draft_override)

    if Qwen4MoeConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)
    if QWEN4_MOE_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            QWEN4_MOE_ARCHITECTURE,
            f"vllm_metal.patches.qwen4_model:{QWEN4_MOE_ARCHITECTURE}",
        )
    # vLLM's CUDA hook rejects DFlash2 for this architecture. The Metal
    # verifier implements its own GDN state and QSA paths.
    MODELS_CONFIG_MAP[QWEN4_MOE_ARCHITECTURE] = Qwen4MoeModelConfig
    register_speculative_method(_LOCAL_MTP, MetalMTPSpeculatorConfig)

    if "qwen4" not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register("qwen4", "vllm.tokenizers.hf", "CachedHfTokenizer")
    if "qwen4" not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(
            "qwen4", "vllm_metal.patches.qwen4_renderer", "Qwen4Renderer"
        )
    parser_module = "vllm_metal.patches.qwen4_parser"
    if "qwen4" not in ReasoningParserManager.list_registered():
        ReasoningParserManager.register_lazy_module(
            "qwen4", parser_module, "Qwen4ReasoningParser"
        )
    if "qwen4" not in ToolParserManager.list_registered():
        ToolParserManager.register_lazy_module(
            "qwen4", parser_module, "Qwen4ToolParser"
        )
