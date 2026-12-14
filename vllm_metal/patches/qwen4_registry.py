# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE metadata for the vLLM 0.34 frontend."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from transformers import Qwen4ExpConfig
from vllm.config import SpeculativeConfig
from vllm.model_executor.models.config import VerifyAndUpdateConfig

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


_original_draft_override = SpeculativeConfig.hf_config_override


def _qwen4_draft_override(hf_config: PreTrainedConfig, transformers_mtp_overrides=None):
    # vLLM 0.34 serializes this callable into the spawned engine configuration.
    if is_qwen4_moe(hf_config) and transformers_mtp_overrides is None:
        hf_config = copy.deepcopy(hf_config)
        hf_config.model_type = "qwen4_exp"
    return _original_draft_override(hf_config, transformers_mtp_overrides)


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"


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
            if not is_qwen4_mtp(spec):
                raise NotImplementedError(
                    "Qwen4 MoE on Metal supports only native MTP speculation."
                )
            if getattr(spec, "rejection_sample_method", "standard") != "standard":
                raise NotImplementedError(
                    f"Qwen4 MTP on Metal does not support rejection_sample_method={spec.rejection_sample_method!r}. "
                    "Use 'standard' for verification."
                )
            if (
                spec.num_speculative_tokens not in (1, 2)
                or spec.model != model_config.model
            ):
                raise NotImplementedError(
                    "Qwen4 MTP requires one or two draft tokens from the embedded target head."
                )
            if getattr(spec, "revision", None) not in (
                None,
                getattr(model_config, "revision", None),
            ):
                raise NotImplementedError("Qwen4 MTP requires the target revision.")
            mm = model_config.multimodal_config
            if mm is not None and any(
                mm.get_limit_per_prompt(modality) for modality in ("image", "video")
            ):
                raise NotImplementedError("Qwen4 MTP currently serves text only.")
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
            and vllm_config.kv_transfer_config is None
            # Metal consumes an explicit zero before vLLM creates a connector.
            and cache_config.kv_offloading_size in (None, 0)
            and vllm_config.kv_events_config is None
            and not spec.disable_lookahead_block_hashes
        ):
            local_spec = copy.copy(spec)
            local_spec.disable_eagle_block_drop = True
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
    MODELS_CONFIG_MAP.setdefault(QWEN4_MOE_ARCHITECTURE, Qwen4MoeModelConfig)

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
