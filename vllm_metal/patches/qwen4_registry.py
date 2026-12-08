# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE metadata for the vLLM 0.34 frontend."""

from __future__ import annotations

from typing import TYPE_CHECKING

from transformers import Qwen4ExpConfig
from vllm.logger import init_logger
from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
logger = init_logger(__name__)


def is_qwen4_moe(config: object) -> bool:
    return getattr(config, "model_type", None) in {
        "qwen4_moe",
        "qwen4_moe_text",
    } or QWEN4_MOE_ARCHITECTURE in (getattr(config, "architectures", None) or ())


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"


class Qwen4MoeModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        if model_config.tokenizer_mode == "auto":
            model_config.tokenizer_mode = "qwen4"

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Qwen4 MoE on Metal supports committed tokens only in its PLE and QSA caches."
            )
        cache_config = vllm_config.cache_config
        if not cache_config.enable_prefix_caching:
            return
        model_config = vllm_config.model_config
        mm_config = model_config.multimodal_config
        if mm_config is not None and not mm_config.language_model_only:
            logger.info(
                "Disabling prefix caching for Qwen4 with multimodal inputs. "
                "Use --language-model-only for text prefix caching."
            )
            cache_config.enable_prefix_caching = False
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


def register_qwen4_moe() -> None:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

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
