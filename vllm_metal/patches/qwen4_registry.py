# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE metadata for the vLLM 0.34 frontend."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn
from transformers import Qwen4ExpConfig
from vllm.logger import init_logger
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.model_executor.models.interfaces_base import VllmModelForTextGeneration

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.kv_cache_interface import MambaSpec

QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
logger = init_logger(__name__)


def is_qwen4_moe(config: object) -> bool:
    return getattr(config, "model_type", None) in {
        "qwen4_moe",
        "qwen4_moe_text",
    } or QWEN4_MOE_ARCHITECTURE in (getattr(config, "architectures", None) or ())


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"


class Qwen4MoeForConditionalGeneration(VllmModelForTextGeneration, nn.Module):
    """Registry metadata for the model loaded by mlx-vlm."""

    is_hybrid = True
    has_inner_state = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        raise NotImplementedError("The Metal Qwen4 MoE model is loaded by mlx-vlm.")

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateDtypeCalculator,
        )

        cache_config = vllm_config.cache_config
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            cache_config.mamba_cache_dtype,
            cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        from vllm_metal.attention.runtime.families.qwen4 import build_qwen4_hybrid_plan

        config = vllm_config.model_config.hf_text_config
        plan = build_qwen4_hybrid_plan(
            config.to_dict(),
            config.num_hidden_layers,
            cls.get_mamba_state_dtype_from_config(vllm_config),
        )
        return tuple(
            component.state_cache_spec(
                mamba_block_size=-1,
                page_size_padded=None,
                mamba_cache_mode=vllm_config.cache_config.mamba_cache_mode,
            )
            for component in plan.state_components
        )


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
        if vllm_config.cache_config.enable_prefix_caching:
            logger.info("Disabling prefix caching for Qwen4 MoE on Metal.")
            vllm_config.cache_config.enable_prefix_caching = False


def register_qwen4_moe() -> None:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    if Qwen4MoeConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)
    if QWEN4_MOE_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            QWEN4_MOE_ARCHITECTURE,
            f"{__name__}:{QWEN4_MOE_ARCHITECTURE}",
        )
    MODELS_CONFIG_MAP.setdefault(QWEN4_MOE_ARCHITECTURE, Qwen4MoeModelConfig)

    if "qwen4" not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register("qwen4", "vllm.tokenizers.hf", "CachedHfTokenizer")
    if "qwen4" not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(
            "qwen4", "vllm_metal.patches.qwen4_renderer", "Qwen4Renderer"
        )
