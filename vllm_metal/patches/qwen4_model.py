# SPDX-License-Identifier: Apache-2.0
"""Lazy Qwen4 metadata and image processor for the vLLM 0.34 registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from torch import nn
from transformers import Qwen4ExpConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.interfaces_base import VllmModelForTextGeneration
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import MambaSpec


class Qwen4MoeProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # Qwen3-VL's shared processor also builds a video kwargs schema.
        return {"image": None, "video": 0}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4MoeForConditionalGeneration(
    VllmModelForTextGeneration, nn.Module, SupportsMultiModal
):
    """Registry metadata for the model loaded by mlx-vlm."""

    is_hybrid = True
    has_inner_state = True
    requires_raw_input_tokens = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        return Qwen3VLForConditionalGeneration.get_placeholder_str(modality, i)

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
