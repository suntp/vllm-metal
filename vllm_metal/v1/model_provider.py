# SPDX-License-Identifier: Apache-2.0
"""Checkpoint routing used before the worker can initialize MLX."""

from typing import Literal

GenerationModelProvider = Literal["mlx-lm", "mlx-vlm"]

# vLLM resolves qwen4_moe to the Transformers Qwen4Exp config.
QWEN4_MODEL_TYPES = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}
)
QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


def is_qwen4_moe(config: object) -> bool:
    return getattr(
        config, "model_type", None
    ) in QWEN4_MODEL_TYPES or QWEN4_MOE_ARCHITECTURE in (
        getattr(config, "architectures", None) or ()
    )


def generation_model_provider(
    hf_config: object, *, is_multimodal: bool
) -> GenerationModelProvider:
    """Select model definitions independently of accepted input modalities."""
    if (
        is_multimodal
        or getattr(hf_config, "model_type", None) == "lfm3"
        or is_qwen4_moe(hf_config)
    ):
        return "mlx-vlm"
    return "mlx-lm"
