# SPDX-License-Identifier: Apache-2.0
"""Distributed primitives; bootstrap validation does not require a Metal device."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_metal.distributed.pipeline import (
        PipelinedModel,
        PipelineGroup,
        apply_pipeline_split,
        is_non_last_stage,
        pipeline_send,
    )

__all__ = [
    "PipelineGroup",
    "PipelinedModel",
    "apply_pipeline_split",
    "is_non_last_stage",
    "pipeline_send",
]


def __getattr__(name: str):
    if name in __all__:
        from vllm_metal.distributed import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
