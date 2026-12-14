# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Qwen4 MoE checkpoint's embedded MLX-VLM draft head."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Qwen4ExpMTPDraftModel


def load_qwen4_mtp_head(
    checkpoint: Path, *, lazy: bool = False
) -> Qwen4ExpMTPDraftModel:
    """Load only native draft tensors, not a second copy of the target."""
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter

    from vllm_metal.v1.qwen4_draft_attention import install_draft_attention

    with (checkpoint / "config.json").open() as f:
        config = json.load(f)
    text = config.get("text_config", {})
    if (
        config.get("model_type") != "qwen4_moe"
        or text.get("mtp_num_hidden_layers") != 1
    ):
        raise ValueError("Expected an embedded single-layer Qwen4 MoE MTP head")
    # MLX-VLM 0.8.3's automatic splitter registry only recognizes qwen4_exp.
    head = Qwen4ExpMTPSplitter().load(checkpoint, lazy=lazy, source_config=config)
    install_draft_attention(head)
    return head


def forward_qwen4_mtp_head(
    head: Qwen4ExpMTPDraftModel,
    embeddings: mx.array,
    target_hc: mx.array,
    tokens: mx.array,
    cache: list[QSAKVCache],
    position: int,
) -> tuple[mx.array, mx.array]:
    """Return both LM-head input and draft-feedback HC at a request's position."""
    # The pinned native head stores position on its standalone generation session.
    # The Metal worker calls it serially with an explicit per-request cache.
    previous = head._next_position
    head._next_position = position
    try:
        return head._forward_hidden(embeddings, target_hc, tokens, cache)
    finally:
        head._next_position = previous
