# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Qwen4 MoE checkpoint's embedded MLX-VLM draft head."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import mlx.core as mx

from vllm_metal.attention.impls.qwen4_verify import VerifyFusion

_draft_check = VerifyFusion("MTP routed projection")

if TYPE_CHECKING:
    from pathlib import Path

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


def supports_prompt_kv(head) -> bool:
    """A single non-recurrent attention layer needs no earlier KV to project a chunk."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

    from vllm_metal.v1.qwen4_draft_attention import DraftAttention

    if len(head.layers) != 1:
        return False
    layer = head.layers[0]
    return (
        type(layer) is Qwen4ExpDecoderLayer
        and "ple" not in layer
        and not layer.is_linear
        and type(layer.self_attn) is DraftAttention
        and layer.self_attn.indexer.kv_heads == 1
    )


def append_prompt_kv(head, embeddings, target_hc, cache, position):
    """Append only the projections consumed by subsequent draft attention."""
    layer = head.layers[0]
    attn = layer.self_attn
    mixed = layer.attn_hyper_connection(head.fuse_inputs(embeddings, target_hc))[0]
    positions = (mx.arange(mixed.shape[1], dtype=mx.int32) + position)[None]
    # The native indexer fills missing pooled rows on the next attention.
    raw = attn.indexer.index_qk_proj(mixed)[..., -attn.indexer.head_dim :]
    cache.update_indexer(raw, positions)
    attn._prepare_projected_qkv(
        attn.q_proj(mixed),
        attn.k_proj(mixed),
        attn.v_proj(mixed),
        cache,
        positions,
        None,
        None,
    )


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


def forward_packed_head(head, jobs, spans):
    """Use the native one-layer Qwen4 head on packed committed or feedback rows."""
    ids = mx.concatenate(
        [mx.array(tokens, dtype=mx.int32).reshape(-1) for _, tokens, _ in jobs]
    )[None]
    target = mx.concatenate([h for _, _, h in jobs], axis=0)[None]
    return forward_head_rows(head, spans, ids, target, None)


def forward_head_rows(head, spans, ids, target, selected):
    """Use input order directly when verification already supplied packed rows."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

    from vllm_metal.v1.qwen4_draft_attention import DraftBatch

    positions = mx.array(
        [
            pos
            for state, n in spans
            for pos in range(state.next_position, state.next_position + n)
        ],
        dtype=mx.int32,
    )[None]
    batch = DraftBatch([(state.cache[0], n) for state, n in spans])
    hidden = head.fuse_inputs(head._input_embed(ids), target)
    layer = head.layers[0]
    # The head owns a single KV cache. Append both causal rows before
    # limiting the stateless expert pass to one chosen row per request.
    feedback = selected is None and all(n == 1 for _, n in spans)
    if (
        (selected is not None or feedback)
        and type(layer) is Qwen4ExpDecoderLayer
        and not layer.is_linear
        and "ple" not in layer
    ):
        mixed, residual, gate = layer.attn_hyper_connection(hidden)
        branch = layer.self_attn(
            mixed, mask="causal", cache=batch, position_ids=positions
        )
        post = residual + (branch[..., None, :] * gate[..., None]).reshape(
            residual.shape
        )
        mixed, residual, gate = layer.mlp_hyper_connection(
            post if feedback else mx.take(post, selected, axis=1)
        )
        branch = _draft_experts(layer.mlp, mixed)
        last = residual + (branch[..., None, :] * gate[..., None]).reshape(
            residual.shape
        )
        return head.hyper_connection_mixer(last)[0], last[0]
    hidden = layer(hidden, ids, mask="causal", cache=batch, position_ids=positions)
    if selected is None:
        ends = []
        end = 0
        for _, n in batch.spans:
            end += n
            ends.append(end - 1)
        selected = mx.array(ends, dtype=mx.int32)
    last = mx.take(hidden, selected, axis=1)
    return head.hyper_connection_mixer(last)[0], last[0]


def _draft_experts(block, x):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

    from vllm_metal.attention.impls.qwen4_moe_decode import _batch_decode, _plan_for

    if (
        type(block) is Qwen4ExpSparseMoeBlock
        and not block.training
        and x.dtype == mx.bfloat16
        and x.shape[0] == 1
        and 1 < x.shape[1] <= 8
        and x.shape[2] == 2048
        and mx.default_device() == mx.gpu
    ):
        plan = _plan_for(block, lambda layer: layer)
        if plan is not None:
            return _draft_check.run(
                x.shape[1],
                lambda: _batch_decode(block, plan, x),
                lambda: block(x),
                phase="draft",
            )
    return block(x)
