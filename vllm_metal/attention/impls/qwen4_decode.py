# SPDX-License-Identifier: Apache-2.0
"""Use mlx-vlm's row-invariant Qwen4 decode math with scheduler-owned caches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.quantized_verifier import (
    optimized_affine_linear,
    optimized_affine_linears,
)
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward
from mlx_vlm.speculative.ops.linear import _target_verify_linear

from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.affine_q4_moe import affine_q4_switch_glu
from vllm_metal.attention.impls.affine_q6 import affine_q6_verify
from vllm_metal.compiled_mlp import CompiledMLPBlock


def _apply_to_decode_rows(
    exact: Callable[[mx.array], mx.array],
    eager: Callable[[mx.array], mx.array],
    x: mx.array,
) -> mx.array:
    ctx = get_context()
    decode_rows = ctx.num_decode_tokens if ctx is not None else 0
    if decode_rows == 0:
        return eager(x)
    if x.shape[1] <= decode_rows:
        return exact(x)
    return mx.concatenate(
        (exact(x[:, :decode_rows]), eager(x[:, decode_rows:])), axis=1
    )


def qwen4_decode_linear(linear: Any, x: mx.array) -> mx.array:
    return _apply_to_decode_rows(
        lambda rows: _target_verify_linear(linear, rows), linear, x
    )


def project_affine_verify(
    linears: tuple[nn.Module, ...], x: mx.array
) -> tuple[mx.array, ...] | None:
    """Group 8-bit verify projections and tile spans the kernel cannot fit."""
    if x.ndim != 3 or x.shape[0] != 1:
        return None
    rows = x.shape[1]
    if not all(
        type(linear) is nn.QuantizedLinear and linear.bits == 8 for linear in linears
    ):
        return None
    if rows <= 8:
        return optimized_affine_linears(linears, x) if len(linears) > 1 else None

    # The affine verifier keeps an accumulator and input vector per token in
    # its time dimension. Bound that dimension while retaining the row order.
    tile_rows = 4
    padding = -rows % tile_rows
    if padding:
        x = mx.pad(x, ((0, 0), (0, padding), (0, 0)))
    tiles = x.reshape(-1, tile_rows, x.shape[-1])
    if len(linears) == 1:
        output = optimized_affine_linear(linears[0], tiles)
        projected = None if output is None else (output,)
    else:
        projected = optimized_affine_linears(linears, tiles)
    if projected is None:
        return None
    return tuple(
        output.reshape(1, -1, output.shape[-1])[:, :rows] for output in projected
    )


def _pure_wide_verify(x: mx.array) -> bool:
    ctx = get_context()
    return (
        ctx is not None
        and x.shape[1] == ctx.num_decode_tokens
        and ctx.num_decode_tokens > max(8, ctx.num_decode_requests)
        and ctx.num_decode_requests == len(ctx.offsets)
    )


class Qwen4PagedDecode(Qwen4ExpBatchInvariantForward):
    """Keep the native hyper-connection and MoE math, with Metal's operators."""

    def _linear(self, linear, x):
        if _pure_wide_verify(x):
            projected = project_affine_verify((linear,), x)
            if projected is not None:
                return projected[0]
        return qwen4_decode_linear(linear, x)

    def _linears(self, linears, x):
        if _pure_wide_verify(x):
            projected = project_affine_verify(linears, x)
            if projected is not None:
                return projected
        return tuple(self._linear(linear, x) for linear in linears)

    def _feed_forward(self, block, x):
        exact = super()._feed_forward
        inner = block.inner if isinstance(block, CompiledMLPBlock) else block
        return _apply_to_decode_rows(lambda rows: exact(inner, rows), block, x)

    def _switch_glu(self, switch_mlp, x, indices):
        ctx = get_context()
        if (
            ctx is not None
            and ctx.num_decode_requests == len(ctx.offsets) == 1
            and ctx.num_decode_tokens == x.shape[1]
            and ctx.num_decode_tokens > 1
        ):
            output = affine_q4_switch_glu(switch_mlp, x, indices)
            if output is not None:
                return output
        return super()._switch_glu(switch_mlp, x, indices)

    def _gated_delta(self, layer, inputs, mask, cache):
        return layer(inputs, mask=mask, cache=cache)

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        return attention(
            hidden_states, cache=cache, position_ids=position_ids, mask=mask
        )

    def _ple(self, module, hidden_states, input_ids, cache, mask):
        return module(hidden_states, input_ids, cache, mask)

    def ple_decode(self, module, hidden_states, input_ids, cache, mask):
        return super()._ple(module, hidden_states, input_ids, cache, mask)

    def backbone_hidden(self, model, inputs, cache):
        pre_mixer = self._model(model, inputs, cache, None, None)
        return self._hyper_connection(
            model.hyper_connection_mixer, pre_mixer
        ), pre_mixer

    def project(self, language_model, mixed, logits_indices):
        if logits_indices is not None:
            mixed = mx.take(mixed, logits_indices, axis=1)
        if language_model.args.tie_word_embeddings:
            embedding = language_model.model.embed_tokens
            return _apply_to_decode_rows(
                lambda rows: self._embedding_as_linear(embedding, rows),
                embedding.as_linear,
                mixed,
            )
        head = language_model.lm_head
        ctx = get_context()
        if (
            ctx is not None
            and ctx.num_decode_requests == 1
            and ctx.num_decode_tokens > 1
            and ctx.num_decode_tokens == mixed.shape[1]
        ):
            projected = affine_q6_verify(head, mixed)
            if projected is not None:
                return projected
        return self._linear(head, mixed)


QWEN4_PAGED_DECODE = Qwen4PagedDecode()
