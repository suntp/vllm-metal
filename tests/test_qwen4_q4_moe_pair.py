# SPDX-License-Identifier: Apache-2.0
"""Exercise actual MoE gate, shared expert, and routed expert outputs."""

from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_prefill
from vllm_metal.attention.impls.qwen4_prefill import _PrefillExperts, _VerifyMoe


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(
    "width,dtype,bits,wrapped",
    [
        (2, mx.bfloat16, 4, False),
        (3, mx.float16, 4, True),
        (3, mx.bfloat16, 4, True),
        (2, mx.bfloat16, 8, False),
    ],
)
def test_affine_q4_verify_pair_matches_native_moe(width, dtype, bits, wrapped) -> None:
    mx.random.seed(37)
    config = SimpleNamespace(
        hidden_size=2048,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=16,
        num_experts_per_tok=8,
        norm_topk_prob=wrapped,
    )
    block = _VerifyMoe(config)
    block.set_dtype(dtype)
    nn.quantize(block.switch_mlp, group_size=64, bits=bits)
    if wrapped:
        block.switch_mlp = _PrefillExperts(block.switch_mlp)
    x = mx.random.normal((1, width, 2048)).astype(dtype)
    set_context(
        PagedAttentionContext(
            slot_mapping=[],
            cu_seqlens=[0, width],
            num_decode_requests=1,
            num_decode_tokens=width,
        )
    )
    try:
        with patch.object(
            qwen4_prefill,
            "affine_q4_switch_glu",
            wraps=qwen4_prefill.affine_q4_switch_glu,
        ) as kernel:
            y = block(x)
            assert kernel.call_count == int(bits == 4)
    finally:
        clear_context()
    expected = mx.concatenate(
        [
            Qwen4ExpSparseMoeBlock.__call__(block, mx.contiguous(x[:, j : j + 1]))
            for j in range(width)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(y.astype(mx.float32), expected.astype(mx.float32))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_q4_same_expert_pair_and_singleton_keep_their_original_route():
    from mlx_vlm.models.switch_layers import SwitchGLU

    from vllm_metal.attention.impls.affine_q4_moe import affine_q4_switch_glu

    mx.random.seed(19)
    switch = SwitchGLU(2048, 512, 16)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=64, bits=4)
    inputs = mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)
    # Expert 2 occurs at all three depths, 3 twice, and the rest once.
    indices = mx.array([[[9, 2, 3, 7], [3, 4, 5, 2], [8, 2, 11, 10]]])
    assert affine_q4_switch_glu(switch, inputs, indices.astype(mx.float32)) is None
    actual = affine_q4_switch_glu(switch, inputs, indices)
    assert actual is not None
    expected = mx.concatenate(
        [switch(inputs[:, d : d + 1], indices[:, d : d + 1]) for d in range(3)],
        axis=1,
    )
    np.testing.assert_array_equal(
        actual.astype(mx.float32), expected.astype(mx.float32)
    )
