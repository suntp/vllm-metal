# SPDX-License-Identifier: MIT
# Copyright (c) 2023 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Share affine Q8 weights while preserving MLX v0.32.5 singleton qmv_fast."""

from functools import cache, partial
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger

from vllm_metal.attention.context import get_context

logger = init_logger(__name__)

_SOURCE = r"""
    constexpr int GROUP = 64;
    constexpr int LANES = 32;
    constexpr int VALUES = 8;
    constexpr int BLOCK = LANES * VALUES;
    const int lane = thread_index_in_simdgroup;
    const int col = threadgroup_position_in_grid.y * 8 +
                    simdgroup_index_in_threadgroup * 4;
    float acc[ROWS][4] = {};
    for (int base = 0; base < K; base += BLOCK) {
        const int i = base + lane * VALUES;
        float sx[ROWS] = {};
        float xval[ROWS][VALUES];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int j = 0; j < VALUES; ++j) {
                xval[r][j] = float(x[r * K + i + j]);
                sx[r] += xval[r][j];
            }
        }
        #pragma unroll
        for (int o = 0; o < 4; ++o) {
            const int id = col + o;
            const device uchar *q = (const device uchar*)weight + size_t(id) * K + i;
            const int qparam = id * (K / GROUP) + i / GROUP;
            const float scale = scales[qparam];
            const float bias = biases[qparam];
            float dot[ROWS] = {};
            #pragma unroll
            for (int j = 0; j < VALUES; ++j) {
                const auto qval = q[j];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    dot[r] += xval[r][j] * qval;
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][o] += scale * dot[r] + sx[r] * bias;
            }
        }
    }
"""

_STORE = r"""
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int o = 0; o < 4; ++o) {
            const float val = simd_sum(acc[r][o]);
            if (lane == 0) out[r * N + local_col + o] = T(val);
        }
    }
"""


@cache
def _kernel():
    logger.info_once("Qwen4 shared Q8 verification active")
    return mx.fast.metal_kernel(
        name="qwen4_gdn_verify_affine8_qmv",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["out"],
        source=_SOURCE + "const int local_col = col;\n" + _STORE,
    )


@cache
def _bank_launch(rows: int, widths: tuple[int, ...], k: int):
    # Each eight-column threadgroup belongs to one projection. Write the
    # result directly to its compact output without a strided split or copy.
    stores = []
    offset = 0
    for i, width in enumerate(widths):
        stores.append(
            f"if (col >= {offset} && col < {offset + width}) {{"
            f"device T *out = out{i};"
            f"constexpr int N = {width};"
            f"const int local_col = col - {offset};" + _STORE + "}"
        )
        offset += width
    kernel = mx.fast.metal_kernel(
        name="qwen4_verify_bank_" + "_".join(map(str, widths)),
        input_names=["x", "weight", "scales", "biases"],
        output_names=[f"out{i}" for i in range(len(widths))],
        source=_SOURCE + "".join(stores),
    )
    return partial(
        kernel,
        output_shapes=[(1, rows, width) for width in widths],
        output_dtypes=[mx.bfloat16] * len(widths),
        template=[("T", mx.bfloat16), ("ROWS", rows), ("K", k)],
        grid=(32, offset // 4, 1),
        threadgroup=(32, 2, 1),
    )


def project_verify_bank(
    x: mx.array, arrays: tuple[mx.array, ...], widths: tuple[int, ...]
) -> tuple[mx.array, ...]:
    """Project a checked BF16 input bank, preserving each decode reduction."""
    return tuple(_bank_launch(x.shape[1], widths, x.shape[-1])(inputs=[x, *arrays]))


class _Binding(NamedTuple):
    input_shape: tuple[int, ...]
    weight: mx.array
    scales: mx.array
    biases: mx.array
    launch: partial


def affine_q8_verify(linear: nn.Module, x: mx.array) -> mx.array | None:
    if (
        type(linear) is not nn.QuantizedLinear
        or linear.mode != "affine"
        or linear.bits != 8
        or linear.group_size != 64
        or "bias" in linear
        or x.ndim != 3
        or x.shape[0] != 1
        or not (x.shape[1] == 3 or (x.shape[1] == 2 and x.dtype == mx.bfloat16))
    ):
        return None
    ctx = get_context()
    policy = ctx.qwen4_verify_policy if ctx is not None else None
    weight, scales, biases = linear["weight"], linear["scales"], linear.get("biases")
    if policy is not None and policy.metal_available:
        binding = linear.__dict__.get("_qwen4_verify_binding")
        if (
            binding is not None
            and weight is binding.weight
            and scales is binding.scales
            and biases is binding.biases
            and x.shape == binding.input_shape
            and x.dtype == scales.dtype
        ):
            return binding.launch(inputs=[x, weight, scales, biases])[0]
    elif not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if (
        biases is None
        or weight.dtype != mx.uint32
        or weight.ndim != 2
        or x.dtype not in (mx.bfloat16, mx.float16)
        or x.dtype != scales.dtype
        or x.dtype != biases.dtype
    ):
        return None
    k = x.shape[-1]
    n = weight.shape[0]
    if (
        k <= 0
        or k % 512
        or n <= 0
        or n % 8
        or scales.shape != (n, k // 64)
        or biases.shape != scales.shape
        or weight.shape[1] != k // 4
    ):
        return None
    launch = partial(
        _kernel(),
        output_shapes=[(1, x.shape[1], n)],
        output_dtypes=[x.dtype],
        template=[("T", x.dtype), ("ROWS", x.shape[1]), ("N", n), ("K", k)],
        grid=(32, n // 4, 1),
        threadgroup=(32, 2, 1),
    )
    if policy is not None:
        # Keep only the last width, outside the MLX parameter tree. An adapter
        # or checkpoint replacement must pass the full layout checks again.
        object.__setattr__(
            linear,
            "_qwen4_verify_binding",
            _Binding(x.shape, weight, scales, biases, launch),
        )
    return launch(inputs=[x, weight, scales, biases])[0]
