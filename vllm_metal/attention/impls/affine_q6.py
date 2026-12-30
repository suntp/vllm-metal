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
"""Share Q6 head weights across a short verify window with decode arithmetic."""

from functools import cache

import mlx.core as mx
import mlx.nn as nn

# Keep the 6-bit load, qdot and SIMD reduction order of MLX's qmv_fast
# (mlx/backend/metal/kernels/quantized.h). Reuse the decoded bytes across
# verify rows while each accumulator follows the same one-row path.
_SOURCE = r"""
    constexpr int block_size = 256;
    constexpr int group_size = 64;
    constexpr int input_bytes = K * 3 / 4;
    constexpr int groups = K / group_size;
    const int lane = thread_index_in_simdgroup;
    const int out_row = threadgroup_position_in_grid.y * 8
        + simdgroup_index_in_threadgroup * 4;
    #ifdef INDEXED
    const int first = threadgroup_position_in_grid.z;
    #else
    constexpr int first = 0;
    #endif
    float acc[ROWS][4] = {};

    for (int block = 0; block < K; block += block_size) {
        const int input_col = block + lane * 8;
        const int group = input_col / group_size;
        float x_lane[ROWS][8];
        float sum[ROWS] = {};
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const device T* src = x + (first+r) * K + input_col;
            #pragma unroll
            for (int p = 0; p < 8; p += 4) {
                const float a = float(src[p]);
                const float b = float(src[p + 1]);
                const float c = float(src[p + 2]);
                const float d = float(src[p + 3]);
                sum[r] += a + b + c + d;
                x_lane[r][p] = a;
                x_lane[r][p + 1] = b / 64.0f;
                x_lane[r][p + 2] = c / 16.0f;
                x_lane[r][p + 3] = d / 4.0f;
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #ifdef INDEXED
            const int col = ids[first * N + out_row + c];
            #else
            const int col = out_row + c;
            #endif
            const device uchar* w = (const device uchar*)weight
                + size_t(col) * input_bytes + input_col * 3 / 4;
            const float scale = scales[col * groups + group];
            const float bias = biases[col * groups + group];
            float dot[ROWS] = {};
            #pragma unroll
            for (int pack = 0; pack < 2; ++pack) {
                const uchar a = w[pack * 3];
                const uchar b = w[pack * 3 + 1];
                const uchar d = w[pack * 3 + 2];
                const int j = pack * 4;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    dot[r] += (a & 0x3f) * x_lane[r][j];
                    dot[r] += (a & 0xc0) * x_lane[r][j + 1];
                    dot[r] += (b & 0x0f) * (x_lane[r][j + 1] * 256.0f);
                    dot[r] += (b & 0xf0) * x_lane[r][j + 2];
                    dot[r] += (d & 0x03) * (x_lane[r][j + 2] * 256.0f);
                    dot[r] += (d & 0xfc) * x_lane[r][j + 3];
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][c] += scale * dot[r] + sum[r] * bias;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float value = simd_sum(acc[r][c]);
            if (lane == 0) {
                out[(first+r) * N + out_row + c] = T(value);
            }
        }
    }
"""


@cache
def _q6_verify_kernel(indexed=False):
    return mx.fast.metal_kernel(
        name="vllm_metal_affine_q6_gather"
        if indexed
        else "vllm_metal_affine_q6_verify",
        input_names=["x", "weight", "scales", "biases"] + (["ids"] if indexed else []),
        output_names=["out"],
        source=("#define INDEXED 1\n" if indexed else "") + _SOURCE,
    )


def is_affine_q6_head(linear: nn.Module) -> bool:
    """Check the shared LM head layout before projecting its packed weights."""
    return (
        type(linear) is nn.QuantizedLinear
        and linear.mode == "affine"
        and linear.bits == 6
        and linear.group_size == 64
        and (biases := linear.get("biases")) is not None
        and biases.shape == linear.scales.shape
        and "bias" not in linear
        and linear.weight.dtype == mx.uint32
        and linear.weight.ndim == 2
    )


def affine_q6_verify(linear: nn.Module, rows: mx.array) -> mx.array | None:
    """Use one shared projection for two or three rows of an affine Q6 head."""
    if (
        not is_affine_q6_head(linear)
        or rows.ndim != 3
        or rows.shape[0] != 1
        or rows.shape[1] not in (2, 3)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or rows.dtype not in (mx.bfloat16, mx.float16)
        or rows.dtype != linear.scales.dtype
        or rows.dtype != linear.biases.dtype
    ):
        return None
    _, width, input_size = rows.shape
    output_size = linear.weight.shape[0]
    if (
        input_size != 2048
        or linear.scales.shape != (output_size, input_size // linear.group_size)
        or linear.weight.shape[1] * 32 != input_size * 6
        or not output_size
        or output_size % 8
    ):
        return None
    return _q6_verify_kernel()(
        inputs=[rows, linear.weight, linear.scales, linear.biases],
        output_shapes=[(1, width, output_size)],
        output_dtypes=[rows.dtype],
        template=[
            ("T", rows.dtype),
            ("ROWS", width),
            ("K", input_size),
            ("N", output_size),
        ],
        grid=(32, output_size // 4, 1),
        threadgroup=(32, 2, 1),
    )[0]


def indexed_q6_scores(linear, hidden, ids):
    "Score shortlisted rows directly, without materializing per-token weights."
    m, n = ids.shape
    k = hidden.shape[-1]
    if (
        not is_affine_q6_head(linear)
        or not n
        or n % 8
        or not m
        or k % 256
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or hidden.dtype not in (mx.bfloat16, mx.float16)
        or hidden.dtype != linear.scales.dtype
        or hidden.dtype != linear.biases.dtype
        or ids.dtype != mx.int32
        or linear.weight.shape[1] * 32 != k * 6
        or linear.scales.shape != (linear.weight.shape[0], k // 64)
    ):
        return None
    return _q6_verify_kernel(True)(
        inputs=[hidden, linear.weight, linear.scales, linear.biases, ids],
        output_shapes=[(m, n)],
        output_dtypes=[hidden.dtype],
        template=[("T", hidden.dtype), ("ROWS", 1), ("K", k), ("N", n)],
        grid=(32, n // 4, m),
        threadgroup=(32, 2, 1),
    )[0]
