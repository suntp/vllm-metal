# SPDX-License-Identifier: Apache-2.0 AND MIT
# The QMV dot product follows MLX quantized.h, copyright (c) 2023-2024 Apple Inc.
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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Exact routed Q4 projections for a short singleton verify window."""

from functools import cache

import mlx.core as mx
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

# Route directly in the original top-k order. Gate and up share the input.
_SOURCE = r"""
    constexpr int columns_per_simd = 4;
    constexpr int projections = FUSE_GATE_UP ? 2 : 1;
    constexpr int bytes_per_expert = K * N / 2;
    constexpr int scales_per_expert = K * N / 64;
    const int lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.y;
    const size_t expert = experts[pair];
    const int out_col = threadgroup_position_in_grid.z * 8
        + simdgroup_index_in_threadgroup * columns_per_simd;
    const device T* x = hidden + (pair / PAIRS_PER_ROW) * K;
    float results[projections][columns_per_simd] = {};

    for (int block = 0; block < K; block += 512) {
        const int input_col = block + lane * 16;
        float values[16];
        float sum = 0.0f;
        for (int j = 0; j < 16; j += 4) {
            const float a = float(x[input_col + j]);
            const float b = float(x[input_col + j + 1]);
            const float c = float(x[input_col + j + 2]);
            const float d = float(x[input_col + j + 3]);
            sum += a + b + c + d;
            values[j] = a;
            values[j + 1] = b / 16.0f;
            values[j + 2] = c / 256.0f;
            values[j + 3] = d / 4096.0f;
        }
        for (int p = 0; p < projections; ++p) {
            const device uint* weights = weight;
            const device T* scales = scale;
            const device T* biases = bias;
    #if FUSE_GATE_UP
            if (p == 1) {
                weights = up_weight;
                scales = up_scale;
                biases = up_bias;
            }
    #endif
            for (int c = 0; c < columns_per_simd; ++c) {
                const int col = out_col + c;
#ifdef LANE_Q4
                const uint row = expert*N+col;
                const uint qgroup = lane_meta<K>(row,input_col);
#else
                const device uchar* packed = (const device uchar*)weights
                    + (expert * bytes_per_expert + (col * K + input_col) / 2);
                const device ushort* groups = (const device ushort*)packed;
                const size_t qgroup = expert * scales_per_expert
                    + (col * K + input_col) / 64;
#endif
                const float s = scales[qgroup];
                const float b = biases[qgroup];
                float dot = 0.0f;
                for (int j = 0; j < 4; ++j) {
#ifdef LANE_Q4
                    const ushort v = lane_run<K>(weights,row,input_col+j*4);
#else
                    const ushort v = groups[j];
#endif
                    dot += (values[4 * j] * (v & 0x000f)
                          + values[4 * j + 1] * (v & 0x00f0)
                          + values[4 * j + 2] * (v & 0x0f00)
                          + values[4 * j + 3] * (v & 0xf000));
                }
                results[p][c] += s * dot + sum * b;
            }
        }
    }

    for (int p = 0; p < projections; ++p) {
        for (int c = 0; c < columns_per_simd; ++c) {
            const float value = simd_sum(results[p][c]);
            if (lane == 0) {
                out[(pair * projections + p) * N + out_col + c] = T(value);
            }
        }
    }
"""


@cache
def _kernel(fuse_up: bool, lane: bool):
    from vllm_metal.metal import _read_v2_metal_source

    inputs = ["hidden", "experts", "weight", "scale", "bias"]
    if fuse_up:
        inputs.extend(["up_weight", "up_scale", "up_bias"])
    return mx.fast.metal_kernel(
        name=f"vllm_metal_affine_q4_experts_{int(fuse_up)}_{int(lane)}",
        input_names=inputs,
        output_names=["out"],
        header=f"#define FUSE_GATE_UP {int(fuse_up)}\n"
        + (
            "#define LANE_Q4 1\n" + _read_v2_metal_source("qwen4_moe_lane.metal")
            if lane
            else ""
        ),
        source=_SOURCE,
    )


def _supported(linear, dtype: mx.Dtype) -> bool:
    return (
        type(linear) is QuantizedSwitchLinear
        and linear.mode == "affine"
        and linear.group_size == 64
        and linear.bits == 4
        and "bias" not in linear
        and linear.biases is not None
        and linear.biases.dtype == linear.scales.dtype == dtype
        and linear.weight.dtype == mx.uint32
        and linear.input_dims > 0
        and linear.output_dims > 0
        and linear.input_dims % 512 == 0
        and linear.output_dims % 8 == 0
    )


def _project(x, experts, pairs_per_row, projections, lane):
    first = projections[0]
    k, n = first.input_dims, first.output_dims
    inputs = [x, experts]
    for linear in projections:
        inputs.extend([linear.weight, linear.scales, linear.biases])
    return _kernel(len(projections) == 2, lane)(
        inputs=inputs,
        template=[("T", x.dtype), ("K", k), ("N", n), ("PAIRS_PER_ROW", pairs_per_row)],
        grid=(32, 2 * experts.size, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(experts.size, len(projections) * n)],
        output_dtypes=[x.dtype],
    )[0]


def affine_q4_switch_glu(switch, x: mx.array, indices: mx.array) -> mx.array | None:
    """Fuse routed gate and up projections for two or three rows, if eligible."""
    if (
        x.ndim != 3
        or x.shape[0] != 1
        or not 2 <= x.shape[1] <= 3
        or indices.ndim != 3
        or indices.shape[:2] != x.shape[:2]
        or not 0 < indices.shape[-1] < 64
        or not mx.issubdtype(indices.dtype, mx.integer)
        or x.dtype not in (mx.bfloat16, mx.float16)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
    if (
        not all(_supported(proj, x.dtype) for proj in (gate, up, down))
        or gate.weight.shape != up.weight.shape
        or gate.num_experts != down.num_experts
        or gate.num_experts != switch.num_experts
        or indices.shape[-1] > gate.num_experts
        or gate.input_dims != x.shape[-1]
        or gate.output_dims != down.input_dims
    ):
        return None

    return project_affine_q4(switch, x, indices, lane=False)


def project_affine_q4(switch, x, indices, *, lane):
    """Apply validated projections in top-k order, without a reduction."""
    gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
    experts = indices.reshape(-1)
    gate_out, up_out = mx.split(
        _project(x, experts, indices.shape[-1], (gate, up), lane), 2, axis=-1
    )
    activated = switch.activation(up_out, gate_out)
    if activated.dtype != x.dtype or activated.shape != up_out.shape:
        return None
    output = _project(activated, experts, 1, (down,), lane)
    return output.reshape(*indices.shape, down.output_dims)
