// SPDX-License-Identifier: Apache-2.0 AND MIT
// Adapted from oMLX 5872dbca, qwen4_exp/hc_projection.py (Apache-2.0).
// QMV arithmetic follows MLX quantized.h, Copyright © 2023-2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// MLX 0.32.5, BF16 affine8 gs64. Aligned K selects qmv_fast even for
// N=4 (partial_rows). Only gather_qmv requires N divisible by 8 for fast.
// Input points into device memory or the residual kernel's threadgroup.
template <int K, bool GATHER, int ROW_STRIDE = 1, int ROWS, typename Input>
METAL_FUNC void hc_qmv(
    Input x,
    const device uint* weights,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    uint first_row, uint lane,
    thread bfloat16_t (&result)[ROWS]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(on)
    constexpr int VALUES = GATHER ? 4 : 8;
    constexpr int BLOCK = VALUES * 32;
    // K=8192 leaves no qmv_fast tail. The last gather_qmv safe load
    // also has all four values in every lane.
    static_assert(K % BLOCK == 0);
    float accum[ROWS] = {};
    for (uint col = lane * VALUES; col < K; col += BLOCK) {
        float values[VALUES];
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < VALUES; ++i) {
            values[i] = float(x[col + i]);
            sum += values[i];
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            const uint pos = (first_row + r * ROW_STRIDE) * K + col;
            const device uchar* w = (const device uchar*)weights + pos;
            float dot = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < VALUES; ++i) {
                dot += values[i] * w[i];
            }
            // Match qdot's contraction: sum*bias rounds first, then
            // scale*dot + that product, then a separate accumulator add.
            const float scale = scales[pos / 64];
            const float bias = biases[pos / 64];
            const float partial = scale * dot + sum * bias;
            accum[r] += partial;
        }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        result[r] = bfloat16_t(simd_sum(accum[r]));
    }
}

METAL_FUNC bfloat16_t hc_sigmoid(bfloat16_t arg) {
    const auto tail = 1 / (1 + metal::precise::exp(metal::abs(arg)));
    return arg < 0 ? tail : 1 - tail;
}
