// SPDX-License-Identifier: Apache-2.0 AND MIT
// Adapted from oMLX 5872dbca moe_verify_gather.py and qwen35_moe_routed_decode.py.
// QMV arithmetic follows MLX quantized.h, copyright (c) 2023-2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

struct AffineBank {
    const device uint* weight;
    const device bfloat16_t* scales;
    const device bfloat16_t* biases;
};

// MLX 0.32.5 qmv_fast reads two packed words per lane. Gate and up share
// the activation loads but have separate, independently quantized banks.
template <int K, int BITS, int GROUP, int ROWS, int BANKS>
METAL_FUNC void moe_qmv(
    const device bfloat16_t* x,
    thread const AffineBank (&banks)[BANKS],
    uint first_row, uint lane,
    thread bfloat16_t* result) {
    constexpr int VALUES = 64 / BITS;
    float accum[BANKS][ROWS] = {};
    for (uint col = lane * VALUES; col < K; col += 32 * VALUES) {
        float values[VALUES];
        float sum = 0.0f;
        if constexpr (BITS == 4) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < VALUES; i += 4) {
                const float a = x[col + i];
                const float b = x[col + i + 1];
                const float c = x[col + i + 2];
                const float d = x[col + i + 3];
                sum += a + b + c + d;
                values[i] = a;
                values[i + 1] = b / 16.0f;
                values[i + 2] = c / 256.0f;
                values[i + 3] = d / 4096.0f;
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < VALUES; ++i) {
                values[i] = x[col + i];
                sum += values[i];
            }
        }
        #pragma clang loop unroll(full)
        for (int p = 0; p < BANKS; ++p) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < ROWS; ++r) {
                const uint pos = (first_row + r) * K + col;
                const device uint* packed = banks[p].weight + pos / (32 / BITS);
                float dot = 0.0f;
                if constexpr (BITS == 4) {
                    const device ushort* w = (const device ushort*)packed;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < VALUES / 4; ++i) {
                        dot += (values[4*i]     * (w[i] & 0x000f)
                              + values[4*i + 1] * (w[i] & 0x00f0)
                              + values[4*i + 2] * (w[i] & 0x0f00)
                              + values[4*i + 3] * (w[i] & 0xf000));
                    }
                } else {
                    const device uchar* w = (const device uchar*)packed;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < VALUES; ++i) {
                        dot += values[i] * w[i];
                    }
                }
                const float scale = banks[p].scales[pos / GROUP];
                const float bias = banks[p].biases[pos / GROUP];
                accum[p][r] += scale * dot + sum * bias;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int p = 0; p < BANKS; ++p) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            result[p * ROWS + r] = bfloat16_t(simd_sum(accum[p][r]));
        }
    }
}
