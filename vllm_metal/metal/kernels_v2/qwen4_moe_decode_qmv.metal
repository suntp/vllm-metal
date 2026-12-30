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

// Keep MLX's assignment of 16 inputs per lane and the SIMD sum tree.
// One lane consumes four output channels in one aligned run.
template <int K, int ROWS, int BANKS>
METAL_FUNC void moe_lane_qmv(
    const device bfloat16_t* x,
    thread const AffineBank (&banks)[BANKS],
    uint first_row, uint lane,
    thread bfloat16_t* result) {
    static_assert(ROWS % 4 == 0);
    float4 accum[BANKS][ROWS/4] = {};
    for (uint col = lane * 16; col < K; col += 512) {
        float v[16];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            float4 a = float4(*(const device bfloat4*)(x+col+i));
            sum += a.x + a.y + a.z + a.w;
            v[i] = a.x;
            v[i+1] = a.y / 16.f;
            v[i+2] = a.z;
            v[i+3] = a.w / 16.f;
        }
        #pragma unroll
        for (int p=0;p<BANKS;++p) {
            #pragma unroll
            for (int r=0;r<ROWS/4;++r) {
                uint y = first_row / 4 + r;
                uint w = y * (K/4) + col/4;
                uint m = y*(K/64)+col/64;
                const device uint2* runs = (const device uint2*)banks[p].weight+w;
                float4 dot(0.f);
                #pragma unroll
                for (int j=0;j<4;++j) {
                    uint2 q = runs[j];
                    // Each ushort contains four nibbles. Decode the two
                    // bytes as exact half subnormals, then restore the scale.
                    dot += v[j*4]   * float4(as_type<half4>(q & 0x000f000fu))
                         + v[j*4+1] * float4(as_type<half4>(q & 0x00f000f0u))
                         + v[j*4+2] * float4(as_type<half4>((q >> 8) & 0x000f000fu))
                         + v[j*4+3] * float4(as_type<half4>((q >> 8) & 0x00f000f0u));
                }
                float4 s = float4(((const device bfloat4*)banks[p].scales)[m]);
                float4 b = float4(((const device bfloat4*)banks[p].biases)[m]);
                accum[p][r] += s * (dot*0x1p24f) + sum * b;
            }
        }
    }
    #pragma unroll
    for (int p=0;p<BANKS;++p) {
        #pragma unroll
        for (int r=0;r<ROWS/4;++r) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                result[p*ROWS+r*4+j] = bfloat16_t(simd_sum(accum[p][r][j]));
            }
        }
    }
}

// MLX 0.32.5 qmv_fast reads two packed words per lane. Gate and up share
// the activation loads but have separate, independently quantized banks.
template <int K, int BITS, int GROUP, int ROWS, bool LANE=false, int BANKS>
METAL_FUNC void moe_qmv(
    const device bfloat16_t* x,
    thread const AffineBank (&banks)[BANKS],
    uint first_row, uint lane,
    thread bfloat16_t* result) {
    if constexpr (LANE) {
        static_assert(BITS == 4 && GROUP == 64);
        moe_lane_qmv<K, ROWS>(x, banks, first_row, lane, result);
        return;
    }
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
#ifdef Q4_HALF_PAIRS
                values[i + 2] = c;
                values[i + 3] = d / 16.0f;
#else
                values[i + 2] = c / 256.0f;
                values[i + 3] = d / 4096.0f;
#endif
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
#ifdef Q4_HALF_PAIRS
                    // A nibble in the low byte of a binary16 subnormal has
                    // value code * 2^-24. Undo this exact factor once per dot.
                    // Keep the high nibble's factor of 16 on the input side.
                    const uint2 words = *(const device uint2*)packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint w = words[i];
                        float4 even, odd;
                        even.xz = float2(as_type<half2>(w & 0x000f000fu));
                        odd.xz = float2(as_type<half2>(w & 0x00f000f0u));
                        even.yw = float2(as_type<half2>((w >> 8) & 0x000f000fu));
                        odd.yw = float2(as_type<half2>((w >> 8) & 0x00f000f0u));
                        #pragma unroll
                        for (int j = 0; j < 4; j += 2) {
                            const int v = 8 * i + 2 * j;
                            dot += values[v] * even[j] + values[v + 1] * odd[j]
                                 + values[v + 2] * even[j + 1] + values[v + 3] * odd[j + 1];
                        }
                    }
                    dot *= 0x1p24f;
#else
                    const device ushort* w = (const device ushort*)packed;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < VALUES / 4; ++i) {
                        dot += (values[4*i]     * (w[i] & 0x000f)
                              + values[4*i + 1] * (w[i] & 0x00f0)
                              + values[4*i + 2] * (w[i] & 0x0f00)
                              + values[4*i + 3] * (w[i] & 0xf000));
                    }
#endif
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
