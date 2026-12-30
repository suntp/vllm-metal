// SPDX-License-Identifier: Apache-2.0
// One SIMD group holds up to two activations for the same affine4 bank.
// Unpack each pair of words once. Keep the reference qmv sum order.
template <bool Lane, int K, int R, int FAN, int BANKS, typename Read, typename Store>
METAL_FUNC void route_tile(thread const AffineBank (&bank)[BANKS], uint first,
                           uint lane, Read read, Store store) {
    float acc[FAN][BANKS][R] = {};
    for (uint col = lane*16; col < K; col += 512) {
        float vals[FAN][16], sums[FAN] = {};
        #pragma unroll
        for (int m = 0; m < FAN; ++m) {
            #pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const float4 v = read(m, col + i);
                sums[m] += v.x + v.y + v.z + v.w;
                vals[m][i] = v.x;
                vals[m][i+1] = v.y / 16.f;
                vals[m][i+2] = v.z;
                vals[m][i+3] = v.w / 16.f;
            }
        }
        #pragma unroll
        for (int b = 0; b < BANKS; ++b) {
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint p = (first+j)*K + col;
                const uint meta = Lane ? lane_meta<K>(first+j, col) : p/64;
                const float scale = bank[b].scales[meta], bias = bank[b].biases[meta];
                uint2 w;
                if constexpr (Lane) {
                    ushort4 runs;
                    #pragma unroll
                    for (int i=0;i<4;++i)
                        runs[i] = lane_run<K>(bank[b].weight, first+j, col+4*i);
                    w = as_type<uint2>(runs);
                } else {
                    w = *(const device uint2*)(bank[b].weight+p/8);
                }
                float dot[FAN] = {};
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float4 even, odd;
                    even.xz = float2(as_type<half2>(w[i] & 0x000f000fu));
                    even.yw = float2(as_type<half2>((w[i] >> 8) & 0x000f000fu));
                    odd.xz = float2(as_type<half2>(w[i] & 0x00f000f0u));
                    odd.yw = float2(as_type<half2>((w[i] >> 8) & 0x00f000f0u));
                    #pragma unroll
                    for (int t = 0; t < 4; t += 2) {
                        const int u = i*8 + t*2;
                        #pragma unroll
                        for (int m = 0; m < FAN; ++m)
                            dot[m] += vals[m][u] * even[t] + vals[m][u+1] * odd[t]
                                    + vals[m][u+2] * even[t+1] + vals[m][u+3] * odd[t+1];
                    }
                }
                #pragma unroll
                for (int m = 0; m < FAN; ++m)
                    acc[m][b][j] += scale * (dot[m]*0x1p24f) + sums[m]*bias;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < FAN; ++m) {
        bfloat v[BANKS][R];
        #pragma unroll
        for (int b = 0; b < BANKS; ++b) {
            #pragma unroll
            for (int j = 0; j < R; ++j)
                v[b][j] = bfloat(simd_sum(acc[m][b][j]));
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < R; j += 2) {
                bfloat2 y(v[0][j], v[0][j+1]);
                if constexpr (BANKS == 2) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const bfloat g = y[h];
                        const auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
                        const bfloat sig = g < 0 ? tail : 1 - tail;
                        y[h] = bfloat(g * sig) * v[1][j+h];
                    }
                }
                store(m, j, y);
            }
        }
    }
}
