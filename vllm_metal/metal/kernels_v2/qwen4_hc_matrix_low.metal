// SPDX-License-Identifier: Apache-2.0
// Each SIMD group processes 32 outputs and one stripe of the input.
// A single stripe writes BF16 directly. With split K each stripe writes
// an FP32 partial and the caller performs the matching final reduction.
#ifdef HC_INJECT
const uint tile = thread_position_in_grid.x / 32;
#else
const uint tile = threadgroup_position_in_grid.x;
#endif
const uint lane = thread_index_in_simdgroup;
const uint rows = x_shape[1];
const uint first = threadgroup_position_in_grid.y * 16;
constexpr uint tiles = N / 32;
const short2 f = nax_gemm_coord(lane);
const uint split = tile / tiles;
const uint col = (tile % tiles) * 32;
nax_gemm_acc low(0.f), high(0.f);
constexpr uint groups = K / 64 / Parts;
for (uint g = split * groups; g < (split + 1) * groups; ++g) {
    float4 scale, bias;
    uint4 words[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint p = (col + f.y + 8 * i) * (K / 64) + g;
        scale[i] = s[p];
        bias[i] = b[p];
        for (uint t = 0; t < 4; ++t)
            words[i][t] = w[p * 16 + 4 * t + f.x / 4];
    }
#pragma unroll
    for (uint t = 0; t < 4; ++t) {
        vec<bfloat, 8> a, left, right;
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if (i < 2) {
                const uint row = first + i * 8 + f.y;
                const uint k = g * 64 + f.x + t * 16;
                const bfloat4 v = row < rows
                    ? *(device const bfloat4 *)(x + row * K + k)
                    : bfloat4(0);
                for (uint j = 0; j < 4; ++j) a[i * 4 + j] = v[j];
            }
            float4 v = scale[i] * qwen4_unpack_q8(words[i][t]) + bias[i];
            for (uint j = 0; j < 4; ++j) {
                if (i < 2) left[i * 4 + j] = bfloat(v[j]);
                else right[(i - 2) * 4 + j] = bfloat(v[j]);
            }
        }
        nax_gemm_mma<bfloat>(low, high, a, left, right);
    }
}
for (uint i = 0; i < 2; ++i) {
    uint row = first + i * 8 + f.y;
    if (row >= rows) continue;
    uint base = (split * rows + row) * N + col + f.x;
    for (uint j = 0; j < 4; ++j) {
        parts[base + j] = Result(low[i * 4 + j]);
        parts[base + 16 + j] = Result(high[i * 4 + j]);
    }
}
