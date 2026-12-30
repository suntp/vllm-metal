// SPDX-License-Identifier: Apache-2.0
// Keep a single 16-row tile of one expert in registers. Gate and up
// share a fragment of the input. Down reads the sorted activations.
constexpr int K = GATE_UP ? 2048 : 512;
constexpr int N = GATE_UP ? 512 : 2048;
constexpr int COLS = GATE_UP ? 16 : 32;
const uint tile = threadgroup_position_in_grid.y / (N / COLS) * 32
                + threadgroup_position_in_grid.x;
if (tile >= tile_count[0]) return;
const uint4 desc = ((const device uint4*)tiles)[tile];
const uint start = desc.x;
const uint expert = desc.y;
const uint live = desc.z;
const uint col = threadgroup_position_in_grid.y % (N / COLS) * COLS;
const short2 fc = nax_gemm_coord(ushort(thread_index_in_simdgroup));

uint input_base[2], weight_row[4];
#pragma unroll
for (int h = 0; h < 2; ++h) {
    // The scan emits non-empty tiles. Pad the last one with a valid
    // activation and suppress stores for the inactive rows.
    const uint r = start + min(uint(fc.y + 8 * h), live - 1);
    input_base[h] = (GATE_UP ? row_map[r] : r) * K + fc.x;
    weight_row[h] = expert * N + col + fc.y + h * 8;
    weight_row[h + 2] = weight_row[h] + (GATE_UP ? 0 : 16);
}
nax_gemm_acc left(0.f), right(0.f);
#pragma clang loop unroll(disable)
for (uint k = 0; k < K; k += 64) {
    float4 s, b;
    ushort4 word[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const bool upper = GATE_UP && j >= 2;
#ifdef LANE_Q4
        const uint slot = lane_meta<K>(weight_row[j], k);
        #pragma unroll
        for (uint c=0;c<4;++c)
            word[j][c]=lane_run<K>(upper ? up_w : w, weight_row[j], k+fc.x+c*16);
#else
        const uint slot = weight_row[j] * (K / 64) + k / 64;
        const device ushort* ptr = ((const device ushort*)(upper ? up_w : w))
                                 + slot * 16 + fc.x / 4;
        // Four consecutive nibbles of each 16-channel K slice. Keep
        // the original reduction order and BF16 rounding points.
        word[j] = ushort4(ptr[0], ptr[4], ptr[8], ptr[12]);
#endif
        s[j] = float((upper ? up_s : scales)[slot]);
        b[j] = float((upper ? up_b : biases)[slot]);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        vec<T, 8> a, u[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto v = *(const device vec<T, 4>*)(x + input_base[h] + k + 16 * c);
            for (int r = 0; r < 4; ++r) a[4 * h + r] = v[r];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint bits = word[j][c];
            for (int t = 0; t < 4; ++t) {
                u[j / 2][4 * (j % 2) + t] = T(s[j] * float((bits >> (4 * t)) & 15u) + b[j]);
            }
        }
        nax_gemm_mma<T>(left, right, a, u[0], u[1]);
    }
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
    const uint r = fc.y + h * 8;
    if (r >= live) continue;
    device T* dst = out + (start + r) * N + col + fc.x;
    for (int j = 0; j < 4; ++j) {
        const T a = T(left[4 * h + j]);
        const T b = T(right[4 * h + j]);
        if constexpr (GATE_UP) {
            const auto tail = 1 / (1 + metal::precise::exp(metal::abs(a)));
            const T sigmoid = a < 0 ? tail : 1 - tail;
            dst[j] = T(a * sigmoid) * b;
        } else {
            dst[j] = a;
            dst[j + 16] = b;
        }
    }
}
