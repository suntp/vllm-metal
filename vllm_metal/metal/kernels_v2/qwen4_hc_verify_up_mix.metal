// SPDX-License-Identifier: Apache-2.0 AND MIT
// qwen4_moe_decode_qmv.metal supplies the affine bank and MIT notice.
// A SIMD group owns one channel across all streams and verification rows.
// Keep the singleton Q8 fold, sharing each weight across the whole window.
constexpr uint HIDDEN = 2048;
constexpr uint RANK = 256;
constexpr uint VALUES = RANK / 32;
const uint lane = thread_index_in_simdgroup;
const uint channel = thread_position_in_grid.x / 32;
const AffineBank bank = {weights, scales, biases};
float values[Rows][VALUES];
float sums[Rows] = {};
bfloat16_t total[Rows] = {};
#pragma clang loop unroll(full)
for (uint t = 0; t < Rows; ++t) {
    for (uint i = 0; i < VALUES; ++i) {
        values[t][i] = low[t * RANK + lane * VALUES + i];
        sums[t] += values[t][i];
    }
}
#pragma clang loop unroll(full)
for (uint stream = 0; stream < 4; ++stream) {
    const uint row = stream * HIDDEN + channel;
    const uint offset = row * RANK + lane * VALUES;
    const device uchar* w = (const device uchar*)bank.weight + offset;
    const float scale = bank.scales[offset / 64];
    const float bias = bank.biases[offset / 64];
    float dot[Rows] = {};
    #pragma clang loop unroll(full)
    for (uint i = 0; i < VALUES; ++i) {
        const float weight = w[i];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < Rows; ++t) {
            dot[t] += values[t][i] * weight;
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < Rows; ++t) {
        const bfloat16_t g = bfloat16_t(simd_sum(scale * dot[t] + sums[t] * bias));
        if (lane == 0) {
            const auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const bfloat16_t gate = g < 0 ? tail : 1 - tail;
            const bfloat16_t product = gate * normed[t * 4 * HIDDEN + row];
            total[t] = product + total[t];
        }
    }
}
if (lane == 0) {
    for (uint t = 0; t < Rows; ++t) {
        mixed[t * HIDDEN + channel] = total[t] * bfloat16_t(0.25f);
    }
}
