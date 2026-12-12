// SPDX-License-Identifier: Apache-2.0 AND MIT
// qwen4_moe_decode_qmv.metal supplies the MLX qmv_fast fold and MIT notice.
// Each SIMD group owns two channels of all four streams for one token.
// C4 uses qmv_wide instead, with a different reduction over the 256 inputs.
constexpr uint HIDDEN = 2048;
constexpr uint RANK = 256;
constexpr uint CHANNELS = 2;
const uint lane = thread_index_in_simdgroup;
const uint token = threadgroup_position_in_grid.y;
const uint first = thread_position_in_grid.x / 32 * CHANNELS;
const AffineBank bank[] = {{weights, scales, biases}};
bfloat16_t total[CHANNELS] = {};
#pragma clang loop unroll(full)
for (uint stream = 0; stream < 4; ++stream) {
    const uint row = stream * HIDDEN + first;
    bfloat16_t projected[CHANNELS];
    moe_qmv<RANK, 8, 64, CHANNELS>(low + token * RANK, bank, row, lane, projected);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < CHANNELS; ++i) {
            const bfloat16_t g = projected[i];
            const auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const bfloat16_t gate = g < 0 ? tail : 1 - tail;
            const bfloat16_t product = gate * normed[token * 4 * HIDDEN + row + i];
            total[i] = product + total[i];
        }
    }
}
if (lane == 0) {
    for (uint i = 0; i < CHANNELS; ++i) {
        mixed[token * HIDDEN + first + i] = total[i] * bfloat16_t(0.25f);
    }
}
