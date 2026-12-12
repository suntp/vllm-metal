// SPDX-License-Identifier: Apache-2.0
// The four rows for a channel are one stream apart. Reuse the same
// eight inputs per lane for all four affine_qmv_fast dot products.
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
constexpr int HIDDEN = 2048;
const uint channel = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
bfloat16_t projected[4];
hc_qmv<256, false, HIDDEN>(low, weights, scales, biases, channel, lane, projected);
if (lane == 0) {
    bfloat16_t total = 0;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 4; ++s) {
        const bfloat16_t gate = hc_sigmoid(projected[s]);
        const bfloat16_t product = gate * normed[s * HIDDEN + channel];
        total = product + total;
    }
    mixed[channel] = total * bfloat16_t(0.25f);
}
