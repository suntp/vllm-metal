// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca, qwen4_exp/hc_projection.py.

// Each z slice follows one singleton reduction. Only the down bank changes
// its channel tile. The injector always has four outputs.
const uint token = threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup;
const uint row = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * CHANNELS;
const device bfloat16_t* input = x + token * K;
if (row < RANK) {
    bfloat16_t result[CHANNELS];
    hc_qmv<K, false>(input, down_w, down_s, down_b, row, lane, result);
    if (lane == 0) {
        for (uint i = 0; i < CHANNELS; ++i) {
#if HC_GATE_READY || defined(HC_STREAM_GATE)
            // Both fused paths need the activated low rank. Preserve BF16
            // projection and sigmoid rounding of mlx-vlm's compiled SiLU.
            const bfloat16_t arg = result[i] / bfloat16_t(4);
            low[token * RANK + row + i] = arg * hc_sigmoid(arg);
#else
            low[token * RANK + row + i] = result[i];
#endif
        }
    }
    return;
}

#ifdef HC_STREAM_GATE
// Each of the four gates follows the same gathered reduction as the
// injection in the original residual kernel. The down bank runs alongside.
const uint stream = row - RANK;
if (stream >= 4) return;
bfloat16_t result[1];
hc_qmv<K, true>(input, inject_w, inject_s, inject_b, stream, lane, result);
if (lane == 0) {
    const bfloat16_t arg = result[0] / bfloat16_t(4);
    injection[token * 4 + stream] = bfloat16_t(2) * hc_sigmoid(arg);
}
#elif !HC_GATE_READY
if (row != RANK) return;
bfloat16_t result[4];
hc_qmv<K, GATHER_INJECT>(input, inject_w, inject_s, inject_b, 0, lane, result);
if (lane == 0) {
    for (uint i = 0; i < 4; ++i) injection[token * 4 + i] = result[i];
}
#endif
