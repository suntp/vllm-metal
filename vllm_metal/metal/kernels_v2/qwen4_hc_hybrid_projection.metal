// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca, qwen4_exp/hc_projection.py.

// Each z slice follows one singleton reduction. Each SIMD group owns four
// outputs. Keep the two banks separate, including their affine parameters.
const uint token = threadgroup_position_in_grid.z;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const device bfloat16_t* input = x + token * K;
bfloat16_t result[4];
if (row < RANK) {
    hc_qmv<K, false>(input, down_w, down_s, down_b, row, lane, result);
    if (lane == 0) {
        for (uint i = 0; i < 4; ++i) {
#if HC_GATE_READY
            // The residual kernel already emitted the gate. Preserve the BF16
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

#if !HC_GATE_READY
if (row != RANK) return;
hc_qmv<K, GATHER_INJECT>(input, inject_w, inject_s, inject_b, 0, lane, result);
if (lane == 0) {
    for (uint i = 0; i < 4; ++i) injection[token * 4 + i] = result[i];
}
#endif
