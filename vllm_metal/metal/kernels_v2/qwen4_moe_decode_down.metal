// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca qwen35_moe_routed_decode.py.
const uint lane = thread_index_in_simdgroup;
const uint token = threadgroup_position_in_grid.y;
constexpr bool WITH_SHARED = SLOTS > TOPK;
const auto act = activated + token * (SLOTS * I + uint(WITH_SHARED));
const uint slot = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.z * ROWS;
threadgroup bfloat16_t partial[SLOTS][ROWS];
bfloat16_t result[ROWS];

// Eight routed SIMD groups and an optional shared group own the same output rows.
const device bfloat16_t* x = act + slot * I;
if (WITH_SHARED && slot == TOPK) {
    const AffineBank bank[] = {{shared_w, shared_s, shared_b}};
    moe_qmv<I, 8, 128, ROWS>(x, bank, row, lane, result);
} else {
    const AffineBank bank[] = {{down_w, down_s, down_b}};
    moe_qmv<I, 4, 64, ROWS, LANE_Q4>(x, bank, indices[token * TOPK + slot] * H + row, lane, result);
}
if (lane == 0) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) partial[slot][r] = result[r];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (slot == 0 && lane < ROWS) {
    // MLX col_reduce_small: round each product, then add in top-k order.
    bfloat16_t routed = bfloat16_t(0);
    #pragma clang loop unroll(full)
    for (int j = 0; j < TOPK; ++j) {
        const bfloat16_t product = bfloat16_t(float(partial[j][lane]) * float(scores[token * TOPK + j]));
        routed = bfloat16_t(float(product) + float(routed));
    }
    if constexpr (!WITH_SHARED) {
        out[token * H + row + lane] = routed;
    } else {
        // The standalone mx.sigmoid rounds exp, addition and division in BF16.
        const float g = act[(TOPK + 1) * I];
        const bfloat16_t exp_g = bfloat16_t(metal::precise::exp(metal::abs(g)));
        const bfloat16_t denom = bfloat16_t(1.0f + float(exp_g));
        const bfloat16_t tail = bfloat16_t(metal::precise::divide(1.0f, float(denom)));
        const bfloat16_t sigmoid = g < 0.0f ? tail : bfloat16_t(1.0f - float(tail));
        const bfloat16_t shared = bfloat16_t(float(sigmoid) * float(partial[TOPK][lane]));
        out[token * H + row + lane] = bfloat16_t(float(routed) + float(shared));
    }
}
