// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca qwen35_moe_routed_decode.py.
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint block = threadgroup_position_in_grid.y;
// One independent copy of the decode launch per verification depth.
const uint token = threadgroup_position_in_grid.z;
const auto hidden = x + token * H;
const auto routing = logits + token * 256;
const auto ids = indices + token * TOPK;
const auto probs = scores + token * TOPK;
constexpr bool WITH_SHARED = SLOTS > TOPK;
const auto act = activated + token * (SLOTS * I + uint(WITH_SHARED));
constexpr uint BLOCKS = I / (2 * ROWS);

if (block == 0) {
    // Only the *next* launch reads indices and scores. No inter-threadgroup
    // synchronization is needed: routed groups select their own expert.
    if (group == 0) {
        if constexpr (!WITH_SHARED) return;
        const AffineBank bank[] = {{scale_w, scale_s, scale_b}};
        bfloat16_t logit[1];
        moe_qmv<H, 8, 64, 1>(hidden, bank, 0, lane, logit);
        if (lane == 0) act[(TOPK + 1) * I] = logit[0];
    } else {
        moe_select<true>(routing, lane, 0, ids, probs);
    }
    return;
}

const uint row = ((block - 1) % BLOCKS * 2 + group) * ROWS;
bfloat16_t result[2 * ROWS];
uint slot;
if (WITH_SHARED && block <= BLOCKS) {
    slot = TOPK;
    const AffineBank banks[] = {
        {shared_gate_w, shared_gate_s, shared_gate_b},
        {shared_up_w, shared_up_s, shared_up_b},
    };
    moe_qmv<H, 8, 128, ROWS>(hidden, banks, row, lane, result);
} else {
    slot = (block - 1) / BLOCKS - uint(WITH_SHARED);
    const uint expert = moe_select<false>(routing, lane, slot, ids, probs);
    const AffineBank banks[] = {{gate_w, gate_s, gate_b}, {up_w, up_s, up_b}};
    moe_qmv<H, 4, 64, ROWS>(hidden, banks, expert * I + row, lane, result);
}

if (lane == 0) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        // The compiled mlx-vlm SwiGLU rounds gate, up and both products.
        const bfloat16_t g = result[r];
        const auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
        const bfloat16_t sigmoid = (g < 0) ? tail : 1 - tail;
        const bfloat16_t silu = g * sigmoid;
        act[slot * I + row + r] = silu * result[ROWS + r];
    }
}
