// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca qwen35_moe_routed_decode.py.
template <int ROWS>
METAL_FUNC void moe_store_swiglu(
    device bfloat16_t* act, thread const bfloat16_t* result) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        // The compiled mlx-vlm SwiGLU rounds gate, up and both products.
        const bfloat16_t g = result[r];
        const auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
        const bfloat16_t sigmoid = (g < 0) ? tail : 1 - tail;
        const bfloat16_t silu = g * sigmoid;
        act[r] = silu * result[ROWS + r];
    }
}
