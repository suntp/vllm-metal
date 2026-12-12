// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca qwen35_moe_router.py for MLX's composed
// argpartition order and BF16 renormalization.

// Replay the two SIMD groups of MLX's precise 256-way softmax inside one
// group. Both the per-lane add order and the cross-group sum affect ties.
METAL_FUNC void moe_route_keys(
    const device bfloat16_t* logits, uint lane, thread uint* keys) {
    float values[8];
    float peak = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 2; ++s) {
        float m = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const float value = logits[s * 128 + lane * 4 + i];
            values[4 * s + i] = value;
            m = m < value ? value : m;
        }
        const float partial = simd_max(m);
        if (lane == s) peak = partial;
    }
    peak = simd_max(peak);
    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 2; ++s) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const float value = metal::fast::exp(values[4 * s + i] - peak);
            values[4 * s + i] = value;
            sum += value;
        }
        const float partial = simd_sum(sum);
        if (lane == s) total = partial;
    }
    const float inv = 1.0f / simd_sum(total);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const bfloat16_t prob = bfloat16_t(values[i] * inv);
        const uint expert = (i / 4) * 128 + lane * 4 + i % 4;
        // Positive BF16 values sort by their bits. Break ties by index,
        // including zero probabilities. Keep NaNs last as in MLX's sort.
        const uint bits = metal::isnan(float(prob)) ? 0x7fc0u : as_type<ushort>(prob);
        keys[i] = (bits << 8) | expert;
    }
}

// Pick largest first. MLX Metal argpartition uses a stable ascending sort,
// so its last eight entries appear in the reverse of the selection order.
template <bool STORE>
METAL_FUNC uint moe_select(
    const device bfloat16_t* logits, uint lane, int slot,
    device uint* indices, device bfloat16_t* scores) {
    uint keys[8];
    moe_route_keys(logits, lane, keys);
    bfloat16_t selected[8];
    uint limit = 0xffffffffu;
    for (int rank = 7; rank >= slot; --rank) {
        uint best = 0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            best = max(best, keys[i] < limit ? keys[i] : 0u);
        }
        limit = simd_max(best);
        if constexpr (STORE) {
            if (lane == 0) {
                indices[rank] = limit & 255u;
                selected[rank] = as_type<bfloat16_t>(ushort(limit >> 8));
            }
        }
    }
    if constexpr (STORE) {
        if (lane == 0) {
            // scores.sum(-1, keepdims=True) uses row_reduce_small on [1,1,8].
            bfloat16_t sum = bfloat16_t(0);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) sum = selected[j] + sum;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) scores[j] = selected[j] / sum;
        }
    }
    return limit & 255u;
}
