// SPDX-License-Identifier: Apache-2.0 AND MIT
// MLX 0.32.5 row_reduce_simple for 256 FP32 squares: a single SIMD group,
// four adjacent values per lane in each of two 128-element blocks.
#ifdef PACK_DECODE
#pragma clang fp reassociate(off)
#endif
    constexpr int D = 256, ROT = 64, QH = 16;
    const uint lid = thread_index_in_simdgroup;
    const int h = threadgroup_position_in_grid.x;
    const int t = threadgroup_position_in_grid.y;
    const int q_len = threadgroups_per_grid.y;
    const bool is_q = h < QH;
    const device T* x = is_q
        ? q_proj + (size_t)t * QH * 2 * D + h * 2 * D
        : k_proj + (size_t)t * 2 * D + (h - QH) * D;
    const device T* w = is_q ? q_weight : k_weight;
    threadgroup T normed[D];
    float values[2][4];
    float acc = 0.0f;
    {
#pragma clang fp reassociate(off) contract(off)
        for (int block = 0; block < 2; ++block) {
            for (int i = 0; i < 4; ++i) {
                const int k = block * 128 + int(lid) * 4 + i;
                const float v = static_cast<float>(x[k]);
                values[block][i] = v;
                acc = v * v + acc;
            }
        }
    }
    const float inv = metal::precise::rsqrt(simd_sum(acc) * (1.0f / D) + eps[0]);
    for (int block = 0; block < 2; ++block) {
        for (int i = 0; i < 4; ++i) {
            const int k = block * 128 + int(lid) * 4 + i;
            // Qwen4 stores each RMSNorm scale centered at zero.
            const float scale = 1.0f + static_cast<float>(w[k]);
            normed[k] = static_cast<T>((values[block][i] * inv) * scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // mlx-vlm's MRoPE kernel over [1, heads, q_len, D].
    const int half_dim = ROT / 2;
#ifdef PACK_DECODE
    // Each verification row writes its own query, gate and K/V pair.
    // The next kernel reads this request-major layout directly.
    device T* x_out = is_q ? queries + (t * QH + h) * D
                           : keys + (t * 2 + h - QH) * 2 * D;
    for (int i = int(lid); i < D; i += 32) {
        if (is_q) gate[(t * QH + h) * D + i] = x[D + i];
        else x_out[D + i] = v_proj[(t * 2 + h - QH) * D + i];
    }
#else
    device T* x_out = is_q
        ? queries + ((size_t)h * q_len + t) * D
        : keys + ((size_t)(h - QH) * q_len + t) * D;
#endif
    for (int slot = int(lid); slot < half_dim + D - ROT; slot += 32) {
        if (slot >= half_dim) {
            const int pass_d = ROT + slot - half_dim;
            x_out[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        // All three axes use the same scheduler position for text.
        float angle = static_cast<float>(position_ids[t]) * inv_freq[freq_idx];
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        float xv = static_cast<float>(normed[d]);
        float xp = static_cast<float>(normed[pair_d]);
        x_out[d] = static_cast<T>(xv * c - xp * s);
        x_out[pair_d] = static_cast<T>(xp * c + xv * s);
    }
