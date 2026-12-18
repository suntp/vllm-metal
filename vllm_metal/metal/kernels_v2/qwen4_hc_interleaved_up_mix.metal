// SPDX-License-Identifier: Apache-2.0
// Project up to 16 rows from rank 256 onto four 2048-channel streams. Interleave
// output columns in registers so a lane owns all four gates for a channel.
// The stored affine weights and residuals stay in stream-major order.
const short2 f = nax_gemm_coord(thread_index_in_simdgroup);
const uint tile = thread_position_in_grid.x / 32;
nax_gemm_acc lo = {}, hi = {};
#pragma clang loop unroll(disable)
for (uint c = 0; c < 256; c += 64) {
    float scale[4], bias[4];
    uint4 packed[4];
    for (uint h = 0; h < 4; ++h) {
        const uint row = (f.y % 4) * 2048 + tile * 8 + h * 2 + f.y / 4;
        const uint group = row * 4 + c / 64;
        scale[h] = scales[group];
        bias[h] = biases[group];
        for (uint j = 0; j < 4; ++j)
            packed[h][j] = weights[group * 16 + j * 4 + f.x / 4];
    }
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
        vec<bfloat, 8> a, left, right;
        for (uint h = 0; h < 4; ++h) {
            const uint word = packed[h][k];
            for (uint i = 0; i < 4; ++i) {
                const float q = float((word >> (i * 8)) & 255);
                const bfloat value = bfloat(scale[h] * q + bias[h]);
                if (h < 2)
                    left[h * 4 + i] = value;
                else
                    right[(h - 2) * 4 + i] = value;
            }
        }
        for (uint h = 0; h < 2; ++h) {
            const uint offset = (f.y + 8 * h) * 256 + c + f.x + 16 * k;
            const auto v = (f.y + 8 * h < Rows)
                               ? *(device const bfloat4 *)(low + offset)
                               : bfloat4(0);
            for (uint i = 0; i < 4; ++i)
                a[4 * h + i] = v[i];
        }
        nax_gemm_mma<bfloat>(lo, hi, a, left, right);
    }
}
for (uint h = 0; h < 2; ++h) {
    const uint row = f.y + h * 8;
    if (row >= Rows)
        continue;
    for (uint j = 0; j < 2; ++j) {
        const uint channel = tile * 8 + 4 * j + f.x / 4;
        bfloat sum = 0;
        // Preserve MLX's BF16 rounding at every stage of the sigmoid,
        // stream product and four-term reduction.
        for (uint i = 0; i < 4; ++i) {
            const bfloat gate = bfloat(j ? hi[h * 4 + i] : lo[h * 4 + i]);
            const bfloat exp_abs = bfloat(metal::precise::exp(metal::abs(float(gate))));
            const bfloat denom = bfloat(1.0f + float(exp_abs));
            const bfloat tail = bfloat(metal::precise::divide(1.0f, float(denom)));
            const bfloat sig = gate < 0 ? tail : bfloat(1.0f - float(tail));
            const bfloat product = sig * streams[row * 8192 + i * 2048 + channel];
            sum = sum + product;
        }
        mixed[row * 2048 + channel] = sum * bfloat(0.25f);
    }
}
