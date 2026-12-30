// SPDX-License-Identifier: Apache-2.0
// One SIMD group evaluates a complete draft tile. Each lane reads 32
// two-bit coefficients per output channel and reuses scale and bias
// for eight matmul fragments. Permute K identically in both operands.
const uint first = threadgroup_position_in_grid.x * 32;
const short2 f = nax_gemm_coord(thread_index_in_simdgroup);
const uint columns = w_shape[0], rows = x_shape[0];
nax_gemm_acc lo(0.f), hi(0.f);
for (uint g = 0; g < K / 128; ++g) {
    float4 base, scale;
    uint2 word[4];
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint c = first + f.y + 8 * j;
        uint group = c * (K / 128) + g;
        word[j] = ((device const uint2 *)w)[group * 4 + f.x / 4];
        scale[j] = float(scales[group]);
        base[j] = float(biases[group]);
    }
#pragma unroll
    for (uint t = 0; t < 8; ++t) {
        vec<bfloat, 8> a, b, c;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            if (j < 2) {
                const uint row = f.y + j * 8;
                const uint col = g * 128 + f.x * 8 + t * 4;
                bfloat4 y = row < rows
                    ? *(device const bfloat4 *)(x + row * K + col)
                    : bfloat4(0);
                for (uint k = 0; k < 4; ++k) a[4 * j + k] = y[k];
            }
            const uint bits = (word[j][t / 4] >> (8 * (t % 4))) & 255u;
            const uint pair = bits * 0x00010001u;
            float4 codes;
            codes.xz = float2(as_type<half2>(pair & 0x00300003u));
            codes.yw = float2(as_type<half2>(pair & 0x00c0000cu));
            // Exact integers from the four shifted binary16 mantissas.
            codes *= float4(0x1p24f, 0x1p22f, 0x1p20f, 0x1p18f);
            const bfloat4 values = bfloat4(codes * scale[j] + base[j]);
#pragma unroll
            for (uint k = 0; k < 4; ++k) {
                const bfloat value = values[k];
                if (j < 2) b[j * 4 + k] = value;
                else c[(j - 2) * 4 + k] = value;
            }
        }
        nax_gemm_mma<bfloat>(lo, hi, a, b, c);
    }
}
for (uint j = 0; j < 2; ++j) {
    uint row = f.y + j * 8;
    if (row >= rows) continue;
    const uint pos = row * columns + first + f.x;
    for (uint k = 0; k < 4; ++k) {
        out[pos + k] = bfloat(lo[4 * j + k]);
        out[pos + k + 16] = bfloat(hi[4 * j + k]);
    }
}
