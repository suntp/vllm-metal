// SPDX-License-Identifier: Apache-2.0 AND MIT
// Same lane permutation and 8-way K partition as MLX 0.32.5 affine_qmv_nax.
// Decode a vector from each of four Q8 rows at once. Each SIMD group
// reduces a disjoint section of the tile, including group zero.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const short2 f = nax_gemm_coord(lane);
const uint tile = threadgroup_position_in_grid.x * 32;
constexpr uint halves = Rows > 8 ? 2 : 1;
nax_gemm_acc lo(0.f), hi(0.f);
for (uint base = sg * 128 + f.x * 8; base < K; base += 1024) {
    float4 scale, bias;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint g = (tile + f.y + 8 * i) * (K / 64) + base / 64;
        scale[i] = scales[g];
        bias[i] = biases[g];
    }
#pragma unroll
    for (uint p = 0; p < 8; ++p) {
        const uint k = base + p * 4;
        vec<bfloat,8> a(0), b, c;
#pragma unroll
        for (uint r = 0; r < halves; ++r) {
            uint row = r * 8 + f.y;
            bfloat4 v = row < Rows ? *(device const bfloat4*)(x + row * K + k) : bfloat4(0);
            for (uint j = 0; j < 4; ++j) a[4*r+j] = v[j];
        }
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint w = weights[((tile + f.y + r*8) * K + k) / 4];
            const bfloat4 v = bfloat4(scale[r] * float4(as_type<uchar4>(w)) + bias[r]);
            for (uint j = 0; j < 4; ++j) {
                if (r < 2) b[4*r+j] = v[j];
                else c[4*(r-2)+j] = v[j];
            }
        }
        nax_gemm_mma<bfloat>(lo, hi, a, b, c);
    }
}
threadgroup float partial[8][halves][2][4][32];
#pragma unroll
for (uint h = 0; h < halves; ++h) {
    for (uint j = 0; j < 4; ++j) {
        partial[sg][h][0][j][lane] = lo[h*4+j];
        partial[sg][h][1][j][lane] = hi[h*4+j];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint h = 0; h < halves; ++h) {
    const uint row = h * 8 + f.y;
    if (row < Rows) {
        float total = partial[0][h][sg/4][sg%4][lane];
#pragma unroll
        for (uint i = 1; i < 8; ++i)
            total += partial[i][h][sg/4][sg%4][lane];
        out[row * N + tile + (sg/4)*16 + f.x + sg%4] = bfloat(total);
    }
}
