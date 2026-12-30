// SPDX-License-Identifier: Apache-2.0
// Preserve hc_qmv<8192,true> within every lane while parallelizing loads.
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
threadgroup float accum[64][32];
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y * 16 * 4
                 + threadgroup_position_in_grid.x - N * Parts / (32 * Teams);
if (row >= x_shape[1] * 4) return;
const uint slot = simdgroup_index_in_threadgroup;
for (uint t = slot; t < 64; t += Teams) {
    const uint k = t * 128 + lane * 4;
    const uint p = (row % 4) * 8192 + k;
    const float4 a = float4(*(device const bfloat4*)(x + row / 4 * 8192 + k));
    const float4 w = float4(as_type<uchar4>(iw[p / 4]));
    float sum = 0, dot = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum += a[j];
        dot += a[j] * w[j];
    }
    accum[t][lane] = float(isc[p / 64]) * dot + sum * float(ib[p / 64]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!slot) {
    float total = 0;
    #pragma unroll
    for (uint j = 0; j < 64; ++j) total += accum[j][lane];
    const bfloat v = bfloat(simd_sum(total));
    if (!lane) gate[row] = bfloat(2) * hc_sigmoid(v / bfloat(4));
}
