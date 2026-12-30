// SPDX-License-Identifier: Apache-2.0
// Match MLX rms_single_row's four consecutive channels per lane and
// round the normalized input to bfloat before multiplying the norm weight.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.x / 32;
const uint head = row % 20;
const uint t = row / 20;
const uint dst = ((t / T) * (head < 16 ? 16 : 2)
                  + (head < 16 ? head : head % 2)) * T + t % T;
const uint offset = 4 * lane;
const bfloat4 x = *(device const bfloat4 *)(raw + row * 128 + offset);
if (head >= 18) {
    *(device bfloat4 *)(v + dst * 128 + offset) = x;
    return;
}
float sum = 0.0f;
#pragma unroll
for (ushort i = 0; i < 4; ++i) sum += float(x[i]) * float(x[i]);
const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
const device bfloat* weights = head < 16 ? qnorm : knorm;
const bfloat4 gain = *(device const bfloat4 *)(weights + offset);
const float4 z = float4(gain * bfloat4(float4(x) * inv));
const float4 other = simd_shuffle_xor(z, ushort(16));
const uint angle = t * 64 + offset % 64;
const float4 c = *(device const float4 *)(cosine + angle);
const float4 s = *(device const float4 *)(sine + angle);
const float4 rotated = lane < 16 ? z * c - other * s : z * c + other * s;
device bfloat* target = head < 16 ? q : k;
*(device bfloat4 *)(target + dst * 128 + offset) = bfloat4(rotated);
