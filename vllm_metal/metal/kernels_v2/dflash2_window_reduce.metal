// SPDX-License-Identifier: Apache-2.0
// Add the causal draft tail after reducing all disjoint history partitions.
uint lane = thread_index_in_simdgroup;
uint row = thread_position_in_grid.x / 32;
device const float4 *ptr = (device const float4 *)part + row * P * 33;
float top = -INFINITY;
for (uint j = lane; j < P; j += 32)
    top = max(top, ptr[j * 33 + 32].x);
top = simd_max(top);
float4 y = 0;
float s = 0;
for (uint j = 0; j < P; j++) {
    float2 meta = ptr[j * 33 + 32].xy;
    float f = fast::exp(meta.x - top);
    y += ptr[j * 33 + lane] * f;
    s += meta.y * f;
}
float4 qr =
    float4(((device const bfloat4 *)q)[row * 32 + lane]) * 0.08838834765f;
for (uint t = 0; t <= row % T; t++) {
    uint idx = ((row / T / 8) * T + t) * 32 + lane;
    float score = simd_sum(dot(qr, float4(((device const bfloat4 *)k)[idx])));
    float next = max(top, score);
    float a = fast::exp(top - next), b = fast::exp(score - next);
    s = s * a + b;
    y = y * a + float4(((device const bfloat4 *)v)[idx]) * b;
    top = next;
}
const uint target = ((row / T / 16 * T + row % T) * 16 + row / T % 16);
((device bfloat4 *)out)[target * 32 + lane] = bfloat4(y / s);
