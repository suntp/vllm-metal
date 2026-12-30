// SPDX-License-Identifier: Apache-2.0
// Normalize a 128-channel head, then quantize each half independently.
// Keep the BF16 rounding of the separate gate and quantize_rows kernels.
const uint lane = thread_index_in_simdgroup;
const uint head = thread_position_in_grid.x / 32;
const uint row = thread_position_in_grid.y;
const uint channel = head * 128 + lane * 4;
const uint start = row * 4096 + channel;
bfloat values[4];
gdn_norm_gate<bfloat>(y + start, packed + row * 12352 + 8192 + channel,
                      weight, values, float(eps), lane * 4);
const bfloat4 data(values[0], values[1], values[2], values[3]);
const bool ok = all((as_type<ushort4>(data) & ushort(0x7f80)) != ushort(0x7f80));
const bool left = simd_all(ok || lane >= 16);
const bool right = simd_all(ok || lane < 16);
const bool finite = lane < 16 ? left : right;
const float4 x = finite ? float4(data) : float4(0.0f);
float peak = max(max(abs(x.x), abs(x.y)), max(abs(x.z), abs(x.w)));
#pragma unroll
for (ushort d = 8; d > 0; d >>= 1) peak = max(peak, simd_shuffle_xor(peak, d));
const bool active = peak > 0x1p-100f;
const float inverse = active ? metal::precise::divide(127.0f, peak) : 0.0f;
const char4 q = char4(clamp(rint(x * inverse), -127.0f, 127.0f));
*(device char4*)(codes + start) = q;
int total = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
for (ushort d = 8; d > 0; d >>= 1) total += simd_shuffle_xor(total, d);
if (lane % 16 == 0) {
    const float scale = active ? metal::precise::divide(peak, 127.0f) : 0.0f;
    ((device float2*)stats)[start / 64] = finite
        ? float2(scale, scale * float(total)) : float2(as_type<float>(0x7fc00000u));
}
