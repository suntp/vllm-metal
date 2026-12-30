// SPDX-License-Identifier: Apache-2.0
// A SIMD group owns 64 contiguous input features. Store a scale and the
// reconstructed row sum once for every output tile using this group.
const uint group = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint at = group * 64 + lane * 2;
const bfloat2 pair = *(device const bfloat2*)(x + at);
const bool finite = simd_all(all((as_type<ushort2>(pair) & ushort(0x7f80)) != ushort(0x7f80)));
const float2 v = finite ? float2(pair) : float2(0.0f);
const float magnitude = simd_max(max(abs(v.x), abs(v.y)));
const bool active = magnitude > 0x1p-100f;
const float inverse = active ? metal::precise::divide(127.0f, magnitude) : 0.0f;
const char2 code = char2(clamp(rint(v * inverse), -127.0f, 127.0f));
*(device char2*)(codes + at) = code;
const int total = simd_sum(int(code.x) + int(code.y));
if (lane == 0) {
    const float scale = active ? metal::precise::divide(magnitude, 127.0f) : 0.0f;
    *(device float2*)(stats + group * 2) = finite
        ? float2(scale, scale * float(total)) : float2(as_type<float>(0x7fc00000u));
}
