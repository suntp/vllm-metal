// SPDX-License-Identifier: Apache-2.0

// Keep the v0.32.5 affine qmv_wide fold for K=256, N=8192:
// one 8-lane subgroup per quantized output, one group of 64 per live lane.
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
constexpr uint Hidden = 2048;
constexpr uint Streams = 4;
constexpr uint Width = Hidden * Streams;
constexpr uint Rank = 256;
constexpr uint QuantGroup = 64;
const uint start = threadgroup_position_in_grid.y * Rows;
const uint count = metal::min(uint(Rows), uint(low_shape[1]) - start);
constexpr uint KLanes = 8;
constexpr uint Groups = Rank / QuantGroup;

const uint lane = thread_index_in_simdgroup;
const uint k_lane = lane % KLanes;
const uint stream = lane / KLanes;
const uint col = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
const uint weight_row = stream * Hidden + col;
float result[Rows] = {0};

if (k_lane < Groups) {
    const uint qbase = k_lane * QuantGroup;
    const device uchar* w = reinterpret_cast<const device uchar*>(weights)
        + weight_row * Rank + qbase;
    const float s = float(scales[weight_row * Groups + k_lane]);
    const float b = float(biases[weight_row * Groups + k_lane]);

    // Match the 8-value subchunk's independent partial, followed by lane sum.
    for (uint chunk = 0; chunk < QuantGroup; chunk += 8) {
        float decoded[8];
        for (uint i = 0; i < 8; ++i) {
            decoded[i] = s * w[chunk + i] + b;
        }
        for (uint row = 0; row < count; ++row) {
            float accum = 0.0f;
            for (uint i = 0; i < 8; ++i) {
                accum += float(low[(start + row) * Rank + qbase + chunk + i]) * decoded[i];
            }
            result[row] += accum;
        }
    }
}

for (uint row = 0; row < count; ++row) {
    float x = result[row];
    x += simd_shuffle_down(x, ushort(4));
    x += simd_shuffle_down(x, ushort(2));
    x += simd_shuffle_down(x, ushort(1));

    // The native graph rounds the projection, sigmoid, multiply, and the
    // small strided BF16 sum (left to right), before multiplying by 1/4.
    const T gate = T(x);
    const auto tail = 1 / (1 + metal::precise::exp(metal::abs(gate)));
    const T sig = gate < 0 ? tail : 1 - tail;
    const T product = sig * normed[(start + row) * Width + weight_row];
    const float f = float(product);
    const T p0 = T(simd_shuffle(f, ushort(0)));
    const T p1 = T(simd_shuffle(f, ushort(8)));
    const T p2 = T(simd_shuffle(f, ushort(16)));
    const T p3 = T(simd_shuffle(f, ushort(24)));
    if (lane == 0) {
        const T sum = p3 + T(p2 + T(p1 + T(p0 + T(0))));
        mixed[(start + row) * Hidden + col] = sum * T(0.25f);
    }
}
