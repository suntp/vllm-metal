// SPDX-License-Identifier: Apache-2.0

// Keep the v0.32.5 affine qmv_wide fold for K=256, N=8192:
// All four 64-value groups participate. Two independent channels
// fit in one SIMD group without inactive lanes in either reduction.
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
constexpr uint Hidden = 2048;
constexpr uint Streams = 4;
constexpr uint Width = Hidden * Streams;
constexpr uint Rank = 256;
constexpr uint QuantGroup = 64;
const uint start = threadgroup_position_in_grid.y * Rows;
// Fix the trip count on full tiles so all rows can reuse decoded weights.
const uint count = Full ? uint(Rows) : metal::min(uint(Rows), uint(low_shape[1]) - start);
constexpr uint Groups = Rank / QuantGroup;

static_assert(Groups == 4 && Streams == 4);
const uint lane = thread_index_in_simdgroup;
const uint k_lane = lane % Groups;
constexpr uint ChannelLanes = Streams * Groups;
const uint stream = lane / Groups % Streams;
const uint base = lane / ChannelLanes * ChannelLanes;
const uint simd = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
const uint col = simd * 2 + lane / ChannelLanes;
const uint weight_row = stream * Hidden + col;
float result[Rows] = {0};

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
    #pragma clang loop unroll(full)
    for (uint row = 0; row < count; ++row) {
        float accum = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            accum += float(low[(start + row) * Rank + qbase + chunk + i]) * decoded[i];
        }
        result[row] += accum;
    }
}

#pragma clang loop unroll(full)
for (uint row = 0; row < count; ++row) {
    float x = result[row];
    x += simd_shuffle_down(x, ushort(2));
    x += simd_shuffle_down(x, ushort(1));

    // The native graph rounds the projection, sigmoid, multiply, and the
    // small strided BF16 sum (left to right), before multiplying by 1/4.
    const T gate = T(x);
    const auto tail = 1 / (1 + metal::precise::exp(metal::abs(gate)));
    const T sig = gate < 0 ? tail : 1 - tail;
    const T product = sig * normed[(start + row) * Width + weight_row];
    const float f = float(product);
    const T p0 = T(simd_shuffle(f, ushort(base)));
    const T p1 = T(simd_shuffle(f, ushort(base + Groups)));
    const T p2 = T(simd_shuffle(f, ushort(base + 2 * Groups)));
    const T p3 = T(simd_shuffle(f, ushort(base + 3 * Groups)));
    if (lane == base) {
        const T sum = p3 + T(p2 + T(p1 + T(p0 + T(0))));
        mixed[(start + row) * Hidden + col] = sum * T(0.25f);
    }
}
