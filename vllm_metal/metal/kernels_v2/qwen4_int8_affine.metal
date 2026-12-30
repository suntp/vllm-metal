// SPDX-License-Identifier: Apache-2.0
// Keep the original affine codes and apply one FP32 correction for each
// 64-feature activation group, irrespective of the integer tile width.
using namespace mpp::tensor_ops;
#if defined(REPACK_Q8) || defined(TILED_Q4)
constexpr auto init = matmul2d_descriptor(
    16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<init, execution_simdgroup> assign;
constexpr int step_width = 32;
#else
constexpr int step_width = 16;
#endif
constexpr auto desc = matmul2d_descriptor(
    16, 32, step_width, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> mma;
auto a = mma.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto b = mma.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto dot = mma.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, int32_t>();
const short2 f = nax_gemm_coord(thread_index_in_simdgroup);
const uint n0 = thread_position_in_grid.y * 32;
#ifdef ROUTED
const uint tile = thread_position_in_grid.x / 32;
if (tile >= count[0]) return;
const uint4 d = ((device const uint4*)tiles)[tile];
const uint m0 = d.x, m = m0 + d.z;
const uint bank = d.y * N;
#else
// Output width only affects addressing. Share the pipeline across projections.
const uint N = threads_per_grid.y * 32;
const uint m = codes_shape[0];
const uint m0 = (thread_position_in_grid.x / 32) * 16;
const uint bank = 0;
if (m0 >= m || n0 >= N) return;
#endif
#ifdef GATE_UP
const uint up = thread_position_in_threadgroup.z;
const auto w = up ? up_w : weights;
const auto scale = up ? up_s : scales;
const auto bias = up ? up_b : biases;
const uint row0 = row_map[min(m0 + uint(f.y), m - 1)];
const uint row1 = row_map[min(m0 + uint(f.y) + 8, m - 1)];
#else
const auto w = weights;
const auto scale = scales;
const auto bias = biases;
const uint row0 = min(m0 + uint(f.y), m - 1);
const uint row1 = min(m0 + uint(f.y) + 8, m - 1);
#endif
const uint inner = uint(f.x);
float accum[16] = {};
#pragma clang loop unroll(disable)
for (uint k = 0; k < K; k += 64) {
#ifdef REPACK_Q8
    // Match the packer's K permutation. A lane reads one 16-byte run
    // per row, keeping both integer products in the same scale group.
    const uint4 left[2] = {
        *(const device uint4*)(codes + row0 * K + k + 4 * inner),
        *(const device uint4*)(codes + row1 * K + k + 4 * inner)
    };
    #pragma unroll
    for (uint step = 0; step < 2; ++step) {
        #pragma unroll
        for (uint t = 0; t < 2; ++t) {
            const uint offset = k + step * 32 + t * 16;
            const uint index = n0 * (K / 16) + offset * 2 + 4 * f.y + inner / 4;
            const uint4 runs = ((device const uint4*)w)[index];
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                const char4 lane = as_type<char4>(runs[c]);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) b[t * 16 + c * 4 + j] = lane[j];
            }
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const char4 v = as_type<char4>(left[h][step * 2 + t]);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) a[t * 8 + h * 4 + j] = v[j];
            }
        }
        if (step == 0) assign.run(a, b, dot);
        else mma.run(a, b, dot);
    }
#elif defined(TILED_Q4)
    // Both products consume the same 64-channel quantization group.
    // Give each lane 16 adjacent activations and two matching Q4 runs.
    const auto left0 = *(const device uint4*)(codes + row0 * K + k + 4 * inner);
    const auto left1 = *(const device uint4*)(codes + row1 * K + k + 4 * inner);
    // Feed even and odd K positions separately to avoid widening the nibbles.
    #pragma unroll
    for (uint step = 0; step < 2; ++step) {
        const uint offset = k + 8 * step + 4 * inner;
        const uint slot = (bank + n0) * (K / 16) + uint(f.y) * (K / 4) + offset / 4;
        const auto packed = ((const device ushort4*)w) + slot;
        const ushort4 lo = packed[0], hi = packed[1];
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint word = uint(lo[c]) | (uint(hi[c]) << 16);
            const char4 even = as_type<char4>(word & 0x0f0f0f0fu);
            const char4 odd = as_type<char4>((word >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                b[c * 4 + j] = even[j];
                b[16 + c * 4 + j] = odd[j];
            }
        }
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const auto v = as_type<vec<char, 16>>(h ? left1 : left0);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                a[h * 4 + j] = v[8 * step + 2 * j];
                a[8 + h * 4 + j] = v[8 * step + 2 * j + 1];
            }
        }
        if (step == 0) assign.run(a, b, dot);
        else mma.run(a, b, dot);
    }
#else
    #pragma unroll
    for (uint j = 0; j < 16; ++j) dot[j] = 0;
    #pragma unroll
    for (uint step = 0; step < 4; ++step) {
        const uint offset = k + step * 16 + inner;
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const uint row = h ? row1 : row0;
            const auto v = *(device const char4*)(codes + row * K + offset);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                a[h * 4 + j] = v[j];
            }
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint column = bank + n0 + uint(f.y) + c * 8;
            const device uint* packed = w + column * (K / 32 * Bits);
            const uint bit = offset * Bits;
            uint word0 = packed[bit / 32];
            uint word1 = 0;
            if (bit % 32 + 4 * Bits > 32) word1 = packed[bit / 32 + 1];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint shift = (bit % 32) + j * Bits;
                uint v = (shift < 32 ? word0 : word1) >> (shift % 32);
                if constexpr (Bits == 5) {
                    if (shift > 27 && shift < 32) v |= word1 << (32 - shift);
                }
                const uint mask = (1u << Bits) - 1;
                b[c * 4 + j] = int8_t((v & mask) ^ (Bits == 8 ? 128u : 0u));
            }
        }
        mma.run(a, b, dot);
    }
#endif
    const uint s0 = 2 * (row0 * (K / 64) + k / 64);
    const uint s1 = 2 * (row1 * (K / 64) + k / 64);
    const float2 sx[2] = { float2(stats[s0], stats[s0 + 1]),
                          float2(stats[s1], stats[s1 + 1]) };
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint column = bank + n0 + f.x + (j / 4) * 16 + j % 4;
#ifdef REPACK_Q8
        const uint index = n0 * (K / Group) + k / Group * 32 + column % 32;
#elif defined(TILED_Q4)
        const uint index = ((bank + n0) / 4 + column % 8) * (K / 16) + k / 16 + (column % 32) / 8;
#else
        uint index = column * (K / Group) + k / Group;
#endif
        float s = scale[index], z = bias[index];
        if constexpr (Bits == 8) z += 128.0f * s;
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            uint e = (j / 4) * 8 + h * 4 + j % 4;
            float partial = fma(z, sx[h].y, accum[e]);
            accum[e] = fma(s * sx[h].x, float(dot[e]), partial);
        }
    }
}
#ifdef GATE_UP
// Four SIMD groups cover Gate and Up on the same 16x64 tile. Requantize
// the activation before it leaves threadgroup memory, in sorted route order.
threadgroup bfloat stage[2][16][64];
const uint local_col = thread_position_in_threadgroup.y * 32;
#pragma unroll
for (uint j = 0; j < 16; ++j) {
    const uint row = f.y + ((j / 4) % 2) * 8;
    const uint col = local_col + f.x + (j / 8) * 16 + j % 4;
    #ifdef TILED_Q4
    stage[up][row][local_col+(col%8)*4+(col%32)/8] = bfloat(accum[j]);
#else
    stage[up][row][col] = bfloat(accum[j]);
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint r = thread_index_in_threadgroup / 8;
const uint first = (thread_index_in_simdgroup % 8) * 8;
const auto gates = *(const threadgroup vec<bfloat, 8>*)(&stage[0][r][first]);
const auto ups = *(const threadgroup vec<bfloat, 8>*)(&stage[1][r][first]);
float values[8];
float peak = 0;
uint invalid = 0;
#pragma unroll
for (uint j = 0; j < 8; ++j) {
    const bfloat a = gates[j], b = ups[j];
    const float t = 1 / (1 + metal::precise::exp(abs(float(a))));
    const bfloat sigmoid = bfloat(a < 0 ? t : 1 - t);
    const bfloat v = bfloat(a * sigmoid) * b;
    invalid |= uint((as_type<ushort>(v) & 0x7f80) == 0x7f80);
    values[j] = float(v);
    peak = max(peak, abs(values[j]));
}
#pragma unroll
for (ushort d = 4; d > 0; d >>= 1) {
    peak = max(peak, simd_shuffle_xor(peak, d));
    invalid |= simd_shuffle_xor(invalid, d);
}
const bool active = !invalid && peak > 0x1p-100f;
const float inv = active ? metal::precise::divide(127.0f, peak) : 0.0f;
int total = 0;
vec<int8_t, 8> quantized;
const uint pos = (m0 + r) * N + (n0 - local_col);
#pragma unroll
for (uint j = 0; j < 8; ++j) {
    const char q = active ? char(clamp(rint(values[j]*inv), -127.0f, 127.0f)) : 0;
    total += int(q);
    quantized[j] = q;
}
#pragma unroll
for (ushort d = 4; d > 0; d >>= 1) total += simd_shuffle_xor(total, d);
if (m0 + r < m) *(device vec<int8_t, 8>*)(out_codes + pos + first) = quantized;
if (!first && m0 + r < m) {
    const float factor = active ? metal::precise::divide(peak, 127.0f) : 0.0f;
    ((device float2*)out_stats)[pos / 64] = invalid
        ? float2(as_type<float>(0x7fc00000u)) : float2(factor, factor * float(total));
}
#elif defined(TILED_Q4)
// Two lanes eight positions apart own alternating channels in the same
// output row. Exchange their BF16 pairs before writing a contiguous run.
const bool upper = (f.x & 8) != 0;
const uint col = n0 + 4 * (f.x & 4) + (f.x & 8);
#pragma unroll
for (uint h = 0; h < 2; ++h) {
    const uint row = m0 + f.y + 8 * h;
    bfloat4 values[2];
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const uint i = 4 * h + j;
        const auto lo = bfloat2(bfloat(accum[i]), bfloat(accum[i + 8]));
        const auto hi = bfloat2(bfloat(accum[i + 2]), bfloat(accum[i + 10]));
        const bfloat2 keep = upper ? hi : lo;
        const uint send = as_type<uint>(upper ? lo : hi);
        const auto peer = as_type<bfloat2>(simd_shuffle_xor(send, ushort(8)));
        values[j] = upper ? bfloat4(peer.x, keep.x, peer.y, keep.y)
                          : bfloat4(keep.x, peer.x, keep.y, peer.y);
    }
    if (row < m) {
        *(device bfloat4*)(out + row * N + col) = values[0];
        *(device bfloat4*)(out + row * N + col + 4) = values[1];
    }
}
#else
#pragma unroll
for (uint j = 0; j < 16; ++j) {
    const uint row = m0 + f.y + ((j / 4) % 2) * 8;
    const uint col = n0 + f.x + (j / 8) * 16 + j % 4;
    if (row < m) out[row * N + col] = bfloat(accum[j]);
}
#endif
