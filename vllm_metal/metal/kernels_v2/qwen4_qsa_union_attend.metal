// SPDX-License-Identifier: Apache-2.0
// A 16-row NAX fragment holds two queries x eight GQA heads. Eight SIMD
// groups partition keys for QK. For PV, four groups serve each query.
using namespace mpp::tensor_ops;
constexpr uint Groups = 8;
constexpr float Lift = 16384.0f;
const uint pair = threadgroup_position_in_grid.x;
const uint head = threadgroup_position_in_grid.y;
const ushort lane = thread_index_in_simdgroup;
const ushort sg = simdgroup_index_in_threadgroup;
const uint y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint x = (lane & 1) | ((lane >> 2) & 2);
const uint q0 = pair * 2, q1 = min(q0 + 1, uint(q_shape[2] - 1));
const uint end0 = params[0] + q0 + 1, end1 = params[0] + q1 + 1;
const uint length = sizes[pair] + uint(end0 % 4 || end1 % 4);
const device uint* list = packed + size_t(pair) * Capacity;
const device bfloat* query = q + (head * 8 + y) * q_strides[1] + q0 * q_strides[2] + 8 * x;
const device bfloat* kv = bank + head * bank_strides[2] + 8 * x;
auto row_offset = [&](uint e, uint part) -> ulong {
    // Masked tails must not read uninitialized V, even at zero probability.
    // Padding names the first initialized block with both masks clear.
    const uint live = max(e & 7, (e >> 3) & 7);
    const uint token = ((e >> 6) * 4) + min(part, live - 1u);
    const auto gap = bank_strides[0] - PageRows * bank_strides[1];
    return ulong(token) * bank_strides[1] + ulong(token / PageRows) * gap;
};

constexpr auto kd = matmul2d_descriptor(
    16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto vd = matmul2d_descriptor(
    16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply);
matmul2d<kd, execution_simdgroup> qk;
matmul2d<vd, execution_simdgroup> pv;
auto qa = qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb = qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto pa = pv.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto vb = pv.template get_right_input_cooperative_tensor<half, bfloat, float>();
using Q = metal::remove_addrspace_t<decltype(qa)>;
using K = metal::remove_addrspace_t<decltype(kb)>;
using P = metal::remove_addrspace_t<decltype(pa)>;
using V = metal::remove_addrspace_t<decltype(vb)>;
// A producer may already write the next tile while other groups finish PV.
// Reserve two tiles plus space for up to seven carried blocks. The fence
// after each score write prevents getting more than one tile ahead.
constexpr uint Blocks = 4 * Groups;
constexpr uint Ring = 2 * Blocks + 8;
threadgroup float4 score_ring[2][Ring][8];
threadgroup ulong rows[2][Ring][4];
uint2 cursor = 0, pending = 0;
// Keep two output fragments live per SIMD group. The two
// fragments use identical probability weights, computed only once.
const uint side_q = sg / (Groups / 2);
const uint channel = (sg % (Groups / 2)) * 32;
float maximum = -FLT_MAX, denom = 0;
float4 numerator[2][2] = {};

for (uint base = 0; base < length; base += Blocks) {
    const uint first = base + 4 * sg;
    const device bfloat* k0 = kv + row_offset(list[first + y / 4], y % 4);
    const device bfloat* k1 = kv + row_offset(list[first + 2 + y / 4], y % 4);
    float4 scores[2] = {};
    // Preserve the original permutation and two 128-channel partial dots.
    UNROLL for (ushort side = 0; side < 2; ++side) {
        auto dot = qk.template get_destination_cooperative_tensor<Q, K, float>();
        UNROLL for (ushort j = 0; j < 8; ++j) dot[j] = 0;
        UNROLL for (ushort d = 0; d < 4; ++d) {
            const uint off = 32 * d + 128 * side;
            const auto a = *(const device vec<bfloat, 8>*)(k0 + off);
            const auto b = *(const device vec<bfloat, 8>*)(k1 + off);
            const auto u = *(const device vec<bfloat, 8>*)(query + off);
            const auto v = *(const device vec<bfloat, 8>*)(query + off + (q1 - q0) * q_strides[2]);
            UNROLL for (ushort j = 0; j < 4; ++j) {
                qa[j] = u[j]; qa[4 + j] = v[j];
                qa[8 + j] = u[j + 4]; qa[12 + j] = v[j + 4];
                kb[j] = a[j]; kb[4 + j] = b[j];
                kb[8 + j] = a[j + 4]; kb[12 + j] = b[j + 4];
            }
            qk.run(qa, kb, dot);
        }
        UNROLL for (ushort h = 0; h < 2; ++h)
            UNROLL for (ushort j = 0; j < 4; ++j) scores[h][j] += dot[4 * h + j];
    }
    // Independently compact the union scores into each query's original
    // block order. Keep up to seven pending blocks between 32-block tiles.
    const uint entry = list[base + lane];
    const uint2 visible((entry & 7) != 0, (entry & 56) != 0);
    const uint2 position = pending + simd_prefix_exclusive_sum(visible);
    const uint2 ready = pending + simd_sum(visible);
    const ushort block = 4 * sg + x;
    const uint item = simd_shuffle(entry, block);
    const uint2 rank = simd_shuffle(position, block);
    UNROLL for (ushort h = 0; h < 2; ++h) {
        const uint n = (item >> (3 * h)) & 7;
        if (n) {
            const uint at = (cursor[h] + rank[h]) % Ring;
            score_ring[h][at][y] = select(
                float4(-INFINITY), scores[h] * scale[0], uint4(0, 1, 2, 3) < n);
            // Lanes 0..3 hold the four tokens of the block.
            if (y < 4) rows[h][at][y] = row_offset(item, y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each query still consumes eight selected blocks per online update.
    // Pad an incomplete final tile with a valid V address and a zero weight.
    const bool last = base + Blocks >= length;
    const uint available = ready[side_q];
    const uint limit = last ? available : (available & ~7u);
    for (uint i = 0; i < limit; i += 8) {
        vec<bfloat, 8> loaded[2][4];
        UNROLL for (ushort chunk = 0; chunk < 2; ++chunk) {
            UNROLL for (ushort r = 0; r < 4; ++r) {
                const uint pos = min(i + 2 * r + y / 4, available - 1);
                const ulong row = rows[side_q][(cursor[side_q] + pos) % Ring][y % 4];
                loaded[chunk][r] = *(const device vec<bfloat, 8>*)(
                    kv + row + 256 + channel + chunk * 128);
            }
        }
        float4 logits[2];
        float peak = -INFINITY;
        UNROLL for (ushort f = 0; f < 2; ++f) {
            const uint pos = i + 4 * f + x;
            const float4 z = pos < available
                ? score_ring[side_q][(cursor[side_q] + pos) % Ring][y] : float4(-INFINITY);
            logits[f] = z;
            peak = max(peak, max(max(z.x, z.y), max(z.z, z.w)));
        }
        peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
        peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
        const float next = max(maximum, peak);
        float added = 0;
        UNROLL for (ushort f = 0; f < 2; ++f) {
            UNROLL for (ushort j = 0; j < 4; ++j) {
                const float w = fast::exp(logits[f][j] - next);
                added += w;
                const float scaled = w * Lift;
                const half hi = half(scaled);
                pa[8 * f + j] = hi;
                pa[8 * f + 4 + j] = half(scaled - float(hi));
            }
        }
        added += simd_shuffle_xor(added, ushort(1));
        added += simd_shuffle_xor(added, ushort(8));
        const float factor = fast::exp(maximum - next);
        maximum = next;
        denom = denom * factor + added;
        UNROLL for (ushort chunk = 0; chunk < 2; ++chunk) {
            UNROLL for (ushort r = 0; r < 4; ++r) {
                const auto v = loaded[chunk][r];
                UNROLL for (ushort j = 0; j < 4; ++j) {
                    const ushort at = 16 * (r / 2) + 4 * (r % 2) + j;
                    vb[at] = v[j];
                    vb[at + 8] = v[j + 4];
                }
            }
            auto tile = pv.template get_destination_cooperative_tensor<P, V, float>();
            pv.run(pa, vb, tile);
            UNROLL for (ushort a = 0; a < 2; ++a) {
                numerator[chunk][a] *= factor;
                UNROLL for (ushort j = 0; j < 4; ++j)
                    numerator[chunk][a][j] += tile[8 * a + j] + tile[8 * a + 4 + j];
            }
        }
    }
    // All groups produce scores for both queries in the next tile.
    pending = ready & 7u;
    cursor = (cursor + (ready & ~7u)) % Ring;
}
if (side_q && q0 == q1) return;
const float inv = 1.0f / (denom * Lift);
auto dest = out + ((q0 + side_q) * 16 + head * 8 + y) * 256 + channel + 8 * x;
UNROLL for (ushort chunk = 0; chunk < 2; ++chunk) {
    UNROLL for (ushort a = 0; a < 2; ++a)
        *(device bfloat4*)(dest + chunk * 128 + 4 * a) = bfloat4(numerator[chunk][a] * inv);
}
