// SPDX-License-Identifier: Apache-2.0 AND MIT
// Schedule the shared projection in the first plane of the routed gate/up grid.
// Each pair of SIMD groups owns one output tile and reduces K in FP32.
// All later planes fall through to qwen4_moe_selected_gate_up.metal.
static_assert(GROUPS % 2 == 0 && I == 512 && H == 2048 && 8 * TOPK >= H / 32);
const uint tokens = uint(x_shape[1]);
if (threadgroup_position_in_grid.z == 0) {
    constexpr uint pairs = GROUPS / 2;
    static_assert(H % (32 * pairs) == 0);
    const uint pair = simdgroup_index_in_threadgroup / 2;
    const uint index = threadgroup_position_in_grid.y * pairs + pair;
    const uint first = (index / (H / 32)) * 16;
    const uint tile = index % (H / 32);
    if (first >= tokens)
        return;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup % 2;
    const short2 f = nax_gemm_coord(lane);
    nax_gemm_acc lo(0.f), hi(0.f);
    for (uint base = sg * 256; base < (sg + 1) * 256; base += 128) {
        float scale[4], bias[4];
        for (uint j = 0; j < 4; j++) {
            uint g = (tile * 32 + j * 8 + f.y) * 4 + base / 128;
            scale[j] = shared_s[g];
            bias[j] = shared_b[g];
        }
#pragma unroll
        for (uint part = 0; part < 8; ++part) {
            uint k = base + part * 16 + f.x;
            vec<bfloat, 8> a, b, c;
            for (uint r = 0; r < 4; r++) {
                const float4 w = qwen4_unpack_q8(
                    shared_w[(tile * 32 + r * 8 + f.y) * 128 + k / 4]);
                for (uint j = 0; j < 4; j++) {
                    bfloat v = bfloat(scale[r] * w[j] + bias[r]);
                    if (r < 2)
                        b[r * 4 + j] = v;
                    else
                        c[(r - 2) * 4 + j] = v;
                }
            }
            for (uint r = 0; r < 2; r++) {
                uint t = first + f.y + r * 8;
                bfloat4 vals = t < tokens
                                   ? *(device const bfloat4 *)(shared_in + t * 512 + k)
                                   : bfloat4(0);
                for (uint j = 0; j < 4; j++)
                    a[r * 4 + j] = vals[j];
            }
            nax_gemm_mma<bfloat>(lo, hi, a, b, c);
        }
    }
    threadgroup nax_gemm_acc scratch[pairs][2][32];
    if (sg) {
        scratch[pair][0][lane] = lo;
        scratch[pair][1][lane] = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        lo += scratch[pair][0][lane];
        hi += scratch[pair][1][lane];
        for (uint h = 0; h < 2; h++) {
            if (first + f.y + 8 * h >= tokens) continue;
            uint p = (first + f.y + 8 * h) * 2048 + tile * 32 + f.x;
            for (uint j = 0; j < 4; j++) {
                shared_out[p + j] = bfloat(lo[h * 4 + j]);
                shared_out[p + j + 16] = bfloat(hi[h * 4 + j]);
            }
        }
    }
    return;
}

// Extra groups cover only the shared plane. Guard before reading indices.
if (threadgroup_position_in_grid.y >= tokens * TOPK) return;
#define SHARED_FIRST 1
