// SPDX-License-Identifier: Apache-2.0 AND MIT
// Keep the shared projection in the final plane of the routed gate/up grid.
// The two SIMD groups accumulate disjoint halves of K and reduce once in FP32.
// All earlier planes fall through to qwen4_moe_selected_gate_up.metal.
static_assert(GROUPS == 2 && I == 512 && H == 2048 && Tokens * TOPK >= H / 32);
if (threadgroup_position_in_grid.z == I / (GROUPS * ROWS)) {
    uint tile = threadgroup_position_in_grid.y;
    if (tile >= H / 32)
        return;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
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
                uint w = shared_w[(tile * 32 + r * 8 + f.y) * 128 + k / 4];
                for (uint j = 0; j < 4; j++) {
                    bfloat v = bfloat(scale[r] * float((w >> (j * 8)) & 255) + bias[r]);
                    if (r < 2)
                        b[r * 4 + j] = v;
                    else
                        c[(r - 2) * 4 + j] = v;
                }
            }
            for (uint r = 0; r < 2; r++) {
                uint t = f.y + r * 8;
                bfloat4 vals = t < Tokens
                                   ? *(device const bfloat4 *)(shared_in + t * 512 + k)
                                   : bfloat4(0);
                for (uint j = 0; j < 4; j++)
                    a[r * 4 + j] = vals[j];
            }
            nax_gemm_mma<bfloat>(lo, hi, a, b, c);
        }
    }
    threadgroup nax_gemm_acc scratch[2][32];
    if (sg) {
        scratch[0][lane] = lo;
        scratch[1][lane] = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        lo += scratch[0][lane];
        hi += scratch[1][lane];
        for (uint h = 0; h < Tokens / 8; h++) {
            uint p = (f.y + 8 * h) * 2048 + tile * 32 + f.x;
            for (uint j = 0; j < 4; j++) {
                shared_out[p + j] = bfloat(lo[h * 4 + j]);
                shared_out[p + j + 16] = bfloat(hi[h * 4 + j]);
            }
        }
    }
    return;
}
