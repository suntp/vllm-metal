// SPDX-License-Identifier: Apache-2.0 AND MIT
// Split K and fragment ordering follow MLX 0.32.5 affine_qmv_nax.
// The two sixteen-column fragments use different projections. Activation
// consumes the two accumulators directly after the split-K reduction.
static_assert(Tokens == 8 || Tokens == 16);
constexpr uint channels = 512;
constexpr uint tiles = channels / 16;
const uint tile = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
if (tile >= tiles) {
    // Each token has one top-k and one scalar gate SIMD group.
    const uint task = (tile - tiles) * 8 + sg;
    const uint token = task / 2;
    if ((task & 1) == 0) {
        moe_select<true>(logits + token * EXPERTS, lane, 0, indices + token * TOPK,
                         scores + token * TOPK);
    } else {
        bfloat16_t value[1];
        hc_qmv<2048, true>(x + token * 2048, scale_w, scale_s, scale_b, 0, lane, value);
        if (!lane) {
            const float g = value[0];
            const bfloat e = bfloat(metal::precise::exp(metal::abs(g)));
            const bfloat d = bfloat(1.0f + float(e));
            const bfloat tail = bfloat(metal::precise::divide(1.0f, float(d)));
            alpha[token] = g < 0.0f ? tail : bfloat(1.0f - float(tail));
        }
    }
    return;
}
const short2 coord = nax_gemm_coord(lane);
const uint col = tile * 16 + coord.y;
nax_gemm_acc gl(0.f), up(0.f);
for (uint base = sg * 128; base < 2048; base += 1024) {
    const uint k = base + 8 * coord.x;
    float gs[2], gb[2], us[2], ub[2];
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint p = (col + i * 8) * 16 + base / 128;
        gs[i] = gate_s[p];
        gb[i] = gate_b[p];
        us[i] = up_s[p];
        ub[i] = up_b[p];
    }
#pragma unroll
    for (uint z = 0; z < 8; ++z) {
        vec<bfloat, 8> input, g, u;
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const uint row = coord.y + h * 8;
            const uint off = (col + h * 8) * 512 + k / 4 + z;
            uint w0 = gate_w[off], w1 = up_w[off];
            bfloat4 xs = row < Tokens
                             ? *(device const bfloat4 *)(x + row * 2048 + k + z * 4)
                             : bfloat4(0);
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                input[h * 4 + j] = xs[j];
                g[h * 4 + j] = bfloat(gs[h] * float((w0 >> (8 * j)) & 255) + gb[h]);
                u[h * 4 + j] = bfloat(us[h] * float((w1 >> (8 * j)) & 255) + ub[h]);
            }
        }
        nax_gemm_mma<bfloat>(gl, up, input, g, u);
    }
}
// Preserve the original split-K ordering and round the two
// projections independently before the gated product.
threadgroup nax_gemm_acc scratch[7][2][32];
if (sg) {
    scratch[sg - 1][0][lane] = gl;
    scratch[sg - 1][1][lane] = up;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    for (uint part = 0; part < 7; ++part) {
        gl += scratch[part][0][lane];
        up += scratch[part][1][lane];
    }
    for (uint i = 0; i < Tokens / 8; ++i) {
        bfloat result[8];
        for (uint j = 0; j < 4; ++j) {
            result[j] = bfloat(gl[i * 4 + j]);
            result[j + 4] = bfloat(up[i * 4 + j]);
        }
        moe_store_swiglu<4>(shared_in + (coord.y + 8 * i) * 512 + tile * 16 + coord.x,
                            result);
    }
}
