// SPDX-License-Identifier: Apache-2.0 AND MIT
// Split K and fragment ordering follow MLX 0.32.5 affine_qmv_nax.
// The two sixteen-column fragments use different projections. Activation
// consumes the two accumulators directly after the split-K reduction.
const uint tokens = uint(x_shape[1]);
constexpr uint channels = 512;
constexpr uint tiles = channels / 16;
const uint tile = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
#ifdef SHARED_MATRIX
constexpr uint parts = 4;
const uint first = threadgroup_position_in_grid.y * 16;
#else
constexpr uint parts = 8;
constexpr uint first = 0;
if (tile >= tiles) {
    // Each token has one top-k and one scalar gate SIMD group.
    const uint task = (tile - tiles) * 8 + sg;
    const uint token = task / 2;
    if (token >= tokens) return;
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
#endif
const short2 coord = nax_gemm_coord(lane);
const uint col = tile * 16 + coord.y;
nax_gemm_acc gl(0.f), up(0.f);
#ifdef SHARED_MATRIX
// MLX split-K QMM uses contiguous partitions, in 16-channel K order.
for (uint base = sg * 512; base < (sg + 1) * 512; base += 128) {
    const uint k = base + coord.x;
    constexpr uint stride = 16;
#else
for (uint base = sg * 128; base < 2048; base += 1024) {
    const uint k = base + 8 * coord.x;
    constexpr uint stride = 4;
#endif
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
            const uint row = first + coord.y + h * 8;
            const uint off = (col + h * 8) * 512 + (k + z * stride) / 4;
            const float4 w0 = qwen4_unpack_q8(gate_w[off]);
            const float4 w1 = qwen4_unpack_q8(up_w[off]);
            bfloat4 xs = row < tokens
                             ? *(device const bfloat4 *)(x + row * 2048 + k + z * stride)
                             : bfloat4(0);
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                input[h * 4 + j] = xs[j];
                g[h * 4 + j] = bfloat(gs[h] * w0[j] + gb[h]);
                u[h * 4 + j] = bfloat(us[h] * w1[j] + ub[h]);
            }
        }
        nax_gemm_mma<bfloat>(gl, up, input, g, u);
    }
}
// Preserve the original split-K ordering and round the two
// projections independently before the gated product.
threadgroup nax_gemm_acc scratch[parts - 1][2][32];
if (sg) {
    scratch[sg - 1][0][lane] = gl;
    scratch[sg - 1][1][lane] = up;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    for (uint part = 0; part < parts - 1; ++part) {
        gl += scratch[part][0][lane];
        up += scratch[part][1][lane];
    }
    for (uint i = 0; i < 2; ++i) {
        if (first + coord.y + 8 * i >= tokens) continue;
        bfloat result[8];
        for (uint j = 0; j < 4; ++j) {
            result[j] = bfloat(gl[i * 4 + j]);
            result[j + 4] = bfloat(up[i * 4 + j]);
        }
        moe_store_swiglu<4>(shared_in + (first + coord.y + 8 * i) * 512 + tile * 16 + coord.x,
                            result);
    }
}
