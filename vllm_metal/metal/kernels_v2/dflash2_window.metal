// SPDX-License-Identifier: Apache-2.0
// One pair of successive draft tokens for all eight heads sharing this KV head.
const short2 f = nax_coord();
const uint block = threadgroup_position_in_grid.y;
// Each group has T / 2 pairs. NAX row f.y + 8*r selects
// query head f.y of the first or second token in this pair.
const uint h = threadgroup_position_in_grid.z;
const uint base = block * Span;
const uint group = h / (T / 2), sub = (h % (T / 2)) * 2;
// Draft attention still runs in logical order, including the causal
// exclusion at the front of the window. Only the physical address rotates.
#ifdef ROTATED
const uint origin = uint(origins[group / 2]);
#else
constexpr uint origin = 0;
#endif
auto physical = [&](uint t) {
    uint p = origin + t;
    return p >= Capacity ? p - Capacity : p;
};
// The bank is [layer, request, K0/K1/V0/V1, history, channel].
const size_t request = size_t(layer_index) * hist_shape[1] + group / 2;
device const bfloat *keys = hist + (request * 4 + group % 2) * Capacity * 128;
device const bfloat *vals = keys + 2 * Capacity * 128;
nax_frag8<float> out[8];
#pragma unroll
for (uint j = 0; j < 8; j++)
    out[j] = 0.0f;
float m[2] = {-INFINITY, -INFINITY}, s[2] = {0, 0};
for (uint z = base; z < base + Span; z += 32) {
    nax_frag8<float> lo(0.f), hi(0.f);
#pragma unroll
    for (uint d = 0; d < 128; d += 16) {
        nax_frag8<bfloat> a, b, c;
#pragma unroll
        for (uint r = 0; r < 2; r++) {
            uint pos = (group * 8 + f.y) * T + sub + r;
            uint key = z + f.y + r * 8;
            bfloat4 qr = *(device const bfloat4 *)(q + pos * 128 + d + f.x);
            bfloat4 kb = *(device const bfloat4 *)(keys + physical(key) * 128 + d + f.x);
            bfloat4 kc =
                *(device const bfloat4 *)(keys + physical(key + 16) * 128 + d + f.x);
            for (uint j = 0; j < 4; j++) {
                a[4 * r + j] = qr[j];
                b[4 * r + j] = kb[j];
                c[4 * r + j] = kc[j];
            }
        }
        nax_mma<float, bfloat, bfloat, true>(lo, hi, a, b, c);
    }
    // The new token at offset t excludes the first t+1 past keys.
    // The tail is merged separately and can see only positions <= t.
    for (uint r = 0; r < 2; r++)
        for (uint j = 0; j < 4; j++) {
            uint e = 4 * r + j;
            lo[e] =
                (z + f.x + j <= sub + r) ? -INFINITY : lo[e] * 0.08838834765f;
            hi[e] *= 0.08838834765f;
        }
    float top[2] = {m[0], m[1]};
    nax_row_reduce<NaxMaxOp>(lo, top);
    nax_row_reduce<NaxMaxOp>(hi, top);
    for (uint r = 0; r < 2; r++) {
        float a = fast::exp(m[r] - top[r]);
        m[r] = top[r];
        s[r] *= a;
        for (uint j = 0; j < 4; j++) {
            uint e = 4 * r + j;
            lo[e] = fast::exp(lo[e] - top[r]);
            hi[e] = fast::exp(hi[e] - top[r]);
            for (uint d = 0; d < 8; d++)
                out[d][e] *= a;
        }
    }
    nax_row_reduce<NaxSumOp>(lo, s);
    nax_row_reduce<NaxSumOp>(hi, s);
#pragma unroll
    for (uint d = 0; d < 8; d += 2) {
#pragma unroll
        for (uint t = 0; t < 2; t++) {
            nax_frag8<bfloat> b, c;
            for (uint r = 0; r < 2; r++) {
                uint pos = physical(z + 16 * t + f.y + 8 * r) * 128 + d * 16 + f.x;
                bfloat4 vb = *(device const bfloat4 *)(vals + pos);
                bfloat4 vc = *(device const bfloat4 *)(vals + pos + 16);
                for (uint j = 0; j < 4; j++) {
                    b[4 * r + j] = vb[j];
                    c[4 * r + j] = vc[j];
                }
            }
            nax_mma<float, float, bfloat, false>(out[d], out[d + 1],
                                                 t == 0 ? lo : hi, b, c);
        }
    }
}
for (uint r = 0; r < 2; r++) {
    uint pos = (group * 8 + f.y) * T + sub + r;
    device float *dst = part + (pos * P + block) * 132;
    for (uint d = 0; d < 8; d++)
        for (uint j = 0; j < 4; j++)
            dst[d * 16 + f.x + j] = out[d][4 * r + j];
    if (f.x == 0) {
        *(device float4 *)(dst + 128) = float4(m[r], s[r], 0.f, 0.f);
    }
}
