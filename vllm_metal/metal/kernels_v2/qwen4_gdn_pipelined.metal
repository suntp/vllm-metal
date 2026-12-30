// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 oMLX contributors. Adapted from gated_delta_pipelined.
// Stage 12 timesteps, prefetch the next block, and reduce four independent
// Q dots outside the recurrent dependency chain. Keep the fixed steps
// explicitly expanded: the equivalent loop was slower on the M5 Pro.
// Each dot uses the packed kernel's four-channel FMAs and adjacent-pair sums.

    constexpr int TB = 12;
    constexpr int DB = 16;
    constexpr int NT = 128;
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int row0 = cu_seqlens[b];
    const int steps = cu_seqlens[b+1] - row0;
    const int hk = hv / (Hv / Hk);
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;   // value row within the threadgroup
    const int seg = tid % 8;
    // XOR 4,2,1 is XOR 1,2,4 of the contiguous 16-channel fragments.
    const int dk_seg = ((seg & 1) << 2) | (seg & 2) | ((seg & 4) >> 2);  // lane within the row

    threadgroup T k_s[TB][Dk];
    threadgroup T q_s[TB][Dk];
    threadgroup float v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];
    threadgroup T y_s[TB][DB];

    const size_t krow = (size_t)Hk * Dk;
    const size_t vrow = (size_t)Hv * Dv;
    const device T* k_base = k + ((size_t)row0 * Hk + hk) * Dk;
    const device T* q_base = q + ((size_t)row0 * Hk + hk) * Dk;
    const device T* v_base = v + ((size_t)row0 * Hv + hv) * Dv + dv0;
    device T* y_base = y + ((size_t)row0 * Hv + hv) * Dv + dv0;

    // Four contiguous float4 fragments per lane, in the packed kernel reduction order.
    float4 st[4];
    {
        const device float4* S_in = (const device float4*)(
            state_in + size_t(slot_mapping[b]) * state_in_strides[0] + ((size_t)hv * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) st[i] = S_in[4 * dk_seg + i];
    }

    // register prefetch of one block (k/q rows, v slice, g, beta)
    constexpr int KQ4 = TB * Dk / 4;
    constexpr int NKQ = (KQ4 + NT - 1) / NT;
    constexpr int V4 = TB * DB / 4;
    constexpr int NV = (V4 + NT - 1) / NT;
    vec<T, 4> pk[NKQ];
    vec<T, 4> pq[NKQ];
    vec<T, 4> pv[NV];
    float pg = 0.0f, pb = 0.0f;
#define GDN_PIPE_FETCH(T0N) { \
        const int ttn = min(TB, steps - (T0N)); \
        for (int j = 0; j < NKQ; ++j) { \
            const int p = tid + j * NT; \
            if (p < ttn * (Dk / 4)) { \
                const int r = p / (Dk / 4), c4 = p % (Dk / 4); \
                const size_t off = (size_t)((T0N) + r) * krow + 4 * c4; \
                pk[j] = *(const device vec<T, 4>*)(k_base + off); \
                pq[j] = *(const device vec<T, 4>*)(q_base + off); \
            } \
        } \
        for (int j = 0; j < NV; ++j) { \
            const int p = tid + j * NT; \
            if (p < ttn * (DB / 4)) { \
                const int r = p / (DB / 4), c4 = p % (DB / 4); \
                pv[j] = *(const device vec<T, 4>*)( \
                    v_base + (size_t)((T0N) + r) * vrow + 4 * c4); \
            } \
        } \
        if (tid < ttn) { \
            pg = g[((size_t)row0 + (T0N) + tid) * Hv + hv]; \
            pb = beta[((size_t)row0 + (T0N) + tid) * Hv + hv]; \
        } \
    }
    GDN_PIPE_FETCH(0)

#define LOAD_GDN_OPERANDS(AT) k_next[0] = float4(*(const threadgroup vec<T, 4>*)(&k_s[AT][4 * (4 * dk_seg + 0)])); \
k_next[1] = float4(*(const threadgroup vec<T, 4>*)(&k_s[AT][4 * (4 * dk_seg + 1)])); \
k_next[2] = float4(*(const threadgroup vec<T, 4>*)(&k_s[AT][4 * (4 * dk_seg + 2)])); \
k_next[3] = float4(*(const threadgroup vec<T, 4>*)(&k_s[AT][4 * (4 * dk_seg + 3)])); \
g_next = g_s[AT]; b_next = b_s[AT]; v_next = v_s[AT][rg];
#define REDUCE_GDN_FOUR(AT) { \
const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0; \
float qa = qb2 ? pq4[2] : pq4[0]; \
float qb = qb2 ? pq4[3] : pq4[1]; \
qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4); \
qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4); \
float qx = qb1 ? qb : qa; \
qx += simd_shuffle_xor(qb1 ? qa : qb, 2); \
qx += simd_shuffle_xor(qx, 1); \
if ((seg & 1) == 0) y_s[AT + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] = static_cast<T>(qx); \
}
#define REDUCE_GDN_ONE(AT) { \
float yq = pq_prev; \
yq += simd_shuffle_down(yq, 4); \
yq += simd_shuffle_down(yq, 2); \
yq += simd_shuffle_down(yq, 1); \
if (seg == 0) y_s[AT][rg] = static_cast<T>(yq); \
}
#define GDN_STEP(AT, LOAD_NEXT, REDUCE_PREVIOUS, DEST) { \
float4 kc[4]; \
for (int i = 0; i < 4; ++i) kc[i] = k_next[i]; \
const float gc = g_next, bc = b_next, vc = v_next; \
LOAD_NEXT \
float ak[4]; \
for (int i = 0; i < 4; ++i) { \
    st[i] = st[i] * gc; \
    float a = 0.0f; \
    for (short j = 0; j < 4; ++j) a = fma(st[i][j], kc[i][j], a); \
    ak[i] = a; \
} \
REDUCE_PREVIOUS \
float p = (ak[0] + ak[1]) + (ak[2] + ak[3]); \
p += simd_shuffle_xor(p, 4); \
p += simd_shuffle_xor(p, 2); \
p += simd_shuffle_xor(p, 1); \
float4 qc[4]; \
qc[0] = float4(*(const threadgroup vec<T, 4>*)(&q_s[AT][4 * (4 * dk_seg + 0)])); \
qc[1] = float4(*(const threadgroup vec<T, 4>*)(&q_s[AT][4 * (4 * dk_seg + 1)])); \
qc[2] = float4(*(const threadgroup vec<T, 4>*)(&q_s[AT][4 * (4 * dk_seg + 2)])); \
qc[3] = float4(*(const threadgroup vec<T, 4>*)(&q_s[AT][4 * (4 * dk_seg + 3)])); \
const float delta = (vc - p) * bc; \
float aq[4]; \
for (int i = 0; i < 4; ++i) { \
    st[i] = fma(kc[i], float4(delta), st[i]); \
    float a = 0.0f; \
    for (short j = 0; j < 4; ++j) a = fma(st[i][j], qc[i][j], a); \
    aq[i] = a; \
} \
DEST = (aq[0] + aq[1]) + (aq[2] + aq[3]); \
}
#define GDN_NONE

    float4 k_next[4];
    float g_next = 0.0f, b_next = 0.0f, v_next = 0.0f;
    float pq_prev = 0.0f;
    float pq4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // End a tile at the checkpoint so the already computed FP32 state
    // can be published without replaying any earlier timesteps.
    int meta = Checkpoint ? cu_seqlens[num_requests + 1 + b] : 0;
    int stop = Checkpoint ? cu_seqlens[meta] : 0;
    for (int t0 = 0, tt; t0 < steps; t0 += tt) {
        tt = min(TB, (t0 < stop ? stop : steps) - t0);
        for (int j = 0; j < NKQ; ++j) {
            const int p = tid + j * NT;
            if (p < tt * (Dk / 4)) {
                const int r = p / (Dk / 4), c4 = p % (Dk / 4);
                *(threadgroup vec<T, 4>*)(&k_s[r][4 * c4]) = pk[j];
                *(threadgroup vec<T, 4>*)(&q_s[r][4 * c4]) = pq[j];
            }
        }
        for (int j = 0; j < NV; ++j) {
            const int p = tid + j * NT;
            if (p < tt * (DB / 4)) {
                const int r = p / (DB / 4), c4 = p % (DB / 4);
                *(threadgroup float4*)(&v_s[r][4 * c4]) = float4(pv[j]);
            }
        }
        if (tid < tt) {
            g_s[tid] = pg;
            b_s[tid] = pb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + tt < steps) GDN_PIPE_FETCH(t0 + tt)
        LOAD_GDN_OPERANDS(0)
        if (tt == TB) {
            GDN_STEP(0, LOAD_GDN_OPERANDS((0) + 1), GDN_NONE, pq4[0])
            GDN_STEP(1, LOAD_GDN_OPERANDS((1) + 1), GDN_NONE, pq4[1])
            GDN_STEP(2, LOAD_GDN_OPERANDS((2) + 1), GDN_NONE, pq4[2])
            GDN_STEP(3, LOAD_GDN_OPERANDS((3) + 1), GDN_NONE, pq4[3])
            GDN_STEP(4, LOAD_GDN_OPERANDS((4) + 1), REDUCE_GDN_FOUR(0), pq4[0])
            GDN_STEP(5, LOAD_GDN_OPERANDS((5) + 1), GDN_NONE, pq4[1])
            GDN_STEP(6, LOAD_GDN_OPERANDS((6) + 1), GDN_NONE, pq4[2])
            GDN_STEP(7, LOAD_GDN_OPERANDS((7) + 1), GDN_NONE, pq4[3])
            GDN_STEP(8, LOAD_GDN_OPERANDS((8) + 1), REDUCE_GDN_FOUR(4), pq4[0])
            GDN_STEP(9, LOAD_GDN_OPERANDS((9) + 1), GDN_NONE, pq4[1])
            GDN_STEP(10, LOAD_GDN_OPERANDS((10) + 1), GDN_NONE, pq4[2])
            GDN_STEP(11, GDN_NONE, GDN_NONE, pq4[3])
            REDUCE_GDN_FOUR(8)
        } else {
            for (int t = 0; t < tt; ++t) {
                GDN_STEP(t, if (t + 1 < tt) { LOAD_GDN_OPERANDS((t) + 1) },
                         if (t > 0) REDUCE_GDN_ONE((t) - 1), pq_prev)
            }
            REDUCE_GDN_ONE(tt - 1)
        }
        if (Checkpoint && t0 + tt == stop) {
            const int dst = cu_seqlens[meta + 1];
            meta += 2;
            stop = cu_seqlens[meta];
            device float4* snapshot = (device float4*)(
                state_out + (((size_t)dst * Hv + hv) * Dv + dv0 + rg) * Dk);
            for (int i = 0; i < 4; ++i) snapshot[4 * dk_seg + i] = st[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * (DB / 4); p += NT) {
            const int r = p / (DB / 4), c4 = p % (DB / 4);
            *(device vec<T, 4>*)(y_base + (size_t)(t0 + r) * vrow + 4 * c4) =
                *(threadgroup vec<T, 4>*)(&y_s[r][4 * c4]);
        }
    }
#undef LOAD_GDN_OPERANDS
#undef REDUCE_GDN_FOUR
#undef REDUCE_GDN_ONE
#undef GDN_STEP
#undef GDN_NONE
#undef GDN_PIPE_FETCH

    {
        device float4* S_out = (device float4*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) S_out[4 * dk_seg + i] = st[i];
    }
