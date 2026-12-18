// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from mlx-lm/models/gated_delta.py (mlx-lm#1559).
// Copyright © 2025 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//

// Each threadgroup advances one value head through one or two rows.
// Work is split over 16 SIMD groups of 8 value channels. Only compact
// batch rows are written. The paged source is still the rollback point.
const uint req = threadgroup_position_in_grid.y;
const uint hv = threadgroup_position_in_grid.x;
const uint hk = hv / 2;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
#ifdef PAIR_GATE_Q8
const uint slot = req;
#else
const uint slot = uint(slot_mapping[req]);
#endif
const uint dv = sg * 8 + lane / 4;
const uint col = (lane % 4) * 32;
const uint elem = (hv * 128 + dv) * 128 + col;
threadgroup T queries[STEPS][128], keys[STEPS][128], values[STEPS][128];
threadgroup T outputs[STEPS][128], betas[STEPS];
threadgroup float decays[STEPS];
float state[32];
for (uint i = 0; i < 32; ++i) {
    state[i] = state_in[int64_t(slot) * state_in_strides[0] + elem + i];
#ifdef RESUME_PAIR
    if (prev_keep[slot] == 2) {
        const uint row = slot * 2 + 1;
        state[i] = replay_gdn(state[i], prev_g[row * HV + hv],
            float(prev_k[(row * HK + hk) * 128 + col + i]),
            prev_delta[(slot * HV + hv) * 128 + dv]);
    }
#endif
}

if (sg < 3 * STEPS) {
    uint t = sg / 3;
    uint component = sg % 3;
    uint row = req * STEPS + t;
    uint head = component == 2 ? 2 * HK + hv : component * HK + hk;
    bool write = component == 2 || !(hv & 1);
    T data[4];
    gdn_conv_l2<T, HK, HV>(input, conv_state_in, weights, conv_state_out, data,
        req, req * STEPS, STEPS, t, head, lane, int64_t(slot) * conv_state_in_strides[0], write);
    for (uint i = 0; i < 4; ++i) {
        uint c = lane * 4 + i;
        uint idx = (row * HK + hk) * 128 + c;
        if (component == 0) {
            queries[t][c] = data[i];
#ifndef SINGLE_ROW
            if (write) q_out[idx] = data[i];
#endif
        } else if (component == 1) {
            keys[t][c] = data[i];
#ifndef SINGLE_ROW
            if (write) k_out[idx] = data[i];
#endif
        } else {
            values[t][c] = data[i];
#ifndef SINGLE_ROW
            v_out[(row * HV + hv) * 128 + c] = data[i];
#endif
        }
    }

#ifdef PAIR_GATE_Q8
} else if (sg < 4*STEPS) {
    // Reuse the two idle SIMD groups immediately after convolution groups.
    // Keep the scalar gate projection's reduction order (8 columns/lane).
    const uint t = sg - 3*STEPS;
    const uint row = req * STEPS + t;
    const float2 ab = gdn_project_ab(hidden, a_w, a_s, a_b, b_w, b_s, b_b,
                                      row, hv, lane);
    T a=T(ab.x),b=T(ab.y);
    if(!lane){
        float2 pair=gdn_gates(a,b,dt_bias[hv],a_log[hv]);
        decays[t]=g[row*HV+hv]=pair.x;
        betas[t]=beta[row*HV+hv]=T(pair.y);
    }
}
#else
} else if (sg == 3 * STEPS && lane < STEPS) {
    uint j = (req * STEPS + lane) * HV + hv;
    float2 gates = gdn_gates(a[j], b[j], dt_bias[hv], a_log[hv]);
    decays[lane] = gates.x;
    betas[lane] = T(gates.y);
#ifndef SINGLE_ROW
    g[j] = gates.x;
    beta[j] = T(gates.y);
#endif
}
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);

// Preserve the four-channel partial sums and the packed scan's reduction order.
auto reduce = [](thread const float* p) {
    float sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    return sum;
};
for (uint t = 0; t < STEPS; ++t) {
    float partial[8];
    for (uint i = 0; i < 8; ++i) {
        float acc = 0.0f;
        for (uint j = 4 * i; j < 4 * i + 4; ++j) {
            state[j] *= decays[t];
            acc += state[j] * float(keys[t][col + j]);
        }
        partial[i] = acc;
    }
    float delta = (float(values[t][dv]) - reduce(partial)) * float(betas[t]);
#ifdef DEFER_PAIR
    if (t == 1 && col == 0) saved_delta[(req * HV + hv) * 128 + dv] = delta;
#endif
    for (uint i = 0; i < 8; ++i) {
        float acc = 0.0f;
        for (uint j = 4 * i; j < 4 * i + 4; ++j) {
            state[j] += float(keys[t][col + j]) * delta;
            acc += state[j] * float(queries[t][col + j]);
        }
        partial[i] = acc;
    }
    float y = reduce(partial);
    if (col == 0) outputs[t][dv] = T(y);
#ifdef DEFER_PAIR
    const bool store = t == 0;
#else
    const bool store = t + 1 == STEPS;
#endif
    if (store) {
        for (uint i = 0; i < 32; ++i) {
            state_out[req * HV * 128 * 128 + elem + i] = state[i];
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg < STEPS) {
    uint base = ((req * STEPS + sg) * HV + hv) * 128 + lane * 4;
    gdn_norm_gate<T>(outputs[sg] + lane * 4, z + base, weight, out + base, float(eps), lane * 4);
}
