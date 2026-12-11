// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX's qwen35_gdn_prework.py (Copyright 2025 oMLX contributors)
// for variable-length packed requests backed by scheduler slots.
//
// Copyright (c) 2026 David Dalcu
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

// One SIMD group per packed token and head, four channels per lane.
constexpr uint HEAD_DIM = 128;
constexpr uint KEEP = 3;
constexpr uint CONV_DIM = (2 * HK + HV) * HEAD_DIM;
uint head = thread_position_in_grid.x / 32;
if (head >= 2 * HK + HV) return;
uint lane = thread_position_in_grid.x % 32;
uint token = thread_position_in_grid.y;
uint req = 0;
while (req + 1 < uint(num_requests) && token >= uint(cu_seqlens[req + 1])) {
    ++req;
}
uint start = uint(cu_seqlens[req]);
uint length = uint(cu_seqlens[req + 1]) - start;
uint row = token - start;
uint channel = head * HEAD_DIM + lane * 4;
int64_t state_base = int64_t(slot_mapping[req]) * conv_state_in_strides[0];

T activation[4];
T square_partial = T(0);
for (uint i = 0; i < 4; ++i) {
    uint c = channel + i;
    float acc = 0.0f;
    for (uint tap = 0; tap < KEEP + 1; ++tap) {
        uint pos = row + tap;
        T value = pos < KEEP
            ? conv_state_in[state_base + pos * CONV_DIM + c]
            : input[(start + pos - KEEP) * CONV_DIM + c];
        acc += float(value) * float(weights[c * (KEEP + 1) + tap]);
    }
    // Preserve the convolution and sigmoid rounding in nn.silu.
    T conv = T(acc);
    auto tail = 1 / (1 + metal::precise::exp(metal::abs(conv)));
    activation[i] = conv * T(conv < T(0) ? tail : 1 - tail);
    if (head < 2 * HK) {
        T sq = T(float(activation[i]) * float(activation[i]));
        square_partial = T(float(square_partial) + float(sq));
    }
}

if (head < 2 * HK) {
    // Match MLX's per-lane accumulation and Qwen4's activation-dtype
    // square, sum, epsilon add, rsqrt, and separate query scaling.
    float sum;
    if constexpr (metal::is_same_v<T, half>) {
        sum = float(simd_sum(square_partial));
    } else {
        sum = float(square_partial);
        for (short offset = 16; offset > 0; offset >>= 1) {
            sum += simd_shuffle_xor(sum, offset);
        }
    }
    T eps_sum = T(float(T(sum)) + float(T(1e-6f)));
    T inv = T(metal::precise::rsqrt(float(eps_sum)));
    if (head < HK) {
        uint out_base = (token * HK + head) * HEAD_DIM + lane * 4;
        T scale = T(metal::precise::rsqrt(float(HEAD_DIM)));
        for (uint i = 0; i < 4; ++i) {
            T normed = T(float(activation[i]) * float(inv));
            q_out[out_base + i] = T(float(normed) * float(scale));
        }
    } else {
        uint out_base = (token * HK + head - HK) * HEAD_DIM + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            k_out[out_base + i] = T(float(activation[i]) * float(inv));
        }
    }
} else {
    uint out_base = (token * HV + head - 2 * HK) * HEAD_DIM + lane * 4;
    for (uint i = 0; i < 4; ++i) {
        v_out[out_base + i] = activation[i];
    }
}

// The last three raw input rows become the next causal window. Decode
// rows and one/two-token prefill tails keep the rest of the old window.
uint out_state_base = req * KEEP * CONV_DIM + channel;
if (row == 0 && length < KEEP) {
    for (uint t = 0; t < KEEP - length; ++t) {
        for (uint i = 0; i < 4; ++i) {
            conv_state_out[out_state_base + t * CONV_DIM + i] =
                conv_state_in[state_base + (t + length) * CONV_DIM + channel + i];
        }
    }
}
if (row + KEEP >= length) {
    uint next_offset = out_state_base + (row + KEEP - length) * CONV_DIM;
    for (uint i = 0; i < 4; ++i) {
        conv_state_out[next_offset + i] = input[token * CONV_DIM + channel + i];
    }
}
