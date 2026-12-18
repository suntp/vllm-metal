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
gdn_conv_l2<T, HK, HV>(input, conv_state_in, weights, conv_state_out, activation,
                       req, start, length, row, head, lane, state_base, true);
uint index = token * HK * HEAD_DIM + (head % HK) * HEAD_DIM + lane * 4;
for (uint i = 0; i < 4; ++i) {
    if (head < HK) q_out[index + i] = activation[i];
    else if (head < 2 * HK) k_out[index + i] = activation[i];
    else v_out[(token * HV + head - 2 * HK) * HEAD_DIM + lane * 4 + i] = activation[i];
}
