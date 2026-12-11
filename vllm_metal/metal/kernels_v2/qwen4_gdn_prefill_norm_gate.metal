// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX's qwen35_gdn_prework.py (Copyright 2025 oMLX contributors).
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

constexpr uint HEAD_DIM = 128;
uint head = thread_position_in_grid.x / 32;
if (head >= HV) return;
uint channel = (thread_position_in_grid.x % 32) * 4;
uint row_head = thread_position_in_grid.y * HV + head;
uint base = row_head * HEAD_DIM + channel;
float values[4];
float square_sum = 0.0f;
for (uint i = 0; i < 4; ++i) {
    values[i] = float(y[base + i]);
    square_sum += values[i] * values[i];
}
square_sum = simd_sum(square_sum);
float inv = metal::precise::rsqrt(square_sum / float(HEAD_DIM) + float(eps));
for (uint i = 0; i < 4; ++i) {
    // RMSNorm rounds to T before multiplying by the sigmoid in FP32.
    T normed = weight[channel + i] * T(values[i] * inv);
    float gate = float(z[base + i]);
    float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
    out[base + i] = T(float(normed) * (gate < 0.0f ? tail : 1.0f - tail));
}
