// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 5872dbca qwen35_moe_router.py.
// One SIMD group per expert, preserving MLX's four columns per lane and
// shuffle-down reduction for a row-major [256, 2048] router.
const uint lane = thread_index_in_simdgroup;
const uint expert = thread_position_in_grid.y;
const uint token = thread_position_in_grid.z;
float sum = 0.0f;
for (uint col = lane * 4; col < H; col += 128) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        sum += weight[expert * H + col + i] * float(x[token * H + col + i]);
    }
}
#pragma clang loop unroll(full)
for (ushort stride = 16; stride > 0; stride >>= 1) {
    sum += simd_shuffle_down(sum, stride);
}
if (lane == 0) logits[token * 256 + expert] = bfloat16_t(sum);
