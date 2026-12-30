// SPDX-License-Identifier: Apache-2.0
// Each SIMD group packs a 32 x 64 tile. Give each lane 16 consecutive
// input values to match the activation loads. Center each
// unsigned byte once here. The projection still applies the same FP32
// bias correction for every activation group.
const uint tile = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint col = (tile / (K / 64)) * 32;
const uint k = tile % (K / 64) * 64;
#pragma unroll
for (ushort j = 0; j < 4; ++j) {
    uint4 runs;
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        const uint row = col + lane / 4 + r * 8;
        runs[r] = weights[row * (K / 4) + k / 4 + (lane % 4) * 4 + j];
    }
    ((device uint4*)packed)[tile * 128 + j * 32 + lane] = runs ^ 0x80808080u;
}
// A group-128 scale covers two tiles. Exactly one of them publishes it.
if (k % Group == 0) {
    const uint src = (col + lane) * (K / Group) + k / Group;
    const uint dest = col * (K / Group) + k / Group * 32 + lane;
    scale[dest] = scales[src];
    bias[dest] = biases[src];
}
