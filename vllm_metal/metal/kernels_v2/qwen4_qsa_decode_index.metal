// SPDX-License-Identifier: Apache-2.0
// MLX 0.32.5 flattens [1,4,1,128] to M=4. For N>512, K=128
// there is no split-K. Use Steel's FP32 fragments and increasing K order.
#pragma clang fp reassociate(off) contract(off)
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint pair = ((lane >> 2) & 2) | (lane & 1);
const uint page_rows = keys_shape[1];
const uint first = threadgroup_position_in_grid.y * QSA_TILE;
const uint length = threadgroups_per_grid.y * QSA_TILE - padding;
const uint head = row & 3;
const device bfloat16_t* q = query + head * query_strides[1];

#if QSA_NAX
// BaseNAXFrag assigns two rows of four adjacent values per lane.
// Only the first four rows of the M tile contribute to the output.
constexpr uint width = 4, tiles = 2;
constexpr auto desc = matmul2d_descriptor(
    16, 32, 16, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto lhs = op.template get_left_input_cooperative_tensor<float, float, float>();
auto rhs = op.template get_right_input_cooperative_tensor<float, float, float>();
auto acc = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(lhs)>,
    metal::remove_addrspace_t<decltype(rhs)>, float>();
for (uint i = 0; i < 16; ++i) acc[i] = 0.0f;
ulong offsets[4];
for (uint i = 0; i < 4; ++i) {
    const uint col = min(first + row + 8 * i, length - 1u);
    offsets[i] = ulong(pages[col / page_rows]) * keys_strides[0]
               + (col % page_rows) * keys_strides[1];
}
for (uint k = 0; k < 128; k += 16) {
    for (uint j = 0; j < width; ++j) {
        const uint d = k + pair * width + j;
        lhs[j] = float(q[d * query_strides[3]]);
        lhs[j + 4] = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            rhs[i * 4 + j] = float(keys[offsets[i] + d]);
        }
    }
    op.run(lhs, rhs, acc);
}
#else
// BaseMMAFrag holds two adjacent columns. Load B transposed directly
// from the two logical keys, even when they straddle physical pages.
constexpr uint width = 2, tiles = 1;
simdgroup_float8x8 lhs, rhs;
simdgroup_float8x8 dots = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
ulong offsets[2];
for (uint j = 0; j < width; ++j) {
    const uint col = min(first + pair * width + j, length - 1u);
    offsets[j] = ulong(pages[col / page_rows]) * keys_strides[0]
               + (col % page_rows) * keys_strides[1];
}
for (uint k = 0; k < 128; k += 8) {
    for (uint j = 0; j < width; ++j) {
        lhs.thread_elements()[j] = float(q[(k + pair * width + j) * query_strides[3]]);
        rhs.thread_elements()[j] = float(keys[offsets[j] + k + row]);
    }
    simdgroup_multiply_accumulate(dots, lhs, rhs, dots);
}
const thread auto& acc = dots.thread_elements();
#endif

// col_reduce_small has four y threads. Thread zero adds rows 1,2,3
// sequentially. Keep this order before division and MLX argpartition.
for (uint tile = 0; tile < tiles; ++tile) {
    for (uint j = 0; j < width; ++j) {
        const float dot = acc[tile * 8 + j];
        // MLX Maximum selects the second operand on ties, including -0.
        const float rectified = (isnan(dot) || dot > 0.0f) ? dot : 0.0f;
        const float partial = rectified + 0.0f;
        float sum = partial;
        for (ushort h = 1; h < 4; ++h) {
            sum = simd_shuffle(partial, ushort((lane & 9) + 2 * h)) + sum;
        }
        const uint col = first + 16 * tile + pair * width + j;
        if (row == 0 && col < length) scores[col] = sum / divisor;
    }
}
