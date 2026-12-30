// SPDX-License-Identifier: Apache-2.0
// Keep the same output tile adjacent across requests for weight reuse.
const uint lane = thread_index_in_simdgroup;
const uint index = threadgroup_position_in_grid.y;
const uint expert = indices[index];
#ifdef SHARED_FIRST
const uint plane = threadgroup_position_in_grid.z - 1;
#else
const uint plane = threadgroup_position_in_grid.z;
#endif
const uint row = (plane * GROUPS + simdgroup_index_in_threadgroup) * ROWS;
const auto hidden = x + (index / TOPK) * H;
const AffineBank banks[] = {{gate_w, gate_s, gate_b}, {up_w, up_s, up_b}};
bfloat16_t result[2 * ROWS];
moe_qmv<H, 4, 64, ROWS, LANE_Q4>(hidden, banks, expert * I + row, lane, result);
if (lane == 0) moe_store_swiglu<ROWS>(activated + index * I + row, result);
