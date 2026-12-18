// SPDX-License-Identifier: Apache-2.0
uint i = thread_position_in_grid.x;
float2 gates = gdn_gates(a[i], b[i], dt_bias[i], a_log[i]);
g[i] = gates.x;
beta[i] = bfloat16_t(gates.y);
