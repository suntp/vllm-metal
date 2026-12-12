// SPDX-License-Identifier: Apache-2.0
const uint sorted = thread_position_in_grid.x;
const uint original = order[sorted];
experts[sorted] = flat[original];
rows[sorted] = original / 8u;
inverse[original] = sorted;
