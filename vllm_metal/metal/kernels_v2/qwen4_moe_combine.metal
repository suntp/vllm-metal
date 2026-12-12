// SPDX-License-Identifier: Apache-2.0

const uint h = thread_position_in_grid.x;
const size_t row = thread_position_in_grid.y;
const size_t offset = row * K;
T sum = T(0.0f);
for (uint route = 0; route < K; ++route) {
    const size_t original = offset + route;
    const uint sorted_row = inverse[original];
    const T value = sorted[size_t(sorted_row) * H + h];
    const T product = T(float(value) * float(scores[original]));
    // Match MLX multiplication and col_reduce_small rounding in route order.
    sum = T(float(product) + float(sum));
}
combined[row * H + h] = sum;
