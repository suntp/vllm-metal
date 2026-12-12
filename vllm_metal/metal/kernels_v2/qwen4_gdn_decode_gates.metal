// SPDX-License-Identifier: Apache-2.0
// Match MLX 0.32.5 LogAddExp and Sigmoid, including the BF16 overloads
// of exp and log1p provided by the MLX custom kernel preamble.
#pragma clang fp reassociate(off) contract(off)
const uint i = thread_position_in_grid.x;
const S x = S(a[i]) + dt_bias[i];
const S hi = metal::max(x, S(0));
const S lo = metal::min(x, S(0));
const S softplus = metal::isnan(x) ? metal::numeric_limits<S>::quiet_NaN()
    : metal::isinf(x) ? hi : hi + log1p(metal::exp(lo - hi));
const float decay = -metal::precise::exp(float(a_log[i]));
g[i] = metal::precise::exp(decay * float(softplus));

const auto tail = 1 / (1 + metal::precise::exp(metal::abs(b[i])));
beta[i] = b[i] < 0 ? tail : 1 - tail;
