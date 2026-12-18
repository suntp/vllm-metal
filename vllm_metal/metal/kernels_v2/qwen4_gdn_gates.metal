// SPDX-License-Identifier: Apache-2.0
// Match MLX 0.32.5 LogAddExp and Sigmoid, including the BF16 overloads
// of exp and log1p provided by the MLX custom kernel preamble.
template <typename S, typename L, typename T>
inline float2 gdn_gates(T a, T b, S dt_bias, L a_log) {
#pragma clang fp reassociate(off) contract(off)
    const S x = S(a) + dt_bias;
    const S hi = metal::max(x, S(0));
    const S lo = metal::min(x, S(0));
    const S softplus = metal::isnan(x)   ? metal::numeric_limits<S>::quiet_NaN()
                       : metal::isinf(x) ? hi
                                         : hi + log1p(metal::exp(lo - hi));
    const float decay = -metal::precise::exp(float(a_log));
    float g = metal::precise::exp(decay * float(softplus));

    const auto tail = 1 / (1 + metal::precise::exp(metal::abs(b)));
    T beta = b < 0 ? tail : 1 - tail;
    return float2(g, float(beta));
}

// Project a and b together. Each lane uses the same eight columns as
// the two independent MLX singleton projections.
template <typename T>
inline float2 gdn_project_ab(const device T *hidden, const device uint *a_w,
                             const device T *a_s, const device T *a_b,
                             const device uint *b_w, const device T *b_s,
                             const device T *b_b, uint row, uint hv, uint lane) {
    float2 acc(0.0f);
    for (uint base = lane * 8; base < 2048; base += 256) {
        float sum = 0.0f;
        float2 dot = 0.0f;
        uint i = hv * 2048 + base;
        const device uchar *wa = (const device uchar *)a_w + i;
        const device uchar *wb = (const device uchar *)b_w + i;
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float x = float(hidden[row * 2048 + base + j]);
            sum += x;
            dot += x * float2(wa[j], wb[j]);
        }
        uint group = i / 64;
        float2 scale(a_s[group], b_s[group]);
        float2 bias(a_b[group], b_b[group]);
        acc += scale * dot + sum * bias;
    }

    return float2(simd_sum(acc.x), simd_sum(acc.y));
}

template <typename T>
inline float2 gdn_project_ab(const device T *hidden, const device uint *ab_w,
                             const device T *ab_s, const device T *ab_b, uint row,
                             uint hv, uint lane) {
    // The packed input already has both affine projections in a single bank.
    return gdn_project_ab(hidden, ab_w, ab_s, ab_b, ab_w + 32 * 512,
                          ab_s + 1024, ab_b + 1024, row, hv, lane);
}
