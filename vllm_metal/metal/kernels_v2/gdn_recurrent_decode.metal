// Grid: (32, Dv, num_requests * Hv), Threadgroup: (32, TG_DV, 1)
// TG_DV is selected by the Python wrapper for the active GDN state layout.
// Each SIMD group of 32 threads handles Dk elements for one (request, hv, dv).
auto n = thread_position_in_grid.z;
auto req_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
auto dv_idx = thread_position_in_grid.y;
auto dk_idx = thread_position_in_threadgroup.x;
constexpr int n_per_t = Dk / 32;

if (req_idx >= (uint)num_requests || dv_idx >= (uint)Dv) return;

// State: [MAX_SEQS, Hv, Dv, Dk]
auto slot_idx = (uint)slot_mapping[req_idx];
int64_t state_base = int64_t(slot_idx) * state_in_strides[0]
    + (hv_idx * Dv + dv_idx) * Dk;
int state_out_base = ((req_idx * Hv + hv_idx) * Dv + dv_idx) * Dk;

#ifdef VERIFY_PAIR
// Restore the one-row tail on rejection and keep both staged tails on accept.
// The same linear state element owns at most one convolution element.
const bool rejected = keep[req_idx] == 1;
uint elem = (hv_idx * Dv + dv_idx) * Dk + dk_idx * n_per_t;
for (int i = 0; i < n_per_t; ++i) {
    uint j = elem + i;
    if (j < 3 * C) {
        uint dst = req_idx * 3 * C + j;
        conv_out[dst] = !rejected ? full_conv[dst] :
            (j < 2 * C ? conv_state_in[int64_t(slot_idx) * conv_state_in_strides[0] + C + j]
                       : mixed[req_idx * 2 * C + j - 2 * C]);
    }
}
if (!rejected) {
    for (int i = 0; i < n_per_t; ++i) {
        int idx = state_out_base + dk_idx * n_per_t + i;
        state_out[idx] = full_state[idx];
    }
    return;
}
const auto input_row = req_idx * 2;
#else
const auto input_row = req_idx;
#endif

// Load state into registers
float state[n_per_t];
for (int i = 0; i < n_per_t; ++i) {
    int s_idx = n_per_t * dk_idx + i;
    state[i] = static_cast<float>(state_in[state_base + s_idx]);
}

#ifndef VERIFY_PAIR
auto q_ = q + req_idx * Hk * Dk + hk_idx * Dk;
#endif
auto k_ = k + input_row * Hk * Dk + hk_idx * Dk;
auto v_ = v + input_row * Hv * Dv + hv_idx * Dv;
auto g_ = g + input_row * Hv;
auto beta_ = beta + input_row * Hv;

float g_val = static_cast<float>(g_[hv_idx]);

// Decay + k . state dot product
float kv_mem = 0.0f;
for (int i = 0; i < n_per_t; ++i) {
    int s_idx = n_per_t * dk_idx + i;
    state[i] *= g_val;
    kv_mem += state[i] * static_cast<float>(k_[s_idx]);
}
kv_mem = simd_sum(kv_mem);

// Delta update
float delta = (static_cast<float>(v_[dv_idx]) - kv_mem)
              * static_cast<float>(beta_[hv_idx]);

// State update + q . state output
float out = 0.0f;
for (int i = 0; i < n_per_t; ++i) {
    int s_idx = n_per_t * dk_idx + i;
    state[i] += static_cast<float>(k_[s_idx]) * delta;
#ifndef VERIFY_PAIR
    out += state[i] * static_cast<float>(q_[s_idx]);
#endif
}
#ifndef VERIFY_PAIR
out = simd_sum(out);

if (thread_index_in_simdgroup == 0) {
    y[req_idx * Hv * Dv + hv_idx * Dv + dv_idx] = static_cast<T>(out);
}

#endif
// Write compact state updates for active requests only.
for (int i = 0; i < n_per_t; ++i) {
    int s_idx = n_per_t * dk_idx + i;
    state_out[state_out_base + s_idx] = static_cast<StT>(state[i]);
}
