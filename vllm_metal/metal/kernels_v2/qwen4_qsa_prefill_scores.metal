// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 oMLX contributors.
// Adapted from oMLX's GLM DSA tensor-unit scorer.

    constexpr int D = 128;
    const int S = params[0];
    const int P = params[1];
    const int before = params[2];
    constexpr int ratio = 4;
    constexpr int H = 4;
    const int q_row_stride = H * D;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm = int(threadgroup_position_in_grid.y) * (32 * WM) + int(sg / WN) * 32;
    const int sn = int(threadgroup_position_in_grid.x) * (32 * WN) + int(sg % WN) * 32;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Every score of the block is masked when its first pooled key is not
    // yet complete for the block's last query row.
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P &&
        (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short a = 0; a < 2; ++a) {
        for (short e = 0; e < 16; ++e) {
            acc[a][e] = 0.0f;
        }
    }

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        }
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 32, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        int krow[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                krow[tn][i] = min(sn + tn * 16 + fm + i * 8, P - 1);
            }
        }
        const device T* kbase[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kbase[tn][i] = k + ulong(krow[tn][i]) * D + fn;
            }
        }

        for (int h = 0; h < H; ++h) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device T* a00 = q + ulong(qrow[0][0]) * q_row_stride + h * D + fn;
            const device T* a01 = q + ulong(qrow[0][1]) * q_row_stride + h * D + fn;
            const device T* a10 = q + ulong(qrow[1][0]) * q_row_stride + h * D + fn;
            const device T* a11 = q + ulong(qrow[1][1]) * q_row_stride + h * D + fn;
            // Load two consecutive K fragments per MMA. Both query
            // tiles use the same key fragment, in the original K order.
            for (short kk = 0; kk < D; kk += 32) {
                for (short half_k = 0; half_k < 2; ++half_k) {
                    const int col = kk + 16 * half_k;
                    for (short j = 0; j < 4; ++j) {
                        ct_a0[8 * half_k + j] = a00[col + j];
                        ct_a0[8 * half_k + 4 + j] = a01[col + j];
                        ct_a1[8 * half_k + j] = a10[col + j];
                        ct_a1[8 * half_k + 4 + j] = a11[col + j];
                    }
                    for (short tn = 0; tn < 2; ++tn) {
                        for (short i = 0; i < 2; ++i) {
                            for (short j = 0; j < 4; ++j) {
                                ct_b[16 * half_k + tn * 8 + i * 4 + j] =
                                    kbase[tn][i][col + j];
                            }
                        }
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            // Sum the four rectified head scores in FP32.
            for (short e = 0; e < 16; ++e) {
                acc[0][e] += max(float(c0[e]), 0.0f);
                acc[1][e] += max(float(c1[e]), 0.0f);
            }
        }
    }

    if (sm + 32 <= S && sn + 32 <= P && (sn + 32) * ratio <= before + sm + 1) {
        for (short tm = 0; tm < 2; ++tm) {
            for (short i = 0; i < 2; ++i) {
                const int row = sm + tm * 16 + fm + i * 8;
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        out[ulong(row) * P + sn + tn * 16 + fn + j] =
                            acc[tm][tn * 8 + i * 4 + j] / divisor;
                    }
                }
            }
        }
        return;
    }
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) {
                continue;
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + tn * 16 + fn + j;
                    if (p >= P) {
                        continue;
                    }
                    const bool valid = (p + 1) * ratio - 1 <= before + s;
                    const float value = acc[tm][tn * 8 + i * 4 + j];
                    out[ulong(s) * P + p] = valid ? value / divisor : -INFINITY;
                }
            }
        }
    }
