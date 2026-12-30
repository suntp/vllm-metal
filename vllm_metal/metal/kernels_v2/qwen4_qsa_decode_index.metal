// SPDX-License-Identifier: Apache-2.0
// MLX 0.32.5 flattens [1,4,1,128] to M=4. For N>512, K=128
// there is no split-K. Use Steel's FP32 fragments and increasing K order.
#pragma clang fp reassociate(off) contract(off)
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint pair = ((lane >> 2) & 2) | (lane & 1);
const uint page_rows = keys_shape[1];
const uint first = threadgroup_position_in_grid.y * QSA_TILE;
const uint head = row & 3;
#if QSA_VERIFY
// Each request has one page table. The last depth may see a completed
// group that earlier depths must not include in their own top-k.
// Each depth occupies four index heads. Keep the final tile of one
// request separate from the first tile of the next request.
#if QSA_RAGGED
// Each tile starts at a request-local offset, even when the preceding
// request left unused SIMD lanes. Never borrow another request's pages.
const uint tile = threadgroup_position_in_grid.z;
const uint base = chunks[2 * tile];
const uint rows = chunks[2 * tile + 1];
// A capacity sentinel has no page table or query. This test is SIMD-uniform.
if (rows == 0) return;
#else
constexpr uint chunks = (WINDOW + 3) / 4;
const uint request = threadgroup_position_in_grid.z / chunks;
const uint start = (threadgroup_position_in_grid.z % chunks) * 4;
const uint base = request * WINDOW + start;
const uint rows = min(4u, uint(WINDOW) - start);
#endif
const uint pitch = lengths[0];
#ifdef QSA_CLOSE
// The extra groups write only this path's newly closed columns.
// The ordinary projection below must not overwrite those scores.
if (first >= pitch) {
    const uint item = threadgroup_position_in_grid.y - (pitch+QSA_TILE-1)/QSA_TILE;
    const uint span=paths_shape[1];
    if(item>=rows*span) return;
    const uint node=base+item/span;
    const uint j=item%span;
    const uint col=lengths[node+1]+j;
    if (col>=pitch) return;
    const uint source=paths[node*span+j];
    const float4 kv=float4(*(device const bfloat4*)(closed+128*source+lane*4));
    float sum=0.f;
    #pragma unroll
    for (uint h=0; h<4; h++){
        const float4 input=float4(*(device const bfloat4*)(query+128*(node*4+h)+lane*4));
        sum+=max(0.f,simd_sum(dot(kv,input)));
    }
    if (!lane) scores[size_t(node)*pitch+col]=sum*(1.f/sqrt(128.f));
    return;
}
#endif
const uint length = lengths[base + rows];
const uint page_base = (base + rows - 1) * pages_shape[1];
// Two adjacent width-2 windows fill 16 rows only for a tile contained
// in the same physical page. The odd group then has no separate work.
// Test the page for every tile: suffixes and ragged padding are private.
uint query_rows = rows;
#if !QSA_RAGGED
if constexpr (WINDOW == 2) {
    const uint other = (request ^ 1u) * WINDOW;
    const uint last = first + QSA_TILE - 1;
    if (other + WINDOW <= pages_shape[0] && last < length &&
        last < lengths[other + WINDOW] && first / page_rows == last / page_rows) {
        const uint page = first / page_rows;
        const uint peer_base = (other + WINDOW - 1) * pages_shape[1];
        if (pages[page_base + page] == pages[peer_base + page]) {
            if (request & 1u) return;
            query_rows = 4;
        }
    }
}
#endif
const uint depth = row / 4;
const device bfloat16_t* q = query + (base + min(depth, rows - 1)) * 512 + head * 128;
#else
const uint length = threadgroups_per_grid.y * QSA_TILE - padding;
constexpr uint page_base = 0;
const device bfloat16_t* q = query + head * query_strides[1];
#endif

#if QSA_NAX
// BaseNAXFrag assigns two rows of four adjacent values per lane.
// Verification can use both eight-row halves of the fragment.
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
// The physical page may end inside a tile. A complete interior tile
// needs one table lookup, with a fallback for crossing and padded tiles.
const uint column = first % page_rows;
if (first + QSA_TILE <= length && column + QSA_TILE <= page_rows) {
    const ulong begin = ulong(pages[page_base + first/page_rows])*keys_strides[0]
                      + (column+row)*keys_strides[1];
    for (uint i=0;i<4;++i) offsets[i]=begin+8*i*keys_strides[1];
} else {
    for (uint i = 0; i < 4; ++i) {
        const uint col = min(first + row + 8 * i, length - 1u);
        offsets[i] = ulong(pages[page_base + col / page_rows]) * keys_strides[0]
                   + (col % page_rows) * keys_strides[1];
    }
}
for (uint k = 0; k < 128; k += 16) {
    for (uint j = 0; j < width; ++j) {
        const uint d = k + pair * width + j;
        lhs[j] = float(q[d * query_strides[3]]);
#if QSA_VERIFY
        lhs[j + 4] = depth + 2 < query_rows ? float(q[2 * 512 + d]) : 0.0f;
#else
        lhs[j + 4] = 0.0f;
#endif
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
    offsets[j] = ulong(pages[page_base + col / page_rows]) * keys_strides[0]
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

#if QSA_VERIFY
// Four index heads per query, up to four queries. The two groups of
// four rows in each fragment use disjoint sets of shuffle lanes.
for (uint half_tile = 0; half_tile < 2; ++half_tile) {
    const uint token = depth + 2 * half_tile;
    for (uint tile = 0; tile < tiles; ++tile) {
        for (uint j = 0; j < width; ++j) {
            const float dot = acc[tile * 8 + half_tile * 4 + j];
            const float value = (isnan(dot) || dot > 0.0f) ? dot : 0.0f;
            float sum = value;
            for (ushort h = 1; h < 4; ++h) {
                sum += simd_shuffle(value, ushort((lane & 25) + 2 * h));
            }
            const uint col = first + 16 * tile + pair * width + j;
            if (head == 0 && token < query_rows && col < pitch) {
                const uint pos = base + token;
#ifdef QSA_CLOSE
                const uint prefix = lengths[1 + pos];
                if (col < prefix || col >= prefix + paths_shape[1])
                    scores[size_t(pos) * pitch + col] = col < prefix ? sum / divisor : -INFINITY;
#else
                scores[size_t(pos) * pitch + col] =
                    col < lengths[1 + pos] ? sum / divisor : -INFINITY;
#endif
            }
        }
    }
}
#else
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
#endif
