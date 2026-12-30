// SPDX-License-Identifier: Apache-2.0
// Four index queries and the possible new compressed key of a node.
// The seven positions consist of up to three committed rows and that
// node's own path, followed by padding. Never read a sibling as history.
#pragma clang fp reassociate(off)
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.x;
const bool pool = head == 4;
const uint pos = pool ? 4 * groups[row] : ends[row] - 1;
const uint col = lane * 4;
const device bfloat *weights = pool ? kw : qw;
threadgroup bfloat normed[128];
float x[4];
if (pool) {
    const uint tail = (ends[row] / 4 > groups[row]) ? 4 : 0;
    float4 sum = 0;
    for (uint i = 0; i < 7; ++i) {
        const uint source = windows[row * 7 + i];
        const device bfloat *ptr = source < History
                                       ? history + source * 128
                                       : raw + (source - History) * 640 + 512;
        const bfloat4 value = *reinterpret_cast<const device bfloat4 *>(ptr + col);
        if (i < 4)
            sum += float4(value);
        if (i >= tail && i < tail + 3)
            *reinterpret_cast<device bfloat4 *>(tails + (row * 3 + i - tail) * 128 +
                                                col) = value;
    }
    for (uint i = 0; i < 4; ++i)
        x[i] = float(bfloat(sum[i] * 0.25f));
} else {
    for (uint i = 0; i < 4; ++i)
        x[i] = raw[row * 640 + head * 128 + col + i];
}
float squares = 0;
{
#pragma clang fp contract(off)
    for (uint i = 0; i < 4; ++i)
        squares += x[i] * x[i];
}
const float inv = metal::precise::rsqrt(simd_sum(squares) * (1.0f / 128) + eps[0]);
for (uint i = 0; i < 4; ++i)
    normed[col + i] = bfloat((x[i] * inv) * (1 + float(weights[col + i])));
threadgroup_barrier(mem_flags::mem_threadgroup);
device bfloat *dst = pool ? key + row * 128 : iq + row * 512 + head * 128;
const float angle = float(pos) * freq[lane];
const float c = metal::cos(angle), s = metal::sin(angle);
const float a = normed[lane], b = normed[lane + 32];
dst[lane] = bfloat(a * c - b * s);
dst[lane + 32] = bfloat(b * c + a * s);
dst[lane + 64] = normed[lane + 64];
dst[lane + 96] = normed[lane + 96];
