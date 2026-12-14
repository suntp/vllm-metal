# SPDX-License-Identifier: Apache-2.0 AND MIT
"""Fuse rounded QSA partials and share KV loads between adjacent Q heads."""

import logging
from functools import cache

import mlx.core as mx

logger = logging.getLogger(__name__)

_SOURCE = r"""
// Same BF16 partial rounding and reduction order; two Q heads reuse one KV load.
constexpr uint D = 256;
constexpr uint GROUPS = 32;
constexpr uint PER_LANE = D / 32;
constexpr uint MAX_PARTS = 128;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint head0 = 2 * threadgroup_position_in_grid.z;
const uint head1 = head0 + 1;
const uint request = head0 / 16;
const uint kv_head = (head0 % 16) / 8;
const uint channel = lane * PER_LANE;
constexpr uint RATIO = 4;
const uint width = blocks_shape[1];
const uint end = ends[request];
const uint table_width = pages_shape[1];
const uint page_size = bank_shape[1];
const uint count = width * RATIO + end % RATIO;
constexpr uint partitions = MAX_PARTS;
const uint per_group = partitions / GROUPS;

threadgroup float maximums[2][MAX_PARTS];
threadgroup float denominators[2][MAX_PARTS];
threadgroup float transposed[32 * GROUPS];
T rounded[2][MAX_PARTS / GROUPS][PER_LANE];
float q[2][PER_LANE];
for (uint j = 0; j < PER_LANE; ++j) {
    q[0][j] = scale[0] * float(queries[head0 * D + channel + j]);
    q[1][j] = scale[0] * float(queries[head1 * D + channel + j]);
}
for (uint part = 0; part < per_group; ++part) {
    const uint first = part * GROUPS + group;
    float largest0 = -3.402823466e38f, largest1 = largest0;
    float total0 = 0.0f, total1 = 0.0f;
    float acc0[PER_LANE] = {0}, acc1[PER_LANE] = {0};
    for (uint i = first; i < count; i += partitions) {
        // Preserve argpartition order, then visit only this row's causal tail.
        const uint slot = i / RATIO;
        uint block = end / RATIO;
        if (slot < width) {
            const uint pick = uint(blocks[request * width + slot]);
            if (pick >= block) continue;
            block = pick;
        }
        const uint token = block * RATIO + i % RATIO;
        if (token / page_size >= table_width) continue;
        const int page = pages[request * table_width + token / page_size];
        if (page < 0 || page >= bank_shape[0]) continue;
        const int64_t offset = int64_t(page) * bank_strides[0] +
            int64_t(token % page_size) * bank_strides[1] +
            int64_t(kv_head) * bank_strides[2] + channel;
        const device T* key = bank + offset;
        const device T* value = key + D;
        float score0 = 0.0f, score1 = 0.0f;
        for (uint j = 0; j < PER_LANE; ++j) {
            const float k = float(key[j]);
            score0 += q[0][j] * k;
            score1 += q[1][j] * k;
        }
        score0 = simd_sum(score0);
        score1 = simd_sum(score1);
        const float upper0 = metal::max(largest0, score0);
        const float upper1 = metal::max(largest1, score1);
        const float keep0 = metal::fast::exp(largest0 - upper0);
        const float keep1 = metal::fast::exp(largest1 - upper1);
        const float add0 = metal::fast::exp(score0 - upper0);
        const float add1 = metal::fast::exp(score1 - upper1);
        largest0 = upper0;
        largest1 = upper1;
        total0 = total0 * keep0 + add0;
        total1 = total1 * keep1 + add1;
        for (uint j = 0; j < PER_LANE; ++j) {
            const float v = float(value[j]);
            acc0[j] = acc0[j] * keep0 + add0 * v;
            acc1[j] = acc1[j] * keep1 + add1 * v;
        }
    }
    if (lane == 0) {
        maximums[0][first] = largest0;
        maximums[1][first] = largest1;
        denominators[0][first] = total0;
        denominators[1][first] = total1;
    }
    for (uint j = 0; j < PER_LANE; ++j) {
        rounded[0][part][j] = T(acc0[j]);
        rounded[1][part][j] = T(acc1[j]);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint h = 0; h < 2; ++h) {
    float max_score = -3.402823466e38f;
    for (uint part = 0; part < per_group; ++part) {
        max_score = metal::max(max_score, maximums[h][part * GROUPS + lane]);
    }
    max_score = simd_max(max_score);
    float total = 0.0f;
    for (uint part = 0; part < per_group; ++part) {
        const uint index = part * GROUPS + lane;
        total += metal::fast::exp(maximums[h][index] - max_score) * denominators[h][index];
    }
    total = simd_sum(total);
    float acc[PER_LANE] = {0};
    for (uint part = 0; part < per_group; ++part) {
        const float weight = metal::fast::exp(maximums[h][part * GROUPS + group] - max_score);
        for (uint j = 0; j < PER_LANE; ++j) acc[j] += weight * float(rounded[h][part][j]);
    }
    for (uint j = 0; j < PER_LANE; ++j) {
        transposed[lane * GROUPS + group] = acc[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float value = simd_sum(transposed[group * GROUPS + lane]);
        if (lane == 0) {
            output[(head0+h) * D + group * PER_LANE + j] = T(total == 0 ? value : value / total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@cache
def _paired_kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_rounded_head_pairs",
        input_names=["queries", "bank", "pages", "blocks", "ends", "scale"],
        output_names=["output"],
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


@cache
def _paired_pipeline_ready() -> bool:
    """Check the compiled threadgroup and the installed SDPA's rounding once."""
    q = mx.random.normal((4, 16, 1, 256), key=mx.random.key(17)).astype(mx.bfloat16)
    page_size, pages = 16, 144
    bank = mx.random.normal((pages, page_size, 2, 512), key=mx.random.key(23)).astype(
        mx.bfloat16
    )
    ids = mx.arange(pages, dtype=mx.int32)
    tables = mx.stack([(ids * 7 + 11 * row) % pages for row in range(4)])
    blocks = (mx.arange(512, dtype=mx.int32)[None] * 29 + mx.arange(4)[:, None]) % 560
    ends = [2240 + i for i in range(4)]
    try:
        out = _launch(q, bank, blocks, ends, tables, 0.0625)
        refs = []
        for i, end in enumerate(ends):
            picks = (4 * blocks[i, :, None] + mx.arange(4)).flatten()
            idx = mx.concatenate([picks, mx.arange(end - end % 4, end, dtype=mx.int32)])
            packed = bank[tables[i, idx // page_size], idx % page_size]
            packed = packed.transpose(1, 0, 2)[None]
            k, v = mx.split(packed, 2, axis=-1)
            refs.append(
                mx.fast.scaled_dot_product_attention(q[i : i + 1], k, v, scale=0.0625)
            )
        valid = mx.array_equal(out, mx.concatenate(refs, axis=0)).item()
    except (ValueError, RuntimeError) as exc:
        logger.info("QSA paired decode unavailable for this Metal pipeline: %s", exc)
        return False
    if not valid:
        logger.info(
            "QSA paired decode disabled: the installed SDPA uses different rounding"
        )
    return bool(valid)


def run_paged_head_pairs(q, bank, blocks, ends, tables, scale):
    """Read 512 ordered four-token blocks plus the partial group before each end."""
    if (
        not ends
        or q.shape != (len(ends), 16, 1, 256)
        or q.dtype != mx.bfloat16
        or bank.dtype != q.dtype
        or bank.ndim != 4
        or bank.shape[2:] != (2, 512)
        or tables.ndim != 2
        or tables.shape[0] != len(ends)
        or tables.dtype != mx.int32
        or not all(
            2048 <= end <= min(2**31 - 1, tables.shape[1] * bank.shape[1])
            for end in ends
        )
        or blocks.dtype != mx.int32
        or blocks.shape != (len(ends), 512)
    ):
        return None
    # Do not cache a capability result obtained using a non-stock split policy.
    if mx.config.get("MLX_SDPA_BLOCKS", 0) > 0:
        return None
    if not _paired_pipeline_ready():
        return None
    return _launch(q, bank, blocks, ends, tables, scale)


def _launch(q, bank, blocks, ends, tables, scale):
    return _paired_kernel()(
        inputs=[
            mx.contiguous(q),
            bank,
            mx.contiguous(tables),
            mx.contiguous(blocks),
            mx.array(ends, dtype=mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("T", q.dtype)],
        grid=(32, 32, q.shape[0] * (q.shape[1] // 2)),
        threadgroup=(32, 32, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
