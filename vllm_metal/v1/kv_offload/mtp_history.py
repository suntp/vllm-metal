# SPDX-License-Identifier: Apache-2.0
"""Committed MTP rows in the unused tails of two paged QSA index layers.

The target block owns the lifetime, key, namespace, checksum and eviction.
The first page holds block_size - 1 rows and one unused slot. Each later
page starts with its first token paired with the preceding target row. The boundary hidden row bridges the next prompt chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import gcd
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import PrefillRequest
    from vllm_metal.v1.proposer import ProposeContext
    from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer
    from vllm_metal.v1.qwen_mtp_proposer import _RequestDraftState

logger = init_logger(__name__)


@dataclass(frozen=True)
class HistoryLayout:
    names: tuple[str, str]
    block: int
    heads: int
    dim: int
    raw: int
    hidden: int

    @property
    def extra(self) -> dict[str, int]:
        # BF16 payloads. Both shards carry the logical end as an int32.
        kv = self.block * self.heads * self.dim
        return {
            self.names[0]: 4 + 2 * (kv + self.block * self.raw + self.hidden),
            self.names[1]: 4 + 2 * kv,
        }

    def interior_rows(self, end: int) -> tuple[int, int]:
        """Prior HC checkpoints which fit wholly inside unused key slots.

        Infer spacing from the page and the published end so the archive is
        self describing. At the final prompt hash this recovers the prefix
        unit. An unrepresented junction must miss rather than use a later HC.
        """
        tail = end % self.block
        stride = gcd(tail, self.block)
        spare = (self.block - tail) * self.heads * self.dim
        return stride, max(0, min(tail // stride - 1, spare // self.hidden))

    @classmethod
    def plan(cls, config: VllmConfig, cache: KVCacheConfig) -> HistoryLayout | None:
        from vllm.v1.worker.utils import layer_spec_for_tensor

        from vllm_metal.patches.qwen4_registry import is_qwen4_mtp

        if not is_qwen4_mtp(config.speculative_config):
            return None
        args = config.model_config.hf_text_config
        specs = {}
        for tensor in cache.kv_cache_tensors:
            for name in tensor.layers:
                if name.endswith(".indexer.compressed_key_cache"):
                    specs[name] = layer_spec_for_tensor(cache, tensor)[1]
        if len(specs) < 2 or getattr(args, "indexer_kv_heads", None) != 1:
            return None
        a, b = sorted(specs)[:2]
        layout = cls(
            (a, b),
            specs[a].block_size,
            args.num_key_value_heads,
            args.head_dim,
            args.indexer_head_dim,
            args.hidden_size * args.hc_count,
        )
        for name, width in layout.extra.items():
            spec = specs[name]
            if (
                spec.dtype != torch.bfloat16
                or spec.block_size != layout.block
                or spec.real_page_size_bytes + width > spec.page_size_bytes
            ):
                return None
        return layout


@cache
def _restore_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="metal_mtp_unpack_pages",
        input_names=["left", "right", "li", "ri", "nrows"],
        output_names=["keys", "values", "raw", "hidden"],
        ensure_row_contiguous=False,
        source="""
        uint lane = thread_position_in_grid.x;
        uint t = thread_position_in_grid.y;
        // The first page has one empty position before the next prompt token.
        uint src = t + uint(t >= B - 1), page = src / B, slot = src % B;
        const device uchar *a = left + ulong(li[page]) * left_strides[0] + 4;
        const device uchar *b = right + ulong(ri[page]) * right_strides[0] + 4;
        auto read16 = [](const device uchar* ptr, uint at) {
            return ushort(ptr[2*at]) | (ushort(ptr[2*at+1]) << 8);
        };
        uint n = uint(nrows[0]);
        if (lane < K) {
            ulong dst = (ulong(lane / D) * n + t) * D + (lane % D);
            keys[dst] = read16(a, slot * K + lane);
            values[dst] = read16(b, slot * K + lane);
        }
        if (lane < R) raw[ulong(t) * R + lane] = read16(a, B * K + slot * R + lane);
        if (t + 1 == n) {
            for (uint j = lane; j < H; j += max(uint(K), uint(R)))
                hidden[j] = read16(a, nrows[1] + j);
        }
        """,
    )


def _unpack(layout, pages, ids, end, hc_offset):
    import mlx.core as mx

    n = end - 1
    width = layout.heads * layout.dim
    shape = (1, layout.heads, n, layout.dim)
    rows = _restore_kernel()(
        inputs=[pages[0], pages[1], *ids, mx.array([n, hc_offset], mx.int32)],
        template=[
            ("B", layout.block),
            ("D", layout.dim),
            ("K", width),
            ("R", layout.raw),
            ("H", layout.hidden),
        ],
        grid=(max(width, layout.raw), n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape, shape, (1, n, layout.raw), (1, layout.hidden)],
        output_dtypes=[mx.uint16] * 4,
    )
    return tuple(row.view(mx.bfloat16) for row in rows)


class DraftHistory:
    def __init__(
        self, layout: HistoryLayout, storage: KVCacheStorage, groups: tuple[int, ...]
    ) -> None:
        self.layout = layout
        ids = {
            name: i
            for i, g in enumerate(groups)
            for name in storage.config.kv_cache_groups[g].layer_names
        }
        self.groups = tuple(ids[name] for name in layout.names)
        self.pages = storage.padding_views(layout.extra)
        logger.info("MTP prefix history bound to QSA pages, block=%d", layout.block)

    def _write(self, table, first, stop, rows):
        import mlx.core as mx

        from vllm_metal.metal import get_ops

        for i, group in enumerate(self.groups):
            dst = mx.array(table[group][first:stop], dtype=mx.int32)
            pool = self.pages[i]
            src = pool if rows is None else rows[i]
            self.pages[i] = get_ops().gdn_state_scatter(
                pool, src, dst, zero=rows is None
            )

    def _pack(self, state, first, stop, hidden, *, end=None, checkpoints=None):
        import mlx.core as mx

        if state is None or hidden is None:
            return None
        count = stop - first
        capacity = stop * self.layout.block
        if end is None:
            end = capacity
        if not first * self.layout.block < end <= capacity:
            raise ValueError("Draft page must end within the final block")
        cache = state.cache[0]
        # A draft that started after a partial hit does not own the prefix.
        if (
            state.paged_rows + cache.offset != state.next_position
            or state.next_position - state.round_appended < end - 1
            or state.paged_rows > max(0, first * self.layout.block - 1)
        ):
            return None

        layout = self.layout
        if (
            hidden.dtype != mx.bfloat16
            or hidden.size != count * layout.hidden
            or cache.index_keys is None
            or cache.index_keys.dtype != mx.bfloat16
            or cache.index_keys.shape[-1] != layout.raw
            or any(
                x.dtype != mx.bfloat16
                or x.shape[1] != layout.heads
                or x.shape[-1] != layout.dim
                for x in (cache.keys, cache.values)
            )
        ):
            return None

        def pack(x):
            return mx.contiguous(x.reshape(count, -1)).view(mx.uint8)

        def part(x):
            # Each input row follows its target hidden row. Preserve the
            # single dummy at the end of the first page for restore().
            start = first * layout.block - 1 - state.paged_rows
            data = x[max(0, start) : end - 1 - state.paged_rows]
            if start < 0:
                i = layout.block - 1
                data = mx.concatenate([data[:i], mx.zeros_like(x[:1]), data[i:]])
            if end < capacity:
                # Keep the physical page layout and its single leading-page
                # dummy. A restore never consumes the padding.
                data = mx.pad(data, [(0, capacity - end)] + [(0, 0)] * (data.ndim - 1))
            return pack(data)

        key, value = (part(x[0].transpose(1, 0, 2)) for x in (cache.keys, cache.values))
        raw = part(cache.index_keys[0])
        tag = (
            mx.minimum(
                mx.arange(first + 1, stop + 1, dtype=mx.int32) * layout.block, end
            )[:, None]
        ).view(mx.uint8)
        if checkpoints is not None:
            # Negative tags distinguish indexed partial pages from older
            # single-HC entries, including pages restored from disk.
            assert count == 1 and checkpoints.dtype == mx.bfloat16
            assert checkpoints.size == layout.interior_rows(end)[1] * layout.hidden
            extra = pack(checkpoints)
            key = mx.concatenate([key[:, : -extra.shape[1]], extra], axis=1)
            tag = mx.array([[-end]], mx.int32).view(mx.uint8)
        return mx.concatenate([tag, key, raw, pack(hidden)], axis=1), mx.concatenate(
            [tag, value], axis=1
        )

    def publish(
        self, ctx: ProposeContext, states: dict[str, _RequestDraftState]
    ) -> None:
        block = self.layout.block

        def save(rid, table, start, count, row):
            first, stop = start // block, (start + count) // block
            if first == stop:
                return
            h = ctx.target_hidden_states
            if h is not None:
                pos = row + (first + 1) * block - start - 1
                h = h.reshape(-1, h.shape[-1])[pos : row + count : block]
            self._write(table, first, stop, self._pack(states.get(rid), first, stop, h))

        for segment, tokens in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            save(
                segment.req_id,
                segment.block_ids,
                segment.cache_start_pos,
                len(tokens),
                segment.start_row,
            )
        for i, pr in enumerate(ctx.prefill_reqs):
            end = pr.start_pos + len(pr.token_ids)
            if (
                pr.prompt_len is None
                and pr.start_pos % block == 0
                and 0 < len(pr.token_ids) < block
            ):
                # The first interior stop of a page can be a learned branch
                # point. Preserve its HC row across later in-page appends.
                first = pr.start_pos // block
                h = ctx.target_hidden_states
                checkpoints = None
                if h is not None:
                    row = (
                        ctx.cu_seqlens[ctx.num_decode_segments + i]
                        + len(pr.token_ids)
                        - 1
                    )
                    h = h.reshape(-1, h.shape[-1])
                    stride, rows = self.layout.interior_rows(end)
                    if rows:
                        checkpoints = h[row - stride * rows : row : stride]
                    h = h[row : row + 1]
                self._write(
                    pr.block_ids,
                    first,
                    first + 1,
                    self._pack(
                        states.get(pr.req_id),
                        first,
                        first + 1,
                        h,
                        end=end,
                        checkpoints=checkpoints,
                    ),
                )
                continue
            save(
                pr.req_id,
                pr.block_ids,
                pr.start_pos,
                len(pr.token_ids),
                ctx.cu_seqlens[ctx.num_decode_segments + i],
            )

    def restore(self, pr: PrefillRequest, proposer: Qwen4MTPProposer) -> None:
        import mlx.core as mx

        layout = self.layout
        end = pr.start_pos
        if not end:
            return
        budget = proposer.cache_budget
        prior = proposer._states.get(pr.req_id)
        if prior is not None:
            if end % layout.block:
                return
            if (
                proposer._can_stream_prompt
                and prior.pending_hidden is not None
                and prior.next_position == end - 1
                and prior.paged_rows + prior.cache[0].offset == prior.next_position
                and pr.prompt_len is None
                and len(pr.token_ids) % layout.block == 0
            ):
                # Intermediate attention reads only its new projections. The
                # preceding complete pages are still owned by the target.
                budget.used_bytes -= prior.cache[0].nbytes
                prior.cache = proposer._new_request_cache()
                prior.paged_rows = prior.next_position
                return
            if not prior.paged_rows:
                return
            # A terminal or partial chunk needs the complete private history.
            budget.used_bytes -= prior.cache[0].nbytes
            del proposer._states[pr.req_id]
        n = (end + layout.block - 1) // layout.block
        if not budget.limit_bytes:
            return
        state = proposer._state_at(pr.req_id, end, prefill=True)
        if (
            budget.used_bytes + proposer._reservation(state, end + len(pr.token_ids))
            > budget.limit_bytes
        ):
            return
        ids = [mx.array(pr.block_ids[g][:n], dtype=mx.int32) for g in self.groups]
        # Prefix lookup may choose an earlier publisher of a longer page.
        # Validate both shards together before reading any draft payload.
        tags = mx.stack(
            [
                self.pages.gather_rows(i, index, width=4).view(mx.int32).reshape(-1)
                for i, index in enumerate(ids)
            ]
        )
        full = mx.arange(1, n, dtype=mx.int32) * layout.block
        valid = mx.all(tags[:, :-1] == full) & (tags[0, -1] == tags[1, -1])
        tag = int(mx.where(valid, tags[0, -1], 0).item())
        width = layout.heads * layout.dim * layout.block
        hc_offset = width + layout.raw * layout.block
        if tag != end:
            if tag >= 0 or not end <= -tag < n * layout.block:
                return
            stride, rows = layout.interior_rows(-tag)
            steps, remainder = divmod(-tag - end, stride)
            if remainder or steps > rows:
                return
            if steps:
                hc_offset = width - steps * layout.hidden
        if mx.default_device() == mx.gpu and end > 1:
            k, v, raw, hidden = _unpack(layout, self.pages, ids, end, hc_offset)
        else:
            left, right = (
                mx.contiguous(self.pages.gather_rows(i, index)[:, 4:]).view(mx.bfloat16)
                for i, index in enumerate(ids)
            )

            def kv(x):
                rows = x[:, :width].reshape(n * layout.block, layout.heads, layout.dim)
                # Only the first physical block has a dummy row at its end.
                return mx.contiguous(trim(rows).transpose(1, 0, 2)[None])

            def trim(x):
                return mx.concatenate([x[: layout.block - 1], x[layout.block :]])[
                    : end - 1
                ]

            raw = trim(
                left[:, width : -layout.hidden].reshape(n * layout.block, layout.raw)
            )[None]
            k, v = kv(left), kv(right)
            hidden = mx.array(left[-1:, hc_offset : hc_offset + layout.hidden])
        cache = state.cache[0]
        cache.state = k, v, raw, mx.arange(end - 1, dtype=mx.int32)[None]
        state.pending_hidden = hidden
        state.next_position = end - 1
        budget.used_bytes += cache.nbytes
        budget.peak_bytes = max(budget.peak_bytes, budget.used_bytes)
        logger.info(
            "Restored MTP history for %s: %d committed rows and boundary HC",
            pr.req_id,
            end - 1,
        )
