# SPDX-License-Identifier: Apache-2.0
"""One paged QSA computation across the whole forest, without scratch KV writes."""

import mlx.core as mx

from vllm_metal.attention.impls.qsa_nax import try_qsa_nax_verify
from vllm_metal.attention.impls.qsa_paged_scores import score_verify_layout
from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk
from vllm_metal.attention.impls.qsa_verify_index import index_rows, text_positions


def bindings(tree, ctx, pool):
    def tables(view):
        return ctx.kv_groups[view.group_index].block_tables

    def matrix(view):
        if view.group_index in tree.pages:
            return tree.pages[view.group_index]
        rows = tables(view)
        from vllm_metal.attention.context import PageRevision

        if all(isinstance(row, PageRevision) for row in rows):
            matrix = PageRevision.device_batch(rows)
        else:
            size = max(map(len, rows))
            matrix = mx.array(
                [list(row) + [0] * (size - len(row)) for row in rows], mx.int32
            )
        if len(rows) == 1:
            expanded = mx.broadcast_to(matrix, (len(tree.owners), matrix.shape[1]))
        elif tree.dynamic:
            if tree.owner_ids is None:
                tree.owner_ids = mx.array(tree.owners, mx.int32)
            expanded = matrix[tree.owner_ids]
        else:
            expanded = mx.repeat(matrix, tree.max_rows, axis=0)
        tree.pages[view.group_index] = expanded
        return expanded

    def slots(view, compressed):
        # Each address space belongs to its scheduler group. Sharing a KV
        # group does not imply sharing the raw ring or the index group.
        key = (view.group_index, view.layout[0][1], compressed)
        if key not in tree.qsa_addresses:
            counts = (
                tree.blocks
                if compressed and tree.multiblock
                else ([1] * n if compressed else tree.widths)
            )
            tree.qsa_addresses[key] = tuple(
                slot
                for tab, count, p in zip(tables(view), counts, ctx.offsets, strict=True)
                if count
                for slot in view.decode_slot_ids(
                    tab, p // 4 if compressed else p, count
                )
            )
        return tree.qsa_addresses[key]

    kv, raw, packed = pool.kv, pool.raw_keys, pool.compressed_keys
    n = len(ctx.offsets)
    shape = raw.layout[0]
    if shape[1:] == (4, 128):
        ring_key = ("raw", raw.group_index, shape[:2])
        if ring_key not in tree.qsa_addresses:
            ids = tuple(t[0] for t in tables(raw))
            if len(ids) != n or min(ids) < 0 or max(ids) >= shape[0]:
                raise ValueError("Invalid QSA raw-key page tables")
            writes = tuple(page * 4 + j for page in ids for j in range(3))
            tree.qsa_addresses[ring_key] = (mx.array(ids, mx.int32), writes)
        ids, raw_slots = tree.qsa_addresses[ring_key]
        history = raw.read_pages(ids)[:, :3]
    else:
        raw_slots = tuple(
            s for tab in tables(raw) for s in raw.decode_slot_ids(tab, 0, 3)
        )
        batch = raw.batch_pages(tables(raw), [3] * n)
        if batch is None:
            raise ValueError("Invalid QSA raw-key page tables")
        history = raw.read_batch(batch, mx.broadcast_to(mx.arange(3), (n, 3)))
    dst = (slots(kv, False), raw_slots, slots(packed, True))
    return (
        kv.resident_bank(),
        matrix(kv),
        packed.resident_bank(),
        matrix(packed),
        history.reshape(-1, 128),
    ), dst


def compute(inner, x, layout, cols, banks, closings=None, *, plan=None):
    from vllm_metal.attention.impls.qsa import (
        _pack_projected,
        project_singletons,
    )
    from vllm_metal.attention.impls.qwen4_verify_projection import (
        qsa_half_tile,
        tree_output_projection,
    )

    fork, ends, groups, windows, lengths, rows, *chunks = layout
    kvstore, pages, indexstore, indices, history = banks

    pos = text_positions(ends - 1)
    count = x.shape[1]
    index = inner.indexer
    projections = (inner.q_proj, inner.k_proj, inner.v_proj, index.index_qk_proj)

    def separate():
        return (
            *(project_singletons(p, x) for p in projections[:3]),
            index.index_qk_proj(x),
        )

    query, k, v, ix = qsa_half_tile(x, projections, separate)
    q, kv, gate = _pack_projected(inner, query, k, v, pos)
    ik = ix.reshape(count, index.n_heads + 1, index.head_dim)
    iq, key, tails = index_rows(index, ik, history, windows, ends, groups)
    multi = closings is not None and closings.shape[1] > 1
    # Historical tiles cover only the committed prefix. New blocks are
    # independent for siblings and start at the same logical column.
    closing = (key, closings) if multi else None
    scores = score_verify_layout(
        iq, indexstore, indices, lengths, 4, cols, *chunks, closing=closing
    )[:, 0]
    visible = ends // 4
    tail = None
    if not multi:
        extra = iq[:, :, 0].astype(mx.float32) @ key[:, :, None].astype(mx.float32)
        extra = mx.maximum(extra, 0).sum(axis=1).reshape(-1) * 128**-0.5
        tail = (groups, extra)
    picks = try_qsa_radix_topk(scores[None], visible[None], topk=512, tail=tail)
    if picks is None:
        if tail is not None:
            scores[rows, groups] = extra
        valid = mx.where(mx.arange(cols) < visible[:, None], scores, -mx.inf)
        picks = mx.sort(mx.argpartition(valid, kth=-512, axis=-1)[:, -512:], axis=-1)[
            None
        ].astype(mx.int32)
    result = try_qsa_nax_verify(
        q.swapaxes(0, 2),
        kvstore,
        picks[0],
        ends,
        pages,
        inner.scale,
        ancestor=fork,
        # Match ordinary verification of the same number of queries.
        partition_rows=len(ends),
        plan=plan,
        recent=kv,
        gate=gate,
    )
    if result is None:
        raise RuntimeError("NAX tree attention was unavailable")
    hidden = result.reshape(gate.shape)
    out = tree_output_projection(inner.o_proj, hidden)
    if out is None:
        out = inner.o_proj(hidden)
    return out, (kv, tails, key)


def publish(pool, slots, updates, order, leaves, tree=None):
    kv, tails, keys = updates
    pool.kv.write_slots(slots[0], kv[order])
    pool.raw_keys.write_slots(slots[1], tails[leaves].reshape(-1, 128))
    if slots[2]:
        if tree is not None and tree.multiblock:
            if tree.closed_rows is None:
                span = tree.closings.shape[1]
                take = [
                    r * span + i for r, b in enumerate(tree.blocks) for i in range(b)
                ]
                tree.closed_rows = tree.closings[leaves].reshape(-1)[
                    mx.array(take, mx.int32)
                ]
            leaves = tree.closed_rows
        pool.compressed_keys.write_slots(slots[2], keys[leaves])
