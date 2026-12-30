# SPDX-License-Identifier: Apache-2.0
"""Compile independent forest kernels on distinct MLX streams before admission."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import accumulate
from time import perf_counter

import mlx.core as mx

from .forest_budget import candidate_budget
from .frontier import frontier
from .prefill_warmup import _DEVICE_ELEMENTS


def _warm_layouts(width, limit):
    """One layout for each channel count and MLX argument address space."""
    seen = set()
    for lanes in range(1, min(limit, _DEVICE_ELEMENTS) + 1):
        # Min and max row counts suffice since each pointer changes once.
        for tail in (width, 1):
            widths = (width,) + (tail,) * (lanes - 1)
            signature = (
                lanes == 1,
                lanes + 1 < _DEVICE_ELEMENTS,
                lanes < _DEVICE_ELEMENTS,
                sum(widths) < _DEVICE_ELEMENTS,
            )
            if signature not in seen:
                seen.add(signature)
                yield widths


def _warm_path(bounds, widths, vocab, block):
    from .layout import walk

    n = sum(widths)
    width = max(widths)
    tokens = mx.zeros((n,), mx.int32)
    parents = mx.full((n,), -1, mx.int32)
    decisions = tokens
    if block:
        from .block import resolve

        # A normalized single-atom target with no model edges. No random
        # state is consumed and no full-sized logits are needed.
        decisions = resolve(
            mx.broadcast_to(mx.array([1.0] + [0.0] * 16, mx.float32), (n, 17)),
            tokens,
            mx.zeros((n,), mx.int64),
            mx.broadcast_to(mx.arange(16, dtype=mx.int32), (n, 16)),
            mx.zeros((n, 16), mx.float32),
            tokens,
            parents,
            bounds,
            vocab,
            width,
        )
    return walk(
        decisions,
        bounds,
        parents,
        tokens,
        width,
        mx.array(widths, mx.int32),
        mx.full((len(widths), 1), -1, mx.int32),
    )


def warm_projections(capacity, hidden, cores, tf32, *, prefill_rows=0):
    # Prime the two register layouts, independent of tree topology.
    from types import SimpleNamespace

    from vllm_metal import envs
    from vllm_metal.attention.impls.qwen4_hc_projection import (
        _HIDDEN,
        _RANK,
        _STREAMS,
        _WIDTH,
    )
    from vllm_metal.attention.impls.qwen4_hc_up_mix import _interleaved_up_mix
    from vllm_metal.attention.impls.qwen4_mixed_hc import _matrix_low
    from vllm_metal.attention.impls.qwen4_verify import (
        MIN_MATRIX_ROWS,
        Q8_FRAGMENT_ROWS,
        Q8_TILE_ROWS,
        verification_plan,
    )
    from vllm_metal.attention.impls.qwen4_verify_projection import _project_tiles

    if envs.VLLM_METAL_DISABLE_NAX or capacity < MIN_MATRIX_ROWS:
        return
    # Tree GDN uses a QKV projection, a gate Z, and a return from
    # the value dimension. The independent input is still called by
    # the reference check, and the return can first run on a short tail.
    mixed, value = 4 * hidden, 2 * hidden
    w = mx.zeros((mixed + value, hidden // 4), mx.uint32)
    scale = mx.zeros((mixed + value, hidden // 64), mx.bfloat16)

    def project(rows, inputs, outputs, split=0):
        words = w[: inputs * outputs // hidden].reshape(outputs, inputs // 4)
        groups = scale[: inputs * outputs // hidden].reshape(outputs, inputs // 64)
        x = mx.zeros((1, rows, inputs), mx.bfloat16)
        mx.eval(_project_tiles(x, words, groups, groups, split=split))

    n = min(capacity, Q8_TILE_ROWS)
    project(n, hidden, mixed)
    project(n, value, hidden)
    if envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK:
        project(n, hidden, mixed + value, mixed)
        if capacity > Q8_TILE_ROWS:
            project(min(capacity, Q8_FRAGMENT_ROWS), hidden, mixed + value, mixed)

    # Reuse the zeroed Q8 bank. Warm the actual launchers without
    # touching either the per-width comparison flags or model weights.
    if not (
        hidden == _HIDDEN
        and envs.VLLM_METAL_QWEN4_MIXED_HC
        and envs.VLLM_METAL_QWEN4_VERIFY_HC_FUSED
    ):
        return

    def bank(inputs, outputs):
        count = inputs * outputs // hidden
        groups = scale[:count].reshape(outputs, inputs // 64)
        return w[:count].reshape(outputs, inputs // 4), groups, groups

    down = SimpleNamespace(operands=(*bank(_WIDTH, _RANK), *bank(_WIDTH, _STREAMS)))
    weights, scales, biases = bank(_RANK, _WIDTH)
    up = SimpleNamespace(weight=weights, scales=scales, biases=biases)
    tile = Q8_FRAGMENT_ROWS
    # First tail, first complete tile, first tile with a second fragment.
    for rows in (Q8_TILE_ROWS, tile, tile + 1):
        if rows > capacity:
            break
        plan = verification_plan(rows, cores, tf32)
        x = mx.zeros((1, rows, _WIDTH), mx.bfloat16)
        low, gate = _matrix_low(x, down, plan.hc_parts)
        mx.eval(gate, _interleaved_up_mix(up, low, x))

    if prefill_rows and envs.VLLM_METAL_QWEN4_PREFILL_HC:
        from vllm_metal.attention.impls.qwen4_hc_up_mix import (
            PREFILL_TILE_ROWS,
            _prefill_up_mix,
        )

        rows = min(prefill_rows, PREFILL_TILE_ROWS)
        x = mx.zeros((1, rows, _WIDTH), mx.bfloat16)
        low, gate = _matrix_low(x, down, 2)
        mx.eval(gate, _prefill_up_mix(up, low, x))
        from vllm_metal.attention.impls.qsa_qk import _normalize_and_rotate
        from vllm_metal.attention.impls.qwen4_mixed_hc import _kernel

        layer = mx.zeros((1, rows, 2048), mx.bfloat16)
        gate = mx.zeros((1, rows, 4), mx.bfloat16)
        inject = bank(_WIDTH, 4)
        for merge in (False, True):
            e = (
                [
                    mx.zeros((8 * rows, 1, 2048), mx.bfloat16),
                    mx.zeros((1, rows, 8), mx.bfloat16),
                    mx.arange(8 * rows, dtype=mx.uint32),
                    mx.zeros((1, rows, 1), mx.bfloat16),
                ]
                if merge
                else []
            )
            out = _kernel(merge)(
                inputs=[
                    x,
                    layer,
                    gate,
                    mx.array([1e-6], mx.float32),
                    mx.ones((4, 2048), mx.bfloat16),
                    *inject,
                    *e,
                ],
                template=[("T", mx.bfloat16), ("GATHER_INJECT", True)],
                grid=(512, 1, rows),
                threadgroup=(512, 1, 1),
                output_shapes=[x.shape, x.shape, gate.shape],
                output_dtypes=[x.dtype] * 3,
            )
            mx.eval(out)
        norm = mx.ones((256,), mx.bfloat16)
        mx.eval(
            _normalize_and_rotate(
                x,
                mx.zeros((1, rows, 512), mx.bfloat16),
                norm,
                norm,
                1e-6,
                mx.arange(rows, dtype=mx.int32),
                mx.ones((32,), mx.float32),
            )
        )


def warm_forest(drafter, vocab, prefill_rows, max_len, page_rows, modules=()):
    from .prefill_warmup import (
        _prepare_prompt_ops,
        _warm_prefill_experts,
        _warm_prefill_gdn,
        _warm_prefill_qsa,
    )

    """Prime distinct specializations without touching user KV, RNG or pricing."""
    depth = drafter.depth
    if not drafter.model.nax or depth < 2:
        return
    start = perf_counter()

    def prepare_selection():
        ids = mx.broadcast_to(mx.arange(16, dtype=mx.int32), (1, depth, 16))
        scores = mx.zeros((1, depth, 16, 16), mx.float32)
        noise = (
            None
            if drafter._controller.draft_sampler is None
            else mx.zeros(ids.shape, mx.float32)
        )
        mx.eval(frontier(ids, scores, [1.0], [-1], noise))
        if getattr(drafter, "_prefix_body", None) is not None:
            try:
                import vllm_metal.metal._tree_ops  # noqa: F401

                from .prefix import layout
            except ImportError:
                pass
            else:
                mx.eval(layout(mx.zeros((1, depth, 4), mx.int32), 0))
        if noise is not None:
            mx.eval(frontier(ids, scores, [1.0], [-1]))
        if noise is not None and drafter.lanes > 1:
            # The pooled shader specializes on depth, not on the lane count.
            lanes = 2
            mx.eval(
                frontier(
                    mx.repeat(ids, lanes, axis=0),
                    mx.repeat(scores, lanes, axis=0),
                    [1.0] * lanes,
                    [-1] * lanes,
                    mx.repeat(noise, lanes, axis=0),
                    allocation=[depth] * lanes + [candidate_budget(lanes, depth)],
                )
            )

    def prepare_gdn(width, linear=False):
        from .scan import scan

        for widths in _warm_layouts(width, drafter.lanes):
            lanes = len(widths)
            n = sum(widths)
            q = mx.zeros((1, n, 16, 128), mx.bfloat16)
            v = mx.zeros((1, n, 32, 128), mx.bfloat16)
            h = mx.zeros((lanes, 32, 128, 128), mx.float32)
            g = mx.ones((1, n, 32), mx.float32)
            ancestors = mx.array(
                [(1 << (i + 1)) - 1 for w in widths for i in range(w)], mx.int32
            )
            bounds = mx.array(tuple(accumulate(widths, initial=0)), mx.int32)
            chosen = mx.array([(1 << w) - 1 for w in widths], mx.int32)
            path = _warm_path(
                bounds,
                widths,
                vocab,
                not linear
                and drafter.block_verification
                and drafter._controller.draft_sampler is not None,
            )
            args = (h, bounds, q, g, ancestors, q, v, g.astype(mx.bfloat16))
            y, pack = scan(
                *args,
                width=width,
                retain=True,
                linear=linear,
                slots=mx.arange(lanes, dtype=mx.int32),
            )
            tape = pack(chosen)
            out, append = scan(
                *args, width=width, previous=tape, retain=True, linear=linear
            )
            deferred = append(chosen)
            next_out, _ = scan(*args, width=width, previous=deferred, linear=linear)
            mx.eval(y, tape.resolve(), out, deferred.resolve(), next_out, *path)

    def prepare_initial():
        # The handoff from the last prompt chunk uses the ordinary score path.
        # Exercise its window, shortlist and gather without consuming RNG.
        from vllm_metal.v1.qwen4_draft_vocab import draft_prefix

        model = drafter.model
        n = model.config["sliding_window"]
        fake = mx.zeros((len(model.layers), 4, n, 128), mx.bfloat16)
        mx.eval(model.score_batch([fake], [1], [n], depth + 1, draft_prefix([])))

    def prepare_topk():
        from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk

        if (depth + 4) // 4 > 1:
            from vllm_metal.attention.impls.qsa_paged_scores import (
                score_verify_layout,
                verify_chunks,
            )

            # Query the existing MLX specialization boundary. A single
            # four-row tile would leave page IDs and lengths in constant
            # memory, missing the device-pointer kernels on the first tree.
            n = _DEVICE_ELEMENTS
            query = mx.zeros((n, 4, 1, 128), mx.bfloat16)
            bank = mx.zeros((1, 16, 128), mx.bfloat16)
            table = mx.zeros((n, 1), mx.int32)
            lengths = mx.array([32] + [1] * n, mx.uint32)
            closure = (mx.zeros((n, 128), mx.bfloat16), mx.zeros((n, 2), mx.int32))
            for chunks in (None, verify_chunks([n])):
                mx.eval(
                    score_verify_layout(
                        query, bank, table, lengths, 4, 32, chunks, closing=closure
                    )
                )
            plain = try_qsa_radix_topk(
                mx.zeros((1, n, 768), mx.float32),
                mx.full((1, n), 513, mx.int32),
                topk=512,
            )
            if plain is not None:
                mx.eval(plain)
        for span in {1, (depth + 4) // 4}:
            col = mx.array([512], mx.int32)
            z = mx.zeros((1, span), mx.float32)
            out = try_qsa_radix_topk(
                mx.zeros((1, 1, 768), mx.float32),
                mx.array([[512 + span]], mx.int32),
                topk=512,
                tail=(col, z),
            )
            if out is not None:
                mx.eval(out)

    def dispatch(fn):
        with mx.stream(mx.new_stream(mx.gpu)):
            fn()
            mx.synchronize()

    # Sampled trees stay on the forest path even with one funded node.
    min_width = 2 if drafter._controller.draft_sampler is not None else 3
    jobs = [partial(prepare_gdn, w) for w in range(depth + 1, min_width - 1, -1)]
    if drafter.copy_width > depth + 1:
        jobs.append(partial(prepare_gdn, drafter.copy_width, linear=True))
    budget = drafter.tree_budget
    projections = partial(
        warm_projections,
        drafter.lanes * (depth + 1),
        drafter.model.config["hidden_size"],
        budget.cores,
        budget.tf32,
        prefill_rows=prefill_rows,
    )
    jobs.extend(
        (
            partial(
                _prepare_prompt_ops,
                modules,
                prefill_rows,
                drafter.lanes * (depth + 1),
                (drafter.sampled_budget, drafter.greedy_budget)
                if budget.adaptive
                else (),
            ),
            _warm_prefill_gdn,
            partial(_warm_prefill_experts, prefill_rows),
            partial(_warm_prefill_qsa, max_len, page_rows),
        )
    )
    jobs.extend((prepare_selection, prepare_topk, projections))
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        list(pool.map(dispatch, jobs))
    prepare_initial()
    drafter.tree_budget.stats["pipeline_warmup_us"] = int(
        (perf_counter() - start) * 1e6
    )


def warm_mtp_projections(drafter, scheduler, spec):
    """Warm shared target projections without compiling a DFlash network."""
    from vllm_metal import envs
    from vllm_metal.metal import get_ops

    if (
        envs.VLLM_METAL_DISABLE_NAX
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or not get_ops().nax_supported()
    ):
        return
    capacity = min(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_seqs * (spec.num_speculative_tokens + 1),
    )
    warm_projections(
        capacity,
        drafter._drafter.args.hidden_size,
        get_ops().detected_gpu_core_count(),
        bool(mx.config.get("MLX_ENABLE_TF32", 1)),
    )
