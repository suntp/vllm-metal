# SPDX-License-Identifier: Apache-2.0
"""Compile prefill kernels and calibrate routed projections before admission."""

import mlx.core as mx

# MLX 0.32.5 backend/common/custom_kernel.cpp specializes inputs with
# fewer elements than this as constant pointers rather than device pointers.
_DEVICE_ELEMENTS = 8


def _warm_prefill_gdn():
    """Run the first multi-token scan on a private slot, including both gates."""
    from types import SimpleNamespace

    from vllm_metal.attention.caches.state_cache import PagedStateCache
    from vllm_metal.attention.impls.gdn_lazy import (
        GDNLazyKernels,
        GDNRecurrentPrefillRequest,
    )

    kernels = GDNLazyKernels.shared()
    if not kernels.enabled:
        return
    # Match the Qwen4 tree scan geometry. Two rows cross the decode boundary.
    rows, hk, hv, dim = 2, 16, 32, 128
    channels = (2 * hk + hv) * dim
    dtype = mx.bfloat16
    conv = mx.zeros((1, 3, channels), dtype)
    state = mx.zeros((1, hv, dim, dim), mx.float32)
    cache = PagedStateCache(([conv], [state]))
    norm = SimpleNamespace(
        weight=mx.ones((dim,), dtype), activation="sigmoid", eps=1e-6
    )
    layer = SimpleNamespace(
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dim,
        head_v_dim=dim,
        conv_kernel_size=4,
        norm=norm,
        conv1d=SimpleNamespace(weight=mx.zeros((channels, 4, 1), dtype)),
    )
    qkv = kernels.try_qwen4_prefill_prework(
        mx.zeros((1, rows, channels), dtype), layer, cache, 0, [0], [0, rows]
    )
    if qkv is None:
        return
    q, k, v = qkv
    gate = mx.ones((1, rows, hv), mx.float32)
    y = kernels.try_recurrent_prefill(
        GDNRecurrentPrefillRequest(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=gate.astype(dtype),
            state_cache=cache,
            cache_idx=0,
            slot_ids=[0],
            output_dtype=dtype,
            cu_seqlens=[0, rows],
            compute_dtype=mx.float32,
            defer_state_scatter=True,
            qwen4_prefill=True,
        )
    )
    if y is not None:
        mx.eval(kernels.qwen4_prefill_norm_gate(y, v, norm))
        from vllm_metal.attention.impls.qwen4_gdn_prefill import warm_block_scan

        warm_block_scan(layer, state, conv)


def _warm_prefill_experts(capacity):
    """Warm both sides of the route-density crossover with one zero expert."""
    from types import SimpleNamespace

    from vllm_metal import envs
    from vllm_metal.attention.impls import qwen4_moe as moe

    if not envs.VLLM_METAL_QWEN4_MOE_PREFILL or envs.VLLM_METAL_DISABLE_NAX:
        return
    words = mx.zeros((moe._WIDTH * moe._HIDDEN // 8,), mx.uint32)
    groups = mx.zeros((words.size // 8,), mx.bfloat16)

    def bank(out):
        params = groups.reshape(1, out, -1)
        return SimpleNamespace(
            weight=words.reshape(1, out, -1), scales=params, biases=params
        )

    up = bank(moe._WIDTH)
    experts = SimpleNamespace(gate_proj=up, up_proj=up, down_proj=bank(moe._HIDDEN))
    for rows in (min(capacity, _DEVICE_ELEMENTS), moe.REGISTER_TOKEN_LIMIT + 1):
        if rows > capacity:
            break
        ids = mx.zeros((1, rows, moe._TOP_K), mx.uint32)
        x = mx.zeros((1, rows, moe._HIDDEN), mx.bfloat16)
        out = moe.try_fused_experts(experts, x, ids, mx.zeros(ids.shape, x.dtype))
        if out is not None:
            mx.eval(out)


def _warm_prefill_qsa(max_len, page_rows):
    """Use one complete sparse selection and a private paged KV bank."""
    from vllm_metal import envs
    from vllm_metal.attention.impls import qsa_nax as qsa
    from vllm_metal.attention.impls.qsa_prefill_scores import try_qsa_nax_index_scores
    from vllm_metal.attention.impls.qsa_prefill_topk import try_qsa_radix_topk

    size = 4
    blocks = qsa._TOPK + 1
    if (
        page_rows <= 0
        or max_len < blocks * size
        or not envs.VLLM_METAL_QWEN4_QSA_NAX
        or envs.VLLM_METAL_DISABLE_NAX
    ):
        return
    dtype = mx.bfloat16
    offset = blocks * size - 1
    scores = try_qsa_nax_index_scores(
        mx.zeros((1, 4, 1, 128), dtype),
        mx.zeros((blocks, 128), dtype),
        offset=offset,
        block_size=size,
    )
    if scores is None:
        return
    indices = try_qsa_radix_topk(
        scores.reshape(1, 1, blocks), mx.array([[blocks]], mx.int32), topk=qsa._TOPK
    )
    if indices is None:
        return
    mx.eval(
        try_qsa_radix_topk(
            mx.zeros((1, _DEVICE_ELEMENTS, blocks), mx.float32),
            mx.full((1, _DEVICE_ELEMENTS), blocks, mx.int32),
            topk=qsa._TOPK,
        )
    )
    dim = qsa._HEAD_DIM
    pages = (offset + page_rows) // page_rows
    # Only the page-table address space changes. The long-table probe
    # never addresses the extra entries or allocates more KV storage.
    bank = mx.zeros((pages, page_rows, qsa._KV_HEADS, 2 * dim), dtype)
    lengths = [pages]
    if pages < _DEVICE_ELEMENTS and max_len > (_DEVICE_ELEMENTS - 1) * page_rows:
        lengths.append(_DEVICE_ELEMENTS)
    # Probe both kernels using the same valid complete blocks. Start the
    # pair one token earlier so the second query ends at the original limit.
    for length in lengths:
        table = mx.arange(length, dtype=mx.int32) % pages
        for rows in (1, 2):
            out = qsa.try_qsa_nax_prefill(
                mx.zeros((1, qsa._KV_HEADS * qsa._GQA, rows, dim), dtype),
                bank,
                table,
                mx.broadcast_to(
                    mx.arange(qsa._TOPK, dtype=mx.int32), (1, rows, qsa._TOPK)
                ),
                q_offset=offset + 1 - rows,
                scale=dim**-0.5,
                block_size=size,
                indices_in_position_order=True,
            )
            if out is not None:
                mx.eval(out)


def _prepare_prompt_ops(modules, capacity, verify_rows, budgets=()):
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpAttention,
        Qwen4ExpSparseMoeBlock,
    )

    from vllm_metal import envs
    from vllm_metal.attention.impls.qsa_qk import try_prefill_qk
    from vllm_metal.attention.impls.qwen4_hc_up_mix import (
        FusedHCUpMix,
        _try_prefill_up_mix,
        prefill_group_norm,
    )
    from vllm_metal.attention.impls.qwen4_mixed_hc import _try_hc_norm_inject
    from vllm_metal.attention.impls.qwen4_moe import (
        _TOP_K,
        LaneExperts,
        has_affine4_experts,
        int8_experts,
        sorted_route_threshold,
        try_fused_experts,
    )
    from vllm_metal.attention.impls.qwen4_prefill import (
        _matrix_experts,
        _PrefillExperts,
    )

    if not modules or envs.VLLM_METAL_DISABLE_NAX:
        return
    n = sorted_route_threshold(256) // _TOP_K
    if capacity < n:
        return

    def test(width):
        return mx.random.normal(
            (1, n, width), dtype=mx.bfloat16, key=mx.random.key(width)
        )

    from vllm_metal.attention.impls.ple import (
        PLEPagedWrapper,
        _try_prompt_conv,
    )

    if (
        ple := next((m for m in modules if type(m) is PLEPagedWrapper), None)
    ) is not None:
        layer = ple._inner
        width = layer.short_conv_state_len
        if 0 < width <= n:
            x = test(layer.hc_count * layer.hidden_size)
            result = _try_prompt_conv(
                layer, prefill_group_norm(layer.norm_conv, x), x[:, :width], x
            )
            if result is not None:
                mx.eval(result)
    if (
        qsa := next(
            (
                a
                for m in modules
                if type(a := getattr(m, "_inner", m)) is Qwen4ExpAttention
            ),
            None,
        )
    ) is not None:
        positions = mx.broadcast_to(mx.arange(n, dtype=mx.int32), (3, 1, n))
        try_prefill_qk(qsa, test(8192), test(512), test(512), positions)
    if (
        hc := next(
            (
                m
                for m in modules
                if type(m) is FusedHCUpMix
                and getattr(m, "_up_mix_linear", None) is not None
                and "block_inject_weight" in m
            ),
            None,
        )
    ) is not None:
        _try_hc_norm_inject(hc, test(8192), test(2048), test(4), decode=False)
        _try_prefill_up_mix(hc._up_mix_linear, test(256), test(8192), padded=False)
    if (
        moe := next(
            (
                m
                for m in modules
                if isinstance(m, Qwen4ExpSparseMoeBlock)
                and type(m.switch_mlp) is _PrefillExperts
                and m.num_experts == 256
            ),
            None,
        )
    ) is not None:
        expert = moe.switch_mlp.inner
        if not envs.VLLM_METAL_QWEN4_MOE_PREFILL or not has_affine4_experts(expert):
            return
        from vllm_metal.attention.impls.qwen4_moe_decode import (
            calibrate_routes,
            warm_tree_experts,
        )
        from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection
        from vllm_metal.attention.impls.qwen4_verify import (
            Q8_FRAGMENT_ROWS,
            Q8_TILE_ROWS,
        )

        x = test(2048)
        if verify_rows >= Q8_TILE_ROWS:
            warm_tree_experts(moe, x[:, :Q8_TILE_ROWS], _unwrap_projection)
            if budgets and verify_rows > Q8_FRAGMENT_ROWS:
                choices = calibrate_routes(moe, x[:, :verify_rows], _unwrap_projection)
                for budget in budgets:
                    budget.route_choices = choices
                for block in modules:
                    if isinstance(block, Qwen4ExpSparseMoeBlock):
                        block.__dict__["_route_tiles"] = choices
        weights = test(8)
        ids = (mx.arange(n * 8, dtype=mx.uint32) % 256).reshape(1, n, 8)
        if type(expert) is LaneExperts:
            # Warm the real gate/up and down specializations. The zero-bank
            # BF16 probe uses checkpoint order and cannot compile either one.
            from vllm_metal.attention.context import PagedAttentionContext

            private = PagedAttentionContext(slot_mapping=[])
            mx.async_eval(int8_experts(private, expert, x, ids, weights, []))
        # The short-block reference is specialized by live length, even
        # when larger target projections share a matrix tile. Exercise the
        # model's own switch so the same affine kernel is used on clipped
        # trees. Do not pre-approve any fused implementation on these rows.
        from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

        for rows in range(2, min(verify_rows, DECODE_BLOCK_SIZE, n) + 1):
            mx.async_eval(expert(x[:, :rows], ids[:, :rows]))
        _matrix_experts.run(
            8,
            lambda: try_fused_experts(expert, x, ids, weights),
            lambda: (moe.switch_mlp._project_prefill(x, ids) * weights[..., None]).sum(
                axis=-2
            ),
            phase="prefill",
        )
