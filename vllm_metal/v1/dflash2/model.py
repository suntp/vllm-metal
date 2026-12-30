# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DFlash2 draft weights, projections, history and selector kernels."""

import json
from functools import cache
from pathlib import Path

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.metal import _read_v2_metal_source
from vllm_metal.v1.qwen4_draft_vocab import project_coarse, proposal_skip

logger = init_logger(__name__)


@cache
def _edge_scores():
    """Score 16 successors per predecessor without expanding either codebook."""
    return mx.fast.metal_kernel(
        name="dflash2_conditional_edges",
        input_names=["ids", "roots", "proj", "before", "after", "unary"],
        output_names=["scores"],
        source="""
            const uint lane=thread_index_in_simdgroup;
            const uint row=threadgroup_position_in_grid.z;
            const uint slot=threadgroup_position_in_grid.y;
            const uint col=thread_position_in_grid.x/32;
            const uint src=row%DEPTH ? ids[(row-1)*16+slot] : roots[row/DEPTH];
            const uint dst=ids[row*16+col];
            float dot=0;
            for(uint i=lane;i<256;i+=32){
                float h=float(before[src*256+i])*float(proj[row*256+i]);
                dot+=h*float(after[dst*256+i]);
            }
            dot=simd_sum(dot);
            if(lane==0)scores[(row*PARENTS+slot)*16+col]=dot+unary[row*16+col];
        """,
    )


def conditional_scores(ids, roots, proj, before, after, unary):
    batch, depth, _ = ids.shape
    parents = 1 if depth == 1 else 16
    return _edge_scores()(
        inputs=[ids, roots, proj, before, after, unary],
        template=[("PARENTS", parents), ("DEPTH", depth)],
        grid=(16 * 32, parents, batch * depth),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, depth, parents, 16)],
        output_dtypes=[mx.float32],
    )[0]


def norm(x, w):
    return mx.fast.rms_norm(x, w, 1e-6)


@cache
def _dynamic_conv():
    return mx.fast.metal_kernel(
        name="draft_temporal_mix",
        input_names=["x", "coef", "base", "residual"],
        output_names=["out"],
        source="""
        uint i=thread_position_in_grid.x, c=i%2048;
        uint t=(i/2048)*512+STAGE*256+c/16;
        uint j=STAGE*4096+c;
        float v=float(x[i])*(float(base[j])+float(coef[t]));
        if ((i/2048)%WIDTH) v+=float(x[i-2048])*(float(base[j+2048])+float(coef[t+128]));
        if(STAGE) v+=float(residual[i]);
        out[i]=bfloat(v);
        """,
    )


def conv(x, dynamic, base, residual=None):
    return _dynamic_conv()(
        inputs=[x, dynamic, base, x if residual is None else residual],
        template=[("WIDTH", x.shape[1]), ("STAGE", int(residual is not None))],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.bfloat16],
    )[0]


@cache
def _shortlist_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_draft_q2",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source=_read_v2_metal_source("qwen4_draft_q2.metal"),
    )


def _shortlist(hidden, bank):
    # MLX 0.32.5 qmv_nax skips 2-bit weights. One NAX tile shares
    # all columns across up to sixteen rows. Native QMM wins above it.
    width = hidden.shape[-1]
    rows = hidden.size // width
    columns = bank[0].shape[0]
    if not (
        4 <= rows <= 16
        and width % 128 == 0
        and columns % 32 == 0
        and hidden.dtype == mx.bfloat16
    ):
        return project_coarse(mx.contiguous(hidden), bank)
    out = _shortlist_kernel()(
        inputs=[hidden.reshape(rows, width), *bank],
        template=[("K", width)],
        grid=(columns, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, columns)],
        output_dtypes=[hidden.dtype],
    )[0]
    return out.reshape(*hidden.shape[:-1], columns)


def linear(x, w):
    return mx.quantized_matmul(x, *w, group_size=64, bits=4)


def rope(x, pos):
    i = mx.arange(64).astype(mx.float32)
    a = pos[..., None] * (10000000 ** (-i / 64))
    c, s = mx.cos(a)[:, None], mx.sin(a)[:, None]
    u, v = mx.split(x, 2, axis=-1)
    return mx.concatenate([u * c - v * s, v * c + u * s], axis=-1).astype(x.dtype)


@cache
def _append_history(lanes, width=2, ragged=False):
    """Append only the accepted rows to each independent sliding window."""
    inputs = [f"past{i}" for i in range(lanes)]
    select = "".join(
        f"case {i}: ptr = past{i} + layer*past{i}_strides[0] + head*past{i}_strides[1] + (pos+count)*past{i}_strides[2]; break;"
        for i in range(lanes)
    )
    return mx.fast.metal_kernel(
        name=f"df_update_{width}_{lanes}_windows_{int(ragged)}",
        input_names=["fresh", "ends", *inputs] + (["bounds"] if ragged else []),
        output_names=["hist"],
        ensure_row_contiguous=False,
        source="""
        uint h=thread_position_in_grid.z;
        uint lane=(h/4)%Batch;
        uint layer=h/(4*Batch),head=h%4;
        uint pos=thread_position_in_grid.y;
        uint begin="""
        + ("bounds[lane]" if ragged else "lane*Width")
        + """,count=ends[lane*ends_strides[0]];
        uint part=thread_position_in_grid.x;
        device const bfloat* ptr=fresh;
        if(pos+count>=2048) {
            ptr+=layer*fresh_strides[0]+head*fresh_strides[1]+(begin+pos+count-2048)*fresh_strides[2];
        } else {
            switch(lane){"""
        + select
        + """}
        }
        ((device vec<bfloat,8>*)hist)[(h*2048+pos)*16+part]=
            ((device const vec<bfloat,8>*)ptr)[part];
        """,
    )


class DFlash2Model:
    def __init__(self, root, embed, project):
        root = Path(root)
        self.config = json.loads((root / "config.json").read_text())
        if (
            self.config.get("architectures") != ["DFlash2DraftModel"]
            or self.config["hidden_size"] != 2048
            or self.config["block_size"] != 8
            or self.config["num_hidden_layers"] != 5
            or self.config["num_attention_heads"] != 16
            or self.config["num_key_value_heads"] != 2
            or self.config["head_dim"] != 128
            or self.config["sliding_window"] != 2048
            or self.config["dflash_config"]["selector_rank"] != 256
            or self.config["dflash_config"]["selector_top_k"] != 16
            or not self.config["is_causal"]
            or self.config["dflash_config"]["target_layer_ids"] != [19, 23, 27, 31, 35]
        ):
            raise ValueError("Expected Qwen4 DFlash2 2048-wide 8-token draft")
        self.history_token_bytes = (
            self.config["num_hidden_layers"]
            * 2
            * self.config["num_key_value_heads"]
            * self.config["head_dim"]
            * 2  # bfloat16 K/V
        )
        self.layers_to_capture = tuple(self.config["dflash_config"]["target_layer_ids"])
        self.w = mx.load(str(root / "model.safetensors"))
        self.embed = embed
        self.project = project
        from vllm_metal.metal import get_ops

        self.nax = mx.default_device() == mx.gpu and get_ops().nax_supported()
        from vllm_metal.attention.impls.affine_q6 import is_affine_q6_head
        from vllm_metal.v1.qwen4_draft_vocab import make_coarse

        self._coarse = (
            make_coarse(project)
            if is_affine_q6_head(project) and project.weight.shape == (248320, 384)
            else None
        )
        self.layers = []
        for i in range(5):
            ws = {
                k.split(".", 2)[2]: v
                for k, v in self.w.items()
                if k.startswith(f"layers.{i}.")
            }
            for key, names in [("kv", ["k", "v"]), ("qkv", ["q", "k", "v"])]:
                ws[key] = mx.concatenate(
                    [ws[f"self_attn.{name}_proj.weight"] for name in names]
                )
            ws["gate_up"] = mx.concatenate(
                [ws.pop("mlp.gate_proj.weight"), ws.pop("mlp.up_proj.weight")]
            )
            for name in ["q", "k", "v"]:
                ws.pop(f"self_attn.{name}_proj.weight")
            for name in (
                "qkv",
                "kv",
                "gate_up",
                "self_attn.o_proj.weight",
                "mlp.down_proj.weight",
            ):
                ws[name] = mx.quantize(ws[name], group_size=64, bits=4)
            self.layers.append(ws)
        self.w = {k: v for k, v in self.w.items() if not k.startswith("layers.")}
        # The target still consumes its original weights. This input
        # projection only updates the draft network's rolling features.
        self.feature_projection = mx.quantize(
            self.w.pop("fc.weight"), group_size=64, bits=8
        )
        self.mask_token = self.config["dflash_config"]["mask_token_id"]
        self.kv_bank = tuple(
            mx.concatenate(v)
            for v in zip(*(w.pop("kv") for w in self.layers), strict=True)
        )
        mx.eval(self.layers, self.kv_bank, self.feature_projection)
        self._decode = mx.compile(self._draft)
        self._pair = mx.compile(self._advance_pair)
        logger.info("DFlash2 MLX draft loaded, NAX available=%s", self.nax)
        self._full_window = mx.compile(lambda x, h, pos: self._draft(x, h, pos, None))

        self._rotating = mx.compile(
            lambda x, h, pos, offset: self._draft(x, h, pos, None, offset)
        )

    def _draft(self, x, hist, pos, mask, origins=None):
        steps = x.shape[1]
        angles = pos[..., None] * (10000000 ** (-mx.arange(64, dtype=mx.float32) / 64))
        c, s = mx.cos(angles)[:, None], mx.sin(angles)[:, None]

        def rotated(x):
            u, v = mx.split(x, 2, axis=-1)
            return mx.concatenate([u * c - v * s, v * c + u * s], axis=-1).astype(
                x.dtype
            )

        for i, w in enumerate(self.layers):

            def prepare(x, name, ln, w=w):
                y = norm(x, w[ln + ".weight"])
                d = (y @ w[name + ".kernel_projection.weight"].T).reshape(
                    x.shape[0], steps, 2, 2, 128
                )
                b = w[name + ".base_kernel"]
                return conv(y, d, b), d, b

            y, d, b = prepare(x, "attention_conv", "input_layernorm")
            raw = linear(y, w["qkv"])
            if mask is None:
                from vllm_metal.v1.dflash2.window import prepare_qkv, sliding

                q, k, v = prepare_qkv(
                    raw,
                    w["self_attn.q_norm.weight"],
                    w["self_attn.k_norm.weight"],
                    c,
                    s,
                )
                z = sliding(q, k, v, hist, origins, layer=i).flatten(2)
            else:
                qkv = raw.reshape(x.shape[0], steps, 20, 128).transpose(0, 2, 1, 3)
                q = rotated(norm(qkv[:, :16], w["self_attn.q_norm.weight"]))
                k = rotated(norm(qkv[:, 16:18], w["self_attn.k_norm.weight"]))
                k = mx.concatenate([hist[i, :, :2], k], axis=2)
                v = mx.concatenate([hist[i, :, 2:], qkv[:, 18:]], axis=2)
                attention = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=128**-0.5, mask=mask
                )
                z = attention.transpose(0, 2, 1, 3).flatten(2)
            x = conv(linear(z, w["self_attn.o_proj.weight"]), d, b, x)
            y, d, b = prepare(x, "mlp_conv", "post_attention_layernorm")
            gate, up = mx.split(linear(y, w["gate_up"]), 2, axis=-1)
            out = linear(gate * mx.sigmoid(gate) * up, w["mlp.down_proj.weight"])
            x = conv(out, d, b, x)
        z = norm(x[:, 1:], self.w["norm.weight"])
        return z

    def history_keys(self, features, positions):
        projected = mx.quantized_matmul(
            features, *self.feature_projection, group_size=64, bits=8
        )
        new = norm(projected, self.w["hidden_norm.weight"])
        kv = linear(new, self.kv_bank).reshape(-1, 5, 4, 128).transpose(1, 2, 0, 3)
        # Each draft layer keeps its own key normalization weights.
        keys = mx.stack(
            [
                norm(kv[j, :2], w["self_attn.k_norm.weight"])
                for j, w in enumerate(self.layers)
            ]
        )
        return mx.concatenate([rope(keys, positions[None]), kv[:, 2:]], axis=1)

    def _scores(self, z, anchors, prefix):
        head = self.project

        if self._coarse is not None:
            from vllm_metal.v1.qwen4_draft_vocab import coarse_candidates

            skip = proposal_skip(prefix)
            candidates, scores = coarse_candidates(
                head,
                z,
                self._coarse,
                skip=skip,
                projector=_shortlist if self.nax else project_coarse,
            )
            top = mx.argsort(-scores, axis=-1)[..., :16].astype(mx.int32)
            ids = mx.take_along_axis(candidates, top, axis=-1)
            unary = mx.take_along_axis(scores, top, axis=-1).astype(mx.float32)
        else:

            def project(begin, end):
                return mx.quantized_matmul(
                    z,
                    head.weight[begin:end],
                    head.scales[begin:end],
                    head.biases[begin:end],
                    group_size=head.group_size,
                    bits=head.bits,
                    mode=head.mode,
                )

            logits = (
                mx.concatenate([project(0, prefix), project(248000, 248320)], axis=-1)
                if prefix < 248000
                else head(z)
            )
            from vllm_metal.v1.native_logprobs import _topk_token_ids

            ids = _topk_token_ids(logits.flatten(0, 1), 16).reshape(
                z.shape[0], z.shape[1], 16
            )
            unary = mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32)
            ids = mx.where(ids < prefix, ids, ids + (248000 - prefix))
        code = z @ self.w["candidate_selector.hidden_projection.weight"].T
        score = conditional_scores(
            ids,
            anchors,
            code,
            self.w["candidate_selector.predecessor_codebook"],
            self.w["candidate_selector.successor_codebook"],
            unary,
        )
        return ids, score

    def _advance_pair(self, hidden, past, starts, sizes, anchors, prefix):
        # Capture the whole device-side update. The host still validates the
        # selected lengths and anchors before publishing per-request history.
        return self.advance(
            hidden,
            past,
            starts,
            sizes,
            anchors,
            prefix,
            width=2,
            steps=2,
            compiled=False,
        )

    def advance(
        self,
        hidden,
        past,
        starts,
        sizes,
        anchors,
        prefix,
        *,
        width,
        steps,
        compiled,
        starts_in_batch=None,
        ring=None,
    ):
        """Update the accepted sliding window and score its causal continuation."""
        if compiled and starts_in_batch is None and self.nax and width == steps == 2:
            return self._pair(hidden, past, starts, sizes, anchors, prefix)
        n = len(past)
        positions = (starts[:, None] + mx.arange(width)[None]).reshape(-1)
        if starts_in_batch is not None:
            positions = mx.concatenate(
                [
                    starts[i] + mx.arange(stop - begin)
                    for i, (begin, stop) in enumerate(
                        zip(starts_in_batch[:-1], starts_in_batch[1:], strict=True)
                    )
                ]
            )
        fresh = self.history_keys(hidden, positions)
        if ring is not None:
            from .window import CAPACITY, append

            bank, origins = ring
            bounds = (
                starts_in_batch
                if starts_in_batch is not None
                else tuple(range(0, n * width + 1, width))
            )
            history = append(bank, fresh, origins, bounds)
        else:
            history = _append_history(n, width, starts_in_batch is not None)(
                inputs=[fresh, sizes, *past]
                + (
                    [mx.array(starts_in_batch, mx.int32)]
                    if starts_in_batch is not None
                    else []
                ),
                template=[("Batch", n), ("Width", width)],
                grid=(16, 2048, 20 * n),
                threadgroup=(16, 16, 1),
                output_shapes=[(5, n, 4, 2048, 128)],
                output_dtypes=[fresh.dtype],
            )[0]
        tokens = mx.concatenate(
            [anchors[:, None], mx.full((n, steps - 1), self.mask_token, mx.int32)],
            axis=1,
        )
        pos = (starts + sizes)[:, None] + mx.arange(steps)[None]
        x = self.embed(tokens)
        if ring is not None:
            z = self._rotating(x, history, pos, (origins + sizes) % CAPACITY)
        elif (
            self.nax
            and x.dtype == mx.bfloat16
            and 2 <= steps <= self.config["block_size"]
            and not steps % 2
        ):
            logger.info_once("DFlash2 paired NAX draft attention active")
            z = (
                self._full_window(x, history, pos)
                if compiled
                else self._draft(x, history, pos, None)
            )
        else:
            idx = mx.arange(2048 + steps)[None, None, None, :]
            limit = mx.arange(steps)[None, None, :, None]
            mask = mx.broadcast_to(
                (idx <= 2048 + limit) & (idx > limit), (n, 1, steps, 2048 + steps)
            )
            forward = self._decode if compiled else self._draft
            z = forward(x, history, pos, mask)
        return history, *self._scores(z, anchors, prefix)

    def score_batch(self, spans, anchors, ends, steps, prefix):
        n = max(t.shape[2] for t in spans)
        hist = (
            mx.stack(spans, axis=1)
            if all(t.shape[2] == n for t in spans)
            else mx.stack(
                [
                    mx.pad(t, [(0, 0), (0, 0), (n - t.shape[2], 0), (0, 0)])
                    for t in spans
                ],
                axis=1,
            )
        )
        # Causal draft rows past the maximum reachable tree depth
        # have no influence on any retained candidate.
        pos = mx.array(ends)[:, None] + mx.arange(steps)[None, :]
        idx = mx.arange(n + steps)[None, None, None, :]
        mask = (
            idx >= mx.array([n - t.shape[2] for t in spans])[:, None, None, None]
        ) & (idx <= n + mx.arange(steps)[None, None, :, None])
        mask = mask & (idx > n + mx.arange(steps)[None, None, :, None] - 2048)
        tokens = mx.array(
            [[anchor] + [self.mask_token] * (steps - 1) for anchor in anchors]
        )
        z = self._decode(self.embed(tokens), hist, pos, mask)
        return self._scores(z, mx.array(anchors, mx.int32), prefix)
