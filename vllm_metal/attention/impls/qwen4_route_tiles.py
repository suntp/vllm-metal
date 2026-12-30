# SPDX-License-Identifier: Apache-2.0
"""Pair live routes sharing an expert and preserve the router reduction order."""

from functools import cache

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source

from .qwen4_moe import _HIDDEN, _WIDTH, _combine, _group_routes

_TEAMS = 4
_GATE = 4
_DOWN = 8


@cache
def _pass(stage):
    names = ["tiles", "count"]
    if stage != "down":
        names += ["x", "rows", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b"]
    if stage != "gate":
        names += ["down_w", "down_s", "down_b"]
    if stage == "down":
        names.append("mid")
    chain = stage == "chain"
    flag = {"gate": "GATE_ONLY", "down": "DOWN_ONLY", "chain": "CHAIN"}[stage]
    return mx.fast.metal_kernel(
        name="qwen4_group_" + stage,
        input_names=names,
        output_names=["out", "mid", "marks"]
        if chain
        else ["mid" if stage == "gate" else "out"],
        header=_read_v2_metal_source("qwen4_moe_lane.metal")
        + _read_v2_metal_source("qwen4_moe_decode_qmv.metal")
        + "\n"
        + _read_v2_metal_source("qwen4_moe_route_tile.metal"),
        source=f"#define {flag} 1\n"
        + _read_v2_metal_source("qwen4_moe_route_pass.metal"),
        atomic_outputs=chain,
    )


def grouped(plan, x, indices, scores, *, chain):
    rows, inverse, tiles, _ = _group_routes(
        indices.reshape(-1).astype(mx.uint32), False, segment_rows=2
    )
    n = rows.size
    groups = min(n, tiles[0].size // 4)
    g = _WIDTH // (_TEAMS * _GATE)
    d = _HIDDEN // (_TEAMS * _DOWN)
    common = {
        "template": [
            ("H", _HIDDEN),
            ("I", _WIDTH),
            ("Teams", _TEAMS),
            ("Lane", plan.lane),
            ("Gate", _GATE),
            ("Down", _DOWN),
            ("Polls", _TEAMS),
        ],
        "threadgroup": (_TEAMS * 32, 1, 1),
    }
    gate = [x, rows, *plan.gate_up[:6]]
    down = plan.down[:3]
    if chain:
        out, _, _ = _pass("chain")(
            inputs=[*tiles, *gate, *down],
            grid=(_TEAMS * 32, groups, g + d),
            output_shapes=[(n, _HIDDEN // 2), (n, _WIDTH // 2), (groups, d + 1)],
            output_dtypes=[mx.uint32] * 3,
            init_value=0,
            **common,
        )
        out = out.view(mx.bfloat16)
    else:
        (mid,) = _pass("gate")(
            inputs=[*tiles, *gate],
            grid=(_TEAMS * 32, groups, g),
            output_shapes=[(n, _WIDTH)],
            output_dtypes=[x.dtype],
            **common,
        )
        (out,) = _pass("down")(
            inputs=[*tiles, *down, mid],
            grid=(_TEAMS * 32, groups, d),
            output_shapes=[(n, _HIDDEN)],
            output_dtypes=[x.dtype],
            **common,
        )
    return _combine(out, scores, inverse)
