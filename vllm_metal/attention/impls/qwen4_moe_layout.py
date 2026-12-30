# SPDX-License-Identifier: Apache-2.0
"""Lossless MLX affine4 layouts for Qwen4 routed experts.

Lane packs four adjacent output channels together across all input groups.
Stripe is a segmented-prefill-only layout for isolated layer benchmarks.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import mlx.core as mx

from . import qwen4_moe as moe
from .qwen4_int8 import project_experts, quantize_rows


class Layout(Enum):
    NATIVE = "native"
    STRIPE = "stripe"
    LANE = "lane"


@dataclass(frozen=True, slots=True)
class Bank:
    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits = 4
    group_size = 64

    def tensors(self):
        return self.weight, self.scales, self.biases


def reorder(bank: Bank, layout: Layout) -> Bank:
    """One output word for every input word. No change in numerical format."""
    w, s, b = bank.tensors()
    e, n, words = w.shape
    k = words * 8
    if (
        not isinstance(layout, Layout)
        or min(e, n, k) <= 0
        or n % 32
        or k % 128
        or w.dtype != mx.uint32
        or s.dtype != mx.bfloat16
        or b.dtype != s.dtype
        or b.shape != s.shape
        or s.shape != (e, n, k // 64)
    ):
        raise ValueError("Expected complete group-64 affine4 NAX tiles")
    if layout is Layout.NATIVE:
        return bank

    def metadata(t):
        if layout is Layout.LANE:
            return mx.contiguous(
                t.reshape(e, n // 4, 4, k // 64).transpose(0, 1, 3, 2)
            ).reshape(t.shape)
        blocks = t.reshape(e, n // 32, 32, -1, 2)
        return mx.contiguous(blocks.transpose(0, 1, 3, 2, 4)).reshape(t.shape)

    if layout is Layout.STRIPE:
        # Each loader reads 64 weights; two adjacent threads fill a 128-wide stripe.
        view = w.reshape(e, n // 32, 32, k // 128, 16).transpose(0, 1, 3, 2, 4)
        codes = mx.contiguous(view).reshape(w.shape)
    else:
        # Each lane reads four columns for a 16-wide step. Place the four
        # 4-nibble runs side by side in one 64-bit load.
        view = w.view(mx.uint16).reshape(e, n // 4, 4, k // 4)
        codes = (
            mx.contiguous(view.transpose(0, 1, 3, 2)).view(mx.uint32).reshape(w.shape)
        )
    return Bank(codes, metadata(s), metadata(b))


@dataclass(frozen=True, slots=True)
class ExpertLayer:
    gate: Bank
    up: Bank
    down: Bank
    layout: Layout

    @classmethod
    def load(cls, read: Callable[[str], Bank], layout: Layout):
        """Read and finish one bank before requesting the next one."""
        banks = []
        for name in ("gate", "up", "down"):
            raw = read(name)
            expected = (
                (moe._HIDDEN, moe._WIDTH)
                if name == "down"
                else (moe._WIDTH, moe._HIDDEN)
            )
            n, k = expected
            if raw.weight.shape != (moe._EXPERTS, n, k // 8):
                raise ValueError(f"Unexpected {name} expert geometry")
            packed = reorder(raw, layout)
            mx.eval(*packed.tensors())
            banks.append(packed)
            del raw
        return cls(*banks, layout)

    def __call__(self, x, indices, scores, *, int8=False):
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or x.shape[-1] != moe._HIDDEN
            or not x.size
            or x.dtype != mx.bfloat16
            or indices.shape != (*x.shape[:2], moe._TOP_K)
            or scores.shape != indices.shape
            or scores.dtype != x.dtype
            or indices.dtype != mx.uint32
        ):
            raise ValueError("Expected BF16 input and valid top-k router outputs")
        if int8 and self.layout is Layout.STRIPE:
            raise ValueError("Weight layout does not match the activation path")
        flat = indices.reshape(-1)
        height = moe._REGISTER_ROWS if int8 else moe._SEGMENT_ROWS
        rows, inverse, tiles, _ = moe._group_routes(flat, False, segment_rows=height)
        tiled = self.layout is not Layout.NATIVE
        if int8:
            mid = project_experts(
                quantize_rows(x), self.gate, rows, tiles, up=self.up, tiled=tiled
            )
            (out,) = project_experts(mid, self.down, rows, tiles, tiled=tiled)
        else:
            options = {
                "tiled": self.layout is Layout.STRIPE,
                "lane": self.layout is Layout.LANE,
            }
            mid = moe._project(
                x, self.gate, rows, tiles, compact=False, up=self.up, **options
            )
            out = moe._project(mid, self.down, rows, tiles, compact=False, **options)
        return moe._combine(out, scores, inverse)
