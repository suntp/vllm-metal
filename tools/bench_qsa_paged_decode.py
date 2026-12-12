# SPDX-License-Identifier: Apache-2.0
"""Compare synchronized QSA decode call latency on synthetic BF16 pages."""

import argparse
import statistics
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from vllm_metal.attention.caches.qsa import QSAPageView
from vllm_metal.attention.caches.storage import gather_cache_rows
from vllm_metal.attention.impls.qsa_paged_decode import try_paged_decode


def _bench(end, sparse, iterations):
    rows = 1056
    pages = (end + rows - 1) // rows
    rng = np.random.default_rng(31)
    table = rng.permutation(pages).tolist()
    bank = mx.random.normal((pages, rows, 2, 512), dtype=mx.bfloat16)
    strides = (rows * 1024, 1024, 512, 1)

    def gather_rows(_, ids, *, paged=False):
        return gather_cache_rows(bank if paged else bank[:, None], ids, strides[0])

    kv = QSAPageView.__new__(QSAPageView)
    kv._rows_per_page = rows
    kv._views = SimpleNamespace(
        descriptors=[(0, bank.shape, strides, 0, bank.dtype)],
        block_range=lambda _, first, stop: bank[first:stop],
        gather_rows=gather_rows,
    )
    q = mx.random.normal((1, 16, 1, 256), dtype=mx.bfloat16)
    blocks = None
    if sparse:
        blocks = mx.array(rng.choice(end // 4, 512, replace=False), dtype=mx.int32)
        mx.eval(blocks)
    mx.eval(q, bank)

    def gather():
        packed = (
            kv.read_prefix(table, end, single_decode=True)
            if blocks is None
            else kv.read_decode_blocks(table, blocks, 4, end)
        )
        k, v = mx.split(packed.transpose(1, 0, 2)[None], 2, axis=-1)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625)

    def paged():
        out = try_paged_decode(q, kv, table, end, scale=0.0625, blocks=blocks, ratio=4)
        if out is None:
            raise RuntimeError("Paged QSA decode unavailable")
        return out

    for _ in range(5):
        mx.eval(gather(), paged())
    mx.synchronize()
    times = [[], []]
    calls = (gather, paged)
    for i in range(iterations):
        for index in (0, 1) if i % 2 == 0 else (1, 0):
            start = time.perf_counter_ns()
            mx.eval(calls[index]())
            mx.synchronize()
            times[index].append((time.perf_counter_ns() - start) / 1000)
    baseline, candidate = map(statistics.median, times)
    label = f"sparse 2048+{end % 4}" if sparse else f"dense {end}"
    print(
        f"{label:<16} {baseline:12.1f} {candidate:12.1f} {baseline / candidate:8.2f}x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    mx.random.seed(7)
    print("Median microseconds per synchronized call, BF16 Hq=16 Hkv=2 D=256")
    print(f"{'Rows':<16} {'Gather+SDPA':>12} {'Paged':>12} {'Speedup':>9}")
    for length in (1024, 2048, 8195):
        _bench(length, length > 2048, args.iterations)
