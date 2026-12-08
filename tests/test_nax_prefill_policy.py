# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for NAX prefill policy and trace bookkeeping."""

import shutil
import subprocess
from itertools import accumulate
from pathlib import Path

import pytest

from vllm_metal.attention.nax_split import (
    NaxTileWork,
    nax_split_hint,
    nax_split_kwargs,
    nax_tile_work,
    nax_tile_work_views,
)


def _work(seqs):
    """seqs: (query tokens, cached context tokens) per sequence."""
    cu, kv = [0], []
    for q, context in seqs:
        cu.append(cu[-1] + q)
        kv.append(q + context)
    return nax_tile_work(cu, kv)


# Query-block and work-ratio boundaries: (batch, D128 hint, D256 hint).
_CASES = [
    ([(63, 8129)], 0, 0),  # short prefill
    ([(64, 8128)], 0, 0),  # one full block
    ([(193, 7999)], 0, 0),  # three full blocks + residual
    ([(257, 7935)], 0, 1),  # D256 admits four full blocks + residual
    ([(513, 7679)], 0, 1),  # D128 full-tile work is still below 8x partial
    ([(1025, 7167)], 1, 1),  # D128 crosses the work ratio
    ([(2048, 6144), (1, 8191), (1, 8191), (1, 8191)], 1, 1),  # 2048 + decode
    ([(1024, 7168), (63, 32705)], 0, 1),  # weight the long partial history
]


@pytest.mark.parametrize(("seqs", "d128", "d256"), _CASES)
def test_pipeline_choice_respects_full_and_partial_work(seqs, d128, d256):
    work = _work(seqs)
    assert nax_split_hint(work, 128) == d128
    assert nax_split_hint(work, 64) == d128
    assert nax_split_hint(work, 256) == d256
    assert nax_split_hint(work, 512) == d128


def test_tile_counts_follow_the_causal_mask():
    work = _work([(129, 64)])
    # Two full blocks end at KV 128 and 192 (4 and 6 tiles); the residual
    # row sees all 193 tokens (7 tiles).
    assert (work.full_blocks, work.full_tiles, work.partial_tiles) == (2, 10, 7)


@pytest.mark.parametrize("sliding_window", [-1, 0, 31, 32, 33, 128])
def test_tile_work_views_match_causal_block_walk(sliding_window):
    # Ragged rows in both batch views straddle KV and Q tile boundaries.
    qs = [1, 64, 0, 63, 65, 193, 8192]
    lengths = [32769, 96, 131072, 94, 98, 224, 8192]
    cu = list(accumulate(qs, initial=0))

    def count(seqs):
        full_blocks = full_tiles = partial_tiles = max_kv = 0
        for q, kv in seqs:
            if q:
                max_kv = max(max_kv, kv)
            for start in range(kv - q, kv, 64):
                end = min(start + 64, kv)
                first = 0 if sliding_window < 0 else max(0, start + 1 - sliding_window)
                touched = (end + 31) // 32 - first // 32
                if end - start == 64:
                    full_blocks += 1
                    full_tiles += touched
                else:
                    partial_tiles += touched
        return NaxTileWork(full_blocks, full_tiles, partial_tiles, max_kv)

    seqs = list(zip(qs, lengths, strict=True))
    whole, suffix = nax_tile_work_views(cu, lengths, sliding_window, prefill_start=3)
    assert whole == count(seqs)
    assert suffix == count(seqs[3:])


def test_split_kwargs_defaults_to_the_original_loop():
    work = _work([(2048, 6144)])
    assert nax_split_kwargs(work, 128) == {"nax_split_hint": 1}
    assert nax_split_kwargs(None, 128) == {"nax_split_hint": 0}


def test_separated_decode_work_changes_the_prefill_hint():
    cu, kv = [0, 1, 257], [131072, 8192]
    whole, prefill = nax_tile_work_views(cu, kv, prefill_start=1)
    assert prefill is not None
    assert (whole.full_blocks, whole.full_tiles, whole.partial_tiles) == (4, 1012, 4096)
    assert (prefill.full_blocks, prefill.full_tiles, prefill.partial_tiles) == (
        4,
        1012,
        0,
    )
    assert nax_split_kwargs(whole, 256, prefill_work=prefill) == {
        "nax_split_hint": 0,
        "nax_prefill_split_hint": 1,
        "nax_max_prefill_kv": 8192,
    }


def test_grouped_kv_bound_ignores_larger_decode_context():
    whole, prefill = nax_tile_work_views(
        [0, 1, 17, 81], [32768, 2352, 4096], prefill_start=1
    )
    assert nax_split_kwargs(whole, 256) == {
        "nax_split_hint": 0,
        "nax_max_prefill_kv": 32768,
    }
    assert nax_split_kwargs(whole, 256, prefill_work=prefill) == {
        "nax_split_hint": 0,
        "nax_prefill_split_hint": 0,
        "nax_max_prefill_kv": 4096,
    }


def test_sliding_window_counts_only_tiles_inside_the_window():
    # The kernel skips KV tiles left of each block's window, so a 128-token
    # window leaves the 256-row prefill only ~6 tiles per full block: the
    # causal-prefix count would split, the windowed count must not.
    seqs = [(256, 131072)] + [(63, 0)] * 9
    cu, kv = [0], []
    for q, context in seqs:
        cu.append(cu[-1] + q)
        kv.append(q + context)
    causal = nax_tile_work(cu, kv)
    windowed = nax_tile_work(cu, kv, sliding_window=128)
    assert causal.full_blocks == windowed.full_blocks == 4
    assert windowed.full_tiles == 4 * 6 and windowed.partial_tiles == 9 * 2
    assert nax_split_hint(causal, 128) == 1
    assert nax_split_hint(windowed, 128) == 0
    # A window wider than the context changes nothing.
    assert nax_tile_work(cu, kv, sliding_window=1 << 20) == causal


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        nax_tile_work([0, 4], [4, 5])


@pytest.fixture(scope="module")
def nax_policy_binary(tmp_path_factory):
    """Compile host dispatch helpers without loading Metal."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("The header-policy test requires a C++17 compiler")
    directory = tmp_path_factory.mktemp("nax-config")
    source = directory / "check.cpp"
    source.write_text(r"""
#include "paged_attention_kernels.h"
#include "nax_prefill_trace.h"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <vector>

static void check_trace() {
  constexpr int capacity = 8;
  NaxPrefillTrace<capacity> trace;
  int constructed = 0;
  auto append = [&](int q) {
    trace.append([&] {
      ++constructed;
      NaxPrefillDispatchEvent event{};
      event.q = q;
      return event;
    });
  };
  auto check_empty = [&] {
    const auto result = trace.take();
    assert(result.capacity == capacity && result.events.empty());
    assert(result.dropped == 0 && result.append_ns == 0);
  };

  append(-1);
  check_empty();
  trace.start();
  for (int q = 0; q < capacity + 3; ++q) append(q);
  const auto full = trace.take();
  assert(full.capacity == capacity && full.events.size() == capacity);
  assert(full.dropped == 3 && constructed == capacity);
  for (int q = 0; q < capacity; ++q) assert(full.events[q].q == q);
  append(-1);
  assert(constructed == capacity);
  check_empty();

  trace.start();
  for (int q = 0; q <= capacity; ++q) append(q);
  trace.start();
  append(42);
  const auto restarted = trace.take();
  assert(restarted.events.size() == 1 && restarted.events.front().q == 42);
  assert(restarted.dropped == 0);
  check_empty();
}

int main(int argc, char** argv) {
  using namespace vllm_metal::kernels;
  if (argc == 2 && std::string(argv[1]) == "verify") {
    int heads, kv, dim, cores, window, force, n;
    size_t scratch;
    while (std::cin >> heads >> kv >> dim >> cores >> window >> force >> scratch >> n) {
      std::vector<std::pair<int,int>> rows(n);
      for (auto& [w,l] : rows) std::cin >> w >> l;
      std::cout << choose_verify_partition(heads, kv, dim, 16, n, cores, window, 2, scratch,
          force, [&](int i) { return rows[i]; }) << '\n';
    }
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "trace") {
    check_trace();
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "prefill-block-bound") {
    int q, sequences, bq;
    while (std::cin >> q >> sequences >> bq)
      std::cout << prefill_q_block_bound(q, sequences, bq) << '\n';
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "kv-splits") {
    int q, sequences, heads, ordinary, cores, tiles, cap;
    while (std::cin >> q >> sequences >> heads
                    >> ordinary >> cores >> tiles >> cap)
      std::cout << nax_kv_splits(q, sequences, heads,
                                 ordinary, cores, tiles, cap) << '\n';
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "work") {
    int q, prefix, heads, bq, split;
    std::cout << std::setprecision(17);
    while (std::cin >> q >> prefix >> heads >> bq >> split) {
      const auto w = nax_sequence_work(
          {q, q + prefix}, heads, bq, split);
      std::cout << w.visits << ' ' << w.guarded_visits << ' ' << w.query_blocks << '\n';
    }
    return 0;
  }
  NaxGeometry g{};
  NaxSequence s{};
  int cores, capacity, value_dim, token_stride;
  bool split;
  while (std::cin >> g.heads >> g.kv_heads >> g.qk_dim >> g.kernel_page >> g.physical_page
                  >> g.key_head_stride >> s.query_tokens >> s.kv_tokens >> cores
                  >> split >> capacity >> value_dim >> token_stride) {
    g.value_dim = value_dim ? value_dim : g.qk_dim;
    g.key_token_stride = token_stride
        ? token_stride : int64_t(g.kv_heads) * g.key_head_stride;
    const int ratio = grouped_nax_ratio(g, s, cores);
    const auto choice = select_nax_config(s, g.heads, ratio, split, cores);
    const auto cfg = nax_config_for_pipeline(choice, capacity);
    std::cout << cfg.BQ << ' ' << cfg.HEADS_PER_TG << ' ' << cfg.NUM_THREADS << '\n';
  }
}
""")
    binary = directory / "check"
    include = Path(__file__).resolve().parent.parent / "vllm_metal/metal"
    result = subprocess.run(
        [compiler, "-std=c++17", "-I", str(include), str(source), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return binary


def test_nax_trace_retains_first_events_and_resets(nax_policy_binary):
    result = subprocess.run([str(nax_policy_binary), "trace"], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("bq", [8, 16, 32, 64])
def test_prefill_block_bound_drops_only_an_empty_trailing_block(nax_policy_binary, bq):
    # Include internal holes in the shader's varlen index space.
    layouts = [(), (0, 0)] + [
        (1,) * decode + suffix
        for decode in (0, 1, bq - 1, bq, bq + 1)
        for suffix in (
            (bq - 1,),
            (bq,),
            (bq + 1,),
            (bq + 1, bq - 1, bq),
            (bq, 0, 1, bq - 1),
            (bq - 1, bq + 1, 0),
        )
    ]
    bounds = subprocess.run(
        [str(nax_policy_binary), "prefill-block-bound"],
        input="".join(f"{sum(qs)} {len(qs)} {bq}\n" for qs in layouts),
        text=True,
        capture_output=True,
        check=True,
    ).stdout.split()
    for qs, bound in zip(layouts, map(int, bounds), strict=True):
        cu = list(accumulate(qs, initial=0))
        # Enumerate live blocks in shader indices, including padded gaps.
        live = [
            cu[seq] // bq + seq + row // bq
            for seq, q in enumerate(qs)
            for row in range(0, q, bq)
        ]
        q = cu[-1]
        assert max(live, default=-1) < bound, qs
        assert bound == q // bq + len(qs) - int(q > 0 and q % bq == 0), qs


def _nax_work_loop(q, prefix, heads, bq, split):
    """Count tile visits and active query blocks directly from causal block ends."""
    visits = guarded = blocks = 0
    for start in range(0, q, bq):
        valid = min(bq, q - start)
        end = prefix + start + valid
        tiles = len(range(0, end, 32))
        visits += tiles
        blocks += 1
        guarded += tiles if valid < bq or not split else int(tiles * 32 > prefix + q)
    lanes = heads * (bq // 16)
    return lanes * visits, lanes * guarded, blocks


def test_nax_kv_splits_respect_cap_and_keep_the_smallest_efficient_count(
    nax_policy_binary,
):
    short = (16, 1, 24, 0, 20, 1021)
    cases = [(*short, cap) for cap in (1, 2, 3, 4, 8)]
    cases += [(256, 1, 24, 0, 40, 1024, 8)]
    result = subprocess.run(
        [str(nax_policy_binary), "kv-splits"],
        input="".join(" ".join(map(str, case)) + "\n" for case in cases),
        capture_output=True,
        check=True,
        text=True,
    )
    assert list(map(int, result.stdout.split())) == [1, 2, 3, 4, 7, 1]


@pytest.mark.parametrize(("cores", "expected"), [(20, 2), (40, 4)])
def test_nax_kv_splits_scale_producer_budget_with_cores(
    nax_policy_binary, cores, expected
):
    result = subprocess.run(
        [str(nax_policy_binary), "kv-splits"],
        input=f"64 1 24 0 {cores} 1024 8\n",
        capture_output=True,
        check=True,
        text=True,
    )
    assert int(result.stdout) == expected


def test_nax_work_counts_match_independent_causal_loop(nax_policy_binary):
    """Protect every prefix/Q residue and longer full/tail/edge combinations."""
    lengths = [(q, prefix) for prefix in range(32) for q in range(1, 65)]
    lengths += [
        (q, prefix)
        for prefix in (31, 32, 33, 31360, 65535, 65536, 65537)
        for q in (127, 128, 129, 1327, 1328, 1329, 32767, 32768, 32769)
    ]
    cases = [
        (q, prefix, heads, bq, split)
        for q, prefix in lengths
        for heads in (24, 54, 16)
        for bq in (64, 16)
        for split in (0, 1)
    ]
    result = subprocess.run(
        [str(nax_policy_binary), "work"],
        input="\n".join(" ".join(map(str, case)) for case in cases) + "\n",
        check=True,
        capture_output=True,
        text=True,
    )
    rows = result.stdout.splitlines()
    assert len(rows) == len(cases)
    for case, row in zip(cases, rows, strict=True):
        actual = tuple(map(float, row.split()))
        assert actual == _nax_work_loop(*case), case


def _nax_plan_config(
    binary,
    *,
    heads=16,
    kv=2,
    dim=256,
    page=32,
    physical=1056,
    stride=512,
    q=16,
    prefix=31680,
    cores=40,
    split=0,
    capacity=256,
    value_dim=0,
    token_stride=0,
    kv_tokens=None,
):
    fields = (
        heads,
        kv,
        dim,
        page,
        physical,
        stride,
        q,
        prefix + q if kv_tokens is None else kv_tokens,
        cores,
        split,
        capacity,
        value_dim,
        token_stride,
    )
    result = subprocess.run(
        [str(binary)],
        input=" ".join(map(str, fields)),
        capture_output=True,
        text=True,
        check=True,
    )
    return tuple(map(int, result.stdout.split()))


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({}, (16, 2, 64)),
        ({"cores": 10, "q": 128}, (16, 4, 128)),
        # The 32-token KV tile selects h4 for this short cached prefill.
        ({"q": 128, "prefix": 256, "cores": 16}, (16, 4, 128)),
        ({"q": 63}, (64, 1, 128)),
        ({"q": 64, "split": 1}, (64, 1, 128)),
        ({"q": 1056, "prefix": 15840, "split": 1}, (16, 4, 128)),
        ({"heads": 64, "kv": 8, "q": 2048, "prefix": 17, "cores": 10}, (16, 8, 256)),
        (
            {"heads": 24, "kv": 4, "page": 16, "q": 144, "prefix": 31360, "cores": 20},
            (16, 3, 96),
        ),
        (
            {"heads": 24, "kv": 4, "page": 16, "q": 1328, "prefix": 31360, "cores": 10},
            (16, 6, 192),
        ),
        (
            {
                "heads": 24,
                "kv": 4,
                "page": 16,
                "q": 65,
                "prefix": 31360,
                "cores": 10,
                "stride": 256,
            },
            (16, 3, 96),
        ),
        ({"stride": 256}, (16, 2, 64)),
        ({"stride": 384}, (64, 1, 128)),
        ({"physical": 33}, (64, 1, 128)),
        ({"dim": 512}, (64, 1, 128)),
        # Pin costs just below, just above, and exactly at the grouped admission cutoff.
        ({"split": 1, "q": 289, "prefix": 2495, "stride": 256}, (16, 2, 64)),
        ({"split": 1, "q": 289, "prefix": 2496, "stride": 256}, (64, 1, 128)),
        ({"split": 1, "q": 257, "prefix": 1601, "stride": 256}, (64, 1, 128)),
        ({"value_dim": 512}, (64, 1, 128)),
        ({"token_stride": 1023}, (64, 1, 128)),
        ({"kv_tokens": 15}, (64, 1, 128)),
        # Pin both sides of the h3/h6 crossover on 784-token pages for 27B cold
        # prefill, plus the last full 64K chunk.
        (
            {
                "heads": 24,
                "kv": 4,
                "page": 16,
                "physical": 784,
                "split": 1,
                "q": 992,
                "prefix": 12544,
            },
            (16, 3, 96),
        ),
        (
            {
                "heads": 24,
                "kv": 4,
                "page": 16,
                "physical": 784,
                "split": 1,
                "q": 1568,
                "prefix": 15680,
            },
            (16, 6, 192),
        ),
        (
            {
                "heads": 24,
                "kv": 4,
                "page": 16,
                "physical": 784,
                "split": 1,
                "q": 1568,
                "prefix": 62720,
            },
            (16, 6, 192),
        ),
        # At 9.5 full-width groups/core the floating-point bulk comparison
        # favors h6 by one ULP. A rounded density cutoff would choose h3.
        (
            {
                "heads": 30,
                "kv": 5,
                "page": 16,
                "physical": 768,
                "q": 1216,
                "prefix": 7435,
                "split": 1,
            },
            (16, 6, 192),
        ),
        ({"heads": 8, "kv": 2, "page": 16, "physical": 528}, (16, 2, 64)),
        ({"heads": 16, "kv": 4, "page": 32, "q": 128, "cores": 10}, (16, 4, 128)),
        ({"heads": 16, "kv": 4, "page": 8}, (64, 1, 128)),
        ({"heads": 20, "kv": 4}, (64, 1, 128)),
        ({"page": 8}, (64, 1, 128)),
        ({"heads": 17}, (64, 1, 128)),
        ({"kv": 0}, (64, 1, 128)),
        ({"cores": 0}, (64, 1, 128)),
        ({"q": 1}, (64, 1, 128)),
        ({"capacity": 63}, (64, 1, 128)),
        ({"capacity": 64}, (16, 2, 64)),
        ({"q": 128, "cores": 10, "capacity": 127}, (64, 1, 128)),
        ({"q": 128, "cores": 10, "capacity": 128}, (16, 4, 128)),
    ],
)
def test_nax_plan_selects_supported_width(nax_policy_binary, changes, expected):
    assert _nax_plan_config(nax_policy_binary, **changes) == expected


def test_verify_policy_accounts_for_ragged_rows_and_partition_resources(
    nax_policy_binary,
):
    # The first pair has the same maximum width and KV. The sparse batch
    # wastes a second row tile for requests with a single query position.
    sparse = "4 512 1 170 1 129 1 129 " + "4 258 1 170 1 129 1 129 " * 3
    budget = 512 << 20
    cases = [
        (f"24 4 256 20 1 0 {budget} 16 " + sparse, -1),
        (f"24 4 256 20 1 0 {budget} 16 " + "4 512 " * 16, 0),
        # Four packed groups per request. One more request starts a new wave.
        (f"16 2 256 20 1 1 {budget} 80 " + "4 7168 " * 80, 0),
        (f"16 2 256 20 1 1 {budget} 81 " + "4 7168 " * 81, 512),
        ("16 2 256 20 1 1 1 81 " + "4 7168 " * 81, 0),
        (f"16 2 256 20 1 1 {budget} 1 1 32768", -1),
        (f"23 4 256 20 1 1 {budget} 1 4 32768", -1),
        (f"16 2 256 40 1 0 {budget} 1 2 16386", -1),
        (f"16 2 256 40 1 0 {budget} 1 4 16388", 512),
    ]
    # At twice the core count this shape can finish a direct wave with 160
    # requests. A 161st request has its own KV scan even in a sparse batch.
    for requests, expected in [(160, 0), (161, 512)]:
        rows = " ".join(f"{4 if i % 4 == 0 else 1} 7168" for i in range(requests))
        cases.append((f"16 2 256 40 1 1 {budget} {requests} " + rows, expected))
    result = subprocess.run(
        [nax_policy_binary, "verify"],
        input="".join(row + "\n" for row, _ in cases),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [str(route) for _, route in cases]
