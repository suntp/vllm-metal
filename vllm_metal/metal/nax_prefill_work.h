// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>

namespace vllm_metal::kernels {

inline constexpr int kNaxBQ = 64;
inline constexpr int kNaxGroupedBQ = 16;
inline constexpr int kNaxKvTile = 32;
inline constexpr double kNaxGuardOverhead = 0.5;

struct NaxSequence {
  int query_tokens;
  int kv_tokens;

  int64_t kv_tiles() const {
    return (int64_t(kv_tokens) + kNaxKvTile - 1) / kNaxKvTile;
  }
};

struct NaxGeometry {
  int heads;
  int kv_heads;
  int qk_dim;
  int value_dim;
  int kernel_page;
  int physical_page;
  int64_t key_head_stride;
  int64_t key_token_stride;
};

// One visit is one 16-query-row SIMD group processing one 32-token KV tile.
struct NaxPrefillWork {
  double visits;
  double guarded_visits;
  int64_t query_blocks;

  double weighted_visits(int heads, bool split = true) const {
    return heads * visits + kNaxGuardOverhead * (heads * (split ? guarded_visits : visits));
  }
};

// Sum ceil((prefix + i * query_tile) / kv_tile), i=1..blocks. The two
// compiled Q tiles need at most two residue classes, independent of Q length.
inline int64_t nax_full_tile_visits(
    int64_t blocks, int64_t prefix, int query_tile, int kv_tile) {
  const int divisor = std::gcd(query_tile, kv_tile);
  const int period = kv_tile / divisor;
  const int step = query_tile / divisor;
  int64_t visits = 0;
  for (int i = 1; i <= period && i <= blocks; ++i) {
    const int64_t count = (blocks - i) / period + 1;
    const int64_t first = (prefix + int64_t(i) * query_tile + kv_tile - 1) / kv_tile;
    visits += count * first + int64_t(step) * count * (count - 1) / 2;
  }
  return visits;
}

inline NaxPrefillWork nax_sequence_work(
    NaxSequence sequence, int heads, int bq, bool split) {
  const int q = sequence.query_tokens;
  const int prefix = sequence.kv_tokens - q;
  constexpr int bkv = kNaxKvTile;
  const int64_t full = q / bq, tail = q % bq;
  const int64_t full_visits = nax_full_tile_visits(full, prefix, bq, bkv);
  const int64_t tail_scan = tail ? sequence.kv_tiles() : 0;
  const int64_t full_end = int64_t(sequence.kv_tokens / bkv) * bkv;
  const int64_t edge_blocks = full - std::min(full,
      std::max(int64_t(0), full_end - prefix) / bq);
  const double simd_groups = double(heads) * (bq / 16);
  return {
      simd_groups * (full_visits + tail_scan),
      simd_groups * ((split ? edge_blocks : full_visits) + tail_scan),
      full + (tail != 0)};
}

// Per-head work across a whole prefill dispatch. Bulk work adds across rows;
// the longest dependent KV scan sets the serial floor. Padding groups do no work.
struct NaxPrefillBatch {
  NaxPrefillWork ordinary{};
  NaxPrefillWork grouped{};
  double ordinary_split_scan = 0;
  double grouped_scan = 0;
  int num_sequences = 0;
  int query_tokens = 0;
  int max_kv = 0;

  void add(NaxSequence sequence) {
    const auto accumulate = [&](NaxPrefillWork& total, double& max_scan, int bq) {
      const auto row = nax_sequence_work(sequence, 1, bq, true);
      total.visits += row.visits;
      total.guarded_visits += row.guarded_visits;
      total.query_blocks += row.query_blocks;
      const double scan = sequence.kv_tiles() *
          (sequence.query_tokens % bq == 0 ? 1. : 1. + kNaxGuardOverhead);
      max_scan = std::max(max_scan, scan);
    };
    accumulate(ordinary, ordinary_split_scan, kNaxBQ);
    accumulate(grouped, grouped_scan, kNaxGroupedBQ);
    ++num_sequences;
    query_tokens += sequence.query_tokens;
    max_kv = std::max(max_kv, sequence.kv_tokens);
  }
};

// Joint BF16 D256 calibration for GQA4, GQA6 and GQA8.
inline int nax_prefill_width(
    const NaxPrefillBatch& batch, int heads, int ratio, bool upstream_split, int cores) {
  constexpr double kTilesPerCore = 16.;
  constexpr double kKvReadCost = 2.;
  constexpr double kMinimumGain = 0.05;
  const auto bulk = [&](double tile_work, int width, double penalty = 0.) {
    return tile_work * (1. + kKvReadCost / width) * (1. + penalty) / (kTilesPerCore * cores);
  };

  const double ordinary_scan = upstream_split ? batch.ordinary_split_scan
      : double((int64_t(batch.max_kv) + kNaxKvTile - 1) / kNaxKvTile) * (1. + kNaxGuardOverhead);
  const double ordinary_cost =
      std::max(bulk(batch.ordinary.weighted_visits(heads, upstream_split), 1), ordinary_scan);
  const double threshold = (1. - kMinimumGain) * ordinary_cost;
  if (batch.grouped_scan >= threshold) return 1;
  const double work = batch.grouped.weighted_visits(heads);
  int best_width = 1;
  double best_cost = threshold;
  // Widths are ascending: keep the narrower pipeline on a tie.
  const auto consider = [&](int width) {
    const int64_t groups = batch.grouped.query_blocks * (heads / width);
    const double penalty = (double(width - 1) / 2.) * cores / groups;
    const double cost = std::max(batch.grouped_scan, bulk(work, width, penalty));
    if (cost < best_cost) {
      best_width = width;
      best_cost = cost;
    }
  };
  consider(2);
  if (ratio / 2 > 2) consider(ratio / 2);
  consider(ratio);
  return best_width;
}

}  // namespace vllm_metal::kernels
