// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ple {
namespace nb = nanobind;
template <class T>
using Flat =
    nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Read = Flat<const int64_t>;

// The single request has one root, followed by parent-before-child nodes.
// Once the walk reaches the root, continue through committed history.
inline void indices(const std::vector<int64_t> & tokens, const std::vector<int> & parents,
                    const std::vector<int64_t> & history, int64_t eos,
                    Read multipliers, Read sizes, Read offsets, Flat<int64_t> result) {
  const size_t rows = tokens.size(), order = multipliers.size();
  if (!rows || parents.size() + 1 != rows || order < 2 ||
      !sizes.size() || sizes.size() != offsets.size() || sizes.size() % (order - 1) ||
      result.size() / rows != sizes.size() || result.size() % rows)
    throw std::invalid_argument("Invalid PLE tree shape");
  const size_t heads = sizes.size() / (order - 1);
  for (size_t i = 0; i < sizes.size(); ++i)
    if (sizes(i) <= 0 || offsets(i) < 0 || offsets(i) > INT64_MAX - (sizes(i) - 1))
      throw std::invalid_argument("Invalid PLE hash range");
  for (size_t r = 0; r < parents.size(); ++r)
    if (parents[r] < 0 || size_t(parents[r]) > r)
      throw std::invalid_argument("Invalid PLE parent");
  for (size_t r = 0; r < rows; ++r) {
    uint64_t word = uint64_t(tokens[r]) * uint64_t(multipliers(0));
    size_t node = r, prior = history.size();
    bool closed = false;
    for (size_t j = 1; j < order; ++j) {
      int64_t t = eos;
      if (!closed) {
        if (node) {
          node = parents[node - 1];
          t = tokens[node];
        } else if (prior) {
          t = history[--prior];
        }
        closed = t == eos;
      }
      // Match NumPy two's-complement wrap and positive integer remainder.
      word ^= uint64_t(t) * uint64_t(multipliers(j));
      for (size_t h = 0; h < heads; ++h) {
        const size_t i = (j - 1) * heads + h;
        int64_t m = std::bit_cast<int64_t>(word) % sizes(i);
        result(r * sizes.size()+i) = offsets(i) + (m < 0 ? m + sizes(i) : m);
      }
    }
  }
}
}  // namespace ple
