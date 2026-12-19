// SPDX-License-Identifier: Apache-2.0
// Copy short, random PLE lookups in parallel, including pages faulted from SSD.
#include <dispatch/dispatch.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <stdexcept>

namespace nb = nanobind;
namespace {
using Source =
    nb::ndarray<nb::numpy, const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Bitmap =
    nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Ids =
    nb::ndarray<nb::numpy, const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Column = std::tuple<Source, Bitmap, size_t>;
using Group = std::pair<int64_t, std::vector<Column>>;

struct RowCopy {
  const uint8_t* src;
  uint8_t* dst;
  size_t bytes;
  uint8_t* seen;
  size_t page_count;
};

struct Batch {
  std::vector<RowCopy> work;
  size_t workers;
  static void copy(void* data, size_t worker) {
    const auto& batch = *static_cast<const Batch*>(data);
    for (size_t i = worker; i < batch.work.size(); i += batch.workers) {
      const auto& item = batch.work[i];
      std::memcpy(item.dst, item.src, item.bytes);
    }
  }
};

class MappedReader {
  // NumPy owns each buffer export. The reader is released under the same
  // lock used by read() before the Python owner closes any mapping.
  const std::vector<Group> groups;
  const size_t page = getpagesize();

 public:
  explicit MappedReader(std::vector<Group> layout) : groups(std::move(layout)) {
    if (groups.empty() || groups.front().second.empty())
      throw std::invalid_argument("Empty PLE mapping");
    int64_t prev = -1;
    for (const auto& [start, columns] : groups) {
      if (start <= prev || columns.size() != groups.front().second.size())
        throw std::invalid_argument("Invalid PLE shard");
      prev = start;
      for (size_t i = 0; i < columns.size(); ++i) {
        const auto& [src, seen, offset] = columns[i];
        if (!src.size() ||
            src.shape(1) != std::get<0>(groups.front().second[i]).shape(1) ||
            src.shape(0) != std::get<0>(columns.front()).shape(0) ||
            offset > SIZE_MAX - src.size() ||
            (offset + src.size() - 1) / page >= seen.size())
          throw std::invalid_argument("Invalid PLE row layout");
      }
    }
  }

  nb::list read(const Ids& ids, size_t workers) const {
    const size_t count = ids.size();
    if (!workers || !count) throw std::invalid_argument("Empty PLE batch");
    nb::list result;
    auto outputs = allocate_columns(result, count);
    Batch batch{{}, std::min(count, workers)};
    prepare(batch, ids, outputs);
    {
      nb::gil_scoped_release release;
      dispatch_apply_f(batch.workers,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &batch,
                       Batch::copy);
    }
    // Only the calling thread marks pages. Different rows can share a page.
    for (const auto& item : batch.work) std::memset(item.seen, 1, item.page_count);
    return result;
  }

 private:
  std::vector<uint8_t*> allocate_columns(nb::list& result, size_t count) const {
    std::vector<uint8_t*> outputs;
    outputs.reserve(groups.front().second.size());
    for (const auto& col : groups.front().second) {
      const auto width = std::get<0>(col).shape(1);
      if (width > PY_SSIZE_T_MAX / count)
        throw std::overflow_error("PLE output too large");
      auto buf =
          nb::steal<nb::object>(PyByteArray_FromStringAndSize(nullptr, count * width));
      if (!buf.is_valid()) throw nb::python_error();
      outputs.push_back(reinterpret_cast<uint8_t*>(PyByteArray_AsString(buf.ptr())));
      result.append(buf);
    }
    return outputs;
  }

  // Validate the complete gather while the caller owns the GIL. A bad ID
  // must not start a partial copy or update the page bitmap.
  void prepare(Batch& batch, const Ids& ids,
               const std::vector<uint8_t*>& outputs) const {
    const size_t count = ids.size();
    const auto& columns = groups.front().second;
    if (count > batch.work.max_size() / columns.size())
      throw std::overflow_error("Too many PLE rows");
    batch.work.reserve(count * columns.size());
    for (size_t i = 0; i < count; ++i) {
      const int64_t id = ids(i);
      auto iter =
          std::upper_bound(groups.begin(), groups.end(), id,
                           [](int64_t row, const Group& g) { return row < g.first; });
      if (iter == groups.begin()) throw nb::index_error("n-gram row outside mmap table");
      const auto& [start, group] = *--iter;
      const size_t local = id - start;
      if (local >= std::get<0>(group.front()).shape(0))
        throw nb::index_error("n-gram row outside mmap table");
      for (size_t c = 0; c < group.size(); ++c) {
        const auto& [src, seen, offset] = group[c];
        const size_t width = src.shape(1);
        const size_t begin = offset + local * width;
        batch.work.push_back({src.data() + local * width, outputs[c] + i * width, width,
                              seen.data() + begin / page,
                              (begin + width - 1) / page - begin / page + 1});
      }
    }
  }
};
}  // namespace

void register_ple_reader(nb::module_& m) {
  nb::class_<MappedReader>(m, "MappedPLEReader")
      .def(nb::init<std::vector<Group>>())
      .def("read", &MappedReader::read);
}
