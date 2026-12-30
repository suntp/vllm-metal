// SPDX-License-Identifier: Apache-2.0
// Copy short, random PLE lookups in parallel, including pages faulted from SSD.
#include <dispatch/dispatch.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <memory>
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
  size_t page;

  char* page_start(const RowCopy& item) const {
    const auto address = reinterpret_cast<uintptr_t>(item.src);
    return reinterpret_cast<char*>(address - address % page);
  }

  bool cold() const {
    // Probe across the sorted gather, including previously touched pages that
    // may have been reclaimed while the server was idle.
    const size_t stride = std::max<size_t>(1, std::sqrt(work.size()));
    for (size_t i = 0; i < work.size(); i += stride) {
      char resident = 0;
      if (mincore(page_start(work[i]), page, &resident) != 0) return false;
      if (!(resident & MINCORE_INCORE)) return true;
    }
    return false;
  }

  template <bool Advise>
  static void copy(void* data, size_t worker) {
    const auto& batch = *static_cast<const Batch*>(data);
    // Bound in-flight advice to a page of descriptors per worker. Hints
    // are best effort. The regular load always supplies the actual bytes.
    const size_t window = std::max<size_t>(1, batch.page / sizeof(RowCopy));
    size_t next = worker;
    auto advise = [&] {
      const auto& item = batch.work[next];
      madvise(batch.page_start(item), item.page_count * batch.page, MADV_WILLNEED);
      next += batch.workers;
    };
    if constexpr (Advise) {
      for (size_t k = 0; k < window && next < batch.work.size(); ++k) advise();
    }
    for (size_t i = worker; i < batch.work.size(); i += batch.workers) {
      if constexpr (Advise) {
        if (next < batch.work.size()) advise();
      }
      const auto& item = batch.work[i];
      std::memcpy(item.dst, item.src, item.bytes);
    }
  }
};

// Pin the arrays and the mapping until the last copy has finished.
// The dispatch block only uses the plain C++ work descriptor.
class PendingRead {
  nb::object source;
  const pid_t creator = getpid();
  dispatch_group_t group = nullptr;

  static void copy(void* context) {
    auto& batch = *static_cast<Batch*>(context);
    dispatch_apply_f(batch.workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &batch, Batch::copy<false>);
  }

 public:
  nb::list buffers;
  Batch batch;

  PendingRead(nb::object owner, size_t workers, size_t page)
      : source(std::move(owner)), batch{{}, workers, page} {}
  PendingRead(const PendingRead&) = delete;
  PendingRead& operator=(const PendingRead&) = delete;

  void start() {
    group = dispatch_group_create();
    dispatch_group_async_f(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           &batch, copy);
  }

  ~PendingRead() {
    if (group && getpid() == creator) {
      dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
      dispatch_release(group);
    }
  }

  nb::list result() {
    if (getpid() != creator) throw std::runtime_error("Cannot inherit a pending PLE read");
    {
      nb::gil_scoped_release release;
      dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }
    // Concurrent callers can both pass the wait. Publish the page bits once
    // under the GIL, then drop all pointers before releasing the mapping.
    if (source.is_valid()) {
      for (const auto& item : batch.work) std::memset(item.seen, 1, item.page_count);
      batch.work.clear();
      source.reset();
    }
    return buffers;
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

  PendingRead* submit(const Ids& ids, size_t workers) const {
    if (!workers || !ids.size()) throw std::invalid_argument("Empty PLE batch");
    auto request = std::make_unique<PendingRead>(
        nb::cast(this, nb::rv_policy::reference), std::min(ids.size(), workers), page);
    auto outputs = allocate_columns(request->buffers, ids.size());
    prepare(request->batch, ids, outputs);
    request->start();
    return request.release();
  }

  nb::list read(const Ids& ids, size_t workers, bool initial) const {
    const size_t count = ids.size();
    if (!workers || !count) throw std::invalid_argument("Empty PLE batch");
    nb::list result;
    auto outputs = allocate_columns(result, count);
    Batch batch{{}, std::min(count, workers), page};
    prepare(batch, ids, outputs);
    {
      nb::gil_scoped_release release;
      const bool advise = initial && batch.cold();
      // A worker with outstanding hints already overlaps I/O with copying.
      // Leave the other half of the fault-handling budget for the driver.
      if (advise) batch.workers = (batch.workers + 1) / 2;
      dispatch_apply_f(batch.workers,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &batch,
                       advise ? Batch::copy<true> : Batch::copy<false>);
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
  nb::class_<PendingRead>(m, "PendingPLERead").def("result", &PendingRead::result);
  nb::class_<MappedReader>(m, "MappedPLEReader")
      .def(nb::init<std::vector<Group>>())
      .def("submit", &MappedReader::submit, nb::rv_policy::take_ownership)
      .def("read", [](const MappedReader& self, const Ids& ids, size_t workers) {
        return self.read(ids, workers, false);
      })
      .def("read_initial", [](const MappedReader& self, const Ids& ids, size_t workers) {
        return self.read(ids, workers, true);
      });
}
