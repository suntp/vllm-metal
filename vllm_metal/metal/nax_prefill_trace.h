// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct NaxKvPartitionTrace {
  int count = 1;
  int size_tokens = 0;
  size_t scratch_bytes = 0;
  bool extend_tail = false;
};

struct NaxPrefillDispatchEvent {
  const char* family;
  const char* dtype;
  int q, hq, hkv, d, page, numseq, gridx, gridy, gridz, threads, bq, heads_per_tg;
  int32_t q_stride, key_block_stride, key_head_stride;
  int64_t key_stride0, key_stride1, key_stride2;
  int key_page_tokens, sliding_window;
  float softcap;
  bool use_sinks;
  std::string function;
  bool split_full;
  int max_seq_len, q_block_offset, decode_rows, prefill_rows;
  NaxKvPartitionTrace kv;
};

struct NaxPrefillTraceResult {
  std::vector<NaxPrefillDispatchEvent> events;
  size_t capacity;
  uint64_t dropped;
  uint64_t append_ns;
};

// Process-wide append order. Start and take are called while encoding is idle.
template <size_t Capacity>
class NaxPrefillTrace {
 public:
  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset();
    enabled_.store(true, std::memory_order_relaxed);
  }

  template <typename MakeEvent>
  void append(MakeEvent make_event) {
    if (!enabled_.load(std::memory_order_relaxed)) return;
    const auto started = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_.load(std::memory_order_relaxed)) return;
    if (size_ < Capacity) {
      events_[size_] = make_event();
      ++size_;
    } else {
      ++dropped_;
    }
    // Includes the lock acquisition, metadata reads and append/drop accounting.
    append_ns_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
  }

  NaxPrefillTraceResult take() {
    std::lock_guard<std::mutex> lock(mutex_);
    enabled_.store(false, std::memory_order_relaxed);
    NaxPrefillTraceResult result{
        {events_.begin(), events_.begin() + size_}, Capacity, dropped_, append_ns_};
    reset();
    return result;
  }

 private:
  void reset() {
    size_ = 0;
    dropped_ = 0;
    append_ns_ = 0;
  }

  std::atomic<bool> enabled_{false};
  std::mutex mutex_;
  std::array<NaxPrefillDispatchEvent, Capacity> events_;
  size_t size_ = 0;
  uint64_t dropped_ = 0;
  uint64_t append_ns_ = 0;
};
