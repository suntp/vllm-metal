// SPDX-License-Identifier: Apache-2.0
// Paged attention dispatch, cache writes, and TurboQuant encoding.
#include "ops_internal.h"

#include <unordered_map>
#include <cstdlib>
#include <limits>

// ---------------------------------------------------------------------------
// Library caching
// ---------------------------------------------------------------------------

std::atomic<PagedDispatch> g_last_dispatch{PagedDispatch::None};
std::atomic<int> g_last_gqa_partition{0};
std::atomic<int> g_last_gqa_requests{0};
std::atomic<bool> g_dispatch_diagnostics_enabled{false};
// NAX prefill pipeline of the most recent recorded NAX launch: 1 split,
// 0 original loop, -1 none (non-NAX dispatch or diagnostics off).
std::atomic<int> g_last_nax_split{-1};
std::atomic<int> g_last_nax_heads_per_tg{0};
std::atomic<int> g_last_packed_verify_partition{-1};
inline void record_paged_dispatch(PagedDispatch family, int gqa_partition = 0,
                                  int gqa_requests = 0, int nax_heads_per_tg = 0) {
  if (!g_dispatch_diagnostics_enabled.load(std::memory_order_relaxed)) return;
  g_last_dispatch.store(family, std::memory_order_relaxed);
  // Mixed wrappers record after the decode prefix. Preserve its actual
  // producer, including scalar fallback, independently of the suffix family.
  if (family != PagedDispatch::MixedNaxPrefillDecode &&
      family != PagedDispatch::MixedPrefillDecode &&
      family != PagedDispatch::MixedNaxGroupedSplitKv) {
    const int partition = family == PagedDispatch::NaxVerifySplitKv
        ? kernels::kPackedVerifyPartitionSize
        : family == PagedDispatch::NaxVerifyDirect ? 0 : -1;
    g_last_packed_verify_partition.store(partition, std::memory_order_relaxed);
  }
  if (family != PagedDispatch::NaxPrefill &&
      family != PagedDispatch::MixedNaxPrefillDecode)
    g_last_nax_split.store(-1, std::memory_order_relaxed);
  g_last_gqa_partition.store(gqa_partition, std::memory_order_relaxed);
  g_last_gqa_requests.store(gqa_requests, std::memory_order_relaxed);
  // The mixed wrapper records its family after NAX records the executed width.
  if (family != PagedDispatch::MixedNaxPrefillDecode)
    g_last_nax_heads_per_tg.store(nax_heads_per_tg, std::memory_order_relaxed);
}

static NaxPrefillTrace<8192> g_nax_prefill_trace;

void start_nax_prefill_dispatch_trace() {
  g_nax_prefill_trace.start();
}

NaxPrefillTraceResult take_nax_prefill_dispatch_trace() {
  return g_nax_prefill_trace.take();
}

// Window mode for spec-decode verification (per-token kernel): query rows
// per threadgroup (2 = the measured register/occupancy sweet spot on Apple
// GPUs; larger windows become several sub-window threadgroups).
// Single-sourced from vllm_metal/metal/constants.py via
// -DVLLM_METAL_PA_WINDOW_ROWS; the shader consumes the same define as
// PA_WINDOW_ROWS, so host and kernel cannot drift.
#ifndef VLLM_METAL_PA_WINDOW_ROWS
#define VLLM_METAL_PA_WINDOW_ROWS 2
#endif
constexpr int kWindowRows = VLLM_METAL_PA_WINDOW_ROWS;

// Largest head size window mode serves: per-thread register state scales
// with kWindowRows * ceil(head_size / 32), and 512 collapses occupancy.
// Single-sourced from constants.py; prepare_unified keeps wider-head models
// on the expanded per-token layout, and the binding rejects wider hints.
#ifndef VLLM_METAL_PA_WINDOW_MAX_HEAD
#define VLLM_METAL_PA_WINDOW_MAX_HEAD 256
#endif
constexpr int kWindowMaxHeadSize = VLLM_METAL_PA_WINDOW_MAX_HEAD;

// ---------------------------------------------------------------------------
// Split-KV (flash-decoding) decode gate
// ---------------------------------------------------------------------------
// Decode runs one threadgroup per (q-head, query-token).  At low concurrency
// with a long context the base grid (num_q_heads * num_decode_tokens) leaves
// GPU cores idle while each threadgroup serially crawls the whole KV.  The
// (already-compiled) paged_attention_v2 split path partitions the KV across
// grid.z + a reduce pass to manufacture the missing parallelism.  Engages only
// when the base grid underfills the GPU, so saturated high-concurrency serving
// is untouched.


bool gqa_decode_geometry_supported(int num_heads, int num_kv_heads,
                                           int head_size, int block_size) {
  return std::any_of(
      kGqaDecodeGeometries.begin(), kGqaDecodeGeometries.end(),
      [=](const auto& geometry) {
        return geometry.num_heads == num_heads &&
            geometry.num_kv_heads == num_kv_heads &&
            geometry.head_size == head_size && geometry.block_size == block_size;
      });
}

std::string gqa_decode_kernel_name(
    const std::string& dtype, int head_size, int block_size, int partition_size) {
  return "paged_attention_gqa_decode_" + dtype + "_hs" + std::to_string(head_size)
      + "_bs" + std::to_string(block_size) + "_ps" + std::to_string(partition_size);
}

std::string gqa_decode_tq_kernel_name(
    const std::string& dtype, const std::string& k_cache_dtype, int head_size,
    int block_size, int partition_size) {
  return "paged_attention_gqa_decode_tq_" + dtype + "_cache_" + k_cache_dtype
      + "_hs" + std::to_string(head_size) + "_bs" + std::to_string(block_size)
      + "_ps" + std::to_string(partition_size);
}

static bool paged_reduce_memory_fits(
    size_t dynamic_bytes, size_t static_bytes, size_t capacity) {
  return dynamic_bytes <= capacity && static_bytes <= capacity - dynamic_bytes;
}

static bool gqa_scratch_fits(
    int requests, int heads, int64_t partitions, int head_size, size_t item_size,
    const std::vector<int64_t>* offsets = nullptr,
    size_t budget_bytes = kGqaMaxScratchBytes) {
  const size_t bytes_per_partition = head_size * item_size + 2 * sizeof(float);
  const size_t offset_bytes = offsets ? offsets->size() * sizeof(int64_t) : 0;
  if (offset_bytes >= budget_bytes) return false;
  size_t remaining = (budget_bytes - offset_bytes) / bytes_per_partition;
  const int64_t slots = offsets ? offsets->back() : int64_t(requests) * partitions;
  // Divide the budget instead of multiplying potentially large dimensions.
  for (int64_t count : {int64_t(heads), slots}) {
    if (count <= 0 || static_cast<uint64_t>(count) > remaining) return false;
    remaining /= static_cast<size_t>(count);
  }
  return true;
}

static const std::vector<int64_t>* gqa_compact_offsets(
    const GqaDecodeLengthPlan& plan, int64_t max_partitions) {
  if (!plan.partition_offsets) return nullptr;
  const auto& offsets = *plan.partition_offsets;
  // Keep the existing layout when every row fills the dispatch stride.
  return offsets.back() < int64_t(plan.num_requests) * max_partitions
      ? &offsets : nullptr;
}

int gqa_decode_plan_for_lengths(
    int num_heads, int num_kv_heads, int head_size,
    const GqaDecodeLengthPlan& plan, int gpu_cores, int block_size,
    int max_seq_len) {
  // This table is the calibrated default scope, not a claim that every
  // unlisted geometry is mathematically unsupported by the kernel.
  if (!gqa_decode_geometry_supported(
          num_heads, num_kv_heads, head_size, block_size)) return 0;
  // Performance admission: a work budget of complete partitions per GPU core.
  if (gpu_cores <= 0 || plan.num_requests == 0 ||
      plan.full_partitions * num_heads < kGqaSimdGroupsPerCore * gpu_cores) return 0;
  const int64_t length = std::max(max_seq_len, plan.max_length);
  const int64_t partitions = (length + kGqaPartitionSize - 1) / kGqaPartitionSize;
  // Every admitted GQA dtype stores a two-byte partial output.
  return gqa_scratch_fits(plan.num_requests, num_heads, partitions, head_size, 2,
                         gqa_compact_offsets(plan, partitions))
      ? kGqaPartitionSize : 0;
}

// Load a precompiled .metallib instead of compiling its source. Uses MLX's
// get_library(name, path) overload, which loads the library at `path` and
// caches it under `name`; a later dispatch's get_library(name) (no path) then
// returns this cached library. One generic loader for every shader library —
// the cache-key name is passed in, so there is no per-library variant.
void init_library_path(const std::string& name, const std::string& path) {
  auto& d = metal::device(Device::gpu);
  d.get_library(name, path);
}

// ---------------------------------------------------------------------------
// NAX (M5 tensor-unit) prefill kernel support
// ---------------------------------------------------------------------------

bool nax_lib_ready_ = false;   // a NAX library was registered
bool nax_enabled_ = true;      // test / A-B switch
// Read once at load; changing the switch requires a new worker.
static const bool nax_gqa_prefill_enabled_ = []() {
  const char* value = std::getenv("VLLM_METAL_NAX_GQA_PREFILL");
  return value == nullptr || std::string(value) == "1";
}();

void init_nax_library_path(const std::string& path) {
  init_library_path("paged_attention_nax_kern", path);
  nax_lib_ready_ = true;
}

// Match the instantiated NAX shapes; other shapes retain the tiled path.
static bool nax_eligible(
    Dtype dtype, int head_size, int block_size, bool lib_ready, bool enabled) {
  return lib_ready && enabled &&
      (dtype == float16 || dtype == bfloat16) &&
      (head_size == 64 || head_size == 96 || head_size == 128 ||
       head_size == 256 || head_size == 512) &&
      (block_size == 8 || block_size == 16 || block_size == 32);
}

// ---------------------------------------------------------------------------
// Helper: dtype → Metal type string
// ---------------------------------------------------------------------------

std::string dtype_to_metal(Dtype dt) {
  switch (dt) {
    case float16:   return "half";
    case bfloat16:  return "bfloat16_t";
    case float32:   return "float";
    case int8:      return "char";
    case uint8:     return "uchar";
    default:
      throw std::runtime_error(
          "Unsupported dtype for paged attention kernel");
  }
}

static bool supports_turboquant_head_size(int head_size) {
  return head_size == 64 || head_size == 128 || head_size == 256 || head_size == 512;
}

static bool is_byte_kv_dtype(Dtype dtype) {
  return dtype == int8 || dtype == uint8;
}

static int get_bits(const std::string& quant_type) {
  static const std::unordered_map<std::string, int> BITS = {
      {"q8_0", 8}, {"int8", 8}, {"uint8", 8},
      {"q5_0", 5},
      {"q4_0", 4}, {"int4", 4}, {"uint4", 4},
      {"int2", 2}, {"uint2", 2},
  };
  auto it = BITS.find(quant_type);
  if (it == BITS.end()) {
    throw std::runtime_error("Unknown quant_type: " + quant_type);
  }
  return it->second;
}

// ---------------------------------------------------------------------------
// paged_attention_v2_online — dispatch helper (used by PagedAttentionPrimitive)
// ---------------------------------------------------------------------------

// Both GQA and the established kernels address translated subpages this way.
static void bind_paged_attn_strides(
    metal::CommandEncoder& enc, const array& query,
    const array& key_cache, int block_size) {
  int32_t q_stride = static_cast<int32_t>(query.shape(1) * query.shape(2));
  int32_t kv_block_stride = static_cast<int32_t>(key_cache.strides()[0]);
  if (static_cast<int>(key_cache.shape(1)) > block_size) {
    kv_block_stride = static_cast<int32_t>(block_size * key_cache.strides()[1]);
  }
  int32_t kv_head_stride = static_cast<int32_t>(key_cache.strides()[2]);
  enc.set_bytes(q_stride, 15);
  enc.set_bytes(kv_block_stride, 16);
  enc.set_bytes(kv_head_stride, 17);
}

// Shared buffer binding for paged attention kernels (slots 2-21).
static void bind_paged_attn_buffers(
    metal::CommandEncoder& enc,
    array& out, const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q, int num_seqs,
    int block_size, int sliding_window) {
  enc.set_output_array(out, 2);
  enc.set_input_array(query,        3);
  enc.set_input_array(key_cache,    4);
  enc.set_input_array(value_cache,  5);

  int32_t nkv = static_cast<int32_t>(num_kv_heads);
  enc.set_bytes(nkv,   8);
  // Slot 9 (scale) is set by the caller — varies per dispatch path.
  enc.set_bytes(softcap, 10);

  enc.set_input_array(block_tables, 11);
  enc.set_input_array(seq_lens,     12);

  int32_t max_blocks_i = static_cast<int32_t>(block_tables.shape(1));
  enc.set_bytes(max_blocks_i, 13);

  bind_paged_attn_strides(enc, query, key_cache, block_size);

  enc.set_input_array(cu_seqlens_q, 19);
  // Prefix grids index the first num_seqs segments of the shared table.
  int32_t num_seqs_i = static_cast<int32_t>(num_seqs);
  enc.set_bytes(num_seqs_i, 20);
  int32_t sliding_window_i = static_cast<int32_t>(sliding_window);
  enc.set_bytes(sliding_window_i, 21);
}

struct NaxAttentionPlan {
  std::string base_kname;
  std::string hash_name;
  bool use_sinks;
  bool split_full;
  int q_blocks;
  int num_threads;
  int value_slices;
};

static NaxAttentionPlan make_nax_attention_plan(
    Dtype dtype, int total_q_tokens, int head_size, int num_seqs,
    int block_size, int q_block_offset, bool use_sinks, bool split_full,
    kernels::NaxConfig cfg) {
  const int total_q_blocks =
      kernels::prefill_q_block_bound(total_q_tokens, num_seqs, cfg.BQ);
  if (q_block_offset < 0 || q_block_offset > total_q_blocks) {
    throw std::invalid_argument(
        "dispatch_paged_attention_nax: q_block_offset (" +
        std::to_string(q_block_offset) + ") out of range for total_q_blocks "
        "(" + std::to_string(total_q_blocks) + ")");
  }

  std::string base_kname =
      kernels::nax_name(dtype_to_metal(dtype), head_size, block_size, cfg);
  split_full = split_full && cfg.HEADS_PER_TG == 1;
  const int value_slices = head_size == 512 && split_full ? 2 : 1;
  if (value_slices > 1) base_kname += "_v256";
  std::string hash_name = base_kname + "_sk" + (use_sinks ? "1" : "0")
                          + "_sf" + (split_full ? "1" : "0");
  return {std::move(base_kname), std::move(hash_name), use_sinks, split_full,
          total_q_blocks - q_block_offset, cfg.NUM_THREADS, value_slices};
}

struct NaxAttentionPipeline {
  kernels::NaxConfig config;
  NaxAttentionPlan plan;
  MTL::ComputePipelineState* kernel;
};

static void record_nax_prefill_dispatch(
    const array& query, const array& key_cache, int num_kv_heads, int block_size,
    int num_seqs, int sliding_window, float softcap, int max_seq_len,
    int q_block_offset, int decode_rows, PagedDispatch family,
    const NaxAttentionPipeline& pipeline, NaxKvPartitionTrace kv = {}) {
  g_nax_prefill_trace.append([&] {
    const auto& cfg = pipeline.config;
    const auto& plan = pipeline.plan;
    const int q = static_cast<int>(query.shape(0));
    const int hq = static_cast<int>(query.shape(1));
    const int dim = static_cast<int>(query.shape(2));
    const int page_tokens = static_cast<int>(key_cache.shape(1));
    const auto& strides = key_cache.strides();
    const auto block_stride = page_tokens > block_size
        ? block_size * strides[1] : strides[0];
    const int gridz = kv.count > 1 ? kv.count : plan.value_slices;
    return NaxPrefillDispatchEvent{
        paged_dispatch_name(family), query.dtype() == bfloat16 ? "bfloat16" : "float16",
        q, hq, num_kv_heads, dim, block_size, num_seqs,
        hq / cfg.HEADS_PER_TG, plan.q_blocks, gridz, plan.num_threads, cfg.BQ,
        cfg.HEADS_PER_TG, hq * dim, static_cast<int32_t>(block_stride),
        static_cast<int32_t>(strides[2]), static_cast<int64_t>(strides[0]),
        static_cast<int64_t>(strides[1]), static_cast<int64_t>(strides[2]),
        page_tokens, sliding_window, softcap, plan.use_sinks, plan.base_kname,
        plan.split_full, max_seq_len, q_block_offset, decode_rows, q - decode_rows, kv};
  });
}

static int eligible_grouped_nax_ratio(
    const array& query, const array& key_cache, const array& value_cache,
    int num_kv_heads, int block_size, kernels::NaxSequence sequence,
    int sliding_window, float softcap, bool use_sinks, int cores) {
  if (nax_gqa_prefill_enabled_ && query.dtype() == bfloat16 &&
      sliding_window < 0 && softcap <= 0.0f && !use_sinks) {
    return kernels::grouped_nax_ratio({
        static_cast<int>(query.shape(1)), num_kv_heads, static_cast<int>(query.shape(2)),
        static_cast<int>(value_cache.shape(3)),
        block_size, static_cast<int>(key_cache.shape(1)),
        key_cache.strides()[2], key_cache.strides()[1]}, sequence, cores);
  }
  return 0;
}

static NaxAttentionPipeline load_nax_attention_pipeline(
    metal::Device& d, Dtype dtype, int total_q_tokens, int head_size,
    int num_seqs, int block_size, int q_block_offset, bool use_sinks,
    bool split_full, kernels::NaxConfig cfg, bool partitioned = false,
    bool extend_tail = false) {
  auto make_plan = [&](kernels::NaxConfig config) {
    return make_nax_attention_plan(
        dtype, total_q_tokens, head_size, num_seqs,
        block_size, q_block_offset, use_sinks, split_full, config);
  };
  auto plan = make_plan(cfg);
  auto* lib = d.get_library("paged_attention_nax_kern");
  auto load_kernel = [&]() {
    if (cfg.HEADS_PER_TG > 1) {
      const std::string name = plan.hash_name + (partitioned ? "_kvp" : "")
          + (extend_tail ? "_extend_tail" : "");
      return d.get_kernel(
          plan.base_kname, lib, name,
          {{&plan.use_sinks, MTL::DataType::DataTypeBool, NS::UInteger(40)},
           {&partitioned, MTL::DataType::DataTypeBool, NS::UInteger(43)},
           {&extend_tail, MTL::DataType::DataTypeBool, NS::UInteger(44)}});
    }
    return d.get_kernel(
        plan.base_kname, lib, plan.hash_name,
        {{&plan.use_sinks, MTL::DataType::DataTypeBool, NS::UInteger(40)},
         {&plan.split_full, MTL::DataType::DataTypeBool, NS::UInteger(41)}});
  };
  auto* kernel = load_kernel();
  const auto supported_cfg = kernels::nax_config_for_pipeline(
      cfg, kernel->maxTotalThreadsPerThreadgroup());
  if (supported_cfg.HEADS_PER_TG != cfg.HEADS_PER_TG) {
    if (partitioned)
      return {supported_cfg, std::move(plan), nullptr};
    cfg = supported_cfg;
    plan = make_plan(cfg);
    kernel = load_kernel();
  }
  return {cfg, std::move(plan), kernel};
}

// Same buffer ABI as the tiled kernel, with no threadgroup memory.
// q_block_offset skips leading q-blocks exactly as in the tiled dispatch.
static void dispatch_paged_attention_nax(
    array& out, const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window, int q_block_offset,
    Stream s, const array* sinks, bool split_full,
    int decode_rows, const NaxAttentionPipeline* cached_pipeline = nullptr) {
  auto& d = metal::device(s.device);

  int total_q_tokens = static_cast<int>(query.shape(0));
  int head_size  = static_cast<int>(query.shape(2));
  int num_seqs   = static_cast<int>(cu_seqlens_q.shape(0)) - 1;
  int num_heads = static_cast<int>(query.shape(1));
  std::optional<NaxAttentionPipeline> loaded;
  if (cached_pipeline == nullptr) {
    const int cores = detected_gpu_core_count();
    // The host KV bound can be loose. Shaders use the actual sequence lengths.
    const kernels::NaxSequence sequence{total_q_tokens, max_seq_len};
    const int ratio = num_seqs == 1 && q_block_offset == 0
        ? eligible_grouped_nax_ratio(query, key_cache, value_cache, num_kv_heads,
              block_size, sequence, sliding_window, softcap, sinks != nullptr, cores)
        : 0;
    const auto cfg = kernels::select_nax_config(sequence, num_heads, ratio, split_full, cores);
    loaded.emplace(load_nax_attention_pipeline(
        d, query.dtype(), total_q_tokens, head_size, num_seqs, block_size,
        q_block_offset, sinks != nullptr, split_full, cfg));
    cached_pipeline = &*loaded;
  }
  const auto& cfg = cached_pipeline->config;
  const auto& plan = cached_pipeline->plan;
  auto* kernel = cached_pipeline->kernel;
  if (cfg.HEADS_PER_TG > 1) {
    record_paged_dispatch(nax_prefill_dispatch_family(cfg), 0, 0, cfg.HEADS_PER_TG);
  } else if (g_dispatch_diagnostics_enabled.load(std::memory_order_relaxed)) {
    g_last_nax_split.store(plan.split_full ? 1 : 0, std::memory_order_relaxed);
    g_last_nax_heads_per_tg.store(cfg.HEADS_PER_TG, std::memory_order_relaxed);
  }

  auto& enc = kv_cache_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);

  bind_paged_attn_buffers(enc, out, query, key_cache, value_cache,
                          num_kv_heads, softcap, block_tables, seq_lens,
                          cu_seqlens_q, num_seqs, block_size, sliding_window);
  enc.set_bytes(scale, 9);
  enc.set_bytes(q_block_offset, 30);
  if (plan.use_sinks) {
    enc.set_input_array(*sinks, 18);
  }

  enc.dispatch_threadgroups(
      MTL::Size::Make(num_heads / cfg.HEADS_PER_TG, plan.q_blocks, plan.value_slices),
      MTL::Size::Make(plan.num_threads, 1, 1));
  record_nax_prefill_dispatch(
      query, key_cache, num_kv_heads, block_size, num_seqs, sliding_window,
      softcap, max_seq_len, q_block_offset, decode_rows,
      nax_prefill_dispatch_family(cfg), *cached_pipeline);
}

struct TiledAttentionPlan {
  std::string base_kname;
  std::string hash_name;
  bool use_sinks;
  bool use_mm_prefix;
  int q_blocks;
  int num_threads;
  size_t shmem;
};

static TiledAttentionPlan make_tiled_attention_plan(
    Dtype dtype, int total_q_tokens, int head_size, int num_seqs,
    int block_size, int q_block_offset, kernels::TileConfig cfg,
    int t_size, bool use_sinks, bool use_mm_prefix) {
  const int total_q_blocks =
      kernels::prefill_q_block_bound(total_q_tokens, num_seqs, cfg.BQ);
  if (q_block_offset < 0 || q_block_offset > total_q_blocks) {
    throw std::invalid_argument(
        "dispatch_paged_attention_tiled: q_block_offset (" +
        std::to_string(q_block_offset) + ") out of range for total_q_blocks "
        "(" + std::to_string(total_q_blocks) + ")");
  }

  auto dt = dtype_to_metal(dtype);
  std::string base_kname = kernels::tiled_name(dt, head_size, block_size, cfg);
  std::string hash_name = base_kname + "_sk" + (use_sinks ? "1" : "0")
                          + "_mp" + (use_mm_prefix ? "1" : "0");
  return {std::move(base_kname), std::move(hash_name), use_sinks, use_mm_prefix,
          total_q_blocks - q_block_offset, cfg.NUM_THREADS,
          kernels::tiled_shared_bytes(cfg, head_size, t_size)};
}

static void dispatch_paged_attention_tiled(
    array& out, const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window, int q_block_offset,
    kernels::TileConfig cfg, Stream s, const array* sinks,
    const array* mm_prefix_ranges) {
  auto& d = metal::device(s.device);

  int total_q_tokens = static_cast<int>(query.shape(0));
  int head_size  = static_cast<int>(query.shape(2));
  int num_seqs   = static_cast<int>(cu_seqlens_q.shape(0)) - 1;
  auto plan = make_tiled_attention_plan(
      query.dtype(), total_q_tokens, head_size, num_seqs,
      block_size, q_block_offset, cfg, static_cast<int>(query.itemsize()),
      sinks != nullptr, mm_prefix_ranges != nullptr);

  auto* lib = d.get_library("paged_attention_v2_kern");
  // Both constants are set on every dispatch: a function that references an
  // unset function constant fails pipeline creation.  MLX caches pipelines
  // by hash_name, so each constant combination needs its own suffix.
  auto* kernel = d.get_kernel(
      plan.base_kname, lib, plan.hash_name,
      {{&plan.use_sinks, MTL::DataType::DataTypeBool, NS::UInteger(40)},
       {&plan.use_mm_prefix, MTL::DataType::DataTypeBool, NS::UInteger(120)}});

  int num_heads = static_cast<int>(query.shape(1));
  auto& enc = kv_cache_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_threadgroup_memory_length(plan.shmem, 0);

  bind_paged_attn_buffers(enc, out, query, key_cache, value_cache,
                          num_kv_heads, softcap, block_tables, seq_lens,
                          cu_seqlens_q, num_seqs, block_size, sliding_window);
  enc.set_bytes(scale, 9);
  enc.set_bytes(q_block_offset, 30);
  if (plan.use_sinks) {
    enc.set_input_array(*sinks, 18);
  }
  // Slot 22 is bound here, not in bind_paged_attn_buffers: that helper is
  // shared with the per-token kernel, where slot 22 is TurboQuant's k_codes.
  if (plan.use_mm_prefix) {
    enc.set_input_array(*mm_prefix_ranges, 22);
  }

  enc.dispatch_threadgroups(
      MTL::Size::Make(num_heads, plan.q_blocks, 1),
      MTL::Size::Make(plan.num_threads, 1, 1));
}

// ---------------------------------------------------------------------------
// Shared pass-2 for the split-KV decode paths: merge per-partition partials
// into `out` (log-sum-exp combine).  Partials must follow the ps512 contract:
// log2-space (max, exp-sum) stats plus epsilon-normalised partial outputs in
// tmp_out[token, head, partition, :].
static MTL::ComputePipelineState* paged_attention_v2_reduce_kernel(
    metal::Device& d, const std::string& dt, int head_size,
    int partition_size, bool use_sinks, bool use_tq_fc, bool compact = false,
    bool windowed = false, bool offset_rows = false, bool grouped_span = false) {
  // Grouped producers pass the span as a scalar, so every tile-aligned span
  // shares one reducer pipeline.
  auto rname = kernels::paged_reduce_kernel_name(
      dt, head_size, grouped_span ? kPartitionSize : partition_size);
  // The reduce kernel reads sinks (40), TurboQuant (50), compact scratch
  // (130) and the windowed GQA producer's visible window (150); other function
  // constants are inert for it. TurboQuant batches take this
  // path (use_tq_fc varies: the TQ reduce applies the deferred inverse FWHT),
  // and sinks are folded here rather than in the partitioned kernel so the
  // sink logit is counted once globally.  The cache key MUST encode every
  // constant the pipeline is specialized on — otherwise the first compile
  // wins and a later caller with different constants silently reuses the
  // wrong pipeline.
  std::string rhash = rname + "_v2reduce"
      + "_tq" + (use_tq_fc ? "1" : "0")
      + "_sk" + (use_sinks ? "1" : "0")
      + "_compact" + (compact ? "1" : "0")
      + "_vw" + (windowed ? "1" : "0")
      + "_qo" + (offset_rows ? "1" : "0")
      + (grouped_span ? "_grouped_span" : "");
  auto* lib = d.get_library("paged_attention_v2_kern");
  return d.get_kernel(
      rname, lib, rhash,
      {{&use_sinks, MTL::DataType::DataTypeBool, NS::UInteger(40)},
       {&use_tq_fc, MTL::DataType::DataTypeBool, NS::UInteger(50)},
       {&compact, MTL::DataType::DataTypeBool, NS::UInteger(130)},
       {&windowed, MTL::DataType::DataTypeBool, NS::UInteger(150)},
       {&offset_rows, MTL::DataType::DataTypeBool, NS::UInteger(151)},
       {&grouped_span, MTL::DataType::DataTypeBool, NS::UInteger(152)}});
}

static void dispatch_paged_attention_v2_reduce(
    metal::Device& d, metal::CommandEncoder& enc, array& out,
    const array& exp_sums, const array& max_logits, const array& tmp_out,
    const array& seq_lens, const array& cu_seqlens_q, int num_seqs,
    int total_q_tokens, int num_heads, int head_size, int max_num_partitions,
    const std::string& dt, bool use_sinks, const array* sinks,
    bool use_tq_fc, int partition_size = kPartitionSize,
    MTL::ComputePipelineState* rkernel = nullptr,
    const array* partition_offsets = nullptr, int visible_window = -1,
    int q_row_offset = 0, bool grouped_span = false) {
  if (rkernel == nullptr) {
    rkernel = paged_attention_v2_reduce_kernel(
        d, dt, head_size, partition_size, use_sinks, use_tq_fc,
        partition_offsets != nullptr, visible_window > 0, q_row_offset > 0, grouped_span);
  }
  const size_t reduce_shmem = kernels::paged_reduce_threadgroup_bytes(max_num_partitions);
  const size_t capacity = d.mtl_device()->maxThreadgroupMemoryLength();
  if (!paged_reduce_memory_fits(
          reduce_shmem, rkernel->staticThreadgroupMemoryLength(), capacity)) {
    throw std::invalid_argument(
        "paged attention reduction exceeds the device threadgroup memory limit");
  }
  enc.set_compute_pipeline_state(rkernel);
  enc.set_threadgroup_memory_length(reduce_shmem, 0);
  enc.set_output_array(out, 0);
  enc.set_input_array(exp_sums, 1);
  enc.set_input_array(max_logits, 2);
  enc.set_input_array(tmp_out, 3);
  enc.set_input_array(seq_lens, 4);
  int32_t max_num_partitions_i = static_cast<int32_t>(max_num_partitions);
  enc.set_bytes(max_num_partitions_i, 5);
  if (use_sinks) {
    enc.set_input_array(*sinks, 6);
  }
  enc.set_input_array(cu_seqlens_q, 7);
  int32_t num_seqs_i = static_cast<int32_t>(num_seqs);
  enc.set_bytes(num_seqs_i, 8);
  if (partition_offsets != nullptr) enc.set_input_array(*partition_offsets, 9);
  if (visible_window > 0) {
    int32_t visible_window_i = static_cast<int32_t>(visible_window);
    enc.set_bytes(visible_window_i, 10);
  }
  if (q_row_offset > 0) enc.set_bytes(q_row_offset, 11);
  if (grouped_span) enc.set_bytes(partition_size, 12);
  enc.dispatch_threadgroups(
      MTL::Size::Make(num_heads, total_q_tokens - q_row_offset, 1),
      MTL::Size::Make(256, 1, 1));
}

struct PagedAttentionMetadata {
  GqaDecodeLengthPlan gqa_length_plan;
  Dtype query_dtype;
  Dtype key_dtype;
  Dtype value_dtype;
  int query_tokens;
  int query_sequences;
  int head_size;
  int num_heads;
  int num_kv_heads;
  int block_size;
  int max_seq_len;
  int sliding_window;
  int window_seqlen_q;
  size_t item_size;
  float scale;
  float softcap;
  bool use_turboquant;
  int k_bits;
  int v_bits;
  bool use_mm_prefix;
  bool use_sinks;
  bool nax_ready;
  bool nax_enabled;
  int num_decode_requests;
  int num_decode_tokens;
  int max_decode_context_len;
  int decode_only_rows;
  bool gqa_disabled;
  bool force_gqa;
  int nax_split_hint;
  int nax_prefill_split_hint;
  int nax_max_prefill_kv;
  int packed_verify_partition;
};

static bool gqa_decode_metadata_eligible(
    const PagedAttentionMetadata& m, int total_q_tokens, int num_seqs,
    bool has_prefill) {
  // Ordinary decode has exactly one query row per request. Scheduler counts
  // distinguish it from expanded verification and one-token prefill segments.
  // A mixed batch's decode prefix qualifies only with its own length plan.
  const bool gqa_decode_rows =
      total_q_tokens == num_seqs &&
      ((num_seqs == 1 &&
        (m.num_decode_requests == -1 || m.num_decode_requests == 1)) ||
       (num_seqs > 1 && m.num_decode_requests == num_seqs &&
        m.num_decode_tokens == num_seqs));
  const bool gqa_turboquant = m.use_turboquant
      && (m.key_dtype == int8 || m.key_dtype == uint8)
      && m.value_dtype == uint8;
  const bool gqa_cache_dtypes = m.use_turboquant
      ? gqa_turboquant
      : m.query_dtype == m.key_dtype && m.query_dtype == m.value_dtype;
  // The windowed producer is reachable only through the forced test hook
  // until default routing admits sliding layers (#1272).
  const bool gqa_window = m.sliding_window < 0
      || (m.sliding_window > 0 && m.force_gqa && !m.use_turboquant);
  return !has_prefill && m.window_seqlen_q <= 1 && gqa_decode_rows
      && (m.query_dtype == float16 || m.query_dtype == bfloat16)
      && gqa_cache_dtypes && m.softcap <= 0.f && !m.use_sinks && gqa_window;
}

// The single routing point selects execution paths from CPU metadata and lazy providers.
enum class PagedAttentionRoute {
  MixedNaxSplit, MixedNaxUnsplit, MixedTiled,
  NaxSplit, NaxUnsplit, Tiled,
  GqaDecode, PerToken, SplitKv, Window, WindowSplitKv
};

struct PagedAttentionPlan {
  PagedAttentionRoute route = PagedAttentionRoute::PerToken;
  PagedAttentionRoute fallback = PagedAttentionRoute::PerToken;
  int total_q_tokens = 0;
  int num_seqs = 0;
  std::optional<kernels::TileConfig> tile_config;
  bool window_batch = false;
  int window_q = 0;
  int grid_y = 0;
  int max_num_partitions = 0;
  bool partition = false;
  int gqa_partition_size = 0;
  int64_t gqa_partitions = 0;
  // The window the GQA producer tiles and its reducer counts; -1 for none.
  int gqa_window = -1;
  const std::vector<int64_t>* offsets = nullptr;
  bool compact = false;
};

template <typename PrepareDecode, typename PrepareEncoder,
          typename GetGpuCores, typename GetDetectedGpuCores>
static PagedAttentionPlan select_paged_attention_route(
    const PagedAttentionMetadata& metadata,
    PrepareDecode prepare_decode, PrepareEncoder prepare_encoder,
    GetGpuCores get_gpu_cores, GetDetectedGpuCores get_detected_gpu_cores) {
  const auto& m = metadata;

  // Tiled kernel for prefill batches, matching vLLM Triton's 2D/3D dispatch
  // split.  Pure-decode batches (every sequence has exactly 1 query token)
  // use the original per-token kernel.
  // The mixed prefix shares the batch tables. Its leading D segments
  // cover num_decode_tokens rows, possibly several per request.
  int total_q_tokens = m.decode_only_rows > 0
      ? m.decode_only_rows : m.query_tokens;
  int num_seqs = m.decode_only_rows > 0
      ? m.num_decode_requests : m.query_sequences;
  const bool has_prefill = total_q_tokens > num_seqs;
  const bool packed_prefix = m.packed_verify_partition >= 0 && m.window_seqlen_q > 1
      && m.num_decode_requests > 0 && m.num_decode_requests < num_seqs;
  bool dtype_ok = m.query_dtype != float32
               && m.query_dtype == m.key_dtype;

  // Spec-decode verification windows: a multi-token batch whose segments
  // are all verification windows runs the per-token kernel in window mode
  // (kWindowRows-row sub-window threadgroups share every KV read), keeping
  // split-KV eligibility.  The tiled kernel is wrong for this shape: its
  // BQ-row MMA tiles waste ~80% of their compute on a K+1 window and it has
  // no KV-length parallelism.  head_size <= kWindowMaxHeadSize holds for
  // every constructed primitive (the binding rejects wider hints), so a
  // verify batch here always takes window mode, never the tiled fallback.
  // Only the nested prefix plan runs in window mode. Its sequence count
  // equals num_decode_requests, so it cannot recursively split the batch.
  const bool window_batch = has_prefill && !packed_prefix &&
      m.window_seqlen_q > 1 && m.head_size <= kWindowMaxHeadSize;

  const bool use_nax = has_prefill && !window_batch && !m.use_turboquant
      && dtype_ok && !m.use_mm_prefix
      && nax_eligible(m.query_dtype, m.head_size, m.block_size, m.nax_ready, m.nax_enabled);
  const auto tile_config = has_prefill && !window_batch && !m.use_turboquant
      && dtype_ok ? kernels::select_tile_config(m.head_size) : std::nullopt;

  // Separate ordinary decode or an explicitly admitted verification prefix.
  const bool split_mixed_batch = m.num_decode_requests > 0
      && m.num_decode_requests < num_seqs
      && (m.num_decode_tokens == m.num_decode_requests || packed_prefix)
      && (use_nax || tile_config.has_value());
  PagedAttentionPlan plan;
  plan.total_q_tokens = total_q_tokens;
  plan.num_seqs = num_seqs;
  plan.tile_config = tile_config;
  plan.window_batch = window_batch;
  if (use_nax) {
    int split_hint = m.nax_split_hint;
    if (split_mixed_batch) {
      // Only this route removes the decode prefix from NAX work.
      const int prefill_hint = m.nax_prefill_split_hint >= 0
          ? m.nax_prefill_split_hint : m.nax_split_hint;
      split_hint = prefill_hint;
    }
    using kernels::kNaxBQ;
    constexpr int kNaxSplitMinAvgQ = 2 * kNaxBQ;
    // Two pipelines of the same kernel, chosen per launch by function
    // constant 41 (nax_split_full):
    //  - split:   complete KV tiles of full 64-row Q blocks skip bounds checks;
    //  - unsplit: keeps the original single guarded loop structure.
    // Containing both tile bodies changes codegen enough to slow the guarded
    // path, so launches dominated by partial Q blocks (short prefill, cached
    // prefix + few new tokens, small chunks) take the unsplit pipeline.
    // nax_split_hint (0/1) is the caller's per-sequence choice, computed on the
    // CPU from the lengths it already holds (vllm_metal.attention.nax_split).
    // Without it (-1) the host only knows totals here, so it falls back to an
    // average of at least 128 query tokens (two Q blocks) per sequence.
    // D512 uses two 256-column output slices to limit register pressure.
    // Keep legacy callers on the original loop without per-sequence metadata.
    bool split_full = split_hint >= 0
        ? split_hint == 1
        : (m.head_size < 512 &&
           m.query_tokens >= kNaxSplitMinAvgQ * m.query_sequences);
    plan.route = split_mixed_batch
        ? (split_full ? PagedAttentionRoute::MixedNaxSplit
                      : PagedAttentionRoute::MixedNaxUnsplit)
        : (split_full ? PagedAttentionRoute::NaxSplit
                      : PagedAttentionRoute::NaxUnsplit);
    return plan;
  }
  if (tile_config) {
    plan.route = split_mixed_batch
        ? PagedAttentionRoute::MixedTiled : PagedAttentionRoute::Tiled;
    return plan;
  }
  if (m.use_mm_prefix) {
    // paged_attention_primitive_fn already rejects every such batch eagerly;
    // this guard keeps the mask from being dropped silently should a new
    // routing condition appear above.
    throw std::invalid_argument(
        "mm_prefix ranges need the tiled prefill kernel, but this batch was "
        "routed to the per-token kernel");
  }

  prepare_decode();

  // Window mode: one threadgroup per (segment, kWindowRows-row sub-window)
  // instead of per token.  The function constant carries the sub-window
  // count so the kernel's grid.y decomposition folds to constants.
  int window_q = 0;
  if (window_batch) {
    window_q = (m.window_seqlen_q + kWindowRows - 1) / kWindowRows;
  }
  const int grid_y = window_batch ? num_seqs * window_q : total_q_tokens;
  const int max_num_partitions =
      (m.max_seq_len + kPartitionSize - 1) / kPartitionSize;
  // ----- Split-KV (flash-decoding) occupancy gate ------------------------
  // TurboQuant and sliding-window batches take the split too.  TQ partials
  // stay in the rotated domain with one inverse FWHT in the reduce (measured
  // -23% TPOT at conc=1/8K); windowed batches mask per partition, and a
  // fully-masked partition contributes exact zeros — epsilon-normalized
  // partial, zero merge weight (Gemma-4 E2B measured -35% TPOT at conc=1).
  // Window batches keep split-KV eligibility: their per-row partition
  // stats/tmp_out land at the same per-token rows the reduce kernel reads.
  // Gate on the split-equivalent grid (one row per token), not the
  // window-compacted one: window mode halves grid.y, so gating on the
  // dispatch grid flips the partition decision relative to the split
  // path in a band of shapes whose location depends on the core count
  // (min_decode_grid).  Inside that band the two paths run different
  // kernel families (_ps512 vs _ps0) and the bitwise contract breaks --
  // observed on an M4 Pro 16-core for 32q/8kv single-sequence windows,
  // invisible on 10-core M4 / M2 Ultra whose thresholds land elsewhere.
  // (For non-window batches grid_y == total_q_tokens, so this is the
  // same value the gate always used.)
  const bool pure_decode = !has_prefill;  // every seq has exactly 1 query token
  const bool partition = (pure_decode || window_batch)
      && kernels::should_split_decode(
          m.num_heads, total_q_tokens, max_num_partitions, get_gpu_cores());

  prepare_encoder();

  // The test override skips performance selection, never eligibility or the
  // existing calibrated geometry scope. Resource gates remain below and at
  // the compiled reducer, where the actual static memory use is available.
  const bool gqa_supported = !m.gqa_disabled
      && gqa_decode_metadata_eligible(m, total_q_tokens, num_seqs, has_prefill)
      && gqa_decode_geometry_supported(
          m.num_heads, m.num_kv_heads, m.head_size, m.block_size);

  const int gqa_partition_size = !gqa_supported ? 0
      : m.force_gqa ? kGqaPartitionSize
      : gqa_decode_plan_for_lengths(
            m.num_heads, m.num_kv_heads, m.head_size,
            num_seqs == 1 && m.decode_only_rows == 0
                ? gqa_decode_length_plan(std::array<int, 1>{m.max_seq_len})
                : m.gqa_length_plan,
            get_detected_gpu_cores(), m.block_size, m.max_seq_len);

  // A windowed producer partitions only the visible span. Its rows hold at
  // most ceil(window / partition) partitions, so it keeps the dense layout
  // instead of offsets planned over whole contexts.
  const bool gqa_windowed = gqa_partition_size > 0 && m.sliding_window > 0;
  const int64_t visible_len = gqa_windowed
      ? std::min(m.max_seq_len, m.sliding_window) : m.max_seq_len;
  const int64_t partitions = gqa_partition_size > 0
      ? (visible_len + gqa_partition_size - 1) / gqa_partition_size : 0;
  const auto* offsets = gqa_partition_size > 0 && !gqa_windowed
      ? gqa_compact_offsets(m.gqa_length_plan, partitions) : nullptr;
  const bool compact = offsets != nullptr;
  const bool scratch_fits = gqa_partition_size > 0 && gqa_scratch_fits(
      total_q_tokens, m.num_heads, partitions, m.head_size, m.item_size, offsets);
  plan.window_q = window_q;
  plan.grid_y = grid_y;
  plan.max_num_partitions = max_num_partitions;
  plan.partition = partition;
  plan.gqa_partition_size = gqa_partition_size;
  plan.gqa_partitions = partitions;
  plan.gqa_window = gqa_windowed ? m.sliding_window : -1;
  plan.offsets = offsets;
  plan.compact = compact;
  plan.fallback = window_batch
      ? (partition ? PagedAttentionRoute::WindowSplitKv : PagedAttentionRoute::Window)
      : (partition ? PagedAttentionRoute::SplitKv : PagedAttentionRoute::PerToken);
  plan.route = scratch_fits ? PagedAttentionRoute::GqaDecode : plan.fallback;
  return plan;
}

struct PagedAttentionKernelPlan {
  std::string kernel_name;
  std::string hash_name;
  bool use_partitioning;
  bool use_sinks;
  bool use_tq;
  int k_bits;
  int v_bits;
  int window_q;
};

static PagedAttentionKernelPlan make_paged_attention_kernel_plan(
    const std::string& dt, const std::string& k_cache_dt,
    const std::string& v_cache_dt, int head_size, int block_size,
    bool partition, bool use_sinks, bool use_turboquant,
    int k_bits, int v_bits, int window_q) {
  std::string kname = kernels::paged_name(
      dt, k_cache_dt, v_cache_dt, head_size, block_size,
      partition ? kPartitionSize : 0);
  // The hash name is MLX's cache key.  It MUST encode every function-constant
  // value that varies across calls.  ``kname`` already encodes the partition
  // suffix (_ps0 vs _ps512), which is 1:1 with use_partitioning.
  std::string hash_name = kname + "_v2"
      + "_tq" + (use_turboquant ? "1" : "0")
      + "_kb" + std::to_string(k_bits)
      + "_vb" + std::to_string(v_bits)
      + "_wq" + std::to_string(window_q)
      + "_sk" + (use_sinks ? "1" : "0");
  return {std::move(kname), std::move(hash_name), partition,
          use_sinks, use_turboquant, k_bits, v_bits, window_q};
}

struct PagedAttentionArrays {
  array& out;
  const array& query;
  const array& key_cache;
  const array& value_cache;
  const array& block_tables;
  const array& seq_lens;
  const array& cu_seqlens_q;
  const array* key_scale_cache;
  const array* value_scale_cache;
  const array* key_zero_cache;
  const array* v_centroids;
  const array* sinks;
  const array* mm_prefix_ranges;
  Stream s;
};

struct PagedAttentionEncoding {
  metal::Device* device = nullptr;
  MTL::Library* library = nullptr;
  metal::CommandEncoder* encoder = nullptr;
  std::string dt;
  std::string k_cache_dt;
  std::string v_cache_dt;
};

// Select the final kernel family before opening a concurrent scope.
struct PreparedPagedAttention {
  PagedAttentionMetadata metadata;
  PagedAttentionArrays arrays;
  PagedAttentionEncoding encoding;
  PagedAttentionPlan plan;
  MTL::ComputePipelineState* gqa_rkernel;
};

static PreparedPagedAttention plan_paged_attention(
    PagedAttentionArrays arrays, PagedAttentionMetadata metadata) {
  PagedAttentionEncoding encoding;
  auto plan = select_paged_attention_route(
      metadata,
      [&]() {
        encoding.device = &metal::device(arrays.s.device);
        encoding.dt = dtype_to_metal(metadata.query_dtype);
        encoding.k_cache_dt = dtype_to_metal(metadata.key_dtype);
        encoding.v_cache_dt = dtype_to_metal(metadata.value_dtype);
      },
      [&]() {
        encoding.library = encoding.device->get_library("paged_attention_v2_kern");
        encoding.encoder = &kv_cache_command_encoder(arrays.s);
      },
      gpu_core_count, detected_gpu_core_count);

  MTL::ComputePipelineState* gqa_rkernel = nullptr;
  if (plan.route == PagedAttentionRoute::GqaDecode) {
    // Dynamic statistics and the compiled reducer's static workspace must
    // both fit before allocating scratch or encoding the GQA producer.
    gqa_rkernel = paged_attention_v2_reduce_kernel(
        *encoding.device, encoding.dt, metadata.head_size,
        plan.gqa_partition_size, false, metadata.use_turboquant, plan.compact,
        plan.gqa_window > 0);
    if (!paged_reduce_memory_fits(
            kernels::paged_reduce_threadgroup_bytes(plan.gqa_partitions),
            gqa_rkernel->staticThreadgroupMemoryLength(),
            encoding.device->mtl_device()->maxThreadgroupMemoryLength())) {
      plan.route = plan.fallback;
    }
  }
  return {std::move(metadata), arrays, std::move(encoding), plan, gqa_rkernel};
}

static PreparedPagedAttention plan_mixed_decode_prefix(
    PagedAttentionArrays arrays, PagedAttentionMetadata prefix) {
  // Size the prefix's scratch from its own KV bound. The full batch
  // bound can include much longer prefill rows or an allocation bound.
  const bool has_length_plan =
      prefix.gqa_length_plan.num_requests == prefix.num_decode_requests;
  prefix.max_seq_len = has_length_plan ? prefix.gqa_length_plan.max_length
      : std::min(prefix.max_seq_len, prefix.max_decode_context_len);
  if (!has_length_plan) prefix.gqa_length_plan = {};
  prefix.decode_only_rows = prefix.num_decode_tokens;
  prefix.force_gqa = false;
  prefix.use_mm_prefix = false;
  arrays.mm_prefix_ranges = nullptr;
  return plan_paged_attention(arrays, std::move(prefix));
}

static void encode_paged_attention(const PreparedPagedAttention& prepared);

// Split-KV scratch factory shared by the split paths below: partial output
// + softmax (max, exp-sum) stats.  Tiny (~64 KB tmp_out @ conc=1/8K).
// add_temporary keeps them alive until the command buffer completes; MLX
// auto-inserts a barrier between the two dispatches via input/output
// dependency tracking (set_output here -> set_input in the reduce),
// mirroring MLX's own sdpa_vector_2pass.
static array make_paged_attention_temp(
    metal::CommandEncoder& enc, Shape shape, Dtype dtype) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(allocator::malloc(a.nbytes()));
  enc.add_temporary(a);
  return a;
}

// TurboQuant scale/zero/centroid buffers (slots 22-29), shared by the
// per-token and GQA producers.
static void bind_turboquant_buffers(
    metal::CommandEncoder& enc, const PagedAttentionArrays& arrays) {
  enc.set_input_array(*arrays.key_scale_cache,   22);
  enc.set_input_array(*arrays.value_scale_cache, 23);
  int32_t v_block_stride_i = static_cast<int32_t>(arrays.value_cache.strides()[0]);
  int32_t v_head_stride_i  = static_cast<int32_t>(arrays.value_cache.strides()[2]);
  enc.set_bytes(v_block_stride_i, 24);
  enc.set_bytes(v_head_stride_i,  25);
  enc.set_input_array(*arrays.key_zero_cache, 26);
  enc.set_input_array(*arrays.v_centroids, 27);
  int64_t scale_block_stride = arrays.key_scale_cache->strides()[0];
  enc.set_bytes(scale_block_stride, 28);
  int64_t scale_head_stride = arrays.key_scale_cache->strides()[2];
  enc.set_bytes(scale_head_stride, 29);
}

static void dispatch_paged_attention_gqa_decode(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& metadata,
    const PagedAttentionPlan& plan, const PagedAttentionEncoding& encoding,
    MTL::ComputePipelineState* gqa_rkernel) {
  auto& enc = *encoding.encoder;
  const int gqa_num_partitions = static_cast<int>(plan.gqa_partitions);
  record_paged_dispatch(
      PagedDispatch::GqaDecode, plan.gqa_partition_size, plan.num_seqs);
  const bool tq = metadata.use_turboquant;
  std::string name = tq
      ? gqa_decode_tq_kernel_name(encoding.dt, encoding.k_cache_dt,
                                  metadata.head_size, metadata.block_size,
                                  plan.gqa_partition_size)
      : gqa_decode_kernel_name(encoding.dt, metadata.head_size,
                               metadata.block_size, plan.gqa_partition_size);
  std::string hash = name + (plan.compact ? "_compact1" : "_compact0");
  if (tq) {
    hash += "_kb" + std::to_string(metadata.k_bits)
        + "_vb" + std::to_string(metadata.v_bits);
  }
  const int num_threads = 32 * (metadata.num_heads / metadata.num_kv_heads);
  // Instantiated in pagedattention.metal and shipped in the v2 metallib.
  // A missing specialization is a build/packaging bug: fail loudly
  // rather than silently drop eligible long decode back to the slower
  // per-token kernel.
  int k_bits = metadata.k_bits;
  int v_bits = metadata.v_bits;
  auto* gkernel = tq
      ? encoding.device->get_kernel(
            name, encoding.library, hash,
            {{&plan.compact, MTL::DataType::DataTypeBool, NS::UInteger(130)},
             {&k_bits,       MTL::DataType::DataTypeInt,  NS::UInteger(60)},
             {&v_bits,       MTL::DataType::DataTypeInt,  NS::UInteger(70)}})
      : encoding.device->get_kernel(
            name, encoding.library, hash,
            {{&plan.compact, MTL::DataType::DataTypeBool, NS::UInteger(130)}});

  Shape stats_shape = plan.offsets
      ? Shape{static_cast<int>(plan.offsets->back()), metadata.num_heads}
      : Shape{plan.total_q_tokens, metadata.num_heads, gqa_num_partitions};
  Shape output_shape = stats_shape;
  output_shape.push_back(metadata.head_size);
  array g_tmp_out = make_paged_attention_temp(enc, output_shape, arrays.query.dtype());
  array g_exp_sums = make_paged_attention_temp(enc, stats_shape, float32);
  array g_max_logits = make_paged_attention_temp(enc, stats_shape, float32);
  std::optional<array> g_offsets;
  if (plan.compact) {
    g_offsets.emplace(
        plan.offsets->data(), Shape{static_cast<int>(plan.offsets->size())}, int64);
    enc.add_temporary(*g_offsets);
  }

  enc.set_compute_pipeline_state(gkernel);
  enc.set_output_array(g_exp_sums, 0);
  enc.set_output_array(g_max_logits, 1);
  enc.set_output_array(g_tmp_out, 2);
  enc.set_input_array(arrays.query, 3);
  enc.set_input_array(arrays.key_cache, 4);
  enc.set_input_array(arrays.value_cache, 5);
  int32_t g_nkv = static_cast<int32_t>(metadata.num_kv_heads);
  enc.set_bytes(g_nkv, 8);
  enc.set_bytes(metadata.scale, 9);
  enc.set_input_array(arrays.block_tables, 11);
  enc.set_input_array(arrays.seq_lens, 12);
  int32_t g_max_blocks = static_cast<int32_t>(arrays.block_tables.shape(1));
  enc.set_bytes(g_max_blocks, 13);
  bind_paged_attn_strides(enc, arrays.query, arrays.key_cache, metadata.block_size);
  if (plan.compact) enc.set_input_array(*g_offsets, 18);
  // Only the eligibility gate admits a window; the TurboQuant twin has none.
  const int32_t window = plan.gqa_window;
  if (!tq) enc.set_bytes(window, 19);
  if (tq) bind_turboquant_buffers(enc, arrays);
  // One threadgroup per (partition, kv head, sequence); each simdgroup
  // owns one query head of the GQA group.
  enc.dispatch_threadgroups(
      MTL::Size::Make(gqa_num_partitions, metadata.num_kv_heads, plan.num_seqs),
      MTL::Size::Make(num_threads, 1, 1));

  dispatch_paged_attention_v2_reduce(
      *encoding.device, enc, arrays.out, g_exp_sums, g_max_logits, g_tmp_out,
      arrays.seq_lens, arrays.cu_seqlens_q, plan.num_seqs, plan.total_q_tokens,
      metadata.num_heads, metadata.head_size,
      gqa_num_partitions, encoding.dt, /*use_sinks=*/false, nullptr,
      /*use_tq_fc=*/tq, plan.gqa_partition_size, gqa_rkernel,
      plan.compact ? &*g_offsets : nullptr, window);
  return;
}

// The two variants use the same packed MMA. Only the split variant needs
// intermediate statistics and a second dispatch.
struct PackedVerifyPlan {
  const char* kernel_name;
  int64_t query_blocks;
  int partitions;
  MTL::ComputePipelineState* reducer;  // null for direct output
};

static std::optional<PackedVerifyPlan> packed_verify_plan(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& m,
    const PagedAttentionPlan& plan, const PagedAttentionEncoding& encoding) {
  if (!plan.window_batch || m.packed_verify_partition < 0) return std::nullopt;
  if (!m.nax_ready || !m.nax_enabled || m.use_turboquant || m.use_mm_prefix ||
      m.use_sinks || m.softcap != 0 || m.sliding_window >= 0 || m.query_dtype != bfloat16 ||
      m.key_dtype != bfloat16 || m.value_dtype != bfloat16 || m.window_seqlen_q > 8 ||
      m.num_heads <= 0 || m.num_kv_heads <= 0 || m.num_heads % m.num_kv_heads != 0 ||
      !arrays.query.flags().row_contiguous ||
      arrays.key_cache.ndim() != 4 || arrays.key_cache.shape() != arrays.value_cache.shape() ||
      arrays.key_cache.strides() != arrays.value_cache.strides() ||
      arrays.key_cache.shape(2) != m.num_kv_heads ||
      arrays.key_cache.shape(3) != m.head_size) return std::nullopt;
  const int cache_block_size = arrays.key_cache.shape(1);
  const char* kernel_name = kernels::packed_verify_kernel_name(
      m.head_size, m.block_size, cache_block_size);
  if (!kernel_name) return std::nullopt;
  const auto& strides = arrays.key_cache.strides();
  if (strides[3] != 1 || (strides[2] != m.head_size && strides[2] != 2 * m.head_size) ||
      strides[1] != m.num_kv_heads * strides[2] ||
      strides[0] < m.block_size * strides[1] || strides[0] % 4 != 0) return std::nullopt;
  // Translated block IDs address subpages with one fixed stride across physical blocks.
  if (cache_block_size != m.block_size && strides[0] != cache_block_size * strides[1])
    return std::nullopt;

  const int group = m.num_heads / m.num_kv_heads;
  const int64_t tiles = kernels::packed_verify_row_tiles(m.window_seqlen_q, group);
  const int64_t query_blocks = int64_t(plan.num_seqs) * tiles;
  if (query_blocks > std::numeric_limits<int>::max()) return std::nullopt;
  const int partitions = 1 + (m.max_seq_len - 1) / kernels::kPackedVerifyPartitionSize;
  if (m.packed_verify_partition == 0)
    return PackedVerifyPlan{kernel_name, query_blocks, 1, nullptr};
  if (partitions < 2 || !gqa_scratch_fits(plan.total_q_tokens, m.num_heads, partitions,
                                          m.head_size, m.item_size)) return std::nullopt;

  auto* reducer = paged_attention_v2_reduce_kernel(
      *encoding.device, encoding.dt, m.head_size, kernels::kPackedVerifyPartitionSize, false, false);
  if (!paged_reduce_memory_fits(kernels::paged_reduce_threadgroup_bytes(partitions),
                                reducer->staticThreadgroupMemoryLength(),
                                encoding.device->mtl_device()->maxThreadgroupMemoryLength()))
    return std::nullopt;
  return PackedVerifyPlan{kernel_name, query_blocks, partitions, reducer};
}

static void dispatch_paged_attention_per_token(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& metadata,
    const PagedAttentionPlan& plan, const PagedAttentionEncoding& encoding) {
  auto& enc = *encoding.encoder;
  const auto packed = packed_verify_plan(arrays, metadata, plan, encoding);
  const bool partition = packed ? packed->reducer != nullptr : plan.partition;
  const int grid_z = packed ? packed->partitions : (partition ? plan.max_num_partitions : 1);
  const int partition_size = packed ? kernels::kPackedVerifyPartitionSize : kPartitionSize;
  const auto grid = packed
      ? MTL::Size::Make(metadata.num_kv_heads, packed->query_blocks, grid_z)
      : MTL::Size::Make(metadata.num_heads, plan.grid_y, grid_z);
  const auto threads = MTL::Size::Make(packed ? 32 : 256, 1, 1);
  if (packed) {
    const std::string name = packed->kernel_name;
    auto* lib = encoding.device->get_library("paged_attention_nax_kern");
    enc.set_compute_pipeline_state(encoding.device->get_kernel(
        name, lib, name + (partition ? "_split" : "_direct"),
        {{&partition, MTL::DataType::DataTypeBool, NS::UInteger(45)}}));
    enc.set_bytes(partition_size, 14);
    record_paged_dispatch(partition ? PagedDispatch::NaxVerifySplitKv : PagedDispatch::NaxVerifyDirect);
  } else {
    const auto scalar = make_paged_attention_kernel_plan(
        encoding.dt, encoding.k_cache_dt, encoding.v_cache_dt,
        metadata.head_size, metadata.block_size, partition,
        arrays.sinks != nullptr, metadata.use_turboquant, metadata.k_bits, metadata.v_bits, plan.window_q);
    enc.set_compute_pipeline_state(encoding.device->get_kernel(
        scalar.kernel_name, encoding.library, scalar.hash_name,
        {{&scalar.use_partitioning, MTL::DataType::DataTypeBool, NS::UInteger(10)},
         {&scalar.use_sinks,        MTL::DataType::DataTypeBool, NS::UInteger(40)},
         {&scalar.use_tq,           MTL::DataType::DataTypeBool, NS::UInteger(50)},
         {&scalar.k_bits,           MTL::DataType::DataTypeInt,  NS::UInteger(60)},
         {&scalar.v_bits,           MTL::DataType::DataTypeInt,  NS::UInteger(70)},
         {&scalar.window_q,         MTL::DataType::DataTypeInt,  NS::UInteger(110)}}));
    enc.set_threadgroup_memory_length(kernels::paged_threadgroup_bytes(
        metadata.head_size, metadata.block_size, static_cast<int>(arrays.query.itemsize()),
        plan.window_batch, kWindowRows), 0);
    if (metadata.use_turboquant) bind_turboquant_buffers(enc, arrays);
    if (arrays.sinks) enc.set_input_array(*arrays.sinks, 18);
    record_paged_dispatch(plan.window_batch
        ? (partition ? PagedDispatch::WindowSplitKv : PagedDispatch::Window)
        : (partition ? PagedDispatch::SplitKv : PagedDispatch::PerToken));
  }

  auto bind_output_and_inputs = [&](array& destination) {
    bind_paged_attn_buffers(
        enc, destination, arrays.query, arrays.key_cache, arrays.value_cache,
        metadata.num_kv_heads, metadata.softcap, arrays.block_tables,
        arrays.seq_lens, arrays.cu_seqlens_q, plan.num_seqs,
        metadata.block_size, metadata.sliding_window);
    enc.set_bytes(metadata.scale, 9);
  };
  if (!partition) {
    bind_output_and_inputs(arrays.out);
    enc.dispatch_threadgroups(grid, threads);
    return;
  }

  Shape stats_shape{plan.total_q_tokens, metadata.num_heads, grid_z};
  Shape output_shape = stats_shape;
  output_shape.push_back(metadata.head_size);
  array tmp_out = make_paged_attention_temp(enc, output_shape, arrays.query.dtype());
  array exp_sums = make_paged_attention_temp(enc, stats_shape, float32);
  array max_logits = make_paged_attention_temp(enc, stats_shape, float32);
  bind_output_and_inputs(tmp_out);
  enc.set_output_array(exp_sums, 0);
  enc.set_output_array(max_logits, 1);
  enc.dispatch_threadgroups(grid, threads);
  dispatch_paged_attention_v2_reduce(
      *encoding.device, enc, arrays.out, exp_sums, max_logits, tmp_out,
      arrays.seq_lens, arrays.cu_seqlens_q, plan.num_seqs, plan.total_q_tokens,
      metadata.num_heads, metadata.head_size, grid_z, encoding.dt,
      arrays.sinks != nullptr, arrays.sinks, metadata.use_turboquant, partition_size,
      packed ? packed->reducer : nullptr);
}

static void dispatch_paged_attention_mixed(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& metadata,
    const PagedAttentionPlan& plan);

static bool dispatch_grouped_nax_split_kv(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& m,
    bool mixed, std::optional<NaxAttentionPipeline>& incumbent) {
  constexpr size_t kScratchLimit = 16 * 1024 * 1024;
  const int row_offset = mixed ? m.num_decode_tokens : 0;
  const int prefill_rows = m.query_tokens - row_offset;
  if (m.nax_max_prefill_kv == 0 || (!mixed && m.num_decode_requests > 0) ||
      m.query_dtype != m.value_dtype || !arrays.query.flags().row_contiguous ||
      arrays.key_cache.shape() != arrays.value_cache.shape() ||
      arrays.key_cache.strides() != arrays.value_cache.strides() ||
      arrays.key_cache.strides()[3] != 1) return false;

  const int cores = detected_gpu_core_count();
  const int prefill_kv = mixed ? m.nax_max_prefill_kv : m.max_seq_len;
  const kernels::NaxSequence sequence{m.query_tokens, prefill_kv};
  const int ratio = eligible_grouped_nax_ratio(
      arrays.query, arrays.key_cache, arrays.value_cache, m.num_kv_heads,
      m.block_size, sequence, m.sliding_window, m.softcap, m.use_sinks, cores);
  if (ratio != 6 && ratio != 8) return false;

  int cap = kernels::kNaxMaxKvSplits;
  while (cap > 1 && !gqa_scratch_fits(
      prefill_rows, m.num_heads, cap, m.head_size, m.item_size, nullptr, kScratchLimit))
    --cap;
  if (cap == 1) return false;

  auto& d = metal::device(arrays.s.device);
  auto cfg = m.query_sequences == 1
      ? kernels::select_nax_config(sequence, m.num_heads, ratio, /*split_full=*/false, cores)
      : kernels::kNaxBaseline;
  if (cfg.HEADS_PER_TG > 1) {
    incumbent = load_nax_attention_pipeline(
        d, m.query_dtype, m.query_tokens, m.head_size, m.query_sequences,
        m.block_size, 0, false, false, cfg);
    cfg = incumbent->config;
  }
  // Wide incumbent workgroups already reuse more KV. Keep that route.
  if (cfg.HEADS_PER_TG > 2) return false;
  const bool ordinary_baseline = cfg.HEADS_PER_TG == 1;
  if (ordinary_baseline) cfg = kernels::grouped_nax_config(ratio, 2);

  const int prefill_seqs = m.query_sequences - (mixed ? m.num_decode_requests : 0);
  constexpr int tile = kernels::kNaxKvTile;
  const int kv_tiles = 1 + (prefill_kv - 1) / tile;
  const int partitions = kernels::nax_kv_splits(
      prefill_rows, prefill_seqs, m.num_heads,
      ordinary_baseline, cores, kv_tiles, cap);
  if (partitions == 1) return false;
  // The selector admits only spans that realize exactly the chosen count.
  const int tiles_per_partition = kernels::nax_partition_tiles(kv_tiles, partitions);
  const int partition_size = tiles_per_partition * tile;
  // The batch KV bound covers every sequence. Specialize away the tail check
  // if the assigned partitions already cover that bound.
  const bool extend_tail = int64_t(partitions) * partition_size < m.max_seq_len;
  const int q_block_offset = mixed ? row_offset / cfg.BQ + m.num_decode_requests : 0;
  const auto producer = load_nax_attention_pipeline(
      d, m.query_dtype, m.query_tokens, m.head_size, m.query_sequences,
      m.block_size, q_block_offset, false, false, cfg, true, extend_tail);
  if (!producer.kernel) return false;
  const auto dt = dtype_to_metal(m.query_dtype);
  auto* reducer = paged_attention_v2_reduce_kernel(
      d, dt, m.head_size, partition_size, false, false, false, false,
      mixed, /*grouped_span=*/true);
  if (!paged_reduce_memory_fits(
          kernels::paged_reduce_threadgroup_bytes(partitions),
          reducer->staticThreadgroupMemoryLength(),
          d.mtl_device()->maxThreadgroupMemoryLength())) return false;
  const auto decode = mixed ? std::optional{plan_mixed_decode_prefix(arrays, m)}
                            : std::nullopt;
  auto& enc = kv_cache_command_encoder(arrays.s);
  // The grouped producer only writes prefill rows. Match the budget and
  // the scratch layout to that suffix, independent of the decode prefix.
  const Shape stats_shape{prefill_rows, m.num_heads, partitions};
  array partials = make_paged_attention_temp(
      enc, {prefill_rows, m.num_heads, partitions, m.head_size}, m.query_dtype);
  array exp_sums = make_paged_attention_temp(enc, stats_shape, float32);
  array max_logits = make_paged_attention_temp(enc, stats_shape, float32);

  enc.set_compute_pipeline_state(producer.kernel);
  bind_paged_attn_buffers(enc, partials, arrays.query, arrays.key_cache,
                        arrays.value_cache, m.num_kv_heads, m.softcap,
                        arrays.block_tables, arrays.seq_lens, arrays.cu_seqlens_q,
                        m.query_sequences, m.block_size, m.sliding_window);
  enc.set_output_array(exp_sums, 0);
  enc.set_output_array(max_logits, 1);
  enc.set_bytes(m.scale, 9);
  enc.set_bytes(tiles_per_partition, 22);
  enc.set_bytes(row_offset, 23);
  enc.set_bytes(q_block_offset, 30);
  enc.dispatch_threadgroups(
      MTL::Size::Make(m.num_heads / cfg.HEADS_PER_TG, producer.plan.q_blocks, partitions),
      MTL::Size::Make(producer.plan.num_threads, 1, 1));

  // The prefill producer writes scratch, giving the decode producer room
  // to overlap under normal MLX hazard tracking. Each reducer reads its
  // own producer's scratch after MLX inserts the dependency barrier.
  int decode_requests = 0;
  if (decode) {
    encode_paged_attention(*decode);
    decode_requests = g_last_gqa_requests.load(std::memory_order_relaxed);
  }
  dispatch_paged_attention_v2_reduce(
      d, enc, arrays.out, exp_sums, max_logits, partials, arrays.seq_lens,
      arrays.cu_seqlens_q, m.query_sequences, m.query_tokens, m.num_heads,
      m.head_size, partitions, dt, false, nullptr, false, partition_size,
      reducer, nullptr, -1, row_offset, /*grouped_span=*/true);
  const auto family = mixed ? PagedDispatch::MixedNaxGroupedSplitKv
                            : PagedDispatch::NaxGroupedSplitKv;
  record_paged_dispatch(family, partition_size, decode_requests, cfg.HEADS_PER_TG);
  record_nax_prefill_dispatch(
      arrays.query, arrays.key_cache, m.num_kv_heads, m.block_size,
      m.query_sequences, m.sliding_window, m.softcap, m.max_seq_len,
      q_block_offset, row_offset, family, producer,
      {partitions, partition_size,
       partials.nbytes() + exp_sums.nbytes() + max_logits.nbytes(), extend_tail});
  return true;
}

static void dispatch_paged_attention_v2_online(
    array& out, const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    int window_seqlen_q, Stream s,
    // TurboQuant (optional, all nullptr when disabled):
    const array* key_scale_cache = nullptr,
    const array* value_scale_cache = nullptr,
    const array* key_zero_cache = nullptr,
    const array* v_centroids = nullptr,
    bool use_turboquant = false,
    int k_bits = 8,
    int v_bits = 3,
    // Attention sinks (optional): one float per query head, a learned logit
    // that joins the softmax denominator without contributing a value row.
    // nullptr for every model that has no sinks, which is the common case.
    const array* sinks = nullptr,
    // Gemma 4 vision image-block ranges (optional): one inclusive absolute
    // [start, end] key range per query row, implemented in the tiled kernel.
    const array* mm_prefix_ranges = nullptr,
    int num_decode_requests = -1,
    int num_decode_tokens = 0,
    int max_decode_context_len = 0,
    int decode_only_rows = 0, bool gqa_disabled = false,
    bool force_gqa = false,
    const GqaDecodeLengthPlan& gqa_length_plan = {},
    int nax_split_hint = -1, int nax_prefill_split_hint = -1,
    int nax_max_prefill_kv = 0, int packed_verify_partition = -1) {
  int head_size = static_cast<int>(query.shape(2));
  PagedAttentionMetadata metadata{
      gqa_length_plan, query.dtype(), key_cache.dtype(), value_cache.dtype()};
  metadata.head_size = head_size;
  metadata.query_tokens = static_cast<int>(query.shape(0));
  metadata.query_sequences = static_cast<int>(cu_seqlens_q.shape(0)) - 1;
  metadata.num_heads = static_cast<int>(query.shape(1));
  metadata.num_kv_heads = num_kv_heads;
  metadata.block_size = block_size;
  metadata.max_seq_len = max_seq_len;
  metadata.sliding_window = sliding_window;
  metadata.window_seqlen_q = window_seqlen_q;
  metadata.item_size = query.itemsize();
  metadata.scale = scale;
  metadata.softcap = softcap;
  metadata.use_turboquant = use_turboquant;
  metadata.k_bits = k_bits;
  metadata.v_bits = v_bits;
  metadata.use_mm_prefix = mm_prefix_ranges != nullptr;
  metadata.use_sinks = sinks != nullptr;
  metadata.nax_ready = nax_lib_ready_;
  metadata.nax_enabled = nax_enabled_;
  metadata.num_decode_requests = num_decode_requests;
  metadata.num_decode_tokens = num_decode_tokens;
  metadata.max_decode_context_len = max_decode_context_len;
  metadata.decode_only_rows = decode_only_rows;
  metadata.gqa_disabled = gqa_disabled;
  metadata.force_gqa = force_gqa;
  metadata.nax_split_hint = nax_split_hint;
  metadata.nax_prefill_split_hint = nax_prefill_split_hint;
  metadata.nax_max_prefill_kv = nax_max_prefill_kv;
  metadata.packed_verify_partition = packed_verify_partition;
  const PagedAttentionArrays arrays{
      out, query, key_cache, value_cache, block_tables, seq_lens, cu_seqlens_q,
      key_scale_cache, value_scale_cache, key_zero_cache, v_centroids,
      sinks, mm_prefix_ranges, s};
  encode_paged_attention(plan_paged_attention(arrays, std::move(metadata)));
}

static void encode_paged_attention(const PreparedPagedAttention& prepared) {
  const auto& [metadata, arrays, encoding, plan, gqa_rkernel] = prepared;
  std::optional<NaxAttentionPipeline> incumbent;
  const bool mixed_nax = plan.route == PagedAttentionRoute::MixedNaxUnsplit;
  // Full query tiles already have the fast full-tile NAX pipeline.
  if ((mixed_nax || plan.route == PagedAttentionRoute::NaxUnsplit) &&
      dispatch_grouped_nax_split_kv(arrays, metadata, mixed_nax, incumbent)) return;
  switch (plan.route) {
    case PagedAttentionRoute::MixedNaxSplit:
    case PagedAttentionRoute::MixedNaxUnsplit:
    case PagedAttentionRoute::MixedTiled:
      dispatch_paged_attention_mixed(arrays, metadata, plan);
      return;
    case PagedAttentionRoute::NaxSplit:
    case PagedAttentionRoute::NaxUnsplit:
      record_paged_dispatch(PagedDispatch::NaxPrefill);
      dispatch_paged_attention_nax(
          arrays.out, arrays.query, arrays.key_cache, arrays.value_cache,
          metadata.num_kv_heads, metadata.scale, metadata.softcap,
          arrays.block_tables, arrays.seq_lens, arrays.cu_seqlens_q,
          metadata.block_size, metadata.max_seq_len, metadata.sliding_window,
          0, arrays.s, arrays.sinks, plan.route == PagedAttentionRoute::NaxSplit,
          /*decode_rows=*/0, incumbent ? &*incumbent : nullptr);
      return;
    // TurboQuant stays excluded from the tiled kernel. Sink prefill can use it:
    // pagedattention_tiled.metal folds the sink into each row's denominator-only
    // softmax state before final normalization.
    case PagedAttentionRoute::Tiled:
      record_paged_dispatch(PagedDispatch::TiledPrefill);
      dispatch_paged_attention_tiled(
          arrays.out, arrays.query, arrays.key_cache, arrays.value_cache,
          metadata.num_kv_heads, metadata.scale, metadata.softcap,
          arrays.block_tables, arrays.seq_lens, arrays.cu_seqlens_q,
          metadata.block_size, metadata.max_seq_len, metadata.sliding_window,
          0, *plan.tile_config, arrays.s, arrays.sinks, arrays.mm_prefix_ranges);
      return;
    case PagedAttentionRoute::GqaDecode:
      dispatch_paged_attention_gqa_decode(arrays, metadata, plan, encoding, gqa_rkernel);
      return;
    case PagedAttentionRoute::PerToken:
    case PagedAttentionRoute::SplitKv:
    case PagedAttentionRoute::Window:
    case PagedAttentionRoute::WindowSplitKv:
      dispatch_paged_attention_per_token(arrays, metadata, plan, encoding);
      return;
  }
}

static void dispatch_paged_attention_mixed(
    const PagedAttentionArrays& arrays, const PagedAttentionMetadata& metadata,
    const PagedAttentionPlan& plan) {
  const auto decode = plan_mixed_decode_prefix(arrays, metadata);
  const bool nax = plan.route == PagedAttentionRoute::MixedNaxSplit ||
      plan.route == PagedAttentionRoute::MixedNaxUnsplit;
  // Single-pass decode and prefill write disjoint rows of the same buffer.
  // A two-pass decode already overlaps under MLX hazard tracking because its
  // producer writes scratch. Its reducer needs that tracking.
  std::optional<metal::CommandEncoder::ConcurrentContext> scope;
  if (decode.plan.route == PagedAttentionRoute::PerToken ||
      (decode.plan.route == PagedAttentionRoute::Window &&
       metadata.packed_verify_partition == 0))
    scope.emplace(*decode.encoding.encoder);
  // Decode rows lead the batch, so the first prefill sequence starts at
  // q-block cu_seqlens_q[D] / BQ + D with D = num_decode_requests.
  if (nax) {
    dispatch_paged_attention_nax(
        arrays.out, arrays.query, arrays.key_cache, arrays.value_cache,
        metadata.num_kv_heads, metadata.scale, metadata.softcap,
        arrays.block_tables, arrays.seq_lens, arrays.cu_seqlens_q,
        metadata.block_size, metadata.max_seq_len, metadata.sliding_window,
        metadata.num_decode_tokens / kernels::kNaxBQ + metadata.num_decode_requests,
        arrays.s, arrays.sinks,
        plan.route == PagedAttentionRoute::MixedNaxSplit, metadata.num_decode_tokens);
  } else {
    const int q_block_offset =
        metadata.num_decode_tokens / plan.tile_config->BQ + metadata.num_decode_requests;
    dispatch_paged_attention_tiled(
        arrays.out, arrays.query, arrays.key_cache, arrays.value_cache,
        metadata.num_kv_heads, metadata.scale, metadata.softcap,
        arrays.block_tables, arrays.seq_lens, arrays.cu_seqlens_q,
        metadata.block_size, metadata.max_seq_len, metadata.sliding_window, q_block_offset,
        *plan.tile_config, arrays.s, arrays.sinks, arrays.mm_prefix_ranges);
  }
  // Decode records its own family and clears the prefill pipeline diagnostics.
  const bool restore_nax =
      nax && g_dispatch_diagnostics_enabled.load(std::memory_order_relaxed);
  const int nax_split = restore_nax ? g_last_nax_split.load(std::memory_order_relaxed) : -1;
  const int nax_width = restore_nax ? g_last_nax_heads_per_tg.load(std::memory_order_relaxed) : 0;
  encode_paged_attention(decode);
  scope.reset();
  if (restore_nax) {
    g_last_nax_split.store(nax_split, std::memory_order_relaxed);
    g_last_nax_heads_per_tg.store(nax_width, std::memory_order_relaxed);
  }
  const int decode_partition = g_last_gqa_partition.load(std::memory_order_relaxed);
  const int decode_requests = g_last_gqa_requests.load(std::memory_order_relaxed);
  record_paged_dispatch(nax ? PagedDispatch::MixedNaxPrefillDecode
                            : PagedDispatch::MixedPrefillDecode,
                        decode_partition, decode_requests);
}

// ---------------------------------------------------------------------------
// Paged attention primitive (read-only): paged_attention_v2_online only.
//
// Single output: attention result.  The KV cache is read-only — cache
// writes are handled upstream by MLX-native scatter (pure functional).
// This is a clean pure function: inputs → output, no side effects.
// ---------------------------------------------------------------------------

class PagedAttentionPrimitive : public UnaryPrimitive {
 public:
  PagedAttentionPrimitive(
      Stream stream, int num_kv_heads, float scale, float softcap,
      int block_size, int max_seq_len, int sliding_window,
      bool use_turboquant = false, int k_bits = 8, int v_bits = 3,
      int window_seqlen_q = 1, bool use_sinks = false,
      bool use_mm_prefix = false, int num_decode_requests = -1,
      int num_decode_tokens = 0, int max_decode_context_len = 0,
      bool gqa_disabled = false, bool force_gqa = false,
      const GqaDecodeLengthPlan& gqa_length_plan = {},
      int nax_split_hint = -1, int nax_prefill_split_hint = -1,
      int nax_max_prefill_kv = 0, int packed_verify_partition = -1)
      : UnaryPrimitive(stream),
        num_kv_heads_(num_kv_heads), scale_(scale), softcap_(softcap),
        block_size_(block_size), max_seq_len_(max_seq_len),
        sliding_window_(sliding_window),
        use_turboquant_(use_turboquant), k_bits_(k_bits), v_bits_(v_bits),
        window_seqlen_q_(window_seqlen_q), use_sinks_(use_sinks),
        use_mm_prefix_(use_mm_prefix),
        num_decode_requests_(num_decode_requests),
        num_decode_tokens_(num_decode_tokens),
        max_decode_context_len_(max_decode_context_len),
        gqa_disabled_(gqa_disabled), force_gqa_(force_gqa),
        gqa_length_plan_(gqa_length_plan), nax_split_hint_(nax_split_hint),
        nax_prefill_split_hint_(nax_prefill_split_hint),
        nax_max_prefill_kv_(nax_max_prefill_kv),
        packed_verify_partition_(packed_verify_partition) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(
        "PagedAttentionPrimitive only supports GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    // Non-TQ inputs: [query, key_cache, value_cache, block_tables, seq_lens, cu_seqlens_q]
    // TQ inputs:     [query, key_cache, value_cache, block_tables, seq_lens, cu_seqlens_q,
    //                 key_scale_cache, value_scale_cache, key_zero_cache, v_centroids]
    // Sinks append one array at slot 6.  TQ and sinks are mutually exclusive
    // (rejected in paged_attention_primitive_fn), so the two never collide.
    // mm_prefix ranges (Gemma 4 vision) append one more array after
    // everything else: slot 6 plain, slot 7 with sinks; TQ + mm_prefix is
    // rejected in paged_attention_primitive_fn, so slot 10 never occurs.
    out.set_data(allocator::malloc(out.nbytes()));
    const array* ks = use_turboquant_ ? &inputs[6] : nullptr;
    const array* vs = use_turboquant_ ? &inputs[7] : nullptr;
    const array* kz = use_turboquant_ ? &inputs[8] : nullptr;
    const array* vc = use_turboquant_ ? &inputs[9] : nullptr;
    const array* sk = use_sinks_ ? &inputs[6] : nullptr;
    const array* mp = use_mm_prefix_ ? &inputs[use_sinks_ ? 7 : 6] : nullptr;
    dispatch_paged_attention_v2_online(
        out,
        inputs[0],               // query
        inputs[1], inputs[2],    // key_cache, value_cache
        num_kv_heads_, scale_, softcap_,
        inputs[3], inputs[4], inputs[5],  // block_tables, seq_lens, cu_seqlens_q
        block_size_, max_seq_len_, sliding_window_, window_seqlen_q_,
        stream(),
        ks, vs, kz, vc, use_turboquant_, k_bits_, v_bits_, sk, mp,
        num_decode_requests_, num_decode_tokens_, max_decode_context_len_,
        0, gqa_disabled_, force_gqa_, gqa_length_plan_,
        nax_split_hint_, nax_prefill_split_hint_, nax_max_prefill_kv_, packed_verify_partition_);
  }

  const char* name() const override { return "PagedAttention"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const PagedAttentionPrimitive*>(&other);
    return rhs && rhs->num_kv_heads_ == num_kv_heads_
        && rhs->scale_ == scale_ && rhs->softcap_ == softcap_
        && rhs->block_size_ == block_size_
        && rhs->max_seq_len_ == max_seq_len_
        && rhs->sliding_window_ == sliding_window_
        && rhs->use_turboquant_ == use_turboquant_
        && rhs->k_bits_ == k_bits_
        && rhs->v_bits_ == v_bits_
        && rhs->window_seqlen_q_ == window_seqlen_q_
        && rhs->use_sinks_ == use_sinks_
        && rhs->use_mm_prefix_ == use_mm_prefix_
        && rhs->num_decode_requests_ == num_decode_requests_
        && rhs->num_decode_tokens_ == num_decode_tokens_
        && rhs->max_decode_context_len_ == max_decode_context_len_
        && rhs->gqa_disabled_ == gqa_disabled_
        && rhs->force_gqa_ == force_gqa_
        && rhs->gqa_length_plan_ == gqa_length_plan_
        && rhs->nax_split_hint_ == nax_split_hint_
        && rhs->nax_prefill_split_hint_ == nax_prefill_split_hint_
        && rhs->nax_max_prefill_kv_ == nax_max_prefill_kv_
        && rhs->packed_verify_partition_ == packed_verify_partition_;
  }

 private:
  int num_kv_heads_;
  float scale_;
  float softcap_;
  int block_size_;
  int max_seq_len_;
  int sliding_window_;
  bool use_turboquant_;
  int k_bits_;
  int v_bits_;
  int window_seqlen_q_;
  bool use_sinks_;
  bool use_mm_prefix_;
  int num_decode_requests_;
  int num_decode_tokens_;
  int max_decode_context_len_;
  bool gqa_disabled_;
  bool force_gqa_;
  GqaDecodeLengthPlan gqa_length_plan_;
  int nax_split_hint_;
  int nax_prefill_split_hint_;
  int nax_max_prefill_kv_;
  int packed_verify_partition_;
};

array paged_attention_primitive_fn(
    const array& query,
    const array& key_cache, const array& value_cache,
    int num_kv_heads, float scale, float softcap,
    const array& block_tables, const array& seq_lens,
    const array& cu_seqlens_q,
    int block_size, int max_seq_len, int sliding_window,
    bool use_turboquant, const std::string& quant_type,
    const array* key_scale_cache,
    const array* value_scale_cache,
    const array* key_zero_cache,
    const array* v_centroids,
    int v_bits, int window_seqlen_q,
    const array* sinks,
    const array* mm_prefix_ranges,
    int num_decode_requests,
    int num_decode_tokens,
    int max_decode_context_len, bool gqa_disabled,
    bool force_gqa,
    const std::optional<GqaDecodeLengthPlan>& gqa_length_plan,
    int nax_split_hint, int nax_prefill_split_hint, int nax_max_prefill_kv,
    int packed_verify_partition) {
  if (nax_split_hint < -1 || nax_split_hint > 1)
    throw std::invalid_argument("nax_split_hint must be -1, 0 or 1");
  if (nax_prefill_split_hint < -1 || nax_prefill_split_hint > 1)
    throw std::invalid_argument("nax_prefill_split_hint must be -1, 0 or 1");
  if (nax_max_prefill_kv < 0 ||
      (nax_max_prefill_kv > 0 && nax_max_prefill_kv > max_seq_len))
    throw std::invalid_argument("nax_max_prefill_kv is outside the KV bound");
  const auto lengths =
      gqa_length_plan ? *gqa_length_plan : GqaDecodeLengthPlan{};
  if (gqa_length_plan) {
    const bool shaped = query.ndim() == 3 && seq_lens.ndim() == 1 &&
        cu_seqlens_q.ndim() == 1 && lengths.num_requests > 0 &&
        lengths.max_length <= max_seq_len &&
        seq_lens.shape(0) + 1 == cu_seqlens_q.shape(0);
    const bool whole_decode = shaped &&
        lengths.num_requests == query.shape(0) &&
        lengths.num_requests == seq_lens.shape(0);
    // Or the leading ordinary decode rows of a mixed batch.
    const bool decode_prefix = shaped &&
        lengths.num_requests == num_decode_requests &&
        num_decode_tokens == num_decode_requests &&
        num_decode_requests < seq_lens.shape(0) &&
        lengths.max_length <= max_decode_context_len;
    if (!whole_decode && !decode_prefix) {
      throw std::invalid_argument(
          "gqa_length_plan requires one positive length per "
          "decode row (every row of a decode batch, or the leading ordinary "
          "decode rows of a mixed batch), bounded by max_seq_len and "
          "max_decode_context_len");
    }
  }
  if (sinks != nullptr) {
    // Upstream MLX refuses the same combination
    // (mlx_lm/models/base.py: "Quantized SDPA does not support attention
    // sinks"), and the TurboQuant reduce already owns the deferred inverse
    // FWHT, so folding a sink there would need its own derivation.  Reject
    // rather than silently drop the sink term.
    if (use_turboquant) {
      throw std::invalid_argument(
          "attention sinks are not supported with TurboQuant quantized KV; "
          "pass sinks=None or disable TurboQuant for this layer");
    }
    if (sinks->ndim() != 1) {
      throw std::invalid_argument(
          "sinks must be 1-D with one entry per query head, got ndim=" +
          std::to_string(sinks->ndim()));
    }
    const int num_q_heads = static_cast<int>(query.shape(1));
    if (static_cast<int>(sinks->shape(0)) != num_q_heads) {
      throw std::invalid_argument(
          "sinks must have one entry per query head (" +
          std::to_string(num_q_heads) + "), got " +
          std::to_string(sinks->shape(0)));
    }
    if (sinks->dtype() != float32) {
      throw std::invalid_argument(
          "sinks must be float32; the kernel reads them as device float and "
          "folds them into a float32 softmax accumulator");
    }
  }
  if (mm_prefix_ranges != nullptr) {
    // Every routing condition of dispatch_paged_attention_v2_online that
    // would bypass the tiled kernel is rejected here, eagerly, so a caller
    // gets a ValueError instead of a silently causal image block.
    if (use_turboquant) {
      throw std::invalid_argument(
          "mm_prefix ranges are not supported with TurboQuant quantized KV; "
          "the Gemma 4 vision sidecar refuses TurboQuant at load time");
    }
    if (mm_prefix_ranges->dtype() != int32) {
      throw std::invalid_argument("mm_prefix_ranges must be int32");
    }
    const int total_q = static_cast<int>(query.shape(0));
    if (mm_prefix_ranges->ndim() != 2
        || static_cast<int>(mm_prefix_ranges->shape(0)) != total_q
        || mm_prefix_ranges->shape(1) != 2) {
      throw std::invalid_argument(
          "mm_prefix_ranges must have shape (query rows, 2) = (" +
          std::to_string(total_q) + ", 2)");
    }
    const int num_segments = static_cast<int>(cu_seqlens_q.shape(0)) - 1;
    const int head_size_q = static_cast<int>(query.shape(2));
    if (query.dtype() == float32 || query.dtype() != key_cache.dtype()
        || window_seqlen_q > 1 || total_q <= num_segments
        || !kernels::select_tile_config(head_size_q)) {
      throw std::invalid_argument(
          "mm_prefix ranges need the tiled prefill kernel: a non-float32 "
          "query matching the KV cache dtype, at least one multi-token "
          "segment, no spec-decode verification window and a head size in "
          "{64, 96, 128, 256, 512}");
    }
  }
  // window_seqlen_q must equal the longest verification segment: window-mode
  // threadgroups only exist for ceil(window_seqlen_q / kWindowRows)
  // sub-windows per segment, so an understated value leaves the tail rows of
  // a longer segment unwritten (garbage logits, no error), and an overstated
  // one dispatches empty threadgroups.  Only the spec-verify path passes a
  // window hint and its cu_seqlens_q is a small host-built array, so
  // materializing it to check the real segment lengths is cheap, and the
  // plain-decode path (window_seqlen_q == 1) skips the block entirely.
  if (window_seqlen_q < 1) {
    throw std::invalid_argument(
        "window_seqlen_q must be >= 1 (1 = per-token decode), got " +
        std::to_string(window_seqlen_q) +
        "; a non-positive hint would silently select non-window routing");
  }
  if (window_seqlen_q > 1) {
    const int head_size_q = static_cast<int>(query.shape(2));
    if (head_size_q > kWindowMaxHeadSize) {
      throw std::invalid_argument(
          "window_seqlen_q=" + std::to_string(window_seqlen_q) +
          " requires head_size <= " + std::to_string(kWindowMaxHeadSize) +
          ", got " + std::to_string(head_size_q) +
          "; wider heads must keep the expanded per-token verify layout "
          "(window-mode register state scales with rows * head_size)");
    }
    array cu = cu_seqlens_q;
    cu.eval();
    if (cu.dtype() != int32 || cu.ndim() != 1 || !cu.flags().row_contiguous) {
      throw std::invalid_argument(
          "cu_seqlens_q must be int32 for window-mode validation and a contiguous vector");
    }
    const int32_t* cu_data = cu.data<int32_t>();
    const int num_segments = static_cast<int>(cu.shape(0)) - 1;
    const int total_q = static_cast<int>(query.shape(0));
    if (num_segments < 1 || cu_data[0] != 0 ||
        cu_data[num_segments] != total_q) {
      throw std::invalid_argument(
          "cu_seqlens_q must start at 0 and end at the query row count (" +
          std::to_string(total_q) + "), got " +
          std::to_string(num_segments) + " segment(s)");
    }
    const bool packed_prefix = packed_verify_partition >= 0 &&
        num_decode_requests > 0 && num_decode_requests < num_segments;
    const int windows = packed_prefix ? num_decode_requests : num_segments;
    if (packed_prefix) {
      if (num_decode_tokens != cu_data[windows] ||
          max_decode_context_len <= 0 || max_decode_context_len > max_seq_len ||
          seq_lens.ndim() != 1 || seq_lens.shape(0) != num_segments ||
          seq_lens.dtype() != int32 || !seq_lens.flags().row_contiguous)
        throw std::invalid_argument("invalid packed verification prefix metadata");
      // Both length arrays are small, host-built metadata. An underestimated
      // bound would silently truncate the prefix's split-KV grid.
      array lens = seq_lens;
      lens.eval();
      const auto* kv = lens.data<int32_t>();
      for (int i = 0; i < windows; ++i) {
        if (kv[i] > max_decode_context_len || kv[i] < int64_t(cu_data[i + 1]) - cu_data[i])
          throw std::invalid_argument("invalid packed verification prefix KV bound");
      }
    }
    int max_segment = 0;
    for (int i = 0; i < num_segments; ++i) {
      if (cu_data[i + 1] <= cu_data[i] || cu_data[i + 1] > total_q) {
        throw std::invalid_argument(
            "cu_seqlens_q segment " + std::to_string(i) + " is empty (" +
            std::to_string(cu_data[i]) + " -> " + std::to_string(cu_data[i + 1]) +
            "); every window-mode segment needs at least one query row");
      }
      if (i < windows) max_segment = std::max(max_segment, cu_data[i + 1] - cu_data[i]);
    }
    if (max_segment != window_seqlen_q) {
      throw std::invalid_argument(
          "window_seqlen_q=" + std::to_string(window_seqlen_q) +
          " does not match the longest cu_seqlens_q segment (" +
          std::to_string(max_segment) +
          "); an understated value leaves window rows unwritten");
    }
  }
  if (use_turboquant) {
    if (key_scale_cache == nullptr || value_scale_cache == nullptr ||
        key_zero_cache == nullptr || v_centroids == nullptr) {
      throw std::invalid_argument(
          "TurboQuant requires key_scale_cache, value_scale_cache, "
          "key_zero_cache, and v_centroids");
    }
    if (!supports_turboquant_head_size(static_cast<int>(query.shape(2)))) {
      throw std::invalid_argument("TurboQuant requires head_size 64, 128, 256, or 512");
    }
  } else if (is_byte_kv_dtype(key_cache.dtype()) || is_byte_kv_dtype(value_cache.dtype())) {
    throw std::invalid_argument(
        "Byte KV caches require TurboQuant");
  }
  int k_bits = use_turboquant ? get_bits(quant_type) : 8;
  if (packed_verify_partition != -1 && packed_verify_partition != 0 &&
      packed_verify_partition != kernels::kPackedVerifyPartitionSize)
    throw std::invalid_argument("invalid packed verification partition");
  auto prim = std::make_shared<PagedAttentionPrimitive>(
      default_stream(Device::gpu),
      num_kv_heads, scale, softcap,
      block_size, max_seq_len, sliding_window,
      use_turboquant, k_bits, v_bits, window_seqlen_q, sinks != nullptr,
      mm_prefix_ranges != nullptr, num_decode_requests, num_decode_tokens,
      max_decode_context_len, gqa_disabled, force_gqa, lengths,
      nax_split_hint, nax_prefill_split_hint, nax_max_prefill_kv, packed_verify_partition);
  std::vector<array> inputs = {query, key_cache, value_cache,
                               block_tables, seq_lens, cu_seqlens_q};
  if (use_turboquant) {
    inputs.insert(inputs.end(), {*key_scale_cache, *value_scale_cache,
                                 *key_zero_cache, *v_centroids});
  } else if (sinks != nullptr) {
    inputs.push_back(*sinks);
  }
  if (mm_prefix_ranges != nullptr) {
    inputs.push_back(*mm_prefix_ranges);
  }
  return array(query.shape(), query.dtype(), std::move(prim), std::move(inputs));
}

// ---------------------------------------------------------------------------
// tq_encode — fused TurboQuant encode + paged scatter
//
// Replaces the Python turbo_quant_encode() + 5 MLX scatters on the hot path.
// Lives in the v2 library because turboquant.metal is concatenated there.
// Supports all K quants in QUANT_PARAMS: signed 8-bit (q8_0/int8) and
// unsigned {8,5,4,2}-bit (uint8/q5_0/q4_0/int4/uint4/int2/uint2).  V supports
// any v_bits in [1, 8] via the v_centroids buffer.
//
// Wrapped in a proper MLX Primitive so that the five cache writes become
// new MLX-graph nodes with provenance pointing at this primitive.  This is
// critical: paged_attention_primitive runs on a separate command buffer and
// reads the same cache arrays, and the downstream decode step re-reads
// them too.  Without a real graph edge, MLX's scheduler has no idea this
// op must complete before those readers — the primitives submit to their
// encoders out of order and the reader sees uninitialised / in-flight
// bytes (silent GPU fault → EngineCore crash on first real request).
//
// Each of the five outputs aliases the corresponding input cache buffer
// via copy_shared_buffer, so the kernel writes in place (no extra
// allocation) while MLX still gets clean graph provenance.  The caller
// rebinds kv_cache.key_caches[layer_idx] = new_k_cache so the next decode
// step's tq_encode input reads through this primitive's output.
// ---------------------------------------------------------------------------

struct TQEncodePlan {
  std::string kernel_name;
  std::string hash_name;
  int k_bits;
  int v_bits;
  bool k_signed;
  int grid_x;
  int grid_y;
  int threads_x;
};

static TQEncodePlan make_tq_encode_plan(
    Dtype dtype, int num_tokens, int num_kv_heads, int head_size,
    int k_bits, int v_bits, bool k_signed) {
  auto kv_dt = dtype_to_metal(dtype);
  std::string kname = "tq_encode_" + kv_dt +
                      "_hs" + std::to_string(head_size);
  // Function constants control bit widths + signedness used inside the
  // kernel.  The hash name MUST encode them so MLX caches the right
  // specialization per (k_bits, k_signed, v_bits) tuple.
  std::string hash_name = kname +
      "_kb" + std::to_string(k_bits) +
      "_ks" + (k_signed ? "1" : "0") +
      "_vb" + std::to_string(v_bits);
  return {std::move(kname), std::move(hash_name), k_bits, v_bits, k_signed,
          num_tokens, num_kv_heads, head_size};
}

class TQEncodePrimitive : public Primitive {
 public:
  TQEncodePrimitive(Stream stream, int v_bits, int k_bits, bool k_signed)
      : Primitive(stream),
        v_bits_(v_bits),
        k_bits_(k_bits),
        k_signed_(k_signed) {}

  void eval_cpu(
      const std::vector<array>&,
      std::vector<array>&) override {
    throw std::runtime_error("TQEncodePrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    // inputs:  0=key, 1=value,
    //          2=key_cache_in, 3=value_cache_in,
    //          4=key_scale_in, 5=value_scale_in, 6=key_zero_in,
    //          7=slot_mapping, 8=v_centroids
    // outputs: 0=new_key_cache, 1=new_value_cache,
    //          2=new_key_scale, 3=new_value_scale, 4=new_key_zero

    // Alias each output onto the corresponding input cache buffer.  The
    // kernel writes in place — the aliasing simply gives the output a
    // distinct graph identity (new ArrayDesc with primitive = this) while
    // sharing the underlying Metal buffer.  After eval, Python rebinds
    // kv_cache.<cache>[layer_idx] = outputs[i], so subsequent ops naturally
    // depend on this primitive via the MLX graph.
    outputs[0].copy_shared_buffer(inputs[2]);
    outputs[1].copy_shared_buffer(inputs[3]);
    outputs[2].copy_shared_buffer(inputs[4]);
    outputs[3].copy_shared_buffer(inputs[5]);
    outputs[4].copy_shared_buffer(inputs[6]);

    const array& key          = inputs[0];
    const array& value        = inputs[1];
    const array& slot_mapping = inputs[7];
    const array& v_centroids  = inputs[8];

    auto s = stream();
    auto& d = metal::device(s.device);

    // key shape: [num_tokens, num_kv_heads, head_size]
    int num_tokens   = static_cast<int>(key.shape(0));
    int num_kv_heads = static_cast<int>(key.shape(1));
    int head_size    = static_cast<int>(key.shape(2));
    int block_size   = static_cast<int>(inputs[2].shape(1));

    auto plan = make_tq_encode_plan(
        key.dtype(), num_tokens, num_kv_heads, head_size,
        k_bits_, v_bits_, k_signed_);

    auto* lib = d.get_library("paged_attention_v2_kern");
    auto* kernel = d.get_kernel(
        plan.kernel_name, lib, plan.hash_name,
        {{&plan.k_bits,   MTL::DataType::DataTypeInt,  NS::UInteger(80)},
         {&plan.k_signed, MTL::DataType::DataTypeBool, NS::UInteger(81)},
         {&plan.v_bits,   MTL::DataType::DataTypeInt,  NS::UInteger(90)}});

    int32_t num_kv_heads_i = static_cast<int32_t>(num_kv_heads);
    int32_t block_size_i   = static_cast<int32_t>(block_size);

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(key,                0);
    enc.set_input_array(value,              1);
    enc.set_output_array(outputs[0],        2);
    enc.set_output_array(outputs[1],        3);
    enc.set_output_array(outputs[2],        4);
    enc.set_output_array(outputs[3],        5);
    enc.set_output_array(outputs[4],        6);
    enc.set_input_array(slot_mapping,       7);
    enc.set_input_array(v_centroids,        8);
    enc.set_bytes(num_kv_heads_i,           9);
    enc.set_bytes(block_size_i,             10);
    int64_t k_block_stride = inputs[2].strides()[0];
    int64_t v_block_stride = inputs[3].strides()[0];
    int64_t scale_block_stride = inputs[4].strides()[0];
    enc.set_bytes(k_block_stride, 11);
    enc.set_bytes(v_block_stride, 12);
    enc.set_bytes(scale_block_stride, 13);
    int64_t k_head_stride = inputs[2].strides()[2];
    int64_t v_head_stride = inputs[3].strides()[2];
    int64_t scale_head_stride = inputs[4].strides()[2];
    enc.set_bytes(k_head_stride, 14);
    enc.set_bytes(v_head_stride, 15);
    enc.set_bytes(scale_head_stride, 16);

    enc.dispatch_threadgroups(
        MTL::Size::Make(plan.grid_x, plan.grid_y, 1),
        MTL::Size::Make(plan.threads_x, 1, 1));

    // Intentionally no add_temporary: inside a primitive, MLX's evaluator
    // manages array lifetimes via the completion handler.  add_temporary
    // here would strip outputs[0..4] from the encoder's tracking and
    // silently defeat the fence for downstream primitives.
  }

  const char* name() const override { return "TQEncode"; }

  bool is_equivalent(const Primitive& other) const override {
    auto* rhs = dynamic_cast<const TQEncodePrimitive*>(&other);
    return rhs && rhs->v_bits_   == v_bits_
               && rhs->k_bits_   == k_bits_
               && rhs->k_signed_ == k_signed_;
  }

 private:
  int  v_bits_;
  int  k_bits_;
  bool k_signed_;
};

std::tuple<array, array, array, array, array> tq_encode_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& key_scale_cache, const array& value_scale_cache,
    const array& key_zero_cache,
    const array& slot_mapping, const array& v_centroids,
    int v_bits, int k_bits, bool k_signed) {
  // Accept every bit width present in QUANT_PARAMS (2/3/4/5/8).  Signed is
  // only legal at bits=8 because Python stores signed sub-8-bit types as
  // unsigned for packability (e.g. int4 is signed:False in QUANT_PARAMS).
  if (k_bits != 2 && k_bits != 3 && k_bits != 4 && k_bits != 5 && k_bits != 8) {
    throw std::runtime_error(
        "tq_encode: k_bits must be 2, 3, 4, 5, or 8 (got " +
        std::to_string(k_bits) + ")");
  }
  if (k_signed && k_bits != 8) {
    throw std::runtime_error(
        "tq_encode: signed K is only supported at k_bits=8 "
        "(matches QUANT_PARAMS in turboquant.py).");
  }
  int head_size = static_cast<int>(key.shape(2));
  if (!supports_turboquant_head_size(head_size)) {
    throw std::runtime_error(
        "tq_encode: head_size must be 64, 128, 256, or 512 (got " +
        std::to_string(head_size) + ")");
  }

  auto prim = std::make_shared<TQEncodePrimitive>(
      default_stream(Device::gpu), v_bits, k_bits, k_signed);

  auto outputs = array::make_arrays(
      {key_cache.shape(), value_cache.shape(),
       key_scale_cache.shape(), value_scale_cache.shape(),
       key_zero_cache.shape()},
      {key_cache.dtype(), value_cache.dtype(),
       key_scale_cache.dtype(), value_scale_cache.dtype(),
       key_zero_cache.dtype()},
      prim,
      {key, value,
       key_cache, value_cache,
       key_scale_cache, value_scale_cache, key_zero_cache,
       slot_mapping, v_centroids});
  return std::make_tuple(
      std::move(outputs[0]), std::move(outputs[1]), std::move(outputs[2]),
      std::move(outputs[3]), std::move(outputs[4]));
}

// ---------------------------------------------------------------------------
// reshape_and_cache — fused K/V paged scatter (non-quantized fp16/bf16/fp32)
//
// Replaces the two per-layer MLX scatters on the standard decode path
// (flat_k[slot_mapping] = k_3d; flat_v[slot_mapping] = v_3d) with one fused
// Metal dispatch that writes both K and V into the paged cache by slot_mapping,
// wiring up the pre-existing reshape_and_cache.metal kernel. Same in-place
// aliasing pattern as TQEncodePrimitive so the writes carry graph provenance
// for the downstream paged_attention read.
// ---------------------------------------------------------------------------

struct ReshapeAndCachePlan {
  std::string kernel_name;
  int grid_x;
  int threads_x;
};

static ReshapeAndCachePlan make_reshape_and_cache_plan(
    Dtype dtype, int num_tokens, int num_kv_heads, int head_size) {
  std::string kname = kernels::reshape_and_cache_name(dtype_to_metal(dtype));
  return {std::move(kname), num_tokens, std::min(num_kv_heads * head_size, 256)};
}

class ReshapeAndCachePrimitive : public Primitive {
 public:
  explicit ReshapeAndCachePrimitive(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("ReshapeAndCachePrimitive only supports GPU");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    // inputs:  0=key, 1=value, 2=key_cache_in, 3=value_cache_in, 4=slot_mapping
    // outputs: 0=new_key_cache, 1=new_value_cache (alias inputs 2,3 in place)
    outputs[0].copy_shared_buffer(inputs[2]);
    outputs[1].copy_shared_buffer(inputs[3]);

    const array& key          = inputs[0];
    const array& value        = inputs[1];
    const array& slot_mapping = inputs[4];

    auto s = stream();
    auto& d = metal::device(s.device);

    // key shape: [num_tokens, num_kv_heads, head_size]
    int num_tokens   = static_cast<int>(key.shape(0));
    int num_kv_heads = static_cast<int>(key.shape(1));
    int head_size    = static_cast<int>(key.shape(2));
    // cache shape: [num_blocks, block_size, num_kv_heads, head_size]
    int block_size   = static_cast<int>(inputs[2].shape(1));

    auto plan = make_reshape_and_cache_plan(
        key.dtype(), num_tokens, num_kv_heads, head_size);

    auto* lib = d.get_library("paged_attention_v2_kern");
    auto* kernel = d.get_kernel(plan.kernel_name, lib);

    int32_t key_stride_i   = static_cast<int32_t>(num_kv_heads * head_size);
    int32_t value_stride_i = key_stride_i;
    int32_t num_heads_i    = static_cast<int32_t>(num_kv_heads);
    int32_t head_size_i    = static_cast<int32_t>(head_size);
    int32_t block_size_i   = static_cast<int32_t>(block_size);

    auto& enc = kv_cache_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(key,          0);
    enc.set_input_array(value,        1);
    enc.set_output_array(outputs[0],  2);
    enc.set_output_array(outputs[1],  3);
    enc.set_input_array(slot_mapping, 4);
    enc.set_bytes(key_stride_i,   7);
    enc.set_bytes(value_stride_i, 8);
    enc.set_bytes(num_heads_i,    9);
    enc.set_bytes(head_size_i,    10);
    enc.set_bytes(block_size_i,   11);
    int64_t cache_block_stride = inputs[2].strides()[0];
    int64_t cache_token_stride = inputs[2].strides()[1];
    int64_t cache_head_stride = inputs[2].strides()[2];
    enc.set_bytes(cache_block_stride, 12);
    enc.set_bytes(cache_token_stride, 13);
    enc.set_bytes(cache_head_stride, 14);

    enc.dispatch_threadgroups(
        MTL::Size::Make(plan.grid_x, 1, 1),
        MTL::Size::Make(plan.threads_x, 1, 1));
  }

  const char* name() const override { return "ReshapeAndCache"; }

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const ReshapeAndCachePrimitive*>(&other) != nullptr;
  }
};

std::tuple<array, array> reshape_and_cache_primitive_fn(
    const array& key, const array& value,
    const array& key_cache, const array& value_cache,
    const array& slot_mapping) {
  const auto dtype = key.dtype();
  if ((dtype != float16 && dtype != bfloat16 && dtype != float32) ||
      value.dtype() != dtype || key_cache.dtype() != dtype || value_cache.dtype() != dtype) {
    throw std::invalid_argument("reshape_and_cache requires matching fp16, bf16, or fp32 dtypes");
  }
  auto prim = std::make_shared<ReshapeAndCachePrimitive>(
      default_stream(Device::gpu));
  auto outputs = array::make_arrays(
      {key_cache.shape(), value_cache.shape()},
      {key_cache.dtype(), value_cache.dtype()},
      prim,
      {key, value, key_cache, value_cache, slot_mapping});
  return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]));
}
