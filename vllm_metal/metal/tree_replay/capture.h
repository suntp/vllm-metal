#pragma once
// SPDX-License-Identifier: Apache-2.0
// Local MLX 0.32.5 experiment, confined to the current Program evaluation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <unordered_map>
using namespace mlx::core;
enum class Kind { Pipeline, Buffer, Bytes, Local, Barrier, Groups, Threads };
struct Recorded {
  Kind kind;
  uintptr_t object = 0;
  size_t offset = 0, index = 0;
  MTL::Size grid{}, group{};
};
struct Commands {
  std::vector<Recorded> records;
  std::vector<char> bytes;
  std::vector<NS::SharedPtr<MTL::ComputePipelineState>> kernels;
  bool ok = true;
  size_t launches = 0;
};
#include "indirect.h"
@interface QwenTreeRecorder : NSObject {
@public
  id<MTLComputeCommandEncoder> base;
  Commands *commands;
}
@end
@implementation QwenTreeRecorder
- (id)forwardingTargetForSelector:(SEL)s {
  commands->ok = false;
  fprintf(stderr, "DFlash2 unsupported %s\n", sel_getName(s));
  return base;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
  auto *p = (MTL::ComputePipelineState *)state;
  commands->kernels.emplace_back(NS::RetainPtr(p));
  commands->records.push_back({Kind::Pipeline, (uintptr_t)p});
  [base setComputePipelineState:state];
}
- (void)setBuffer:(id<MTLBuffer>)buf
           offset:(NSUInteger)off
          atIndex:(NSUInteger)index {
  commands->records.push_back({Kind::Buffer, (uintptr_t)buf, off, index});
  [base setBuffer:buf offset:off atIndex:index];
}
- (void)setBytes:(const void *)v
          length:(NSUInteger)n
         atIndex:(NSUInteger)index {
  auto &x = commands->bytes;
  commands->records.push_back({Kind::Bytes, x.size(), n, index});
  x.insert(x.end(), (const char *)v, (const char *)v + n);
  [base setBytes:v length:n atIndex:index];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)index {
  commands->records.push_back({Kind::Local, 0, n, index});
  [base setThreadgroupMemoryLength:n atIndex:index];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
  commands->records.push_back({Kind::Barrier, (uintptr_t)scope});
  [base memoryBarrierWithScope:scope];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)b {
  commands->records.push_back({Kind::Threads,
                               0,
                               0,
                               0,
                               {g.width, g.height, g.depth},
                               {b.width, b.height, b.depth}});
  commands->launches++;
  [base dispatchThreads:g threadsPerThreadgroup:b];
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)b {
  commands->records.push_back({Kind::Groups,
                               0,
                               0,
                               0,
                               {g.width, g.height, g.depth},
                               {b.width, b.height, b.depth}});
  commands->launches++;
  [base dispatchThreadgroups:g threadsPerThreadgroup:b];
}
@end

struct CaptureScope {
  metal::CommandEncoder &enc;
  NS::SharedPtr<MTL::ComputeCommandEncoder> old;
  QwenTreeRecorder *proxy = nullptr;
  Commands &log;
  CaptureScope(metal::CommandEncoder &e, Commands &c) : enc(e), log(c) {
    auto *real = enc.get_command_encoder();
    old = enc.encoder_;
    proxy = [QwenTreeRecorder new];
    proxy->base = (id<MTLComputeCommandEncoder>)real;
    proxy->commands = &c;
    enc.encoder_ = NS::TransferPtr((MTL::ComputeCommandEncoder *)proxy);
  }
  ~CaptureScope() {
    if (enc.encoder_.get() == (MTL::ComputeCommandEncoder *)proxy)
      enc.encoder_ = old;
    else
      log.ok = false;
  }
};
// A tape owns only unpublished scratch. Allocate externally visible outputs
// on every replay. Never rebind a buffer when a view or alias no longer
// matches.
struct NativeTape {
  struct Input {
    Strides strides;
    int64_t offset;
    size_t length, slot;
  };
  struct Output {
    Strides strides;
    array::Flags flags;
    int64_t offset;
    size_t size, slot;
  };
  std::vector<Input> inputs;
  std::vector<Output> outputs;
  std::vector<array> scratch;
  std::vector<size_t> allocation;
  std::vector<const MTL::Buffer *> handles;
  Commands log;
  std::shared_ptr<IndirectPlan> indirect=std::make_shared<IndirectPlan>();
  std::shared_ptr<std::vector<std::shared_ptr<array::Data>>> constants;
  bool ready = false, disabled = false;
  size_t hits = 0;
  static uintptr_t ptr(const array &a) { return (uintptr_t)a.buffer().ptr(); }
  // Reuse only private GPU-written temporary buffers. Inputs, weights and
  // published views have already been assigned slots before scratch begins.
  // Metal binds buffers before emitting the dependency barrier. Charge
  // each binding to the dispatch that actually uses it.
  void compact_scratch(size_t first, metal::CommandEncoder &enc) {
    struct Span {
      size_t first_use = SIZE_MAX;
      size_t last_use = 0;
    };
    std::vector<Span> spans(scratch.size());
    size_t epoch = 0, start = 0;
    for (size_t i = 0; i < log.records.size(); ++i) {
      const auto kind = log.records[i].kind;
      if (kind == Kind::Barrier)
        ++epoch;
      if (kind != Kind::Groups && kind != Kind::Threads)
        continue;
      for (; start < i; ++start) {
        const auto &binding = log.records[start];
        if (binding.kind != Kind::Buffer || binding.object < first)
          continue;
        auto &span = spans.at(binding.object - first);
        span.first_use = std::min(span.first_use, epoch);
        span.last_use = epoch;
      }
    }
    std::vector<size_t> order, remap(scratch.size());
    for (size_t j = 0; j < scratch.size(); ++j)
      order.push_back(j);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return spans[a].first_use < spans[b].first_use;
    });
    std::vector<array> storage;
    std::vector<size_t> ends;
    for (auto j : order) {
      auto &a = scratch[j];
      const size_t bytes = ((MTL::Buffer *)ptr(a))->length();
      const auto &life = spans[j];
      const bool reusable = life.first_use != SIZE_MAX &&
          enc.all_outputs_.count(a.buffer().ptr());
      size_t slot = storage.size();
      if (reusable) {
        for (size_t k = 0; k < storage.size(); ++k) {
          if (ends[k] < life.first_use &&
              ((MTL::Buffer *)ptr(storage[k]))->length() == bytes) {
            slot = k;
            break;
          }
        }
      }
      if (slot == storage.size()) {
        storage.push_back(std::move(a));
        ends.push_back(SIZE_MAX);
      }
      if (reusable)
        ends[slot] = life.last_use;
      remap[j] = first + slot;
    }
    for (auto &binding : log.records)
      if (binding.kind == Kind::Buffer && binding.object >= first)
        binding.object = remap.at(binding.object - first);
    scratch = std::move(storage);
  }
  void seal(const std::vector<array> &in, const std::vector<array> &out,
            const std::vector<array> &values, metal::CommandEncoder &enc,
            size_t tmp) {
    disabled = true;
    if (!log.ok || !log.launches)
      return;
    std::unordered_map<uintptr_t, size_t> ids;
    auto bind = [&](const array &a) { return ids.emplace(ptr(a), ids.size()); };
    for (const auto &a : in) {
      auto [j, added] = bind(a);
      inputs.push_back({a.strides(), a.offset(), a.data_size(), j->second});
    }
    for (const auto &a : out) {
      auto [j, added] = bind(a);
      if (added)
        allocation.push_back(((MTL::Buffer *)ptr(a))->length());
      if (a.offset() % a.itemsize())
        return;
      outputs.push_back(
          {a.strides(), a.flags(), a.offset(), a.data_size(), j->second});
    }
    auto hold = [&](const array &a) {
      if (!ptr(a) || !bind(a).second)
        return;
      array b(a.shape(), a.dtype(), nullptr, {});
      b.copy_shared_buffer(a);
      b.set_status(array::evaluated);
      scratch.push_back(std::move(b));
    };
    for (const auto &v : values)
      hold(v);
    for (size_t i = tmp; i < enc.temporaries_.size(); i++)
      hold(enc.temporaries_[i]);
    for (auto &cmd : log.records)
      if (cmd.kind == Kind::Buffer) {
        auto it = ids.find(cmd.object);
        if (it == ids.end()) {
          fprintf(stderr, "DFlash2 untracked Metal binding, fallback\n");
          scratch.clear();
          return;
        }
        cmd.object = it->second;
      }
    const size_t first = ids.size() - scratch.size();
    compact_scratch(first, enc);
    handles.resize(first + scratch.size());
    ready = true;
    disabled = false;
  }
  bool replay(const std::vector<array> &in, const std::vector<array> &fixed,
              std::vector<array> &out, metal::CommandEncoder &enc) {
    if (!ready)
      return false;
    // Validate all inputs before the first Metal call. A different aliasing
    // pattern falls back to the MLX graph without dispatching partial work.
    std::vector<const array *> bound;
    bound.reserve(handles.size());
    for (size_t j = 0; j < in.size(); j++) {
      auto &a = in[j];
      auto &s = inputs[j];
      if (s.strides != a.strides() || s.length != a.data_size() ||
          s.offset != a.offset())
        return false;
      if (s.slot == bound.size())
        bound.push_back(&a);
      else if (ptr(*bound[s.slot]) != ptr(a))
        return false;
    }
    const size_t dynamic = bound.size();
    if (!constants) {
      constants = std::make_shared<std::vector<std::shared_ptr<array::Data>>>();
      for (auto &a : fixed)
        constants->push_back(a.data_shared_ptr());
    }
    for (size_t j = 0; j < fixed.size(); j++) {
      size_t slot = inputs[j + in.size()].slot;
      if (slot == bound.size())
        bound.push_back(&fixed[j]);
      else if (ptr(*bound[slot]) != ptr(fixed[j]))
        return false;
    }
    const size_t n = bound.size();
    std::vector<array> alloc;
    alloc.reserve(allocation.size());
    for (size_t bytes : allocation) {
      array a({1}, mlx::core::uint8, nullptr, {});
      a.set_data(allocator::malloc(bytes));
      a.set_status(array::evaluated);
      alloc.push_back(std::move(a));
      bound.push_back(&alloc.back());
    }
    for (auto &a : scratch)
      bound.push_back(&a);
    for (size_t i = 0; i < out.size(); i++) {
      auto &y = out[i];
      auto &s = outputs[i];
      auto &a = *bound[s.slot];
      y.copy_shared_buffer(a, s.strides, s.flags, s.size,
                           (s.offset - a.offset()) / y.itemsize());
    }
    std::vector<std::shared_ptr<array::Data>> keep;
    keep.reserve(bound.size() - n);
    for (size_t i = 0; i < bound.size(); i++) {
      auto &a = *bound[i];
      handles[i] = (MTL::Buffer *)ptr(a);
      enc.all_inputs_.insert(a.buffer().ptr());
      if (i >= n) {
        enc.all_outputs_.insert(a.buffer().ptr());
        keep.push_back(a.data_shared_ptr());
      }
    }
    auto *e = enc.get_command_encoder();
    // Order the previous and next MLX dispatches around this pass. The
    // recorded barriers inside the pass preserve dependencies between layers.
    e->memoryBarrier(MTL::BarrierScopeBuffers);
    bool issued=false;
    @try { issued=indirect->issue(log,e,handles,dynamic,n,allocation.size()); } @catch (NSException* err) {
      fprintf(stderr,"ICB submit error %s\n",[[err reason] UTF8String]); throw std::runtime_error("ICB submit failed");
    }
    if(!issued)for (auto &c : log.records) {
      switch (c.kind) {
      case Kind::Pipeline:
        e->setComputePipelineState((MTL::ComputePipelineState *)c.object);
        break;
      case Kind::Buffer:
        e->setBuffer(handles[c.object], c.offset, c.index);
        break;
      case Kind::Bytes:
        e->setBytes(log.bytes.data() + c.object, c.offset, c.index);
        break;
      case Kind::Local:
        e->setThreadgroupMemoryLength(c.offset, c.index);
        break;
      case Kind::Groups:
        e->dispatchThreadgroups(c.grid, c.group);
        break;
      case Kind::Threads:
        e->dispatchThreads(c.grid, c.group);
        break;
      case Kind::Barrier:
        e->memoryBarrier((MTL::BarrierScope)c.object);
        break;
      }
    }
    e->memoryBarrier(MTL::BarrierScopeBuffers);
    if(issued){
      enc.get_command_buffer()->addCompletedHandler(MTL::HandlerFunction(
         [icb=indirect](MTL::CommandBuffer*){icb->busy.store(false);}));
      if(hits==1||hits==99)fprintf(stderr,"ICB active %zu\n",log.launches);
    }
    enc.buffer_ops_ += log.launches;
    enc.get_command_buffer()->addCompletedHandler(MTL::HandlerFunction(
        [constant_memory = constants,
         keep = std::move(keep)](MTL::CommandBuffer *) {}));
    ++hits;
    return true;
  }
};
