// SPDX-License-Identifier: Apache-2.0
// Observe Metal in one subprocess. Associate counts with the objects actually
// used, so the probe distinguishes queues, command buffers, and residency sets.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "mlx/backend/metal/device.h"
#include <algorithm>
#include <mutex>

using namespace mlx::core;

static std::mutex probe_mutex;
static id<MTLResidencySet> observed_set;
static unsigned buffer_uses, max_uses;
static char attached_sets, uses, requests, endings;

static id<MTLCommandBuffer> current_buffer() {
  auto stream = default_stream(Device::gpu);
  auto* buffer = metal::get_command_encoder(stream).get_command_buffer();
  return (__bridge id<MTLCommandBuffer>)(void*)buffer;
}

static unsigned count(id object, const void* key) {
  return [objc_getAssociatedObject(object, key) unsignedIntValue];
}

static unsigned increment(id object, const void* key) {
  unsigned next = count(object, key) + 1;
  objc_setAssociatedObject(object, key, @(next), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  return next;
}

static void record_queue_sets(id queue, id<MTLResidencySet> const* sets, NSUInteger n) {
  std::lock_guard lock(probe_mutex);
  NSMutableSet* attached = objc_getAssociatedObject(queue, &attached_sets);
  if (!attached) {
    attached = [NSMutableSet set];
    objc_setAssociatedObject(queue, &attached_sets, attached, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  }
  for (NSUInteger i = 0; i < n; ++i) [attached addObject:sets[i]];
}

static void observe_lifetime(Class cls, SEL sel, char* key) {
  Method method = class_getInstanceMethod(cls, sel);
  auto original = reinterpret_cast<void (*)(id, SEL)>(method_getImplementation(method));
  method_setImplementation(method, imp_implementationWithBlock(^(id set) {
    { std::lock_guard lock(probe_mutex); increment(set, key); }
    original(set, sel);
  }));
}

extern "C" void observe_kv_residency() {
  id<MTLCommandBuffer> buffer = current_buffer();
  Class queue_cls = [buffer.commandQueue class];
  SEL add = @selector(addResidencySet:);
  Method one = class_getInstanceMethod(queue_cls, add);
  using SetMethod = void (*)(id, SEL, id<MTLResidencySet>);
  auto add_one = reinterpret_cast<SetMethod>(method_getImplementation(one));
  method_setImplementation(one, imp_implementationWithBlock(^(id queue, id<MTLResidencySet> set) {
    id<MTLResidencySet> sets[] = {set};
    record_queue_sets(queue, sets, 1);
    add_one(queue, add, set);
  }));
  SEL add_many = @selector(addResidencySets:count:);
  Method many = class_getInstanceMethod(queue_cls, add_many);
  using SetsMethod = void (*)(id, SEL, id<MTLResidencySet> const*, NSUInteger);
  auto add_all = reinterpret_cast<SetsMethod>(method_getImplementation(many));
  method_setImplementation(many, imp_implementationWithBlock(
      ^(id queue, id<MTLResidencySet> const* sets, NSUInteger n) {
        record_queue_sets(queue, sets, n);
        add_all(queue, add_many, sets, n);
      }));

  SEL use = @selector(useResidencySet:);
  Method method = class_getInstanceMethod([buffer class], use);
  auto use_set = reinterpret_cast<SetMethod>(method_getImplementation(method));
  method_setImplementation(method, imp_implementationWithBlock(^(id cmd, id<MTLResidencySet> set) {
    {
      std::lock_guard lock(probe_mutex);
      observed_set = set;
      ++buffer_uses;
      max_uses = std::max(max_uses, increment(cmd, &uses));
    }
    use_set(cmd, use, set);
  }));
  auto* descriptor = [[MTLResidencySetDescriptor alloc] init];
  id<MTLResidencySet> sample = [buffer.device newResidencySetWithDescriptor:descriptor error:nil];
  observe_lifetime([sample class], @selector(requestResidency), &requests);
  observe_lifetime([sample class], @selector(endResidency), &endings);
}

// MLX's test hook scales its normal allocation policy down to a few KiB.
extern "C" void set_small_mlx_sets() {
  metal::device(Device::gpu).residency_sets().set_max_bytes_per_set(16384);
}
extern "C" unsigned mlx_set_count() {
  return metal::device(Device::gpu).residency_sets().num_sets();
}
extern "C" unsigned queue_set_count() {
  id queue = current_buffer().commandQueue;
  std::lock_guard lock(probe_mutex);
  return (unsigned)[(NSSet*)objc_getAssociatedObject(queue, &attached_sets) count];
}
extern "C" unsigned kv_buffer_uses() { std::lock_guard lock(probe_mutex); return buffer_uses; }
extern "C" unsigned max_uses_per_buffer() { std::lock_guard lock(probe_mutex); return max_uses; }
extern "C" unsigned kv_requests() { std::lock_guard lock(probe_mutex); return count(observed_set, &requests); }
extern "C" unsigned kv_endings() { std::lock_guard lock(probe_mutex); return count(observed_set, &endings); }
extern "C" unsigned kv_registered_buffers() {
  std::lock_guard lock(probe_mutex);
  return (unsigned)observed_set.allocationCount;
}
