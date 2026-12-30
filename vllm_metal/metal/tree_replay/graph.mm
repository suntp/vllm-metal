// SPDX-License-Identifier: Apache-2.0
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "mlx/mlx.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

#include "capture.h"
#include "tree_indices.h"

using namespace mlx::core;
struct Dispatch {
  std::shared_ptr<Primitive> op;
  std::vector<size_t> src;
  std::vector<Shape> shapes;
  std::vector<Dtype> types;
};
class Program : public Primitive {
public:
  explicit Program(Stream s) : Primitive(s) {}
  const char *name() const override { return "DFlashVerification"; }
  std::vector<Dispatch> ops;
  NativeTape tape;
  std::vector<array> parameters;
  std::vector<size_t> results;
  size_t slots = 0;
  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Metal required");
  }
  void eval_gpu(const std::vector<array> &in,
                std::vector<array> &out) override {
    auto &encoder = metal::get_command_encoder(stream());
    if (tape.replay(in, parameters, out, encoder))
      return;
    std::vector<array> expanded;
    if (!parameters.empty()) {
      expanded.reserve(in.size() + parameters.size());
      expanded.insert(expanded.end(), in.begin(), in.end());
      expanded.insert(expanded.end(), parameters.begin(), parameters.end());
    }
    encode(parameters.empty() ? in : expanded, out, encoder);
  }
  void encode(const std::vector<array> &in, std::vector<array> &out,
              metal::CommandEncoder &encoder) {
    size_t tmp = encoder.temporaries_.size();
    std::optional<CaptureScope> capture;
    if (!tape.disabled && !tape.ready)
      capture.emplace(encoder, tape.log);
    std::vector<array> values;
    values.reserve(slots);
    std::vector<array> args;
    for (auto &call : ops) {
      args.clear();
      for (auto index : call.src)
        args.push_back(index < in.size() ? in[index]
                                         : values.at(index - in.size()));
      auto dest = array::make_arrays(call.shapes, call.types, call.op, args);
      call.op->eval_gpu(args, dest);
      dest.front().detach();
      for (auto &a : dest) {
        a.set_status(array::evaluated);
        values.push_back(std::move(a));
      }
    }
    for (size_t i = 0; i < out.size(); i++) {
      auto index = results[i];
      out[i].copy_shared_buffer(
          index < in.size() ? in[index] : values.at(index - in.size()));
    }
    if (capture) {
      capture.reset();
      tape.seal(in, out, values, encoder, tmp);
    }
    // A view can alias an external input, and graph outputs are consumed by
    // subsequent encoders. Marking such data as temporary drops MLX fences.
    std::vector<std::shared_ptr<array::Data>> retained;
    retained.reserve(values.size());
    for (auto &a : values)
      retained.push_back(a.data_shared_ptr());
    encoder.get_command_buffer()->addCompletedHandler(MTL::HandlerFunction(
        [retained = std::move(retained)](MTL::CommandBuffer *) {}));
  }
};
std::vector<array> lower(std::vector<array> roots,
                         std::vector<array> boundary) {
  auto stream = default_stream(Device::gpu);
  auto graph = std::make_shared<Program>(stream);
  std::unordered_map<uintptr_t, size_t> indices;
  std::vector<array> inputs;
  constexpr size_t bit = size_t(1) << 60;
  for (auto &a : boundary)
    indices[a.id()] = bit;
  std::function<size_t(const array &)> visit = [&](const array &a) -> size_t {
    auto it = indices.find(a.id());
    if (it != indices.end() && it->second != bit)
      return it->second;
    if (it != indices.end() || a.status() != array::unscheduled ||
        !a.has_primitive() || a.primitive().stream() != stream) {
      size_t idx = inputs.size();
      inputs.push_back(a);
      return indices[a.id()] = idx;
    }
    Dispatch call;
    call.op = a.primitive_ptr();
    for (auto &p : a.inputs())
      call.src.push_back(visit(p));
    for (auto &r : a.outputs()) {
      call.shapes.push_back(r.shape());
      call.types.push_back(r.dtype());
      indices[r.id()] = bit + (++graph->slots);
    }
    graph->ops.push_back(std::move(call));
    return indices.at(a.id());
  };
  std::vector<Shape> shapes;
  std::vector<Dtype> types;
  for (auto &a : roots) {
    graph->results.push_back(visit(a));
    shapes.push_back(a.shape());
    types.push_back(a.dtype());
  }
  auto fix = [&](auto &refs) {
    for (auto &idx : refs)
      if (idx > bit)
        idx = idx - bit - 1 + inputs.size();
  };
  for (auto &call : graph->ops)
    fix(call.src);
  fix(graph->results);
  return array::make_arrays(shapes, types, graph, inputs);
}
#include <optional>
class Replay {
  struct Pass {
    std::shared_ptr<Program> program;
    std::vector<size_t> sources, targets;
    std::vector<Shape> shapes;
    std::vector<Dtype> types;
  };
  std::vector<Pass> passes;
  const bool split_prefix;
  void partition(size_t count) {
    auto graph = std::static_pointer_cast<Program>(plan);
    size_t n = weights.size() + graph->slots;
    std::vector<size_t> last(n);
    for (size_t i = 0; i < graph->ops.size(); ++i)
      for (auto j : graph->ops[i].src)
        last[j] = i;
    for (auto j : graph->results)
      last[j] = graph->ops.size();
    std::vector<bool> immutable(weights.size(), false);
    for (size_t i = 0; i < weights.size(); i++)
      immutable[i] = weights[i].is_available();
    for (auto [i, j] : args)
      immutable[i] = false;
    size_t next = weights.size();

    // The PLE-dependent prefix can only start once its rows arrive. Issue
    // its first third while the host encodes the remaining recurrent work.
    // Larger target + draft captures instead split at the acceptance boundary.
    size_t split = graph->ops.size();
    if (split_prefix)
      split = (graph->ops.size() + 2) / 3;
    else if (count > 64 && graph->results.size() >= 4) {
      size_t target = graph->results[3];
      size_t slot = weights.size();
      for (size_t i = 0; i < graph->ops.size(); ++i) {
        slot += graph->ops[i].shapes.size();
        if (slot > target) { split = i+1; break; }
      }
    }
    for (size_t start = 0, end = 0; start < graph->ops.size(); start = end) {
      end = std::min(start + count, graph->ops.size());
      if (split_prefix) {
        end = start == 0 ? split : graph->ops.size();
      } else if (count > 64) {
        if (start && start < split) end = split;
        if (start >= split) end = graph->ops.size();
      }
      Pass pass;
      auto prog = std::make_shared<Program>(graph->stream());
      pass.program = prog;
      std::unordered_map<size_t, size_t> bound;
      for (size_t i = start; i < end; i++) {
        for (auto idx : graph->ops[i].src)
          if (idx < next && bound.emplace(idx, bound.size()).second)
            pass.sources.push_back(idx);
      }
      // Keep ready model parameters out of the per-step dependency list.
      // Dynamic page views and state can alias the same physical allocation.
      std::vector<size_t> variable;
      size_t variable_count = 0;
      for (auto j : pass.sources)
        if (j >= weights.size() || !immutable[j])
          variable_count++;
      for (auto j : pass.sources) {
        if (j < weights.size() && immutable[j]) {
          bound[j] = variable_count + prog->parameters.size();
          prog->parameters.push_back(weights[j]);

        } else {
          bound[j] = variable.size();
          variable.push_back(j);
        }
      }
      pass.sources = std::move(variable);
      for (size_t i = start; i < end; i++) {
        Dispatch op = graph->ops[i];
        for (auto &idx : op.src)
          idx = idx < next ? bound.at(idx) : idx - next + bound.size();
        for (size_t t = 0; t < op.shapes.size(); t++) {
          auto index = next + prog->slots++;
          if (last[index] < end)
            continue;
          pass.targets.push_back(index);
          prog->results.push_back(index - next + bound.size());
          pass.shapes.push_back(op.shapes[t]);
          pass.types.push_back(op.types[t]);
        }
        prog->ops.push_back(std::move(op));
      }
      next += prog->slots;
      if (!pass.targets.empty())
        passes.push_back(std::move(pass));
    }
  }
  std::vector<array> execute(const std::vector<array> &inputs) {
    auto graph = std::static_pointer_cast<Program>(plan);
    std::vector<std::optional<array>> values(weights.size() + graph->slots);
    for (auto [i, j] : args)
      values[i] = inputs[j];
    for (auto j : graph->results)
      if (j < weights.size() && !values[j])
        values[j] = weights[j];
    for (auto &p : passes) {
      std::vector<array> src;
      src.reserve(p.sources.size());
      for (auto idx : p.sources)
        src.push_back(values.at(idx) ? values[idx].value() : weights.at(idx));
      auto dst = array::make_arrays(p.shapes, p.types, p.program, src);
      // Submit it before constructing the larger target and follow-up passes.
      if (&p == &passes.front() && passes.size() >= (split_prefix ? 2 : 3))
        mlx::core::async_eval(std::vector<array>(dst));
      for (size_t j = 0; j < dst.size(); j++)
        values[p.targets[j]] = std::move(dst[j]);
    }
    std::vector<array> out;
    for (auto idx : graph->results)
      out.push_back(values.at(idx).value());
    return out;
  }

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  std::shared_ptr<Primitive> plan;
  std::vector<array> weights;
  std::vector<std::pair<size_t, size_t>> args;
  std::vector<std::pair<size_t, size_t>> equal;
  std::vector<Shape> layouts;
  std::vector<Dtype> types;

public:
  Replay(std::vector<array> roots, std::vector<array> boundary,
         bool decode_block = false, bool split = false)
      : split_prefix(decode_block && split) {
    auto outputs = lower(roots, boundary);
    plan = outputs[0].primitive_ptr();
    std::unordered_map<uintptr_t, size_t> dynamic;
    for (size_t i = 0; i < boundary.size(); ++i) {
      auto [it, first] = dynamic.emplace(boundary[i].id(), i);
      if (!first)
        equal.emplace_back(i, it->second);
      layouts.push_back(boundary[i].shape());
      types.push_back(boundary[i].dtype());
    }
    for (auto &a : outputs[0].inputs()) {
      auto pos = dynamic.find(a.id());
      if (pos == dynamic.end())
        weights.push_back(a);
      else {
        args.emplace_back(weights.size(), pos->second);
        weights.emplace_back(0);
      }
    }
    for (auto &a : outputs) {
      shapes.push_back(a.shape());
      dtypes.push_back(a.dtype());
    }
    if (decode_block) {
      // Unlike a tree, a feed-forward block has no accept/commit phase.
      // Refuse partial captures (e.g. a fusion check evaluated an output).
      auto graph = std::static_pointer_cast<Program>(plan);
      if (args.size() != boundary.size() ||
          std::any_of(graph->results.begin(), graph->results.end(),
                      [&](size_t i) { return i < weights.size(); }))
        throw std::invalid_argument("incomplete decode block");
      partition(graph->ops.size());
    } else {
      partition(graphSize());
    }
  }
  size_t graphSize() {
    return std::static_pointer_cast<Program>(plan)->ops.size() > 64 ? 256 : 3;
  }
  bool compatible(const std::vector<array> &xs) {
    if (xs.size() != layouts.size() ||
        plan->stream() != default_stream(Device::gpu))
      return false;
    for (size_t i = 0; i < xs.size(); i++)
      if (xs[i].shape() != layouts[i] || xs[i].dtype() != types[i])
        return false;
    for (auto [i, j] : equal)
      if (xs[i].id() != xs[j].id())
        return false;
    return true;
  }
  size_t launches() const {
    size_t count = 0;
    for (auto &p : passes)
      if (p.program->tape.ready)
        count += p.program->tape.log.launches;
    return count;
  }
  size_t replays() const {
    size_t count = 0;
    for (auto &p : passes)
      count += p.program->tape.hits;
    return count;
  }
  std::vector<array> call(const std::vector<array> &xs) {
    if (!compatible(xs))
      throw std::invalid_argument("different replay signature");
    return execute(xs);
  }
};
NB_MODULE(_tree_ops, m) {
  m.def("tree_indices", &ple::indices);
  nanobind::class_<Replay>(m, "Replay")
      .def(nanobind::init<std::vector<array>, std::vector<array>>())
      .def(nanobind::init<std::vector<array>, std::vector<array>, bool>())
      .def_static("after_lookup", [](std::vector<array> roots,
                                     std::vector<array> boundary) {
        return Replay(std::move(roots), std::move(boundary), true, true);
      })
      .def_prop_ro("launches", &Replay::launches)
      .def_prop_ro("replays", &Replay::replays)
      .def("compatible", &Replay::compatible)
      .def("__call__", &Replay::call);
}
