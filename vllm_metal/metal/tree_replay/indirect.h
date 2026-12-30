// SPDX-License-Identifier: Apache-2.0
#pragma once
// ICB bindings are mutable. Keep their lifetime strictly inside the owning
// stream. If a submission is still in flight the ordinary tape handles it.
struct IndirectPlan {
  struct Binding {
    MTL::IndirectComputeCommand* cmd;
    size_t slot, offset, index;
  };
  std::vector<Binding> bindings;
  std::vector<NS::SharedPtr<MTL::IndirectComputeCommand>> handles;
  std::vector<NS::SharedPtr<MTL::ComputePipelineState>> kernels;
  NS::SharedPtr<MTL::IndirectCommandBuffer> commands;
  NS::SharedPtr<MTL::Buffer> uniforms;
  std::atomic<bool> busy{false};
  bool tried=false;
  size_t count=0;
  static size_t align(size_t n) { return (n+255)&~size_t(255); }
  bool compile(Commands& log,MTL::Device* device) {
    tried=true;
    size_t bytes=0,max_buffers=0,local=0;
    bool pipeline=false;
    for(auto& c:log.records) {
      if(c.kind==Kind::Pipeline) {
        if(!((MTL::ComputePipelineState*)c.object)->supportIndirectCommandBuffers())return false;
        pipeline=true;
      }
      if(c.kind==Kind::Threads||c.kind==Kind::Groups){
        if(!pipeline)return false;
        pipeline=false;
      }
      if(c.kind==Kind::Buffer||c.kind==Kind::Bytes)max_buffers=std::max(max_buffers,c.index+1);
      if(c.kind==Kind::Bytes)bytes+=align(c.offset);
      if(c.kind==Kind::Local)local=std::max(local,c.index+1);
    }
    auto desc=NS::TransferPtr(MTL::IndirectCommandBufferDescriptor::alloc()->init());
    desc->setCommandTypes(MTL::IndirectCommandTypeConcurrentDispatch | MTL::IndirectCommandTypeConcurrentDispatchThreads);
    desc->setInheritBuffers(false);
    desc->setInheritPipelineState(false);
    desc->setMaxKernelBufferBindCount(max_buffers);
    desc->setMaxKernelThreadgroupMemoryBindCount(local);
    if(bytes) {
      uniforms=NS::TransferPtr(device->newBuffer(bytes,MTL::ResourceStorageModeShared));
      if(!uniforms)return false;
    }
    commands=NS::TransferPtr(device->newIndirectCommandBuffer(desc.get(),log.launches,MTL::ResourceStorageModeShared));
    if(!commands)return false;
    kernels=log.kernels;
    size_t pos=0;
    MTL::IndirectComputeCommand* cur=nullptr;
    for(auto& c:log.records){
      if(count>=log.launches)break;
      if(!cur){cur=commands->indirectComputeCommand(count); handles.emplace_back(NS::RetainPtr(cur));}
      switch(c.kind){
        case Kind::Pipeline:cur->setComputePipelineState((MTL::ComputePipelineState*)c.object);break;
        case Kind::Buffer:bindings.push_back({cur,c.object,c.offset,c.index});break;
        case Kind::Bytes:
          memcpy((char*)uniforms->contents()+pos,log.bytes.data()+c.object,c.offset);
          cur->setKernelBuffer(uniforms.get(),pos,c.index);
          pos+=align(c.offset);
          break;
        case Kind::Local:cur->setThreadgroupMemoryLength(c.offset,c.index);break;
        case Kind::Groups:cur->concurrentDispatchThreadgroups(c.grid,c.group);cur=nullptr;++count;break;
        case Kind::Threads:cur->concurrentDispatchThreads(c.grid,c.group);cur=nullptr;++count;break;
        case Kind::Barrier:cur->setBarrier();break;
      }
    }
    fprintf(stderr,"ICB built %zu dispatches, %zu bindings, %zu bytes\n",count,bindings.size(),bytes);
    return true;
  }
  bool issue(Commands& log,MTL::ComputeCommandEncoder* encoder,
             const std::vector<const MTL::Buffer*>& buffers, size_t dynamic,
             size_t readonly, size_t outputs) {
    const bool initial = !tried;
    if(initial && !compile(log,encoder->device()))return false;
    if(!commands||busy.exchange(true))return false;
    // Command bindings are not owning references. Equal addresses on
    // different steps do not imply the same GPU allocation.
    for (auto& b : bindings)
      b.cmd->setKernelBuffer(buffers[b.slot], b.offset, b.index);
    if (initial) {
      // The tape owns constants and unpublished scratch. Only those
      // slots have a guaranteed lifetime and an immutable binding.
      std::erase_if(bindings, [=](const Binding& b) {
        return (b.slot >= dynamic && b.slot < readonly) ||
               b.slot >= readonly + outputs;
      });
      fprintf(stderr, "ICB refresh %zu dynamic bindings\n", bindings.size());
    }
    auto all=reinterpret_cast<const MTL::Resource*const*>(buffers.data());
    if(readonly)encoder->useResources(all,readonly,MTL::ResourceUsageRead);
    if(buffers.size()>readonly)
      encoder->useResources(all+readonly,buffers.size()-readonly,MTL::ResourceUsageRead|MTL::ResourceUsageWrite);
    if(uniforms)encoder->useResource(uniforms.get(),MTL::ResourceUsageRead);
    encoder->executeCommandsInBuffer(commands.get(),NS::Range::Make(0,count));
    return true;
  }
};
