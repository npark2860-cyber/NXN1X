// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 Vulkan bypass, diagnostics build only (NXN1X_DIAGNOSTICS; included by nx2_vk_bypass.cpp inside its anonymous namespace).
// Galaxy 12-11: VK_ERROR_DEVICE_LOST 17 s after the first present, nothing logged by the bypass before it. Three suspects are recorded so
// the loss names its own cause:
//   checkpoints - NVIDIA diagnostic checkpoints at each game command buffer, render pass and dispatch; at the loss the queue's last
//                 checkpoints say which game pass the GPU was in
//   layout      - render passes and barriers that use PRESENT_SRC_KHR, and whether the image is one of the bypass's swapchain images
//   memory      - allocations by memory type, maps (the host pointer the game gets), flushes and invalidates
//   draws       - (12-11: the loss stopped inside one 2560x2112 render pass) a checkpoint before every draw, with the bound pipeline;
//                 at the loss the pipelines around the GPU's last checkpoints are named with their shader hashes, render pass formats
//                 and framebuffer, and their SPIR-V is written next to the log (nx2vk_lost_<hash>.spv)
// Nothing here changes what the game's calls do.

constexpr u64 MarkerTag = 0x4E58000000000000ULL;   // "NX": this file's checkpoints (the NVN layer marks the same queue)
constexpr u64 MarkerMask = 0x0000FFFFFFFFFFFFULL;
constexpr size_t MarkerRing = size_t{1} << 18;   // a checkpoint per draw: several frames of markers
constexpr u64 MarkersAfter = 4;                   // markers shown past the GPU's last checkpoint
constexpr u64 MarkersScan = 4096;                 // how far past it to look for them (other command buffers interleave)
constexpr size_t MarkersShown = 64;

struct Marker {
    u64 id{};
    const char* kind{};
    u64 cmd{};
    u64 recording{};   // the command buffer's begin count
    u64 a{};
    u64 b{};
    u32 w{};
    u32 h{};
    u64 ms{};   // when the CPU recorded it (steady clock)
};

struct CmdState {
    u64 recording{};   // begin count
    u64 pipeline{};    // bound graphics pipeline
    u64 compute{};     // bound compute pipeline
    u64 draws{};       // draws since the render pass began
};

struct PipelineRecord {
    const char* kind{};
    std::vector<std::pair<u32, u64>> stages;   // stage bit, SPIR-V hash
    u64 pass{};
    u32 subpass{};
};

struct FramebufferRecord {
    u32 width{};
    u32 height{};
    u32 layers{};
    u32 attachments{};
};

struct DiagState {
    std::mutex mutex;
    std::array<Marker, MarkerRing> markers{};
    u64 marker_seq{};
    std::unordered_map<u64, CmdState> commands;
    // draws
    std::unordered_map<u64, u64> module_hash;         // shader module -> SPIR-V hash
    std::unordered_map<u64, std::vector<u32>> code;   // SPIR-V hash -> code
    std::unordered_map<u64, PipelineRecord> pipelines;
    std::unordered_map<u64, std::string> passes;      // render pass -> attachment description
    std::unordered_map<u64, FramebufferRecord> framebuffers;
    // layout
    std::unordered_set<u64> swapchain_images;
    u64 present_passes{};
    u64 present_barriers_swapchain{};
    u64 present_barriers_other{};
    // memory
    std::unordered_map<u64, std::tuple<u64, u32, u32>> memory;   // memory -> size, type index, property flags
    std::unordered_map<u64, std::pair<u64, u64>> mapped;          // memory -> host pointer, mapped size
    std::array<u64, VK_MAX_MEMORY_TYPES> allocations_by_type{};
    std::array<u64, VK_MAX_MEMORY_TYPES> bytes_by_type{};
    u64 maps{};
    u64 unmaps{};
    u64 flushes{};
    u64 invalidates{};
    u64 noncoherent_maps{};
    VkPhysicalDeviceMemoryProperties props{};
    bool props_read{};
};
DiagState g_diag;
std::atomic<bool> g_lost_reported{false};

PFN_vkCmdSetCheckpointNV g_set_checkpoint{};
PFN_vkGetQueueCheckpointDataNV g_get_checkpoints{};
PFN_vkBeginCommandBuffer g_begin_cmd{};
PFN_vkEndCommandBuffer g_end_cmd{};
PFN_vkCmdBeginRenderPass g_begin_pass{};
PFN_vkCmdBeginRenderPass2 g_begin_pass2{};
PFN_vkCmdBeginRendering g_begin_rendering{};
PFN_vkCmdDispatch g_dispatch{};
PFN_vkCmdDispatchIndirect g_dispatch_indirect{};
PFN_vkCmdBindPipeline g_bind_pipeline{};
PFN_vkCmdDraw g_draw{};
PFN_vkCmdDrawIndexed g_draw_indexed{};
PFN_vkCmdDrawIndirect g_draw_indirect{};
PFN_vkCmdDrawIndexedIndirect g_draw_indexed_indirect{};
PFN_vkCreateFramebuffer g_create_framebuffer{};
PFN_vkDestroyFramebuffer g_destroy_framebuffer{};
PFN_vkDestroyShaderModule g_destroy_shader_module{};
PFN_vkCreateRenderPass g_create_pass{};
PFN_vkCreateRenderPass2 g_create_pass2{};
PFN_vkAllocateMemory g_alloc_memory{};
PFN_vkFreeMemory g_free_memory{};
PFN_vkMapMemory g_map_memory{};
PFN_vkUnmapMemory g_unmap_memory{};
PFN_vkFlushMappedMemoryRanges g_flush_ranges{};
PFN_vkInvalidateMappedMemoryRanges g_invalidate_ranges{};

#include "video_core/renderer_vulkan/nx2_vk_bypass_life.inc"
#include "video_core/renderer_vulkan/nx2_vk_bypass_vtx.inc"

void DiagLoad() {
    LifeLoad();
    Load(g_set_checkpoint, "vkCmdSetCheckpointNV");
    Load(g_get_checkpoints, "vkGetQueueCheckpointDataNV");
    Load(g_begin_cmd, "vkBeginCommandBuffer");
    Load(g_end_cmd, "vkEndCommandBuffer");
    Load(g_begin_pass, "vkCmdBeginRenderPass");
    Load(g_begin_pass2, "vkCmdBeginRenderPass2");
    Load(g_begin_rendering, "vkCmdBeginRendering");
    Load(g_dispatch, "vkCmdDispatch");
    Load(g_dispatch_indirect, "vkCmdDispatchIndirect");
    Load(g_bind_pipeline, "vkCmdBindPipeline");
    Load(g_draw, "vkCmdDraw");
    Load(g_draw_indexed, "vkCmdDrawIndexed");
    Load(g_draw_indirect, "vkCmdDrawIndirect");
    Load(g_draw_indexed_indirect, "vkCmdDrawIndexedIndirect");
    Load(g_create_framebuffer, "vkCreateFramebuffer");
    Load(g_destroy_framebuffer, "vkDestroyFramebuffer");
    Load(g_destroy_shader_module, "vkDestroyShaderModule");
    Load(g_create_pass, "vkCreateRenderPass");
    Load(g_create_pass2, "vkCreateRenderPass2");
    Load(g_alloc_memory, "vkAllocateMemory");
    Load(g_free_memory, "vkFreeMemory");
    Load(g_map_memory, "vkMapMemory");
    Load(g_unmap_memory, "vkUnmapMemory");
    Load(g_flush_ranges, "vkFlushMappedMemoryRanges");
    Load(g_invalidate_ranges, "vkInvalidateMappedMemoryRanges");
    LOG_INFO(Render_Vulkan, "nx2vk diag: checkpoints {}, layout, memory and lifetime records on", g_set_checkpoint != nullptr ? "on" : "unavailable");
}

// g_diag.mutex held
u64 RecordLocked(u64 key, const CmdState& state, const char* kind, u64 a, u64 b, u32 w, u32 h) {
    const u64 id = ++g_diag.marker_seq;
    g_diag.markers[id % MarkerRing] = Marker{id, kind, key, state.recording, a, b, w, h, NowMs()};
    return id;
}

void Checkpoint(VkCommandBuffer cmd, u64 id) {
    g_set_checkpoint(cmd, reinterpret_cast<const void*>(MarkerTag | (id & MarkerMask)));
}

void Mark(VkCommandBuffer cmd, const char* kind, u64 a, u64 b, u32 w, u32 h) {
    if (g_set_checkpoint == nullptr) {
        return;
    }
    u64 id;
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 key = reinterpret_cast<u64>(cmd);
        id = RecordLocked(key, g_diag.commands[key], kind, a, b, w, h);
    }
    Checkpoint(cmd, id);
}

// A draw: the bound graphics pipeline and the draw's number in its render pass; its marker, 0 without checkpoints
u64 MarkDraw(VkCommandBuffer cmd, const char* kind, u32 count, u32 instances) {
    if (g_set_checkpoint == nullptr) {
        return 0;
    }
    u64 id;
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 key = reinterpret_cast<u64>(cmd);
        CmdState& state = g_diag.commands[key];
        ++state.draws;
        id = RecordLocked(key, state, kind, state.pipeline, state.draws, count, instances);
    }
    Checkpoint(cmd, id);
    return id;
}

// The draw's vertex/index range, checked when its command buffer is submitted (nx2_vk_bypass_vtx.inc)
void NoteDrawRange(VkCommandBuffer cmd, u64 marker, bool indexed, u32 first, u32 count, s32 vertex_offset, u32 instances, u32 first_instance) {
    std::scoped_lock lock{g_diag.mutex};
    const u64 key = reinterpret_cast<u64>(cmd);
    VtxDrawLocked(key, marker, g_diag.commands[key].pipeline, indexed, first, count, vertex_offset, instances, first_instance);
}

void ResetDraws(VkCommandBuffer cmd) {
    std::scoped_lock lock{g_diag.mutex};
    g_diag.commands[reinterpret_cast<u64>(cmd)].draws = 0;
}

VkResult VKAPI_CALL DiagBeginCommandBuffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo* info) {
    const VkResult r = g_begin_cmd(cmd, info);
    {
        std::scoped_lock lock{g_diag.mutex};
        CmdState& state = g_diag.commands[reinterpret_cast<u64>(cmd)];
        ++state.recording;
        state.pipeline = 0;
        state.compute = 0;
        state.draws = 0;
        VtxBeginLocked(reinterpret_cast<u64>(cmd));
    }
    Mark(cmd, "cmdbuf", info != nullptr ? info->flags : 0, 0, 0, 0);
    return r;
}

VkResult VKAPI_CALL DiagEndCommandBuffer(VkCommandBuffer cmd) {
    Mark(cmd, "end", 0, 0, 0, 0);
    return g_end_cmd(cmd);
}

void VKAPI_CALL DiagBeginRenderPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
    ResetDraws(cmd);
    LifeUseFramebuffer(cmd, info->framebuffer);
    Mark(cmd, "renderpass", reinterpret_cast<u64>(info->renderPass), reinterpret_cast<u64>(info->framebuffer), info->renderArea.extent.width,
         info->renderArea.extent.height);
    g_begin_pass(cmd, info, contents);
}

void VKAPI_CALL DiagBeginRenderPass2(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, const VkSubpassBeginInfo* subpass) {
    ResetDraws(cmd);
    LifeUseFramebuffer(cmd, info->framebuffer);
    Mark(cmd, "renderpass2", reinterpret_cast<u64>(info->renderPass), reinterpret_cast<u64>(info->framebuffer), info->renderArea.extent.width,
         info->renderArea.extent.height);
    g_begin_pass2(cmd, info, subpass);
}

void VKAPI_CALL DiagBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo* info) {
    ResetDraws(cmd);
    const u64 view = info->colorAttachmentCount != 0 ? reinterpret_cast<u64>(info->pColorAttachments[0].imageView) : 0;
    Mark(cmd, "rendering", view, info->colorAttachmentCount, info->renderArea.extent.width, info->renderArea.extent.height);
    g_begin_rendering(cmd, info);
}

u64 BoundCompute(VkCommandBuffer cmd) {
    std::scoped_lock lock{g_diag.mutex};
    return g_diag.commands[reinterpret_cast<u64>(cmd)].compute;
}

void VKAPI_CALL DiagDispatch(VkCommandBuffer cmd, u32 x, u32 y, u32 z) {
    Mark(cmd, "dispatch", BoundCompute(cmd), x, y, z);
    g_dispatch(cmd, x, y, z);
}

void VKAPI_CALL DiagDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
    Mark(cmd, "dispatch-indirect", BoundCompute(cmd), reinterpret_cast<u64>(buffer), 0, 0);
    g_dispatch_indirect(cmd, buffer, offset);
}

void VKAPI_CALL DiagBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    {
        std::scoped_lock lock{g_diag.mutex};
        CmdState& state = g_diag.commands[reinterpret_cast<u64>(cmd)];
        LifeUsePipelineLocked(cmd, pipeline);
        if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            state.compute = reinterpret_cast<u64>(pipeline);
        } else {
            state.pipeline = reinterpret_cast<u64>(pipeline);
        }
    }
    g_bind_pipeline(cmd, point, pipeline);
}

void VKAPI_CALL DiagDraw(VkCommandBuffer cmd, u32 vertices, u32 instances, u32 first_vertex, u32 first_instance) {
    NoteDrawRange(cmd, MarkDraw(cmd, "draw", vertices, instances), false, first_vertex, vertices, 0, instances, first_instance);
    g_draw(cmd, vertices, instances, first_vertex, first_instance);
}

void VKAPI_CALL DiagDrawIndexed(VkCommandBuffer cmd, u32 indices, u32 instances, u32 first_index, s32 vertex_offset, u32 first_instance) {
    NoteDrawRange(cmd, MarkDraw(cmd, "draw-indexed", indices, instances), true, first_index, indices, vertex_offset, instances, first_instance);
    g_draw_indexed(cmd, indices, instances, first_index, vertex_offset, first_instance);
}

void VKAPI_CALL DiagDrawIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, u32 count, u32 stride) {
    MarkDraw(cmd, "draw-indirect", count, 0);
    g_draw_indirect(cmd, buffer, offset, count, stride);
}

void VKAPI_CALL DiagDrawIndexedIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, u32 count, u32 stride) {
    MarkDraw(cmd, "draw-indexed-indirect", count, 0);
    g_draw_indexed_indirect(cmd, buffer, offset, count, stride);
}

// ---- shaders, pipelines, render passes, framebuffers (named at the loss) ----
u64 HashCode(const u32* code, size_t bytes) {
    u64 h = 0xcbf29ce484222325ULL;
    const auto* p = reinterpret_cast<const u8*>(code);
    for (size_t i = 0; i < bytes; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ULL;
    }
    return h;
}

// g_diag.mutex held
u64 KeepCodeLocked(const VkShaderModuleCreateInfo& info) {
    const u64 hash = HashCode(info.pCode, info.codeSize);
    if (!g_diag.code.contains(hash)) {
        g_diag.code.emplace(hash, std::vector<u32>(info.pCode, info.pCode + info.codeSize / sizeof(u32)));
    }
    return hash;
}

void DiagShaderModule(VkShaderModule module, const VkShaderModuleCreateInfo* info) {
    std::scoped_lock lock{g_diag.mutex};
    g_diag.module_hash[reinterpret_cast<u64>(module)] = KeepCodeLocked(*info);
}

void VKAPI_CALL DiagDestroyShaderModule(VkDevice device, VkShaderModule module, const VkAllocationCallbacks* allocator) {
    if (allocator != nullptr) {
        NoteAllocator("vkDestroyShaderModule");
    }
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.module_hash.erase(reinterpret_cast<u64>(module));
    }
    g_destroy_shader_module(device, module, nullptr);
}

// g_diag.mutex held; a stage's module, or the module create info chained in its pNext (maintenance5)
u64 StageHashLocked(const VkPipelineShaderStageCreateInfo& stage) {
    if (stage.module != VK_NULL_HANDLE) {
        const auto it = g_diag.module_hash.find(reinterpret_cast<u64>(stage.module));
        return it != g_diag.module_hash.end() ? it->second : 0;
    }
    for (auto* next = static_cast<const VkBaseInStructure*>(stage.pNext); next != nullptr; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            return KeepCodeLocked(*reinterpret_cast<const VkShaderModuleCreateInfo*>(next));
        }
    }
    return 0;
}

void DiagGraphicsPipelines(u32 count, const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* out) {
    std::scoped_lock lock{g_diag.mutex};
    for (u32 i = 0; i < count; ++i) {
        if (out[i] == VK_NULL_HANDLE) {
            continue;
        }
        PipelineRecord record{"graphics", {}, reinterpret_cast<u64>(infos[i].renderPass), infos[i].subpass};
        for (u32 s = 0; s < infos[i].stageCount; ++s) {
            record.stages.emplace_back(static_cast<u32>(infos[i].pStages[s].stage), StageHashLocked(infos[i].pStages[s]));
        }
        g_diag.pipelines[reinterpret_cast<u64>(out[i])] = std::move(record);
        VtxLayoutLocked(reinterpret_cast<u64>(out[i]), infos[i]);
    }
}

void DiagComputePipelines(u32 count, const VkComputePipelineCreateInfo* infos, const VkPipeline* out) {
    std::scoped_lock lock{g_diag.mutex};
    for (u32 i = 0; i < count; ++i) {
        if (out[i] == VK_NULL_HANDLE) {
            continue;
        }
        PipelineRecord record{"compute", {}, 0, 0};
        record.stages.emplace_back(static_cast<u32>(infos[i].stage.stage), StageHashLocked(infos[i].stage));
        g_diag.pipelines[reinterpret_cast<u64>(out[i])] = std::move(record);
    }
}

VkResult VKAPI_CALL DiagCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator,
                                          VkFramebuffer* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateFramebuffer");
    }
    const VkResult r = g_create_framebuffer(device, info, nullptr, out);
    if (r == VK_SUCCESS) {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.framebuffers[reinterpret_cast<u64>(*out)] = FramebufferRecord{info->width, info->height, info->layers, info->attachmentCount};
        LifeFramebufferLocked(reinterpret_cast<u64>(*out), *info);
    }
    return r;
}

void VKAPI_CALL DiagDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
    if (allocator != nullptr) {
        NoteAllocator("vkDestroyFramebuffer");
    }
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.framebuffers.erase(reinterpret_cast<u64>(framebuffer));
        LifeDestroyFramebufferLocked(reinterpret_cast<u64>(framebuffer));
    }
    g_destroy_framebuffer(device, framebuffer, nullptr);
}

template <typename Info>
void KeepPass(VkRenderPass pass, const Info& info) {
    std::string text = fmt::format("{} subpass(es):", info.subpassCount);
    for (u32 i = 0; i < info.attachmentCount; ++i) {
        const auto& a = info.pAttachments[i];
        text += fmt::format(" [format {} samples {} load {} store {} layout {}->{}]", static_cast<int>(a.format), static_cast<u32>(a.samples),
                            static_cast<int>(a.loadOp), static_cast<int>(a.storeOp), static_cast<int>(a.initialLayout),
                            static_cast<int>(a.finalLayout));
    }
    std::scoped_lock lock{g_diag.mutex};
    g_diag.passes[reinterpret_cast<u64>(pass)] = std::move(text);
}

// ---- layout ----
void NotePresentPass(const char* kind, u32 attachments, u32 present, VkFormat format) {
    u64 n;
    {
        std::scoped_lock lock{g_diag.mutex};
        n = ++g_diag.present_passes;
    }
    if (n <= 8) {
        LOG_INFO(Render_Vulkan, "nx2vk diag: {} #{} uses PRESENT_SRC_KHR on {} of {} attachment(s) (format {})", kind, n, present, attachments,
                 static_cast<int>(format));
    }
}

template <typename Info>
void CheckPassLayouts(const char* kind, const Info& info) {
    u32 present = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    for (u32 i = 0; i < info.attachmentCount; ++i) {
        const auto& a = info.pAttachments[i];
        if (a.initialLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || a.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            ++present;
            format = a.format;
        }
    }
    if (present != 0) {
        NotePresentPass(kind, info.attachmentCount, present, format);
    }
}

VkResult VKAPI_CALL DiagCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator,
                                         VkRenderPass* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateRenderPass");
    }
    CheckPassLayouts("render pass", *info);
    const VkResult r = g_create_pass(device, info, nullptr, out);
    if (r == VK_SUCCESS) {
        KeepPass(*out, *info);
    }
    return r;
}

VkResult VKAPI_CALL DiagCreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks* allocator,
                                          VkRenderPass* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateRenderPass2");
    }
    CheckPassLayouts("render pass 2", *info);
    const VkResult r = g_create_pass2(device, info, nullptr, out);
    if (r == VK_SUCCESS) {
        KeepPass(*out, *info);
    }
    return r;
}

void DiagSwapchainImages(const std::vector<VkImage>& images, bool add) {
    std::scoped_lock lock{g_diag.mutex};
    for (const VkImage image : images) {
        if (add) {
            g_diag.swapchain_images.insert(reinterpret_cast<u64>(image));
        } else {
            g_diag.swapchain_images.erase(reinterpret_cast<u64>(image));
        }
    }
}

void DiagBarriers(u32 count, const VkImageMemoryBarrier* barriers) {
    for (u32 i = 0; i < count; ++i) {
        const VkImageMemoryBarrier& b = barriers[i];
        if (b.oldLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && b.newLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            continue;
        }
        bool swapchain;
        u64 other;
        {
            std::scoped_lock lock{g_diag.mutex};
            swapchain = g_diag.swapchain_images.contains(reinterpret_cast<u64>(b.image));
            if (swapchain) {
                ++g_diag.present_barriers_swapchain;
            }
            other = swapchain ? g_diag.present_barriers_other : ++g_diag.present_barriers_other;
        }
        if (!swapchain && other <= 8) {
            LOG_WARNING(Render_Vulkan, "nx2vk diag: barrier with PRESENT_SRC_KHR ({} -> {}) on image {:#x}, not a bypass swapchain image (#{})",
                        static_cast<int>(b.oldLayout), static_cast<int>(b.newLayout), reinterpret_cast<u64>(b.image), other);
        }
    }
}

// ---- memory ----
VkMemoryPropertyFlags TypeFlags(u32 type) {
    std::scoped_lock lock{g_diag.mutex};
    if (!g_diag.props_read) {
        g_host.GetPhysicalDeviceMemoryProperties(g_host.physical, &g_diag.props);
        g_diag.props_read = true;
    }
    return type < g_diag.props.memoryTypeCount ? g_diag.props.memoryTypes[type].propertyFlags : 0;
}

VkResult VKAPI_CALL DiagAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator,
                                       VkDeviceMemory* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkAllocateMemory");
    }
    const VkResult r = g_alloc_memory(device, info, nullptr, out);
    const VkMemoryPropertyFlags flags = TypeFlags(info->memoryTypeIndex);
    if (r != VK_SUCCESS) {
        LOG_WARNING(Render_Vulkan, "nx2vk diag: vkAllocateMemory {} bytes, type {} (flags {:#x}) failed ({})", info->allocationSize,
                    info->memoryTypeIndex, flags, static_cast<int>(r));
        return r;
    }
    u64 n;
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.memory[reinterpret_cast<u64>(*out)] = {info->allocationSize, info->memoryTypeIndex, flags};
        const u32 t = (std::min)(info->memoryTypeIndex, static_cast<u32>(VK_MAX_MEMORY_TYPES - 1));
        n = ++g_diag.allocations_by_type[t];
        g_diag.bytes_by_type[t] += info->allocationSize;
    }
    if (n <= 2) {
        LOG_INFO(Render_Vulkan, "nx2vk diag: memory type {} (flags {:#x}) first allocations: {} bytes, pNext sType {}", info->memoryTypeIndex,
                 flags, info->allocationSize,
                 info->pNext != nullptr ? static_cast<int>(static_cast<const VkBaseInStructure*>(info->pNext)->sType) : 0);
    }
    return r;
}

void VKAPI_CALL DiagFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator) {
    if (allocator != nullptr) {
        NoteAllocator("vkFreeMemory");
    }
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.memory.erase(reinterpret_cast<u64>(memory));
        g_diag.mapped.erase(reinterpret_cast<u64>(memory));
        LifeFreeMemoryLocked(reinterpret_cast<u64>(memory));
        VtxMapLocked(reinterpret_cast<u64>(memory), 0);
    }
    g_free_memory(device, memory, nullptr);
}

VkResult VKAPI_CALL DiagMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags,
                                  void** data) {
    const VkResult r = g_map_memory(device, memory, offset, size, flags, data);
    u64 n;
    u32 type = 0;
    u32 props = 0;
    u64 total = 0;
    {
        std::scoped_lock lock{g_diag.mutex};
        n = ++g_diag.maps;
        if (const auto it = g_diag.memory.find(reinterpret_cast<u64>(memory)); it != g_diag.memory.end()) {
            std::tie(total, type, props) = it->second;
        }
        if (r == VK_SUCCESS) {
            g_diag.mapped[reinterpret_cast<u64>(memory)] = {reinterpret_cast<u64>(*data), size == VK_WHOLE_SIZE ? total - offset : size};
            VtxMapLocked(reinterpret_cast<u64>(memory), reinterpret_cast<u64>(*data) - offset);
            if ((props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
                ++g_diag.noncoherent_maps;
            }
        }
    }
    if (n <= 8 || r != VK_SUCCESS) {
        LOG_INFO(Render_Vulkan, "nx2vk diag: vkMapMemory #{} ({}): memory of {} bytes, type {} flags {:#x}, offset {} size {:#x} -> host pointer {:#x}",
                 n, static_cast<int>(r), total, type, props, offset, size, r == VK_SUCCESS ? reinterpret_cast<u64>(*data) : 0);
    }
    return r;
}

void VKAPI_CALL DiagUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    {
        std::scoped_lock lock{g_diag.mutex};
        ++g_diag.unmaps;
        g_diag.mapped.erase(reinterpret_cast<u64>(memory));
        VtxMapLocked(reinterpret_cast<u64>(memory), 0);
    }
    g_unmap_memory(device, memory);
}

VkResult VKAPI_CALL DiagFlush(VkDevice device, u32 count, const VkMappedMemoryRange* ranges) {
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.flushes += count;
    }
    return g_flush_ranges(device, count, ranges);
}

VkResult VKAPI_CALL DiagInvalidate(VkDevice device, u32 count, const VkMappedMemoryRange* ranges) {
    {
        std::scoped_lock lock{g_diag.mutex};
        g_diag.invalidates += count;
    }
    return g_invalidate_ranges(device, count, ranges);
}

// ---- the report at the loss ----
bool IsDraw(const Marker& m) {
    return std::string_view{m.kind}.starts_with("draw") || std::string_view{m.kind}.starts_with("dispatch");
}

u64 RecordingKey(const Marker& m) {
    return m.cmd ^ (m.recording << 48);
}

// g_diag.mutex held
void LogPipeline(u64 handle, const std::filesystem::path& dir) {
    const auto it = g_diag.pipelines.find(handle);
    if (it == g_diag.pipelines.end()) {
        LOG_CRITICAL(Render_Vulkan, "nx2vk diag:     pipeline {:#x}: not recorded", handle);
        return;
    }
    const PipelineRecord& p = it->second;
    std::string stages;
    for (const auto& [stage, hash] : p.stages) {
        stages += fmt::format(" stage {:#x} spirv {:016x}", stage, hash);
        const auto code = g_diag.code.find(hash);
        if (hash == 0 || code == g_diag.code.end()) {
            continue;
        }
        std::ofstream file{dir / fmt::format("nx2vk_lost_{:016x}.spv", hash), std::ios::binary};
        file.write(reinterpret_cast<const char*>(code->second.data()), static_cast<std::streamsize>(code->second.size() * sizeof(u32)));
    }
    const auto pass = g_diag.passes.find(p.pass);
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag:     pipeline {:#x} ({}):{}; render pass {:#x} subpass {}: {}", handle, p.kind, stages, p.pass, p.subpass,
                 pass != g_diag.passes.end() ? pass->second : std::string{"-"});
}

// g_diag.mutex held; a render pass marker's pass and framebuffer
void LogPass(const Marker& m) {
    const auto pass = g_diag.passes.find(m.a);
    const auto fb = g_diag.framebuffers.find(m.b);
    const std::string framebuffer =
        fb != g_diag.framebuffers.end()
            ? fmt::format("{}x{} layers {} attachments {}", fb->second.width, fb->second.height, fb->second.layers, fb->second.attachments)
            : std::string{"-"};
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag:     render pass {:#x}: {}; framebuffer {:#x}: {}", m.a,
                 pass != g_diag.passes.end() ? pass->second : std::string{"-"}, m.b, framebuffer);
}

// g_diag.mutex held; the markers of the checkpoints' command buffer recordings from the earliest checkpoint to a few past the latest,
// then the render passes and pipelines they name
void LogAround(const std::vector<u64>& ids) {
    if (ids.empty()) {
        return;
    }
    const auto [low, high] = std::minmax_element(ids.begin(), ids.end());
    std::unordered_set<u64> recordings;
    for (const u64 id : ids) {
        recordings.insert(RecordingKey(g_diag.markers[id % MarkerRing]));
    }
    std::unordered_set<u64> pipelines;
    std::vector<u64> passes;
    size_t shown = 0;
    u64 after = 0;
    const u64 end = (std::min)(*high + MarkersScan, g_diag.marker_seq);
    for (u64 id = *low; id <= end && shown < MarkersShown && after < MarkersAfter; ++id) {
        const Marker& m = g_diag.markers[id % MarkerRing];
        if (m.id != id || !recordings.contains(RecordingKey(m))) {
            continue;
        }
        after += id > *high ? 1 : 0;
        ++shown;
        LOG_CRITICAL(Render_Vulkan, "nx2vk diag:   {} #{} {}: {:#x} {} {}x{}", id > *high ? "after" : "trail", id, m.kind, m.a, m.b, m.w, m.h);
        if (IsDraw(m) && m.a != 0) {
            pipelines.insert(m.a);
        }
        if (std::string_view{m.kind}.starts_with("renderpass")) {
            passes.push_back(id);
        }
    }
    const std::filesystem::path dir = Common::FS::GetEdenPath(Common::FS::EdenPath::LogDir);
    for (const u64 id : passes) {
        LogPass(g_diag.markers[id % MarkerRing]);
    }
    for (const u64 pipeline : pipelines) {
        LogPipeline(pipeline, dir);
    }
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag:   {} pipeline(s) named; their SPIR-V written to {} as nx2vk_lost_<hash>.spv", pipelines.size(),
                 dir.string());
}

void LogCheckpoints() {
    if (g_get_checkpoints == nullptr) {
        LOG_ERROR(Render_Vulkan, "nx2vk diag: no checkpoint data (vkGetQueueCheckpointDataNV missing)");
        return;
    }
    u32 count = 0;
    g_get_checkpoints(g_host.queue, &count, nullptr);
    std::vector<VkCheckpointDataNV> data(count, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, nullptr, VkPipelineStageFlagBits{}, nullptr});
    g_get_checkpoints(g_host.queue, &count, data.data());
    std::scoped_lock lock{g_diag.mutex};
    std::vector<u64> ids;
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag: device lost; the queue's last {} checkpoint(s) (game markers up to #{})", count, g_diag.marker_seq);
    for (const VkCheckpointDataNV& d : data) {
        const u64 value = reinterpret_cast<u64>(d.pCheckpointMarker);
        if ((value & ~MarkerMask) != MarkerTag) {
            LOG_CRITICAL(Render_Vulkan, "nx2vk diag:   stage {:#x}: NVN layer / renderer marker {:#x}", static_cast<u32>(d.stage), value);
            continue;
        }
        const u64 id = value & MarkerMask;
        const Marker& m = g_diag.markers[id % MarkerRing];
        if (m.id != id) {
            LOG_CRITICAL(Render_Vulkan, "nx2vk diag:   stage {:#x}: game marker #{} (record overwritten)", static_cast<u32>(d.stage), id);
            continue;
        }
        LOG_CRITICAL(Render_Vulkan,
                     "nx2vk diag:   stage {:#x}: game marker #{} {} on command buffer {:#x} (recording {}): {:#x} {:#x} {}x{}; recorded {} ms before "
                     "this report",
                     static_cast<u32>(d.stage), id, m.kind, m.cmd, m.recording, m.a, m.b, m.w, m.h, NowMs() - m.ms);
        ids.push_back(id);
    }
    LogAround(ids);
}

void LogLayoutAndMemory() {
    std::scoped_lock lock{g_diag.mutex};
    std::string types;
    for (u32 t = 0; t < VK_MAX_MEMORY_TYPES; ++t) {
        if (g_diag.allocations_by_type[t] != 0) {
            types += fmt::format("{}type {} (flags {:#x}) {} alloc(s) {} MiB", types.empty() ? "" : ", ", t,
                                 t < g_diag.props.memoryTypeCount ? g_diag.props.memoryTypes[t].propertyFlags : 0,
                                 g_diag.allocations_by_type[t], g_diag.bytes_by_type[t] >> 20);
        }
    }
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag: layout: {} render pass(es) with PRESENT_SRC_KHR, PRESENT_SRC barriers {} on swapchain images, {} on others",
                 g_diag.present_passes, g_diag.present_barriers_swapchain, g_diag.present_barriers_other);
    LOG_CRITICAL(Render_Vulkan, "nx2vk diag: memory: {} live allocation(s), {} mapped now; maps {}, unmaps {}, non-coherent maps {}, flushed ranges {}, "
                 "invalidated ranges {}; {}",
                 g_diag.memory.size(), g_diag.mapped.size(), g_diag.maps, g_diag.unmaps, g_diag.noncoherent_maps, g_diag.flushes,
                 g_diag.invalidates, types);
}

void DiagReportLost() {
    if (!g_ready.load(std::memory_order_acquire) || g_lost_reported.exchange(true)) {
        return;
    }
    LogCheckpoints();
    LogLayoutAndMemory();
    std::scoped_lock lock{g_diag.mutex};
    LogLifetimes();
    LogVertexRanges();
}

#define NX2VK_FN(f) reinterpret_cast<void*>(&f)
const std::array DiagSpecials{
    Special{"vkBeginCommandBuffer", NX2VK_FN(DiagBeginCommandBuffer)},
    Special{"vkEndCommandBuffer", NX2VK_FN(DiagEndCommandBuffer)},
    Special{"vkCmdBeginRenderPass", NX2VK_FN(DiagBeginRenderPass)},
    Special{"vkCmdBeginRenderPass2", NX2VK_FN(DiagBeginRenderPass2)},
    Special{"vkCmdBeginRenderPass2KHR", NX2VK_FN(DiagBeginRenderPass2)},
    Special{"vkCmdBeginRendering", NX2VK_FN(DiagBeginRendering)},
    Special{"vkCmdBeginRenderingKHR", NX2VK_FN(DiagBeginRendering)},
    Special{"vkCmdDispatch", NX2VK_FN(DiagDispatch)},
    Special{"vkCmdDispatchIndirect", NX2VK_FN(DiagDispatchIndirect)},
    Special{"vkCmdBindPipeline", NX2VK_FN(DiagBindPipeline)},
    Special{"vkCmdDraw", NX2VK_FN(DiagDraw)},
    Special{"vkCmdDrawIndexed", NX2VK_FN(DiagDrawIndexed)},
    Special{"vkCmdDrawIndirect", NX2VK_FN(DiagDrawIndirect)},
    Special{"vkCmdDrawIndexedIndirect", NX2VK_FN(DiagDrawIndexedIndirect)},
    Special{"vkCreateFramebuffer", NX2VK_FN(DiagCreateFramebuffer)},
    Special{"vkDestroyFramebuffer", NX2VK_FN(DiagDestroyFramebuffer)},
    Special{"vkDestroyShaderModule", NX2VK_FN(DiagDestroyShaderModule)},
    Special{"vkCreateRenderPass", NX2VK_FN(DiagCreateRenderPass)},
    Special{"vkCreateRenderPass2", NX2VK_FN(DiagCreateRenderPass2)},
    Special{"vkCreateRenderPass2KHR", NX2VK_FN(DiagCreateRenderPass2)},
    Special{"vkAllocateMemory", NX2VK_FN(DiagAllocateMemory)},
    Special{"vkFreeMemory", NX2VK_FN(DiagFreeMemory)},
    Special{"vkMapMemory", NX2VK_FN(DiagMapMemory)},
    Special{"vkUnmapMemory", NX2VK_FN(DiagUnmapMemory)},
    Special{"vkFlushMappedMemoryRanges", NX2VK_FN(DiagFlush)},
    Special{"vkInvalidateMappedMemoryRanges", NX2VK_FN(DiagInvalidate)},
};
#undef NX2VK_FN
