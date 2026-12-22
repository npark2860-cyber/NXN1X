// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 Vulkan bypass, diagnostics build only: resource lifetimes (included by nx2_vk_bypass_diag.inc, after DiagState).
// Galaxy 12-11: two device losses at different, harmless-looking draws (a 2560x2112 pass start, then two UI quads sampling one texture),
// so the draw's resources are the suspect. This records which command buffer recording last used each image, view, buffer, sampler,
// descriptor set, framebuffer and pipeline, which game submission carried that recording, and which submissions the game has seen
// finish (its fences, waits). It warns when the game:
//   - binds or writes a destroyed handle (a dangling descriptor, vertex/index buffer or framebuffer view)
//   - destroys or frees something whose last submission has not been seen finished (the GPU may still read it)
// and at the loss logs the counts and the last destroys. Nothing here changes what the game's calls do.

// nx2_vk_bypass_vtx.inc (included after this file)
void VtxBindIndexLocked(u64 cmd, u64 buffer, u64 offset, VkIndexType type);
void VtxBindVertexLocked(u64 cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets);
void VtxBufferLocked(u64 buffer, u64 size);
void VtxBufferMemoryLocked(u64 buffer, u64 offset);
void VtxSubmitLocked(u64 cmd);

constexpr size_t LifeEventRing = 64;
constexpr u64 LifeWarnings = 16;

struct LifeObject {
    const char* kind{};
    bool alive{true};
    u64 last_use{};   // RecordingKey of the recording that last used it, 0 when never used
    u64 memory{};     // bound device memory (images, buffers)
    u64 image{};      // the image of a view
    u64 destroyed_ms{};
};

struct DescriptorSetRecord {
    u64 pool{};
    std::unordered_map<u64, std::vector<u64>> slots;   // binding << 32 | array element -> handles
};

struct LifeState {
    std::unordered_map<u64, LifeObject> objects;
    std::unordered_map<u64, DescriptorSetRecord> sets;
    std::unordered_map<u64, std::vector<u64>> pool_sets;
    std::unordered_map<u64, std::vector<u64>> framebuffer_views;
    std::unordered_map<u64, u64> recording_submit;   // RecordingKey -> game submission number
    std::unordered_map<u64, u64> fence_submit;       // fence -> game submission number
    u64 submitted{};
    u64 completed{};   // highest submission seen finished (fence status, fence wait, queue/device idle)
    u64 dangling_uses{};
    u64 inflight_destroys{};
    u64 unsubmitted_destroys{};
    u64 unknown_uses{};
    std::array<std::string, LifeEventRing> events{};
    u64 event_seq{};
};
LifeState g_life;

PFN_vkCreateImage g_create_image{};
PFN_vkDestroyImage g_destroy_image{};
PFN_vkCreateImageView g_create_view{};
PFN_vkDestroyImageView g_destroy_view{};
PFN_vkCreateBuffer g_create_buffer{};
PFN_vkDestroyBuffer g_destroy_buffer{};
PFN_vkCreateSampler g_create_sampler{};
PFN_vkDestroySampler g_destroy_sampler{};
PFN_vkBindBufferMemory g_bind_buffer_memory{};
PFN_vkBindImageMemory g_bind_image_memory{};
PFN_vkAllocateDescriptorSets g_alloc_sets{};
PFN_vkFreeDescriptorSets g_free_sets{};
PFN_vkDestroyDescriptorPool g_destroy_pool{};
PFN_vkResetDescriptorPool g_reset_pool{};
PFN_vkUpdateDescriptorSets g_update_sets{};
PFN_vkCmdBindDescriptorSets g_bind_sets{};
PFN_vkCmdBindVertexBuffers g_bind_vertex{};
PFN_vkCmdBindIndexBuffer g_bind_index{};
PFN_vkCmdCopyImage g_copy_image{};
PFN_vkCmdCopyImageToBuffer g_copy_image_to_buffer{};
PFN_vkDestroyPipeline g_destroy_pipeline{};
PFN_vkGetFenceStatus g_fence_status{};

void LifeLoad() {
    Load(g_create_image, "vkCreateImage");
    Load(g_destroy_image, "vkDestroyImage");
    Load(g_create_view, "vkCreateImageView");
    Load(g_destroy_view, "vkDestroyImageView");
    Load(g_create_buffer, "vkCreateBuffer");
    Load(g_destroy_buffer, "vkDestroyBuffer");
    Load(g_create_sampler, "vkCreateSampler");
    Load(g_destroy_sampler, "vkDestroySampler");
    Load(g_bind_buffer_memory, "vkBindBufferMemory");
    Load(g_bind_image_memory, "vkBindImageMemory");
    Load(g_alloc_sets, "vkAllocateDescriptorSets");
    Load(g_free_sets, "vkFreeDescriptorSets");
    Load(g_destroy_pool, "vkDestroyDescriptorPool");
    Load(g_reset_pool, "vkResetDescriptorPool");
    Load(g_update_sets, "vkUpdateDescriptorSets");
    Load(g_bind_sets, "vkCmdBindDescriptorSets");
    Load(g_bind_vertex, "vkCmdBindVertexBuffers");
    Load(g_bind_index, "vkCmdBindIndexBuffer");
    Load(g_copy_image, "vkCmdCopyImage");
    Load(g_copy_image_to_buffer, "vkCmdCopyImageToBuffer");
    Load(g_destroy_pipeline, "vkDestroyPipeline");
    Load(g_fence_status, "vkGetFenceStatus");
}

u64 NowMs() {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

u64 Key(const auto handle) {
    return reinterpret_cast<u64>(handle);
}

// ---- all below: g_diag.mutex held ----
u64 CurrentRecordingLocked(VkCommandBuffer cmd) {
    const u64 key = Key(cmd);
    return key ^ (g_diag.commands[key].recording << 48);
}

void LifeCreateLocked(u64 handle, const char* kind) {
    g_life.objects[handle] = LifeObject{kind};
}

// What the GPU may still be doing with the recording that last used an object
const char* RecordingStateLocked(u64 recording, u64& submission) {
    submission = 0;
    if (recording == 0) {
        return "never used";
    }
    const auto it = g_life.recording_submit.find(recording);
    if (it == g_life.recording_submit.end()) {
        return "used in a recording not submitted";
    }
    submission = it->second;
    return submission > g_life.completed ? "in flight" : "finished";
}

void LifeEventLocked(std::string text) {
    g_life.events[g_life.event_seq++ % LifeEventRing] = std::move(text);
}

void LifeUseLocked(u64 handle, u64 recording, const char* where) {
    if (handle == 0) {
        return;
    }
    const auto it = g_life.objects.find(handle);
    if (it == g_life.objects.end()) {
        ++g_life.unknown_uses;
        return;
    }
    LifeObject& object = it->second;
    if (!object.alive) {
        const u64 n = ++g_life.dangling_uses;
        if (n <= LifeWarnings) {
            LOG_WARNING(Render_Vulkan, "nx2vk life: {} uses destroyed {} {:#x} (destroyed {} ms ago) [#{}]", where, object.kind, handle,
                        NowMs() - object.destroyed_ms, n);
        }
    }
    if (recording != 0) {   // a create or descriptor write is no GPU use
        object.last_use = recording;
    }
    if (object.image != 0) {
        LifeUseLocked(object.image, recording, where);
    }
}

void LifeDestroyLocked(u64 handle, const char* kind) {
    const auto it = g_life.objects.find(handle);
    if (handle == 0 || it == g_life.objects.end()) {
        return;
    }
    LifeObject& object = it->second;
    u64 submission = 0;
    const char* state = RecordingStateLocked(object.last_use, submission);
    object.alive = false;
    object.destroyed_ms = NowMs();
    LifeEventLocked(fmt::format("{} ms: {} {:#x} destroyed, last use {} (submission {}, finished through {})", object.destroyed_ms, kind, handle,
                                state, submission, g_life.completed));
    if (submission > g_life.completed) {
        const u64 n = ++g_life.inflight_destroys;
        if (n <= LifeWarnings) {
            LOG_WARNING(Render_Vulkan,
                        "nx2vk life: {} {:#x} destroyed while its last submission #{} is not seen finished (finished through #{}, "
                        "submitted {}) [#{}]",
                        kind, handle, submission, g_life.completed, g_life.submitted, n);
        }
    } else if (std::string_view{state} == "used in a recording not submitted") {
        ++g_life.unsubmitted_destroys;
    }
}

void LifeSetRefsLocked(u64 set, u64 recording, const char* where) {
    LifeUseLocked(set, recording, where);
    const auto it = g_life.sets.find(set);
    if (it == g_life.sets.end()) {
        return;
    }
    for (const auto& [slot, handles] : it->second.slots) {
        for (const u64 handle : handles) {
            LifeUseLocked(handle, recording, where);
        }
    }
}

void LifeFreeSetLocked(u64 set) {
    LifeDestroyLocked(set, "descriptor set");
    g_life.sets.erase(set);
}

// ---- hooks used by nx2_vk_bypass_diag.inc and nx2_vk_bypass.cpp ----
void LifeUseFramebuffer(VkCommandBuffer cmd, VkFramebuffer framebuffer) {
    std::scoped_lock lock{g_diag.mutex};
    const u64 recording = CurrentRecordingLocked(cmd);
    LifeUseLocked(Key(framebuffer), recording, "render pass begin (framebuffer)");
    if (const auto it = g_life.framebuffer_views.find(Key(framebuffer)); it != g_life.framebuffer_views.end()) {
        for (const u64 view : it->second) {
            LifeUseLocked(view, recording, "render pass begin (attachment)");
        }
    }
}

// g_diag.mutex held
void LifeFramebufferLocked(u64 framebuffer, const VkFramebufferCreateInfo& info) {
    LifeCreateLocked(framebuffer, "framebuffer");
    std::vector<u64> views;
    for (u32 i = 0; i < info.attachmentCount; ++i) {
        views.push_back(Key(info.pAttachments[i]));
        LifeUseLocked(views.back(), 0, "framebuffer create (attachment)");
    }
    g_life.framebuffer_views[framebuffer] = std::move(views);
}

// g_diag.mutex held
void LifeDestroyFramebufferLocked(u64 framebuffer) {
    LifeDestroyLocked(framebuffer, "framebuffer");
    g_life.framebuffer_views.erase(framebuffer);
}

// g_diag.mutex held
void LifeUsePipelineLocked(VkCommandBuffer cmd, VkPipeline pipeline) {
    LifeUseLocked(Key(pipeline), CurrentRecordingLocked(cmd), "pipeline bind");
}

// g_diag.mutex held; device memory freed: what was bound to it and whether that is still in flight
void LifeFreeMemoryLocked(u64 memory) {
    u64 bound = 0;
    u64 alive = 0;
    u64 latest = 0;
    for (const auto& [handle, object] : g_life.objects) {
        if (object.memory != memory) {
            continue;
        }
        ++bound;
        alive += object.alive ? 1 : 0;
        u64 submission = 0;
        RecordingStateLocked(object.last_use, submission);
        latest = (std::max)(latest, submission);
    }
    LifeEventLocked(fmt::format("{} ms: memory {:#x} freed with {} bound object(s), {} not destroyed, latest use submission {} (finished through {})",
                                NowMs(), memory, bound, alive, latest, g_life.completed));
    if (latest > g_life.completed) {
        const u64 n = ++g_life.inflight_destroys;
        if (n <= LifeWarnings) {
            LOG_WARNING(Render_Vulkan, "nx2vk life: memory {:#x} freed while submission #{} using it is not seen finished (finished through #{}) [#{}]",
                        memory, latest, g_life.completed, n);
        }
    }
}

void DiagSubmit(u32 count, const VkSubmitInfo* submits, VkFence fence) {
    std::scoped_lock lock{g_diag.mutex};
    const u64 submission = ++g_life.submitted;
    for (u32 s = 0; s < count; ++s) {
        for (u32 c = 0; c < submits[s].commandBufferCount; ++c) {
            g_life.recording_submit[CurrentRecordingLocked(submits[s].pCommandBuffers[c])] = submission;
            VtxSubmitLocked(Key(submits[s].pCommandBuffers[c]));
        }
    }
    if (fence != VK_NULL_HANDLE) {
        g_life.fence_submit[Key(fence)] = submission;
    }
}

void DiagFenceDone(VkFence fence) {
    std::scoped_lock lock{g_diag.mutex};
    if (const auto it = g_life.fence_submit.find(Key(fence)); it != g_life.fence_submit.end()) {
        g_life.completed = (std::max)(g_life.completed, it->second);
    }
}

void DiagFencesWaited(u32 count, const VkFence* fences, VkBool32 all) {
    if (all == VK_FALSE && count != 1) {
        return;   // one of several: which one is unknown
    }
    for (u32 i = 0; i < count; ++i) {
        DiagFenceDone(fences[i]);
    }
}

void DiagQueueIdle() {
    std::scoped_lock lock{g_diag.mutex};
    g_life.completed = g_life.submitted;
}

// ---- the game's calls ----
template <typename Handle, typename Info, typename Create>
VkResult LifeCreate(const char* name, const char* kind, Create create, VkDevice device, const Info* info, const VkAllocationCallbacks* allocator,
                    Handle* out) {
    if (allocator != nullptr) {
        NoteAllocator(name);
    }
    const VkResult r = create(device, info, nullptr, out);
    if (r == VK_SUCCESS) {
        std::scoped_lock lock{g_diag.mutex};
        LifeCreateLocked(Key(*out), kind);
    }
    return r;
}

template <typename Handle, typename Destroy>
void LifeDestroy(const char* name, const char* kind, Destroy destroy, VkDevice device, Handle handle, const VkAllocationCallbacks* allocator) {
    if (allocator != nullptr) {
        NoteAllocator(name);
    }
    {
        std::scoped_lock lock{g_diag.mutex};
        LifeDestroyLocked(Key(handle), kind);
    }
    destroy(device, handle, nullptr);
}

VkResult VKAPI_CALL LifeCreateImage(VkDevice d, const VkImageCreateInfo* i, const VkAllocationCallbacks* a, VkImage* o) {
    return LifeCreate("vkCreateImage", "image", g_create_image, d, i, a, o);
}
void VKAPI_CALL LifeDestroyImage(VkDevice d, VkImage h, const VkAllocationCallbacks* a) {
    LifeDestroy("vkDestroyImage", "image", g_destroy_image, d, h, a);
}
VkResult VKAPI_CALL LifeCreateBuffer(VkDevice d, const VkBufferCreateInfo* i, const VkAllocationCallbacks* a, VkBuffer* o) {
    const VkResult r = LifeCreate("vkCreateBuffer", "buffer", g_create_buffer, d, i, a, o);
    if (r == VK_SUCCESS) {
        std::scoped_lock lock{g_diag.mutex};
        VtxBufferLocked(Key(*o), i->size);
    }
    return r;
}
void VKAPI_CALL LifeDestroyBuffer(VkDevice d, VkBuffer h, const VkAllocationCallbacks* a) {
    LifeDestroy("vkDestroyBuffer", "buffer", g_destroy_buffer, d, h, a);
}
VkResult VKAPI_CALL LifeCreateSampler(VkDevice d, const VkSamplerCreateInfo* i, const VkAllocationCallbacks* a, VkSampler* o) {
    return LifeCreate("vkCreateSampler", "sampler", g_create_sampler, d, i, a, o);
}
void VKAPI_CALL LifeDestroySampler(VkDevice d, VkSampler h, const VkAllocationCallbacks* a) {
    LifeDestroy("vkDestroySampler", "sampler", g_destroy_sampler, d, h, a);
}
void VKAPI_CALL LifeDestroyView(VkDevice d, VkImageView h, const VkAllocationCallbacks* a) {
    LifeDestroy("vkDestroyImageView", "image view", g_destroy_view, d, h, a);
}
void VKAPI_CALL LifeDestroyPipeline(VkDevice d, VkPipeline h, const VkAllocationCallbacks* a) {
    LifeDestroy("vkDestroyPipeline", "pipeline", g_destroy_pipeline, d, h, a);
}

VkResult VKAPI_CALL LifeCreateView(VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateImageView");
    }
    const VkResult r = g_create_view(device, info, nullptr, out);
    if (r == VK_SUCCESS) {
        std::scoped_lock lock{g_diag.mutex};
        LifeCreateLocked(Key(*out), "image view");
        g_life.objects[Key(*out)].image = Key(info->image);
        LifeUseLocked(Key(info->image), 0, "image view create");
    }
    return r;
}

VkResult VKAPI_CALL LifeBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    {
        std::scoped_lock lock{g_diag.mutex};
        g_life.objects[Key(buffer)].memory = Key(memory);
        VtxBufferMemoryLocked(Key(buffer), offset);
    }
    return g_bind_buffer_memory(device, buffer, memory, offset);
}

VkResult VKAPI_CALL LifeBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
    {
        std::scoped_lock lock{g_diag.mutex};
        g_life.objects[Key(image)].memory = Key(memory);
    }
    return g_bind_image_memory(device, image, memory, offset);
}

VkResult VKAPI_CALL LifeAllocateSets(VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* out) {
    const VkResult r = g_alloc_sets(device, info, out);
    if (r == VK_SUCCESS) {
        std::scoped_lock lock{g_diag.mutex};
        for (u32 i = 0; i < info->descriptorSetCount; ++i) {
            LifeCreateLocked(Key(out[i]), "descriptor set");
            g_life.sets[Key(out[i])] = DescriptorSetRecord{Key(info->descriptorPool), {}};
            g_life.pool_sets[Key(info->descriptorPool)].push_back(Key(out[i]));
        }
    }
    return r;
}

VkResult VKAPI_CALL LifeFreeSets(VkDevice device, VkDescriptorPool pool, u32 count, const VkDescriptorSet* sets) {
    {
        std::scoped_lock lock{g_diag.mutex};
        for (u32 i = 0; i < count; ++i) {
            LifeFreeSetLocked(Key(sets[i]));
        }
    }
    return g_free_sets(device, pool, count, sets);
}

void LifeFreePoolLocked(u64 pool) {
    const auto it = g_life.pool_sets.find(pool);
    if (it == g_life.pool_sets.end()) {
        return;
    }
    for (const u64 set : it->second) {
        if (g_life.sets.contains(set)) {
            LifeFreeSetLocked(set);
        }
    }
    g_life.pool_sets.erase(it);
}

void VKAPI_CALL LifeDestroyPool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator) {
    if (allocator != nullptr) {
        NoteAllocator("vkDestroyDescriptorPool");
    }
    {
        std::scoped_lock lock{g_diag.mutex};
        LifeFreePoolLocked(Key(pool));
    }
    g_destroy_pool(device, pool, nullptr);
}

VkResult VKAPI_CALL LifeResetPool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    {
        std::scoped_lock lock{g_diag.mutex};
        LifeFreePoolLocked(Key(pool));
    }
    return g_reset_pool(device, pool, flags);
}

// g_diag.mutex held; the handles one descriptor write puts in its set
std::vector<u64> WriteHandlesLocked(const VkWriteDescriptorSet& w, u32 i) {
    switch (w.descriptorType) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return w.pImageInfo != nullptr ? std::vector<u64>{Key(w.pImageInfo[i].imageView), Key(w.pImageInfo[i].sampler)} : std::vector<u64>{};
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        return w.pBufferInfo != nullptr ? std::vector<u64>{Key(w.pBufferInfo[i].buffer)} : std::vector<u64>{};
    default:
        return {};
    }
}

void VKAPI_CALL LifeUpdateSets(VkDevice device, u32 write_count, const VkWriteDescriptorSet* writes, u32 copy_count,
                               const VkCopyDescriptorSet* copies) {
    {
        std::scoped_lock lock{g_diag.mutex};
        for (u32 k = 0; k < write_count; ++k) {
            const VkWriteDescriptorSet& w = writes[k];
            LifeUseLocked(Key(w.dstSet), 0, "descriptor write (set)");
            DescriptorSetRecord& set = g_life.sets[Key(w.dstSet)];
            for (u32 i = 0; i < w.descriptorCount; ++i) {
                std::vector<u64> handles = WriteHandlesLocked(w, i);
                for (const u64 handle : handles) {
                    LifeUseLocked(handle, 0, "descriptor write");
                }
                set.slots[(u64{w.dstBinding} << 32) | (w.dstArrayElement + i)] = std::move(handles);
            }
        }
        for (u32 k = 0; k < copy_count; ++k) {
            const VkCopyDescriptorSet& c = copies[k];
            const DescriptorSetRecord source = g_life.sets[Key(c.srcSet)];
            DescriptorSetRecord& target = g_life.sets[Key(c.dstSet)];
            for (u32 i = 0; i < c.descriptorCount; ++i) {
                const auto it = source.slots.find((u64{c.srcBinding} << 32) | (c.srcArrayElement + i));
                target.slots[(u64{c.dstBinding} << 32) | (c.dstArrayElement + i)] = it != source.slots.end() ? it->second : std::vector<u64>{};
            }
        }
    }
    g_update_sets(device, write_count, writes, copy_count, copies);
}

void VKAPI_CALL LifeBindSets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, u32 first, u32 count,
                             const VkDescriptorSet* sets, u32 dynamic_count, const u32* dynamic_offsets) {
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 recording = CurrentRecordingLocked(cmd);
        for (u32 i = 0; i < count; ++i) {
            LifeSetRefsLocked(Key(sets[i]), recording, "descriptor set bind");
        }
    }
    g_bind_sets(cmd, point, layout, first, count, sets, dynamic_count, dynamic_offsets);
}

void VKAPI_CALL LifeBindVertex(VkCommandBuffer cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 recording = CurrentRecordingLocked(cmd);
        for (u32 i = 0; i < count; ++i) {
            LifeUseLocked(Key(buffers[i]), recording, "vertex buffer bind");
        }
        VtxBindVertexLocked(Key(cmd), first, count, buffers, offsets);
    }
    g_bind_vertex(cmd, first, count, buffers, offsets);
}

void VKAPI_CALL LifeBindIndex(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    {
        std::scoped_lock lock{g_diag.mutex};
        LifeUseLocked(Key(buffer), CurrentRecordingLocked(cmd), "index buffer bind");
        VtxBindIndexLocked(Key(cmd), Key(buffer), offset, type);
    }
    g_bind_index(cmd, buffer, offset, type);
}

void VKAPI_CALL LifeCopyImage(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, u32 count,
                              const VkImageCopy* regions) {
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 recording = CurrentRecordingLocked(cmd);
        LifeUseLocked(Key(src), recording, "image copy (source)");
        LifeUseLocked(Key(dst), recording, "image copy (destination)");
    }
    g_copy_image(cmd, src, src_layout, dst, dst_layout, count, regions);
}

void VKAPI_CALL LifeCopyImageToBuffer(VkCommandBuffer cmd, VkImage src, VkImageLayout layout, VkBuffer dst, u32 count,
                                      const VkBufferImageCopy* regions) {
    {
        std::scoped_lock lock{g_diag.mutex};
        const u64 recording = CurrentRecordingLocked(cmd);
        LifeUseLocked(Key(src), recording, "image to buffer copy (source)");
        LifeUseLocked(Key(dst), recording, "image to buffer copy (destination)");
    }
    g_copy_image_to_buffer(cmd, src, layout, dst, count, regions);
}

VkResult VKAPI_CALL LifeFenceStatus(VkDevice device, VkFence fence) {
    const VkResult r = g_fence_status(device, fence);
    if (r == VK_SUCCESS) {
        DiagFenceDone(fence);
    }
    return r;
}

// g_diag.mutex held
void LogLifetimes() {
    LOG_CRITICAL(Render_Vulkan,
                 "nx2vk life: submissions {} (finished through {}); destroyed handles used {}; destroys/frees while in flight {}; destroys of "
                 "unsubmitted recordings {}; uses of untracked handles {}",
                 g_life.submitted, g_life.completed, g_life.dangling_uses, g_life.inflight_destroys, g_life.unsubmitted_destroys,
                 g_life.unknown_uses);
    const u64 first = g_life.event_seq > LifeEventRing ? g_life.event_seq - LifeEventRing : 0;
    for (u64 i = first; i < g_life.event_seq; ++i) {
        LOG_CRITICAL(Render_Vulkan, "nx2vk life:   {}", g_life.events[i % LifeEventRing]);
    }
}

#define NX2VK_FN(f) reinterpret_cast<void*>(&f)
const std::array LifeSpecials{
    Special{"vkCreateImage", NX2VK_FN(LifeCreateImage)},
    Special{"vkDestroyImage", NX2VK_FN(LifeDestroyImage)},
    Special{"vkCreateImageView", NX2VK_FN(LifeCreateView)},
    Special{"vkDestroyImageView", NX2VK_FN(LifeDestroyView)},
    Special{"vkCreateBuffer", NX2VK_FN(LifeCreateBuffer)},
    Special{"vkDestroyBuffer", NX2VK_FN(LifeDestroyBuffer)},
    Special{"vkCreateSampler", NX2VK_FN(LifeCreateSampler)},
    Special{"vkDestroySampler", NX2VK_FN(LifeDestroySampler)},
    Special{"vkBindBufferMemory", NX2VK_FN(LifeBindBufferMemory)},
    Special{"vkBindImageMemory", NX2VK_FN(LifeBindImageMemory)},
    Special{"vkAllocateDescriptorSets", NX2VK_FN(LifeAllocateSets)},
    Special{"vkFreeDescriptorSets", NX2VK_FN(LifeFreeSets)},
    Special{"vkDestroyDescriptorPool", NX2VK_FN(LifeDestroyPool)},
    Special{"vkResetDescriptorPool", NX2VK_FN(LifeResetPool)},
    Special{"vkUpdateDescriptorSets", NX2VK_FN(LifeUpdateSets)},
    Special{"vkCmdBindDescriptorSets", NX2VK_FN(LifeBindSets)},
    Special{"vkCmdBindVertexBuffers", NX2VK_FN(LifeBindVertex)},
    Special{"vkCmdBindIndexBuffer", NX2VK_FN(LifeBindIndex)},
    Special{"vkCmdCopyImage", NX2VK_FN(LifeCopyImage)},
    Special{"vkCmdCopyImageToBuffer", NX2VK_FN(LifeCopyImageToBuffer)},
    Special{"vkDestroyPipeline", NX2VK_FN(LifeDestroyPipeline)},
    Special{"vkGetFenceStatus", NX2VK_FN(LifeFenceStatus)},
};
#undef NX2VK_FN
