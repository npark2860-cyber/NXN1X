// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "video_core/nvn/nvn_storage_signature.h"

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

class Device;
class PipelineStatistics;
class Scheduler;

class ComputePipeline {
public:
    explicit ComputePipeline(const Device& device, Scheduler& scheduler, vk::PipelineCache& pipeline_cache,
                             DescriptorPool& descriptor_pool,
                             GuestDescriptorQueue& guest_descriptor_queue,
                             DescriptorBufferRing& descriptor_buffer_ring,
                             Common::ThreadWorker* thread_worker,
                             PipelineStatistics* pipeline_statistics,
                             VideoCore::ShaderNotify* shader_notify, const Shader::Info& info,
                             vk::ShaderModule spv_module, u64 shader_hash, bool live_nvn2);

    ComputePipeline& operator=(ComputePipeline&&) noexcept = delete;
    ComputePipeline(ComputePipeline&&) noexcept = delete;

    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(const ComputePipeline&) = delete;

    [[nodiscard]] bool Configure(Tegra::Engines::KeplerCompute& kepler_compute,
                                 Tegra::MemoryManager& gpu_memory, Scheduler& scheduler,
                                 BufferCache& buffer_cache, TextureCache& texture_cache);

    bool IsBound() const noexcept {
        return static_cast<bool>(pipeline);
    }

    /// Guest shader hash for diagnostics.
    [[nodiscard]] u64 ShaderHash() const noexcept {
        return shader_hash;
    }

    // NVN path (video_core/nvn): as GraphicsPipeline's Nvn* accessors
    [[nodiscard]] VkPipeline NvnPipeline() const noexcept {
        return *pipeline;
    }
    [[nodiscard]] VkPipelineLayout NvnPipelineLayout() const noexcept {
        return *pipeline_layout;
    }
    [[nodiscard]] VkDescriptorSetLayout NvnSetLayout() const noexcept {
        return *descriptor_set_layout;
    }
    [[nodiscard]] VkDescriptorUpdateTemplate NvnUpdateTemplate() const noexcept {
        return *descriptor_update_template;
    }
    [[nodiscard]] bool NvnUsesPushDescriptor() const noexcept {
        return uses_push_descriptor;
    }
    [[nodiscard]] bool NvnUsesDescriptorBuffer() const noexcept {
        return uses_descriptor_buffer;
    }
    [[nodiscard]] const DescriptorBufferLayout& NvnDescriptorBufferLayout() const noexcept {
        return descriptor_buffer_layout;
    }
    [[nodiscard]] const Shader::Info& NvnInfo() const noexcept {
        return info;
    }
    bool NvnWaitForBuild() {
        std::unique_lock lock{build_mutex};
        return build_condvar.wait_for(lock, std::chrono::seconds{10}, [this] { return NvnIsBuilt(); });
    }

    [[nodiscard]] bool NvnIsBuilt() const noexcept {
        return is_built.load(std::memory_order_acquire);
    }

    // buildnow (NPARK 11-27: the replay stood still 0.8-3.9 s waiting for a compute pipeline queued behind hundreds of graphics builds): the replay that needs this
    // pipeline takes its build out of the worker queue and runs it itself (a compute build is 4-6 ms). Returns whether it is built; *queued_ms: how long it had
    // waited in the queue, *build_ms: the build here, or the wait for a worker that had already started it (*on_worker)
    bool NvnBuildNow(double* queued_ms, double* build_ms, bool* on_worker);
    [[nodiscard]] u64 NvnShaderHash() const noexcept {
        return shader_hash;
    }

private:
    const Device& device;
    vk::PipelineCache& pipeline_cache;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    Shader::Info info;
    u64 shader_hash{};
    u32 num_descriptor_entries{};

    VideoCommon::ComputeUniformBufferSizes uniform_buffer_sizes{};

    vk::ShaderModule spv_module;
    vk::DescriptorSetLayout descriptor_set_layout;
    bool uses_push_descriptor{false};
    bool uses_descriptor_buffer{false};
    DescriptorBufferLayout descriptor_buffer_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;

    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false};
    std::atomic_bool build_claimed{false};   // buildnow: whoever sets it runs build_body (the worker or the replay)
    std::function<void()> build_body;
    std::chrono::steady_clock::time_point queued_at{};

    // Only the head owns alternatives. Keep published pipelines alive for
    // descriptor bindings and command buffers already using their handles.
    friend class PipelineCache;
    VideoCommon::Nvn::StorageSignature nvn2_storage;
    std::vector<std::unique_ptr<ComputePipeline>> nvn2_variants;
};

} // namespace Vulkan
