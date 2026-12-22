// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// One compute dispatch of a SPIR-V module on the machine's GPU, without a window: buffers in, buffers out.
// Plain Vulkan through the system loader, apart from the product's renderer, so what it runs is the module
// and nothing else of the product.

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "ampere_exec.h"
#include "common/common_types.h"
#include "common/dynamic_library.h"
#include "video_core/vulkan_common/vulkan.h"

namespace AmpereExec {

#define AMPERE_EXEC_INSTANCE_FUNCTIONS(X)                                                                              \
    X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceFeatures2)        \
    X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(GetDeviceProcAddr)

#define AMPERE_EXEC_DEVICE_FUNCTIONS(X)                                                                                \
    X(DestroyDevice) X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements)                 \
    X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) X(CreateShaderModule)              \
    X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreatePipelineLayout)          \
    X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline) X(CreateDescriptorPool)                      \
    X(DestroyDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool)                    \
    X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline)       \
    X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(QueueSubmit) X(QueueWaitIdle)

struct VulkanFunctions {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr{};
    PFN_vkCreateInstance CreateInstance{};
#define X(name) PFN_vk##name name{};
    AMPERE_EXEC_INSTANCE_FUNCTIONS(X)
    AMPERE_EXEC_DEVICE_FUNCTIONS(X)
#undef X
};

/// A buffer bound to the dispatch. A storage buffer's bytes after the run replace `data`.
struct BoundBuffer {
    u32 binding{};
    VkDescriptorType type{};
    std::vector<u8> data;
};

constexpr u32 PUSH_CONSTANT_BYTES = 128;   // Vulkan's guaranteed minimum; zeros, for a module that declares a block

namespace Detail {

/// The objects of one run, destroyed when the run ends, however it ends.
struct RunObjects {
    const VulkanFunctions& vk;
    VkDevice device{};
    VkShaderModule module{};
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool descriptors{};
    VkCommandPool commands{};
    std::vector<VkBuffer> buffers;
    std::vector<VkDeviceMemory> memories;

    RunObjects(const VulkanFunctions& vk_, VkDevice device_) : vk{vk_}, device{device_} {}
    RunObjects(const RunObjects&) = delete;
    RunObjects& operator=(const RunObjects&) = delete;

    ~RunObjects() {
        vk.DestroyCommandPool(device, commands, nullptr);
        vk.DestroyDescriptorPool(device, descriptors, nullptr);
        for (const VkBuffer buffer : buffers) {
            vk.DestroyBuffer(device, buffer, nullptr);
        }
        for (const VkDeviceMemory memory : memories) {
            vk.FreeMemory(device, memory, nullptr);
        }
        vk.DestroyPipeline(device, pipeline, nullptr);
        vk.DestroyPipelineLayout(device, layout, nullptr);
        vk.DestroyDescriptorSetLayout(device, set_layout, nullptr);
        vk.DestroyShaderModule(device, module, nullptr);
    }
};

inline std::string Failure(const char* call, VkResult result) {
    return result == VK_SUCCESS ? std::string{} : fmt::format("{}: VkResult {}", call, static_cast<int>(result));
}

} // namespace Detail

/// How ComputeDevice::RunWithin ended.
enum class RunEnd : u8 {
    Ran,
    Failed,
    /// The dispatch had not finished in time and may still be running: see RunWithin.
    TimedOut,
    DeviceLost,
};

struct TimedRun {
    RunEnd end{};
    std::string error;   // empty when it ran
};

class ComputeDevice {
public:
    ComputeDevice(const ComputeDevice&) = delete;
    ComputeDevice& operator=(const ComputeDevice&) = delete;

    ~ComputeDevice() {
        if (device != VK_NULL_HANDLE) {
            vk.DestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vk.DestroyInstance(instance, nullptr);
        }
    }

    /// The first GPU that is not a software rasterizer, with every feature it reports enabled.
    /// Null with the reason in `why` when the machine has none.
    [[nodiscard]] static std::unique_ptr<ComputeDevice> Open(std::string& why) {
        std::unique_ptr<ComputeDevice> opened{new ComputeDevice};
        why = opened->OpenInstance();
        if (why.empty()) {
            why = opened->OpenDevice();
        }
        return why.empty() ? std::move(opened) : nullptr;
    }

    [[nodiscard]] const VkPhysicalDeviceProperties& Properties() const noexcept {
        return properties;
    }
    [[nodiscard]] const VkPhysicalDeviceFeatures& Features() const noexcept {
        return features.features;
    }
    [[nodiscard]] const VkPhysicalDeviceVulkan12Features& Features12() const noexcept {
        return features12;
    }

    /// One dispatch of `groups` workgroups. Empty when it ran, else the call that failed.
    [[nodiscard]] std::string Run(std::span<const u32> spirv, std::span<BoundBuffer> buffers, std::array<u32, 3> groups) const {
        Detail::RunObjects run{vk, device};
        if (std::string error = MakePipeline(run, spirv, buffers); !error.empty()) {
            return error;
        }
        if (std::string error = MakeBuffers(run, buffers); !error.empty()) {
            return error;
        }
        VkDescriptorSet set{};
        if (std::string error = MakeDescriptorSet(run, buffers, set); !error.empty()) {
            return error;
        }
        if (std::string error = Dispatch(run, set, groups); !error.empty()) {
            return error;
        }
        return ReadBack(run, buffers);
    }

    /// Run, waiting for the dispatch at most `timeout_ns`, so a program that never ends cannot stop the caller.
    /// After TimedOut the GPU may still use the run's objects, so they are left alive; the caller must leave this
    /// device alive too (destroying either while the dispatch runs is undefined behaviour) and open another.
    [[nodiscard]] TimedRun RunWithin(std::span<const u32> spirv, std::span<BoundBuffer> buffers, std::array<u32, 3> groups,
                                     u64 timeout_ns) const {
        auto run = std::make_unique<Detail::RunObjects>(vk, device);
        std::string error = MakePipeline(*run, spirv, buffers);
        if (error.empty()) {
            error = MakeBuffers(*run, buffers);
        }
        VkDescriptorSet set{};
        if (error.empty()) {
            error = MakeDescriptorSet(*run, buffers, set);
        }
        if (!error.empty()) {
            return {RunEnd::Failed, error};
        }
        const auto create_fence = reinterpret_cast<PFN_vkCreateFence>(vk.GetDeviceProcAddr(device, "vkCreateFence"));
        const auto destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(vk.GetDeviceProcAddr(device, "vkDestroyFence"));
        const auto wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(vk.GetDeviceProcAddr(device, "vkWaitForFences"));
        if (create_fence == nullptr || destroy_fence == nullptr || wait_for_fences == nullptr) {
            return {RunEnd::Failed, "no fence functions"};
        }
        const VkFenceCreateInfo fence_create{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence{};
        error = Detail::Failure("vkCreateFence", create_fence(device, &fence_create, nullptr, &fence));
        if (!error.empty()) {
            return {RunEnd::Failed, error};
        }
        error = Dispatch(*run, set, groups, fence);
        if (!error.empty()) {
            destroy_fence(device, fence, nullptr);
            const bool lost = error == Detail::Failure("vkQueueSubmit", VK_ERROR_DEVICE_LOST);
            return {lost ? RunEnd::DeviceLost : RunEnd::Failed, error};
        }
        const VkResult waited = wait_for_fences(device, 1, &fence, VK_TRUE, timeout_ns);
        if (waited == VK_TIMEOUT) {
            // The run's objects and the fence stay alive: the dispatch may still use them
            static_cast<void>(run.release());
            return {RunEnd::TimedOut, "vkWaitForFences: the dispatch did not finish in time"};
        }
        destroy_fence(device, fence, nullptr);
        if (waited != VK_SUCCESS) {
            const RunEnd end = waited == VK_ERROR_DEVICE_LOST ? RunEnd::DeviceLost : RunEnd::Failed;
            return {end, Detail::Failure("vkWaitForFences", waited)};
        }
        error = ReadBack(*run, buffers);
        return {error.empty() ? RunEnd::Ran : RunEnd::Failed, error};
    }

private:
    ComputeDevice() = default;

    [[nodiscard]] std::string OpenInstance() {
#ifdef _WIN32
        constexpr const char* LOADER = "vulkan-1.dll";
#else
        constexpr const char* LOADER = "libvulkan.so.1";
#endif
        if (!library.Open(LOADER) || !library.GetSymbol("vkGetInstanceProcAddr", &vk.GetInstanceProcAddr)) {
            return "no Vulkan loader";
        }
        vk.CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vk.GetInstanceProcAddr(nullptr, "vkCreateInstance"));
        if (vk.CreateInstance == nullptr) {
            return "no vkCreateInstance";
        }
        const VkApplicationInfo application{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                            .pApplicationName = "ampere_exec",
                                            .apiVersion = VK_API_VERSION_1_3};
        const VkInstanceCreateInfo create{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &application};
        if (std::string error = Detail::Failure("vkCreateInstance", vk.CreateInstance(&create, nullptr, &instance)); !error.empty()) {
            return error;
        }
#define X(name) vk.name = reinterpret_cast<PFN_vk##name>(vk.GetInstanceProcAddr(instance, "vk" #name));
        AMPERE_EXEC_INSTANCE_FUNCTIONS(X)
#undef X
        return vk.GetPhysicalDeviceFeatures2 != nullptr ? std::string{} : "the loader is older than Vulkan 1.1";
    }

    [[nodiscard]] bool Choose(VkPhysicalDevice candidate) {
        VkPhysicalDeviceProperties candidate_properties{};
        vk.GetPhysicalDeviceProperties(candidate, &candidate_properties);
        if (candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || candidate_properties.apiVersion < VK_API_VERSION_1_1) {
            return false;
        }
        u32 family_count{};
        vk.GetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vk.GetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (u32 family = 0; family < family_count; ++family) {
            if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                physical = candidate;
                properties = candidate_properties;
                queue_family = family;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::string OpenDevice() {
        u32 count{};
        vk.EnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> candidates(count);
        vk.EnumeratePhysicalDevices(instance, &count, candidates.data());
        candidates.resize(count);
        if (!std::ranges::any_of(candidates, [this](VkPhysicalDevice candidate) { return Choose(candidate); })) {
            return "no GPU with a compute queue";
        }
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (properties.apiVersion >= VK_API_VERSION_1_2) {
            features.pNext = &features11;
            features11.pNext = &features12;
        }
        if (properties.apiVersion >= VK_API_VERSION_1_3) {
            features12.pNext = &features13;
        }
        vk.GetPhysicalDeviceFeatures2(physical, &features);
        vk.GetPhysicalDeviceMemoryProperties(physical, &memory);
        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo queue_create{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                                   .queueFamilyIndex = queue_family,
                                                   .queueCount = 1,
                                                   .pQueuePriorities = &priority};
        const VkDeviceCreateInfo create{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                        .pNext = &features,
                                        .queueCreateInfoCount = 1,
                                        .pQueueCreateInfos = &queue_create};
        if (std::string error = Detail::Failure("vkCreateDevice", vk.CreateDevice(physical, &create, nullptr, &device)); !error.empty()) {
            return error;
        }
#define X(name) vk.name = reinterpret_cast<PFN_vk##name>(vk.GetDeviceProcAddr(device, "vk" #name));
        AMPERE_EXEC_DEVICE_FUNCTIONS(X)
#undef X
        vk.GetDeviceQueue(device, queue_family, 0, &queue);
        return {};
    }

    [[nodiscard]] std::string MakePipeline(Detail::RunObjects& run, std::span<const u32> spirv,
                                           std::span<const BoundBuffer> buffers) const {
        const VkShaderModuleCreateInfo module_create{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                                     .codeSize = spirv.size_bytes(),
                                                     .pCode = spirv.data()};
        if (std::string error = Detail::Failure("vkCreateShaderModule", vk.CreateShaderModule(device, &module_create, nullptr, &run.module)); !error.empty()) {
            return error;
        }
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (const BoundBuffer& buffer : buffers) {
            bindings.push_back({.binding = buffer.binding,
                                .descriptorType = buffer.type,
                                .descriptorCount = 1,
                                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        }
        const VkDescriptorSetLayoutCreateInfo set_create{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                         .bindingCount = static_cast<u32>(bindings.size()),
                                                         .pBindings = bindings.data()};
        if (std::string error = Detail::Failure("vkCreateDescriptorSetLayout", vk.CreateDescriptorSetLayout(device, &set_create, nullptr, &run.set_layout)); !error.empty()) {
            return error;
        }
        const VkPushConstantRange push{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = PUSH_CONSTANT_BYTES};
        const VkPipelineLayoutCreateInfo layout_create{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                       .setLayoutCount = 1,
                                                       .pSetLayouts = &run.set_layout,
                                                       .pushConstantRangeCount = 1,
                                                       .pPushConstantRanges = &push};
        if (std::string error = Detail::Failure("vkCreatePipelineLayout", vk.CreatePipelineLayout(device, &layout_create, nullptr, &run.layout)); !error.empty()) {
            return error;
        }
        const VkComputePipelineCreateInfo pipeline_create{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                      .module = run.module,
                      .pName = "main"},
            .layout = run.layout};
        return Detail::Failure("vkCreateComputePipelines",
                               vk.CreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_create, nullptr, &run.pipeline));
    }

    [[nodiscard]] std::optional<u32> HostMemoryType(u32 allowed_types) const {
        constexpr VkMemoryPropertyFlags WANTED = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (u32 type = 0; type < memory.memoryTypeCount; ++type) {
            if ((allowed_types & (1u << type)) != 0 && (memory.memoryTypes[type].propertyFlags & WANTED) == WANTED) {
                return type;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::string MakeBuffer(Detail::RunObjects& run, const BoundBuffer& bound) const {
        const bool storage = bound.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const VkBufferUsageFlags usage = storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        const VkBufferCreateInfo create{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                        .size = bound.data.size(),
                                        .usage = usage,
                                        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        VkBuffer buffer{};
        if (std::string error = Detail::Failure("vkCreateBuffer", vk.CreateBuffer(device, &create, nullptr, &buffer)); !error.empty()) {
            return error;
        }
        run.buffers.push_back(buffer);
        VkMemoryRequirements requirements{};
        vk.GetBufferMemoryRequirements(device, buffer, &requirements);
        const std::optional<u32> type = HostMemoryType(requirements.memoryTypeBits);
        if (!type) {
            return "no host visible memory type for a buffer";
        }
        const VkMemoryAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                            .allocationSize = requirements.size,
                                            .memoryTypeIndex = *type};
        VkDeviceMemory block{};
        if (std::string error = Detail::Failure("vkAllocateMemory", vk.AllocateMemory(device, &allocate, nullptr, &block)); !error.empty()) {
            return error;
        }
        run.memories.push_back(block);
        if (std::string error = Detail::Failure("vkBindBufferMemory", vk.BindBufferMemory(device, buffer, block, 0)); !error.empty()) {
            return error;
        }
        void* mapped{};
        if (std::string error = Detail::Failure("vkMapMemory", vk.MapMemory(device, block, 0, VK_WHOLE_SIZE, 0, &mapped)); !error.empty()) {
            return error;
        }
        std::memcpy(mapped, bound.data.data(), bound.data.size());
        vk.UnmapMemory(device, block);
        return {};
    }

    [[nodiscard]] std::string MakeBuffers(Detail::RunObjects& run, std::span<const BoundBuffer> buffers) const {
        for (const BoundBuffer& bound : buffers) {
            if (std::string error = MakeBuffer(run, bound); !error.empty()) {
                return error;
            }
        }
        return {};
    }

    [[nodiscard]] std::string MakeDescriptorSet(Detail::RunObjects& run, std::span<const BoundBuffer> buffers,
                                                VkDescriptorSet& set) const {
        const u32 count = static_cast<u32>((std::max<size_t>)(buffers.size(), 1));
        const std::array sizes{VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, count},
                               VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count}};
        const VkDescriptorPoolCreateInfo pool_create{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                                     .maxSets = 1,
                                                     .poolSizeCount = static_cast<u32>(sizes.size()),
                                                     .pPoolSizes = sizes.data()};
        if (std::string error = Detail::Failure("vkCreateDescriptorPool", vk.CreateDescriptorPool(device, &pool_create, nullptr, &run.descriptors)); !error.empty()) {
            return error;
        }
        const VkDescriptorSetAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                   .descriptorPool = run.descriptors,
                                                   .descriptorSetCount = 1,
                                                   .pSetLayouts = &run.set_layout};
        if (std::string error = Detail::Failure("vkAllocateDescriptorSets", vk.AllocateDescriptorSets(device, &allocate, &set)); !error.empty()) {
            return error;
        }
        std::vector<VkDescriptorBufferInfo> infos(buffers.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size());
        for (size_t index = 0; index < buffers.size(); ++index) {
            infos[index] = {.buffer = run.buffers[index], .offset = 0, .range = VK_WHOLE_SIZE};
            writes[index] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                             .dstSet = set,
                             .dstBinding = buffers[index].binding,
                             .descriptorCount = 1,
                             .descriptorType = buffers[index].type,
                             .pBufferInfo = &infos[index]};
        }
        vk.UpdateDescriptorSets(device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
        return {};
    }

    /// With a fence the submission signals it and the caller waits for it; without one this waits for the queue.
    [[nodiscard]] std::string Dispatch(Detail::RunObjects& run, VkDescriptorSet set, std::array<u32, 3> groups,
                                       VkFence fence = VK_NULL_HANDLE) const {
        const VkCommandPoolCreateInfo pool_create{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = queue_family};
        if (std::string error = Detail::Failure("vkCreateCommandPool", vk.CreateCommandPool(device, &pool_create, nullptr, &run.commands)); !error.empty()) {
            return error;
        }
        const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                                   .commandPool = run.commands,
                                                   .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                                   .commandBufferCount = 1};
        VkCommandBuffer commands{};
        if (std::string error = Detail::Failure("vkAllocateCommandBuffers", vk.AllocateCommandBuffers(device, &allocate, &commands)); !error.empty()) {
            return error;
        }
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        const std::array<u8, PUSH_CONSTANT_BYTES> zeros{};
        if (std::string error = Detail::Failure("vkBeginCommandBuffer", vk.BeginCommandBuffer(commands, &begin)); !error.empty()) {
            return error;
        }
        vk.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, run.pipeline);
        vk.CmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, run.layout, 0, 1, &set, 0, nullptr);
        vk.CmdPushConstants(commands, run.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_CONSTANT_BYTES, zeros.data());
        vk.CmdDispatch(commands, groups[0], groups[1], groups[2]);
        if (std::string error = Detail::Failure("vkEndCommandBuffer", vk.EndCommandBuffer(commands)); !error.empty()) {
            return error;
        }
        const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &commands};
        if (std::string error = Detail::Failure("vkQueueSubmit", vk.QueueSubmit(queue, 1, &submit, fence)); !error.empty()) {
            return error;
        }
        if (fence != VK_NULL_HANDLE) {
            return {};
        }
        return Detail::Failure("vkQueueWaitIdle", vk.QueueWaitIdle(queue));
    }

    [[nodiscard]] std::string ReadBack(const Detail::RunObjects& run, std::span<BoundBuffer> buffers) const {
        for (size_t index = 0; index < buffers.size(); ++index) {
            if (buffers[index].type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
                continue;
            }
            void* mapped{};
            if (std::string error = Detail::Failure("vkMapMemory", vk.MapMemory(device, run.memories[index], 0, VK_WHOLE_SIZE, 0, &mapped)); !error.empty()) {
                return error;
            }
            std::memcpy(buffers[index].data.data(), mapped, buffers[index].data.size());
            vk.UnmapMemory(device, run.memories[index]);
        }
        return {};
    }

    Common::DynamicLibrary library;
    VulkanFunctions vk{};
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    u32 queue_family{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceFeatures2 features{};
    VkPhysicalDeviceVulkan11Features features11{};
    VkPhysicalDeviceVulkan12Features features12{};
    VkPhysicalDeviceVulkan13Features features13{};
};

/// Settings made from the test's device when no product profile record is at hand: enough for valid
/// SPIR-V on this device, not the values the product translates with.
[[nodiscard]] inline HostSettings StandInSettings(const ComputeDevice& device) {
    const VkPhysicalDeviceProperties& properties = device.Properties();
    const VkPhysicalDeviceFeatures& core = device.Features();
    const u32 alignment = static_cast<u32>(properties.limits.minStorageBufferOffsetAlignment);
    HostSettings settings{};
    settings.profile.supported_spirv = properties.apiVersion >= VK_API_VERSION_1_3   ? 0x00010600u
                                       : properties.apiVersion >= VK_API_VERSION_1_2 ? 0x00010500u
                                                                                     : 0x00010300u;
    settings.profile.unified_descriptor_binding = true;
    settings.profile.support_int8 = device.Features12().shaderInt8 != VK_FALSE;
    settings.profile.support_int16 = core.shaderInt16 != VK_FALSE;
    settings.profile.support_int64 = core.shaderInt64 != VK_FALSE;
    settings.profile.min_ssbo_alignment = alignment;
    settings.host_info.min_ssbo_alignment = alignment;
    settings.host_info.support_float64 = core.shaderFloat64 != VK_FALSE;
    settings.host_info.support_float16 = device.Features12().shaderFloat16 != VK_FALSE;
    settings.host_info.support_int64 = core.shaderInt64 != VK_FALSE;
    settings.host_info.support_snorm_render_buffer = true;
    settings.host_info.support_conditional_barrier = true;
    return settings;
}

} // namespace AmpereExec
