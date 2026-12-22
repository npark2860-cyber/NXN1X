// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The Vulkan objects of one offscreen draw for the graphics harness (ampere_exec_graphics.h): its targets, render pass,
// pipeline, buffers and command buffer, made on a device GraphicsDevice opened, and the readback after it.

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ampere_exec_vulkan.h"
#include "common/common_types.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "video_core/vulkan_common/vulkan.h"

namespace AmpereExec::Graphics {

#define AMPERE_GRAPHICS_INSTANCE_FUNCTIONS(X)                                                                          \
    X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceProperties2)      \
    X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties)       \
    X(GetPhysicalDeviceFormatProperties) X(EnumerateDeviceExtensionProperties) X(CreateDevice) X(GetDeviceProcAddr)

#define AMPERE_GRAPHICS_DEVICE_FUNCTIONS(X)                                                                            \
    X(DestroyDevice) X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements)                 \
    X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) X(CreateImage) X(DestroyImage)     \
    X(GetImageMemoryRequirements) X(BindImageMemory) X(CreateImageView) X(DestroyImageView) X(CreateShaderModule)      \
    X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreatePipelineLayout)          \
    X(DestroyPipelineLayout) X(CreateRenderPass) X(DestroyRenderPass) X(CreateFramebuffer) X(DestroyFramebuffer)       \
    X(CreateGraphicsPipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool)                     \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool)                       \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) X(CmdBindDescriptorSets)    \
    X(CmdPushConstants) X(CmdBindVertexBuffers) X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdDraw)                   \
    X(CmdCopyImageToBuffer) X(CmdPipelineBarrier) X(CreateFence) X(DestroyFence) X(WaitForFences) X(QueueSubmit)

#define AMPERE_GRAPHICS_CAPTURE_FUNCTIONS(X)                                                                           \
    X(CmdBindTransformFeedbackBuffersEXT) X(CmdBeginTransformFeedbackEXT) X(CmdEndTransformFeedbackEXT)

struct GraphicsFunctions {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr{};
    PFN_vkCreateInstance CreateInstance{};
#define X(name) PFN_vk##name name{};
    AMPERE_GRAPHICS_INSTANCE_FUNCTIONS(X)
    AMPERE_GRAPHICS_DEVICE_FUNCTIONS(X)
    AMPERE_GRAPHICS_CAPTURE_FUNCTIONS(X)
#undef X
};

constexpr u32 TARGET_SIZE = 16;   // the offscreen target's width and height
constexpr u32 TARGET_PIXELS = TARGET_SIZE * TARGET_SIZE;
constexpr u32 COLOR_TEXEL_BYTES = 16;   // R32G32B32A32
constexpr u32 DEPTH_TEXEL_BYTES = 4;    // D32_SFLOAT
constexpr VkFormat DEPTH_FORMAT = VK_FORMAT_D32_SFLOAT;
constexpr u32 CLEAR_WORD = 0xdeadbeef;   // every word of a target and of the capture before the draw: untouched places show it
constexpr float CLEAR_DEPTH = 1.0f;
constexpr u64 FENCE_TIMEOUT_NS = 5'000'000'000ULL;   // a looping program fails the run instead of hanging the test
constexpr u64 LOSS_GRACE_NS = 10'000'000'000ULL;     // after a timeout: time for the driver to finish or lose the device

/// Device extensions a module of the product's profile may need, enabled where the device has them
constexpr std::array<const char*, 5> WANTED_EXTENSIONS{
    VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME, "VK_KHR_fragment_shader_barycentric", "VK_NV_fragment_shader_barycentric",
    "VK_EXT_shader_viewport_index_layer", "VK_EXT_shader_stencil_export",
};

/// A color target for the fragment output at `location`.
struct ColorTarget {
    u32 location{};
    VkFormat format{};
};

/// A vertex attribute: four 32-bit components, at 16 bytes times its place in the interleaved vertex record.
struct VertexInput {
    u32 location{};
    VkFormat format{};
};

struct DrawSetup {
    std::span<const u32> vertex;
    /// Empty for a vertex capture: rasterization is then discarded
    std::span<const u32> fragment;
    /// The stage the buffers are bound to
    VkShaderStageFlags resource_stage{};
    std::vector<VertexInput> inputs;
    std::vector<u8> vertices;
    u32 vertex_count{};
    std::vector<ColorTarget> colors;
    bool depth{};
    /// Bytes a vertex in transform feedback buffer 0; 0 for none
    u32 capture_stride{};
    bool uses_render_area{};
};

struct DrawResult {
    std::vector<std::vector<u8>> colors;   // per DrawSetup::colors, TARGET_PIXELS texels in rows
    std::vector<u8> depth;
    std::vector<u8> capture;
};

namespace DrawDetail {

struct HostBuffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceSize size{};
};

struct Target {
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory memory{};
    HostBuffer readback{};
};

/// The objects of one draw, destroyed when the draw ends, however it ends. A draw that did not finish is abandoned:
/// the GPU may still use its objects, so they are left alone.
struct DrawObjects {
    const GraphicsFunctions& vk;
    VkDevice device{};
    std::vector<VkShaderModule> modules;
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkRenderPass render_pass{};
    VkFramebuffer framebuffer{};
    VkPipeline pipeline{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set{};
    VkCommandPool commands{};
    VkCommandBuffer command_buffer{};
    VkFence fence{};
    std::vector<Target> targets;   // DrawSetup::colors, then depth
    std::vector<HostBuffer> resources;   // one per bound buffer
    HostBuffer vertices{};
    HostBuffer capture{};
    bool abandoned{};

    DrawObjects(const GraphicsFunctions& vk_, VkDevice device_) : vk{vk_}, device{device_} {}
    DrawObjects(const DrawObjects&) = delete;
    DrawObjects& operator=(const DrawObjects&) = delete;

    ~DrawObjects() {
        if (abandoned) {
            return;
        }
        vk.DestroyCommandPool(device, commands, nullptr);
        vk.DestroyFence(device, fence, nullptr);
        vk.DestroyDescriptorPool(device, descriptors, nullptr);
        vk.DestroyFramebuffer(device, framebuffer, nullptr);
        for (Target& target : targets) {
            vk.DestroyImageView(device, target.view, nullptr);
            vk.DestroyImage(device, target.image, nullptr);
            vk.FreeMemory(device, target.memory, nullptr);
            Destroy(target.readback);
        }
        for (HostBuffer& buffer : resources) {
            Destroy(buffer);
        }
        Destroy(vertices);
        Destroy(capture);
        vk.DestroyPipeline(device, pipeline, nullptr);
        vk.DestroyRenderPass(device, render_pass, nullptr);
        vk.DestroyPipelineLayout(device, layout, nullptr);
        vk.DestroyDescriptorSetLayout(device, set_layout, nullptr);
        for (const VkShaderModule module : modules) {
            vk.DestroyShaderModule(device, module, nullptr);
        }
    }

    void Destroy(HostBuffer& buffer) const {
        vk.DestroyBuffer(device, buffer.buffer, nullptr);
        vk.FreeMemory(device, buffer.memory, nullptr);
    }
};

/// The push constants the product's graphics pipelines give (vk_graphics_pipeline.cpp ConfigureDraw): no texture or
/// image rescaled, down factor 1, then the render area over the start when a stage uses it.
inline std::array<u8, PUSH_CONSTANT_BYTES> PushConstants(bool uses_render_area) {
    using Shader::Backend::SPIRV::RenderAreaLayout;
    using Shader::Backend::SPIRV::RescalingLayout;
    static_assert(sizeof(RescalingLayout) <= PUSH_CONSTANT_BYTES && sizeof(RenderAreaLayout) <= PUSH_CONSTANT_BYTES);
    std::array<u8, PUSH_CONSTANT_BYTES> data{};
    const float down_factor = 1.0f;
    std::memcpy(data.data() + Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, &down_factor, sizeof(down_factor));
    if (uses_render_area) {
        const std::array<float, 4> area{static_cast<float>(TARGET_SIZE), static_cast<float>(TARGET_SIZE), 0.0f, 0.0f};
        std::memcpy(data.data() + Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET, area.data(), sizeof(area));
    }
    return data;
}

/// Makes, records and reads back the objects of one draw on an open device.
class DrawBuilder {
public:
    DrawBuilder(const GraphicsFunctions& vk_, VkDevice device_, VkPhysicalDevice physical_,
                const VkPhysicalDeviceMemoryProperties& memory_, u32 queue_family_)
        : vk{vk_}, device{device_}, physical{physical_}, memory{memory_}, queue_family{queue_family_} {}

    [[nodiscard]] std::optional<u32> MemoryType(u32 allowed_types, VkMemoryPropertyFlags wanted) const {
        for (u32 type = 0; type < memory.memoryTypeCount; ++type) {
            if ((allowed_types & (1u << type)) != 0 && (memory.memoryTypes[type].propertyFlags & wanted) == wanted) {
                return type;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::string Allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags wanted, bool required,
                                       VkDeviceMemory& block) const {
        std::optional<u32> type = MemoryType(requirements.memoryTypeBits, wanted);
        if (!type && !required) {
            type = MemoryType(requirements.memoryTypeBits, 0);
        }
        if (!type) {
            return "no memory type for a resource";
        }
        const VkMemoryAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                            .allocationSize = requirements.size,
                                            .memoryTypeIndex = *type};
        return Detail::Failure("vkAllocateMemory", vk.AllocateMemory(device, &allocate, nullptr, &block));
    }

    /// A buffer in host visible, coherent memory holding `data`, then zeros up to `size`.
    [[nodiscard]] std::string MakeHostBuffer(VkBufferUsageFlags usage, VkDeviceSize size, std::span<const u8> data,
                                             DrawDetail::HostBuffer& out) const {
        const VkBufferCreateInfo create{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                        .size = (std::max<VkDeviceSize>)(size, 4),
                                        .usage = usage,
                                        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        if (std::string error = Detail::Failure("vkCreateBuffer", vk.CreateBuffer(device, &create, nullptr, &out.buffer)); !error.empty()) {
            return error;
        }
        out.size = create.size;
        VkMemoryRequirements requirements{};
        vk.GetBufferMemoryRequirements(device, out.buffer, &requirements);
        constexpr VkMemoryPropertyFlags HOST = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (std::string error = Allocate(requirements, HOST, true, out.memory); !error.empty()) {
            return error;
        }
        if (std::string error = Detail::Failure("vkBindBufferMemory", vk.BindBufferMemory(device, out.buffer, out.memory, 0)); !error.empty()) {
            return error;
        }
        void* mapped{};
        if (std::string error = Detail::Failure("vkMapMemory", vk.MapMemory(device, out.memory, 0, VK_WHOLE_SIZE, 0, &mapped)); !error.empty()) {
            return error;
        }
        std::memset(mapped, 0, static_cast<size_t>(out.size));
        std::memcpy(mapped, data.data(), (std::min<size_t>)(data.size(), static_cast<size_t>(out.size)));
        vk.UnmapMemory(device, out.memory);
        return {};
    }

    [[nodiscard]] std::string ReadHostBuffer(const DrawDetail::HostBuffer& buffer, std::vector<u8>& out) const {
        void* mapped{};
        if (std::string error = Detail::Failure("vkMapMemory", vk.MapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &mapped)); !error.empty()) {
            return error;
        }
        std::memcpy(out.data(), mapped, (std::min<size_t>)(out.size(), static_cast<size_t>(buffer.size)));
        vk.UnmapMemory(device, buffer.memory);
        return {};
    }

    [[nodiscard]] std::string MakeShaderModule(DrawDetail::DrawObjects& run, std::span<const u32> spirv) const {
        const VkShaderModuleCreateInfo create{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                              .codeSize = spirv.size_bytes(),
                                              .pCode = spirv.data()};
        VkShaderModule module{};
        std::string error = Detail::Failure("vkCreateShaderModule", vk.CreateShaderModule(device, &create, nullptr, &module));
        run.modules.push_back(module);
        return error;
    }

    [[nodiscard]] std::string MakeLayouts(DrawDetail::DrawObjects& run, const DrawSetup& setup, std::span<const BoundBuffer> buffers) const {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (const BoundBuffer& buffer : buffers) {
            bindings.push_back({.binding = buffer.binding,
                                .descriptorType = buffer.type,
                                .descriptorCount = 1,
                                .stageFlags = setup.resource_stage});
        }
        const VkDescriptorSetLayoutCreateInfo set_create{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                         .bindingCount = static_cast<u32>(bindings.size()),
                                                         .pBindings = bindings.data()};
        if (std::string error = Detail::Failure("vkCreateDescriptorSetLayout", vk.CreateDescriptorSetLayout(device, &set_create, nullptr, &run.set_layout)); !error.empty()) {
            return error;
        }
        const VkPushConstantRange push{.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .offset = 0, .size = PUSH_CONSTANT_BYTES};
        const VkPipelineLayoutCreateInfo layout_create{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                       .setLayoutCount = 1,
                                                       .pSetLayouts = &run.set_layout,
                                                       .pushConstantRangeCount = 1,
                                                       .pPushConstantRanges = &push};
        return Detail::Failure("vkCreatePipelineLayout", vk.CreatePipelineLayout(device, &layout_create, nullptr, &run.layout));
    }

    [[nodiscard]] std::string MakeTarget(VkFormat format, bool depth, DrawDetail::Target& target) const {
        const VkImageUsageFlags usage = (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const VkImageCreateInfo create{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                       .imageType = VK_IMAGE_TYPE_2D,
                                       .format = format,
                                       .extent = {TARGET_SIZE, TARGET_SIZE, 1},
                                       .mipLevels = 1,
                                       .arrayLayers = 1,
                                       .samples = VK_SAMPLE_COUNT_1_BIT,
                                       .tiling = VK_IMAGE_TILING_OPTIMAL,
                                       .usage = usage,
                                       .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                                       .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        if (std::string error = Detail::Failure("vkCreateImage", vk.CreateImage(device, &create, nullptr, &target.image)); !error.empty()) {
            return error;
        }
        VkMemoryRequirements requirements{};
        vk.GetImageMemoryRequirements(device, target.image, &requirements);
        if (std::string error = Allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, target.memory); !error.empty()) {
            return error;
        }
        if (std::string error = Detail::Failure("vkBindImageMemory", vk.BindImageMemory(device, target.image, target.memory, 0)); !error.empty()) {
            return error;
        }
        const VkImageViewCreateInfo view_create{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = target.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (std::string error = Detail::Failure("vkCreateImageView", vk.CreateImageView(device, &view_create, nullptr, &target.view)); !error.empty()) {
            return error;
        }
        const VkDeviceSize bytes = VkDeviceSize{TARGET_PIXELS} * (depth ? DEPTH_TEXEL_BYTES : COLOR_TEXEL_BYTES);
        return MakeHostBuffer(VK_BUFFER_USAGE_TRANSFER_DST_BIT, bytes, {}, target.readback);
    }

    [[nodiscard]] std::string MakeTargets(DrawDetail::DrawObjects& run, const DrawSetup& setup) const {
        if (setup.depth) {
            VkFormatProperties support{};
            vk.GetPhysicalDeviceFormatProperties(physical, DEPTH_FORMAT, &support);
            if ((support.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) {
                return "no D32_SFLOAT depth target on this device";
            }
        }
        run.targets.resize(setup.colors.size() + (setup.depth ? 1 : 0));
        for (size_t index = 0; index < run.targets.size(); ++index) {
            const bool depth = index == setup.colors.size();
            const VkFormat format = depth ? DEPTH_FORMAT : setup.colors[index].format;
            if (std::string error = MakeTarget(format, depth, run.targets[index]); !error.empty()) {
                return error;
            }
        }
        return {};
    }

    /// One subpass; color reference `location` is the target of that fragment output. Every target ends ready to be copied.
    [[nodiscard]] std::string MakeRenderPass(DrawDetail::DrawObjects& run, const DrawSetup& setup) const {
        std::vector<VkAttachmentDescription> attachments;
        u32 references{};
        for (const ColorTarget& color : setup.colors) {
            references = (std::max)(references, color.location + 1);
        }
        std::vector<VkAttachmentReference> colors(references, VkAttachmentReference{VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED});
        const auto describe = [&attachments](VkFormat format) {
            attachments.push_back({.format = format,
                                   .samples = VK_SAMPLE_COUNT_1_BIT,
                                   .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                   .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                                   .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                   .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                   .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                   .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
        };
        for (const ColorTarget& color : setup.colors) {
            colors[color.location] = {static_cast<u32>(attachments.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            describe(color.format);
        }
        const VkAttachmentReference depth{static_cast<u32>(attachments.size()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        if (setup.depth) {
            describe(DEPTH_FORMAT);
        }
        const VkSubpassDescription subpass{.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           .colorAttachmentCount = static_cast<u32>(colors.size()),
                                           .pColorAttachments = colors.data(),
                                           .pDepthStencilAttachment = setup.depth ? &depth : nullptr};
        const VkSubpassDependency to_copy{
            .srcSubpass = 0,
            .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
        const VkRenderPassCreateInfo create{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                            .attachmentCount = static_cast<u32>(attachments.size()),
                                            .pAttachments = attachments.data(),
                                            .subpassCount = 1,
                                            .pSubpasses = &subpass,
                                            .dependencyCount = 1,
                                            .pDependencies = &to_copy};
        if (std::string error = Detail::Failure("vkCreateRenderPass", vk.CreateRenderPass(device, &create, nullptr, &run.render_pass)); !error.empty()) {
            return error;
        }
        std::vector<VkImageView> views;
        for (const DrawDetail::Target& target : run.targets) {
            views.push_back(target.view);
        }
        const VkFramebufferCreateInfo framebuffer{.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                                  .renderPass = run.render_pass,
                                                  .attachmentCount = static_cast<u32>(views.size()),
                                                  .pAttachments = views.data(),
                                                  .width = TARGET_SIZE,
                                                  .height = TARGET_SIZE,
                                                  .layers = 1};
        return Detail::Failure("vkCreateFramebuffer", vk.CreateFramebuffer(device, &framebuffer, nullptr, &run.framebuffer));
    }

    [[nodiscard]] std::string MakePipeline(DrawDetail::DrawObjects& run, const DrawSetup& setup) const {
        const bool rasterizes = !setup.fragment.empty();
        if (std::string error = MakeShaderModule(run, setup.vertex); !error.empty()) {
            return error;
        }
        std::vector<VkPipelineShaderStageCreateInfo> stages{{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                             .stage = VK_SHADER_STAGE_VERTEX_BIT,
                                                             .module = run.modules.back(),
                                                             .pName = "main"}};
        if (rasterizes) {
            if (std::string error = MakeShaderModule(run, setup.fragment); !error.empty()) {
                return error;
            }
            stages.push_back({.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                              .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                              .module = run.modules.back(),
                              .pName = "main"});
        }
        const u32 vertex_stride = static_cast<u32>(setup.inputs.size()) * COLOR_TEXEL_BYTES;
        const VkVertexInputBindingDescription binding{.binding = 0, .stride = vertex_stride, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};
        std::vector<VkVertexInputAttributeDescription> attributes;
        for (const VertexInput& input : setup.inputs) {
            attributes.push_back({input.location, 0, input.format, static_cast<u32>(attributes.size()) * COLOR_TEXEL_BYTES});
        }
        const VkPipelineVertexInputStateCreateInfo vertex_input{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                                                                .vertexBindingDescriptionCount = attributes.empty() ? 0U : 1U,
                                                                .pVertexBindingDescriptions = &binding,
                                                                .vertexAttributeDescriptionCount = static_cast<u32>(attributes.size()),
                                                                .pVertexAttributeDescriptions = attributes.data()};
        const VkPipelineInputAssemblyStateCreateInfo assembly{.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                              .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        const VkViewport viewport{0.0f, 0.0f, static_cast<float>(TARGET_SIZE), static_cast<float>(TARGET_SIZE), 0.0f, 1.0f};
        const VkRect2D scissor{{0, 0}, {TARGET_SIZE, TARGET_SIZE}};
        const VkPipelineViewportStateCreateInfo viewports{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                                          .viewportCount = 1,
                                                          .pViewports = &viewport,
                                                          .scissorCount = 1,
                                                          .pScissors = &scissor};
        const VkPipelineRasterizationStateCreateInfo raster{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                            .rasterizerDiscardEnable = rasterizes ? VK_FALSE : VK_TRUE,
                                                            .polygonMode = VK_POLYGON_MODE_FILL,
                                                            .cullMode = VK_CULL_MODE_NONE,
                                                            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                                            .lineWidth = 1.0f};
        const VkPipelineMultisampleStateCreateInfo multisample{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
        // Every fragment that is not discarded writes its depth, so the target holds what the program wrote
        const VkPipelineDepthStencilStateCreateInfo depth{.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                                          .depthTestEnable = setup.depth ? VK_TRUE : VK_FALSE,
                                                          .depthWriteEnable = setup.depth ? VK_TRUE : VK_FALSE,
                                                          .depthCompareOp = VK_COMPARE_OP_ALWAYS};
        u32 references{};
        for (const ColorTarget& color : setup.colors) {
            references = (std::max)(references, color.location + 1);
        }
        constexpr VkColorComponentFlags ALL_COMPONENTS =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        const std::vector<VkPipelineColorBlendAttachmentState> blends(references, {.blendEnable = VK_FALSE, .colorWriteMask = ALL_COMPONENTS});
        const VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                                        .attachmentCount = references,
                                                        .pAttachments = blends.data()};
        const VkGraphicsPipelineCreateInfo create{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                                  .stageCount = static_cast<u32>(stages.size()),
                                                  .pStages = stages.data(),
                                                  .pVertexInputState = &vertex_input,
                                                  .pInputAssemblyState = &assembly,
                                                  .pViewportState = &viewports,
                                                  .pRasterizationState = &raster,
                                                  .pMultisampleState = &multisample,
                                                  .pDepthStencilState = &depth,
                                                  .pColorBlendState = &blend,
                                                  .layout = run.layout,
                                                  .renderPass = run.render_pass,
                                                  .subpass = 0};
        return Detail::Failure("vkCreateGraphicsPipelines",
                               vk.CreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &create, nullptr, &run.pipeline));
    }

    [[nodiscard]] std::string MakeBuffers(DrawDetail::DrawObjects& run, const DrawSetup& setup, std::span<const BoundBuffer> buffers) const {
        run.resources.resize(buffers.size());
        for (size_t index = 0; index < buffers.size(); ++index) {
            const bool storage = buffers[index].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const VkBufferUsageFlags usage = storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            if (std::string error = MakeHostBuffer(usage, buffers[index].data.size(), buffers[index].data, run.resources[index]); !error.empty()) {
                return error;
            }
        }
        if (!setup.inputs.empty()) {
            if (std::string error = MakeHostBuffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, setup.vertices.size(), setup.vertices, run.vertices); !error.empty()) {
                return error;
            }
        }
        if (setup.capture_stride == 0) {
            return {};
        }
        const size_t capture_bytes = size_t{setup.capture_stride} * setup.vertex_count;
        std::vector<u8> cleared(capture_bytes);
        for (size_t offset = 0; offset + sizeof(CLEAR_WORD) <= cleared.size(); offset += sizeof(CLEAR_WORD)) {
            std::memcpy(cleared.data() + offset, &CLEAR_WORD, sizeof(CLEAR_WORD));
        }
        return MakeHostBuffer(VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT, capture_bytes, cleared, run.capture);
    }

    [[nodiscard]] std::string MakeDescriptorSet(DrawDetail::DrawObjects& run, std::span<const BoundBuffer> buffers) const {
        if (buffers.empty()) {
            return {};
        }
        const u32 count = static_cast<u32>(buffers.size());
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
        if (std::string error = Detail::Failure("vkAllocateDescriptorSets", vk.AllocateDescriptorSets(device, &allocate, &run.set)); !error.empty()) {
            return error;
        }
        std::vector<VkDescriptorBufferInfo> infos(buffers.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size());
        for (size_t index = 0; index < buffers.size(); ++index) {
            infos[index] = {.buffer = run.resources[index].buffer, .offset = 0, .range = VK_WHOLE_SIZE};
            writes[index] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                             .dstSet = run.set,
                             .dstBinding = buffers[index].binding,
                             .descriptorCount = 1,
                             .descriptorType = buffers[index].type,
                             .pBufferInfo = &infos[index]};
        }
        vk.UpdateDescriptorSets(device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
        return {};
    }

    void RecordDraw(const DrawDetail::DrawObjects& run, const DrawSetup& setup) const {
        const VkCommandBuffer commands = run.command_buffer;
        std::vector<VkClearValue> clears(run.targets.size());
        for (size_t index = 0; index < clears.size(); ++index) {
            if (index == setup.colors.size()) {
                clears[index].depthStencil = {CLEAR_DEPTH, 0};
                continue;
            }
            clears[index].color.uint32[0] = CLEAR_WORD;
            clears[index].color.uint32[1] = CLEAR_WORD;
            clears[index].color.uint32[2] = CLEAR_WORD;
            clears[index].color.uint32[3] = CLEAR_WORD;
        }
        const VkRenderPassBeginInfo begin{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                          .renderPass = run.render_pass,
                                          .framebuffer = run.framebuffer,
                                          .renderArea = {{0, 0}, {TARGET_SIZE, TARGET_SIZE}},
                                          .clearValueCount = static_cast<u32>(clears.size()),
                                          .pClearValues = clears.data()};
        vk.CmdBeginRenderPass(commands, &begin, VK_SUBPASS_CONTENTS_INLINE);
        vk.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, run.pipeline);
        if (run.set != VK_NULL_HANDLE) {
            vk.CmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, run.layout, 0, 1, &run.set, 0, nullptr);
        }
        const std::array<u8, PUSH_CONSTANT_BYTES> push = DrawDetail::PushConstants(setup.uses_render_area);
        vk.CmdPushConstants(commands, run.layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, PUSH_CONSTANT_BYTES, push.data());
        const VkDeviceSize start{};
        if (run.vertices.buffer != VK_NULL_HANDLE) {
            vk.CmdBindVertexBuffers(commands, 0, 1, &run.vertices.buffer, &start);
        }
        const bool captures = run.capture.buffer != VK_NULL_HANDLE;
        if (captures) {
            vk.CmdBindTransformFeedbackBuffersEXT(commands, 0, 1, &run.capture.buffer, &start, &run.capture.size);
            vk.CmdBeginTransformFeedbackEXT(commands, 0, 0, nullptr, nullptr);
        }
        vk.CmdDraw(commands, setup.vertex_count, 1, 0, 0);
        if (captures) {
            vk.CmdEndTransformFeedbackEXT(commands, 0, 0, nullptr, nullptr);
        }
        vk.CmdEndRenderPass(commands);
    }

    [[nodiscard]] std::string Record(DrawDetail::DrawObjects& run, const DrawSetup& setup) const {
        const VkCommandPoolCreateInfo pool_create{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = queue_family};
        if (std::string error = Detail::Failure("vkCreateCommandPool", vk.CreateCommandPool(device, &pool_create, nullptr, &run.commands)); !error.empty()) {
            return error;
        }
        const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                                   .commandPool = run.commands,
                                                   .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                                   .commandBufferCount = 1};
        if (std::string error = Detail::Failure("vkAllocateCommandBuffers", vk.AllocateCommandBuffers(device, &allocate, &run.command_buffer)); !error.empty()) {
            return error;
        }
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (std::string error = Detail::Failure("vkBeginCommandBuffer", vk.BeginCommandBuffer(run.command_buffer, &begin)); !error.empty()) {
            return error;
        }
        RecordDraw(run, setup);
        for (size_t index = 0; index < run.targets.size(); ++index) {
            const bool depth = index == setup.colors.size();
            const VkBufferImageCopy region{.imageSubresource = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                           .imageExtent = {TARGET_SIZE, TARGET_SIZE, 1}};
            vk.CmdCopyImageToBuffer(run.command_buffer, run.targets[index].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    run.targets[index].readback.buffer, 1, &region);
        }
        // Copies, storage buffer and transform feedback writes all reach the host before it reads them
        const VkMemoryBarrier to_host{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                      .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.CmdPipelineBarrier(run.command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0,
                              nullptr, 0, nullptr);
        return Detail::Failure("vkEndCommandBuffer", vk.EndCommandBuffer(run.command_buffer));
    }

    [[nodiscard]] std::string ReadBack(const DrawDetail::DrawObjects& run, const DrawSetup& setup, std::span<BoundBuffer> buffers,
                                       DrawResult& result) const {
        result = DrawResult{};
        result.colors.resize(setup.colors.size(), std::vector<u8>(size_t{TARGET_PIXELS} * COLOR_TEXEL_BYTES));
        for (size_t index = 0; index < setup.colors.size(); ++index) {
            if (std::string error = ReadHostBuffer(run.targets[index].readback, result.colors[index]); !error.empty()) {
                return error;
            }
        }
        if (setup.depth) {
            result.depth.resize(size_t{TARGET_PIXELS} * DEPTH_TEXEL_BYTES);
            if (std::string error = ReadHostBuffer(run.targets.back().readback, result.depth); !error.empty()) {
                return error;
            }
        }
        for (size_t index = 0; index < buffers.size(); ++index) {
            if (buffers[index].type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
                continue;
            }
            if (std::string error = ReadHostBuffer(run.resources[index], buffers[index].data); !error.empty()) {
                return error;
            }
        }
        if (setup.capture_stride == 0) {
            return {};
        }
        result.capture.resize(size_t{setup.capture_stride} * setup.vertex_count);
        return ReadHostBuffer(run.capture, result.capture);
    }

private:
    const GraphicsFunctions& vk;
    VkDevice device{};
    VkPhysicalDevice physical{};
    const VkPhysicalDeviceMemoryProperties& memory;
    u32 queue_family{};
};

} // namespace DrawDetail

} // namespace AmpereExec::Graphics
