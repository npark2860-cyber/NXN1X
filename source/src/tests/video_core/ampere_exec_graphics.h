// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// One draw with a vertex and a fragment SPIR-V module on the machine's GPU, without a window, and what the stage under
// test produced: a fragment stage's color (and depth) targets, or a vertex stage's outputs through transform feedback.
// Plain Vulkan through the system loader, apart from the product's renderer, as ampere_exec_vulkan.h runs compute.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "ampere_exec.h"
#include "ampere_exec_graphics_draw.h"
#include "ampere_exec_record.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_stage_io.h"
#include "ampere_exec_vulkan.h"
#include "common/common_types.h"
#include "common/dynamic_library.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/vulkan_common/vulkan.h"

namespace AmpereExec::Graphics {

class GraphicsDevice {
public:
    GraphicsDevice(const GraphicsDevice&) = delete;
    GraphicsDevice& operator=(const GraphicsDevice&) = delete;

    ~GraphicsDevice() {
        // A draw that never finished may still run: destroying the device under it is undefined, so it is left
        if (abandoned) {
            return;
        }
        if (device != VK_NULL_HANDLE) {
            vk.DestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vk.DestroyInstance(instance, nullptr);
        }
    }

    /// The first GPU that is not a software rasterizer and has a graphics queue, with every feature it reports and the
    /// WANTED_EXTENSIONS it has enabled. Null with the reason in `why` when the machine has none.
    [[nodiscard]] static std::unique_ptr<GraphicsDevice> Open(std::string& why) {
        std::unique_ptr<GraphicsDevice> opened{new GraphicsDevice};
        why = opened->OpenInstance();
        if (why.empty()) {
            why = opened->OpenDevice();
        }
        return why.empty() ? std::move(opened) : nullptr;
    }

    [[nodiscard]] const VkPhysicalDeviceProperties& Properties() const noexcept {
        return properties;
    }
    /// Whether vertex outputs can be captured (VK_EXT_transform_feedback with its transformFeedback feature)
    [[nodiscard]] bool CanCapture() const noexcept {
        return can_capture;
    }
    [[nodiscard]] u32 MaxCaptureStride() const noexcept {
        return capture_properties.maxTransformFeedbackBufferDataStride;
    }
    /// After a lost device or a draw that never finished: open another device for the next draw
    [[nodiscard]] bool IsUnusable() const noexcept {
        return unusable;
    }

    /// One draw of `setup.vertex_count` vertices as a triangle list, one instance. A storage buffer's bytes after the draw
    /// replace its `data`. Empty when it ran, else the call that failed.
    [[nodiscard]] std::string Draw(const DrawSetup& setup, std::span<BoundBuffer> buffers, DrawResult& result) {
        if (unusable) {
            return "the device is unusable after an earlier draw";
        }
        if (setup.capture_stride != 0 && !can_capture) {
            return "the device has no transform feedback";
        }
        DrawDetail::DrawObjects run{vk, device};
        const DrawDetail::DrawBuilder build{vk, device, physical, memory, queue_family};
        if (std::string error = build.MakeLayouts(run, setup, buffers); !error.empty()) {
            return error;
        }
        if (std::string error = build.MakeTargets(run, setup); !error.empty()) {
            return error;
        }
        if (std::string error = build.MakeRenderPass(run, setup); !error.empty()) {
            return error;
        }
        if (std::string error = build.MakePipeline(run, setup); !error.empty()) {
            return error;
        }
        if (std::string error = build.MakeBuffers(run, setup, buffers); !error.empty()) {
            return error;
        }
        if (std::string error = build.MakeDescriptorSet(run, buffers); !error.empty()) {
            return error;
        }
        if (std::string error = build.Record(run, setup); !error.empty()) {
            return error;
        }
        if (std::string error = Submit(run); !error.empty()) {
            return error;
        }
        return build.ReadBack(run, setup, buffers, result);
    }

private:
    GraphicsDevice() = default;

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
                                            .pApplicationName = "ampere_graphics",
                                            .apiVersion = VK_API_VERSION_1_3};
        const VkInstanceCreateInfo create{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &application};
        if (std::string error = Detail::Failure("vkCreateInstance", vk.CreateInstance(&create, nullptr, &instance)); !error.empty()) {
            return error;
        }
#define X(name) vk.name = reinterpret_cast<PFN_vk##name>(vk.GetInstanceProcAddr(instance, "vk" #name));
        AMPERE_GRAPHICS_INSTANCE_FUNCTIONS(X)
#undef X
        const bool complete = vk.GetPhysicalDeviceFeatures2 != nullptr && vk.GetPhysicalDeviceProperties2 != nullptr;
        return complete ? std::string{} : "the loader is older than Vulkan 1.1";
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
            if ((families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                physical = candidate;
                properties = candidate_properties;
                queue_family = family;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::vector<const char*> PresentExtensions() const {
        u32 count{};
        vk.EnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> present(count);
        vk.EnumerateDeviceExtensionProperties(physical, nullptr, &count, present.data());
        std::vector<const char*> enabled;
        for (const char* const wanted : WANTED_EXTENSIONS) {
            const bool has = std::ranges::any_of(present, [wanted](const VkExtensionProperties& extension) {
                return std::string_view{extension.extensionName} == wanted;
            });
            if (has) {
                enabled.push_back(wanted);
            }
        }
        return enabled;
    }

    /// Chains the feature structs the device can take and reads what it reports.
    void ReadFeatures(const std::vector<const char*>& extensions) {
        const auto has = [&extensions](std::string_view name) {
            return std::ranges::any_of(extensions, [name](const char* extension) { return name == extension; });
        };
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        capture_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        barycentric_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        capture_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT;
        void** tail = &features.pNext;
        const auto append = [&tail](auto& next) {
            *tail = &next;
            tail = &next.pNext;
        };
        if (properties.apiVersion >= VK_API_VERSION_1_2) {
            append(features11);
            append(features12);
        }
        if (properties.apiVersion >= VK_API_VERSION_1_3) {
            append(features13);
        }
        const bool has_capture = has(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        if (has_capture) {
            append(capture_features);
        }
        // The NV and KHR barycentric extensions share one feature struct
        if (has("VK_KHR_fragment_shader_barycentric") || has("VK_NV_fragment_shader_barycentric")) {
            append(barycentric_features);
        }
        vk.GetPhysicalDeviceFeatures2(physical, &features);
        VkPhysicalDeviceProperties2 properties2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                .pNext = has_capture ? &capture_properties : nullptr};
        vk.GetPhysicalDeviceProperties2(physical, &properties2);
        can_capture = has_capture && capture_features.transformFeedback != VK_FALSE;
    }

    [[nodiscard]] std::string OpenDevice() {
        u32 count{};
        vk.EnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> candidates(count);
        vk.EnumeratePhysicalDevices(instance, &count, candidates.data());
        candidates.resize(count);
        if (!std::ranges::any_of(candidates, [this](VkPhysicalDevice candidate) { return Choose(candidate); })) {
            return "no GPU with a graphics queue";
        }
        const std::vector<const char*> extensions = PresentExtensions();
        ReadFeatures(extensions);
        vk.GetPhysicalDeviceMemoryProperties(physical, &memory);
        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo queue_create{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                                   .queueFamilyIndex = queue_family,
                                                   .queueCount = 1,
                                                   .pQueuePriorities = &priority};
        const VkDeviceCreateInfo create{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                        .pNext = &features,
                                        .queueCreateInfoCount = 1,
                                        .pQueueCreateInfos = &queue_create,
                                        .enabledExtensionCount = static_cast<u32>(extensions.size()),
                                        .ppEnabledExtensionNames = extensions.data()};
        if (std::string error = Detail::Failure("vkCreateDevice", vk.CreateDevice(physical, &create, nullptr, &device)); !error.empty()) {
            return error;
        }
#define X(name) vk.name = reinterpret_cast<PFN_vk##name>(vk.GetDeviceProcAddr(device, "vk" #name));
        AMPERE_GRAPHICS_DEVICE_FUNCTIONS(X)
        AMPERE_GRAPHICS_CAPTURE_FUNCTIONS(X)
#undef X
        can_capture = can_capture && vk.CmdBindTransformFeedbackBuffersEXT != nullptr && vk.CmdBeginTransformFeedbackEXT != nullptr &&
                      vk.CmdEndTransformFeedbackEXT != nullptr;
        vk.GetDeviceQueue(device, queue_family, 0, &queue);
        return {};
    }

    /// Waits FENCE_TIMEOUT_NS. A draw that takes longer fails; one that does not end within LOSS_GRACE_NS more is
    /// abandoned with its device, and a lost device is not used again.
    [[nodiscard]] std::string Submit(DrawDetail::DrawObjects& run) {
        const VkFenceCreateInfo fence_create{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (std::string error = Detail::Failure("vkCreateFence", vk.CreateFence(device, &fence_create, nullptr, &run.fence)); !error.empty()) {
            return error;
        }
        const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &run.command_buffer};
        const VkResult submitted = vk.QueueSubmit(queue, 1, &submit, run.fence);
        if (submitted != VK_SUCCESS) {
            unusable = submitted == VK_ERROR_DEVICE_LOST;
            return Detail::Failure("vkQueueSubmit", submitted);
        }
        const VkResult waited = vk.WaitForFences(device, 1, &run.fence, VK_TRUE, FENCE_TIMEOUT_NS);
        if (waited == VK_SUCCESS) {
            return {};
        }
        if (waited != VK_TIMEOUT) {
            unusable = waited == VK_ERROR_DEVICE_LOST;
            return Detail::Failure("vkWaitForFences", waited);
        }
        const VkResult late = vk.WaitForFences(device, 1, &run.fence, VK_TRUE, LOSS_GRACE_NS);
        if (late == VK_TIMEOUT) {
            run.abandoned = true;
            abandoned = true;
            unusable = true;
            return "timeout: the draw did not end; its device is abandoned";
        }
        unusable = late != VK_SUCCESS;
        return late == VK_SUCCESS ? "timeout: the draw ended after the fence timeout" : Detail::Failure("vkWaitForFences after a timeout", late);
    }

    Common::DynamicLibrary library;
    GraphicsFunctions vk{};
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
    VkPhysicalDeviceTransformFeedbackFeaturesEXT capture_features{};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric_features{};
    VkPhysicalDeviceTransformFeedbackPropertiesEXT capture_properties{};
    bool can_capture{};
    bool unusable{};
    bool abandoned{};
};

/// The translation settings of a graphics run: the product's profile record when NXN1X_AMP_PROFILE names one, else the
/// stand-in StandInSettings makes from a compute device of this machine (features only, as for compute runs).
[[nodiscard]] inline std::optional<HostSettings> ChooseGraphicsSettings(std::string& why) {
    const std::unique_ptr<ComputeDevice> compute = ComputeDevice::Open(why);
    return ChooseSettings(compute.get());
}

/// What a stage under test produced, by output key (KeyOf): a fragment stage's targets per pixel in rows, a vertex
/// stage's outputs per vertex.
struct StageOutputs {
    struct Output {
        ScalarKind kind{};
        u32 item_words{};   // words a pixel or a vertex has of this output
        std::vector<u32> words;
    };
    std::map<std::string, Output> outputs;
    std::vector<std::vector<u8>> storage;   // the storage buffers after the draw, in binding order
};

struct StageRun {
    std::string error;   // empty when the draw ran
    StageOutputs outputs;
};

inline std::vector<u32> WordsOf(std::span<const u8> bytes) {
    std::vector<u32> words(bytes.size() / sizeof(u32));
    std::memcpy(words.data(), bytes.data(), words.size() * sizeof(u32));
    return words;
}

/// The descriptors of a stage the harness does not supply (only constant and storage buffers are bound), empty when none.
[[nodiscard]] inline std::string UnsuppliedResources(const Shader::Info& info) {
    std::map<ResourceKind, u32> counts;
    for (const Resource& resource : LayoutOf(info)) {
        if (resource.kind != ResourceKind::UniformBuffer && resource.kind != ResourceKind::StorageBuffer) {
            counts[resource.kind] += (std::max)(resource.count, 1U);
        }
    }
    std::string text;
    for (const auto& [kind, count] : counts) {
        text += fmt::format("{}{} {}", text.empty() ? "" : ", ", count, NameOf(kind));
    }
    return text;
}

[[nodiscard]] inline std::optional<VkFormat> FormatOf(const StageVariable& variable) {
    constexpr u32 COMPONENTS = 4;
    if (variable.scalars != COMPONENTS) {
        return std::nullopt;
    }
    switch (variable.kind) {
    case ScalarKind::Float:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case ScalarKind::SignedInt:
        return VK_FORMAT_R32G32B32A32_SINT;
    case ScalarKind::UnsignedInt:
        return VK_FORMAT_R32G32B32A32_UINT;
    case ScalarKind::Other:
        break;
    }
    return std::nullopt;
}

inline void KeepStorage(std::span<const BoundBuffer> buffers, StageOutputs& outputs) {
    for (const BoundBuffer& buffer : buffers) {
        if (buffer.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            outputs.storage.push_back(buffer.data);
        }
    }
}

/// Draws the full-screen triangle of `vertex` (GenerateFullScreenVertex) with `fragment`, the module under test. Its
/// buffers are BuffersFor's; a color target per Location output, in the format of the output's type; a depth target when
/// it writes FragDepth. Color words are compared as floats: Eden's IR gives every color output a float, an integer
/// output type carries its bits.
[[nodiscard]] inline StageRun RunFragment(GraphicsDevice& device, std::span<const u32> vertex, std::span<const u32> fragment,
                                          const Shader::Info& info, const ConstantBanks& banks, const std::vector<u8>& storage) {
    StageRun run;
    if (const std::string missing = UnsuppliedResources(info); !missing.empty()) {
        run.error = fmt::format("the stage binds {}, which the harness does not supply", missing);
        return run;
    }
    const StageInterface io = InterfaceOf(fragment);
    if (!io.valid) {
        run.error = "the fragment module cannot be read";
        return run;
    }
    DrawSetup setup{.vertex = vertex, .fragment = fragment, .resource_stage = VK_SHADER_STAGE_FRAGMENT_BIT, .vertex_count = 3};
    setup.uses_render_area = info.uses_render_area;
    std::vector<std::string> keys;
    for (const StageVariable& variable : io.variables) {
        if (variable.storage_class != SpvIo::STORAGE_OUTPUT) {
            continue;
        }
        if (variable.built_in == SpvIo::BUILT_IN_FRAG_DEPTH) {
            setup.depth = true;
            continue;
        }
        // Other built-ins (the sample mask) act on coverage, which the targets show
        if (!variable.location) {
            continue;
        }
        const std::optional<VkFormat> format = FormatOf(variable);
        if (!format) {
            run.error = fmt::format("fragment output {} is not four 32-bit components", KeyOf(variable));
            return run;
        }
        setup.colors.push_back({*variable.location, *format});
        keys.push_back(KeyOf(variable));
    }
    std::vector<BoundBuffer> buffers = BuffersFor(info, banks, storage);
    DrawResult result;
    run.error = device.Draw(setup, buffers, result);
    if (!run.error.empty()) {
        return run;
    }
    for (size_t index = 0; index < keys.size(); ++index) {
        run.outputs.outputs[keys[index]] = {ScalarKind::Float, COLOR_TEXEL_BYTES / 4, WordsOf(result.colors[index])};
    }
    if (setup.depth) {
        run.outputs.outputs[BuiltInName(SpvIo::BUILT_IN_FRAG_DEPTH)] = {ScalarKind::Float, 1, WordsOf(result.depth)};
    }
    KeepStorage(buffers, run.outputs);
    return run;
}

/// The value of a vertex input component of a vertex stage under test: small, exact in binary, different per vertex.
[[nodiscard]] constexpr float InputValue(u32 location, u32 component, u32 vertex) {
    return 0.25f * static_cast<float>(4 * location + component + 1) + static_cast<float>(vertex);
}

/// Draws `vertex_count` vertices of `vertex`, the module under test, with rasterization discarded, and captures every
/// output it declares through transform feedback (WithCapture). Each Location input gets InputValue (as an integer for
/// an integer input) from one interleaved vertex buffer; its buffers are BuffersFor's.
[[nodiscard]] inline StageRun RunVertex(GraphicsDevice& device, std::span<const u32> vertex, const Shader::Info& info,
                                        const ConstantBanks& banks, const std::vector<u8>& storage, u32 vertex_count) {
    StageRun run;
    if (const std::string missing = UnsuppliedResources(info); !missing.empty()) {
        run.error = fmt::format("the stage binds {}, which the harness does not supply", missing);
        return run;
    }
    if (!device.CanCapture()) {
        run.error = "the device has no transform feedback";
        return run;
    }
    CaptureLayout layout;
    const std::vector<u32> captured = WithCapture(vertex, layout, run.error);
    if (captured.empty()) {
        return run;
    }
    if (layout.stride > device.MaxCaptureStride()) {
        run.error = fmt::format("outputs of {} bytes a vertex, more than transform feedback takes ({})", layout.stride, device.MaxCaptureStride());
        return run;
    }
    DrawSetup setup{.vertex = captured, .resource_stage = VK_SHADER_STAGE_VERTEX_BIT, .vertex_count = vertex_count};
    setup.capture_stride = layout.stride;
    setup.uses_render_area = info.uses_render_area;
    std::vector<StageVariable> inputs;
    for (const StageVariable& variable : InterfaceOf(vertex).variables) {
        if (variable.storage_class == SpvIo::STORAGE_INPUT && variable.location && !variable.built_in) {
            const std::optional<VkFormat> format = FormatOf(variable);
            if (!format) {
                run.error = fmt::format("vertex input {} is not four 32-bit components", KeyOf(variable));
                return run;
            }
            setup.inputs.push_back({*variable.location, *format});
            inputs.push_back(variable);
        }
    }
    for (u32 index = 0; index < vertex_count; ++index) {
        for (const StageVariable& input : inputs) {
            for (u32 component = 0; component < 4; ++component) {
                const float value = InputValue(*input.location, component, index);
                const u32 word = input.kind == ScalarKind::Float ? std::bit_cast<u32>(value) : static_cast<u32>(value);
                const auto* const bytes = reinterpret_cast<const u8*>(&word);
                setup.vertices.insert(setup.vertices.end(), bytes, bytes + sizeof(word));
            }
        }
    }
    std::vector<BoundBuffer> buffers = BuffersFor(info, banks, storage);
    DrawResult result;
    run.error = device.Draw(setup, buffers, result);
    if (!run.error.empty()) {
        return run;
    }
    const std::vector<u32> words = WordsOf(result.capture);
    const u32 stride_words = layout.stride / static_cast<u32>(sizeof(u32));
    for (const CaptureSlot& slot : layout.slots) {
        StageOutputs::Output& output = run.outputs.outputs[slot.key];
        output = {slot.kind, slot.scalars, {}};
        for (u32 index = 0; index < vertex_count; ++index) {
            const auto first = words.begin() + index * stride_words + slot.offset / sizeof(u32);
            output.words.insert(output.words.end(), first, first + slot.scalars);
        }
    }
    KeepStorage(buffers, run.outputs);
    return run;
}

[[nodiscard]] constexpr bool IsNan(u32 word) {
    return (word & 0x7f800000U) == 0x7f800000U && (word & 0x007fffffU) != 0;
}

/// The first place two runs differ, empty when every output and storage buffer is the same bit for bit; a float NaN
/// equals any NaN. `item` names what an output has per entry ("pixel", "vertex").
[[nodiscard]] inline std::string FirstDifference(const StageOutputs& legacy, const StageOutputs& direct, std::string_view item) {
    for (const auto& [key, output] : direct.outputs) {
        if (!legacy.outputs.contains(key)) {
            return fmt::format("{} is written by direct only", key);
        }
    }
    for (const auto& [key, output] : legacy.outputs) {
        const auto other = direct.outputs.find(key);
        if (other == direct.outputs.end()) {
            return fmt::format("{} is written by legacy only", key);
        }
        if (output.words.size() != other->second.words.size() || output.item_words != other->second.item_words) {
            return fmt::format("{} has {} words in legacy, {} in direct", key, output.words.size(), other->second.words.size());
        }
        for (size_t index = 0; index < output.words.size(); ++index) {
            const u32 a = output.words[index];
            const u32 b = other->second.words[index];
            const bool both_nan = output.kind == ScalarKind::Float && IsNan(a) && IsNan(b);
            if (a != b && !both_nan) {
                return fmt::format("{} {} {} word {}: legacy {:#010x}, direct {:#010x}", key, item, index / output.item_words,
                                   index % output.item_words, a, b);
            }
        }
    }
    if (legacy.storage.size() != direct.storage.size()) {
        return fmt::format("{} storage buffers in legacy, {} in direct", legacy.storage.size(), direct.storage.size());
    }
    for (size_t buffer = 0; buffer < legacy.storage.size(); ++buffer) {
        const std::vector<u8>& a = legacy.storage[buffer];
        const std::vector<u8>& b = direct.storage[buffer];
        if (a == b) {
            continue;
        }
        const auto mismatch = std::ranges::mismatch(a, b);
        return fmt::format("storage buffer {} byte {} ({} bytes in legacy, {} in direct)", buffer, mismatch.in1 - a.begin(),
                           a.size(), b.size());
    }
    return {};
}

} // namespace AmpereExec::Graphics
