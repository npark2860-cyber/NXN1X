// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 Vulkan bypass (nx2_vk_bypass.h). Every vk* definition of the game's Vulkan driver is an extra gate entry
// (nvn_gate.cpp); this file sets each entry's host function at the game's first Vulkan call: its own implementation for
// the calls below, the host driver's function for the rest. The game holds NXN1X's instance, device and graphics queue;
// the gate normalizes guest driver conventions for host Vulkan.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <tuple>
#include <utility>
#if NXN1X_DIAGNOSTICS
#include <algorithm>
#include <filesystem>
#include <cstring>
#include <fstream>
#include "common/fs/path_util.h"
#endif
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/logging.h"
#include "common/settings.h"
#include "core/nvn/nvn_layer.h"
#include "video_core/renderer_vulkan/nvn_bridge_device.h"
#include "video_core/renderer_vulkan/nx2_vk_bypass.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#if NXN1X_DIAGNOSTICS
#include <vulkan/utility/vk_format_utils.h>   // after vulkan_wrapper.h: it sets the Win32 platform defines
#endif

namespace Vulkan::Nx2VkBypass {

namespace {

namespace Layer = Core::NvnLayer;

// VK_NN_vi_surface (vulkan_vi.h is not built here): the game's nn::vi native window
struct ViSurfaceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    void* window;
};

constexpr u64 PollNs = 200'000;       // fence and image polls between guest-kernel sleeps
constexpr u64 FrameNs = 16'666'667;   // FIFO at 60 Hz
constexpr u32 SwapchainImagesMin = 2;

// ---- the host side, resolved at the game's first Vulkan call ----
struct Host {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    u32 family{};
    std::mutex* queue_mutex{};
    VkPhysicalDeviceFeatures enabled{};
    std::vector<VkExtensionProperties> device_extensions;
    PFN_vkGetInstanceProcAddr gipa{};
    PFN_vkGetDeviceProcAddr gdpa{};
    PFN_vkQueueSubmit QueueSubmit{};
    PFN_vkQueueSubmit2 QueueSubmit2{};
    PFN_vkQueueBindSparse QueueBindSparse{};
    PFN_vkWaitForFences WaitForFences{};
    PFN_vkWaitSemaphores WaitSemaphores{};
    PFN_vkCreateFence CreateFence{};
    PFN_vkDestroyFence DestroyFence{};
    PFN_vkCreateImage CreateImage{};
    PFN_vkDestroyImage DestroyImage{};
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements{};
    PFN_vkAllocateMemory AllocateMemory{};
    PFN_vkFreeMemory FreeMemory{};
    PFN_vkBindImageMemory BindImageMemory{};
    PFN_vkCreateCommandPool CreateCommandPool{};
    PFN_vkDestroyCommandPool DestroyCommandPool{};
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers{};
    PFN_vkBeginCommandBuffer BeginCommandBuffer{};
    PFN_vkEndCommandBuffer EndCommandBuffer{};
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier{};
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties{};
    PFN_vkGetDeviceQueue GetDeviceQueue{};
    PFN_vkEnumerateInstanceVersion EnumerateInstanceVersion{};
};
Host g_host;
std::mutex g_ready_mutex;
std::atomic<bool> g_ready{false};

void* HostProc(const char* name) {
    if (g_host.gdpa != nullptr) {
        if (auto fn = g_host.gdpa(g_host.device, name)) {
            return reinterpret_cast<void*>(fn);
        }
    }
    return reinterpret_cast<void*>(g_host.gipa(g_host.instance, name));
}

template <typename T>
void Load(T& out, const char* name) {
    out = reinterpret_cast<T>(HostProc(name));
}

// ---- allocation callbacks are guest code: dropped on every call that takes them; a non-null one is counted and named (the review asked
// whether the game ever passes one) ----
std::atomic<u64> g_allocators{0};

void NoteAllocator(const char* name) {
    const u64 n = g_allocators.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
        LOG_WARNING(Render_Vulkan, "nx2vk: {} was given allocation callbacks (guest code, not called; host allocator used), {} so far", name, n);
    }
}

template <typename T>
bool IsAllocator(T value) {
    if constexpr (std::is_same_v<T, const VkAllocationCallbacks*>) {
        return value != nullptr;
    } else {
        return false;
    }
}

template <typename T>
T NoAllocator(T value) {
    if constexpr (std::is_same_v<T, const VkAllocationCallbacks*>) {
        return nullptr;
    } else {
        return value;
    }
}

// The driver borrows the renderer's VkDevice. A game stopped by the frontend
// has no opportunity to destroy its children. Track only handles returned across
// the guest gate. Pools own their command buffers and descriptor sets.
std::mutex children_mutex;
template <typename T>
std::unordered_multiset<T> children;

template <typename T>
void Remember(T handle) {
    if (handle) {
        std::scoped_lock lock{children_mutex};
        children<T>.insert(handle);
    }
}

template <typename T>
void Forget(T handle) {
    std::scoped_lock lock{children_mutex};
    auto& set = children<T>;
    if (const auto it = set.find(handle); it != set.end()) {
        set.erase(it);
    }
}

template <typename T>
void ReleaseChildren(const char* name) {
    auto& set = children<T>;
    if (set.empty()) {
        return;
    }
    const auto destroy = reinterpret_cast<void(VKAPI_PTR*)(VkDevice, T, const VkAllocationCallbacks*)>(HostProc(name));
    if (!destroy) {
        LOG_ERROR(Render_Vulkan, "nx2vk: missing {} for {} remaining handles", name, set.size());
        return;
    }
    for (auto handle : set) {
        destroy(g_host.device, handle, nullptr);
    }
    set.clear();
}

void ForgetImage(VkImage image);

template <int Id, typename F>
struct Strip;

template <int Id, typename R, typename... A>
struct Strip<Id, R(VKAPI_PTR*)(A...)> {
    static inline R(VKAPI_PTR* real)(A...) = nullptr;
    static inline const char* name = nullptr;
    static R VKAPI_CALL Call(A... args) {
        if ((IsAllocator(args) || ...)) {
            NoteAllocator(name);
        }
        // StripTable only contains device-child creates and destroys.
        const auto values = std::tie(args...);
        if constexpr (std::is_void_v<R>) {
            const auto handle = std::get<1>(values);
            if constexpr (std::is_same_v<decltype(handle), const VkImage>) {
                ForgetImage(handle);
            }
            Forget(handle);
            real(NoAllocator(args)...);
        } else {
            const auto result = real(NoAllocator(args)...);
            if (result == VK_SUCCESS) {
                Remember(*std::get<sizeof...(A) - 1>(values));
            }
            return result;
        }
    }
};

struct StripEntry {
    const char* name;
    void* thunk;
    void** real;
    const char** thunk_name;
};

#define NX2VK_STRIP(fn)                                                                                                  \
    StripEntry {                                                                                                         \
        #fn, reinterpret_cast<void*>(&Strip<__LINE__, PFN_##fn>::Call), reinterpret_cast<void**>(&Strip<__LINE__, PFN_##fn>::real), \
            &Strip<__LINE__, PFN_##fn>::name                                                                             \
    }

const std::array StripTable{
    NX2VK_STRIP(vkAllocateMemory),
    NX2VK_STRIP(vkFreeMemory),
    NX2VK_STRIP(vkCreateBuffer),
    NX2VK_STRIP(vkDestroyBuffer),
    NX2VK_STRIP(vkCreateBufferView),
    NX2VK_STRIP(vkDestroyBufferView),
    NX2VK_STRIP(vkCreateImage),
    NX2VK_STRIP(vkDestroyImage),
    NX2VK_STRIP(vkCreateImageView),
    NX2VK_STRIP(vkDestroyImageView),
    NX2VK_STRIP(vkDestroyShaderModule),
    NX2VK_STRIP(vkCreatePipelineCache),
    NX2VK_STRIP(vkDestroyPipelineCache),
    NX2VK_STRIP(vkDestroyPipeline),
    NX2VK_STRIP(vkCreatePipelineLayout),
    NX2VK_STRIP(vkDestroyPipelineLayout),
    NX2VK_STRIP(vkCreateSampler),
    NX2VK_STRIP(vkDestroySampler),
    NX2VK_STRIP(vkCreateDescriptorSetLayout),
    NX2VK_STRIP(vkDestroyDescriptorSetLayout),
    NX2VK_STRIP(vkCreateDescriptorPool),
    NX2VK_STRIP(vkDestroyDescriptorPool),
    NX2VK_STRIP(vkCreateFramebuffer),
    NX2VK_STRIP(vkDestroyFramebuffer),
    NX2VK_STRIP(vkCreateRenderPass),
    NX2VK_STRIP(vkCreateRenderPass2),
    NX2VK_STRIP(vkCreateRenderPass2KHR),
    NX2VK_STRIP(vkDestroyRenderPass),
    NX2VK_STRIP(vkCreateCommandPool),
    NX2VK_STRIP(vkDestroyCommandPool),
    NX2VK_STRIP(vkCreateFence),
    NX2VK_STRIP(vkDestroyFence),
    NX2VK_STRIP(vkCreateSemaphore),
    NX2VK_STRIP(vkDestroySemaphore),
    NX2VK_STRIP(vkCreateEvent),
    NX2VK_STRIP(vkDestroyEvent),
    NX2VK_STRIP(vkCreateQueryPool),
    NX2VK_STRIP(vkDestroyQueryPool),
    NX2VK_STRIP(vkCreateSamplerYcbcrConversion),
    NX2VK_STRIP(vkCreateSamplerYcbcrConversionKHR),
    NX2VK_STRIP(vkDestroySamplerYcbcrConversion),
    NX2VK_STRIP(vkDestroySamplerYcbcrConversionKHR),
    NX2VK_STRIP(vkCreateDescriptorUpdateTemplate),
    NX2VK_STRIP(vkCreateDescriptorUpdateTemplateKHR),
    NX2VK_STRIP(vkDestroyDescriptorUpdateTemplate),
    NX2VK_STRIP(vkDestroyDescriptorUpdateTemplateKHR),
    NX2VK_STRIP(vkCreatePrivateDataSlot),
    NX2VK_STRIP(vkDestroyPrivateDataSlot),
};

#undef NX2VK_STRIP

// ---- waiting: inside an S call the thread sleeps as a guest thread, so its core runs other threads ----
void SleepNs(u64 ns) {
    if (!Layer::GateKernelSleep(ns)) {
        std::this_thread::sleep_for(std::chrono::nanoseconds{ns});
    }
}

u64 NowNs() {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

#if NXN1X_DIAGNOSTICS
// nx2_vk_bypass_diag.inc (below)
void DiagBarriers(u32 count, const VkImageMemoryBarrier* barriers);
void DiagSwapchainImages(const std::vector<VkImage>& images, bool add);
void DiagReportLost();
void DiagShaderModule(VkShaderModule module, const VkShaderModuleCreateInfo* info);
void DiagGraphicsPipelines(u32 count, const VkGraphicsPipelineCreateInfo* infos, const VkPipeline* out);
void DiagComputePipelines(u32 count, const VkComputePipelineCreateInfo* infos, const VkPipeline* out);
void DiagSubmit(u32 count, const VkSubmitInfo* submits, VkFence fence);
void DiagFencesWaited(u32 count, const VkFence* fences, VkBool32 all);
void DiagQueueIdle();
#endif

void NoteResult(VkResult r) {
#if NXN1X_DIAGNOSTICS
    if (r == VK_ERROR_DEVICE_LOST) {
        DiagReportLost();
    }
#else
    (void)r;
#endif
}

VkResult Submit(u32 count, const VkSubmitInfo* submits, VkFence fence) {
    VkResult r;
    {
        std::scoped_lock lock{*g_host.queue_mutex};
        r = g_host.QueueSubmit(g_host.queue, count, submits, fence);
    }
    NoteResult(r);
    return r;
}

// Waits for everything submitted to the queue so far (the queue lock is not held while waiting)
VkResult WaitQueue() {
    const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    VkFence fence{};
    if (const VkResult r = g_host.CreateFence(g_host.device, &info, nullptr, &fence); r != VK_SUCCESS) {
        return r;
    }
    VkResult result = Submit(0, nullptr, fence);
    while (result == VK_SUCCESS) {
        result = g_host.WaitForFences(g_host.device, 1, &fence, VK_TRUE, 0);
        if (result != VK_TIMEOUT) {
            break;
        }
        result = VK_SUCCESS;
        SleepNs(PollNs);
    }
    g_host.DestroyFence(g_host.device, fence, nullptr);
    return result;
}

template <typename Poll>
VkResult PollUntil(u64 timeout, Poll&& poll) {
    const u64 start = NowNs();
    for (;;) {
        const VkResult r = poll();
        if (r != VK_TIMEOUT) {
            NoteResult(r);
            return r;
        }
        if (timeout == 0 || (timeout != UINT64_MAX && NowNs() - start >= timeout)) {
            return VK_TIMEOUT;
        }
        SleepNs(PollNs);
    }
}

template <typename T>
VkResult FillList(const std::vector<T>& list, u32* count, T* out) {
    if (out == nullptr) {
        *count = static_cast<u32>(list.size());
        return VK_SUCCESS;
    }
    const u32 n = (std::min)(*count, static_cast<u32>(list.size()));
    std::copy_n(list.begin(), n, out);
    *count = n;
    return n < list.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

VkExtensionProperties Extension(const char* name, u32 spec) {
    VkExtensionProperties e{};
    std::strncpy(e.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
    e.specVersion = spec;
    return e;
}

// ---- surfaces and swapchains ----
struct Surface {
    void* window{};
};

struct Swapchain {
    VkFormat format{};
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkDeviceMemory> memory;
    std::vector<u8> state;                     // 0 free, 1 acquired, 2 presented (until the compositor gives it back)
    std::vector<VkCommandBuffer> to_present;   // at acquire: UNDEFINED -> PRESENT_SRC_KHR
    std::vector<VkCommandBuffer> to_general;   // at present: PRESENT_SRC_KHR -> GENERAL (what the compositor copies from)
    VkCommandPool pool{};
    u32 next{};
};

std::mutex g_sc_mutex;
std::unordered_map<u64, std::unique_ptr<Swapchain>> g_swapchains;
std::unordered_map<u64, std::pair<Swapchain*, u32>> g_tickets;   // present ticket -> image, until given back
u64 g_ticket_seq{};
u64 g_next_present_ns{};
std::atomic<u64> g_presents{0};

Swapchain* FindSwapchain(VkSwapchainKHR handle) {
    const auto it = g_swapchains.find(reinterpret_cast<u64>(handle));
    return it != g_swapchains.end() ? it->second.get() : nullptr;
}

void OnOutputDone(u64 ticket) {
    std::scoped_lock lock{g_sc_mutex};
    const auto it = g_tickets.find(ticket);
    if (it == g_tickets.end()) {
        return;
    }
    auto [swapchain, index] = it->second;
    swapchain->state[index] = 0;
    g_tickets.erase(it);
}

u32 FindMemoryType(u32 bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties props{};
    g_host.GetPhysicalDeviceMemoryProperties(g_host.physical, &props);
    for (u32 i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1U << i)) != 0 && (props.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    for (u32 i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1U << i)) != 0) {
            return i;
        }
    }
    return 0;
}

void RecordBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access) {
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    g_host.BeginCommandBuffer(cmd, &begin);
    const VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = from,
        .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
    };
    g_host.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                              nullptr, 1, &barrier);
    g_host.EndCommandBuffer(cmd);
}

void FreeSwapchain(Swapchain& sc) {
    for (size_t i = 0; i < sc.images.size(); ++i) {
        g_host.DestroyImage(g_host.device, sc.images[i], nullptr);
        if (sc.memory[i] != VK_NULL_HANDLE) {
            g_host.FreeMemory(g_host.device, sc.memory[i], nullptr);
        }
    }
    if (sc.pool != VK_NULL_HANDLE) {
        g_host.DestroyCommandPool(g_host.device, sc.pool, nullptr);
    }
}

// ---- the implementations ----
bool EnsureReady();
void* ProcAddr(const char* name);

std::string JoinNames(u32 count, const char* const* names) {
    std::string out;
    for (u32 i = 0; i < count; ++i) {
        out += fmt::format("{}{}", i == 0 ? "" : ", ", names[i]);
    }
    return out.empty() ? "no extensions" : out;
}

VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks*, VkInstance* out) {
    Layer::GateNoteExtraUsed();
    if (!EnsureReady()) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkApplicationInfo* app = info != nullptr ? info->pApplicationInfo : nullptr;
    const u32 api = app != nullptr ? app->apiVersion : 0;
    LOG_INFO(Render_Vulkan, "nx2vk: vkCreateInstance (app '{}', engine '{}', API {}.{}): NXN1X's instance; asked for {}",
             app != nullptr && app->pApplicationName != nullptr ? app->pApplicationName : "",
             app != nullptr && app->pEngineName != nullptr ? app->pEngineName : "", VK_API_VERSION_MAJOR(api),
             VK_API_VERSION_MINOR(api),
             info != nullptr ? JoinNames(info->enabledExtensionCount, info->ppEnabledExtensionNames) : "no extensions");
    *out = g_host.instance;
    return VK_SUCCESS;
}

void VKAPI_CALL DestroyInstance(VkInstance, const VkAllocationCallbacks*) {}

VkResult VKAPI_CALL EnumerateInstanceVersion(u32* version) {
    if (!EnsureReady() || g_host.EnumerateInstanceVersion == nullptr) {
        *version = VK_API_VERSION_1_0;
        return VK_SUCCESS;
    }
    return g_host.EnumerateInstanceVersion(version);
}

VkResult VKAPI_CALL EnumerateInstanceExtensionProperties(const char* layer, u32* count, VkExtensionProperties* out) {
    if (layer != nullptr) {
        *count = 0;
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    const std::vector<VkExtensionProperties> list{
        Extension(VK_KHR_SURFACE_EXTENSION_NAME, 25),
        Extension("VK_NN_vi_surface", 1),
        Extension(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2),
    };
    return FillList(list, count, out);
}

VkResult VKAPI_CALL EnumerateLayerProperties(u32* count, VkLayerProperties*) {
    *count = 0;
    return VK_SUCCESS;
}

VkResult VKAPI_CALL EnumerateDeviceLayerProperties(VkPhysicalDevice, u32* count, VkLayerProperties*) {
    *count = 0;
    return VK_SUCCESS;
}

VkResult VKAPI_CALL EnumeratePhysicalDevices(VkInstance, u32* count, VkPhysicalDevice* out) {
    if (!EnsureReady()) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return FillList(std::vector<VkPhysicalDevice>{g_host.physical}, count, out);
}

void VKAPI_CALL GetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures* out) {
    *out = g_host.enabled;
}

VkResult VKAPI_CALL EnumerateDeviceExtensionProperties(VkPhysicalDevice, const char* layer, u32* count,
                                                       VkExtensionProperties* out) {
    if (layer != nullptr) {
        *count = 0;
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    return FillList(g_host.device_extensions, count, out);
}

std::string MissingOnDevice(const VkDeviceCreateInfo& info) {
    std::string missing;
    for (u32 i = 0; i < info.enabledExtensionCount; ++i) {
        const char* name = info.ppEnabledExtensionNames[i];
        const bool have = std::any_of(g_host.device_extensions.begin(), g_host.device_extensions.end(),
                                      [name](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
        if (!have) {
            missing += fmt::format("{}{}", missing.empty() ? "" : ", ", name);
        }
    }
    if (info.pEnabledFeatures != nullptr) {
        const auto* want = reinterpret_cast<const VkBool32*>(info.pEnabledFeatures);
        const auto* have = reinterpret_cast<const VkBool32*>(&g_host.enabled);
        for (size_t i = 0; i < sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32); ++i) {
            if (want[i] != VK_FALSE && have[i] == VK_FALSE) {
                missing += fmt::format("{}feature #{}", missing.empty() ? "" : ", ", i);
            }
        }
    }
    return missing;
}

VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks*,
                                 VkDevice* out) {
    if (!EnsureReady()) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    LOG_INFO(Render_Vulkan, "nx2vk: vkCreateDevice (physical device {}): NXN1X's device, queue family {}; asked for {}",
             physical == g_host.physical ? "NXN1X's" : "unknown", g_host.family,
             info != nullptr ? JoinNames(info->enabledExtensionCount, info->ppEnabledExtensionNames) : "no extensions");
    if (info != nullptr) {
        if (const std::string missing = MissingOnDevice(*info); !missing.empty()) {
            LOG_WARNING(Render_Vulkan, "nx2vk: NXN1X's device lacks what the game asked for: {}", missing);
        }
    }
    *out = g_host.device;
    return VK_SUCCESS;
}

void VKAPI_CALL DestroyDevice(VkDevice, const VkAllocationCallbacks*) {}

void VKAPI_CALL GetDeviceQueue(VkDevice, u32 family, u32 index, VkQueue* out) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        LOG_INFO(Render_Vulkan, "nx2vk: vkGetDeviceQueue(family {}, index {}): NXN1X's graphics queue (family {})", family, index,
                 g_host.family);
    }
    *out = g_host.queue;
}

void VKAPI_CALL GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* out) {
    GetDeviceQueue(device, info->queueFamilyIndex, info->queueIndex, out);
}

// One-subpass guests may issue transfer work while an attachment is live.
// Only restart inline passes whose stored color/depth can be loaded unchanged.
struct PassState {
    bool restart{};
    bool sampled_output{};
};
// Only whole single-level color views can be matched to an explicit
// transition without making assumptions about other subresources.
struct Recording {
    std::unordered_map<VkImage, bool> sampled;
    VkRenderPassBeginInfo resume{};
    VkImage display{};
    VkImage written{};
    VkExtent2D extent{};
};
std::mutex g_record_mutex;
std::unordered_map<VkRenderPass, PassState> g_passes;
std::unordered_map<VkImageView, VkImage> g_color_views;
std::unordered_map<VkFramebuffer, VkImage> g_color_buffers;
std::unordered_set<VkImage> g_sampled;
std::unordered_map<VkImageView, VkImage> g_display_views;
std::unordered_map<VkFramebuffer, VkImage> g_display_buffers;
std::unordered_map<VkCommandBuffer, Recording> g_recordings;
std::unordered_map<VkImage, VkExtent2D> g_display_extents;

void ForgetImage(VkImage image) {
    std::scoped_lock lock{g_record_mutex};
    g_sampled.erase(image);
}

void RememberSubmission(u32 count, const VkSubmitInfo *submits) {
    std::scoped_lock lock{g_record_mutex};
    for (u32 i = 0; i < count; ++i)
        for (u32 j = 0; j < submits[i].commandBufferCount; ++j) {
            const auto it = g_recordings.find(submits[i].pCommandBuffers[j]);
            if (it == g_recordings.end())
                continue;
            for (auto [image, sampled] : it->second.sampled) {
                if (sampled)
                    g_sampled.insert(image);
                else
                    g_sampled.erase(image);
            }
            if (it->second.written)
                g_display_extents[it->second.written] = it->second.extent;
        }
}
VkExtent2D DisplayExtent(VkImage image, VkExtent2D full) {
    std::scoped_lock lock{g_record_mutex};
    const auto it = g_display_extents.find(image);
    if (it == g_display_extents.end())
        return full;
    const auto area = it->second;
    g_display_extents.erase(it);
    if (area.width && area.height && area.width <= full.width && area.height <= full.height &&
        u64(area.width) * full.height == u64(area.height) * full.width)
        return area;
    return full;
}

// Some guest drivers record transfer and query commands inside an inline pass.
// Only suspend a pass whose attachments can survive STORE followed by LOAD.
// Order both sides of the interruption without a CPU queue wait.
struct OutsidePass {
    VkCommandBuffer cmd;
    VkRenderPassBeginInfo resume{};
    explicit OutsidePass(VkCommandBuffer c) : cmd(c) {
        {
            std::scoped_lock lock{g_record_mutex};
            auto it = g_recordings.find(cmd);
            if (it == g_recordings.end() || !it->second.resume.renderPass)
                return;
            resume = it->second.resume;
        }
        auto end = reinterpret_cast<PFN_vkCmdEndRenderPass>(HostProc("vkCmdEndRenderPass"));
        end(cmd);
        Sync();
    }
    void Sync() const {
        const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
                                      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        g_host.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                  &barrier, 0, nullptr, 0, nullptr);
    }
    ~OutsidePass() {
        if (!resume.renderPass)
            return;
        Sync();
        auto begin = reinterpret_cast<PFN_vkCmdBeginRenderPass>(HostProc("vkCmdBeginRenderPass"));
        begin(cmd, &resume, VK_SUBPASS_CONTENTS_INLINE);
    }
};

VkResult VKAPI_CALL QueueSubmit(VkQueue, u32 count, const VkSubmitInfo* submits, VkFence fence) {
#if NXN1X_DIAGNOSTICS
    DiagSubmit(count, submits, fence);
#endif
    const VkResult result = Submit(count, submits, fence);
    if (result == VK_SUCCESS) {
        RememberSubmission(count, submits);
    }
    return result;
}

VkResult VKAPI_CALL QueueSubmit2(VkQueue, u32 count, const VkSubmitInfo2* submits, VkFence fence) {
    std::scoped_lock lock{*g_host.queue_mutex};
    return g_host.QueueSubmit2(g_host.queue, count, submits, fence);
}

VkResult VKAPI_CALL QueueBindSparse(VkQueue, u32 count, const VkBindSparseInfo* info, VkFence fence) {
    std::scoped_lock lock{*g_host.queue_mutex};
    return g_host.QueueBindSparse(g_host.queue, count, info, fence);
}

// The game's own waits: in the diagnostics build they also tell the lifetime records which submissions finished
VkResult GameIdle() {
    const VkResult r = WaitQueue();
#if NXN1X_DIAGNOSTICS
    if (r == VK_SUCCESS) {
        DiagQueueIdle();
    }
#endif
    return r;
}

VkResult VKAPI_CALL QueueWaitIdle(VkQueue) {
    return GameIdle();
}

VkResult VKAPI_CALL DeviceWaitIdle(VkDevice) {
    return GameIdle();
}

VkResult VKAPI_CALL WaitForFences(VkDevice device, u32 count, const VkFence* fences, VkBool32 all, u64 timeout) {
    const VkResult r = PollUntil(timeout, [&] { return g_host.WaitForFences(device, count, fences, all, 0); });
#if NXN1X_DIAGNOSTICS
    if (r == VK_SUCCESS) {
        DiagFencesWaited(count, fences, all);
    }
#endif
    return r;
}

VkResult VKAPI_CALL WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, u64 timeout) {
    return PollUntil(timeout, [&] { return g_host.WaitSemaphores(device, info, 0); });
}

// The game's debug callbacks are guest code and are never called: a handle nothing reads
VkResult VKAPI_CALL CreateDebugMessenger(VkInstance, const void*, const VkAllocationCallbacks*, u64* out) {
    *out = 0x6e78327664626701ULL;
    return VK_SUCCESS;
}

void VKAPI_CALL DestroyDebugMessenger(VkInstance, u64, const VkAllocationCallbacks*) {}

void VKAPI_CALL IgnoreDebugMessage() {}

VkResult VKAPI_CALL CreateViSurface(VkInstance, const ViSurfaceCreateInfo* info, const VkAllocationCallbacks*,
                                    VkSurfaceKHR* out) {
    auto surface = std::make_unique<Surface>(Surface{info != nullptr ? info->window : nullptr});
    LOG_INFO(Render_Vulkan, "nx2vk: vkCreateViSurfaceNN (window {}, sType {})", fmt::ptr(surface->window),
             info != nullptr ? static_cast<int>(info->sType) : -1);
    *out = reinterpret_cast<VkSurfaceKHR>(surface.release());
    return VK_SUCCESS;
}

void VKAPI_CALL DestroySurface(VkInstance, VkSurfaceKHR surface, const VkAllocationCallbacks*) {
    std::unique_ptr<Surface>{reinterpret_cast<Surface*>(surface)};
}

VkResult VKAPI_CALL GetSurfaceSupport(VkPhysicalDevice, u32, VkSurfaceKHR, VkBool32* out) {
    *out = VK_TRUE;
    return VK_SUCCESS;
}

VkExtent2D WindowExtent() {
    return Settings::IsDockedMode() ? VkExtent2D{3840, 2160} : VkExtent2D{1920, 1080};
}

VkResult VKAPI_CALL GetSurfaceCapabilities(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* out) {
    *out = VkSurfaceCapabilitiesKHR{
        .minImageCount = SwapchainImagesMin,
        .maxImageCount = 8,
        .currentExtent = WindowExtent(),
        .minImageExtent = {1, 1},
        .maxImageExtent = {3840, 2160},
        .maxImageArrayLayers = 1,
        .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
    };
    return VK_SUCCESS;
}

VkResult VKAPI_CALL GetSurfaceFormats(VkPhysicalDevice, VkSurfaceKHR, u32* count, VkSurfaceFormatKHR* out) {
    const std::vector<VkSurfaceFormatKHR> list{
        {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    };
    return FillList(list, count, out);
}

VkResult VKAPI_CALL GetSurfacePresentModes(VkPhysicalDevice, VkSurfaceKHR, u32* count, VkPresentModeKHR* out) {
    return FillList(std::vector<VkPresentModeKHR>{VK_PRESENT_MODE_FIFO_KHR}, count, out);
}

VkResult MakeSwapchainImage(Swapchain& sc, const VkSwapchainCreateInfoKHR& info, u32 i) {
    const VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = info.imageFormat,
        .extent = {info.imageExtent.width, info.imageExtent.height, 1},
        .mipLevels = 1,
        .arrayLayers = (std::max)(info.imageArrayLayers, 1U),
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = info.imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage image{};
    if (const VkResult r = g_host.CreateImage(g_host.device, &image_info, nullptr, &image); r != VK_SUCCESS) {
        return r;
    }
    sc.images.push_back(image);
    sc.memory.push_back(VK_NULL_HANDLE);
    VkMemoryRequirements req{};
    g_host.GetImageMemoryRequirements(g_host.device, image, &req);
    const VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
                                     FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (const VkResult r = g_host.AllocateMemory(g_host.device, &alloc, nullptr, &sc.memory.back()); r != VK_SUCCESS) {
        sc.memory.back() = VK_NULL_HANDLE;
        return r;
    }
    if (const VkResult r = g_host.BindImageMemory(g_host.device, image, sc.memory.back(), 0); r != VK_SUCCESS) {
        return r;
    }
    RecordBarrier(sc.to_present[i], image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 0);
    RecordBarrier(sc.to_general[i], image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_MEMORY_WRITE_BIT);
    return VK_SUCCESS;
}

VkResult VKAPI_CALL CreateSwapchain(VkDevice, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks*,
                                    VkSwapchainKHR* out) {
    auto sc = std::make_unique<Swapchain>();
    sc->format = info->imageFormat;
    sc->extent = info->imageExtent;
    const u32 count = (std::max)(info->minImageCount, SwapchainImagesMin);
    const VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, g_host.family};
    if (const VkResult r = g_host.CreateCommandPool(g_host.device, &pool_info, nullptr, &sc->pool); r != VK_SUCCESS) {
        return r;
    }
    sc->to_present.resize(count);
    sc->to_general.resize(count);
    const VkCommandBufferAllocateInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sc->pool,
                                               VK_COMMAND_BUFFER_LEVEL_PRIMARY, count};
    g_host.AllocateCommandBuffers(g_host.device, &cmd_info, sc->to_present.data());
    g_host.AllocateCommandBuffers(g_host.device, &cmd_info, sc->to_general.data());
    for (u32 i = 0; i < count; ++i) {
        if (const VkResult r = MakeSwapchainImage(*sc, *info, i); r != VK_SUCCESS) {
            LOG_ERROR(Render_Vulkan, "nx2vk: swapchain image {} could not be made ({})", i, static_cast<int>(r));
            FreeSwapchain(*sc);
            return r;
        }
    }
    sc->state.assign(count, 0);
#if NXN1X_DIAGNOSTICS
    DiagSwapchainImages(sc->images, true);
#endif
    LOG_INFO(Render_Vulkan, "nx2vk: vkCreateSwapchainKHR {}x{} VkFormat {} usage {:#x}, {} images (asked {}), present mode {}, pNext {}",
             sc->extent.width, sc->extent.height, static_cast<int>(sc->format), static_cast<u32>(info->imageUsage), count,
             info->minImageCount, static_cast<int>(info->presentMode),
             info->pNext != nullptr ? static_cast<int>(static_cast<const VkBaseInStructure*>(info->pNext)->sType) : 0);
    *out = reinterpret_cast<VkSwapchainKHR>(sc.get());
    std::scoped_lock lock{g_sc_mutex};
    g_swapchains.emplace(reinterpret_cast<u64>(sc.get()), std::move(sc));
    return VK_SUCCESS;
}

bool HasPresentedImage(VkSwapchainKHR handle) {
    std::scoped_lock lock{g_sc_mutex};
    Swapchain* sc = FindSwapchain(handle);
    return sc != nullptr && std::any_of(sc->state.begin(), sc->state.end(), [](u8 s) { return s == 2; });
}

void VKAPI_CALL DestroySwapchain(VkDevice, VkSwapchainKHR handle, const VkAllocationCallbacks*) {
    if (handle == VK_NULL_HANDLE) {
        return;
    }
    // The compositor may still copy a presented image: wait until each is given back (at most ~1 s), then for the queue
    constexpr int GiveBackPolls = 5000;
    for (int i = 0; i < GiveBackPolls && HasPresentedImage(handle); ++i) {
        SleepNs(PollNs);
    }
    WaitQueue();
    std::unique_ptr<Swapchain> sc;
    {
        std::scoped_lock lock{g_sc_mutex};
        const auto it = g_swapchains.find(reinterpret_cast<u64>(handle));
        if (it == g_swapchains.end()) {
            return;
        }
        sc = std::move(it->second);
        g_swapchains.erase(it);
        std::erase_if(g_tickets, [&](const auto& t) { return t.second.first == sc.get(); });
    }
#if NXN1X_DIAGNOSTICS
    DiagSwapchainImages(sc->images, false);
#endif
    {
        std::scoped_lock lock{g_record_mutex};
        for (auto image : sc->images) {
            g_display_extents.erase(image);
        }
    }
    FreeSwapchain(*sc);
}

VkResult VKAPI_CALL GetSwapchainImages(VkDevice, VkSwapchainKHR handle, u32* count, VkImage* out) {
    std::scoped_lock lock{g_sc_mutex};
    Swapchain* sc = FindSwapchain(handle);
    if (sc == nullptr) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }
    return FillList(sc->images, count, out);
}

// Takes the next free image of the swapchain: VK_TIMEOUT while all are in use
VkResult TakeImage(VkSwapchainKHR handle, u32& found, VkCommandBuffer& cmd) {
    std::scoped_lock lock{g_sc_mutex};
    Swapchain* sc = FindSwapchain(handle);
    if (sc == nullptr) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }
    const u32 n = static_cast<u32>(sc->images.size());
    for (u32 k = 0; k < n; ++k) {
        const u32 i = (sc->next + k) % n;
        if (sc->state[i] == 0) {
            sc->state[i] = 1;
            sc->next = (i + 1) % n;
            found = i;
            cmd = sc->to_present[i];
            return VK_SUCCESS;
        }
    }
    return VK_TIMEOUT;
}

VkResult VKAPI_CALL AcquireNextImage(VkDevice, VkSwapchainKHR handle, u64 timeout, VkSemaphore semaphore, VkFence fence,
                                     u32* index) {
    u32 found = 0;
    VkCommandBuffer cmd{};
    const VkResult wait = PollUntil(timeout, [&] { return TakeImage(handle, found, cmd); });
    if (wait != VK_SUCCESS) {
        return wait == VK_TIMEOUT && timeout == 0 ? VK_NOT_READY : wait;
    }
    const VkSubmitInfo submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 0,
        .pWaitSemaphores = nullptr,
        .pWaitDstStageMask = nullptr,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = semaphore != VK_NULL_HANDLE ? 1U : 0U,
        .pSignalSemaphores = &semaphore,
    };
    *index = found;
    return Submit(1, &submit, fence);
}

void LogPresentChain(const VkPresentInfoKHR* info, u64 n) {
    std::string chain;
    for (auto* s = static_cast<const VkBaseInStructure*>(info->pNext); s != nullptr; s = s->pNext) {
        chain += fmt::format("{}{}", chain.empty() ? "" : ", ", static_cast<int>(s->sType));
    }
    LOG_INFO(Render_Vulkan, "nx2vk: vkQueuePresentKHR #{}: {} swapchain(s), {} wait semaphore(s), pNext sTypes [{}]", n,
             info->swapchainCount, info->waitSemaphoreCount, chain);
}

// FIFO: one present per 60 Hz frame
void Pace() {
    const u64 now = NowNs();
    if (g_next_present_ns > now) {
        SleepNs(g_next_present_ns - now);
    }
    const u64 after = NowNs();
    g_next_present_ns = g_next_present_ns + FrameNs > after ? g_next_present_ns + FrameNs : after + FrameNs;
}

// Marks each presented image as in flight and makes its compositor frame (under g_sc_mutex)
void TakePresented(const VkPresentInfoKHR* info, std::vector<VkCommandBuffer>& cmds, std::vector<Layer::OutputFrame>& frames) {
    std::scoped_lock lock{g_sc_mutex};
    for (u32 k = 0; k < info->swapchainCount; ++k) {
        Swapchain* sc = FindSwapchain(info->pSwapchains[k]);
        const u32 i = info->pImageIndices[k];
        const bool valid = sc != nullptr && i < sc->images.size();
        if (info->pResults != nullptr) {
            info->pResults[k] = valid ? VK_SUCCESS : VK_ERROR_SURFACE_LOST_KHR;
        }
        if (!valid) {
            continue;
        }
        cmds.push_back(sc->to_general[i]);
        sc->state[i] = 2;
        const u64 ticket = Layer::ExternalTicketBit | ++g_ticket_seq;
        g_tickets.emplace(ticket, std::make_pair(sc, i));
        Layer::OutputFrame frame{};
        frame.ticket = ticket;
        frame.image = reinterpret_cast<u64>(sc->images[i]);
        frame.vk_format = static_cast<u32>(sc->format);
        const auto area = DisplayExtent(sc->images[i], sc->extent);
        frame.width = area.width;
        frame.height = area.height;
        frames.push_back(frame);
    }
}

VkResult VKAPI_CALL QueuePresent(VkQueue, const VkPresentInfoKHR* info) {
    const u64 n = g_presents.fetch_add(1) + 1;
    if (n <= 3) {
        LogPresentChain(info, n);
    }
    std::vector<VkCommandBuffer> cmds;
    std::vector<Layer::OutputFrame> frames;
    TakePresented(info, cmds, frames);
    const std::vector<VkPipelineStageFlags> stages(info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    const VkSubmitInfo submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = info->waitSemaphoreCount,
        .pWaitSemaphores = info->pWaitSemaphores,
        .pWaitDstStageMask = stages.data(),
        .commandBufferCount = static_cast<u32>(cmds.size()),
        .pCommandBuffers = cmds.data(),
        .signalSemaphoreCount = 0,
        .pSignalSemaphores = nullptr,
    };
    if (const VkResult r = Submit(1, &submit, VK_NULL_HANDLE); r != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "nx2vk: present submission failed ({})", static_cast<int>(r));
    }
    for (const Layer::OutputFrame& frame : frames) {
        if (n == 1) {
            LOG_INFO(Render_Vulkan, "nx2vk: first present {}x{} VkFormat {} to NXN1X's compositor", frame.width, frame.height,
                     frame.vk_format);
        }
        Layer::PushExternalFrame(frame);
    }
    Pace();
    return VK_SUCCESS;
}

// ---- more than 8 integer arguments: the H gate runs on the host stack, so the rest are read from the guest SP (8-byte slots, AAPCS64) ----
PFN_vkCmdPipelineBarrier g_cmd_pipeline_barrier{};
PFN_vkCmdWaitEvents g_cmd_wait_events{};

template <typename T>
T StackArg(u64 sp, u32 slot) {
    T value{};
    std::memcpy(&value, reinterpret_cast<const void*>(sp + 8 * static_cast<u64>(slot)), sizeof(T));
    return value;
}

void VKAPI_CALL CmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags flags,
                                   u32 memory_count, const VkMemoryBarrier* memory, u32 buffer_count,
                                   const VkBufferMemoryBarrier* buffers) {
    const u64 sp = Layer::GateGuestSp();
    const u32 image_count = sp != 0 ? StackArg<u32>(sp, 0) : 0;
    const auto* images = sp != 0 ? StackArg<const VkImageMemoryBarrier*>(sp, 1) : nullptr;
    static std::atomic<bool> checked{false};
    if (!checked.exchange(true)) {
        // The first call shows whether the stack arguments are read right: a sane count, and a first barrier of the image barrier type
        const int first_type = image_count != 0 && images != nullptr ? static_cast<int>(images->sType) : -1;
        LOG_INFO(Render_Vulkan, "nx2vk: first vkCmdPipelineBarrier: guest SP {:#x}, {} image barrier(s), first sType {} (expected {})", sp,
                 image_count, first_type, static_cast<int>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER));
    }
#if NXN1X_DIAGNOSTICS
    DiagBarriers(image_count, images);
#endif
    OutsidePass outside(cmd);
    for (u32 i = 0; i < image_count; i++) {
        if (src == VK_PIPELINE_STAGE_HOST_BIT && (images[i].srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT))
            src |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        if ((images[i].dstAccessMask & VK_ACCESS_SHADER_READ_BIT) && dst == VK_PIPELINE_STAGE_TRANSFER_BIT)
            dst |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }
    // A sampled pass has already executed its implicit final transition.
    // Keep the explicit memory dependency but do not transition it twice.
    std::vector<VkImageMemoryBarrier> corrected;
    if (image_count) {
        std::scoped_lock lock{g_record_mutex};
        auto& pending = g_recordings[cmd].sampled;
        for (u32 i = 0; i < image_count; ++i) {
            const auto& b = images[i];
            const auto& range = b.subresourceRange;
            if (range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || range.baseMipLevel || range.baseArrayLayer)
                continue;
            const auto it = pending.find(b.image);
            if (it == pending.end() && !g_sampled.contains(b.image))
                continue;
            if ((it == pending.end() || it->second) && range.levelCount == 1 && range.layerCount == 1 &&
                b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                b.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                if (corrected.empty())
                    corrected.assign(images, images + image_count);
                corrected[i].oldLayout = b.newLayout;
            }
            pending[b.image] = false;
        }
    }
    g_cmd_pipeline_barrier(cmd, src, dst, flags, memory_count, memory, buffer_count, buffers, image_count,
                           corrected.empty() ? images : corrected.data());
}

void VKAPI_CALL CmdWaitEvents(VkCommandBuffer cmd, u32 event_count, const VkEvent* events, VkPipelineStageFlags src,
                              VkPipelineStageFlags dst, u32 memory_count, const VkMemoryBarrier* memory, u32 buffer_count) {
    const u64 sp = Layer::GateGuestSp();
    const auto* buffers = sp != 0 ? StackArg<const VkBufferMemoryBarrier*>(sp, 0) : nullptr;
    const u32 image_count = sp != 0 ? StackArg<u32>(sp, 1) : 0;
    const auto* images = sp != 0 ? StackArg<const VkImageMemoryBarrier*>(sp, 2) : nullptr;
    g_cmd_wait_events(cmd, event_count, events, src, dst, memory_count, memory, sp != 0 ? buffer_count : 0, buffers, image_count,
                      images);
}

// ---- shaders and pipelines: counted, failures named (the game's SPIR-V goes to the host driver as it is) ----
PFN_vkCreateShaderModule g_create_shader_module{};
PFN_vkCreateGraphicsPipelines g_create_graphics_pipelines{};
PFN_vkCreateComputePipelines g_create_compute_pipelines{};
std::atomic<u64> g_shader_modules{0};
std::atomic<u64> g_shader_failures{0};
std::atomic<u64> g_pipelines_asked{0};
std::atomic<u64> g_pipelines_made{0};
std::atomic<u64> g_pipeline_failures{0};
constexpr u64 NamedFailures = 16;
constexpr u64 SummaryEvery = 1000;

// Resolve decorations on the guest's runtime-generated SPIR-V before handing it
// to the driver. A second color is a separate variant: the same module can also
// be bound to an ordinary MRT pipeline.
struct ShaderVariants {
    std::vector<u32> layout;
    std::vector<u32> dual;
};

ShaderVariants DecodeShader(const VkShaderModuleCreateInfo &info) {
    constexpr u32 EntryPoint = 15, TypeArray = 28, TypeStruct = 30, Variable = 59, Decorate = 71, MemberDecorate = 72;
    constexpr u32 RowMajor = 4, ColMajor = 5, ArrayStride = 6, MatrixStride = 7, Location = 30, Index = 32;
    constexpr u32 Fragment = 4, Output = 3;
    ShaderVariants result;
    const u32 *w = info.pCode;
    const size_t words = info.codeSize / 4;
    if (!w || info.codeSize % 4 || words < 5 || w[0] != 0x07230203u)
        return {};
    std::vector<size_t> members, locations;
    std::vector<u32> arrays, outputs;
    bool fragment = false, indexed = false;
    for (size_t i = 5; i < words;) {
        const u32 n = w[i] >> 16, op = w[i] & 65535;
        if (!n || n > words - i)
            return {};
        if (op == EntryPoint && n >= 4)
            fragment = w[i + 1] == Fragment;
        if (op == MemberDecorate && n >= 4)
            members.push_back(i);
        if (op == Decorate && n == 4) {
            if (w[i + 2] == ArrayStride)
                arrays.push_back(w[i + 1]);
            if (w[i + 2] == Location)
                locations.push_back(i);
            if (w[i + 2] == Index)
                indexed = true;
        }
        if (op == Variable && n >= 4 && w[i + 3] == Output)
            outputs.push_back(w[i + 2]);
        i += n;
    }
    // Decorations must precede the type declarations. Keep input offsets stable
    // while constructing the replacements.
    std::vector<std::pair<size_t, std::vector<u32>>> changes;
    for (size_t i : members) {
        if ((w[i] >> 16) != 5)
            continue;
        const u32 type = w[i + 1], member = w[i + 2], kind = w[i + 3];
        if (kind == MatrixStride) {
            const bool oriented = std::any_of(members.begin(), members.end(), [&](size_t j) {
                return w[j + 1] == type && w[j + 2] == member && (w[j + 3] == RowMajor || w[j + 3] == ColMajor);
            });
            if (!oriented)
                changes.push_back(
                    {i, {(4u << 16) | MemberDecorate, type, member, ColMajor, w[i], type, member, kind, w[i + 4]}});
        } else if (kind == ArrayStride) {
            u32 array = 0;
            for (size_t j = 5; j < words; j += w[j] >> 16) {
                if ((w[j] & 65535) == TypeStruct && (w[j] >> 16) > 2 && w[j + 1] == type && member < (w[j] >> 16) - 2)
                    array = w[j + 2 + member];
            }
            bool valid = false;
            for (size_t j = 5; j < words; j += w[j] >> 16)
                if ((w[j] & 65535) == TypeArray && (w[j] >> 16) == 4 && w[j + 1] == array)
                    valid = true;
            if (!valid || std::find(arrays.begin(), arrays.end(), array) != arrays.end())
                return {};
            arrays.push_back(array);
            changes.push_back({i, {(4u << 16) | Decorate, array, ArrayStride, w[i + 4]}});
        }
    }
    if (!changes.empty()) {
        size_t first = 0;
        for (auto &[pos, replacement] : changes) {
            result.layout.insert(result.layout.end(), w + first, w + pos);
            result.layout.insert(result.layout.end(), replacement.begin(), replacement.end());
            first = pos + 5;
        }
        result.layout.insert(result.layout.end(), w + first, w + words);
    }
    if (fragment && !indexed && outputs.size() >= 2) {
        size_t zero = 0, one = 0, colors = 0;
        for (auto i : locations) {
            if (std::find(outputs.begin(), outputs.end(), w[i + 1]) == outputs.end())
                continue;
            ++colors;
            if (w[i + 3] == 0)
                zero = i;
            if (w[i + 3] == 1)
                one = i;
        }
        if (zero && one && colors == 2) {
            if (result.layout.empty())
                result.dual.assign(w, w + words);
            else
                result.dual = result.layout;
            auto &code = result.dual;
            for (size_t j = 5; j < code.size(); j += code[j] >> 16) {
                if (code[j] == ((4u << 16) | Decorate) && code[j + 1] == w[one + 1] && code[j + 2] == Location) {
                    code[j + 3] = 0;
                    code.insert(code.begin() + j, {(4u << 16) | Decorate, w[one + 1], Index, 1u});
                    break;
                }
            }
        }
    }
    return result;
}

std::mutex dual_mu;
std::unordered_map<VkShaderModule, std::vector<u32>> dual_code;
bool DualBlend(const VkPipelineColorBlendStateCreateInfo *s) {
    if (!s || s->attachmentCount != 1 || !s->pAttachments || !s->pAttachments[0].blendEnable)
        return false;
    auto &b = s->pAttachments[0];
    for (auto f : {b.srcColorBlendFactor, b.dstColorBlendFactor, b.srcAlphaBlendFactor, b.dstAlphaBlendFactor})
        if (f >= VK_BLEND_FACTOR_SRC1_COLOR && f <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA)
            return true;
    return false;
}

VkResult VKAPI_CALL CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks* allocator,
                                       VkShaderModule* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateShaderModule");
    }
    auto variants = DecodeShader(*info);
    VkShaderModuleCreateInfo fixed = *info;
    if (!variants.layout.empty()) {
        fixed.pCode = variants.layout.data();
        fixed.codeSize = variants.layout.size() * sizeof(u32);
    }
    const VkResult r = g_create_shader_module(device, &fixed, nullptr, out);
    if (r == VK_SUCCESS) {
        Remember(*out);
    }
    if (r == VK_SUCCESS && !variants.dual.empty()) {
        std::scoped_lock lock{dual_mu};
        dual_code[*out] = std::move(variants.dual);
    }
#if NXN1X_DIAGNOSTICS
    if (r == VK_SUCCESS) {
        DiagShaderModule(*out, info);
    }
#endif
    const u64 n = g_shader_modules.fetch_add(1, std::memory_order_relaxed) + 1;
    const u32 magic = info->codeSize >= 8 ? info->pCode[0] : 0;
    const u32 version = info->codeSize >= 8 ? info->pCode[1] : 0;
    if (r != VK_SUCCESS || magic != 0x07230203U) {
        const u64 failures = g_shader_failures.fetch_add(1, std::memory_order_relaxed) + 1;
        if (failures <= NamedFailures) {
            LOG_ERROR(Render_Vulkan, "nx2vk: shader module #{} failed ({}): {} bytes, magic {:#x}, SPIR-V {}.{}", n, static_cast<int>(r),
                      info->codeSize, magic, (version >> 16) & 0xff, (version >> 8) & 0xff);
        }
    }
    if (n == 1 || n % SummaryEvery == 0) {
        LOG_INFO(Render_Vulkan, "nx2vk: {} shader module(s) so far, {} failed (latest SPIR-V {}.{}, {} bytes)", n,
                 g_shader_failures.load(std::memory_order_relaxed), (version >> 16) & 0xff, (version >> 8) & 0xff, info->codeSize);
    }
    return r;
}

void NotePipelines(const char* kind, u32 count, VkResult r, const VkPipeline* out) {
    const u64 before = g_pipelines_asked.fetch_add(count, std::memory_order_relaxed);
    u32 made = 0;
    for (u32 i = 0; i < count; ++i) {
        made += out[i] != VK_NULL_HANDLE ? 1 : 0;
    }
    g_pipelines_made.fetch_add(made, std::memory_order_relaxed);
    if (r != VK_SUCCESS && r != VK_PIPELINE_COMPILE_REQUIRED) {
        const u64 failures = g_pipeline_failures.fetch_add(1, std::memory_order_relaxed) + 1;
        if (failures <= NamedFailures) {
            LOG_ERROR(Render_Vulkan, "nx2vk: {} pipeline batch failed ({}): {} asked, {} made", kind, static_cast<int>(r), count, made);
        }
    }
    const u64 after = before + count;
    if (before == 0 || before / SummaryEvery != after / SummaryEvery) {
        LOG_INFO(Render_Vulkan, "nx2vk: pipelines so far: {} asked, {} made, {} failed batch(es)", after,
                 g_pipelines_made.load(std::memory_order_relaxed), g_pipeline_failures.load(std::memory_order_relaxed));
    }
}

VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, u32 count, const VkGraphicsPipelineCreateInfo* infos,
                                            const VkAllocationCallbacks* allocator, VkPipeline* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateGraphicsPipelines");
    }
    std::vector<VkGraphicsPipelineCreateInfo> local(infos, infos + count);
    std::vector<std::vector<VkPipelineShaderStageCreateInfo>> stages(count);
    std::vector<VkShaderModule> tmp;
    for (u32 i = 0; i < count; i++) {
        auto &ci = local[i];
        if (!DualBlend(ci.pColorBlendState))
            continue;
        for (u32 j = 0; j < ci.stageCount; j++) {
            auto &fs = ci.pStages[j];
            if (fs.stage != VK_SHADER_STAGE_FRAGMENT_BIT)
                continue;
            std::vector<u32> data;
            {
                std::scoped_lock lock{dual_mu};
                auto it = dual_code.find(fs.module);
                if (it == dual_code.end())
                    continue;
                data = it->second;
            }
            VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, data.size() * 4,
                                        data.data()};
            VkShaderModule m{};
            if (const auto status = g_create_shader_module(device, &sm, nullptr, &m); status != VK_SUCCESS) {
                for (auto shader : tmp)
                    reinterpret_cast<PFN_vkDestroyShaderModule>(HostProc("vkDestroyShaderModule"))(device, shader,
                                                                                                   nullptr);
                std::fill_n(out, count, VK_NULL_HANDLE);
                return status;
            }
            stages[i].assign(ci.pStages, ci.pStages + ci.stageCount);
            stages[i][j].module = m;
            ci.pStages = stages[i].data();
            tmp.push_back(m);
        }
    }
    const VkResult r = g_create_graphics_pipelines(device, cache, count, local.data(), nullptr, out);
    // Batch creation may return valid pipelines even on partial failure.
    for (u32 i = 0; i < count; ++i) {
        Remember(out[i]);
    }
    for (auto m : tmp)
        reinterpret_cast<PFN_vkDestroyShaderModule>(HostProc("vkDestroyShaderModule"))(device, m, nullptr);

    NotePipelines("graphics", count, r, out);
#if NXN1X_DIAGNOSTICS
    DiagGraphicsPipelines(count, infos, out);
#endif
    return r;
}

VkResult VKAPI_CALL CreateComputePipelines(VkDevice device, VkPipelineCache cache, u32 count, const VkComputePipelineCreateInfo* infos,
                                           const VkAllocationCallbacks* allocator, VkPipeline* out) {
    if (allocator != nullptr) {
        NoteAllocator("vkCreateComputePipelines");
    }
    const VkResult r = g_create_compute_pipelines(device, cache, count, infos, nullptr, out);
    // Batch creation may return valid pipelines even on partial failure.
    for (u32 i = 0; i < count; ++i) {
        Remember(out[i]);
    }
    NotePipelines("compute", count, r, out);
#if NXN1X_DIAGNOSTICS
    DiagComputePipelines(count, infos, out);
#endif
    return r;
}

// A driver function the host has no counterpart for (named once per boot at EnsureReady)
VkResult VKAPI_CALL Missing() {
    static std::atomic<u32> calls{0};
    if (calls.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_ERROR(Render_Vulkan, "nx2vk: the game called a driver function with no host function (named at start-up)");
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance, const char* name) {
    return reinterpret_cast<PFN_vkVoidFunction>(ProcAddr(name));
}

PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice, const char* name) {
    return reinterpret_cast<PFN_vkVoidFunction>(ProcAddr(name));
}

struct Special {
    const char* name;
    void* fn;
};

#define NX2VK_FN(f) reinterpret_cast<void*>(&f)
const std::array Specials{
    Special{"vkCreateInstance", NX2VK_FN(CreateInstance)},
    Special{"vkDestroyInstance", NX2VK_FN(DestroyInstance)},
    Special{"vkEnumerateInstanceVersion", NX2VK_FN(EnumerateInstanceVersion)},
    Special{"vkEnumerateInstanceExtensionProperties", NX2VK_FN(EnumerateInstanceExtensionProperties)},
    Special{"vkEnumerateInstanceLayerProperties", NX2VK_FN(EnumerateLayerProperties)},
    Special{"vkEnumerateDeviceLayerProperties", NX2VK_FN(EnumerateDeviceLayerProperties)},
    Special{"vkEnumeratePhysicalDevices", NX2VK_FN(EnumeratePhysicalDevices)},
    Special{"vkGetPhysicalDeviceFeatures", NX2VK_FN(GetPhysicalDeviceFeatures)},
    Special{"vkEnumerateDeviceExtensionProperties", NX2VK_FN(EnumerateDeviceExtensionProperties)},
    Special{"vkCreateDevice", NX2VK_FN(CreateDevice)},
    Special{"vkDestroyDevice", NX2VK_FN(DestroyDevice)},
    Special{"vkGetDeviceQueue", NX2VK_FN(GetDeviceQueue)},
    Special{"vkGetDeviceQueue2", NX2VK_FN(GetDeviceQueue2)},
    Special{"vkQueueSubmit", NX2VK_FN(QueueSubmit)},
    Special{"vkQueueSubmit2", NX2VK_FN(QueueSubmit2)},
    Special{"vkQueueSubmit2KHR", NX2VK_FN(QueueSubmit2)},
    Special{"vkQueueBindSparse", NX2VK_FN(QueueBindSparse)},
    Special{"vkQueueWaitIdle", NX2VK_FN(QueueWaitIdle)},
    Special{"vkDeviceWaitIdle", NX2VK_FN(DeviceWaitIdle)},
    Special{"vkWaitForFences", NX2VK_FN(WaitForFences)},
    Special{"vkWaitSemaphores", NX2VK_FN(WaitSemaphores)},
    Special{"vkWaitSemaphoresKHR", NX2VK_FN(WaitSemaphores)},
    Special{"vkCreateDebugUtilsMessengerEXT", NX2VK_FN(CreateDebugMessenger)},
    Special{"vkDestroyDebugUtilsMessengerEXT", NX2VK_FN(DestroyDebugMessenger)},
    Special{"vkCreateDebugReportCallbackEXT", NX2VK_FN(CreateDebugMessenger)},
    Special{"vkDestroyDebugReportCallbackEXT", NX2VK_FN(DestroyDebugMessenger)},
    Special{"vkSubmitDebugUtilsMessageEXT", NX2VK_FN(IgnoreDebugMessage)},
    Special{"vkDebugReportMessageEXT", NX2VK_FN(IgnoreDebugMessage)},
    Special{"vkCreateViSurfaceNN", NX2VK_FN(CreateViSurface)},
    Special{"vkDestroySurfaceKHR", NX2VK_FN(DestroySurface)},
    Special{"vkGetPhysicalDeviceSurfaceSupportKHR", NX2VK_FN(GetSurfaceSupport)},
    Special{"vkGetPhysicalDeviceSurfaceCapabilitiesKHR", NX2VK_FN(GetSurfaceCapabilities)},
    Special{"vkGetPhysicalDeviceSurfaceFormatsKHR", NX2VK_FN(GetSurfaceFormats)},
    Special{"vkGetPhysicalDeviceSurfacePresentModesKHR", NX2VK_FN(GetSurfacePresentModes)},
    Special{"vkCreateSwapchainKHR", NX2VK_FN(CreateSwapchain)},
    Special{"vkDestroySwapchainKHR", NX2VK_FN(DestroySwapchain)},
    Special{"vkGetSwapchainImagesKHR", NX2VK_FN(GetSwapchainImages)},
    Special{"vkAcquireNextImageKHR", NX2VK_FN(AcquireNextImage)},
    Special{"vkQueuePresentKHR", NX2VK_FN(QueuePresent)},
    Special{"vkGetInstanceProcAddr", NX2VK_FN(GetInstanceProcAddr)},
    Special{"vkGetDeviceProcAddr", NX2VK_FN(GetDeviceProcAddr)},
    Special{"vkCmdPipelineBarrier", NX2VK_FN(CmdPipelineBarrier)},
    Special{"vkCmdWaitEvents", NX2VK_FN(CmdWaitEvents)},
    Special{"vkCreateShaderModule", NX2VK_FN(CreateShaderModule)},
    Special{"vkCreateGraphicsPipelines", NX2VK_FN(CreateGraphicsPipelines)},
    Special{"vkCreateComputePipelines", NX2VK_FN(CreateComputePipelines)},
};
#undef NX2VK_FN

constexpr std::array<std::string_view, 8> SlowNames{
    "vkAcquireNextImageKHR", "vkQueuePresentKHR", "vkWaitForFences",     "vkQueueWaitIdle",
    "vkDeviceWaitIdle",      "vkWaitSemaphores",  "vkWaitSemaphoresKHR", "vkDestroySwapchainKHR",
};

#if NXN1X_DIAGNOSTICS
#include "video_core/renderer_vulkan/nx2_vk_bypass_diag.inc"
#endif

// The host function the gate entry of name calls; nullptr when neither this file nor the host driver has it
void *ResolveRaw(std::string_view name) {
    void* diagnostic{};
#if NXN1X_DIAGNOSTICS
    for (const Special& s : DiagSpecials) {
        if (name == s.name) {
            diagnostic = s.fn;
            break;
        }
    }
    for (const Special& s : LifeSpecials) {
        if (name == s.name) {
            diagnostic = s.fn;
            break;
        }
    }
#endif
    for (const Special& s : Specials) {
        if (name == s.name) {
            return s.fn;
        }
    }
    const std::string key{name};
    void* const host = diagnostic ? diagnostic : HostProc(key.c_str());
    for (const StripEntry& e : StripTable) {
        if (name == e.name) {
            if (host == nullptr) {
                return nullptr;
            }
            *e.real = host;
            *e.thunk_name = e.name;
            return e.thunk;
        }
    }
    return host;
}

#define GUEST(fn) static const auto call = reinterpret_cast<PFN_##fn>(ResolveRaw(#fn))
VkResult VKAPI_CALL GuestPass(VkDevice device, const VkRenderPassCreateInfo *info, const VkAllocationCallbacks *alloc,
                              VkRenderPass *out) {
    GUEST(vkCreateRenderPass);
    // A disposable single color target can be entered in either attachment or
    // sampled layout. A DONT_CARE load has no previous contents to preserve.
    auto create = *info;
    VkAttachmentDescription color_target{};
    if (info->attachmentCount == 1 && info->subpassCount == 1 && !info->pNext &&
        info->pSubpasses[0].colorAttachmentCount == 1 && info->pSubpasses[0].pColorAttachments[0].attachment == 0 &&
        info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
        info->pAttachments[0].initialLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
        info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        color_target = info->pAttachments[0];
        color_target.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        create.pAttachments = &color_target;
    }
    const VkResult result = call(device, &create, alloc, out);
    if (result != VK_SUCCESS)
        return result;
    PassState state{};
    if (info->subpassCount == 1 && info->attachmentCount && !info->pNext) {
        state.restart = true;
        for (u32 i = 0; i < info->dependencyCount; i++)
            if (info->pDependencies[i].srcSubpass == 0 && info->pDependencies[i].dstSubpass == 0)
                state.restart = false;
        for (u32 i = 0; i < info->attachmentCount; i++) {
            const auto &a = info->pAttachments[i];
            state.restart &=
                a.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD && a.storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
                a.initialLayout == a.finalLayout && a.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
                (a.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE) == (a.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD);
        }

        state.sampled_output = create.pAttachments == &color_target;
    }
    std::scoped_lock lock{g_record_mutex};
    g_passes[*out] = state;
    return result;
}
void VKAPI_CALL GuestDestroyPass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks *alloc) {
    GUEST(vkDestroyRenderPass);
    {
        std::scoped_lock lock{g_record_mutex};
        g_passes.erase(pass);
    }
    call(device, pass, alloc);
}
VkResult VKAPI_CALL GuestView(VkDevice d, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *alloc,
                              VkImageView *out) {
    GUEST(vkCreateImageView);
    auto result = call(d, info, alloc, out);
    if (result == VK_SUCCESS) {
        std::scoped_lock lock{g_sc_mutex, g_record_mutex};
        const auto& range = info->subresourceRange;
        if (range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && range.baseMipLevel == 0 &&
            range.baseArrayLayer == 0 && range.levelCount == 1 && range.layerCount == 1) {
            g_color_views[*out] = info->image;
        }
        for (auto &[handle, sc] : g_swapchains)
            if (std::find(sc->images.begin(), sc->images.end(), info->image) != sc->images.end())
                g_display_views[*out] = info->image;
    }
    return result;
}
void VKAPI_CALL GuestDestroyView(VkDevice d, VkImageView view, const VkAllocationCallbacks *alloc) {
    GUEST(vkDestroyImageView);
    {
        std::scoped_lock lock{g_record_mutex};
        g_color_views.erase(view);
        g_display_views.erase(view);
    }
    call(d, view, alloc);
}
VkResult VKAPI_CALL GuestBuffer(VkDevice d, const VkFramebufferCreateInfo *info, const VkAllocationCallbacks *alloc,
                                VkFramebuffer *out) {
    GUEST(vkCreateFramebuffer);
    auto result = call(d, info, alloc, out);
    if (result == VK_SUCCESS && info->attachmentCount == 1 && info->pAttachments &&
        !(info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)) {
        std::scoped_lock lock{g_record_mutex};
        const auto view = g_color_views.find(info->pAttachments[0]);
        if (view != g_color_views.end())
            g_color_buffers[*out] = view->second;
        auto it = g_display_views.find(info->pAttachments[0]);
        if (it != g_display_views.end())
            g_display_buffers[*out] = it->second;
    }
    return result;
}
void VKAPI_CALL GuestDestroyBuffer(VkDevice d, VkFramebuffer fb, const VkAllocationCallbacks *alloc) {
    GUEST(vkDestroyFramebuffer);
    {
        std::scoped_lock lock{g_record_mutex};
        g_color_buffers.erase(fb);
        g_display_buffers.erase(fb);
    }
    call(d, fb, alloc);
}
VkResult VKAPI_CALL GuestBegin(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    GUEST(vkBeginCommandBuffer);
    auto result = call(cmd, info);
    if (result == VK_SUCCESS) {
        std::scoped_lock lock{g_record_mutex};
        g_recordings.erase(cmd);
    }
    return result;
}
void DisplayBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                 nullptr,
                                 VK_ACCESS_MEMORY_WRITE_BIT,
                                 VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                 from,
                                 to,
                                 VK_QUEUE_FAMILY_IGNORED,
                                 VK_QUEUE_FAMILY_IGNORED,
                                 image,
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    g_host.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                              nullptr, 0, nullptr, 1, &barrier);
}
void VKAPI_CALL GuestBeginPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo *info, VkSubpassContents contents) {
    GUEST(vkCmdBeginRenderPass);
    {
        std::scoped_lock lock{g_record_mutex};
        auto &rec = g_recordings[cmd];
        const auto pass = g_passes.find(info->renderPass);
        if (pass != g_passes.end()) {
            if (pass->second.restart && !info->pNext && contents == VK_SUBPASS_CONTENTS_INLINE) {
                rec.resume = *info;
                rec.resume.clearValueCount = 0;
                rec.resume.pClearValues = nullptr;
            }
            const auto color = g_color_buffers.find(info->framebuffer);
            if (color != g_color_buffers.end()) {
                rec.sampled[color->second] = pass->second.sampled_output;
            }
            const auto target = g_display_buffers.find(info->framebuffer);
            if (target != g_display_buffers.end()) {
                rec.sampled[target->second] = false;
                rec.written = target->second;
                rec.extent = (info->renderArea.offset.x == 0 && info->renderArea.offset.y == 0)
                                 ? info->renderArea.extent
                                 : VkExtent2D{};
                if (pass->second.sampled_output)
                    rec.display = rec.written;
            }
        }
    }

    call(cmd, info, contents);
}
void VKAPI_CALL GuestEndPass(VkCommandBuffer cmd) {
    GUEST(vkCmdEndRenderPass);
    call(cmd);
    VkImage image{};
    {
        std::scoped_lock lock{g_record_mutex};
        auto &rec = g_recordings[cmd];
        rec.resume = {};
        image = rec.display;
        rec.display = {};
    }
    if (image)
        DisplayBarrier(cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}
void VKAPI_CALL GuestCopy(VkCommandBuffer cmd, VkImage src, VkImageLayout sl, VkImage dst, VkImageLayout dl, u32 count,
                          const VkImageCopy *regions) {
    GUEST(vkCmdCopyImage);
    OutsidePass outside(cmd);
    call(cmd, src, sl, dst, dl, count, regions);
}
void VKAPI_CALL GuestReset(VkCommandBuffer cmd, VkQueryPool pool, u32 first, u32 count) {
    GUEST(vkCmdResetQueryPool);
    OutsidePass outside(cmd);
    call(cmd, pool, first, count);
}
// The guest may flush byte-granular ranges. Expand only inside the map the
// host actually returned. VK_WHOLE_SIZE denotes the end of the mapping.
struct MappedSpan {
    VkDeviceSize first, size;
};
std::unordered_map<VkDeviceMemory, MappedSpan> g_spans;
VkResult VKAPI_CALL GuestMap(VkDevice d, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                             VkMemoryMapFlags flags, void **data) {
    GUEST(vkMapMemory);
    const auto status = call(d, memory, offset, size, flags, data);
    if (status == VK_SUCCESS) {
        std::scoped_lock lock{g_record_mutex};
        g_spans[memory] = {offset, size};
    }
    return status;
}
void VKAPI_CALL GuestUnmap(VkDevice d, VkDeviceMemory memory) {
    GUEST(vkUnmapMemory);
    {
        std::scoped_lock lock{g_record_mutex};
        g_spans.erase(memory);
    }
    call(d, memory);
}
VkResult VKAPI_CALL GuestFlush(VkDevice d, u32 count, const VkMappedMemoryRange *ranges) {
    GUEST(vkFlushMappedMemoryRanges);
    static const VkDeviceSize atom = [] {
        VkPhysicalDeviceProperties props{};
        auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            g_host.gipa(g_host.instance, "vkGetPhysicalDeviceProperties"));
        get(g_host.physical, &props);
        return props.limits.nonCoherentAtomSize;
    }();
    std::vector<VkMappedMemoryRange> aligned;
    for (u32 i = 0; i < count; ++i) {
        const auto &r = ranges[i];
        if (r.size == VK_WHOLE_SIZE || !r.size || !(r.size % atom))
            continue;
        std::scoped_lock lock{g_record_mutex};
        const auto span = g_spans.find(r.memory);
        if (span == g_spans.end() || r.offset < span->second.first || r.offset % atom)
            continue;
        const auto skip = r.offset - span->second.first;
        if (skip >= span->second.size || r.size > span->second.size - skip)
            continue;
        const auto pad = atom - r.size % atom;
        if (aligned.empty())
            aligned.assign(ranges, ranges + count);
        aligned[i].size = span->second.size - skip - r.size < pad ? VK_WHOLE_SIZE : r.size + pad;
    }
    return call(d, count, aligned.empty() ? ranges : aligned.data());
}

void VKAPI_CALL GuestDestroyModule(VkDevice d, VkShaderModule shader, const VkAllocationCallbacks *alloc) {
    GUEST(vkDestroyShaderModule);
    {
        std::scoped_lock lock{dual_mu};
        dual_code.erase(shader);
    }
    call(d, shader, alloc);
}
#undef GUEST

void *Resolve(std::string_view name) {
    if (name == "vkDestroyShaderModule")
        return reinterpret_cast<void *>(&GuestDestroyModule);
    if (name == "vkCreateRenderPass")
        return reinterpret_cast<void *>(&GuestPass);
    if (name == "vkDestroyRenderPass")
        return reinterpret_cast<void *>(&GuestDestroyPass);
    if (name == "vkCreateImageView")
        return reinterpret_cast<void *>(&GuestView);
    if (name == "vkDestroyImageView")
        return reinterpret_cast<void *>(&GuestDestroyView);
    if (name == "vkCreateFramebuffer")
        return reinterpret_cast<void *>(&GuestBuffer);
    if (name == "vkDestroyFramebuffer")
        return reinterpret_cast<void *>(&GuestDestroyBuffer);
    if (name == "vkBeginCommandBuffer")
        return reinterpret_cast<void *>(&GuestBegin);
    if (name == "vkCmdBeginRenderPass")
        return reinterpret_cast<void *>(&GuestBeginPass);
    if (name == "vkCmdEndRenderPass")
        return reinterpret_cast<void *>(&GuestEndPass);
    if (name == "vkCmdCopyImage")
        return reinterpret_cast<void *>(&GuestCopy);
    if (name == "vkCmdResetQueryPool")
        return reinterpret_cast<void *>(&GuestReset);
    if (name == "vkMapMemory")
        return reinterpret_cast<void *>(&GuestMap);
    if (name == "vkUnmapMemory")
        return reinterpret_cast<void *>(&GuestUnmap);
    if (name == "vkFlushMappedMemoryRanges")
        return reinterpret_cast<void *>(&GuestFlush);
    return ResolveRaw(name);
}

void LoadHostFunctions() {
    g_host.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(g_host.gipa(g_host.instance, "vkGetDeviceProcAddr"));
    g_host.EnumerateInstanceVersion =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(g_host.gipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    Load(g_host.QueueSubmit, "vkQueueSubmit");
    Load(g_host.QueueSubmit2, "vkQueueSubmit2");
    Load(g_host.QueueBindSparse, "vkQueueBindSparse");
    Load(g_host.WaitForFences, "vkWaitForFences");
    Load(g_host.WaitSemaphores, "vkWaitSemaphores");
    Load(g_host.CreateFence, "vkCreateFence");
    Load(g_host.DestroyFence, "vkDestroyFence");
    Load(g_host.CreateImage, "vkCreateImage");
    Load(g_host.DestroyImage, "vkDestroyImage");
    Load(g_host.GetImageMemoryRequirements, "vkGetImageMemoryRequirements");
    Load(g_host.AllocateMemory, "vkAllocateMemory");
    Load(g_host.FreeMemory, "vkFreeMemory");
    Load(g_host.BindImageMemory, "vkBindImageMemory");
    Load(g_host.CreateCommandPool, "vkCreateCommandPool");
    Load(g_host.DestroyCommandPool, "vkDestroyCommandPool");
    Load(g_host.AllocateCommandBuffers, "vkAllocateCommandBuffers");
    Load(g_host.BeginCommandBuffer, "vkBeginCommandBuffer");
    Load(g_host.EndCommandBuffer, "vkEndCommandBuffer");
    Load(g_host.CmdPipelineBarrier, "vkCmdPipelineBarrier");
    Load(g_host.GetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
    Load(g_host.GetDeviceQueue, "vkGetDeviceQueue");
    Load(g_cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    Load(g_cmd_wait_events, "vkCmdWaitEvents");
    Load(g_create_shader_module, "vkCreateShaderModule");
    Load(g_create_graphics_pipelines, "vkCreateGraphicsPipelines");
    Load(g_create_compute_pipelines, "vkCreateComputePipelines");
#if NXN1X_DIAGNOSTICS
    DiagLoad();
#endif
}

void ListDeviceExtensions(const Device& device) {
    g_host.device_extensions.clear();
    bool swapchain = false;
    for (const std::string& name : device.GetLoadedExtensions()) {
        g_host.device_extensions.push_back(Extension(name.c_str(), 1));
        swapchain = swapchain || name == VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    }
    if (!swapchain) {
        g_host.device_extensions.push_back(Extension(VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70));
    }
}

// Sets every driver entry the gate took over to its host function
void SetEntries() {
    std::string missing;
    size_t missing_count = 0;
    const size_t count = Layer::GateExtraCount();
    for (size_t i = 0; i < count; ++i) {
        const std::string name = Layer::GateExtraName(i);
        void* fn = Resolve(name);
        if (fn == nullptr) {
            fn = reinterpret_cast<void*>(&Missing);
            missing += fmt::format("{}{}", missing.empty() ? "" : ", ", name);
            ++missing_count;
        }
        Layer::GateExtraSetFn(i, fn);
    }
    LOG_INFO(Render_Vulkan,
             "nx2vk: Switch 2 Vulkan bypass on NXN1X's device (queue family {}): {} driver functions, {} taken here, {} without a host function",
             g_host.family, count, Specials.size(), missing_count);
    if (!missing.empty()) {
        LOG_WARNING(Render_Vulkan, "nx2vk: no host function (a call returns VK_ERROR_EXTENSION_NOT_PRESENT): {}", missing);
    }
}

bool EnsureReady() {
    if (g_ready.load(std::memory_order_acquire)) {
        return true;
    }
    std::scoped_lock lock{g_ready_mutex};
    if (g_ready.load(std::memory_order_relaxed)) {
        return true;
    }
    const Device* const device = NvnBridge::GetDevice();
    Scheduler* const scheduler = NvnBridge::GetScheduler();
    g_host.instance = NvnBridge::GetInstance();
    g_host.gipa = NvnBridge::GetInstanceProcAddr();
    if (device == nullptr || scheduler == nullptr || g_host.instance == VK_NULL_HANDLE || g_host.gipa == nullptr) {
        LOG_ERROR(Render_Vulkan, "nx2vk: the game called Vulkan before NXN1X's device was handed over");
        return false;
    }
    g_host.physical = device->GetPhysical();
    g_host.device = *device->GetLogical();
    g_host.family = device->GetGraphicsFamily();
    g_host.queue_mutex = &scheduler->submit_mutex;
    g_host.enabled = device->GetEnabledFeatures2().features;
    LoadHostFunctions();
    g_host.GetDeviceQueue(g_host.device, g_host.family, 0, &g_host.queue);
    ListDeviceExtensions(*device);
    Layer::SetExternalOutputDone(&OnOutputDone);
    SetEntries();
    g_ready.store(true, std::memory_order_release);
    return true;
}

void* ProcAddr(const char* name) {
    if (name == nullptr || !EnsureReady()) {
        return nullptr;
    }
    void* const fn = Resolve(name);
    if (fn == nullptr) {
        return nullptr;
    }
    const size_t index = Layer::GateExtraIndex(name, IsSlow(name));
    if (index >= Layer::GateExtraMax) {
        LOG_ERROR(Render_Vulkan, "nx2vk: no gate entry left for {}", name);
        return nullptr;
    }
    Layer::GateExtraSetFn(index, fn);
    return Layer::GateExtraEntry(index);
}

} // Anonymous namespace

bool IsSlow(std::string_view name) {
    return std::find(SlowNames.begin(), SlowNames.end(), name) != SlowNames.end();
}

void ReportDeviceLost() {
#if NXN1X_DIAGNOSTICS
    DiagReportLost();
#endif
}

void Shutdown() {
    std::scoped_lock ready_lock{g_ready_mutex};
    if (!g_ready.exchange(false)) {
        return;
    }
    // Caller has drained the guest gate, compositor and device. The device and
    // its dispatch table still belong to the renderer until this returns.
    std::scoped_lock lock{children_mutex, g_sc_mutex, g_record_mutex, dual_mu};
    ReleaseChildren<VkCommandPool>("vkDestroyCommandPool");
    ReleaseChildren<VkDescriptorPool>("vkDestroyDescriptorPool");
    ReleaseChildren<VkFramebuffer>("vkDestroyFramebuffer");
    ReleaseChildren<VkPipeline>("vkDestroyPipeline");
    ReleaseChildren<VkPipelineCache>("vkDestroyPipelineCache");
    ReleaseChildren<VkPipelineLayout>("vkDestroyPipelineLayout");
    ReleaseChildren<VkDescriptorUpdateTemplate>("vkDestroyDescriptorUpdateTemplate");
    ReleaseChildren<VkDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    ReleaseChildren<VkShaderModule>("vkDestroyShaderModule");
    ReleaseChildren<VkRenderPass>("vkDestroyRenderPass");
    ReleaseChildren<VkBufferView>("vkDestroyBufferView");
    ReleaseChildren<VkImageView>("vkDestroyImageView");
    ReleaseChildren<VkSampler>("vkDestroySampler");
    ReleaseChildren<VkSamplerYcbcrConversion>("vkDestroySamplerYcbcrConversion");
    ReleaseChildren<VkBuffer>("vkDestroyBuffer");
    ReleaseChildren<VkImage>("vkDestroyImage");
    ReleaseChildren<VkDeviceMemory>("vkFreeMemory");
    ReleaseChildren<VkQueryPool>("vkDestroyQueryPool");
    ReleaseChildren<VkEvent>("vkDestroyEvent");
    ReleaseChildren<VkSemaphore>("vkDestroySemaphore");
    ReleaseChildren<VkFence>("vkDestroyFence");
    ReleaseChildren<VkPrivateDataSlot>("vkDestroyPrivateDataSlot");
    g_tickets.clear();
    for (auto& [id, sc] : g_swapchains) {
        FreeSwapchain(*sc);
    }
    g_swapchains.clear();
    g_color_buffers.clear();
    g_color_views.clear();
    g_sampled.clear();
    g_display_views.clear();
    g_display_buffers.clear();
    g_display_extents.clear();
    g_passes.clear();
    g_recordings.clear();
    g_spans.clear();
    dual_code.clear();
}

void Prepare() {
    if (Layer::GateExtraCount() == 0) {
        return;
    }
    if (!EnsureReady()) {
        LOG_ERROR(Render_Vulkan, "nx2vk: the gate took over a Vulkan driver, but the bypass could not be set up on NXN1X's device");
    }
}

} // namespace Vulkan::Nx2VkBypass
