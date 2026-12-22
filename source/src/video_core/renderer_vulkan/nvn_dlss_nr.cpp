// SPDX-License-Identifier: GPL-3.0-or-later
#include "video_core/renderer_vulkan/nvn_dlss_nr.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>

#include "core/nvn/nvn_layer.h"
#include "common/dlss_fg_setting.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/dlss_nr_status.h"
#include "video_core/renderer_vulkan/ngx_core_loader.h"
#include "video_core/renderer_vulkan/nvn_bridge_device.h"
#include "video_core/renderer_vulkan/nvn_streamline.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::NvnDlssNr {
namespace {

constexpr u32 kFallbackDim = 64;
constexpr size_t kSnapshotRingSize = 16;
constexpr u64 kRetireMinSealLead = 4;

struct OwnedImage {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkImageAspectFlags view_aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    VkImageAspectFlags full_aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    u32 width{};
    u32 height{};
    bool read_write{};
    bool fresh{true};

    [[nodiscard]] NVSDK_NGX_Resource_VK ToNgx() const {
        return MakeNgxImageViewResourceVk(view, image, {view_aspect, 0, 1, 0, 1}, format, width,
                                          height, read_write);
    }
};

struct RetiredImage {
    OwnedImage img;
    u64 retire_seal_seq{};
    u64 min_gpu_tick{};
};

struct SnapshotSlot {
    OwnedImage depth;
    OwnedImage motion;
    u32 width{};
    u32 height{};
    u32 motion_width{};
    u32 motion_height{};
    float mv_scale_x{1.0f};
    float mv_scale_y{1.0f};
    bool reset{};
    bool depth_inverted{};
    bool valid{};
    bool in_replay{};
    u64 ticket{};
    u64 compositor_gpu_tick{};
};

struct CreateTaskState {
    NVSDK_NGX_Result result{NVSDK_NGX_Result_Success};
    NVSDK_NGX_Handle* handle{};
};

struct EngineState {
    std::atomic<int> has_dll_cache{-1}; // -1 unprobed, 0 absent/non-ARM64, 1 valid ARM64 DLL
    std::atomic<const Device*> owner_device{};
    std::atomic<MasterSemaphore*> owner_semaphore{};

    std::mutex snap_mutex;
    std::array<SnapshotSlot, kSnapshotRingSize> ring{};
    std::vector<RetiredImage> retired;
    u32 write_cursor{};
    int pending_slot{-1};
    u64 seal_seq{};

    NVSDK_NGX_Parameter* ngx_params{};
    NVSDK_NGX_Handle* ngx_handle{};
    bool capability_checked{};
    bool capability_available{};
    u32 feature_width{};
    u32 feature_height{};
    int feature_preset{-1};
    u32 failed_width{};
    u32 failed_height{};
    int failed_preset{-1};

    OwnedImage work_in;
    OwnedImage out_color;
    OwnedImage fallback_depth;
    OwnedImage fallback_mv;
    bool fallback_cleared{};

    std::atomic<bool> force_reset{true};
    u64 last_eval_ticket{};
    bool prev_used_3d{};
    u32 prev_style{~0u};
};

EngineState g_nr;

bool ProbeArm64RuntimeDllDisk() {
#if defined(_WIN32) && defined(ARCHITECTURE_arm64)
    const auto dll_path = Common::FS::GetExeDirectory() / L"streamline" / L"nvngx_dlssnr.dll";
    std::error_code ec;
    if (!std::filesystem::exists(dll_path, ec)) {
        return false;
    }
    std::ifstream pe{dll_path, std::ios::binary};
    if (!pe) {
        return false;
    }
    u16 mz = 0;
    pe.read(reinterpret_cast<char*>(&mz), sizeof(mz));
    if (mz != 0x5A4Du) {
        return false;
    }
    u32 pe_offset = 0;
    pe.seekg(0x3C);
    pe.read(reinterpret_cast<char*>(&pe_offset), sizeof(pe_offset));
    if (!pe || pe_offset < 0x40 || pe_offset > 0x100000) {
        return false;
    }
    u32 pe_sig = 0;
    u16 machine = 0;
    pe.seekg(pe_offset);
    pe.read(reinterpret_cast<char*>(&pe_sig), sizeof(pe_sig));
    pe.read(reinterpret_cast<char*>(&machine), sizeof(machine));
    return static_cast<bool>(pe) && pe_sig == 0x00004550u && machine == 0xAA64u;
#else
    return false;
#endif
}

bool IsDepthFormat(VkFormat fmt, VkImageAspectFlags& full_aspect) {
    switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
        full_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return true;
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        full_aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        return true;
    default:
        full_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        return false;
    }
}

bool IsDirectNgxColorFormat(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_UNORM ||
           fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_R16G16B16A16_SFLOAT;
}

u32 FindDeviceLocalMemory(const Device& device, u32 type_bits) {
    VkPhysicalDeviceMemoryProperties mp{};
    device.GetDispatchLoader().vkGetPhysicalDeviceMemoryProperties(device.GetPhysical(), &mp);
    for (u32 i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool CreateOwnedImage(const Device& device, u32 width, u32 height, VkFormat format,
                      VkImageUsageFlags usage, VkImageAspectFlags view_aspect,
                      VkImageAspectFlags full_aspect, bool read_write, OwnedImage& out) {
    out = {};
    const auto& dld = device.GetDispatchLoader();
    const VkDevice dev = *device.GetLogical();
    VkImageCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (dld.vkCreateImage(dev, &ci, nullptr, &out.image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    dld.vkGetImageMemoryRequirements(dev, out.image, &req);
    const u32 mem_idx = FindDeviceLocalMemory(device, req.memoryTypeBits);
    VkMemoryAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = nullptr,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (mem_idx == UINT32_MAX ||
        dld.vkAllocateMemory(dev, &ai, nullptr, &out.memory) != VK_SUCCESS) {
        dld.vkDestroyImage(dev, out.image, nullptr);
        out = {};
        return false;
    }
    if (dld.vkBindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS) {
        dld.vkDestroyImage(dev, out.image, nullptr);
        dld.vkFreeMemory(dev, out.memory, nullptr);
        out = {};
        return false;
    }
    VkImageViewCreateInfo vi{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                       VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        .subresourceRange = {view_aspect, 0, 1, 0, 1},
    };
    if (dld.vkCreateImageView(dev, &vi, nullptr, &out.view) != VK_SUCCESS) {
        dld.vkDestroyImage(dev, out.image, nullptr);
        dld.vkFreeMemory(dev, out.memory, nullptr);
        out = {};
        return false;
    }
    out.format = format;
    out.view_aspect = view_aspect;
    out.full_aspect = full_aspect;
    out.width = width;
    out.height = height;
    out.read_write = read_write;
    out.fresh = true;
    return true;
}

void DestroyOwnedImage(const Device& device, OwnedImage& img) {
    const auto& dld = device.GetDispatchLoader();
    const VkDevice dev = *device.GetLogical();
    if (img.view) {
        dld.vkDestroyImageView(dev, img.view, nullptr);
    }
    if (img.image) {
        dld.vkDestroyImage(dev, img.image, nullptr);
    }
    if (img.memory) {
        dld.vkFreeMemory(dev, img.memory, nullptr);
    }
    img = {};
}

void DestroyAllRetiredNowLocked(const Device& device) {
    for (RetiredImage& entry : g_nr.retired) {
        DestroyOwnedImage(device, entry.img);
    }
    g_nr.retired.clear();
}

void ReapCompletedRetiredLocked(const Device& device, Scheduler& scheduler) {
    if (g_nr.retired.empty()) {
        return;
    }
    MasterSemaphore& sem = scheduler.GetMasterSemaphore();
    const u64 cur_tick = scheduler.CurrentTick();
    const u64 cur_seal = g_nr.seal_seq;
    size_t keep = 0;
    for (size_t i = 0; i < g_nr.retired.size(); ++i) {
        RetiredImage& entry = g_nr.retired[i];
        if (entry.min_gpu_tick == 0 && cur_seal >= entry.retire_seal_seq + kRetireMinSealLead) {
            entry.min_gpu_tick = cur_tick;
        }
        if (entry.min_gpu_tick != 0 && sem.IsFree(entry.min_gpu_tick)) {
            DestroyOwnedImage(device, entry.img);
        } else {
            if (keep != i) {
                g_nr.retired[keep] = entry;
            }
            ++keep;
        }
    }
    g_nr.retired.resize(keep);
}

void RecordCopyToSnapshot(const vk::DeviceDispatch& dld, VkCommandBuffer cmd,
                          const nvn_fg_image& src, u32 width, u32 height, OwnedImage& dst) {
    const VkImage src_img = static_cast<VkImage>(src.image);
    const VkImageLayout orig_layout = src.layout != 0
                                          ? static_cast<VkImageLayout>(src.layout)
                                          : VK_IMAGE_LAYOUT_GENERAL;
    const bool keep_src_layout = orig_layout == VK_IMAGE_LAYOUT_GENERAL ||
                                 orig_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout copy_src_layout =
        keep_src_layout ? orig_layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    std::array<VkImageMemoryBarrier, 2> before{{
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = orig_layout,
            .newLayout = copy_src_layout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = src_img,
            .subresourceRange = {dst.full_aspect, 0, 1, 0, 1},
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = dst.fresh ? VkAccessFlags{0} : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT},
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = dst.fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dst.image,
            .subresourceRange = {dst.full_aspect, 0, 1, 0, 1},
        },
    }};
    dld.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<u32>(before.size()), before.data());

    const VkImageCopy region{
        .srcSubresource = {dst.full_aspect, 0, 0, 1},
        .srcOffset = {static_cast<s32>(src.x), static_cast<s32>(src.y), 0},
        .dstSubresource = {dst.full_aspect, 0, 0, 1},
        .dstOffset = {0, 0, 0},
        .extent = {width, height, 1},
    };
    dld.vkCmdCopyImage(cmd, src_img, copy_src_layout, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                       &region);

    std::vector<VkImageMemoryBarrier> after;
    after.reserve(2);
    after.push_back(VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = dst.image,
        .subresourceRange = {dst.full_aspect, 0, 1, 0, 1},
    });
    if (!keep_src_layout) {
        after.push_back(VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .oldLayout = copy_src_layout,
            .newLayout = orig_layout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = src_img,
            .subresourceRange = {dst.full_aspect, 0, 1, 0, 1},
        });
    }
    dld.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<u32>(after.size()), after.data());
    dst.fresh = false;
}

} // namespace

bool RefreshRuntimeDllCache() {
    const bool ok = ProbeArm64RuntimeDllDisk();
    g_nr.has_dll_cache.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

bool HasArm64RuntimeDll() {
    const int cached = g_nr.has_dll_cache.load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached != 0;
    }
    return RefreshRuntimeDllCache();
}

bool Want3DInputs() {
    return Settings::dlss_nr.GetValue() && Settings::dlss_nr_input_mode.GetValue() != 2 &&
           HasArm64RuntimeDll();
}

void ResetHistory() {
    g_nr.force_reset.store(true, std::memory_order_relaxed);
}

bool RecordInputsSnapshot(void* cmd_ptr, const nvn_fg_image* depth, const nvn_fg_image* motion,
                          u32 width, u32 height, u32 motion_width, u32 motion_height,
                          const float scale[2], bool reset,
                          bool depth_inverted) {
    if (!Want3DInputs() || !cmd_ptr || !depth || !motion || !depth->image || !motion->image ||
        !width || !height || !motion_width || !motion_height || !scale || !std::isfinite(scale[0]) ||
        !std::isfinite(scale[1])) {
        return false;
    }
    if ((depth->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 ||
        (motion->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 ||
        static_cast<u64>(depth->x) + width > depth->width ||
        static_cast<u64>(depth->y) + height > depth->height ||
        static_cast<u64>(motion->x) + motion_width > motion->width ||
        static_cast<u64>(motion->y) + motion_height > motion->height) {
        return false;
    }
    const Device* device = NvnBridge::GetDevice();
    if (!device) {
        return false;
    }

    std::scoped_lock lock{g_nr.snap_mutex};
    g_nr.owner_device.store(device, std::memory_order_release);
    MasterSemaphore* const sem = g_nr.owner_semaphore.load(std::memory_order_acquire);

    // Select a ring slot that is neither recording in the current replay frame nor still in-flight
    // on VulkanWorker's MasterSemaphore timeline.
    int chosen = -1;
    for (size_t probe = 0; probe < kSnapshotRingSize; ++probe) {
        const u32 idx = (g_nr.write_cursor + static_cast<u32>(probe)) % kSnapshotRingSize;
        const SnapshotSlot& candidate = g_nr.ring[idx];
        if (candidate.in_replay && static_cast<int>(idx) != g_nr.pending_slot) {
            continue;
        }
        if (candidate.compositor_gpu_tick != 0 && (!sem || !sem->IsFree(candidate.compositor_gpu_tick))) {
            continue;
        }
        chosen = static_cast<int>(idx);
        g_nr.write_cursor = (idx + 1u) % kSnapshotRingSize;
        break;
    }
    if (chosen < 0) {
        return false;
    }
    if (g_nr.pending_slot >= 0 && g_nr.pending_slot != chosen) {
        g_nr.ring[static_cast<size_t>(g_nr.pending_slot)].in_replay = false;
        g_nr.ring[static_cast<size_t>(g_nr.pending_slot)].valid = false;
    }

    SnapshotSlot& slot = g_nr.ring[static_cast<size_t>(chosen)];
    const auto depth_fmt = static_cast<VkFormat>(depth->format);
    const auto motion_fmt = static_cast<VkFormat>(motion->format);
    VkImageAspectFlags depth_full_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    const bool depth_is_ds = IsDepthFormat(depth_fmt, depth_full_aspect);
    const VkImageAspectFlags depth_view_aspect =
        depth_is_ds ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageUsageFlags depth_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        (depth_is_ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0u);
    constexpr VkImageUsageFlags motion_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    // Grow-only capacity per slot prevents churn on dynamic-resolution titles (TotK / OoT S2).
    const u32 req_depth_w = slot.depth.format == depth_fmt ? std::max(slot.depth.width, width) : width;
    const u32 req_depth_h = slot.depth.format == depth_fmt ? std::max(slot.depth.height, height) : height;
    if (slot.depth.image &&
        (slot.depth.format != depth_fmt || width > slot.depth.width || height > slot.depth.height)) {
        g_nr.retired.push_back({slot.depth, g_nr.seal_seq, 0});
        slot.depth = {};
    }
    const u32 req_mv_w = slot.motion.format == motion_fmt ? std::max(slot.motion.width, motion_width) : motion_width;
    const u32 req_mv_h = slot.motion.format == motion_fmt ? std::max(slot.motion.height, motion_height) : motion_height;
    if (slot.motion.image &&
        (slot.motion.format != motion_fmt || motion_width > slot.motion.width || motion_height > slot.motion.height)) {
        g_nr.retired.push_back({slot.motion, g_nr.seal_seq, 0});
        slot.motion = {};
    }
    if (!slot.depth.image &&
        !CreateOwnedImage(*device, req_depth_w, req_depth_h, depth_fmt, depth_usage,
                          depth_view_aspect, depth_full_aspect, false, slot.depth)) {
        slot.valid = false;
        return false;
    }
    if (!slot.motion.image &&
        !CreateOwnedImage(*device, req_mv_w, req_mv_h, motion_fmt, motion_usage,
                          VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, false,
                          slot.motion)) {
        slot.valid = false;
        return false;
    }

    const auto cmd = static_cast<VkCommandBuffer>(cmd_ptr);
    const auto& dld = device->GetDispatchLoader();
    RecordCopyToSnapshot(dld, cmd, *depth, width, height, slot.depth);
    RecordCopyToSnapshot(dld, cmd, *motion, motion_width, motion_height, slot.motion);

    slot.width = width;
    slot.motion_width = motion_width;
    slot.height = height;
    slot.motion_height = motion_height;
    slot.mv_scale_x = scale[0] != 0.0f ? scale[0] : 1.0f;
    slot.mv_scale_y = scale[1] != 0.0f ? scale[1] : 1.0f;
    slot.reset = reset;
    slot.depth_inverted = depth_inverted;
    slot.valid = true;
    slot.in_replay = true;
    slot.ticket = 0;
    g_nr.pending_slot = chosen;
    return true;
}

void SealTicket(u64 ticket) {
    std::scoped_lock lock{g_nr.snap_mutex};
    ++g_nr.seal_seq;
    if (g_nr.pending_slot >= 0 &&
        static_cast<size_t>(g_nr.pending_slot) < g_nr.ring.size()) {
        SnapshotSlot& slot = g_nr.ring[static_cast<size_t>(g_nr.pending_slot)];
        slot.in_replay = false;
        if (slot.valid) {
            slot.ticket = ticket;
        }
    }
    g_nr.pending_slot = -1;
}

bool ProcessDisplayFrame(const Device& device, Scheduler& scheduler, VkImage src_image,
                         VkImage copy_image, VkImageView copy_view, u32 width, u32 height,
                         VkFormat format, bool copy_fresh, u64 ticket, VkImage& out_image,
                         VkImageView& out_view, u32& out_width, u32& out_height,
                         u64& source_tick) {
    source_tick = 0;
    namespace Status = VideoCommon::DlssNrStatus;
    g_nr.owner_device.store(&device, std::memory_order_release);
    g_nr.owner_semaphore.store(&scheduler.GetMasterSemaphore(), std::memory_order_release);
    {
        std::scoped_lock s_lock{g_nr.snap_mutex};
        ReapCompletedRetiredLocked(device, scheduler);
    }

    if (!Settings::dlss_nr.GetValue()) {
        Status::mode.store(Status::Off, std::memory_order_relaxed);
        g_nr.force_reset.store(true, std::memory_order_relaxed);
        return false;
    }
    if (!HasArm64RuntimeDll()) {
        Status::mode.store(Status::MissingDll, std::memory_order_relaxed);
        return false;
    }

    if (!g_nr.capability_checked) {
        std::scoped_lock ngx_lock{scheduler.submit_mutex, NvnStreamline::NgxMutex()};
        g_nr.capability_checked = true;
        NVSDK_NGX_Parameter* cap = nullptr;
        int avail = 0;
        if (NgxSucceeded(NgxCore::GetCapabilityParameters(&cap)) && cap) {
            void(NxNgxParamGetI(cap, "DLSSNR.Available", &avail));
            void(NgxCore::DestroyParameters(cap));
        }
        if (avail != 0 && NgxSucceeded(NgxCore::AllocateParameters(&g_nr.ngx_params)) &&
            g_nr.ngx_params != nullptr) {
            g_nr.capability_available = true;
        }
        LOG_INFO(Render_Vulkan, "DLSS 5 Neural Rendering capability: available={}",
                 g_nr.capability_available);
    }
    if (!g_nr.capability_available || !g_nr.ngx_params) {
        Status::mode.store(Status::MissingDll, std::memory_order_relaxed);
        return false;
    }

    const u32 input_mode = Settings::dlss_nr_input_mode.GetValue();
    SnapshotSlot snap_copy{};
    int matched_slot = -1;
    bool has_3d = false;
    if (input_mode != 2 && ticket != 0) {
        std::scoped_lock lock{g_nr.snap_mutex};
        for (size_t i = 0; i < g_nr.ring.size(); ++i) {
            const SnapshotSlot& candidate = g_nr.ring[i];
            if (candidate.valid && !candidate.in_replay && candidate.ticket == ticket &&
                candidate.depth.image && candidate.motion.image) {
                snap_copy = candidate;
                matched_slot = static_cast<int>(i);
                has_3d = true;
                break;
            }
        }
    }
    if (input_mode == 1 && !has_3d) {
        Status::mode.store(Status::Idle, std::memory_order_relaxed);
        g_nr.force_reset.store(true, std::memory_order_relaxed);
        return false;
    }

    const u32 scale_pct = std::clamp(Settings::dlss_nr_working_scale.GetValue(), 50u, 100u);
    const u32 eval_w =
        scale_pct == 100 ? width : std::max(64u, ((width * scale_pct + 50u) / 100u) & ~1u);
    const u32 eval_h =
        scale_pct == 100 ? height : std::max(64u, ((height * scale_pct + 50u) / 100u) & ~1u);
    const bool direct_in =
        eval_w == width && eval_h == height && IsDirectNgxColorFormat(format);
    const VkFormat eval_fmt =
        IsDirectNgxColorFormat(format)
            ? format
            : (format == VK_FORMAT_A2R10G10B10_UNORM_PACK32
                   ? VK_FORMAT_R16G16B16A16_SFLOAT
                   : VK_FORMAT_R8G8B8A8_UNORM);
    const int preset = static_cast<int>(std::min(Settings::dlss_nr_preset.GetValue(), 7u));

    if (g_nr.failed_width == eval_w && g_nr.failed_height == eval_h &&
        g_nr.failed_preset == preset) {
        Status::mode.store(Status::Idle, std::memory_order_relaxed);
        return false;
    }

    const bool need_feature = !g_nr.ngx_handle || g_nr.feature_width != eval_w ||
                              g_nr.feature_height != eval_h || g_nr.feature_preset != preset;
    const bool need_out = !g_nr.out_color.image || g_nr.out_color.width != eval_w ||
                          g_nr.out_color.height != eval_h || g_nr.out_color.format != eval_fmt;
    const bool need_work = !direct_in && (!g_nr.work_in.image || g_nr.work_in.width != eval_w ||
                                          g_nr.work_in.height != eval_h ||
                                          g_nr.work_in.format != eval_fmt);
    const bool need_fallback = !g_nr.fallback_depth.image || !g_nr.fallback_mv.image;

    if (need_feature || need_out || need_work || need_fallback) {
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Finish();
        {
            std::scoped_lock q_lock{scheduler.submit_mutex};
            void(device.GetLogical().WaitIdle());
        }
        {
            std::scoped_lock s_lock{g_nr.snap_mutex};
            ReapCompletedRetiredLocked(device, scheduler);
        }

        constexpr VkImageUsageFlags rw_usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        constexpr VkImageUsageFlags ro_usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        if (need_out) {
            DestroyOwnedImage(device, g_nr.out_color);
            if (!CreateOwnedImage(device, eval_w, eval_h, eval_fmt, rw_usage,
                                  VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true,
                                  g_nr.out_color)) {
                Status::mode.store(Status::Idle, std::memory_order_relaxed);
                return false;
            }
        }
        if (direct_in && g_nr.work_in.image) {
            DestroyOwnedImage(device, g_nr.work_in);
        } else if (need_work) {
            DestroyOwnedImage(device, g_nr.work_in);
            if (!CreateOwnedImage(device, eval_w, eval_h, eval_fmt, ro_usage,
                                  VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, false,
                                  g_nr.work_in)) {
                Status::mode.store(Status::Idle, std::memory_order_relaxed);
                return false;
            }
        }
        if (need_fallback) {
            DestroyOwnedImage(device, g_nr.fallback_depth);
            DestroyOwnedImage(device, g_nr.fallback_mv);
            if (!CreateOwnedImage(device, kFallbackDim, kFallbackDim, VK_FORMAT_R32_SFLOAT,
                                  ro_usage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                  false, g_nr.fallback_depth) ||
                !CreateOwnedImage(device, kFallbackDim, kFallbackDim, VK_FORMAT_R16G16_SFLOAT,
                                  ro_usage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                  false, g_nr.fallback_mv)) {
                Status::mode.store(Status::Idle, std::memory_order_relaxed);
                return false;
            }
            g_nr.fallback_cleared = false;
        }

        if (need_feature || !g_nr.fallback_cleared) {
            if (need_feature && g_nr.ngx_handle) {
                std::scoped_lock ngx_lock{scheduler.submit_mutex, NvnStreamline::NgxMutex()};
                void(NgxCore::ReleaseFeature(g_nr.ngx_handle));
                g_nr.ngx_handle = nullptr;
            }
            auto task = std::make_shared<CreateTaskState>();
            task->handle = g_nr.ngx_handle;
            const bool do_create = need_feature;
            const bool do_clear_fb = !g_nr.fallback_cleared;
            const VkDevice vk_dev = *device.GetLogical();
            const VkImage fb_d = g_nr.fallback_depth.image;
            const VkImage fb_m = g_nr.fallback_mv.image;
            NVSDK_NGX_Parameter* const create_params = g_nr.ngx_params;
            std::mutex* const submit_mtx = &scheduler.submit_mutex;

            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([task, submit_mtx, create_params, vk_dev, fb_d, fb_m, do_create,
                              do_clear_fb, eval_w, eval_h, preset](vk::CommandBuffer cmdbuf) {
                if (do_clear_fb) {
                    const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    const std::array<VkImageMemoryBarrier, 2> to_clr{{
                        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                         VK_QUEUE_FAMILY_IGNORED, fb_d, r},
                        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                         VK_QUEUE_FAMILY_IGNORED, fb_m, r},
                    }};
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, to_clr);
                    const VkClearColorValue zero{};
                    cmdbuf.ClearColorImage(fb_d, VK_IMAGE_LAYOUT_GENERAL, zero,
                                           std::array<VkImageSubresourceRange, 1>{r});
                    cmdbuf.ClearColorImage(fb_m, VK_IMAGE_LAYOUT_GENERAL, zero,
                                           std::array<VkImageSubresourceRange, 1>{r});
                    const std::array<VkImageMemoryBarrier, 2> to_read{{
                        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, fb_d, r},
                        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, fb_m, r},
                    }};
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, {}, {},
                                           to_read);
                }
                if (do_create) {
                    std::scoped_lock ngx_lock{*submit_mtx, NvnStreamline::NgxMutex()};
                    task->result = NgxCore::CreateDlssNrFeature(
                        vk_dev, *cmdbuf, create_params, eval_w, eval_h, preset, &task->handle);
                }
            });
            scheduler.InvalidateState();
            scheduler.Finish();

            if (do_clear_fb) {
                g_nr.fallback_cleared = true;
                g_nr.fallback_depth.fresh = false;
                g_nr.fallback_mv.fresh = false;
            }
            if (do_create) {
                if (!NgxSucceeded(task->result) || !task->handle) {
                    LOG_ERROR(Render_Vulkan,
                              "DLSS 5 CreateFeature1({}x{}, preset {}) failed: {:#x}", eval_w,
                              eval_h, preset, static_cast<u32>(task->result));
                    g_nr.failed_width = eval_w;
                    g_nr.failed_height = eval_h;
                    g_nr.failed_preset = preset;
                    Status::mode.store(Status::Idle, std::memory_order_relaxed);
                    return false;
                }
                g_nr.ngx_handle = task->handle;
                g_nr.feature_width = eval_w;
                g_nr.feature_height = eval_h;
                g_nr.feature_preset = preset;
                g_nr.force_reset.store(true, std::memory_order_relaxed);
                LOG_INFO(Render_Vulkan, "DLSS 5 Neural Rendering active: {}x{} (preset {})",
                         eval_w, eval_h, preset);
            }
        }
    }

    if (has_3d && matched_slot >= 0) {
        std::scoped_lock lock{g_nr.snap_mutex};
        if (static_cast<size_t>(matched_slot) < g_nr.ring.size() &&
            g_nr.ring[static_cast<size_t>(matched_slot)].ticket == ticket) {
            g_nr.ring[static_cast<size_t>(matched_slot)].compositor_gpu_tick =
                scheduler.CurrentTick();
        }
    }

    const u32 style = std::min(Settings::dlss_nr_model.GetValue(), 2u);
    const float intensity =
        std::clamp(static_cast<float>(Settings::dlss_nr_intensity.GetValue()) / 100.0f, 0.0f, 1.0f);
    const float structure_strength = std::clamp(
        static_cast<float>(Settings::dlss_nr_structure_strength.GetValue()) / 100.0f, 0.0f, 1.0f);
    const float tone_strength = std::clamp(
        static_cast<float>(Settings::dlss_nr_tone_strength.GetValue()) / 100.0f, 0.0f, 1.0f);
    const bool auto_mask = Settings::dlss_nr_auto_mask.GetValue();
    const float skin_strength = std::clamp(
        static_cast<float>(Settings::dlss_nr_skin_strength.GetValue()) / 100.0f, 0.0f, 1.0f);

    const bool discontinuous =
        g_nr.last_eval_ticket == 0 || (ticket != 0 && ticket > g_nr.last_eval_ticket + 4);
    const bool do_reset = g_nr.force_reset.exchange(false, std::memory_order_relaxed) ||
                          discontinuous || (has_3d != g_nr.prev_used_3d) ||
                          (style != g_nr.prev_style) || (has_3d && snap_copy.reset);
    g_nr.last_eval_ticket = ticket;
    g_nr.prev_used_3d = has_3d;
    g_nr.prev_style = style;

    const VkImage color_in_img = direct_in ? copy_image : g_nr.work_in.image;
    const NVSDK_NGX_Resource_VK depth_ngx =
        has_3d ? snap_copy.depth.ToNgx() : g_nr.fallback_depth.ToNgx();
    const NVSDK_NGX_Resource_VK mv_ngx =
        has_3d ? snap_copy.motion.ToNgx() : g_nr.fallback_mv.ToNgx();
    const u32 dm_w = has_3d ? snap_copy.width : kFallbackDim;
    const u32 dm_h = has_3d ? snap_copy.height : kFallbackDim;
    const u32 mv_w = has_3d ? snap_copy.motion_width : kFallbackDim;
    const u32 mv_h = has_3d ? snap_copy.motion_height : kFallbackDim;
    const float mv_sx = has_3d
                            ? snap_copy.mv_scale_x *
                                  (static_cast<float>(eval_w) / static_cast<float>(mv_w))
                            : 1.0f;
    const float mv_sy = has_3d
                            ? snap_copy.mv_scale_y *
                                  (static_cast<float>(eval_h) / static_cast<float>(mv_h))
                            : 1.0f;
    const int depth_inv = (has_3d && snap_copy.depth_inverted) ? 1 : 0;

    const OwnedImage out_desc = g_nr.out_color;
    const OwnedImage work_desc = g_nr.work_in;
    const bool out_was_fresh = g_nr.out_color.fresh;
    const bool work_was_fresh = g_nr.work_in.fresh;
    g_nr.out_color.fresh = false;
    if (!direct_in) {
        g_nr.work_in.fresh = false;
    }

    const VkImageView direct_view = direct_in ? copy_view : VK_NULL_HANDLE;
    NVSDK_NGX_Handle* const handle = g_nr.ngx_handle;
    NVSDK_NGX_Parameter* const params = g_nr.ngx_params;
    std::mutex* const submit_mtx = &scheduler.submit_mutex;
    const Device* const dev_ptr = &device;

    scheduler.RequestOutsideRenderPassOperationContext();
    const auto copy_source = [=](vk::CommandBuffer cmdbuf) {
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        // 1. Copy presented NVN image -> copy_image (preserves NvnDisplay release semantics)
        const std::array<VkImageMemoryBarrier, 2> copy_before{{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
             VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_image, color_range},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
             copy_fresh ? VkAccessFlags{0}
                        : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT},
             VK_ACCESS_TRANSFER_WRITE_BIT,
             copy_fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
             VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, copy_image,
             color_range},
        }};
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, {}, {}, copy_before);
        const VkImageCopy copy_region{
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffset = {0, 0, 0},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffset = {0, 0, 0},
            .extent = {width, height, 1},
        };
        cmdbuf.CopyImage(src_image, VK_IMAGE_LAYOUT_GENERAL, copy_image, VK_IMAGE_LAYOUT_GENERAL,
                         copy_region);

    };
    // Only the copy reads the guest image. The remaining work reads private
    // resources on the same queue and retains its own completion tick.
    const bool split_copy = Settings::CurrentProgramIsSwitch2() &&
                            Settings::dlss_frame_generation.GetValue() &&
                            !(ticket & Core::NvnLayer::ExternalTicketBit);
    if (split_copy) {
        scheduler.Record([=](vk::CommandBuffer cmdbuf) { copy_source(cmdbuf); });
        source_tick = scheduler.Flush();
    }
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (!split_copy) {
            copy_source(cmdbuf);
        }
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        // 2. Optional working-scale / format conversion blit into work_in
        if (!direct_in) {
            const std::array<VkImageMemoryBarrier, 2> blit_before{{
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 copy_image, color_range},
                {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                 work_was_fresh ? VkAccessFlags{0} : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT},
                 VK_ACCESS_TRANSFER_WRITE_BIT,
                 work_was_fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 work_desc.image, color_range},
            }};
            // The direct Vulkan display path reuses the image sampled by the
            // previous neural rendering evaluation. Transfer alone cannot
            // synchronize that shader read before overwriting work_in.
            const VkPipelineStageFlags previous =
                (ticket & Core::NvnLayer::ExternalTicketBit) && !work_was_fresh
                    ? VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    : VK_PIPELINE_STAGE_TRANSFER_BIT;
            cmdbuf.PipelineBarrier(previous,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT |
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                   0, {}, {}, blit_before);
            const VkImageBlit blit_region{
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .srcOffsets = {{0, 0, 0}, {static_cast<s32>(width), static_cast<s32>(height), 1}},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstOffsets = {{0, 0, 0}, {static_cast<s32>(eval_w), static_cast<s32>(eval_h), 1}},
            };
            dev_ptr->GetDispatchLoader().vkCmdBlitImage(
                *cmdbuf, copy_image, VK_IMAGE_LAYOUT_GENERAL, work_desc.image,
                VK_IMAGE_LAYOUT_GENERAL, 1, &blit_region, VK_FILTER_LINEAR);
        }

        // 3. Transition input color + output color for NGX compute evaluation (also FRAGMENT_SHADER_BIT
        //    so copy_image is safe to sample directly if DLSS 5 is toggled off while paused)
        const std::array<VkImageMemoryBarrier, 2> eval_before{{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
             VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             color_in_img, color_range},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
             out_was_fresh
                 ? VkAccessFlags{0}
                 : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT},
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                 VK_ACCESS_TRANSFER_WRITE_BIT,
             out_was_fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
             VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
             out_desc.image, color_range},
        }};
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, {}, {}, eval_before);

        NVSDK_NGX_Resource_VK in_color_ngx =
            direct_in ? MakeNgxImageViewResourceVk(direct_view, copy_image, color_range, eval_fmt,
                                                   eval_w, eval_h, false)
                      : work_desc.ToNgx();
        NVSDK_NGX_Resource_VK out_color_ngx = out_desc.ToNgx();
        NVSDK_NGX_Resource_VK d_ngx = depth_ngx;
        NVSDK_NGX_Resource_VK m_ngx = mv_ngx;

        NVSDK_NGX_VK_DLSSNR_Eval_Params ev{};
        ev.pInColor = &in_color_ngx;
        ev.pInOutput = &out_color_ngx;
        ev.pInDepth = &d_ngx;
        ev.pInMVec = &m_ngx;
        ev.pInControlMask = nullptr;
        ev.InLocalToneStrength = tone_strength;
        ev.InLocalStructureStrength = structure_strength;
        ev.InStyle = style;
        ev.InUseAutoMask = auto_mask ? 1 : 0;
        ev.InMaskBlendMode = NVSDK_NGX_DLSSNR_Mask_Blend_Mode_None;
        ev.InSkinStructureStrength = skin_strength;
        ev.InReset = do_reset ? 1 : 0;
        ev.InDepthInverted = depth_inv;
        ev.InEnabled = 1;
        ev.InUICorrection = 0;
        ev.InIntensity = intensity;
        ev.InMVecScaleX = mv_sx;
        ev.InMVecScaleY = mv_sy;
        ev.InColorSubrectSize = {eval_w, eval_h};
        ev.InOutputSubrectSize = {eval_w, eval_h};
        ev.InDepthSubrectSize = {dm_w, dm_h};
        ev.InMVecSubrectSize = {mv_w, mv_h};

        NVSDK_NGX_Result eval_res = NVSDK_NGX_Result_Fail;
        {
            std::scoped_lock ngx_lock{*submit_mtx, NvnStreamline::NgxMutex()};
            eval_res = NgxCore::EvaluateDlssNr(*cmdbuf, handle, params, ev);
        }

        if (!NgxSucceeded(eval_res)) {
            const VkImageCopy fallback_copy{
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .srcOffset = {0, 0, 0},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstOffset = {0, 0, 0},
                .extent = {eval_w, eval_h, 1},
            };
            cmdbuf.CopyImage(color_in_img, VK_IMAGE_LAYOUT_GENERAL, out_desc.image,
                             VK_IMAGE_LAYOUT_GENERAL, fallback_copy);
        }

        const VkImageMemoryBarrier eval_after{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = out_desc.image,
            .subresourceRange = color_range,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, eval_after);
    });
    scheduler.InvalidateState();

    Status::width.store(eval_w, std::memory_order_relaxed);
    Status::height.store(eval_h, std::memory_order_relaxed);
    Status::model.store(style, std::memory_order_relaxed);
    Status::mode.store(has_3d ? Status::Active3D : Status::ActiveFeeder,
                       std::memory_order_relaxed);

    out_image = g_nr.out_color.image;
    out_view = g_nr.out_color.view;
    out_width = eval_w;
    out_height = eval_h;
    return true;
}

void Shutdown() {
    {
        std::scoped_lock ngx_lock{NvnStreamline::NgxMutex()};
        if (g_nr.ngx_handle) {
            void(NgxCore::ReleaseFeature(g_nr.ngx_handle));
            g_nr.ngx_handle = nullptr;
        }
        if (g_nr.ngx_params) {
            void(NgxCore::DestroyParameters(g_nr.ngx_params));
            g_nr.ngx_params = nullptr;
        }
    }

    std::scoped_lock s_lock{g_nr.snap_mutex};
    g_nr.owner_semaphore.store(nullptr, std::memory_order_release);
    if (const Device* dev = g_nr.owner_device.exchange(nullptr, std::memory_order_acq_rel)) {
        DestroyAllRetiredNowLocked(*dev);
        for (SnapshotSlot& slot : g_nr.ring) {
            DestroyOwnedImage(*dev, slot.depth);
            DestroyOwnedImage(*dev, slot.motion);
            slot = {};
        }
        DestroyOwnedImage(*dev, g_nr.work_in);
        DestroyOwnedImage(*dev, g_nr.out_color);
        DestroyOwnedImage(*dev, g_nr.fallback_depth);
        DestroyOwnedImage(*dev, g_nr.fallback_mv);
    } else {
        g_nr.retired.clear();
        g_nr.ring = {};
        g_nr.work_in = {};
        g_nr.out_color = {};
        g_nr.fallback_depth = {};
        g_nr.fallback_mv = {};
    }
    g_nr.write_cursor = 0;
    g_nr.pending_slot = -1;
    g_nr.seal_seq = 0;
    g_nr.capability_checked = false;
    g_nr.capability_available = false;
    g_nr.feature_width = 0;
    g_nr.feature_height = 0;
    g_nr.feature_preset = -1;
    g_nr.failed_width = 0;
    g_nr.failed_height = 0;
    g_nr.failed_preset = -1;
    g_nr.fallback_cleared = false;
    g_nr.force_reset.store(true, std::memory_order_relaxed);
    g_nr.last_eval_ticket = 0;
    g_nr.prev_used_3d = false;
    g_nr.prev_style = ~0u;
    VideoCommon::DlssNrStatus::mode.store(VideoCommon::DlssNrStatus::Off,
                                          std::memory_order_relaxed);
}

} // namespace Vulkan::NvnDlssNr
