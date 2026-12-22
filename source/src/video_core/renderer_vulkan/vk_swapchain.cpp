// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <limits>
#include <thread>
#include <vector>

#ifdef __ANDROID__
#include <android/api-level.h>
#endif

#include "common/display_hdr.h"
#include "common/logging.h"
#include "common/nxn1x_go.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#if NXN1X_DIAGNOSTICS
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include "video_core/renderer_vulkan/vk_queue_lock_trace.h"
#endif
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "vulkan/vulkan_core.h"

namespace Vulkan {

namespace {
// s19 (with DM_VK_SLOWSUB=<ms>, the NVN host layer's slow-submission probe): a present that holds the graphics queue's lock
// (Scheduler::submit_mutex, which the NVN host's submissions take too) that long or longer is logged, with its own wait for the lock
void S19PresentNote(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1,
                    std::chrono::steady_clock::time_point t2) {
    static const double threshold_ms = [] {
        const char* const value = std::getenv("DM_VK_SLOWSUB");
        return value != nullptr ? std::atof(value) : 0.0;
    }();
    if (threshold_ms <= 0.0) {
        return;
    }
    const double wait_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double held_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    static std::atomic<u64> count{};
    static std::atomic<u64> slow{};
    const u64 n = ++count;
    if (held_ms >= threshold_ms) {
        const u64 k = ++slow;
        if (k <= 120 || k % 40 == 0) {
            LOG_INFO(Render_Vulkan, "s19: present {}: vkQueuePresentKHR held the queue lock {:.1f} ms (waited {:.1f} ms for it; {} of {} presents)",
                     n, held_ms, wait_ms, k, n);
        }
    } else if (n % 1200 == 0) {
        LOG_INFO(Render_Vulkan, "s19: {} presents, {} held the queue lock {:.0f} ms or longer", n, slow.load(), threshold_ms);
    }
}

#if NXN1X_DIAGNOSTICS
// NXN1X_SWAPCHAIN_WAIT=flush keeps the pre-b104 wait, which flushes a tick that is still being
// recorded, from the present thread (A/B run). Either way such acquires are logged.
bool SwapchainWaitFlushes() {
    static const bool flushes = [] {
        const char* const value = std::getenv("NXN1X_SWAPCHAIN_WAIT");
        return value != nullptr && std::string_view{value} == "flush";
    }();
    return flushes;
}
#endif

// Go mode (NPARK 12-03): the phone's capture (vk_nxn1x_go_capture.cpp) takes only RGBA8/BGRA8 frames, so an HDR10
// swapchain (A2B10G10R10, PQ) sent the phone nothing ("waiting for GamePad video", video 0). While the phone asks for
// video the swapchain is SDR; HDR comes back when it stops (NeedsHdrUpdate recreates it). NXN1X_GO_SDR=0: keep HDR
bool GoVideoWantsSdr() {
    static const bool on = [] {
        const char* const e = std::getenv("NXN1X_GO_SDR");
        return !(e && *e == '0');
    }();
    return on && Nxn1xGo::VideoDemand().enabled != 0;
}

bool WantsHdrSwapchain() {
    if (GoVideoWantsSdr()) {
        return false;
    }
    const auto mode = Settings::values.hdr_mode.GetValue();
    if (mode == Settings::HdrMode::Off) {
        return false;
    }
    if (mode == Settings::HdrMode::On) {
        return true;
    }
    const auto info = Common::DisplayHdrMonitor::Instance().Current();
    return info && info->hdr_enabled;
}

VkSurfaceFormatKHR ChooseSwapSurfaceFormat(vk::Span<VkSurfaceFormatKHR> formats, bool want_hdr,
                                           bool& out_hdr_available, bool& out_is_hdr) {
    out_hdr_available = false;
    out_is_hdr = false;
    if (formats.size() == 1 && formats[0].format == VK_FORMAT_UNDEFINED) {
        VkSurfaceFormatKHR format;
        format.format = VK_FORMAT_B8G8R8A8_UNORM;
        format.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        return format;
    }
    const auto hdr_found = std::find_if(formats.begin(), formats.end(), [](const auto& format) {
        return (format.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                format.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) &&
               format.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    });
    out_hdr_available = hdr_found != formats.end();
    if (want_hdr && out_hdr_available) {
        out_is_hdr = true;
        return *hdr_found;
    }
    const auto& found = std::find_if(formats.begin(), formats.end(), [](const auto& format) {
        return format.format == VK_FORMAT_B8G8R8A8_UNORM &&
               format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    return found != formats.end() ? *found : formats[0];
}

static VkPresentModeKHR ChooseSwapPresentMode(bool has_imm, bool has_mailbox,
                                              bool has_fifo_relaxed) {
    // Mailbox doesn't lock the application like FIFO (vsync)
    // FIFO present mode locks the framerate to the monitor's refresh rate
    Settings::VSyncMode setting = [has_imm, has_mailbox]() {
        // Choose Mailbox or Immediate if unlocked and those modes are supported
        const auto mode = Settings::values.vsync_mode.GetValue();
#ifdef HAS_LSFG
        if (Settings::values.frame_gen.GetValue()) {
            return mode == Settings::VSyncMode::FifoRelaxed ? mode : Settings::VSyncMode::Fifo;
        }
#endif
        if (Settings::values.use_speed_limit.GetValue() &&
            Settings::values.current_speed_mode.GetValue() != Settings::SpeedMode::Turbo) {
            return mode;
        }
        switch (mode) {
        case Settings::VSyncMode::Fifo:
        case Settings::VSyncMode::FifoRelaxed:
            if (has_mailbox) {
                return Settings::VSyncMode::Mailbox;
            } else if (has_imm) {
                return Settings::VSyncMode::Immediate;
            }
            [[fallthrough]];
        default:
            return mode;
        }
    }();
    if (setting == Settings::VSyncMode::Immediate && !has_imm) {
        setting = Settings::VSyncMode::Mailbox;
    }
    if ((setting == Settings::VSyncMode::Mailbox && !has_mailbox) ||
        (setting == Settings::VSyncMode::FifoRelaxed && !has_fifo_relaxed)) {
        setting = Settings::VSyncMode::Fifo;
    }

    switch (setting) {
    case Settings::VSyncMode::Immediate:
        return VK_PRESENT_MODE_IMMEDIATE_KHR;
    case Settings::VSyncMode::Mailbox:
        return VK_PRESENT_MODE_MAILBOX_KHR;
    case Settings::VSyncMode::Fifo:
        return VK_PRESENT_MODE_FIFO_KHR;
    case Settings::VSyncMode::FifoRelaxed:
        return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    default:
        return VK_PRESENT_MODE_FIFO_KHR;
    }
}

VkExtent2D ChooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities, u32 width, u32 height) {
    constexpr auto undefined_size{(std::numeric_limits<u32>::max)()};
    if (capabilities.currentExtent.width != undefined_size) {
        return capabilities.currentExtent;
    }
    VkExtent2D extent;
    extent.width = (std::max)(capabilities.minImageExtent.width,
                            (std::min)(capabilities.maxImageExtent.width, width));
    extent.height = (std::max)(capabilities.minImageExtent.height,
                             (std::min)(capabilities.maxImageExtent.height, height));
    return extent;
}

VkCompositeAlphaFlagBitsKHR ChooseAlphaFlags(const VkSurfaceCapabilitiesKHR& capabilities) {
    if (capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) {
        return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    } else if (capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
        return VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    } else {
        LOG_ERROR(Render_Vulkan, "Unknown composite alpha flags value {:#x}",
                  capabilities.supportedCompositeAlpha);
        return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    }
}

} // Anonymous namespace

Swapchain::Swapchain(
    VkSurfaceKHR_T* surface_,
    const Device& device_,
    Scheduler& scheduler_,
    u32 width_,
    u32 height_)
    : surface(surface_)
    , device{device_}
    , scheduler{scheduler_}
{
    Create(surface, width_, height_);
    if (extent.width > 0 && extent.height > 0) {
        width = extent.width;
        height = extent.height;
    }
}

Swapchain::~Swapchain() {
    Common::DisplayHdrMonitor::Instance().SetPresentingHdr(false);
    Destroy();
}

void Swapchain::Create(
    VkSurfaceKHR_T* surface_,
    u32 width_,
    u32 height_,
    bool fg_frame)
{
    shutting_down.store(false, std::memory_order_relaxed);
    is_outdated = false;
    is_suboptimal = false;
    width = width_;
    height = height_;
    surface = surface_;

    const auto physical_device = device.GetPhysical();
    const auto capabilities{physical_device.GetSurfaceCapabilitiesKHR(VkSurfaceKHR(surface))};
    if (capabilities.maxImageExtent.width == 0 || capabilities.maxImageExtent.height == 0) {
        return;
    }

    Destroy();

    CreateSwapchain(capabilities, fg_frame);
    CreateSemaphores();

    resource_ticks.clear();
    resource_ticks.resize(image_count);
}

extern "C" __attribute__((weak)) void nvn_pwait_enter(int slot, const char* what);   // pwait (host/dm/windows/gfx_vk_core.c)
extern "C" __attribute__((weak)) void nvn_pwait_leave(int slot);
bool Swapchain::AcquireNextImage() {
    if (nvn_pwait_enter) nvn_pwait_enter(0, "present thread: vkAcquireNextImageKHR (bounded)");   // pwait
    VkResult result = VK_TIMEOUT;
    for (;;) {
        if (shutting_down.load(std::memory_order_acquire)) {
            if (nvn_pwait_leave) nvn_pwait_leave(0);
            return false;
        }
        result = device.GetLogical().AcquireNextImageKHR(
            *swapchain, 500'000ULL, *present_semaphores[frame_index],
            VK_NULL_HANDLE, &image_index);
        if (result != VK_TIMEOUT && result != VK_NOT_READY) {
            break;
        }
        if (shutting_down.load(std::memory_order_acquire)) {
            if (nvn_pwait_leave) nvn_pwait_leave(0);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds{250});
    }
    if (nvn_pwait_leave) nvn_pwait_leave(0);
    switch (result) {
    case VK_SUCCESS:
        break;
    case VK_SUBOPTIMAL_KHR:
        is_suboptimal = true;
        break;
    case VK_ERROR_OUT_OF_DATE_KHR:
        is_outdated = true;
        break;
    case VK_ERROR_SURFACE_LOST_KHR:
        vk::Check(result);
        break;
    default:
        LOG_ERROR(Render_Vulkan, "vkAcquireNextImageKHR returned {}", string_VkResult(result));
        break;
    }

    // With threaded presentation this runs on the present thread. Scheduler::Wait flushes a tick
    // that is still being recorded, and a flush from here races the GPU thread on the scheduler's
    // chunk, query cache and state tracker. Wait only for work already flushed: the swapchain
    // image is written by the present manager's own command buffer, never by scheduler work.
    const u64 current_tick = scheduler.CurrentTick();
#if NXN1X_DIAGNOSTICS
    if (resource_ticks[image_index] >= current_tick) {
        static u64 held_back = 0;
        ++held_back;
        if (held_back <= 20 || held_back % 200 == 0) {
            LOG_INFO(Render_Vulkan, "SWAPCHAIN_WAIT_NOFLUSH n={} image={} tick={} current={} old_wait={}",
                     held_back, image_index, resource_ticks[image_index], current_tick,
                     SwapchainWaitFlushes());
        }
    }
    const u64 wait_tick = SwapchainWaitFlushes()
                              ? resource_ticks[image_index]
                              : (std::min)(resource_ticks[image_index], current_tick - 1);
#else
    const u64 wait_tick = (std::min)(resource_ticks[image_index], current_tick - 1);
#endif

    const auto wait_with_frame_pacing = [this, wait_tick] {
    switch (Settings::values.frame_pacing_mode.GetValue()) {
    case Settings::FramePacingMode::Target_Auto:
        scheduler.Wait(wait_tick);
        break;
    case Settings::FramePacingMode::Target_30:
        scheduler.Wait(wait_tick, 30.0);
        break;
    case Settings::FramePacingMode::Target_60:
        scheduler.Wait(wait_tick, 60.0);
        break;
    case Settings::FramePacingMode::Target_90:
        scheduler.Wait(wait_tick, 90.0);
        break;
    case Settings::FramePacingMode::Target_120:
        scheduler.Wait(wait_tick, 120.0);
        break;
    }
    };

#ifdef __ANDROID__
    if (android_get_device_api_level() >= 30) {
        scheduler.Wait(wait_tick);
    } else {
        wait_with_frame_pacing();
    }
#else
    wait_with_frame_pacing();
#endif

    resource_ticks[image_index] = scheduler.CurrentTick();

    return is_suboptimal || is_outdated;
}

bool Swapchain::Present(VkSemaphore render_semaphore) {
    UpdateHdrMetadata(false);
    const auto present_queue{device.GetPresentQueue()};
    const VkPresentInfoKHR present_info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = nullptr,
        .waitSemaphoreCount = render_semaphore ? 1U : 0U,
        .pWaitSemaphores = &render_semaphore,
        .swapchainCount = 1,
        .pSwapchains = swapchain.address(),
        .pImageIndices = &image_index,
        .pResults = nullptr,
    };
#if NXN1X_DIAGNOSTICS
    QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::Present};
#endif
    const auto s19_t0 = std::chrono::steady_clock::now();
    if (nvn_pwait_enter) nvn_pwait_enter(1, "present thread: the submit lock before vkQueuePresentKHR");   // pwait
    std::scoped_lock lock{scheduler.submit_mutex};
    if (nvn_pwait_leave) nvn_pwait_leave(1);
#if NXN1X_DIAGNOSTICS
    queue_trace.Acquired();
#endif
    const auto s19_t1 = std::chrono::steady_clock::now();
    if (nvn_pwait_enter) nvn_pwait_enter(2, "present thread: vkQueuePresentKHR");   // pwait
    const VkResult result = present_queue.Present(present_info);
    if (nvn_pwait_leave) nvn_pwait_leave(2);
    S19PresentNote(s19_t0, s19_t1, std::chrono::steady_clock::now());   // s19
    switch (result) {
    case VK_SUCCESS:
        break;
    case VK_SUBOPTIMAL_KHR:
        LOG_DEBUG(Render_Vulkan, "Suboptimal swapchain");
        break;
    case VK_ERROR_OUT_OF_DATE_KHR:
        is_outdated = true;
        break;
    case VK_ERROR_SURFACE_LOST_KHR:
        vk::Check(result);
        break;
    default:
        LOG_CRITICAL(Render_Vulkan, "Failed to present with error {}", string_VkResult(result));
        break;
    }
    ++frame_index;
    if (frame_index >= image_count) {
        frame_index = 0;
    }
    return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
}

void Swapchain::CreateSwapchain(const VkSurfaceCapabilitiesKHR& capabilities, bool fg_frame) {
    const auto physical_device{device.GetPhysical()};
    const auto formats{physical_device.GetSurfaceFormatsKHR(VkSurfaceKHR(surface))};
    const auto present_modes = physical_device.GetSurfacePresentModesKHR(VkSurfaceKHR(surface));

    has_mailbox = std::find(present_modes.begin(), present_modes.end(), VK_PRESENT_MODE_MAILBOX_KHR)
                  != present_modes.end();
    has_imm = std::find(present_modes.begin(), present_modes.end(),
                        VK_PRESENT_MODE_IMMEDIATE_KHR) != present_modes.end();
    has_fifo_relaxed = std::find(present_modes.begin(), present_modes.end(),
                                 VK_PRESENT_MODE_FIFO_RELAXED_KHR) != present_modes.end();

    const VkCompositeAlphaFlagBitsKHR alpha_flags{ChooseAlphaFlags(capabilities)};
    hdr_monitor_gen = Common::DisplayHdrMonitor::Instance().Generation();
    surface_format = ChooseSwapSurfaceFormat(formats, WantsHdrSwapchain(), hdr_available, is_hdr);
    present_mode = ChooseSwapPresentMode(has_imm, has_mailbox, has_fifo_relaxed);

    u32 requested_image_count{capabilities.minImageCount + 1};
    // Request 4 swapchain images where allowed so Windows 11 DWM DirectFlip never stalls AcquireNextImageKHR at 60 FPS.
    if (capabilities.maxImageCount > 0) {
        if (requested_image_count > capabilities.maxImageCount) {
            requested_image_count = capabilities.maxImageCount;
        } else {
            requested_image_count =
                (std::max)(requested_image_count, (std::min)(4U, capabilities.maxImageCount));
        }
    } else {
        requested_image_count = (std::max)(requested_image_count, 4U);
    }
    VkSwapchainCreateInfoKHR swapchain_ci{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .flags = 0,
        .surface = VkSurfaceKHR(surface),
        .minImageCount = requested_image_count,
        .imageFormat = surface_format.format,
        .imageColorSpace = surface_format.colorSpace,
        .imageExtent = {},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
#ifdef __ANDROID__
        // On Android, do not allow surface rotation to deviate from the frontend.
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
#else
        .preTransform = capabilities.currentTransform,
#endif
        .compositeAlpha = alpha_flags,
        .presentMode = present_mode,
        .clipped = VK_TRUE,
        .oldSwapchain = VkSwapchainKHR{},
    };
    const u32 graphics_family{device.GetGraphicsFamily()};
    const u32 present_family{device.GetPresentFamily()};
    const std::array<u32, 2> queue_indices{graphics_family, present_family};
    if (graphics_family != present_family) {
        swapchain_ci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        swapchain_ci.queueFamilyIndexCount = static_cast<u32>(queue_indices.size());
        swapchain_ci.pQueueFamilyIndices = queue_indices.data();
    }
    // According to Vulkan spec (VUID-VkSwapchainCreateInfoKHR-pNext-04099), mutable view formats
    // must be size-compatible with swapchain_ci.imageFormat. Only attach 8-bit BGRA/RGBA mutable
    // formats on SDR swapchains; HDR10 (A2B10G10R10_UNORM_PACK32) uses its native 10-bit format.
    const std::array view_formats{
        swapchain_ci.imageFormat,  // Base format MUST be first
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB,
#ifdef __ANDROID__
        VK_FORMAT_R8G8B8A8_UNORM,  // Android may use RGBA
        VK_FORMAT_R8G8B8A8_SRGB,
#endif
    };
    VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO_KHR,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (!is_hdr && device.IsKhrSwapchainMutableFormatEnabled()) {
        format_list.pNext = std::exchange(swapchain_ci.pNext, &format_list);
        swapchain_ci.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
    }
    // Request the size again to reduce the possibility of a TOCTOU race condition.
    const auto updated_capabilities = physical_device.GetSurfaceCapabilitiesKHR(VkSurfaceKHR(surface));
    swapchain_ci.imageExtent = ChooseSwapExtent(updated_capabilities, width, height);
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    const auto full = swapchain_ci.imageExtent;
    const bool supported = Settings::CurrentProgramIsSwitch2() &&
                           device.SupportsHalfScalePresent(surface, present_mode, full);
    can_scale_present.store(supported, std::memory_order_relaxed);
    VkSwapchainPresentScalingCreateInfoEXT scaling{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_EXT,
        .pNext = swapchain_ci.pNext,
        .scalingBehavior = VK_PRESENT_SCALING_STRETCH_BIT_EXT,
        .presentGravityX = VK_PRESENT_GRAVITY_CENTERED_BIT_EXT,
        .presentGravityY = VK_PRESENT_GRAVITY_CENTERED_BIT_EXT,
    };
    if (supported && fg_frame && width == full.width / 2 && height == full.height / 2) {
        swapchain_ci.pNext = &scaling;
        swapchain_ci.imageExtent = {width, height};
    }
#endif
    // Don't add code within this and the swapchain creation.
    swapchain = device.GetLogical().CreateSwapchainKHR(swapchain_ci);

    extent = swapchain_ci.imageExtent;

    images = swapchain.GetImages();
    image_count = static_cast<u32>(images.size());
    if (is_hdr) {
        image_view_format = surface_format.format;
    } else {
#ifdef __ANDROID__
        // Android is already ordered the same as Switch.
        image_view_format = VK_FORMAT_R8G8B8A8_UNORM;
#else
        image_view_format = VK_FORMAT_B8G8R8A8_UNORM;
#endif
    }
    CreateImageViews();
    Common::DisplayHdrMonitor::Instance().SetPresentingHdr(is_hdr);
    applied_hdr_peak = 0;
    applied_hdr_white = 0;
    UpdateHdrMetadata(true);
    LOG_INFO(Render_Vulkan,
             "Swapchain configured: {}x{}, images={}, format={}, colorSpace={}, hdr10={} (available={})",
             extent.width, extent.height, image_count, static_cast<int>(surface_format.format),
             static_cast<int>(surface_format.colorSpace), is_hdr, hdr_available);
}

void Swapchain::CreateImageViews() {
    image_views.clear();
    image_views.reserve(image_count);
    for (std::size_t i = 0; i < image_count; ++i) {
        image_views.push_back(device.GetLogical().CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = surface_format.format,
            .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        }));
    }
}

void Swapchain::CreateSemaphores() {
    present_semaphores.resize(image_count);
    std::ranges::generate(present_semaphores,
                          [this] { return device.GetLogical().CreateSemaphore(); });
    render_semaphores.resize(image_count);
    std::ranges::generate(render_semaphores,
                          [this] { return device.GetLogical().CreateSemaphore(); });
}

void Swapchain::Destroy() {
    frame_index = 0;
    present_semaphores.clear();
    render_semaphores.clear();
    image_views.clear();
    swapchain.reset();
}

bool Swapchain::NeedsPresentModeUpdate() const {
    const auto requested_mode = ChooseSwapPresentMode(has_imm, has_mailbox, has_fifo_relaxed);
    return present_mode != requested_mode;
}

bool Swapchain::NeedsHdrUpdate() const {
    const bool want = WantsHdrSwapchain();
    bool needs = false;
    if (want && !is_hdr) {
        needs = hdr_available ||
                Common::DisplayHdrMonitor::Instance().Generation() != hdr_monitor_gen;
    } else if (!want && is_hdr) {
        needs = true;
    }
    // Go diagnostics (12-04): when the phone's SDR request changes, and what it does to the swapchain
    static int last_go_sdr = -1;
    const int go_sdr = GoVideoWantsSdr() ? 1 : 0;
    if (go_sdr != last_go_sdr) {
        last_go_sdr = go_sdr;
        LOG_INFO(Render_Vulkan, "Go SDR request: {} (is_hdr={}, needs_hdr_update={})", go_sdr != 0,
                 is_hdr, needs);
    }
    return needs;
}

void Swapchain::UpdateHdrMetadata(bool force) {
    if (!is_hdr || !device.IsExtHdrMetadataSupported() || !swapchain) {
        return;
    }
    const auto out = Common::ResolveHdrOutput(
        Common::DisplayHdrMonitor::Instance().Current(), Settings::HdrMode::On,
        Settings::values.hdr_peak_luminance.GetValue(),
        Settings::values.hdr_reference_white.GetValue());
    if (!force && out.peak_luminance == applied_hdr_peak &&
        out.reference_white == applied_hdr_white) {
        return;
    }
    applied_hdr_peak = out.peak_luminance;
    applied_hdr_white = out.reference_white;
    const VkHdrMetadataEXT metadata{
        .sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
        .pNext = nullptr,
        .displayPrimaryRed = {0.708f, 0.292f},
        .displayPrimaryGreen = {0.170f, 0.797f},
        .displayPrimaryBlue = {0.131f, 0.046f},
        .whitePoint = {0.3127f, 0.3290f},
        .maxLuminance = static_cast<float>(out.peak_luminance),
        .minLuminance = 0.001f,
        .maxContentLightLevel = static_cast<float>(out.peak_luminance),
        .maxFrameAverageLightLevel = static_cast<float>(out.reference_white),
    };
    device.GetLogical().SetHdrMetadataEXT(*swapchain, metadata);
}

} // namespace Vulkan
