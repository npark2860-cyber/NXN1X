// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include "common/display_hdr.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/dlss_fg_setting.h"
#include "common/thread.h"
#include "core/frontend/emu_window.h"
#include "video_core/host_shaders/vulkan_present_hdr_frag_spv.h"
#include "video_core/host_shaders/vulkan_present_hdr_vert_spv.h"
#ifdef HAS_LSFG
#include "video_core/renderer_vulkan/present/lsfg_common.h"
#endif
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#if NXN1X_DIAGNOSTICS
#include "video_core/renderer_vulkan/vk_queue_lock_trace.h"
#endif
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef NXN1X_NVN_HOST
#include "nvnh_memory_guard.h"
#if defined(_WIN32) && defined(ARCHITECTURE_arm64)
#include "video_core/renderer_vulkan/nvn_streamline.h"
extern "C" double nvn_fg_hold_fps();
#endif
#endif

namespace Vulkan {


namespace {

constexpr size_t MAX_FRAMES_IN_FLIGHT = 7;
#ifdef HAS_LSFG
static_assert(MAX_FRAMES_IN_FLIGHT <= LSFG_MAX_TARGETS);
#endif

bool FrameGenerationPresentationRequested() {
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    return Settings::dlss_frame_generation.GetValue();
#elif defined(HAS_LSFG)
    return Settings::values.frame_gen.GetValue();
#else
    return false;
#endif
}

bool CanStoreToFrame(const vk::PhysicalDevice& physical_device, VkFormat format) {
#if defined(HAS_LSFG) || (defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64))
    if (!FrameGenerationPresentationRequested()) {
        return false;
    }
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
#else
    return false;
#endif
}

bool CanBlitToSwapchain(const vk::PhysicalDevice& physical_device, VkFormat format) {
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
}

[[nodiscard]] VkImageSubresourceLayers MakeImageSubresourceLayers() {
    return VkImageSubresourceLayers{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
}

[[nodiscard]] VkImageBlit MakeImageBlit(s32 frame_width, s32 frame_height, s32 swapchain_width,
                                        s32 swapchain_height) {
    return VkImageBlit{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = frame_width,
                    .y = frame_height,
                    .z = 1,
                },
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = swapchain_width,
                    .y = swapchain_height,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] VkImageCopy MakeImageCopy(u32 frame_width, u32 frame_height, u32 swapchain_width,
                                        u32 swapchain_height) {
    return VkImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .extent =
            {
                .width = (std::min)(frame_width, swapchain_width),
                .height = (std::min)(frame_height, swapchain_height),
                .depth = 1,
            },
    };
}

} // Anonymous namespace

PresentManager::PresentManager(const vk::Instance& instance_,
                               Core::Frontend::EmuWindow& render_window_, const Device& device_,
                               MemoryAllocator& memory_allocator_, Scheduler& scheduler_,
                               Swapchain& swapchain_, vk::SurfaceKHR& surface_)
    : instance{instance_}, render_window{render_window_}, device{device_},
      memory_allocator{memory_allocator_}, scheduler{scheduler_}, swapchain{swapchain_},
      surface{surface_},
      blit_supported{CanBlitToSwapchain(device.GetPhysical(), swapchain.GetImageViewFormat())},
      use_present_thread{Settings::values.async_presentation.GetValue() ||
                         FrameGenerationPresentationRequested()} {
    SetImageCount();

    auto& dld = device.GetLogical();
    cmdpool = dld.CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags =
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    auto cmdbuffers = cmdpool.Allocate(image_count);

    frames.resize(image_count);
    for (u32 i = 0; i < frames.size(); i++) {
        Frame& frame = frames[i];
        frame.index = i;
        frame.cmdbuf = vk::CommandBuffer{cmdbuffers[i], device.GetDispatchLoader()};
        frame.render_ready = dld.CreateSemaphore({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        });
        frame.present_done = dld.CreateFence({
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        });
        free_queue.push_back(&frame);
    }

    if (use_present_thread) {
        present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
    }
}

PresentManager::~PresentManager() {
    NotifyShutdown();
    StopThread();
    if (hdr_pipeline || !hdr_swapchain_fbs.empty()) {
        std::scoped_lock lock{scheduler.submit_mutex};
        void(device.GetLogical().WaitIdle());
        hdr_swapchain_fbs.clear();
        for (auto& frame : frames) {
            frame.hudless_hdr_fb = {};
            frame.hudless_hdr_view = {};
            frame.hudless_hdr_image = {};
        }
    }
}

void PresentManager::NotifyShutdown() {
    {
        std::scoped_lock lock{queue_mutex, free_mutex, pacing_mutex};
        shutting_down.store(true, std::memory_order_release);
    }
    swapchain.NotifyShutdown();
    if (present_thread.joinable()) {
        present_thread.request_stop();
    }
    frame_cv.notify_all();
    free_cv.notify_all();
    pacing_cv.notify_all();
}

void PresentManager::StopThread() {
    if (present_thread.joinable()) {
        present_thread.request_stop();
        frame_cv.notify_all();
        free_cv.notify_all();
        pacing_cv.notify_all();
        present_thread.join();
    }
}

void PresentManager::SetFailure(VkResult result) {
#ifdef NXN1X_NVN_HOST
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        nvnh_memory_latch(NVNH_STOP_INTERNAL, result, "presentation allocation", 0);
#endif
    {
        std::scoped_lock lock{queue_mutex, free_mutex, pacing_mutex};
        if (HasFailed())
            return;
        failure.store(result, std::memory_order_release);
    }
    frame_cv.notify_all();
    free_cv.notify_all();
    pacing_cv.notify_all();
    try {
        LOG_CRITICAL(Render_Vulkan, "Presentation stopped: {} (VkResult={})",
                     vk::Exception{result}.what(), static_cast<int>(result));
    } catch (const std::bad_alloc&) {
        // Waking blocked workers must not depend on allocating a log message.
    }
#ifdef NXN1X_NVN_HOST
    nvnh_guard_notify();
#endif
}

extern "C" __attribute__((weak)) void nvn_pwait_enter(int slot, const char* what);   // pwait (host/dm/windows/gfx_vk_core.c)
extern "C" __attribute__((weak)) void nvn_pwait_leave(int slot);
struct PwaitScope {   // pwait: a present-path wait, logged by the host when it goes past 0.5 s
    int slot; PwaitScope(int s, const char* what) : slot{s} { if (nvn_pwait_enter) nvn_pwait_enter(s, what); }
    ~PwaitScope() { if (nvn_pwait_leave) nvn_pwait_leave(slot); }
};
bool PresentManager::WaitFrameFence(Frame* frame, std::stop_token token) {
    PwaitScope pw{3, "present thread: a generated frame's fence (WaitFrameFence)"};
    while (!HasFailed() && !IsShuttingDown() && !token.stop_requested()) {
        const VkResult result = frame->present_done.Wait(10'000'000);
        if (result == VK_TIMEOUT)
            continue;
        vk::Check(result);
        return !HasFailed() && !IsShuttingDown() && !token.stop_requested();
    }
    return false;
}

Frame* PresentManager::GetRenderFrame() try {

    // Wait for free presentation frames
    std::unique_lock lock{free_mutex};
    { PwaitScope pw{4, "render thread: a free frame (GetRenderFrame: every frame still with the present thread)"};
    size_t required = 1;
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    // The SDK retains six input generations. Leave four for the Switch 2
    // NVN output queue (PQ_N), keeping one presenting frame and one recording.
    constexpr size_t paced_frames = 2;
    if (Settings::CurrentProgramIsSwitch2() && use_present_thread &&
        frames.size() > paced_frames && nvn_fg_hold_fps() > 0) {
        required = frames.size() - paced_frames + 1;
    }
#endif
    free_cv.wait(lock, [this, required] {
        return HasFailed() || IsShuttingDown() || free_queue.size() >= required;
    });
    }
    if (HasFailed() || IsShuttingDown())
        return nullptr;

    // Take the frame from the queue
    Frame* frame = free_queue.front();
    free_queue.pop_front();

    // Wait for the presentation to be finished so all frame resources are free
    lock.unlock();
    if (!WaitFrameFence(frame))
        return nullptr;
    frame->present_done.Reset();
    frame->hudless_image = frame->hudless_view = frame->hudless_sl_view = 0;
    frame->hudless_format = frame->hudless_usage = frame->hudless_flags = 0;
    frame->hudless_hdr_bound_view = VK_NULL_HANDLE;
    frame->nvn_original_ticket = frame->nvn_fg_ticket = 0;
    frame->is_native_hdr_pq = false;

    return frame;
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
    return nullptr;
}

Frame* PresentManager::TryGetRenderFrame(u32 width, u32 height, FrameMiss* miss) try {
    std::unique_lock lock{free_mutex, std::try_to_lock};
    if (!lock || HasFailed() || IsShuttingDown() || free_queue.empty()) {
        if (miss) *miss = lock ? FrameMiss::Empty : FrameMiss::Lock;
        return nullptr;
    }
    if (miss) *miss = FrameMiss::SizeOrView;
    for (auto it = free_queue.begin(); it != free_queue.end(); ++it) {
        Frame* frame = *it;
        if (!frame->image || frame->width != width || frame->height != height ||
            (miss && !frame->storage_view)) continue;
        const auto status = frame->present_done.GetStatus();
        if (status == VK_NOT_READY) {
            if (miss) *miss = FrameMiss::Fence;
            continue;
        }
        vk::Check(status);
        frame->present_done.Reset();
        frame->hudless_image = frame->hudless_view = frame->hudless_sl_view = 0;
        frame->hudless_format = frame->hudless_usage = frame->hudless_flags = 0;
        frame->hudless_hdr_bound_view = VK_NULL_HANDLE;
        frame->nvn_original_ticket = frame->nvn_fg_ticket = 0;
        frame->is_native_hdr_pq = false;
        free_queue.erase(it);
        return frame;
    }
    return nullptr;
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
    return nullptr;
}

void PresentManager::Present(Frame* frame, s64 not_before_ns, bool generated,
                             s64 original_after_ns) {
    frame->not_before_ns = not_before_ns;
    frame->original_after_ns = original_after_ns;
    frame->generated = generated;
    frame->discard = false;
    EnqueueFrame(frame);
}

void PresentManager::DiscardRenderedFrame(Frame* frame) {
    frame->not_before_ns = 0;
    frame->original_after_ns = 0;
    frame->generated = false;
    frame->discard = true;
    EnqueueFrame(frame);
}

void PresentManager::RetireDiscardedFrame(Frame* frame) {
    const VkSemaphore ready = *frame->render_ready;
    constexpr VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                              .pNext = nullptr,
                              .waitSemaphoreCount = 1,
                              .pWaitSemaphores = &ready,
                              .pWaitDstStageMask = &stage,
                              .commandBufferCount = 0,
                              .pCommandBuffers = nullptr,
                              .signalSemaphoreCount = 0,
                              .pSignalSemaphores = nullptr};
#if NXN1X_DIAGNOSTICS
    QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::PresentDiscard};
#endif
    std::scoped_lock lock{scheduler.submit_mutex};
#if NXN1X_DIAGNOSTICS
    queue_trace.Acquired();
#endif
    vk::Check(device.GetGraphicsQueue().Submit(submit, *frame->present_done));
}

void PresentManager::EnqueueFrame(Frame* frame) try {
#ifdef NXN1X_NVN_HOST
    if (nvnh_memory_stopped()) {
        StopForMemoryPressure();
        return;
    }
#endif
    if (HasFailed())
        return;
    if (use_present_thread) {
        scheduler.Record([this, frame](vk::CommandBuffer) {
            std::unique_lock lock{queue_mutex};
            if (HasFailed())
                return;
            present_queue.push_back(frame);
            frame_cv.notify_one();
        });
    } else {
        scheduler.WaitWorker();
        if (frame->discard) {
            RetireDiscardedFrame(frame);
        } else {
            CopyToSwapchain(frame);
        }
        free_queue.push_back(frame);
    }
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
}

size_t PresentManager::MaxExtraFrames() const {
    return image_count - 1;
}

void PresentManager::RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat image_view_format,
                                   VkRenderPass rd, VkFormat override_image_format) {
    auto& dld = device.GetLogical();

    frame->width = width;
    frame->height = height;
    frame->override_format = override_image_format;

    const bool overridden = override_image_format != VK_FORMAT_UNDEFINED;
    const VkFormat image_format = overridden ? override_image_format : swapchain.GetImageFormat();
    const bool can_store = CanStoreToFrame(device.GetPhysical(), image_format);
    const VkImageUsageFlags storage_usage =
        can_store ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0;

    frame->image = memory_allocator.CreateImage({
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = image_format,
        .extent =
            {
                .width = width,
                .height = height,
                .depth = 1,
            },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | storage_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });

    // viewusage (FE Fortune's Weave 11-22): with frame generation on, frames carry STORAGE usage for the B8G8R8A8_UNORM storage view, and a view
    // made without VkImageViewUsageCreateInfo inherits every usage of the image. FE's output is sRGB, so this view is B8G8R8A8_SRGB, a format
    // with no storage support: an invalid view by the spec. The sampled / attachment view now states the usages its format has; storage goes through
    // storage_view. FE's device lost with frame generation on (none with it off, none with frames made without STORAGE) still occurred with this alone
    // (12:10 run): open, docs/RELEASE_2026-11-22.md.
    // NXN1X_VIEW_USAGE=0: the view as before
    static const bool view_usage = [] { const char* e = std::getenv("NXN1X_VIEW_USAGE"); return !(e && *e == '0'); }();
    const VkImageViewUsageCreateInfo view_usage_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    { static VkFormat said = VK_FORMAT_UNDEFINED; if (can_store && image_view_format != said) { said = image_view_format;
          LOG_INFO(Render_Vulkan, "viewusage: frame view format {} (storage view {}): usage {} (NXN1X_VIEW_USAGE=0 off)", int(image_view_format), int(image_format), view_usage ? "stated without STORAGE" : "inherited"); } }
    frame->image_view = dld.CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = (view_usage && can_store) ? &view_usage_ci : nullptr,
        .flags = 0,
        .image = *frame->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = image_view_format,
        .components =
            {
                .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                .a = VK_COMPONENT_SWIZZLE_IDENTITY,
            },
        .subresourceRange =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    });

    frame->storage_view = vk::ImageView{};
    if (can_store) {
        frame->storage_view = dld.CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *frame->image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = image_format,
            .components =
                {
                    .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        });
    }

    const VkImageView image_view{*frame->image_view};
    frame->hdr_bound_view = VK_NULL_HANDLE;
    frame->framebuffer = dld.CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = rd,
        .attachmentCount = 1,
        .pAttachments = &image_view,
        .width = width,
        .height = height,
        .layers = 1,
    });
}

void PresentManager::WaitPresent() {
    if (!use_present_thread) {
        return;
    }

    // Wait for the present queue to be empty
    {
        std::unique_lock queue_lock{queue_mutex};
        PwaitScope pw{5, "render thread: the present queue to empty (WaitPresent)"};
        frame_cv.wait(queue_lock, [this] { return HasFailed() || IsShuttingDown() || present_queue.empty(); });
    }
    if (IsShuttingDown()) {
        return;
    }

    // The above condition will be satisfied when the last frame is taken from the queue.
    // To ensure that frame has been presented as well take hold of the swapchain
    // mutex.
    PwaitScope pw_sc{7, "render thread: the swapchain lock (WaitPresent; the present thread holds it while it acquires and presents)"};
    std::scoped_lock swapchain_lock{swapchain_mutex};
}

void PresentManager::PresentThread(std::stop_token token) try {
    Common::SetCurrentThreadName("VulkanPresent");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
    Common::SetCurrentThreadToPerformanceCores();
    while (!token.stop_requested() && !HasFailed() && !IsShuttingDown()) {
        std::unique_lock lock{queue_mutex};
        // Wait for presentation frames
        frame_cv.wait(lock, token, [this] { return HasFailed() || IsShuttingDown() || !present_queue.empty(); });
        if (!token.stop_requested() && !HasFailed() && !IsShuttingDown()) {
            // Take the frame and notify anyone waiting
            Frame* frame = present_queue.front();
            present_queue.pop_front();
            frame_cv.notify_one();

            // By exchanging the lock ownership we take the swapchain lock
            // before the queue lock goes out of scope. This way the swapchain
            // lock in WaitPresent is guaranteed to occur after here.
            static_cast<void>(std::exchange(lock, std::unique_lock{swapchain_mutex}));
            s64 due_ns = frame->not_before_ns;
            if (reset_remote_pacing.exchange(false, std::memory_order_acq_rel) || frame->discard)
                original_not_before_ns = 0;
            if (!frame->discard && !frame->generated && original_not_before_ns > 0) {
                due_ns = (std::max)(due_ns, original_not_before_ns);
                original_not_before_ns = 0;
            }
            if (due_ns > 0) {
                const auto due = std::chrono::steady_clock::time_point{
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::nanoseconds{due_ns})};
                std::unique_lock pace_lock{pacing_mutex};
                PwaitScope pw{8, "present thread: frame pacing (wait_until its due time)"};
                pacing_cv.wait_until(pace_lock, token, due, [this] { return HasFailed() || IsShuttingDown(); });
                if (token.stop_requested() || HasFailed() || IsShuttingDown()) {
                    break;
                }
            }
            if (frame->discard) {
                RetireDiscardedFrame(frame);
            } else {
                CopyToSwapchain(frame);
                if (frame->generated && frame->original_after_ns > 0) {
                    // Submitted before its queued generation finished on the GPU: pace the
                    // next original from the moment this copy really completed.
                    if (!WaitFrameFence(frame, token))
                        return;
                    original_not_before_ns =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count() +
                        frame->original_after_ns;
                }
            }

            // Free the frame for reuse
            std::scoped_lock fl{free_mutex};
            free_queue.push_back(frame);
            free_cv.notify_one();
        }
    }
} catch (const vk::Exception& error) {
    SetFailure(error.GetResult());
}

// scwait (11-21, NPARK: NXN1X ends with VK_ERROR_DEVICE_LOST while the window is resized, frame generation on or off): Swapchain::Create destroys the old
// swapchain and its present / render semaphores at once, on the present thread, while the NVN host goes on submitting to the same graphics queue and the
// last present may still wait on one of those semaphores. BlitScreen's own frame recreation (WaitIdle) waits for the presents, the scheduler and the device
// under Scheduler::submit_mutex first; this did not. Now the recreation holds submit_mutex (no NVN or scheduler submission in between) and waits for the
// device to be idle (the last present's semaphore waits and every queue operation done) before the old swapchain goes. DM_VK_SWAPCHAIN_WAIT=0: as before.
// Every recreation is logged (why, the sizes, the wait)
void PresentManager::RecreateSwapchain(Frame* frame, const char* why) {
    static const bool wait = [] { const char* e = std::getenv("DM_VK_SWAPCHAIN_WAIT"); return !(e && *e == '0'); }();
    static u64 count{};
    NvnStreamline::ResetHistory();
    const u32 old_w = swapchain.GetWidth(), old_h = swapchain.GetHeight();
    const auto t0 = std::chrono::steady_clock::now();
    double waited_ms = 0;
    if (wait) {
        std::scoped_lock lock{scheduler.submit_mutex};
        const VkResult r = device.GetLogical().WaitIdle();
        waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOG_INFO(Render_Vulkan, "scwait: swapchain recreation #{} ({}): {}x{} -> {}x{}, device idle under the submit lock after {:.2f} ms (result {})",
                 ++count, why, old_w, old_h, frame->width, frame->height, waited_ms, int(r));
        hdr_swapchain_fbs.clear();
        swapchain.Create(*surface, frame->width, frame->height, frame->nvn_fg_ticket != 0);
    } else {
        LOG_INFO(Render_Vulkan, "scwait: swapchain recreation #{} ({}): {}x{} -> {}x{}, no wait (DM_VK_SWAPCHAIN_WAIT=0)", ++count, why, old_w, old_h,
                 frame->width, frame->height);
        hdr_swapchain_fbs.clear();
        swapchain.Create(*surface, frame->width, frame->height, frame->nvn_fg_ticket != 0);
    }
    blit_supported = CanBlitToSwapchain(device.GetPhysical(), swapchain.GetImageViewFormat());
    SetImageCount();
}

void PresentManager::SetImageCount() {
    // We cannot have more than 7 images in flight at any given time.
    // FRAMES_IN_FLIGHT is 8, and the cache TICKS_TO_DESTROY is 8.
    // Mali drivers will give us 6.
#ifdef HAS_LSFG
    const size_t generations = Settings::FrameGenMaxGenerations();
    const size_t queued_composites = Settings::values.frame_gen_queue_target.GetValue() + 1;
    image_count =
        std::clamp<size_t>((generations + 1) * queued_composites, swapchain.GetImageCount(),
                           MAX_FRAMES_IN_FLIGHT);
#else
    image_count = std::min<size_t>(swapchain.GetImageCount(), MAX_FRAMES_IN_FLIGHT);
#endif
    if (FrameGenerationPresentationRequested()) {
        image_count = MAX_FRAMES_IN_FLIGHT;
    }
}

void PresentManager::CopyToSwapchain(Frame* frame) {
    bool requires_recreation = false;

    while (true) {
        try {
            // Recreate surface and swapchain if needed.
            if (requires_recreation) {
                RecreateSwapchain(frame, "surface lost");
            }

            // Draw to swapchain.
            return CopyToSwapchainImpl(frame);
        } catch (const vk::Exception& except) {
            if (except.GetResult() != VK_ERROR_SURFACE_LOST_KHR) {
                throw;
            }

            requires_recreation = true;
        }
    }
}

void PresentManager::EnsureHdrResources() {
    auto& dld = device.GetLogical();
    if (!hdr_sampler) {
        hdr_sampler = dld.CreateSampler({
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .mipLodBias = 0.0f,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_FALSE,
            .compareOp = VK_COMPARE_OP_ALWAYS,
            .minLod = 0.0f,
            .maxLod = 0.0f,
            .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
            .unnormalizedCoordinates = VK_FALSE,
        });
    }
    if (!hdr_descriptor_layout) {
        const VkDescriptorSetLayoutBinding binding{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = nullptr,
        };
        hdr_descriptor_layout = dld.CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = 1,
            .pBindings = &binding,
        });
    }
    if (!hdr_descriptor_pool) {
        const u32 pool_count = static_cast<u32>(frames.size() * 2);
        const VkDescriptorPoolSize pool_size{
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = pool_count,
        };
        hdr_descriptor_pool = dld.CreateDescriptorPool({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .maxSets = pool_count,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        });
        std::vector<VkDescriptorSetLayout> layouts(pool_count, *hdr_descriptor_layout);
        auto sets = hdr_descriptor_pool.Allocate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = *hdr_descriptor_pool,
            .descriptorSetCount = pool_count,
            .pSetLayouts = layouts.data(),
        });
        for (size_t i = 0; i < frames.size(); ++i) {
            frames[i].hdr_desc_set = sets[i * 2];
            frames[i].hdr_bound_view = VK_NULL_HANDLE;
            frames[i].hudless_hdr_desc_set = sets[i * 2 + 1];
            frames[i].hudless_hdr_bound_view = VK_NULL_HANDLE;
        }
    }
    if (!hdr_pipeline_layout) {
        const VkPushConstantRange pc_range{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            .offset = 0,
            .size = 32, // vec4 uv_rect + 4 floats
        };
        hdr_pipeline_layout = dld.CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = hdr_descriptor_layout.address(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &pc_range,
        });
    }
    if (!hdr_vert_shader) {
        hdr_vert_shader = BuildShader(device, VULKAN_PRESENT_HDR_VERT_SPV);
    }
    if (!hdr_frag_shader) {
        hdr_frag_shader = BuildShader(device, VULKAN_PRESENT_HDR_FRAG_SPV);
    }
    const VkFormat target_format = swapchain.GetImageFormat();
    if (!hdr_render_pass || !hdr_hudless_render_pass || !hdr_pipeline || hdr_pass_format != target_format) {
        hdr_swapchain_fbs.clear();
        for (auto& f : frames) {
            f.hudless_hdr_fb = {};
        }
        hdr_pass_format = target_format;
        const VkAttachmentDescription color_attachment{
            .flags = 0,
            .format = target_format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        };
        VkAttachmentDescription hudless_color_attachment = color_attachment;
        hudless_color_attachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        const VkAttachmentReference color_ref{
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        const VkSubpassDescription subpass{
            .flags = 0,
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .inputAttachmentCount = 0,
            .pInputAttachments = nullptr,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_ref,
            .pResolveAttachments = nullptr,
            .pDepthStencilAttachment = nullptr,
            .preserveAttachmentCount = 0,
            .pPreserveAttachments = nullptr,
        };
        const std::array<VkSubpassDependency, 2> deps{{
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL,
                .dstSubpass = 0,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dependencyFlags = 0,
            },
            {
                .srcSubpass = 0,
                .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = 0,
                .dependencyFlags = 0,
            },
        }};
        hdr_render_pass = dld.CreateRenderPass({
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .attachmentCount = 1,
            .pAttachments = &color_attachment,
            .subpassCount = 1,
            .pSubpasses = &subpass,
            .dependencyCount = static_cast<u32>(deps.size()),
            .pDependencies = deps.data(),
        });
        auto hudless_deps = deps;
        hudless_deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT;
        hudless_deps[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        hudless_deps[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        hdr_hudless_render_pass = dld.CreateRenderPass({
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .attachmentCount = 1,
            .pAttachments = &hudless_color_attachment,
            .subpassCount = 1,
            .pSubpasses = &subpass,
            .dependencyCount = static_cast<u32>(hudless_deps.size()),
            .pDependencies = hudless_deps.data(),
        });

        const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = *hdr_vert_shader,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = *hdr_frag_shader,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
        }};
        const VkPipelineVertexInputStateCreateInfo vertex_input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        };
        const VkPipelineInputAssemblyStateCreateInfo input_assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        const VkPipelineViewportStateCreateInfo viewport_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        const VkPipelineRasterizationStateCreateInfo raster_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_CLOCKWISE,
            .lineWidth = 1.0f,
        };
        const VkPipelineMultisampleStateCreateInfo msaa_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        const VkPipelineColorBlendAttachmentState blend_att{
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        const VkPipelineColorBlendStateCreateInfo blend_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &blend_att,
        };
        const std::array<VkDynamicState, 2> dyn_states{VK_DYNAMIC_STATE_VIEWPORT,
                                                       VK_DYNAMIC_STATE_SCISSOR};
        const VkPipelineDynamicStateCreateInfo dyn_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = static_cast<u32>(dyn_states.size()),
            .pDynamicStates = dyn_states.data(),
        };
        hdr_pipeline = dld.CreateGraphicsPipeline({
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stageCount = static_cast<u32>(stages.size()),
            .pStages = stages.data(),
            .pVertexInputState = &vertex_input,
            .pInputAssemblyState = &input_assembly,
            .pTessellationState = nullptr,
            .pViewportState = &viewport_state,
            .pRasterizationState = &raster_state,
            .pMultisampleState = &msaa_state,
            .pDepthStencilState = nullptr,
            .pColorBlendState = &blend_state,
            .pDynamicState = &dyn_state,
            .layout = *hdr_pipeline_layout,
            .renderPass = *hdr_render_pass,
            .subpass = 0,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = -1,
        });
    }
    const VkExtent2D sc_extent = swapchain.GetExtent();
    if (hdr_swapchain_fbs.size() != swapchain.GetImageCount() ||
        hdr_fb_extent.width != sc_extent.width || hdr_fb_extent.height != sc_extent.height) {
        hdr_swapchain_fbs.clear();
        hdr_swapchain_fbs.reserve(swapchain.GetImageCount());
        hdr_fb_extent = sc_extent;
        for (std::size_t i = 0; i < swapchain.GetImageCount(); ++i) {
            const VkImageView view = swapchain.GetImageView(i);
            hdr_swapchain_fbs.push_back(dld.CreateFramebuffer({
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .renderPass = *hdr_render_pass,
                .attachmentCount = 1,
                .pAttachments = &view,
                .width = sc_extent.width,
                .height = sc_extent.height,
                .layers = 1,
            }));
        }
    }
}

void PresentManager::CopyToSwapchainImpl(Frame* frame) {
    if (IsShuttingDown()) {
        return;
    }

#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    // Let the game submit its next frame while FG runs. Fence only the next
    // backbuffer write, before acquisition can also trigger swapchain teardown.
    if (Settings::CurrentProgramIsSwitch2()) {
        const auto completion = NvnStreamline::TakeInputCompletion();
        if (completion.semaphore) {
            const auto semaphore = reinterpret_cast<VkSemaphore>(completion.semaphore);
            VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            info.semaphoreCount = 1;
            info.pSemaphores = &semaphore;
            info.pValues = &completion.value;
            vk::Check(device.GetDispatchLoader().vkWaitSemaphores(*device.GetLogical(), &info, UINT64_MAX));
        } else if (completion.drain) {
            std::scoped_lock lock{scheduler.submit_mutex};
            vk::Check(device.GetLogical().WaitIdle());
        }
    }
#endif

    // If the size of the incoming frames has changed, recreate the swapchain
    // to account for that.
    const bool is_suboptimal = swapchain.NeedsRecreation();
    const bool size_changed =
        swapchain.GetWidth() != frame->width || swapchain.GetHeight() != frame->height;
    if (is_suboptimal || size_changed) {
        RecreateSwapchain(frame, size_changed ? "frame size changed" : "suboptimal or out of date");
    }

    while (swapchain.AcquireNextImage()) {
        if (IsShuttingDown()) {
            return;
        }
        RecreateSwapchain(frame, "acquire asked for it");
    }
    if (IsShuttingDown()) {
        return;
    }

    const bool use_rtx_hdr = swapchain.IsHdr() && !frame->is_native_hdr_pq && frame->image_view;
    const VkExtent2D extent = swapchain.GetExtent();
    const bool same_extent = frame->width == extent.width && frame->height == extent.height;
    const bool use_rtx_hdr_hudless =
        use_rtx_hdr && same_extent && frame->hudless_image != 0 && frame->hudless_view != 0;
    u64 tag_hudless_image = use_rtx_hdr ? 0 : frame->hudless_image;
    u64 tag_hudless_view = use_rtx_hdr ? 0 : frame->hudless_sl_view;
    u32 tag_hudless_format = use_rtx_hdr ? 0 : frame->hudless_format;
    u32 tag_hudless_usage = use_rtx_hdr ? 0 : frame->hudless_usage;
    u32 tag_hudless_flags = use_rtx_hdr ? 0 : frame->hudless_flags;
    if (use_rtx_hdr) {
        EnsureHdrResources();
        if (frame->hdr_bound_view != *frame->image_view) {
            const VkDescriptorImageInfo img_info{
                .sampler = *hdr_sampler,
                .imageView = *frame->image_view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            const VkWriteDescriptorSet write{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = nullptr,
                .dstSet = frame->hdr_desc_set,
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &img_info,
                .pBufferInfo = nullptr,
                .pTexelBufferView = nullptr,
            };
            device.GetLogical().UpdateDescriptorSets(std::span{&write, 1}, {});
            frame->hdr_bound_view = *frame->image_view;
        }
        if (use_rtx_hdr_hudless) {
            const VkFormat target_format = swapchain.GetImageFormat();
            const VkImageUsageFlags hdr_hl_usage =
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (CanStoreToFrame(device.GetPhysical(), target_format)
                     ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT)
                     : 0);
            auto& dld = device.GetLogical();
            if (!frame->hudless_hdr_image || frame->hudless_hdr_width != extent.width ||
                frame->hudless_hdr_height != extent.height ||
                frame->hudless_hdr_format != target_format) {
                frame->hudless_hdr_fb = {};
                frame->hudless_hdr_view = {};
                frame->hudless_hdr_image = memory_allocator.CreateImage({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .imageType = VK_IMAGE_TYPE_2D,
                    .format = target_format,
                    .extent = {extent.width, extent.height, 1},
                    .mipLevels = 1,
                    .arrayLayers = 1,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .tiling = VK_IMAGE_TILING_OPTIMAL,
                    .usage = hdr_hl_usage,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                });
                frame->hudless_hdr_view = dld.CreateImageView({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .image = *frame->hudless_hdr_image,
                    .viewType = VK_IMAGE_VIEW_TYPE_2D,
                    .format = target_format,
                    .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                   VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                });
                frame->hudless_hdr_width = extent.width;
                frame->hudless_hdr_height = extent.height;
                frame->hudless_hdr_format = target_format;
            }
            if (!frame->hudless_hdr_fb) {
                const VkImageView view = *frame->hudless_hdr_view;
                frame->hudless_hdr_fb = dld.CreateFramebuffer({
                    .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .renderPass = *hdr_hudless_render_pass,
                    .attachmentCount = 1,
                    .pAttachments = &view,
                    .width = extent.width,
                    .height = extent.height,
                    .layers = 1,
                });
            }
            const VkImageView src_view =
                reinterpret_cast<VkImageView>(static_cast<uintptr_t>(frame->hudless_view));
            if (frame->hudless_hdr_bound_view != src_view) {
                const VkDescriptorImageInfo img_info{
                    .sampler = *hdr_sampler,
                    .imageView = src_view,
                    .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                };
                const VkWriteDescriptorSet write{
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .pNext = nullptr,
                    .dstSet = frame->hudless_hdr_desc_set,
                    .dstBinding = 0,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    .pImageInfo = &img_info,
                    .pBufferInfo = nullptr,
                    .pTexelBufferView = nullptr,
                };
                dld.UpdateDescriptorSets(std::span{&write, 1}, {});
                frame->hudless_hdr_bound_view = src_view;
            }
            tag_hudless_image = reinterpret_cast<u64>(*frame->hudless_hdr_image);
            tag_hudless_view = reinterpret_cast<u64>(*frame->hudless_hdr_view);
            tag_hudless_format = static_cast<u32>(target_format);
            tag_hudless_usage = static_cast<u32>(hdr_hl_usage);
            tag_hudless_flags = 0;
        }
    }

    const vk::CommandBuffer cmdbuf{frame->cmdbuf};
    cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });

    const VkImage image{swapchain.CurrentImage()};
    std::array<VkPipelineStageFlags, 2> wait_stage_masks{
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
    };

    if (use_rtx_hdr) {
        wait_stage_masks = {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        };
        const VkImageMemoryBarrier src_pre{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, {}, {}, {}, src_pre);

        const VkRenderPassBeginInfo rp_begin{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = *hdr_render_pass,
            .framebuffer = *hdr_swapchain_fbs[swapchain.GetImageIndex()],
            .renderArea = {{0, 0}, extent},
            .clearValueCount = 0,
            .pClearValues = nullptr,
        };
        cmdbuf.BeginRenderPass(rp_begin, VK_SUBPASS_CONTENTS_INLINE);
        const VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(extent.width),
            .height = static_cast<float>(extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const VkRect2D scissor{{0, 0}, extent};
        cmdbuf.SetViewport(0, viewport);
        cmdbuf.SetScissor(0, scissor);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *hdr_pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *hdr_pipeline_layout, 0,
                                  std::span{&frame->hdr_desc_set, 1}, {});

        const auto hdr_out = Common::ResolveHdrOutput(
            Common::DisplayHdrMonitor::Instance().Current(), Settings::HdrMode::On,
            Settings::values.hdr_peak_luminance.GetValue(),
            Settings::values.hdr_reference_white.GetValue());
        struct HdrPush {
            float u0, v0, u1, v1;
            float paper_white;
            float peak_nits;
            float knee;
            float mode;
        } const push{
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            static_cast<float>(hdr_out.reference_white),
            static_cast<float>(hdr_out.peak_luminance),
            0.5f,
            0.0f,
        };
        cmdbuf.PushConstants(*hdr_pipeline_layout,
                             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                             sizeof(push), &push);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();

        const VkImageMemoryBarrier src_post{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, {}, {}, {}, src_post);

        if (use_rtx_hdr_hudless) {
            const VkImage src_hudless_img =
                reinterpret_cast<VkImage>(static_cast<uintptr_t>(frame->hudless_image));
            const VkImageMemoryBarrier hl_pre{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_hudless_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
            };
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, {}, {}, {}, hl_pre);

            const VkRenderPassBeginInfo hl_rp_begin{
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .pNext = nullptr,
                .renderPass = *hdr_hudless_render_pass,
                .framebuffer = *frame->hudless_hdr_fb,
                .renderArea = {{0, 0}, extent},
                .clearValueCount = 0,
                .pClearValues = nullptr,
            };
            cmdbuf.BeginRenderPass(hl_rp_begin, VK_SUBPASS_CONTENTS_INLINE);
            cmdbuf.SetViewport(0, viewport);
            cmdbuf.SetScissor(0, scissor);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *hdr_pipeline);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *hdr_pipeline_layout, 0,
                                      std::span{&frame->hudless_hdr_desc_set, 1}, {});
            cmdbuf.PushConstants(*hdr_pipeline_layout,
                                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                 sizeof(push), &push);
            cmdbuf.Draw(3, 1, 0, 0);
            cmdbuf.EndRenderPass();

            const VkImageMemoryBarrier hl_post{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_hudless_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                   VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, {}, {}, {}, hl_post);
        }
    } else {
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *frame->image,
                .subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
        };
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *frame->image,
                .subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
        };

        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, {}, {}, {}, pre_barriers);

        if (frame->width == extent.width && frame->height == extent.height) {
            cmdbuf.CopyImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
        } else if (blit_supported) {
            cmdbuf.BlitImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             MakeImageBlit(frame->width, frame->height, extent.width, extent.height),
                             VK_FILTER_LINEAR);
        } else {
            cmdbuf.CopyImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
        }

        // Transition swapchain image to PRESENT_SRC_KHR and frame->image to GENERAL with
        // BOTTOM_OF_PIPE_BIT / dstAccessMask=0 per Vulkan spec so subsequent NVN graphics submits
        // on the shared graphics queue are never stalled.
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               {}, {}, {}, post_barriers);

        if (tag_hudless_image != 0) {
            wait_stage_masks[1] |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            const VkImageMemoryBarrier hl_ready{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(tag_hudless_image)),
                .subresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, {}, {}, {},
                                   hl_ready);
        }
    }

    cmdbuf.End();

    const VkSemaphore present_semaphore = swapchain.CurrentPresentSemaphore();
    const VkSemaphore render_semaphore = swapchain.CurrentRenderSemaphore();
    const std::array wait_semaphores = {present_semaphore, *frame->render_ready};

    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 2U,
        .pWaitSemaphores = wait_semaphores.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = 1,
        .pCommandBuffers = cmdbuf.address(),
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &render_semaphore,
    };

    // Submit the image copy/blit to the swapchain
    {
#if NXN1X_DIAGNOSTICS
        QueueLockTrace::Scope queue_trace{QueueLockTrace::Owner::PresentCopy};
#endif
        std::scoped_lock submit_lock{scheduler.submit_mutex};
#if NXN1X_DIAGNOSTICS
        queue_trace.Acquired();
#endif
        switch (const VkResult result =
                    device.GetGraphicsQueue().Submit(submit_info, *frame->present_done)) {
        case VK_SUCCESS:
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
    }

    // Present
    // Count only accepted presentation requests, in both threaded and direct paths.
    // Retired/late frames and failed or out-of-date presents do not inflate FPS.
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    const NvnStreamline::HudlessImage hudless{
        tag_hudless_image, tag_hudless_view, tag_hudless_format,
        frame->width,      frame->height,    tag_hudless_usage,
        tag_hudless_flags,
    };   // mkhl
    NvnStreamline::BeforePresent(same_extent ? frame->nvn_fg_ticket : 0, frame->nvn_fg_region.data(),
                                 (tag_hudless_image && tag_hudless_view) ? &hudless : nullptr);
#endif
    const bool accepted = swapchain.Present(render_semaphore);
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    NvnStreamline::AfterPresent(frame->nvn_fg_ticket, frame->nvn_original_ticket, accepted, frame->generated);
#endif
    if (accepted) {
        (frame->generated ? generated_presents : original_presents)
            .fetch_add(1, std::memory_order_relaxed);
#if NXN1X_DIAGNOSTICS
        ReportPresentationSpacing(frame);
#endif
    }
}

#if NXN1X_DIAGNOSTICS
void PresentManager::ReportPresentationSpacing(const Frame* frame) {
    const auto now = std::chrono::steady_clock::now();
    if (perf_present_window.time_since_epoch().count() == 0) perf_present_window = now;
    const double requested_ms = double(frame->not_before_ns - perf_last_requested_ns) / 1e6;
    if (perf_last_generated && !frame->generated && requested_ms > 0.0) {
        const double gap_ms = std::chrono::duration<double, std::milli>(now - perf_last_present).count();
        ++perf_pairs;
        perf_pair_gap_ms += gap_ms;
        perf_requested_gap_ms += requested_ms;
        perf_compressed_pairs += gap_ms < requested_ms * 0.5;
    }
    perf_last_present = now;
    perf_last_requested_ns = frame->not_before_ns;
    perf_last_generated = frame->generated;
    if (std::chrono::duration<double>(now - perf_present_window).count() < 5.0) return;
    const double pairs = static_cast<double>(perf_pairs);
    LOG_INFO(Render_Vulkan, "NXN1X_PRESENT_SPACING generated_to_original_pairs={} "
        "requested_gap_avg_ms={:.3f} accepted_gap_avg_ms={:.3f} "
        "compressed_below_half_requested={} scanout_verified=false",
        perf_pairs, perf_pairs ? perf_requested_gap_ms / pairs : 0.0,
        perf_pairs ? perf_pair_gap_ms / pairs : 0.0, perf_compressed_pairs);
    perf_present_window = now;
    perf_pairs = perf_compressed_pairs = 0;
    perf_pair_gap_ms = perf_requested_gap_ms = 0.0;
}
#endif

} // namespace Vulkan
