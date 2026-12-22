#ifdef HAS_NXN1X_LSFG_ARM64
#include "video_core/renderer_vulkan/vk_lsfg_arm64.h"
#endif
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <fmt/ranges.h>

#include "common/display_hdr.h"
#include "common/logging.h"
#include <ranges>
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/npu_fg_settings.h"
#include "common/nxn1x_go.h"
#include "video_core/frame_draw_diag.h"
#include "video_core/last_work_diag.h"
#include "video_core/renderer_vulkan/vk_nxn1x_go_capture.h"
#include "core/core_timing.h"
#include "core/frontend/graphics_context.h"
#include "video_core/capture.h"
#include "video_core/gpu.h"
#include "video_core/present.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_adreno_profiler.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vulkan_debug_callback.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef NXN1X_NVN_HOST
#include "core/nvn/nvn_layer.h"
#include "video_core/renderer_vulkan/nvn_bridge_device.h"
#include "video_core/renderer_vulkan/nvn_display.h"
#include "nvnh_memory_guard.h"
#if defined(_WIN32) && defined(ARCHITECTURE_arm64)
#include "video_core/renderer_vulkan/nvn_dlss_nr.h"
#include "video_core/renderer_vulkan/nvn_streamline.h"
#include "common/dlss_fg_setting.h"
#include <windows.h>
extern "C" double nvn_fg_hold_fps();
#endif
#endif
#if NXN1X_DIAGNOSTICS
#include <string_view>
#include "common/fs/fs_util.h"
#ifdef HAS_LSFG
#include "video_core/frame_gen/lossless_dll.h"
#endif
#endif
#ifdef __ANDROID__
#include <jni.h>
#endif
namespace Vulkan {
namespace {

constexpr VkExtent2D CaptureImageSize{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
};

#ifdef HAS_LSFG
[[nodiscard]] VkExtent2D GuestExtent(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (framebuffers.empty()) {
        return VkExtent2D{};
    }

    const auto& framebuffer = framebuffers.front();
    if (framebuffer.crop_rect.IsEmpty()) {
        return VkExtent2D{.width = framebuffer.width, .height = framebuffer.height};
    }
    return VkExtent2D{
        .width = static_cast<u32>(framebuffer.crop_rect.GetWidth()),
        .height = static_cast<u32>(framebuffer.crop_rect.GetHeight()),
    };
}
#endif
#if NXN1X_DIAGNOSTICS
#if defined(HAS_LSFG) && defined(HAS_NXN1X_LSFG_ARM64)
// b102 NXN1X_LSFG_BISECT=eden: Eden's own frame generation (present/frame_gen.cpp, the path Eden uses on
// Android) instead of Arm64Lsfg::Process; lsfg_arm64.dll is never loaded. Shaders come from Lossless.dll next to
// the exe. Splits the Turnip LSFG crash between Windows Turnip with extra presented frames and NXN1X's own LSFG
// host code.
bool EdenFrameGenBisect() {
    static const bool on = [] {
        const char* const value = std::getenv("NXN1X_LSFG_BISECT");
        const bool eden = value != nullptr && std::string_view{value} == "eden";
        if (eden) {
            LOG_INFO(Render_Vulkan, "LSFG_BISECT mode=eden lossless_status={} path={}",
                     static_cast<u32>(VideoCore::FrameGen::GetInstalledLosslessStatus()),
                     Common::FS::PathToUTF8String(VideoCore::FrameGen::GetLosslessDllPath()));
        }
        return eden;
    }();
    return on;
}
#endif
#endif

constexpr VkExtent3D CaptureImageExtent{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
    .depth = VideoCore::Capture::LinearDepth,
};

constexpr VkFormat CaptureFormat = VK_FORMAT_A8B8G8R8_UNORM_PACK32;

// b93 frame stall log (release and diagnostic): the gap between the starts of two Composite calls, i.e. two guest
// frames handed to presentation. Gaps of 50 ms or more are logged with their time (first 300, then every 50th);
// every 10 s a summary gives the frame count and the gaps over 33/50/100 ms. Logging only; nothing else changes.
void NoteFrameStart() {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point previous{};
    static Clock::time_point window{};
    static u64 frames = 0;
    static u64 over33 = 0;
    static u64 over50 = 0;
    static u64 over100 = 0;
    static double max_gap_ms = 0.0;
    static u64 stalls = 0;
    const Clock::time_point now = Clock::now();
    if (previous == Clock::time_point{}) {
        previous = now;
        window = now;
        LOG_INFO(Render_Vulkan, "FRAME_STALL ready b93 threshold_ms=50 summary_s=10 "
                                "measurement=composite_start_gap");
        return;
    }
    const double gap_ms = std::chrono::duration<double, std::milli>(now - previous).count();
    previous = now;
    ++frames;
    max_gap_ms = (std::max)(max_gap_ms, gap_ms);
    if (gap_ms >= 33.0) {
        ++over33;
    }
    if (gap_ms >= 100.0) {
        ++over100;
    }
    if (gap_ms >= 50.0) {
        ++over50;
        ++stalls;
        if (stalls <= 300 || stalls % 50 == 0) {
            LOG_INFO(Render_Vulkan, "FRAME_STALL n={} gap_ms={:.1f}", stalls, gap_ms);
        }
    }
    const double seconds = std::chrono::duration<double>(now - window).count();
    if (seconds >= 10.0) {
        LOG_INFO(Render_Vulkan, "FRAME_STALL_SUMMARY window_s={:.1f} fps={:.1f} max_gap_ms={:.1f} "
                                "over33={} over50={} over100={} total_stalls={}",
                 seconds, static_cast<double>(frames) / seconds, max_gap_ms, over33, over50, over100,
                 stalls);
        window = now;
        frames = over33 = over50 = over100 = 0;
        max_gap_ms = 0.0;
    }
}

std::string GetReadableVersion(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

std::string GetDriverVersion(const Device& device) {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    const u32 version = device.GetDriverVersion();

    if (device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        const u32 major = (version >> 22) & 0x3ff;
        const u32 minor = (version >> 14) & 0x0ff;
        const u32 secondary = (version >> 6) & 0x0ff;
        const u32 tertiary = version & 0x003f;
        return fmt::format("{}.{}.{}.{}", major, minor, secondary, tertiary);
    }
    if (device.GetDriverID() == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) {
        const u32 major = version >> 14;
        const u32 minor = version & 0x3fff;
        return fmt::format("{}.{}", major, minor);
    }
    return GetReadableVersion(version);
}

std::string BuildCommaSeparatedExtensions(
    const std::set<std::string, std::less<>>& available_extensions) {
    return fmt::format("{}", fmt::join(available_extensions, ","));
}

} // Anonymous namespace

Device CreateDevice(const vk::Instance& instance, const vk::InstanceDispatch& dld, VkSurfaceKHR surface) {
    const std::vector<VkPhysicalDevice> devices = instance.EnumeratePhysicalDevices();
    const u32 device_index = Settings::values.vulkan_device.GetValue();
    if (device_index >= u32(devices.size())) {
        LOG_ERROR(Render_Vulkan, "Invalid device index {}!", device_index);
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::PhysicalDevice physical_device(devices[device_index], dld);
    return Device(*instance, physical_device, surface, dld);
}

RendererVulkan::RendererVulkan(Core::Frontend::EmuWindow& emu_window,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Tegra::GPU& gpu_,
                               std::unique_ptr<Core::Frontend::GraphicsContext> context_)
try
    : RendererBase(emu_window, std::move(context_))
    , device_memory(device_memory_)
    , gpu(gpu_)
    , library([&] {
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
        if (Core::NvnLayer::Wanted()) {
            if (auto sl = NvnStreamline::Open()) return sl;
        }
#endif
        return OpenLibrary(context.get());
    }())
    , dld()
    // Create raw Vulkan instance first
    , instance(CreateInstance(*library,
                            dld,
                            VK_API_VERSION_1_1,
                            render_window.GetWindowInfo().type,
                            Settings::values.renderer_debug.GetValue()))
    // Create debug messenger if debug is enabled
    , debug_messenger(Settings::values.renderer_debug ? CreateDebugUtilsCallback(instance)
                                                    : vk::DebugUtilsMessenger{})
    // Create surface (and start watching display HDR state before swapchain creation)
    , surface((Common::DisplayHdrMonitor::Instance().Watch(render_window.GetWindowInfo().render_surface),
               CreateSurface(instance, render_window.GetWindowInfo())))
    , device(CreateDevice(instance, dld, *surface))
    , memory_allocator(device)
    , state_tracker()
    , scheduler(device, state_tracker)
    , swapchain(*surface,
                device,
                scheduler,
               render_window.GetFramebufferLayout().width,
               render_window.GetFramebufferLayout().height)
    , present_manager(instance,
                      render_window,
                      device,
                      memory_allocator,
                      scheduler,
                      swapchain,
                      surface)
    , blit_swapchain(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_capture(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_applet(device_memory,
                  device,
                  memory_allocator,
                  present_manager,
                  scheduler,
                  PresentFiltersForAppletCapture)
    , rasterizer(render_window, gpu, device_memory, device, memory_allocator, state_tracker, scheduler)
#ifdef HAS_LSFG
    , frame_gen(memory_allocator, scheduler)
#endif
{

    AdrenoProfiler::Get().Initialize(
        device.GetDriverID() == VK_DRIVER_ID_QUALCOMM_PROPRIETARY);

    if (Settings::values.renderer_force_max_clock.GetValue() && device.ShouldBoostClocks()) {
        turbo_mode.emplace(instance, dld);
        scheduler.RegisterOnSubmit([this] { turbo_mode->QueueSubmitted(); });
    }

#ifdef HAS_NXN1X_LSFG_ARM64
    arm64_lsfg = std::make_unique<Arm64Lsfg>(*instance, device, memory_allocator, scheduler,
                                            present_manager, swapchain);
#endif
    Report();
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    NvnStreamline::Configure(device.GetPhysical(), render_window.GetWindowInfo().render_surface);
#endif
#ifdef NXN1X_NVN_HOST
    // Last: nothing below can throw, so Detach in the destructor always matches (NVN_HOST_BRIDGE.md 4.3)
    NvnBridge::Attach(*instance, dld.vkGetInstanceProcAddr, device, scheduler, rasterizer.GetPipelineCache());
#endif
} catch (const vk::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Vulkan initialization failed with error: {}", exception.what());
    throw std::runtime_error{fmt::format("Vulkan initialization error {}", exception.what())};
}

RendererVulkan::~RendererVulkan() {
    present_manager.NotifyShutdown();
    present_manager.StopThread();
#ifdef NXN1X_NVN_HOST
    if (nvn_composite_failed) {
        // A failed composite may have recorded a copy without flushing it.
        // Drain it while all source/output images are still alive. Never mark
        // its tick complete or recycle an unsignalled presentation frame.
        scheduler.RegisterOnSubmit([] {});
        scheduler.Shutdown();
        std::scoped_lock lock{scheduler.submit_mutex};
        void(device.GetLogical().WaitIdle());
    }
    NvnDisplay::Shutdown(); // the NVN layer's presents still held go back to the game
    NvnBridge::Detach();
#endif
    if (go_capture) go_capture->Stop();
#ifdef HAS_NXN1X_LSFG_ARM64
    arm64_lsfg.reset();
#endif
    scheduler.RegisterOnSubmit([] {});
    // Exits used to end in an uncaught vk::Exception (abort) from a failed teardown submission.
#ifdef NXN1X_NVN_HOST
    if (!nvn_composite_failed)
#endif
        scheduler.Shutdown();
    VkResult idle_result = VK_SUCCESS;
    {
        std::scoped_lock lock{scheduler.submit_mutex};
        idle_result = device.GetLogical().WaitIdle();
    }
#ifdef NXN1X_NVN_HOST
    NvnBridge::FinishShutdown(idle_result);
#else
    (void)idle_result;
#endif
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    NvnDlssNr::Shutdown();
    if (NvnStreamline::Active()) {
        NvnStreamline::Shutdown();
    }
#endif
    go_capture.reset();
}

VideoCore::RendererPerformanceStats RendererVulkan::GetPerformanceStats() const {
    const auto [used, budget] = memory_allocator.GetDeviceLocalBudget();
    return {present_manager.GetPresentationCounts(), used, budget, budget != 0};
}

void RendererVulkan::Composite(std::span<const Tegra::FramebufferConfig> framebuffers) {
#ifdef NXN1X_NVN_HOST
    if (nvnh_guard_enabled()) {
        try {
            if (!nvnh_memory_stopped()) CompositeImpl(framebuffers);
            if (!nvnh_memory_stopped()) {
                NvnDisplay::Finish(framebuffers);
                return;
            }
        } catch (const vk::Exception& error) {
            const auto result = error.GetResult();
            if (result != VK_ERROR_OUT_OF_HOST_MEMORY && result != VK_ERROR_OUT_OF_DEVICE_MEMORY) throw;
            // The allocator already records local policy versus raw Vulkan
            // failure. Retain that first reason; an unclassified OOM is not
            // evidence that vkAllocateMemory itself returned it.
            nvnh_memory_latch(NVNH_STOP_INTERNAL, result, "Vulkan compositor allocation", 0);
        } catch (const std::bad_alloc&) {
            nvnh_memory_latch(NVNH_STOP_INTERNAL, 0, "Vulkan compositor host allocation", 0);
        }
        nvn_composite_failed = true;
        present_manager.StopForMemoryPressure();
        // Keep recorded-copy tickets and borrowed frames owned until shutdown.
        // Finish/Present would incorrectly publish partially composed work.
        nvnh_guard_notify();
        return;
    }
    SCOPE_EXIT { NvnDisplay::Finish(framebuffers); };
#endif
    CompositeImpl(framebuffers);
}

namespace {
// Go diagnostics (12-04): which way a composite went while the phone asks for video, logged when it changes
struct GoCompositeState {
    bool compact{};
    bool shown{};
    int image_format{};
    int view_format{};
    bool hdr{};
    int frame_format{};
    bool capture{};
    const char* route{};
    bool operator==(const GoCompositeState&) const = default;
};

void LogGoComposite(const GoCompositeState& state) {
    static GoCompositeState last{};
    if (state == last) {
        return;
    }
    last = state;
    LOG_INFO(Render_Vulkan,
             "Go composite: compact={} shown={} image_format={} view_format={} hdr={} frame_format={} "
             "capture={} route={}",
             state.compact, state.shown, state.image_format, state.view_format, state.hdr,
             state.frame_format, state.capture, state.route);
}

// Go compact frames are never presented, only captured (8-bit RGBA/BGRA only), so they are drawn in 8-bit
// SDR whatever the swapchain is: BGRA8 like an SDR swapchain, RGBA8 if BGRA8 lacks a needed feature
VkFormat GoCompactFormat(const Device& device) {
    static const VkFormat format = [&device] {
        constexpr VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT;
        const auto features =
            device.GetPhysical().GetFormatProperties(VK_FORMAT_B8G8R8A8_UNORM).optimalTilingFeatures;
        const VkFormat chosen =
            (features & need) == need ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
        LOG_INFO(Render_Vulkan, "Go compact frames drawn in SDR format {}", static_cast<int>(chosen));
        return chosen;
    }();
    return format;
}
} // namespace

void RendererVulkan::CompositeImpl(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (present_manager.HasFailed())
        return;
#ifdef NXN1X_NVN_HOST
    if (!framebuffers.empty()) {
        Core::NvnLayer::OnFrame(); // a game that draws before calling nvnBootstrapLoader goes to Emulation (NVN_HOST_BRIDGE.md 4.6)
    }
#endif
    NoteFrameStart();
    VideoCommon::LastWorkDiag::NotePresent();
    {
        // frmdiag: the image this frame shows, after its draws (video_core/frame_draw_diag.h)
        namespace Diag = VideoCommon::FrameDrawDiag;
        if (Diag::Active()) [[unlikely]] {
            const u64 frame = Diag::shown_frames.load(std::memory_order_relaxed);
            for (const auto& framebuffer : framebuffers) {
                LOG_INFO(Render_Vulkan,
                         "frmdiag: ===== frame {} shows image at device address {:#x}, {}x{}, "
                         "after {} draws",
                         frame, framebuffer.address, framebuffer.width, framebuffer.height,
                         Diag::draws_in_frame.load(std::memory_order_relaxed));
            }
        }
        if (Diag::Get().period != 0) {
            Diag::shown_frames.fetch_add(1, std::memory_order_relaxed);
            Diag::draws_in_frame.store(0, std::memory_order_relaxed);
        }
    }
#if NXN1X_DIAGNOSTICS
    const auto perf_begin = std::chrono::steady_clock::now();
    double frame_wait_ms = 0.0;
    SCOPE_EXIT { ReportFrameTiming(perf_begin, frame_wait_ms); };
#endif
    SCOPE_EXIT {
        render_window.OnFrameDisplayed();
    };

    RenderAppletCaptureLayer(framebuffers);

    // Periodic GPU memory report (every ~1200 presented frames) to track memory growth.
    static u64 composite_count = 0;
    if (++composite_count % 1200 == 0) {
        memory_allocator.LogBudget();
    }

    const bool compact = Nxn1xGo::IsCompactActive();
    if (compact != go_compact) {
        go_compact = compact;
        present_manager.ResetRemotePacing();
        if (go_capture) go_capture->Reset();
#ifdef HAS_NXN1X_LSFG_ARM64
        arm64_lsfg->Reset();
#endif
    }
    auto output_layout = render_window.GetFramebufferLayout();
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    // Keep the original picture and letterbox at game resolution through DLSS-G.
    // Use integer WSI stretch only when the complete picture already fits exactly.
    if (!compact && Settings::CurrentProgramIsSwitch2() && swapchain.CanScalePresent() &&
        framebuffers.size() == 1 && Settings::dlss_nr.GetValue() && nvn_fg_hold_fps() > 0) {
        const auto& fb = framebuffers.front();
        auto& rect = output_layout.screen;
        const auto hwnd = static_cast<HWND>(render_window.GetWindowInfo().render_surface);
        MONITORINFO monitor{sizeof(MONITORINFO)};
        if (fb.nvn_image && fb.nvn_ticket && !fb.nvn_scaled_2x &&
            static_cast<unsigned>(fb.transform_flags) == 0 &&
            (fb.crop_rect.IsEmpty() || (fb.crop_rect.left == 0 && fb.crop_rect.top == 0 &&
             fb.crop_rect.right == int(fb.width) && fb.crop_rect.bottom == int(fb.height))) &&
            fb.height >= Layout::ScreenDocked::Height && rect.GetWidth() == 2 * fb.width &&
            rect.GetHeight() == 2 * fb.height &&
            ((output_layout.width | output_layout.height | rect.left | rect.top) & 1) == 0 &&
            hwnd && GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL), &monitor) &&
            output_layout.width == u32(monitor.rcMonitor.right - monitor.rcMonitor.left) &&
            output_layout.height == u32(monitor.rcMonitor.bottom - monitor.rcMonitor.top)) {
            output_layout.width /= 2;
            output_layout.height /= 2;
            rect = {rect.left / 2, rect.top / 2, rect.right / 2, rect.bottom / 2};
        }
    }
#endif
    if (compact) {
        output_layout.width = NXN1X_GO_WIDTH;
        output_layout.height = NXN1X_GO_HEIGHT;
        output_layout.screen = {0, 0, NXN1X_GO_WIDTH, NXN1X_GO_HEIGHT};
    }
    if (!go_capture && Nxn1xGo::VideoDemand().enabled) {
        try { go_capture = std::make_unique<Nxn1xGoCapture>(device, memory_allocator, scheduler); }
        catch (const std::exception& e) {
            // Remote capture allocation never terminates emulation.
            LOG_WARNING(Render_Vulkan, "Go capture could not be created: {}", e.what());
        }
        catch (...) {
            LOG_WARNING(Render_Vulkan, "Go capture could not be created");
        }
    }
    // Go compact: the frame's own SDR format (view and image); UNDEFINED = the swapchain's, as before
    const VkFormat compact_format = compact ? GoCompactFormat(device) : VK_FORMAT_UNDEFINED;
    const bool go_demand = Nxn1xGo::VideoDemand().enabled != 0;
    const auto log_go_route = [&](const char* route) {
        if (!go_demand) {
            return;
        }
        LogGoComposite({compact, render_window.IsShown(),
                        static_cast<int>(swapchain.GetImageFormat()),
                        static_cast<int>(swapchain.GetImageViewFormat()), swapchain.IsHdr(),
                        static_cast<int>(compact ? compact_format : swapchain.GetImageFormat()),
                        go_capture != nullptr, route});
    };
    if (!render_window.IsShown() && !compact) {
        log_go_route("hidden (no capture)");
#ifdef HAS_NXN1X_LSFG_ARM64
        arm64_lsfg->Reset();
#endif
        return;
    }

    RenderScreenshot(framebuffers);
#if NXN1X_DIAGNOSTICS
    const auto frame_wait_begin = std::chrono::steady_clock::now();
#endif
    Frame* frame = present_manager.GetRenderFrame();
    if (!frame) {
        log_go_route("no render frame");
        return;
    }
#if NXN1X_DIAGNOSTICS
    frame_wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - frame_wait_begin).count();
#endif

    scheduler.RequestOutsideRenderPassOperationContext();
    // PQ the game encoded itself passes through: the NVN host layer's RGB10A2 image, or in the
    // emulated path a native image the game presents as RGB10A2 in BT.2020 PQ (told HDR)
    const bool emulated_pq = framebuffers.size() == 1 && framebuffers.front().nvn_image == 0 &&
                             framebuffers.front().pixel_format ==
                                 Service::android::PixelFormat::Rgba1010102 &&
                             framebuffers.front().color_space == Tegra::ColorSpace::RGB2020_PQ;
    const bool nvn_pq = framebuffers.size() == 1 && framebuffers.front().nvn_image != 0 &&
                        (framebuffers.front().nvn_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                         framebuffers.front().nvn_format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    // A compact frame is SDR and never presented: no HDR10 routing for it
    frame->is_native_hdr_pq = !compact && swapchain.IsHdr() && Settings::CurrentProgramIsSwitch2() &&
                              (nvn_pq || emulated_pq);
    if (!compact && swapchain.IsHdr()) {
        static int last_hdr_route = -1;
        const int route = frame->is_native_hdr_pq ? 1 : 0;
        if (route != last_hdr_route) {
            last_hdr_route = route;
            LOG_INFO(Render_Vulkan, "HDR10 routing active: {} (Switch2={}, nvn_format={})",
                     route ? "Native HDR10 PQ passthrough" : "RTX HDR SDR-to-HDR10 expansion",
                     Settings::CurrentProgramIsSwitch2(),
                     framebuffers.empty() ? 0u : framebuffers.front().nvn_format);
        }
    }
    blit_swapchain.DrawToFrame(device, rasterizer, frame, framebuffers,
                               output_layout, swapchain.GetImageCount(),
                               compact ? compact_format : swapchain.GetImageViewFormat(),
                               compact_format);


#ifdef HAS_NXN1X_LSFG_ARM64
#if NXN1X_DIAGNOSTICS
    if (!EdenFrameGenBisect())
#endif
    if (!NvnStreamline::Active() && arm64_lsfg->Process(frame, output_layout, blit_swapchain,
                            GuestExtent(framebuffers), go_capture.get(), compact,
                            compact_format)) {
        log_go_route("LSFG handled");
        gpu.RendererFrameEndNotify();
        rasterizer.TickFrame();
        AdrenoProfiler::Get().FrameEnd();
        return;
    }
#endif
#if NXN1X_DIAGNOSTICS
#if defined(HAS_LSFG) && defined(HAS_NXN1X_LSFG_ARM64)
    // Same as the Eden block below, which the ARM64 build compiles out.
    if (!NvnStreamline::Active() && EdenFrameGenBisect()) {
        void(frame_gen.WantedGenerations(present_manager.MaxExtraFrames()));

        frame_gen.Process(device, frame, swapchain.GetImageFormat(), GuestExtent(framebuffers));

        const size_t generated_frames = frame_gen.GeneratedFrameCount();
        static u64 eden_composites = 0;
        static u64 eden_generated = 0;
        eden_generated += generated_frames;
        if (++eden_composites % 600 == 1) {
            LOG_INFO(Render_Vulkan, "LSFG_BISECT mode=eden composites={} generated={}",
                     eden_composites, eden_generated);
        }
        for (size_t generation = 0; generation < generated_frames; ++generation) {
            Frame* generated = present_manager.GetRenderFrame();
            if (!generated)
                return;
            blit_swapchain.PrepareFrame(device, generated, render_window.GetFramebufferLayout());
            frame_gen.GenerateInto(device, generated, generation);
            scheduler.Flush(*generated->render_ready);
            present_manager.Present(generated);
        }
    }
#endif
#endif
#if defined(HAS_LSFG) && !defined(HAS_NXN1X_LSFG_ARM64)
        void(frame_gen.WantedGenerations(present_manager.MaxExtraFrames()));

        frame_gen.Process(device, frame, swapchain.GetImageFormat(), GuestExtent(framebuffers));

        const size_t generated_frames = frame_gen.GeneratedFrameCount();
        for (size_t generation = 0; generation < generated_frames; ++generation) {
            Frame* generated = present_manager.GetRenderFrame();
            if (!generated)
                return;
            blit_swapchain.PrepareFrame(device, generated, render_window.GetFramebufferLayout());
            frame_gen.GenerateInto(device, generated, generation);
            scheduler.Flush(*generated->render_ready);
            present_manager.Present(generated);
        }
#endif

    log_go_route("Single");
    if (go_capture) {
        go_capture->Single(frame, compact ? compact_format : swapchain.GetImageFormat(), output_layout);
    }
#ifdef NXN1X_NVN_HOST
    // Optional capture catches its own failures; an allocator policy stop is
    // still terminal and must be observed before publishing this composite.
    if (nvnh_memory_stopped()) return;
#endif
    s64 original_due_ns = 0;

#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    if (!compact && framebuffers.size() == 1 && framebuffers.front().nvn_image)
        frame->nvn_original_ticket = framebuffers.front().nvn_ticket;
    // optfill (NPARK 11-22: "optical interpolation needs no frame number"): it only needs the two composited pictures in a row, so a present that carries no NVN ticket
    // (Donkey Kong Bananza: no optical frame in any run) gets one of its own, counted per composited original in a space of its own (bit 62) so PresentOpticalFrames' 'the
    // next original' check holds; DLSS-G (nvn_fg_ticket) is not given one. NXN1X_OPTFILL_ANY=0: only presents with an NVN ticket, as before
    { static int any = -1; if (any < 0) { const char *e = std::getenv("NXN1X_OPTFILL_ANY"); any = !(e && *e == '0'); }
      static u64 own; if (!frame->nvn_original_ticket && !compact && any) { frame->nvn_original_ticket = (1ull << 62) | ++own;
          if (own == 1) LOG_INFO(Render_Vulkan, "optfill: presents without an NVN ticket ({} layers) get their own original number for optical interpolation (NXN1X_OPTFILL_ANY=0 off)", framebuffers.size()); } }
    { // optdiag (DK Bananza 11-22: no optical interpolation in any DK run, no "Optical schedule" line): which gate keeps a present from it, every 600 presents
      static u64 n, c_compact, c_count, c_img, c_tick, c_storage; n++;
      if (compact) c_compact++; else if (framebuffers.size() != 1) c_count++; else if (!framebuffers.front().nvn_image) c_img++; else if (!framebuffers.front().nvn_ticket) c_tick++;
      if (!frame->storage_view) c_storage++;
      if (n % 600 == 0) { LOG_INFO(Render_Vulkan, "optdiag: last 600 presents: compact {}, layers != 1 {} (now {}), no NVN image {}, no ticket {}, no storage view {}", c_compact, c_count, framebuffers.size(), c_img, c_tick, c_storage);
          c_compact = c_count = c_img = c_tick = c_storage = 0; } }
    if (NvnStreamline::Active() && !compact && framebuffers.size() == 1 &&
        output_layout.screen.right <= frame->width && output_layout.screen.bottom <= frame->height &&
        !output_layout.screen.IsEmpty()) {
        const auto& fb = framebuffers.front();
        // fgcrop (NPARK 12-07, Mario Kart World: a 3840x2160 image shown as its top-left 2560x1440): DLSS-G sees the composited screen
        // rectangle, which is the crop scaled; a crop from the top-left corner is the whole picture the game shows (mkw-recomp vk_framegen.c
        // takes the crop rectangle the same way)
        if (fb.nvn_image && static_cast<unsigned>(fb.transform_flags) == 0 &&
            (fb.crop_rect.IsEmpty() || (fb.crop_rect.left == 0 && fb.crop_rect.top == 0)))
        {
            frame->nvn_fg_ticket = fb.nvn_ticket;
            const auto& rect = output_layout.screen;
            frame->nvn_fg_region = {rect.top, rect.left, rect.GetWidth(), rect.GetHeight()};
            DrawHudless(frame, fb, output_layout);   // mkhl: the picture without the HUD, when the game module made one for this ticket
        } else if (fb.nvn_ticket && (fb.nvn_ticket % 120 == 1)) {
            LOG_INFO(Render_Vulkan, "DLSS-G geometry: transform={} crop=({},{})-({},{}) image={}x{}",
                     unsigned(fb.transform_flags), fb.crop_rect.left, fb.crop_rect.top,
                     fb.crop_rect.right, fb.crop_rect.bottom, fb.width, fb.height);
        }
    }
    original_due_ns = PresentOpticalFrames(frame, output_layout);
#endif
    scheduler.Flush(*frame->render_ready);
    if (compact) present_manager.DiscardRenderedFrame(frame);
    else present_manager.Present(frame, original_due_ns);
    scheduler.DispatchWork();

    gpu.RendererFrameEndNotify();
    rasterizer.TickFrame();
    AdrenoProfiler::Get().FrameEnd();
}

#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
// mkhl (NPARK 12-07, Mario Kart World DLSS-G): the module re-records the game's last pass from the picture before the HUD; this composites
// that picture exactly as the frame (same layout, filters and HDR route) so DLSS-G gets it in the frame's space as kBufferTypeHUDLessColor
void RendererVulkan::DrawHudless(Frame* frame, const Tegra::FramebufferConfig& fb, const Layout::FramebufferLayout& layout) {
    frame->hudless_image = frame->hudless_view = frame->hudless_sl_view = 0;
    frame->hudless_format = frame->hudless_usage = frame->hudless_flags = 0;
    NvnStreamline::HudlessImage src{};
    if (!NvnStreamline::HudlessOf(fb.nvn_ticket, src) || !src.image) return;
    const u32 scale = fb.nvn_scaled_2x ? 2 : 1;
    if (src.width != fb.width * scale || src.height != fb.height * scale || frame->index >= hudless_frames.size()) {
        static bool said;
        if (!said) { said = true; LOG_WARNING(Render_Vulkan, "mkhl: picture without the HUD {}x{} does not match the window texture {}x{} (frame slot {}): not used", src.width, src.height, fb.width * scale, fb.height * scale, frame->index); }
        return;
    }
    const VkImage image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(src.image));
    VkImageView view = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(src.view));
    if (!view) {
        for (const auto& entry : hudless_views) {
            if (entry.image == src.image && entry.format == src.format &&
                entry.width == src.width && entry.height == src.height && entry.view) {
                view = *entry.view;
                break;
            }
        }
    }
    if (!view) {
        auto slot = std::ranges::find_if(hudless_views, [](const auto& e) { return !e.view; });
        if (slot == hudless_views.end()) {
            scheduler.Finish();   // the module made more than 8 pictures (a resize): the old views may still be read
            for (auto& e : hudless_views) { e = {}; }
            slot = hudless_views.begin();
        }
        VkFormat view_format = static_cast<VkFormat>(src.format);
        if (view_format == VK_FORMAT_R8G8B8A8_SRGB) view_format = VK_FORMAT_R8G8B8A8_UNORM;
        else if (view_format == VK_FORMAT_B8G8R8A8_SRGB) view_format = VK_FORMAT_B8G8R8A8_UNORM;
        else if (view_format == VK_FORMAT_A8B8G8R8_SRGB_PACK32) view_format = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        slot->image = src.image;
        slot->format = src.format;
        slot->width = src.width;
        slot->height = src.height;
        slot->view = device.GetLogical().CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = view_format,
            .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        });
        view = *slot->view;
    }
    // the module drew it as a color attachment in GENERAL; the composite samples it
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([image](vk::CommandBuffer cmdbuf) {
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, barrier);
    });
    if (!blit_hudless)
        blit_hudless = std::make_unique<BlitScreen>(device_memory, device, memory_allocator, present_manager, scheduler, PresentFiltersForDisplay);
    const FramebufferTextureInfo info{image, view, fb.width, fb.height, src.width, src.height};
    // one picture slot per frame slot: a frame slot is reused only after its present, so DLSS-G has read it by then
    Frame& hf = hudless_frames[frame->index];
    hf.is_native_hdr_pq = frame->is_native_hdr_pq;
    NvnDisplay::OverrideFrame(&info);
    SCOPE_EXIT {
        NvnDisplay::OverrideFrame(nullptr);
    };
    blit_hudless->DrawToFrame(device, rasterizer, &hf, std::span(&fb, 1), layout, swapchain.GetImageCount(),
                              swapchain.GetImageViewFormat(), frame->override_format);
    if (hf.width != frame->width || hf.height != frame->height || !hf.image) return;
    const bool has_storage = static_cast<bool>(hf.storage_view);
    const VkImageView sl_view = has_storage ? *hf.storage_view : *hf.image_view;
    const VkFormat sl_format =
        has_storage ? (hf.override_format ? hf.override_format : swapchain.GetImageFormat())
                    : swapchain.GetImageViewFormat();
    frame->hudless_image = reinterpret_cast<u64>(*hf.image);
    frame->hudless_view = reinterpret_cast<u64>(*hf.image_view);
    frame->hudless_sl_view = reinterpret_cast<u64>(sl_view);
    frame->hudless_format = static_cast<u32>(sl_format);
    frame->hudless_usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        (has_storage ? static_cast<u32>(VK_IMAGE_USAGE_STORAGE_BIT) : 0U);
    frame->hudless_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
}

extern "C" int dm_sdk_ounce(void);
s64 RendererVulkan::PresentOpticalFrames(Frame* original, const Layout::FramebufferLayout& layout) {
    using Clock = std::chrono::steady_clock;
    const auto now = Clock::now();
    const u64 ticket = original->nvn_original_ticket;
    static u64 od_n, od_tick, od_view, od_target, od_flow; // optdiag: why a present had no optical frames (every 600 calls)
    if (++od_n % 600 == 0) { LOG_INFO(Render_Vulkan, "optdiag: last 600 optical calls: no original ticket {}, no storage view {}, target 0 (frame generation off or DLSS-G only) {}, no optical flow {}", od_tick, od_view, od_target, od_flow); od_tick = od_view = od_target = od_flow = 0; }
    if (!ticket) od_tick++; else if (!original->storage_view) od_view++;
    // opthold (FE Fortune's Weave 11-22): the game's first present is 10-bit (VkFormat 64), the next ones 8-bit sRGB, so the output copy image is
    // made again at present 2, while frame generation started at present 1. It waits until the output has kept its size and format for
    // NXN1X_OPT_HOLD originals (default 8; 0 = no wait), and starts again after each change. FE's device lost with frame generation on still
    // occurred with this alone (NPARK 12:04 run): open, docs/RELEASE_2026-11-22.md
    { static const unsigned hold = [] { const char* e = std::getenv("NXN1X_OPT_HOLD"); return e && *e ? unsigned(std::strtoul(e, nullptr, 10)) : 8u; }();
      static u64 seen_gen = ~0ull; static unsigned steady = 0; static int said = 0;
      const u64 gen = NvnDisplay::Generation();
      if (gen != seen_gen) { seen_gen = gen; steady = 0;
          if (optical_flow) { scheduler.Finish(); optical_flow.reset(); }
          flow_extent = {}; // made again at the next original
          if (said < 6) { said++; LOG_INFO(Render_Vulkan, "opthold: NVN output copy image {} made: frame generation waits {} originals (NXN1X_OPT_HOLD)", gen, hold); } }
      if (ticket && steady < hold) { steady++;
          optical_cadence = {}; optical_budget = {}; flow_due_ns = 0; flow_last_ticket = 0;
          return 0; } }
    if (!ticket || !original->storage_view) {
        optical_cadence = {};
        optical_budget = {};
        flow_due_ns = 0;
        flow_last_ticket = 0;
        return 0;
    }
    if (ticket == optical_cadence.ticket) return 0;
    optical_cadence.Observe(ticket, now);
    unsigned target = NvnStreamline::OpticalTarget(original->nvn_fg_ticket);
    const s64 start = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    // fg2x (NPARK 11-29: "it does not work too often"; Longshot gpu/vk/vk_framegen.cpp as the model): when the originals run at a whole fraction of the
    // target (30 for 60, 60 for 120), every original gets the same number of in-between frames, spaced evenly over the originals' own interval, about
    // one original behind the game. Before, the frames only filled the target's slots the originals left (60 - 50 fps: 10 a second, at uneven times), and a
    // Switch 1 game had to run near 60 for a 120 target. Originals more than 100 ms apart (loading) get none. Between whole fractions (45 for 60) the fill
    // below stays. Only with NXN1X_FG_FIXED=1
    // Off unless NXN1X_FG_FIXED=1: optical interpolation is a fallback only, and an XC3 boot hung once it ran 2 frames per original at a 120 target
    static const bool fixed_on = [] { const char* e = std::getenv("NXN1X_FG_FIXED"); return e && *e == '1'; }();
    constexpr s64 fixed_gap_ns = 100000000;
    const s64 fixed_elapsed = start - fixed_prev_ns;
    const bool fixed_next = fixed_prev_ticket && ticket == fixed_prev_ticket + 1 && fixed_elapsed > 0 && fixed_elapsed <= fixed_gap_ns;
    fixed_interval_ns = fixed_next ? (fixed_interval_ns ? (fixed_interval_ns * 3 + fixed_elapsed) / 4 : fixed_elapsed) : 0;
    fixed_prev_ns = start;
    fixed_prev_ticket = ticket;
    unsigned fixed_mult = 0;
    if (fixed_on && target && fixed_interval_ns) {
        // the whole multiple of the originals' rate that the target allows (1 % slack for 29.97 / 59.94), at most 4
        const double ratio = double(target) * double(fixed_interval_ns) / 1e9;
        fixed_mult = unsigned(std::clamp(std::floor(ratio * 1.01), 1.0, 4.0));
        if (fixed_mult < 2) fixed_mult = 0;
    }
    if (!dm_sdk_ounce() && !fixed_mult) {
        // Switch 1, fill mode: only 60 -> 120 (a fill below 120 interleaved originals and made frames unevenly)
        if (target < 120 || optical_cadence.fps < 50.0) {
            target = 0;
        }
    }
    if (fixed_mult != fixed_mult_last) {
        LOG_INFO(Render_Vulkan, "fg2x: {} (target {} fps, originals every {:.1f} ms; NXN1X_FG_FIXED=1 on)",
                 fixed_mult ? fmt::format("{} frames per original, evenly spaced", fixed_mult) : std::string("fill up to the target"),
                 target, fixed_interval_ns / 1e6);
        fixed_mult_last = fixed_mult;
    }
    if (optical_budget.target != target || ticket != optical_budget.ticket + 1 ||
        start - optical_budget.previous_ns > 250000000) {
        flow_due_ns = 0;
        flow_last_ticket = 0;
    }
    const unsigned fill_requested = optical_budget.Advance(ticket, start, target);
    const unsigned requested = fixed_mult ? fixed_mult - 1 : fill_requested;
    if (!target) { od_target++;
        flow_last_ticket = 0;
        return 0;
    }
    const VkFormat format = swapchain.GetImageFormat();
    if (flow_extent.width != original->width || flow_extent.height != original->height ||
        flow_format != format) {
        if (optical_flow) scheduler.Finish();
        flow_extent = {original->width, original->height};
        flow_format = format;
        optical_flow.reset();
        try {
            optical_flow = std::make_unique<Fsr3FrameGen>(device, memory_allocator, flow_extent, format);
        } catch (const vk::Exception& error) {
            if (error.GetResult() == VK_ERROR_DEVICE_LOST || error.GetResult() == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                error.GetResult() == VK_ERROR_OUT_OF_HOST_MEMORY) throw;
            LOG_WARNING(Render_Vulkan, "Optical flow unavailable for format {} at {}x{}: {}",
                        int(format), flow_extent.width, flow_extent.height, error.what());
        }
        flow_last_ticket = 0;
    }
    if (!optical_flow) { od_flow++; return 0; }
    scheduler.RequestOutsideRenderPassOperationContext();
    const bool consecutive = flow_last_ticket && ticket == flow_last_ticket + 1;
    flow_last_ticket = ticket;
    optical_flow->Process(device, scheduler, *original->image, *original->image_view, ticket,
                          consecutive && requested);
    if (!consecutive) return 0;

    // fill: the target's slot; fg2x: the originals' own interval split evenly
    const s64 spacing = fixed_mult ? fixed_interval_ns / fixed_mult : 1000000000LL / target;
    // Anchor successive groups to presentation time. Bound the lead so a run of
    // fast originals cannot accumulate latency or throttle native rendering.
    const s64 first_due = std::clamp(flow_due_ns + spacing, start, start + spacing);
    unsigned submitted = 0;
    flow_requested += requested;
    for (unsigned i = 1; i <= requested && optical_flow->IsReady(); ++i) {
        PresentManager::FrameMiss why{};
        Frame* extra = present_manager.TryGetRenderFrame(layout.width, layout.height, &why);
        if (!extra) {
            flow_misses[static_cast<unsigned>(why)] += requested - submitted;
            break;
        }
        extra->is_native_hdr_pq = original->is_native_hdr_pq;
        optical_flow->Generate(device, scheduler, *extra->image, *extra->storage_view,
                               float(i) / float(requested + 1), 1.f);
        scheduler.Flush(*extra->render_ready);
        present_manager.Present(extra, first_due + spacing * submitted, true);
        scheduler.DispatchWork();
        ++submitted;
    }
    if (!fixed_mult) optical_budget.RetryOne(requested - submitted);
    flow_submitted += submitted;
    if (submitted) original->nvn_fg_ticket = 0;
    if (now - flow_report >= std::chrono::seconds(2)) {
        LOG_INFO(Render_Vulkan, "Optical schedule target={} original={:.2f} requested={} submitted={} misses(lock/empty/size-or-view/fence)={}/{}/{}/{}",
                 target, optical_cadence.fps, flow_requested, flow_submitted,
                 flow_misses[0], flow_misses[1], flow_misses[2], flow_misses[3]);
        flow_report = now;
        flow_requested = flow_submitted = 0;
        flow_misses = {};
    }
    if (!fixed_mult && !requested && optical_cadence.fps > target * 1.01) {
        flow_due_ns = start;
        return 0;
    }
    flow_due_ns = first_due + spacing * submitted;
    return flow_due_ns;
}
#endif

#if NXN1X_DIAGNOSTICS
void RendererVulkan::ReportFrameTiming(std::chrono::steady_clock::time_point start,
                                     double wait_ms) {
    const auto now = std::chrono::steady_clock::now();
    static const bool stall_timing = [] {
        const char* value = std::getenv("EDEN_GPU_STALL_TRACE");
        const bool on = value && value[0] == '1' && value[1] == '\0';
        LOG_INFO(Render_Vulkan, "GPU_FRAME_GAP_TRACE enabled={} threshold_us=100000 "
                               "clock=steady_epoch_us measurement=composite_start_gap scanout=false", on);
        return on;
    }();
    if (stall_timing) {
        static thread_local const RendererVulkan* owner{};
        static thread_local std::chrono::steady_clock::time_point previous_start{};
        static thread_local u64 events{};
        if (owner != this) {
            owner = this;
            previous_start = {};
            events = 0;
        }
        const auto us = [](auto time) {
            return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
        };
        const s64 gap_us = us(start) - us(previous_start);
        if (previous_start.time_since_epoch().count() != 0 && gap_us >= 100'000) {
            ++events;
            if (events <= 128 || events % 128 == 0) {
                LOG_WARNING(Render_Vulkan,
                            "GPU_FRAME_GAP event={} previous_begin_us={} begin_us={} end_us={} "
                            "gap_us={} composite_us={} frame_pool_wait_ms={:.3f} logical_tick={} "
                            "measurement=composite_start_gap scanout=false log_first=128 then_every=128",
                            events, us(previous_start), us(start), us(now), gap_us, us(now) - us(start),
                            wait_ms, scheduler.CurrentTick());
            }
        }
        previous_start = start;
    }
    const auto counts = present_manager.GetPresentationCounts();
    const auto mode = static_cast<u32>(Settings::npu_fg_mode.GetValue());
    if (perf_window.time_since_epoch().count() == 0 || mode != perf_npu_mode) {
        perf_window = now;
        perf_presents = counts;
        perf_npu_mode = mode;
        perf_composites = 0;
        perf_wait_ms = perf_wait_max_ms = perf_composite_ms = 0.0;
        return;
    }
    ++perf_composites;
    perf_wait_ms += wait_ms;
    perf_wait_max_ms = std::max(perf_wait_max_ms, wait_ms);
    perf_composite_ms += std::chrono::duration<double, std::milli>(now - start).count();
    const double seconds = std::chrono::duration<double>(now - perf_window).count();
    if (seconds < 5.0) return;
    const double originals = static_cast<double>(counts.original - perf_presents.original);
    const double generated = static_cast<double>(counts.generated - perf_presents.generated);
    const double samples = static_cast<double>(perf_composites);
    LOG_INFO(Render_Vulkan, "NXN1X_PRESENT mode={} window_s={:.3f} composite_fps={:.2f} "
        "original_present_fps={:.2f} generated_present_fps={:.2f} total_present_fps={:.2f} "
        "frame_pool_wait_avg_ms={:.3f} frame_pool_wait_max_ms={:.3f} composite_cpu_avg_ms={:.3f} "
        "accepted_present_requests=true scanout_verified=false",
        mode, seconds, samples / seconds, originals / seconds, generated / seconds,
        (originals + generated) / seconds, perf_wait_ms / samples,
        perf_wait_max_ms, perf_composite_ms / samples);
    perf_window = now;
    perf_presents = counts;
    perf_composites = 0;
    perf_wait_ms = perf_wait_max_ms = perf_composite_ms = 0.0;
}
#endif

void RendererVulkan::Report() const {
    using namespace Common::Literals;
    const std::string vendor_name{device.GetVendorName()};
    const std::string model_name{device.GetModelName()};
    const std::string driver_version = GetDriverVersion(device);
    const std::string driver_name = fmt::format("{} {}", vendor_name, driver_version);

    const std::string api_version = GetReadableVersion(device.ApiVersion());

    const std::string extensions = BuildCommaSeparatedExtensions(device.GetAvailableExtensions());

    const auto available_vram = static_cast<f64>(device.GetDeviceLocalMemory()) / f64{1_GiB};

    LOG_INFO(Render_Vulkan, "Driver: {}", driver_name);
    LOG_INFO(Render_Vulkan, "Device: {}", model_name);
    LOG_INFO(Render_Vulkan, "Vulkan: {}", api_version);
    LOG_INFO(Render_Vulkan, "Available VRAM: {:.2f} GiB", available_vram);
}

vk::Buffer RendererVulkan::RenderToBuffer(std::span<const Tegra::FramebufferConfig> framebuffers,
                                          const Layout::FramebufferLayout& layout, VkFormat format,
                                          VkDeviceSize buffer_size) {
    auto frame = [&]() {
        Frame f{};
        f.width = layout.width;
        f.height = layout.height;
        f.override_format = format;
        f.image =
            CreateWrappedImage(memory_allocator, VkExtent2D{layout.width, layout.height}, format);
        f.image_view = CreateWrappedImageView(device, f.image, format);
        f.framebuffer = blit_capture.CreateFramebuffer(device, layout, *f.image_view, format);
        return f;
    }();

    auto dst_buffer = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Download);
    blit_capture.DrawToFrame(device, rasterizer, &frame, framebuffers, layout, 1, format, format);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *frame.image, *dst_buffer,
                           VkExtent3D{layout.width, layout.height, 1});
    });

    // Ensure the copy is fully completed before saving the capture
    scheduler.Finish();

    // Copy backing image data to the capture buffer
    dst_buffer.Invalidate();
    return dst_buffer;
}

void RendererVulkan::RenderScreenshot(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (!renderer_settings.screenshot_requested) {
        return;
    }

    const auto& layout{renderer_settings.screenshot_framebuffer_layout};
    const auto dst_buffer = RenderToBuffer(framebuffers, layout, VK_FORMAT_B8G8R8A8_UNORM,
                                           layout.width * layout.height * 4);

    std::memcpy(renderer_settings.screenshot_bits, dst_buffer.Mapped().data(),
                dst_buffer.Mapped().size());
    renderer_settings.screenshot_complete_callback(false);
    renderer_settings.screenshot_requested = false;
}

std::vector<u8> RendererVulkan::GetAppletCaptureBuffer() {
    using namespace VideoCore::Capture;

    std::vector<u8> out(VideoCore::Capture::TiledSize);

    if (!applet_frame.image) {
        return out;
    }

    const auto dst_buffer =
        CreateWrappedBuffer(memory_allocator, VideoCore::Capture::TiledSize, MemoryUsage::Download);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *applet_frame.image, *dst_buffer, CaptureImageExtent);
    });

    // Ensure the copy is fully completed before writing the capture
    scheduler.Finish();

    // Swizzle image data to the capture buffer
    dst_buffer.Invalidate();
    Tegra::Texture::SwizzleTexture(out, dst_buffer.Mapped(), BytesPerPixel, LinearWidth,
                                   LinearHeight, LinearDepth, BlockHeight, BlockDepth);

    return out;
}

void RendererVulkan::RenderAppletCaptureLayer(
    std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (!applet_frame.image) {
        applet_frame.width = CaptureImageSize.width;
        applet_frame.height = CaptureImageSize.height;
        applet_frame.override_format = CaptureFormat;
        applet_frame.image = CreateWrappedImage(memory_allocator, CaptureImageSize, CaptureFormat);
        applet_frame.image_view = CreateWrappedImageView(device, applet_frame.image, CaptureFormat);
        applet_frame.framebuffer = blit_applet.CreateFramebuffer(device,
            VideoCore::Capture::Layout, *applet_frame.image_view, CaptureFormat);
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    blit_applet.DrawToFrame(device, rasterizer, &applet_frame, framebuffers, VideoCore::Capture::Layout, 1,
                            CaptureFormat, CaptureFormat);
}

} // namespace Vulkan
