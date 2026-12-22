// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
#include "video_core/renderer_vulkan/dlss_frame_target.h"
#include "video_core/renderer_vulkan/present/fsr3_frame_gen.h"
#endif
#include <string>
#include <variant>

#include "common/dynamic_library.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_base.h"
#ifdef HAS_LSFG
#include "video_core/renderer_vulkan/present/frame_gen.h"
#endif
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/renderer_vulkan/vk_turbo_mode.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core::Memory {
class Memory;
}

namespace Tegra {
class GPU;
}

namespace Vulkan {

class Arm64Lsfg;
class Nxn1xGoCapture;

Device CreateDevice(const vk::Instance& instance, const vk::InstanceDispatch& dld,
                    VkSurfaceKHR surface);


class RendererVulkan final : public VideoCore::RendererBase {
public:
    explicit RendererVulkan(Core::Frontend::EmuWindow& emu_window,
                            Tegra::MaxwellDeviceMemoryManager& device_memory_, Tegra::GPU& gpu_,
                            std::unique_ptr<Core::Frontend::GraphicsContext> context_);
    ~RendererVulkan() override;

    void Composite(std::span<const Tegra::FramebufferConfig> framebuffers) override;
    void NotifyShutdown() override {
        present_manager.NotifyShutdown();
    }

    std::vector<u8> GetAppletCaptureBuffer() override;

    [[nodiscard]] VideoCore::RendererPerformanceStats GetPerformanceStats() const override;

    VideoCore::RasterizerInterface* ReadRasterizer() override {
        return &rasterizer;
    }

    [[nodiscard]] std::string GetDeviceVendor() const override {
        return device.GetDriverName();
    }

    [[nodiscard]] VideoCore::VulkanBackendStatus GetVulkanBackendStatus() const override {
        const auto& policy = device.GetOutputPolicy();
        const auto mode_name = [](Settings::VulkanBackendMode mode) {
            return mode == Settings::VulkanBackendMode::Adreno ? "Adreno" : "Standard";
        };
        return {
            .requested = mode_name(policy.GetRequestedMode()),
            .effective = mode_name(policy.GetEffectiveMode()),
            .driver = device.GetDriverID() == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ? "Qualcomm"
                      : device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP     ? "Turnip"
                                                                           : device.GetDriverName(),
            .fallback_reason = std::string{policy.GetFallbackReason()},
        };
    }

    // Enhanced platform-specific initialization
    void InitializePlatformSpecific();

private:
    void CompositeImpl(std::span<const Tegra::FramebufferConfig> framebuffers);
#ifdef NXN1X_NVN_HOST
    bool nvn_composite_failed{};
#endif
    void InterpolateFrames(Frame* prev_frame, Frame* curr_frame);
    Frame* previous_frame = nullptr;  // Store the previous frame for interpolation
    VkCommandBuffer BeginSingleTimeCommands();
    void EndSingleTimeCommands(VkCommandBuffer command_buffer);
    void Report() const;
#if NXN1X_DIAGNOSTICS
    void ReportFrameTiming(std::chrono::steady_clock::time_point start, double wait_ms);
    std::chrono::steady_clock::time_point perf_window{};
    VideoCore::PresentationCounts perf_presents{};
    u64 perf_composites{};
    u32 perf_npu_mode{};
    double perf_wait_ms{}, perf_wait_max_ms{}, perf_composite_ms{};
#endif

    vk::Buffer RenderToBuffer(std::span<const Tegra::FramebufferConfig> framebuffers,
                              const Layout::FramebufferLayout& layout, VkFormat format,
                              VkDeviceSize buffer_size);
    void RenderScreenshot(std::span<const Tegra::FramebufferConfig> framebuffers);
    void RenderAppletCaptureLayer(std::span<const Tegra::FramebufferConfig> framebuffers);

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    Tegra::GPU& gpu;

    std::shared_ptr<Common::DynamicLibrary> library;
    vk::InstanceDispatch dld;

    // Keep original handles for compatibility with existing code
    vk::Instance instance;

    vk::DebugUtilsMessenger debug_messenger;

    vk::SurfaceKHR surface;

    Device device;
    MemoryAllocator memory_allocator;
    StateTracker state_tracker;
    Scheduler scheduler;
    Swapchain swapchain;
    PresentManager present_manager;
    BlitScreen blit_swapchain;
    BlitScreen blit_capture;
    BlitScreen blit_applet;
    RasterizerVulkan rasterizer;
    std::unique_ptr<Nxn1xGoCapture> go_capture;
    bool go_compact{};
#if defined(NXN1X_NVN_HOST) && defined(_WIN32) && defined(ARCHITECTURE_arm64)
    std::unique_ptr<Fsr3FrameGen> optical_flow;
    NvnStreamline::OriginalCadence optical_cadence;
    u64 flow_last_ticket{};
    NvnStreamline::OpticalCadence optical_budget;
    s64 flow_due_ns{};
    // fg2x (PresentOpticalFrames): the originals' interval (a running mean), the last original seen and the multiple in use
    s64 fixed_interval_ns{}, fixed_prev_ns{};
    u64 fixed_prev_ticket{};
    unsigned fixed_mult_last{};
    unsigned flow_requested{}, flow_submitted{};
    std::array<unsigned, 4> flow_misses{};
    std::chrono::steady_clock::time_point flow_report{};
    VkExtent2D flow_extent{};
    VkFormat flow_format{};
    s64 PresentOpticalFrames(Frame* original, const Layout::FramebufferLayout& layout);
    // mkhl: the picture without the HUD composited as the frame (a layer pass of its own, made at first use), an image for each frame slot,
    // and fallback views keyed by image handle + format/size when the module does not supply its own view
    struct HudlessViewEntry {
        u64 image{};
        u32 format{};
        u32 width{};
        u32 height{};
        vk::ImageView view;
    };
    std::unique_ptr<BlitScreen> blit_hudless;
    std::array<Frame, 8> hudless_frames{};
    std::array<HudlessViewEntry, 8> hudless_views{};
    void DrawHudless(Frame* frame, const Tegra::FramebufferConfig& fb, const Layout::FramebufferLayout& layout);
#endif
#ifdef HAS_NXN1X_LSFG_ARM64
    std::unique_ptr<Arm64Lsfg> arm64_lsfg;
#endif
#ifdef HAS_LSFG
    FrameGen frame_gen;
#endif
    std::optional<TurboMode> turbo_mode;

    Frame applet_frame;
};

} // namespace Vulkan
