// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 Vulkan bypass: a Switch 2 game that ships NVIDIA's Vulkan driver (Super Mario Galaxy + Super Mario Galaxy 2: subsdk2 defines
// vkCreateInstance, main imports its vk* functions) has its Vulkan calls sent to the host's Vulkan driver on NXN1X's device instead of
// the game's driver and the GPU emulation. The NVN gate takes over every vk* definition of that module (nvn_gate.cpp PlanExtraHooks).
// Guest addresses are host addresses under NCE and Vulkan structures have the same layout on both sides, so most calls go to the host
// function as they are. Taken here: instance and device (NXN1X's), queue access (the scheduler's lock), allocation callbacks (guest code,
// dropped), debug callbacks, and the window surface and swapchain (presents go to NXN1X's compositor as NVN2 presents do).
#pragma once

#include <string_view>

namespace Vulkan::Nx2VkBypass {

/// Whether the gate runs name in the S gate: it waits (fences, image acquire, present pacing), so its thread sleeps as a guest thread.
bool IsSlow(std::string_view name);

/// At the device handover (NvnBridge::Attach), before the gate goes live: when the gate took over a Vulkan driver, every entry gets its
/// host function on NXN1X's device (nothing to do otherwise).
void Prepare();

/// After guest drain and device idle, before destroying the shared device.
void Shutdown();

/// Diagnostics build: at a VK_ERROR_DEVICE_LOST anywhere (MasterSemaphore, the bypass's own waits), the queue's last checkpoints with the
/// game pass they mark, and the layout and memory records (nx2_vk_bypass_diag.inc). Once per boot; nothing in other builds.
void ReportDeviceLost();

} // namespace Vulkan::Nx2VkBypass
