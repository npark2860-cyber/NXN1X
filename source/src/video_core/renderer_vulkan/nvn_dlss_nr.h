// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>
#include "common/common_types.h"
#include "nvn_host/include/nvn_fg_input.h"

namespace Vulkan {
class Device;
class Scheduler;
} // namespace Vulkan

namespace Vulkan::NvnDlssNr {

/// Re-probes <exe_dir>/streamline/nvngx_dlssnr.dll (0xAA64) and updates the lock-free cache.
bool RefreshRuntimeDllCache();

/// Fast cached check whether <exe_dir>/streamline/nvngx_dlssnr.dll (0xAA64) is present.
bool HasArm64RuntimeDll();

/// Returns true when DLSS 5 Neural Rendering is enabled and wants 3D Depth/Motion snapshots.
bool Want3DInputs();

/// Records a device-local snapshot copy of guest depth and motion vectors on the NVN replay cmdbuf.
/// Returns true only when the snapshot copy was actually recorded.
bool RecordInputsSnapshot(void* cmd, const nvn_fg_image* depth, const nvn_fg_image* motion,
                          u32 width, u32 height, u32 motion_width, u32 motion_height,
                          const float scale[2], bool reset,
                          bool depth_inverted);

/// Associates the latest recorded 3D Depth/Motion snapshot (if any) with the presented ticket.
void SealTicket(u64 ticket);

/// Marks history as needing a temporal reset on the next evaluation.
void ResetHistory();

/// Copies src_image -> copy_image and, when DLSS 5 Neural Rendering is active and ready,
/// evaluates NVSDK_NGX_Feature_DLSSNR into an owned output texture for display/compositing.
/// Returns true if this function recorded the frame copy + DLSS 5 evaluation and populated out_*.
/// A nonzero source_tick marks the last GPU read of src_image, not completion of out_image.
/// Returns false if DLSS 5 is off/inactive so the caller should perform its normal copy path.
bool ProcessDisplayFrame(const Device& device, Scheduler& scheduler, VkImage src_image,
                         VkImage copy_image, VkImageView copy_view, u32 width, u32 height,
                         VkFormat format, bool copy_fresh, u64 ticket, VkImage& out_image,
                         VkImageView& out_view, u32& out_width, u32& out_height,
                         u64& source_tick);

/// Releases all owned Vulkan resources and NGX handles after the device is idle and before slShutdown().
void Shutdown();

} // namespace Vulkan::NvnDlssNr
