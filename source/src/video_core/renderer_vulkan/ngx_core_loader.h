// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "video_core/renderer_vulkan/ngx_dlssnr_defs.h"

namespace Vulkan::NgxCore {

bool EnsureLoaded();

NVSDK_NGX_Result GetCapabilityParameters(NVSDK_NGX_Parameter** out_params);
NVSDK_NGX_Result AllocateParameters(NVSDK_NGX_Parameter** out_params);
NVSDK_NGX_Result DestroyParameters(NVSDK_NGX_Parameter* params);

NVSDK_NGX_Result CreateDlssNrFeature(VkDevice device, VkCommandBuffer cmd,
                                     NVSDK_NGX_Parameter* params, unsigned int width,
                                     unsigned int height, int render_preset,
                                     NVSDK_NGX_Handle** out_handle);

NVSDK_NGX_Result EvaluateDlssNr(VkCommandBuffer cmd, NVSDK_NGX_Handle* handle,
                                NVSDK_NGX_Parameter* params,
                                const NVSDK_NGX_VK_DLSSNR_Eval_Params& eval);

NVSDK_NGX_Result ReleaseFeature(NVSDK_NGX_Handle* handle);

} // namespace Vulkan::NgxCore
