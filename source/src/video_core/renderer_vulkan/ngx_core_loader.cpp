// SPDX-License-Identifier: GPL-3.0-or-later
#include "video_core/renderer_vulkan/ngx_core_loader.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
#include "common/fs/path_util.h"
#include "common/logging.h"

namespace Vulkan::NgxCore {
namespace {

#ifdef _WIN32
using PFN_GetCapParams = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(NVSDK_NGX_Parameter**);
using PFN_AllocParams = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(NVSDK_NGX_Parameter**);
using PFN_DestroyParams = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(NVSDK_NGX_Parameter*);
using PFN_CreateFeature1 = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(
    VkDevice, VkCommandBuffer, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_CreateFeature = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(
    VkCommandBuffer, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_EvaluateFeature = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(
    VkCommandBuffer, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
using PFN_ReleaseFeature = NVSDK_NGX_Result(NXN1X_NGX_CONV*)(NVSDK_NGX_Handle*);

struct CoreTable {
    HMODULE module{};
    PFN_GetCapParams get_cap_params{};
    PFN_AllocParams alloc_params{};
    PFN_DestroyParams destroy_params{};
    PFN_CreateFeature1 create_feature1{};
    PFN_CreateFeature create_feature{};
    PFN_EvaluateFeature evaluate_feature{};
    PFN_ReleaseFeature release_feature{};
    bool valid{};
};

std::once_flag g_load_once;
CoreTable g_core{};

bool QueryRegNgxDir(const wchar_t* subkey, const wchar_t* value_name, std::wstring& out_dir) {
    wchar_t buf[MAX_PATH * 2]{};
    DWORD sz = sizeof(buf);
    const LONG rc = RegGetValueW(HKEY_LOCAL_MACHINE, subkey, value_name, RRF_RT_REG_SZ, nullptr,
                                 buf, &sz);
    if (rc != ERROR_SUCCESS || buf[0] == L'\0') {
        return false;
    }
    const DWORD attrs = GetFileAttributesW(buf);
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        return false;
    }
    out_dir = buf;
    return true;
}

HMODULE LocateAndLoadNgxCore() {
    // If Streamline already loaded _arm64_nvngx.dll in-process, pin its module handle so
    // stopping/restarting emulation (which unloads sl.interposer.dll) never invalidates g_core.
    for (const wchar_t* loaded_name : {L"_arm64_nvngx.dll", L"_nvngx.dll", L"nvngx.dll"}) {
        HMODULE pinned = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, loaded_name, &pinned) && pinned) {
            return pinned;
        }
    }

    const wchar_t* const dll_names[] = {L"_arm64_nvngx.dll", L"_nvngx.dll", L"nvngx.dll"};
    std::wstring reg_dir;
    if (QueryRegNgxDir(L"System\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore",
                       L"NGXPath", reg_dir) ||
        QueryRegNgxDir(L"System\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath",
                       reg_dir) ||
        QueryRegNgxDir(L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath", reg_dir)) {
        std::error_code ec;
        for (const wchar_t* name : dll_names) {
            const auto candidate = std::filesystem::path(reg_dir) / name;
            if (std::filesystem::exists(candidate, ec)) {
                if (HMODULE mod = LoadLibraryExW(
                        candidate.c_str(), nullptr,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)) {
                    return mod;
                }
            }
        }
    }

    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(
             R"(C:\Windows\System32\DriverStore\FileRepository)", ec)) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        if (entry.path().filename().wstring().rfind(L"nv", 0) != 0) {
            continue;
        }
        for (const wchar_t* name : dll_names) {
            const auto candidate = entry.path() / name;
            if (std::filesystem::exists(candidate, ec)) {
                if (HMODULE mod = LoadLibraryExW(
                        candidate.c_str(), nullptr,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)) {
                    return mod;
                }
            }
        }
    }
    return nullptr;
}

void InitCoreTable() {
    g_core.module = LocateAndLoadNgxCore();
    if (!g_core.module) {
        LOG_WARNING(Render_Vulkan, "DLSS 5 NGX Core DLL (_arm64_nvngx.dll) not found");
        return;
    }
    const auto resolve = [](auto& fn_ptr, const char* sym) {
        fn_ptr = reinterpret_cast<std::decay_t<decltype(fn_ptr)>>(
            GetProcAddress(g_core.module, sym));
        return fn_ptr != nullptr;
    };
    const bool has_cf1 = resolve(g_core.create_feature1, "NVSDK_NGX_VULKAN_CreateFeature1");
    const bool has_cf = resolve(g_core.create_feature, "NVSDK_NGX_VULKAN_CreateFeature");
    const bool ok = resolve(g_core.get_cap_params, "NVSDK_NGX_VULKAN_GetCapabilityParameters") &&
                    resolve(g_core.alloc_params, "NVSDK_NGX_VULKAN_AllocateParameters") &&
                    resolve(g_core.destroy_params, "NVSDK_NGX_VULKAN_DestroyParameters") &&
                    (has_cf1 || has_cf) &&
                    resolve(g_core.evaluate_feature, "NVSDK_NGX_VULKAN_EvaluateFeature") &&
                    resolve(g_core.release_feature, "NVSDK_NGX_VULKAN_ReleaseFeature");
    g_core.valid = ok;
    if (!ok) {
        LOG_WARNING(Render_Vulkan, "DLSS 5 NGX Core missing required Vulkan entry points");
    }
}
#endif

} // namespace

bool EnsureLoaded() {
#ifdef _WIN32
    std::call_once(g_load_once, InitCoreTable);
    return g_core.valid;
#else
    return false;
#endif
}

NVSDK_NGX_Result GetCapabilityParameters(NVSDK_NGX_Parameter** out_params) {
#ifdef _WIN32
    return EnsureLoaded() ? g_core.get_cap_params(out_params) : NVSDK_NGX_Result_Fail;
#else
    (void)out_params;
    return NVSDK_NGX_Result_Fail;
#endif
}

NVSDK_NGX_Result AllocateParameters(NVSDK_NGX_Parameter** out_params) {
#ifdef _WIN32
    return EnsureLoaded() ? g_core.alloc_params(out_params) : NVSDK_NGX_Result_Fail;
#else
    (void)out_params;
    return NVSDK_NGX_Result_Fail;
#endif
}

NVSDK_NGX_Result DestroyParameters(NVSDK_NGX_Parameter* params) {
#ifdef _WIN32
    return (EnsureLoaded() && params) ? g_core.destroy_params(params) : NVSDK_NGX_Result_Fail;
#else
    (void)params;
    return NVSDK_NGX_Result_Fail;
#endif
}

NVSDK_NGX_Result CreateDlssNrFeature(VkDevice device, VkCommandBuffer cmd,
                                     NVSDK_NGX_Parameter* params, unsigned int width,
                                     unsigned int height, int render_preset,
                                     NVSDK_NGX_Handle** out_handle) {
#ifdef _WIN32
    if (!EnsureLoaded() || !params || !out_handle) {
        return NVSDK_NGX_Result_FAIL_InvalidParameter;
    }
    NxNgxParamReset(params);
    NxNgxParamSetI(params, "DLSSNR.Hint.Render.Preset", render_preset);
    NxNgxParamSetUI(params, "DLSSNR.Width", width);
    NxNgxParamSetUI(params, "DLSSNR.Height", height);
    if (device && g_core.create_feature1) {
        return g_core.create_feature1(device, cmd, NVSDK_NGX_Feature_DLSSNR, params, out_handle);
    }
    return g_core.create_feature
               ? g_core.create_feature(cmd, NVSDK_NGX_Feature_DLSSNR, params, out_handle)
               : NVSDK_NGX_Result_Fail;
#else
    (void)device; (void)cmd; (void)params; (void)width; (void)height; (void)render_preset; (void)out_handle;
    return NVSDK_NGX_Result_Fail;
#endif
}

NVSDK_NGX_Result EvaluateDlssNr(VkCommandBuffer cmd, NVSDK_NGX_Handle* handle,
                                NVSDK_NGX_Parameter* params,
                                const NVSDK_NGX_VK_DLSSNR_Eval_Params& ev) {
#ifdef _WIN32
    if (!EnsureLoaded() || !handle || !params) {
        return NVSDK_NGX_Result_FAIL_InvalidParameter;
    }
    NxNgxParamSetVoidPtr(params, "DLSSNR.Color", ev.pInColor);
    NxNgxParamSetVoidPtr(params, "DLSSNR.Output", ev.pInOutput);
    NxNgxParamSetVoidPtr(params, "DLSSNR.Backbuffer", ev.pInBackbuffer);
    NxNgxParamSetVoidPtr(params, "DLSSNR.MVec", ev.pInMVec);
    NxNgxParamSetVoidPtr(params, "DLSSNR.Depth", ev.pInDepth);
    NxNgxParamSetVoidPtr(params, "DLSSNR.BidirectionalDistortionField",
                         ev.pInBidirectionalDistortionField);
    NxNgxParamSetVoidPtr(params, "DLSSNR.ControlMask", ev.pInControlMask);
    NxNgxParamSetVoidPtr(params, "DLSSNR.UI", ev.pInUI);
    NxNgxParamSetVoidPtr(params, "DLSSNR.UIAlpha", ev.pInUIAlpha);
    NxNgxParamSetF(params, "DLSSNR.LocalToneStrength", ev.InLocalToneStrength);
    NxNgxParamSetF(params, "DLSSNR.LocalStructureStrength", ev.InLocalStructureStrength);
    NxNgxParamSetUI(params, "DLSSNR.Style", ev.InStyle);
    NxNgxParamSetI(params, "DLSSNR.UseAutoMask", ev.InUseAutoMask);
    NxNgxParamSetI(params, "DLSSNR.MaskBlendMode", static_cast<int>(ev.InMaskBlendMode));
    NxNgxParamSetF(params, "DLSSNR.SkinStructureStrength", ev.InSkinStructureStrength);
    NxNgxParamSetI(params, "DLSSNR.Reset", ev.InReset);
    NxNgxParamSetI(params, "DLSSNR.DepthInverted", ev.InDepthInverted);
    NxNgxParamSetI(params, "DLSSNR.Enabled", ev.InEnabled);
    NxNgxParamSetI(params, "DLSSNR.UICorrection", ev.InUICorrection);
    NxNgxParamSetF(params, "DLSSNR.Intensity", ev.InIntensity);
    NxNgxParamSetF(params, "DLSSNR.MVecScaleX", ev.InMVecScaleX);
    NxNgxParamSetF(params, "DLSSNR.MVecScaleY", ev.InMVecScaleY);

    NxNgxParamSetUI(params, "DLSSNR.ColorSubrectBaseX", ev.InColorSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.ColorSubrectBaseY", ev.InColorSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.ColorSubrectWidth", ev.InColorSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.ColorSubrectHeight", ev.InColorSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.OutputSubrectBaseX", ev.InOutputSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.OutputSubrectBaseY", ev.InOutputSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.OutputSubrectWidth", ev.InOutputSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.OutputSubrectHeight", ev.InOutputSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.BackbufferSubrectBaseX", ev.InBackbufferSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.BackbufferSubrectBaseY", ev.InBackbufferSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.BackbufferSubrectWidth", ev.InBackbufferSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.BackbufferSubrectHeight", ev.InBackbufferSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.MVecSubrectBaseX", ev.InMVecSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.MVecSubrectBaseY", ev.InMVecSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.MVecSubrectWidth", ev.InMVecSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.MVecSubrectHeight", ev.InMVecSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.DepthSubrectBaseX", ev.InDepthSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.DepthSubrectBaseY", ev.InDepthSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.DepthSubrectWidth", ev.InDepthSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.DepthSubrectHeight", ev.InDepthSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.BidirectionalDistortionFieldSubrectBaseX",
                    ev.InBidirectionalDistortionFieldSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.BidirectionalDistortionFieldSubrectBaseY",
                    ev.InBidirectionalDistortionFieldSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.BidirectionalDistortionFieldSubrectWidth",
                    ev.InBidirectionalDistortionFieldSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.BidirectionalDistortionFieldSubrectHeight",
                    ev.InBidirectionalDistortionFieldSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.ControlMaskSubrectBaseX", ev.InControlMaskSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.ControlMaskSubrectBaseY", ev.InControlMaskSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.ControlMaskSubrectWidth", ev.InControlMaskSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.ControlMaskSubrectHeight", ev.InControlMaskSubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.UISubrectBaseX", ev.InUISubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.UISubrectBaseY", ev.InUISubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.UISubrectWidth", ev.InUISubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.UISubrectHeight", ev.InUISubrectSize.Height);

    NxNgxParamSetUI(params, "DLSSNR.UIAlphaSubrectBaseX", ev.InUIAlphaSubrectBase.X);
    NxNgxParamSetUI(params, "DLSSNR.UIAlphaSubrectBaseY", ev.InUIAlphaSubrectBase.Y);
    NxNgxParamSetUI(params, "DLSSNR.UIAlphaSubrectWidth", ev.InUIAlphaSubrectSize.Width);
    NxNgxParamSetUI(params, "DLSSNR.UIAlphaSubrectHeight", ev.InUIAlphaSubrectSize.Height);

    return g_core.evaluate_feature(cmd, handle, params, nullptr);
#else
    (void)cmd; (void)handle; (void)params; (void)ev;
    return NVSDK_NGX_Result_Fail;
#endif
}

NVSDK_NGX_Result ReleaseFeature(NVSDK_NGX_Handle* handle) {
#ifdef _WIN32
    return (EnsureLoaded() && handle) ? g_core.release_feature(handle) : NVSDK_NGX_Result_Fail;
#else
    (void)handle;
    return NVSDK_NGX_Result_Fail;
#endif
}

} // namespace Vulkan::NgxCore
