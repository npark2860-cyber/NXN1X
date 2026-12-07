// SPDX-License-Identifier: GPL-3.0-or-later
// Minimal self-contained C/C++ declarations for dynamic loading of NVIDIA NGX Core
// and Feature 18 (NVSDK_NGX_Feature_DLSSNR / DLSS 5 Neural Rendering) over Vulkan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vulkan/vulkan_core.h>

#if defined(__GNUC__) || defined(__clang__)
#define NXN1X_NGX_CONV
#else
#define NXN1X_NGX_CONV __cdecl
#endif

extern "C" {

struct ID3D11Resource;
struct ID3D12Resource;
struct NVSDK_NGX_Handle;

enum NVSDK_NGX_Result : uint32_t {
    NVSDK_NGX_Result_Success = 0x1u,
    NVSDK_NGX_Result_Fail = 0xBAD00000u,
    NVSDK_NGX_Result_FAIL_FeatureNotSupported = 0xBAD00001u,
    NVSDK_NGX_Result_FAIL_PlatformError = 0xBAD00002u,
    NVSDK_NGX_Result_FAIL_FeatureAlreadyExists = 0xBAD00003u,
    NVSDK_NGX_Result_FAIL_FeatureNotFound = 0xBAD00004u,
    NVSDK_NGX_Result_FAIL_InvalidParameter = 0xBAD00005u,
    NVSDK_NGX_Result_FAIL_NotInitialized = 0xBAD00007u,
};

constexpr bool NgxSucceeded(NVSDK_NGX_Result r) {
    return (static_cast<uint32_t>(r) & 0xFFF00000u) != NVSDK_NGX_Result_Fail;
}

enum NVSDK_NGX_Feature : int {
    NVSDK_NGX_Feature_SuperSampling = 1,
    NVSDK_NGX_Feature_FrameGeneration = 11,
    NVSDK_NGX_Feature_DLSSNR = 18,
};

enum NVSDK_NGX_EngineType : int {
    NVSDK_NGX_ENGINE_TYPE_CUSTOM = 0,
};

enum NVSDK_NGX_Version : uint32_t {
    NVSDK_NGX_Version_API = 0x0000015u,
};

enum NVSDK_NGX_Logging_Level : int {
    NVSDK_NGX_LOGGING_LEVEL_OFF = 0,
    NVSDK_NGX_LOGGING_LEVEL_ON = 1,
    NVSDK_NGX_LOGGING_LEVEL_VERBOSE = 2,
};

using NVSDK_NGX_AppLogCallback = void(NXN1X_NGX_CONV*)(const char* message,
                                                       NVSDK_NGX_Logging_Level level,
                                                       NVSDK_NGX_Feature source_component);

struct NVSDK_NGX_PathListInfo {
    const wchar_t* const* Path;
    unsigned int Length;
};

struct NVSDK_NGX_LoggingInfo {
    NVSDK_NGX_AppLogCallback LoggingCallback;
    NVSDK_NGX_Logging_Level MinimumLoggingLevel;
    bool DisableOtherLoggingSinks;
};

struct NVSDK_NGX_FeatureCommonInfo {
    NVSDK_NGX_PathListInfo PathListInfo;
    void* InternalData;
    NVSDK_NGX_LoggingInfo LoggingInfo;
};

struct NVSDK_NGX_Coordinates {
    unsigned int X;
    unsigned int Y;
};

struct NVSDK_NGX_Dimensions {
    unsigned int Width;
    unsigned int Height;
};

enum NVSDK_NGX_Resource_VK_Type : int {
    NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0,
    NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER = 1,
};

struct NVSDK_NGX_ImageViewInfo_VK {
    VkImageView ImageView;
    VkImage Image;
    VkImageSubresourceRange SubresourceRange;
    VkFormat Format;
    unsigned int Width;
    unsigned int Height;
};

struct NVSDK_NGX_BufferInfo_VK {
    VkBuffer Buffer;
    unsigned int SizeInBytes;
};

struct NVSDK_NGX_Resource_VK {
    union {
        NVSDK_NGX_ImageViewInfo_VK ImageViewInfo;
        NVSDK_NGX_BufferInfo_VK BufferInfo;
    } Resource;
    NVSDK_NGX_Resource_VK_Type Type;
    bool ReadWrite;
};

inline NVSDK_NGX_Resource_VK MakeNgxImageViewResourceVk(VkImageView view, VkImage image,
                                                        VkImageSubresourceRange range,
                                                        VkFormat format, uint32_t width,
                                                        uint32_t height, bool read_write) {
    NVSDK_NGX_Resource_VK res{};
    res.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW;
    res.Resource.ImageViewInfo.ImageView = view;
    res.Resource.ImageViewInfo.Image = image;
    res.Resource.ImageViewInfo.SubresourceRange = range;
    res.Resource.ImageViewInfo.Format = format;
    res.Resource.ImageViewInfo.Width = width;
    res.Resource.ImageViewInfo.Height = height;
    res.ReadWrite = read_write;
    return res;
}

// Note: _arm64_nvngx.dll is built with MSVC C++ ABI (overloaded virtual slots are reversed vs
// Itanium ABI). Keep NVSDK_NGX_Parameter opaque in Itanium TUs so all calls must go through the
// MSVC-ABI C thunks compiled in ngx_param_msvc.cpp.
struct NVSDK_NGX_Parameter;

void NXN1X_NGX_CONV NxNgxParamSetULL(NVSDK_NGX_Parameter* p, const char* name, unsigned long long v);
void NXN1X_NGX_CONV NxNgxParamSetF(NVSDK_NGX_Parameter* p, const char* name, float v);
void NXN1X_NGX_CONV NxNgxParamSetUI(NVSDK_NGX_Parameter* p, const char* name, unsigned int v);
void NXN1X_NGX_CONV NxNgxParamSetI(NVSDK_NGX_Parameter* p, const char* name, int v);
void NXN1X_NGX_CONV NxNgxParamSetVoidPtr(NVSDK_NGX_Parameter* p, const char* name, void* v);
NVSDK_NGX_Result NXN1X_NGX_CONV NxNgxParamGetI(const NVSDK_NGX_Parameter* p, const char* name, int* out);
NVSDK_NGX_Result NXN1X_NGX_CONV NxNgxParamGetUI(const NVSDK_NGX_Parameter* p, const char* name, unsigned int* out);
void NXN1X_NGX_CONV NxNgxParamReset(NVSDK_NGX_Parameter* p);

enum NVSDK_NGX_DLSSNR_Hint_Render_Preset : int {
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_Default = 0,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_A = 1,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_B = 2,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_C = 3,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_D = 4,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_E = 5,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_F = 6,
    NVSDK_NGX_DLSSNR_Hint_Render_Preset_G = 7,
};

enum NVSDK_NGX_DLSSNR_Mask_Blend_Mode : int {
    NVSDK_NGX_DLSSNR_Mask_Blend_Mode_None = 0,
    NVSDK_NGX_DLSSNR_Mask_Blend_Mode_Mean = 1,
    NVSDK_NGX_DLSSNR_Mask_Blend_Mode_Min = 2,
    NVSDK_NGX_DLSSNR_Mask_Blend_Mode_Max = 3,
};

struct NVSDK_NGX_VK_DLSSNR_Eval_Params {
    NVSDK_NGX_Resource_VK* pInColor;
    NVSDK_NGX_Resource_VK* pInOutput;
    NVSDK_NGX_Resource_VK* pInBackbuffer;
    NVSDK_NGX_Resource_VK* pInMVec;
    NVSDK_NGX_Resource_VK* pInDepth;
    NVSDK_NGX_Resource_VK* pInBidirectionalDistortionField;
    NVSDK_NGX_Resource_VK* pInControlMask;
    NVSDK_NGX_Resource_VK* pInUI;
    NVSDK_NGX_Resource_VK* pInUIAlpha;
    float InLocalToneStrength;
    float InLocalStructureStrength;
    unsigned int InStyle;
    int InUseAutoMask;
    NVSDK_NGX_DLSSNR_Mask_Blend_Mode InMaskBlendMode;
    float InSkinStructureStrength;
    int InReset;
    int InDepthInverted;
    int InEnabled;
    int InUICorrection;
    float InIntensity;
    float InMVecScaleX;
    float InMVecScaleY;
    NVSDK_NGX_Coordinates InColorSubrectBase;
    NVSDK_NGX_Dimensions InColorSubrectSize;
    NVSDK_NGX_Coordinates InOutputSubrectBase;
    NVSDK_NGX_Dimensions InOutputSubrectSize;
    NVSDK_NGX_Coordinates InBackbufferSubrectBase;
    NVSDK_NGX_Dimensions InBackbufferSubrectSize;
    NVSDK_NGX_Coordinates InMVecSubrectBase;
    NVSDK_NGX_Dimensions InMVecSubrectSize;
    NVSDK_NGX_Coordinates InDepthSubrectBase;
    NVSDK_NGX_Dimensions InDepthSubrectSize;
    NVSDK_NGX_Coordinates InBidirectionalDistortionFieldSubrectBase;
    NVSDK_NGX_Dimensions InBidirectionalDistortionFieldSubrectSize;
    NVSDK_NGX_Coordinates InControlMaskSubrectBase;
    NVSDK_NGX_Dimensions InControlMaskSubrectSize;
    NVSDK_NGX_Coordinates InUISubrectBase;
    NVSDK_NGX_Dimensions InUISubrectSize;
    NVSDK_NGX_Coordinates InUIAlphaSubrectBase;
    NVSDK_NGX_Dimensions InUIAlphaSubrectSize;
};

} // extern "C"
