#include "core/nvn/nvn_layer.h"
#include "video_core/renderer_vulkan/nvn_streamline.h"
#include "video_core/renderer_vulkan/nvn_dlss_nr.h"
#include "video_core/renderer_vulkan/fg_status.h"
#include "nvn_fg_input.h"
#include "common/dynamic_library.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/dlss_fg_setting.h"

#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include "video_core/renderer_vulkan/dlss_frame_target.h"
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>
#ifdef NXN1X_STREAMLINE_SDK
#include <windows.h>
#include <sl.h>
#include <sl_dlss_g.h>
#include <sl_dlss.h>
#include <sl_matrix_helpers.h>
#include <sl_pcl.h>
#include <sl_reflex.h>
#endif

namespace Vulkan::NvnStreamline {
namespace {
std::atomic_bool active{};
std::mutex mutex;
#ifdef NXN1X_STREAMLINE_SDK
PFun_slShutdown* shutdown_sl{};
PFun_slGetNewFrameToken* new_token{};
PFun_slSetTagForFrame* set_tags{};
PFun_slSetConstants* constants{};
PFun_slIsFeatureSupported* supported{};
PFun_slGetFeatureFunction* lookup{};
PFun_slEvaluateFeature* evaluate{};
PFun_slDLSSSetOptions* sr_options{};
bool fg_requested{}, sr_history{};
uint64_t sr_network{};
PFun_slDLSSGSetOptions* fg_options{};
PFun_slDLSSGGetState* fg_state{};
PFun_slPCLSetMarker* marker{};
struct Inputs {
    sl::FrameToken* token{};
    uint32_t index{};
    uint64_t ticket{};
    uint64_t generation{};
    uint32_t width{}, height{};
    sl::float4x4 world{}, projection{};
    sl::float2 scale{}, jitter{};
    bool camera{}, tagged{}, nr_snapshotted{}, ambiguous{}, multiple_inputs{}, explicit_inputs{}, reset{};
    nvn_fg_image hudless{};   // mkhl: the present's picture without the HUD (nvn_fg_hudless), in the window texture's space
    bool has_hudless{};
    bool sr_evaluated{};
};
Inputs pending{}, previous{}, presenting{};
uint64_t generation{};
std::array<Inputs, sl::MAX_FRAMES_IN_FLIGHT> sealed{};
nvn_fg_profile profile{};
std::atomic_bool ready{};
std::atomic_bool profile_ready{};
// fgquit (11-28, Mario Kart World): automatic input discovery collects per draw on the replay thread, which keeps every draw off the
// parallel recording workers. A title where it finds no depth / motion inputs to tag in fgquit_limit presents (no profile either; MKW
// finds its camera but no motion vectors) stops collecting, so its draws go to the workers again (MKW: all 762 draws a frame were kept serial, replay 17 ms). NXN1X_FG_DISCOVERY_PRESENTS=0: never stops
std::atomic_bool inputs_seen{};
std::atomic_bool discovery_quit{};
// fgrecon (gfx_vk_fg_recon.inc): a title whose inputs a host path hands over itself keeps collecting; fgquit would stop it before its first scene
std::atomic_bool explicit_source{};
std::atomic<u64> configured_title_id{};
std::atomic_bool sr_available{};
std::atomic<int> oot_dlss_env{-1};   // -1 unset, 0 off, 1 on (cached off per-draw hot path)
std::atomic_bool fg_recon_env{true};
std::atomic_bool fg_camera_env{true};
std::atomic_bool keep_on_resize{};   // fgcamera: a scene size change keeps DLSS-G's history (TotK's dynamic resolution; its inputs are sub-rectangles of fixed images)
std::atomic<int64_t> last_ready_ns{};   // fghold: the last present whose DLSS-G inputs were complete (steady clock ns)
std::atomic<uint64_t> discovery_presents{};

void RefreshFgEnvFlags() {
    const char* const oot = std::getenv("DM_VK_OOT_DLSS");
    oot_dlss_env.store(oot && *oot ? (std::atoi(oot) != 0 ? 1 : 0) : -1, std::memory_order_relaxed);
    const char* const rec = std::getenv("NXN1X_FG_RECON");
    fg_recon_env.store(!(rec && rec[0] == '0'), std::memory_order_relaxed);
    const char* const cam = std::getenv("NXN1X_FG_CAMERA");
    fg_camera_env.store(!(cam && cam[0] == '0'), std::memory_order_relaxed);
}

bool OotDlssFgActive() {
    if (configured_title_id.load(std::memory_order_relaxed) != 0x0400486024DEC000ULL ||
        !sr_available.load(std::memory_order_relaxed)) {
        return false;
    }
    const int env = oot_dlss_env.load(std::memory_order_relaxed);
    return env >= 0 ? env != 0 : Settings::dlss_upscale.GetValue();
}

bool HasExplicitFgSource() {
    const u64 tid = configured_title_id.load(std::memory_order_relaxed);
    if (tid == 0x0400486024DEC000ULL) {
        return OotDlssFgActive();
    }
    if (tid == 0x010074F013262000ULL) {
        return fg_recon_env.load(std::memory_order_relaxed);
    }
    if (tid == 0x0100F2C0115B6000ULL || tid == 0x01004A4010FEA000ULL) {
        return fg_camera_env.load(std::memory_order_relaxed);
    }
    return explicit_source.load(std::memory_order_relaxed);
}
uint64_t FgQuitLimit() {
    static const uint64_t limit = [] {
        const char* const e = std::getenv("NXN1X_FG_DISCOVERY_PRESENTS");
        return e && *e ? std::strtoull(e, nullptr, 10) : uint64_t{1800};
    }();
    return limit;
}
bool enabled{};
std::array<bool, sl::MAX_FRAMES_IN_FLIGHT> hudless_tagged{};
using Clock = std::chrono::steady_clock;
Clock::time_point sample_start{};
unsigned sample_originals{}, sample_optical{};
bool sample_generation{};
uint64_t counted_ticket{};
const char* present_stage = "startup";
OriginalCadence cadence;
unsigned max_generated{}, multiplier{1};
HWND render_hwnd{};
unsigned monitor_hz{};
Clock::time_point next_monitor_query{}, retry_auto{};
double native_baseline{};
bool supports_dynamic{}, dynamic_active{};
bool parallel_active{}, parallel_unavailable{}, input_fence_supported{};
InputCompletion input_completion{};
bool dlssg_failed{}, prev_fg_setting{}, prev_nr_setting{};
uint32_t range_ow{}, range_oh{}, rmin[5][2]{}, rmax[5][2]{};
bool have_ranges{};
sl::DLSSMode cur_mode = sl::DLSSMode::eOff;
unsigned sample_shown{}, sample_gen_presents{}, zero_run{};   // dlssgcheck2: frames DLSS-G presents showed, its presents, presents in a row that showed none   // dlssgcheck: DLSS-G was on and the SDK presented under half the originals (11-21: 1 or 2 presents in 2 s, the picture stood still)

unsigned MonitorHz(Clock::time_point now) {
    if (now < next_monitor_query) return monitor_hz;
    next_monitor_query = now + std::chrono::seconds(1);
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    DEVMODEW mode{};
    mode.dmSize = sizeof(mode);
    monitor_hz = render_hwnd &&
        GetMonitorInfoW(MonitorFromWindow(render_hwnd, MONITOR_DEFAULTTONEAREST), &info) &&
        EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) && mode.dmDisplayFrequency > 1
            ? mode.dmDisplayFrequency : 0;
    return monitor_hz;
}
uint64_t last_ticket{};

template <typename F>
bool Function(sl::Feature feature, const char* name, F*& fn) {
    void* ptr{};
    if (lookup(feature, name, ptr) != sl::Result::eOk || !ptr) return false;
    fn = reinterpret_cast<F*>(ptr);
    return true;
}

// dllver (NPARK 11-21: whether DLSS 5 can come by replacing the DLLs alone): every DLL in streamline\ with its file version and machine, the SDK version this
// build was compiled against, the presets its sl_dlss.h names (the runtime has no call that lists them: what the DLL takes is known only by its version), the
// preset asked for each mode (eDefault: the runtime's own per mode), and each mode's optimal render size for 2560x1440 as the loaded runtime answers it.
// version.dll is loaded at run time (no import library added)
void LogRuntime() {
    using SizeFn = DWORD(WINAPI*)(LPCWSTR, LPDWORD);
    using InfoFn = BOOL(WINAPI*)(LPCWSTR, DWORD, DWORD, LPVOID);
    using QueryFn = BOOL(WINAPI*)(LPCVOID, LPCWSTR, LPVOID*, PUINT);
    const HMODULE ver = LoadLibraryExW(L"version.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto size_fn = ver ? reinterpret_cast<SizeFn>(GetProcAddress(ver, "GetFileVersionInfoSizeW")) : nullptr;
    const auto info_fn = ver ? reinterpret_cast<InfoFn>(GetProcAddress(ver, "GetFileVersionInfoW")) : nullptr;
    const auto query_fn = ver ? reinterpret_cast<QueryFn>(GetProcAddress(ver, "VerQueryValueW")) : nullptr;
    const auto dir = Common::FS::GetExeDirectory() / L"streamline";
    WIN32_FIND_DATAW fd{};
    const HANDLE h = FindFirstFileW((dir / L"*.dll").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            const auto path = dir / fd.cFileName;
            std::string version = "unknown";
            if (size_fn && info_fn && query_fn) {
                DWORD dummy{};
                const DWORD n = size_fn(path.c_str(), &dummy);
                std::vector<char> buf(n);
                VS_FIXEDFILEINFO* fi{}; UINT len{};
                if (n && info_fn(path.c_str(), 0, n, buf.data()) && query_fn(buf.data(), L"\\", reinterpret_cast<LPVOID*>(&fi), &len) && fi && len)
                    version = fmt::format("{}.{}.{}.{}", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
            }
            uint16_t machine = 0;   // the PE header's machine (0xaa64 ARM64, 0x8664 x64)
            if (std::ifstream pe{path, std::ios::binary}) {
                uint32_t off = 0; pe.seekg(0x3c); pe.read(reinterpret_cast<char*>(&off), 4);
                pe.seekg(off + 4); pe.read(reinterpret_cast<char*>(&machine), 2);
            }
            std::string name; for (const wchar_t* p = fd.cFileName; *p; ++p) name += static_cast<char>(*p < 128 ? *p : '?');
            LOG_INFO(Render_Vulkan, "dllver: streamline\\{} version {} machine {:#x}{}", name, version, machine, machine == 0xaa64 ? " (ARM64)" : " (not ARM64: will not load here)");
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    if (ver) FreeLibrary(ver);
    LOG_INFO(Render_Vulkan, "dllver: built against Streamline SDK {}.{}.{}; presets sl_dlss.h names: J (10), K (11, DLAA/Quality/Balanced default, transformer), L (12, Ultra Performance default), "
             "M (13, Performance default); A-D removed, E F deprecated, G H I N revert to default; asked for every mode: eDefault (the runtime's own per mode). A newer nvngx_dlss.dll "
             "with its own models is taken by the same calls; a preset letter past N needs a newer sl_dlss.h",
             SL_VERSION_MAJOR, SL_VERSION_MINOR, SL_VERSION_PATCH);
    PFun_slDLSSGetOptimalSettings* optimal{};
    if (Function(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", optimal)) {
        static constexpr std::pair<sl::DLSSMode, const char*> modes[]{{sl::DLSSMode::eMaxQuality, "Quality"}, {sl::DLSSMode::eBalanced, "Balanced"},
            {sl::DLSSMode::eMaxPerformance, "Performance"}, {sl::DLSSMode::eUltraPerformance, "Ultra Performance"}, {sl::DLSSMode::eDLAA, "DLAA"}};
        std::string line;
        for (const auto& [mode, label] : modes) {
            sl::DLSSOptions o{}; o.mode = mode; o.outputWidth = 2560; o.outputHeight = 1440;
            sl::DLSSOptimalSettings s{};
            const auto r = optimal(o, s);
            line += r == sl::Result::eOk ? fmt::format(" {} {}x{}", label, s.optimalRenderWidth, s.optimalRenderHeight) : fmt::format(" {} (result {})", label, int(r));
        }
        LOG_INFO(Render_Vulkan, "dllver: the loaded DLSS runtime's render sizes for 2560x1440:{}", line);
    }
}

bool CameraConstants(const Inputs& f, sl::Constants& c) {
    const auto& p = f.projection;
    const float z0 = -p[3].z / p[2].z;
    const float z1 = (p[3].w - p[3].z) / (p[2].z - p[2].w);
    if (!std::isfinite(z0) || !std::isfinite(z1) || z0 * z1 <= 0 ||
        std::abs(p[2].w) < 0.99f || std::abs(p[2].w) > 1.01f ||
        std::abs(p[3].w) > 1e-5f || !p[0].x || !p[1].y) return false;
    c.cameraViewToClip = p;
    sl::matrixFullInvert(c.clipToCameraView, p);
    const bool reset = f.reset || !previous.camera || last_ticket + 1 != f.ticket ||
                       ((previous.width != f.width || previous.height != f.height) && !keep_on_resize.load(std::memory_order_relaxed));
    const auto& prev = reset ? f : previous;
    sl::float4x4 view_delta{}, clip_to_view{};
    sl::calcCameraToPrevCamera(view_delta, f.world, prev.world);
    sl::matrixMul(clip_to_view, c.clipToCameraView, view_delta);
    sl::matrixMul(c.clipToPrevClip, clip_to_view, prev.projection);
    sl::matrixFullInvert(c.prevClipToClip, c.clipToPrevClip);
    for (const auto* matrix : {&c.clipToCameraView, &c.clipToPrevClip, &c.prevClipToClip})
        for (auto& row : matrix->row)
            if (!std::isfinite(row.x) || !std::isfinite(row.y) || !std::isfinite(row.z) || !std::isfinite(row.w)) return false;
    const auto axis = [&](unsigned i, float sign = 1.f) {
        return sl::float3{sign*f.world[i].x, sign*f.world[i].y, sign*f.world[i].z};
    };
    c.cameraPos = axis(3); c.cameraRight = axis(0); c.cameraUp = axis(1); c.cameraFwd = axis(2, p[2].w);
    c.cameraNear = std::min(std::abs(z0), std::abs(z1));
    c.cameraFar = std::max(std::abs(z0), std::abs(z1));
    c.cameraFOV = 2 * std::atan(1.f / std::abs(p[1].y));
    c.cameraAspectRatio = std::abs(p[1].y / p[0].x);
    c.depthInverted = std::abs(z0) > std::abs(z1) ? sl::eTrue : sl::eFalse;
    c.cameraMotionIncluded = sl::eTrue;
    c.motionVectors3D = sl::eFalse;
    c.reset = reset ? sl::eTrue : sl::eFalse;
    c.mvecScale = f.scale; c.jitterOffset = f.jitter;
    return true;
}
#endif
}

bool Active() { return active.load(std::memory_order_acquire); }
std::mutex& NgxMutex() { return mutex; }

std::shared_ptr<Common::DynamicLibrary> Open() {
    const char* requested = std::getenv("NXN1X_DLSS_FG");

#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    // DLSS-G is loaded whenever the frame generation source allows it (0 auto, 1 DLSS-G only), on or off: it can only be loaded here, at the
    // start, and F10 (fgtoggle) turns frame generation on later. Loaded only when the setting was on at the start, a run started with it off
    // got no frame generation from F10 at all under "DLSS-G only" (Ocarina 11-29: F10 on, DLSS-G never loaded, the optical path refused)
    fg_requested = requested ? std::string_view(requested) == "1"
                             : Settings::dlss_frame_generation.GetValue() || Settings::dlss_fg_source.GetValue() != 2;
    // Direct Vulkan presents have no NVN FG inputs. Loading DLSS-G still
    // interposes on this swapchain and submits work with invalid layouts.
    if (Settings::CurrentProgramIsSwitch2() && Core::NvnLayer::GateExtraCount() != 0) {
        fg_requested = false;
    }
    const auto dir = Common::FS::GetExeDirectory() / L"streamline";
    const auto mod = LoadLibraryExW((dir / L"sl.interposer.dll").c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) {
        LOG_ERROR(Render_Vulkan, "DLSS-G runtime load failed ({})", GetLastError());
        return {};
    }
    auto library = std::make_shared<Common::DynamicLibrary>(static_cast<void*>(mod));
    PFun_slInit* init{};
    if (!library->GetSymbol("slInit", &init) || !library->GetSymbol("slShutdown", &shutdown_sl) ||
        !library->GetSymbol("slGetNewFrameToken", &new_token) ||
        !library->GetSymbol("slSetTagForFrame", &set_tags) ||
        !library->GetSymbol("slIsFeatureSupported", &supported) ||
        !library->GetSymbol("slGetFeatureFunction", &lookup) ||
        !library->GetSymbol("slEvaluateFeature", &evaluate) ||
        !library->GetSymbol("slSetConstants", &constants)) return {};
    const wchar_t* path = dir.c_str();
    const sl::Feature features[]{sl::kFeatureDLSS, sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
    sl::Preferences prefs{};
    prefs.featuresToLoad = features;
    prefs.numFeaturesToLoad = fg_requested ? 4 : 1;
    prefs.pathsToPlugins = &path;
    prefs.numPathsToPlugins = 1;
    prefs.flags = sl::PreferenceFlags::eDisableCLStateTracking |
                  sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    prefs.renderAPI = sl::RenderAPI::eVulkan;
    prefs.engineVersion = "NXN1X-1";
    prefs.projectId = "ab2efce3-9b51-4891-a73a-53429294495d";
    const auto result = init(prefs, sl::kSDKVersion);
    if (result != sl::Result::eOk) {
        LOG_ERROR(Render_Vulkan, "Streamline initialization failed ({})", int(result));
        return {};
    }
    active.store(true, std::memory_order_release);
    LOG_INFO(Render_Vulkan, "Streamline Vulkan loader active; DLSS-G awaiting game inputs");
    // Keep the dispatch DLL mapped until Vulkan destroys the last object. Also clear
    // the SDK session if renderer construction unwinds before its destructor runs.
    auto owner = std::shared_ptr<void>(mod, [library](void*) { Shutdown(); });
    return std::shared_ptr<Common::DynamicLibrary>(owner, library.get());
#else
    LOG_ERROR(Render_Vulkan, "This build has no ARM64 Streamline SDK");
    return {};
#endif
}

void Shutdown() {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (active.exchange(false)) {
        ready.store(false, std::memory_order_release);
        profile_ready.store(false, std::memory_order_release);
        cadence = {};
        multiplier = 1;
        if (enabled) fg_options(sl::ViewportHandle{0}, sl::DLSSGOptions{});
        sr_options = nullptr;
        sr_available.store(false, std::memory_order_relaxed);
        configured_title_id.store(0, std::memory_order_relaxed);
        sr_history = false;
        sr_network = 0;
        range_ow = range_oh = 0;
        have_ranges = false;
        cur_mode = sl::DLSSMode::eOff;
        dlssg_failed = false;
        prev_fg_setting = false;
        prev_nr_setting = false;
        zero_run = 0;
        present_stage = "startup";
        inputs_seen.store(false, std::memory_order_relaxed);
        discovery_quit.store(false, std::memory_order_relaxed);
        explicit_source.store(false, std::memory_order_relaxed);
        keep_on_resize.store(false, std::memory_order_relaxed);
        last_ready_ns.store(0, std::memory_order_relaxed);
        discovery_presents.store(0, std::memory_order_relaxed);
        VideoCommon::FgStatus::mode.store(VideoCommon::FgStatus::Off, std::memory_order_relaxed);
        shutdown_sl();
        parallel_active = parallel_unavailable = input_fence_supported = false;
        input_completion = {};
        enabled = false; hudless_tagged = {}; presenting = previous = pending = {}; sealed = {}; profile = {}; generation = last_ticket = 0;
    }
#endif
}

void Configure(void* physical_device, void* window) {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    ready.store(false, std::memory_order_release);
    profile_ready.store(false, std::memory_order_release);
    render_hwnd = static_cast<HWND>(window);
    next_monitor_query = retry_auto = {};
    native_baseline = 0;
    sample_start = {};
    sample_originals = 0;
    sample_generation = false;
    counted_ticket = 0;
    sample_optical = 0;
    sample_shown = sample_gen_presents = zero_run = 0;
    dlssg_failed = false;
    hudless_tagged = {};
    prev_fg_setting = Settings::dlss_frame_generation.GetValue();
    prev_nr_setting = Settings::dlss_nr.GetValue();
    present_stage = "startup";
    profile = {};
    range_ow = range_oh = 0;
    have_ranges = false;
    cur_mode = sl::DLSSMode::eOff;
    sr_available.store(false, std::memory_order_relaxed);
    configured_title_id.store(0, std::memory_order_relaxed);
    inputs_seen.store(false, std::memory_order_relaxed);
    discovery_quit.store(false, std::memory_order_relaxed);
    explicit_source.store(false, std::memory_order_relaxed);
    keep_on_resize.store(false, std::memory_order_relaxed);
    last_ready_ns.store(0, std::memory_order_relaxed);
    discovery_presents.store(0, std::memory_order_relaxed);
    VideoCommon::FgStatus::mode.store(VideoCommon::FgStatus::Off, std::memory_order_relaxed);
    if (!Active()) return;
    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = physical_device;
    if (supported(sl::kFeatureDLSS, adapter) == sl::Result::eOk)
        Function(sl::kFeatureDLSS, "slDLSSSetOptions", sr_options);
    sr_available.store(sr_options != nullptr, std::memory_order_relaxed);
    LOG_INFO(Render_Vulkan, "Guest NVN DLSS SR available={}", sr_options != nullptr);
    NvnDlssNr::RefreshRuntimeDllCache();
    LogRuntime();
    const u64 title_id = Settings::GetCurrentProgramID();
    configured_title_id.store(title_id, std::memory_order_relaxed);
    RefreshFgEnvFlags();
    // fgcamera (TotK / Bayonetta 3) and ootdlss (OoT S2) pass sub-rectangles of fixed-size images; restore keep_on_resize on every Configure.
    if (title_id == 0x0400486024DEC000ULL ||
        ((title_id == 0x0100F2C0115B6000ULL || title_id == 0x01004A4010FEA000ULL) &&
         fg_camera_env.load(std::memory_order_relaxed))) {
        keep_on_resize.store(true, std::memory_order_relaxed);
    }
    const auto path = Common::FS::GetExeDirectory() / "streamline" / "profiles" /
                      fmt::format("{:016x}.fg", title_id);
    std::ifstream in(path);
    nvn_fg_profile p{};
    if (in >> std::hex >> p.vertex >> p.fragment >> std::dec >> p.camera_ubo >>
        p.camera_to_world >> p.view_to_clip >> p.motion_attachment >> p.mv_scale_x >> p.mv_scale_y &&
        p.vertex && p.camera_ubo < 16 && p.motion_attachment < 8 &&
        std::isfinite(p.mv_scale_x) && std::isfinite(p.mv_scale_y) && p.mv_scale_x && p.mv_scale_y) {
        profile = p;
    } else LOG_INFO(Render_Vulkan, "DLSS-G automatic NVN input discovery for title {:016x}", Settings::GetCurrentProgramID());
    profile_ready.store(true, std::memory_order_release);
    if (!fg_requested) return;
    PFun_slReflexSetOptions* reflex{};
    sl::ReflexOptions options{};
    options.mode = sl::ReflexMode::eLowLatency;
    const bool available = supported(sl::kFeatureDLSS_G, adapter) == sl::Result::eOk &&
        Function(sl::kFeatureDLSS_G, "slDLSSGSetOptions", fg_options) &&
        Function(sl::kFeatureDLSS_G, "slDLSSGGetState", fg_state) &&
        Function(sl::kFeaturePCL, "slPCLSetMarker", marker) &&
        Function(sl::kFeatureReflex, "slReflexSetOptions", reflex) && reflex(options) == sl::Result::eOk;
    if (!available) { LOG_ERROR(Render_Vulkan, "DLSS-G device or Reflex unavailable"); return; }
    sl::DLSSGState capabilities{};
    if (fg_state(sl::ViewportHandle{0}, capabilities, nullptr) != sl::Result::eOk ||
        capabilities.numFramesToGenerateMax == 0) {
        LOG_ERROR(Render_Vulkan, "DLSS-G maximum generation count unavailable");
        return;
    }
    max_generated = capabilities.numFramesToGenerateMax;
    supports_dynamic = capabilities.bIsDynamicMFGSupported == sl::eTrue;
    dynamic_active = false;
    ready.store(true, std::memory_order_release);
#endif
}

namespace {
#ifdef NXN1X_STREAMLINE_SDK
// srmode: each DLSS mode's render range for an output size, asked of the runtime once per output size (slDLSSGetOptimalSettings); under mutex
constexpr sl::DLSSMode order[4]{sl::DLSSMode::eMaxQuality, sl::DLSSMode::eBalanced, sl::DLSSMode::eMaxPerformance, sl::DLSSMode::eUltraPerformance};
constexpr const char* names[4]{"Quality", "Balanced", "Performance", "Ultra Performance"};
void SrRanges(uint32_t ow, uint32_t oh) {
    if (range_ow == ow && range_oh == oh) return;
    range_ow = ow; range_oh = oh; have_ranges = false;
    PFun_slDLSSGetOptimalSettings* optimal{};
    if (!Function(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", optimal)) return;
    have_ranges = true;
    for (int m = 0; m < 4; ++m) {
        sl::DLSSOptions q{}; q.mode = order[m]; q.outputWidth = ow; q.outputHeight = oh; sl::DLSSOptimalSettings s{};
        if (optimal(q, s) != sl::Result::eOk) { rmin[m][0] = rmin[m][1] = 1; rmax[m][0] = rmax[m][1] = 0; continue; }
        rmin[m][0] = s.renderWidthMin; rmin[m][1] = s.renderHeightMin; rmax[m][0] = s.renderWidthMax; rmax[m][1] = s.renderHeightMax;
        LOG_INFO(Render_Vulkan, "srmode: {} for {}x{}: render {}x{} (min {}x{}, max {}x{})", names[m], ow, oh, s.optimalRenderWidth, s.optimalRenderHeight,
                 s.renderWidthMin, s.renderHeightMin, s.renderWidthMax, s.renderHeightMax);
    }
}
#endif
}  // namespace

// srfit (11-21 23:48 run, NPARK: "the picture stops and goes again" at an even 45-49 fps): the inputs of OoT's lower render shares (854x480 to 1138x640)
// are under the smallest size the runtime gives Performance (and Quality, Balanced: 1280x720); Ultra Performance takes 853x480 alone. An input under the
// feature's range is not one the feature takes, and its picture is suspected of standing still while the size stays there. The size DLSS is given:
// the render size raised to Performance's smallest (keeping its shape) when under it; ootdl_prep.comp resamples the colour, depth and motion to it.
// 0: no change (ranges unknown, or the input already in range)
extern "C" int nvn_sr_fit(uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh, uint32_t out[2]) {
    out[0] = iw; out[1] = ih;
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (!Active()) return 0;
    SrRanges(ow, oh);
    if (!have_ranges || !iw || !ih || iw == ow) return 0;
    const uint32_t mw = rmin[2][0], mh = rmin[2][1];
    if (!mw || !mh || (iw >= mw && ih >= mh)) return 0;
    uint32_t w = iw < mw ? mw : iw, h = (uint32_t)((uint64_t)ih * w / iw);
    if (h < mh) { h = mh; w = (uint32_t)((uint64_t)iw * h / ih); }
    if (w > ow) w = ow; if (h > oh) h = oh;
    out[0] = w; out[1] = h;
    return 1;
#else
    return 0;
#endif
}
extern "C" int nvn_sr_evaluate(void* cmd, const nvn_fg_image images[6], uint32_t iw, uint32_t ih,
                               uint32_t ow, uint32_t oh, const float mv[2], const float jitter[2],
                               float exposure, uint32_t flags, int reset, uint64_t network) {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (!Active() || !sr_options) return -1;
    const sl::ViewportHandle vp{1}; // Keep scene reconstruction independent of FG presentation tags.
    sl::DLSSOptions opts{};
    // srmode (11-21, NPARK: black screen with OoT's dynamic resolution, 854x480 to 1920x1080 into 2560x1440): the mode was picked from the ratio alone
    // (854 x 3 > 2560 made a 3x input Performance's), and an input outside a mode's render range is not what that feature was made for. Now each mode's
    // range for this output is asked of the runtime once (slDLSSGetOptimalSettings min / max), the current mode is kept while it takes the input (no
    // new feature, no history reset at each step), else the first of Quality, Balanced, Performance, Ultra Performance whose range holds it; DLAA at 1:1
    SrRanges(ow, oh);

    // srmode2 (11-21 23:41 run: 32 mode changes in 80 s, each a new feature and a stall: OoT's sizes from 854x480 to 1138x640 fit no mode's range, as the
    // runtime gives Quality, Balanced and Performance 1280x720 to 2560x1440 and Ultra Performance 853x480 alone, so the pick went back and forth): a mode
    // is kept while its largest render size takes the input (the feature is made for up to that size; a smaller input is DLSS's dynamic resolution),
    // and the first pick is Performance, the middle of OoT's 33 % to 75 % range, while its largest size takes the input
    // Native guest SR passes the actual render grid without nvn_sr_fit resampling.
    // Below a mode's minimum the runtime can report success with an all-zero image.
    constexpr uint32_t guest_sr = 1u << 31; // Set only by the NVN2 guest SR caller.
    const bool native_sr = (flags & guest_sr) && Settings::CurrentProgramIsSwitch2();
    const auto fits = [&](int m) {
        return rmax[m][0] > 0 && iw <= rmax[m][0] && ih <= rmax[m][1] &&
               (!native_sr || (iw >= rmin[m][0] && ih >= rmin[m][1]));
    };
    sl::DLSSMode pick = sl::DLSSMode::eOff;
    // Remake switches between native and sub-native inputs during cutscenes.
    // Keep one SR history only within the runtime's advertised Quality range.
    const bool remake_quality = configured_title_id.load(std::memory_order_relaxed) == 0x040093D0233B0000ULL &&
                                have_ranges && fits(0) && iw >= rmin[0][0] && ih >= rmin[0][1];
    if (remake_quality) pick = sl::DLSSMode::eMaxQuality;
    else if (iw == ow && ih == oh) pick = sl::DLSSMode::eDLAA;
    else if (have_ranges) {
        for (int m = 0; m < 4; ++m) if (order[m] == cur_mode && fits(m)) pick = cur_mode;
        if (pick == sl::DLSSMode::eOff && fits(2)) pick = order[2];   // Performance
        for (int m = 0; m < 4 && pick == sl::DLSSMode::eOff; ++m) if (fits(m)) pick = order[m];
        if (native_sr && pick == sl::DLSSMode::eOff) {
            // Let the caller use its spatial copy if no advertised range fits.
            for (int m = 0; m < 4; ++m) {
                if (rmax[m][0] && rmax[m][1]) {
                    sr_history = false;
                    return -3;
                }
            }
        }
    }
    if (pick == sl::DLSSMode::eOff)   // (no range holds it, or the runtime gave none: the nearest by ratio)
        pick = iw * 5ull <= ow * 2ull ? sl::DLSSMode::eUltraPerformance : iw * 9ull <= ow * 5ull ? sl::DLSSMode::eMaxPerformance :
               iw * 8ull <= ow * 5ull ? sl::DLSSMode::eBalanced : sl::DLSSMode::eMaxQuality;
    if (pick != cur_mode) {
        static unsigned changes{};
        if (++changes <= 32 || !(changes & (changes - 1)))
            LOG_INFO(Render_Vulkan, "srmode: {}x{} -> {}x{}: mode {} (was {}; {} changes)", iw, ih, ow, oh, int(pick), int(cur_mode), changes);
        cur_mode = pick;
    }
    opts.mode = pick;
    opts.outputWidth = ow;
    opts.outputHeight = oh;
    opts.preExposure = exposure > 0 && std::isfinite(exposure) ? exposure : 1.f;
    opts.colorBuffersHDR = (flags & 1) ? sl::eTrue : sl::eFalse;
    opts.useAutoExposure = (flags & 64) ? sl::eTrue : sl::eFalse;
    sl::FrameToken* frame = pending.token;
    auto result = sr_options(vp, opts);
    if (result == sl::Result::eOk && !frame) result = new_token(frame, nullptr);
    if (result != sl::Result::eOk || !frame) { sr_history = false; return result == sl::Result::eOk ? -2 : int(result); }
    sl::Constants c{};
    if (pending.camera && !pending.ambiguous) CameraConstants(pending, c);
    c.cameraAspectRatio = static_cast<float>(ow) / oh;
    c.cameraPinholeOffset = {0, 0};
    c.jitterOffset = {jitter[0], jitter[1]};
    // NGX MVLowRes is clear for vectors in output pixels. Keep depth on the render grid.
    const auto& motion = images[2];
    const bool output_motion = native_sr && !(flags & 2u) && ow && oh &&
        uint64_t(motion.x) + ow == motion.width && uint64_t(motion.y) + oh == motion.height;
    const auto mw = output_motion ? ow : iw;
    const auto mh = output_motion ? oh : ih;
    c.mvecScale = {mv[0] / mw, mv[1] / mh};
    c.depthInverted = flags & 8 ? sl::eTrue : sl::eFalse;
    c.cameraMotionIncluded = sl::eTrue;
    c.motionVectors3D = sl::eFalse;
    c.reset = reset || !sr_history || network != sr_network ? sl::eTrue : sl::eFalse;
    result = constants(c, *frame, vp);
    const sl::BufferType roles[]{sl::kBufferTypeScalingInputColor, sl::kBufferTypeDepth,
        sl::kBufferTypeMotionVectors, sl::kBufferTypeScalingOutputColor,
        sl::kBufferTypeBiasCurrentColorHint, sl::kBufferTypeExposure};
    sl::Resource resources[6]{};
    sl::Extent extents[6]{};
    sl::ResourceTag tags[6]{};
    const sl::BaseStructure* inputs[7]{&vp};
    unsigned count = 1;
    for (unsigned i = 0; i < 6; ++i) {
        const auto& im = images[i];
        if (!im.image) continue;
        auto& r = resources[i];
        r = sl::Resource(sl::ResourceType::eTex2d, im.image, im.memory, im.view, im.layout);
        r.width = im.width; r.height = im.height; r.nativeFormat = im.format;
        r.usage = im.usage; r.flags = im.flags; r.mipLevels = r.arrayLayers = 1;
        const bool output_grid = i == 3 || (i == 2 && output_motion);
        extents[i] = {im.y, im.x, i == 5 ? 1u : output_grid ? ow : iw,
                      i == 5 ? 1u : output_grid ? oh : ih};
        tags[i] = sl::ResourceTag(&r, roles[i], sl::ResourceLifecycle::eValidUntilEvaluate, &extents[i]);
        inputs[count++] = &tags[i];
    }
    discovery_quit.store(false, std::memory_order_relaxed);
    if ((!pending.nr_snapshotted || !pending.explicit_inputs) && images[1].image &&
        images[2].image) {
        if (NvnDlssNr::RecordInputsSnapshot(cmd, &images[1], &images[2], iw, ih, mw, mh,
                                            mv, reset != 0,
                                            (flags & 8u) != 0)) {
            pending.nr_snapshotted = true;
            pending.explicit_inputs = true;
        }
    }
    if (result == sl::Result::eOk) result = evaluate(sl::kFeatureDLSS, *frame, inputs, count, cmd);
    sr_history = result == sl::Result::eOk;
    pending.sr_evaluated |= sr_history;
    sr_network = network;
    return int(result);
#else
    return -1;
#endif
}

extern "C" int nvn_dlss_sr_wanted(void) { return Settings::dlss_upscale.GetValue() ? 1 : 0; }   // dlsstoggle: the setting (and its hotkey), read live by gfx_vk_exec.c ootdl_on
extern "C" void nvn_fg_explicit_source(void) {
    explicit_source.store(true, std::memory_order_relaxed);
    discovery_quit.store(false, std::memory_order_relaxed);
}   // fgrecon / fgcamera / ootdlss: no fgquit for this title
extern "C" void nvn_fg_keep_history_on_resize(void) { keep_on_resize.store(true, std::memory_order_relaxed); }   // fgcamera (gfx_vk_fg_camera.inc)
// fghold (Ocarina 11-29: with F10 on, DLSS-G generated only while the originals stayed under half the target; at 31-45 fps the 2x multiple went over 60,
// generation turned off and on again every few seconds, which read as the interpolation failing). While DLSS-G has the game's inputs and a fixed target, the
// game is held to the target divided by the multiple (60 -> 30), so the multiple stays put: the 2X / 30 -> 60 rule, for every title on its own.
// 0: no hold (frame generation off, no target, optical only, inputs not seen in the last second). An explicit NXN1X_FPS_CAP wins (hle_nvn.c fps_cap_wait)
extern "C" double nvn_fg_hold_fps(void) {
    if (!Active() || !Settings::dlss_frame_generation.GetValue() || Settings::dlss_fg_source.GetValue() == 2) return 0;
    const unsigned target = Settings::dlss_target_fps.GetValue();
    if (!target) return 0;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    const int64_t seen = last_ready_ns.load(std::memory_order_relaxed);
    if (!seen || now - seen > 1'000'000'000) return 0;
    return target / 2.0;
}
extern "C" int nvn_fg_collecting() {
#ifdef NXN1X_STREAMLINE_SDK
    // fgtoggle: the setting is read live (F10), so with frame generation switched off the replay collects nothing for it and its segments may go to the workers.
    // DLSS 5 Neural Rendering also reuses guest 3D depth/motion discovery when enabled in Auto or 3D-only mode.
    const bool fg_collect = ready.load(std::memory_order_acquire) && Settings::dlss_frame_generation.GetValue();
    const bool nr_collect = profile_ready.load(std::memory_order_acquire) && NvnDlssNr::Want3DInputs();
    return Active() && (fg_collect || nr_collect) &&
           (!discovery_quit.load(std::memory_order_relaxed) || profile.vertex != 0 || HasExplicitFgSource());
#else
    return 0;
#endif
}
extern "C" const nvn_fg_profile* nvn_fg_get_profile() {
#ifdef NXN1X_STREAMLINE_SDK
    if (Active() && (ready.load(std::memory_order_acquire) || profile_ready.load(std::memory_order_acquire)) && profile.vertex) return &profile;
#endif
    return nullptr;
}
extern "C" void nvn_fg_camera(const float* world, const float* projection) {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (!ready && !profile_ready) return;
    for (unsigned i = 0; i < 16; ++i)
        if (!std::isfinite(world[i]) || !std::isfinite(projection[i])) return;
    if (pending.camera && (std::memcmp(&pending.world, world, 64) ||
                           std::memcmp(&pending.projection, projection, 64))) pending.ambiguous = true;
    std::memcpy(&pending.world, world, 64);
    std::memcpy(&pending.projection, projection, 64);
    pending.camera = true;
#endif
}

extern "C" void nvn_fg_seal(uint64_t ticket) {
#ifdef NXN1X_STREAMLINE_SDK
    if (!Active()) return;
    {
        std::scoped_lock lock{mutex};
        pending.ticket = ticket;
        sealed[ticket % sealed.size()] = pending;
        pending = {};
    }
    NvnDlssNr::SealTicket(ticket);
#endif
}

// mkhl (NPARK 12-07, Mario Kart World): DLSS-G tells the HUD from the scene by a picture without it (kBufferTypeHUDLessColor); without one the HUD is
// interpolated with the scene. The game module re-records its last pass from the scene before the HUD (gfx_vk_mkdl.inc) and hands the picture over here; the
// composite draws it the way it draws the window texture (RendererVulkan::DrawHudless) and BeforePresent tags it. Only with DLSS 5 Neural Rendering off
// (NPARK: its output is not the picture the HUD-less one would match)
extern "C" int nvn_fg_hudless_wanted(void) {
#ifdef NXN1X_STREAMLINE_SDK
    return Active() && ready.load(std::memory_order_acquire) && Settings::dlss_frame_generation.GetValue() &&
           !Settings::dlss_nr.GetValue() && Settings::dlss_fg_source.GetValue() != 2;
#else
    return 0;
#endif
}
extern "C" void nvn_fg_hudless(const nvn_fg_image* image) {
#ifdef NXN1X_STREAMLINE_SDK
    if (!image || !image->image) return;
    std::scoped_lock lock{mutex};
    if (!ready) return;
    pending.hudless = *image;
    pending.has_hudless = true;
#else
    (void)image;
#endif
}
bool SuperResolved(uint64_t ticket) {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    const auto& inputs = sealed[ticket % sealed.size()];
    return ticket && inputs.ticket == ticket && inputs.sr_evaluated;
#else
    (void)ticket;
    return false;
#endif
}

bool HudlessOf(uint64_t ticket, HudlessImage& out) {
#ifdef NXN1X_STREAMLINE_SDK
    if (!ticket || !nvn_fg_hudless_wanted()) return false;
    std::scoped_lock lock{mutex};
    const auto& f = sealed[ticket % sealed.size()];
    if (f.ticket != ticket || !f.has_hudless) return false;
    out = {reinterpret_cast<uint64_t>(f.hudless.image), reinterpret_cast<uint64_t>(f.hudless.view),
           f.hudless.format, f.hudless.width, f.hudless.height, f.hudless.usage, f.hudless.flags};
    return true;
#else
    (void)ticket; (void)out;
    return false;
#endif
}

extern "C" void nvn_fg_tag(void* cmd, const nvn_fg_image* depth, const nvn_fg_image* motion,
                           uint32_t width, uint32_t height, const float* scale, const float* jitter, int reset,
                           int explicit_inputs) {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (!Active()) return;
    inputs_seen.store(true, std::memory_order_relaxed);
    if (!width || !height || !depth || !motion ||
        !std::isfinite(scale[0]) || !std::isfinite(scale[1]) ||
        !std::isfinite(jitter[0]) || !std::isfinite(jitter[1])) return;
    // Tag mode 2 is the explicit NVN2 output grid validated by fg_tag_guest_inputs.
    const bool output_motion = explicit_inputs == 2 && motion->x < motion->width &&
        motion->y < motion->height && Settings::CurrentProgramIsSwitch2();
    const auto mw = output_motion ? motion->width - motion->x : width;
    const auto mh = output_motion ? motion->height - motion->y : height;
    if ((!pending.nr_snapshotted || (explicit_inputs && !pending.explicit_inputs)) &&
        NvnDlssNr::Want3DInputs()) {
        bool depth_inv = false;
        if (pending.camera && !pending.ambiguous && pending.projection[2].z != 0.0f &&
            pending.projection[2].z != pending.projection[2].w) {
            const float z0 = -pending.projection[3].z / pending.projection[2].z;
            const float z1 = (pending.projection[3].w - pending.projection[3].z) /
                             (pending.projection[2].z - pending.projection[2].w);
            depth_inv = std::isfinite(z0) && std::isfinite(z1) && std::abs(z0) > std::abs(z1);
        }
        if (NvnDlssNr::RecordInputsSnapshot(cmd, depth, motion, width, height, mw, mh,
                                            scale, reset != 0,
                                            depth_inv)) {
            pending.nr_snapshotted = true;
        }
    }
    if (!ready || pending.ambiguous) return;
    if (presenting.token && generation + 1 - presenting.generation >= sealed.size()) return;
    if (pending.explicit_inputs && !explicit_inputs) return;
    if (pending.tagged && pending.explicit_inputs == bool(explicit_inputs)) {
        pending.multiple_inputs = true;
        return;
    }
    pending.tagged = pending.multiple_inputs = false;
    pending.explicit_inputs = explicit_inputs != 0;
    auto& frame = pending.token;
    if (new_token(frame, nullptr) != sl::Result::eOk || !frame) return;
    pending.index = *frame;
    pending.generation = ++generation;
    pending.width = width;
    pending.height = height;
    sl::Resource resources[2]{};
    sl::Extent extents[2]{};
    sl::ResourceTag tags[2]{};
    const nvn_fg_image* inputs[]{depth, motion};
    for (int i = 0; i < 2; ++i) {
        const auto& in = *inputs[i];
        auto& r = resources[i];
        r = sl::Resource(sl::ResourceType::eTex2d, in.image, in.memory, in.view, in.layout);
        r.width = in.width;
        r.height = in.height;
        r.nativeFormat = in.format;
        r.usage = in.usage;
        r.flags = in.flags;
        r.mipLevels = r.arrayLayers = 1;
        extents[i] = {in.y, in.x, i ? mw : width, i ? mh : height};
        tags[i] = sl::ResourceTag(&r, i ? sl::kBufferTypeMotionVectors : sl::kBufferTypeDepth,
                                  sl::ResourceLifecycle::eOnlyValidNow, &extents[i]);
    }
    const auto result = set_tags(*frame, sl::ViewportHandle{0}, tags, 2, cmd);
    pending.tagged = result == sl::Result::eOk;
    pending.scale = {scale[0]/float(mw), scale[1]/float(mh)};
    pending.jitter = {jitter[0], jitter[1]};
    pending.reset = reset != 0;
    static unsigned reports{};
    if (reports++ < 4)
        LOG_INFO(Render_Vulkan, "DLSS-G guest depth {}x{}, motion {}x{}, tagging result {}",
                 width, height, mw, mh, int(result));
#endif
}

void ResetHistory() {
    NvnDlssNr::ResetHistory();
#ifdef NXN1X_STREAMLINE_SDK
    if (!Active()) return;
    std::scoped_lock lock{mutex};
    sr_history = false;
    previous = pending = presenting = {};
    cadence = {};
    sealed = {};
    if (enabled && fg_options(sl::ViewportHandle{0}, sl::DLSSGOptions{}) == sl::Result::eOk)
        enabled = parallel_active = false;
#endif
}

unsigned OpticalTarget(uint64_t ticket) {
    if (!Settings::dlss_frame_generation.GetValue()) return 0;
    if (Settings::dlss_fg_source.GetValue() == 1) return 0;   // fgsource: DLSS-G only (no optical interpolation)
    const unsigned target = Settings::dlss_target_fps.GetValue();
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    if (enabled) return 0;
    const auto& f = sealed[ticket % sealed.size()];
    // fgfill (11-21 23:48 run, NPARK: "it stutters enormously" with DLSS on): a frame with DLSS-G's inputs was left to DLSS-G alone, which makes whole multiples
    // only, so with the originals at 45-58 fps under the 60 target it generated nothing (multiplier 1) and the optical interpolation stood aside too: 45-58
    // fps went to a 60 Hz present unevenly, where before the inputs existed the optical interpolation filled each frame pair up to 60. Now the optical
    // interpolation fills whenever DLSS-G is not generating (enabled above), inputs or not
    const unsigned want = target ? target : MonitorHz(Clock::now());
    // fgprio (NPARK 12-07, Mario Kart World: DLSS-G in the replay, never in races): DLSS-G comes first. An optical frame clears the original's DLSS-G
    // ticket, so with optical frames after every 30 fps original DLSS-G never reached "ready" again once off. An original with all of DLSS-G's inputs,
    // at a rate DLSS-G can multiply (2x or more), is left to DLSS-G; fgfill's case (multiplier 1) still gets optical frames.
    // With a fixed target the rate is not measured here: fghold (nvn_fg_hold_fps) holds the game to half the target only while DLSS-G sees ready
    // inputs, so in the 23:12 run the optical frames kept "ready" rare, the hold came and went, the race ran at 31-32 fps and the measured multiple
    // stayed 1 (60 / 31.5): the optical frames kept themselves in place
    sl::Constants c{};
    const bool inputs = ticket && f.ticket == ticket && ticket > last_ticket && f.camera && !f.ambiguous && f.tagged && !f.multiple_inputs &&
                        f.token && generation - f.generation < sealed.size() && uint32_t(*f.token) == f.index && CameraConstants(f, c);
    const bool multiplies = target ? Settings::dlss_fg_source.GetValue() != 2 : cadence.Multiplier(want, max_generated) > 1;
    if (inputs && multiplies) return 0;
    return want;
#else
    return target;
#endif
}

InputCompletion TakeInputCompletion() {
#ifdef NXN1X_STREAMLINE_SDK
    std::scoped_lock lock{mutex};
    const auto completion = input_completion;
    input_completion = {};
    return completion;
#else
    return {};
#endif
}

void BeforePresent(uint64_t ticket, const uint32_t* region, const HudlessImage* hudless) {
#ifdef NXN1X_STREAMLINE_SDK
    if (!Active()) return;
    std::scoped_lock lock{mutex};
    if (!ready) return;
    RefreshFgEnvFlags();
    const bool fg_on = Settings::dlss_frame_generation.GetValue();
    const bool nr_on = Settings::dlss_nr.GetValue();
    if ((fg_on && !prev_fg_setting) || (nr_on && !prev_nr_setting)) {
        if (fg_on && !prev_fg_setting) {
            dlssg_failed = false;
            zero_run = 0;
        }
        discovery_quit.store(false, std::memory_order_relaxed);
        discovery_presents.store(0, std::memory_order_relaxed);
    }
    prev_fg_setting = fg_on;
    prev_nr_setting = nr_on;
    const auto& f = sealed[ticket % sealed.size()];
    sl::Constants c{};
    present_stage = !fg_on ? "switched-off" : Settings::dlss_fg_source.GetValue() == 2 ? "optical-chosen" : dlssg_failed ? "dlssg-not-presenting" : !ticket ? "geometry-or-ticket" :   // fgtoggle: F10 off turns DLSS-G off below
        ticket <= last_ticket || f.ticket != ticket ? "frame-ticket" :
        !f.camera ? "camera" : f.ambiguous ? "conflicting-cameras" :
        !f.tagged ? "depth-motion-tag" : f.multiple_inputs ? "multiple-inputs" :
        !f.token || generation - f.generation >= sealed.size() || uint32_t(*f.token) != f.index ? "token" :
        !CameraConstants(f, c) ? "camera-constants" :
        constants(c, *f.token, sl::ViewportHandle{0}) != sl::Result::eOk ? "sdk-constants" : "ready";
    {   // fgstage (log only): which checks held DLSS-G back, as counts every 2 s while any present was not ready (the optical-flow window lines do not name it)
        static std::array<std::pair<const char*, unsigned>, 16> counts{};
        static Clock::time_point window{};
        for (auto& [name, n] : counts) {
            if (name && name != present_stage) continue;
            name = present_stage;
            ++n;
            break;
        }
        const auto now = Clock::now();
        if (window == Clock::time_point{}) window = now;
        if (now - window >= std::chrono::seconds(2)) {
            std::string line;
            bool held = false;
            for (const auto& [name, n] : counts) {
                if (!name) break;
                held |= std::string_view(name) != "ready";
                line += fmt::format("{}{} {}", line.empty() ? "" : ", ", name, n);
            }
            if (held) LOG_INFO(Render_Vulkan, "fgstage: last 2 s: {} (DLSS-G {})", line, enabled ? "generating" : "off");
            counts = {};
            window = now;
        }
    }
    bool valid = std::string_view(present_stage) == "ready";
    if (valid) last_ready_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
    const bool has_hl = hudless && hudless->image && hudless->view;
    if (valid) {
        const size_t hl_slot = uint32_t(*f.token) % hudless_tagged.size();
        sl::Extent area{region[0], region[1], region[2], region[3]};
        sl::ResourceTag tags[2]{{nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle{}, &area}};
        uint32_t ntags = 1;
        sl::Resource hl{};
        if (has_hl) {   // mkhl: the composited picture without the HUD, the backbuffer's size and format, read before the present
            hl = sl::Resource(sl::ResourceType::eTex2d, reinterpret_cast<void*>(hudless->image), nullptr, reinterpret_cast<void*>(hudless->view), VK_IMAGE_LAYOUT_GENERAL);
            hl.width = hudless->width;
            hl.height = hudless->height;
            hl.nativeFormat = hudless->format;
            hl.flags = hudless->flags;
            hl.usage = hudless->usage ? hudless->usage
                                      : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            hl.mipLevels = hl.arrayLayers = 1;
            tags[ntags++] = sl::ResourceTag(&hl, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, &area);
        } else if (hudless_tagged[hl_slot]) {
            tags[ntags++] = sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, nullptr);
        }
        auto tagged = set_tags(*f.token, sl::ViewportHandle{0}, tags, ntags, nullptr);
        if (tagged == sl::Result::eOk && ntags > 1) {
            if (has_hl) {
                hudless_tagged.fill(true);
            } else {
                hudless_tagged[hl_slot] = false;
            }
        } else if (tagged != sl::Result::eOk && ntags > 1) {   // (refused with the picture without the HUD: the backbuffer alone, as before; said once)
            if (has_hl) {
                static bool said{};
                if (!said) { said = true; LOG_WARNING(Render_Vulkan, "mkhl: the picture without the HUD was refused (tag result {}): DLSS-G gets the backbuffer alone", int(tagged)); }
            } else {
                static bool said_clear{};
                if (!said_clear) { said_clear = true; LOG_WARNING(Render_Vulkan, "mkhl: clearing the HUD-less tag returned {}", int(tagged)); }
            }
            ntags = 1;
            tagged = set_tags(*f.token, sl::ViewportHandle{0}, tags, ntags, nullptr);
        }
        {   // mkhl (log only): presents with the HUD-less tag, every 1800
            static uint64_t with{}, all{};
            with += (has_hl && ntags > 1 && tagged == sl::Result::eOk);
            if (++all % 1800 == 0) LOG_INFO(Render_Vulkan, "mkhl: {} of the last 1800 ready presents carried a picture without the HUD (last tag result {})", with, int(tagged));
            if (all % 1800 == 0) with = 0;
        }
        if (tagged != sl::Result::eOk) {
            valid = false;
            present_stage = "backbuffer-region";
        }
    } else if (ticket && f.ticket == ticket && f.token &&
               generation - f.generation < sealed.size() && uint32_t(*f.token) == f.index) {
        const size_t hl_slot = uint32_t(*f.token) % hudless_tagged.size();
        if (hudless_tagged[hl_slot]) {
            sl::ResourceTag clear_hl{nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, nullptr};
            if (set_tags(*f.token, sl::ViewportHandle{0}, &clear_hl, 1, nullptr) == sl::Result::eOk) {
                hudless_tagged[hl_slot] = false;
            }
        }
    }
    const auto now = Clock::now();
    const unsigned preset = Settings::dlss_target_fps.GetValue();
    const unsigned target = preset ? preset : MonitorHz(now);
    unsigned requested = valid && target ? cadence.Multiplier(target, max_generated) : 1;
    // A new fixed-rate session starts at the producer's half-target pace.
    // Loading and untagged presents must not choose its first multiplier.
    if (valid && preset && f.explicit_inputs && max_generated && (cadence.fps > 0 || enabled) &&
        Settings::CurrentProgramIsSwitch2() && !std::getenv("NXN1X_FPS_CAP") &&
        nvn_fg_hold_fps() > 0) {
        if (!previous.ticket) {
            cadence = {};
        }
        // The producer is paced at half the target. Generate one frame per
        // original even when a slow sample would select a higher multiplier.
        requested = 2;
    }
    bool dynamic = !preset && supports_dynamic && valid && cadence.fps > 0 &&
                   cadence.fps < target * .99;
    if (!preset) {
        if (enabled && native_baseline > 0 && cadence.fps > 0 && cadence.fps < native_baseline * .9)
            retry_auto = now + std::chrono::seconds(3);
        if (now < retry_auto) { requested = 1; dynamic = false; }
        if (!enabled) native_baseline = cadence.fps;
    }
    const bool generate = dynamic || requested > 1;
    // Motion and depth are copied at tagging time. Keep the default queue ordering
    // for HUD-less images, which can be reused outside the presentation thread.
    bool parallel = generate && preset && nr_on && !has_hl && input_fence_supported &&
                    !parallel_unavailable && Settings::CurrentProgramIsSwitch2();
    if (parallel != parallel_active || generate != enabled ||
        (enabled && (dynamic != dynamic_active || (!dynamic && requested != multiplier)))) {
        sl::DLSSGOptions o{};
        o.mode = dynamic ? sl::DLSSGMode::eDynamic : generate ?
            (preset ? sl::DLSSGMode::eOn : sl::DLSSGMode::eAuto) : sl::DLSSGMode::eOff;
        o.numFramesToGenerate = requested > 1 ? requested - 1 : 1;
        // (NX2navi nx2_sl.cpp: off without this flag frees the generator's resources and on makes them again inside the present, a 100-150 ms frame each time;
        // with it off only suspends. The cadence turns generation on and off as the original rate crosses the target: those were stutters too)
        o.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
        if (parallel)
            o.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockNoClientQueues;
        auto result = fg_options(sl::ViewportHandle{0}, o);
        if (parallel && result != sl::Result::eOk) {
            parallel_unavailable = true;
            parallel = false;
            o.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
            result = fg_options(sl::ViewportHandle{0}, o);
        }
        if (result == sl::Result::eOk) {
            parallel_active = parallel;
            enabled = generate;
            dynamic_active = dynamic;
            multiplier = requested;

        }
        LOG_INFO(Render_Vulkan, "DLSS-G ticket {} original {:.2f} FPS target {} mode {} fixed multiplier {} result {}",
                 ticket, cadence.fps, target, int(o.mode), dynamic ? 0 : requested, int(result));
    }
    presenting = {};
    if (valid && enabled) {
        presenting = f;
        marker(sl::PCLMarker::ePresentStart, *f.token);
    }
#endif
}

void AfterPresent(uint64_t ticket, uint64_t original_ticket, bool accepted, bool generated) {
    // Presents count only while frame generation or DLSS 5 3D input collection is on: with both off nothing collects inputs
    const bool collecting_wanted =
        (ready.load(std::memory_order_acquire) && Settings::dlss_frame_generation.GetValue()) ||
        (profile_ready.load(std::memory_order_acquire) && NvnDlssNr::Want3DInputs());
    if (collecting_wanted && !profile.vertex && !inputs_seen.load(std::memory_order_relaxed) &&
        !discovery_quit.load(std::memory_order_relaxed) && !HasExplicitFgSource() && FgQuitLimit() != 0 &&
        discovery_presents.fetch_add(1, std::memory_order_relaxed) + 1 >= FgQuitLimit()) {
        discovery_quit.store(true, std::memory_order_relaxed);
        LOG_INFO(Render_Vulkan, "fgquit: no frame generation inputs found in {} presents: automatic frame generation input discovery stops, the draws go to "
                 "the parallel recording workers (NXN1X_FG_DISCOVERY_PRESENTS=0: keep looking)", FgQuitLimit());
    }
    static const bool frame_metrics = [] {
        const char* enabled = std::getenv("DM_VK_FRAME_METRICS");
        return enabled && std::string_view(enabled) == "1";
    }();
    if (frame_metrics && accepted && !generated && original_ticket) {
        // Use the same original identity as the FPS counter, even with FG off.
        static std::mutex metrics_mutex;
        static uint64_t previous_ticket{}, sequence{};
        std::scoped_lock metrics_lock{metrics_mutex};
        if (original_ticket != previous_ticket) {
            previous_ticket = original_ticket;
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            LOG_INFO(Render_Vulkan, "FRAME_METRICS original seq={} ticket={} present_ns={}",
                     ++sequence, original_ticket, now_ns);
        }
    }
#ifdef NXN1X_STREAMLINE_SDK
    if (!Settings::dlss_frame_generation.GetValue() && !ready.load()) { VideoCommon::FgStatus::mode.store(VideoCommon::FgStatus::Off, std::memory_order_relaxed); return; }
    std::scoped_lock lock{mutex};
    const auto& f = presenting;
    const auto now = Clock::now();
    // fgoverlay (NPARK 11-21: "DLSS FG shows in the overlay oddly, late"): the FG row was the 2 s log window's: a change (F10, DLSS-G starting or standing
    // aside, the multiplier) showed up to 2 s later, and a window with both DLSS-G and optical presents counted only DLSS-G's frames. The row's state is now
    // this present's (DLSS-G when this present was a DLSS-G one that showed frames, optical when an optical frame went out in the last 0.25 s), and its rates
    // are a 0.5 s window of their own: originals, and every frame shown (DLSS-G's shown count, optical frames, originals presented without either)
    static Clock::time_point ov_start{}, ov_optical{}, ov_dlssg_at{};
    static u64 ov_orig{}, ov_out{};
    const auto ov_publish = [&](bool dlssg_now) {
        namespace F = VideoCommon::FgStatus;
        const bool on = Settings::dlss_frame_generation.GetValue();
        if (dlssg_now) ov_dlssg_at = now;
        dlssg_now = ov_dlssg_at != Clock::time_point{} && now - ov_dlssg_at < std::chrono::milliseconds(250);   // (held 0.25 s, as the optical state: no flicker between presents)
        const bool optical_now = ov_optical != Clock::time_point{} && now - ov_optical < std::chrono::milliseconds(250);
        F::mode.store(!on ? F::Off : dlssg_now ? F::Dlssg : optical_now ? F::Optical : F::Waiting, std::memory_order_relaxed);
        F::multiplier.store(multiplier, std::memory_order_relaxed);
        if (ov_start == Clock::time_point{}) { ov_start = now; ov_orig = ov_out = 0; return; }
        const double s = std::chrono::duration<double>(now - ov_start).count();
        if (s < 0.5) return;
        F::original_fps10.store(u32(ov_orig / s * 10 + .5), std::memory_order_relaxed);
        F::output_fps10.store(u32(ov_out / s * 10 + .5), std::memory_order_relaxed);
        ov_start = now; ov_orig = ov_out = 0;
    };
    if (generated) { if (accepted) { ++sample_optical; ++ov_out; ov_optical = now; ov_publish(false); } return; }
    if (accepted && original_ticket) {
        if (enabled && f.ticket == ticket && f.token && !dynamic_active &&
            Settings::dlss_target_fps.GetValue() && Settings::CurrentProgramIsSwitch2()) {
            cadence.ObserveFixed(original_ticket, now);
        } else {
            cadence.Observe(original_ticket, now);
        }
    } else {
        cadence = {};
    }
    previous = {};
    bool ov_dlssg = false; u32 ov_shown = accepted ? 1u : 0u;   // fgoverlay: this present's frames shown
    if (enabled && f.ticket == ticket && f.token) {
        marker(sl::PCLMarker::ePresentEnd, *f.token);
        if (accepted) {
            previous = f; last_ticket = ticket;
        }
        // dlssgcheck2 (NPARK 11-21: "output under the originals at 51 s and 214 s, 0.5-1 fps"): that figure was the measure's, not DLSS-G's. The SDK's
        // numFramesActuallyPresented is what the last present showed (2 with one generated frame: NX2navi nx2_sl.cpp nx2sl_present_marker), and it was read
        // once a 2 s window and divided by the window, so 2 shown became "1 fps". Now it is read after each DLSS-G present and summed. A present that showed
        // nothing (or a status other than OK) twice in a row is output under the originals: DLSS-G goes off for the run at once, with the reason logged
        sl::DLSSGState ps{};
        const auto pr = fg_state(sl::ViewportHandle{0}, ps, nullptr);
        input_fence_supported = pr == sl::Result::eOk && ps.inputsProcessingCompletionFence &&
                                ps.lastPresentInputsProcessingCompletionFenceValue;
        if (parallel_active) {
            if (accepted && input_fence_supported) {
                input_completion = {ps.inputsProcessingCompletionFence,
                                    ps.lastPresentInputsProcessingCompletionFenceValue};
            } else {
                // No reliable timeline point. Drain once before fallback or recreation.
                input_completion.drain = true;
                parallel_unavailable = true;
            }
        }
        ++sample_gen_presents;
        if (pr == sl::Result::eOk && ps.status == sl::DLSSGStatus::eOk && ps.numFramesActuallyPresented > 0) { sample_shown += ps.numFramesActuallyPresented; zero_run = 0;
            ov_shown = ps.numFramesActuallyPresented; ov_dlssg = ps.numFramesActuallyPresented > 1; }
        else if (++zero_run >= 2 && !dlssg_failed) {
            dlssg_failed = true;
            // In parallel mode BeforePresent turns FG off after consuming the fence.
            if (!parallel_active && fg_options(sl::ViewportHandle{0}, sl::DLSSGOptions{}) == sl::Result::eOk)
                enabled = false;
            LOG_WARNING(Render_Vulkan, "dlssgcheck: DLSS-G present at ticket {} showed {} frames (result {}, status {:#x}), {} such presents in a row: output under the originals, DLSS-G off for this run",
                        ticket, ps.numFramesActuallyPresented, int(pr), unsigned(ps.status), zero_run);
        }
    }
    if (accepted && original_ticket && original_ticket != counted_ticket) {
        ++sample_originals; ++ov_orig;
        counted_ticket = original_ticket;
    }
    ov_out += ov_shown; ov_publish(ov_dlssg);   // fgoverlay
    sample_generation |= enabled;
    if (sample_start == Clock::time_point{} || now - sample_start >= std::chrono::seconds(2)) {
        sl::DLSSGState state{};
        const auto result = ready ? fg_state(sl::ViewportHandle{0}, state, nullptr) : sl::Result::eErrorNotInitialized;
        if (sample_start != Clock::time_point{}) {
            const double seconds = std::chrono::duration<double>(now - sample_start).count();
            // (dlssgcheck2: the output of a window with DLSS-G presents is what those presents showed, summed per present, plus the originals presented without it)
            const double shown_fps = (sample_shown + (sample_originals > sample_gen_presents ? sample_originals - sample_gen_presents : 0)) / seconds;
            if (sample_optical && !sample_generation) {
                LOG_INFO(Render_Vulkan, "FG source=optical-flow original FPS={:.2f} output FPS={:.2f} originals={} generated={}",
                         sample_originals / seconds, (sample_originals + sample_optical) / seconds,
                         sample_originals, sample_optical);
            } else if (!sample_generation) {
                LOG_INFO(Render_Vulkan, "DLSS-G FG=off stage={} original FPS={:.2f} output FPS={:.2f} source=accepted-originals",
                         present_stage, sample_originals / seconds, sample_originals / seconds);
            } else if (result == sl::Result::eOk && state.status == sl::DLSSGStatus::eOk) {
                LOG_INFO(Render_Vulkan, "DLSS-G FG={} stage={} original FPS={:.2f} output FPS={:.2f} source=SDK shown={} over {} DLSS-G presents, originals={}",
                         enabled, present_stage, sample_originals / seconds, shown_fps, sample_shown, sample_gen_presents, sample_originals);
            } else {
                LOG_INFO(Render_Vulkan, "DLSS-G stage={} original FPS={:.2f} output FPS=unavailable SDK result={} status={}",
                         present_stage, sample_originals / seconds, int(result), unsigned(state.status));
            }
        }
        sample_start = now;
        sample_originals = 0;
        sample_generation = false;
        sample_optical = 0;
        sample_shown = sample_gen_presents = 0;
    }
    presenting = {};
    auto& slot = sealed[ticket % sealed.size()];
    if (slot.ticket == ticket) slot = {};
#endif
}
}
