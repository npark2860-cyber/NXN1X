// NXN1X 2-Channel NVN Host Policy & Per-Game Mode Switch Layer.
//
// Centralizes:
//   1. Host channel separation: Channel 1 (Switch 1 / NVN1) vs Channel 2 (Switch 2 / NVN2)
//   2. Per-game mode presets (nvnh_mode_t) and explicit named options (nvnh_opt_t)
//   3. Deterministic precedence: [channel defaults] -> [game mode preset] -> [game overrides]
//                                -> [runtime nvnh_set_opt()] -> [environment overrides]
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum nvnh_channel {
    NVNH_CH_AUTO    = 0,  // Inferred from title ID / SDK ounce flag
    NVNH_CH_SWITCH1 = 1,  // Channel 1: Switch 1 / NVN1 (0100... titles)
    NVNH_CH_SWITCH2 = 2,  // Channel 2: Switch 2 / NVN2 (0400... titles)
} nvnh_channel_t;

typedef enum nvnh_mode {
    NVNH_MODE_DEFAULT        = 0,  // Channel desktop Blackwell RTX baseline
    NVNH_MODE_SW1_2X_PERSIST = 1,  // Switch 1 4K persistent targets (skip per-pass 4K->1080p writeback)
    NVNH_MODE_SW1_2X_STRICT  = 2,  // Switch 1 4K strict writeback (for DRS/background 1X sampling)
    NVNH_MODE_SW2_STD        = 3,  // Switch 2 NVN2 native channel mode (secondary CB + Ampere + Mesh + DLSS)
} nvnh_mode_t;

typedef enum nvnh_opt {
    // Channel 1 (Switch 1) 2X / Writeback / Memory
    NVNH_OPT_SCALE2X_PERSIST = 0, // 1: keep 4K render targets persistent (no per-pass 4K->1080p blit)
    NVNH_OPT_SCALE2X_LAZY_WB,     // DM_VK_LAZY_WRITEBACK
    NVNH_OPT_S56_RT_WB,           // DM_VK_S56 (block-linear RT -> guest writeback)
    NVNH_OPT_S56_IMG_WB,          // DM_VK_S56_IMG (IMAGE|COMPRESSIBLE extension, e.g. XC3 thumbnails)
    NVNH_OPT_Z4_LINEAR_WB,        // DM_VK_Z4 (linear RT -> guest writeback, e.g. BotW)
    NVNH_OPT_IDX_MIRROR,          // NXN1X_IDX_MIRROR
    NVNH_OPT_POOL_MODE,           // NXN1X_POOL_MODE: 0=import, 1=copy, 2=hybrid, -1=auto(N1X:2/else:0)

    // Shared Execution / Batching / Barriers (channel defaults strictly separated)
    NVNH_OPT_ASYNC_REPLAY,        // DM_VK_ASYNC (0..4)
    NVNH_OPT_PARALLEL_WORKERS,    // DM_VK_PARALLEL (0..8)
    NVNH_OPT_BARRIER_POLICY,      // DM_VK_S64 (0=off, 1=defer, 2=pass merge)
    NVNH_OPT_BARRIER_MODE,        // DM_VK_S63 (0..3, -1=auto(N1X:3/else:0))
    NVNH_OPT_CB_DRAW_CUT,         // DM_VK_CB_DRAWS (0=unlimited, -1=auto)
    NVNH_OPT_PASS_SPLIT,          // DM_VK_PASS_SPLIT (0=off, -1=auto)
    NVNH_OPT_RENDER_COND,         // DM_GAME_RENDER_COND
    NVNH_OPT_TEX_FLUSH_UPLOAD,    // DM_GAME_TEX_FLUSH_UPLOAD
    NVNH_OPT_TEX_DIRTY_UPLOAD,    // DM_GAME_TEX_DIRTY_UPLOAD
    NVNH_OPT_RD_KEEP,             // DM_VK_X_RDKEEP

    // Channel 2 (Switch 2 / NVN2)
    NVNH_OPT_WK_SECONDARY_CB,     // DM_VK_WK_SEC (Iter 21 secondary CB pass merging)
    NVNH_OPT_SEG_TARGET,          // DM_VK_SEG_TARGET (parallel segment target draw count)
    NVNH_OPT_APP_POOL_MB,         // app_pool in MiB (0 = build default, 9216 = 9 GiB Switch 2)
    NVNH_OPT_PASS_TIMES,          // DM_VK_PASS_TIMES default
    NVNH_OPT_TBUF_FRESH,          // DM_VK_TBUF_FRESH (re-copy GPU-written texel buffers)
    NVNH_OPT_OOT_UPSCALE_STANDIN, // Ocarina of Time Switch 2 stand-in / occ-s3 / DLSS hook flag
    NVNH_OPT_XCX_LEGACY_SECTORS,  // Xenoblade X Switch 2 legacy sectors flag
    NVNH_OPT_SW2_HOST_EXT,        // Switch 2 NVN2 host API extensions (*Deferred binds, multi-draw mesh)
    NVNH_OPT_SW2_PERF,            // Switch 2 N1X performance extensions (part coalescing, occ-s3 workers, fast key/desc)
    NVNH_OPT_MAX_PRESENT_ITV,     // NXN1X_MAX_PRESENT_INTERVAL: the highest present interval the game may set (0 = any)
    NVNH_OPT_SCALE2X_READY,       // NXN1X_SCALE2X_READY: 1 = a 2X-eligible pass is scaled at its first use (nxn1x_gem); 0 = after its targets were seen two frames
    NVNH_OPT_SCALE2X_LIGHT_BAR,   // NXN1X_SCALE2X_LIGHTBAR: 1 = the 2X scale copies wait on the attachment/shader/transfer stages only (nxn1x_gem); 0 = all commands
    NVNH_OPT_GPU_MEMCOND,         // DM_VK_GPU_MEMCOND: 1 = render conditions on memory a GPU write may change gated on the GPU (gfx_vk_exec.c mcond); 0 = left to the replay thread
    NVNH_OPT_FG_RECON,            // NXN1X_FG_RECON: 1 = DLSS-G takes depth and motion from the game's own temporal reconstruction (Xenoblade 3: gfx_vk_fg_recon.inc)
    NVNH_OPT_OCC_S3,              // occ-s3 by default (DM_VK_OCC2 unset): real GPU occlusion counts and GPU-evaluated render conditions; 0 = the fixed occlusion value
    NVNH_OPT_FG_CAMERA,           // NXN1X_FG_CAMERA: 1 = DLSS-G gets the scene depth and camera motion computed from the game's camera block (Zelda: Tears of the Kingdom: gfx_vk_fg_camera.inc)
    NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, // OoT S3 keeps an unmeasured visibility report at 4096
    NVNH_OPT_OOT_LIGHTING_SAMPLERS,   // Match depth comparison to the shadow and fog shaders' texture reads
    NVNH_OPT_OOT_EAGER_POOLS,         // Make registered buffers visible to indirect shader reads immediately
    NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, // Finish recording the current present before the guest starts the next frame
    NVNH_OPT_PKG_LEVEL_UPLOAD,    // NXN1X_PKG_LEVEL_UPLOAD: 1 = s24 uploads again only the mip levels whose storage changed (levels a GPU copy filled keep the image)
    NVNH_OPT_VS_MIRROR,           // NXN1X_VS_MIRROR: 1 = vertex-stage texel buffers and read-only storage buffers in imported pool chunks read from the device-local vertex mirrors (vbmir)
    NVNH_OPT_MKW_DLAA,            // NXN1X_MKW_DLAA: 1 = Mario Kart World DLAA: DLSS in place of the SMAA blend, jitter and camera motion from its c4 camera block (gfx_vk_mkdl.inc)
    NVNH_OPT_S28_UNTRACKED_MB,    // DM_VK_S28_UNTRACKED_MB: copied pools up to this many MB are not write-tracked, compared whole at each sync (s28; 0 = all tracked)
    NVNH_OPT_OCC_KEYED_DEFAULT,   // Use the previous frame's keyed counts when no explicit occlusion mode is requested.
    NVNH_OPT_DIRECT_FENCE_WAIT,   // Wait for host completion without periodic guest sleeps.
    NVNH_OPT_REPLAY_25,          // Whole submissions and direct draw preparation as in 2.5.
    NVNH_OPT_COUNT
} nvnh_opt_t;

// Policy lifecycle: safe to call in any order during boot; each call re-resolves atomically.
void nvnh_policy_set_title(uint64_t title_id);
void nvnh_policy_set_channel(nvnh_channel_t channel);
void nvnh_policy_select(uint64_t title_id, nvnh_channel_t channel);

// Runtime mode & per-option control (bumps nvnh_policy_gen() for live consumers).
void nvnh_policy_set_mode(nvnh_mode_t mode);
void nvnh_set_opt(nvnh_opt_t opt, int value);
void nvnh_clear_opt(nvnh_opt_t opt);
void nvnh_policy_refresh_env(void);

// Fast lock-free queries.
nvnh_channel_t nvnh_channel(void);
nvnh_mode_t    nvnh_mode(void);
uint64_t       nvnh_title_id(void);
const char    *nvnh_title_name(void);
int            nvnh_re_engine_replay(void);
int            nvnh_costed_dispatch(void);
int            nvnh_parallel_samples(void);
int            nvnh_overlap_replay(void);
int            nvnh_opt(nvnh_opt_t opt);
int            nvnh_opt_is_env_set(nvnh_opt_t opt);
uint64_t       nvnh_policy_gen(void);

// Name helpers & single-line boot diagnostic summary.
const char *nvnh_channel_name(nvnh_channel_t ch);
const char *nvnh_mode_name(nvnh_mode_t mode);
const char *nvnh_opt_name(nvnh_opt_t opt);
void        nvnh_policy_log(const char *reason);

#ifdef __cplusplus
}
#endif
