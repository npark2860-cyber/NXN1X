// NXN1X 2-Channel NVN Host Policy & Per-Game Mode Switch Layer.
//
// Replaces scattered Title ID checks, magic index arrays (dm_title_default),
// and ad-hoc Switch 1/2 branches with one explicit, declarative policy table.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dm.h"
#include "nvnh_policy.h"

#define UNSET (-999999)
#define OOT_SWITCH2_TITLE_ID UINT64_C(0x0400486024DEC000)

typedef struct {
    nvnh_opt_t opt;
    int        val;
} nvnh_opt_kv_t;

typedef struct {
    uint64_t       id;
    const char    *name;
    nvnh_channel_t channel;
    nvnh_mode_t    mode;
    int            re_engine;
    int            costed_dispatch;
    int            parallel_samples;
    int            overlap_replay;
    nvnh_opt_kv_t  overrides[17];  // terminated by {.opt = NVNH_OPT_COUNT}
} nvnh_game_profile_t;

#define OPT_END { NVNH_OPT_COUNT, 0 }

// Declarative per-game table. The values are the ones nxn1x's title defaults (nvnh_rt.c, before the policy table) gave each title; only Donkey Kong Bananza takes
// the parallel-recording settings measured in nxn1x_gem (11-27). To add or tune a game, add an entry here, never a title check in the backend
static const nvnh_game_profile_t g_game_profiles[] = {
    // ======================== Channel 1: Switch 1 (NVN1) ========================
    {
        .id        = 0x010074F013262000ull,
        .name      = "Xenoblade Chronicles 3",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_SW1_2X_PERSIST,   // 2X: 4K targets kept, no per-pass write-back to 1X
        .overrides = {
            { NVNH_OPT_S56_RT_WB,   1 },   // save thumbnail and terrain write-back
            { NVNH_OPT_S56_IMG_WB,  1 },   // the 320x180 RGBA8 IMAGE|COMPRESSIBLE thumbnail
            { NVNH_OPT_CB_DRAW_CUT, 128 }, // s62: 10 parts a frame reach the GPU while the rest is recorded
            { NVNH_OPT_FG_RECON,    1 },   // DLSS-G from its own temporal reconstruction's depth and motion (gfx_vk_fg_recon.inc)
            OPT_END,
        },
    },
    {
        .id        = 0x0100F2C0115B6000ull,
        .name      = "Zelda: Tears of the Kingdom",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_SW1_2X_STRICT,    // 2X: per-pass write-back to 1X kept
        .overrides = {
            { NVNH_OPT_RENDER_COND, 1 },   // its clears are skipped by conditional rendering
            { NVNH_OPT_S56_RT_WB,   1 },   // terrain tiles written back into their storage
            { NVNH_OPT_CB_DRAW_CUT, 32 },
            // the replay ran inside the game's submit: ~11 ms a frame of its thread on top of the wait for the GPU (11-29 01:18 run, 40 fps at 2X 4K).
            // On a thread of its own (11-20 runs with DM_VK_ASYNC=1: 42-45 fps, picture fine)
            { NVNH_OPT_ASYNC_REPLAY, 1 },
            { NVNH_OPT_FG_CAMERA,    1 },   // DLSS-G from the scene depth and its camera block (gfx_vk_fg_camera.inc): 2X held to 30, frame generation to 60
            OPT_END,
        },
    },
    {
        .id        = 0x01004A4010FEA000ull,
        .name      = "Bayonetta 3",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            // Its passes read and write the game's pools heavily (depth pass storage writes, vertex fetch); on imported memory the N1X GPU takes
            // 20-30 ms a frame at 2X, on device-local copies about 4 ms (11-20 runs: import 28-31 fps, copy 59 fps)
            { NVNH_OPT_POOL_MODE, 1 },
            // copy mode's page compare and upload (about 6 ms a submission) and the replay ran inside the game's submit: 18 ms a frame of its thread
            // (01:06 run, GPU 4 ms, 50 fps). On a thread of their own the game records the next frame meanwhile
            { NVNH_OPT_ASYNC_REPLAY, 1 },
            { NVNH_OPT_FG_CAMERA,    2 },   // DLSS-G from the scene depth and its camera block c3 (gfx_vk_fg_camera.inc, profile 2): held to 30, frame generation to 60
            OPT_END,
        },
    },
    {
        .id        = 0x01007EF00011E000ull,
        .name      = "Zelda: Breath of the Wild",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_Z4_LINEAR_WB, 1 },
            OPT_END,
        },
    },

    // ======================== Channel 2: Switch 2 (NVN2) ========================
    {
        .id        = 0x040093D0233B0000ull,
        .name      = "FINAL FANTASY VII REMAKE INTERGRADE",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            // Requests four 60 Hz ticks even during 30 Hz Bink playback. Keep faster requests.
            { NVNH_OPT_MAX_PRESENT_ITV, 2 },
            OPT_END,
        },
    },
    {
        .id        = 0x040074A01BF12000ull,
        .name      = "Donkey Kong Bananza",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,     1 },
            { NVNH_OPT_PARALLEL_WORKERS, 4 },    // 6 on the N1X (gfx_vk_core.c vk_par_init)
            { NVNH_OPT_RENDER_COND,      1 },    // agl wraps composite clears in SetRenderEnableConditional
            { NVNH_OPT_RD_KEEP,          1 },
            { NVNH_OPT_SEG_TARGET,       512 },
            { NVNH_OPT_CB_DRAW_CUT,      -1 },   // auto: 8192 with sw2_perf (part 1 cut early at 1024)
            { NVNH_OPT_PASS_SPLIT,       -1 },   // auto: 8192 with sw2_perf
            { NVNH_OPT_SW2_PERF,         1 },
            { NVNH_OPT_MAX_PRESENT_ITV,  2 },    // its speed controller sets 3 (20 fps) after a slow frame and stays there
            { NVNH_OPT_BARRIER_POLICY,   2 },    // s64: a texture-invalidating barrier kept pending until a draw reads an attachment (pass ends saved)
            { NVNH_OPT_BARRIER_MODE,     3 },    // s63: a full barrier with no work since the last one left out; writes only made available
            { NVNH_OPT_WK_SECONDARY_CB,  1 },    // consecutive worker segments of one pass in one render pass (secfix: a run that cannot is recorded again as primaries)
            { NVNH_OPT_GPU_MEMCOND,      1 },    // mcond: its ~20 render conditions a frame on GPU-written memory gated on the GPU, their draws to the workers
            { NVNH_OPT_OCC_KEYED_DEFAULT, 1 },   // Keep same-pass secondary command buffers eligible as in 2.5.
            { NVNH_OPT_REPLAY_25,       1 },
            { NVNH_OPT_DIRECT_FENCE_WAIT, 1 },   // Avoid a guest sleep on each frame's blocking fence wait.
            OPT_END,
        },
    },
    {
        .id        = OOT_SWITCH2_TITLE_ID,
        .name      = "Zelda: Ocarina of Time (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,        1 },
            { NVNH_OPT_PARALLEL_WORKERS,    2 },
            { NVNH_OPT_TEX_FLUSH_UPLOAD,    1 },
            { NVNH_OPT_TEX_DIRTY_UPLOAD,    1 },
            { NVNH_OPT_RENDER_COND,         1 },   // Owl's conditional clear protects the prepass depth used by its EQUAL passes
            { NVNH_OPT_APP_POOL_MB,         9216 },
            { NVNH_OPT_OOT_UPSCALE_STANDIN, 1 },
            { NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 1 },
            { NVNH_OPT_OOT_LIGHTING_SAMPLERS, 1 },
            { NVNH_OPT_OOT_EAGER_POOLS, 1 },
            { NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400C76024710000ull,
        .name      = "PRAGMATA",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .re_engine = 1,
        .costed_dispatch = 1,
        .parallel_samples = 1,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY, 1 },     // one outstanding present on the replay thread
            { NVNH_OPT_PASS_TIMES, 30 },      // one serial measurement per 30 presents
            OPT_END,
        },
    },
    {
        .id        = 0x04006E001823C001ull,
        .name      = "Sonic Racing: CrossWorlds",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            // Let independent first-use draws build concurrently. Keep submission synchronous.
            { NVNH_OPT_PARALLEL_WORKERS, 4 }, // par_start selects six on N1X
            { NVNH_OPT_FG_CAMERA, 4 }, // translated-world camera and reversed scene depth
            OPT_END,
        },
    },
    {
        .id        = 0x0400C3F00006E000ull,
        .name      = "Mario Kart World",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY,     1 },   // replay off the game's submit thread, as OoT and DK: without it a pipeline build or a long
                                                // replay stood the game still (1.4-1.6 s frames at the first race scenes, 11-28)
            { NVNH_OPT_PARALLEL_WORKERS, 4 },   // as nxn1x_gem's MKW entry and DK
            { NVNH_OPT_RENDER_COND,  1 },   // agl wraps its clears in render conditions
            { NVNH_OPT_APP_POOL_MB,  9216 },
            { NVNH_OPT_MKW_DLAA,     1 },   // DLSS (DLAA) in place of its SMAA blend (adriadam10/mkw-recomp PR 462); NXN1X_MKW_DLAA=0 off
            OPT_END,
        },
    },
    {
        .id        = 0x0400D4201C6EA000ull,
        .name      = "Mario Tennis Fever",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },   // it calls SetRenderEnableConditional; without this every conditional draw is drawn
            { NVNH_OPT_OCC_S3,       1 },   // its render conditions read samples-passed reports: with the fixed value Mario stayed a black silhouette
            OPT_END,
        },
    },
    {
        .id        = 0x0400569027BF4000ULL,
        .name      = "Resident Evil 4 Gold Edition (Switch 2)",
        .overlap_replay = 1,
        .channel   = NVNH_CH_SWITCH2,
        .re_engine = 1,
        .mode      = NVNH_MODE_SW2_STD,   // as in nxn1x_gem, where its notices, menu and movie were drawn; the default mode left the screen black
        .overrides = {
            { NVNH_OPT_ASYNC_REPLAY, 1 },     // keep at most one queued present
            OPT_END,
        },
    },
    {
        .id        = 0x04000470212CE000ULL,
        .name      = "Kunitsu-Gami: Path of the Goddess",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .re_engine = 1,
        .overrides = { OPT_END },
    },
    {
        .id        = 0x04007EF00011E001ULL,
        .name      = "Zelda: Breath of the Wild (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_FG_CAMERA,    5 },   // view-projection at c3 + 48, paired with the scene's D32F
            OPT_END,
        },
    },
    {
        .id        = 0x0400F2C0115B6001ULL,
        .name      = "Zelda: Tears of the Kingdom (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },   // it calls SetRenderEnableConditional ("the host draws anyway"): its clears are skipped by conditional rendering, as the Switch 1 version's
            { NVNH_OPT_OCC_S3,       1 },   // its render conditions read samples-passed reports, as Wonder's and RDR's
            { NVNH_OPT_S56_RT_WB,    1 },   // terrain tiles written back into their storage, as the Switch 1 version
            { NVNH_OPT_FG_CAMERA,    3 },   // DLSS-G from the scene depth and its camera block, as the Switch 1 version (gfx_vk_fg_camera.inc, profile 3)
            OPT_END,
        },
    },
    {
        .id        = 0x040015100B514001ULL,
        .name      = "Super Mario Bros. Wonder (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },   // agl, as Mario Tennis Fever: it calls SetRenderEnableConditional; drawn anyway, Mario's body and the scene came out dark
            { NVNH_OPT_OCC_S3,       1 },   // its render conditions read samples-passed reports, as Fever's (Mario a dark silhouette with the fixed value)
            OPT_END,
        },
    },
    {
        .id        = 0x0400341027E14000ull,
        .name      = "Stellar Blade (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            // compute fa7d15f69a982266 adds atomically into a storage texel buffer: 130-190 ms a frame on imported pages, 0.54 ms on a
            // device-local copy (12-09 runs). Hybrid converts only the chunks atomics reach; whole copy mode cost 10-13 fps
            { NVNH_OPT_POOL_MODE,    2 },
            // its converted chunks average 2.8 MB: compared whole at every sync they cost 38 ms a frame; write-tracked 0.4-1.0 ms with steady faults (12-10 run)
            { NVNH_OPT_S28_UNTRACKED_MB, 0 },
            OPT_END,
        },
    },
    {
        .id        = 0x040000B0196AA000ull,
        .name      = "Red Dead Redemption (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },   // it calls SetRenderEnableConditional
            { NVNH_OPT_OCC_S3,       1 },   // ~1,250 samples-passed reports a frame compared in pairs, no reset: with the fixed value every pair was equal and far NPCs stayed hidden
            OPT_END,
        },
    },
    {
        .id        = 0x0100F43008C44000ull,
        .name      = "Pokemon Legends: Z-A",
        .channel   = NVNH_CH_SWITCH1,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_RENDER_COND,  1 },   // it calls SetRenderEnableConditional; without this every conditional draw is drawn
            { NVNH_OPT_OCC_S3,       1 },   // its render conditions read samples-passed reports, so they need the real GPU counts
            OPT_END,
        },
    },
    {
        .id        = 0x04003F40232DE000ull,
        .name      = "Hyrule Warriors: Age of Imprisonment",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_BARRIER_POLICY, 2 },   // cache-only barrier deferral
            { NVNH_OPT_PASS_TIMES,     1 },
            { NVNH_OPT_APP_POOL_MB,    9216 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400453019AA8001ull,
        .name      = "Xenoblade Chronicles X (Switch 2)",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_XCX_LEGACY_SECTORS, 1 },
            OPT_END,
        },
    },
    {
        .id        = 0x0400245021D2C000ull,
        .name      = "Yoshi and the Mysterious Book",
        .channel   = NVNH_CH_SWITCH2,
        .mode      = NVNH_MODE_DEFAULT,
        .overrides = {
            { NVNH_OPT_PKG_LEVEL_UPLOAD, 1 },   // streamed textures: old mips come by GPU copy, new ones by CPU; a whole upload put stale storage over the copied mips (black, rainbow Yoshis)
            { NVNH_OPT_VS_MIRROR, 1 },          // its skinning vertex shader reads bone rows (texel buffer) and storage buffers per vertex: from imported memory 0.3-1.5 ms a 434k-index draw, from device-local copies 0.03-0.09 ms
            OPT_END,
        },
    },
};

// Environment variable mapping for each policy option.
// Special parsers (strings like pool_mode / backend) are handled in env_override().
static const char *const g_opt_names[NVNH_OPT_COUNT] = {
    [NVNH_OPT_SCALE2X_PERSIST]     = "scale2x_persist",
    [NVNH_OPT_SCALE2X_LAZY_WB]     = "scale2x_lazy_wb",
    [NVNH_OPT_S56_RT_WB]           = "s56_rt_wb",
    [NVNH_OPT_S56_IMG_WB]          = "s56_img_wb",
    [NVNH_OPT_Z4_LINEAR_WB]        = "z4_linear_wb",
    [NVNH_OPT_IDX_MIRROR]          = "idx_mirror",
    [NVNH_OPT_POOL_MODE]           = "pool_mode",
    [NVNH_OPT_ASYNC_REPLAY]        = "async_replay",
    [NVNH_OPT_PARALLEL_WORKERS]    = "parallel_workers",
    [NVNH_OPT_BARRIER_POLICY]      = "barrier_policy",
    [NVNH_OPT_BARRIER_MODE]        = "barrier_mode",
    [NVNH_OPT_CB_DRAW_CUT]         = "cb_draw_cut",
    [NVNH_OPT_PASS_SPLIT]          = "pass_split",
    [NVNH_OPT_RENDER_COND]         = "render_cond",
    [NVNH_OPT_TEX_FLUSH_UPLOAD]    = "tex_flush_upload",
    [NVNH_OPT_TEX_DIRTY_UPLOAD]    = "tex_dirty_upload",
    [NVNH_OPT_RD_KEEP]             = "rd_keep",
    [NVNH_OPT_WK_SECONDARY_CB]     = "wk_secondary_cb",
    [NVNH_OPT_SEG_TARGET]          = "seg_target",
    [NVNH_OPT_APP_POOL_MB]         = "app_pool_mb",
    [NVNH_OPT_PASS_TIMES]          = "pass_times",
    [NVNH_OPT_TBUF_FRESH]          = "tbuf_fresh",
    [NVNH_OPT_OOT_UPSCALE_STANDIN] = "oot_standin",
    [NVNH_OPT_XCX_LEGACY_SECTORS]  = "xcx_legacy_sectors",
    [NVNH_OPT_SW2_HOST_EXT]        = "sw2_host_ext",
    [NVNH_OPT_SW2_PERF]            = "sw2_perf",
    [NVNH_OPT_FG_RECON]            = "fg_recon",
    [NVNH_OPT_MAX_PRESENT_ITV]     = "max_present_interval",
    [NVNH_OPT_SCALE2X_READY]       = "scale2x_ready",
    [NVNH_OPT_SCALE2X_LIGHT_BAR]   = "scale2x_lightbar",
    [NVNH_OPT_GPU_MEMCOND]         = "gpu_memcond",
    [NVNH_OPT_OCC_S3]              = "occ_s3",
    [NVNH_OPT_FG_CAMERA]           = "fg_camera",
    [NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = "oot_occ_unknown_visible",
    [NVNH_OPT_OOT_LIGHTING_SAMPLERS] = "oot_lighting_samplers",
    [NVNH_OPT_OOT_EAGER_POOLS] = "oot_eager_pools",
    [NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = "oot_join_replay_present",
    [NVNH_OPT_PKG_LEVEL_UPLOAD]    = "pkg_level_upload",
    [NVNH_OPT_VS_MIRROR]           = "vs_mirror",
    [NVNH_OPT_MKW_DLAA]            = "mkw_dlaa",
    [NVNH_OPT_S28_UNTRACKED_MB]    = "s28_untracked_mb",
    [NVNH_OPT_OCC_KEYED_DEFAULT]   = "occ_keyed_default",
    [NVNH_OPT_DIRECT_FENCE_WAIT]   = "direct_fence_wait",
    [NVNH_OPT_REPLAY_25]           = "replay_25",
};

static const char *const g_opt_env[NVNH_OPT_COUNT] = {
    [NVNH_OPT_SCALE2X_PERSIST]     = "NXN1X_SCALE2X_PERSIST",
    [NVNH_OPT_SCALE2X_LAZY_WB]     = "DM_VK_LAZY_WRITEBACK",
    [NVNH_OPT_S56_RT_WB]           = "DM_VK_S56",
    [NVNH_OPT_S56_IMG_WB]          = "DM_VK_S56_IMG",
    [NVNH_OPT_Z4_LINEAR_WB]        = "DM_VK_Z4",
    [NVNH_OPT_IDX_MIRROR]          = "NXN1X_IDX_MIRROR",
    [NVNH_OPT_POOL_MODE]           = "NXN1X_POOL_MODE",
    [NVNH_OPT_ASYNC_REPLAY]        = "DM_VK_ASYNC",
    [NVNH_OPT_PARALLEL_WORKERS]    = "DM_VK_PARALLEL",
    [NVNH_OPT_BARRIER_POLICY]      = "DM_VK_S64",
    [NVNH_OPT_BARRIER_MODE]        = "DM_VK_S63",
    [NVNH_OPT_CB_DRAW_CUT]         = "DM_VK_CB_DRAWS",
    [NVNH_OPT_PASS_SPLIT]          = "DM_VK_PASS_SPLIT",
    [NVNH_OPT_RENDER_COND]         = "DM_GAME_RENDER_COND",
    [NVNH_OPT_TEX_FLUSH_UPLOAD]    = "DM_GAME_TEX_FLUSH_UPLOAD",
    [NVNH_OPT_TEX_DIRTY_UPLOAD]    = "DM_GAME_TEX_DIRTY_UPLOAD",
    [NVNH_OPT_RD_KEEP]             = "DM_VK_X_RDKEEP",
    [NVNH_OPT_WK_SECONDARY_CB]     = "DM_VK_WK_SEC",
    [NVNH_OPT_SEG_TARGET]          = "DM_VK_SEG_TARGET",
    [NVNH_OPT_APP_POOL_MB]         = "NXN1X_APP_POOL_MB",
    [NVNH_OPT_PASS_TIMES]          = "DM_VK_PASS_TIMES",
    [NVNH_OPT_TBUF_FRESH]          = "DM_VK_TBUF_FRESH",
    [NVNH_OPT_OOT_UPSCALE_STANDIN] = "NXN1X_OOT_STANDIN",
    [NVNH_OPT_XCX_LEGACY_SECTORS]  = "NXN1X_XCX_LEGACY_SECTORS",
    [NVNH_OPT_SW2_HOST_EXT]        = "NXN1X_SW2_HOST_EXT",
    [NVNH_OPT_SW2_PERF]            = "NXN1X_SW2_PERF",
    [NVNH_OPT_FG_RECON]            = "NXN1X_FG_RECON",
    [NVNH_OPT_MAX_PRESENT_ITV]     = "NXN1X_MAX_PRESENT_INTERVAL",
    [NVNH_OPT_SCALE2X_READY]       = "NXN1X_SCALE2X_READY",
    [NVNH_OPT_SCALE2X_LIGHT_BAR]   = "NXN1X_SCALE2X_LIGHTBAR",
    [NVNH_OPT_GPU_MEMCOND]         = "DM_VK_GPU_MEMCOND",
    [NVNH_OPT_OCC_S3]              = "NXN1X_OCC_S3",
    [NVNH_OPT_FG_CAMERA]           = "NXN1X_FG_CAMERA",
    [NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = "NXN1X_OOT_OCC_UNKNOWN_VISIBLE",
    [NVNH_OPT_OOT_LIGHTING_SAMPLERS] = "NXN1X_OOT_LIGHTING_SAMPLERS",
    [NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = "NXN1X_OOT_JOIN_REPLAY_PRESENT",
    [NVNH_OPT_PKG_LEVEL_UPLOAD]    = "NXN1X_PKG_LEVEL_UPLOAD",
    [NVNH_OPT_VS_MIRROR]           = "NXN1X_VS_MIRROR",
    [NVNH_OPT_MKW_DLAA]            = "NXN1X_MKW_DLAA",
    [NVNH_OPT_S28_UNTRACKED_MB]    = "DM_VK_S28_UNTRACKED_MB",
};

// ---------------- Channel default builders (strictly separated) ----------------

// Channel defaults: what the backend did before the policy table (nxn1x 2.1); a title changes them only through its entry above, the environment over all
static void policy_defaults_common(int v[NVNH_OPT_COUNT]) {
    v[NVNH_OPT_SCALE2X_PERSIST]     = 0;
    v[NVNH_OPT_SCALE2X_LAZY_WB]     = 0;
    v[NVNH_OPT_S56_RT_WB]           = 0;
    v[NVNH_OPT_S56_IMG_WB]          = 0;
    v[NVNH_OPT_Z4_LINEAR_WB]        = 1;
    v[NVNH_OPT_IDX_MIRROR]          = 0;
    v[NVNH_OPT_POOL_MODE]           = 0;    // import
    v[NVNH_OPT_ASYNC_REPLAY]        = 0;
    v[NVNH_OPT_PARALLEL_WORKERS]    = 0;
    v[NVNH_OPT_BARRIER_POLICY]      = 0;
    v[NVNH_OPT_BARRIER_MODE]        = 0;
    v[NVNH_OPT_CB_DRAW_CUT]         = 128;
    v[NVNH_OPT_PASS_SPLIT]          = 0;
    v[NVNH_OPT_RENDER_COND]         = DM_GAME_BUILT_RENDER_COND;
    v[NVNH_OPT_TEX_FLUSH_UPLOAD]    = DM_GAME_BUILT_TEX_FLUSH_UPLOAD;
    v[NVNH_OPT_TEX_DIRTY_UPLOAD]    = DM_GAME_BUILT_TEX_DIRTY_UPLOAD;
    v[NVNH_OPT_RD_KEEP]             = 0;
    v[NVNH_OPT_WK_SECONDARY_CB]     = 0;    // not ported: a segment that ends its pass inside a secondary command buffer was lost
    v[NVNH_OPT_SEG_TARGET]          = 128;
    v[NVNH_OPT_APP_POOL_MB]         = 0;
    v[NVNH_OPT_PASS_TIMES]          = 0;
    v[NVNH_OPT_TBUF_FRESH]          = 0;
    v[NVNH_OPT_OOT_UPSCALE_STANDIN] = 0;
    v[NVNH_OPT_XCX_LEGACY_SECTORS]  = 0;
    v[NVNH_OPT_SW2_HOST_EXT]        = 0;
    v[NVNH_OPT_SW2_PERF]            = 0;
    v[NVNH_OPT_FG_RECON]            = 0;
    v[NVNH_OPT_MAX_PRESENT_ITV]     = 0;
    v[NVNH_OPT_SCALE2X_READY]       = 0;
    v[NVNH_OPT_SCALE2X_LIGHT_BAR]   = 0;
    v[NVNH_OPT_GPU_MEMCOND]         = 0;
    v[NVNH_OPT_OCC_S3]              = 0;
    v[NVNH_OPT_FG_CAMERA]           = 0;
    v[NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = 0;
    v[NVNH_OPT_OOT_LIGHTING_SAMPLERS] = 0;
    v[NVNH_OPT_OOT_EAGER_POOLS] = 0;
    v[NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = 0;
    v[NVNH_OPT_PKG_LEVEL_UPLOAD]    = 0;
    v[NVNH_OPT_VS_MIRROR]           = 0;
    v[NVNH_OPT_MKW_DLAA]            = 0;
    v[NVNH_OPT_S28_UNTRACKED_MB]    = 4;
    v[NVNH_OPT_OCC_KEYED_DEFAULT]   = 0;
    v[NVNH_OPT_DIRECT_FENCE_WAIT]   = 0;
    v[NVNH_OPT_REPLAY_25]           = 0;
}
static void policy_defaults_sw1(int v[NVNH_OPT_COUNT]) {
    policy_defaults_common(v);
}
static void policy_defaults_sw2(int v[NVNH_OPT_COUNT]) {
    policy_defaults_common(v);
    v[NVNH_OPT_TBUF_FRESH]   = 1;   // as nvn_layer.cpp's NVN2 default DM_VK_TBUF_FRESH=1
    v[NVNH_OPT_SW2_HOST_EXT] = 1;   // the NVN2 *Deferred binds and mesh multi-draws
}
// the 2X split (nxn1x_gem): both modes scale a pass at its first use with the lighter copy barriers; XC3 (persist) keeps its 4K targets
// without the per-pass write-back to 1X (the write-back made it 10 fps), TotK (strict) keeps the write-back its 1X readers need
static void policy_apply_mode(nvnh_mode_t mode, int v[NVNH_OPT_COUNT]) {
    switch (mode) {
    case NVNH_MODE_SW1_2X_PERSIST:
        v[NVNH_OPT_SCALE2X_PERSIST]   = 1;
        v[NVNH_OPT_SCALE2X_READY]     = 1;
        v[NVNH_OPT_SCALE2X_LIGHT_BAR] = 1;
        break;
    case NVNH_MODE_SW1_2X_STRICT:
        v[NVNH_OPT_SCALE2X_PERSIST]   = 0;
        v[NVNH_OPT_SCALE2X_READY]     = 1;
        v[NVNH_OPT_SCALE2X_LIGHT_BAR] = 1;
        break;
    case NVNH_MODE_SW2_STD:
    case NVNH_MODE_DEFAULT:
    default:
        break;
    }
}
static int parse_mode_env(const char *s, nvnh_mode_t *out) {
    if (!s || !*s) return 0;
    if (!strcmp(s, "default") || !strcmp(s, "0"))        { *out = NVNH_MODE_DEFAULT; return 1; }
    if (!strcmp(s, "sw1_2x_persist") || !strcmp(s, "1")) { *out = NVNH_MODE_SW1_2X_PERSIST; return 1; }
    if (!strcmp(s, "sw1_2x_strict")  || !strcmp(s, "2")) { *out = NVNH_MODE_SW1_2X_STRICT; return 1; }
    if (!strcmp(s, "sw2_std") || !strcmp(s, "sw2_legacy") || !strcmp(s, "3")) { *out = NVNH_MODE_SW2_STD; return 1; }
    return 0;
}

static int parse_env_opt(nvnh_opt_t opt, const char *e, int *out) {
    if (!e || !*e) return 0;
    if (opt == NVNH_OPT_POOL_MODE) {
        if (!strcmp(e, "import") || !strcmp(e, "0")) { *out = 0; return 1; }
        if (!strcmp(e, "copy")   || !strcmp(e, "1")) { *out = 1; return 1; }
        if (!strcmp(e, "auto"))                      { *out = -1; return 1; }
        *out = 2; // hybrid
        return 1;
    }
    if (opt == NVNH_OPT_BARRIER_POLICY) {
        *out = atoi(e) == 2 ? 2 : (atoi(e) != 0 ? 1 : 0);
        return 1;
    }
    if (opt == NVNH_OPT_BARRIER_MODE) {
        *out = atoi(e) & 3;
        return 1;
    }
    *out = atoi(e);
    return 1;
}

// ---------------- Live policy state (lock-free readers, serialized updates) ----------------

static SRWLOCK              g_pol_lock = SRWLOCK_INIT;
static _Atomic uint64_t     g_pol_title;
static _Atomic int          g_pol_explicit_ch; // 0 = auto, 1 = SW1, 2 = SW2
static _Atomic int          g_pol_channel = NVNH_CH_SWITCH1;
static _Atomic int          g_pol_mode    = NVNH_MODE_DEFAULT;
static _Atomic int          g_pol_explicit_mode = -1;
static _Atomic uint64_t     g_pol_gen = 1;
static _Atomic int          g_pol_val[NVNH_OPT_COUNT];
static _Atomic int          g_pol_env_set[NVNH_OPT_COUNT];
static int                  g_pol_manual[NVNH_OPT_COUNT];
static _Atomic(const char*) g_pol_title_name;
static _Atomic int g_pol_re_engine, g_pol_costed_dispatch, g_pol_parallel_samples, g_pol_overlap_replay;
static _Atomic int          g_pol_inited;

static const nvnh_game_profile_t *find_profile(uint64_t id) {
    for (size_t i = 0; i < sizeof(g_game_profiles) / sizeof(g_game_profiles[0]); i++) {
        if (g_game_profiles[i].id == id) return &g_game_profiles[i];
    }
    return NULL;
}

static nvnh_channel_t infer_channel(uint64_t id, int explicit_ch, const nvnh_game_profile_t *prof) {
    if (explicit_ch == NVNH_CH_SWITCH1 || explicit_ch == NVNH_CH_SWITCH2) return (nvnh_channel_t)explicit_ch;
    if (dm_sdk_ounce()) return NVNH_CH_SWITCH2;
    if (prof && (prof->channel == NVNH_CH_SWITCH1 || prof->channel == NVNH_CH_SWITCH2)) return prof->channel;
    if (((id >> 56) & 0xffu) == 0x04u) return NVNH_CH_SWITCH2;
    return NVNH_CH_SWITCH1;
}

static void resolve_locked(void) {
    const uint64_t id = atomic_load(&g_pol_title);
    const int exp_ch  = atomic_load(&g_pol_explicit_ch);
    const nvnh_game_profile_t *prof = find_profile(id);
    const nvnh_channel_t ch = infer_channel(id, exp_ch, prof);

    int v[NVNH_OPT_COUNT];
    if (ch == NVNH_CH_SWITCH2) policy_defaults_sw2(v);
    else                       policy_defaults_sw1(v);

    // Determine active mode: profile default -> runtime explicit mode -> NXN1X_GAME_MODE env
    nvnh_mode_t mode = prof ? prof->mode : NVNH_MODE_DEFAULT;
    const int exp_mode = atomic_load(&g_pol_explicit_mode);
    if (exp_mode >= 0) mode = (nvnh_mode_t)exp_mode;
    nvnh_mode_t env_mode = mode;
    if (parse_mode_env(getenv("NXN1X_GAME_MODE"), &env_mode)) mode = env_mode;

    policy_apply_mode(mode, v);

    // Use the existing worker pool for verified Switch 2 RE Engine profiles.
    // par_start selects six on N1X. Explicit overrides retain precedence.
    const int re_engine = ch == NVNH_CH_SWITCH2 && prof && prof->re_engine;
    if (re_engine) v[NVNH_OPT_PARALLEL_WORKERS] = 4;

    // Apply per-game explicit option overrides
    if (prof) {
        for (size_t i = 0; i < sizeof(prof->overrides) / sizeof(prof->overrides[0]); i++) {
            const nvnh_opt_t o = prof->overrides[i].opt;
            if (o < 0 || o >= NVNH_OPT_COUNT) break;
            v[o] = prof->overrides[i].val;
        }
    }

    // Apply runtime C/C++ manual overrides (nvnh_set_opt)
    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        if (g_pol_manual[i] != UNSET) v[i] = g_pol_manual[i];
    }

    // Apply environment overrides (highest precedence for live A/B & diagnostics)
    int env_flags[NVNH_OPT_COUNT];
    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        env_flags[i] = 0;
        const char *ename = g_opt_env[i];
        if (!ename) continue;
        int ev = 0;
        if (parse_env_opt((nvnh_opt_t)i, getenv(ename), &ev)) {
            v[i] = ev;
            env_flags[i] = 1;
        }
    }

    // The OoT experiment can be disabled for an A/B but cannot be forced on another title.
    if (id != OOT_SWITCH2_TITLE_ID || ch != NVNH_CH_SWITCH2) {
        v[NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE] = 0;
        v[NVNH_OPT_OOT_LIGHTING_SAMPLERS] = 0;
        v[NVNH_OPT_OOT_EAGER_POOLS] = 0;
        v[NVNH_OPT_OOT_JOIN_REPLAY_PRESENT] = 0;
    }

    // Cross-option invariant: tex_dirty_upload requires tex_flush_upload
    if (v[NVNH_OPT_TEX_DIRTY_UPLOAD] && !v[NVNH_OPT_TEX_FLUSH_UPLOAD]) {
        v[NVNH_OPT_TEX_DIRTY_UPLOAD] = 0;
    }

    // Switch 2 is strictly 1X; never allow Switch 1 2X persistence to leak into Channel 2
    if (ch == NVNH_CH_SWITCH2) {
        v[NVNH_OPT_SCALE2X_PERSIST]   = 0;
        v[NVNH_OPT_SCALE2X_READY]     = 0;
        v[NVNH_OPT_SCALE2X_LIGHT_BAR] = 0;
    }

    for (int i = 0; i < NVNH_OPT_COUNT; i++) {
        atomic_store_explicit(&g_pol_val[i], v[i], memory_order_relaxed);
        atomic_store_explicit(&g_pol_env_set[i], env_flags[i], memory_order_relaxed);
    }
    atomic_store_explicit(&g_pol_channel, (int)ch, memory_order_relaxed);
    atomic_store_explicit(&g_pol_mode, (int)mode, memory_order_relaxed);
    atomic_store_explicit(&g_pol_title_name, prof ? prof->name : "generic", memory_order_relaxed);
    atomic_store_explicit(&g_pol_re_engine, re_engine, memory_order_relaxed);
    atomic_store_explicit(&g_pol_costed_dispatch, re_engine && prof->costed_dispatch, memory_order_relaxed);
    atomic_store_explicit(&g_pol_parallel_samples, re_engine && prof->parallel_samples, memory_order_relaxed);
    atomic_store_explicit(&g_pol_overlap_replay, re_engine && prof->overlap_replay, memory_order_relaxed);
    atomic_store_explicit(&g_pol_inited, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_pol_gen, 1, memory_order_release);
}

static void ensure_init(void) {
    if (atomic_load_explicit(&g_pol_inited, memory_order_acquire)) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
        resolve_locked();
    }
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_policy_set_title(uint64_t title_id) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_title, title_id);
    atomic_store(&g_pol_explicit_mode, -1);
    for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("title");
}

void nvnh_policy_set_channel(nvnh_channel_t channel) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_explicit_ch, (int)channel);
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("channel");
}

void nvnh_policy_select(uint64_t title_id, nvnh_channel_t channel) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_title, title_id);
    atomic_store(&g_pol_explicit_ch, (int)channel);
    atomic_store(&g_pol_explicit_mode, -1);
    for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("select");
}

void nvnh_policy_set_mode(nvnh_mode_t mode) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    atomic_store(&g_pol_explicit_mode, (int)mode);
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
    nvnh_policy_log("mode");
}

void nvnh_set_opt(nvnh_opt_t opt, int value) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    g_pol_manual[opt] = value;
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_clear_opt(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return;
    AcquireSRWLockExclusive(&g_pol_lock);
    if (atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        g_pol_manual[opt] = UNSET;
        resolve_locked();
    }
    ReleaseSRWLockExclusive(&g_pol_lock);
}

void nvnh_policy_refresh_env(void) {
    AcquireSRWLockExclusive(&g_pol_lock);
    if (!atomic_load_explicit(&g_pol_inited, memory_order_relaxed)) {
        for (int i = 0; i < NVNH_OPT_COUNT; i++) g_pol_manual[i] = UNSET;
    }
    resolve_locked();
    ReleaseSRWLockExclusive(&g_pol_lock);
}

nvnh_channel_t nvnh_channel(void)    { ensure_init(); return (nvnh_channel_t)atomic_load_explicit(&g_pol_channel, memory_order_relaxed); }
nvnh_mode_t    nvnh_mode(void)       { ensure_init(); return (nvnh_mode_t)atomic_load_explicit(&g_pol_mode, memory_order_relaxed); }
uint64_t       nvnh_title_id(void)   { return atomic_load_explicit(&g_pol_title, memory_order_relaxed); }
int            nvnh_costed_dispatch(void) { ensure_init(); return atomic_load_explicit(&g_pol_costed_dispatch, memory_order_relaxed); }
int            nvnh_parallel_samples(void) { ensure_init(); return atomic_load_explicit(&g_pol_parallel_samples, memory_order_relaxed); }
int            nvnh_overlap_replay(void) { ensure_init(); return atomic_load_explicit(&g_pol_overlap_replay, memory_order_relaxed); }
int            nvnh_re_engine_replay(void) { ensure_init(); return atomic_load_explicit(&g_pol_re_engine, memory_order_relaxed); }
const char    *nvnh_title_name(void) { ensure_init(); const char *n = atomic_load_explicit(&g_pol_title_name, memory_order_relaxed); return n ? n : "generic"; }
uint64_t       nvnh_policy_gen(void) { ensure_init(); return atomic_load_explicit(&g_pol_gen, memory_order_acquire); }

int nvnh_opt(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return 0;
    ensure_init();
    return atomic_load_explicit(&g_pol_val[opt], memory_order_relaxed);
}

int nvnh_opt_is_env_set(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return 0;
    ensure_init();
    return atomic_load_explicit(&g_pol_env_set[opt], memory_order_relaxed);
}

const char *nvnh_channel_name(nvnh_channel_t ch) {
    switch (ch) {
    case NVNH_CH_SWITCH1: return "CH1_SWITCH1";
    case NVNH_CH_SWITCH2: return "CH2_SWITCH2";
    default:              return "CH_AUTO";
    }
}

const char *nvnh_mode_name(nvnh_mode_t mode) {
    switch (mode) {
    case NVNH_MODE_SW1_2X_PERSIST: return "sw1_2x_persist";
    case NVNH_MODE_SW1_2X_STRICT:  return "sw1_2x_strict";
    case NVNH_MODE_SW2_STD:        return "sw2_std";
    case NVNH_MODE_DEFAULT:
    default:                       return "default";
    }
}

const char *nvnh_opt_name(nvnh_opt_t opt) {
    if (opt < 0 || opt >= NVNH_OPT_COUNT) return "unknown";
    return g_opt_names[opt] ? g_opt_names[opt] : "unknown";
}

void nvnh_policy_log(const char *reason) {
    ensure_init();
    const nvnh_channel_t ch = nvnh_channel();
    LOG("policy[%s]: ch=%s title=%016llx (%s) mode=%s | "
        "scale2x_persist=%d ready=%d lightbar=%d lazy_wb=%d async=%d par=%d s64=%d s63=%d cbcut=%d psplit=%d "
        "rcond=%d s56=%d s56_img=%d z4=%d idxmir=%d pool=%d rdk=%d wksec=%d seg=%d tbuf=%d app_mb=%d sw2_ext=%d sw2_perf=%d",
        reason ? reason : "-",
        nvnh_channel_name(ch),
        (unsigned long long)nvnh_title_id(),
        nvnh_title_name(),
        nvnh_mode_name(nvnh_mode()),
        nvnh_opt(NVNH_OPT_SCALE2X_PERSIST),
        nvnh_opt(NVNH_OPT_SCALE2X_READY),
        nvnh_opt(NVNH_OPT_SCALE2X_LIGHT_BAR),
        nvnh_opt(NVNH_OPT_SCALE2X_LAZY_WB),
        nvnh_opt(NVNH_OPT_ASYNC_REPLAY),
        nvnh_opt(NVNH_OPT_PARALLEL_WORKERS),
        nvnh_opt(NVNH_OPT_BARRIER_POLICY),
        nvnh_opt(NVNH_OPT_BARRIER_MODE),
        nvnh_opt(NVNH_OPT_CB_DRAW_CUT),
        nvnh_opt(NVNH_OPT_PASS_SPLIT),
        nvnh_opt(NVNH_OPT_RENDER_COND),
        nvnh_opt(NVNH_OPT_S56_RT_WB),
        nvnh_opt(NVNH_OPT_S56_IMG_WB),
        nvnh_opt(NVNH_OPT_Z4_LINEAR_WB),
        nvnh_opt(NVNH_OPT_IDX_MIRROR),
        nvnh_opt(NVNH_OPT_POOL_MODE),
        nvnh_opt(NVNH_OPT_RD_KEEP),
        nvnh_opt(NVNH_OPT_WK_SECONDARY_CB),
        nvnh_opt(NVNH_OPT_SEG_TARGET),
        nvnh_opt(NVNH_OPT_TBUF_FRESH),
        nvnh_opt(NVNH_OPT_APP_POOL_MB),
        nvnh_opt(NVNH_OPT_SW2_HOST_EXT),
        nvnh_opt(NVNH_OPT_SW2_PERF));
}
