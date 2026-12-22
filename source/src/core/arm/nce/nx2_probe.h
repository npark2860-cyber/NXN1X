// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// Temporary diagnostic (NXN1X_NX2_PROBE=1, off otherwise): Mario Kart World's main frees a slot
// buffer whose block pointer ([obj+0xC0]) is already 0 about 48 s into the world-map loading
// screen, the heap lists break and a thread spins for good. These three sites go through the x18
// fallback trap (BRK #0xF000 + one dynarmic step of the original instruction), and the trap
// records who allocated, freed and signalled each slot buffer, so the first free of the buffer
// freed twice is logged. The sites are checked word by word and the probe stays off on a mismatch.

#include <array>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "core/arm/nce/x18_fallback.h"
#include "core/arm/nce/x18_site_patcher.h"
#include "core/hle/kernel/code_set.h"

namespace Core::NCE::Nx2Probe {

enum class Site : u8 { None, Free, Event, Alloc };

struct SiteDef {
    u32 offset; ///< from the module base
    u32 word;   ///< the original instruction expected there
    Site site;
};

inline constexpr std::array<SiteDef, 3> MkwSites{{
    {0x47ff44, 0xd10143ffU, Site::Free},  // sub sp, sp, #80: free(x0 heap, x1 object), after pacibsp
    {0xa13d4, 0x39402098U, Site::Event},  // ldrb w24, [x4, #8]: slot event handler (w1 event)
    {0xa1640, 0xf9004ea0U, Site::Alloc},  // str x0, [x21, #152]: the slot's buffer is stored
}};

#if NXN1X_DIAGNOSTICS
// gxqueue (diagnostic builds only, with NXN1X_NX2_PROBE): Super Mario Galaxy 0400FD8022DAA000 stops at boot because its Vulkan
// setup finds no queue family with GRAPHICS|COMPUTE (flags 3) and queueCount >= 1 (main text 0x70f130), then logs through a hook
// that is not code. Right after its vkGetPhysicalDeviceQueueFamilyProperties call (main text 0x70efb8, mov w0, #1) the game holds
// the families at x19+1364 (24-byte VkQueueFamilyProperties) and their count at x19+1360; the probe logs them.
inline constexpr u32 GalaxyQueueTextOffset = 0x70efb8;
inline constexpr u32 GalaxyQueueWord = 0x52800020U;

// gxdev: the queue families are fine; vkCreateDevice fails in the game's Vulkan driver (subsdk2) when the device object's
// method 112 (subsdk2 +0x1820760, blr x8) returns non-zero, and the driver then closes its channels. The probe logs the call's
// arguments just before it (+0x182075c, sub x7, x9, #97) and the returned code on the failure path (+0x1820768, mov x0, x19).
inline constexpr u32 GalaxyDevArgsOffset = 0x182075c;
inline constexpr u32 GalaxyDevArgsWord = 0xd1018527U;
inline constexpr u32 GalaxyDevFailOffset = 0x1820768;
inline constexpr u32 GalaxyDevFailWord = 0xaa1303e0U;
// gxdev: the check that fails is +0x1823320, which sends channel control 0x20801210 (32-byte arguments at sp) for each channel
// and returns false when it fails (+0x182348c, mov w0, wzr): the probe logs the control's result and the arguments.
inline constexpr u32 GalaxyCtrlFailOffset = 0x182348c;
inline constexpr u32 GalaxyCtrlFailWord = 0x2a1f03e0U;
// gxdev: the control fails with 0x38 because the driver (+0x19738) finds the requested compute preemption mode in no list of the
// device info (x22: +136 list, +144 count; graphics +120/+128). +0x198d4 (ldr x8, [x22, #144]) is right before that check.
inline constexpr u32 GalaxyModesOffset = 0x198d4;
inline constexpr u32 GalaxyModesWord = 0xf9404ac8U;
// gxdev: both lists are empty. NvRm builds them at sdk +0x5a9b20 (x0: its device object) only when [x0+56] >= 31 and
// [[x0+88]+16] >= 304, from the flags at [x0+104] (compute) and [x0+108] (graphics). The probe dumps both at its entry.
inline constexpr u32 GalaxyModeBuildOffset = 0x5a9b20;
inline constexpr u32 GalaxyModeBuildWord = 0xb9403808U;
// gxpipe: the loading screen never ends while a worker runs in the driver's pipeline code. Count the pipelines created and the
// pipeline-cache reads (the game saving its cache) at the second instruction (ldr x8, [x0]) of the three subsdk2 exports.
inline constexpr u32 GalaxyGraphicsPipelinesOffset = 0x2057304; // vkCreateGraphicsPipelines + 4
inline constexpr u32 GalaxyComputePipelinesOffset = 0x2057364;  // vkCreateComputePipelines + 4
inline constexpr u32 GalaxyCacheDataOffset = 0x2057244;         // vkGetPipelineCacheData + 4
inline constexpr u32 GalaxyEntryWord = 0xf9400008U;
#endif

struct State {
    bool enabled{};
    u64 module_base{};
#if NXN1X_DIAGNOSTICS
    u64 galaxy_queue_pc{}; // gxqueue: the guest address of the Galaxy site, 0 when not in use
    u64 galaxy_dev_args_pc{}; // gxdev: the guest addresses of the subsdk2 sites, 0 when not in use
    u64 galaxy_dev_fail_pc{};
    u64 galaxy_ctrl_fail_pc{};
    u64 galaxy_modes_pc{};
    u64 galaxy_mode_build_pc{};
    u64 galaxy_graphics_pipelines_pc{};
    u64 galaxy_compute_pipelines_pc{};
    u64 galaxy_cache_data_pc{};
#endif
};
inline State g_state{};

[[nodiscard]] inline bool EnvOn() {
    static const bool on = std::getenv("NXN1X_NX2_PROBE") != nullptr;
    return on;
}

inline void AddSites(std::string_view module, u64 load_base, std::span<const u8> image,
                     const Kernel::CodeSet::Segment& code, std::vector<X18FallbackSite>& sites) {
#if NXN1X_DIAGNOSTICS
    if (EnvOn() && module == "sdk" && g_state.galaxy_queue_pc != 0 && code.offset + code.size <= image.size() &&
        GalaxyModeBuildOffset + sizeof(u32) <= code.size) {
        u32 word{};
        std::memcpy(&word, image.data() + code.offset + GalaxyModeBuildOffset, sizeof(word));
        if (word != GalaxyModeBuildWord) {
            LOG_WARNING(Core_ARM, "NX2PROBE gxdev: sdk word differs, site off");
            return;
        }
        sites.push_back({
            .text_word_index = GalaxyModeBuildOffset / static_cast<u32>(sizeof(u32)),
            .instruction = word,
            .may_access_memory = X18Fallback::MayAccessGuestMemory(word),
        });
        g_state.galaxy_mode_build_pc = load_base + GetInteger(code.addr) + GalaxyModeBuildOffset;
        LOG_WARNING(Core_ARM, "NX2PROBE gxdev on: sdk mode list builder at {:#x}", g_state.galaxy_mode_build_pc);
        return;
    }
    if (EnvOn() && module == "subsdk2" && g_state.galaxy_queue_pc != 0 && code.offset + code.size <= image.size()) {
        const auto sub_text = image.subspan(code.offset, code.size);
        const auto word_at = [&sub_text](u32 offset) {
            u32 word{};
            if (offset + sizeof(u32) <= sub_text.size()) {
                std::memcpy(&word, sub_text.data() + offset, sizeof(word));
            }
            return word;
        };
        if (word_at(GalaxyDevArgsOffset) != GalaxyDevArgsWord || word_at(GalaxyDevFailOffset) != GalaxyDevFailWord ||
            word_at(GalaxyCtrlFailOffset) != GalaxyCtrlFailWord || word_at(GalaxyModesOffset) != GalaxyModesWord ||
            word_at(GalaxyGraphicsPipelinesOffset) != GalaxyEntryWord ||
            word_at(GalaxyComputePipelinesOffset) != GalaxyEntryWord || word_at(GalaxyCacheDataOffset) != GalaxyEntryWord) {
            LOG_WARNING(Core_ARM, "NX2PROBE gxdev: subsdk2 words differ, sites off");
            return;
        }
        for (const u32 offset : {GalaxyDevArgsOffset, GalaxyDevFailOffset, GalaxyCtrlFailOffset, GalaxyModesOffset,
                                 GalaxyGraphicsPipelinesOffset, GalaxyComputePipelinesOffset, GalaxyCacheDataOffset}) {
            const u32 word = word_at(offset);
            sites.push_back({
                .text_word_index = offset / static_cast<u32>(sizeof(u32)),
                .instruction = word,
                .may_access_memory = X18Fallback::MayAccessGuestMemory(word),
            });
        }
        const u64 text_base = load_base + GetInteger(code.addr);
        g_state.galaxy_dev_args_pc = text_base + GalaxyDevArgsOffset;
        g_state.galaxy_dev_fail_pc = text_base + GalaxyDevFailOffset;
        g_state.galaxy_ctrl_fail_pc = text_base + GalaxyCtrlFailOffset;
        g_state.galaxy_modes_pc = text_base + GalaxyModesOffset;
        g_state.galaxy_graphics_pipelines_pc = text_base + GalaxyGraphicsPipelinesOffset;
        g_state.galaxy_compute_pipelines_pc = text_base + GalaxyComputePipelinesOffset;
        g_state.galaxy_cache_data_pc = text_base + GalaxyCacheDataOffset;
        LOG_WARNING(Core_ARM, "NX2PROBE gxdev on: subsdk2 at {:#x}", text_base);
        return;
    }
#endif
    if (!EnvOn() || module != "main" || g_state.enabled) {
        return;
    }
    const u64 text_start = GetInteger(code.addr);
    if (code.offset + code.size > image.size()) {
        return;
    }
    const auto text = image.subspan(code.offset, code.size);
#if NXN1X_DIAGNOSTICS
    if (GalaxyQueueTextOffset + sizeof(u32) <= code.size) {   // gxqueue: the Galaxy site when its word matches
        u32 word{};
        std::memcpy(&word, text.data() + GalaxyQueueTextOffset, sizeof(word));
        if (word == GalaxyQueueWord) {
            sites.push_back({
                .text_word_index = GalaxyQueueTextOffset / static_cast<u32>(sizeof(u32)),
                .instruction = word,
                .may_access_memory = X18Fallback::MayAccessGuestMemory(word),
            });
            g_state.module_base = load_base;
            g_state.galaxy_queue_pc = load_base + text_start + GalaxyQueueTextOffset;
            g_state.enabled = true;
            LOG_WARNING(Core_ARM, "NX2PROBE gxqueue on: main text+{:#x} at {:#x}", GalaxyQueueTextOffset,
                        g_state.galaxy_queue_pc);
            return;
        }
    }
#endif
    for (const auto& def : MkwSites) {
        if (def.offset < text_start || def.offset - text_start + sizeof(u32) > code.size) {
            LOG_WARNING(Core_ARM, "NX2PROBE main+{:#x} is outside .text: probe off", def.offset);
            return;
        }
        u32 word{};
        std::memcpy(&word, text.data() + (def.offset - text_start), sizeof(word));
        if (word != def.word) {
            LOG_WARNING(Core_ARM, "NX2PROBE main+{:#x} holds {:#010x}, not {:#010x}: probe off",
                        def.offset, word, def.word);
            return;
        }
    }
    for (const auto& def : MkwSites) {
        sites.push_back({
            .text_word_index = static_cast<u32>((def.offset - text_start) / sizeof(u32)),
            .instruction = def.word,
            .may_access_memory = X18Fallback::MayAccessGuestMemory(def.word),
        });
    }
    g_state.module_base = load_base;
    g_state.enabled = true;
    LOG_WARNING(Core_ARM, "NX2PROBE on: {} sites in main at {:#x}", MkwSites.size(), load_base);
}

} // namespace Core::NCE::Nx2Probe
