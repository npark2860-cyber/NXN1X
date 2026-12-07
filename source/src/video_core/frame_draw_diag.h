// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

#include "common/common_types.h"

// frmdiag (NXN1X_FRAME_DRAW_DIAG=<period>[,<frames>], log only, off by default): in the emulated
// GPU mode, every <period> shown frames, the draws of <frames> consecutive frames (default 4):
// render target, viewport and the textures each draw binds, then the image the frame shows.
// For pictures that differ between consecutive frames.
namespace VideoCommon::FrameDrawDiag {

struct Config {
    u64 period{};
    u64 frames{4};
};

inline const Config& Get() {
    static const Config config = [] {
        Config result;
        const char* const text = std::getenv("NXN1X_FRAME_DRAW_DIAG");
        if (text == nullptr) {
            return result;
        }
        char* end{};
        result.period = std::strtoull(text, &end, 10);
        if (end != nullptr && *end == ',') {
            result.frames = std::strtoull(end + 1, nullptr, 10);
        }
        if (result.frames == 0 || result.frames >= result.period) {
            result.period = 0;
        }
        return result;
    }();
    return config;
}

inline std::atomic<u64> shown_frames{0};
inline std::atomic<u32> draws_in_frame{0};

// True while the frame being drawn is one of a dumped group.
inline bool Active() {
    const Config& config = Get();
    if (config.period == 0) {
        return false;
    }
    const u64 frame = shown_frames.load(std::memory_order_relaxed);
    return frame >= config.period && frame % config.period < config.frames;
}

// True while a dumped frame is drawn and NXN1X_FRAME_DRAW_DIAG_VALUES=1 asks for the values the
// game's memory holds for each draw (indices, vertices, constant buffers) as well.
inline bool ValuesActive() {
    static const bool wanted = [] {
        const char* const value = std::getenv("NXN1X_FRAME_DRAW_DIAG_VALUES");
        return value != nullptr && value[0] == '1';
    }();
    return wanted && Active();
}

// True while the frame being shown (its draws done, the counter already advanced) is a dumped one.
inline bool ShowingActive() {
    const Config& config = Get();
    if (config.period == 0) {
        return false;
    }
    const u64 frame = shown_frames.load(std::memory_order_relaxed);
    return frame > config.period && (frame - 1) % config.period < config.frames;
}

} // namespace VideoCommon::FrameDrawDiag
