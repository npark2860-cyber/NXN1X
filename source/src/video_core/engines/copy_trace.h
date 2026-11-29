// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/common_types.h"

namespace Tegra::Engines::CopyTrace {

// Each engine samples these settings on its first transfer.
[[nodiscard]] inline u64 ReadDestinationBase() {
    const char* value = std::getenv("EDEN_NX2_TRACE_DST");
    return value ? std::strtoull(value, nullptr, 16) : 0;
}

[[nodiscard]] constexpr bool ContainsDestination(u64 base, GPUVAddr address) {
    constexpr u64 trace_size = 32ULL << 20;
    return base != 0 && address >= base && address < base + trace_size;
}

[[nodiscard]] inline bool RenderTargetTraceRequested() {
    return std::getenv("EDEN_NX2_RT_TRACE") != nullptr;
}

} // namespace Tegra::Engines::CopyTrace
