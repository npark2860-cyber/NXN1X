// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>
#include <chrono>

#include "common/common_types.h"

namespace Core::NCE::Diagnostics {

// Log the first four events, then each power of two.
[[nodiscard]] constexpr bool ShouldLogSample(u64 count) noexcept {
    return count <= 4 || std::has_single_bit(count);
}

[[nodiscard]] inline s64 SteadyClockNanoseconds() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace Core::NCE::Diagnostics
