// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <string_view>

#include <fmt/format.h>

#include "common/common_types.h"

namespace VideoCommon::Nvn {

// Neither the Maxwell nor the rescue cache is a source of direct-first recipes.
inline std::string DirectFirstCacheName(std::string_view stem, u32 version, bool split) {
    return fmt::format("{}.v{}{}.direct1.bin", stem, version, split ? ".texsplit" : "");
}

// Each call constructs all stage environments and derives the key afresh.
// Exceptions (including invalid input and allocation failures) propagate.
template <typename Build, typename Stopped>
auto BuildWithNvn2Fallback(Build&& build, Stopped&& stopped) {
    bool direct = false;
    auto* pipeline = build(false, direct);
    if (pipeline || !direct || stopped()) {
        return pipeline;
    }
    direct = false;
    return build(true, direct);
}

} // namespace VideoCommon::Nvn
