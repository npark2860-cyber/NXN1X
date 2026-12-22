// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdlib>
#include "common/common_types.h"
#include "common/settings.h"

namespace Shader {

// RE4 Gold (Switch 2): its menu UI vertex shader (e43ef1dafc3ce09f) reads a bindless constant buffer
// in ALU instructions (op 0xb08), and the pipeline only builds in time when the global-memory
// helpers of the graphics stages are not inlined (inlined, the driver's compile stalled). Both are
// on for that title. NVN2 also accepts validated c[UR] operands in native
// graphics and compute programs, independently of the inlining policy.
// NXN1X_BINDLESS_ALU=1 / 0: on / off for every title
[[nodiscard]] inline bool NativeBindlessAluEnabled(bool native_stage) {
    static const int forced = [] {
        const char* const e = std::getenv("NXN1X_BINDLESS_ALU");
        return e && *e ? (*e == '0' ? 0 : 1) : -1;
    }();
    if (forced >= 0) {
        return forced == 1;
    }
    constexpr u64 Re4GoldProgramId = 0x0400569027BF4000ULL;
    return native_stage || Settings::GetCurrentProgramID() == Re4GoldProgramId;
}

[[nodiscard]] inline bool Re4UiShaderPathOn() {
    return NativeBindlessAluEnabled(false);
}

} // namespace Shader
