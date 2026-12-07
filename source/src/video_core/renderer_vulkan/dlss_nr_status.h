// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include "common/common_types.h"

namespace VideoCommon::DlssNrStatus {

enum Mode : u32 {
    Off = 0,
    MissingDll = 1,
    Idle = 2,
    Active3D = 3,
    ActiveFeeder = 4,
};

inline std::atomic<u32> mode{Off};
inline std::atomic<u32> width{0};
inline std::atomic<u32> height{0};
inline std::atomic<u32> model{0};

} // namespace VideoCommon::DlssNrStatus
