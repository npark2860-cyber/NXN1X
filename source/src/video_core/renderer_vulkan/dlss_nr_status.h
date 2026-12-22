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

namespace VideoCommon::DlssDisplay {
// The display and HUD-less passes must agree on the filter for this exact present.
// A zero ticket also tells the UI to restore the user's selected filter.
inline std::atomic<u64> processed_ticket{};

inline bool Active() {
    return processed_ticket.load(std::memory_order_relaxed) != 0;
}

inline bool Processed(u64 ticket) {
    return ticket && ticket == processed_ticket.load(std::memory_order_relaxed);
}
} // namespace VideoCommon::DlssDisplay
