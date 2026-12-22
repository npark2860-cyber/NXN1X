// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "common/settings.h"

namespace Settings {
// nn::oe scale index, not a display resolution or a DLSS output size.
extern SwitchableSetting<u32, true> nx2_docked_graphics_scale;
}
