// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <string>
#include <QString>

namespace Common {
class ParamPackage;
}

namespace InputMapping {

QString GetKeyName(int key_code);
QString AnalogToText(const Common::ParamPackage& param, const std::string& dir,
                     const std::function<QString(const Common::ParamPackage&)>& button_to_text);
void SetAnalogParam(const Common::ParamPackage& input_param, Common::ParamPackage& analog_param,
                    const std::string& button_name);

} // namespace InputMapping
