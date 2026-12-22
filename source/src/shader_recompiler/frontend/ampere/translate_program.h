// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string_view>

#include "common/common_types.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/structured_control_flow.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/object_pool.h"

namespace Shader {
struct HostTranslateInfo;
}

namespace Shader::Ampere {

/// The file translate_program.cpp was copied from, and the hash of its text at that time, as in
/// structured_control_flow.h. The copy holds the original up to the end of TranslateProgram.
inline constexpr std::string_view PASS_LIST_ORIGIN{"frontend/maxwell/translate_program.cpp"};
// Maxwell checks IsNativeProgram() for directed rounding. This frontend only handles Ampere.
inline constexpr u64 PASS_LIST_ORIGIN_HASH{0xfa0419160098202cULL};

/// Where a compute program's storage buffer table is; zero for the environment's own.
struct ComputeStorageBufferLayout {
    u32 base{};
    u32 count{};
};

[[nodiscard]] IR::Program TranslateProgram(ObjectPool<IR::Inst>& inst_pool,
                                           ObjectPool<IR::Block>& block_pool, Environment& env,
                                           const Flow::CFG& cfg,
                                           const HostTranslateInfo& host_info,
                                           ComputeStorageBufferLayout storage,
                                           const BlockTranslator& translate);

} // namespace Shader::Ampere
