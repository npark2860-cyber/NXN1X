// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <string_view>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ir/abstract_syntax_list.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/object_pool.h"

namespace Shader {
struct HostTranslateInfo;
namespace Ampere {

/// The file structured_control_flow.cpp was copied from, below shader_recompiler, and the hash
/// of its text at that time: FNV-1a of 64 bits, carriage returns left out. A test compares it
/// with the file as it is now. When they differ, carry the change over to the copy if it applies
/// there, then record the new hash.
inline constexpr std::string_view STRUCTURIZER_ORIGIN{"frontend/maxwell/structured_control_flow.cpp"};
inline constexpr u64 STRUCTURIZER_ORIGIN_HASH{0x6acc7da70c2dc3b9ULL};

/// Emits the IR of one block of native code at the end of `block`.
using BlockTranslator = std::function<void(IR::Block& block, const Flow::Block& code)>;

/// `converge_exits`: every EXIT jumps to one return at the end (task and mesh programs).
[[nodiscard]] IR::AbstractSyntaxList BuildASL(ObjectPool<IR::Inst>& inst_pool,
                                              ObjectPool<IR::Block>& block_pool,
                                              const Flow::CFG& cfg,
                                              const HostTranslateInfo& host_info,
                                              bool converge_exits,
                                              const BlockTranslator& translate);

} // namespace Ampere
} // namespace Shader
