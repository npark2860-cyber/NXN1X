// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Translates a Switch 2 program to Eden IR from its native instructions: flow graph, semantics
// analysis, the emitter, then the shared pass list. Every refusal comes back as a typed error and
// leaves nothing behind but what the pools hold, which the caller throws away with the attempt.

#pragma once

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace Shader {
struct Profile;
}

namespace Shader::Ampere {

/// What a caller lets the direct frontend accept beyond what is proven.
struct DirectPolicy {
    /// Programs the semantics analysis clears only under the rules read off compiled code.
    bool accept_inferred_rules{};
    /// Forms the existing path refuses that no device result confirms yet.
    bool accept_unconfirmed_forms{};
};

/// IR an approved per-program exception adds in front of one native instruction, which must be
/// unguarded. The frontend itself knows no program.
struct InstructionHook {
    u32 index{};
    std::function<void(IR::IREmitter& ir)> emit;
};

struct DirectOptions {
    DirectPolicy policy;
    ComputeStorageBufferLayout storage;
    std::vector<InstructionHook> hooks;
    /// HostPreservesFloatSpecials of the host's profile. Unset, directed float rounding is refused.
    bool host_preserves_float_specials{};
};

/// The backend declares SignedZeroInfNanPreserve at 32 and 64 bits for a program that uses doubles
/// (emit_spirv.cpp SetupSignedNanCapabilities): without float controls it declares nothing, and with
/// broken 16-bit controls nothing for a program that keeps halves.
[[nodiscard]] bool HostPreservesFloatSpecials(const Profile& profile, const HostTranslateInfo& host_info);

/// What the translation found besides the IR.
struct DirectFacts {
    /// A host function stands in for a hardware approximation (MUFU).
    bool is_approximate{};
    /// The analysis needed the rules read off compiled code.
    bool used_inferred_rules{};
    /// The first form no device result confirms yet, and its instruction; empty when none.
    std::string unconfirmed;
    u32 unconfirmed_index{Error::NoIndex};
};

struct DirectProgram {
    IR::Program program;
    DirectFacts facts;
};

/// `code` is the program's native instructions and `constants` its constant buffer 1.
[[nodiscard]] Result<DirectProgram> TranslateDirect(ObjectPool<IR::Inst>& inst_pool,
                                                    ObjectPool<IR::Block>& block_pool,
                                                    Environment& env,
                                                    std::span<const Instruction> code,
                                                    const Flow::ConstantReader& constants,
                                                    const HostTranslateInfo& host_info,
                                                    const DirectOptions& options);

} // namespace Shader::Ampere
