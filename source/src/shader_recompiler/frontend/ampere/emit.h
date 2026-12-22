// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Emits the IR of one native instruction. A form whose meaning this file cannot show from a
// reference is refused by name and nothing is written for it; no form is approximated without
// saying so.

#pragma once

#include <optional>
#include <string_view>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/stage.h"

namespace Shader {
class Environment;
}

namespace Shader::Ampere {

/// What the IR of an instruction depends on besides its own bits.
struct EmitSettings {
    Stage stage{Stage::Compute};
    /// The program's environment: its header, constant buffers and texture answers. Null where a
    /// test gives no guest state; a form that needs one is then refused.
    Environment* env{};
    /// The host has 64-bit floats. Without them the shared passes lower double precision to
    /// single, and a directed rounding no longer finds the exact value's side of the result.
    bool host_has_float64{true};
    /// The host keeps signed zeros, infinities and NaN in single and double arithmetic. Without
    /// that a host may reassociate the two-sum that finds a directed rounding's side.
    bool host_preserves_float_specials{true};
};

struct EmitOutcome {
    /// Why the instruction was not emitted; empty when it was.
    std::string_view refusal;
    /// What the emitted IR reads and writes. The guard is not in it: the flow graph tests it.
    SlotSet reads;
    SlotSet writes;
    /// The host computes the value by its own approximation (MUFU): close, not bit for bit.
    bool is_approximate{};
    /// A form the existing path refuses, emitted from its references but not yet confirmed by a
    /// device's results: what is unconfirmed. A program holding one is not translated by default.
    std::string_view unconfirmed;

    [[nodiscard]] bool IsEmitted() const noexcept {
        return refusal.empty();
    }
};

/// Appends the IR of `instruction` to the emitter's block. Every source is read before any
/// result is written, so a result may name a register the instruction also reads. A refused
/// instruction may leave reads behind and nothing else.
[[nodiscard]] EmitOutcome EmitInstruction(IR::IREmitter& ir, const Instruction& instruction,
                                          const EmitSettings& settings);

/// The same for a compute stage without an environment.
[[nodiscard]] EmitOutcome EmitInstruction(IR::IREmitter& ir, const Instruction& instruction);

/// What a stage writes when it ends at an EXIT: a fragment program's colours, sample mask and
/// depth from the registers its header names. Gives the refusal, empty when it was emitted.
[[nodiscard]] std::string_view EmitExitEpilogue(IR::IREmitter& ir, const EmitSettings& settings);

/// The constant buffer a bound texture instruction reads its descriptor from; nothing for any
/// other instruction. A program's bound texture and image instructions share one such buffer: the
/// host takes it from the environment (Environment::TextureBoundBuffer).
[[nodiscard]] std::optional<u32> BoundTextureBank(const Instruction& instruction);
[[nodiscard]] std::optional<u32> BoundImageBank(const Instruction& instruction);

} // namespace Shader::Ampere
