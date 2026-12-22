// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// A Switch 2 program as the guest gave it, and the form it is kept in between runs. Nothing in
// it is translated: the control flow built from a kept program is the one built when it was
// captured.

#pragma once

#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/stage.h"

namespace Shader::Ampere {

/// The last word of a kept program. The lowered programs end in NativeAddressMapMagic, so a
/// reader tells the two apart by this word.
inline constexpr u64 DIRECT_CONTAINER_MAGIC{0x524944504d41584eULL};
inline constexpr u64 DIRECT_CONTAINER_VERSION{1};
/// The rules BuildCFG finds the targets of table branches by. Raise it when they change.
inline constexpr u32 TARGET_RULES_VERSION{1};

struct NativeProgram {
    Stage stage{};
    /// The control section; empty where the guest gives none.
    std::vector<u8> control;
    /// The program header in front of a graphics stage's instructions; empty for compute.
    std::vector<u8> header;
    /// Where the code area is in guest memory.
    u64 base_address{};
    /// The byte in the code area the instructions begin at.
    u32 code_begin{};
    std::vector<Instruction> code;
    /// The byte in the code area constant buffer 1 begins at, and what was read from there.
    u32 constants_begin{};
    std::vector<u8> constants;

    [[nodiscard]] bool operator==(const NativeProgram& other) const noexcept;
};

/// The targets of one table branch.
struct DerivedTable {
    u32 branch{};
    u32 table_offset{};
    std::vector<u32> targets;

    [[nodiscard]] bool operator==(const DerivedTable&) const noexcept = default;
};

/// What BuildCFG worked out from a program. It is kept beside the program to be compared with,
/// is no part of what identifies the program, and holds only for the rules it was made by.
struct DerivedTargets {
    u32 rules_version{TARGET_RULES_VERSION};
    std::vector<DerivedTable> tables;

    [[nodiscard]] bool operator==(const DerivedTargets&) const noexcept = default;
};

[[nodiscard]] DerivedTargets DeriveTargets(const Flow::CFG& cfg);

struct KeptProgram {
    NativeProgram program;
    /// Empty when none was kept or it was made by other rules.
    std::optional<DerivedTargets> derived;
};

[[nodiscard]] bool HasDirectContainer(std::span<const u64> words) noexcept;

[[nodiscard]] std::vector<u64> Serialize(const NativeProgram& program, const DerivedTargets* derived);

/// Refuses what Serialize of this version did not write.
[[nodiscard]] Result<KeptProgram> Parse(std::span<const u64> words);

} // namespace Shader::Ampere
