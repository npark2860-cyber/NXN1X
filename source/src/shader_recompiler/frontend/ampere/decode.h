// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <span>
#include <string_view>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/instruction.h"

namespace Shader::Ampere {

/// One row of encoding_table.inc.
struct Form {
    std::string_view id;
    std::string_view mnemonic;
    u64 mask_hi;
    u64 mask_lo;
    u64 value_hi;
    u64 value_lo;
    /// Every fixed bit of one encoding form is described; false for a row that fixes the opcode only.
    bool is_form;
    /// The fixed bits agree with an independent source.
    bool is_verified;

    [[nodiscard]] constexpr bool Matches(u64 hi, u64 lo) const noexcept {
        return (hi & mask_hi) == value_hi && (lo & mask_lo) == value_lo;
    }
    [[nodiscard]] constexpr u32 Opcode() const noexcept {
        return static_cast<u32>(value_lo & 0xfff);
    }
};

[[nodiscard]] std::span<const Form> Forms() noexcept;

/// The narrowest row that matches, or nullptr.
[[nodiscard]] const Form* FindForm(const Instruction& instruction) noexcept;

/// The verified form of an instruction. A word no verified form takes is refused: without a table
/// row, with modifier bits no row of its opcode has, or with an opcode no source has verified.
[[nodiscard]] Result<const Form*> Decode(const Instruction& instruction, InstIndex index);

[[nodiscard]] constexpr u32 OpcodeOf(const Instruction& instruction) noexcept {
    return instruction.words[0] & 0xfff;
}

/// The execution predicate in bits 12-15. Whether it names P or UP is a property of the opcode.
struct Guard {
    u8 index;
    bool negated;

    [[nodiscard]] constexpr bool IsAlways() const noexcept {
        return index == 7 && !negated;
    }
    [[nodiscard]] constexpr bool IsNever() const noexcept {
        return index == 7 && negated;
    }
};

[[nodiscard]] constexpr Guard GuardOf(const Instruction& instruction) noexcept {
    const u32 bits{(instruction.words[0] >> 12) & 0xf};
    return Guard{static_cast<u8>(bits & 7), (bits & 8) != 0};
}

/// The scheduling fields every instruction carries in its top bits, whatever its guard.
struct ControlFields {
    static constexpr u8 NoBarrier = 7;

    u8 delay;
    bool yield;
    u8 write_barrier;
    u8 read_barrier;
    u8 wait_mask;
    u8 reuse_mask;

    [[nodiscard]] constexpr bool HasWriteBarrier() const noexcept {
        return write_barrier != NoBarrier;
    }
    [[nodiscard]] constexpr bool HasReadBarrier() const noexcept {
        return read_barrier != NoBarrier;
    }
};

[[nodiscard]] constexpr ControlFields ControlFieldsOf(const Instruction& instruction) noexcept {
    const u32 top{instruction.words[3]};
    return ControlFields{
        .delay = static_cast<u8>((top >> 9) & 0xf),
        .yield = ((top >> 13) & 1) != 0,
        .write_barrier = static_cast<u8>((top >> 14) & 7),
        .read_barrier = static_cast<u8>((top >> 17) & 7),
        .wait_mask = static_cast<u8>((top >> 20) & 0x3f),
        .reuse_mask = static_cast<u8>((top >> 26) & 0xf),
    };
}

} // namespace Shader::Ampere
