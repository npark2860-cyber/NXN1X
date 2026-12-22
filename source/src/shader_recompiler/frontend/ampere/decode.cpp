// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <vector>

#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/decode.h"

namespace Shader::Ampere {
namespace {
constexpr bool Scope_Opcode = false;
constexpr bool Scope_Form = true;
constexpr bool Encoding_Unverified = false;
constexpr bool Encoding_Verified = true;

constexpr Form FORMS[]{
#define AMP_FORM(id, mnemonic, mask_hi, mask_lo, value_hi, value_lo, scope, encoding, seen_in, source) \
    Form{#id, mnemonic, mask_hi, mask_lo, value_hi, value_lo, Scope_##scope, Encoding_##encoding},
#include "shader_recompiler/frontend/ampere/encoding_table.inc"
#undef AMP_FORM
};

constexpr size_t NUM_OPCODES = 0x1000;

int FixedBits(const Form& form) noexcept {
    return std::popcount(form.mask_hi) + std::popcount(form.mask_lo);
}

struct OpcodeRows {
    /// Narrowest first, so the first match is the row the table means.
    std::vector<const Form*> rows;
    bool has_verified_form{};
};

const std::array<OpcodeRows, NUM_OPCODES>& RowsByOpcode() {
    static const auto table{[] {
        auto result{std::make_unique<std::array<OpcodeRows, NUM_OPCODES>>()};
        for (const Form& form : FORMS) {
            OpcodeRows& entry{(*result)[form.Opcode()]};
            entry.rows.push_back(&form);
            entry.has_verified_form |= form.is_form && form.is_verified;
        }
        for (OpcodeRows& entry : *result) {
            std::ranges::stable_sort(entry.rows, [](const Form* lhs, const Form* rhs) {
                return FixedBits(*lhs) > FixedBits(*rhs);
            });
        }
        return result;
    }()};
    return *table;
}

u64 Low(const Instruction& instruction) noexcept {
    return instruction.words[0] | (u64{instruction.words[1]} << 32);
}

u64 High(const Instruction& instruction) noexcept {
    return instruction.words[2] | (u64{instruction.words[3]} << 32);
}
} // Anonymous namespace

std::span<const Form> Forms() noexcept {
    return FORMS;
}

const Form* FindForm(const Instruction& instruction) noexcept {
    const u64 hi{High(instruction)};
    const u64 lo{Low(instruction)};
    for (const Form* form : RowsByOpcode()[OpcodeOf(instruction)].rows) {
        if (form->Matches(hi, lo)) {
            return form;
        }
    }
    return nullptr;
}

Result<const Form*> Decode(const Instruction& instruction, InstIndex index) {
    const Form* const form{FindForm(instruction)};
    const u32 opcode{OpcodeOf(instruction)};
    if (!form) {
        return Error{ErrorKind::UnsupportedForm, Reason::NoTableRow, index.value, instruction,
                     fmt::format("opcode {:#05x} has no table row", opcode)};
    }
    if (form->is_form && form->is_verified) {
        return form;
    }
    if (RowsByOpcode()[opcode].has_verified_form) {
        return Error{ErrorKind::UnsupportedForm, Reason::ModifierNotInTable, index.value, instruction,
                     fmt::format("{}: modifier bits that no verified form has", form->mnemonic)};
    }
    return Error{ErrorKind::UnverifiedForm, Reason::OpcodeRowOnly, index.value, instruction,
                 fmt::format("{}: no form of opcode {:#05x} is verified", form->mnemonic, opcode)};
}

} // namespace Shader::Ampere
