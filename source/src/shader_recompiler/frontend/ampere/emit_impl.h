// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What the files of the emitter share: the fields of an instruction, its registers and the
// operands of an arithmetic form.
//
// The rules every family file keeps:
// - Every check that can refuse comes before anything with a side effect is emitted. A store, an
//   atomic, a barrier, a discard or an output write goes through Defer, which runs only when the
//   instruction was not refused.
// - Results go through SetR, SetUR, SetP, SetUP and their wider forms. They are written after all
//   the sources were read, so a result may name a register the instruction also reads.
// - A field whose meaning has no reference is refused by name: an empty refusal means emitted.
// - Where the existing path (lower_to_maxwell.h, then the Maxwell translator) accepts a form, the
//   IR here computes what it computes, in the same IR operations where a pass looks for them
//   (constant buffer reads, global addresses, texture handles). A difference the hardware's own
//   results decide is said where it is made.

#pragma once

#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/emit.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"

namespace Shader::Ampere::Emit {

inline constexpr u32 RZ = 255;
inline constexpr u32 URZ = 63;
inline constexpr u32 PT = 7;
inline constexpr u32 WARP_SIZE = 32;

/// The bits that hold the modifiers of an arithmetic form.
inline constexpr u32 MODIFIER_BASE = 72;
inline constexpr u32 MODIFIER_COUNT = 19;

/// NVN2's push constants sit in banks 24 to 29 (24 shared, 25 vertex, 26 to 28 tessellation and
/// geometry, 29 fragment). The host has 18 banks, so each of those six takes a 0x100-byte slot of
/// bank 17: c[24 + k][offset] is c[17][k * 0x100 + offset]. lower_to_maxwell.h packs them the
/// same way, and the host binds bank 17 so.
inline constexpr u32 PUSH_CONSTANT_FIRST_BANK = 24;
inline constexpr u32 PUSH_CONSTANT_LAST_BANK = 29;
inline constexpr u32 PUSH_CONSTANT_HOST_BANK = 17;
inline constexpr u32 PUSH_CONSTANT_SLOT_SIZE = 0x100;
inline constexpr u32 HOST_BANK_COUNT = 18;

/// The mask of `count` modifier bits from `first`, for Context::RequireOnly.
[[nodiscard]] constexpr u32 Modifier(u32 first, u32 count = 1) noexcept {
    return ((1U << count) - 1U) << (first - MODIFIER_BASE);
}

/// A signed offset from an already extracted instruction field.
[[nodiscard]] constexpr s32 SignExtend(u32 field, u32 bits) {
    const u32 sign{1U << (bits - 1)};
    return static_cast<s32>((field ^ sign) - sign);
}

/// Where an operand of an arithmetic form sits. Bits 9-11 of the opcode choose it. Both register
/// places hold one 32-bit register: Register32 is the field at bit 32, Register64 the field at
/// bit 64.
enum class Place : u8 {
    Register32,
    Register64,
    Immediate,
    Constant,
    Uniform,
};

/// A word of a constant buffer as the host binds it.
struct ConstantAddress {
    u32 bank;
    u32 offset;
};

/// The host bank and offset of c[bank][offset], or nothing when the host has no such word: a bank
/// it does not bind, or a push constant past its slot. `size` is the bytes read from it.
[[nodiscard]] std::optional<ConstantAddress> HostConstant(u32 bank, u32 offset, u32 size = 4) noexcept;

class Context {
public:
    Context(IR::IREmitter& ir_, const Instruction& instruction_, const EmitSettings& settings_)
        : ir{ir_}, instruction{instruction_}, settings{settings_} {}

    [[nodiscard]] u32 Opcode() const noexcept {
        return instruction.words[0] & 0xfff;
    }
    /// The operation without its operand form.
    [[nodiscard]] u32 Row() const noexcept {
        return Opcode() & 0x1ff;
    }
    [[nodiscard]] u32 Form() const noexcept {
        return Opcode() >> 9;
    }
    [[nodiscard]] u32 Bits(u32 offset, u32 count) const noexcept {
        return instruction.Bits(offset, count);
    }
    [[nodiscard]] bool Bit(u32 offset) const noexcept {
        return instruction.Bits(offset, 1) != 0;
    }
    [[nodiscard]] u32 Immediate() const noexcept {
        return instruction.words[1];
    }
    [[nodiscard]] const Instruction& Raw() const noexcept {
        return instruction;
    }
    [[nodiscard]] const EmitSettings& Settings() const noexcept {
        return settings;
    }
    [[nodiscard]] Stage GetStage() const noexcept {
        return settings.stage;
    }
    /// The program's environment; refuses with `why` and gives null when there is none.
    [[nodiscard]] Environment* Env(std::string_view why) noexcept {
        if (settings.env == nullptr) {
            Refuse(why);
        }
        return settings.env;
    }

    [[nodiscard]] IR::U32 Imm(u32 value) {
        return ir.Imm32(value);
    }

    /// From here on the register and predicate fields name the uniform banks: a row of the uniform
    /// datapath that shares the emitter of its vector row (UIADD3 that of IADD3).
    void UseUniformBanks() noexcept {
        is_uniform = true;
    }
    [[nodiscard]] bool IsUniform() const noexcept {
        return is_uniform;
    }

    /// A register field as read: R(n), or UR(n) for a uniform row. The zero register reads 0.
    [[nodiscard]] IR::U32 R(u32 number);
    [[nodiscard]] IR::U32 UR(u32 number);
    [[nodiscard]] IR::F32 F(u32 number);
    /// A register pair from an even register: low word first. The zero register reads 0.
    [[nodiscard]] IR::U64 R64(u32 number);
    [[nodiscard]] IR::F64 D(u32 number);
    [[nodiscard]] IR::U64 UR64(u32 number);
    /// A predicate field as read: P(n), or UP(n) for a uniform row. PT reads true.
    [[nodiscard]] IR::U1 P(u32 number, bool is_negated);
    [[nodiscard]] IR::U1 UP(u32 number, bool is_negated);
    /// A predicate source: its number at `bit`, its negation in the bit after it.
    [[nodiscard]] IR::U1 PredicateAt(u32 bit) {
        return P(Bits(bit, 3), Bit(bit + 3));
    }
    [[nodiscard]] IR::U1 UniformPredicateAt(u32 bit) {
        return UP(Bits(bit, 3), Bit(bit + 3));
    }

    /// Results wait until the instruction is known to be emitted. A write to a zero register or
    /// to PT or UPT is dropped.
    void SetR(u32 number, const IR::U32& value);
    void SetUR(u32 number, const IR::U32& value);
    void SetF(u32 number, const IR::F32& value);
    void SetR64(u32 number, const IR::U64& value);
    void SetD(u32 number, const IR::F64& value);
    void SetUR64(u32 number, const IR::U64& value);
    void SetP(u32 number, const IR::U1& value);
    void SetUP(u32 number, const IR::U1& value);
    /// A word written to shared memory at a byte address.
    void StoreShared(const IR::U32& address, const IR::U32& value);
    /// Emits `effect` when the instruction is emitted, after every source was read and before the
    /// results are written. An effect may set results; it may not refuse.
    void Defer(std::function<void()> effect);

    [[nodiscard]] Place SecondOfThree() const noexcept;
    [[nodiscard]] Place ThirdOfThree() const noexcept;
    [[nodiscard]] Place SecondOfTwo() const noexcept;
    /// The source of a one-operand form.
    [[nodiscard]] Place Only() const noexcept {
        return SecondOfTwo();
    }
    [[nodiscard]] IR::U32 First() {
        return R(Bits(24, 8));
    }
    [[nodiscard]] IR::U32 At(Place place);
    /// The constant buffer word of an arithmetic form's constant operand (bank 54, byte offset 38),
    /// as the host binds it; refused when the host has no such word or the bank is indexed.
    [[nodiscard]] std::optional<ConstantAddress> ConstantOperand(u32 size = 4);
    [[nodiscard]] IR::U32 Cbuf(const ConstantAddress& address, u32 extra = 0);
    /// The sign and magnitude bits beside an operand. An immediate has none.
    [[nodiscard]] bool IsNegated(Place place) const noexcept;
    [[nodiscard]] bool IsAbsolute(Place place) const noexcept;

    void Refuse(std::string_view why) noexcept {
        if (outcome.refusal.empty()) {
            outcome.refusal = why;
        }
    }
    [[nodiscard]] bool IsRefused() const noexcept {
        return !outcome.refusal.empty();
    }
    /// Requires bits the emitter gives no meaning to be clear.
    void RequireClear(u32 offset, u32 count, std::string_view why) noexcept {
        if (Bits(offset, count) != 0) {
            Refuse(why);
        }
    }
    /// Requires the register operand at 32 to carry no sign or magnitude modifier.
    void RequirePlain(Place place) noexcept;
    /// Requires every modifier bit outside `known`, a mask made of Modifier(), to be clear.
    void RequireOnly(u32 known) noexcept;
    void MarkApproximate() noexcept {
        outcome.is_approximate = true;
    }
    /// For a form the existing path refuses: emitted from its references (nvdisasm for the fields,
    /// a primary source for the meaning) and not yet confirmed by a device's results.
    void MarkUnconfirmed(std::string_view what) noexcept {
        if (outcome.unconfirmed.empty()) {
            outcome.unconfirmed = what;
        }
    }

    /// Writes the results unless the instruction was refused.
    [[nodiscard]] EmitOutcome Finish();

    IR::IREmitter& ir;

private:
    struct RegisterWrite {
        /// The IR register: R0-R254, or 256 + n for URn.
        u32 reg;
        u32 slot;
        IR::U32 value;
    };
    struct PredicateWrite {
        IR::Pred pred;
        u32 slot;
        IR::U1 value;
    };

    const Instruction& instruction;
    const EmitSettings& settings;
    EmitOutcome outcome;
    bool is_uniform{};
    boost::container::static_vector<RegisterWrite, 8> register_writes;
    boost::container::static_vector<PredicateWrite, 4> predicate_writes;
    std::vector<std::function<void()>> effects;
};

/// Warp and tensor instructions use SHFL.IDX with the full warp as one segment.
[[nodiscard]] inline IR::U32 FromLane(IR::IREmitter& ir, const IR::U32& value, const IR::U32& lane) {
    constexpr u32 LAST_LANE = WARP_SIZE - 1;
    return ir.ShuffleIndex(value, lane, ir.Imm32(LAST_LANE), ir.Imm32(0));
}

/// These warp and tensor forms reserve bits 92-104 and 126-127. Bit 91 selects another form.
inline void RequireHighBitsClear(Context& c) {
    c.RequireClear(91, 14, "encoding bits above the modifiers");
    c.RequireClear(126, 2, "bits above the scheduling fields");
}

/// A comparison's result joined with the predicate beside it: 0 and, 1 or, 2 exclusive or.
[[nodiscard]] IR::U1 CombinePredicates(Context& c, u32 operation, const IR::U1& value,
                                       const IR::U1& other);

/// The families, one file each. Each returns false when the opcode is not one of its own; the
/// opcodes of two families do not overlap (emit.cpp asks them in a fixed order).
[[nodiscard]] bool EmitFlow(Context& c);
[[nodiscard]] bool EmitInteger(Context& c);
[[nodiscard]] bool EmitFloat(Context& c);
[[nodiscard]] bool EmitMemory(Context& c);
[[nodiscard]] bool EmitUniform(Context& c);
[[nodiscard]] bool EmitHalf(Context& c);
[[nodiscard]] bool EmitDouble(Context& c);
[[nodiscard]] bool EmitConversion(Context& c);
[[nodiscard]] bool EmitGlobal(Context& c);
[[nodiscard]] bool EmitTexture(Context& c);
[[nodiscard]] bool EmitImage(Context& c);
[[nodiscard]] bool EmitStageIo(Context& c);
[[nodiscard]] bool EmitWarp(Context& c);
[[nodiscard]] bool EmitTensor(Context& c);

} // namespace Shader::Ampere::Emit
