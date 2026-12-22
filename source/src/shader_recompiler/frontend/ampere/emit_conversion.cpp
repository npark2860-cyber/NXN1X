// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Conversions between float sizes and the packing of floats into half pairs. Every field was read
// back from a disassembler. The accepted forms are the ones the existing path translates, computed
// as its Maxwell F2F computes them (round to nearest, denormals kept), except that a NaN narrows to
// the canonical half NaN the hardware writes; the rest are refused.

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// Operand size codes of F2F (result at 75-76, source at 84-86).
constexpr u32 SIZE_F16 = 1;
constexpr u32 SIZE_F32 = 2;

/// The half the hardware writes for a NaN (recorded F2F.F16.F32 and F2FP vectors).
constexpr u32 CANONICAL_HALF_NAN = 0x7fff;

/// A float narrowed to a half as the existing path's F2F narrows it (to nearest, denormals
/// kept), in the low 16 bits with zero above. A NaN gives the canonical half NaN, which the
/// host conversion alone does not (it writes zero).
IR::U32 HalfBits(Context& c, const IR::F32& value) {
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
    const IR::F16 half{c.ir.FPConvert(16, value, control)};
    const IR::F16 zero{c.ir.FPConvert(16, c.ir.Imm32(0.0f))};
    const IR::U32 converted{c.ir.PackFloat2x16(c.ir.CompositeConstruct(half, zero))};
    return IR::U32{c.ir.Select(c.ir.FPIsNan(value), c.ir.Imm32(CANONICAL_HALF_NAN), converted)};
}

/// F2FP.PACK_AB Rd, Ra, B: Ra narrowed into the high half, B into the low half.
void F2fp(Context& c) {
    if (c.Bit(75)) {
        c.Refuse("F2FP.RELU");
    }
    if (c.Bit(76)) {
        c.Refuse("F2FP.BF16");
    }
    if (c.Bit(77)) {
        c.Refuse("F2FP.SATFINITE");
    }
    if (c.Bit(78)) {
        // MERGE_C reads B and the register at 64, not Ra; no program uses it.
        c.Refuse("F2FP.MERGE_C");
    }
    if (c.Bit(81)) {
        c.Refuse("F2FP.RS");
    }
    c.RequireOnly(0);
    if (c.Bits(64, 8) != RZ) {
        c.Refuse("F2FP.PACK_AB with a register at 64");
    }
    const u32 form{c.Form()};
    if (form != 1 && form != 5) {
        c.Refuse("F2FP operand form without an existing translation");
        return;
    }
    const Place place{c.SecondOfThree()};
    if (place != Place::Constant) {
        // Bit 91 indexes a constant bank; no other form gives it a meaning.
        c.RequireClear(91, 1, "bit 91 in F2FP without a constant operand");
    }
    c.RequirePlain(place);
    const IR::U32 high{HalfBits(c, c.ir.BitCast<IR::F32>(c.First()))};
    const IR::U32 low{HalfBits(c, c.ir.BitCast<IR::F32>(c.At(place)))};
    c.SetR(c.Bits(16, 8), c.ir.BitwiseOr(c.ir.ShiftLeftLogical(high, c.ir.Imm32(16U)), low));
}

/// F2F.F16.F32 Rd, B: the half in the low bits, zero above, as the existing path writes it.
void F2f(Context& c) {
    if (c.Bits(75, 2) != SIZE_F16 || c.Bits(84, 3) != SIZE_F32) {
        c.Refuse("F2F other than F16 from F32");
        return;
    }
    if (c.Bits(78, 2) != 0) {
        // The host conversion has no rounding direction of its own.
        c.Refuse("F2F.F16.F32 rounding other than to nearest");
    }
    if (c.Bit(80)) {
        c.Refuse("F2F.FTZ.F16.F32");
    }
    c.RequireOnly(Modifier(75, 2) | Modifier(84, 3));
    c.RequireClear(24, 8, "register field at 24 of a one-source conversion");
    c.RequireClear(64, 8, "register field at 64 of a one-source conversion");
    c.RequireClear(91, 1, "bit 91 in F2F without a constant operand");
    const Place place{c.Only()};
    if (place != Place::Register32) {
        c.Refuse("F2F operand form without an existing translation");
        return;
    }
    const IR::F32 source{c.ir.BitCast<IR::F32>(c.At(place))};
    const IR::F32 value{c.ir.FPAbsNeg(source, c.IsAbsolute(place), c.IsNegated(place))};
    c.SetR(c.Bits(16, 8), HalfBits(c, value));
}

} // Anonymous namespace

bool EmitConversion(Context& c) {
    switch (c.Row()) {
    case 0x03e:
        F2fp(c);
        return true;
    case 0x104:
        F2f(c);
        return true;
    case 0x038:
        // The recorded vectors pass its result through PRMT or LOP, so its upper bits are unseen.
        c.Refuse("I2I without a recorded vector of its whole result");
        return true;
    case 0x039:
        c.Refuse("I2IP without an emitter");
        return true;
    case 0x043:
        c.Refuse("F2IP without an emitter");
        return true;
    case 0x110:
        c.Refuse("F2F with a 64-bit side without an emitter");
        return true;
    case 0x111:
        c.Refuse("F2I with a 64-bit side without an emitter");
        return true;
    case 0x112:
        c.Refuse("I2F with a 64-bit side without an emitter");
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
