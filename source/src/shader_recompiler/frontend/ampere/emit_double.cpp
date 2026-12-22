// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Double precision arithmetic on register pairs. Every field was read back from a disassembler.
// The accepted forms are the register forms the existing path translates, with the same IR as its
// Maxwell translation. A rounding direction the host cannot apply one instruction at a time is
// refused, and so are the constant forms, whose word layout no recorded vector has checked.

#include <initializer_list>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// The register fields the existing path accepts for a pair: even and below RZ - 1.
void RequirePair(Context& c, u32 number) {
    if (number % 2 != 0 || number >= RZ - 1) {
        c.Refuse("double operand other than an even register below R254");
    }
}

/// The register form's own requirements: bit 91, which indexes a constant bank elsewhere, clear
/// and every pair even.
void RequireRegisterForm(Context& c, std::initializer_list<u32> pair_fields) {
    c.RequireClear(91, 1, "bit 91 in a double form without a constant operand");
    for (const u32 field : pair_fields) {
        RequirePair(c, c.Bits(field, 8));
    }
}

/// The control of DADD, DMUL and DFMA: round to nearest (78-79 clear), denormals kept.
IR::FpControl DoubleControl(Context& c) {
    if (c.Bits(78, 2) != 0) {
        c.Refuse("double arithmetic with a rounding direction");
    }
    return {
        .no_contraction = true,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
}

/// DADD Rd, Ra, Rb: Rb at 64 with its magnitude (74) and sign (75), Ra's at 73 and 72.
void Dadd(Context& c) {
    if (c.Form() != 1) {
        c.Refuse("DADD operand form other than registers");
        return;
    }
    c.RequireOnly(Modifier(72, 4) | Modifier(78, 2));
    c.RequireClear(32, 32, "bits 32-63 of DADD with a register at 64");
    RequireRegisterForm(c, {16, 24, 64});
    const IR::FpControl control{DoubleControl(c)};
    const IR::F64 a{c.ir.FPAbsNeg(c.D(c.Bits(24, 8)), c.Bit(73), c.Bit(72))};
    const IR::F64 b{c.ir.FPAbsNeg(c.D(c.Bits(64, 8)), c.Bit(74), c.Bit(75))};
    c.SetD(c.Bits(16, 8), IR::F64{c.ir.FPAdd(a, b, control)});
}

/// DMUL Rd, Ra, Rb: Rb at 32; the signs at 72 and 63 together give the product's sign.
void Dmul(Context& c) {
    if (c.Form() != 1) {
        c.Refuse("DMUL operand form other than registers");
        return;
    }
    c.RequireOnly(Modifier(72) | Modifier(78, 2));
    c.RequireClear(40, 23, "bits beside the register operand at 32 of DMUL");
    c.RequireClear(64, 8, "register field at 64 of DMUL");
    RequireRegisterForm(c, {16, 24, 32});
    const IR::FpControl control{DoubleControl(c)};
    const bool is_negated{c.Bit(72) != c.Bit(63)};
    const IR::F64 a{c.ir.FPAbsNeg(c.D(c.Bits(24, 8)), false, is_negated)};
    const IR::F64 b{c.D(c.Bits(32, 8))};
    c.SetD(c.Bits(16, 8), IR::F64{c.ir.FPMul(a, b, control)});
}

/// DFMA Rd, Ra, Rb, Rc: Rb at 32 and Rc at 64; the signs at 72 and 63 negate the product, the
/// one at 75 the addend.
void Dfma(Context& c) {
    if (c.Form() != 1) {
        c.Refuse("DFMA operand form other than registers");
        return;
    }
    c.RequireOnly(Modifier(72) | Modifier(75) | Modifier(78, 2));
    c.RequireClear(40, 23, "bits beside the register operand at 32 of DFMA");
    RequireRegisterForm(c, {16, 24, 32, 64});
    const IR::FpControl control{DoubleControl(c)};
    const IR::F64 a{c.D(c.Bits(24, 8))};
    const IR::F64 b{c.ir.FPAbsNeg(c.D(c.Bits(32, 8)), false, c.Bit(72) != c.Bit(63))};
    const IR::F64 addend{c.ir.FPAbsNeg(c.D(c.Bits(64, 8)), false, c.Bit(75))};
    c.SetD(c.Bits(16, 8), IR::F64{c.ir.FPFma(a, b, addend, control)});
}

} // Anonymous namespace

bool EmitDouble(Context& c) {
    switch (c.Row()) {
    case 0x028:
        Dmul(c);
        return true;
    case 0x029:
        Dadd(c);
        return true;
    case 0x02a:
        c.Refuse("DSETP without an emitter");
        return true;
    case 0x02b:
        Dfma(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
