// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Half precision pair instructions. Every field was read back from a disassembler. The forms are
// the ones the existing path accepts, computed as its Maxwell translation computes them: the same
// F16 (or, for HMNMX2, F32) operations with the same flush modes, so the shader information
// matches; only HMNMX2's narrowing writes the hardware's canonical NaN where the host conversion
// writes zero, and .FTZ of HADD2, HMUL2 and HFMA2 is also done on the bits of the operands and
// the result (recorded vectors), which the host's flush mode does not do for halves. Forms that
// path cannot translate, or translates without the hardware's meaning, are refused.

#include <array>
#include <optional>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// Swizzle codes of a half operand: both halves in place, the F32 view, low twice, high twice.
constexpr u32 SWIZZLE_H1_H0 = 0;
constexpr u32 SWIZZLE_H0_H0 = 2;
constexpr u32 SWIZZLE_H1_H1 = 3;

/// The half HSET2 writes where a comparison holds: 1.0 with .BF (bit 71), else all ones.
constexpr u32 HALF_ONE = 0x3c00;
constexpr u32 HALF_ALL_ONES = 0xffff;

/// The half the hardware writes for a NaN result.
constexpr u32 CANONICAL_HALF_NAN = 0x7fff;

/// The exponent field, the sign bit and all bits of each half of a pair.
constexpr u32 LOW_EXPONENT_BITS = 0x00007c00;
constexpr u32 HIGH_EXPONENT_BITS = 0x7c000000;
constexpr u32 LOW_SIGN_BIT = 0x00008000;
constexpr u32 HIGH_SIGN_BIT = 0x80000000;
constexpr u32 LOW_HALF_BITS = 0x0000ffff;
constexpr u32 HIGH_HALF_BITS = 0xffff0000;

/// A packed half pair operand with the swizzle and modifiers beside it.
struct HalfOperand {
    IR::U32 bits;
    u32 swizzle;
    bool is_absolute;
    bool is_negated;
};

/// The two lanes of an operation, the low half first.
using Lanes = std::array<IR::F16, 2>;

/// Where the second source of a two-source form sits.
enum class Slot {
    Multiplier, // HMUL2, HMNMX2: an immediate in form 4, a constant in form 5
    Addend,     // HADD2, HSET2, HSETP2: an immediate in form 2, a constant in form 3
};

/// Ra at 24 with its negation (72), magnitude (73) and swizzle (74-75).
HalfOperand FirstHalf(Context& c) {
    return {c.First(), c.Bits(74, 2), c.Bit(73), c.Bit(72)};
}

/// A half operand at `place`. Beside a register at 32 or a constant the swizzle is at 60-61, the
/// magnitude at 62 and the sign at 63; beside the register at 64 they are at 81-82, 83 and 84. An
/// immediate holds both halves in place, the high one in bits 48-63.
HalfOperand HalfAt(Context& c, Place place) {
    if (place != Place::Constant) {
        // Bit 91 indexes a constant bank; no other form gives it a meaning.
        c.RequireClear(91, 1, "bit 91 in a half form without a constant operand");
    }
    switch (place) {
    case Place::Register32:
        c.RequireClear(40, 20, "bits beside the half register operand at 32");
        return {c.R(c.Bits(32, 8)), c.Bits(60, 2), c.Bit(62), c.Bit(63)};
    case Place::Register64:
        return {c.R(c.Bits(64, 8)), c.Bits(81, 2), c.Bit(83), c.Bit(84)};
    case Place::Immediate:
        return {c.ir.Imm32(c.Immediate()), SWIZZLE_H1_H0, false, false};
    case Place::Uniform:
        c.Refuse("half operand in a uniform register");
        return {c.ir.Imm32(0U), SWIZZLE_H1_H0, false, false};
    case Place::Constant:
        break;
    }
    c.RequireClear(59, 1, "bit beside the half constant buffer operand");
    const std::optional<ConstantAddress> address{c.ConstantOperand()};
    if (!address) {
        return {c.ir.Imm32(0U), SWIZZLE_H1_H0, false, false};
    }
    return {c.Cbuf(*address), c.Bits(60, 2), c.Bit(62), c.Bit(63)};
}

/// The place of the second source of a two-source form, or nothing for a form the existing path
/// has no translation of.
std::optional<Place> SecondPlace(Context& c, Slot slot) {
    const u32 form{c.Form()};
    if (form == 1) {
        return Place::Register32;
    }
    const bool is_addend_form{form == 2 || form == 3};
    const bool is_multiplier_form{form == 4 || form == 5};
    if ((slot == Slot::Addend && is_addend_form) || (slot == Slot::Multiplier && is_multiplier_form)) {
        return form == 2 || form == 4 ? Place::Immediate : Place::Constant;
    }
    return std::nullopt;
}

/// The lanes an operation takes from `operand`, its modifiers applied (magnitude, then sign).
Lanes LanesOf(Context& c, const HalfOperand& operand) {
    const IR::Value pair{c.ir.UnpackFloat2x16(operand.bits)};
    const IR::F16 low{c.ir.CompositeExtract(pair, 0)};
    const IR::F16 high{c.ir.CompositeExtract(pair, 1)};
    Lanes lanes{low, high};
    switch (operand.swizzle) {
    case SWIZZLE_H1_H0:
        break;
    case SWIZZLE_H0_H0:
        lanes = {low, low};
        break;
    case SWIZZLE_H1_H1:
        lanes = {high, high};
        break;
    default:
        // The existing path widens both operands to F32 for it; no program uses it.
        c.Refuse("half operand with the F32 swizzle");
        break;
    }
    for (IR::F16& lane : lanes) {
        lane = IR::F16{c.ir.FPAbsNeg(lane, operand.is_absolute, operand.is_negated)};
    }
    return lanes;
}

IR::U32 Packed(Context& c, const Lanes& lanes) {
    return c.ir.PackFloat2x16(c.ir.CompositeConstruct(lanes[0], lanes[1]));
}

/// The control of HADD2, HMUL2 and HFMA2: .FTZ at 80 names the flush mode as the existing path
/// does, so the shader information matches. The flush itself is FlushedPair's: the mode does not
/// reach halves (computed in F32 they are normal, and a module may declare no F16 mode).
IR::FpControl ArithmeticControl(Context& c) {
    return {
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = c.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
}

/// A pair as .FTZ (80) reads and writes it: each denormal half becomes the zero of its sign, on
/// the bits. The recorded HADD2, HMUL2 and HFMA2.MMA vectors flush both operands and results.
IR::U32 FlushedPair(Context& c, const IR::U32& bits) {
    if (!c.Bit(80)) {
        return bits;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U32 zero{c.Imm(0U)};
    const IR::U1 low_is_flat{ir.IEqual(ir.BitwiseAnd(bits, c.Imm(LOW_EXPONENT_BITS)), zero)};
    const IR::U1 high_is_flat{ir.IEqual(ir.BitwiseAnd(bits, c.Imm(HIGH_EXPONENT_BITS)), zero)};
    const IR::U32 low_kept{ir.Select(low_is_flat, c.Imm(LOW_SIGN_BIT), c.Imm(LOW_HALF_BITS))};
    const IR::U32 high_kept{ir.Select(high_is_flat, c.Imm(HIGH_SIGN_BIT), c.Imm(HIGH_HALF_BITS))};
    return ir.BitwiseAnd(bits, ir.BitwiseOr(low_kept, high_kept));
}

/// The lanes of an operand of HADD2, HMUL2 or HFMA2, flushed as .FTZ reads it.
Lanes ArithmeticLanes(Context& c, const HalfOperand& operand) {
    const HalfOperand read{FlushedPair(c, operand.bits), operand.swizzle, operand.is_absolute,
                           operand.is_negated};
    return LanesOf(c, read);
}

/// .SAT at 77 clamps each lane to [0, 1].
Lanes Saturated(Context& c, const Lanes& lanes) {
    if (!c.Bit(77)) {
        return lanes;
    }
    return {IR::F16{c.ir.FPSaturate(lanes[0])}, IR::F16{c.ir.FPSaturate(lanes[1])}};
}

/// The result of HADD2, HMUL2 or HFMA2: .SAT, then .FTZ. Flushing after the clamp keeps a flushed
/// -0 out of the host's clamp, whose sign for a zero is not defined.
IR::U32 ArithmeticResult(Context& c, const Lanes& lanes) {
    return FlushedPair(c, Packed(c, Saturated(c, lanes)));
}

/// HADD2.F32 -RZ, B.H0_H0 (or .H1_H1), the only .F32 form the existing path accepts: adding -0
/// keeps every value, so the result is the chosen half widened to a float.
void HalfToFloat(Context& c, const HalfOperand& b) {
    const bool is_negative_zero_first{c.Bits(24, 8) == RZ && c.Bit(72) && !c.Bit(73) &&
                                      c.Bits(74, 2) == SWIZZLE_H1_H0};
    const bool is_single_half{b.swizzle == SWIZZLE_H0_H0 || b.swizzle == SWIZZLE_H1_H1};
    if (!is_negative_zero_first || !is_single_half || c.Bit(77) || c.Bit(80)) {
        c.Refuse("HADD2.F32 other than -RZ plus one half");
        return;
    }
    // The existing path converts with F2F, which rounds to nearest and keeps denormals.
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
    const IR::F16 half{LanesOf(c, b)[0]};
    c.SetF(c.Bits(16, 8), IR::F32{c.ir.FPConvert(32, half, control)});
}

void Hadd2(Context& c) {
    c.RequireOnly(Modifier(72, 4) | Modifier(77, 2) | Modifier(80));
    c.RequireClear(64, 8, "register field at 64 of a two-source half form");
    const std::optional<Place> place{SecondPlace(c, Slot::Addend)};
    if (!place) {
        c.Refuse("HADD2 operand form without an existing translation");
        return;
    }
    const HalfOperand b{HalfAt(c, *place)};
    if (c.Bit(78)) {
        HalfToFloat(c, b);
        return;
    }
    const IR::FpControl control{ArithmeticControl(c)};
    const Lanes x{ArithmeticLanes(c, FirstHalf(c))};
    const Lanes y{ArithmeticLanes(c, b)};
    const Lanes sum{IR::F16{c.ir.FPAdd(x[0], y[0], control)},
                    IR::F16{c.ir.FPAdd(x[1], y[1], control)}};
    c.SetR(c.Bits(16, 8), ArithmeticResult(c, sum));
}

void Hmul2(Context& c) {
    if (c.Bit(76)) {
        // The existing path throws on it: its zero test compares a half with a float.
        c.Refuse("HMUL2.FMZ");
    }
    if (c.Bit(78)) {
        c.Refuse("HMUL2.F32");
    }
    c.RequireOnly(Modifier(72, 6) | Modifier(80));
    c.RequireClear(64, 8, "register field at 64 of a two-source half form");
    const std::optional<Place> place{SecondPlace(c, Slot::Multiplier)};
    if (!place) {
        c.Refuse("HMUL2 operand form without an existing translation");
        return;
    }
    const IR::FpControl control{ArithmeticControl(c)};
    const Lanes x{ArithmeticLanes(c, FirstHalf(c))};
    const Lanes y{ArithmeticLanes(c, HalfAt(c, *place))};
    const Lanes product{IR::F16{c.ir.FPMul(x[0], y[0], control)},
                        IR::F16{c.ir.FPMul(x[1], y[1], control)}};
    c.SetR(c.Bits(16, 8), ArithmeticResult(c, product));
}

/// HFMA2, and HFMA2.MMA (row 0x035): the same fields without swizzles, as nvdisasm shows them.
void Hfma2(Context& c, bool is_mma) {
    if (c.Bit(76)) {
        // The existing path throws on it: its zero test compares a half with a float.
        c.Refuse("HFMA2.FMZ");
    }
    if (c.Bit(78)) {
        c.Refuse("HFMA2.F32");
    }
    if (c.Bit(79)) {
        c.Refuse("HFMA2.RELU");
    }
    if (is_mma) {
        if (c.Form() != 1) {
            c.Refuse("HFMA2.MMA operand form other than four registers");
            return;
        }
        c.RequireClear(60, 2, "swizzle field of HFMA2.MMA");
        c.RequireOnly(Modifier(72, 2) | Modifier(77) | Modifier(80) | Modifier(83, 2));
        c.MarkUnconfirmed("HFMA2.MMA taken as HFMA2 on whole half pairs");
    } else {
        if (c.Bit(85)) {
            c.Refuse("HFMA2.BF16_V2");
        }
        if (c.Bit(86)) {
            c.Refuse("HFMA2 with the mixed-sign B swizzle");
        }
        c.RequireOnly(Modifier(72, 6) | Modifier(80, 5));
    }
    const Place second{c.SecondOfThree()};
    const Place third{c.ThirdOfThree()};
    const HalfOperand b{HalfAt(c, second)};
    const HalfOperand addend{HalfAt(c, third)};
    if (b.is_absolute || addend.is_absolute) {
        c.Refuse("HFMA2 with the magnitude of B or C");
        return;
    }
    const IR::FpControl control{ArithmeticControl(c)};
    const Lanes x{ArithmeticLanes(c, FirstHalf(c))};
    const Lanes y{ArithmeticLanes(c, b)};
    const Lanes z{ArithmeticLanes(c, addend)};
    const Lanes result{IR::F16{c.ir.FPFma(x[0], y[0], z[0], control)},
                       IR::F16{c.ir.FPFma(x[1], y[1], z[1], control)}};
    c.SetR(c.Bits(16, 8), ArithmeticResult(c, result));
}

/// A half comparison by the code at 76-79, ordered codes 1-6, unordered codes 9-14.
IR::U1 CompareHalves(Context& c, u32 operation, const IR::F16& a, const IR::F16& b) {
    IR::IREmitter& ir{c.ir};
    const IR::FpControl control{.fmz_mode = IR::FmzMode::None};
    const bool is_ordered{operation < 8};
    switch (operation) {
    case 0:
        return ir.Imm1(false);
    case 1:
    case 9:
        return ir.FPLessThan(a, b, control, is_ordered);
    case 2:
    case 10:
        return ir.FPEqual(a, b, control, is_ordered);
    case 3:
    case 11:
        return ir.FPLessThanEqual(a, b, control, is_ordered);
    case 4:
    case 12:
        return ir.FPGreaterThan(a, b, control, is_ordered);
    case 5:
    case 13:
        return ir.FPNotEqual(a, b, control, is_ordered);
    case 6:
    case 14:
        return ir.FPGreaterThanEqual(a, b, control, is_ordered);
    case 7:
        return ir.FPOrdered(a, b);
    case 8:
        return ir.FPUnordered(a, b);
    default:
        return ir.Imm1(true);
    }
}

/// The per-lane results of HSET2 and HSETP2, each joined (69-70) with the predicate at 87-90.
std::array<IR::U1, 2> CompareLanes(Context& c) {
    const std::optional<Place> place{SecondPlace(c, Slot::Addend)};
    if (!place) {
        c.Refuse("half comparison operand form without an existing translation");
        return {c.ir.Imm1(false), c.ir.Imm1(false)};
    }
    const Lanes x{LanesOf(c, FirstHalf(c))};
    const Lanes y{LanesOf(c, HalfAt(c, *place))};
    const IR::U1 input{c.PredicateAt(87)};
    const u32 operation{c.Bits(76, 4)};
    const u32 combine{c.Bits(69, 2)};
    return {CombinePredicates(c, combine, CompareHalves(c, operation, x[0], y[0]), input),
            CombinePredicates(c, combine, CompareHalves(c, operation, x[1], y[1]), input)};
}

/// HSETP2: the low lane's result to the predicate at 81, the high lane's to the one at 84.
void Hsetp2(Context& c) {
    if (c.Bit(80)) {
        c.Refuse("HSETP2.FTZ");
    }
    if (c.Bit(71)) {
        // No program uses it and no recorded vector shows what P and Q receive.
        c.Refuse("HSETP2.H_AND");
    }
    c.RequireOnly(Modifier(72, 8) | Modifier(81, 10));
    c.RequireClear(64, 5, "bits 64-68 of a half comparison");
    const std::array<IR::U1, 2> results{CompareLanes(c)};
    c.SetP(c.Bits(81, 3), results[0]);
    c.SetP(c.Bits(84, 3), results[1]);
}

/// HSET2: each half where its comparison holds is 1.0 (.BF at 71) or all ones, else zero.
void Hset2(Context& c) {
    if (c.Bit(80)) {
        c.Refuse("HSET2.FTZ");
    }
    c.RequireOnly(Modifier(72, 8) | Modifier(87, 4));
    c.RequireClear(64, 5, "bits 64-68 of a half comparison");
    const std::array<IR::U1, 2> results{CompareLanes(c)};
    const u32 true_half{c.Bit(71) ? HALF_ONE : HALF_ALL_ONES};
    const IR::U32 zero{c.ir.Imm32(0U)};
    const IR::U32 low{c.ir.Select(results[0], c.ir.Imm32(true_half), zero)};
    const IR::U32 high{c.ir.Select(results[1], c.ir.Imm32(true_half << 16), zero)};
    c.SetR(c.Bits(16, 8), c.ir.BitwiseOr(low, high));
}

/// A float narrowed back to a half (to nearest, denormals kept) in the low 16 bits. A NaN gives
/// the canonical half NaN the hardware writes (recorded HMNMX2 vectors), which the host
/// conversion alone does not (it writes zero).
IR::U32 NarrowedBits(Context& c, const IR::F32& value, const IR::FpControl& control) {
    const IR::F16 half{c.ir.FPConvert(16, value, control)};
    const IR::F16 zero{c.ir.FPConvert(16, c.ir.Imm32(0.0f))};
    const IR::U32 converted{c.ir.PackFloat2x16(c.ir.CompositeConstruct(half, zero))};
    return IR::U32{c.ir.Select(c.ir.FPIsNan(value), c.ir.Imm32(CANONICAL_HALF_NAN), converted)};
}

/// HMNMX2: the predicate at 87-90 picks the minimum where it holds, else the maximum. The
/// existing path widens each half to a float, takes FMNMX and narrows it back; so does this.
void Hmnmx2(Context& c) {
    c.RequireOnly(Modifier(72, 4) | Modifier(87, 4));
    c.RequireClear(64, 8, "register field at 64 of a two-source half form");
    const std::optional<Place> place{SecondPlace(c, Slot::Multiplier)};
    if (!place || *place == Place::Constant) {
        c.Refuse("HMNMX2 operand form without an existing translation");
        return;
    }
    const Lanes x{LanesOf(c, FirstHalf(c))};
    const Lanes y{LanesOf(c, HalfAt(c, *place))};
    const IR::U1 takes_minimum{c.PredicateAt(87)};
    // F2F's control both ways, FMNMX's for the choice.
    const IR::FpControl convert{
        .no_contraction = false,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
    const IR::FpControl choose{.fmz_mode = IR::FmzMode::None};
    std::array<IR::U32, 2> halves;
    for (size_t lane = 0; lane < halves.size(); ++lane) {
        const IR::F32 a{c.ir.FPConvert(32, x[lane], convert)};
        const IR::F32 b{c.ir.FPConvert(32, y[lane], convert)};
        const IR::F32 minimum{c.ir.FPMin(a, b, choose)};
        const IR::F32 maximum{c.ir.FPMax(a, b, choose)};
        const IR::F32 chosen{c.ir.Select(takes_minimum, minimum, maximum)};
        halves[lane] = NarrowedBits(c, chosen, convert);
    }
    const IR::U32 high{c.ir.ShiftLeftLogical(halves[1], c.ir.Imm32(16U))};
    c.SetR(c.Bits(16, 8), c.ir.BitwiseOr(high, halves[0]));
}

} // Anonymous namespace

bool EmitHalf(Context& c) {
    switch (c.Row()) {
    case 0x030:
        Hadd2(c);
        return true;
    case 0x031:
        Hfma2(c, false);
        return true;
    case 0x032:
        Hmul2(c);
        return true;
    case 0x033:
        Hset2(c);
        return true;
    case 0x034:
        Hsetp2(c);
        return true;
    case 0x035:
        // The float family takes the constant load of this row before it reaches here.
        Hfma2(c, true);
        return true;
    case 0x040:
        Hmnmx2(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
