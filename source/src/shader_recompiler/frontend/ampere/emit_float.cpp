// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Floating point instructions. Where a field sits was read back from a disassembler. A sign or
// magnitude modifier works on the bits of the operand, so a NaN keeps its payload.
//
// The host rounds to nearest even only: the SPIR-V backend gives an instruction no rounding mode.
// A rounding toward zero or an infinity is computed from the host's nearest result and the sign
// of what it misses of the exact one, which double precision holds exactly for these operands.

#include <bit>
#include <optional>
#include <utility>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

constexpr u32 SIGN_BIT = 0x80000000;
constexpr u32 MAGNITUDE_BITS = 0x7fffffff;
constexpr u32 EXPONENT_BITS = 0x7f800000;
constexpr u32 MANTISSA_BITS = 0x007fffff;
constexpr u32 CANONICAL_NAN = 0x7fffffff;
constexpr u32 FLOAT_ONE = 0x3f800000;
/// 2 pi as a float: MUFU.SIN and MUFU.COS take turns, the host's sine and cosine radians.
constexpr u32 TWO_PI = 0x40c90fdb;
constexpr u32 FLOAT_EXPONENT_BIAS = 127;
constexpr u32 MANTISSA_WIDTH = 23;

/// Bits 78-79 of an arithmetic or conversion instruction.
enum class Rounding : u32 {
    Nearest = 0,
    Down = 1,
    Up = 2,
    TowardZero = 3,
};

IR::U32 Imm(Context& c, u32 value) {
    return c.ir.Imm32(value);
}

IR::U32 WithModifiers(Context& c, const IR::U32& bits, bool is_absolute, bool is_negated) {
    IR::U32 result{bits};
    if (is_absolute) {
        result = c.ir.BitwiseAnd(result, Imm(c, ~SIGN_BIT));
    }
    if (is_negated) {
        result = c.ir.BitwiseXor(result, Imm(c, SIGN_BIT));
    }
    return result;
}

/// The bits of the first operand with its modifiers at 72 and 73.
IR::U32 FirstBits(Context& c) {
    return WithModifiers(c, c.First(), c.Bit(73), c.Bit(72));
}

IR::U32 BitsAt(Context& c, Place place) {
    return WithModifiers(c, c.At(place), c.IsAbsolute(place), c.IsNegated(place));
}

/// The operand as .FTZ reads it: a denormal counts as the zero of its sign. Done on the bits, so
/// that it holds whatever the host does with denormals.
IR::U32 FlushedIf(Context& c, bool is_flushing, const IR::U32& bits) {
    if (!is_flushing) {
        return bits;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U1 has_no_exponent{ir.IEqual(ir.BitwiseAnd(bits, Imm(c, EXPONENT_BITS)), Imm(c, 0))};
    return IR::U32{ir.Select(has_no_exponent, ir.BitwiseAnd(bits, Imm(c, SIGN_BIT)), bits)};
}

IR::F32 AsFloat(Context& c, const IR::U32& bits) {
    if (bits.IsImmediate()) {
        return c.ir.Imm32(std::bit_cast<f32>(bits.U32()));
    }
    return c.ir.BitCast<IR::F32>(bits);
}

IR::U32 AsBits(Context& c, const IR::F32& value) {
    return c.ir.BitCast<IR::U32>(value);
}

/// A form with one source at 32 leaves the first register field and the one at 64 unused.
void RequireOneSourceFields(Context& c) {
    c.RequireClear(24, 8, "register field at 24 of a one-operand form");
    c.RequireClear(64, 8, "register field at 64 of a one-operand form");
}

/// A form with two sources leaves the register field at 64 unused.
void RequireTwoSourceFields(Context& c) {
    c.RequireClear(64, 8, "register field at 64 of a two-operand form");
}

Rounding RoundingOf(const Context& c) {
    return static_cast<Rounding>(c.Bits(78, 2));
}

/// The control of the host's own operation: round to nearest even, its denormal mode from .FTZ.
IR::FpControl NearestControl(const Context& c) {
    return IR::FpControl{
        .no_contraction = true,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = c.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
}

IR::F32 Saturated(Context& c, const IR::F32& value) {
    return c.Bit(77) ? IR::F32{c.ir.FPSaturate(value)} : value;
}

/// Double precision arithmetic that must not be fused: every result below is exact or its
/// rounding error is taken into account.
constexpr IR::FpControl EXACT_CONTROL{
    .no_contraction = true,
    .rounding = IR::FpRounding::RN,
};

/// Lowered to single precision, a product of two floats is rounded and a sum can overflow, so the
/// residual's sign is lost.
void RequireHostFloat64(Context& c) {
    if (!c.Settings().host_has_float64) {
        c.Refuse("directed rounding without host float64");
    }
}

/// A sum's two-sum error reaches the residual only where the host may not reassociate it. A product
/// of two floats is exact in double and needs no error term.
void RequireHostFloatSpecials(Context& c) {
    if (!c.Settings().host_preserves_float_specials) {
        c.Refuse("directed rounding of a sum without signed zero, inf and nan preservation");
    }
}

IR::F64 Wide(Context& c, const IR::U32& bits) {
    return IR::F64{c.ir.FPConvert(64, AsFloat(c, bits))};
}

IR::F64 Difference(Context& c, const IR::F64& a, const IR::F64& b) {
    return IR::F64{c.ir.FPAdd(a, IR::F64{c.ir.FPNeg(b)}, EXACT_CONTROL)};
}

/// The double nearest a + b, and what it misses of the exact sum (Knuth's two-sum, exact for
/// any two doubles whose sum does not overflow).
std::pair<IR::F64, IR::F64> TwoSum(Context& c, const IR::F64& a, const IR::F64& b) {
    const IR::F64 sum{c.ir.FPAdd(a, b, EXACT_CONTROL)};
    const IR::F64 b_part{Difference(c, sum, a)};
    const IR::F64 a_part{Difference(c, sum, b_part)};
    const IR::F64 a_error{Difference(c, a, a_part)};
    const IR::F64 b_error{Difference(c, b, b_part)};
    return {sum, IR::F64{c.ir.FPAdd(a_error, b_error, EXACT_CONTROL)}};
}

/// What the exact value `sum` + `error` is above the float `nearest`, with its sign exact: the
/// float and the double sum both lie within a unit of the exact value, so their difference is
/// exact and outweighs the error unless it is zero.
IR::F64 Residual(Context& c, const IR::U32& nearest, const IR::F64& sum, const IR::F64& error) {
    const IR::F64 apart{Difference(c, sum, Wide(c, nearest))};
    return IR::F64{c.ir.FPAdd(apart, error, EXACT_CONTROL)};
}

/// The next float toward plus infinity, on the bits. A zero of either sign steps to the
/// smallest positive denormal.
IR::U32 NextUp(Context& c, const IR::U32& bits) {
    IR::IREmitter& ir{c.ir};
    const IR::U1 is_zero{ir.IEqual(ir.BitwiseAnd(bits, Imm(c, MAGNITUDE_BITS)), Imm(c, 0))};
    const IR::U1 is_negative{ir.ILessThan(bits, Imm(c, 0), true)};
    const IR::U32 stepped{ir.Select(is_negative, ir.ISub(bits, Imm(c, 1)), ir.IAdd(bits, Imm(c, 1)))};
    return IR::U32{ir.Select(is_zero, Imm(c, 1), stepped)};
}

/// The next float toward minus infinity, on the bits.
IR::U32 NextDown(Context& c, const IR::U32& bits) {
    IR::IREmitter& ir{c.ir};
    const IR::U1 is_zero{ir.IEqual(ir.BitwiseAnd(bits, Imm(c, MAGNITUDE_BITS)), Imm(c, 0))};
    const IR::U1 is_negative{ir.ILessThan(bits, Imm(c, 0), true)};
    const IR::U32 stepped{ir.Select(is_negative, ir.IAdd(bits, Imm(c, 1)), ir.ISub(bits, Imm(c, 1)))};
    return IR::U32{ir.Select(is_zero, Imm(c, SIGN_BIT | 1), stepped)};
}

/// The exact value rounded in `rounding`, from `nearest`, its rounding to nearest even, and
/// `residual`, the exact value minus `nearest`. An overflow to infinity steps back to the
/// largest float where the direction says so; a NaN residual (an infinity or a NaN) keeps
/// `nearest`.
IR::U32 Directed(Context& c, const IR::U32& nearest, const IR::F64& residual, Rounding rounding) {
    IR::IREmitter& ir{c.ir};
    const IR::F64 zero{ir.Imm64(0.0)};
    const IR::U1 is_above{ir.FPGreaterThan(residual, zero, EXACT_CONTROL)};
    const IR::U1 is_below{ir.FPLessThan(residual, zero, EXACT_CONTROL)};
    switch (rounding) {
    case Rounding::Up:
        return IR::U32{ir.Select(is_above, NextUp(c, nearest), nearest)};
    case Rounding::Down:
        return IR::U32{ir.Select(is_below, NextDown(c, nearest), nearest)};
    case Rounding::TowardZero:
    case Rounding::Nearest:
        break;
    }
    // Toward zero a nonzero float only loses magnitude, which is one less on the bits.
    const IR::U1 is_negative{ir.ILessThan(nearest, Imm(c, 0), true)};
    const IR::U1 is_zero{ir.IEqual(ir.BitwiseAnd(nearest, Imm(c, MAGNITUDE_BITS)), Imm(c, 0))};
    const IR::U1 is_beyond{ir.LogicalOr(ir.LogicalAnd(is_negative, is_above),
                                        ir.LogicalAnd(ir.LogicalNot(is_negative), is_below))};
    const IR::U1 steps{ir.LogicalAnd(is_beyond, ir.LogicalNot(is_zero))};
    return IR::U32{ir.Select(steps, ir.ISub(nearest, Imm(c, 1)), nearest)};
}

/// An exact zero sum is -0 when rounding down unless both addends are +0 (IEEE 754 6.3); the
/// host, rounding to nearest, gives +0.
IR::U32 WithZeroSignOfSum(Context& c, const IR::U32& result, const IR::U32& nearest,
                          const IR::F64& residual, const IR::U1& both_are_positive_zero,
                          Rounding rounding) {
    if (rounding != Rounding::Down) {
        return result;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U1 nearest_is_zero{
        ir.IEqual(ir.BitwiseAnd(nearest, Imm(c, MAGNITUDE_BITS)), Imm(c, 0))};
    const IR::U1 is_exact{ir.FPEqual(residual, ir.Imm64(0.0), EXACT_CONTROL)};
    const IR::U32 zero{ir.Select(both_are_positive_zero, Imm(c, 0), Imm(c, SIGN_BIT))};
    return IR::U32{ir.Select(ir.LogicalAnd(nearest_is_zero, is_exact), zero, result)};
}

IR::U1 IsPositiveZero(Context& c, const IR::U32& bits) {
    return c.ir.IEqual(bits, Imm(c, 0));
}

/// Writes a directed result: denormals flushed under .FTZ, then .SAT.
void SetDirected(Context& c, const IR::U32& bits) {
    const IR::U32 flushed{FlushedIf(c, c.Bit(80), bits)};
    c.SetR(c.Bits(16, 8), AsBits(c, Saturated(c, AsFloat(c, flushed))));
}

void Fadd(Context& c) {
    c.RequireOnly(Modifier(72, 2) | Modifier(77, 4));
    RequireTwoSourceFields(c);
    const IR::FpControl control{NearestControl(c)};
    const Rounding rounding{RoundingOf(c)};
    if (rounding == Rounding::Nearest) {
        const IR::F32 a{AsFloat(c, FirstBits(c))};
        const IR::F32 b{AsFloat(c, BitsAt(c, c.SecondOfTwo()))};
        c.SetR(c.Bits(16, 8), AsBits(c, Saturated(c, IR::F32{c.ir.FPAdd(a, b, control)})));
        return;
    }
    RequireHostFloat64(c);
    RequireHostFloatSpecials(c);
    const bool is_flushing{c.Bit(80)};
    const IR::U32 a{FlushedIf(c, is_flushing, FirstBits(c))};
    const IR::U32 b{FlushedIf(c, is_flushing, BitsAt(c, c.SecondOfTwo()))};
    const IR::U32 nearest{AsBits(c, IR::F32{c.ir.FPAdd(AsFloat(c, a), AsFloat(c, b), control)})};
    const auto [sum, error]{TwoSum(c, Wide(c, a), Wide(c, b))};
    const IR::F64 residual{Residual(c, nearest, sum, error)};
    const IR::U32 directed{Directed(c, nearest, residual, rounding)};
    const IR::U1 both_are_positive_zero{
        c.ir.LogicalAnd(IsPositiveZero(c, a), IsPositiveZero(c, b))};
    SetDirected(c, WithZeroSignOfSum(c, directed, nearest, residual, both_are_positive_zero,
                                     rounding));
}

/// FMUL's scale (84-86) as the factor the existing path multiplies the first operand by; 4 is
/// none and 0 has no meaning.
std::optional<f32> ScaleFactor(u32 field) {
    switch (field) {
    case 1:
        return 1.0f / 8.0f;
    case 2:
        return 1.0f / 4.0f;
    case 3:
        return 1.0f / 2.0f;
    case 5:
        return 2.0f;
    case 6:
        return 4.0f;
    case 7:
        return 8.0f;
    default:
        return std::nullopt;
    }
}

void Fmul(Context& c) {
    if (c.Bit(76)) {
        c.Refuse("FMUL.FMZ");
    }
    c.RequireOnly(Modifier(72, 2) | Modifier(76, 5) | Modifier(84, 3));
    RequireTwoSourceFields(c);
    const IR::FpControl control{NearestControl(c)};
    const Rounding rounding{RoundingOf(c)};
    const bool is_flushing{c.Bit(80)};
    const u32 scale_field{c.Bits(84, 3)};
    const std::optional<f32> scale{ScaleFactor(scale_field)};
    if (scale_field != 4 && !scale) {
        c.Refuse("FMUL scale field 0");
    }
    // The existing path scales only under .FTZ and to nearest, as Maxwell's FMUL does.
    if (scale && (!is_flushing || rounding != Rounding::Nearest)) {
        c.Refuse("FMUL scale without .FTZ or with a rounding direction");
    }
    if (rounding == Rounding::Nearest) {
        IR::F32 a{AsFloat(c, FirstBits(c))};
        if (scale) {
            a = IR::F32{c.ir.FPMul(a, c.ir.Imm32(*scale))};
        }
        const IR::F32 b{AsFloat(c, BitsAt(c, c.SecondOfTwo()))};
        c.SetR(c.Bits(16, 8), AsBits(c, Saturated(c, IR::F32{c.ir.FPMul(a, b, control)})));
        return;
    }
    RequireHostFloat64(c);
    const IR::U32 a{FlushedIf(c, is_flushing, FirstBits(c))};
    const IR::U32 b{FlushedIf(c, is_flushing, BitsAt(c, c.SecondOfTwo()))};
    const IR::U32 nearest{AsBits(c, IR::F32{c.ir.FPMul(AsFloat(c, a), AsFloat(c, b), control)})};
    // The product of two floats has 48 bits: exact in double precision.
    const IR::F64 product{c.ir.FPMul(Wide(c, a), Wide(c, b), EXACT_CONTROL)};
    const IR::F64 residual{Residual(c, nearest, product, c.ir.Imm64(0.0))};
    SetDirected(c, Directed(c, nearest, residual, rounding));
}

void Ffma(Context& c) {
    if (c.Bit(76)) {
        c.Refuse("FFMA.FMZ");
    }
    c.RequireOnly(Modifier(72, 9));
    const IR::FpControl control{NearestControl(c)};
    const Rounding rounding{RoundingOf(c)};
    if (rounding == Rounding::Nearest) {
        const IR::F32 a{AsFloat(c, FirstBits(c))};
        const IR::F32 b{AsFloat(c, BitsAt(c, c.SecondOfThree()))};
        const IR::F32 addend{AsFloat(c, BitsAt(c, c.ThirdOfThree()))};
        c.SetR(c.Bits(16, 8),
               AsBits(c, Saturated(c, IR::F32{c.ir.FPFma(a, b, addend, control)})));
        return;
    }
    RequireHostFloat64(c);
    RequireHostFloatSpecials(c);
    IR::IREmitter& ir{c.ir};
    const bool is_flushing{c.Bit(80)};
    const IR::U32 a{FlushedIf(c, is_flushing, FirstBits(c))};
    const IR::U32 b{FlushedIf(c, is_flushing, BitsAt(c, c.SecondOfThree()))};
    const IR::U32 addend{FlushedIf(c, is_flushing, BitsAt(c, c.ThirdOfThree()))};
    const IR::U32 nearest{AsBits(
        c, IR::F32{ir.FPFma(AsFloat(c, a), AsFloat(c, b), AsFloat(c, addend), control)})};
    const IR::F64 product{ir.FPMul(Wide(c, a), Wide(c, b), EXACT_CONTROL)};
    const auto [sum, error]{TwoSum(c, product, Wide(c, addend))};
    const IR::F64 residual{Residual(c, nearest, sum, error)};
    const IR::U32 directed{Directed(c, nearest, residual, rounding)};
    const IR::U1 product_is_zero{ir.FPEqual(product, ir.Imm64(0.0), EXACT_CONTROL)};
    const IR::U32 product_sign{ir.BitwiseAnd(ir.BitwiseXor(a, b), Imm(c, SIGN_BIT))};
    const IR::U1 product_is_positive_zero{
        ir.LogicalAnd(product_is_zero, ir.IEqual(product_sign, Imm(c, 0)))};
    const IR::U1 both_are_positive_zero{
        ir.LogicalAnd(product_is_positive_zero, IsPositiveZero(c, addend))};
    SetDirected(c, WithZeroSignOfSum(c, directed, nearest, residual, both_are_positive_zero,
                                     rounding));
}

/// The least or the greatest of two numbers. Of two zeros the least is the negative one; a NaN
/// loses to a number, and two NaNs, or one under .NAN, give the canonical NaN.
IR::U32 LeastOrGreatest(Context& c, const IR::U32& a_bits, const IR::U32& b_bits, bool is_least) {
    IR::IREmitter& ir{c.ir};
    const IR::F32 a{AsFloat(c, a_bits)};
    const IR::F32 b{AsFloat(c, b_bits)};
    const IR::U1 a_is_negative{ir.ILessThan(a_bits, Imm(c, 0), true)};
    const IR::U1 a_wins_tie{is_least ? a_is_negative : ir.LogicalNot(a_is_negative)};
    const IR::U1 a_is_beyond{is_least ? ir.FPLessThan(a, b) : ir.FPGreaterThan(a, b)};
    const IR::U1 takes_a{ir.LogicalOr(a_is_beyond, ir.LogicalAnd(ir.FPEqual(a, b), a_wins_tie))};
    const IR::U32 of_numbers{ir.Select(takes_a, a_bits, b_bits)};
    const IR::U1 a_is_nan{ir.FPIsNan(a)};
    const IR::U1 b_is_nan{ir.FPIsNan(b)};
    const IR::U32 nan{Imm(c, CANONICAL_NAN)};
    if (c.Bit(81)) {
        return IR::U32{ir.Select(ir.LogicalOr(a_is_nan, b_is_nan), nan, of_numbers)};
    }
    const IR::U32 without_a{ir.Select(b_is_nan, nan, b_bits)};
    const IR::U32 with_a{ir.Select(b_is_nan, a_bits, of_numbers)};
    return IR::U32{ir.Select(a_is_nan, without_a, with_a)};
}

void Fmnmx(Context& c) {
    if (c.Bit(82)) {
        c.Refuse("FMNMX.XORSIGN");
    }
    c.RequireOnly(Modifier(72, 2) | Modifier(80, 3) | Modifier(87, 4));
    RequireTwoSourceFields(c);
    const bool is_flushing{c.Bit(80)};
    const IR::U32 a{FlushedIf(c, is_flushing, FirstBits(c))};
    const IR::U32 b{FlushedIf(c, is_flushing, BitsAt(c, c.SecondOfTwo()))};
    const IR::U1 takes_least{c.PredicateAt(87)};
    const u32 destination{c.Bits(16, 8)};
    if (takes_least.IsImmediate()) {
        c.SetR(destination, LeastOrGreatest(c, a, b, takes_least.U1()));
        return;
    }
    const IR::U32 least{LeastOrGreatest(c, a, b, true)};
    const IR::U32 greatest{LeastOrGreatest(c, a, b, false)};
    c.SetR(destination, IR::U32{c.ir.Select(takes_least, least, greatest)});
}

/// FSEL: one of two operands, each with its modifiers applied to its bits, by a predicate.
void Fsel(Context& c) {
    if (c.Bit(80)) {
        c.Refuse("FSEL.FTZ");
    }
    c.RequireOnly(Modifier(72, 2) | Modifier(87, 4));
    RequireTwoSourceFields(c);
    const IR::U32 a{FirstBits(c)};
    const IR::U32 b{BitsAt(c, c.SecondOfTwo())};
    const IR::U1 takes_a{c.PredicateAt(87)};
    c.SetR(c.Bits(16, 8), IR::U32{c.ir.Select(takes_a, a, b)});
}

IR::U1 CompareFloats(Context& c, u32 operation, const IR::F32& a, const IR::F32& b,
                     IR::FpControl control) {
    IR::IREmitter& ir{c.ir};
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

/// The comparison of FSET and FSETP (76-79) of the operands as .FTZ (80) reads them, joined
/// (74-75) with the predicate at 87.
IR::U1 CombinedComparison(Context& c) {
    const bool is_flushing{c.Bit(80)};
    const IR::FpControl control{.no_contraction = true};
    const IR::F32 a{AsFloat(c, FlushedIf(c, is_flushing, FirstBits(c)))};
    const IR::F32 b{AsFloat(c, FlushedIf(c, is_flushing, BitsAt(c, c.SecondOfTwo())))};
    const IR::U1 result{CompareFloats(c, c.Bits(76, 4), a, b, control)};
    return CombinePredicates(c, c.Bits(74, 2), result, c.PredicateAt(87));
}

void Fsetp(Context& c) {
    c.RequireOnly(Modifier(72, 9) | Modifier(81, 10));
    RequireTwoSourceFields(c);
    if (c.Bits(84, 3) != PT) {
        c.Refuse("second predicate result of a comparison");
    }
    c.SetP(c.Bits(81, 3), CombinedComparison(c));
}

/// FSET: the comparison as 1.0 or 0. The disassembler reads every form as .BF.
void Fset(Context& c) {
    c.RequireOnly(Modifier(72, 9) | Modifier(87, 4));
    RequireTwoSourceFields(c);
    const IR::U1 is_true{CombinedComparison(c)};
    c.SetR(c.Bits(16, 8), IR::U32{c.ir.Select(is_true, Imm(c, FLOAT_ONE), Imm(c, 0))});
}

/// MUFU function numbers (74-77).
enum class Function : u32 {
    Cos = 0,
    Sin = 1,
    Exp2 = 2,
    Log2 = 3,
    Reciprocal = 4,
    ReciprocalSqrt = 5,
    Sqrt = 8,
    Tanh = 9,
};

/// The host function of a MUFU function, as the existing path gives it; nothing for the
/// functions it refuses.
std::optional<IR::F32> HostFunction(Context& c, Function function, const IR::F32& source) {
    IR::IREmitter& ir{c.ir};
    switch (function) {
    case Function::Cos:
    case Function::Sin: {
        // The existing path's FMUL32I by 2 pi: to nearest, denormals kept.
        const IR::FpControl to_radians{
            .no_contraction = true,
            .rounding = IR::FpRounding::RN,
            .fmz_mode = IR::FmzMode::None,
        };
        const IR::F32 angle{ir.FPMul(source, AsFloat(c, Imm(c, TWO_PI)), to_radians)};
        return function == Function::Sin ? ir.FPSin(angle) : ir.FPCos(angle);
    }
    case Function::Exp2:
        return ir.FPExp2(source);
    case Function::Log2:
        return ir.FPLog2(source);
    case Function::Reciprocal:
        return IR::F32{ir.FPRecip(source)};
    case Function::ReciprocalSqrt:
        return IR::F32{ir.FPRecipSqrt(source)};
    case Function::Sqrt:
        return ir.FPSqrt(source);
    case Function::Tanh:
        return ir.FPTanh(source);
    }
    return std::nullopt;
}

bool IsHostFunction(u32 field) {
    return field <= 5 || field == 8 || field == 9;
}

/// MUFU.F16 (73): the half at 32 (60 picks the high one, magnitude 62, sign 63) widened, the
/// function, and the result narrowed into the low half with a zero high half, as the existing
/// path's two F2F do.
void HalfMufu(Context& c, Function function) {
    IR::IREmitter& ir{c.ir};
    if (c.Form() != 1) {
        c.Refuse("MUFU.F16 with a source other than a register");
        return;
    }
    if (function == Function::Tanh) {
        c.Refuse("MUFU.TANH.F16");
        return;
    }
    c.RequireClear(40, 20, "bits beside the half register operand");
    c.RequireClear(61, 1, "half selector value above 1");
    const IR::Value halves{ir.UnpackFloat2x16(c.R(c.Bits(32, 8)))};
    const IR::F16 half{ir.CompositeExtract(halves, c.Bit(60) ? 1 : 0)};
    const IR::F16 modified{ir.FPAbsNeg(half, c.Bit(62), c.Bit(63))};
    const IR::FpControl conversion{.rounding = IR::FpRounding::RN, .fmz_mode = IR::FmzMode::None};
    const IR::F32 source{ir.FPConvert(32, modified, conversion)};
    const std::optional<IR::F32> result{HostFunction(c, function, source)};
    if (!result) {
        c.Refuse("MUFU function without a host equivalent");
        return;
    }
    const IR::F16 narrowed{ir.FPConvert(16, *result, conversion)};
    const IR::F16 zero{ir.FPConvert(16, ir.Imm32(0.0f))};
    c.MarkApproximate();
    c.SetR(c.Bits(16, 8), ir.PackFloat2x16(ir.CompositeConstruct(narrowed, zero)));
}

/// MUFU: the functions the host evaluates by its own approximation.
void Mufu(Context& c) {
    c.RequireOnly(Modifier(73, 5));
    RequireOneSourceFields(c);
    const u32 field{c.Bits(74, 4)};
    if (!IsHostFunction(field)) {
        c.Refuse("MUFU function without a host equivalent");
        return;
    }
    const Function function{static_cast<Function>(field)};
    if (c.Bit(73)) {
        HalfMufu(c, function);
        return;
    }
    const IR::F32 source{AsFloat(c, BitsAt(c, c.Only()))};
    const std::optional<IR::F32> result{HostFunction(c, function, source)};
    if (!result) {
        c.Refuse("MUFU function without a host equivalent");
        return;
    }
    c.MarkApproximate();
    c.SetR(c.Bits(16, 8), AsBits(c, *result));
}

/// Requires a float of 32 bits on the float side of a conversion: bits 84-85 for F2I and FRND
/// sources, 75-76 for I2F and FRND results.
void RequireFloatWord(Context& c, u32 offset) {
    if (c.Bits(offset, 2) != 2) {
        c.Refuse("conversion with a float other than 32 bits");
    }
}

IR::F32 RoundedToInteger(Context& c, const IR::F32& value) {
    IR::IREmitter& ir{c.ir};
    switch (RoundingOf(c)) {
    case Rounding::Nearest:
        return IR::F32{ir.FPRoundEven(value)};
    case Rounding::Down:
        return IR::F32{ir.FPFloor(value)};
    case Rounding::Up:
        return IR::F32{ir.FPCeil(value)};
    case Rounding::TowardZero:
        break;
    }
    return IR::F32{ir.FPTrunc(value)};
}

void Frnd(Context& c) {
    if (c.Bit(80)) {
        c.Refuse("FRND.FTZ");
    }
    c.RequireOnly(Modifier(75, 2) | Modifier(78, 3) | Modifier(84, 2));
    RequireOneSourceFields(c);
    RequireFloatWord(c, 75);
    RequireFloatWord(c, 84);
    const IR::F32 source{AsFloat(c, BitsAt(c, c.Only()))};
    c.SetR(c.Bits(16, 8), AsBits(c, RoundedToInteger(c, source)));
}

/// The integer range of an F2I result (75-76): where a rounded value saturates, as floats and as
/// the integers written there.
struct IntegerRange {
    f32 upper;
    f32 lower;
    u32 highest;
    u32 lowest;
};

std::optional<IntegerRange> RangeOf(u32 size_field, bool is_signed) {
    switch (size_field) {
    case 0:
        return is_signed ? IntegerRange{127.0f, -128.0f, 0x7fU, 0xffffff80U}
                         : IntegerRange{255.0f, 0.0f, 0xffU, 0U};
    case 1:
        return is_signed ? IntegerRange{32767.0f, -32768.0f, 0x7fffU, 0xffff8000U}
                         : IntegerRange{65535.0f, 0.0f, 0xffffU, 0U};
    case 2:
        // The 32-bit ends are not floats: saturate from the first float past them.
        return is_signed ? IntegerRange{2147483648.0f, -2147483648.0f, 0x7fffffffU, 0x80000000U}
                         : IntegerRange{4294967296.0f, 0.0f, 0xffffffffU, 0U};
    default:
        return std::nullopt;
    }
}

/// A conversion that stops at the ends of the integer range and turns a NaN into zero. A signed
/// result narrower than 32 bits is sign-extended, as the existing path's conversion gives it.
void F2i(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!c.Bit(77)) {
        c.Refuse("F2I without .NTZ");
    }
    c.RequireOnly(Modifier(72) | Modifier(75, 6) | Modifier(84, 2));
    RequireOneSourceFields(c);
    RequireFloatWord(c, 84);
    const bool is_signed{c.Bit(72)};
    const u32 size_field{c.Bits(75, 2)};
    const std::optional<IntegerRange> range{RangeOf(size_field, is_signed)};
    if (!range) {
        c.Refuse("F2I result size field 3");
        return;
    }
    if (size_field == 0 && RoundingOf(c) != Rounding::TowardZero) {
        c.Refuse("F2I to 8 bits rounding other than toward zero");
    }
    const IR::F32 source{AsFloat(c, FlushedIf(c, c.Bit(80), BitsAt(c, c.Only())))};
    const IR::F32 rounded{RoundedToInteger(c, source)};
    const IR::U32 converted{ir.ConvertFToI(32, is_signed, rounded)};
    const IR::U1 is_below{ir.FPLessThanEqual(rounded, ir.Imm32(range->lower))};
    const IR::U1 is_above{ir.FPGreaterThanEqual(rounded, ir.Imm32(range->upper))};
    const IR::U32 below{ir.Select(is_below, Imm(c, range->lowest), converted)};
    const IR::U32 inside{ir.Select(is_above, Imm(c, range->highest), below)};
    c.SetR(c.Bits(16, 8), IR::U32{ir.Select(ir.FPIsNan(source), Imm(c, 0), inside)});
}

/// A 32-bit integer as a float rounded in a direction, on the bits: the magnitude's top 24 bits,
/// one more in the last place when bits were dropped and the direction points away from zero
/// for this sign. A carry runs into the exponent as it should. Below 2^24 the host's
/// conversion is exact.
IR::U32 IntegerToFloat(Context& c, const IR::U32& value, bool is_signed, Rounding rounding) {
    IR::IREmitter& ir{c.ir};
    const IR::U1 is_negative{is_signed ? ir.ILessThan(value, Imm(c, 0), true) : ir.Imm1(false)};
    const IR::U32 magnitude{is_signed ? IR::U32{ir.Select(is_negative, ir.INeg(value), value)}
                                      : value};
    const IR::U1 is_nonzero{ir.INotEqual(magnitude, Imm(c, 0))};
    const IR::U32 msb{ir.Select(is_nonzero, ir.FindUMsb(magnitude), Imm(c, 0))};
    const IR::U32 shift{ir.ISub(ir.UMax(msb, Imm(c, MANTISSA_WIDTH)), Imm(c, MANTISSA_WIDTH))};
    const IR::U32 kept{ir.ShiftRightLogical(magnitude, shift)};
    const IR::U32 exponent{
        ir.ShiftLeftLogical(ir.IAdd(msb, Imm(c, FLOAT_EXPONENT_BIAS)), Imm(c, MANTISSA_WIDTH))};
    const IR::U32 truncated{ir.BitwiseOr(exponent, ir.BitwiseAnd(kept, Imm(c, MANTISSA_BITS)))};
    const IR::U1 is_inexact{ir.INotEqual(ir.ShiftLeftLogical(kept, shift), magnitude)};
    IR::U1 rounds_away{ir.Imm1(false)};
    if (rounding == Rounding::Up) {
        rounds_away = ir.LogicalNot(is_negative);
    } else if (rounding == Rounding::Down) {
        rounds_away = is_negative;
    }
    const IR::U1 steps{ir.LogicalAnd(is_inexact, rounds_away)};
    const IR::U32 wide{ir.IAdd(truncated, IR::U32{ir.Select(steps, Imm(c, 1), Imm(c, 0))})};
    const IR::U32 narrow{AsBits(c, IR::F32{ir.ConvertIToF(32, 32, false, magnitude)})};
    const IR::U1 is_wide{ir.IGreaterThan(msb, Imm(c, MANTISSA_WIDTH), false)};
    const IR::U32 magnitude_bits{ir.Select(is_wide, wide, narrow)};
    const IR::U32 sign{ir.Select(is_negative, Imm(c, SIGN_BIT), Imm(c, 0))};
    return ir.BitwiseOr(magnitude_bits, sign);
}

/// An 8- or 16-bit integer of a register or uniform register (84-85: 0 or 1), picked by the
/// selector at 60-61, extended by the sign bit at 74.
std::optional<IR::U32> SmallInteger(Context& c, u32 size_field) {
    const bool is_halfword{size_field == 1};
    if (is_halfword) {
        c.RequireClear(61, 1, "halfword selector value above 1");
    }
    c.RequireClear(62, 2, "modifier on a narrow integer source");
    IR::U32 word;
    switch (c.Only()) {
    case Place::Register32:
        c.RequireClear(40, 20, "bits beside the register operand at 32");
        word = c.R(c.Bits(32, 8));
        break;
    case Place::Uniform:
        c.RequireClear(38, 22, "bits beside a uniform register operand");
        word = c.UR(c.Bits(32, 6));
        break;
    default:
        c.Refuse("narrow integer source other than a register");
        return std::nullopt;
    }
    const u32 width{is_halfword ? 16U : 8U};
    const u32 offset{c.Bits(60, 2) * width};
    return c.ir.BitFieldExtract(word, Imm(c, offset), Imm(c, width), c.Bit(74));
}

/// Whether the existing path accepts a 32-bit source of this I2F row form (otherwise the form
/// is new): I2FP in every form, I2F with an immediate, and I2F.S32.RP of a register.
bool IsLegacyWordForm(const Context& c) {
    if (c.Row() == 0x045 || c.Form() == 4) {
        return true;
    }
    return c.Form() == 1 && c.Bit(74) && RoundingOf(c) == Rounding::Up;
}

/// I2FP and I2F to a 32-bit float (75-76) from a signed (74) integer of 8, 16 or 32 bits
/// (84-85), rounded (78-79).
void I2f(Context& c) {
    c.RequireOnly(Modifier(74, 3) | Modifier(78, 2) | Modifier(84, 2));
    RequireOneSourceFields(c);
    RequireFloatWord(c, 75);
    const u32 form{c.Form()};
    if (form != 1 && form != 4 && form != 5 && form != 6) {
        c.Refuse("integer-to-float operand form");
        return;
    }
    const bool is_signed{c.Bit(74)};
    const Rounding rounding{RoundingOf(c)};
    const u32 size_field{c.Bits(84, 2)};
    if (size_field < 2) {
        if (c.Row() != 0x106) {
            c.Refuse("I2FP from a narrow integer");
            return;
        }
        // The existing path rounds a byte only to nearest; a narrow integer converts exactly.
        if (size_field == 0 && rounding != Rounding::Nearest) {
            c.Refuse("I2F from a byte rounding other than to nearest");
        }
        const std::optional<IR::U32> value{SmallInteger(c, size_field)};
        if (!value) {
            return;
        }
        const IR::FpControl control{.rounding = IR::FpRounding::RN};
        const IR::F32 result{c.ir.ConvertIToF(32, 32, is_signed, *value, control)};
        c.SetR(c.Bits(16, 8), AsBits(c, result));
        return;
    }
    if (size_field != 2) {
        c.Refuse("I2F source size field 3");
        return;
    }
    if (!IsLegacyWordForm(c)) {
        c.MarkUnconfirmed("I2F row form with a 32-bit source");
    }
    const Place source{c.Only()};
    c.RequirePlain(source);
    const IR::U32 value{c.At(source)};
    if (rounding == Rounding::Nearest) {
        const IR::FpControl control{.no_contraction = true, .rounding = IR::FpRounding::RN};
        const IR::F32 result{c.ir.ConvertIToF(32, 32, is_signed, value, control)};
        c.SetR(c.Bits(16, 8), AsBits(c, result));
        return;
    }
    c.SetR(c.Bits(16, 8), IntegerToFloat(c, value, is_signed, rounding));
}

/// HFMA2.MMA with both factors the zero register, the first negated: each half of the result is
/// -0 plus the half of the immediate, which is that half unless it is a NaN. Compilers load
/// constants with it.
bool IsHalfConstantLoad(const Context& c) {
    if (c.Opcode() != 0x435) {
        return false;
    }
    const u32 constant{c.Immediate()};
    const auto is_nan = [](u32 half) { return (half & 0x7c00) == 0x7c00 && (half & 0x3ff) != 0; };
    return c.Bits(24, 8) == RZ && c.Bits(64, 8) == RZ && c.Bits(72, 19) == 1 &&
           !is_nan(constant & 0xffff) && !is_nan(constant >> 16);
}

} // Anonymous namespace

bool EmitFloat(Context& c) {
    if (IsHalfConstantLoad(c)) {
        c.SetR(c.Bits(16, 8), Imm(c, c.Immediate()));
        return true;
    }
    switch (c.Row()) {
    case 0x008:
        Fsel(c);
        return true;
    case 0x009:
        Fmnmx(c);
        return true;
    case 0x00a:
        Fset(c);
        return true;
    case 0x00b:
        Fsetp(c);
        return true;
    case 0x020:
        Fmul(c);
        return true;
    case 0x021:
        Fadd(c);
        return true;
    case 0x023:
        Ffma(c);
        return true;
    case 0x045:
    case 0x106:
        I2f(c);
        return true;
    case 0x102:
        // FCHK decides whether a division takes its slow path; no primary reference gives the test.
        c.Refuse("FCHK");
        return true;
    case 0x105:
        F2i(c);
        return true;
    case 0x107:
        Frnd(c);
        return true;
    case 0x108:
        Mufu(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
