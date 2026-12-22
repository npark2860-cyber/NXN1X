// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Float additions, products and fused products that round toward zero, minus or plus infinity.
// SPIR-V arithmetic rounds to nearest even and no decoration asks otherwise, so the host computes
// the nearest float and the sign of the residual, then steps the nearest float by one where
// the direction says so. FMUL.RZ.FTZ needs only the low word of the significand product.

#include <cstdlib>
#include <initializer_list>
#include <utility>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
constexpr u32 SIGN_BIT = 0x80000000;
constexpr u32 MAGNITUDE_BITS = 0x7fffffff;
constexpr u32 EXPONENT_BITS = 0x7f800000;

/// Double precision arithmetic that must not be fused: each result is exact or its error is kept.
constexpr IR::FpControl EXACT_CONTROL{
    .no_contraction = true,
    .rounding = IR::FpRounding::RN,
};

bool IsDirected(IR::FpRounding rounding) {
    return rounding == IR::FpRounding::RZ || rounding == IR::FpRounding::RM ||
           rounding == IR::FpRounding::RP;
}

bool IsFlushing(const IR::FpControl& control) {
    return control.fmz_mode == IR::FmzMode::FTZ || control.fmz_mode == IR::FmzMode::FMZ;
}

/// The host's own operation: to nearest even, with the instruction's denormal mode.
IR::FpControl NearestControl(const IR::FpControl& control) {
    return IR::FpControl{
        .no_contraction = true,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = control.fmz_mode,
    };
}

IR::U32 Bits(IR::IREmitter& ir, const IR::Value& value) {
    return ir.BitCast<IR::U32, IR::F32>(IR::F32{value});
}

IR::F32 Float(IR::IREmitter& ir, const IR::U32& bits) {
    return ir.BitCast<IR::F32, IR::U32>(bits);
}

IR::U32 Select(IR::IREmitter& ir, const IR::U1& condition, const IR::U32& a, const IR::U32& b) {
    return IR::U32{ir.Select(condition, a, b)};
}

IR::U1 HasMagnitude(IR::IREmitter& ir, const IR::U32& bits, u32 mask, u32 value) {
    return ir.IEqual(ir.BitwiseAnd(bits, ir.Imm32(mask)), ir.Imm32(value));
}

/// A denormal becomes a zero of its sign where the instruction flushes them.
IR::U32 Flushed(IR::IREmitter& ir, bool is_flushing, const IR::U32& bits) {
    if (!is_flushing) {
        return bits;
    }
    const IR::U1 has_no_exponent{HasMagnitude(ir, bits, EXPONENT_BITS, 0)};
    return Select(ir, has_no_exponent, ir.BitwiseAnd(bits, ir.Imm32(SIGN_BIT)), bits);
}

/// No operand is an infinity or a NaN: then the residual is a number and its sign decides.
IR::U1 AllFinite(IR::IREmitter& ir, std::initializer_list<IR::U32> operands) {
    IR::U1 result{ir.Imm1(true)};
    for (const IR::U32& bits : operands) {
        const IR::U1 is_special{HasMagnitude(ir, bits, EXPONENT_BITS, EXPONENT_BITS)};
        result = ir.LogicalAnd(result, ir.LogicalNot(is_special));
    }
    return result;
}

IR::F64 Wide(IR::IREmitter& ir, const IR::U32& bits) {
    return IR::F64{ir.FPConvert(64, Float(ir, bits))};
}

IR::F64 Difference(IR::IREmitter& ir, const IR::F64& a, const IR::F64& b) {
    return IR::F64{ir.FPAdd(a, IR::F64{ir.FPNeg(b)}, EXACT_CONTROL)};
}

/// The double nearest a + b, and what it misses of the exact sum (Knuth's two-sum).
std::pair<IR::F64, IR::F64> TwoSum(IR::IREmitter& ir, const IR::F64& a, const IR::F64& b) {
    const IR::F64 sum{ir.FPAdd(a, b, EXACT_CONTROL)};
    const IR::F64 b_part{Difference(ir, sum, a)};
    const IR::F64 a_part{Difference(ir, sum, b_part)};
    const IR::F64 a_error{Difference(ir, a, a_part)};
    const IR::F64 b_error{Difference(ir, b, b_part)};
    return {sum, IR::F64{ir.FPAdd(a_error, b_error, EXACT_CONTROL)}};
}

/// The exact value `sum` + `error` minus the float `nearest`, with its sign exact.
IR::F64 Residual(IR::IREmitter& ir, const IR::U32& nearest, const IR::F64& sum,
                 const IR::F64& error) {
    const IR::F64 apart{Difference(ir, sum, Wide(ir, nearest))};
    return IR::F64{ir.FPAdd(apart, error, EXACT_CONTROL)};
}

/// The next float toward plus infinity. A zero of either sign steps to the smallest denormal.
IR::U32 NextUp(IR::IREmitter& ir, const IR::U32& bits) {
    const IR::U1 is_zero{HasMagnitude(ir, bits, MAGNITUDE_BITS, 0)};
    const IR::U1 is_negative{ir.ILessThan(bits, ir.Imm32(0), true)};
    const IR::U32 down{ir.ISub(bits, ir.Imm32(1))};
    const IR::U32 up{ir.IAdd(bits, ir.Imm32(1))};
    return Select(ir, is_zero, ir.Imm32(1), Select(ir, is_negative, down, up));
}

/// The next float toward minus infinity.
IR::U32 NextDown(IR::IREmitter& ir, const IR::U32& bits) {
    const IR::U1 is_zero{HasMagnitude(ir, bits, MAGNITUDE_BITS, 0)};
    const IR::U1 is_negative{ir.ILessThan(bits, ir.Imm32(0), true)};
    const IR::U32 down{ir.ISub(bits, ir.Imm32(1))};
    const IR::U32 up{ir.IAdd(bits, ir.Imm32(1))};
    return Select(ir, is_zero, ir.Imm32(SIGN_BIT | 1), Select(ir, is_negative, up, down));
}

/// The exact value rounded in `rounding`, from `nearest` and the exact value's residual above
/// it. An overflow to infinity steps back to the largest float where the direction says so.
IR::U32 Directed(IR::IREmitter& ir, const IR::U32& nearest, const IR::F64& residual,
                 IR::FpRounding rounding) {
    const IR::F64 zero{ir.Imm64(0.0)};
    const IR::U1 is_above{ir.FPGreaterThan(residual, zero, EXACT_CONTROL)};
    const IR::U1 is_below{ir.FPLessThan(residual, zero, EXACT_CONTROL)};
    if (rounding == IR::FpRounding::RP) {
        return Select(ir, is_above, NextUp(ir, nearest), nearest);
    }
    if (rounding == IR::FpRounding::RM) {
        return Select(ir, is_below, NextDown(ir, nearest), nearest);
    }
    // Toward zero a nonzero float only loses magnitude, which is one less on the bits.
    const IR::U1 is_negative{ir.ILessThan(nearest, ir.Imm32(0), true)};
    const IR::U1 is_zero{HasMagnitude(ir, nearest, MAGNITUDE_BITS, 0)};
    const IR::U1 is_beyond{ir.LogicalOr(ir.LogicalAnd(is_negative, is_above),
                                        ir.LogicalAnd(ir.LogicalNot(is_negative), is_below))};
    const IR::U1 steps{ir.LogicalAnd(is_beyond, ir.LogicalNot(is_zero))};
    return Select(ir, steps, ir.ISub(nearest, ir.Imm32(1)), nearest);
}

/// An exact zero sum is -0 when rounding down unless both addends are +0 (IEEE 754 6.3); the
/// host, rounding to nearest, gives +0.
IR::U32 WithZeroSignOfSum(IR::IREmitter& ir, const IR::U32& result, const IR::U32& nearest,
                          const IR::F64& residual, const IR::U1& both_are_positive_zero,
                          IR::FpRounding rounding) {
    if (rounding != IR::FpRounding::RM) {
        return result;
    }
    const IR::U1 nearest_is_zero{HasMagnitude(ir, nearest, MAGNITUDE_BITS, 0)};
    const IR::U1 is_exact{ir.FPEqual(residual, ir.Imm64(0.0), EXACT_CONTROL)};
    const IR::U32 zero{Select(ir, both_are_positive_zero, ir.Imm32(0), ir.Imm32(SIGN_BIT))};
    return Select(ir, ir.LogicalAnd(nearest_is_zero, is_exact), zero, result);
}

IR::U1 IsPositiveZero(IR::IREmitter& ir, const IR::U32& bits) {
    return ir.IEqual(bits, ir.Imm32(0));
}

/// Replaces the instruction by its directed result, with denormals flushed where it flushes.
/// An infinity or NaN operand keeps the host's result, as rounding does not change it.
void Replace(IR::IREmitter& ir, IR::Inst& inst, bool is_flushing, const IR::U32& nearest,
             const IR::U32& directed, const IR::U1& all_finite) {
    const IR::U32 result{Select(ir, all_finite, Flushed(ir, is_flushing, directed), nearest)};
    inst.ReplaceUsesWith(Float(ir, result));
}

void LowerAdd(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::FpControl control{inst.Flags<IR::FpControl>()};
    const bool is_flushing{IsFlushing(control)};
    const IR::U32 a{Flushed(ir, is_flushing, Bits(ir, inst.Arg(0)))};
    const IR::U32 b{Flushed(ir, is_flushing, Bits(ir, inst.Arg(1)))};
    const IR::U32 nearest{
        Bits(ir, ir.FPAdd(Float(ir, a), Float(ir, b), NearestControl(control)))};
    const auto [sum, error]{TwoSum(ir, Wide(ir, a), Wide(ir, b))};
    const IR::F64 residual{Residual(ir, nearest, sum, error)};
    const IR::U32 directed{Directed(ir, nearest, residual, control.rounding)};
    const IR::U1 both_are_positive_zero{
        ir.LogicalAnd(IsPositiveZero(ir, a), IsPositiveZero(ir, b))};
    const IR::U32 signed_zero{WithZeroSignOfSum(ir, directed, nearest, residual,
                                                both_are_positive_zero, control.rounding)};
    Replace(ir, inst, is_flushing, nearest, signed_zero, AllFinite(ir, {a, b}));
}

/// For finite operands with a normal nearest result, FTZ guarantees normal inputs.
/// Their 24-bit significands multiply to 47 or 48 bits. The biased result exponent
/// is Ea + Eb - 127 + d, so the parity of Ea ^ Eb ^ Er gives 1 - d. This holds
/// even if rounding carries into the next exponent.
IR::U32 TruncateFlushedProduct(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b,
                               const IR::U32& nearest) {
    constexpr u32 fraction_bits = 23;
    constexpr u32 implicit_bit = 1U << fraction_bits;
    const auto significand = [&](const IR::U32& bits) {
        return ir.BitwiseOr(ir.BitwiseAnd(bits, ir.Imm32(implicit_bit - 1)), ir.Imm32(implicit_bit));
    };
    const IR::U32 exponents{ir.BitwiseXor(ir.BitwiseXor(a, b), nearest)};
    const IR::U32 parity{ir.BitFieldExtract(exponents, ir.Imm32(fraction_bits), ir.Imm32(1))};
    const IR::U32 shift{ir.ISub(ir.Imm32(fraction_bits + 1), parity)};

    // Express the rounded magnitude in product units by shifting it left by 23+d.
    // Its implicit bit and all higher bits disappear modulo 2^32. The true error
    // is at most half an ulp (2^23 units), so the low word gives its exact sign.
    const IR::U32 product{ir.IMul(significand(a), significand(b))};
    const IR::U32 error{ir.ISub(product, ir.ShiftLeftLogical(nearest, shift))};
    const IR::U32 magnitude{ir.BitwiseAnd(nearest, ir.Imm32(MAGNITUDE_BITS))};
    const IR::U32 offset{ir.ISub(magnitude, ir.Imm32(implicit_bit))};
    const IR::U1 normal{ir.ILessThan(offset, ir.Imm32(EXPONENT_BITS - implicit_bit), false)};
    const IR::U1 overshot{ir.LogicalAnd(normal, ir.ILessThan(error, ir.Imm32(0), true))};

    // A finite overflow steps back to the largest finite float. Replace handles
    // non-finite inputs and flushes tiny results, including a step below FLT_MIN.
    const IR::U1 overflow{ir.IEqual(magnitude, ir.Imm32(EXPONENT_BITS))};
    const IR::U1 step{ir.LogicalOr(overflow, overshot)};
    return Select(ir, step, IR::U32{ir.ISub(nearest, ir.Imm32(1))}, nearest);
}

void LowerMul(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::FpControl control{inst.Flags<IR::FpControl>()};
    const bool is_flushing{IsFlushing(control)};
    const IR::U32 a{Flushed(ir, is_flushing, Bits(ir, inst.Arg(0)))};
    const IR::U32 b{Flushed(ir, is_flushing, Bits(ir, inst.Arg(1)))};
    const IR::U32 nearest{
        Bits(ir, ir.FPMul(Float(ir, a), Float(ir, b), NearestControl(control)))};
    if (control.rounding == IR::FpRounding::RZ && control.fmz_mode == IR::FmzMode::FTZ) {
        const IR::U32 directed{TruncateFlushedProduct(ir, a, b, nearest)};
        Replace(ir, inst, is_flushing, nearest, directed, AllFinite(ir, {a, b}));
        return;
    }
    // The product of two floats has 48 bits: exact in double precision.
    const IR::F64 product{ir.FPMul(Wide(ir, a), Wide(ir, b), EXACT_CONTROL)};
    const IR::F64 residual{Difference(ir, product, Wide(ir, nearest))};
    const IR::U32 directed{Directed(ir, nearest, residual, control.rounding)};
    Replace(ir, inst, is_flushing, nearest, directed, AllFinite(ir, {a, b}));
}

void LowerFma(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::FpControl control{inst.Flags<IR::FpControl>()};
    const bool is_flushing{IsFlushing(control)};
    const IR::U32 a{Flushed(ir, is_flushing, Bits(ir, inst.Arg(0)))};
    const IR::U32 b{Flushed(ir, is_flushing, Bits(ir, inst.Arg(1)))};
    const IR::U32 addend{Flushed(ir, is_flushing, Bits(ir, inst.Arg(2)))};
    const IR::U32 nearest{Bits(ir, ir.FPFma(Float(ir, a), Float(ir, b), Float(ir, addend),
                                            NearestControl(control)))};
    const IR::F64 product{ir.FPMul(Wide(ir, a), Wide(ir, b), EXACT_CONTROL)};
    const auto [sum, error]{TwoSum(ir, product, Wide(ir, addend))};
    const IR::F64 residual{Residual(ir, nearest, sum, error)};
    const IR::U32 directed{Directed(ir, nearest, residual, control.rounding)};
    const IR::U1 product_is_zero{ir.FPEqual(product, ir.Imm64(0.0), EXACT_CONTROL)};
    const IR::U32 product_sign{ir.BitwiseAnd(ir.BitwiseXor(a, b), ir.Imm32(SIGN_BIT))};
    const IR::U1 product_is_positive_zero{
        ir.LogicalAnd(product_is_zero, ir.IEqual(product_sign, ir.Imm32(0)))};
    const IR::U1 both_are_positive_zero{
        ir.LogicalAnd(product_is_positive_zero, IsPositiveZero(ir, addend))};
    const IR::U32 signed_zero{WithZeroSignOfSum(ir, directed, nearest, residual,
                                                both_are_positive_zero, control.rounding)};
    Replace(ir, inst, is_flushing, nearest, signed_zero, AllFinite(ir, {a, b, addend}));
}

void Lower(IR::Block& block, IR::Inst& inst) {
    const IR::Opcode opcode{inst.GetOpcode()};
    if (opcode != IR::Opcode::FPAdd32 && opcode != IR::Opcode::FPMul32 &&
        opcode != IR::Opcode::FPFma32) {
        return;
    }
    if (!IsDirected(inst.Flags<IR::FpControl>().rounding)) {
        return;
    }
    switch (opcode) {
    case IR::Opcode::FPAdd32:
        return LowerAdd(block, inst);
    case IR::Opcode::FPMul32:
        return LowerMul(block, inst);
    default:
        return LowerFma(block, inst);
    }
}

/// NXN1X_FP_DIRECTED=0 leaves directed rounding to the backend, which rounds to nearest.
bool IsEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("NXN1X_FP_DIRECTED");
        return !(value && *value == '0');
    }();
    return enabled;
}
} // Anonymous namespace

void LowerDirectedRounding(IR::Program& program) {
    if (!IsEnabled()) {
        return;
    }
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            Lower(*block, inst);
        }
    }
}

} // namespace Shader::Optimization
