// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Matrix instructions: HMMA, IMMA, MOVM and LDSM. Each lane holds a share of a matrix that the
// whole warp holds, so all of them read other lanes; the semantics analysis has to keep them in
// programs whose lanes run together. MOVM and LDSM compute what the existing path's words compute,
// through the shuffles and shared loads lower_to_maxwell.h expands them into. HMMA computes what a
// device's recorded results show, which the existing path's matrix operation rounds differently
// (see Hmma). Where a field sits was read back from nvdisasm.

#include <array>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// The clamp of a shuffle that may read any lane of the warp.
constexpr u32 LAST_LANE = 31;
/// Lanes that hold one 8x8 matrix of LDSM: one row address each.
constexpr u32 LANES_PER_MATRIX = 8;
/// LDSM count field (72-73): one, two or four matrices; 3 is INVALID3 to nvdisasm.
constexpr u32 LDSM_INVALID_COUNT = 3;

/// HMMA.F16 rounds after every eight products of the depth.
constexpr u32 HMMA_GROUP_DEPTH = 8;
/// The terms of one rounded sum: the accumulator and a group of products.
constexpr u32 HMMA_GROUP_TERMS = HMMA_GROUP_DEPTH + 1;
/// The k pairs of a group: lane 4g + p holds pair p of row g of A, lane 4n + p that of column n
/// of B.
constexpr u32 HMMA_GROUP_PAIRS = 4;
/// Each lane's results: rows g and g + 8, columns 2t and 2t + 1, at row * 2 + column.
constexpr u32 HMMA_LANE_RESULTS = 4;
/// Lane bits of g times four, and of t.
constexpr u32 HMMA_ROW_LANE_BITS = 28;
constexpr u32 HMMA_COLUMN_LANE_BITS = 3;

/// A term of a group's sum is a window of at most 26 bits times 2^(exponent - 54). A product's
/// window is the product of the two significands moved up 4 bits, its exponent the sum of their
/// biased exponents; the accumulator's window is its significand moved up 15 bits at its biased
/// exponent plus 14. Either way bit 25 of the window is the highest bit the term can have.
constexpr u32 PRODUCT_WINDOW_SHIFT = 4;
constexpr u32 ACCUMULATOR_WINDOW_SHIFT = 15;
constexpr u32 ACCUMULATOR_EXPONENT_OFFSET = 14;
/// The exponent of a zero half: no term holding one comes near the alignment.
constexpr u32 ZERO_EXPONENT = static_cast<u32>(-64);
/// The lowest exponent a nonzero term has; keeps the rounding's shifts in range when all are zero.
constexpr u32 LOWEST_TOP_EXPONENT = 2;
/// A shift that clears any window; SPIR-V leaves shifts of 32 and more undefined.
constexpr u32 WIDEST_SHIFT = 31;

/// A half's fraction bits, sign bit and magnitude bits; its infinity and canonical NaN.
constexpr u32 HALF_FRACTION_BITS = 10;
constexpr u32 HALF_FRACTION_MASK = 0x3ff;
constexpr u32 HALF_SIGN_SHIFT = 15;
constexpr u32 HALF_SIGN_BIT = 0x8000;
constexpr u32 HALF_MAGNITUDE_MASK = 0x7fff;
constexpr u32 HALF_INFINITY = 0x7c00;
constexpr u32 HALF_NEGATIVE_INFINITY = 0xfc00;
constexpr u32 CANONICAL_HALF_NAN = 0x7fff;
/// With a sum's lowest bit at 2^(top - 54): a half keeps no bit below 2^-24, the bit 30 - top of
/// the sum, and the exponent field of a normal half whose highest bit is `lead` is
/// lead + top - 40.
constexpr u32 SUBNORMAL_CUT_BASE = 30;
constexpr u32 EXPONENT_FIELD_BASE = 40;

/// What a half or a term is besides finite and nonzero; a negative term's kinds sit 4 bits up.
constexpr u32 KIND_ZERO = 1;
constexpr u32 KIND_INFINITY = 2;
constexpr u32 KIND_NAN = 4;
constexpr u32 NEGATIVE_KIND_SHIFT = 4;

/// `value` as lane `lane` holds it, read as the existing path's SHFL.IDX with clamp 31 reads it.
IR::U32 FromLane(IR::IREmitter& ir, const IR::U32& value, const IR::U32& lane) {
    return ir.ShuffleIndex(value, lane, ir.Imm32(LAST_LANE), ir.Imm32(0));
}

/// Whether `count` registers from `first` all lie below the zero register.
bool FitsBelowZeroRegister(u32 first, u32 count) {
    return first + count <= RZ;
}

/// nvdisasm reads no field of these forms in bits 92-104 and 126-127 and bit 91 makes another
/// form; the existing path requires them clear.
void RequireHighBitsClear(Context& c) {
    c.RequireClear(91, 14, "encoding bits above the modifiers");
    c.RequireClear(126, 2, "bits above the scheduling fields");
}

/// The HMMA modifiers nvdisasm names, besides the shape (75): each is a form the existing path
/// refuses and no IR operation computes.
void RequireHmmaFields(Context& c) {
    if (c.Bit(63) || c.Bit(72)) {
        c.Refuse("HMMA with a negated operand");
    }
    if (c.Bit(73)) {
        c.Refuse("sparse HMMA");
    }
    if (c.Bit(76)) {
        c.Refuse("HMMA with an f32 accumulator");
    }
    if (c.Bit(78)) {
        c.Refuse("HMMA shape other than 1688 and 16816");
    }
    if (c.Bit(82) || c.Bit(83)) {
        c.Refuse("HMMA of bf16 or tf32 inputs");
    }
    if (c.Bits(87, 4) != 0) {
        c.Refuse("HMMA with a uniform predicate operand");
    }
    c.RequireClear(40, 23, "bits beside HMMA's B register");
    c.RequireOnly(Modifier(75));
    RequireHighBitsClear(c);
}

/// One half of a fragment: its significand with the hidden bit, its biased exponent (1 for a
/// subnormal, ZERO_EXPONENT for a zero), its sign as a mask and its kinds.
struct HalfValue {
    IR::U32 significand;
    IR::U32 exponent;
    IR::U32 sign;
    IR::U32 kinds;
};

/// A term of a group's sum: its window, exponent, sign mask and kinds.
struct SumTerm {
    IR::U32 window;
    IR::U32 exponent;
    IR::U32 sign;
    IR::U32 kinds;
};

/// The terms summed: the sum in two's complement, the exponent they were aligned to, every
/// window or-ed (zero when every term is zero) and the kinds of every term.
struct AlignedSum {
    IR::U32 sum;
    IR::U32 top;
    IR::U32 windows;
    IR::U32 kinds;
};

/// The registers of an HMMA: A by row half and group, B by group, C by row.
struct HmmaFragments {
    std::array<IR::U32, 4> a;
    std::array<IR::U32, 2> b;
    std::array<IR::U32, 2> c;
};

/// The kinds of a half from its magnitude bits.
IR::U32 HalfKinds(IR::IREmitter& ir, const IR::U32& magnitude, const IR::U1& is_zero) {
    const IR::U32 none{ir.Imm32(0)};
    const IR::U1 is_nan{ir.IGreaterThan(magnitude, ir.Imm32(HALF_INFINITY), false)};
    const IR::U1 is_special{ir.IGreaterThanEqual(magnitude, ir.Imm32(HALF_INFINITY), false)};
    const IR::U32 special{ir.Select(is_nan, ir.Imm32(KIND_NAN), ir.Imm32(KIND_INFINITY))};
    const IR::U32 finite{ir.Select(is_zero, ir.Imm32(KIND_ZERO), none)};
    return IR::U32{ir.Select(is_special, special, finite)};
}

/// Half `half` of `word`, the low one first.
HalfValue DecodeHalf(IR::IREmitter& ir, const IR::U32& word, u32 half) {
    const IR::U32 bits{ir.BitFieldExtract(word, ir.Imm32(half * 16), ir.Imm32(16))};
    const IR::U32 field{ir.BitFieldExtract(bits, ir.Imm32(HALF_FRACTION_BITS), ir.Imm32(5))};
    const IR::U32 magnitude{ir.BitwiseAnd(bits, ir.Imm32(HALF_MAGNITUDE_MASK))};
    const IR::U1 is_zero{ir.IEqual(magnitude, ir.Imm32(0))};
    const IR::U32 hidden{
        ir.ShiftLeftLogical(ir.UMin(field, ir.Imm32(1)), ir.Imm32(HALF_FRACTION_BITS))};
    const IR::U32 exponent{
        ir.Select(is_zero, ir.Imm32(ZERO_EXPONENT), ir.UMax(field, ir.Imm32(1)))};
    return HalfValue{
        .significand = ir.BitwiseOr(ir.BitwiseAnd(bits, ir.Imm32(HALF_FRACTION_MASK)), hidden),
        .exponent = exponent,
        .sign = ir.BitFieldExtract(bits, ir.Imm32(HALF_SIGN_SHIFT), ir.Imm32(1), true),
        .kinds = HalfKinds(ir, magnitude, is_zero),
    };
}

/// The exact product of two halves; zero times infinity is a NaN.
SumTerm ProductTerm(IR::IREmitter& ir, const HalfValue& a, const HalfValue& b) {
    const IR::U32 product{ir.IMul(a.significand, b.significand)};
    const IR::U32 kinds{ir.BitwiseOr(a.kinds, b.kinds)};
    const IR::U1 is_zero_times_infinity{ir.IEqual(kinds, ir.Imm32(KIND_ZERO | KIND_INFINITY))};
    return SumTerm{
        .window = ir.ShiftLeftLogical(product, ir.Imm32(PRODUCT_WINDOW_SHIFT)),
        .exponent = ir.IAdd(a.exponent, b.exponent),
        .sign = ir.BitwiseXor(a.sign, b.sign),
        .kinds = IR::U32{ir.Select(is_zero_times_infinity, ir.Imm32(KIND_NAN), kinds)},
    };
}

SumTerm AccumulatorTerm(IR::IREmitter& ir, const HalfValue& value) {
    return SumTerm{
        .window = ir.ShiftLeftLogical(value.significand, ir.Imm32(ACCUMULATOR_WINDOW_SHIFT)),
        .exponent = ir.IAdd(value.exponent, ir.Imm32(ACCUMULATOR_EXPONENT_OFFSET)),
        .sign = value.sign,
        .kinds = value.kinds,
    };
}

/// The terms aligned to the highest exponent among them, each magnitude cut below bit 0 of that
/// alignment (toward zero), and summed: below 2^30 in magnitude, so the sum is exact.
AlignedSum AlignTerms(IR::IREmitter& ir, const std::array<SumTerm, HMMA_GROUP_TERMS>& terms) {
    IR::U32 top{ir.Imm32(LOWEST_TOP_EXPONENT)};
    for (const SumTerm& term : terms) {
        top = ir.SMax(top, term.exponent);
    }
    AlignedSum result{ir.Imm32(0), top, ir.Imm32(0), ir.Imm32(0)};
    for (const SumTerm& term : terms) {
        const IR::U32 distance{ir.UMin(ir.ISub(top, term.exponent), ir.Imm32(WIDEST_SHIFT))};
        const IR::U32 magnitude{ir.ShiftRightLogical(term.window, distance)};
        const IR::U32 value{ir.ISub(ir.BitwiseXor(magnitude, term.sign), term.sign)};
        const IR::U32 kind_shift{ir.BitwiseAnd(term.sign, ir.Imm32(NEGATIVE_KIND_SHIFT))};
        result.sum = ir.IAdd(result.sum, value);
        result.windows = ir.BitwiseOr(result.windows, term.window);
        result.kinds = ir.BitwiseOr(result.kinds, ir.ShiftLeftLogical(term.kinds, kind_shift));
    }
    return result;
}

/// `sum` times 2^(top - 54) rounded to the nearest half, ties to even; past the largest finite
/// half it is an infinity. The caller replaces what a zero sum gives.
IR::U32 RoundToHalf(IR::IREmitter& ir, const IR::U32& sum, const IR::U32& top) {
    const IR::U32 negative{ir.ShiftRightLogical(sum, ir.Imm32(31))};
    const IR::U32 sign_mask{ir.INeg(negative)};
    const IR::U32 magnitude{ir.ISub(ir.BitwiseXor(sum, sign_mask), sign_mask)};
    const IR::U32 lead{ir.FindUMsb(magnitude)};
    // The bits below the cut go: those under eleven significant bits, or under 2^-24.
    const IR::U32 cut{ir.SMax(ir.ISub(lead, ir.Imm32(HALF_FRACTION_BITS)),
                              ir.ISub(ir.Imm32(SUBNORMAL_CUT_BASE), top))};
    const IR::U32 right{ir.SMax(cut, ir.Imm32(0))};
    const IR::U32 left{ir.SMax(ir.INeg(cut), ir.Imm32(0))};
    // One bit more below the cut keeps the halfway point whole when nothing is cut.
    const IR::U32 doubled{ir.ShiftLeftLogical(magnitude, ir.Imm32(1))};
    const IR::U32 kept{ir.ShiftRightLogical(doubled, ir.IAdd(right, ir.Imm32(1)))};
    const IR::U32 below_mask{ir.ISub(ir.ShiftLeftLogical(ir.Imm32(2), right), ir.Imm32(1))};
    const IR::U32 below{ir.BitwiseAnd(doubled, below_mask)};
    const IR::U32 halfway{ir.ShiftLeftLogical(ir.Imm32(1), right)};
    const IR::U32 odd{ir.BitwiseAnd(kept, ir.Imm32(1))};
    const IR::U1 rounds_up{ir.IGreaterThan(ir.IAdd(below, odd), halfway, false)};
    const IR::U32 increment{ir.Select(rounds_up, ir.Imm32(1), ir.Imm32(0))};
    const IR::U32 significand{ir.ShiftLeftLogical(ir.IAdd(kept, increment), left)};
    // The hidden bit, or a carry out of the significand, adds to the exponent field.
    const IR::U32 field{
        ir.SMax(ir.ISub(ir.IAdd(lead, top), ir.Imm32(EXPONENT_FIELD_BASE)), ir.Imm32(0))};
    const IR::U32 bits{
        ir.IAdd(ir.ShiftLeftLogical(field, ir.Imm32(HALF_FRACTION_BITS)), significand)};
    const IR::U32 finite{ir.UMin(bits, ir.Imm32(HALF_INFINITY))};
    return ir.BitwiseOr(finite, ir.ShiftLeftLogical(negative, ir.Imm32(HALF_SIGN_SHIFT)));
}

/// An infinity or NaN among the terms decides the result as an IEEE sum does; a NaN is the
/// canonical one.
IR::U32 SpecialResult(IR::IREmitter& ir, const IR::U32& kinds, const IR::U32& finite) {
    constexpr u32 NEGATIVE_INFINITY_KIND{KIND_INFINITY << NEGATIVE_KIND_SHIFT};
    constexpr u32 INFINITY_KINDS{KIND_INFINITY | NEGATIVE_INFINITY_KIND};
    constexpr u32 NAN_KINDS{KIND_NAN | KIND_NAN << NEGATIVE_KIND_SHIFT};
    const IR::U32 infinities{ir.BitwiseAnd(kinds, ir.Imm32(INFINITY_KINDS))};
    const IR::U1 has_nan{ir.INotEqual(ir.BitwiseAnd(kinds, ir.Imm32(NAN_KINDS)), ir.Imm32(0))};
    const IR::U1 is_nan{ir.LogicalOr(has_nan, ir.IEqual(infinities, ir.Imm32(INFINITY_KINDS)))};
    const IR::U1 is_positive{ir.IEqual(infinities, ir.Imm32(KIND_INFINITY))};
    const IR::U1 is_negative{ir.IEqual(infinities, ir.Imm32(NEGATIVE_INFINITY_KIND))};
    IR::U32 result{ir.Select(is_negative, ir.Imm32(HALF_NEGATIVE_INFINITY), finite)};
    result = IR::U32{ir.Select(is_positive, ir.Imm32(HALF_INFINITY), result)};
    return IR::U32{ir.Select(is_nan, ir.Imm32(CANONICAL_HALF_NAN), result)};
}

/// One group's half. An exact zero is negative only when every term is a negative zero, as in an
/// IEEE sum.
IR::U32 GroupResult(IR::IREmitter& ir, const std::array<SumTerm, HMMA_GROUP_TERMS>& terms) {
    constexpr u32 ZERO_KINDS{KIND_ZERO | KIND_ZERO << NEGATIVE_KIND_SHIFT};
    constexpr u32 NEGATIVE_ZERO_KIND{KIND_ZERO << NEGATIVE_KIND_SHIFT};
    const AlignedSum aligned{AlignTerms(ir, terms)};
    const IR::U32 rounded{RoundToHalf(ir, aligned.sum, aligned.top)};
    const IR::U32 zero_kinds{ir.BitwiseAnd(aligned.kinds, ir.Imm32(ZERO_KINDS))};
    const IR::U1 has_no_value{ir.IEqual(aligned.windows, ir.Imm32(0))};
    const IR::U1 has_negative_zeros_only{ir.IEqual(zero_kinds, ir.Imm32(NEGATIVE_ZERO_KIND))};
    const IR::U1 is_negative_zero{ir.LogicalAnd(has_no_value, has_negative_zeros_only)};
    const IR::U32 zero{ir.Select(is_negative_zero, ir.Imm32(HALF_SIGN_BIT), ir.Imm32(0))};
    const IR::U32 finite{ir.Select(ir.IEqual(aligned.sum, ir.Imm32(0)), zero, rounded)};
    return SpecialResult(ir, aligned.kinds, finite);
}

/// Group `group` of the depth for the lane's four results, each added to its accumulator.
/// `row_lanes` is 4g, `column_lanes` 8t.
std::array<IR::U32, HMMA_LANE_RESULTS> HmmaGroup(
    IR::IREmitter& ir, const HmmaFragments& fragments, u32 group, const IR::U32& row_lanes,
    const IR::U32& column_lanes, const std::array<HalfValue, HMMA_LANE_RESULTS>& accumulators) {
    std::array<std::array<SumTerm, HMMA_GROUP_TERMS>, HMMA_LANE_RESULTS> terms;
    for (u32 result = 0; result < HMMA_LANE_RESULTS; ++result) {
        terms[result][0] = AccumulatorTerm(ir, accumulators[result]);
    }
    for (u32 pair = 0; pair < HMMA_GROUP_PAIRS; ++pair) {
        const IR::U32 a_lane{ir.IAdd(row_lanes, ir.Imm32(pair))};
        std::array<IR::U32, 2> a_words;
        std::array<IR::U32, 2> b_words;
        for (u32 index = 0; index < 2; ++index) {
            const IR::U32 b_lane{ir.IAdd(column_lanes, ir.Imm32(index * 4 + pair))};
            a_words[index] = FromLane(ir, fragments.a[index + group * 2], a_lane);
            b_words[index] = FromLane(ir, fragments.b[group], b_lane);
        }
        for (u32 half = 0; half < 2; ++half) {
            const std::array<HalfValue, 2> rows{DecodeHalf(ir, a_words[0], half),
                                                DecodeHalf(ir, a_words[1], half)};
            const std::array<HalfValue, 2> columns{DecodeHalf(ir, b_words[0], half),
                                                   DecodeHalf(ir, b_words[1], half)};
            for (u32 result = 0; result < HMMA_LANE_RESULTS; ++result) {
                const SumTerm product{ProductTerm(ir, rows[result / 2], columns[result % 2])};
                terms[result][1 + pair * 2 + half] = product;
            }
        }
    }
    std::array<IR::U32, HMMA_LANE_RESULTS> results;
    for (u32 result = 0; result < HMMA_LANE_RESULTS; ++result) {
        results[result] = GroupResult(ir, terms[result]);
    }
    return results;
}

/// D = A * B + C on the fragments, two halves of the lane's results to a word.
std::array<IR::U32, 2> HmmaResults(IR::IREmitter& ir, const HmmaFragments& fragments, u32 depth) {
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 row_lanes{ir.BitwiseAnd(lane, ir.Imm32(HMMA_ROW_LANE_BITS))};
    const IR::U32 column_lanes{
        ir.ShiftLeftLogical(ir.BitwiseAnd(lane, ir.Imm32(HMMA_COLUMN_LANE_BITS)), ir.Imm32(3))};
    std::array<HalfValue, HMMA_LANE_RESULTS> accumulators;
    for (u32 result = 0; result < HMMA_LANE_RESULTS; ++result) {
        accumulators[result] = DecodeHalf(ir, fragments.c[result / 2], result % 2);
    }
    std::array<IR::U32, HMMA_LANE_RESULTS> results;
    for (u32 group = 0; group < depth / HMMA_GROUP_DEPTH; ++group) {
        if (group != 0) {
            // The second group adds to the first group's rounded halves.
            for (u32 result = 0; result < HMMA_LANE_RESULTS; ++result) {
                accumulators[result] = DecodeHalf(ir, results[result], 0);
            }
        }
        results = HmmaGroup(ir, fragments, group, row_lanes, column_lanes, accumulators);
    }
    std::array<IR::U32, 2> words;
    for (u32 row = 0; row < 2; ++row) {
        const IR::U32 high{ir.ShiftLeftLogical(results[row * 2 + 1], ir.Imm32(16))};
        words[row] = ir.BitwiseOr(results[row * 2], high);
    }
    return words;
}

/// HMMA.1688.F16 and HMMA.16816.F16 (bit 75): D = A * B + C on f16 fragments. A is four registers
/// (two for 1688), B two (one), C and D two; C may be RZ. The device sums each group of eight
/// exact products with the accumulator at once: every term is aligned to the highest exponent
/// among them (a product's counted at its 2^1 place, where two significands can reach), only the
/// 26 bits from that place down are kept of each, cut toward zero, and the sum is rounded to the
/// nearest half, ties to even. .16816 does so for k 0-7, then for k 8-15 on the first half. The
/// existing path's matrix operation rounds a running f32 sum instead, and a cooperative matrix
/// rounds .16816 once; the recorded results tell these apart. Integer operations keep every step
/// exact on any host. Zeros, infinities and NaNs, which the recorded results do not hold, follow
/// IEEE sums.
void Hmma(Context& c) {
    RequireHmmaFields(c);
    const bool is_long{c.Bit(75)};
    const u32 depth{is_long ? 16U : 8U};
    const u32 a_count{depth / 4};
    const u32 b_count{depth / 8};
    const u32 dest{c.Bits(16, 8)};
    const u32 a{c.Bits(24, 8)};
    const u32 b{c.Bits(32, 8)};
    const u32 accumulator{c.Bits(64, 8)};
    const bool has_accumulator{accumulator != RZ};
    if (dest % 2 != 0 || !FitsBelowZeroRegister(dest, 2)) {
        c.Refuse("HMMA result outside an even register pair");
    }
    if (a % a_count != 0 || !FitsBelowZeroRegister(a, a_count)) {
        c.Refuse("HMMA A fragment outside an aligned register group");
    }
    if (b % b_count != 0 || !FitsBelowZeroRegister(b, b_count)) {
        c.Refuse("HMMA B fragment outside an aligned register group");
    }
    if (has_accumulator && (accumulator % 2 != 0 || !FitsBelowZeroRegister(accumulator, 2))) {
        c.Refuse("HMMA C fragment outside an even register pair");
    }
    if (c.IsRefused()) {
        return;
    }
    HmmaFragments fragments;
    for (u32 index = 0; index < a_count; ++index) {
        fragments.a[index] = c.R(a + index);
    }
    for (u32 index = 0; index < b_count; ++index) {
        fragments.b[index] = c.R(b + index);
    }
    for (u32 index = 0; index < 2; ++index) {
        // RZ reads as a zero pair.
        fragments.c[index] = has_accumulator ? c.R(accumulator + index) : c.ir.Imm32(0);
    }
    const std::array<IR::U32, 2> words{HmmaResults(c.ir, fragments, depth)};
    c.SetR(dest, words[0]);
    c.SetR(dest + 1, words[1]);
}

/// MOVM.16.MT88: the 8x8 16-bit matrix the warp holds, one row pair per four lanes, transposed.
/// Lane t holds row t/4, columns 2(t%4) and 2(t%4)+1, so its low half comes from lane
/// 8(t%4) + t/8, its high half from four lanes on, each at half (t/4)%2.
void Movm(Context& c) {
    const u32 dest{c.Bits(16, 8)};
    const u32 source{c.Bits(24, 8)};
    // nvdisasm names other shapes on 78-79; the existing path takes no field besides Rd and Ra.
    c.RequireClear(32, 32, "fields beside MOVM's source");
    c.RequireClear(64, 8, "register field of MOVM");
    c.RequireOnly(0);
    RequireHighBitsClear(c);
    if (dest == RZ || source == RZ) {
        c.Refuse("MOVM with the zero register");
    }
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U32 value{c.R(source)};
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 column_pair{ir.BitwiseAnd(lane, ir.Imm32(3))};
    const IR::U32 row_lanes{ir.ShiftLeftLogical(column_pair, ir.Imm32(3))};
    const IR::U32 low_lane{ir.IAdd(row_lanes, ir.ShiftRightLogical(lane, ir.Imm32(3)))};
    const IR::U32 high_lane{ir.IAdd(low_lane, ir.Imm32(4))};
    const IR::U32 half_select{ir.BitwiseAnd(ir.ShiftRightLogical(lane, ir.Imm32(2)), ir.Imm32(1))};
    const IR::U32 shift{ir.ShiftLeftLogical(half_select, ir.Imm32(4))};
    const IR::U32 low_word{ir.ShiftRightLogical(FromLane(ir, value, low_lane), shift)};
    const IR::U32 low{ir.BitwiseAnd(low_word, ir.Imm32(0xffff))};
    const IR::U32 high{ir.ShiftRightLogical(FromLane(ir, value, high_lane), shift)};
    c.SetR(dest, ir.IAdd(ir.ShiftLeftLogical(high, ir.Imm32(16)), low));
}

/// A shared load as the Maxwell LDS the existing path emits reads it: register plus offset.
IR::U32 SharedLoad(IR::IREmitter& ir, int bit_size, const IR::U32& address, s32 offset) {
    const IR::U32 byte_address{ir.IAdd(address, ir.Imm32(offset))};
    return IR::U32{ir.LoadShared(bit_size, false, byte_address)};
}

/// LDSM.16.M88: lanes 8m to 8m+7 give the row addresses of matrix m; lane t receives the 32 bits
/// at row t/4, byte 4(t%4) of each matrix, in Rd+m.
void LoadMatrixRows(Context& c, const IR::U32& address, u32 dest, u32 count, s32 offset) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 row{ir.ShiftRightLogical(lane, ir.Imm32(2))};
    const IR::U32 column_bytes{ir.ShiftLeftLogical(ir.BitwiseAnd(lane, ir.Imm32(3)), ir.Imm32(2))};
    std::array<IR::U32, 4> values;
    for (u32 matrix = 0; matrix < count; ++matrix) {
        IR::U32 source_lane{row};
        if (matrix != 0) {
            source_lane = ir.IAdd(row, ir.Imm32(matrix * LANES_PER_MATRIX));
        }
        const IR::U32 row_address{ir.IAdd(FromLane(ir, address, source_lane), column_bytes)};
        values[matrix] = SharedLoad(ir, 32, row_address, offset);
    }
    for (u32 matrix = 0; matrix < count; ++matrix) {
        c.SetR(dest + matrix, values[matrix]);
    }
}

/// LDSM.16.MT88: the same matrices transposed. Lane t receives rows 2(t%4) and 2(t%4)+1 at
/// column t/4, 16 bits each, the first in the low half.
void LoadMatrixColumns(Context& c, const IR::U32& address, u32 dest, u32 count, s32 offset) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 first_row{ir.ShiftLeftLogical(ir.BitwiseAnd(lane, ir.Imm32(3)), ir.Imm32(1))};
    const IR::U32 column_bytes{
        ir.ShiftLeftLogical(ir.ShiftRightLogical(lane, ir.Imm32(2)), ir.Imm32(1))};
    std::array<IR::U32, 4> values;
    for (u32 matrix = 0; matrix < count; ++matrix) {
        std::array<IR::U32, 2> halves;
        for (u32 half = 0; half < 2; ++half) {
            const u32 lane_offset{matrix * LANES_PER_MATRIX + half};
            const IR::U32 source_lane{ir.IAdd(first_row, ir.Imm32(lane_offset))};
            const IR::U32 row_address{ir.IAdd(FromLane(ir, address, source_lane), column_bytes)};
            halves[half] = SharedLoad(ir, 16, row_address, offset);
        }
        values[matrix] = ir.IAdd(ir.ShiftLeftLogical(halves[1], ir.Imm32(16)), halves[0]);
    }
    for (u32 matrix = 0; matrix < count; ++matrix) {
        c.SetR(dest + matrix, values[matrix]);
    }
}

/// LDSM fields: the count (72-73), .MT88 (78), the uniform register added to the address (91,
/// UR at 32) and the signed 24-bit offset (40-63).
void Ldsm(Context& c) {
    const u32 count_code{c.Bits(72, 2)};
    const bool is_uniform_offset{c.Bit(91)};
    const u32 dest{c.Bits(16, 8)};
    if (count_code == LDSM_INVALID_COUNT) {
        c.Refuse("LDSM count 3");
    }
    const u32 count{1U << count_code};
    if (is_uniform_offset) {
        c.RequireClear(38, 2, "uniform register field above 63");
    } else {
        c.RequireClear(32, 8, "uniform register field without bit 91");
    }
    c.RequireClear(64, 8, "register field of LDSM");
    // 79 names other shapes, 75-77 forms nvdisasm prints no name for.
    c.RequireOnly(Modifier(72, 2) | Modifier(78));
    c.RequireClear(92, 13, "encoding bits above the modifiers");
    c.RequireClear(126, 2, "bits above the scheduling fields");
    if (dest % count != 0 || !FitsBelowZeroRegister(dest, count)) {
        c.Refuse("LDSM result outside an aligned register group");
    }
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const s32 offset{static_cast<s32>(c.Bits(40, 24) << 8) >> 8};
    IR::U32 address{c.R(c.Bits(24, 8))};
    if (is_uniform_offset) {
        address = ir.IAdd(address, c.UR(c.Bits(32, 6)));
    }
    if (c.Bit(78)) {
        LoadMatrixColumns(c, address, dest, count, offset);
    } else {
        LoadMatrixRows(c, address, dest, count, offset);
    }
}

} // Anonymous namespace

bool EmitTensor(Context& c) {
    switch (c.Opcode()) {
    case 0x23c:
        Hmma(c);
        return true;
    case 0x237:
        // The integer matrix product has no IR operation, and the existing path has no case.
        c.Refuse("IMMA");
        return true;
    case 0x23a:
        Movm(c);
        return true;
    case 0x83b:
        Ldsm(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
