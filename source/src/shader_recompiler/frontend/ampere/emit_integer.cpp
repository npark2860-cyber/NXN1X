// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Integer and bit instructions, and their twins on the uniform datapath. Where a field sits was
// read back from a disassembler; what an instruction computes follows the constant folding of
// Mesa's NAK compiler, which is checked against the hardware, and is compared with results
// recorded on a device by the tests. Forms the existing path (lower_to_maxwell.h) refuses are
// marked unconfirmed: the PTX ISA gives their meaning, a device has not confirmed it yet.
//
// One file holds the whole family, uniform twins included, so it is longer than most: the twins
// share every emitter with their vector rows.

#include "shader_recompiler/re4_ui_shader.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <span>
#include <string_view>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

struct Wide {
    IR::U32 low;
    IR::U32 high;
};

/// Operand forms (bits 9-11 of the opcode), as a mask with bit n for form n.
constexpr u32 FormMask(std::initializer_list<u32> forms) {
    u32 mask{};
    for (const u32 form : forms) {
        mask |= 1U << form;
    }
    return mask;
}

/// Register, immediate, constant and uniform second operand: the forms the existing path lowers
/// for most vector rows.
constexpr u32 VECTOR_FORMS{FormMask({1, 4, 5, 6})};
/// Register and immediate second operand: the forms of most uniform rows.
constexpr u32 UNIFORM_FORMS{FormMask({1, 4})};

/// Bits no integer form gives a meaning; every corpus instruction has them clear.
constexpr u32 UNUSED_FIRST{92};
constexpr u32 UNUSED_COUNT{13};
constexpr u32 UNUSED_TOP{126};

IR::U32 Imm(Context& c, u32 value) {
    return c.ir.Imm32(value);
}

bool IsKnown(const IR::U32& value, u32 number) {
    return value.IsImmediate() && value.U32() == number;
}

u32 ZeroRegister(const Context& c) {
    return c.IsUniform() ? URZ : RZ;
}

bool HasForm(const Context& c, u32 forms) {
    return ((forms >> c.Form()) & 1) != 0;
}

/// A form the existing path refuses is emitted from its references only.
void MarkUnlessLegacy(Context& c, bool is_legacy, std::string_view what) {
    if (!is_legacy) {
        c.MarkUnconfirmed(what);
    }
}

/// No integer operation gives the magnitude bit beside an operand at 32 a meaning.
void RequireNoMagnitude(Context& c, Place place) {
    if (place == Place::Register32 || place == Place::Constant || place == Place::Uniform) {
        c.RequireClear(62, 1, "magnitude modifier on an integer operand");
    }
}

/// The sign bit beside an operand at 32; an immediate holds value bits there.
bool IsSignSet(const Context& c, Place place) {
    return place != Place::Immediate && place != Place::Register64 && c.Bit(63);
}

IR::U32 Or(Context& c, const IR::U32& a, const IR::U32& b) {
    if (IsKnown(a, 0)) {
        return b;
    }
    if (IsKnown(b, 0)) {
        return a;
    }
    return c.ir.BitwiseOr(a, b);
}

IR::U32 Add(Context& c, const IR::U32& a, const IR::U32& b) {
    if (IsKnown(a, 0)) {
        return b;
    }
    if (IsKnown(b, 0)) {
        return a;
    }
    return IR::U32{c.ir.IAdd(a, b)};
}

IR::U32 Negate(Context& c, const IR::U32& value) {
    if (value.IsImmediate()) {
        return Imm(c, 0U - value.U32());
    }
    return IR::U32{c.ir.INeg(value)};
}

IR::U32 AtMost(Context& c, const IR::U32& value, u32 limit) {
    if (value.IsImmediate()) {
        return Imm(c, std::min(value.U32(), limit));
    }
    return c.ir.UMin(value, Imm(c, limit));
}

IR::U32 Masked(Context& c, const IR::U32& value, u32 mask) {
    if (value.IsImmediate()) {
        return Imm(c, value.U32() & mask);
    }
    return c.ir.BitwiseAnd(value, Imm(c, mask));
}

IR::U32 Minus(Context& c, const IR::U32& a, const IR::U32& b) {
    if (a.IsImmediate() && b.IsImmediate()) {
        return Imm(c, a.U32() - b.U32());
    }
    return IR::U32{c.ir.ISub(a, b)};
}

IR::U32 OneIf(Context& c, const IR::U1& condition) {
    if (condition.IsImmediate()) {
        return Imm(c, condition.U1() ? 1U : 0U);
    }
    return IR::U32{c.ir.Select(condition, Imm(c, 1), Imm(c, 0))};
}

IR::U1 IsAtLeast32(Context& c, const IR::U32& amount) {
    return c.ir.IGreaterThanEqual(amount, Imm(c, 32), false);
}

/// A shift by 0 to 32 places; the host leaves a shift by 32 undefined.
IR::U32 ShiftLeft(Context& c, const IR::U32& value, const IR::U32& amount) {
    IR::IREmitter& ir{c.ir};
    if (amount.IsImmediate()) {
        if (amount.U32() == 0) {
            return value;
        }
        if (amount.U32() >= 32) {
            return Imm(c, 0);
        }
        return IR::U32{ir.ShiftLeftLogical(value, amount)};
    }
    const IR::U32 shifted{ir.ShiftLeftLogical(value, Masked(c, amount, 31))};
    return IR::U32{ir.Select(IsAtLeast32(c, amount), Imm(c, 0), shifted)};
}

IR::U32 ShiftRight(Context& c, const IR::U32& value, const IR::U32& amount, bool is_signed) {
    IR::IREmitter& ir{c.ir};
    if (is_signed) {
        // Thirty-one places already leave nothing but the sign.
        const IR::U32 places{AtMost(c, amount, 31)};
        return IsKnown(places, 0) ? value : IR::U32{ir.ShiftRightArithmetic(value, places)};
    }
    if (amount.IsImmediate()) {
        if (amount.U32() == 0) {
            return value;
        }
        if (amount.U32() >= 32) {
            return Imm(c, 0);
        }
        return IR::U32{ir.ShiftRightLogical(value, amount)};
    }
    const IR::U32 shifted{ir.ShiftRightLogical(value, Masked(c, amount, 31))};
    return IR::U32{ir.Select(IsAtLeast32(c, amount), Imm(c, 0), shifted)};
}

/// A 64-bit shift by 0 to 32 places.
Wide ShiftWideRight(Context& c, const Wide& value, const IR::U32& amount, bool is_signed) {
    const IR::U32 rest{Minus(c, Imm(c, 32), amount)};
    return Wide{
        Or(c, ShiftRight(c, value.low, amount, false), ShiftLeft(c, value.high, rest)),
        ShiftRight(c, value.high, amount, is_signed),
    };
}

Wide ShiftWideLeft(Context& c, const Wide& value, const IR::U32& amount) {
    const IR::U32 rest{Minus(c, Imm(c, 32), amount)};
    return Wide{
        ShiftLeft(c, value.low, amount),
        Or(c, ShiftLeft(c, value.high, amount), ShiftRight(c, value.low, rest, false)),
    };
}

IR::U32 CarryOf(Context& c, const IR::U32& sum, const IR::U32& addend) {
    return OneIf(c, c.ir.ILessThan(sum, addend, false));
}

/// The 64-bit sum and whether it carried out of the high word.
struct WideSum {
    Wide value;
    IR::U1 carry;
};

WideSum AddWide(Context& c, const Wide& a, const Wide& b) {
    IR::IREmitter& ir{c.ir};
    if (IsKnown(b.low, 0) && IsKnown(b.high, 0)) {
        return WideSum{a, ir.Imm1(false)};
    }
    const IR::U32 low{Add(c, a.low, b.low)};
    const IR::U32 partial{Add(c, a.high, b.high)};
    const IR::U32 high{Add(c, partial, CarryOf(c, low, a.low))};
    const IR::U1 carry{ir.LogicalOr(ir.ILessThan(partial, a.high, false),
                                    ir.ILessThan(high, partial, false))};
    return WideSum{Wide{low, high}, carry};
}

/// The 64-bit product of two words. The IR multiplies 32 bits into 32, so the high word is put
/// together from the four products of the 16-bit halves.
Wide MultiplyWide(Context& c, const IR::U32& a, const IR::U32& b, bool is_signed) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 sixteen{Imm(c, 16)};
    const IR::U32 a_low{Masked(c, a, 0xffff)};
    const IR::U32 a_high{ShiftRight(c, a, sixteen, false)};
    const IR::U32 b_low{Masked(c, b, 0xffff)};
    const IR::U32 b_high{ShiftRight(c, b, sixteen, false)};
    const IR::U32 low_low{ir.IMul(a_low, b_low)};
    const IR::U32 low_high{ir.IMul(a_low, b_high)};
    const IR::U32 high_low{ir.IMul(a_high, b_low)};
    const IR::U32 high_high{ir.IMul(a_high, b_high)};
    // At most 0xffff * 3: the sum of the three middle columns cannot wrap.
    const IR::U32 middle{Add(c, Add(c, ShiftRight(c, low_low, sixteen, false),
                                    Masked(c, low_high, 0xffff)),
                             Masked(c, high_low, 0xffff))};
    IR::U32 high{Add(c, Add(c, high_high, ShiftRight(c, low_high, sixteen, false)),
                     Add(c, ShiftRight(c, high_low, sixteen, false),
                         ShiftRight(c, middle, sixteen, false)))};
    if (is_signed) {
        // A negative factor counts for 2^32 less than its unsigned reading.
        const IR::U32 zero{Imm(c, 0)};
        const IR::U1 a_negative{ir.ILessThan(a, zero, true)};
        const IR::U1 b_negative{ir.ILessThan(b, zero, true)};
        high = Minus(c, high, IR::U32{ir.Select(a_negative, b, zero)});
        high = Minus(c, high, IR::U32{ir.Select(b_negative, a, zero)});
    }
    return Wide{ir.IMul(a, b), high};
}

/// A register pair from an even register, low word first; the zero register reads zero.
Wide RegisterPair(Context& c, u32 number) {
    if (number == ZeroRegister(c)) {
        return Wide{Imm(c, 0), Imm(c, 0)};
    }
    if (number % 2 != 0) {
        c.Refuse("register pair from an odd register");
    }
    return Wide{c.R(number), c.R(number + 1)};
}

void SetPair(Context& c, u32 number, const Wide& value) {
    if (number == ZeroRegister(c)) {
        return;
    }
    if (number % 2 != 0) {
        c.Refuse("register pair from an odd register");
        return;
    }
    c.SetR(number, value.low);
    c.SetR(number + 1, value.high);
}

/// The result of a table over predicates: bit (inputs[0] << n-1 | ... | inputs[n-1]) of
/// `table`, folded where an input is known or does not matter.
IR::U1 PredicateTable(Context& c, u32 table, std::span<const IR::U1> inputs) {
    IR::IREmitter& ir{c.ir};
    const u32 entries{1U << inputs.size()};
    const u32 all{entries == 32 ? 0xffffffffU : (1U << entries) - 1U};
    table &= all;
    if (table == 0) {
        return ir.Imm1(false);
    }
    if (table == all) {
        return ir.Imm1(true);
    }
    const u32 half{entries / 2};
    const u32 where_set{table >> half};
    const u32 where_clear{table & ((1U << half) - 1U)};
    const IR::U1& first{inputs.front()};
    const std::span<const IR::U1> rest{inputs.subspan(1)};
    if (first.IsImmediate()) {
        return PredicateTable(c, first.U1() ? where_set : where_clear, rest);
    }
    if (where_set == where_clear) {
        return PredicateTable(c, where_set, rest);
    }
    const IR::U1 if_set{PredicateTable(c, where_set, rest)};
    const IR::U1 if_clear{PredicateTable(c, where_clear, rest)};
    return IR::U1{ir.Select(first, if_set, if_clear)};
}

void Mov(Context& c) {
    if (!HasForm(c, VECTOR_FORMS)) {
        c.Refuse("MOV operand form");
        return;
    }
    if (c.Bits(72, 4) != 0xf) {
        c.Refuse("MOV with a partial byte mask");
    }
    c.RequireOnly(Modifier(72, 4));
    c.RequireClear(24, 8, "MOV field at 24");
    c.RequireClear(64, 8, "MOV field at 64");
    const Place source{c.Only()};
    c.RequirePlain(source);
    c.SetR(c.Bits(16, 8), c.At(source));
}

/// UMOV has no byte mask: all of 64-90 are clear.
void Umov(Context& c) {
    c.UseUniformBanks();
    if (c.Form() != 4 && c.Form() != 6) {
        c.Refuse("UMOV operand form");
        return;
    }
    c.RequireOnly(0);
    c.RequireClear(24, 8, "UMOV field at 24");
    c.RequireClear(64, 8, "UMOV field at 64");
    const Place source{c.Only()};
    c.RequirePlain(source);
    c.SetR(c.Bits(16, 8), c.At(source));
}

void Sel(Context& c) {
    if (!HasForm(c, c.IsUniform() ? UNIFORM_FORMS : VECTOR_FORMS)) {
        c.Refuse("SEL operand form");
        return;
    }
    c.RequireOnly(Modifier(87, 4));
    c.RequireClear(64, 8, "SEL field at 64");
    const Place second{c.SecondOfTwo()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const IR::U1 chooses_first{c.PredicateAt(87)};
    c.SetR(c.Bits(16, 8), IR::U32{c.ir.Select(chooses_first, a, b)});
    // The existing path reads UP0-UP6 only.
    MarkUnlessLegacy(c, !c.IsUniform() || c.Bits(87, 3) != PT, "USEL on UPT");
}

/// P2R and UP2UR: the predicates the mask names, as bits of the byte at bits 76-77, merged into
/// the register at 24 (move_predicate_to_register.cpp).
void PredicatesToRegister(Context& c) {
    if (c.Form() != 4) {
        c.Refuse("P2R operand form");
        return;
    }
    c.RequireOnly(Modifier(76, 2));
    c.RequireClear(64, 8, "P2R field at 64");
    const u32 mask{c.Immediate()};
    if (mask > 0x7f) {
        c.Refuse("P2R mask beyond the seven predicates");
        return;
    }
    if (c.IsUniform() && (c.Bits(24, 8) != URZ || c.Bits(76, 2) != 0)) {
        // No corpus instruction showed these fields to nvdisasm.
        c.Refuse("UP2UR with a merge register or a byte select");
        return;
    }
    IR::IREmitter& ir{c.ir};
    const u32 offset{c.Bits(76, 2) * 8};
    const IR::U32 merged{c.First()};
    IR::U32 inserted{Imm(c, 0)};
    for (u32 index = 0; index < 7; ++index) {
        if (((mask >> index) & 1) == 0) {
            continue;
        }
        const IR::U1 predicate{c.P(index, false)};
        const IR::U32 bit{ir.Select(predicate, Imm(c, 1U << (index + offset)), Imm(c, 0))};
        inserted = Or(c, inserted, bit);
    }
    const IR::U32 kept{Masked(c, merged, ~(mask << offset))};
    c.SetR(c.Bits(16, 8), Or(c, kept, inserted));
}

/// R2P: the predicates the mask names take the bits of the byte at bits 76-77
/// (move_register_to_predicate.cpp).
void RegisterToPredicates(Context& c) {
    if (c.Form() != 4) {
        c.Refuse("R2P operand form");
        return;
    }
    c.RequireOnly(Modifier(76, 2));
    c.RequireClear(16, 8, "R2P field at 16");
    c.RequireClear(64, 8, "R2P field at 64");
    const u32 mask{c.Immediate()};
    if (mask > 0x7f) {
        c.Refuse("R2P mask beyond the seven predicates");
        return;
    }
    const u32 offset{c.Bits(76, 2) * 8};
    const IR::U32 source{c.First()};
    for (u32 index = 0; index < 7; ++index) {
        if (((mask >> index) & 1) == 0) {
            continue;
        }
        const IR::U32 bit{Masked(c, source, 1U << (index + offset))};
        c.SetP(index, c.ir.INotEqual(bit, Imm(c, 0)));
    }
}

/// The existing path's UIADD3 (lower_to_maxwell.h, the uniform rewrite and case 0x210): .X
/// without carry results, carry results without negations, or a plain sum.
bool IsLegacyUniformAdd(const Context& c) {
    const bool is_register{c.Form() == 1};
    const bool negates_second{is_register && c.Bit(63)};
    const bool writes_carry{c.Bits(81, 6) != 0x3f};
    const bool third_is_zero{c.Bits(64, 8) == URZ};
    if (c.Bit(74)) {
        if (writes_carry || c.Bit(72) || c.Bit(75)) {
            return false;
        }
        return is_register ? !negates_second : third_is_zero && c.Bits(77, 4) == 0xf;
    }
    if (writes_carry) {
        if (c.Bit(72) || c.Bit(75) || negates_second) {
            return false;
        }
        if (is_register) {
            return c.Bits(81, 3) == PT || c.Bits(81, 3) != c.Bits(84, 3);
        }
        return third_is_zero && c.Bits(84, 3) == PT;
    }
    return !third_is_zero || !c.Bit(75);
}

/// The sum of up to three words and the carries out of it. A negated source counts as its
/// complement plus one, and each of those is an addend of its own for the carries.
void Iadd3(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!HasForm(c, c.IsUniform() ? UNIFORM_FORMS : VECTOR_FORMS)) {
        c.Refuse("IADD3 operand form");
        return;
    }
    c.RequireOnly(Modifier(72) | Modifier(74, 2) | Modifier(77, 14));
    const bool is_extended{c.Bit(74)};
    const Place second{c.SecondOfThree()};
    const Place third{c.ThirdOfThree()};
    RequireNoMagnitude(c, second);
    const std::array<IR::U32, 3> sources{c.First(), c.At(second), c.At(third)};
    const std::array<bool, 3> is_inverted{c.Bit(72), c.IsNegated(second), c.IsNegated(third)};
    boost::container::static_vector<IR::U32, 8> addends;
    for (size_t index = 0; index < sources.size(); ++index) {
        addends.push_back(is_inverted[index] ? ir.BitwiseNot(sources[index]) : sources[index]);
        if (is_inverted[index] && !is_extended) {
            addends.push_back(Imm(c, 1));
        }
    }
    if (is_extended) {
        // .X adds the carries of an earlier instruction and inverts in place of negating.
        for (const u32 bit : {87U, 77U}) {
            addends.push_back(OneIf(c, c.PredicateAt(bit)));
        }
    } else if (c.Bits(87, 4) != 0xf || c.Bits(77, 4) != 0xf) {
        c.Refuse("IADD3 carry source without .X");
    }
    const bool writes_carry{c.Bits(81, 3) != PT || c.Bits(84, 3) != PT};
    if (c.Bits(81, 3) != PT && c.Bits(81, 3) == c.Bits(84, 3)) {
        c.Refuse("IADD3 with both carries in one predicate");
    }
    IR::U32 sum{Imm(c, 0)};
    IR::U32 wraps{Imm(c, 0)};
    for (const IR::U32& addend : addends) {
        const IR::U32 next{Add(c, sum, addend)};
        if (writes_carry && !IsKnown(addend, 0)) {
            wraps = Add(c, wraps, CarryOf(c, next, addend));
        }
        sum = next;
    }
    c.SetR(c.Bits(16, 8), sum);
    if (writes_carry) {
        c.SetP(c.Bits(81, 3), ir.IGreaterThanEqual(wraps, Imm(c, 1), false));
        c.SetP(c.Bits(84, 3), ir.IGreaterThanEqual(wraps, Imm(c, 2), false));
    }
    if (c.IsUniform()) {
        MarkUnlessLegacy(c, IsLegacyUniformAdd(c), "UIADD3 form the existing path refuses");
    }
}

/// a shifted left by a constant, plus b; .HI takes the high word of the 64 bits c:a (or a
/// sign-extended, .SX32) shifted so. A carry out of the sum goes to bits 81-83 and .X adds the
/// carry at 87-90 (lower_to_maxwell.h, case 0x211).
void Lea(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!HasForm(c, c.IsUniform() ? UNIFORM_FORMS : VECTOR_FORMS)) {
        c.Refuse("LEA operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 9) | Modifier(81, 3) | Modifier(87, 4));
    if (c.Bit(72)) {
        c.Refuse("LEA with a negated shifted operand");
    }
    const bool is_high{c.Bit(80)};
    const bool is_extended{c.Bit(74)};
    const bool sign_extends{c.Bit(73)};
    const u32 carry_out{c.Bits(81, 3)};
    const u32 high_register{c.Bits(64, 8)};
    const u32 zero{ZeroRegister(c)};
    const Place second{c.SecondOfThree()};
    RequireNoMagnitude(c, second);
    const bool negates_second{IsSignSet(c, second)};
    if (!is_high && (is_extended || sign_extends || high_register != zero)) {
        c.Refuse("LEA.X, .SX32 or a high word without .HI");
    }
    if (is_high && sign_extends && high_register != zero) {
        c.Refuse("LEA.HI.SX32 with a high word");
    }
    if (!is_extended && c.Bits(87, 4) != 0xf) {
        c.Refuse("LEA carry source without .X");
    }
    if (carry_out != PT && (is_high || negates_second)) {
        c.Refuse("LEA carry result of .HI or of a negated addend");
    }
    if (is_extended && negates_second) {
        c.Refuse("LEA.HI.X with an inverted addend");
    }
    if (is_high && negates_second && second != Place::Register32) {
        c.Refuse("LEA.HI with a negated constant or uniform addend");
    }
    const u32 shift{c.Bits(75, 5)};
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const IR::U32 addend{negates_second ? Negate(c, b) : b};
    const u32 destination{c.Bits(16, 8)};
    if (!is_high) {
        const IR::U32 sum{Add(c, ShiftLeft(c, a, Imm(c, shift)), addend)};
        c.SetR(destination, sum);
        if (carry_out != PT) {
            c.SetP(carry_out, ir.ILessThan(sum, b, false));
        }
    } else {
        const IR::U32 upper{sign_extends ? ShiftRight(c, a, Imm(c, 31), true) : c.R(high_register)};
        const IR::U32 high_word{shift == 0 ? upper
                                           : Or(c, ShiftLeft(c, upper, Imm(c, shift)),
                                                ShiftRight(c, a, Imm(c, 32 - shift), false))};
        IR::U32 sum{Add(c, high_word, addend)};
        if (is_extended) {
            sum = Add(c, sum, OneIf(c, c.PredicateAt(87)));
        }
        c.SetR(destination, sum);
    }
    // The existing path gives ULEA with an immediate no carry result, and reads the carry of
    // ULEA.HI.X from a vector predicate.
    const bool is_legacy{!c.IsUniform() ||
                         (!(c.Form() == 4 && carry_out != PT) &&
                          !(is_extended && c.Bits(87, 3) != PT))};
    MarkUnlessLegacy(c, is_legacy, "LEA form the existing path refuses");
}

/// The existing path's IMAD low word (lower_to_maxwell.h, cases 0x224, 0x424, 0x624, 0x824,
/// 0xa24, 0xc24, 0xe24 and the uniform rewrite of 0x2a4, 0x4a4, 0x8a4).
bool IsLegacyMultiplyAdd(const Context& c) {
    const u32 zero{ZeroRegister(c)};
    const bool is_extended{c.Bit(74)};
    const bool negates_register_addend{c.Bit(75)};
    const bool is_zero_product{c.Bits(24, 8) == zero && c.Bits(32, 8) == zero};
    switch (c.Form()) {
    case 1:
        if (is_extended) {
            return is_zero_product && (!c.IsUniform() || c.Bits(87, 3) == PT);
        }
        return !c.IsUniform() || !negates_register_addend || is_zero_product;
    case 3:
        if (is_extended) {
            return c.Bits(24, 8) == RZ && c.Bits(64, 8) == RZ && c.Bit(73) && !c.Bit(63);
        }
        return true;
    case 4:
        // The existing path reads the carry of UIMAD.X from a vector predicate.
        return !is_extended || (c.Immediate() == 1 && c.Bit(73) &&
                                (!c.IsUniform() || c.Bits(87, 3) == PT));
    case 6:
        return !is_extended && !negates_register_addend;
    case 2:
    case 5:
        return !is_extended;
    case 7:
        // IMAD.X Rd, RZ, RZ, URc, Pn. Imad already checks the PT result
        // and the integer modifiers. Only the low six UR bits and its
        // inversion flag may be set in the uniform operand word.
        return !is_extended || (UseReEngineNvnPath() && c.Bits(24, 8) == RZ && c.Bits(64, 8) == RZ &&
                                c.Bit(91) && c.Bits(38, 25) == 0);
    default:
        return false;
    }
}

/// a * b plus c, the low word. Bit 75 (or 63 for a constant or uniform c) negates c; under .X
/// it inverts c and the carry at 87-90 is added (PTX madc.lo).
void Imad(Context& c) {
    if (!HasForm(c, c.IsUniform() ? FormMask({1, 2, 4}) : FormMask({1, 2, 3, 4, 5, 6, 7}))) {
        c.Refuse("IMAD operand form");
        return;
    }
    c.RequireOnly(Modifier(73, 3) | Modifier(81, 3) | Modifier(87, 4));
    if (c.Bits(81, 3) != PT) {
        c.Refuse("IMAD carry result");
    }
    const bool is_extended{c.Bit(74)};
    // FE24_IMAD_1 was admitted with the RE uniform carry lowering.
    if (is_extended && !c.IsUniform() && c.Bits(0, 12) == 0xe24 && !UseReEngineNvnPath()) {
        c.Refuse("IMAD.X uniform addend");
        return;
    }
    if (!is_extended && c.Bits(87, 4) != 0xf) {
        c.Refuse("IMAD carry source without .X");
    }
    const Place second{c.SecondOfThree()};
    const Place third{c.ThirdOfThree()};
    c.RequirePlain(second);
    bool is_addend_negated{};
    switch (third) {
    case Place::Register64:
        is_addend_negated = c.Bit(75);
        break;
    case Place::Constant:
    case Place::Uniform:
        // nvdisasm shows bit 63 as the sign of such an addend and nothing for bit 75.
        c.RequireClear(62, 1, "magnitude modifier on an integer operand");
        c.RequireClear(75, 1, "IMAD bit 75 beside a constant or uniform addend");
        is_addend_negated = c.Bit(63);
        break;
    default:
        c.RequireClear(75, 1, "IMAD bit 75 beside an immediate addend");
        break;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const IR::U32 addend{c.At(third)};
    const IR::U32 product{ir.IMul(a, b)};
    IR::U32 result;
    if (is_extended) {
        const IR::U32 term{is_addend_negated ? ir.BitwiseNot(addend) : addend};
        result = Add(c, Add(c, product, term), OneIf(c, c.PredicateAt(87)));
    } else {
        result = is_addend_negated ? Minus(c, product, addend) : Add(c, product, addend);
    }
    c.SetR(c.Bits(16, 8), result);
    MarkUnlessLegacy(c, IsLegacyMultiplyAdd(c), "IMAD form the existing path refuses");
}

/// The 64-bit addend of IMAD.WIDE and IMAD.HI: a register pair, or two words of a constant
/// buffer (bank 54, offset 38).
Wide WideAddend(Context& c, Place place) {
    if (place == Place::Register64) {
        return RegisterPair(c, c.Bits(64, 8));
    }
    c.RequireClear(59, 5, "bits beside a constant buffer pair");
    if (c.Bits(38, 16) > 0xfff8) {
        c.Refuse("constant buffer pair past the end of the buffer");
    }
    const std::optional<ConstantAddress> address{c.ConstantOperand(4)};
    if (!address || !HostConstant(c.Bits(54, 5), c.Bits(38, 16), 8)) {
        c.Refuse("constant buffer pair the host does not bind");
        return Wide{Imm(c, 0), Imm(c, 0)};
    }
    return Wide{c.Cbuf(*address), c.Cbuf(*address, 4)};
}

/// IMAD.WIDE: d:d+1 = a * b + c:c+1; IMAD.HI: the high word of that sum. Bits 81-83 take the
/// carry out of the 64-bit sum (lower_to_maxwell.h, case 0x225; PTX mad.wide, mad.hi).
void ImadWide(Context& c, bool is_high_word) {
    const u32 forms{c.IsUniform() ? FormMask({1, 4})
                                  : (is_high_word ? FormMask({1, 4, 5}) : FormMask({1, 3, 4}))};
    if (!HasForm(c, forms)) {
        c.Refuse("IMAD.WIDE or IMAD.HI operand form");
        return;
    }
    c.RequireOnly(Modifier(73) | Modifier(81, 3) | Modifier(87, 4));
    if (c.Bits(87, 4) != 0xf) {
        c.Refuse("IMAD.WIDE or IMAD.HI carry source");
    }
    const bool is_signed{c.Bit(73)};
    const u32 carry_out{c.Bits(81, 3)};
    if (is_signed && carry_out != PT) {
        c.Refuse("signed IMAD.WIDE or IMAD.HI with a carry result");
    }
    const Place second{c.SecondOfThree()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const Wide addend{WideAddend(c, c.ThirdOfThree())};
    const WideSum sum{AddWide(c, MultiplyWide(c, a, b, is_signed), addend)};
    const u32 destination{c.Bits(16, 8)};
    if (is_high_word) {
        c.SetR(destination, sum.value.high);
    } else {
        SetPair(c, destination, sum.value);
    }
    if (carry_out != PT) {
        c.SetP(carry_out, sum.carry);
    }
    // The existing path writes no pair to the zero register, lowers UIMAD.WIDE with a register b
    // only unsigned, and writes a uniform carry into a vector predicate.
    const bool is_legacy{(is_high_word || destination != ZeroRegister(c)) &&
                         !(c.IsUniform() && (carry_out != PT || (c.Form() == 1 && is_signed)))};
    MarkUnlessLegacy(c, is_legacy, "IMAD.WIDE form the existing path refuses");
}

/// IDP.4A: c plus the four products of the bytes of a and b; IDP.2A: c plus the products of the
/// halves of a with bytes 0-1 (.LO) or 2-3 (.HI) of b. Bits 73 and 74 make a and b signed
/// (PTX dp4a, dp2a).
void Idp(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (c.Form() != 1) {
        c.Refuse("IDP operand form");
        return;
    }
    c.RequireOnly(Modifier(73, 2) | Modifier(76, 2));
    const bool is_pair{c.Bit(76)};
    const bool takes_high{c.Bit(77)};
    if (!is_pair && takes_high) {
        c.Refuse("IDP.4A with .HI");
    }
    const bool a_signed{c.Bit(73)};
    const bool b_signed{c.Bit(74)};
    c.RequirePlain(Place::Register32);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(Place::Register32)};
    IR::U32 sum{c.R(c.Bits(64, 8))};
    const u32 terms{is_pair ? 2U : 4U};
    const u32 a_width{is_pair ? 16U : 8U};
    const u32 b_first{takes_high ? 2U : 0U};
    for (u32 index = 0; index < terms; ++index) {
        const IR::U32 a_part{ir.BitFieldExtract(a, Imm(c, index * a_width), Imm(c, a_width), a_signed)};
        const IR::U32 b_part{ir.BitFieldExtract(b, Imm(c, (b_first + index) * 8), Imm(c, 8), b_signed)};
        sum = Add(c, sum, ir.IMul(a_part, b_part));
    }
    c.SetR(c.Bits(16, 8), sum);
    MarkUnlessLegacy(c, is_pair && !takes_high && !a_signed && !b_signed, "IDP form");
}

/// VABSDIFF: |a - b| + c, the difference signed under bit 73 (PTX sad).
void Vabsdiff(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (c.Form() != 1) {
        c.Refuse("VABSDIFF operand form");
        return;
    }
    c.RequireOnly(Modifier(73) | Modifier(81, 3));
    if (c.Bits(81, 3) != PT) {
        c.Refuse("VABSDIFF predicate result");
    }
    c.RequirePlain(Place::Register32);
    const bool is_signed{c.Bit(73)};
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(Place::Register32)};
    const IR::U32 addend{c.R(c.Bits(64, 8))};
    const IR::U32 difference{ir.Select(ir.ILessThan(a, b, is_signed), Minus(c, b, a), Minus(c, a, b))};
    c.SetR(c.Bits(16, 8), Add(c, difference, addend));
    c.MarkUnconfirmed("VABSDIFF");
}

/// A function of two words given by four bits: bit (b << 1 | c) of `table` is the result where
/// the operands hold b and c.
IR::U32 Table2(Context& c, u32 table, const IR::U32& b, const IR::U32& third) {
    IR::IREmitter& ir{c.ir};
    switch (table & 0xf) {
    case 0x0:
        return Imm(c, 0);
    case 0x1:
        return ir.BitwiseNot(ir.BitwiseOr(b, third));
    case 0x2:
        return ir.BitwiseAnd(ir.BitwiseNot(b), third);
    case 0x3:
        return ir.BitwiseNot(b);
    case 0x4:
        return ir.BitwiseAnd(b, ir.BitwiseNot(third));
    case 0x5:
        return ir.BitwiseNot(third);
    case 0x6:
        return ir.BitwiseXor(b, third);
    case 0x7:
        return ir.BitwiseNot(ir.BitwiseAnd(b, third));
    case 0x8:
        return ir.BitwiseAnd(b, third);
    case 0x9:
        return ir.BitwiseNot(ir.BitwiseXor(b, third));
    case 0xa:
        return third;
    case 0xb:
        return ir.BitwiseOr(ir.BitwiseNot(b), third);
    case 0xc:
        return b;
    case 0xd:
        return ir.BitwiseOr(b, ir.BitwiseNot(third));
    case 0xe:
        return ir.BitwiseOr(b, third);
    default:
        return Imm(c, 0xffffffff);
    }
}

/// Bit (a << 2 | b << 1 | c) of the table is the result bit. The table splits on a into two
/// functions of b and c.
IR::U32 Table3(Context& c, u32 table, const IR::U32& a, const IR::U32& b, const IR::U32& third) {
    IR::IREmitter& ir{c.ir};
    const u32 where_set{table >> 4};
    const u32 where_clear{table & 0xf};
    if (where_set == where_clear) {
        return Table2(c, where_set, b, third);
    }
    if (where_set == (~where_clear & 0xf)) {
        return ir.BitwiseXor(a, Table2(c, where_clear, b, third));
    }
    IR::U32 result{Imm(c, 0)};
    if (where_set == 0xf) {
        result = a;
    } else if (where_set != 0) {
        result = ir.BitwiseAnd(a, Table2(c, where_set, b, third));
    }
    if (where_clear == 0xf) {
        result = Or(c, result, ir.BitwiseNot(a));
    } else if (where_clear != 0) {
        result = Or(c, result, ir.BitwiseAnd(ir.BitwiseNot(a), Table2(c, where_clear, b, third)));
    }
    return result;
}

/// LOP3.LUT; bits 81-83 take whether the result is nonzero (lower_to_maxwell.h, case 0x212).
void Lop3(Context& c) {
    if (!HasForm(c, c.IsUniform() ? UNIFORM_FORMS : VECTOR_FORMS)) {
        c.Refuse("LOP3 operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 8) | Modifier(81, 3) | Modifier(87, 4));
    if (c.Bits(87, 4) != 0xf) {
        c.Refuse("LOP3 predicate source other than !PT");
    }
    const Place second{c.SecondOfThree()};
    const Place third{c.ThirdOfThree()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const IR::U32 third_value{c.At(third)};
    const IR::U32 result{Table3(c, c.Bits(72, 8), a, b, third_value)};
    c.SetR(c.Bits(16, 8), result);
    const u32 predicate{c.Bits(81, 3)};
    if (predicate != PT) {
        c.SetP(predicate, c.ir.INotEqual(result, Imm(c, 0)));
    }
}

/// PLOP3.LUT and UPLOP3.LUT: two tables over the predicates at 87, 77 and 68 (a uniform one
/// under bit 67), the first at 64-66 and 72-76 into bits 81-83, the second at 16-23 into 84-86
/// (lower_to_maxwell.h, cases 0x81c and 0x89c).
void Plop3(Context& c) {
    if (c.Form() != 4) {
        c.Refuse("PLOP3 operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 19));
    c.RequireClear(24, 40, "PLOP3 fields at 24-63");
    const bool third_is_uniform{c.Bit(67)};
    const u32 first_result{c.Bits(81, 3)};
    const u32 second_result{c.Bits(84, 3)};
    const u32 second_table{c.Bits(16, 8)};
    const bool is_single{second_result == PT && second_table == 0};
    if (c.IsUniform() && (third_is_uniform || !is_single)) {
        // No corpus or recorded UPLOP3 showed these fields to nvdisasm.
        c.Refuse("UPLOP3 with bit 67 or a second result");
    }
    if (first_result != PT && first_result == second_result) {
        c.Refuse("PLOP3 with both results in one predicate");
    }
    const u32 table{c.Bits(64, 3) | (c.Bits(72, 5) << 3)};
    const IR::U1 third{third_is_uniform ? c.UniformPredicateAt(68) : c.PredicateAt(68)};
    const std::array<IR::U1, 3> inputs{c.PredicateAt(87), c.PredicateAt(77), third};
    if (first_result != PT) {
        c.SetP(first_result, PredicateTable(c, table, inputs));
    }
    if (second_result != PT) {
        c.SetP(second_result, PredicateTable(c, second_table, inputs));
    }
    const bool is_legacy{c.IsUniform() || (is_single ? first_result != PT : second_result != PT)};
    MarkUnlessLegacy(c, is_legacy, "PLOP3 form the existing path refuses");
}

/// PLOP3.LUT over the sign bits of the registers at 24, 32 and 64: the first table at 72-79
/// into bits 81-83, the second at 16-23 into 84-86. No path lowers it; the iadd_sat records hold
/// it.
void Plop3OfSigns(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (c.Form() != 1) {
        c.Refuse("PLOP3 of register signs operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 8) | Modifier(81, 6));
    c.RequireClear(40, 24, "bits beside the register at 32");
    const u32 first_result{c.Bits(81, 3)};
    const u32 second_result{c.Bits(84, 3)};
    if (first_result != PT && first_result == second_result) {
        c.Refuse("PLOP3 with both results in one predicate");
    }
    const IR::U32 zero{Imm(c, 0)};
    const std::array<IR::U1, 3> inputs{
        ir.ILessThan(c.First(), zero, true),
        ir.ILessThan(c.R(c.Bits(32, 8)), zero, true),
        ir.ILessThan(c.R(c.Bits(64, 8)), zero, true),
    };
    if (first_result != PT) {
        c.SetP(first_result, PredicateTable(c, c.Bits(72, 8), inputs));
    }
    if (second_result != PT) {
        c.SetP(second_result, PredicateTable(c, c.Bits(16, 8), inputs));
    }
    c.MarkUnconfirmed("PLOP3 of register signs");
}

/// The vector shifts by a register or an immediate that the existing path lowers or the shift
/// records hold: every U32 shift, S32.R.HI, and the 64-bit shifts U64.L.HI, U64.R and S64.R
/// without .W.
bool IsCheckedVectorShift(const Context& c) {
    const bool wraps{c.Bit(75)};
    const bool is_right{c.Bit(76)};
    const bool is_high{c.Bit(80)};
    switch (c.Bits(73, 2)) {
    case 3:
        return true;
    case 2:
        return is_right && is_high;
    case 1:
        return !wraps && is_right != is_high;
    default:
        return !wraps && is_right && !is_high;
    }
}

/// The existing path's shifts (lower_to_maxwell.h, cases 0x219, 0x419, 0x819, 0xa19, 0xc19 and
/// the uniform 0x299, 0x499, 0x899). Bits 73-74: 3 U32, 2 S32, 1 U64, 0 S64.
bool IsLegacyShift(const Context& c) {
    const u32 zero{ZeroRegister(c)};
    const u32 low{c.Bits(24, 8)};
    const u32 high{c.Bits(64, 8)};
    const u32 type{c.Bits(73, 2)};
    const bool wraps{c.Bit(75)};
    const bool is_right{c.Bit(76)};
    const bool is_high{c.Bit(80)};
    if (c.IsUniform() && c.Bits(16, 8) == URZ) {
        return false;
    }
    switch (c.Form()) {
    case 1:
        if (!c.IsUniform()) {
            return IsCheckedVectorShift(c);
        }
        // Only one word shifted, of a 32-bit type.
        return c.Bit(74) && (is_high ? low == URZ : high == URZ);
    case 2:
        return low == zero && type == 3 && !is_right && is_high;
    case 4: {
        if (!c.IsUniform()) {
            return IsCheckedVectorShift(c);
        }
        if (type == 1 && is_right && !wraps && !is_high) {
            return true;
        }
        if (wraps || c.Immediate() > 32) {
            return false;
        }
        if (type == 2) {
            return is_right && is_high && low == URZ && high != URZ;
        }
        return type == 3 && (is_high ? low == URZ && high != URZ : high == URZ && low != URZ);
    }
    case 5:
    case 6:
        if (type != 3) {
            return false;
        }
        if (is_right && !is_high && high == RZ) {
            return true;
        }
        return is_right ? is_high && low == RZ : (is_high ? low == RZ : high == RZ);
    default:
        return false;
    }
}

/// A shift of the 64 bits high:low, the count clamped to the width of the data type or wrapped
/// into it. The result is the low word, or the high one under .HI.
void Shf(Context& c) {
    const u32 forms{c.IsUniform() ? FormMask({1, 2, 4}) : FormMask({1, 2, 4, 5, 6})};
    if (!HasForm(c, forms)) {
        c.Refuse("SHF operand form");
        return;
    }
    c.RequireOnly(Modifier(73, 4) | Modifier(80));
    const bool is_signed{!c.Bit(73)};
    const bool is_64{!c.Bit(74)};
    const bool wraps{c.Bit(75)};
    const bool is_right{c.Bit(76)};
    const Place second{c.SecondOfThree()};
    c.RequirePlain(second);
    const IR::U32 low{c.First()};
    const IR::U32 count{c.At(second)};
    const IR::U32 high{c.At(c.ThirdOfThree())};
    const u32 width{is_64 ? 64U : 32U};
    const IR::U32 places{wraps ? Masked(c, count, width - 1) : AtMost(c, count, width)};
    // A host shift takes at most 31 places and the helpers 32: 64 go in two steps.
    const IR::U32 first_step{is_64 ? AtMost(c, places, 32) : places};
    const auto shift = [&](const Wide& value, const IR::U32& step) {
        return is_right ? ShiftWideRight(c, value, step, is_signed) : ShiftWideLeft(c, value, step);
    };
    Wide value{shift(Wide{low, high}, first_step)};
    if (is_64) {
        value = shift(value, Minus(c, places, first_step));
    }
    c.SetR(c.Bits(16, 8), c.Bit(80) ? value.high : value.low);
    MarkUnlessLegacy(c, IsLegacyShift(c), "SHF form the existing path refuses");
}

IR::U1 CompareIntegers(Context& c, u32 operation, const IR::U32& a, const IR::U32& b,
                       bool is_signed) {
    IR::IREmitter& ir{c.ir};
    switch (operation) {
    case 1:
        return ir.ILessThan(a, b, is_signed);
    case 2:
        return ir.IEqual(a, b);
    case 3:
        return ir.ILessThanEqual(a, b, is_signed);
    case 4:
        return ir.IGreaterThan(a, b, is_signed);
    case 5:
        return ir.INotEqual(a, b);
    case 6:
        return ir.IGreaterThanEqual(a, b, is_signed);
    case 7:
        return ir.Imm1(true);
    default:
        return ir.Imm1(false);
    }
}

void Isetp(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!HasForm(c, c.IsUniform() ? UNIFORM_FORMS : VECTOR_FORMS)) {
        c.Refuse("ISETP operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 7) | Modifier(81, 10));
    c.RequireClear(16, 8, "ISETP field at 16");
    c.RequireClear(64, 4, "ISETP field at 64");
    if (c.Bits(84, 3) != PT) {
        c.Refuse("second predicate result of a comparison");
    }
    const bool is_extended{c.Bit(72)};
    const u32 operation{c.Bits(76, 3)};
    if (!is_extended && c.Bits(68, 4) != PT) {
        c.Refuse("ISETP low-word predicate without .EX");
    }
    if (is_extended && (operation == 0 || operation == 7)) {
        c.Refuse("ISETP.EX that compares nothing");
    }
    const Place second{c.SecondOfTwo()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    IR::U1 result{CompareIntegers(c, operation, a, b, c.Bit(73))};
    if (is_extended) {
        // .EX compares the high words of a 64-bit pair: where they are equal, the comparison of
        // the low words decides.
        const IR::U1 low_words{c.PredicateAt(68)};
        result = IR::U1{ir.Select(ir.IEqual(a, b), low_words, result)};
    }
    const u32 destination{c.Bits(81, 3)};
    c.SetP(destination, CombinePredicates(c, c.Bits(74, 2), result, c.PredicateAt(87)));
    // The existing path writes UISETP into UP0-UP6 only and has no UISETP.EX.
    MarkUnlessLegacy(c, !c.IsUniform() || (destination != PT && !is_extended),
                     "UISETP form the existing path refuses");
}

void Imnmx(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!HasForm(c, VECTOR_FORMS)) {
        c.Refuse("IMNMX operand form");
        return;
    }
    c.RequireOnly(Modifier(73) | Modifier(87, 4));
    c.RequireClear(64, 8, "IMNMX field at 64");
    const Place second{c.SecondOfTwo()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 b{c.At(second)};
    const bool is_signed{c.Bit(73)};
    const IR::U1 takes_least{c.PredicateAt(87)};
    const u32 destination{c.Bits(16, 8)};
    if (takes_least.IsImmediate()) {
        c.SetR(destination, takes_least.U1() ? ir.IMin(a, b, is_signed) : ir.IMax(a, b, is_signed));
        return;
    }
    const IR::U32 least{ir.IMin(a, b, is_signed)};
    const IR::U32 most{ir.IMax(a, b, is_signed)};
    c.SetR(destination, IR::U32{ir.Select(takes_least, least, most)});
    // The existing path chooses by PT or !PT only; Maxwell's IMNMX selects so by its predicate
    // (integer_minimum_maximum.cpp).
    c.MarkUnconfirmed("IMNMX chosen by a predicate");
}

void Iabs(Context& c) {
    if (!HasForm(c, FormMask({1, 5, 6}))) {
        c.Refuse("IABS operand form");
        return;
    }
    c.RequireOnly(0);
    c.RequireClear(24, 8, "IABS field at 24");
    c.RequireClear(64, 8, "IABS field at 64");
    const Place source{c.Only()};
    c.RequirePlain(source);
    // SAbs on a selected 0/-1 mask can cause device loss on Blackwell. Keep IABS
    // in word arithmetic so negating INT_MIN also preserves its original bits.
    const IR::U32 value{c.At(source)};
    const IR::U1 negative{c.ir.ILessThan(value, Imm(c, 0), true)};
    c.SetR(c.Bits(16, 8), IR::U32{c.ir.Select(negative, Negate(c, value), value)});
}

/// Keeps the low bits of a word and fills the rest with zeros or with the sign of what is kept.
void Sgxt(Context& c) {
    if (c.Form() != 1 && c.Form() != 4) {
        c.Refuse("SGXT operand form");
        return;
    }
    c.RequireOnly(Modifier(73));
    c.RequireClear(64, 8, "SGXT field at 64");
    const Place second{c.SecondOfTwo()};
    c.RequirePlain(second);
    const IR::U32 value{c.First()};
    const IR::U32 kept{AtMost(c, c.At(second), 32)};
    const IR::U32 dropped{Minus(c, Imm(c, 32), kept)};
    const IR::U32 at_top{ShiftLeft(c, value, dropped)};
    const u32 destination{c.Bits(16, 8)};
    c.SetR(destination, ShiftRight(c, at_top, dropped, c.Bit(73)));
    // The existing path lowers SGXT.U32 of a register, and SGXT of at most 32 bits into a
    // register other than RZ.
    const bool is_legacy{c.Form() == 1 ? !c.Bit(73) : c.Immediate() <= 32 && destination != RZ};
    MarkUnlessLegacy(c, is_legacy, "SGXT form the existing path refuses");
}

/// BMSK: b one bits from bit a. Without .W (bit 75) b is clamped to 32 and an a past 31 leaves
/// nothing; .W takes both modulo 32 (lower_to_maxwell.h, case 0x21b; PTX bmsk).
void Bmsk(Context& c) {
    if (c.Form() != 1 && c.Form() != 4) {
        c.Refuse("BMSK operand form");
        return;
    }
    c.RequireOnly(Modifier(75));
    c.RequireClear(64, 8, "BMSK field at 64");
    const Place second{c.SecondOfTwo()};
    c.RequirePlain(second);
    const bool wraps{c.Bit(75)};
    const IR::U32 position{c.First()};
    const IR::U32 width{c.At(second)};
    const IR::U32 start{wraps ? Masked(c, position, 31) : position};
    const IR::U32 count{wraps ? Masked(c, width, 31) : AtMost(c, width, 32)};
    const IR::U32 ones{ShiftRight(c, Imm(c, 0xffffffff), Minus(c, Imm(c, 32), count), false)};
    c.SetR(c.Bits(16, 8), ShiftLeft(c, ones, start));
}

/// The source of a bit count, which bit 63 complements (lower_to_maxwell.h, cases 0x300,
/// 0x309: Maxwell's bit 40).
IR::U32 ComplementedSource(Context& c) {
    const Place source{c.Only()};
    RequireNoMagnitude(c, source);
    const IR::U32 value{c.At(source)};
    return IsSignSet(c, source) ? c.ir.BitwiseNot(value) : value;
}

/// The forms of the bit counts: a register or a uniform register.
bool IsBitCountForm(const Context& c) {
    return c.IsUniform() ? c.Form() == 1 : (c.Form() == 1 || c.Form() == 6);
}

void Popc(Context& c) {
    if (!IsBitCountForm(c)) {
        c.Refuse("POPC operand form");
        return;
    }
    c.RequireOnly(0);
    c.RequireClear(24, 8, "POPC field at 24");
    c.RequireClear(64, 8, "POPC field at 64");
    const u32 destination{c.Bits(16, 8)};
    c.SetR(destination, c.ir.BitCount(ComplementedSource(c)));
    MarkUnlessLegacy(c, !c.IsUniform() || destination != URZ, "UPOPC into URZ");
}

void Brev(Context& c) {
    if (c.Form() != 1) {
        c.Refuse("BREV operand form");
        return;
    }
    c.RequireOnly(0);
    c.RequireClear(24, 8, "BREV field at 24");
    c.RequireClear(64, 8, "BREV field at 64");
    const Place source{c.Only()};
    c.RequirePlain(source);
    const u32 destination{c.Bits(16, 8)};
    c.SetR(destination, c.ir.BitReverse(c.At(source)));
    MarkUnlessLegacy(c, !c.IsUniform() || destination != URZ, "UBREV into URZ");
}

/// The place of the highest bit that differs from the sign, or with .SH the count of the bits
/// above it. A word without such a bit gives -1, or 32 with .SH.
void Flo(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!IsBitCountForm(c)) {
        c.Refuse("FLO operand form");
        return;
    }
    c.RequireOnly(Modifier(73, 2) | Modifier(81, 3));
    c.RequireClear(24, 8, "FLO field at 24");
    c.RequireClear(64, 8, "FLO field at 64");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("FLO predicate result");
    }
    const bool is_signed{c.Bit(73)};
    const bool is_shift_amount{c.Bit(74)};
    if (is_signed && is_shift_amount) {
        c.Refuse("FLO.S32.SH");
    }
    const bool complements{c.Bit(63)};
    const IR::U32 source{ComplementedSource(c)};
    const IR::U32 place{is_signed ? ir.FindSMsb(source) : ir.FindUMsb(source)};
    const u32 destination{c.Bits(16, 8)};
    if (!is_shift_amount) {
        c.SetR(destination, place);
    } else {
        // No bit found is all ones in both forms: the recorded rows have it so for a zero source.
        const IR::U1 is_found{ir.INotEqual(place, Imm(c, 0xffffffff))};
        c.SetR(destination, IR::U32{ir.Select(is_found, Minus(c, Imm(c, 31), place), place)});
    }
    // The existing path lowers UFLO.U32 only, without a complement, into a register.
    const bool is_legacy{!c.IsUniform() || (!is_signed && !complements && destination != URZ)};
    MarkUnlessLegacy(c, is_legacy, "UFLO form the existing path refuses");
}

/// The source byte (0-3 from a, 4-7 from the register at 64) of each result byte, by mode
/// (bits 72-74, 1-6) and the two low bits of the selector: PTX prmt f4e, b4e, rc8, ecl, ecr, rc16.
constexpr std::array<std::array<std::array<u8, 4>, 4>, 6> MODE_BYTES{{
    {{{0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}}},
    {{{0, 7, 6, 5}, {1, 0, 7, 6}, {2, 1, 0, 7}, {3, 2, 1, 0}}},
    {{{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}}},
    {{{0, 1, 2, 3}, {1, 1, 2, 3}, {2, 2, 2, 3}, {3, 3, 3, 3}}},
    {{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 1, 2, 2}, {0, 1, 2, 3}}},
    {{{0, 1, 0, 1}, {2, 3, 2, 3}, {0, 1, 0, 1}, {2, 3, 2, 3}}},
}};

/// One result byte of PRMT: bits 0-1 of its selector choose the byte, bit 2 the source and
/// bit 3 replaces the byte by eight copies of its top bit.
IR::U32 PermutedByte(Context& c, const IR::U32& selector, const IR::U32& a, const IR::U32& b) {
    IR::IREmitter& ir{c.ir};
    if (selector.IsImmediate()) {
        const u32 known{selector.U32()};
        const IR::U32& source{(known & 4) != 0 ? b : a};
        const u32 place{(known & 3) * 8};
        if ((known & 8) != 0) {
            const IR::U32 top{Masked(c, ShiftRight(c, source, Imm(c, place + 7), false), 1)};
            return Negate(c, top);
        }
        return ShiftRight(c, source, Imm(c, place), false);
    }
    const IR::U1 takes_second{ir.INotEqual(Masked(c, selector, 4), Imm(c, 0))};
    const IR::U32 source{ir.Select(takes_second, b, a)};
    const IR::U32 place{ir.ShiftLeftLogical(Masked(c, selector, 3), Imm(c, 3))};
    const IR::U32 byte{ir.ShiftRightLogical(source, place)};
    const IR::U32 top{Masked(c, ShiftRight(c, byte, Imm(c, 7), false), 1)};
    const IR::U1 spreads_top{ir.INotEqual(Masked(c, selector, 8), Imm(c, 0))};
    return IR::U32{ir.Select(spreads_top, Negate(c, top), byte)};
}

/// The bytes a mode's table gives for one value of the selector's two low bits.
IR::U32 ModeBytes(Context& c, const std::array<u8, 4>& sources, const IR::U32& a,
                  const IR::U32& b) {
    IR::U32 result{Imm(c, 0)};
    for (u32 index = 0; index < 4; ++index) {
        const u32 source_byte{sources[index]};
        const IR::U32& source{source_byte >= 4 ? b : a};
        const IR::U32 byte{Masked(c, ShiftRight(c, source, Imm(c, (source_byte & 3) * 8), false), 0xff)};
        result = Or(c, result, ShiftLeft(c, byte, Imm(c, index * 8)));
    }
    return result;
}

void Prmt(Context& c) {
    IR::IREmitter& ir{c.ir};
    if (!HasForm(c, c.IsUniform() ? FormMask({4}) : FormMask({1, 4}))) {
        c.Refuse("PRMT operand form");
        return;
    }
    c.RequireOnly(Modifier(72, 3));
    const u32 mode{c.Bits(72, 3)};
    if (mode == 7) {
        c.Refuse("PRMT mode 7");
        return;
    }
    const Place second{c.SecondOfThree()};
    c.RequirePlain(second);
    const IR::U32 a{c.First()};
    const IR::U32 selectors{c.At(second)};
    const IR::U32 b{c.At(c.ThirdOfThree())};
    IR::U32 result{Imm(c, 0)};
    if (mode == 0) {
        for (u32 index = 0; index < 4; ++index) {
            const IR::U32 selector{Masked(c, ShiftRight(c, selectors, Imm(c, index * 4), false), 0xf)};
            const IR::U32 byte{Masked(c, PermutedByte(c, selector, a, b), 0xff)};
            result = Or(c, result, ShiftLeft(c, byte, Imm(c, index * 8)));
        }
    } else {
        const auto& table{MODE_BYTES[mode - 1]};
        const IR::U32 low_bits{Masked(c, selectors, 3)};
        if (low_bits.IsImmediate()) {
            result = ModeBytes(c, table[low_bits.U32()], a, b);
        } else {
            result = ModeBytes(c, table[3], a, b);
            for (u32 value = 3; value-- > 0;) {
                const IR::U1 is_value{ir.IEqual(low_bits, Imm(c, value))};
                result = IR::U32{ir.Select(is_value, ModeBytes(c, table[value], a, b), result)};
            }
        }
    }
    c.SetR(c.Bits(16, 8), result);
    // The existing path lowers the indexed mode with an immediate of 16 bits only.
    const bool is_legacy{c.Form() == 4 && mode == 0 && c.Immediate() <= 0xffff};
    MarkUnlessLegacy(c, is_legacy, "PRMT form the existing path refuses");
}

bool EmitUniformRow(Context& c) {
    c.UseUniformBanks();
    switch (c.Row()) {
    case 0x083:
        PredicatesToRegister(c);
        return true;
    case 0x087:
        Sel(c);
        return true;
    case 0x08c:
        Isetp(c);
        return true;
    case 0x090:
        Iadd3(c);
        return true;
    case 0x091:
        Lea(c);
        return true;
    case 0x092:
        Lop3(c);
        return true;
    case 0x096:
        Prmt(c);
        return true;
    case 0x099:
        Shf(c);
        return true;
    case 0x09a:
    case 0x09b:
        // No path lowers them and no recorded vector or corpus instruction shows their fields.
        c.Refuse("USGXT or UBMSK");
        return true;
    case 0x09c:
        Plop3(c);
        return true;
    case 0x0a4:
        Imad(c);
        return true;
    case 0x0a5:
        ImadWide(c, false);
        return true;
    case 0x0bd:
        Flo(c);
        return true;
    case 0x0be:
        Brev(c);
        return true;
    case 0x0bf:
        Popc(c);
        return true;
    default:
        return false;
    }
}

bool IsUniformRow(u32 row) {
    switch (row) {
    case 0x083:
    case 0x087:
    case 0x08c:
    case 0x090:
    case 0x091:
    case 0x092:
    case 0x096:
    case 0x099:
    case 0x09a:
    case 0x09b:
    case 0x09c:
    case 0x0a4:
    case 0x0a5:
    case 0x0bd:
    case 0x0be:
    case 0x0bf:
        return true;
    default:
        return false;
    }
}

bool EmitVectorRow(Context& c) {
    switch (c.Row()) {
    case 0x002:
        Mov(c);
        return true;
    case 0x003:
        PredicatesToRegister(c);
        return true;
    case 0x004:
        RegisterToPredicates(c);
        return true;
    case 0x007:
        Sel(c);
        return true;
    case 0x00c:
        Isetp(c);
        return true;
    case 0x010:
        Iadd3(c);
        return true;
    case 0x011:
        Lea(c);
        return true;
    case 0x012:
        Lop3(c);
        return true;
    case 0x013:
        Iabs(c);
        return true;
    case 0x014:
        Vabsdiff(c);
        return true;
    case 0x016:
        Prmt(c);
        return true;
    case 0x017:
        Imnmx(c);
        return true;
    case 0x019:
        Shf(c);
        return true;
    case 0x01a:
        Sgxt(c);
        return true;
    case 0x01b:
        Bmsk(c);
        return true;
    case 0x01c:
        Plop3(c);
        return true;
    case 0x01f:
        Plop3OfSigns(c);
        return true;
    case 0x024:
        Imad(c);
        return true;
    case 0x025:
        ImadWide(c, false);
        return true;
    case 0x026:
        Idp(c);
        return true;
    case 0x027:
        ImadWide(c, true);
        return true;
    case 0x100:
        Flo(c);
        return true;
    case 0x101:
        Brev(c);
        return true;
    case 0x109:
        Popc(c);
        return true;
    default:
        return false;
    }
}

} // Anonymous namespace

IR::U1 CombinePredicates(Context& c, u32 operation, const IR::U1& value, const IR::U1& other) {
    IR::IREmitter& ir{c.ir};
    switch (operation) {
    case 0:
        if (other.IsImmediate()) {
            return other.U1() ? value : ir.Imm1(false);
        }
        return ir.LogicalAnd(value, other);
    case 1:
        if (other.IsImmediate()) {
            return other.U1() ? ir.Imm1(true) : value;
        }
        return ir.LogicalOr(value, other);
    case 2:
        return ir.LogicalXor(value, other);
    default:
        c.Refuse("predicate combination 3");
        return value;
    }
}

bool EmitInteger(Context& c) {
    const u32 row{c.Row()};
    if (row == 0x082) {
        // UMOV keeps no byte mask, so it does not share MOV's emitter.
        Umov(c);
    } else if (IsUniformRow(row)) {
        if (!EmitUniformRow(c)) {
            return false;
        }
    } else if (!EmitVectorRow(c)) {
        return false;
    }
    c.RequireClear(UNUSED_FIRST, UNUSED_COUNT, "bits 92-104 of an integer instruction");
    c.RequireClear(UNUSED_TOP, 2, "bits 126-127 of an integer instruction");
    return true;
}

} // namespace Shader::Ampere::Emit
