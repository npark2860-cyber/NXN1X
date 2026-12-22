// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>

#include "shader_recompiler/frontend/ampere/operands.h"

namespace Shader::Ampere {
namespace {
constexpr u32 RZ = 255;
constexpr u32 URZ = 63;
constexpr u32 PT = 7;

constexpr bool READ = false;
constexpr bool WRITE = true;

class Builder {
public:
    explicit Builder(const Instruction& instruction_) : instruction{instruction_} {
        result.described = true;
    }

    [[nodiscard]] u32 Opcode() const noexcept {
        return instruction.words[0] & 0xfff;
    }
    [[nodiscard]] u32 Bits(u32 offset, u32 count) const noexcept {
        return instruction.Bits(offset, count);
    }
    [[nodiscard]] bool Bit(u32 offset) const noexcept {
        return instruction.Bits(offset, 1) != 0;
    }

    void R(u32 bit, bool is_write, u32 count = 1) {
        Add(Bank::R, bit, Bits(bit, 8), RZ, Slot::R, is_write, count);
    }
    void UR(u32 bit, bool is_write, u32 count = 1) {
        Add(Bank::UR, bit, Bits(bit, 6), URZ, Slot::UR, is_write, count);
    }
    void P(u32 bit, bool is_write) {
        Add(Bank::P, bit, Bits(bit, 3), PT, Slot::P, is_write, 1);
    }
    void UP(u32 bit, bool is_write) {
        Add(Bank::UP, bit, Bits(bit, 3), PT, Slot::UP, is_write, 1);
    }
    /// A predicate the encoding stores as seven minus its number.
    void InvertedP(u32 bit, bool is_write) {
        Add(Bank::P, bit, PT - Bits(bit, 3), PT, Slot::P, is_write, 1);
    }
    /// A register of the general or the uniform file, by the instruction's datapath.
    void Reg(bool uniform, u32 bit, bool is_write, u32 count = 1) {
        uniform ? UR(bit, is_write, count) : R(bit, is_write, count);
    }
    void Pred(bool uniform, u32 bit, bool is_write) {
        uniform ? UP(bit, is_write) : P(bit, is_write);
    }
    /// A slot no field of the encoding names.
    void Raw(u32 slot, bool is_write) {
        (is_write ? result.writes : result.reads).set(slot);
    }
    void Unknown() noexcept {
        result.described = false;
    }

    [[nodiscard]] Operands Finish() {
        if (!result.described) {
            result.reads.reset();
            result.writes.reset();
            result.fields.clear();
        }
        return result;
    }

private:
    void Add(Bank bank, u32 bit, u32 number, u32 zero, u32 base, bool is_write, u32 count) {
        if (count == 0) {
            return;
        }
        if (result.fields.size() == result.fields.capacity()) {
            Unknown();
            return;
        }
        result.fields.push_back(
            Field{bank, static_cast<u8>(bit), static_cast<u8>(number), is_write});
        SlotSet& set{is_write ? result.writes : result.reads};
        // A run that reaches the zero register stops there: R254 and RZ as a pair is R254 alone.
        for (u32 index = 0; index < count && number + index < zero; ++index) {
            set.set(base + number + index);
        }
    }

    const Instruction& instruction;
    Operands result;
};

enum class Arity : u8 {
    Unary,
    Binary,
    Ternary,
};

enum AluFlag : u32 {
    Uniform = 1 << 0,
    /// The results are the predicates at 81 and 84; no register is written.
    PredicateResult = 1 << 1,
    ReadsPredicate87 = 1 << 2,
    ReadsPredicate77 = 1 << 3,
    WritesPredicate81 = 1 << 4,
    WritesPredicate84 = 1 << 5,
    /// The result is the pair Rd, Rd + 1.
    WideResult = 1 << 6,
    /// The addend is a pair.
    WideAddend = 1 << 7,
    /// Bits 75-76 and 84-85 hold operand sizes; 64-bit ones are not described.
    Sized = 1 << 8,
    /// Bit 72 is .EX: the comparison goes on from the one of the low words.
    ExtendedCompare = 1 << 9,
    /// The result and every register source are pairs (DMUL, DADD, DFMA).
    Pairs = 1 << 10,
    /// Form 1 keeps the second source in the register at 64, not at 32 (DADD).
    SecondAt64 = 1 << 11,
};

struct AluRow {
    u16 op9;
    std::string_view mnemonic;
    Arity arity;
    u32 flags;
};

// The operand forms an opcode's bits 9-11 select, by its low nine bits. The register fields were
// read back from a disassembler for every form the corpus has; which field is the result and how
// many registers an access spans follow lower_to_maxwell.h and register_pressure.h.
constexpr AluRow ALU[]{
    {0x002, "MOV", Arity::Unary, 0},
    {0x007, "SEL", Arity::Binary, ReadsPredicate87},
    {0x008, "FSEL", Arity::Binary, ReadsPredicate87},
    {0x009, "FMNMX", Arity::Binary, ReadsPredicate87},
    {0x00a, "FSET", Arity::Binary, ReadsPredicate87},
    {0x00b, "FSETP", Arity::Binary, PredicateResult | ReadsPredicate87},
    {0x00c, "ISETP", Arity::Binary, PredicateResult | ReadsPredicate87 | ExtendedCompare},
    {0x010, "IADD3", Arity::Ternary,
     WritesPredicate81 | WritesPredicate84 | ReadsPredicate87 | ReadsPredicate77},
    {0x011, "LEA", Arity::Ternary, WritesPredicate81 | ReadsPredicate87},
    {0x012, "LOP3", Arity::Ternary, WritesPredicate81 | ReadsPredicate87},
    {0x013, "IABS", Arity::Unary, 0},
    {0x014, "VABSDIFF", Arity::Ternary, WritesPredicate81},
    {0x016, "PRMT", Arity::Ternary, 0},
    {0x017, "IMNMX", Arity::Binary, ReadsPredicate87},
    {0x019, "SHF", Arity::Ternary, 0},
    {0x01a, "SGXT", Arity::Binary, 0},
    {0x01b, "BMSK", Arity::Binary, 0},
    // PLOP3 over the signs of three registers: two predicate results, no register written.
    {0x01f, "PLOP3", Arity::Ternary, PredicateResult},
    {0x020, "FMUL", Arity::Binary, 0},
    {0x021, "FADD", Arity::Binary, 0},
    {0x023, "FFMA", Arity::Ternary, 0},
    {0x024, "IMAD", Arity::Ternary, WritesPredicate81 | ReadsPredicate87},
    {0x025, "IMAD", Arity::Ternary,
     WritesPredicate81 | ReadsPredicate87 | WideResult | WideAddend},
    {0x026, "IDP", Arity::Ternary, 0},
    {0x027, "IMAD", Arity::Ternary, WritesPredicate81 | ReadsPredicate87 | WideAddend},
    {0x028, "DMUL", Arity::Binary, Pairs},
    {0x029, "DADD", Arity::Binary, Pairs | SecondAt64},
    {0x02b, "DFMA", Arity::Ternary, Pairs},
    {0x030, "HADD2", Arity::Binary, 0},
    {0x031, "HFMA2", Arity::Ternary, 0},
    {0x032, "HMUL2", Arity::Binary, 0},
    {0x033, "HSET2", Arity::Binary, ReadsPredicate87},
    {0x034, "HSETP2", Arity::Binary, PredicateResult | ReadsPredicate87},
    // HFMA2.MMA; its constant load (0x435 with RZ sources) reads nothing.
    {0x035, "HFMA2", Arity::Ternary, 0},
    {0x03e, "F2FP", Arity::Ternary, 0},
    {0x040, "HMNMX2", Arity::Binary, ReadsPredicate87},
    {0x045, "I2FP", Arity::Unary, 0},
    {0x082, "UMOV", Arity::Unary, Uniform},
    {0x087, "USEL", Arity::Binary, Uniform | ReadsPredicate87},
    {0x08c, "UISETP", Arity::Binary, Uniform | PredicateResult | ReadsPredicate87 | ExtendedCompare},
    {0x090, "UIADD3", Arity::Ternary,
     Uniform | WritesPredicate81 | WritesPredicate84 | ReadsPredicate87 | ReadsPredicate77},
    {0x091, "ULEA", Arity::Ternary, Uniform | WritesPredicate81 | ReadsPredicate87},
    {0x092, "ULOP3", Arity::Ternary, Uniform | WritesPredicate81 | ReadsPredicate87},
    {0x096, "UPRMT", Arity::Ternary, Uniform},
    {0x099, "USHF", Arity::Ternary, Uniform},
    {0x0a4, "UIMAD", Arity::Ternary, Uniform | WritesPredicate81 | ReadsPredicate87},
    {0x0a5, "UIMAD", Arity::Ternary,
     Uniform | WritesPredicate81 | ReadsPredicate87 | WideResult | WideAddend},
    {0x0bd, "UFLO", Arity::Unary, Uniform | WritesPredicate81},
    {0x0be, "UBREV", Arity::Unary, Uniform},
    {0x0bf, "UPOPC", Arity::Unary, Uniform},
    {0x100, "FLO", Arity::Unary, WritesPredicate81},
    {0x101, "BREV", Arity::Unary, 0},
    {0x104, "F2F", Arity::Unary, Sized},
    {0x105, "F2I", Arity::Unary, Sized},
    {0x106, "I2F", Arity::Unary, Sized},
    {0x107, "FRND", Arity::Unary, Sized},
    {0x108, "MUFU", Arity::Unary, 0},
    {0x109, "POPC", Arity::Unary, 0},
    {0x124, "OUT", Arity::Binary, 0},
};

const AluRow* FindAlu(u32 opcode) noexcept {
    const u32 op9{opcode & 0x1ff};
    const auto row{std::ranges::find(ALU, op9, &AluRow::op9)};
    return row == std::end(ALU) ? nullptr : &*row;
}

void Alu(Builder& b, const AluRow& row) {
    const bool uniform{(row.flags & Uniform) != 0};
    const u32 form{b.Opcode() >> 9};
    // Forms 1, 4, 5 and 6 keep a third source in the register at 64; in forms 2, 3 and 7 that
    // register is the second source and the third is an immediate, a constant or a uniform.
    const bool addend_at_64{form == 1 || form == 4 || form == 5 || form == 6};
    const u32 addend_count{(row.flags & WideAddend) != 0 ? 2U : 1U};
    const u32 pair_count{(row.flags & Pairs) != 0 ? 2U : 1U};
    if (form == 0) {
        b.Unknown();
        return;
    }
    if ((row.flags & Sized) != 0 && (b.Bits(75, 2) == 3 || b.Bits(84, 2) == 3)) {
        b.Unknown();
        return;
    }
    const bool is_extended{(row.flags & ExtendedCompare) != 0 && b.Bits(72, 1) != 0};
    if (is_extended && uniform) {
        // Where the uniform form keeps that predicate has not been looked up.
        b.Unknown();
        return;
    }
    if ((row.flags & PredicateResult) != 0) {
        b.Pred(uniform, 81, WRITE);
        b.Pred(uniform, 84, WRITE);
    } else {
        b.Reg(uniform, 16, WRITE, (row.flags & WideResult) != 0 ? 2 : pair_count);
    }
    if (row.arity != Arity::Unary) {
        b.Reg(uniform, 24, READ, pair_count);
    }
    if (form == 1) {
        b.Reg(uniform, (row.flags & SecondAt64) != 0 ? 64 : 32, READ, pair_count);
    }
    if (form == 6 || form == 7) {
        b.UR(32, READ, form == 7 ? addend_count : 1);
    }
    if (row.arity == Arity::Ternary) {
        b.Reg(uniform, 64, READ, addend_at_64 ? addend_count * pair_count : pair_count);
    }
    if ((row.flags & ReadsPredicate87) != 0) {
        b.Pred(uniform, 87, READ);
    }
    if (is_extended) {
        // The result of the low words' comparison comes in through the predicate at 68.
        b.P(68, READ);
    }
    if ((row.flags & ReadsPredicate77) != 0) {
        b.Pred(uniform, 77, READ);
    }
    if ((row.flags & WritesPredicate81) != 0) {
        b.Pred(uniform, 81, WRITE);
    }
    if ((row.flags & WritesPredicate84) != 0) {
        b.Pred(uniform, 84, WRITE);
    }
}

/// Registers a load or a store of the size in bits 73-75 spans.
u32 LoadStoreCount(const Builder& b) noexcept {
    const u32 size{b.Bits(73, 3)};
    return size == 5 ? 2 : size >= 6 ? 4 : 1;
}

/// Registers an atomic of the size in bits 73-75 spans.
u32 AtomicCount(const Builder& b) noexcept {
    const u32 size{b.Bits(73, 3)};
    return size == 2 || size == 5 || size == 7 ? 2 : 1;
}

/// The address of a global access: Ra, a pair when the form says so, and in the uniform form a
/// uniform pair besides.
void GlobalAddress(Builder& b, u32 pair_bit, u32 uniform_bit) {
    const bool is_uniform_form{b.Bit(91)};
    const bool is_pair{is_uniform_form ? b.Bit(pair_bit) : b.Bit(72)};
    b.R(24, READ, is_pair ? 2 : 1);
    if (is_uniform_form) {
        b.UR(uniform_bit, READ, 2);
    }
}

void LocalAddress(Builder& b, u32 uniform_bit) {
    b.R(24, READ);
    if (b.Bit(91)) {
        b.UR(uniform_bit, READ);
    }
}

void Memory(Builder& b) {
    switch (b.Opcode()) {
    case 0x381: // LDG
    case 0x981:
        b.R(16, WRITE, LoadStoreCount(b));
        b.P(81, WRITE);
        GlobalAddress(b, 90, 32);
        // The predicate of a conditional load, in both forms.
        b.InvertedP(64, READ);
        break;
    case 0x386: // STG
    case 0x986:
        GlobalAddress(b, 90, 64);
        b.R(32, READ, LoadStoreCount(b));
        break;
    case 0x98e: // RED
        GlobalAddress(b, 90, 64);
        b.R(32, READ, AtomicCount(b));
        break;
    case 0x3a8: // ATOMG
    case 0x9a8:
        b.R(16, WRITE, AtomicCount(b));
        b.P(81, WRITE);
        GlobalAddress(b, 70, 64);
        b.R(32, READ, AtomicCount(b));
        break;
    case 0x3a9: // ATOMG.CAS: the compared value at 32, the replacement at 64
        b.R(16, WRITE, AtomicCount(b));
        b.P(81, WRITE);
        b.R(24, READ, b.Bit(72) ? 2 : 1);
        b.R(32, READ, AtomicCount(b));
        b.R(64, READ, AtomicCount(b));
        break;
    case 0x983: // LDL
    case 0x984: // LDS
        b.R(16, WRITE, LoadStoreCount(b));
        LocalAddress(b, 32);
        break;
    case 0x83b: // LDSM: one, two or four registers (72-73)
        b.R(16, WRITE, 1U << b.Bits(72, 2));
        LocalAddress(b, 32);
        break;
    case 0x387: // STL
    case 0x987:
    case 0x388: // STS
    case 0x988:
        LocalAddress(b, 64);
        b.R(32, READ, LoadStoreCount(b));
        break;
    case 0x38c: // ATOMS
        b.R(16, WRITE, AtomicCount(b));
        b.R(24, READ);
        b.R(32, READ, AtomicCount(b));
        break;
    case 0xf8c: // ATOMS.POPC.INC
        b.R(16, WRITE);
        b.R(24, READ);
        b.UR(64, READ);
        break;
    case 0xb82: // LDC
        // .IL (1) and .ISL (3) are not described; the default mode and .IS read Ra alone.
        if (b.Bit(91) || (b.Bits(78, 2) & 1) != 0) {
            b.Unknown();
            break;
        }
        b.R(16, WRITE, LoadStoreCount(b));
        b.R(24, READ);
        break;
    case 0xab9: // ULDC
    case 0xabb:
        if (b.Bit(91) && b.Opcode() == 0xab9) {
            b.Unknown();
            break;
        }
        b.UR(16, WRITE, LoadStoreCount(b));
        if (b.Opcode() == 0xabb) {
            b.UR(24, READ);
        }
        break;
    default:
        b.Unknown();
        break;
    }
}

struct TextureSources {
    u32 first;
    u32 second;
    bool is_known;
};

/// How many registers the two source blocks of a texture instruction take. The first block holds
/// the coordinates and the layer, the second the level, the offsets, the depth reference and a
/// handle read from a register; .SCR spreads at most four values over both.
TextureSources CountTextureSources(const Builder& b, u32 kind, bool handle_first,
                                   bool handle_second) {
    static constexpr std::array<u32, 8> COORDINATES{1, 2, 3, 3, 1, 2, 0, 3};
    static constexpr std::array<bool, 8> IS_ARRAY{false, false, false, false,
                                                  true,  true,  false, true};
    const u32 dimension{b.Bits(61, 3)};
    const u32 coordinates{COORDINATES[dimension]};
    if (coordinates == 0) {
        return {0, 0, false};
    }
    const u32 lod{b.Bits(87, 3)};
    u32 first{coordinates + (IS_ARRAY[dimension] ? 1U : 0U)};
    u32 second{};
    switch (kind) {
    case 0: // TEX: level or bias, offset, depth reference
        if (lod > 3) {
            return {0, 0, false};
        }
        second = (lod >= 2 ? 1U : 0U) + b.Bits(76, 1) + b.Bits(78, 1);
        break;
    case 1: { // TLD4: one offset or four, depth reference
        const u32 offsets{b.Bits(76, 2)};
        if (offsets == 3) {
            return {0, 0, false};
        }
        second = offsets + b.Bits(78, 1);
        break;
    }
    case 2: // TLD: level, offset, sample
        if (lod != 1 && lod != 3) {
            return {0, 0, false};
        }
        second = (lod == 3 ? 1U : 0U) + b.Bits(76, 1) + b.Bits(78, 1);
        break;
    case 3: // TMML
        break;
    case 4: // TXD: the layer or the offsets share one register, then two derivatives a coordinate
        first = coordinates + (IS_ARRAY[dimension] || b.Bit(76) ? 1U : 0U);
        second = 2 * coordinates;
        break;
    default:
        return {0, 0, false};
    }
    first += handle_first ? 1U : 0U;
    second += handle_second ? 1U : 0U;
    if (!b.Bit(60) || kind == 3) {
        return {first, second, true};
    }
    const u32 total{first + second};
    if (total > 4) {
        return {0, 0, false};
    }
    const u32 packed_first{std::min(total >= 3 ? 2U : 1U, total)};
    return {packed_first, total - packed_first, true};
}

/// The results of a texture instruction: one register a set bit of the mask, the first two at Rd
/// and the others at the second destination when there is one. .F16 packs two results a register.
/// A query has no predicate result.
void TextureResults(Builder& b, bool is_packed, bool has_predicate) {
    const u32 count{static_cast<u32>(std::popcount(b.Bits(72, 4)))};
    const bool has_second{b.Bits(64, 8) != RZ};
    if (has_predicate) {
        b.P(81, WRITE);
    }
    if (b.Bits(16, 8) == RZ) {
        return;
    }
    const u32 registers{is_packed ? (count + 1) / 2 : count};
    const u32 at_first{has_second ? std::min(registers, is_packed ? 1U : 2U) : registers};
    b.R(16, WRITE, at_first);
    if (has_second) {
        b.R(64, WRITE, registers - at_first);
    }
}

void Texture(Builder& b) {
    const u32 opcode{b.Opcode()};
    const bool is_register_form{(opcode & 0xf00) == 0x300};
    const bool is_uniform_form{(opcode & 0xf00) == 0xf00};
    const u32 kind{((opcode & 0xff) - (is_register_form ? 0x61U : 0x60U)) / 3};
    if (kind == 5) { // TXQ: the level in Ra, after the handle when a register holds it
        TextureResults(b, false, false);
        b.R(24, READ, is_register_form ? 2 : 1);
    } else {
        const bool handle_first{is_register_form && kind == 4};
        const bool handle_second{is_register_form && kind != 4};
        const TextureSources sources{CountTextureSources(b, kind, handle_first, handle_second)};
        if (!sources.is_known) {
            b.Unknown();
            return;
        }
        TextureResults(b, b.Bit(79) && kind != 4 && kind != 3, kind != 3);
        b.R(24, READ, sources.first);
        b.R(32, READ, sources.second);
    }
    if (is_uniform_form) {
        b.UR(40, READ);
    }
}

void Surface(Builder& b) {
    static constexpr std::array<u32, 8> COORDINATES{1, 1, 2, 2, 3, 3, 0, 0};
    const u32 coordinates{COORDINATES[b.Bits(61, 3)]};
    if (coordinates == 0) {
        b.Unknown();
        return;
    }
    b.R(24, READ, coordinates);
    switch (b.Opcode()) {
    case 0x998: // SULD.P, the handle in a register
        b.R(16, WRITE, static_cast<u32>(std::popcount(b.Bits(72, 4))));
        b.R(64, READ);
        break;
    case 0xb97: // SULD.P, bound
        b.R(16, WRITE, static_cast<u32>(std::popcount(b.Bits(72, 4))));
        break;
    case 0x99c: // SUST.P
        b.R(32, READ, 4);
        b.R(64, READ);
        break;
    case 0xb9b:
        b.R(32, READ, 4);
        break;
    case 0xf9b:
        b.R(32, READ, 4);
        b.UR(40, READ);
        break;
    case 0xb9d: // SUST.D, bound
        b.R(32, READ, 4);
        break;
    case 0x394: // SUATOM
        b.R(16, WRITE, AtomicCount(b));
        b.P(81, WRITE);
        b.R(32, READ, AtomicCount(b));
        b.R(64, READ);
        break;
    case 0x593:
        b.R(16, WRITE, AtomicCount(b));
        b.P(81, WRITE);
        b.R(32, READ, AtomicCount(b));
        break;
    case 0x3a0: // SURED
        b.R(32, READ, AtomicCount(b));
        b.R(64, READ);
        break;
    case 0x59f:
        b.R(32, READ, AtomicCount(b));
        break;
    default:
        b.Unknown();
        break;
    }
}

void AllPredicates(Builder& b, bool is_write) {
    for (u32 index = 0; index < Slot::NUM_P; ++index) {
        b.Raw(Slot::P + index, is_write);
    }
}

/// The predicates bits 0-6 of a mask name; bit 7 names PT, which has no slot.
void MaskedPredicates(Builder& b, u32 mask, bool is_write) {
    for (u32 index = 0; index < Slot::NUM_P; ++index) {
        if (((mask >> index) & 1) != 0) {
            b.Raw(Slot::P + index, is_write);
        }
    }
}

bool Special(Builder& b) {
    switch (b.Opcode()) {
    case 0x803: // P2R
        b.R(16, WRITE);
        b.R(24, READ);
        AllPredicates(b, READ);
        return true;
    case 0x804: { // R2P: the predicates the mask names are written, the others are left untouched
        const u32 mask{b.Bits(32, 32)};
        b.R(24, READ);
        if (mask > 0xff) {
            // nvdisasm shows an eight-bit mask (0xff is its default); higher bits have no
            // reference, so every predicate may be read and written.
            AllPredicates(b, READ);
            AllPredicates(b, WRITE);
            return true;
        }
        MaskedPredicates(b, mask, WRITE);
        return true;
    }
    case 0x805: // CS2R
        b.R(16, WRITE, b.Bit(80) ? 2 : 1);
        return true;
    case 0x806: // VOTE
        b.R(16, WRITE);
        b.P(81, WRITE);
        b.P(87, READ);
        return true;
    case 0x886: // VOTEU
        b.UR(16, WRITE);
        b.UP(81, WRITE);
        b.P(87, READ);
        return true;
    case 0x81c: // PLOP3
        b.P(81, WRITE);
        b.P(84, WRITE);
        b.P(87, READ);
        b.P(77, READ);
        b.Pred(b.Bit(67), 68, READ);
        return true;
    case 0x822: // FSWZADD
        b.R(16, WRITE);
        b.R(24, READ);
        b.R(64, READ);
        return true;
    case 0x919: // S2R
        b.R(16, WRITE);
        return true;
    case 0x9c3: // S2UR
        b.UR(16, WRITE);
        return true;
    case 0x923: // ISBERD
        b.R(16, WRITE);
        b.R(24, READ);
        return true;
    case 0x925: // PIXLD
        b.R(16, WRITE);
        b.P(81, WRITE);
        return true;
    case 0x34e: // LEPC
        b.R(16, WRITE, 2);
        return true;
    case 0x357: // BMOV from a register pair
        b.R(32, READ, 2);
        return true;
    case 0x321: // ALD
        b.R(16, WRITE, b.Bits(74, 2) + 1);
        b.R(24, READ);
        b.R(32, READ);
        return true;
    case 0x322: // AST
        b.R(24, READ);
        b.R(32, READ, b.Bits(74, 2) + 1);
        b.R(64, READ);
        return true;
    case 0x526: // IPA with a uniform byte offset
        b.UR(24, READ);
        [[fallthrough]];
    case 0x326: // IPA
        b.R(16, WRITE);
        b.P(81, WRITE);
        if (b.Bits(76, 2) == 2) {
            b.R(32, READ);
        }
        return true;
    case 0x3c2: // R2UR
        b.UR(16, WRITE);
        b.P(81, WRITE);
        b.R(24, READ);
        return true;
    case 0x3c4: // REDUX
        b.UR(16, WRITE);
        b.R(24, READ);
        return true;
    case 0x3a1: // MATCH: .ANY (79) writes a lane mask, .ALL the mask and a predicate
        // .U64 (73) compares a register pair.
        b.R(16, WRITE);
        if (!b.Bit(79)) {
            b.P(81, WRITE);
        }
        b.R(24, READ, b.Bit(73) ? 2 : 1);
        return true;
    case 0x23a: // MOVM
        b.R(16, WRITE);
        b.R(24, READ);
        return true;
    case 0x23c: // HMMA: .16816 (75) reads four A and two B registers, .1688 two and one
        b.R(16, WRITE, 2);
        b.R(24, READ, b.Bit(75) ? 4 : 2);
        b.R(32, READ, b.Bit(75) ? 2 : 1);
        b.R(64, READ, 2);
        return true;
    case 0x389: // SHFL
    case 0x589:
    case 0x989:
    case 0xf89:
        b.R(16, WRITE);
        b.P(81, WRITE);
        b.R(24, READ);
        if (b.Opcode() == 0x389 || b.Opcode() == 0x589) {
            b.R(32, READ);
        }
        if (b.Opcode() == 0x389 || b.Opcode() == 0x989) {
            b.R(64, READ);
        }
        return true;
    case 0x947: // BRA: the condition beside the guard
    case 0x94d: // EXIT
    case 0x942: // BREAK
        b.P(87, READ);
        return true;
    case 0x949: // BRX
    case 0x950: // RET
        b.R(24, READ);
        return true;
    case 0x958: // BRXU
        b.UR(24, READ);
        return true;
    case 0x918: // NOP
    case 0x91a: // DEPBAR
    case 0x941: // BSYNC
    case 0x944: // CALL
    case 0x945: // BSSY
    case 0x946: // YIELD
    case 0x948: // WARPSYNC
    case 0x957: // BMOV of an immediate
    case 0x95b: // KILL
    case 0x992: // MEMBAR
    case 0x9ab: // ERRBAR
    case 0xb1d: // BAR
        return true;
    default:
        return false;
    }
}

bool IsTexture(u32 opcode) noexcept {
    const u32 low{opcode & 0xff};
    switch (opcode & 0xf00) {
    case 0xb00:
    case 0xf00:
        return low >= 0x60 && low <= 0x6f && (low - 0x60) % 3 == 0;
    case 0x300:
        return low >= 0x61 && low <= 0x70 && (low - 0x61) % 3 == 0;
    default:
        return false;
    }
}

bool IsSurface(u32 opcode) noexcept {
    switch (opcode) {
    case 0x394:
    case 0x3a0:
    case 0x593:
    case 0x59f:
    case 0x998:
    case 0x99c:
    case 0xb97:
    case 0xb9b:
    case 0xb9d:
    case 0xf9b:
        return true;
    default:
        return false;
    }
}

bool IsMemory(u32 opcode) noexcept {
    switch (opcode) {
    case 0x381:
    case 0x981:
    case 0x386:
    case 0x986:
    case 0x98e:
    case 0x3a8:
    case 0x9a8:
    case 0x3a9:
    case 0x983:
    case 0x984:
    case 0x83b:
    case 0x387:
    case 0x987:
    case 0x388:
    case 0x988:
    case 0x38c:
    case 0xf8c:
    case 0xb82:
    case 0xab9:
    case 0xabb:
        return true;
    default:
        return false;
    }
}

/// Special registers every lane of a warp reads the same: the work group's number and size.
bool IsUniformSpecialRegister(u32 number) noexcept {
    return number >= 0x25 && number <= 0x28;
}

Effects MemoryEffects(u32 opcode) {
    Effects effects;
    const auto set{[&effects](MemoryClass memory, MemoryAccess access) {
        effects.memory = memory;
        effects.access = access;
        effects.varying_result = access != MemoryAccess::Store && memory != MemoryClass::Constant;
    }};
    switch (opcode) {
    case 0x381:
    case 0x981:
        set(MemoryClass::Global, MemoryAccess::Load);
        break;
    case 0x386:
    case 0x986:
        set(MemoryClass::Global, MemoryAccess::Store);
        break;
    case 0x98e:
    case 0x3a8:
    case 0x9a8:
    case 0x3a9:
        set(MemoryClass::Global, MemoryAccess::Atomic);
        break;
    case 0x983:
        set(MemoryClass::Local, MemoryAccess::Load);
        break;
    case 0x387:
    case 0x987:
        set(MemoryClass::Local, MemoryAccess::Store);
        break;
    case 0x984:
    case 0x83b:
        set(MemoryClass::Shared, MemoryAccess::Load);
        break;
    case 0x388:
    case 0x988:
        set(MemoryClass::Shared, MemoryAccess::Store);
        break;
    case 0x38c:
    case 0xf8c:
        set(MemoryClass::Shared, MemoryAccess::Atomic);
        break;
    case 0xb82:
    case 0xab9:
    case 0xabb:
        set(MemoryClass::Constant, MemoryAccess::Load);
        break;
    case 0x998:
    case 0xb97:
        set(MemoryClass::Image, MemoryAccess::Load);
        break;
    case 0x99c:
    case 0xb9b:
    case 0xf9b:
    case 0xb9d:
        set(MemoryClass::Image, MemoryAccess::Store);
        break;
    case 0x394:
    case 0x593:
    case 0x3a0:
    case 0x59f:
        set(MemoryClass::Image, MemoryAccess::Atomic);
        break;
    case 0x321: // ALD
    case 0x326: // IPA
    case 0x526: // IPA with a uniform byte offset
    case 0x923: // ISBERD
    case 0x925: // PIXLD
        set(MemoryClass::Attribute, MemoryAccess::Load);
        break;
    case 0x322: // AST
    case 0x324: // OUT
    case 0x924:
        set(MemoryClass::Attribute, MemoryAccess::Store);
        effects.varying_result = true;
        break;
    default:
        break;
    }
    return effects;
}

Effects TextureEffects(const Instruction& instruction, u32 opcode) {
    const bool is_register_form{(opcode & 0xf00) == 0x300};
    const u32 kind{((opcode & 0xff) - (is_register_form ? 0x61U : 0x60U)) / 3};
    const u32 lod{instruction.Bits(87, 3)};
    Effects effects;
    effects.memory = MemoryClass::Texture;
    effects.access = MemoryAccess::Load;
    effects.varying_result = true;
    // TEX with the level left to the hardware or only biased, and TMML.
    effects.implicit_derivative = (kind == 0 && (lod == 0 || lod == 2)) || kind == 3;
    return effects;
}
} // Anonymous namespace

bool HasUniformGuard(u32 opcode) noexcept {
    switch (opcode) {
    case 0x9c3: // S2UR
    case 0xab9: // ULDC
    case 0xabb:
    case 0x89c: // UPLOP3
        return true;
    default:
        break;
    }
    if (IsMemory(opcode) || IsTexture(opcode) || IsSurface(opcode)) {
        return false;
    }
    const AluRow* const row{FindAlu(opcode)};
    return row && (row->flags & Uniform) != 0;
}

std::optional<u32> GuardSlot(const Instruction& instruction) noexcept {
    const Guard guard{GuardOf(instruction)};
    if (guard.index == PT) {
        return std::nullopt;
    }
    return (HasUniformGuard(OpcodeOf(instruction)) ? Slot::UP : Slot::P) + guard.index;
}

Operands OperandsOf(const Instruction& instruction, const Form& form) {
    Builder builder{instruction};
    const u32 opcode{builder.Opcode()};
    if (IsMemory(opcode)) {
        Memory(builder);
    } else if (IsTexture(opcode)) {
        Texture(builder);
    } else if (IsSurface(opcode)) {
        Surface(builder);
    } else if (!Special(builder)) {
        const AluRow* const row{FindAlu(opcode)};
        // The low nine bits alone do not name an operation: the table's mnemonic has to agree.
        if (row && row->mnemonic == form.mnemonic) {
            Alu(builder, *row);
        } else {
            builder.Unknown();
        }
    }
    Operands result{builder.Finish()};
    if (!result.described) {
        return result;
    }
    const Guard guard{GuardOf(instruction)};
    if (guard.index != PT) {
        const bool is_uniform{HasUniformGuard(opcode)};
        result.fields.push_back(Field{is_uniform ? Bank::UP : Bank::P, 12, guard.index, false});
        result.reads.set((is_uniform ? Slot::UP : Slot::P) + guard.index);
    }
    return result;
}

Effects EffectsOf(const Instruction& instruction) {
    const u32 opcode{OpcodeOf(instruction)};
    if (IsTexture(opcode)) {
        return TextureEffects(instruction, opcode);
    }
    Effects effects{MemoryEffects(opcode)};
    switch (opcode) {
    case 0x947:
        effects.control = Control::Branch;
        break;
    case 0x949:
    case 0x958:
        effects.control = Control::IndirectBranch;
        break;
    case 0x944:
        effects.control = Control::Call;
        break;
    case 0x950:
        effects.control = Control::Return;
        break;
    case 0x94d:
        effects.control = Control::Exit;
        break;
    case 0x95b:
        effects.control = Control::Kill;
        break;
    case 0x945:
        effects.sync = Sync::Bssy;
        break;
    case 0x941:
        effects.sync = Sync::Bsync;
        break;
    case 0x942:
        effects.sync = Sync::Break;
        break;
    case 0x357:
    case 0x957:
    case 0xf55:
    case 0xf56:
        effects.sync = Sync::Bmov;
        break;
    case 0x348:
    case 0x948:
        effects.sync = Sync::WarpSync;
        break;
    case 0x946:
        effects.sync = Sync::Yield;
        break;
    case 0x389: // SHFL
    case 0x589:
    case 0x989:
    case 0xf89:
        effects.lane_crossing = true;
        effects.varying_result = true;
        break;
    case 0x806: // VOTE
    case 0x886: // VOTEU
    case 0x3c2: // R2UR
    case 0x3c4: // REDUX
        effects.lane_crossing = true;
        break;
    case 0x3a1: // MATCH
    case 0x23a: // MOVM
    case 0x23c: // HMMA
    case 0x237: // IMMA
    case 0x83b: // LDSM
        effects.lane_crossing = true;
        effects.varying_result = true;
        break;
    case 0x822: // FSWZADD: the swizzle picks the signs by the lane's place in its quad
        effects.varying_result = true;
        break;
    case 0xb1d: // BAR
        effects.lane_crossing = true;
        effects.memory_barrier = true;
        break;
    case 0x992: // MEMBAR
        effects.memory_barrier = true;
        break;
    case 0x919: // S2R
    case 0x9c3: // S2UR
        effects.varying_result = !IsUniformSpecialRegister(instruction.Bits(72, 8));
        break;
    case 0x805: // CS2R: only the zero register is known to read the same in every lane
        effects.varying_result = instruction.Bits(72, 8) != 0xff;
        break;
    default:
        break;
    }
    return effects;
}

} // namespace Shader::Ampere
