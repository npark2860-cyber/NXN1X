// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Constant buffer loads into general and uniform registers, and the move of a register into a
// uniform register. Where a field sits was read back from a disassembler; what an instruction
// computes is what lower_to_maxwell.h makes of it, read through the Maxwell translator
// (load_constant.cpp, the MOV of a constant, VOTE, FLO and SHFL), in the same IR operations: the
// storage buffer pass finds descriptors by their constant buffer reads, and the texture and
// storage buffer passes look through the shuffle a register-to-uniform move makes.

#include <optional>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// A direct offset at or above it reads below the bank: nvdisasm prints the field signed.
constexpr u32 NEGATIVE_OFFSET = 0x8000;

/// LDC's mode at 78-79 that the Maxwell translator also has: .IS, the segmented address.
constexpr u32 SEGMENTED_MODE = 2;

struct ConstantSize {
    u32 bits;
    bool is_signed;
    /// The bytes read, which a direct offset is aligned to.
    u32 bytes;
};

/// A constant buffer word as the IR reads it.
struct ConstantSlot {
    IR::U32 binding;
    IR::U32 offset;
};

/// What a load gives: a word, or the two words of a 64-bit load.
struct LoadedWords {
    IR::U32 low;
    std::optional<IR::U32> high;
};

/// The size at 73-75 of a constant load: U8, S8, U16, S16, 32 and 64 bits. nvdisasm names 6 and
/// 7 INVALID.
ConstantSize SizeOf(Context& c) {
    switch (c.Bits(73, 3)) {
    case 0:
        return {8, false, 1};
    case 1:
        return {8, true, 1};
    case 2:
        return {16, false, 2};
    case 3:
        return {16, true, 2};
    case 4:
        return {32, false, 4};
    case 5:
        return {64, false, 8};
    default:
        c.Refuse("constant load of size 6 or 7");
        return {32, false, 4};
    }
}

/// Bits 92-104 and 126-127 hold nothing these instructions read.
void RequireUnusedHighBits(Context& c) {
    c.RequireClear(92, 13, "bits 92-104 of a constant load or uniform move");
    c.RequireClear(126, 2, "bits 126-127 of a constant load or uniform move");
}

/// The destination of a 64-bit load: an even register with its pair below the zero register. The
/// lowering refuses the zero register itself.
void RequirePair(Context& c, u32 first, u32 zero) {
    if (first == zero) {
        c.Refuse("64-bit constant load into a zero register");
        return;
    }
    if (first % 2 != 0) {
        c.Refuse("64-bit constant load into an odd register");
    }
    if (first + 2 > zero) {
        c.Refuse("64-bit constant load whose pair reaches a zero register");
    }
}

s32 SignExtend(u32 field, u32 bits) {
    const u32 sign{1U << (bits - 1)};
    return static_cast<s32>((field ^ sign) - sign);
}

/// The offset at 38-53 added to an index: signed beside it (load_constant.cpp; nvdisasm prints it
/// so).
IR::U32 IndexedOffset(Context& c, const IR::U32& index) {
    const s32 offset{SignExtend(c.Bits(38, 16), 16)};
    if (offset == 0) {
        return index;
    }
    return IR::U32{c.ir.IAdd(index, c.Imm(static_cast<u32>(offset)))};
}

/// The word of a load without an index: the bank at 54-58 and the offset at 38-53 as the host
/// binds them, push constants in their slot of bank 17.
std::optional<ConstantSlot> DirectSlot(Context& c, const ConstantSize& size) {
    const u32 offset{c.Bits(38, 16)};
    if (offset >= NEGATIVE_OFFSET) {
        c.Refuse("direct constant load at a negative offset");
        return std::nullopt;
    }
    if (offset % size.bytes != 0) {
        c.Refuse("misaligned direct constant load");
        return std::nullopt;
    }
    const std::optional<ConstantAddress> address{HostConstant(c.Bits(54, 5), offset, size.bytes)};
    if (!address) {
        c.Refuse("constant buffer word the host does not bind");
        return std::nullopt;
    }
    return ConstantSlot{c.Imm(address->bank), c.Imm(address->offset)};
}

/// The word of a load indexed by a register. The host packs the push constant banks into one,
/// where an index past a slot would read the next bank's words: those loads are refused.
std::optional<ConstantSlot> IndexedSlot(Context& c, const IR::U32& index) {
    const u32 bank{c.Bits(54, 5)};
    if (bank >= PUSH_CONSTANT_FIRST_BANK && bank <= PUSH_CONSTANT_LAST_BANK) {
        c.Refuse("indexed load from a push constant bank");
        return std::nullopt;
    }
    if (bank >= HOST_BANK_COUNT) {
        c.Refuse("constant bank the host does not bind");
        return std::nullopt;
    }
    return ConstantSlot{c.Imm(bank), IndexedOffset(c, index)};
}

/// .IS: the index plus the offset is a flat address whose high half counts banks from the one at
/// 54-58 (Slot of load_constant.cpp, mode IS). The lowering takes it for the host's banks only.
std::optional<ConstantSlot> SegmentedSlot(Context& c, const IR::U32& index) {
    const u32 bank{c.Bits(54, 5)};
    if (bank >= HOST_BANK_COUNT) {
        c.Refuse("segmented constant load from a bank the host does not bind");
        return std::nullopt;
    }
    const IR::U32 flat{IndexedOffset(c, index)};
    const IR::U32 bank_step{c.ir.BitFieldExtract(flat, c.Imm(16), c.Imm(16))};
    const IR::U32 offset{c.ir.BitFieldExtract(flat, c.Imm(0), c.Imm(16))};
    return ConstantSlot{IR::U32{c.ir.IAdd(bank_step, c.Imm(bank))}, offset};
}

LoadedWords Load(Context& c, const ConstantSlot& slot, const ConstantSize& size) {
    const IR::Value value{c.ir.GetCbuf(slot.binding, slot.offset, size.bits, size.is_signed)};
    if (size.bits != 64) {
        return {IR::U32{value}, std::nullopt};
    }
    return {IR::U32{c.ir.CompositeExtract(value, 0)}, IR::U32{c.ir.CompositeExtract(value, 1)}};
}

void Ldc(Context& c) {
    const ConstantSize size{SizeOf(c)};
    // .IL (1) and .ISL (3) have no reference beside their names in nvdisasm.
    const u32 mode{c.Bits(78, 2)};
    if (mode != 0 && mode != SEGMENTED_MODE) {
        c.Refuse("constant load in mode .IL or .ISL");
    }
    c.RequireClear(32, 6, "bits 32-37 of a constant load");
    c.RequireClear(59, 5, "bits 59-63 of a constant load");
    c.RequireClear(64, 8, "bits 64-71 of a constant load");
    c.RequireOnly(Modifier(73, 3) | Modifier(78, 2));
    c.RequireClear(91, 1, "bit 91 of a constant load");
    RequireUnusedHighBits(c);
    const u32 dest{c.Bits(16, 8)};
    if (size.bits == 64) {
        RequirePair(c, dest, RZ);
    }
    const u32 index{c.Bits(24, 8)};
    std::optional<ConstantSlot> slot;
    if (mode == SEGMENTED_MODE) {
        slot = SegmentedSlot(c, c.R(index));
    } else if (index == RZ) {
        slot = DirectSlot(c, size);
    } else {
        slot = IndexedSlot(c, c.R(index));
    }
    if (!slot || c.IsRefused()) {
        return;
    }
    const LoadedWords words{Load(c, *slot, size)};
    c.SetR(dest, words.low);
    if (words.high) {
        c.SetR(dest + 1, *words.high);
    }
}

void Uldc(Context& c) {
    const bool is_indexed{c.Opcode() == 0xabb};
    if (!is_indexed && c.Bit(91)) {
        // cx[URn][offset]: the uniform pair holds the address and size of a buffer in memory.
        c.Refuse("bindless uniform constant load");
        return;
    }
    if (is_indexed && !c.Bit(91)) {
        // nvdisasm takes 0xabb only with bit 91 set.
        c.Refuse("indexed uniform constant load without bit 91");
    }
    const ConstantSize size{SizeOf(c)};
    c.RequireClear(22, 2, "bits above the destination of a uniform constant load");
    if (is_indexed) {
        c.RequireClear(30, 2, "bits above the index of a uniform constant load");
    } else {
        c.RequireClear(24, 8, "index field of a direct uniform constant load");
    }
    c.RequireClear(32, 6, "bits 32-37 of a uniform constant load");
    c.RequireClear(59, 5, "bits 59-63 of a uniform constant load");
    c.RequireClear(64, 8, "bits 64-71 of a uniform constant load");
    c.RequireOnly(Modifier(73, 3));
    RequireUnusedHighBits(c);
    const u32 dest{c.Bits(16, 6)};
    if (dest == URZ) {
        // The lowering refuses it.
        c.Refuse("uniform constant load into URZ");
    }
    if (size.bits == 64) {
        RequirePair(c, dest, URZ);
    }
    const u32 index{is_indexed ? c.Bits(24, 6) : URZ};
    const std::optional<ConstantSlot> slot{index == URZ ? DirectSlot(c, size)
                                                        : IndexedSlot(c, c.UR(index))};
    if (!slot || c.IsRefused()) {
        return;
    }
    const LoadedWords words{Load(c, *slot, size)};
    c.SetUR(dest, words.low);
    if (words.high) {
        c.SetUR(dest + 1, *words.high);
    }
}

/// R2UR: the uniform register takes the value of the first lane that runs the instruction. A
/// guarded one runs in a block of its own, so its lanes are those whose guard holds.
void R2ur(Context& c) {
    // Bits 81-83 name a predicate result and bit 84 is .OR (nvdisasm); the lowering takes PT and
    // no .OR.
    if (c.Bits(81, 3) != PT) {
        c.Refuse("predicate result of a register-to-uniform move");
    }
    c.RequireClear(22, 2, "bits above the destination of a register-to-uniform move");
    c.RequireClear(32, 32, "operand word of a register-to-uniform move");
    c.RequireClear(64, 8, "bits 64-71 of a register-to-uniform move");
    c.RequireOnly(Modifier(81, 3));
    c.RequireClear(91, 1, "bit 91 of a register-to-uniform move");
    RequireUnusedHighBits(c);
    const u32 dest{c.Bits(16, 6)};
    if (dest == URZ) {
        // The lowering refuses it.
        c.Refuse("register-to-uniform move into URZ");
    }
    IR::IREmitter& ir{c.ir};
    const IR::U32 value{c.R(c.Bits(24, 8))};
    // The lowering's sequence: a ballot of the running lanes, its lowest set bit, FLO of that bit
    // and SHFL.IDX from the lane it names.
    const IR::U32 lanes{ir.SubgroupBallot(ir.Imm1(true))};
    const IR::U32 lowest{ir.BitwiseAnd(lanes, IR::U32{ir.INeg(lanes)})};
    const IR::U32 first_lane{ir.FindUMsb(lowest)};
    c.SetUR(dest, ir.ShuffleIndex(value, first_lane, c.Imm(31), c.Imm(0)));
}

} // Anonymous namespace

bool EmitUniform(Context& c) {
    switch (c.Opcode()) {
    case 0xb82:
        Ldc(c);
        return true;
    case 0x582:
        // cx[URn][Rc + offset]: the uniform pair holds the address and size of a buffer in memory.
        c.Refuse("bindless constant load");
        return true;
    case 0xab9:
    case 0xabb:
        Uldc(c);
        return true;
    case 0x3c2:
        R2ur(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
