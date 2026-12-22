// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared and local memory, shared atomics and the barriers. Where a field sits was read back from
// a disassembler; what an instruction computes is what lower_to_maxwell.h makes of it, read
// through the Maxwell translator (load_store_local_shared.cpp, atomic_operations_shared_memory.cpp,
// barrier_operations.cpp), in the same IR operations.

#include <algorithm>
#include <optional>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

/// The lowering takes a local access only when its offset and size stay below 8 MiB: its Maxwell
/// words read the offset as 24 signed bits.
constexpr u32 LOCAL_OFFSET_LIMIT = 0x800000;

/// Operations of ATOMS at 87-90, numbered as Maxwell's ATOMS (the lowering passes them through).
constexpr u32 ATOMIC_INC = 3;
constexpr u32 ATOMIC_DEC = 4;
constexpr u32 ATOMIC_EXCH = 8;

/// Bits 87-91 of ATOMS.POPC.INC.32, the only form of 0xf8c the encoding table and the lowering have.
constexpr u32 POPULATION_INCREMENT = 0x1a;

struct AccessSize {
    int bits;
    bool is_signed;
    /// The registers the access spans.
    u32 count;
};

/// The size at 73-75 of a shared or local access: U8, S8, U16, S16, then 32, 64 and 128 bits.
/// Neither nvdisasm nor the Maxwell translator gives 7 a size.
AccessSize SizeOf(Context& c) {
    switch (c.Bits(73, 3)) {
    case 0:
        return {8, false, 1};
    case 1:
        return {8, true, 1};
    case 2:
        return {16, false, 1};
    case 3:
        return {16, true, 1};
    case 4:
        return {32, false, 1};
    case 5:
        return {64, false, 2};
    case 6:
        return {128, false, 4};
    default:
        c.Refuse("memory access of size 7");
        return {32, false, 1};
    }
}

/// Bits 92-104 and 126-127 hold nothing these instructions read.
void RequireUnusedHighBits(Context& c) {
    c.RequireClear(92, 13, "bits 92-104 of a memory instruction");
    c.RequireClear(126, 2, "bits 126-127 of a memory instruction");
}

/// The registers of a vector access start at a multiple of their count, as the Maxwell translator
/// requires, and end below the zero register unless they start there.
void RequireRun(Context& c, u32 first, u32 count) {
    if (count == 1 || first == RZ) {
        return;
    }
    if (first % count != 0) {
        c.Refuse("register vector that does not start at a multiple of its length");
    }
    if (first + count > RZ) {
        c.Refuse("register vector that reaches RZ");
    }
}

s32 SignExtend(u32 field, u32 bits) {
    const u32 sign{1U << (bits - 1)};
    return static_cast<s32>((field ^ sign) - sign);
}

/// The uniform register field at `bit` when the form has one.
std::optional<u32> UniformField(Context& c, bool is_present, u32 bit) {
    if (!is_present) {
        return std::nullopt;
    }
    return c.Bits(bit, 6);
}

/// Ra scaled by the stride at 78-79 (.X4, .X8 and .X16 shift it by 2, 3 and 4), plus a uniform
/// register when the form names one; nothing when no register takes part. nvdisasm puts the scale
/// on Ra alone, and the lowering adds the uniform register to the shifted Ra.
std::optional<IR::U32> SharedBase(Context& c, std::optional<u32> uniform) {
    const u32 base_register{c.Bits(24, 8)};
    const u32 stride{c.Bits(78, 2)};
    std::optional<IR::U32> base;
    if (base_register != RZ) {
        IR::U32 scaled{c.R(base_register)};
        if (stride != 0) {
            scaled = IR::U32{c.ir.ShiftLeftLogical(scaled, c.Imm(stride + 1))};
        }
        base = scaled;
    }
    if (uniform && *uniform != URZ) {
        const IR::U32 term{c.UR(*uniform)};
        base = base ? IR::U32{c.ir.IAdd(*base, term)} : term;
    }
    return base;
}

/// The byte address of a shared access. Beside a register the offset at 40-63 is signed; alone it
/// is an absolute address, unsigned (Offset and AtomsOffset of the Maxwell translator; nvdisasm
/// prints both ways).
IR::U32 SharedAddress(Context& c, std::optional<u32> uniform) {
    const u32 field{c.Bits(40, 24)};
    const std::optional<IR::U32> base{SharedBase(c, uniform)};
    if (!base) {
        return c.Imm(field);
    }
    const s32 offset{SignExtend(field, 24)};
    if (offset == 0) {
        return *base;
    }
    return IR::U32{c.ir.IAdd(*base, c.Imm(static_cast<u32>(offset)))};
}

/// The registers a store writes out: one, or a vector of two or four.
IR::Value StoreData(Context& c, u32 first, u32 count) {
    switch (count) {
    case 2:
        return c.ir.CompositeConstruct(c.R(first), c.R(first + 1));
    case 4:
        return c.ir.CompositeConstruct(c.R(first), c.R(first + 1), c.R(first + 2), c.R(first + 3));
    default:
        return c.R(first);
    }
}

void Lds(Context& c) {
    const AccessSize size{SizeOf(c)};
    // Bit 91 adds the uniform register at 32-37; without it the field holds nothing.
    const bool has_uniform{c.Bit(91)};
    if (has_uniform) {
        c.RequireClear(38, 2, "bits above the uniform register of a shared load");
    } else {
        c.RequireClear(32, 8, "field beside the address of a shared load");
    }
    c.RequireClear(64, 8, "register field at 64 of a shared load");
    c.RequireOnly(Modifier(73, 3) | Modifier(78, 2));
    RequireUnusedHighBits(c);
    const u32 dest{c.Bits(16, 8)};
    RequireRun(c, dest, size.count);
    const IR::U32 address{SharedAddress(c, UniformField(c, has_uniform, 32))};
    const IR::Value value{c.ir.LoadShared(size.bits, size.is_signed, address)};
    if (size.count == 1) {
        c.SetR(dest, IR::U32{value});
        return;
    }
    for (u32 element = 0; element < size.count; ++element) {
        c.SetR(dest + element, IR::U32{c.ir.CompositeExtract(value, element)});
    }
}

void Sts(Context& c) {
    const AccessSize size{SizeOf(c)};
    // 0x988 is the form with a uniform register at 64-69: nvdisasm takes it only with bit 91 set
    // and 0x388 only with bit 91 clear.
    const bool has_uniform{c.Opcode() == 0x988};
    if (c.Bit(91) != has_uniform) {
        c.Refuse("bit 91 that does not match the form of a shared store");
    }
    c.RequireClear(16, 8, "field beside the address of a shared store");
    if (has_uniform) {
        c.RequireClear(70, 2, "bits above the uniform register of a shared store");
    } else {
        c.RequireClear(64, 8, "field beside the address of a shared store");
    }
    c.RequireOnly(Modifier(73, 3) | Modifier(78, 2));
    RequireUnusedHighBits(c);
    const u32 data{c.Bits(32, 8)};
    RequireRun(c, data, size.count);
    const IR::U32 address{SharedAddress(c, UniformField(c, has_uniform, 64))};
    const IR::Value value{StoreData(c, data, size.count)};
    if (size.bits == 32) {
        c.StoreShared(address, IR::U32{value});
        return;
    }
    c.Defer([&ir = c.ir, bits = size.bits, address, value] { ir.WriteShared(bits, address, value); });
}

/// Bits 84-86 of a local access hold its cache operation: 1 is the default and 3 .LU (nvdisasm).
/// The lowering takes .LU on loads only, as a hint the result does not depend on.
void RequireLocalCache(Context& c, bool is_load) {
    const u32 cache{c.Bits(84, 3)};
    const bool is_last_use_load{is_load && cache == 3};
    if (cache != 1 && !is_last_use_load) {
        c.Refuse("local access with a cache operation");
    }
}

/// The offset at 40-63 of a local access: unsigned, aligned to the bytes of one register of the
/// access, and with the whole access below 8 MiB, as the lowering takes it.
u32 LocalOffset(Context& c, const AccessSize& size) {
    const u32 offset{c.Bits(40, 24)};
    const u32 register_bytes{std::min(static_cast<u32>(size.bits) / 8, 4U)};
    if (offset % register_bytes != 0) {
        c.Refuse("misaligned local memory offset");
    }
    if (offset + register_bytes * size.count > LOCAL_OFFSET_LIMIT) {
        c.Refuse("local memory offset at or past 8 MiB");
    }
    return offset;
}

/// The bytes of local memory the program has. Without an environment there is no such size.
std::optional<u32> LocalMemorySize(Context& c) {
    Environment* const env{c.Env("local memory without an environment")};
    if (env == nullptr) {
        return std::nullopt;
    }
    return env->LocalMemorySize();
}

/// Ra plus a uniform register when the form names one; nothing when no register takes part. The
/// lowering adds the uniform register first.
std::optional<IR::U32> LocalBase(Context& c, std::optional<u32> uniform) {
    const u32 base_register{c.Bits(24, 8)};
    std::optional<IR::U32> base;
    if (base_register != RZ) {
        base = c.R(base_register);
    }
    if (uniform && *uniform != URZ) {
        const IR::U32 term{c.UR(*uniform)};
        base = base ? IR::U32{c.ir.IAdd(term, *base)} : term;
    }
    return base;
}

/// The byte address of one register of a local access: the lowering splits a vector into one
/// access a register, four bytes apart.
IR::U32 LocalAddress(Context& c, const std::optional<IR::U32>& base, u32 offset) {
    if (!base) {
        return c.Imm(offset);
    }
    if (offset == 0) {
        return *base;
    }
    return IR::U32{c.ir.IAdd(*base, c.Imm(offset))};
}

/// The word that holds a byte address (WordOffset of the Maxwell translator).
IR::U32 LocalWord(Context& c, const IR::U32& address) {
    if (address.IsImmediate()) {
        return c.Imm(address.U32() / 4);
    }
    return IR::U32{c.ir.ShiftRightArithmetic(address, c.Imm(2))};
}

/// The bit where a byte or a half word starts in its word (ByteOffset and ShortOffset).
IR::U32 LocalBit(Context& c, const IR::U32& address, int bits) {
    const u32 mask{bits == 8 ? 24U : 16U};
    const IR::U32 bit_address{c.ir.ShiftLeftLogical(address, c.Imm(3))};
    return c.ir.BitwiseAnd(bit_address, c.Imm(mask));
}

/// A word of local memory, zero at and past the program's size (LoadLocal of the translator).
IR::U32 LoadLocalWord(Context& c, const IR::U32& address, u32 local_size) {
    const IR::U1 is_inside{c.ir.ILessThan(address, c.Imm(local_size), false)};
    const IR::U32 word{c.ir.LoadLocal(LocalWord(c, address))};
    return IR::U32{c.ir.Select(is_inside, word, c.Imm(0))};
}

/// The Maxwell translator drops a store at a known address past the program's local memory.
bool IsDroppedStore(const IR::U32& address, u32 local_size) {
    return address.IsImmediate() && address.U32() >= local_size;
}

void StoreLocalWord(Context& c, const IR::U32& address, const IR::U32& value, u32 local_size) {
    if (IsDroppedStore(address, local_size)) {
        return;
    }
    const IR::U32 word{LocalWord(c, address)};
    c.Defer([&ir = c.ir, word, value] { ir.WriteLocal(word, value); });
}

/// A byte or a half word merged into the word that holds it.
void StoreLocalPart(Context& c, const IR::U32& address, const IR::U32& value, int bits,
                    u32 local_size) {
    if (IsDroppedStore(address, local_size)) {
        return;
    }
    const IR::U32 word{LocalWord(c, address)};
    const IR::U32 bit{LocalBit(c, address, bits)};
    const IR::U32 count{c.Imm(static_cast<u32>(bits))};
    c.Defer([&ir = c.ir, word, bit, count, value] {
        const IR::U32 merged{ir.BitFieldInsert(ir.LoadLocal(word), value, bit, count)};
        ir.WriteLocal(word, merged);
    });
}

void Ldl(Context& c) {
    const AccessSize size{SizeOf(c)};
    // Bit 91 adds the uniform register at 32-37; without it the field holds nothing.
    const bool has_uniform{c.Bit(91)};
    if (has_uniform) {
        c.RequireClear(38, 2, "bits above the uniform register of a local load");
    } else {
        c.RequireClear(32, 8, "field beside the address of a local load");
    }
    c.RequireClear(64, 8, "register field at 64 of a local load");
    c.RequireOnly(Modifier(73, 3) | Modifier(84, 2));
    RequireLocalCache(c, true);
    RequireUnusedHighBits(c);
    const u32 dest{c.Bits(16, 8)};
    if (dest == RZ) {
        // The lowering refuses it.
        c.Refuse("local load into RZ");
    }
    RequireRun(c, dest, size.count);
    const u32 offset{LocalOffset(c, size)};
    const std::optional<u32> local_size{LocalMemorySize(c)};
    if (!local_size) {
        return;
    }
    const std::optional<IR::U32> base{LocalBase(c, UniformField(c, has_uniform, 32))};
    if (size.bits < 32) {
        const IR::U32 address{LocalAddress(c, base, offset)};
        const IR::U32 word{LoadLocalWord(c, address, *local_size)};
        const IR::U32 bit{LocalBit(c, address, size.bits)};
        const IR::U32 count{c.Imm(static_cast<u32>(size.bits))};
        c.SetR(dest, c.ir.BitFieldExtract(word, bit, count, size.is_signed));
        return;
    }
    for (u32 index = 0; index < size.count; ++index) {
        const IR::U32 address{LocalAddress(c, base, offset + 4 * index)};
        c.SetR(dest + index, LoadLocalWord(c, address, *local_size));
    }
}

void Stl(Context& c) {
    const AccessSize size{SizeOf(c)};
    // 0x987 is the form with a uniform register at 64-69: nvdisasm takes it only with bit 91 set
    // and 0x387 only with bit 91 clear.
    const bool has_uniform{c.Opcode() == 0x987};
    if (c.Bit(91) != has_uniform) {
        c.Refuse("bit 91 that does not match the form of a local store");
    }
    c.RequireClear(16, 8, "field beside the address of a local store");
    if (has_uniform) {
        c.RequireClear(70, 2, "bits above the uniform register of a local store");
    } else {
        c.RequireClear(64, 8, "field beside the address of a local store");
    }
    c.RequireOnly(Modifier(73, 3) | Modifier(84));
    RequireLocalCache(c, false);
    RequireUnusedHighBits(c);
    const u32 data{c.Bits(32, 8)};
    RequireRun(c, data, size.count);
    const u32 offset{LocalOffset(c, size)};
    const std::optional<u32> local_size{LocalMemorySize(c)};
    if (!local_size) {
        return;
    }
    const std::optional<IR::U32> base{LocalBase(c, UniformField(c, has_uniform, 64))};
    if (size.bits < 32) {
        const IR::U32 address{LocalAddress(c, base, offset)};
        StoreLocalPart(c, address, c.R(data), size.bits, *local_size);
        return;
    }
    for (u32 index = 0; index < size.count; ++index) {
        const IR::U32 address{LocalAddress(c, base, offset + 4 * index)};
        StoreLocalWord(c, address, c.R(data + index), *local_size);
    }
}

/// The shared atomic of an operation at 87-90 (ApplyAtomsOp of the Maxwell translator).
IR::U32 SharedAtomic(IR::IREmitter& ir, u32 operation, const IR::U32& address,
                     const IR::U32& value, bool is_signed) {
    switch (operation) {
    case 0:
        return ir.SharedAtomicIAdd(address, value);
    case 1:
        return ir.SharedAtomicIMin(address, value, is_signed);
    case 2:
        return ir.SharedAtomicIMax(address, value, is_signed);
    case ATOMIC_INC:
        return ir.SharedAtomicInc(address, value);
    case ATOMIC_DEC:
        return ir.SharedAtomicDec(address, value);
    case 5:
        return ir.SharedAtomicAnd(address, value);
    case 6:
        return ir.SharedAtomicOr(address, value);
    case 7:
        return ir.SharedAtomicXor(address, value);
    default:
        return IR::U32{ir.SharedAtomicExchange(address, value)};
    }
}

void Atoms(Context& c) {
    // Bits 73-74 hold the size: U32, S32 and 64 bits (nvdisasm). The lowering passes U32 and S32.
    if (c.Bit(74)) {
        c.Refuse("shared atomic of 64 bits");
    }
    const bool is_signed{c.Bit(73)};
    const u32 operation{c.Bits(87, 4)};
    if (operation > ATOMIC_EXCH) {
        c.Refuse("shared atomic operation past EXCH");
    }
    // No reference says what a sign does to INC and DEC; the Maxwell translator drops it.
    if (is_signed && (operation == ATOMIC_INC || operation == ATOMIC_DEC)) {
        c.Refuse("signed shared increment or decrement");
    }
    c.RequireClear(64, 8, "field beside the operands of a shared atomic");
    c.RequireOnly(Modifier(73) | Modifier(87, 4));
    c.RequireClear(91, 1, "bit 91 of a shared atomic");
    RequireUnusedHighBits(c);
    if (c.Bits(40, 24) % 4 != 0) {
        c.Refuse("misaligned shared atomic offset");
    }
    const IR::U32 address{SharedAddress(c, std::nullopt)};
    const IR::U32 value{c.R(c.Bits(32, 8))};
    const u32 dest{c.Bits(16, 8)};
    c.Defer([&c, operation, address, value, is_signed, dest] {
        c.SetR(dest, SharedAtomic(c.ir, operation, address, value, is_signed));
    });
}

void AtomsPopulationIncrement(Context& c) {
    // The lowering takes no returned value, nothing at 32-39 and URZ as the uniform register at
    // 64-69 of the address.
    if (c.Bits(16, 8) != RZ) {
        c.Refuse("returned value of a shared population increment");
    }
    c.RequireClear(32, 8, "register field at 32 of a shared population increment");
    if (c.Bits(64, 6) != URZ) {
        c.Refuse("uniform register in the address of a shared population increment");
    }
    c.RequireClear(70, 2, "bits above the uniform register of a shared population increment");
    if (c.Bits(87, 5) != POPULATION_INCREMENT) {
        c.Refuse("shared atomic of 0xf8c other than POPC.INC.32");
    }
    c.RequireOnly(Modifier(78, 2) | Modifier(88) | Modifier(90));
    RequireUnusedHighBits(c);
    if (c.Bits(40, 24) % 4 != 0) {
        c.Refuse("misaligned shared atomic offset");
    }
    const IR::U32 address{SharedAddress(c, std::nullopt)};
    const IR::U32 one{c.Imm(1)};
    // Each lane that runs it adds one, so the lanes together add their population: what the
    // lowering's ATOMS.ADD of 1 in every lane leaves in memory.
    c.Defer([&ir = c.ir, address, one] {
        static_cast<void>(ir.SharedAtomicIAdd(address, one));
    });
}

/// BAR.SYNC 0x0: the work group waits for all its threads (BAR of the Maxwell translator, Sync
/// with both immediates zero). Bit 80, .DEFER_BLOCKING, is the same barrier in the lowering.
void Bar(Context& c) {
    // The barrier number and thread count sit in 32-63 and the mode in 77-79 (.ARV, .RED.POPC,
    // .SYNCALL): BAR.SYNC 0x0 has them all zero.
    c.RequireClear(16, 16, "register fields of a work group barrier");
    c.RequireClear(32, 32, "barrier number or thread count");
    c.RequireClear(64, 8, "bits 64-71 of a work group barrier");
    c.RequireOnly(Modifier(80));
    c.RequireClear(91, 1, "bit 91 of a work group barrier");
    RequireUnusedHighBits(c);
    // The lowering takes an unguarded barrier only: every thread of the work group meets it.
    if (c.Bits(12, 4) != PT) {
        c.Refuse("work group barrier under a guard");
    }
    c.Defer([&ir = c.ir] { ir.Barrier(); });
}

void Membar(Context& c) {
    // The scope sits in 76-78 (CTA, SM, GPU, SYS and VC are 0, 1, 2, 3 and 5) and what is ordered
    // in 79-80, where zero is .SC: the only form the lowering takes.
    c.RequireClear(16, 16, "register fields of a memory barrier");
    c.RequireClear(32, 32, "operand word of a memory barrier");
    c.RequireClear(64, 8, "bits 64-71 of a memory barrier");
    c.RequireOnly(Modifier(76, 3));
    c.RequireClear(91, 1, "bit 91 of a memory barrier");
    RequireUnusedHighBits(c);
    switch (c.Bits(76, 3)) {
    case 0:
        c.Defer([&ir = c.ir] { ir.WorkgroupMemoryBarrier(); });
        return;
    case 2:
    case 3:
    case 5:
        // The lowering gives GPU, SYS and VC a Maxwell scope above CTA: a device barrier.
        c.Defer([&ir = c.ir] { ir.DeviceMemoryBarrier(); });
        return;
    default:
        c.Refuse("memory barrier of scope SM or of a scope nvdisasm does not name");
        return;
    }
}

void Errbar(Context& c) {
    c.RequireClear(16, 16, "register fields of an error barrier");
    c.RequireClear(32, 32, "operand word of an error barrier");
    c.RequireClear(64, 32, "bits 64-95 of an error barrier");
    RequireUnusedHighBits(c);
    // The lowering emits a Maxwell MEMBAR.GL, which the translator makes a device barrier.
    c.Defer([&ir = c.ir] { ir.DeviceMemoryBarrier(); });
}

} // Anonymous namespace

bool EmitMemory(Context& c) {
    switch (c.Opcode()) {
    case 0x984:
        Lds(c);
        return true;
    case 0x388:
    case 0x988:
        Sts(c);
        return true;
    case 0x983:
        Ldl(c);
        return true;
    case 0x387:
    case 0x987:
        Stl(c);
        return true;
    case 0x38c:
        Atoms(c);
        return true;
    case 0xf8c:
        AtomsPopulationIncrement(c);
        return true;
    case 0x38d:
        c.Refuse("shared compare-and-swap");
        return true;
    case 0xb1d:
        Bar(c);
        return true;
    case 0x31d:
    case 0x51d:
    case 0x91d:
        c.Refuse("work group barrier with a register operand");
        return true;
    case 0x992:
        Membar(c);
        return true;
    case 0x9ab:
        Errbar(c);
        return true;
    case 0x98f:
    case 0x990:
        c.Refuse("cache control");
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
