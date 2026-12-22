// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Single native instructions for the direct frontend's tests, in the encodings the corpus holds.
// A guard is the four bits at 12-15: 7 always, 0-6 a predicate, 8-14 its negation.

#pragma once

#include <initializer_list>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/instruction.h"

namespace AmpereDirect::Words {

using Shader::Ampere::Instruction;

constexpr u32 ALWAYS = 7;

inline Instruction Make(u32 word0, u32 word1, u32 word2, u32 word3) {
    return Instruction{{word0, word1, word2, word3}};
}

/// Writes the 50-bit offset of a relative transfer: bytes from the next instruction.
inline Instruction WithRelative(Instruction instruction, s64 bytes) {
    instruction.words[1] = static_cast<u32>(bytes);
    instruction.words[2] = (instruction.words[2] & ~0x3ffffU) | (static_cast<u32>(bytes >> 32) & 0x3ffff);
    return instruction;
}

inline s64 BytesTo(u32 index, u32 target) {
    return (s64{target} - s64{index} - 1) * 16;
}

/// MOV Rd, immediate
inline Instruction MovImm(u32 reg, u32 value, u32 guard = ALWAYS) {
    return Make(0x00000802 | (guard << 12) | (reg << 16), value, 0xf00, 0x000fca00);
}

/// MOV Rd, Rs
inline Instruction MovReg(u32 dest, u32 source, u32 guard = ALWAYS) {
    return Make(0x00000202 | (guard << 12) | (dest << 16), source, 0xf00, 0x000fe400);
}

/// MOV Rlink, the address after the call at call_index
inline Instruction LinkLoad(u32 reg, u32 call_index) {
    return MovImm(reg, (call_index + 1) * 16);
}

/// @guard BRA cond, target
inline Instruction Bra(u32 index, u32 target, u32 guard = ALWAYS, u32 cond = ALWAYS) {
    return WithRelative(Make(0x00000947 | (guard << 12), 0, cond << 23, 0x000fea00), BytesTo(index, target));
}

/// @guard EXIT cond
inline Instruction Exit(u32 guard = ALWAYS, u32 cond = ALWAYS) {
    return Make(0x0000094d | (guard << 12), 0, cond << 23, 0x000fea00);
}

inline Instruction Kill(u32 guard = ALWAYS) {
    return Make(0x0000095b | (guard << 12), 0, 0x03800000, 0x000fea00);
}

/// @guard BREAK B1
inline Instruction Break(u32 guard) {
    return Make(0x00010942 | (guard << 12), 0, 0x03800000, 0x000fe200);
}

/// BSSY Bn, target
inline Instruction Bssy(u32 index, u32 target, u32 barrier) {
    return WithRelative(Make(0x00007945 | (barrier << 16), 0, 0x03800000, 0x000fe200), BytesTo(index, target));
}

/// BSYNC Bn
inline Instruction Bsync(u32 barrier) {
    return Make(0x00007941 | (barrier << 16), 0, 0x03800000, 0x000fea00);
}

/// @guard CALL.REL.NOINC target
inline Instruction Call(u32 index, u32 target, u32 guard = ALWAYS) {
    return WithRelative(Make(0x00000944 | (guard << 12), 0, 0x03c00000, 0x000fea00), BytesTo(index, target));
}

/// RET.REL.NODEC Rr with no base
inline Instruction Ret(u32 index, u32 reg) {
    return WithRelative(Make(0x00007950 | (reg << 24), 0, 0x03c00000, 0x000fea00), -(s64{index} + 1) * 16);
}

/// BRX Rr with no base
inline Instruction Brx(u32 index, u32 reg) {
    return WithRelative(Make(0x00007949 | (reg << 24), 0, 0x03800000, 0x000fea00), -(s64{index} + 1) * 16);
}

/// BRXU URr with no base
inline Instruction Brxu(u32 index, u32 reg) {
    return WithRelative(Make(0x00007958 | (reg << 24), 0, 0x0b800000, 0x000fea00), -(s64{index} + 1) * 16);
}

/// IMNMX.U32 Rd, Rs, bound, PT: the unsigned minimum
inline Instruction ClampMin(u32 dest, u32 source, u32 bound) {
    return Make(0x00007817 | (dest << 16) | (source << 24), bound, 0x03800000, 0x000fc800);
}

/// SHF.L.U32 Rd, Rs, 2, RZ
inline Instruction ShiftLeft2(u32 dest, u32 source) {
    return Make(0x00007819 | (dest << 16) | (source << 24), 2, 0x000006ff, 0x000fc800);
}

/// LDC Rd, c[1][Rindex + offset]
inline Instruction LoadTable(u32 dest, u32 index_reg, u32 offset) {
    return Make(0x00007b82 | (dest << 16) | (index_reg << 24), (1U << 22) | (offset << 6), 0x00000800, 0x000e2400);
}

/// UISETP.LT.U32.AND UPp, UPT, URs, bound, UPT
inline Instruction UniformLess(u32 predicate, u32 source, u32 bound) {
    return Make(0x0000788c | (source << 24), bound, 0x0bf01070 | (predicate << 17), 0x000fc800);
}

/// USEL URd, URs, bound, UPp
inline Instruction UniformSelect(u32 dest, u32 source, u32 bound, u32 predicate) {
    return Make(0x00007887 | (dest << 16) | (source << 24), bound, 0x08000000 | (predicate << 23), 0x000fc800);
}

/// USHF.L.U32 URd, URs, 2, URZ
inline Instruction UniformShiftLeft2(u32 dest, u32 source) {
    return Make(0x00007899 | (dest << 16) | (source << 24), 2, 0x0800063f, 0x000fd800);
}

/// ULDC URd, c[1][URindex + offset]
inline Instruction UniformLoadTable(u32 dest, u32 index_reg, u32 offset) {
    return Make(0x00007abb | (dest << 16) | (index_reg << 24), (1U << 22) | (offset << 6), 0x08000800, 0x000fe400);
}

/// BMOV of zero into the exit handler's address
inline Instruction AtExitClear() {
    return Make(0x00007957, 0, 0, 0x000fe200);
}

/// Constant buffer 1 with a table of byte offsets at `offset`.
inline std::vector<u8> TableBytes(u32 offset, std::initializer_list<u32> entries) {
    std::vector<u8> bytes(offset, u8{0});
    for (const u32 entry : entries) {
        for (u32 shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<u8>(entry >> shift));
        }
    }
    return bytes;
}

constexpr u32 NO_BARRIER = 7;

/// Sets the scheduling fields: the barrier the result arrives behind, the barrier that holds the
/// sources, and the barriers to wait for before the instruction is issued.
inline Instruction Schedule(Instruction instruction, u32 write_barrier, u32 read_barrier, u32 wait_mask) {
    const u32 kept = instruction.words[3] & ~0x03ffc000U;
    instruction.words[3] = kept | (write_barrier << 14) | (read_barrier << 17) | (wait_mask << 20);
    return instruction;
}

/// IADD3 Rd, Rs, 1, RZ
inline Instruction Add(u32 dest, u32 source) {
    return Make(0x00007810 | (dest << 16) | (source << 24), 1, 0x07ffe0ff, 0x000fc800);
}

/// ISETP.NE.U32.AND Pp, PT, Rs, 3, PT
inline Instruction Compare(u32 predicate, u32 source) {
    return Make(0x0000780c | (source << 24), 3, 0x03f05070 | (predicate << 17), 0x000fda00);
}

/// @guard ALD Rd, a[0x2fc]: a value that differs between lanes
inline Instruction AttributeLoad(u32 dest, u32 guard = ALWAYS) {
    return Make(0xff000321 | (guard << 12) | (dest << 16), 0x2fc, 0, 0x000fe400);
}

/// UMOV URd, immediate
inline Instruction UniformMov(u32 dest, u32 value) {
    return Make(0x00007882 | (dest << 16), value, 0, 0x000fe400);
}

/// R2UR URd, Rs
inline Instruction ToUniform(u32 dest, u32 source) {
    return Make(0x000073c2 | (dest << 16) | (source << 24), 0, 0x000e0000, 0x000fe200);
}

/// VOTE.ANY Rd, PT, PT
inline Instruction VoteAny(u32 dest) {
    return Make(0x00007806 | (dest << 16), 0, 0x038e0100, 0x000fc600);
}

inline Instruction WarpSync() {
    return Make(0x00007948, 0xffffffff, 0x03800000, 0x000fe200);
}

/// TEX RZ, Rd, Rcoord, R5, UR4, 2D: the level comes from the derivatives
inline Instruction Sample(u32 dest, u32 coord) {
    return Make(0x00007f60 | (dest << 16) | (coord << 24), 0x30000405, 0x0c1e01ff, 0x000fc200);
}

/// TLD.SCR.LZ RZ, Rd, Rcoord, 1D: a fetch at level zero
inline Instruction Fetch(u32 dest, u32 coord) {
    return Make(0x00007b66 | (dest << 16) | (coord << 24), 0x140010ff, 0x009e01ff, 0x000fc200);
}

/// DEPBAR.LE SBn, count, {list}
inline Instruction DepbarLe(u32 barrier, u32 count, u32 list = 0) {
    return Make(0x0000791a, 0x8000 | (barrier << 12) | (count << 6) | list, 0, 0x000fc800);
}

/// The instruction under another guard.
inline Instruction WithGuard(Instruction instruction, u32 guard) {
    instruction.words[0] = (instruction.words[0] & ~0xf000U) | (guard << 12);
    return instruction;
}

/// LDS Rd, [R60.X4]
inline Instruction LoadShared(u32 dest) {
    return Make(0x3c007984 | (dest << 16), 0, 0x00004800, 0x000fe800);
}

/// STS.128 [RZ], R20
inline Instruction StoreShared() {
    return Make(0xff007388, 0x14, 0x00000c00, 0x000fe800);
}

/// S2R Rd, SR_TID.X: the thread's number in its group
inline Instruction ThreadNumber(u32 dest) {
    return Make(0x00007919 | (dest << 16), 0, 0x00002100, 0x000fe200);
}

/// IMAD.U32 Rd, Rs, immediate, RZ
inline Instruction MulImm(u32 dest, u32 source, u32 value) {
    return Make(0x00007824 | (dest << 16) | (source << 24), value, 0x078e00ff, 0x000fe200);
}

/// LDS Rd, [Rbase + offset]
inline Instruction LoadRow(u32 dest, u32 base, u32 offset) {
    return Make(0x00007984 | (dest << 16) | (base << 24), offset << 8, 0x00000800, 0x000fe200);
}

/// STS [Rbase + offset], Rs
inline Instruction StoreRow(u32 base, u32 offset, u32 source) {
    return Make(0x00007388 | (base << 24), (offset << 8) | source, 0x00000800, 0x000fe200);
}

/// IADD3 Rd, Ra, Rb, RZ
inline Instruction AddReg(u32 dest, u32 a, u32 b) {
    return Make(0x00007210 | (dest << 16) | (a << 24), b, 0x07ffe0ff, 0x000fe200);
}

/// SHF.L.U32 Rd, Rlow, Rshift, RZ: the low word of a shift, nothing left from 32 places on
inline Instruction ShiftLeftLow(u32 dest, u32 low, u32 shift) {
    return Make(0x00007219 | (dest << 16) | (low << 24), shift, 0x000006ff, 0x000fe200);
}

/// SHF.L.U64.HI Rd, Rlow, Rshift, Rhigh: the high word of a 64-bit shift, nothing left from 64 places on
inline Instruction ShiftLeftHigh(u32 dest, u32 low, u32 shift, u32 high) {
    return Make(0x00007219 | (dest << 16) | (low << 24), shift, 0x00010200 | high, 0x000fe200);
}

} // namespace AmpereDirect::Words
