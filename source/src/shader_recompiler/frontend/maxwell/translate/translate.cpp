// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/location.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"
#include "shader_recompiler/frontend/maxwell/translate/translate.h"

namespace Shader::Maxwell {
namespace {
// Ampere multiply_low emits three unsigned half products followed by ISCADD.
// The high-high term vanishes modulo 2^32. Rebuild the final sum directly,
// leaving the original scratch writes intact for any other live uses.
bool FoldNativeMultiply(TranslatorVisitor& v, Location pc, u64 sum) {
    const u64 pred = sum & 0xf0000;
    if ((sum & ~0xffULL) != (0x5c1808000fa0fb00ULL | pred) || !v.env.IsNativeProgram()) {
        return false;
    }
    const auto read = [&](int back) { return v.env.ReadInstruction((pc - back).Offset()); };
    const u64 lo = read(3), mid = read(2), hi = read(1);
    const auto reg = [](u64 bits) { return static_cast<IR::Reg>(bits & 255); };
    const u64 a = (lo >> 8) & 255, c = (lo >> 39) & 255;
    const bool imm = lo >> 56 == 0x36;
    const u64 b = (lo >> 20) & (imm ? 0xffff : 0xff);
    const u64 upper = imm ? (hi >> 20) & 0xffff : b;
    // Match all four encodings, including predicates, unsigned halves, scale
    // and lack of carry/flag updates. None of the inputs may be overwritten
    // by the scratch writes before we read them at the final instruction.
    const u64 common = (imm ? 0x3600000000000000ULL : 0x5b00000000000000ULL) | pred | (a << 8);
    const auto scratch = [](u64 r) { return r == 250 || r == 251; };
    if (scratch(a) || scratch(c) || (!imm && scratch(b)) ||
        lo != (common | 250 | (b << 20) | (c << 39)) ||
        mid != (common | 251 | (b << 20) | (255ULL << 39) | (1ULL << 53)) ||
        hi != (common | 251 | (upper << 20) | (251ULL << 39) | (imm ? 0 : 1ULL << 35))) {
        return false;
    }
    const auto rhs = imm ? v.ir.Imm32(static_cast<u32>(b | (upper << 16))) : v.X(reg(b));
    v.X(reg(sum), v.ir.IAdd(v.ir.IMul(v.X(reg(a)), rhs), v.X(reg(c))));
    return true;
}
} // namespace

void Translate(Environment& env, IR::Block* block, u32 location_begin, u32 location_end) {
    if (location_begin != location_end) {
        TranslatorVisitor visitor{env, *block};
        for (Location pc = location_begin; pc != location_end; ++pc) {
            u64 const insn = env.ReadInstruction(pc.Offset());
            Opcode const opcode = Decode(insn);
            // Three instructions plus their schedule word occupy 32 bytes.
            if (opcode == Opcode::ISCADD_reg && pc.Offset() - location_begin >= 32 &&
                FoldNativeMultiply(visitor, pc, insn)) {
                continue;
            }
            switch (opcode) {
#define INST(name, cute, mask) case Opcode::name: visitor.name(insn); break;
#include "shader_recompiler/frontend/maxwell/maxwell.inc"
#undef OPCODE
            }
        }
    }
}

} // namespace Shader::Maxwell
