// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs a flow graph through the direct frontend's pass list with marks in place of what the
// instructions compute: every operand an instruction reads is read in the IR, every operand it
// writes is written. It shows that structurization and the shared passes take the registers and
// predicates of a program, the uniform ones included, before any instruction is emitted for real.

#pragma once

#include <array>
#include <exception>
#include <optional>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"

namespace AmpereDirect {

/// A compute stage that reads nothing from a guest.
class ComputeEnvironment : public Shader::Environment {
public:
    ComputeEnvironment() {
        stage = Shader::Stage::Compute;
    }

    u64 ReadInstruction(u32) override {
        return 0;
    }
    u32 ReadCbufValue(u32, u32) override {
        return 0;
    }
    Shader::TextureType ReadTextureType(u32) override {
        return Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override {
        return false;
    }
    u32 ReadViewportTransformState() override {
        return 0;
    }
    u32 TextureBoundBuffer() const override {
        return 0;
    }
    u32 LocalMemorySize() const override {
        return 0x1000;
    }
    u32 SharedMemorySize() const override {
        return 0;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {1, 1, 1};
    }
    bool HasHLEMacroState() const override {
        return false;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

struct MarkedProgram {
    /// Empty when the pass list returned a program.
    std::string error;
    /// Native instructions a mark was emitted for; a function body counts once per call.
    u32 marks{};
    u32 undecoded{};
    /// Register and predicate accesses the SSA rewrite left behind.
    u32 registers_left{};
    u32 predicates_left{};
    u32 blocks{};
    u32 phis{};
    /// Phis all of whose operands are one value or the phi itself: the value would do.
    u32 one_value_phis{};
    u32 untyped_phis{};
};

/// True when a phi merges nothing: every operand is the same value or the phi itself.
inline bool IsOneValuePhi(const Shader::IR::Inst& phi) {
    namespace IR = Shader::IR;
    IR::Value same;
    for (size_t index = 0; index < phi.NumArgs(); ++index) {
        const IR::Value operand = phi.Arg(index).Resolve();
        if (!operand.IsImmediate() && operand.Inst() == &phi) {
            continue;
        }
        if (same.IsEmpty()) {
            same = operand;
            continue;
        }
        if (operand != same) {
            return false;
        }
    }
    return true;
}

inline Shader::IR::Reg RegOf(u32 slot) {
    using Shader::Ampere::Slot::UR;
    return static_cast<Shader::IR::Reg>(slot >= UR ? Shader::Ampere::Flow::UNIFORM_REG_BASE + (slot - UR) : slot);
}

inline Shader::IR::Pred PredOf(u32 slot) {
    using Shader::Ampere::Slot::P;
    using Shader::Ampere::Slot::UP;
    return static_cast<Shader::IR::Pred>(slot >= UP ? static_cast<u32>(Shader::IR::Pred::UP0) + (slot - UP) : slot - P);
}

/// The marks of one native instruction: its number plus all it reads, stored to all it writes
/// and to local memory so that nothing of it is dead.
inline void EmitMark(Shader::IR::IREmitter& ir, u32 index, const Shader::Ampere::Operands& operands) {
    namespace IR = Shader::IR;
    using Shader::Ampere::Slot::COUNT;
    using Shader::Ampere::Slot::P;
    IR::U32 value = ir.Imm32(index);
    for (u32 slot = 0; slot < COUNT; ++slot) {
        if (!operands.reads.test(slot)) {
            continue;
        }
        if (slot < P) {
            value = ir.IAdd(value, ir.GetReg(RegOf(slot)));
        } else {
            value = ir.IAdd(value, IR::U32{ir.Select(ir.GetPred(PredOf(slot)), ir.Imm32(1), ir.Imm32(0))});
        }
    }
    for (u32 slot = 0; slot < COUNT; ++slot) {
        if (!operands.writes.test(slot)) {
            continue;
        }
        if (slot < P) {
            ir.SetReg(RegOf(slot), value);
        } else {
            ir.SetPred(PredOf(slot), ir.INotEqual(value, ir.Imm32(0)));
        }
    }
    ir.WriteLocal(ir.Imm32(index & 0xff), value);
}

inline MarkedProgram TranslateMarked(const Shader::Ampere::Flow::CFG& cfg) {
    namespace IR = Shader::IR;
    using namespace Shader::Ampere;
    MarkedProgram result;
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        IR::IREmitter ir{block};
        for (u32 index = native.begin.value; index < native.end.value; ++index) {
            const Instruction& instruction = cfg.Code()[index];
            const auto form = Decode(instruction, InstIndex{index});
            if (!form.HasValue()) {
                ++result.undecoded;
                continue;
            }
            EmitMark(ir, index, OperandsOf(instruction, *form.Value()));
            ++result.marks;
        }
    };
    try {
        ComputeEnvironment env;
        Shader::ObjectPool<IR::Inst> inst_pool{8192};
        Shader::ObjectPool<IR::Block> block_pool{64};
        IR::Program program = TranslateProgram(inst_pool, block_pool, env, cfg, Shader::HostTranslateInfo{}, {}, translate);
        Shader::Optimization::VerificationPass(program);
        result.blocks = static_cast<u32>(program.blocks.size());
        for (const IR::Block* const block : program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                const IR::Opcode opcode = inst.GetOpcode();
                result.registers_left += opcode == IR::Opcode::GetRegister || opcode == IR::Opcode::SetRegister ? 1U : 0U;
                result.predicates_left += opcode == IR::Opcode::GetPred || opcode == IR::Opcode::SetPred ? 1U : 0U;
                if (opcode != IR::Opcode::Phi) {
                    continue;
                }
                ++result.phis;
                result.one_value_phis += IsOneValuePhi(inst) ? 1U : 0U;
                result.untyped_phis += inst.Flags<IR::Type>() == IR::Type::Opaque || inst.Flags<IR::Type>() == IR::Type::Void ? 1U : 0U;
            }
        }
    } catch (const std::exception& exception) {
        result.error = exception.what();
        if (result.error.empty()) {
            result.error = "exception without a message";
        }
    }
    return result;
}

/// Everything a flow graph holds, as text: two graphs are the same when their texts are.
inline std::string DescribeCfg(const Shader::Ampere::Flow::CFG& cfg) {
    using namespace Shader::Ampere;
    const auto place = [](const Flow::Block* block) { return block ? fmt::format("{}", block->order) : std::string{"-"}; };
    std::string text;
    for (const Flow::Function& function : cfg.Functions()) {
        text += fmt::format("function entry={} link={} callees={}\n", function.entry.value,
                            function.link_register ? static_cast<int>(*function.link_register) : -1,
                            fmt::join(function.callees, ","));
        for (const Flow::Block* const block : function.blocks) {
            const auto [pred, is_negated] = block->cond.GetPred();
            text += fmt::format(" block {} [{},{}) end={} cond={}{} true={} false={} call={} return={} reg={} offset={} decided={} virtual={}",
                                block->order, block->begin.value, block->end.value, static_cast<int>(block->end_class),
                                is_negated ? "!" : "", static_cast<int>(pred), place(block->branch_true),
                                place(block->branch_false), block->function_call, place(block->return_block),
                                static_cast<int>(block->branch_reg), block->branch_offset, block->decided_by,
                                block->is_virtual);
            for (const Flow::IndirectTarget& target : block->indirect_branches) {
                text += fmt::format(" {:#x}>{}", target.address, place(target.block));
            }
            text += '\n';
        }
    }
    for (const Flow::JumpTable& table : cfg.JumpTables()) {
        text += fmt::format("table branch={} window={} offset={:#x} entries={}:", table.branch.value,
                            table.window_begin.value, table.table_offset, table.entries);
        for (const InstIndex target : table.targets) {
            text += fmt::format(" {}", target.value);
        }
        text += '\n';
    }
    for (u32 index = 0; index < cfg.Code().size(); ++index) {
        text += cfg.IsReachable(InstIndex{index}) ? (cfg.IsEntered(InstIndex{index}) ? 'E' : 'r') : '.';
    }
    return text;
}

} // namespace AmpereDirect
