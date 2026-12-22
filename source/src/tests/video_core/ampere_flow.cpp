// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The direct frontend after its flow graph: the copies of the structurizer and the pass list
// still match their originals, structurization keeps the order blocks run in, and the shared
// passes carry uniform registers and uniform predicates.

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/flow_verify.h"
#include "shader_recompiler/frontend/ampere/structured_control_flow.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "ampere_direct_passes.h"
#include "ampere_direct_words.h"

using namespace Shader::Ampere;
using namespace AmpereDirect::Words;
namespace IR = Shader::IR;

namespace {

/// The hash the copies record: FNV-1a of 64 bits over the text without carriage returns.
u64 TextHash(const std::string& text) {
    u64 value = 0xcbf29ce484222325ULL;
    for (const char character : text) {
        if (character == '\r') {
            continue;
        }
        value = (value ^ static_cast<u8>(character)) * 0x100000001b3ULL;
    }
    return value;
}

/// The text of a file below shader_recompiler, found from where this test was compiled.
std::optional<std::string> ReadOrigin(std::string_view origin) {
    const std::filesystem::path tests = std::filesystem::path{__FILE__}.parent_path().parent_path();
    std::ifstream file{tests.parent_path() / "shader_recompiler" / origin, std::ios::binary};
    if (!file) {
        return std::nullopt;
    }
    return std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

FlowReport Verified(const std::vector<Instruction>& code, const std::vector<u8>& constants = {}) {
    const auto cfg = Flow::BuildCFG(code, constants);
    REQUIRE(cfg.HasValue());
    const auto report = VerifyFlow(cfg.Value(), Shader::HostTranslateInfo{}, false);
    if (!report.HasValue()) {
        FAIL(NameOf(report.GetError().reason) << ": " << report.GetError().message);
    }
    return report.Value();
}

u32 CountOpcode(const IR::Program& program, IR::Opcode opcode) {
    u32 count = 0;
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            count += inst.GetOpcode() == opcode ? 1U : 0U;
        }
    }
    return count;
}

/// The instructions with `opcode`, in block order.
std::vector<const IR::Inst*> Find(const IR::Program& program, IR::Opcode opcode) {
    std::vector<const IR::Inst*> found;
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == opcode) {
                found.push_back(&inst);
            }
        }
    }
    return found;
}

} // namespace

TEST_CASE("Ampere copies: the originals are the ones they were made from", "[video_core][ampere][amp_flow]") {
    const auto structurizer = ReadOrigin(STRUCTURIZER_ORIGIN);
    const auto pass_list = ReadOrigin(PASS_LIST_ORIGIN);
    if (!structurizer || !pass_list) {
        SKIP("the sources are not where this test was compiled");
    }

    // A failure here means the Maxwell file changed: carry the change over to the copy in
    // frontend/ampere if it applies there, then record the new hash in the copy's header.
    CHECK(TextHash(*structurizer) == STRUCTURIZER_ORIGIN_HASH);
    CHECK(TextHash(*pass_list) == PASS_LIST_ORIGIN_HASH);
}

TEST_CASE("Ampere flow: structurization keeps the order of blocks", "[video_core][ampere][amp_flow]") {
    SECTION("a straight line") {
        const FlowReport report = Verified({MovImm(0, 1), MovImm(1, 2), Exit()});

        CHECK(report.edges == 0);
        CHECK(report.untaken_edges.empty());
    }
    SECTION("a branch over a block") {
        const FlowReport report = Verified({Bra(0, 3, 1), MovImm(0, 1), Exit(), MovImm(0, 2), Exit()});

        CHECK(report.edges == 2);
        CHECK(report.untaken_edges.empty());
    }
    SECTION("both arms meet again") {
        // 0: @P1 BRA 3   1: MOV   2: BRA 4   3: MOV   4: MOV   5: EXIT
        const FlowReport report = Verified({Bra(0, 3, 1), MovImm(0, 1), Bra(2, 4), MovImm(0, 2), MovImm(1, 1), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a loop") {
        // 0: MOV   1: MOV   2: @P1 BRA 1   3: EXIT
        const FlowReport report = Verified({MovImm(0, 1), MovImm(1, 2), Bra(2, 1, 1), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a loop left from its middle") {
        // 0: MOV   1: @P2 BRA 5   2: MOV   3: @P1 BRA 1   4: MOV   5: EXIT
        const FlowReport report =
            Verified({MovImm(0, 1), Bra(1, 5, 2), MovImm(1, 2), Bra(3, 1, 1), MovImm(2, 1), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a branch into a loop") {
        // 0: @P3 BRA 2   1: MOV   2: MOV   3: @P1 BRA 1   4: EXIT
        const FlowReport report = Verified({Bra(0, 2, 3), MovImm(0, 1), MovImm(1, 2), Bra(3, 1, 1), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a guarded exit and a guarded instruction") {
        const FlowReport report = Verified({MovImm(0, 1), Exit(1), MovImm(1, 2, 2), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a discard goes on at the next instruction") {
        const FlowReport report = Verified({Kill(0), MovImm(0, 1), Exit()});

        CHECK(report.untaken_edges.empty());
    }
    SECTION("a function called from two places") {
        // 0: MOV R20, link   1: CALL 6   2: MOV R20, link   3: CALL 6   4: MOV   5: EXIT   6: MOV   7: RET R20
        const FlowReport report = Verified({LinkLoad(20, 1), Call(1, 6), LinkLoad(20, 3), Call(3, 6), MovImm(0, 1),
                                            Exit(), MovImm(1, 2), Ret(7, 20)});

        // The one return goes back to either call: both edges are taken.
        CHECK(report.edges == 4);
        CHECK(report.untaken_edges.empty());
    }
    SECTION("a table branch") {
        const std::vector<Instruction> code{ClampMin(0, 3, 2), ShiftLeft2(2, 0), LoadTable(4, 2, 8), MovImm(9, 1),
                                            Brx(4, 4),         Exit(),           MovImm(1, 1),       Exit()};
        const FlowReport report = Verified(code, TableBytes(8, {5 * 16, 6 * 16, 7 * 16}));

        CHECK(report.edges == 4);
        CHECK(report.untaken_edges.empty());
    }
}

TEST_CASE("Ampere flow: a run that does not end is compared up to the limit", "[video_core][ampere][amp_flow]") {
    // 0: MOV   1: BRA 0
    const auto cfg = Flow::BuildCFG(std::vector<Instruction>{MovImm(0, 1), Bra(1, 0)}, {});
    REQUIRE(cfg.HasValue());

    const auto report = VerifyFlow(cfg.Value(), Shader::HostTranslateInfo{}, false, FlowVerifyOptions{2, 0, 64});

    REQUIRE(report.HasValue());
    CHECK(report.Value().walks == 2);
    CHECK(report.Value().cut_walks == 2);
}

TEST_CASE("Ampere passes: marks for every operand go through the pass list", "[video_core][ampere][amp_flow]") {
    // 0: UISETP UP1 <- UR2   1: USEL UR3 <- UR2, UP1   2: @P1 BRA 5   3: MOV R0   4: USHF UR5 <- UR3
    // 5: IADD3 R1 <- R0   6: EXIT
    const std::vector<Instruction> code{UniformLess(1, 2, 4), UniformSelect(3, 2, 4, 1), Bra(2, 5, 1), MovImm(0, 1),
                                        UniformShiftLeft2(5, 3), Add(1, 0), Exit()};
    const auto cfg = Flow::BuildCFG(code, {});
    REQUIRE(cfg.HasValue());

    const AmpereDirect::MarkedProgram marked = AmpereDirect::TranslateMarked(cfg.Value());

    REQUIRE(marked.error.empty());
    CHECK(marked.registers_left == 0);
    CHECK(marked.predicates_left == 0);
    CHECK(marked.marks == code.size() - 2);
}

TEST_CASE("Ampere passes: uniform registers and predicates meet in a phi", "[video_core][ampere][amp_flow]") {
    // The native code is only the shape: 0: MOV   1: @P1 BRA 3   2: MOV   3: MOV   4: EXIT
    const auto cfg = Flow::BuildCFG(std::vector<Instruction>{MovImm(0, 1), Bra(1, 3, 1), MovImm(0, 2), MovImm(0, 3), Exit()}, {});
    REQUIRE(cfg.HasValue());
    const IR::Reg uniform_register = static_cast<IR::Reg>(Flow::UNIFORM_REG_BASE + 5);
    const IR::Pred uniform_predicate = IR::Pred::UP3;
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        IR::IREmitter ir{block};
        switch (native.begin.value) {
        case 0:
            ir.SetReg(uniform_register, ir.Imm32(42));
            ir.SetPred(uniform_predicate, ir.Imm1(true));
            ir.SetPred(IR::Pred::P1, ir.INotEqual(ir.LoadLocal(ir.Imm32(0)), ir.Imm32(0)));
            break;
        case 2:
            ir.SetReg(uniform_register, ir.Imm32(7));
            ir.SetPred(uniform_predicate, ir.Imm1(false));
            break;
        case 3:
            ir.WriteLocal(ir.Imm32(1), ir.GetReg(uniform_register));
            ir.WriteLocal(ir.Imm32(2), IR::U32{ir.Select(ir.GetPred(uniform_predicate), ir.Imm32(1), ir.Imm32(0))});
            break;
        default:
            break;
        }
    };
    AmpereDirect::ComputeEnvironment env;
    Shader::ObjectPool<IR::Inst> inst_pool{512};
    Shader::ObjectPool<IR::Block> block_pool{32};

    IR::Program program =
        TranslateProgram(inst_pool, block_pool, env, cfg.Value(), Shader::HostTranslateInfo{}, {}, translate);

    CHECK(CountOpcode(program, IR::Opcode::GetRegister) == 0);
    CHECK(CountOpcode(program, IR::Opcode::SetRegister) == 0);
    CHECK(CountOpcode(program, IR::Opcode::GetPred) == 0);
    CHECK(CountOpcode(program, IR::Opcode::SetPred) == 0);
    REQUIRE_NOTHROW(Shader::Optimization::VerificationPass(program));
    const std::vector<const IR::Inst*> writes = Find(program, IR::Opcode::WriteLocal);
    REQUIRE(writes.size() == 2);
    // The register: 42 from the entry, 7 from the block the branch skips.
    const IR::Inst* const register_phi = writes[0]->Arg(1).InstRecursive();
    REQUIRE(register_phi->GetOpcode() == IR::Opcode::Phi);
    REQUIRE(register_phi->NumArgs() == 2);
    const std::array register_values{register_phi->Arg(0).Resolve().U32(), register_phi->Arg(1).Resolve().U32()};
    CHECK(((register_values[0] == 42 && register_values[1] == 7) || (register_values[0] == 7 && register_values[1] == 42)));
    // The predicate: true and false the same way.
    const IR::Inst* const select = writes[1]->Arg(1).InstRecursive();
    REQUIRE(select->GetOpcode() == IR::Opcode::SelectU32);
    const IR::Inst* const predicate_phi = select->Arg(0).InstRecursive();
    REQUIRE(predicate_phi->GetOpcode() == IR::Opcode::Phi);
    REQUIRE(predicate_phi->NumArgs() == 2);
    CHECK(predicate_phi->Arg(0).Resolve().U1() != predicate_phi->Arg(1).Resolve().U1());
}

TEST_CASE("Ampere passes: uniform registers and predicates go round a loop", "[video_core][ampere][amp_flow]") {
    // The native code is only the shape: 0: MOV   1: MOV   2: @P1 BRA 1   3: MOV   4: EXIT
    const auto cfg = Flow::BuildCFG(std::vector<Instruction>{MovImm(0, 1), MovImm(0, 2), Bra(2, 1, 1), MovImm(0, 3), Exit()}, {});
    REQUIRE(cfg.HasValue());
    const IR::Reg uniform_register = static_cast<IR::Reg>(Flow::UNIFORM_REG_BASE + 62);
    const IR::Pred uniform_predicate = IR::Pred::UP6;
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        IR::IREmitter ir{block};
        switch (native.begin.value) {
        case 0:
            ir.SetReg(uniform_register, ir.Imm32(0));
            ir.SetPred(uniform_predicate, ir.Imm1(true));
            break;
        case 1:
            ir.SetReg(uniform_register, ir.IAdd(ir.GetReg(uniform_register), ir.Imm32(1)));
            ir.SetPred(uniform_predicate, ir.LogicalNot(ir.GetPred(uniform_predicate)));
            ir.SetPred(IR::Pred::P1, ir.INotEqual(ir.LoadLocal(ir.Imm32(0)), ir.Imm32(0)));
            break;
        case 3:
            ir.WriteLocal(ir.Imm32(1), ir.GetReg(uniform_register));
            ir.WriteLocal(ir.Imm32(2), IR::U32{ir.Select(ir.GetPred(uniform_predicate), ir.Imm32(1), ir.Imm32(0))});
            break;
        default:
            break;
        }
    };
    AmpereDirect::ComputeEnvironment env;
    Shader::ObjectPool<IR::Inst> inst_pool{512};
    Shader::ObjectPool<IR::Block> block_pool{32};

    IR::Program program =
        TranslateProgram(inst_pool, block_pool, env, cfg.Value(), Shader::HostTranslateInfo{}, {}, translate);

    CHECK(CountOpcode(program, IR::Opcode::GetRegister) + CountOpcode(program, IR::Opcode::SetRegister) == 0);
    CHECK(CountOpcode(program, IR::Opcode::GetPred) + CountOpcode(program, IR::Opcode::SetPred) == 0);
    REQUIRE_NOTHROW(Shader::Optimization::VerificationPass(program));
    const std::vector<const IR::Inst*> writes = Find(program, IR::Opcode::WriteLocal);
    REQUIRE(writes.size() == 2);
    // The register after the loop is the sum, and the sum takes a phi of 0 and itself.
    const IR::Inst* const sum = writes[0]->Arg(1).InstRecursive();
    REQUIRE(sum->GetOpcode() == IR::Opcode::IAdd32);
    const IR::Inst* const register_phi = sum->Arg(0).InstRecursive();
    REQUIRE(register_phi->GetOpcode() == IR::Opcode::Phi);
    REQUIRE(register_phi->NumArgs() == 2);
    const bool first_is_start = register_phi->Arg(0).Resolve().IsImmediate();
    const IR::Value start = register_phi->Arg(first_is_start ? 0 : 1).Resolve();
    const IR::Value round = register_phi->Arg(first_is_start ? 1 : 0).Resolve();
    REQUIRE(start.IsImmediate());
    CHECK(start.U32() == 0);
    REQUIRE_FALSE(round.IsImmediate());
    CHECK(round.Inst() == sum);
    // The predicate the same way: the negation of a phi of true and that negation.
    const IR::Inst* const select = writes[1]->Arg(1).InstRecursive();
    const IR::Inst* const negation = select->Arg(0).InstRecursive();
    REQUIRE(negation->GetOpcode() == IR::Opcode::LogicalNot);
    const IR::Inst* const predicate_phi = negation->Arg(0).InstRecursive();
    REQUIRE(predicate_phi->GetOpcode() == IR::Opcode::Phi);
    REQUIRE(predicate_phi->NumArgs() == 2);
}

namespace {

/// What a value can be once every phi on the way is followed to its operands.
void CollectSources(const IR::Value& value, std::vector<const IR::Inst*>& phis, std::vector<IR::Value>& sources) {
    const IR::Value resolved = value.Resolve();
    if (resolved.IsImmediate() || resolved.Inst()->GetOpcode() != IR::Opcode::Phi) {
        sources.push_back(resolved);
        return;
    }
    const IR::Inst* const phi = resolved.Inst();
    if (std::ranges::find(phis, phi) != phis.end()) {
        return;
    }
    phis.push_back(phi);
    for (size_t index = 0; index < phi->NumArgs(); ++index) {
        CollectSources(phi->Arg(index), phis, sources);
    }
}

std::vector<IR::Value> SourcesOf(const IR::Value& value) {
    std::vector<const IR::Inst*> phis;
    std::vector<IR::Value> sources;
    CollectSources(value, phis, sources);
    return sources;
}

const IR::Inst* LocalWrite(const IR::Program& program, u32 address) {
    for (const IR::Inst* const write : Find(program, IR::Opcode::WriteLocal)) {
        if (write->Arg(0).Resolve().IsImmediate() && write->Arg(0).Resolve().U32() == address) {
            return write;
        }
    }
    return nullptr;
}

constexpr u32 HELD_REGISTER = 11;
constexpr u32 HELD_UNIFORM = 22;

/// Registers and predicates set before the loops of `code`, read in `read_block` inside them and
/// after them in `after_block`, written nowhere else: each read has to see what was set.
void CheckHeldAcrossLoops(const std::vector<Instruction>& code, u32 read_block, u32 after_block,
                          const std::vector<std::pair<u32, IR::Pred>>& conditions) {
    const auto cfg = Flow::BuildCFG(code, {});
    REQUIRE(cfg.HasValue());
    const IR::Reg uniform_register = static_cast<IR::Reg>(Flow::UNIFORM_REG_BASE + 62);
    const auto read_all = [&](IR::IREmitter& ir, u32 base) {
        ir.WriteLocal(ir.Imm32(base), ir.GetReg(IR::Reg::R5));
        ir.WriteLocal(ir.Imm32(base + 1), ir.GetReg(uniform_register));
        ir.WriteLocal(ir.Imm32(base + 2), IR::U32{ir.Select(ir.GetPred(IR::Pred::P3), ir.Imm32(1), ir.Imm32(0))});
        ir.WriteLocal(ir.Imm32(base + 3), IR::U32{ir.Select(ir.GetPred(IR::Pred::UP6), ir.Imm32(1), ir.Imm32(0))});
    };
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        IR::IREmitter ir{block};
        const u32 begin = native.begin.value;
        if (begin == 0) {
            ir.SetReg(IR::Reg::R5, ir.Imm32(HELD_REGISTER));
            ir.SetReg(uniform_register, ir.Imm32(HELD_UNIFORM));
            ir.SetPred(IR::Pred::P3, ir.Imm1(true));
            ir.SetPred(IR::Pred::UP6, ir.Imm1(true));
        }
        if (begin == read_block) {
            read_all(ir, 0x10);
        }
        if (begin == after_block) {
            read_all(ir, 0x20);
        }
        for (const auto& [condition_block, pred] : conditions) {
            if (begin == condition_block) {
                ir.SetPred(pred, ir.INotEqual(ir.LoadLocal(ir.Imm32(0x100 + condition_block)), ir.Imm32(0)));
            }
        }
    };
    AmpereDirect::ComputeEnvironment env;
    Shader::ObjectPool<IR::Inst> inst_pool{512};
    Shader::ObjectPool<IR::Block> block_pool{32};

    IR::Program program =
        TranslateProgram(inst_pool, block_pool, env, cfg.Value(), Shader::HostTranslateInfo{}, {}, translate);

    REQUIRE_NOTHROW(Shader::Optimization::VerificationPass(program));
    for (const IR::Inst* const phi : Find(program, IR::Opcode::Phi)) {
        CHECK(phi->Flags<IR::Type>() != IR::Type::Opaque);
        CHECK(phi->Flags<IR::Type>() != IR::Type::Void);
    }
    for (const u32 base : {0x10U, 0x20U}) {
        for (u32 slot = 0; slot < 4; ++slot) {
            CAPTURE(base, slot);
            const IR::Inst* const write = LocalWrite(program, base + slot);
            REQUIRE(write != nullptr);
            IR::Value read = write->Arg(1).Resolve();
            u32 expected = slot == 0 ? HELD_REGISTER : slot == 1 ? HELD_UNIFORM : 1U;
            const bool is_select = !read.IsImmediate() && read.Inst()->GetOpcode() == IR::Opcode::SelectU32;
            if (is_select) {
                // A predicate that is still chosen from: what it chooses by has to be true.
                read = read.Inst()->Arg(0);
            }
            const std::vector<IR::Value> sources = SourcesOf(read);
            REQUIRE_FALSE(sources.empty());
            for (const IR::Value& source : sources) {
                REQUIRE(source.IsImmediate());
                if (is_select) {
                    CHECK(source.U1());
                } else {
                    CHECK(source.U32() == expected);
                }
            }
        }
    }
}

/// A geometry stage that passes its input through, on a host that has to be given a shader for it.
class PassthroughEnvironment final : public AmpereDirect::ComputeEnvironment {
public:
    PassthroughEnvironment() {
        stage = Shader::Stage::Geometry;
        sph.common0.geometry_passthrough.Assign(1);
        sph.common3.output_topology.Assign(Shader::OutputTopology::TriangleStrip);
        sph.common4.max_output_vertices.Assign(3);
        // A set bit keeps an attribute from being passed through: the test needs none.
        gp_passthrough_mask.fill(~0U);
    }
};

u32 CountAttributeStores(const IR::Program& program, IR::Attribute attribute) {
    u32 count = 0;
    for (const IR::Inst* const store : Find(program, IR::Opcode::SetAttribute)) {
        count += store->Arg(0).Attribute() == attribute ? 1U : 0U;
    }
    return count;
}

} // Anonymous namespace

TEST_CASE("Ampere passes: what is set before a loop is what is read in and after it", "[video_core][ampere][amp_flow]") {
    SECTION("one loop") {
        // 0: MOV   1: MOV   2: @P1 BRA 1   3: MOV   4: EXIT
        CheckHeldAcrossLoops({MovImm(0, 1), MovImm(0, 2), Bra(2, 1, 1), MovImm(0, 3), Exit()}, 1, 3, {{1, IR::Pred::P1}});
    }
    SECTION("a loop in a loop") {
        // 0: MOV   1: MOV   2: MOV   3: @P1 BRA 2   4: @P2 BRA 1   5: MOV   6: EXIT
        CheckHeldAcrossLoops({MovImm(0, 1), MovImm(0, 2), MovImm(0, 3), Bra(3, 2, 1), Bra(4, 1, 2), MovImm(0, 4), Exit()}, 2, 5,
                             {{2, IR::Pred::P1}, {4, IR::Pred::P2}});
    }
}

TEST_CASE("Ampere passes: the spare register of the pass list is never a uniform one", "[video_core][ampere][amp_flow]") {
    // The pass list takes a register no instruction names to carry the viewport mask of a
    // geometry stage it has to write out. It looks among the general ones only.
    const auto cfg = Flow::BuildCFG(std::vector<Instruction>{MovImm(0, 1), Exit()}, {});
    REQUIRE(cfg.HasValue());
    const IR::Reg uniform_register = static_cast<IR::Reg>(Flow::UNIFORM_REG_BASE + 62);
    constexpr u32 UNIFORM_VALUE = 77;
    std::optional<u32> unnamed_register;
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        if (native.begin.value != 0) {
            return;
        }
        IR::IREmitter ir{block};
        for (u32 index = 0; index < IR::NUM_USER_REGS; ++index) {
            if (unnamed_register != index) {
                ir.SetReg(static_cast<IR::Reg>(index), ir.Imm32(index));
            }
        }
        ir.SetReg(uniform_register, ir.Imm32(UNIFORM_VALUE));
        ir.SetAttribute(IR::Attribute::ViewportMask, ir.BitCast<IR::F32>(IR::U32{ir.GetReg(IR::Reg::R0)}), ir.Imm32(0));
        ir.WriteLocal(ir.Imm32(1), ir.GetReg(uniform_register));
    };
    const auto run = [&](u32& mask_stores, u32& index_stores, u32& uniform_read) {
        PassthroughEnvironment env;
        Shader::ObjectPool<IR::Inst> inst_pool{1024};
        Shader::ObjectPool<IR::Block> block_pool{32};
        IR::Program program =
            TranslateProgram(inst_pool, block_pool, env, cfg.Value(), Shader::HostTranslateInfo{}, {}, translate);
        mask_stores = CountAttributeStores(program, IR::Attribute::ViewportMask);
        index_stores = CountAttributeStores(program, IR::Attribute::ViewportIndex);
        const IR::Inst* const write = LocalWrite(program, 1);
        REQUIRE(write != nullptr);
        REQUIRE(write->Arg(1).Resolve().IsImmediate());
        uniform_read = write->Arg(1).Resolve().U32();
    };
    u32 mask_stores = 0;
    u32 index_stores = 0;
    u32 uniform_read = 0;

    SECTION("a general register is left: the mask goes through it") {
        unnamed_register = 100;
        run(mask_stores, index_stores, uniform_read);
        CHECK(mask_stores == 0);
        CHECK(index_stores != 0);
        CHECK(uniform_read == UNIFORM_VALUE);
    }
    SECTION("every general register is named: no uniform one is taken in its place") {
        run(mask_stores, index_stores, uniform_read);
        CHECK(mask_stores == 1);
        CHECK(index_stores == 0);
        CHECK(uniform_read == UNIFORM_VALUE);
    }
}
