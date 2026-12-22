// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The direct frontend's control flow graph: block shapes, typed refusals, calls and jump tables.

#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/flow_verify.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ampere/semantics_analysis.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/indirect_branch_table_track.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"
#include "shader_recompiler/host_translate_info.h"
#include "ampere_direct_corpus.h"
#include "ampere_direct_passes.h"
#include "ampere_direct_words.h"
#include "ampere_exec.h"

using namespace Shader::Ampere;
using namespace AmpereDirect::Words;
using Flow::Block;
using Flow::EndClass;

constexpr int NVN_STAGE_FRAGMENT = 1;

namespace {

const Block& BlockAt(const Flow::Function& function, u32 begin) {
    for (const Block* const block : function.blocks) {
        if (block->begin.value == begin) {
            return *block;
        }
    }
    FAIL("no block begins at " << begin);
    return *function.blocks.front();
}

Reason ReasonOf(const std::vector<Instruction>& code, const std::vector<u8>& constants = {}) {
    const auto cfg = Flow::BuildCFG(code, constants);
    REQUIRE_FALSE(cfg.HasValue());
    return cfg.GetError().reason;
}

} // namespace

TEST_CASE("Ampere CFG: a straight line ends in its exit", "[video_core][ampere][amp_cfg]") {
    const std::vector<Instruction> code{MovImm(0, 1), MovImm(1, 2), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    REQUIRE(main.blocks.size() == 1);
    CHECK(main.blocks[0]->begin.value == 0);
    CHECK(main.blocks[0]->end.value == 2);
    CHECK(main.blocks[0]->end_class == EndClass::Exit);
    CHECK(main.blocks[0]->decided_by == 2);
    CHECK(cfg.Value().IsReachable(InstIndex{2}));
    CHECK_FALSE(cfg.Value().IsReachable(InstIndex{3}));
}

TEST_CASE("Ampere CFG: a conditional branch has both ways", "[video_core][ampere][amp_cfg]") {
    // 0: @P1 BRA 3   1: MOV   2: EXIT   3: MOV   4: EXIT
    const std::vector<Instruction> code{Bra(0, 3, 1), MovImm(0, 1), Exit(), MovImm(0, 2), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    const Block& entry = BlockAt(main, 0);
    CHECK(entry.end_class == EndClass::Branch);
    CHECK(entry.cond == Shader::IR::Condition{Shader::IR::Pred::P1, false});
    CHECK(entry.branch_true == &BlockAt(main, 3));
    CHECK(entry.branch_false == &BlockAt(main, 1));
    CHECK(cfg.Value().IsEntered(InstIndex{3}));
    CHECK_FALSE(cfg.Value().IsEntered(InstIndex{1}));
}

TEST_CASE("Ampere CFG: a guard and a branch condition nest", "[video_core][ampere][amp_cfg]") {
    // 0: @!P0 BRA P2, 2   1: EXIT   2: EXIT
    const std::vector<Instruction> code{Bra(0, 2, 8, 2), Exit(), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    REQUIRE(main.blocks.size() == 4);
    const Block& outer = *main.blocks[0];
    const Block& inner = *main.blocks[1];
    CHECK(outer.cond == Shader::IR::Condition{Shader::IR::Pred::P0, true});
    CHECK(outer.branch_true == &inner);
    CHECK(outer.branch_false == &BlockAt(main, 1));
    CHECK(inner.is_virtual);
    CHECK(inner.cond == Shader::IR::Condition{Shader::IR::Pred::P2, false});
    CHECK(inner.branch_true == &BlockAt(main, 2));
    CHECK(inner.branch_false == &BlockAt(main, 1));
}

TEST_CASE("Ampere CFG: a guarded instruction is a block of its own", "[video_core][ampere][amp_cfg]") {
    // 0: MOV   1: @P3 MOV   2: EXIT
    const std::vector<Instruction> code{MovImm(0, 1), MovImm(1, 2, 3), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    REQUIRE(main.blocks.size() == 3);
    const Block& head = *main.blocks[0];
    const Block& body = *main.blocks[1];
    const Block& tail = *main.blocks[2];
    CHECK(head.end.value == 1);
    CHECK(head.cond == Shader::IR::Condition{Shader::IR::Pred::P3, false});
    CHECK(head.branch_true == &body);
    CHECK(head.branch_false == &tail);
    CHECK(body.begin.value == 1);
    CHECK(body.end.value == 2);
    CHECK(body.branch_true == &tail);
    CHECK(tail.end_class == EndClass::Exit);
}

TEST_CASE("Ampere CFG: a guarded reconvergence instruction splits nothing", "[video_core][ampere][amp_cfg]") {
    const std::vector<Instruction> code{MovImm(0, 1), Break(1), MovImm(1, 2), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    CHECK(cfg.Value().Functions()[0].blocks.size() == 1);
}

TEST_CASE("Ampere CFG: a guarded exit with a condition tests both", "[video_core][ampere][amp_cfg]") {
    // 0: @P0 EXIT P2   1: EXIT
    const std::vector<Instruction> code{Exit(0, 2), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    REQUIRE(main.blocks.size() == 4);
    CHECK(main.blocks[0]->cond == Shader::IR::Condition{Shader::IR::Pred::P0, false});
    CHECK(main.blocks[1]->cond == Shader::IR::Condition{Shader::IR::Pred::P2, false});
    CHECK(main.blocks[1]->branch_true == main.blocks[2]);
    CHECK(main.blocks[2]->end_class == EndClass::Exit);
    CHECK(main.blocks[2]->is_virtual);
    CHECK(main.blocks[3]->end_class == EndClass::Exit);
}

TEST_CASE("Ampere CFG: a discard continues at the next instruction", "[video_core][ampere][amp_cfg]") {
    // 0: @P0 KILL   1: MOV   2: EXIT
    const std::vector<Instruction> code{Kill(0), MovImm(0, 1), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    const Flow::Function& main = cfg.Value().Functions()[0];
    REQUIRE(main.blocks.size() == 3);
    CHECK(main.blocks[1]->end_class == EndClass::Kill);
    CHECK(main.blocks[1]->branch_true == main.blocks[2]);
    CHECK(main.blocks[2]->begin.value == 1);
}

TEST_CASE("Ampere CFG: corrupt transfers are refused by kind", "[video_core][ampere][amp_cfg]") {
    SECTION("no instructions") {
        CHECK(ReasonOf({}) == Reason::EmptyProgram);
    }
    SECTION("a target past the code") {
        CHECK(ReasonOf({Bra(0, 9), Exit()}) == Reason::BranchTargetOutsideCode);
    }
    SECTION("a target before the code") {
        Instruction branch = Bra(0, 0);
        branch.words[1] = static_cast<u32>(-64);
        branch.words[2] |= 0x3ffff;
        CHECK(ReasonOf({branch, Exit()}) == Reason::BranchTargetOutsideCode);
    }
    SECTION("a target between instructions") {
        Instruction branch = Bra(0, 1);
        branch.words[1] += 8;
        CHECK(ReasonOf({branch, Exit(), Exit()}) == Reason::BranchTargetMisaligned);
    }
    SECTION("execution runs off the end") {
        CHECK(ReasonOf({MovImm(0, 1), MovImm(1, 2)}) == Reason::FallsOffCode);
    }
    SECTION("a branch on the divergence of the warp") {
        Instruction branch = Bra(0, 1);
        branch.words[1] |= 2;
        CHECK(ReasonOf({branch, Exit()}) == Reason::BranchMode);
    }
    SECTION("an exit handler") {
        CHECK(ReasonOf({AtExitClear(), Exit()}) == Reason::GeometryExitEnvelope);
    }
    SECTION("the refusal names the place and the words") {
        const std::vector<Instruction> code{MovImm(0, 1), Bra(1, 9), Exit()};
        const auto cfg = Flow::BuildCFG(code, {});
        REQUIRE_FALSE(cfg.HasValue());
        CHECK(cfg.GetError().kind == ErrorKind::CorruptInput);
        CHECK(cfg.GetError().index == 1);
        CHECK(cfg.GetError().raw.words == code[1].words);
    }
}

TEST_CASE("Ampere CFG: an instruction no verified form takes is refused", "[video_core][ampere][amp_cfg]") {
    Instruction unknown{};
    unknown.words[0] = 0x7fff;

    const auto cfg = Flow::BuildCFG(std::vector<Instruction>{unknown, Exit()}, {});

    REQUIRE_FALSE(cfg.HasValue());
    CHECK(cfg.GetError().kind == ErrorKind::UnsupportedForm);
    CHECK(cfg.GetError().index == 0);
}

TEST_CASE("Ampere CFG: a linked call makes a function", "[video_core][ampere][amp_cfg]") {
    // 0: MOV R20, link   1: CALL 4   2: MOV   3: EXIT   4: MOV   5: RET R20
    const std::vector<Instruction> code{LinkLoad(20, 1), Call(1, 4), MovImm(0, 1), Exit(), MovImm(1, 2), Ret(5, 20)};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    REQUIRE(cfg.Value().Functions().size() == 2);
    const Flow::Function& main = cfg.Value().Functions()[0];
    const Flow::Function& callee = cfg.Value().Functions()[1];
    const Block& entry = BlockAt(main, 0);
    CHECK(entry.end_class == EndClass::Call);
    CHECK(entry.end.value == 1);
    CHECK(entry.function_call == 1);
    CHECK(entry.return_block == &BlockAt(main, 2));
    CHECK(callee.entry.value == 4);
    CHECK(callee.link_register == u8{20});
    CHECK(callee.blocks.back()->end_class == EndClass::Return);
    CHECK(main.callees == std::vector<Flow::FunctionId>{1});
}

TEST_CASE("Ampere CFG: a return through a copy of the link", "[video_core][ampere][amp_cfg]") {
    // The callee saves the link in R21, calls a second function with the same link register, and returns with R21.
    // 0: MOV R20, link  1: CALL 3  2: EXIT
    // 3: MOV R21, R20   4: MOV R20, link  5: CALL 7  6: RET R21
    // 7: RET R20
    const std::vector<Instruction> code{LinkLoad(20, 1), Call(1, 3), Exit(),        MovReg(21, 20),
                                        LinkLoad(20, 5), Call(5, 7), Ret(6, 21), Ret(7, 20)};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    CHECK(cfg.Value().Functions().size() == 3);
}

TEST_CASE("Ampere CFG: calls and returns that prove nothing are refused", "[video_core][ampere][amp_cfg]") {
    SECTION("the return register was overwritten") {
        CHECK(ReasonOf({LinkLoad(20, 1), Call(1, 3), Exit(), MovImm(20, 0), Ret(4, 20)}) == Reason::ReturnLinkUnproven);
    }
    SECTION("the callee's own call destroys the saved link") {
        // 3: MOV R20, link  4: CALL 6  5: RET R20   6: RET R20
        CHECK(ReasonOf({LinkLoad(20, 1), Call(1, 3), Exit(), LinkLoad(20, 4), Call(4, 6), Ret(5, 20), Ret(6, 20)}) ==
              Reason::ReturnLinkUnproven);
    }
    SECTION("a return in the main program") {
        CHECK(ReasonOf({MovImm(0, 1), Ret(1, 20)}) == Reason::ReturnOutsideFunction);
    }
    SECTION("two callers with different link registers") {
        CHECK(ReasonOf({LinkLoad(20, 1), Call(1, 5), LinkLoad(21, 3), Call(3, 5), Exit(), Ret(5, 20)}) ==
              Reason::CallLinkInconsistent);
    }
    SECTION("a function that calls itself") {
        CHECK(ReasonOf({LinkLoad(20, 1), Call(1, 3), Exit(), LinkLoad(20, 4), Call(4, 3), Ret(5, 20)}) ==
              Reason::CallRecursion);
    }
    SECTION("a path that skips the link load") {
        // 0: @P0 BRA 2   1: MOV R20, link   2: CALL 4   3: EXIT   4: RET R20
        CHECK(ReasonOf({Bra(0, 2, 0), LinkLoad(20, 2), Call(2, 4), Exit(), Ret(4, 20)}) == Reason::CallLinkUnproven);
    }
}

TEST_CASE("Ampere CFG: call graphs past the limits are refused", "[video_core][ampere][amp_cfg]") {
    SECTION("more than 64 functions") {
        // main calls f0; f(k) calls f(k + 1); 65 functions besides main
        constexpr u32 FUNCTIONS = 65;
        std::vector<Instruction> code{LinkLoad(20, 1), Call(1, 3), Exit()};
        for (u32 k = 0; k < FUNCTIONS; ++k) {
            const u32 base = static_cast<u32>(code.size());
            const bool last = k + 1 == FUNCTIONS;
            code.push_back(last ? MovImm(0, 1) : LinkLoad(20, base + 1));
            code.push_back(last ? MovImm(1, 1) : Call(base + 1, base + 3));
            code.push_back(Ret(base + 2, 20));
        }
        CHECK(ReasonOf(code) == Reason::TooManyFunctions);
    }
    SECTION("inlining every call site would pass the program size limit") {
        // f(k) calls f(k + 1) twice through its own link register: 7 * 2^18 instructions once inlined
        constexpr u32 DEPTH = 18;
        std::vector<Instruction> code{LinkLoad(20, 1), Call(1, 3), Exit()};
        for (u32 k = 0; k < DEPTH; ++k) {
            const u32 base = static_cast<u32>(code.size());
            const u32 next = base + 5;
            code.push_back(LinkLoad(21 + k, base + 1));
            code.push_back(Call(base + 1, next));
            code.push_back(LinkLoad(21 + k, base + 3));
            code.push_back(Call(base + 3, next));
            code.push_back(Ret(base + 4, 20 + k));
        }
        const u32 leaf = static_cast<u32>(code.size());
        code.push_back(MovImm(0, 1));
        code.push_back(Ret(leaf + 1, 20 + DEPTH));
        CHECK(ReasonOf(code) == Reason::CallExpansionTooLarge);
    }
}

TEST_CASE("Ampere CFG: a call without a link load is a jump", "[video_core][ampere][amp_cfg]") {
    // 0: @P1 CALL 2   1: BRA 0   2: EXIT
    const std::vector<Instruction> code{Call(0, 2, 1), Bra(1, 0), Exit()};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    REQUIRE(cfg.Value().Functions().size() == 1);
    const Flow::Function& main = cfg.Value().Functions()[0];
    const Block& entry = BlockAt(main, 0);
    CHECK(entry.end_class == EndClass::Branch);
    CHECK(entry.cond == Shader::IR::Condition{Shader::IR::Pred::P1, false});
    CHECK(entry.branch_true == &BlockAt(main, 2));
}

TEST_CASE("Ampere CFG: a table branch takes its targets from constant buffer 1", "[video_core][ampere][amp_cfg]") {
    // 0: IMNMX.U32 R0, R3, 2   1: SHF.L R2, R0, 2   2: LDC R4, c[1][R2 + 8]   3: MOV (unrelated)   4: BRX R4
    // 5: EXIT   6: EXIT   7: EXIT
    const std::vector<Instruction> code{ClampMin(0, 3, 2), ShiftLeft2(2, 0), LoadTable(4, 2, 8), MovImm(9, 1),
                                        Brx(4, 4),         Exit(),           Exit(),             Exit()};
    const std::vector<u8> constants = TableBytes(8, {5 * 16, 7 * 16, 5 * 16});

    SECTION("every entry is a target, each block once") {
        const auto cfg = Flow::BuildCFG(code, constants);
        REQUIRE(cfg.HasValue());
        const Flow::Function& main = cfg.Value().Functions()[0];
        const Block& entry = BlockAt(main, 0);
        CHECK(entry.end_class == EndClass::IndirectBranch);
        CHECK(entry.branch_reg == Shader::IR::Reg::R4);
        REQUIRE(entry.indirect_branches.size() == 2);
        CHECK(entry.indirect_branches[0].address == 5 * 16);
        CHECK(entry.indirect_branches[1].address == 7 * 16);
        CHECK_FALSE(cfg.Value().IsReachable(InstIndex{6}));
        REQUIRE(cfg.Value().JumpTables().size() == 1);
        CHECK(cfg.Value().JumpTables()[0].entries == 3);
        CHECK(cfg.Value().JumpTables()[0].window_begin.value == 0);
    }
    SECTION("a table that ends past the buffer") {
        CHECK(ReasonOf(code, TableBytes(8, {5 * 16, 7 * 16})) == Reason::JumpTableOutsideBuffer);
    }
    SECTION("an entry that is no instruction") {
        CHECK(ReasonOf(code, TableBytes(8, {5 * 16, 7 * 16 + 4, 5 * 16})) == Reason::JumpTableTargetInvalid);
        CHECK(ReasonOf(code, TableBytes(8, {5 * 16, 99 * 16, 5 * 16})) == Reason::JumpTableTargetInvalid);
    }
    SECTION("an index nothing clamps") {
        std::vector<Instruction> unclamped = code;
        unclamped[0] = MovImm(0, 1);
        CHECK(ReasonOf(unclamped, constants) == Reason::IndirectBranchIndexUnbounded);
    }
    SECTION("a target register something else writes") {
        std::vector<Instruction> clobbered = code;
        clobbered[3] = MovImm(4, 1);
        CHECK(ReasonOf(clobbered, constants) == Reason::IndirectBranchUntracked);
    }
    SECTION("a guarded write to the target register") {
        std::vector<Instruction> guarded = code;
        guarded[3] = MovImm(4, 1, 2);
        CHECK(ReasonOf(guarded, constants) == Reason::IndirectBranchUntracked);
    }
    SECTION("a branch with a base") {
        std::vector<Instruction> based = code;
        based[4] = Brx(3, 4);
        CHECK(ReasonOf(based, constants) == Reason::IndirectBranchNotAbsolute);
    }
}

TEST_CASE("Ampere CFG: a path into the middle of a table lookup is refused", "[video_core][ampere][amp_cfg]") {
    // 0: @P0 BRA 2 skips the clamp.
    const std::vector<Instruction> code{Bra(0, 2, 0), ClampMin(0, 3, 1), ShiftLeft2(2, 0), LoadTable(4, 2, 0),
                                        Brx(4, 4),    Exit(),            Exit()};

    CHECK(ReasonOf(code, TableBytes(0, {5 * 16, 6 * 16})) == Reason::IndirectBranchEntered);
}

TEST_CASE("Ampere CFG: a uniform table branch", "[video_core][ampere][amp_cfg]") {
    // 0: UISETP.LT.U32 UP0, UR8, 2   1: USEL UR6, UR8, 2, UP0   2: USHF.L UR6, UR6, 2   3: ULDC UR4, c[1][UR6 + 4]
    // 4: BRXU UR4   5: EXIT   6: EXIT   7: EXIT
    const std::vector<Instruction> code{UniformLess(0, 8, 2), UniformSelect(6, 8, 2, 0), UniformShiftLeft2(6, 6),
                                        UniformLoadTable(4, 6, 4), Brxu(4, 4), Exit(), Exit(), Exit()};

    SECTION("the bound itself is an index") {
        const auto cfg = Flow::BuildCFG(code, TableBytes(4, {5 * 16, 6 * 16, 7 * 16}));
        REQUIRE(cfg.HasValue());
        const Block& entry = BlockAt(cfg.Value().Functions()[0], 0);
        CHECK(entry.end_class == EndClass::IndirectBranch);
        CHECK(static_cast<u32>(entry.branch_reg) == Flow::UNIFORM_REG_BASE + 4);
        CHECK(entry.indirect_branches.size() == 3);
    }
    SECTION("a select against another bound than the compare") {
        std::vector<Instruction> mismatched = code;
        mismatched[1] = UniformSelect(6, 8, 3, 0);
        CHECK(ReasonOf(mismatched, TableBytes(4, {5 * 16, 6 * 16, 7 * 16, 5 * 16})) == Reason::IndirectBranchIndexUnbounded);
    }
}

TEST_CASE("Ampere CFG: the invariants hold for what the builder returns", "[video_core][ampere][amp_cfg]") {
    const std::vector<Instruction> code{Bra(0, 3, 1), MovImm(0, 1, 2), Kill(0), MovImm(0, 2), Exit(4, 1), Bra(5, 0)};

    const auto cfg = Flow::BuildCFG(code, {});

    REQUIRE(cfg.HasValue());
    CHECK_FALSE(Flow::CheckInvariants(cfg.Value()).has_value());
}

/// Not a check: builds the control flow of every program of the corpus (NXN1X_AMP_DUMPS) and writes one line a
/// program to NXN1X_AMP_CFG_OUT: the name, the stage, and the shape or the refusal. Run on request:
/// ampere_tests "[.amp_cfg_corpus]".
TEST_CASE("Ampere CFG of the corpus", "[.amp_cfg_corpus]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_CFG_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_CFG_OUT");
    }
    const std::vector<AmpereDirect::CorpusProgram> programs = AmpereDirect::LoadCorpus(dumps);
    REQUIRE_FALSE(programs.empty());
    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    std::map<std::string, size_t> counts;
    for (const AmpereDirect::CorpusProgram& program : programs) {
        const auto cfg = Flow::BuildCFG(program.code, program.c1);
        // The same program kept and read back gives the same graph, or the same refusal.
        const NativeProgram native = AmpereDirect::ToNative(program);
        const DerivedTargets derived = cfg.HasValue() ? DeriveTargets(cfg.Value()) : DerivedTargets{};
        const auto kept = Parse(Serialize(native, cfg.HasValue() ? &derived : nullptr));
        bool is_kept_same = kept.HasValue() && kept.Value().program == native;
        if (is_kept_same) {
            const auto kept_cfg = Flow::BuildCFG(kept.Value().program.code, kept.Value().program.constants);
            is_kept_same = kept_cfg.HasValue() == cfg.HasValue();
            if (is_kept_same && cfg.HasValue()) {
                is_kept_same = AmpereDirect::DescribeCfg(kept_cfg.Value()) == AmpereDirect::DescribeCfg(cfg.Value()) &&
                               kept.Value().derived == derived && DeriveTargets(kept_cfg.Value()) == derived;
            } else if (is_kept_same) {
                is_kept_same = kept_cfg.GetError().reason == cfg.GetError().reason && kept_cfg.GetError().index == cfg.GetError().index;
            }
        }
        ++counts[is_kept_same ? "kept program gives the same graph" : "kept program DIFFERS"];
        if (!is_kept_same) {
            out << fmt::format("{} kept program differs\n", program.name);
        }
        if (!cfg.HasValue()) {
            const Error& error = cfg.GetError();
            ++counts[std::string{NameOf(error.reason)}];
            out << fmt::format("{} stage={} refused {} {} at={} raw={} {}\n", program.name, program.stage, NameOf(error.kind),
                               NameOf(error.reason), static_cast<s64>(error.index == Error::NoIndex ? -1 : s64{error.index}),
                               AmpereDirect::HexOf(error.raw), error.message);
            continue;
        }
        ++counts["built"];
        size_t blocks{};
        size_t targets{};
        for (const Flow::Function& function : cfg.Value().Functions()) {
            blocks += function.blocks.size();
        }
        for (const Flow::JumpTable& table : cfg.Value().JumpTables()) {
            targets += table.targets.size();
        }
        const SemanticsReport report = AnalyzeSemantics(cfg.Value(), program.stage == NVN_STAGE_FRAGMENT);
        const SemanticsCensus& census = report.census;
        std::map<std::string, size_t> reasons;
        for (const Finding& finding : report.findings) {
            ++reasons[std::string{NameOf(finding.reason)}];
        }
        std::string found;
        for (const auto& [name, count] : reasons) {
            found += fmt::format(" {}={}", name, count);
            ++counts["finding " + name];
        }
        // The first place of each reason, for a look at the instructions there.
        std::map<std::string, u32> first_places;
        for (const Finding& finding : report.findings) {
            first_places.try_emplace(std::string{NameOf(finding.reason)}, finding.index);
        }
        for (const auto& [name, index] : first_places) {
            found += fmt::format(" {}@{}", name, index);
        }
        const std::string verdict = report.IsNeutral() ? "neutral" : std::string{NameOf(report.findings.front().reason)};
        const std::string inferred =
            report.inferred_scoreboard.empty() ? "clean" : std::string{NameOf(report.inferred_scoreboard.front().reason)};
        counts["total delayed results"] += census.delayed_results;
        counts["total held sources"] += census.held_sources;
        counts["total overwritten held guard"] += census.overwritten_guards;
        counts["total overwritten held uniform operand"] += census.overwritten_uniform;
        counts["total overwritten held general operand"] += census.overwritten_general;
        counts["total overwritten held general operand, writer delayed"] += census.overwritten_by_delayed;
        counts["total guards behind their own wait"] += census.guards_behind_own_wait;
        counts["programs with a guard behind its own wait"] += census.guards_behind_own_wait != 0 ? 1 : 0;
        counts["total operands released by the result alone"] += census.operands_released_by_result;
        counts["total counted waits"] += census.counted_waits;
        counts["total queued results without a barrier"] += census.queued_without_barrier;
        counts["total results at counted waits: queued"] += census.counted_queued_results;
        counts["total results at counted waits: other"] += census.counted_other_results;
        counts["total uniform reads in a run of lanes apart"] += census.uniform_reads_in_run;
        counts["total uniform reads in a run of lanes apart, past a transfer"] += census.uniform_reads_past_transfer;
        counts["total uniform reads across a parting"] += census.uniform_reads_across_parting;
        counts["total uniform reads across a parting: lost on the taken side only"] += census.uniform_reads_lost_taken;
        counts["total uniform reads across a parting: lost on the other side only"] += census.uniform_reads_lost_untaken;
        counts["total uniform reads across a parting: lost at a wait only"] += census.uniform_reads_lost_waiting;
        counts["total memory accesses apart: by a branch"] += census.memory_apart_by_branch;
        counts["total memory accesses apart: a load under its guard only"] += census.memory_loads_under_guard;
        counts["total memory accesses apart: a write under its guard only"] += census.memory_writes_under_guard;
        const bool has_memory_under_guard{census.memory_loads_under_guard + census.memory_writes_under_guard != 0};
        const bool is_memory_guard_only{census.memory_apart_by_branch == 0 && has_memory_under_guard};
        counts["programs whose memory accesses apart are all under a guard only"] += is_memory_guard_only ? 1 : 0;
        counts["programs whose memory accesses apart are all loads under a guard only"] +=
            is_memory_guard_only && census.memory_writes_under_guard == 0 ? 1 : 0;
        const bool has_other_findings{std::ranges::any_of(report.findings, [](const Finding& finding) {
            return finding.reason != Reason::ReconvergenceMemory;
        })};
        counts["programs held back by memory accesses under a guard only and nothing else"] +=
            is_memory_guard_only && !has_other_findings ? 1 : 0;
        const auto is_uniform = [](const Finding& finding) { return NameOf(finding.reason).starts_with("Uniform"); };
        counts["basis uniform: clean without the inferred rule"] += std::ranges::none_of(report.findings, is_uniform) ? 1 : 0;
        counts["basis uniform: clean with the inferred rule"] += report.inferred_uniform.empty() ? 1 : 0;
        for (const Finding& finding : report.inferred_uniform) {
            ++counts["inferred uniform findings " + std::string{NameOf(finding.reason)}];
        }
        ++counts["verdict " + verdict];
        ++counts["inferred scoreboard " + inferred];
        // The scoreboard alone, and with the analyses every model shares (reconvergence,
        // uniformity, memory).
        const auto is_scoreboard = [](const Finding& finding) {
            return NameOf(finding.reason).starts_with("Scoreboard") || finding.reason == Reason::OperandsNotDescribed;
        };
        const bool is_strict_clean = std::ranges::none_of(report.findings, is_scoreboard);
        const bool is_inferred_clean = report.inferred_scoreboard.empty();
        const bool are_others_clean = std::ranges::all_of(report.findings, is_scoreboard);
        counts["basis scoreboard: clean without inferred rules"] += is_strict_clean ? 1 : 0;
        counts["basis scoreboard: clean with inferred rules"] += is_inferred_clean ? 1 : 0;
        counts["basis other analyses: clean"] += are_others_clean ? 1 : 0;
        counts["basis all: neutral without inferred rules"] += report.IsNeutral() ? 1 : 0;
        counts["basis all: neutral with inferred rules"] += report.IsNeutralByInference() ? 1 : 0;
        found += fmt::format(" inferred:{}", inferred);
        // The scoreboard under each set of rules.
        struct Variant {
            const char* name;
            ScoreboardRules rules;
        };
        static constexpr Variant VARIANTS[]{
            {"none", {}},
            {"all", {true, true, true, true, true, 0}},
            {"all but wait", {false, true, true, true, true, 0}},
            {"all but guard", {true, false, true, true, true, 0}},
            {"all but uniform", {true, true, false, true, true, 0}},
            {"all but guarded users", {true, true, true, true, false, 0}},
            {"all but order", {true, true, true, false, false, 0}},
            {"all and one more", {true, true, true, true, true, 1}},
        };
        found += " rules:";
        std::string needs;
        for (const Variant& variant : VARIANTS) {
            const ScoreboardReport scoreboard = AnalyzeScoreboard(cfg.Value(), variant.rules);
            const std::string_view name{variant.name};
            if (is_inferred_clean && !is_strict_clean && name.starts_with("all but ") && !scoreboard.findings.empty()) {
                // A program the inferred rules clear, and a rule it does not clear without.
                needs += fmt::format("{}{}", needs.empty() ? "" : "+", name.substr(8));
                ++counts[fmt::format("cleared by inferred rules: needs {}", name.substr(8))];
            }
            const std::string prefix = fmt::format("rules {}: ", variant.name);
            counts[prefix + "programs clean"] += scoreboard.findings.empty() ? 1 : 0;
            counts[prefix + "programs neutral"] += scoreboard.findings.empty() && are_others_clean ? 1 : 0;
            std::set<Reason> seen;
            for (const Finding& finding : scoreboard.findings) {
                ++counts[prefix + "findings " + std::string{NameOf(finding.reason)}];
                seen.insert(finding.reason);
            }
            for (const Reason reason : seen) {
                ++counts[prefix + "programs with " + std::string{NameOf(reason)}];
            }
            if (std::string_view{variant.name} == "all") {
                // What is left under every rule, by the two operations that meet.
                for (const FindingCause& cause : scoreboard.causes) {
                    ++counts[fmt::format("left {}: {:03x} in flight, met by {:03x}", NameOf(cause.finding.reason),
                                         OpcodeOf(program.code[cause.user]), OpcodeOf(program.code[cause.finding.index]))];
                }
            }
            counts[prefix + "overwritten held guard"] += scoreboard.census.overwritten_guards;
            counts[prefix + "overwritten held uniform operand"] += scoreboard.census.overwritten_uniform;
            counts[prefix + "overwritten held general operand"] += scoreboard.census.overwritten_general;
            counts[prefix + "overwritten held general operand, writer delayed"] += scoreboard.census.overwritten_by_delayed;
            counts[prefix + "guards behind their own wait"] += scoreboard.census.guards_behind_own_wait;
            counts[prefix + "results at counted waits: queued"] += scoreboard.census.counted_queued_results;
            counts[prefix + "results at counted waits: other"] += scoreboard.census.counted_other_results;
            // The first place of each reason under these rules.
            std::string places;
            for (const Reason reason : seen) {
                const auto first = std::ranges::find(scoreboard.findings, reason, &Finding::reason);
                places += fmt::format("{}{}@{}", places.empty() ? "" : "+", NameOf(reason), first->index);
            }
            found += fmt::format("{}{}", &variant == VARIANTS ? "" : ",", places.empty() ? "clean" : places);
        }
        if (is_inferred_clean && !is_strict_clean) {
            ++counts["cleared by inferred rules: needs exactly " + needs];
            found += fmt::format(" needs:{}", needs.empty() ? "none-alone" : needs);
        }
        // Why each write to a uniform register or predicate is not proven uniform.
        for (const UniformRefusal& refusal : report.uniform_refusals) {
            std::string cause;
            cause += refusal.is_diverged ? "diverged " : "";
            cause += refusal.is_masked ? "masked " : "";
            cause += refusal.is_varying ? "varying " : "";
            bool has_general{};
            bool has_predicate{};
            bool has_uniform{};
            for (u32 slot = 0; slot < Slot::COUNT; ++slot) {
                if (!refusal.inputs.test(slot)) {
                    continue;
                }
                has_uniform = has_uniform || Slot::IsUniform(slot);
                has_general = has_general || slot < Slot::UR;
                has_predicate = has_predicate || (slot >= Slot::P && slot < Slot::UP);
            }
            cause += has_general ? "input-R " : "";
            cause += has_predicate ? "input-P " : "";
            cause += has_uniform ? "input-uniform " : "";
            cause += refusal.stays ? "(stays)" : "(inferred rule)";
            ++counts["uniform refusal cause: " + cause];
            ++counts[fmt::format("uniform refusal opcode {:03x}: {}", OpcodeOf(program.code[refusal.index]), cause)];
        }
        // Structurization against the graph, then the pass list on marks for every operand.
        const auto flow = VerifyFlow(cfg.Value(), Shader::HostTranslateInfo{}, false);
        std::string flow_text;
        if (flow.HasValue()) {
            const FlowReport& flow_report = flow.Value();
            ++counts["flow verified"];
            counts["flow edges"] += flow_report.edges;
            counts["flow edges no run took"] += flow_report.untaken_edges.size();
            counts["flow programs with an edge no run took"] += flow_report.untaken_edges.empty() ? 0 : 1;
            counts["flow runs"] += flow_report.walks;
            counts["flow runs cut at the step limit"] += flow_report.cut_walks;
            flow_text = fmt::format("flow=ok edges={} untaken={} runs={} cut={}", flow_report.edges,
                                    flow_report.untaken_edges.size(), flow_report.walks, flow_report.cut_walks);
            for (const auto& [from, to] : flow_report.untaken_edges) {
                flow_text += fmt::format(" untaken:{}>{}", from, to);
            }
        } else {
            ++counts["flow " + std::string{NameOf(flow.GetError().reason)}];
            flow_text = fmt::format("flow={} at={} {}", NameOf(flow.GetError().reason), flow.GetError().index,
                                    flow.GetError().message);
        }
        const AmpereDirect::MarkedProgram marked = AmpereDirect::TranslateMarked(cfg.Value());
        const bool passes_clean = marked.error.empty() && marked.registers_left == 0 && marked.predicates_left == 0;
        ++counts[passes_clean ? "passes clean" : "passes failed"];
        counts["phis"] += marked.phis;
        counts["phis of one value"] += marked.one_value_phis;
        counts["phis without a type"] += marked.untyped_phis;
        counts[marked.one_value_phis != 0 ? "programs with a phi of one value" : "programs without a phi of one value"] += marked.error.empty() ? 1 : 0;
        const std::string passes_text =
            marked.error.empty() ? fmt::format("passes=ok marks={} blocks={} registers_left={} predicates_left={}", marked.marks,
                                               marked.blocks, marked.registers_left, marked.predicates_left)
                                 : fmt::format("passes=error {}", marked.error);
        out << fmt::format("{} {} {}\n", program.name, flow_text, passes_text);
        out << fmt::format("{} stage={} built functions={} blocks={} tables={} targets={} verdict={} delayed={} held={} "
                           "lane={} uniform_writes={} derivatives={} scopes={} warpsync={} shared_writes={} findings:{}\n",
                           program.name, program.stage, cfg.Value().Functions().size(), blocks, cfg.Value().JumpTables().size(),
                           targets, verdict, census.delayed_results, census.held_sources, census.lane_operations,
                           census.uniform_writes, census.implicit_derivatives, census.reconvergence_scopes, census.warp_syncs,
                           census.shared_memory_writes, found);
    }
    for (const auto& [name, count] : counts) {
        out << fmt::format("# {} {}\n", name, count);
    }
    REQUIRE(out.good());
}

namespace {

/// The targets of every table branch of a program, by the instruction that branches.
using BranchTargets = std::map<u32, std::vector<u32>>;

BranchTargets DirectTargets(const Flow::CFG& cfg) {
    BranchTargets tables;
    for (const Flow::Function& function : cfg.Functions()) {
        for (const Block* const block : function.blocks) {
            if (block->end_class != EndClass::IndirectBranch) {
                continue;
            }
            std::vector<u32>& targets = tables[block->decided_by];
            for (const Flow::IndirectTarget& target : block->indirect_branches) {
                targets.push_back(target.address);
            }
            std::ranges::sort(targets);
        }
    }
    return tables;
}

/// The same from the lowering and the Maxwell flow graph. A branch is named by the native instruction whose
/// lowered code holds it: the last one that starts before the end of the branch's block.
VideoCommon::Nvn::NvnShaderSource SourceOf(const AmpereDirect::CorpusProgram& program) {
    std::vector<u8> code_area = program.header;
    const auto* const code_bytes = reinterpret_cast<const u8*>(program.code.data());
    code_area.insert(code_area.end(), code_bytes, code_bytes + program.code.size() * sizeof(Instruction));
    code_area.insert(code_area.end(), program.c1.begin(), program.c1.end());
    return AmpereExec::MakeSource(program.control, code_area);
}

/// What the Maxwell table tracking makes of every lowered table branch: where it reads the table, how many
/// entries, and the addresses it gets. For the programs whose targets the lowering's map does not hold.
std::string LegacyTableText(const AmpereDirect::CorpusProgram& program) {
    std::string text;
    try {
        const VideoCommon::Nvn::NvnShaderSource source = SourceOf(program);
        VideoCommon::Nvn::NvnEnvironment env{source, nullptr};
        const bool compute = env.ShaderStage() == Shader::Stage::Compute;
        const u32 flow_start = env.StartAddress() + (compute ? 0U : static_cast<u32>(sizeof(Shader::ProgramHeader)));
        const std::vector<u64>& code = env.LoweredNative()->code;
        text += fmt::format(" captured={}", code.size() >= 2 ? code[code.size() - 2] : 0);
        for (Shader::Maxwell::Location pc{flow_start}; pc.Offset() / 8 < code.size(); ++pc) {
            const u64 instruction = env.ReadInstruction(pc.Offset());
            if (instruction == 0) {
                break;
            }
            if ((instruction >> 52) != 0xe25) {
                continue;
            }
            const auto table = Shader::Maxwell::TrackIndirectBranchTable(env, pc, Shader::Maxwell::Location{flow_start});
            if (!table) {
                text += fmt::format(" brx@{:#x}:untracked", pc.Offset());
                continue;
            }
            text += fmt::format(" brx@{:#x}:c{}[{:#x}]x{} offset={} values=", pc.Offset(), table->cbuf_index, table->cbuf_offset,
                                table->num_entries, table->branch_offset);
            for (u32 entry = 0; entry < table->num_entries && entry < 12; ++entry) {
                const u32 value = env.ReadCbufValue(table->cbuf_index, table->cbuf_offset + entry * 4);
                // The address the Maxwell flow graph asks the map for (AnalyzeBRX, a relative branch).
                const u32 target = value + pc.Offset() + static_cast<u32>(table->branch_offset) + 8;
                bool is_mapped = true;
                try {
                    static_cast<void>(env.TranslateProgramAddress(target));
                } catch (const std::exception&) {
                    is_mapped = false;
                }
                text += fmt::format("{:#x}>{:#x}{},", value, target, is_mapped ? "" : "(unmapped)");
            }
        }
    } catch (const std::exception& exception) {
        text += fmt::format(" ({})", exception.what());
    }
    return text;
}

BranchTargets LegacyTargets(const AmpereDirect::CorpusProgram& program) {
    const VideoCommon::Nvn::NvnShaderSource source = SourceOf(program);
    VideoCommon::Nvn::NvnEnvironment env{source, nullptr};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    const bool compute = env.ShaderStage() == Shader::Stage::Compute;
    const u32 flow_start = env.StartAddress() + (compute ? 0U : static_cast<u32>(sizeof(Shader::ProgramHeader)));
    Shader::Maxwell::Flow::CFG cfg{env, flow_pool, flow_start};
    // The lowering's map ends where its capture ended, which can be before the end of the instruction area.
    const std::vector<u64>& lowered = env.LoweredNative()->code;
    const u32 captured = static_cast<u32>((std::min<u64>)(lowered[lowered.size() - 2], program.code.size()));
    BranchTargets tables;
    for (const Shader::Maxwell::Flow::Function& function : cfg.Functions()) {
        for (const Shader::Maxwell::Flow::Block& block : function.blocks) {
            if (block.end_class != Shader::Maxwell::Flow::EndClass::IndirectBranch) {
                continue;
            }
            u32 branch = ~0U;
            for (u32 index = 0; index < captured; ++index) {
                if (env.TranslateProgramAddress(index * 16) < block.end.Offset()) {
                    branch = index;
                }
            }
            std::vector<u32>& targets = tables[branch];
            for (const Shader::Maxwell::Flow::IndirectBranch& target : block.indirect_branches) {
                targets.push_back(target.address);
            }
            std::ranges::sort(targets);
        }
    }
    return tables;
}

std::string TargetsText(const BranchTargets& tables) {
    std::string text;
    for (const auto& [branch, targets] : tables) {
        text += fmt::format(" {}:[{:#x}]", branch, fmt::join(targets, ","));
    }
    return text;
}

} // namespace

/// Not a check: the targets of the table branches as the direct flow graph has them, against the lowering and the
/// Maxwell flow graph, for every program of the corpus (NXN1X_AMP_DUMPS). One line a program that has a table branch
/// on either side goes to NXN1X_AMP_INDIRECT_OUT. Run on request: ampere_tests "[.amp_indirect_legacy]".
TEST_CASE("Ampere table branch targets against the lowering", "[.amp_indirect_legacy]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_INDIRECT_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_INDIRECT_OUT");
    }
    const std::vector<AmpereDirect::CorpusProgram> programs = AmpereDirect::LoadCorpus(dumps);
    REQUIRE_FALSE(programs.empty());
    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    std::map<std::string, size_t> counts;
    for (const AmpereDirect::CorpusProgram& program : programs) {
        const auto cfg = Flow::BuildCFG(program.code, program.c1);
        const BranchTargets direct = cfg.HasValue() ? DirectTargets(cfg.Value()) : BranchTargets{};
        const std::string direct_state = cfg.HasValue() ? "built" : std::string{NameOf(cfg.GetError().reason)};
        BranchTargets legacy;
        std::string legacy_state = "built";
        try {
            legacy = LegacyTargets(program);
        } catch (const std::exception& exception) {
            legacy_state = "refused";
            const std::string_view what{exception.what()};
            out << fmt::format("{} legacy refused: {}{}\n", program.name, what,
                               what.starts_with("Invalid native indirect") ? LegacyTableText(program) : std::string{});
        }
        const bool has_table = std::ranges::any_of(program.code, [](const Instruction& instruction) {
            const u32 opcode = instruction.Bits(0, 12);
            return opcode == 0x949 || opcode == 0x958;
        });
        std::string verdict;
        if (!has_table) {
            verdict = "no table branch";
        } else if (!cfg.HasValue() || legacy_state != "built") {
            verdict = fmt::format("table branch, direct {}, legacy {}", cfg.HasValue() ? "built" : "refused", legacy_state);
        } else {
            verdict = direct == legacy ? "table branch, same targets" : "table branch, TARGETS DIFFER";
        }
        ++counts[verdict];
        if (has_table) {
            out << fmt::format("{} {} direct={}{} legacy={}{}\n", program.name, verdict, direct_state, TargetsText(direct),
                               legacy_state, TargetsText(legacy));
        }
    }
    for (const auto& [name, count] : counts) {
        out << fmt::format("# {} {}\n", name, count);
    }
    REQUIRE(out.good());
}
