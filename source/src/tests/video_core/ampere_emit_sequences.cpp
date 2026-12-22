// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs short native programs through the direct frontend's emitter on the GPU: guards, results
// behind barriers, branches, loops and results that replace their own sources. The expected
// values are written out by hand here; nothing of the frontend computes them.

#include <array>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "ampere_direct_words.h"
#include "ampere_emit_run.h"
#include "shader_recompiler/frontend/ir/basic_block.h"

namespace {
using namespace AmpereDirect::Words;
using AmpereEmit::ROWS;
using Shader::Ampere::Instruction;

constexpr u32 INPUTS = 4;
constexpr u32 OUTPUTS = 2;
constexpr u32 WIDTH = INPUTS + OUTPUTS;
constexpr u32 WORD = 4;
constexpr u32 BASE = 8;            // the register with the thread's place in shared memory
constexpr u32 BODY = 2 + INPUTS;   // the index of the first instruction after the loads
constexpr u32 NOT = 8;             // added to a predicate's number: its negation as a guard
constexpr u32 WAIT_SB0 = 1;
constexpr u32 WAIT_SB1 = 2;

using Row = std::array<u32, INPUTS>;
using Results = std::array<u32, OUTPUTS>;

/// a: 0-6, b: 0-4, c: any word, d: 0-79.
Row InputsOf(u32 row) {
    return {row % 7, (row / 7) % 5, row * 0x9e3779b9U + 1, (row * 13) % 80};
}

/// ISETP.NE.U32.AND Pp, PT, Ra, Rb, PT
Instruction CompareReg(u32 predicate, u32 a, u32 b) {
    return Make(0x0000720c | (a << 24), b, 0x03f05070 | (predicate << 17), 0x000fe200);
}

/// The thread's row base and its inputs in R0-R3; `barrier` puts every load's result behind it.
std::vector<Instruction> Prologue(u32 barrier = NO_BARRIER) {
    std::vector<Instruction> code{ThreadNumber(BASE), MulImm(BASE, BASE, WIDTH * WORD)};
    for (u32 input = 0; input < INPUTS; ++input) {
        code.push_back(Schedule(LoadRow(input, BASE, input * WORD), barrier, NO_BARRIER, 0));
    }
    return code;
}

std::vector<Instruction> Program(std::vector<Instruction> code, std::initializer_list<Instruction> body) {
    code.insert(code.end(), body.begin(), body.end());
    return code;
}

Instruction StoreResult(u32 column, u32 source) {
    return StoreRow(BASE, (INPUTS + column) * WORD, source);
}

struct Sequence {
    std::string_view name;
    std::vector<Instruction> code;
    std::function<Results(const Row&)> expected;
};

std::vector<Sequence> Sequences() {
    std::vector<Sequence> all;
    // SEL R4, RZ, -1, !P0 followed by an in-place IABS. Also cover the signed
    // minimum and arbitrary input words without invoking C++ signed overflow.
    all.push_back({"IABS of a predicate mask and a signed word",
                   Program(Prologue(), {Compare(0, 0), Make(0xff047807, 0xffffffff, 0x04000000, 0x000fe200),
                                        Make(0x00047213, 4, 0, 0x000fe400), MovImm(2, 0x80000000, NOT + 0),
                                        Make(0x00057213, 2, 0, 0x000fe400), StoreResult(0, 4), StoreResult(1, 5), Exit()}),
                   [](const Row& in) {
                       const bool predicate{in[0] != 3};
                       const u32 word{predicate ? in[2] : 0x80000000U};
                       return Results{predicate ? 1U : 0U, word >> 31 ? 0U - word : word};
                   }});
    // 6: P0 = a != 3   7: @P0 R4 = a + c   8: @!P0 R4 = 0x1234   9: R5 = R4 + R4
    all.push_back({"a guard chooses between two writes of one register",
                   Program(Prologue(), {Compare(0, 0), WithGuard(AddReg(4, 0, 2), 0), MovImm(4, 0x1234, NOT + 0), AddReg(5, 4, 4),
                                        StoreResult(0, 4), StoreResult(1, 5), Exit()}),
                   [](const Row& in) {
                       const u32 chosen{in[0] != 3 ? in[0] + in[2] : 0x1234};
                       return Results{chosen, chosen + chosen};
                   }});
    // 6: P0 = a != 3   7: @P0 P0 = b != 3   8: R4 = 0x11   9: @P0 R4 = 0x22   10: R5 = 0x33   11: @!P0 R5 = 0x44
    all.push_back({"a guarded compare replaces its own guard",
                   Program(Prologue(), {Compare(0, 0), WithGuard(Compare(0, 1), 0), MovImm(4, 0x11), MovImm(4, 0x22, 0), MovImm(5, 0x33),
                                        MovImm(5, 0x44, NOT + 0), StoreResult(0, 4), StoreResult(1, 5), Exit()}),
                   [](const Row& in) {
                       const bool both{in[0] != 3 && in[1] != 3};
                       return Results{both ? 0x22U : 0x11U, both ? 0x33U : 0x44U};
                   }});
    // 6: R0 = R0 + R0   7: R2 = R0 + R2   8-10: R0 and R2 change places through R4
    all.push_back({"results replace their sources and two registers change places",
                   Program(Prologue(), {AddReg(0, 0, 0), AddReg(2, 0, 2), MovReg(4, 0), MovReg(0, 2), MovReg(2, 4), StoreResult(0, 0),
                                        StoreResult(1, 2), Exit()}),
                   [](const Row& in) {
                       const u32 doubled{in[0] + in[0]};
                       return Results{doubled + in[2], doubled};
                   }});
    // 6: R4 = a + c   7: R4 = high word of (R4:R2 << d)   8: R2 = R2 << d
    all.push_back({"a 64-bit shift writes over the pair it reads",
                   Program(Prologue(), {AddReg(4, 0, 2), ShiftLeftHigh(4, 2, 3, 4), ShiftLeftLow(2, 2, 3), StoreResult(0, 2),
                                        StoreResult(1, 4), Exit()}),
                   [](const Row& in) {
                       const u64 wide{(u64{in[0] + in[2]} << 32) | in[2]};
                       const u32 places{in[3]};
                       const u64 shifted{places >= 64 ? 0 : wide << places};
                       return Results{places >= 32 ? 0 : in[2] << places, static_cast<u32>(shifted >> 32)};
                   }});
    // 6: R4 = 0   7: R2 = R2 + R0   8: R4 = R4 + 1   9: P0 = R4 != 3   10: @P0 BRA 7
    all.push_back({"a loop every thread takes three times",
                   Program(Prologue(),
                           {MovImm(4, 0), AddReg(2, 2, 0), Add(4, 4), Compare(0, 4), Bra(BODY + 4, BODY + 1, 0), StoreResult(0, 2),
                            StoreResult(1, 4), Exit()}),
                   [](const Row& in) { return Results{in[2] + 3 * in[0], 3}; }});
    // 6: R4 = 0   7: R5 = b + 1   8: BSSY B0, 14   9: R2 = R2 + R0   10: R4 = R4 + 1   11: P0 = R4 != R5
    // 12: @P0 BRA 9   13: BSYNC B0
    all.push_back({"a loop whose count differs between threads",
                   Program(Prologue(), {MovImm(4, 0), Add(5, 1), Bssy(BODY + 2, BODY + 8, 0), AddReg(2, 2, 0), Add(4, 4), CompareReg(0, 4, 5),
                                        Bra(BODY + 6, BODY + 3, 0), Bsync(0), StoreResult(0, 2), StoreResult(1, 4), Exit()}),
                   [](const Row& in) { return Results{in[2] + (in[1] + 1) * in[0], in[1] + 1}; }});
    // 6: P0 = a != 3   7: BSSY B0, 13   8: @P0 BRA 11   9: R4 = 0x1111   10: BRA 12   11: R4 = a + c
    // 12: BSYNC B0   13: R5 = R4 + b
    all.push_back({"two ways through a barrier's scope meet again",
                   Program(Prologue(), {Compare(0, 0), Bssy(BODY + 1, BODY + 7, 0), Bra(BODY + 2, BODY + 5, 0), MovImm(4, 0x1111),
                                        Bra(BODY + 4, BODY + 6), AddReg(4, 0, 2), Bsync(0), AddReg(5, 4, 1), StoreResult(0, 4),
                                        StoreResult(1, 5), Exit()}),
                   [](const Row& in) {
                       const u32 chosen{in[0] != 3 ? in[0] + in[2] : 0x1111};
                       return Results{chosen, chosen + in[1]};
                   }});
    // The loads arrive behind SB0. 6: R4 = a + c, issued when SB0 is clear   7: R5 = R4 + R4
    all.push_back({"a reader waits for the barrier its sources are behind",
                   Program(Prologue(0), {Schedule(AddReg(4, 0, 2), NO_BARRIER, NO_BARRIER, WAIT_SB0), AddReg(5, 4, 4), StoreResult(0, 4),
                                         StoreResult(1, 5), Exit()}),
                   [](const Row& in) { return Results{in[0] + in[2], 2 * (in[0] + in[2])}; }});
    // The loads arrive behind SB0. 6: DEPBAR.LE SB0, 0   7: R4 = a + c   8: R5 = R4 + b
    all.push_back({"DEPBAR waits for every result behind its barrier",
                   Program(Prologue(0), {DepbarLe(0, 0), AddReg(4, 0, 2), AddReg(5, 4, 1), StoreResult(0, 4), StoreResult(1, 5), Exit()}),
                   [](const Row& in) { return Results{in[0] + in[2], in[0] + in[2] + in[1]}; }});
    // 6: R4 = a + c   7: STS holds R4 behind SB0   8: R4 = 0x55, issued when SB0 is clear   9: R5 = R4 + b
    all.push_back({"a store's source is replaced only after the store let go of it",
                   Program(Prologue(), {AddReg(4, 0, 2), Schedule(StoreResult(0, 4), NO_BARRIER, 0, 0),
                                        Schedule(MovImm(4, 0x55), NO_BARRIER, NO_BARRIER, WAIT_SB0), AddReg(5, 4, 1), StoreResult(1, 5), Exit()}),
                   [](const Row& in) { return Results{in[0] + in[2], 0x55 + in[1]}; }});
    // 6: R4 = a + c behind SB1   7: P0 = a != 3   8: @P0 R5 = R4 + b after SB1   9: @!P0 R5 = 7   10: R4 after SB1
    all.push_back({"a guarded reader and an unguarded one wait for the same result",
                   Program(Prologue(), {Schedule(AddReg(4, 0, 2), 1, NO_BARRIER, 0), Compare(0, 0),
                                        Schedule(WithGuard(AddReg(5, 4, 1), 0), NO_BARRIER, NO_BARRIER, WAIT_SB1), MovImm(5, 7, NOT + 0),
                                        Schedule(StoreResult(0, 4), NO_BARRIER, NO_BARRIER, WAIT_SB1), StoreResult(1, 5), Exit()}),
                   [](const Row& in) { return Results{in[0] + in[2], in[0] != 3 ? in[0] + in[2] + in[1] : 7}; }});
    return all;
}

struct Unsafe {
    std::string_view name;
    std::vector<Instruction> code;
};

/// Programs whose result on the device depends on when a delayed result arrives. In instruction
/// order they have one answer, so nothing here may be handed to the emitter.
std::vector<Unsafe> UnsafePrograms() {
    return {
        {"a reader does not wait for its sources",
         Program(Prologue(0), {AddReg(4, 0, 2), StoreResult(0, 4), StoreResult(1, 4), Exit()})},
        {"a reader waits for another barrier than its sources'",
         Program(Prologue(0), {Schedule(AddReg(4, 0, 2), NO_BARRIER, NO_BARRIER, WAIT_SB1), StoreResult(0, 4), StoreResult(1, 4), Exit()})},
        {"a held source is replaced while the store still reads it",
         Program(Prologue(), {AddReg(4, 0, 2), Schedule(StoreResult(0, 4), NO_BARRIER, 0, 0), MovImm(4, 0x55), StoreResult(1, 4), Exit()})},
    };
}

bool IsAccepted(std::string_view analysis) {
    return analysis == "neutral" || analysis == "inferred";
}

} // namespace

TEST_CASE("Ampere vertex IABS avoids SAbs on a selected mask", "[video_core][ampere][amp_emit]") {
    // The arithmetic alone also passes on drivers that hang on the full vertex program.
    Shader::ObjectPool<Shader::IR::Inst> pool{32};
    Shader::IR::Block block{pool};
    Shader::IR::IREmitter ir{block};
    Shader::Ampere::EmitSettings settings{};
    settings.stage = Shader::Stage::VertexB;
    const auto select = Make(0xff047807, 0xffffffff, 0x04000000, 0x000fe200);
    const auto iabs = Make(0x00027213, 4, 0, 0x000fe400);
    REQUIRE(Shader::Ampere::EmitInstruction(ir, select, settings).IsEmitted());
    REQUIRE(Shader::Ampere::EmitInstruction(ir, iabs, settings).IsEmitted());
    for (const auto& inst : block) {
        CHECK(inst.GetOpcode() != Shader::IR::Opcode::IAbs32);
    }
}

TEST_CASE("Ampere emitter runs sequences on the GPU as written", "[video_core][ampere][amp_emit]") {
    std::string why;
    const std::unique_ptr<AmpereExec::ComputeDevice> device = AmpereExec::ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const AmpereExec::HostSettings settings = AmpereExec::ChooseSettings(device.get()).value();
    std::vector<u32> rows(static_cast<size_t>(ROWS) * WIDTH);
    for (u32 row = 0; row < ROWS; ++row) {
        const Row inputs{InputsOf(row)};
        std::copy(inputs.begin(), inputs.end(), rows.begin() + row * WIDTH);
    }

    std::string report;
    for (const Sequence& sequence : Sequences()) {
        INFO(sequence.name);
        const AmpereEmit::DirectProgram program = AmpereEmit::TranslateDirect(sequence.code, WIDTH, settings);
        REQUIRE(program.error.empty());
        REQUIRE(program.refusals.empty());
        CHECK(program.operand_notes.empty());
        const AmpereEmit::RunResult run = AmpereEmit::RunRows(*device, program, rows, WIDTH);
        REQUIRE(run.error.empty());
        u32 different{};
        std::string first;
        for (u32 row = 0; row < ROWS; ++row) {
            const Row inputs{InputsOf(row)};
            const Results expected{sequence.expected(inputs)};
            const std::span<const u32> got{run.rows.data() + row * WIDTH, WIDTH};
            const bool same{std::equal(inputs.begin(), inputs.end(), got.begin()) &&
                            std::equal(expected.begin(), expected.end(), got.begin() + INPUTS)};
            if (same) {
                continue;
            }
            ++different;
            if (first.empty()) {
                first = fmt::format("row {}: inputs {:08x}, expected {:08x}, host {:08x}", row, fmt::join(inputs, " "),
                                    fmt::join(expected, " "), fmt::join(got.subspan(INPUTS), " "));
            }
        }
        report += fmt::format("{:8} {:10} {} {}\n", different == 0 ? "EXACT" : "MISMATCH", program.analysis, sequence.name, first);
        INFO(first);
        CHECK(different == 0);
        CHECK(IsAccepted(program.analysis));
    }
    for (const Unsafe& unsafe : UnsafePrograms()) {
        INFO(unsafe.name);
        const AmpereEmit::DirectProgram program = AmpereEmit::TranslateDirect(unsafe.code, WIDTH, settings);
        report += fmt::format("{:8} {:10} {}\n", "NOT RUN", program.analysis, unsafe.name);
        CHECK_FALSE(IsAccepted(program.analysis));
    }
    if (const char* const out_path = std::getenv("NXN1X_AMP_SEQUENCE_OUT")) {
        std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
        out << report;
    }
}
