// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs what the direct frontend's emitter writes on the GPU: flow graph, emitter, the shared
// passes, SPIR-V, a compute dispatch. The expected values come from outside this project: rows a
// device recorded for the same native programs (a local file, named by NXN1X_AMP_ORIN).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "ampere_direct_corpus.h"
#include "ampere_emit_run.h"
#include "shader_recompiler/frontend/ir/basic_block.h"

namespace {
using namespace AmpereEmit;

/// How one output word differs from the recorded one.
enum class Difference : u8 {
    NanBits,
    DenormalInput,
    DenormalOutput,
    OneUlp,
    Other,
    COUNT,
};

constexpr std::array<std::string_view, static_cast<size_t>(Difference::COUNT)> DIFFERENCE_NAMES{
    "nan-bits", "denormal-in", "denormal-out", "one-ulp", "other",
};

bool IsNan(u32 bits) {
    return (bits & 0x7f800000) == 0x7f800000 && (bits & 0x007fffff) != 0;
}

bool IsDenormal(u32 bits) {
    return (bits & 0x7f800000) == 0 && (bits & 0x007fffff) != 0;
}

/// Zero, a denormal or the smallest normal: where a result can be tiny before it is rounded.
bool IsAtMostSmallestNormal(u32 bits) {
    return (bits & 0x7fffffff) <= 0x00800000;
}

Difference Classify(const RecordedOp& op, std::span<const u32> row, u32 column, u32 actual) {
    const u32 expected{row[column]};
    for (size_t input = 0; input < op.ins.size(); ++input) {
        if (op.ins[input] == 'f' && IsDenormal(row[input])) {
            return Difference::DenormalInput;
        }
    }
    if (op.outs[column - op.ins.size()] != 'f') {
        return Difference::Other;
    }
    if (IsNan(expected) && IsNan(actual)) {
        return Difference::NanBits;
    }
    if (IsAtMostSmallestNormal(expected) && IsAtMostSmallestNormal(actual)) {
        return Difference::DenormalOutput;
    }
    const u32 distance{expected > actual ? expected - actual : actual - expected};
    return distance == 1 ? Difference::OneUlp : Difference::Other;
}

struct Comparison {
    std::array<u32, static_cast<size_t>(Difference::COUNT)> counts{};
    u32 different_words{};
    std::string first_other;
};

Comparison Compare(const RecordedOp& op, std::span<const u32> actual) {
    Comparison result;
    const u32 width{op.Width()};
    const u32 inputs{static_cast<u32>(op.ins.size())};
    for (u32 row = 0; row < ROWS; ++row) {
        const std::span<const u32> expected{op.rows.data() + row * width, width};
        for (u32 column = inputs; column < width; ++column) {
            const u32 got{actual[row * width + column]};
            if (got == expected[column]) {
                continue;
            }
            ++result.different_words;
            const Difference difference{Classify(op, expected, column, got)};
            ++result.counts[static_cast<size_t>(difference)];
            if (difference == Difference::Other && result.first_other.empty()) {
                result.first_other = fmt::format("row {} output {}: inputs {:08x}, recorded {:08x}, host {:08x}", row,
                                                 column - inputs, fmt::join(expected.first(inputs), " "), expected[column], got);
            }
        }
    }
    return result;
}

std::string DescribeCounts(const Comparison& comparison) {
    std::string text;
    for (size_t index = 0; index < comparison.counts.size(); ++index) {
        if (comparison.counts[index] != 0) {
            text += fmt::format(" {}={}", DIFFERENCE_NAMES[index], comparison.counts[index]);
        }
    }
    return text;
}

/// The words of every output column cleared, so that a result can only come from the program.
std::vector<u32> InputsOnly(const RecordedOp& op) {
    std::vector<u32> rows{op.rows};
    const u32 width{op.Width()};
    for (u32 row = 0; row < ROWS; ++row) {
        std::fill(rows.begin() + row * width + op.ins.size(), rows.begin() + (row + 1) * width, 0U);
    }
    return rows;
}

} // namespace

TEST_CASE("Ampere emitter matches the rows a device recorded", "[.amp_emit_orin]") {
    const char* const pack_path = std::getenv("NXN1X_AMP_ORIN");
    if (pack_path == nullptr) {
        SKIP("set NXN1X_AMP_ORIN to a file amp_orin_pack.py wrote");
    }
    std::string why;
    const std::unique_ptr<AmpereExec::ComputeDevice> device = AmpereExec::ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const AmpereExec::HostSettings settings = AmpereExec::ChooseSettings(device.get()).value();
    const std::vector<RecordedOp> ops = LoadPack(pack_path);
    REQUIRE_FALSE(ops.empty());

    std::string report{fmt::format("device {}, {} profile\n", device->Properties().deviceName, settings.product ? "product" : "stand-in")};
    report += fmt::format("profile: float controls {}, denormals preserve {} flush {}, signed zero and nan preserve {}\n",
                          settings.profile.support_float_controls, settings.profile.support_fp32_denorm_preserve,
                          settings.profile.support_fp32_denorm_flush, settings.profile.support_fp32_signed_zero_nan_preserve);
    std::map<std::string, u32> float_modes;
    std::map<std::string, u32> verdicts;
    std::map<std::string, u32> refusals;
    std::map<std::string, u32> undecoded;
    std::map<std::string, u32> analyses;
    // fsel_cmp loads shared memory under a guard: the analysis keeps that refused (ReconvergenceMemory).
    bool is_unexplained_refusal{};
    u32 operand_notes{};
    for (const RecordedOp& op : ops) {
        std::string verdict;
        std::string detail;
        std::string analysis;
        if (op.rows.size() != static_cast<size_t>(ROWS) * op.Width()) {
            verdict = "UNSUPPORTED";
            detail = "rows wider than one word a column";
        } else {
            const DirectProgram program = TranslateDirect(op.code, op.Width(), settings);
            analysis = program.analysis;
            if (!program.needed_rules.empty()) {
                analysis += fmt::format("({})", program.needed_rules);
            }
            operand_notes += static_cast<u32>(program.operand_notes.size());
            for (const std::string& note : program.operand_notes) {
                report += fmt::format("  operands {}: {}\n", op.name, note);
            }
            if (program.undecoded) {
                verdict = "UNDECODED";
                detail = program.error;
                ++undecoded[fmt::format("{:03x} {}", program.undecoded->opcode, program.undecoded->why)];
            } else if (!program.refusals.empty()) {
                verdict = "UNSUPPORTED";
                for (const Refusal& refusal : program.refusals) {
                    const std::string reason{fmt::format("{:03x} {}", refusal.opcode, refusal.why)};
                    ++refusals[reason];
                    detail += fmt::format("@{}: {}; ", refusal.index, reason);
                }
            } else if (!program.error.empty()) {
                verdict = "ERROR";
                detail = program.error;
            } else {
                ++float_modes[FloatModesOf(program.spirv)];
                const RunResult run = RunRows(*device, program, InputsOnly(op), op.Width());
                if (!run.error.empty()) {
                    verdict = "ERROR";
                    detail = run.error;
                } else {
                    const Comparison comparison = Compare(op, run.rows);
                    const u32 other{comparison.counts[static_cast<size_t>(Difference::Other)]};
                    const u32 one_ulp{comparison.counts[static_cast<size_t>(Difference::OneUlp)]};
                    if (comparison.different_words == 0) {
                        verdict = "EXACT";
                    } else if (program.is_approximate) {
                        verdict = "APPROXIMATE";
                    } else if (other == 0 && one_ulp == 0) {
                        verdict = "HOST-FLOAT";
                    } else {
                        verdict = "MISMATCH";
                    }
                    detail = DescribeCounts(comparison);
                    if (!comparison.first_other.empty()) {
                        detail += " | " + comparison.first_other;
                    }
                }
            }
        }
        ++verdicts[verdict];
        if (!analysis.empty()) {
            ++analyses[fmt::format("{:12} {}", verdict, analysis.substr(0, analysis.find('@')))];
            is_unexplained_refusal |= analysis.find('@') != std::string::npos && op.name != "fsel_cmp";
        }
        report += fmt::format("{:12} {:24} {:28} {}\n", verdict, op.name, analysis, detail);
    }
    report += "\nverdicts\n";
    for (const auto& [verdict, count] : verdicts) {
        report += fmt::format("  {:12} {}\n", verdict, count);
    }
    report += "\nrefusals, by instruction\n";
    for (const auto& [reason, count] : refusals) {
        report += fmt::format("  {:4} {}\n", count, reason);
    }
    report += "\nverdict and what the semantics analysis says of the program\n";
    for (const auto& [pair, count] : analyses) {
        report += fmt::format("  {:4} {}\n", count, pair);
    }
    report += "\nfloat execution modes of the modules run\n";
    for (const auto& [modes, count] : float_modes) {
        report += fmt::format("  {:4} {}\n", count, modes);
    }
    report += "\nnot in the form table, by instruction\n";
    for (const auto& [reason, count] : undecoded) {
        report += fmt::format("  {:4} {}\n", count, reason);
    }
    if (const char* const out_path = std::getenv("NXN1X_AMP_EMIT_OUT")) {
        std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
        out << report;
    }
    INFO(report);
    CHECK(operand_notes == 0);
    CHECK(verdicts["ERROR"] == 0);
    CHECK(verdicts["MISMATCH"] == 0);
    CHECK_FALSE(is_unexplained_refusal);
}

namespace {

/// The program has a FADD, FMUL or FFMA that rounds other than to nearest.
bool HasDirectedRounding(std::span<const Instruction> code) {
    for (u32 index = 0; index < code.size(); ++index) {
        const auto form = Shader::Ampere::Decode(code[index], Shader::Ampere::InstIndex{index});
        if (form && Detail::DirectedRoundingOf(code[index], *form.Value())) {
            return true;
        }
    }
    return false;
}

/// How far the float outputs land from the recorded ones: the largest distance between two finite
/// values, and the rows where it passes `visible` (sin and cos give values in [-1, 1]).
struct ErrorSize {
    double largest{};
    u32 visible_rows{};
};

ErrorSize SizeOfErrors(const RecordedOp& op, std::span<const u32> actual, double visible) {
    ErrorSize result;
    const u32 width{op.Width()};
    const u32 inputs{static_cast<u32>(op.ins.size())};
    for (u32 row = 0; row < ROWS; ++row) {
        bool is_visible{};
        for (u32 column = inputs; column < width; ++column) {
            if (op.outs[column - inputs] != 'f') {
                continue;
            }
            const float expected{std::bit_cast<float>(op.rows[row * width + column])};
            const float got{std::bit_cast<float>(actual[row * width + column])};
            if (!std::isfinite(expected) || !std::isfinite(got)) {
                continue;
            }
            const double distance{std::fabs(static_cast<double>(expected) - static_cast<double>(got))};
            result.largest = (std::max)(result.largest, distance);
            is_visible |= distance > visible;
        }
        result.visible_rows += is_visible ? 1U : 0U;
    }
    return result;
}

bool IsDirectedRoundingLowered() {
    const char* const value = std::getenv("NXN1X_FP_DIRECTED");
    return !(value && *value == '0');
}

} // namespace

// The recorded FMUL.RZ program supplies the harness and the operand layout. Exercise
// its FTZ variant against the independent double-precision direct emitter on the GPU.
TEST_CASE("Switch 2 FMUL.RZ.FTZ matches the direct emitter without FP64", "[.amp_rz_ftz]") {
    const char* const path = std::getenv("NXN1X_AMP_ORIN");
    if (!path || !IsDirectedRoundingLowered()) {
        SKIP("requires NXN1X_AMP_ORIN and directed rounding");
    }
    std::string why;
    const auto device = AmpereExec::ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const auto settings = AmpereExec::ChooseSettings(device.get()).value();
    auto ops = LoadPack(path);
    const auto it = std::ranges::find(ops, "fmul_rz", &RecordedOp::name);
    REQUIRE(it != ops.end());
    RecordedOp& op = *it;
    REQUIRE(op.ins == "ff");
    REQUIRE(op.outs == "f");
    REQUIRE(op.rows.size() == ROWS * op.Width());
    const auto mul = std::ranges::find_if(op.code, [](const Instruction& insn) {
        return insn.Bits(0, 12) == 0x220 && insn.Bits(78, 2) == 3;
    });
    REQUIRE(mul != op.code.end());
    REQUIRE(mul->Bits(80, 1) == 0);
    mul->words[2] |= 1U << (80 - 64); // FTZ

    // Cover exponent carries, halfway products, both signs, overflow, the
    // minimum-normal boundary, signed zeros, infinities and NaN payloads.
    constexpr std::array values{
        0U, 1U, 0x007fffffU, 0x00800000U, 0x00800001U, 0x3e22f983U, 0x3f000001U,
        0x3f7fffffU, 0x3f800000U, 0x3f800001U, 0x3fc00000U, 0x3fffffffU,
        0x40000000U, 0x7f7fffffU, 0x7f800000U, 0x7fc01234U,
    };
    static_assert(4 * values.size() * values.size() == ROWS);
    auto inputs = InputsOnly(op);
    for (u32 row = 0; row < ROWS; ++row) {
        const u32 pair = row / 4;
        inputs[row * op.Width()] = values[pair / values.size()] | ((row & 1U) << 31);
        inputs[row * op.Width() + 1] = values[pair % values.size()] | ((row & 2U) << 30);
    }
    const auto reference = TranslateDirect(op.code, op.Width(), settings);
    const auto lowered = TranslateDirect(op.code, op.Width(), settings, true);
    REQUIRE(reference.error.empty());
    REQUIRE(reference.refusals.empty());
    REQUIRE(lowered.error.empty());
    REQUIRE(lowered.refusals.empty());
    CHECK_FALSE(lowered.info.uses_fp64);
    const auto expected = RunRows(*device, reference, inputs, op.Width());
    const auto actual = RunRows(*device, lowered, inputs, op.Width());
    REQUIRE(expected.error.empty());
    REQUIRE(actual.error.empty());
    REQUIRE(actual.rows.size() == inputs.size());
    REQUIRE(expected.rows.size() == inputs.size());
    for (u32 row = 0; row < ROWS; ++row) {
        const u32 out = row * op.Width() + 2;
        CAPTURE(row, inputs[out - 2], inputs[out - 1]);
        REQUIRE(actual.rows[out] == expected.rows[out]);
    }
}

/// An absolute error a picture can show.
constexpr double VISIBLE_ERROR = 1e-3;

TEST_CASE("Existing path: directed float rounding matches the rows a device recorded", "[.amp_legacy_round]") {
    const char* const pack_path = std::getenv("NXN1X_AMP_ORIN");
    if (pack_path == nullptr) {
        SKIP("set NXN1X_AMP_ORIN to a file amp_orin_pack.py wrote");
    }
    std::string why;
    const std::unique_ptr<AmpereExec::ComputeDevice> device = AmpereExec::ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const AmpereExec::HostSettings settings = AmpereExec::ChooseSettings(device.get()).value();
    const std::vector<RecordedOp> ops = LoadPack(pack_path);
    REQUIRE_FALSE(ops.empty());

    const bool is_lowered{IsDirectedRoundingLowered()};
    std::string report{fmt::format("device {}, {} profile, LowerDirectedRounding {}\n", device->Properties().deviceName,
                                   settings.product ? "product" : "stand-in", is_lowered ? "on" : "off (NXN1X_FP_DIRECTED=0)")};
    std::map<std::string, u32> verdicts;
    for (const RecordedOp& op : ops) {
        if (op.rows.size() != static_cast<size_t>(ROWS) * op.Width() || !HasDirectedRounding(op.code)) {
            continue;
        }
        std::string verdict;
        std::string detail;
        const DirectProgram program = TranslateDirect(op.code, op.Width(), settings, true);
        if (!program.refusals.empty()) {
            verdict = "UNSUPPORTED";
            detail = fmt::format("{:03x} {}", program.refusals.front().opcode, program.refusals.front().why);
        } else if (!program.error.empty()) {
            verdict = "ERROR";
            detail = program.error;
        } else {
            const RunResult run = RunRows(*device, program, InputsOnly(op), op.Width());
            if (!run.error.empty()) {
                verdict = "ERROR";
                detail = run.error;
            } else {
                const Comparison comparison = Compare(op, run.rows);
                const u32 other{comparison.counts[static_cast<size_t>(Difference::Other)]};
                const u32 one_ulp{comparison.counts[static_cast<size_t>(Difference::OneUlp)]};
                if (comparison.different_words == 0) {
                    verdict = "EXACT";
                } else if (other == 0 && one_ulp == 0) {
                    verdict = "HOST-FLOAT";
                } else {
                    verdict = "MISMATCH";
                }
                const ErrorSize size{SizeOfErrors(op, run.rows, VISIBLE_ERROR)};
                detail = fmt::format("largest {:.3g}, rows over {:g}: {} |{}", size.largest, VISIBLE_ERROR, size.visible_rows,
                                     DescribeCounts(comparison));
                if (!comparison.first_other.empty()) {
                    detail += " | " + comparison.first_other;
                }
            }
        }
        ++verdicts[verdict];
        report += fmt::format("{:12} {:24} fp64 {} {}\n", verdict, op.name, program.info.uses_fp64, detail);
    }
    report += "\nverdicts\n";
    for (const auto& [verdict, count] : verdicts) {
        report += fmt::format("  {:12} {}\n", verdict, count);
    }
    if (const char* const out_path = std::getenv("NXN1X_AMP_EMIT_OUT")) {
        std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
        out << report;
    }
    INFO(report);
    CHECK(verdicts["ERROR"] == 0);
    if (is_lowered) {
        CHECK(verdicts["MISMATCH"] == 0);
    }
}

namespace {

constexpr u32 NVN_STAGE_FRAGMENT = 1;
constexpr u32 EXTENDED_COMPARE_BIT = 72;

/// What the emitter makes of every instruction a program's flow graph reaches.
struct ProgramTally {
    u32 instructions{};
    u32 emitted{};
    /// "mnemonic: reason" of each refusal.
    std::set<std::string> blockers;
};

std::string AnalysisClass(const Shader::Ampere::SemanticsReport& report) {
    if (report.IsNeutral()) {
        return "neutral";
    }
    return report.IsNeutralByInference() ? "inferred" : "refused";
}

} // namespace

TEST_CASE("Ampere emitter over the corpus: what it takes and what it leaves", "[.amp_emit_corpus]") {
    using namespace Shader::Ampere;
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_EMIT_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_EMIT_OUT");
    }
    const std::vector<AmpereDirect::CorpusProgram> programs = AmpereDirect::LoadCorpus(dumps);
    REQUIRE_FALSE(programs.empty());

    std::map<std::string, u64> refused_instructions;
    std::map<std::string, u32> blocked_programs;
    std::map<std::string, u32> only_blocker;
    std::map<std::string, u32> emitted_mnemonics;
    std::map<std::string, u32> operand_notes;
    std::map<std::string, u32> programs_by_class;
    u64 instructions{};
    u64 emitted{};
    u32 extended_compares{};
    u32 extended_uniform_compares{};
    u32 graphs{};
    for (const AmpereDirect::CorpusProgram& corpus_program : programs) {
        const auto cfg = Flow::BuildCFG(corpus_program.code, corpus_program.c1);
        if (!cfg) {
            continue;
        }
        ++graphs;
        const SemanticsReport semantics{AnalyzeSemantics(cfg.Value(), corpus_program.stage == NVN_STAGE_FRAGMENT)};
        Shader::ObjectPool<Shader::IR::Inst> inst_pool{4096};
        Shader::IR::Block scratch{inst_pool};
        Shader::IR::IREmitter ir{scratch};
        ProgramTally tally;
        for (const Flow::Function& function : cfg.Value().Functions()) {
            for (const Flow::Block* const block : function.blocks) {
                for (u32 index = block->begin.value; index < block->end.value; ++index) {
                    const Instruction& instruction = cfg.Value().Code()[index];
                    const auto form = Decode(instruction, InstIndex{index});
                    REQUIRE(form.HasValue());
                    const std::string mnemonic{form.Value()->mnemonic};
                    const u32 row{instruction.words[0] & 0x1ff};
                    if (instruction.Bits(EXTENDED_COMPARE_BIT, 1) != 0 && (instruction.words[0] >> 9 & 7) != 0) {
                        extended_compares += row == 0x00c ? 1U : 0U;
                        extended_uniform_compares += row == 0x08c ? 1U : 0U;
                    }
                    ++tally.instructions;
                    const EmitOutcome outcome{EmitInstruction(ir, instruction)};
                    if (!outcome.IsEmitted()) {
                        const std::string blocker{fmt::format("{}: {}", mnemonic, outcome.refusal)};
                        ++refused_instructions[blocker];
                        tally.blockers.insert(blocker);
                        continue;
                    }
                    ++tally.emitted;
                    ++emitted_mnemonics[mnemonic];
                    std::vector<std::string> notes;
                    AmpereEmit::Detail::CheckOperands(outcome, instruction, *form.Value(), index, notes);
                    for (const std::string& note : notes) {
                        ++operand_notes[fmt::format("{} {}", mnemonic, note.substr(note.find(':') + 2))];
                    }
                }
            }
        }
        instructions += tally.instructions;
        emitted += tally.emitted;
        for (const std::string& blocker : tally.blockers) {
            ++blocked_programs[blocker];
        }
        if (tally.blockers.size() == 1) {
            ++only_blocker[*tally.blockers.begin()];
        }
        const std::string_view reach{tally.blockers.empty() ? "all emitted" : "has refusals"};
        ++programs_by_class[fmt::format("stage {} {:12} {}", corpus_program.stage, reach, AnalysisClass(semantics))];
    }

    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    out << fmt::format("programs {} graphs {}\ninstructions reached {} emitted {} ({:.1f}%)\n", programs.size(), graphs, instructions,
                       emitted, instructions == 0 ? 0.0 : 100.0 * static_cast<double>(emitted) / static_cast<double>(instructions));
    out << fmt::format("ISETP with the extended bit {}, UISETP with it {}\n", extended_compares, extended_uniform_compares);
    out << "\nprograms by stage, emitter reach and analysis\n";
    for (const auto& [name, count] : programs_by_class) {
        out << fmt::format("  {:5} {}\n", count, name);
    }
    out << "\nemitter against the operand table, emitted instructions\n";
    for (const auto& [name, count] : operand_notes) {
        out << fmt::format("  {:7} {}\n", count, name);
    }
    out << "\nrefusals: instructions, programs holding one, programs it alone holds back\n";
    for (const auto& [name, count] : refused_instructions) {
        out << fmt::format("  {:8} {:5} {:5} {}\n", count, blocked_programs[name], only_blocker[name], name);
    }
    out << "\nemitted, by mnemonic\n";
    for (const auto& [name, count] : emitted_mnemonics) {
        out << fmt::format("  {:8} {}\n", count, name);
    }
    CHECK(graphs != 0);
}
