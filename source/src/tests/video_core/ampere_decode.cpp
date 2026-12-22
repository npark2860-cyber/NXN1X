// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The direct frontend's decoder and its read and write sets.

#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <map>
#include <string>
#include <unordered_set>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "ampere_direct_corpus.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/operands.h"

namespace {

using namespace Shader::Ampere;
using AmpereDirect::FromHex;

SlotSet Slots(std::initializer_list<u32> slots) {
    SlotSet set;
    for (const u32 slot : slots) {
        set.set(slot);
    }
    return set;
}

Operands OperandsOfText(std::string_view hex) {
    const Instruction instruction = FromHex(hex);
    const auto form = Decode(instruction, InstIndex{0});
    REQUIRE(form.HasValue());
    return OperandsOf(instruction, *form.Value());
}

bool Overlap(const Form& a, const Form& b) {
    return ((a.value_hi ^ b.value_hi) & a.mask_hi & b.mask_hi) == 0 && ((a.value_lo ^ b.value_lo) & a.mask_lo & b.mask_lo) == 0;
}

bool Contains(const Form& wide, const Form& narrow) {
    return (wide.mask_hi & narrow.mask_hi) == wide.mask_hi && (wide.mask_lo & narrow.mask_lo) == wide.mask_lo;
}

std::string_view BankName(Bank bank) {
    switch (bank) {
    case Bank::R:
        return "R";
    case Bank::UR:
        return "UR";
    case Bank::P:
        return "P";
    case Bank::UP:
        return "UP";
    }
    return "?";
}

} // namespace

TEST_CASE("Ampere form table rows overlap only when one contains the other", "[video_core][ampere][amp_decode]") {
    const std::span<const Form> forms = Forms();
    REQUIRE(forms.size() > 400);
    size_t ambiguous{};
    for (size_t first = 0; first < forms.size(); ++first) {
        for (size_t second = first + 1; second < forms.size(); ++second) {
            const Form& a = forms[first];
            const Form& b = forms[second];
            if (!Overlap(a, b)) {
                continue;
            }
            const bool same_mask = a.mask_hi == b.mask_hi && a.mask_lo == b.mask_lo;
            if (same_mask || (!Contains(a, b) && !Contains(b, a))) {
                ++ambiguous;
                UNSCOPED_INFO(a.id << " and " << b.id);
            }
        }
    }
    REQUIRE(ambiguous == 0);
}

TEST_CASE("Ampere decoder gives the verified form of an instruction", "[video_core][ampere][amp_decode]") {
    const auto branch = Decode(FromHex("000fea00038000000000003000008947"), InstIndex{3});
    REQUIRE(branch.HasValue());
    REQUIRE(branch.Value()->mnemonic == "BRA");
    REQUIRE(branch.Value()->is_form);
    REQUIRE(branch.Value()->is_verified);

    const auto compare = Decode(FromHex("000fda0003f05070000000030e00780c"), InstIndex{0});
    REQUIRE(compare.HasValue());
    REQUIRE(compare.Value()->mnemonic == "ISETP");
}

TEST_CASE("Ampere decoder refuses a word no verified form takes", "[video_core][ampere][amp_decode]") {
    SECTION("an opcode the table does not have") {
        Instruction instruction = FromHex("000fc000000000000000000000007918");
        instruction.words[0] |= 0xfff;
        REQUIRE(FindForm(instruction) == nullptr);
        const auto result = Decode(instruction, InstIndex{7});
        REQUIRE_FALSE(result.HasValue());
        REQUIRE(result.GetError().kind == ErrorKind::UnsupportedForm);
        REQUIRE(result.GetError().reason == Reason::NoTableRow);
        REQUIRE(result.GetError().index == 7);
        REQUIRE(result.GetError().raw.words == instruction.words);
    }
    SECTION("a modifier bit no form of the opcode has") {
        Instruction instruction = FromHex("000fda0003f05070000000030e00780c");
        instruction.words[2] |= 1U << 8;   // bit 72: ISETP.EX
        const auto result = Decode(instruction, InstIndex{0});
        REQUIRE_FALSE(result.HasValue());
        REQUIRE(result.GetError().kind == ErrorKind::UnsupportedForm);
        REQUIRE(result.GetError().reason == Reason::ModifierNotInTable);
    }
    SECTION("an opcode no source has verified") {
        const std::span<const Form> forms = Forms();
        const Form* unverified{};
        for (const Form& row : forms) {
            const bool has_form = std::ranges::any_of(forms, [&row](const Form& other) { return other.is_form && other.Opcode() == row.Opcode(); });
            if (!row.is_form && !has_form) {
                unverified = &row;
                break;
            }
        }
        REQUIRE(unverified != nullptr);
        Instruction instruction{};
        instruction.words[0] = static_cast<u32>(unverified->value_lo);
        instruction.words[1] = static_cast<u32>(unverified->value_lo >> 32);
        instruction.words[2] = static_cast<u32>(unverified->value_hi);
        instruction.words[3] = static_cast<u32>(unverified->value_hi >> 32);
        const auto result = Decode(instruction, InstIndex{0});
        REQUIRE_FALSE(result.HasValue());
        REQUIRE(result.GetError().kind == ErrorKind::UnverifiedForm);
        REQUIRE(result.GetError().reason == Reason::OpcodeRowOnly);
    }
}

TEST_CASE("Ampere guard and scheduling fields", "[video_core][ampere][amp_decode]") {
    const Instruction branch = FromHex("000fea00038000000000003000008947");
    REQUIRE(GuardOf(branch).index == 0);
    REQUIRE(GuardOf(branch).negated);
    REQUIRE_FALSE(GuardOf(branch).IsAlways());
    const ControlFields branch_fields = ControlFieldsOf(branch);
    REQUIRE(branch_fields.delay == 5);
    REQUIRE(branch_fields.yield);
    REQUIRE_FALSE(branch_fields.HasWriteBarrier());
    REQUIRE_FALSE(branch_fields.HasReadBarrier());
    REQUIRE(branch_fields.wait_mask == 0);

    const Instruction load = FromHex("000e2400000008000040340002007b82");
    REQUIRE(GuardOf(load).IsAlways());
    REQUIRE(ControlFieldsOf(load).write_barrier == 0);
    REQUIRE_FALSE(ControlFieldsOf(load).HasReadBarrier());
    REQUIRE(ControlFieldsOf(load).delay == 2);

    const Instruction waiter = FromHex("001fc800000114000000001fff017819");
    REQUIRE(ControlFieldsOf(waiter).wait_mask == 1);

    Instruction never = branch;
    never.words[0] |= 0xf000;
    REQUIRE(GuardOf(never).IsNever());
}

TEST_CASE("Ampere read and write sets of register forms", "[video_core][ampere][amp_operands]") {
    SECTION("IADD3 R0, R3, imm, RZ") {
        const Operands operands = OperandsOfText("000fc80007ffe0fffffffffe03007810");
        REQUIRE(operands.described);
        REQUIRE(operands.reads == Slots({Slot::R + 3}));
        REQUIRE(operands.writes == Slots({Slot::R + 0}));
    }
    SECTION("IMNMX R0, R0, imm") {
        const Operands operands = OperandsOfText("000fc800038000000000000200007817");
        REQUIRE(operands.reads == Slots({Slot::R + 0}));
        REQUIRE(operands.writes == Slots({Slot::R + 0}));
    }
    SECTION("FFMA R1, R2, imm, R1: the third source is the register at 64") {
        const Operands operands = OperandsOfText("040fe200000100014000000002017423");
        REQUIRE(operands.reads == Slots({Slot::R + 1, Slot::R + 2}));
        REQUIRE(operands.writes == Slots({Slot::R + 1}));
    }
    SECTION("ISETP P0, PT, R14, imm, PT writes a predicate and no register") {
        const Operands operands = OperandsOfText("000fda0003f05070000000030e00780c");
        REQUIRE(operands.reads == Slots({Slot::R + 14}));
        REQUIRE(operands.writes == Slots({Slot::P + 0}));
    }
    SECTION("ISETP.EX also reads the predicate the low words' comparison left") {
        // The form table has no row for .EX: the corpus holds none. The operands are asked for directly.
        const Instruction plain = FromHex("000fda0003f05070000000030e00780c");
        const auto form = Decode(plain, InstIndex{0});
        REQUIRE(form.HasValue());
        const Instruction extended = FromHex("000fda0003f05120000000030e00780c");
        const Operands operands = OperandsOf(extended, *form.Value());
        REQUIRE(operands.reads == Slots({Slot::R + 14, Slot::P + 2}));
        REQUIRE(operands.writes == Slots({Slot::P + 0}));
    }
    SECTION("UMOV UR23, imm") {
        const Operands operands = OperandsOfText("000fe40000000000be9e21ae00177882");
        REQUIRE(operands.reads.none());
        REQUIRE(operands.writes == Slots({Slot::UR + 23}));
    }
    SECTION("LDC R0, c[1][R2 + offset]") {
        const Operands operands = OperandsOfText("000e2400000008000040340002007b82");
        REQUIRE(operands.reads == Slots({Slot::R + 2}));
        REQUIRE(operands.writes == Slots({Slot::R + 0}));
    }
    SECTION("the zero register reads nothing and a write to it writes nothing") {
        const Operands operands = OperandsOfText("001fc800000114000000001fff017819");   // SHF.R.S32.HI R1, RZ, imm, R0
        REQUIRE(operands.reads == Slots({Slot::R + 0}));
        REQUIRE(operands.writes == Slots({Slot::R + 1}));
    }
}

TEST_CASE("Ampere read sets hold the guard and the branch condition", "[video_core][ampere][amp_operands]") {
    SECTION("@!P0 BRA") {
        const Instruction branch = FromHex("000fea00038000000000003000008947");
        const Operands operands = OperandsOfText("000fea00038000000000003000008947");
        REQUIRE(operands.reads == Slots({Slot::P + 0}));
        REQUIRE(operands.writes.none());
        REQUIRE(GuardSlot(branch) == Slot::P + 0);
        REQUIRE(EffectsOf(branch).control == Control::Branch);
    }
    SECTION("BRX R0") {
        const Instruction branch = FromHex("000fea000383fffffffffc5000007949");
        const Operands operands = OperandsOfText("000fea000383fffffffffc5000007949");
        REQUIRE(operands.reads == Slots({Slot::R + 0}));
        REQUIRE_FALSE(GuardSlot(branch).has_value());
        REQUIRE(EffectsOf(branch).control == Control::IndirectBranch);
    }
    SECTION("a uniform operation's guard names a uniform predicate") {
        Instruction move = FromHex("000fe40000000000be9e21ae00177882");
        move.words[0] = (move.words[0] & ~0xf000U) | 0x2000;
        REQUIRE(HasUniformGuard(OpcodeOf(move)));
        REQUIRE(GuardSlot(move) == Slot::UP + 2);
        const auto form = Decode(move, InstIndex{0});
        REQUIRE(form.HasValue());
        REQUIRE(OperandsOf(move, *form.Value()).reads == Slots({Slot::UP + 2}));
    }
}

TEST_CASE("Ampere effects of memory and lane instructions", "[video_core][ampere][amp_operands]") {
    const Effects load = EffectsOf(FromHex("000e2400000008000040340002007b82"));
    REQUIRE(load.memory == MemoryClass::Constant);
    REQUIRE(load.access == MemoryAccess::Load);
    REQUIRE_FALSE(load.varying_result);
    REQUIRE_FALSE(load.lane_crossing);

    Instruction shuffle{};
    shuffle.words[0] = 0x7989;
    REQUIRE(EffectsOf(shuffle).lane_crossing);
    Instruction sync{};
    sync.words[0] = 0x7941;
    REQUIRE(EffectsOf(sync).sync == Sync::Bsync);
    Instruction store{};
    store.words[0] = 0x7986;
    REQUIRE(EffectsOf(store).memory == MemoryClass::Global);
    REQUIRE(EffectsOf(store).access == MemoryAccess::Store);
}

/// Not a check: writes the register fields this frontend reads out of every distinct instruction of the corpus
/// (NXN1X_AMP_DUMPS, folders separated by ';') to NXN1X_AMP_OPERANDS_OUT, for tools/ampere/amp_operands.py to hold
/// against a disassembler. One line an instruction: its words, the form's id and the fields, or '?' where the
/// read and write sets are not described. Run on request: ampere_tests "[.amp_operands_dump]".
TEST_CASE("Ampere register fields of the corpus", "[.amp_operands_dump]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_OPERANDS_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_OPERANDS_OUT");
    }
    const std::vector<AmpereDirect::CorpusProgram> programs = AmpereDirect::LoadCorpus(dumps);
    REQUIRE_FALSE(programs.empty());
    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    std::unordered_set<std::string> seen;
    size_t undescribed{};
    for (const AmpereDirect::CorpusProgram& program : programs) {
        for (u32 index = 0; index < program.code.size(); ++index) {
            const Instruction& instruction = program.code[index];
            const auto form = Decode(instruction, InstIndex{index});
            if (!form.HasValue() || GuardOf(instruction).IsNever()) {
                continue;
            }
            std::string hex = AmpereDirect::HexOf(instruction);
            if (!seen.insert(hex).second) {
                continue;
            }
            const Operands operands = OperandsOf(instruction, *form.Value());
            std::string line = fmt::format("{} {}", hex, form.Value()->id);
            if (!operands.described) {
                ++undescribed;
                line += " ?";
            }
            for (const Field& field : operands.fields) {
                line += fmt::format(" {}{}@{}{}", BankName(field.bank), field.number, field.bit, field.is_write ? "w" : "r");
            }
            out << line << '\n';
        }
    }
    INFO(programs.size() << " programs, " << seen.size() << " distinct instructions, " << undescribed << " not described");
    REQUIRE(out.good());
}
