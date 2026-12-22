// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The form the direct frontend keeps a Switch 2 program in: what goes in comes out, anything
// else is refused, and the flow graph of a kept program is the one of the program captured.

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "ampere_direct_passes.h"
#include "ampere_direct_words.h"

using namespace Shader::Ampere;
using namespace AmpereDirect::Words;

namespace {

/// A fragment program with a table branch: every part of the kept form holds something.
NativeProgram TableProgram() {
    NativeProgram program;
    program.stage = Shader::Stage::Fragment;
    program.control = {1, 2, 3, 4, 5};
    program.header.assign(0x80, u8{0x5a});
    program.base_address = 0x1'2345'6780ULL;
    program.code_begin = 0x80;
    program.code = {ClampMin(0, 3, 2), ShiftLeft2(2, 0), LoadTable(4, 2, 8), MovImm(9, 1),
                    Brx(4, 4),         Exit(),           MovImm(1, 1),       Exit()};
    program.constants_begin = 0x80 + 8 * 16;
    program.constants = TableBytes(8, {5 * 16, 6 * 16, 7 * 16});
    return program;
}

} // namespace

TEST_CASE("Ampere program: what is kept is read back", "[video_core][ampere][amp_program]") {
    const NativeProgram program = TableProgram();
    const auto cfg = Flow::BuildCFG(program.code, program.constants);
    REQUIRE(cfg.HasValue());
    const DerivedTargets derived = DeriveTargets(cfg.Value());
    REQUIRE(derived.tables.size() == 1);

    SECTION("with the derived targets") {
        const auto kept = Parse(Serialize(program, &derived));

        REQUIRE(kept.HasValue());
        CHECK(kept.Value().program == program);
        REQUIRE(kept.Value().derived.has_value());
        CHECK(*kept.Value().derived == derived);
        CHECK(kept.Value().derived->tables[0].branch == 4);
        CHECK(kept.Value().derived->tables[0].targets == std::vector<u32>{5, 6, 7});
    }
    SECTION("without them") {
        const auto kept = Parse(Serialize(program, nullptr));

        REQUIRE(kept.HasValue());
        CHECK(kept.Value().program == program);
        CHECK_FALSE(kept.Value().derived.has_value());
    }
    SECTION("an empty compute program") {
        NativeProgram empty;
        empty.stage = Shader::Stage::Compute;

        const auto kept = Parse(Serialize(empty, nullptr));

        REQUIRE(kept.HasValue());
        CHECK(kept.Value().program == empty);
    }
}

TEST_CASE("Ampere program: the flow graph of a kept program is the captured one", "[video_core][ampere][amp_program]") {
    const NativeProgram program = TableProgram();
    const auto cfg = Flow::BuildCFG(program.code, program.constants);
    REQUIRE(cfg.HasValue());
    const DerivedTargets derived = DeriveTargets(cfg.Value());

    const auto kept = Parse(Serialize(program, &derived));
    REQUIRE(kept.HasValue());
    const auto kept_cfg = Flow::BuildCFG(kept.Value().program.code, kept.Value().program.constants);

    REQUIRE(kept_cfg.HasValue());
    CHECK(AmpereDirect::DescribeCfg(kept_cfg.Value()) == AmpereDirect::DescribeCfg(cfg.Value()));
    CHECK(DeriveTargets(kept_cfg.Value()) == *kept.Value().derived);
}

TEST_CASE("Ampere program: a change of the constants changes the graph, not the kept targets", "[video_core][ampere][amp_program]") {
    // What the kept targets are for: a program read back with other constants shows in the comparison.
    NativeProgram program = TableProgram();
    const auto cfg = Flow::BuildCFG(program.code, program.constants);
    REQUIRE(cfg.HasValue());
    const DerivedTargets derived = DeriveTargets(cfg.Value());

    program.constants = TableBytes(8, {5 * 16, 7 * 16, 7 * 16});
    const auto kept = Parse(Serialize(program, &derived));
    REQUIRE(kept.HasValue());
    const auto kept_cfg = Flow::BuildCFG(kept.Value().program.code, kept.Value().program.constants);

    REQUIRE(kept_cfg.HasValue());
    CHECK_FALSE(DeriveTargets(kept_cfg.Value()) == *kept.Value().derived);
}

TEST_CASE("Ampere program: the two kept forms are told apart", "[video_core][ampere][amp_program]") {
    const std::vector<u64> direct = Serialize(TableProgram(), nullptr);
    std::vector<u64> lowered(16, 0);
    AppendNativeAddressMap(lowered, std::vector<u32>{0, 1, 2});

    CHECK(HasDirectContainer(direct));
    CHECK_FALSE(HasNativeAddressMap(direct));
    CHECK(HasNativeAddressMap(lowered));
    CHECK_FALSE(HasDirectContainer(lowered));
    const auto parsed = Parse(lowered);
    REQUIRE_FALSE(parsed.HasValue());
    CHECK(parsed.GetError().reason == Reason::ContainerMalformed);
}

TEST_CASE("Ampere program: what was not written by this version is refused", "[video_core][ampere][amp_program]") {
    const NativeProgram program = TableProgram();
    const auto cfg = Flow::BuildCFG(program.code, program.constants);
    REQUIRE(cfg.HasValue());
    const DerivedTargets derived = DeriveTargets(cfg.Value());
    const std::vector<u64> words = Serialize(program, &derived);

    SECTION("another format version") {
        std::vector<u64> other = words;
        other[other.size() - 2] = DIRECT_CONTAINER_VERSION + 1;

        const auto kept = Parse(other);

        REQUIRE_FALSE(kept.HasValue());
        CHECK(kept.GetError().kind == ErrorKind::CorruptInput);
        CHECK(kept.GetError().reason == Reason::ContainerVersion);
    }
    SECTION("words missing") {
        std::vector<u64> cut{words.begin() + 1, words.end()};

        const auto kept = Parse(cut);

        REQUIRE_FALSE(kept.HasValue());
        CHECK(kept.GetError().reason == Reason::ContainerMalformed);
    }
    SECTION("every size word raised") {
        // Words 1, 2, 5, 7 and 9 are sizes: none may be read past the end.
        for (const size_t word : {size_t{1}, size_t{2}, size_t{5}, size_t{7}, size_t{9}}) {
            for (const u64 value : {words[word] + 8, u64{0x7fff'ffff'ffff'ffffULL}, ~u64{0}}) {
                std::vector<u64> other = words;
                other[word] = value;

                const auto kept = Parse(other);

                REQUIRE_FALSE(kept.HasValue());
                CHECK(kept.GetError().reason == Reason::ContainerMalformed);
            }
        }
    }
    SECTION("a target count larger than its words") {
        std::vector<u64> other = words;
        // The derived targets are the last words before the trailer: branch, offset, count, three targets.
        other[other.size() - 3 - 4] = 4;

        const auto kept = Parse(other);

        REQUIRE_FALSE(kept.HasValue());
        CHECK(kept.GetError().reason == Reason::ContainerMalformed);
    }
    SECTION("bytes behind the control section") {
        std::vector<u64> other = words;
        // Five control bytes are kept in one word: its upper three bytes are padding.
        other[10] |= u64{1} << 56;

        const auto kept = Parse(other);

        REQUIRE_FALSE(kept.HasValue());
        CHECK(kept.GetError().reason == Reason::ContainerMalformed);
    }
}

TEST_CASE("Ampere program: targets made by other rules are not handed out", "[video_core][ampere][amp_program]") {
    const NativeProgram program = TableProgram();
    DerivedTargets derived;
    derived.rules_version = TARGET_RULES_VERSION + 1;
    derived.tables.push_back(DerivedTable{4, 8, {5, 6, 7}});

    const auto kept = Parse(Serialize(program, &derived));

    REQUIRE(kept.HasValue());
    CHECK(kept.Value().program == program);
    CHECK_FALSE(kept.Value().derived.has_value());
}
