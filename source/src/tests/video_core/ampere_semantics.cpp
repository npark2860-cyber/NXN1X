// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The direct frontend's semantics analysis: which programs the sequential model is proven for,
// and the reason the others are refused with.

#include <algorithm>
#include <bit>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/semantics_analysis.h"
#include "ampere_direct_words.h"

using namespace Shader::Ampere;
using namespace AmpereDirect::Words;

namespace {

constexpr u32 SB0 = 0;
constexpr u32 SB5 = 5;
constexpr u32 WAIT_SB0 = 1U << SB0;
constexpr u32 WAIT_SB5 = 1U << SB5;

SemanticsReport Analyze(const std::vector<Instruction>& code, bool has_derivatives = false) {
    const auto cfg = Flow::BuildCFG(code, {});
    REQUIRE(cfg.HasValue());
    return AnalyzeSemantics(cfg.Value(), has_derivatives);
}

bool Has(const std::vector<Finding>& findings, Reason reason, u32 index) {
    return std::ranges::find(findings, Finding{reason, index}) != findings.end();
}

bool HasReason(const std::vector<Finding>& findings, Reason reason) {
    return std::ranges::any_of(findings, [reason](const Finding& finding) { return finding.reason == reason; });
}

/// A result behind barrier 0.
Instruction Delayed(Instruction instruction) {
    return Schedule(instruction, SB0, NO_BARRIER, 0);
}

} // namespace

TEST_CASE("Ampere semantics: a program without barriers or lanes is neutral", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report = Analyze({MovImm(0, 1), Add(1, 0), Exit()});

    CHECK(report.IsNeutral());
    CHECK(report.census.delayed_results == 0);
    CHECK(report.census.lane_operations == 0);
}

TEST_CASE("Ampere semantics: a result waited for has arrived", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report =
        Analyze({Delayed(AttributeLoad(0)), Schedule(Add(1, 0), NO_BARRIER, NO_BARRIER, WAIT_SB0), Exit()});

    CHECK(report.IsNeutral());
    CHECK(report.census.delayed_results == 1);
}

TEST_CASE("Ampere semantics: a result read before its wait is refused", "[video_core][ampere][amp_semantics]") {
    const std::vector<Instruction> code{Delayed(AttributeLoad(0)), Add(1, 0), Exit()};
    const auto cfg = Flow::BuildCFG(code, {});
    REQUIRE(cfg.HasValue());

    const SemanticsReport report = AnalyzeSemantics(cfg.Value(), false);

    CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 1));
    const auto refusal = report.Refusal(cfg.Value());
    REQUIRE(refusal.has_value());
    CHECK(refusal->kind == ErrorKind::SensitiveSemantics);
    CHECK(refusal->reason == Reason::ScoreboardReadBeforeArrival);
    CHECK(refusal->index == 1);
    CHECK(refusal->raw.words == code[1].words);
}

TEST_CASE("Ampere semantics: a result in flight at the end of the program is dropped", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report = Analyze({Delayed(AttributeLoad(0)), Exit()});

    CHECK(report.IsNeutral());
}

TEST_CASE("Ampere semantics: a result in flight is followed along each path", "[video_core][ampere][amp_semantics]") {
    SECTION("read on the path that did not wait") {
        // 0: ALD R0 (SB0)   1: @P1 BRA 3   2: IADD R1, R0, wait SB0   3: IADD R2, R0   4: EXIT
        const SemanticsReport report =
            Analyze({Delayed(AttributeLoad(0)), Bra(1, 3, 1), Schedule(Add(1, 0), NO_BARRIER, NO_BARRIER, WAIT_SB0),
                     Add(2, 0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 3));
        CHECK_FALSE(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 2));
        CHECK_FALSE(HasReason(report.findings, Reason::ScoreboardAcrossControlFlow));
    }
    SECTION("waited for on every path") {
        // 0: ALD R0 (SB0)   1: @P1 BRA 4   2: MOV, wait SB0   3: BRA 5   4: MOV, wait SB0   5: IADD R2, R0   6: EXIT
        const SemanticsReport report =
            Analyze({Delayed(AttributeLoad(0)), Bra(1, 4, 1), Schedule(MovImm(1, 1), NO_BARRIER, NO_BARRIER, WAIT_SB0),
                     Bra(3, 5), Schedule(MovImm(1, 2), NO_BARRIER, NO_BARRIER, WAIT_SB0), Add(2, 0), Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("never read on the path that leaves") {
        // 0: ALD R0 (SB0)   1: @P1 BRA 3   2: MOV   3: EXIT
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0)), Bra(1, 3, 1), MovImm(1, 1), Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("carried into the next round of a loop") {
        // 0: MOV R1   1: IADD R2, R0   2: ALD R0 (SB0)   3: @P1 BRA 1   4: EXIT
        const SemanticsReport report =
            Analyze({MovImm(1, 1), Add(2, 0), Delayed(AttributeLoad(0)), Bra(3, 1, 1), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 1));
    }
}

TEST_CASE("Ampere semantics: calls keep nothing in flight", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0 (SB0)   1: MOV R20, link   2: CALL 5   3: IADD R1, R0, wait SB0   4: EXIT   5: RET R20
    const SemanticsReport report =
        Analyze({Delayed(AttributeLoad(0)), LinkLoad(20, 2), Call(2, 5),
                 Schedule(Add(1, 0), NO_BARRIER, NO_BARRIER, WAIT_SB0), Exit(), Ret(5, 20)});

    CHECK(Has(report.findings, Reason::ScoreboardAcrossControlFlow, 2));
}

TEST_CASE("Ampere semantics: a guard decides which results are in flight", "[video_core][ampere][amp_semantics]") {
    constexpr u32 P1 = 1;
    constexpr u32 NOT_P1 = 9;
    const Instruction wait_under_p1 = Schedule(MovImm(1, 5, P1), NO_BARRIER, NO_BARRIER, WAIT_SB0);
    const Instruction wait_always = Schedule(Add(2, 0), NO_BARRIER, NO_BARRIER, WAIT_SB0);

    SECTION("a guarded instruction that touches nothing in flight") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0)), MovImm(1, 5, P1), wait_always, Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("a guarded result that is waited for") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0, P1)), wait_always, Exit()});

        CHECK(report.IsNeutral());
        CHECK(report.census.delayed_results == 1);
    }
    SECTION("a guarded result read without a wait") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0, P1)), Add(2, 0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 1));
    }
    SECTION("a wait under the guard the result was issued under") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0, P1)), wait_under_p1, Add(2, 0), Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("a wait under a guard written since") {
        // Only the rule that a wait does not depend on its guard stands against this one.
        const SemanticsReport report =
            Analyze({Delayed(AttributeLoad(0, P1)), Compare(P1, 3), wait_under_p1, Add(2, 0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardInferredRule, 3));
    }
    SECTION("a write under the opposite guard") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0, P1)), MovImm(0, 7, NOT_P1), wait_always, Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("a write under the opposite guard after the predicate changed") {
        const SemanticsReport report =
            Analyze({Delayed(AttributeLoad(0, P1)), Compare(P1, 3), MovImm(0, 7, NOT_P1), wait_always, Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardDoubleWrite, 2));
    }
}

TEST_CASE("Ampere semantics: what a guarded wait does is a rule", "[video_core][ampere][amp_semantics]") {
    constexpr u32 P1 = 1;
    const auto findings = [](const std::vector<Instruction>& code, ScoreboardRules rules) {
        const auto cfg = Flow::BuildCFG(code, {});
        REQUIRE(cfg.HasValue());
        return AnalyzeScoreboard(cfg.Value(), rules);
    };

    SECTION("a wait under a guard that may be false") {
        const std::vector<Instruction> code{Delayed(AttributeLoad(0)),
                                            Schedule(MovImm(1, 5, P1), NO_BARRIER, NO_BARRIER, WAIT_SB0), Add(2, 0), Exit()};

        CHECK(Has(findings(code, {}).findings, Reason::ScoreboardReadBeforeArrival, 2));
        CHECK(findings(code, {.waits_before_guard = true}).findings.empty());
    }
    SECTION("a guard that is the result the instruction waits for") {
        const std::vector<Instruction> code{Schedule(Compare(P1, 3), SB0, NO_BARRIER, 0),
                                            Schedule(MovImm(2, 1, P1), NO_BARRIER, NO_BARRIER, WAIT_SB0), Exit()};

        const ScoreboardReport strict = findings(code, {});
        CHECK(Has(strict.findings, Reason::ScoreboardReadBeforeArrival, 1));
        CHECK(strict.census.guards_behind_own_wait == 1);
        CHECK(findings(code, {.waits_before_guard = true}).findings.empty());
    }
    SECTION("a guard a read barrier holds") {
        const std::vector<Instruction> code{Schedule(AttributeLoad(0, P1), NO_BARRIER, SB0, 0), Compare(P1, 3), Exit()};

        const ScoreboardReport strict = findings(code, {});
        CHECK(Has(strict.findings, Reason::ScoreboardOverwrittenSource, 1));
        CHECK(strict.census.overwritten_guards == 1);
        CHECK(findings(code, {.reads_guard_at_issue = true}).findings.empty());
    }
    SECTION("a uniform operand a read barrier holds") {
        // The sample holds UR4 behind SB0.
        const std::vector<Instruction> code{Schedule(Sample(4, 4), NO_BARRIER, SB0, 0), UniformMov(4, 1), Exit()};

        const ScoreboardReport strict = findings(code, {});
        CHECK(Has(strict.findings, Reason::ScoreboardOverwrittenSource, 1));
        CHECK(strict.census.overwritten_uniform == 1);
        CHECK(findings(code, {.reads_uniform_at_issue = true}).findings.empty());
    }
    SECTION("a guarded result behind the barrier of a counted wait") {
        const std::vector<Instruction> code{Schedule(Fetch(4, 15), SB5, NO_BARRIER, 0),
                                            WithGuard(Schedule(Fetch(6, 15), SB5, NO_BARRIER, 0), P1), DepbarLe(SB5, 1),
                                            Add(1, 4), Schedule(Add(2, 6), NO_BARRIER, NO_BARRIER, WAIT_SB5), Exit()};

        CHECK(Has(findings(code, {.counts_in_order = true}).findings, Reason::ScoreboardReadBeforeArrival, 3));
        CHECK(findings(code, {.counts_in_order = true, .counts_guarded_users = true}).findings.empty());
    }
}

TEST_CASE("Ampere semantics: a result that arrived was computed from operands that were read",
          "[video_core][ampere][amp_semantics]") {
    constexpr u32 SB1 = 1;
    // The fetch holds R15 behind SB0 and delivers behind SB1; only SB1 is waited for.
    const SemanticsReport report =
        Analyze({Schedule(Fetch(4, 15), SB1, SB0, 0), Schedule(MovImm(15, 0), NO_BARRIER, NO_BARRIER, 1U << SB1), Exit()});

    CHECK(report.IsNeutral());
    CHECK(report.census.operands_released_by_result == 1);
}

TEST_CASE("Ampere semantics: a wait with a count names no result that arrived", "[video_core][ampere][amp_semantics]") {
    const Instruction first = Schedule(Fetch(4, 15), SB5, NO_BARRIER, 0);
    const Instruction second = Schedule(Fetch(6, 15), SB5, NO_BARRIER, 0);
    const Instruction wait_all = Schedule(Add(2, 6), NO_BARRIER, NO_BARRIER, WAIT_SB5);

    SECTION("the oldest result, by the order of issue alone") {
        const SemanticsReport report = Analyze({first, second, DepbarLe(SB5, 1), Add(1, 4), wait_all, Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardInferredRule, 3));
        CHECK_FALSE(HasReason(report.findings, Reason::ScoreboardReadBeforeArrival));
        CHECK(report.inferred_scoreboard.empty());
        CHECK(report.census.counted_waits == 1);
        CHECK(report.census.counted_queued_results == 2);
    }
    SECTION("the newest result is in flight under either reading") {
        const SemanticsReport report = Analyze({first, second, DepbarLe(SB5, 1), Add(2, 6), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 3));
        CHECK(Has(report.inferred_scoreboard, Reason::ScoreboardReadBeforeArrival, 3));
    }
    SECTION("a count of zero waits for all of them") {
        const SemanticsReport report = Analyze({first, second, DepbarLe(SB5, 0), Add(1, 4), Add(2, 6), Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("the list waits in full") {
        const SemanticsReport report =
            Analyze({Delayed(AttributeLoad(0)), first, second, DepbarLe(SB5, 1, WAIT_SB0), Add(1, 0), wait_all, Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("results that are not texture results keep no order") {
        const SemanticsReport report =
            Analyze({Schedule(AttributeLoad(0), SB5, NO_BARRIER, 0), Schedule(AttributeLoad(1), SB5, NO_BARRIER, 0),
                     DepbarLe(SB5, 1), Add(2, 0), Schedule(Add(3, 1), NO_BARRIER, NO_BARRIER, WAIT_SB5), Exit()});

        CHECK(Has(report.inferred_scoreboard, Reason::ScoreboardReadBeforeArrival, 3));
        CHECK(report.census.counted_other_results == 2);
    }
    SECTION("one more than the count is not enough") {
        const std::vector<Instruction> code{first, second, DepbarLe(SB5, 1), Add(1, 4), wait_all, Exit()};
        const auto cfg = Flow::BuildCFG(code, {});
        REQUIRE(cfg.HasValue());

        const ScoreboardReport tighter = AnalyzeScoreboard(cfg.Value(), {.counts_in_order = true, .counts_guarded_users = false, .count_slack = 1});

        CHECK(Has(tighter.findings, Reason::ScoreboardReadBeforeArrival, 3));
    }
}

TEST_CASE("Ampere semantics: a local DEPBAR.LE leaves the newest texture results pending",
          "[video_core][ampere][amp_semantics][amp_texture_wait]") {
    // Independent oracle: enumerate every possible completed prefix of a single
    // ordered texture queue. A read is safe only in every state that can pass LE.
    for (u32 size = 1; size <= 8; ++size) {
        for (u32 count = 0; count <= size + 1; ++count) {
            for (u32 read = 0; read < size; ++read) {
                CAPTURE(size, count, read);
                std::vector<Instruction> code;
                for (u32 i = 0; i < size; ++i) {
                    code.push_back(Schedule(Fetch(i, 20), SB5, NO_BARRIER, 0));
                }
                code.push_back(DepbarLe(SB5, count));
                code.push_back(Add(12, read));
                code.push_back(Exit());
                bool safe = true;
                for (u32 completed = 0; completed <= size; ++completed) {
                    if (size - completed <= count && read >= completed) {
                        safe = false;
                    }
                }
                const auto report = Analyze(code);
                CHECK(report.IsSafeForTranslation() == safe);
                CHECK(report.verified_texture_waits == (safe && count != 0));
            }
        }
    }
}

TEST_CASE("Ampere semantics: partial texture waits do not license other dependencies",
          "[video_core][ampere][amp_semantics][amp_texture_wait]") {
    constexpr u32 P1 = 1;
    const auto first = Schedule(Fetch(4, 15), SB5, NO_BARRIER, 0);
    const auto second = Schedule(Fetch(6, 15), SB5, NO_BARRIER, 0);
    const auto third = Schedule(Fetch(8, 15), SB5, NO_BARRIER, 0);
    const auto wait = DepbarLe(SB5, 1);
    const auto read = Add(1, 4);

    CHECK(Analyze({first, second, third, DepbarLe(SB5, 2), read, wait, Add(2, 6), Exit()}).verified_texture_waits);
    CHECK_FALSE(Analyze({first, second, third, DepbarLe(SB5, 2), read, wait, Add(2, 8), Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, second, DepbarLe(SB0, 1), read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, Schedule(Fetch(6, 15), SB0, NO_BARRIER, 0), wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, Schedule(Sample(6, 10), SB5, NO_BARRIER, 0), wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, WithGuard(second, P1), wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, second, WithGuard(wait, P1), read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, Bra(1, 3, P1), second, wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, second, wait, MovImm(6, 0), Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, Schedule(Fetch(4, 10), SB5, NO_BARRIER, 0), wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({Schedule(Fetch(4, 15), SB5, SB0, 0), Schedule(Fetch(15, 6), SB5, NO_BARRIER, 0),
                         wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({first, second, wait, read, Delayed(AttributeLoad(9)), Add(2, 9), Exit()}).IsSafeForTranslation());
}

TEST_CASE("Ampere semantics: untagged fetches need a younger completed fetch",
          "[video_core][ampere][amp_semantics][amp_texture_wait]") {
    // All placements of tagged and untagged results in a five-entry queue.
    // A completed prefix may have any length, but only tagged entries count.
    constexpr u32 size = 5;
    for (u32 tags = 0; tags < (1U << size); ++tags) {
        for (u32 count = 0; count <= size; ++count) {
            for (u32 target = 0; target < size; ++target) {
                CAPTURE(tags, count, target);
                std::vector<Instruction> code;
                for (u32 i = 0; i < size; ++i) {
                    const u32 slot = (tags & (1U << i)) != 0 ? SB5 : NO_BARRIER;
                    code.push_back(Schedule(Fetch(i, 20), slot, NO_BARRIER, 0));
                }
                code.push_back(DepbarLe(SB5, count));
                code.push_back(Add(12, target));
                code.push_back(Exit());
                bool safe = true;
                for (u32 completed = 0; completed <= target; ++completed) {
                    if (static_cast<u32>(std::popcount(tags >> completed)) <= count) {
                        safe = false;
                    }
                }
                CHECK(Analyze(code).IsSafeForTranslation() == safe);
            }
        }
    }

    const auto untagged = Fetch(4, 15);
    const auto second = Schedule(Fetch(6, 15), SB5, NO_BARRIER, 0);
    const auto third = Schedule(Fetch(8, 15), SB5, NO_BARRIER, 0);
    const auto wait = DepbarLe(SB5, 1);
    const auto read = Add(1, 4);
    const auto drain = Schedule(read, NO_BARRIER, NO_BARRIER, WAIT_SB5);

    CHECK(Analyze({untagged, second, third, wait, read, Exit()}).verified_texture_waits);
    CHECK(Analyze({untagged, second, drain, Exit()}).verified_texture_waits);
    CHECK(Analyze({untagged, second, DepbarLe(SB5, 0), read, Exit()}).verified_texture_waits);
    CHECK_FALSE(Analyze({untagged, second, wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({second, untagged, third, wait, read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({second, untagged, drain, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({untagged, WithGuard(second, 1), drain, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({untagged, Schedule(Sample(6, 10), SB5, NO_BARRIER, 0), drain, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({untagged, second, DepbarLe(SB0, 0), read, Exit()}).IsSafeForTranslation());
    CHECK_FALSE(Analyze({untagged, second, MovImm(4, 1), drain, Exit()}).IsSafeForTranslation());
}

TEST_CASE("Ampere semantics: texture results arrive in the order of issue by an inferred rule",
          "[video_core][ampere][amp_semantics]") {
    const Instruction wait_all = Schedule(Add(1, 4), NO_BARRIER, NO_BARRIER, WAIT_SB5);

    SECTION("a result without a barrier, followed by one with a barrier") {
        const SemanticsReport report = Analyze({Fetch(4, 15), Schedule(Fetch(6, 15), SB5, NO_BARRIER, 0), wait_all, Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardInferredRule, 2));
        CHECK_FALSE(report.IsNeutral());
        CHECK(report.IsNeutralByInference());
        CHECK(report.inferred_scoreboard.empty());
        CHECK(report.census.queued_without_barrier == 1);
    }
    SECTION("a result without a barrier and nothing after it") {
        const SemanticsReport report = Analyze({Fetch(4, 15), Add(1, 4), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardReadBeforeArrival, 1));
        CHECK(Has(report.inferred_scoreboard, Reason::ScoreboardReadBeforeArrival, 1));
        CHECK_FALSE(report.IsNeutralByInference());
    }
    SECTION("a later texture result written over an operand an earlier one holds") {
        // The first fetch holds R15 behind SB0; the second writes R15.
        const SemanticsReport report =
            Analyze({Schedule(Fetch(4, 15), SB5, SB0, 0), Schedule(Fetch(15, 6), SB5, NO_BARRIER, 0),
                     Schedule(Add(1, 4), NO_BARRIER, NO_BARRIER, WAIT_SB5 | WAIT_SB0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardInferredRule, 1));
        CHECK(report.IsNeutralByInference());
    }
    SECTION("an instruction that is not queued written over the same operand") {
        const SemanticsReport report =
            Analyze({Schedule(Fetch(4, 15), SB5, SB0, 0), MovImm(15, 0),
                     Schedule(Add(1, 4), NO_BARRIER, NO_BARRIER, WAIT_SB5 | WAIT_SB0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardOverwrittenSource, 1));
        CHECK_FALSE(report.IsNeutralByInference());
    }
}

TEST_CASE("Ampere semantics: registers in flight are not written", "[video_core][ampere][amp_semantics]") {
    SECTION("a source a read barrier holds") {
        const SemanticsReport report =
            Analyze({Schedule(Fetch(4, 15), NO_BARRIER, SB0, 0), MovImm(15, 0), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardOverwrittenSource, 1));
        CHECK(report.census.held_sources == 1);
        CHECK(report.census.overwritten_general == 1);
    }
    SECTION("a result that has not arrived") {
        const SemanticsReport report = Analyze({Delayed(AttributeLoad(0)), MovImm(0, 1), Exit()});

        CHECK(Has(report.findings, Reason::ScoreboardDoubleWrite, 1));
    }
}

TEST_CASE("Ampere semantics: a store does not pass a load in flight", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report = Analyze({Delayed(LoadShared(1)), StoreShared(), Exit()});

    CHECK(Has(report.findings, Reason::ScoreboardSideEffect, 1));
}

TEST_CASE("Ampere semantics: lanes that talk must be together", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0   1: ISETP P0   2: BSSY B0, 6   3: @P0 BRA 5   4: VOTE   5: BSYNC B0   6: VOTE   7: EXIT
    const SemanticsReport report = Analyze({AttributeLoad(0), Compare(0, 0), Bssy(2, 6, 0), Bra(3, 5, 0), VoteAny(1),
                                            Bsync(0), VoteAny(2), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceLaneCrossing, 4));
    CHECK_FALSE(HasReason(report.findings, Reason::ReconvergenceTokenUntracked));
    CHECK_FALSE(Has(report.findings, Reason::ReconvergenceLaneCrossing, 6));
    CHECK(report.census.lane_operations == 2);
    CHECK(report.census.reconvergence_scopes == 1);
}

TEST_CASE("Ampere semantics: a branch on a uniform value keeps the lanes together", "[video_core][ampere][amp_semantics]") {
    // 0: MOV R0   1: ISETP P0   2: @P0 BRA 4   3: VOTE   4: EXIT
    const SemanticsReport report = Analyze({MovImm(0, 3), Compare(0, 0), Bra(2, 4, 0), VoteAny(1), Exit()});

    CHECK(report.IsNeutral());
}

TEST_CASE("Ampere semantics: lanes released by BREAK are not back at the barrier", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0   1: ISETP P0   2: BSSY B1, 7   3: @P0 BREAK B1   4: @P0 BRA 8   5: MOV   6: BSYNC B1
    // 7: VOTE   8: EXIT
    const SemanticsReport report = Analyze({AttributeLoad(0), Compare(0, 0), Bssy(2, 7, 1), Break(0), Bra(4, 8, 0),
                                            MovImm(1, 1), Bsync(1), VoteAny(2), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceLaneCrossing, 7));
}

TEST_CASE("Ampere semantics: a barrier that does not end at its BSYNC is refused", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report = Analyze({Bssy(0, 3, 0), MovImm(0, 1), MovImm(1, 1), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceBarrierTarget, 0));
}

TEST_CASE("Ampere semantics: a BSYNC without its barrier is refused", "[video_core][ampere][amp_semantics]") {
    const SemanticsReport report = Analyze({MovImm(0, 1), Bsync(0), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceTokenUntracked, 1));
}

TEST_CASE("Ampere semantics: a lane operation after some lanes left is refused", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0   1: ISETP P0   2: @P0 EXIT   3: VOTE   4: EXIT
    const SemanticsReport report = Analyze({AttributeLoad(0), Compare(0, 0), Exit(0), VoteAny(1), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceExitBeforeBarrier, 3));
}

TEST_CASE("Ampere semantics: uniform registers take uniform values only", "[video_core][ampere][amp_semantics]") {
    SECTION("an immediate") {
        const SemanticsReport report = Analyze({UniformMov(4, 1), Exit()});

        CHECK(report.IsNeutral());
        CHECK(report.census.uniform_writes == 1);
    }
    SECTION("a register every lane computed alike") {
        const SemanticsReport report = Analyze({MovImm(0, 3), ToUniform(4, 0), Exit()});

        CHECK(report.IsNeutral());
    }
    SECTION("a register that differs between lanes") {
        const SemanticsReport report = Analyze({AttributeLoad(0), ToUniform(4, 0), Exit()});

        CHECK(Has(report.findings, Reason::UniformWriteNotUniform, 1));
    }
    SECTION("a write only some lanes pass") {
        // 0: ALD R0   1: ISETP P0   2: @P0 BRA 4   3: UMOV   4: EXIT
        // Refused only for want of the rule that the lanes that write run on together.
        const SemanticsReport report = Analyze({AttributeLoad(0), Compare(0, 0), Bra(2, 4, 0), UniformMov(4, 1), Exit()});

        CHECK(Has(report.findings, Reason::UniformInferredRule, 3));
        CHECK_FALSE(report.IsNeutral());
        CHECK(report.IsNeutralByInference());
    }
    SECTION("a guard that differs between lanes") {
        const SemanticsReport report = Analyze({AttributeLoad(0), Compare(0, 0), MovImm(1, 1, 0), ToUniform(4, 1), Exit()});

        CHECK(Has(report.findings, Reason::UniformWriteNotUniform, 3));
    }
}

TEST_CASE("Ampere semantics: a lane reads the uniform value it wrote by an inferred rule",
          "[video_core][ampere][amp_semantics]") {
    SECTION("a read by the lanes that wrote, before any of them parts") {
        // 0: ALD R0   1: ISETP P0   2: @P0 BRA 5   3: UMOV UR4   4: USHF UR5, UR4   5: EXIT
        const SemanticsReport report = Analyze(
            {AttributeLoad(0), Compare(0, 0), Bra(2, 5, 0), UniformMov(4, 1), UniformShiftLeft2(5, 4), Exit()});

        CHECK(Has(report.findings, Reason::UniformInferredRule, 3));
        CHECK(Has(report.findings, Reason::UniformInferredRule, 4));
        CHECK(report.inferred_uniform.empty());
        CHECK(report.IsNeutralByInference());
        CHECK(report.census.uniform_reads_in_run == 1);
        CHECK(report.census.uniform_reads_across_parting == 0);
    }
    SECTION("a read where lanes that did not write arrive too") {
        // 0: ALD R0   1: ISETP P0   2: @P0 BRA 4   3: UMOV UR4   4: USHF UR5, UR4   5: EXIT
        const SemanticsReport report = Analyze(
            {AttributeLoad(0), Compare(0, 0), Bra(2, 4, 0), UniformMov(4, 1), UniformShiftLeft2(5, 4), Exit()});

        CHECK(Has(report.findings, Reason::UniformReadAcrossParting, 4));
        CHECK_FALSE(report.IsNeutralByInference());
        CHECK(report.census.uniform_reads_across_parting == 1);
    }
    SECTION("a read after the lanes came back together") {
        // 0: ALD R0   1: ISETP P0   2: BSSY B0, 6   3: @P0 BRA 5   4: UMOV UR4   5: BSYNC B0
        // 6: USHF UR5, UR4   7: EXIT
        const SemanticsReport report =
            Analyze({AttributeLoad(0), Compare(0, 0), Bssy(2, 6, 0), Bra(3, 5, 0), UniformMov(4, 1), Bsync(0),
                     UniformShiftLeft2(5, 4), Exit()});

        CHECK(Has(report.findings, Reason::UniformInferredRule, 4));
        CHECK(Has(report.findings, Reason::UniformReadAcrossParting, 6));
        CHECK_FALSE(HasReason(report.findings, Reason::UniformWriteNotUniform));
    }
    SECTION("a value the lanes that write do not hold alike") {
        // 0: ALD R0   1: ISETP P0   2: @P0 BRA 5   3: ALD R1   4: R2UR UR4, R1   5: EXIT
        const SemanticsReport report =
            Analyze({AttributeLoad(0), Compare(0, 0), Bra(2, 5, 0), AttributeLoad(1), ToUniform(4, 1), Exit()});

        CHECK(Has(report.findings, Reason::UniformWriteNotUniform, 4));
        CHECK(Has(report.inferred_uniform, Reason::UniformWriteNotUniform, 4));
    }
    SECTION("a value the lanes that write computed alike") {
        // 0: ALD R0   1: ISETP P0   2: @P0 BRA 5   3: MOV R1, 3   4: R2UR UR4, R1   5: EXIT
        const SemanticsReport report =
            Analyze({AttributeLoad(0), Compare(0, 0), Bra(2, 5, 0), MovImm(1, 3), ToUniform(4, 1), Exit()});

        CHECK(Has(report.findings, Reason::UniformInferredRule, 4));
        CHECK(report.IsNeutralByInference());
    }
}

TEST_CASE("Ampere semantics: only the executing lanes use a branch-local uniform value",
          "[video_core][ampere][amp_semantics][amp_warp_proof]") {
    // R2UR reads a value produced alike in the active arm. USHF consumes it
    // before BSYNC, and the other arm never reads either temporary.
    const auto tid = ThreadNumber(0);
    const auto test = Compare(0, 0);
    const auto move = ToUniform(4, 1);
    const auto use = UniformShiftLeft2(5, 4);
    const auto read = Make(0x00027c02, 5, 0x08000f00, 0x000fe200); // MOV R2, UR5
    const std::vector<Instruction> local{tid, test, Bssy(2, 9, 0), Bra(3, 8, 0), MovImm(1, 7),
                                         move, use, read, Bsync(0), Exit()};
    const auto report = Analyze(local);
    CHECK(Has(report.findings, Reason::UniformInferredRule, 5));
    CHECK_FALSE(report.IsNeutral());
    CHECK(report.verified_uniform_temporaries);
    CHECK(report.IsSafeForTranslation());

    SECTION("a lane-dependent source, a guarded producer or a wrong token") {
        auto program = local;
        program[4] = ThreadNumber(1);
        CHECK_FALSE(Analyze(program).IsSafeForTranslation());
        program = local;
        program[5] = WithGuard(move, 1);
        CHECK_FALSE(Analyze(program).IsSafeForTranslation());
        program = local;
        program[8] = Bsync(1);
        CHECK_FALSE(Analyze(program).IsSafeForTranslation());
    }
    SECTION("no ownership across a branch, reconvergence, or a repeated visit") {
        auto two_conditions = local;
        two_conditions[3] = Bra(3, 8, 0, 1);
        CHECK(Analyze(two_conditions).verified_uniform_temporaries);
        CHECK_FALSE(Analyze({tid, test, Bra(2, 8, 0), MovImm(1, 7), move, use, read,
                             Bra(7, 3, 0, 1), Exit()}).IsSafeForTranslation());
        CHECK_FALSE(Analyze({tid, test, Bra(2, 5, 0), MovImm(1, 7), move, use, read, Exit()}).IsSafeForTranslation());
        CHECK_FALSE(Analyze({tid, test, Bssy(2, 7, 0), Bra(3, 6, 0), MovImm(1, 7), move, Bsync(0),
                             use, read, Exit()}).IsSafeForTranslation());
        CHECK_FALSE(Analyze({tid, test, Bra(2, 8, 0), MovImm(1, 7), move, use, read,
                             Bra(7, 3, 1), Exit()}).IsSafeForTranslation());
        CHECK(Analyze({tid, test, Bra(2, 7, 0), MovImm(1, 7), move, use, read,
                       MovImm(7, 3), Bra(8, 7, 1), Exit()}).verified_uniform_temporaries);
    }
    SECTION("uniform ownership cannot waive another finding") {
        auto program = local;
        program[7] = VoteAny(2);
        CHECK_FALSE(Analyze(program).IsSafeForTranslation());
        program[7] = Add(2, 3);
        program[4] = Schedule(MovImm(1, 7), SB0, NO_BARRIER, 0);
        CHECK_FALSE(Analyze(program).IsSafeForTranslation());
    }
}

TEST_CASE("Ampere semantics: one shared initialization must join before a full workgroup barrier",
          "[video_core][ampere][amp_semantics][amp_warp_proof]") {
    const auto barrier = Make(0x00007b1d, 0, 0, 0x000fec00);
    const std::vector<Instruction> init{
        ThreadNumber(0), Compare(0, 0), Bssy(2, 7, 0), Bra(3, 6, 0),
        MovImm(3, 10), StoreRow(0, 0, 3), Bsync(0), barrier, LoadRow(1, 0, 0), Exit(),
    };
    const auto compute = [](const std::vector<Instruction>& code) {
        const auto cfg = Flow::BuildCFG(code, {});
        REQUIRE(cfg.HasValue());
        return AnalyzeSemantics(cfg.Value(), false, true);
    };
    const auto report = compute(init);
    CHECK(Has(report.findings, Reason::ReconvergenceMemory, 5));
    CHECK(report.verified_shared_initialization);
    CHECK(report.IsSafeForTranslation());
    CHECK_FALSE(Analyze(init).IsSafeForTranslation());
    CHECK_FALSE(Analyze(init, true).IsSafeForTranslation());

    // One proof must never hide a failure of the other.
    std::vector<Instruction> combined{
        ThreadNumber(0), Compare(0, 0), Bssy(2, 9, 0), Bra(3, 8, 0),
        MovImm(3, 10), ToUniform(4, 3), UniformShiftLeft2(5, 4), StoreRow(0, 0, 3),
        Bsync(0), barrier, LoadRow(1, 0, 0), Exit(),
    };
    const auto both = compute(combined);
    CHECK(both.verified_uniform_temporaries);
    CHECK(both.verified_shared_initialization);
    combined[9] = WarpSync();
    CHECK_FALSE(compute(combined).IsSafeForTranslation());
    combined[9] = barrier;
    combined[5] = WithGuard(ToUniform(4, 3), 1);
    CHECK_FALSE(compute(combined).IsSafeForTranslation());

    for (const auto replacement : {MovImm(2, 1), WithGuard(barrier, 1), WarpSync(), Bsync(1),
                                   Make(0x00007b1d, 1, 0, 0x000fec00)}) {
        auto program = init;
        program[7] = replacement;
        CHECK_FALSE(compute(program).IsSafeForTranslation());
    }
    auto program = init;
    program[5] = WithGuard(StoreRow(0, 0, 3), 1);
    CHECK_FALSE(compute(program).IsSafeForTranslation());
    program = init;
    program[4] = LoadRow(3, 0, 0);
    CHECK_FALSE(compute(program).IsSafeForTranslation());
    program = init;
    program.insert(program.end() - 1, StoreRow(0, 0, 1));
    CHECK_FALSE(compute(program).IsSafeForTranslation());
    program = init;
    program[3] = Bra(3, 8, 0);
    CHECK_FALSE(compute(program).IsSafeForTranslation());
    program = init;
    program.insert(program.end() - 1, Bra(9, 4, 1));
    CHECK_FALSE(compute(program).IsSafeForTranslation());
}

TEST_CASE("Ampere semantics: derivatives need the neighbouring lanes", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0   1: ISETP P0   2: @P0 BRA 4   3: TEX   4: EXIT
    const std::vector<Instruction> code{AttributeLoad(0), Compare(0, 0), Bra(2, 4, 0), Sample(4, 4), Exit()};

    SECTION("in a fragment program") {
        const SemanticsReport report = Analyze(code, true);

        CHECK(Has(report.findings, Reason::ReconvergenceDerivative, 3));
        CHECK(report.census.implicit_derivatives == 1);
    }
    SECTION("in a stage without derivatives") {
        const SemanticsReport report = Analyze(code, false);

        CHECK_FALSE(HasReason(report.findings, Reason::ReconvergenceDerivative));
        CHECK(report.census.implicit_derivatives == 0);
    }
    SECTION("a fetch at a fixed level under the same branch") {
        const SemanticsReport report =
            Analyze({AttributeLoad(0), Compare(0, 0), Bra(2, 4, 0), Fetch(4, 4), Exit()}, true);

        CHECK(report.IsNeutral());
    }
}

TEST_CASE("Ampere semantics: memory lanes share is not touched apart", "[video_core][ampere][amp_semantics]") {
    // 0: ALD R0   1: ISETP P0   2: LDS   3: @P0 BRA 5   4: STS   5: EXIT
    const SemanticsReport report =
        Analyze({AttributeLoad(0), Compare(0, 0), LoadShared(1), Bra(3, 5, 0), StoreShared(), Exit()});

    CHECK(Has(report.findings, Reason::ReconvergenceMemory, 4));
    CHECK(report.census.shared_memory_writes == 1);
}

TEST_CASE("Ampere semantics: WARPSYNC stays out of programs whose lanes talk", "[video_core][ampere][amp_semantics]") {
    SECTION("with a lane operation") {
        const SemanticsReport report = Analyze({VoteAny(1), WarpSync(), Exit()});

        CHECK(Has(report.findings, Reason::ReconvergenceWarpSync, 1));
    }
    SECTION("alone") {
        const SemanticsReport report = Analyze({WarpSync(), Exit()});

        CHECK(report.IsNeutral());
        CHECK(report.census.warp_syncs == 1);
    }
}
