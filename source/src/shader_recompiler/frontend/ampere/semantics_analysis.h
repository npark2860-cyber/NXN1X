// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/operands.h"

namespace Shader::Ampere {

/// One place where running the lanes of a warp one after the other, each instruction's result
/// written at once, is not proven to give what the hardware gives.
struct Finding {
    Reason reason;
    u32 index;

    constexpr auto operator<=>(const Finding&) const noexcept = default;
};

/// How much of each kind a program holds, whether or not it led to a finding.
struct SemanticsCensus {
    /// Instructions whose result arrives behind a write barrier.
    u32 delayed_results{};
    /// Instructions that hold their sources behind a read barrier.
    u32 held_sources{};
    /// SHFL, VOTE, VOTEU, REDUX and BAR.
    u32 lane_operations{};
    /// Instructions that write a uniform register or predicate.
    u32 uniform_writes{};
    /// Texture reads that take the level of detail from the neighbouring lanes.
    u32 implicit_derivatives{};
    /// BSSY instructions.
    u32 reconvergence_scopes{};
    u32 warp_syncs{};
    /// Stores and atomics on memory another lane can read.
    u32 shared_memory_writes{};
    /// Writes to a source a read barrier still holds: the guard of the holder, a uniform
    /// operand, a general operand. Guarded holders included.
    u32 overwritten_guards{};
    u32 overwritten_uniform{};
    u32 overwritten_general{};
    /// Those of the general ones whose writer delivers its own result behind a barrier.
    u32 overwritten_by_delayed{};
    /// Guarded instructions whose guard is a result behind a barrier their own mask waits for.
    u32 guards_behind_own_wait{};
    /// Held operands a wait released through the write barrier of their instruction alone.
    u32 operands_released_by_result{};
    /// DEPBAR.LE with a count above zero, and the results behind its barrier at that point:
    /// those of texture instructions and image loads, and the others.
    u32 counted_waits{};
    u32 counted_queued_results{};
    u32 counted_other_results{};
    /// Texture instructions and image loads that deliver a result without a write barrier.
    u32 queued_without_barrier{};
    /// Reads of a uniform register or predicate that is written somewhere while the lanes may
    /// be apart: those that follow a write by the lanes that read, with no point between where
    /// lanes part or wait, those of them that pass a conditional transfer on the way, and those
    /// with such a point between.
    u32 uniform_reads_in_run{};
    u32 uniform_reads_past_transfer{};
    u32 uniform_reads_across_parting{};
    /// Those of the last kind by where the lanes that read were when they stopped holding the
    /// value, when that is one place: the taken side of a transfer that parts lanes, its other
    /// side, or a wait.
    u32 uniform_reads_lost_taken{};
    u32 uniform_reads_lost_untaken{};
    u32 uniform_reads_lost_waiting{};
    /// Accesses reported as ReconvergenceMemory, by what keeps the lanes apart there: a branch,
    /// or only the instruction's own guard (a load, or an access that writes).
    u32 memory_apart_by_branch{};
    u32 memory_loads_under_guard{};
    u32 memory_writes_under_guard{};
};

/// What the scoreboard analysis may take the hardware to do where no primary source says. With
/// none of them set it takes nothing.
struct ScoreboardRules {
    /// An instruction waits for the barriers in its mask before its guard is read, so the wait
    /// happens whatever the guard says. Without it the wait happens only when the instruction runs.
    bool waits_before_guard{};
    /// The guard is read when the instruction is issued: a read barrier holds the operands only.
    bool reads_guard_at_issue{};
    /// Uniform registers and predicates are read when the instruction is issued: a read barrier
    /// holds the general operands only.
    bool reads_uniform_at_issue{};
    /// The results of texture instructions and image loads arrive in the order of issue. After
    /// a wait that leaves at most `count` users of a barrier, one with more than `count` such
    /// results behind that barrier since its issue, itself included, has arrived. Without it
    /// only a full wait for its own barrier says so, and one without a barrier never arrives.
    bool counts_in_order{};
    /// A guarded instruction takes its place behind its barrier whatever the guard says, so it
    /// counts as issued after the older results. Without it only one that surely ran counts.
    bool counts_guarded_users{};
    /// Added to the count such a wait needs. For measuring how tight the waits are.
    u32 count_slack{};
};

/// Every rule read out of what the compiler emits. No primary source states them.
inline constexpr ScoreboardRules INFERRED_RULES{
    .waits_before_guard = true,
    .reads_guard_at_issue = true,
    .reads_uniform_at_issue = true,
    .counts_in_order = true,
    .counts_guarded_users = true,
    .count_slack = 0,
};

/// A write to a uniform register or predicate that is not proven to be one value for the warp.
struct UniformRefusal {
    u32 index{};
    /// The lanes may be at different instructions.
    bool is_diverged{};
    /// The guard differs between lanes.
    bool is_masked{};
    /// The instruction gives lanes different values from the same operands.
    bool is_varying{};
    /// The operands that are not known to be uniform.
    SlotSet inputs;
    /// Refused also when lanes that run an instruction together are taken to stay together
    /// until one of them parts or waits.
    bool stays{};
};

struct SemanticsReport {
    /// In program order. Empty for a program the sequential model is proven for without any
    /// inferred rule. A finding that the inferred rules remove is ScoreboardInferredRule or
    /// UniformInferredRule.
    std::vector<Finding> findings;
    /// The scoreboard findings that stay under the inferred rules.
    std::vector<Finding> inferred_scoreboard;
    /// The uniform register findings that stay under the inferred rule.
    std::vector<Finding> inferred_uniform;
    /// Where each UniformWriteNotUniform finding comes from.
    std::vector<UniformRefusal> uniform_refusals;
    SemanticsCensus census;
    /// Retain the strict diagnostics. These proofs are published together and
    /// only when they cover every finding for the program.
    bool verified_texture_waits{};
    bool verified_uniform_temporaries{};
    bool verified_shared_initialization{};

    [[nodiscard]] bool IsNeutral() const noexcept {
        return findings.empty();
    }
    [[nodiscard]] bool IsSafeForTranslation() const noexcept {
        return IsNeutral() || verified_texture_waits || verified_uniform_temporaries ||
               verified_shared_initialization;
    }
    /// Whether nothing but the inferred rules stands between the program and the proof.
    [[nodiscard]] bool IsNeutralByInference() const noexcept {
        return std::ranges::all_of(findings, [](const Finding& finding) {
            return finding.reason == Reason::ScoreboardInferredRule || finding.reason == Reason::UniformInferredRule;
        });
    }
    /// The first finding as the refusal of the program, or nothing.
    [[nodiscard]] std::optional<Error> Refusal(const Flow::CFG& cfg) const;
};

/// Decides for a program with a control flow graph whether the lanes may run independently and
/// in instruction order. `has_derivatives` is true for the stage whose texture reads take
/// derivatives from neighbouring lanes (fragment). Only a known compute stage
/// may rely on a full workgroup barrier to separate shared memory accesses.
[[nodiscard]] SemanticsReport AnalyzeSemantics(const Flow::CFG& cfg, bool has_derivatives,
                                               bool is_compute = false);

/// A scoreboard finding with the instruction whose result or operands it met.
struct FindingCause {
    Finding finding;
    u32 user;
};

struct ScoreboardReport {
    std::vector<Finding> findings;
    /// One cause for each finding that has one, in the order of the findings.
    std::vector<FindingCause> causes;
    /// Only the scoreboard counts are filled.
    SemanticsCensus census;
};

/// The scoreboard part alone under the given rules, for comparing them.
[[nodiscard]] ScoreboardReport AnalyzeScoreboard(const Flow::CFG& cfg, const ScoreboardRules& rules);

} // namespace Shader::Ampere
