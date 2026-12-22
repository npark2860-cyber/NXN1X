// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Checks that structurization kept the order blocks run in. The flow graph and its structured
// form are run side by side with the same answer at every branch; the blocks they pass and the
// way they end must agree. What a block computes is not run.

#pragma once

#include <utility>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/errors.h"

namespace Shader {
struct HostTranslateInfo;
}

namespace Shader::Ampere {

struct FlowVerifyOptions {
    /// Runs with branch answers drawn from a seed.
    u32 random_walks{8};
    /// Further runs steered towards an edge no run has taken yet, at most this many.
    u32 directed_walks{256};
    /// Blocks one run passes before it is cut.
    u32 step_limit{2048};
};

struct FlowReport {
    u32 walks{};
    /// Runs cut at the step limit; they were compared up to there.
    u32 cut_walks{};
    u32 edges{};
    /// Edges no run took, as the first instruction of the block left and of the block entered.
    /// The structured form is not verified along them.
    std::vector<std::pair<u32, u32>> untaken_edges;
};

/// Structures `cfg` and compares. `converge_exits` as for BuildASL. The reordering of discards
/// some hosts ask for rewrites the structured list afterwards and is left out here.
[[nodiscard]] Result<FlowReport> VerifyFlow(const Flow::CFG& cfg,
                                            const HostTranslateInfo& host_info,
                                            bool converge_exits,
                                            const FlowVerifyOptions& options = {});

} // namespace Shader::Ampere
