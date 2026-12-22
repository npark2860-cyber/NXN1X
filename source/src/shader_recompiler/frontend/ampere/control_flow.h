// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ir/condition.h"
#include "shader_recompiler/frontend/ir/reg.h"

namespace Shader::Ampere::Flow {

using FunctionId = u32;

/// The first IR register of the uniform bank: UR0 is R256.
inline constexpr u32 UNIFORM_REG_BASE = 256;

enum class EndClass : u8 {
    Branch,
    IndirectBranch,
    Call,
    Exit,
    Return,
    Kill,
};

struct Block;

struct IndirectTarget {
    Block* block;
    /// The byte offset the branch register holds for this target.
    u32 address;
};

/// A run of native instructions that execute one after the other, and where control goes next.
/// The shape follows the Maxwell frontend's blocks so that a copy of its structurizer reads them.
struct Block {
    static constexpr u32 None = ~0U;

    /// The instructions [begin, end). The control instruction that ends the run is not in it.
    InstIndex begin{};
    InstIndex end{};
    EndClass end_class{EndClass::Branch};
    /// Branch: the condition of branch_true. Return and Exit of a virtual block: always true.
    IR::Condition cond{true};
    Block* branch_true{};
    Block* branch_false{};
    FunctionId function_call{};
    Block* return_block{};
    IR::Reg branch_reg{};
    s32 branch_offset{};
    std::vector<IndirectTarget> indirect_branches;
    /// The instruction whose guard, condition or transfer ends this block, when it has one. Its
    /// scheduling fields take effect here, whatever its guard reads.
    u32 decided_by{None};
    /// A block without instructions that only tests the next condition of a guarded transfer.
    bool is_virtual{};
    /// The place in the function's block order.
    u32 order{};
};

struct Function {
    InstIndex entry{};
    /// Ascending by begin; the blocks of one guarded transfer follow each other.
    std::vector<Block*> blocks;
    /// The register a caller loads with the return address; nothing for the main program.
    std::optional<u8> link_register;
    std::vector<FunctionId> callees;
};

/// One BRX or BRXU and the table that gives its targets.
struct JumpTable {
    InstIndex branch{};
    /// The first instruction of the index clamp. Nothing may enter between it and the branch.
    InstIndex window_begin{};
    /// The byte offset of the first entry in constant buffer 1.
    u32 table_offset{};
    u32 entries{};
    /// The target of every entry, in table order.
    std::vector<InstIndex> targets;
};

class CFG {
public:
    CFG() = default;
    // Blocks point at each other: a copy would point into the original.
    CFG(const CFG&) = delete;
    CFG& operator=(const CFG&) = delete;
    CFG(CFG&&) = default;
    CFG& operator=(CFG&&) = default;

    /// The main program is function 0.
    [[nodiscard]] std::span<const Function> Functions() const noexcept {
        return functions;
    }
    [[nodiscard]] std::span<const JumpTable> JumpTables() const noexcept {
        return jump_tables;
    }
    /// Whether any function executes the instruction.
    [[nodiscard]] bool IsReachable(InstIndex index) const noexcept {
        return index.value < reachable.size() && reachable[index.value];
    }
    /// Whether control can arrive at the instruction from anywhere but the one before it.
    [[nodiscard]] bool IsEntered(InstIndex index) const noexcept {
        return index.value < entered.size() && entered[index.value];
    }
    [[nodiscard]] std::span<const Instruction> Code() const noexcept {
        return code;
    }

private:
    friend class GraphBuilder;

    std::span<const Instruction> code;
    std::deque<Block> storage;
    std::vector<Function> functions;
    std::vector<JumpTable> jump_tables;
    std::vector<bool> reachable;
    std::vector<bool> entered;
};

/// The 4-byte word at a byte offset of constant buffer 1, which holds the jump tables; empty past
/// its end.
using ConstantReader = std::function<std::optional<u32>(u32 offset)>;

/// Builds the control flow of a native program. `code` must outlive the result. A program this
/// file cannot follow exactly is refused with the reason and the place. A name of its own, so that
/// BuildCFG(code, {}) keeps meaning "no constant buffer".
[[nodiscard]] Result<CFG> BuildCFGWithReader(std::span<const Instruction> code,
                                             const ConstantReader& constants);

/// The same with constant buffer 1 as bytes.
[[nodiscard]] Result<CFG> BuildCFG(std::span<const Instruction> code, std::span<const u8> constants);

/// Checks what every later pass relies on: each block continues into a block of its function,
/// ranges lie inside the code and do not overlap, and a discard is followed by its continuation.
[[nodiscard]] std::optional<Error> CheckInvariants(const CFG& cfg);

} // namespace Shader::Ampere::Flow
