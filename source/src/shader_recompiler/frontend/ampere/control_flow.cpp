// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bitset>
#include <map>
#include <set>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/operands.h"

namespace Shader::Ampere::Flow {
namespace {

constexpr u32 RZ{255};
constexpr u32 URZ{63};
constexpr u32 PT{7};
constexpr u32 NEVER{0xf};
constexpr u32 INSTRUCTION_BYTES{16};
/// More instructions than any program the console loads; a larger input is not a program.
constexpr size_t MAX_INSTRUCTIONS{1U << 20};
// The 2,800 collected programs call at most 10 times. The bound keeps the call graph walks (which
// recurse once per nesting level) and the per-function scans small.
constexpr size_t MAX_FUNCTIONS{64};
/// More entries than any switch statement the compiler lays out as one table.
constexpr u32 MAX_TABLE_ENTRIES{4096};

using RegisterSet = std::bitset<256>;

enum class StepKind : u8 {
    Plain,
    Guarded,
    Jump,
    Exit,
    Kill,
    Call,
    Return,
    Indirect,
};

/// What one instruction does to the flow of control.
struct Step {
    StepKind kind{StepKind::Plain};
    /// The execution guard, when it is a predicate that can be false.
    std::optional<IR::Condition> guard;
    /// The second condition a branch or an exit names.
    std::optional<IR::Condition> cond;
    u32 target{};
    u8 link{};

    [[nodiscard]] bool IsConditional() const noexcept {
        return guard.has_value() || cond.has_value();
    }
};

Error Fail(ErrorKind kind, Reason reason, u32 index, std::span<const Instruction> code,
           std::string message) {
    return Error{kind, reason, index, index < code.size() ? code[index] : Instruction{},
                 std::move(message)};
}

IR::Pred PredOf(bool is_uniform, u32 index) noexcept {
    const u32 base{is_uniform ? static_cast<u32>(IR::Pred::UP0) : 0U};
    return static_cast<IR::Pred>(base + index);
}

/// Instructions the translation emits nothing for: a guard on them splits no block.
bool EmitsNothing(u32 opcode, Sync sync) noexcept {
    switch (sync) {
    case Sync::Bssy:
    case Sync::Bsync:
    case Sync::Break:
    case Sync::Yield:
        return true;
    default:
        return opcode == 0x918; // NOP
    }
}

/// The destination of a relative transfer in bytes from the start of the code. The field is 50
/// bits at 32-81 and counts from the next instruction.
s64 RelativeTarget(const Instruction& instruction, u32 index, u32 low_mask) noexcept {
    const u64 raw{(instruction.words[1] & ~low_mask) | (u64{instruction.words[2] & 0x3ffff} << 32)};
    const s64 relative{static_cast<s64>(raw << 14) >> 14};
    return s64{index} * INSTRUCTION_BYTES + INSTRUCTION_BYTES + relative;
}

bool IsUnguarded(const Instruction& instruction) noexcept {
    return instruction.Bits(12, 4) == PT;
}

/// MOV Rlink, the address after the call: how a caller hands over the return address.
bool IsLinkLoad(const Instruction& prior, u32 call_index) noexcept {
    return (prior.words[0] & ~0x00ff0000U) == 0x00007802 && prior.Bits(16, 8) != RZ &&
           prior.words[1] == (call_index + 1) * INSTRUCTION_BYTES && prior.words[2] == 0xf00;
}

/// SHF.L.U32 Rd, Ra, 2, RZ or IMAD Rd, Ra, 4, RZ: a general register times four.
bool IsTimesFour(const Instruction& instruction) noexcept {
    switch (OpcodeOf(instruction)) {
    case 0x819:
        return instruction.words[1] == 2 && instruction.words[2] == 0x000006ff;
    case 0x824:
        return instruction.words[1] == 4 && (instruction.words[2] & ~0x200U) == 0x078e00ff;
    default:
        return false;
    }
}

/// The register an unguarded register copy reads, when the instruction is one.
std::optional<u32> CopySource(const Instruction& instruction) noexcept {
    if ((instruction.words[0] & 0xff00ffffU) == 0x00007202U && instruction.words[2] == 0xf00 &&
        instruction.words[1] < RZ) {
        return instruction.words[1]; // MOV Rd, Rs
    }
    if ((instruction.words[0] & 0xff00ffffU) == 0xff007224U && instruction.words[1] == 0xff &&
        (instruction.words[2] & ~0xffU) == 0x078e0000U && (instruction.words[2] & 0xff) != RZ) {
        return instruction.words[2] & 0xff; // IMAD.MOV.U32 Rd, RZ, RZ, Rs
    }
    return std::nullopt;
}

/// Whether control never goes from this instruction to the one after it by falling through
/// with every register as the instruction left it.
bool EndsStraightLine(const Instruction& instruction) noexcept {
    if (!IsUnguarded(instruction)) {
        return false;
    }
    switch (EffectsOf(instruction).control) {
    case Control::Branch:
    case Control::Exit:
        return instruction.Bits(87, 4) == PT;
    case Control::IndirectBranch:
    case Control::Call:
    case Control::Return:
        return true;
    case Control::None:
    case Control::Kill:
        return false;
    }
    return false;
}

} // Anonymous namespace

class GraphBuilder {
public:
    GraphBuilder(std::span<const Instruction> code_, const ConstantReader& constants_)
        : code{code_}, constants{constants_} {}

    [[nodiscard]] Result<CFG> Run() {
        if (code.empty()) {
            return Fail(ErrorKind::CorruptInput, Reason::EmptyProgram, Error::NoIndex, code,
                        "the program has no instructions");
        }
        if (code.size() > MAX_INSTRUCTIONS) {
            return Fail(ErrorKind::CorruptInput, Reason::ProgramTooLong, Error::NoIndex, code,
                        fmt::format("{} instructions", code.size()));
        }
        scans.emplace_back();
        for (FunctionId id = 0; id < scans.size(); ++id) {
            if (scans.size() > MAX_FUNCTIONS) {
                return Unresolved(Reason::TooManyFunctions, scans.back().entry,
                                  fmt::format("more than {} functions", MAX_FUNCTIONS));
            }
            if (auto error{Discover(id)}) {
                return std::move(*error);
            }
        }
        if (auto error{CheckCallGraph()}) {
            return std::move(*error);
        }
        if (auto error{CheckExpansion()}) {
            return std::move(*error);
        }
        if (auto error{CheckWindows()}) {
            return std::move(*error);
        }
        CFG cfg;
        cfg.code = code;
        cfg.reachable.assign(code.size(), false);
        cfg.entered.assign(code.size(), false);
        cfg.functions.resize(scans.size());
        for (FunctionId id = 0; id < scans.size(); ++id) {
            BuildFunction(cfg, id);
        }
        for (auto& [index, table] : tables) {
            cfg.jump_tables.push_back(std::move(table));
        }
        if (auto error{CheckLinks(cfg)}) {
            return std::move(*error);
        }
        if (auto error{CheckInvariants(cfg)}) {
            return std::move(*error);
        }
        return Result<CFG>{std::move(cfg)};
    }

private:
    struct Scan {
        u32 entry{};
        std::optional<u8> link;
        /// Every block start, and whether control enters there from elsewhere.
        std::map<u32, bool> leaders;
        std::vector<bool> visited;
        std::vector<u32> linked_calls;
        std::vector<FunctionId> callees;
    };

    [[nodiscard]] Error Unresolved(Reason reason, u32 index, std::string message) const {
        return Fail(ErrorKind::UnresolvedControlFlow, reason, index, code, std::move(message));
    }
    [[nodiscard]] Error Corrupt(Reason reason, u32 index, std::string message) const {
        return Fail(ErrorKind::CorruptInput, reason, index, code, std::move(message));
    }

    /// The instruction a byte offset names, when it names one.
    [[nodiscard]] Result<u32> TargetIndex(s64 byte_offset, u32 index) const {
        if (byte_offset % INSTRUCTION_BYTES != 0) {
            return Corrupt(Reason::BranchTargetMisaligned, index,
                           fmt::format("target byte {:#x}", byte_offset));
        }
        if (byte_offset < 0 || byte_offset >= static_cast<s64>(code.size() * INSTRUCTION_BYTES)) {
            return Corrupt(Reason::BranchTargetOutsideCode, index,
                           fmt::format("target byte {:#x}", byte_offset));
        }
        return static_cast<u32>(byte_offset / INSTRUCTION_BYTES);
    }

    [[nodiscard]] Result<Step> Classify(u32 index) const {
        const Instruction& instruction{code[index]};
        const u32 opcode{OpcodeOf(instruction)};
        const Guard guard{GuardOf(instruction)};
        const Effects effects{EffectsOf(instruction)};
        if (opcode == 0x357 || opcode == 0x957) {
            return Unresolved(Reason::GeometryExitEnvelope, index,
                              "the program registers an exit handler");
        }
        if (guard.IsNever()) {
            return Step{}; // a disabled instruction transfers nothing
        }
        Step step;
        if (!guard.IsAlways()) {
            step.guard = IR::Condition{PredOf(HasUniformGuard(opcode), guard.index), guard.negated};
        }
        switch (effects.control) {
        case Control::None:
            if (step.guard && !EmitsNothing(opcode, effects.sync)) {
                step.kind = StepKind::Guarded;
            } else {
                step.guard.reset();
            }
            return step;
        case Control::Branch:
            return ClassifyBranch(index, step);
        case Control::Exit:
            return ClassifyExit(index, step);
        case Control::Kill:
            if (instruction.words[1] != 0 || instruction.words[2] != 0x03800000) {
                return Unresolved(Reason::KillMode, index, "a discard with operands");
            }
            step.kind = StepKind::Kill;
            return step;
        case Control::Call:
            return ClassifyCall(index, step);
        case Control::Return:
            return ClassifyReturn(index, step);
        case Control::IndirectBranch:
            if (step.guard) {
                return Unresolved(Reason::GuardedIndirectBranch, index, "a guarded table branch");
            }
            step.kind = StepKind::Indirect;
            return step;
        }
        return step;
    }

    [[nodiscard]] Result<Step> ClassifyBranch(u32 index, Step step) const {
        const Instruction& instruction{code[index]};
        // The offset's low bits: 0 plain, 1 .U, 2 .DIV (taken when the warp has diverged), 3 .CONV
        // (taken when its active lanes are a given mask). The last two ask about the other lanes.
        const u32 mode{instruction.Bits(32, 2)};
        if (mode >= 2 || instruction.Bits(91, 1) != 0) {
            return Unresolved(Reason::BranchMode, index, "a branch on the state of the warp");
        }
        if (mode == 1 && (instruction.Bits(82, 5) != 0 || instruction.Bits(92, 13) != 0)) {
            return Unresolved(Reason::BranchMode, index, "a .U branch with unknown fields");
        }
        const u32 cond{instruction.Bits(87, 4)};
        if (cond == NEVER) {
            return Unresolved(Reason::BranchMode, index, "a branch on the never predicate");
        }
        if (cond != PT) {
            step.cond = IR::Condition{PredOf(false, cond & 7), (cond & 8) != 0};
        }
        const auto target{TargetIndex(RelativeTarget(instruction, index, 3), index)};
        if (!target) {
            return target.GetError();
        }
        step.kind = StepKind::Jump;
        step.target = target.Value();
        return step;
    }

    [[nodiscard]] Result<Step> ClassifyExit(u32 index, Step step) const {
        const Instruction& instruction{code[index]};
        const u32 cond{instruction.Bits(87, 4)};
        if (instruction.Bits(84, 2) != 0 || cond == NEVER) {
            return Unresolved(Reason::ExitMode, index, "an exit form no source describes");
        }
        if (cond != PT) {
            step.cond = IR::Condition{PredOf(false, cond & 7), (cond & 8) != 0};
        }
        step.kind = StepKind::Exit;
        return step;
    }

    /// CALL.REL.NOINC pushes nothing: it is a jump. It calls a function only when the
    /// instruction before it loads a register with the address after it.
    [[nodiscard]] Result<Step> ClassifyCall(u32 index, Step step) const {
        const Instruction& instruction{code[index]};
        if ((instruction.words[0] & 0xffff0000U) != 0 ||
            (instruction.words[2] & ~0x3ffffU) != 0x03c00000) {
            return Unresolved(Reason::CallMode, index, "a call form no source describes");
        }
        const auto target{TargetIndex(RelativeTarget(instruction, index, 0), index)};
        if (!target) {
            return target.GetError();
        }
        step.target = target.Value();
        if (!step.guard && index != 0 && IsLinkLoad(code[index - 1], index)) {
            step.kind = StepKind::Call;
            step.link = static_cast<u8>(code[index - 1].Bits(16, 8));
        } else {
            step.kind = StepKind::Jump;
        }
        return step;
    }

    [[nodiscard]] Result<Step> ClassifyReturn(u32 index, Step step) const {
        const Instruction& instruction{code[index]};
        if ((instruction.words[0] & 0x00ff0000U) != 0 || instruction.Bits(24, 8) == RZ ||
            (instruction.words[2] & ~0x3ffffU) != 0x03c00000 ||
            RelativeTarget(instruction, index, 0) != 0) {
            return Unresolved(Reason::ReturnMode, index, "a return form no source describes");
        }
        step.kind = StepKind::Return;
        return step;
    }

    /// The last instruction before `before` that writes the slot, on the straight line that
    /// ends there.
    [[nodiscard]] std::optional<u32> FindWriter(u32 slot, u32 before) const {
        for (u32 index = before; index-- > 0;) {
            const Instruction& instruction{code[index]};
            if (EndsStraightLine(instruction)) {
                return std::nullopt;
            }
            const auto form{Decode(instruction, InstIndex{index})};
            if (!form) {
                return std::nullopt;
            }
            const Operands operands{OperandsOf(instruction, *form.Value())};
            if (!operands.described) {
                return std::nullopt;
            }
            if (operands.writes.test(slot)) {
                return index;
            }
        }
        return std::nullopt;
    }

    /// The table a general-register branch reads:
    ///   IMNMX.U32 Ry, Rz, bound, PT;  SHF.L.U32 Rx, Ry, 2;  LDC Rt, c[1][Rx + table];  BRX Rt
    /// The scaling is also written IMAD.SHL.U32 Rx, Ry, 4, RZ.
    [[nodiscard]] Result<JumpTable> TrackRegisterTable(u32 index) const {
        const u32 target_reg{code[index].Bits(24, 8)};
        const auto load_index{FindWriter(Slot::R + target_reg, index)};
        if (target_reg == RZ || !load_index) {
            return Unresolved(Reason::IndirectBranchUntracked, index, "no load of the target");
        }
        const Instruction& load{code[*load_index]};
        if (OpcodeOf(load) != 0xb82 || !IsUnguarded(load) || load.Bits(16, 8) != target_reg ||
            load.words[2] != 0x00000800 || (load.words[1] >> 22) != 1 ||
            (load.words[1] & 0x3f) != 0 || load.Bits(24, 8) == RZ) {
            return Unresolved(Reason::IndirectBranchUntracked, index,
                              "the target is not loaded from constant buffer 1");
        }
        const u32 scaled_reg{load.Bits(24, 8)};
        const auto shift_index{FindWriter(Slot::R + scaled_reg, *load_index)};
        if (!shift_index) {
            return Unresolved(Reason::IndirectBranchUntracked, index, "no scaling of the index");
        }
        const Instruction& shift{code[*shift_index]};
        if (!IsTimesFour(shift) || !IsUnguarded(shift) || shift.Bits(16, 8) != scaled_reg ||
            shift.Bits(24, 8) == RZ) {
            return Unresolved(Reason::IndirectBranchUntracked, index,
                              "the table offset is not the index times four");
        }
        const u32 index_reg{shift.Bits(24, 8)};
        const auto clamp_index{FindWriter(Slot::R + index_reg, *shift_index)};
        if (!clamp_index) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index, "no clamp of the index");
        }
        const Instruction& clamp{code[*clamp_index]};
        if (OpcodeOf(clamp) != 0x817 || !IsUnguarded(clamp) || clamp.Bits(16, 8) != index_reg ||
            clamp.words[2] != 0x03800000 || clamp.words[1] >= MAX_TABLE_ENTRIES) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index,
                              "the index is not clamped by an unsigned minimum");
        }
        return ReadTable(index, *clamp_index, (load.words[1] >> 6) & 0xffff, clamp.words[1] + 1);
    }

    /// The table a uniform-register branch reads:
    ///   UISETP.LT.U32 UPp, URa, bound;  USEL URy, URa, bound, UPp;  USHF.L.U32 URx, URy, 2;
    ///   ULDC URt, c[1][URx + table];  BRXU URt
    [[nodiscard]] Result<JumpTable> TrackUniformTable(u32 index) const {
        const u32 target_reg{code[index].Bits(24, 6)};
        const auto load_index{FindWriter(Slot::UR + target_reg, index)};
        if (target_reg == URZ || !load_index) {
            return Unresolved(Reason::IndirectBranchUntracked, index, "no load of the target");
        }
        const Instruction& load{code[*load_index]};
        if (OpcodeOf(load) != 0xabb || !IsUnguarded(load) || load.Bits(16, 6) != target_reg ||
            load.words[2] != 0x08000800 || (load.words[1] >> 22) != 1 ||
            (load.words[1] & 0x3f) != 0 || load.Bits(24, 6) == URZ) {
            return Unresolved(Reason::IndirectBranchUntracked, index,
                              "the target is not loaded from constant buffer 1");
        }
        const u32 scaled_reg{load.Bits(24, 6)};
        const auto shift_index{FindWriter(Slot::UR + scaled_reg, *load_index)};
        if (!shift_index) {
            return Unresolved(Reason::IndirectBranchUntracked, index, "no scaling of the index");
        }
        const Instruction& shift{code[*shift_index]};
        if (OpcodeOf(shift) != 0x899 || !IsUnguarded(shift) || shift.Bits(16, 6) != scaled_reg ||
            shift.words[1] != 2 || shift.words[2] != 0x0800063f || shift.Bits(24, 6) == URZ) {
            return Unresolved(Reason::IndirectBranchUntracked, index,
                              "the table offset is not the index times four");
        }
        const u32 index_reg{shift.Bits(24, 6)};
        const auto select_index{FindWriter(Slot::UR + index_reg, *shift_index)};
        if (!select_index) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index, "no clamp of the index");
        }
        const Instruction& select{code[*select_index]};
        const u32 predicate{(select.words[2] >> 23) & 7};
        if (OpcodeOf(select) != 0x887 || !IsUnguarded(select) || select.Bits(16, 6) != index_reg ||
            (select.words[2] & ~0x03800000U) != 0x08000000 || predicate == PT ||
            select.words[1] >= MAX_TABLE_ENTRIES || select.Bits(24, 6) == URZ) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index,
                              "the index is not selected against a bound");
        }
        const u32 source_reg{select.Bits(24, 6)};
        const auto compare_index{FindWriter(Slot::UP + predicate, *select_index)};
        if (!compare_index) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index, "no compare of the index");
        }
        const Instruction& compare{code[*compare_index]};
        const auto source_writer{FindWriter(Slot::UR + source_reg, *select_index)};
        if (OpcodeOf(compare) != 0x88c || !IsUnguarded(compare) ||
            (compare.words[2] & ~0x000e0000U) != 0x0bf01070 ||
            ((compare.words[2] >> 17) & 7) != predicate || compare.words[1] != select.words[1] ||
            compare.Bits(24, 6) != source_reg ||
            (source_writer && *source_writer > *compare_index)) {
            return Unresolved(Reason::IndirectBranchIndexUnbounded, index,
                              "the selected index is not the compared one");
        }
        return ReadTable(index, *compare_index, (load.words[1] >> 6) & 0xffff, select.words[1] + 1);
    }

    [[nodiscard]] Result<JumpTable> ReadTable(u32 index, u32 window_begin, u32 table_offset,
                                              u32 entries) const {
        JumpTable table{
            .branch = InstIndex{index},
            .window_begin = InstIndex{window_begin},
            .table_offset = table_offset,
            .entries = entries,
            .targets = {},
        };
        for (u32 entry = 0; entry < entries; ++entry) {
            const u64 offset{u64{table_offset} + u64{entry} * 4};
            const std::optional<u32> read{offset + 4 <= u64{1} << 32
                                              ? constants(static_cast<u32>(offset))
                                              : std::nullopt};
            if (!read) {
                return Corrupt(Reason::JumpTableOutsideBuffer, index,
                               fmt::format("entry {} at byte {:#x}", entry, offset));
            }
            const u32 value{*read};
            if (value % INSTRUCTION_BYTES != 0 || value / INSTRUCTION_BYTES >= code.size()) {
                return Corrupt(Reason::JumpTableTargetInvalid, index,
                               fmt::format("entry {} holds {:#x}", entry, value));
            }
            table.targets.push_back(InstIndex{value / INSTRUCTION_BYTES});
        }
        return table;
    }

    [[nodiscard]] Result<const JumpTable*> TableOf(u32 index) {
        if (const auto it{tables.find(index)}; it != tables.end()) {
            return &it->second;
        }
        const Instruction& instruction{code[index]};
        const bool is_uniform{OpcodeOf(instruction) == 0x958};
        if ((instruction.words[2] & ~0x3ffffU) != (is_uniform ? 0x0b800000U : 0x03800000U) ||
            (instruction.words[0] & 0x00ff0000U) != 0 || RelativeTarget(instruction, index, 0) != 0) {
            return Unresolved(Reason::IndirectBranchNotAbsolute, index,
                              "the table branch adds a base to its register");
        }
        auto table{is_uniform ? TrackUniformTable(index) : TrackRegisterTable(index)};
        if (!table) {
            return table.GetError();
        }
        return &tables.emplace(index, std::move(table.Value())).first->second;
    }

    [[nodiscard]] Result<FunctionId> FunctionFor(u32 entry, u8 link, u32 call_index) {
        if (const auto it{function_by_entry.find(entry)}; it != function_by_entry.end()) {
            if (scans[it->second].link != link) {
                return Unresolved(Reason::CallLinkInconsistent, call_index,
                                  "callers of one function use different link registers");
            }
            return it->second;
        }
        const FunctionId id{static_cast<FunctionId>(scans.size())};
        Scan& scan{scans.emplace_back()};
        scan.entry = entry;
        scan.link = link;
        function_by_entry.emplace(entry, id);
        return id;
    }

    /// Finds every instruction the function executes and every place a block starts.
    [[nodiscard]] std::optional<Error> Discover(FunctionId id) {
        scans[id].visited.assign(code.size(), false);
        scans[id].leaders[scans[id].entry] = true;
        std::vector<u32> pending{scans[id].entry};
        const auto enter{[&](u32 target) {
            scans[id].leaders[target] = true;
            pending.push_back(target);
        }};
        const auto split_after{[&](u32 index) { scans[id].leaders.try_emplace(index + 1, false); }};
        while (!pending.empty()) {
            u32 index{pending.back()};
            pending.pop_back();
            for (bool continues = true; continues; ++index) {
                if (index >= code.size()) {
                    return Corrupt(Reason::FallsOffCode, index - 1, "execution runs past the code");
                }
                if (scans[id].visited[index]) {
                    break;
                }
                scans[id].visited[index] = true;
                const auto form{Decode(code[index], InstIndex{index})};
                if (!form) {
                    return form.GetError();
                }
                const auto classified{Classify(index)};
                if (!classified) {
                    return classified.GetError();
                }
                const Step& step{classified.Value()};
                switch (step.kind) {
                case StepKind::Plain:
                    break;
                case StepKind::Guarded:
                case StepKind::Kill:
                    split_after(index);
                    break;
                case StepKind::Jump:
                    enter(step.target);
                    continues = step.IsConditional();
                    if (continues) {
                        split_after(index);
                    }
                    break;
                case StepKind::Exit:
                    continues = step.IsConditional();
                    if (continues) {
                        split_after(index);
                    }
                    break;
                case StepKind::Return:
                    if (id == 0) {
                        return Unresolved(Reason::ReturnOutsideFunction, index,
                                          "a return the main program reaches");
                    }
                    continues = step.IsConditional();
                    if (continues) {
                        split_after(index);
                    }
                    break;
                case StepKind::Call: {
                    const auto callee{FunctionFor(step.target, step.link, index)};
                    if (!callee) {
                        return callee.GetError();
                    }
                    scans[id].callees.push_back(callee.Value());
                    scans[id].linked_calls.push_back(index);
                    // Control comes back from the callee, not from the call.
                    scans[id].leaders[index + 1] = true;
                    break;
                }
                case StepKind::Indirect: {
                    const auto table{TableOf(index)};
                    if (!table) {
                        return table.GetError();
                    }
                    for (const InstIndex target : table.Value()->targets) {
                        enter(target.value);
                    }
                    continues = false;
                    break;
                }
                }
            }
        }
        return std::nullopt;
    }

    /// A function that calls itself, directly or through others, has no finite inlined form.
    [[nodiscard]] std::optional<Error> CheckCallGraph() const {
        enum class Mark : u8 { None, Open, Done };
        std::vector<Mark> marks(scans.size(), Mark::None);
        std::optional<Error> error;
        const auto visit{[&](auto&& self, FunctionId id) -> void {
            marks[id] = Mark::Open;
            for (const FunctionId callee : scans[id].callees) {
                if (error) {
                    return;
                }
                if (marks[callee] == Mark::Open) {
                    error = Unresolved(Reason::CallRecursion, scans[callee].entry,
                                       "a function reaches a call to itself");
                    return;
                }
                if (marks[callee] == Mark::None) {
                    self(self, callee);
                }
            }
            marks[id] = Mark::Done;
        }};
        visit(visit, 0);
        return error;
    }

    /// The structurizer inlines a function at every call site: the inlined program must stay within
    /// the size a program may have. Runs after CheckCallGraph, on an acyclic call graph.
    [[nodiscard]] std::optional<Error> CheckExpansion() const {
        std::vector<std::optional<u64>> sizes(scans.size());
        const auto size_of{[&](auto&& self, FunctionId id) -> u64 {
            if (sizes[id]) {
                return *sizes[id];
            }
            u64 size{static_cast<u64>(std::ranges::count(scans[id].visited, true))};
            for (const FunctionId callee : scans[id].callees) {
                size = (std::min)(size + self(self, callee), u64{MAX_INSTRUCTIONS} + 1);
            }
            sizes[id] = size;
            return size;
        }};
        const u64 expanded{size_of(size_of, 0)};
        if (expanded > MAX_INSTRUCTIONS) {
            return Unresolved(Reason::CallExpansionTooLarge, scans[0].entry,
                              fmt::format("more than {} instructions once calls are inlined",
                                          MAX_INSTRUCTIONS));
        }
        return std::nullopt;
    }

    /// The registers a tracked table index and a link load set up must reach their use on a
    /// straight line: nothing may jump in between.
    [[nodiscard]] std::optional<Error> CheckWindows() const {
        for (const Scan& scan : scans) {
            for (const u32 call : scan.linked_calls) {
                const auto leader{scan.leaders.find(call)};
                if (leader != scan.leaders.end() && leader->second) {
                    return Unresolved(Reason::CallLinkUnproven, call,
                                      "a path reaches the call without its link load");
                }
            }
            for (const auto& [branch, table] : tables) {
                if (!scan.visited[branch]) {
                    continue;
                }
                for (auto it{scan.leaders.upper_bound(table.window_begin.value)};
                     it != scan.leaders.end() && it->first <= branch; ++it) {
                    if (it->second) {
                        return Unresolved(Reason::IndirectBranchEntered, branch,
                                          fmt::format("a path enters at {} after the index clamp",
                                                      it->first));
                    }
                }
            }
        }
        return std::nullopt;
    }

    Block* NewBlock(CFG& cfg, Function& function, u32 begin, u32 end, bool is_virtual) {
        Block& block{cfg.storage.emplace_back()};
        block.begin = InstIndex{begin};
        block.end = InstIndex{end};
        block.is_virtual = is_virtual;
        function.blocks.push_back(&block);
        return &block;
    }

    void BuildFunction(CFG& cfg, FunctionId id) {
        const Scan& scan{scans[id]};
        Function& function{cfg.functions[id]};
        function.entry = InstIndex{scan.entry};
        function.link_register = scan.link;
        function.callees = scan.callees;
        std::ranges::sort(function.callees);
        function.callees.erase(std::ranges::unique(function.callees).begin(), function.callees.end());
        std::map<u32, Block*> first;
        for (const auto& [leader, is_entered] : scan.leaders) {
            Block& block{cfg.storage.emplace_back()};
            block.begin = InstIndex{leader};
            first.emplace(leader, &block);
            cfg.entered[leader] = cfg.entered[leader] || is_entered;
        }
        for (u32 index = 0; index < code.size(); ++index) {
            cfg.reachable[index] = cfg.reachable[index] || scan.visited[index];
        }
        for (const auto& [leader, is_entered] : scan.leaders) {
            Block* const block{first.at(leader)};
            function.blocks.push_back(block);
            for (u32 index = leader;; ++index) {
                if (index != leader && scan.leaders.contains(index)) {
                    block->end = InstIndex{index};
                    block->branch_true = first.at(index);
                    break;
                }
                const Step step{Classify(index).Value()};
                if (step.kind == StepKind::Plain) {
                    continue;
                }
                block->end = InstIndex{index};
                block->decided_by = index;
                Close(cfg, function, block, index, step, first);
                break;
            }
        }
        for (u32 order = 0; order < function.blocks.size(); ++order) {
            function.blocks[order]->order = order;
        }
    }

    /// Ends a block at a control instruction or at a guarded one.
    void Close(CFG& cfg, Function& function, Block* block, u32 index, const Step& step,
               const std::map<u32, Block*>& first) {
        const auto next{[&]() { return first.at(index + 1); }};
        // Each condition but the last gets a block of its own that only tests it.
        const auto test{[&](Block* from, IR::Condition condition) {
            Block* const inner{NewBlock(cfg, function, index, index, true)};
            from->end_class = EndClass::Branch;
            from->cond = condition;
            from->branch_true = inner;
            from->branch_false = next();
            return inner;
        }};
        Block* tail{block};
        switch (step.kind) {
        case StepKind::Plain:
            break;
        case StepKind::Guarded: {
            Block* const body{NewBlock(cfg, function, index, index + 1, false)};
            body->branch_true = next();
            block->cond = *step.guard;
            block->branch_true = body;
            block->branch_false = next();
            break;
        }
        case StepKind::Jump:
            if (step.guard && step.cond) {
                tail = test(tail, *step.guard);
            }
            tail->end_class = EndClass::Branch;
            tail->branch_true = first.at(step.target);
            if (step.IsConditional()) {
                tail->cond = step.cond ? *step.cond : *step.guard;
                tail->branch_false = next();
            }
            break;
        case StepKind::Exit:
        case StepKind::Kill:
        case StepKind::Return:
            if (step.guard) {
                tail = test(tail, *step.guard);
            }
            if (step.cond) {
                tail = test(tail, *step.cond);
            }
            if (step.kind == StepKind::Exit) {
                tail->end_class = EndClass::Exit;
            } else if (step.kind == StepKind::Return) {
                tail->end_class = EndClass::Return;
            } else {
                tail->end_class = EndClass::Kill;
                tail->branch_true = next();
            }
            break;
        case StepKind::Call:
            block->end_class = EndClass::Call;
            block->function_call = function_by_entry.at(step.target);
            block->return_block = next();
            break;
        case StepKind::Indirect: {
            const JumpTable& table{tables.at(index)};
            const bool is_uniform{OpcodeOf(code[index]) == 0x958};
            const u32 reg{is_uniform ? UNIFORM_REG_BASE + code[index].Bits(24, 6)
                                     : code[index].Bits(24, 8)};
            block->end_class = EndClass::IndirectBranch;
            block->branch_reg = static_cast<IR::Reg>(reg);
            block->branch_offset = 0;
            std::set<u32> seen;
            for (const InstIndex target : table.targets) {
                if (seen.insert(target.value).second) {
                    block->indirect_branches.push_back(
                        IndirectTarget{first.at(target.value), target.ByteOffset()});
                }
            }
            break;
        }
        }
    }

    /// The general registers the function and everything it calls can write.
    [[nodiscard]] RegisterSet WrittenBy(FunctionId id, std::vector<std::optional<RegisterSet>>& memo) const {
        if (memo[id]) {
            return *memo[id];
        }
        RegisterSet written;
        const Scan& scan{scans[id]};
        for (u32 index = 0; index < code.size(); ++index) {
            if (!scan.visited[index]) {
                continue;
            }
            const auto form{Decode(code[index], InstIndex{index})};
            const Operands operands{OperandsOf(code[index], *form.Value())};
            if (!operands.described) {
                written.set();
                break;
            }
            for (u32 reg = 0; reg < Slot::NUM_R; ++reg) {
                if (operands.writes.test(Slot::R + reg)) {
                    written.set(reg);
                }
            }
        }
        for (const FunctionId callee : scan.callees) {
            written |= WrittenBy(callee, memo);
        }
        memo[id] = written;
        return written;
    }

    /// The registers that hold the function's return address after the block's instructions.
    [[nodiscard]] RegisterSet LinkHolders(const Block& block, RegisterSet holders) const {
        for (u32 index = block.begin.value; index < block.end.value; ++index) {
            const Instruction& instruction{code[index]};
            const auto form{Decode(instruction, InstIndex{index})};
            const Operands operands{OperandsOf(instruction, *form.Value())};
            if (!operands.described) {
                return RegisterSet{};
            }
            const std::optional<u32> source{CopySource(instruction)};
            const bool copies_link{source && holders.test(*source)};
            for (u32 reg = 0; reg < Slot::NUM_R; ++reg) {
                if (operands.writes.test(Slot::R + reg)) {
                    holders.reset(reg);
                }
            }
            if (copies_link) {
                holders.set(instruction.Bits(16, 8));
            }
        }
        return holders;
    }

    /// Every return must jump to the address its caller loaded: the register it names holds
    /// the link on every path from the entry.
    [[nodiscard]] std::optional<Error> CheckLinks(const CFG& cfg) const {
        std::vector<std::optional<RegisterSet>> memo(scans.size());
        for (FunctionId id = 1; id < cfg.functions.size(); ++id) {
            const Function& function{cfg.functions[id]};
            std::vector<RegisterSet> at_entry(function.blocks.size(), RegisterSet{}.set());
            std::vector<RegisterSet> at_exit(function.blocks.size(), RegisterSet{}.set());
            at_entry[0] = RegisterSet{}.set(*function.link_register);
            std::vector<u32> pending{0};
            std::vector<bool> is_pending(function.blocks.size(), false);
            std::vector<bool> is_seen(function.blocks.size(), false);
            const auto flow{[&](const Block* successor, const RegisterSet& holders) {
                if (successor == nullptr) {
                    return;
                }
                const RegisterSet merged{at_entry[successor->order] & holders};
                if (merged != at_entry[successor->order] || !is_seen[successor->order]) {
                    at_entry[successor->order] = merged;
                    if (!is_pending[successor->order]) {
                        is_pending[successor->order] = true;
                        pending.push_back(successor->order);
                    }
                }
            }};
            while (!pending.empty()) {
                const u32 order{pending.back()};
                pending.pop_back();
                is_pending[order] = false;
                is_seen[order] = true;
                const Block& block{*function.blocks[order]};
                RegisterSet holders{LinkHolders(block, at_entry[order])};
                at_exit[order] = holders;
                if (block.end_class == EndClass::Call) {
                    holders &= ~WrittenBy(block.function_call, memo);
                    flow(block.return_block, holders);
                    continue;
                }
                flow(block.branch_true, holders);
                flow(block.branch_false, holders);
                for (const IndirectTarget& target : block.indirect_branches) {
                    flow(target.block, holders);
                }
            }
            for (const Block* const block : function.blocks) {
                if (block->end_class != EndClass::Return || !is_seen[block->order]) {
                    continue;
                }
                const u32 index{block->end.value};
                if (!at_exit[block->order].test(code[index].Bits(24, 8))) {
                    return Unresolved(Reason::ReturnLinkUnproven, index,
                                      "the return register does not hold the link on every path");
                }
            }
        }
        return std::nullopt;
    }

    std::span<const Instruction> code;
    const ConstantReader& constants;
    std::deque<Scan> scans;
    std::map<u32, FunctionId> function_by_entry;
    std::map<u32, JumpTable> tables;
};

Result<CFG> BuildCFGWithReader(std::span<const Instruction> code, const ConstantReader& constants) {
    return GraphBuilder{code, constants}.Run();
}

Result<CFG> BuildCFG(std::span<const Instruction> code, std::span<const u8> constants) {
    const ConstantReader read = [constants](u32 offset) -> std::optional<u32> {
        if (size_t{offset} + 4 > constants.size()) {
            return std::nullopt;
        }
        return u32{constants[offset]} | (u32{constants[offset + 1]} << 8) |
               (u32{constants[offset + 2]} << 16) | (u32{constants[offset + 3]} << 24);
    };
    return BuildCFGWithReader(code, read);
}

std::optional<Error> CheckInvariants(const CFG& cfg) {
    const std::span<const Instruction> code{cfg.Code()};
    const auto broken{[&](u32 index, std::string message) {
        return Fail(ErrorKind::InternalError, Reason::InvariantBroken, index, code, std::move(message));
    }};
    const std::span<const Function> functions{cfg.Functions()};
    for (FunctionId id = 0; id < functions.size(); ++id) {
        const Function& function{functions[id]};
        if (function.blocks.empty() || function.blocks.front()->begin != function.entry) {
            return broken(function.entry.value, "a function does not start with its entry block");
        }
        const std::set<const Block*> members(function.blocks.begin(), function.blocks.end());
        const auto is_member{[&](const Block* block) { return block != nullptr && members.contains(block); }};
        u32 covered_until{0};
        for (u32 order = 0; order < function.blocks.size(); ++order) {
            const Block& block{*function.blocks[order]};
            const u32 at{block.begin.value};
            if (block.order != order || block.begin > block.end || block.end.value > code.size()) {
                return broken(at, "a block range or its order is wrong");
            }
            if (order != 0 && function.blocks[order - 1]->begin > block.begin) {
                return broken(at, "the blocks are not in address order");
            }
            if (block.is_virtual && block.begin != block.end) {
                return broken(at, "a virtual block holds instructions");
            }
            if (block.begin != block.end) {
                if (at < covered_until) {
                    return broken(at, "two blocks hold the same instruction");
                }
                covered_until = block.end.value;
            }
            switch (block.end_class) {
            case EndClass::Branch:
                if (!is_member(block.branch_true)) {
                    return broken(at, "a branch leaves its function");
                }
                if (block.cond != IR::Condition{true} && !is_member(block.branch_false)) {
                    return broken(at, "a conditional branch has no other way");
                }
                if (block.cond == IR::Condition{true} && block.decided_by == Block::None &&
                    block.branch_true->begin != block.end) {
                    return broken(at, "a block does not continue at its end");
                }
                if (block.branch_false != nullptr &&
                    block.branch_false->begin.value != block.end.value + 1) {
                    return broken(at, "the other way of a branch is not the next instruction");
                }
                break;
            case EndClass::IndirectBranch:
                if (block.indirect_branches.empty()) {
                    return broken(at, "a table branch has no targets");
                }
                for (const IndirectTarget& target : block.indirect_branches) {
                    if (!is_member(target.block) ||
                        target.block->begin.ByteOffset() != target.address) {
                        return broken(at, "a table target is not a block of the function");
                    }
                }
                break;
            case EndClass::Call:
                if (!is_member(block.return_block) || block.function_call >= functions.size() ||
                    block.function_call == id || block.function_call == 0) {
                    return broken(at, "a call has no callee or no return block");
                }
                break;
            case EndClass::Kill:
                if (!is_member(block.branch_true) || order + 1 >= function.blocks.size() ||
                    function.blocks[order + 1] != block.branch_true) {
                    return broken(at, "a discard is not followed by its continuation");
                }
                break;
            case EndClass::Exit:
            case EndClass::Return:
                break;
            }
        }
    }
    return std::nullopt;
}

} // namespace Shader::Ampere::Flow
