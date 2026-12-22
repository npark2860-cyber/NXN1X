// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <deque>
#include <exception>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

#include <fmt/format.h>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/flow_verify.h"
#include "shader_recompiler/frontend/ampere/structured_control_flow.h"
#include "shader_recompiler/frontend/ir/abstract_syntax_list.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"

namespace Shader::Ampere {
namespace {

using Flow::Block;
using Flow::EndClass;
using Flow::FunctionId;

/// Goto variables from here up are not variables: setting one marks that a block ran.
constexpr u32 MARKER_BASE{0x80000000};
constexpr size_t NUM_PREDICATES{IR::NUM_SSA_PREDS};
constexpr u32 NO_BLOCK{~0U};

enum class EventKind : u8 {
    Block,
    Kill,
    Exit,
    Unreachable,
    /// The step limit was reached.
    Cut,
    /// The structured form went on without running a block.
    Stuck,
};

struct Event {
    EventKind kind{};
    u32 block{NO_BLOCK};

    bool operator==(const Event&) const noexcept = default;
};

using Trace = std::vector<Event>;
using Edge = std::pair<u32, u32>;

/// The flow graph with its blocks numbered, and what leaves each of them.
struct Graph {
    explicit Graph(const Flow::CFG& cfg_) : cfg{cfg_} {
        const std::span<const Flow::Function> functions{cfg.Functions()};
        for (FunctionId function = 0; function < functions.size(); ++function) {
            for (const Block* const block : functions[function].blocks) {
                ids.emplace(block, static_cast<u32>(blocks.size()));
                blocks.push_back(block);
                owners.push_back(function);
            }
        }
        ways.resize(blocks.size());
        for (u32 id = 0; id < blocks.size(); ++id) {
            AddSuccessors(id);
        }
    }

    [[nodiscard]] u32 IdOf(const Block* block) const {
        return ids.at(block);
    }

    [[nodiscard]] u32 EntryOf(FunctionId function) const {
        return IdOf(cfg.Functions()[function].blocks.front());
    }

    const Flow::CFG& cfg;
    std::vector<const Block*> blocks;
    std::vector<FunctionId> owners;
    /// Where a run can be steered from a block. A call leads into the function and, once that
    /// returns, to the block after the call; a return leads nowhere by itself.
    std::vector<std::vector<u32>> ways;
    std::set<Edge> edges;

private:
    std::unordered_map<const Block*, u32> ids;

    void Add(u32 from, const Block* to, bool is_way = true) {
        const u32 target{IdOf(to)};
        edges.emplace(from, target);
        if (is_way) {
            ways[from].push_back(target);
        }
    }

    void AddSuccessors(u32 id) {
        const Block& block{*blocks[id]};
        switch (block.end_class) {
        case EndClass::Branch:
            if (block.cond != IR::Condition{false}) {
                Add(id, block.branch_true);
            }
            if (block.cond != IR::Condition{true}) {
                Add(id, block.branch_false);
            }
            break;
        case EndClass::IndirectBranch:
            for (const Flow::IndirectTarget& target : block.indirect_branches) {
                Add(id, target.block);
            }
            break;
        case EndClass::Call: {
            Add(id, cfg.Functions()[block.function_call].blocks.front());
            ways[id].push_back(IdOf(block.return_block));
            // Every return of the callee may come back here.
            for (u32 other = 0; other < blocks.size(); ++other) {
                if (owners[other] == block.function_call &&
                    blocks[other]->end_class == EndClass::Return) {
                    Add(other, block.return_block, false);
                }
            }
            break;
        }
        case EndClass::Kill:
            Add(id, block.branch_true);
            break;
        case EndClass::Return:
        case EndClass::Exit:
            break;
        }
    }
};

/// Answers that steer a run to one edge: which successor to take at the blocks on the way.
struct Plan {
    std::unordered_map<u32, u32> turns;
    Edge target{NO_BLOCK, NO_BLOCK};
};

/// The state both runs read their branch answers from. It changes only when a block runs, and
/// only by the number of blocks run so far, so two runs that pass the same blocks see the same.
class Machine {
public:
    Machine(const Graph& graph_, u64 seed_, Plan plan_)
        : graph{graph_}, seed{seed_}, plan{std::move(plan_)} {}

    void OnBlock(u32 id) {
        if (Edge{previous, id} == plan.target) {
            // The run is where it was sent; from here its answers are drawn again.
            plan.turns.clear();
        }
        previous = id;
        ++events;
        const u64 bits{Mix(seed + events * 0x9e3779b97f4a7c15ULL)};
        for (size_t pred = 0; pred < NUM_PREDICATES; ++pred) {
            predicates[pred] = ((bits >> pred) & 1) != 0;
        }
        const Block& block{*graph.blocks[id]};
        std::optional<u32> wanted;
        if (const auto it{plan.turns.find(id)}; it != plan.turns.end()) {
            wanted = it->second;
        }
        if (block.end_class == EndClass::Branch && wanted) {
            Steer(block, *wanted);
        }
        if (block.end_class == EndClass::IndirectBranch && !block.indirect_branches.empty()) {
            const auto& targets{block.indirect_branches};
            size_t choice{static_cast<size_t>((bits >> 20) % targets.size())};
            for (size_t index = 0; wanted && index < targets.size(); ++index) {
                if (graph.IdOf(targets[index].block) == *wanted) {
                    choice = index;
                }
            }
            registers[static_cast<u32>(block.branch_reg)] =
                targets[choice].address - static_cast<u32>(block.branch_offset);
        }
    }

    [[nodiscard]] bool Predicate(IR::Pred pred) const {
        return pred == IR::Pred::PT || predicates[static_cast<size_t>(pred)];
    }

    [[nodiscard]] u32 Register(IR::Reg reg) const {
        const auto it{registers.find(static_cast<u32>(reg))};
        return it == registers.end() ? 0 : it->second;
    }

    [[nodiscard]] bool Holds(IR::Condition condition) const {
        const auto [pred, is_negated]{condition.GetPred()};
        return Predicate(pred) != is_negated;
    }

private:
    [[nodiscard]] static u64 Mix(u64 value) noexcept {
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    void Steer(const Block& block, u32 wanted) {
        const auto [pred, is_negated]{block.cond.GetPred()};
        if (pred == IR::Pred::PT) {
            return;
        }
        const bool goes_true{block.branch_true != nullptr && graph.IdOf(block.branch_true) == wanted};
        predicates[static_cast<size_t>(pred)] = goes_true != is_negated;
    }

    const Graph& graph;
    u64 seed;
    Plan plan;
    u32 previous{NO_BLOCK};
    u64 events{};
    std::array<bool, NUM_PREDICATES> predicates{};
    std::unordered_map<u32, u32> registers;
};

/// Runs the flow graph.
class GraphWalk {
public:
    explicit GraphWalk(const Graph& graph_) : graph{graph_} {}

    /// The edges taken are added to `taken`.
    [[nodiscard]] Trace Run(Machine& machine, u32 step_limit, std::set<Edge>& taken) const {
        Trace trace;
        std::vector<u32> return_blocks;
        u32 current{graph.EntryOf(0)};
        for (u32 steps = 0;; ++steps) {
            if (steps == step_limit) {
                trace.push_back(Event{EventKind::Cut});
                return trace;
            }
            trace.push_back(Event{EventKind::Block, current});
            machine.OnBlock(current);
            const std::optional<u32> next{Leave(current, machine, return_blocks, trace)};
            if (!next) {
                return trace;
            }
            taken.emplace(current, *next);
            current = *next;
        }
    }

private:
    [[nodiscard]] std::optional<u32> Leave(u32 id, const Machine& machine,
                                           std::vector<u32>& return_blocks, Trace& trace) const {
        const Block& block{*graph.blocks[id]};
        switch (block.end_class) {
        case EndClass::Branch:
            return graph.IdOf(machine.Holds(block.cond) ? block.branch_true : block.branch_false);
        case EndClass::IndirectBranch: {
            const u32 address{machine.Register(block.branch_reg) +
                              static_cast<u32>(block.branch_offset)};
            for (const Flow::IndirectTarget& target : block.indirect_branches) {
                if (target.address == address) {
                    return graph.IdOf(target.block);
                }
            }
            trace.push_back(Event{EventKind::Unreachable});
            return std::nullopt;
        }
        case EndClass::Call:
            return_blocks.push_back(graph.IdOf(block.return_block));
            return graph.EntryOf(block.function_call);
        case EndClass::Return: {
            if (return_blocks.empty()) {
                throw LogicError("A return outside a call at instruction {}", block.end.value);
            }
            const u32 target{return_blocks.back()};
            return_blocks.pop_back();
            return target;
        }
        case EndClass::Kill:
            trace.push_back(Event{EventKind::Kill});
            return graph.IdOf(block.branch_true);
        case EndClass::Exit:
            trace.push_back(Event{EventKind::Exit});
            return std::nullopt;
        }
        throw LogicError("Unknown block end");
    }

    const Graph& graph;
};

/// The structured form of the graph, with a mark in place of each block's code, and its runs.
class StructuredWalk {
public:
    StructuredWalk(const Graph& graph_, const HostTranslateInfo& host_info, bool converge_exits)
        : graph{graph_} {
        const BlockTranslator mark{[this](IR::Block& block, const Flow::Block& code) {
            IR::IREmitter ir{block};
            ir.SetGotoVariable(MARKER_BASE + graph.IdOf(&code), ir.Imm1(true));
        }};
        syntax_list = BuildASL(inst_pool, block_pool, graph.cfg, host_info, converge_exits, mark);
        for (size_t index = 0; index < syntax_list.size(); ++index) {
            if (syntax_list[index].type == IR::AbstractSyntaxNode::Type::Block) {
                node_of_block.emplace(syntax_list[index].data.block, index);
            }
        }
    }

    [[nodiscard]] Trace Run(Machine& machine, u32 step_limit) {
        values.clear();
        goto_variables.clear();
        indirect_branch = 0;
        Trace trace;
        u32 blocks_run{};
        // Between two blocks a run passes each node a few times at most.
        const size_t idle_limit{syntax_list.size() * 4 + 64};
        size_t idle{};
        size_t node{};
        while (node < syntax_list.size()) {
            if (++idle > idle_limit) {
                trace.push_back(Event{EventKind::Stuck});
                return trace;
            }
            const IR::AbstractSyntaxNode& current{syntax_list[node]};
            using Type = IR::AbstractSyntaxNode::Type;
            switch (current.type) {
            case Type::Block:
                for (IR::Inst& inst : current.data.block->Instructions()) {
                    if (IsMarker(inst)) {
                        if (blocks_run == step_limit) {
                            trace.push_back(Event{EventKind::Cut});
                            return trace;
                        }
                        ++blocks_run;
                        idle = 0;
                        const u32 id{inst.Arg(0).U32() - MARKER_BASE};
                        trace.push_back(Event{EventKind::Block, id});
                        machine.OnBlock(id);
                        continue;
                    }
                    Execute(inst, machine, trace);
                }
                ++node;
                break;
            case Type::If:
                // A false condition goes to the merge block, which follows the EndIf.
                node = Value(current.data.if_node.cond)
                           ? node + 1
                           : node_of_block.at(current.data.if_node.merge);
                break;
            case Type::EndIf:
            case Type::Loop:
                ++node;
                break;
            case Type::Repeat:
                node = Value(current.data.repeat.cond)
                           ? node_of_block.at(current.data.repeat.loop_header)
                           : node + 1;
                break;
            case Type::Break:
                node = Value(current.data.break_node.cond)
                           ? node_of_block.at(current.data.break_node.merge)
                           : node + 1;
                break;
            case Type::Return:
                trace.push_back(Event{EventKind::Exit});
                return trace;
            case Type::Unreachable:
                trace.push_back(Event{EventKind::Unreachable});
                return trace;
            }
        }
        trace.push_back(Event{EventKind::Unreachable});
        return trace;
    }

private:
    [[nodiscard]] static bool IsMarker(const IR::Inst& inst) {
        return inst.GetOpcode() == IR::Opcode::SetGotoVariable && inst.Arg(0).U32() >= MARKER_BASE;
    }

    [[nodiscard]] u32 Value(const IR::Value& value) const {
        const IR::Value resolved{value.Resolve()};
        if (!resolved.IsImmediate()) {
            return values.at(resolved.Inst());
        }
        switch (resolved.Type()) {
        case IR::Type::U1:
            return resolved.U1() ? 1 : 0;
        case IR::Type::U32:
            return resolved.U32();
        default:
            throw LogicError("An immediate of type {} in structured flow", resolved.Type());
        }
    }

    void Execute(IR::Inst& inst, const Machine& machine, Trace& trace) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::Prologue:
        case IR::Opcode::Epilogue:
            break;
        case IR::Opcode::DemoteToHelperInvocation:
            trace.push_back(Event{EventKind::Kill});
            break;
        case IR::Opcode::Identity:
        case IR::Opcode::ConditionRef:
            values[&inst] = Value(inst.Arg(0));
            break;
        case IR::Opcode::GetRegister:
            values[&inst] = machine.Register(inst.Arg(0).Reg());
            break;
        case IR::Opcode::GetPred:
            values[&inst] = machine.Predicate(inst.Arg(0).Pred()) ? 1 : 0;
            break;
        case IR::Opcode::GetGotoVariable:
            values[&inst] = goto_variables[inst.Arg(0).U32()] ? 1 : 0;
            break;
        case IR::Opcode::SetGotoVariable:
            goto_variables[inst.Arg(0).U32()] = Value(inst.Arg(1)) != 0;
            break;
        case IR::Opcode::GetIndirectBranchVariable:
            values[&inst] = indirect_branch;
            break;
        case IR::Opcode::SetIndirectBranchVariable:
            indirect_branch = Value(inst.Arg(0));
            break;
        case IR::Opcode::LogicalNot:
            values[&inst] = Value(inst.Arg(0)) == 0 ? 1 : 0;
            break;
        case IR::Opcode::LogicalOr:
            values[&inst] = (Value(inst.Arg(0)) | Value(inst.Arg(1))) != 0 ? 1 : 0;
            break;
        case IR::Opcode::LogicalAnd:
            values[&inst] = (Value(inst.Arg(0)) & Value(inst.Arg(1))) != 0 ? 1 : 0;
            break;
        case IR::Opcode::IEqual:
            values[&inst] = Value(inst.Arg(0)) == Value(inst.Arg(1)) ? 1 : 0;
            break;
        case IR::Opcode::IAdd32:
            values[&inst] = Value(inst.Arg(0)) + Value(inst.Arg(1));
            break;
        default:
            throw LogicError("Opcode {} in structured flow", inst.GetOpcode());
        }
    }

    const Graph& graph;
    ObjectPool<IR::Inst> inst_pool{4096};
    ObjectPool<IR::Block> block_pool{64};
    IR::AbstractSyntaxList syntax_list;
    std::unordered_map<const IR::Block*, size_t> node_of_block;
    std::unordered_map<const IR::Inst*, u32> values;
    std::unordered_map<u32, bool> goto_variables;
    u32 indirect_branch{};
};

[[nodiscard]] Error Internal(std::string message) {
    return Error{ErrorKind::InternalError, Reason::InvariantBroken, Error::NoIndex, {},
                 std::move(message)};
}

/// The first place two traces part, as a refusal; nothing when they agree.
[[nodiscard]] std::optional<Error> Compare(const Graph& graph, const Trace& expected,
                                           const Trace& structured, u64 seed) {
    const size_t common{(std::min)(expected.size(), structured.size())};
    size_t at{};
    while (at < common && expected[at] == structured[at]) {
        ++at;
    }
    if (at == expected.size() && at == structured.size()) {
        return std::nullopt;
    }
    const Event wanted{at < expected.size() ? expected[at] : Event{EventKind::Cut}};
    const Event got{at < structured.size() ? structured[at] : Event{EventKind::Cut}};
    // The block the graph was at where they part.
    u32 index{Error::NoIndex};
    for (size_t back = (std::min)(at + 1, expected.size()); back-- > 0;) {
        if (expected[back].kind == EventKind::Block) {
            index = graph.blocks[expected[back].block]->begin.value;
            break;
        }
    }
    const bool is_order{wanted.kind == EventKind::Block || got.kind == EventKind::Block ||
                        wanted.kind == EventKind::Kill || got.kind == EventKind::Kill ||
                        got.kind == EventKind::Stuck};
    const Reason reason{got.kind == EventKind::Unreachable ? Reason::FlowUnreachableReached
                        : is_order                         ? Reason::FlowOrderDiffers
                                                           : Reason::FlowEndDiffers};
    const std::span<const Instruction> code{graph.cfg.Code()};
    return Error{ErrorKind::FlowMismatch, reason, index,
                 index < code.size() ? code[index] : Instruction{},
                 fmt::format("seed {}, event {}: the graph gives {}:{}, the structured form {}:{}",
                             seed, at, static_cast<u32>(wanted.kind), wanted.block,
                             static_cast<u32>(got.kind), got.block)};
}

/// For each block, the block before it on a shortest way from the entry.
[[nodiscard]] std::vector<u32> ShortestWays(const Graph& graph) {
    std::vector<u32> before(graph.blocks.size(), NO_BLOCK);
    std::vector<bool> is_seen(graph.blocks.size(), false);
    std::deque<u32> pending{graph.EntryOf(0)};
    is_seen[pending.front()] = true;
    while (!pending.empty()) {
        const u32 id{pending.front()};
        pending.pop_front();
        for (const u32 next : graph.ways[id]) {
            if (!is_seen[next]) {
                is_seen[next] = true;
                before[next] = id;
                pending.push_back(next);
            }
        }
    }
    return before;
}

/// Adds the turns that lead to `to` from `from`, which is on the shortest way to it.
void AddTurns(Plan& plan, const std::vector<u32>& before, u32 from, u32 to) {
    for (u32 id = to; id != from && before[id] != NO_BLOCK; id = before[id]) {
        plan.turns.emplace(before[id], id);
    }
}

/// Answers that lead from the entry to `edge`.
[[nodiscard]] Plan PlanTowards(const Graph& graph, const std::vector<u32>& before, Edge edge) {
    Plan plan;
    plan.target = edge;
    plan.turns.emplace(edge.first, edge.second);
    const u32 entry{graph.EntryOf(0)};
    if (graph.blocks[edge.first]->end_class != EndClass::Return) {
        AddTurns(plan, before, entry, edge.first);
        return plan;
    }
    // A return takes this edge only when its function was called from the block before the
    // edge's end: go to that call, then through the function to the return.
    const FunctionId callee{graph.owners[edge.first]};
    AddTurns(plan, before, graph.EntryOf(callee), edge.first);
    for (u32 id = 0; id < graph.blocks.size(); ++id) {
        const Block& block{*graph.blocks[id]};
        if (block.end_class == EndClass::Call && block.function_call == callee &&
            graph.IdOf(block.return_block) == edge.second) {
            AddTurns(plan, before, entry, id);
            break;
        }
    }
    return plan;
}

} // Anonymous namespace

Result<FlowReport> VerifyFlow(const Flow::CFG& cfg, const HostTranslateInfo& host_info,
                              bool converge_exits, const FlowVerifyOptions& options) {
    const Graph graph{cfg};
    HostTranslateInfo structure_info{host_info};
    structure_info.needs_demote_reorder = false;
    std::optional<StructuredWalk> structured;
    try {
        structured.emplace(graph, structure_info, converge_exits);
    } catch (const std::exception& exception) {
        return Error{ErrorKind::UnresolvedControlFlow, Reason::StructurizationFailed,
                     Error::NoIndex, {}, exception.what()};
    }
    const GraphWalk expected{graph};
    FlowReport report;
    report.edges = static_cast<u32>(graph.edges.size());
    std::set<Edge> taken;
    const auto walk{[&](u64 seed, const Plan& plan) -> std::optional<Error> {
        Machine graph_machine{graph, seed, plan};
        Machine structured_machine{graph, seed, plan};
        const Trace wanted{expected.Run(graph_machine, options.step_limit, taken)};
        const Trace got{structured->Run(structured_machine, options.step_limit)};
        ++report.walks;
        report.cut_walks += wanted.back().kind == EventKind::Cut ? 1U : 0U;
        return Compare(graph, wanted, got, seed);
    }};
    try {
        for (u32 seed = 1; seed <= options.random_walks; ++seed) {
            if (auto error{walk(seed, Plan{})}) {
                return std::move(*error);
            }
        }
        const std::vector<u32> before{ShortestWays(graph)};
        u32 directed{};
        for (const Edge& edge : graph.edges) {
            if (directed == options.directed_walks) {
                break;
            }
            if (taken.contains(edge)) {
                continue;
            }
            ++directed;
            if (auto error{walk(0x1000 + directed, PlanTowards(graph, before, edge))}) {
                return std::move(*error);
            }
        }
    } catch (const std::exception& exception) {
        return Internal(exception.what());
    }
    for (const Edge& edge : graph.edges) {
        if (!taken.contains(edge)) {
            report.untaken_edges.emplace_back(graph.blocks[edge.first]->begin.value,
                                              graph.blocks[edge.second]->begin.value);
        }
    }
    return report;
}

} // namespace Shader::Ampere
