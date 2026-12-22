// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ampere/semantics_analysis.h"

namespace Shader::Ampere {
namespace {

using Flow::Block;
using Flow::EndClass;
using Flow::FunctionId;

/// Scoreboard barriers 0-5 can be waited for; a seventh number is kept so that a result behind
/// it is never taken as arrived.
constexpr size_t NUM_SCOREBOARDS{7};
constexpr size_t NUM_WAITABLE{6};
constexpr size_t NUM_WARP_BARRIERS{16};

constexpr u32 OPCODE_BSYNC{0x941};
constexpr u32 OPCODE_DEPBAR{0x91a};
constexpr u32 OPCODE_R2UR{0x3c2};
constexpr u32 OPCODE_MEMBAR{0x992};
constexpr u32 OPCODE_ERRBAR{0x9ab};
constexpr u32 OPCODE_LDGSTS{0xfae};
constexpr u32 OPCODE_LDGDEPBAR{0x9af};
constexpr u32 OPCODE_SULD{0x998};
constexpr u32 OPCODE_SULD_BOUND{0xb97};
/// The scheduling fields in the last word of an instruction.
constexpr u32 SCHEDULING_BITS{0x3ffffe00};

/// Everything the passes ask about one instruction, decoded once.
struct Decoded {
    Effects effects;
    Operands operands;
    ControlFields fields{};
    Guard guard{};
    u32 opcode{};
};

using FindingSet = std::set<std::pair<u32, Reason>>;

constexpr u8 ClassBit(MemoryClass memory) noexcept {
    return static_cast<u8>(1U << static_cast<u32>(memory));
}

/// Memory one lane can write and another read.
constexpr bool IsSharedClass(MemoryClass memory) noexcept {
    return memory == MemoryClass::Shared || memory == MemoryClass::Global ||
           memory == MemoryClass::Image;
}

/// Memory where a store and a load in flight can meet inside one lane.
constexpr bool CanAlias(MemoryClass memory) noexcept {
    return memory == MemoryClass::Local || IsSharedClass(memory);
}

/// Texture instructions and image loads: the operations whose results the compiler takes to
/// arrive in the order of issue.
bool IsQueued(const Decoded& decoded) noexcept {
    return decoded.effects.memory == MemoryClass::Texture || decoded.opcode == OPCODE_SULD ||
           decoded.opcode == OPCODE_SULD_BOUND;
}

/// TEX, TLD and TLD4, each with a bound, uniform or register handle. These are
/// the texture operations checked against the sm_87 compiler's counted waits.
/// In particular, IsQueued also includes image loads and texture queries.
bool HasOrderedTextureResult(u32 opcode) noexcept {
    switch (opcode) {
    case 0xb60: // TEX
    case 0xf60:
    case 0x361:
    case 0xb66: // TLD
    case 0xf66:
    case 0x367:
    case 0xb63: // TLD4
    case 0xf63:
    case 0x364:
        return true;
    default:
        return false;
    }
}

bool IsLaneOperation(const Decoded& decoded) noexcept {
    return decoded.effects.lane_crossing && decoded.opcode != OPCODE_R2UR;
}

u32 PredSlot(IR::Pred pred) noexcept {
    const u32 number{static_cast<u32>(pred)};
    const u32 first_uniform{static_cast<u32>(IR::Pred::UP0)};
    return number >= first_uniform ? Slot::UP + (number - first_uniform) : Slot::P + number;
}

SlotSet UniformBank() {
    SlotSet bank;
    for (u32 slot = 0; slot < Slot::COUNT; ++slot) {
        if (Slot::IsUniform(slot)) {
            bank.set(slot);
        }
    }
    return bank;
}

/// A set of the program's barrier users, by their number in the list of users.
class UserSet {
public:
    UserSet() = default;
    explicit UserSet(size_t count) : words((count + 63) / 64) {}

    void Set(size_t user) noexcept {
        words[user / 64] |= u64{1} << (user % 64);
    }
    void Reset(size_t user) noexcept {
        words[user / 64] &= ~(u64{1} << (user % 64));
    }
    [[nodiscard]] bool Test(size_t user) const noexcept {
        return ((words[user / 64] >> (user % 64)) & 1) != 0;
    }
    [[nodiscard]] bool Any() const noexcept {
        return std::ranges::any_of(words, [](u64 word) { return word != 0; });
    }
    /// Adds the other set. Returns whether anything was new.
    bool Add(const UserSet& other) noexcept {
        bool has_grown{};
        for (size_t word = 0; word < words.size(); ++word) {
            has_grown = has_grown || (other.words[word] & ~words[word]) != 0;
            words[word] |= other.words[word];
        }
        return has_grown;
    }
    void Remove(const UserSet& other) noexcept {
        for (size_t word = 0; word < words.size(); ++word) {
            words[word] &= ~other.words[word];
        }
    }
    /// Keeps the users that are in one of the two sets.
    void KeepEither(const UserSet& first, const UserSet& second) noexcept {
        for (size_t word = 0; word < words.size(); ++word) {
            words[word] &= first.words[word] | second.words[word];
        }
    }
    template <typename Function>
    void ForEach(Function&& function) const {
        for (size_t word = 0; word < words.size(); ++word) {
            for (u64 rest = words[word]; rest != 0; rest &= rest - 1) {
                function(word * 64 + static_cast<size_t>(std::countr_zero(rest)));
            }
        }
    }

private:
    std::vector<u64> words;
};

struct ScoreboardTally {
    u32 delayed_results{};
    u32 held_sources{};
    /// Writes to a source a read barrier still holds, by what the source is.
    u32 overwritten_guards{};
    u32 overwritten_uniform{};
    u32 overwritten_general{};
    /// Those of the general ones whose writer delivers its own result behind a barrier.
    u32 overwritten_by_delayed{};
    u32 guards_behind_own_wait{};
    u32 operands_released_by_result{};
    u32 counted_waits{};
    u32 counted_queued_results{};
    u32 counted_other_results{};
    u32 queued_without_barrier{};
};

struct ScoreboardResult {
    FindingSet findings;
    /// The first user each finding met.
    std::map<std::pair<u32, Reason>, u32> causes;
    ScoreboardTally tally;
};

/// Decides whether each instruction's result may be written when the instruction is issued.
/// Along every path of the program it follows which results may not have arrived yet and which
/// operands a read barrier may still hold. A read or a write that meets one of them is a finding.
class Scoreboard {
public:
    Scoreboard(const Flow::CFG& cfg_, std::span<const Decoded> decoded_, ScoreboardRules rules_)
        : cfg{cfg_}, decoded{decoded_}, code{cfg_.Code()}, rules{rules_}, user_of(code.size(), NO_USER) {
        for (u32 index = 0; index < code.size(); ++index) {
            const Decoded& current{decoded[index]};
            if (!cfg.IsReachable(InstIndex{index}) || current.guard.IsNever()) {
                continue;
            }
            const bool is_late{IsQueued(current) && current.operands.writes.any()};
            if (current.fields.HasWriteBarrier() || current.fields.HasReadBarrier() || is_late) {
                user_of[index] = static_cast<u32>(users.size());
                users.push_back(UserAt(index));
            }
        }
        for (size_t barrier = 0; barrier < NUM_SCOREBOARDS; ++barrier) {
            behind_result[barrier] = UserSet{users.size()};
            behind_operands[barrier] = UserSet{users.size()};
        }
        for (size_t user = 0; user < users.size(); ++user) {
            if (users[user].write_barrier != ControlFields::NoBarrier) {
                behind_result[users[user].write_barrier].Set(user);
                ++tally.delayed_results;
            } else if (users[user].is_queued) {
                ++tally.queued_without_barrier;
            }
            if (users[user].read_barrier != ControlFields::NoBarrier) {
                behind_operands[users[user].read_barrier].Set(user);
                ++tally.held_sources;
            }
            if (users[user].guard_slot) {
                guard_slots.set(*users[user].guard_slot);
            }
        }
        for (const Flow::Function& function : cfg.Functions()) {
            const bool has_return{std::ranges::any_of(function.blocks, [](const Block* block) {
                return block->end_class == EndClass::Return;
            })};
            returns.push_back(has_return);
        }
    }

    /// Repeat the strict analysis with only the local texture wait proof. In
    /// particular, CheckWrites still checks all WAW and WAR dependencies.
    [[nodiscard]] bool VerifyTextureWaits() {
        verify_texture_waits = true;
        return Run().findings.empty();
    }

    [[nodiscard]] ScoreboardResult Run() {
        for (u32 index = 0; index < code.size(); ++index) {
            if (cfg.IsReachable(InstIndex{index}) && !decoded[index].operands.described) {
                findings.emplace(index, Reason::OperandsNotDescribed);
            }
        }
        Enter(cfg.Functions()[0].blocks.front(), Empty());
        while (!pending.empty()) {
            const Block* const block{pending.back()};
            pending.pop_back();
            is_pending.erase(block);
            Process(*block);
        }
        is_reporting = true;
        for (const auto& [block, state] : entry_states) {
            Process(*block);
        }
        return ScoreboardResult{std::move(findings), std::move(causes), tally};
    }

private:
    static constexpr u32 NO_USER{~0U};
    /// Above every count a wait can name.
    static constexpr u8 MAX_FOLLOWERS{127};

    /// One instruction that names a write or a read barrier, or whose result arrives late
    /// without one.
    struct BarrierUser {
        u32 index{};
        SlotSet writes;
        /// The operands a read barrier holds; the guard is kept apart.
        SlotSet operands;
        std::optional<u32> guard_slot;
        bool is_guard_negated{};
        u8 write_barrier{ControlFields::NoBarrier};
        u8 read_barrier{ControlFields::NoBarrier};
        u8 loads{};
        u8 stores{};
        bool is_queued{};
    };

    struct State {
        bool is_reached{};
        /// Users whose result may not have arrived, and users whose operands may not be read yet.
        UserSet results;
        UserSet operands;
        /// Of those, the ones whose guard predicate has been written since they were issued.
        UserSet stale;
        /// For a queued result in flight and each barrier, the least number of queued results
        /// issued behind that barrier since, itself included.
        std::vector<u8> followers;
    };

    [[nodiscard]] BarrierUser UserAt(u32 index) const {
        const Decoded& current{decoded[index]};
        BarrierUser user;
        user.index = index;
        user.guard_slot = GuardSlot(code[index]);
        user.is_guard_negated = current.guard.negated;
        user.write_barrier = current.fields.write_barrier;
        user.read_barrier = current.fields.read_barrier;
        user.is_queued = IsQueued(current) && current.operands.writes.any();
        if (current.fields.HasWriteBarrier() || user.is_queued) {
            user.writes = current.operands.writes;
            if (CanAlias(current.effects.memory)) {
                const u8 bit{ClassBit(current.effects.memory)};
                user.loads = current.effects.access != MemoryAccess::Store ? bit : u8{0};
                user.stores = current.effects.access != MemoryAccess::Load ? bit : u8{0};
            }
        }
        if (current.fields.HasReadBarrier()) {
            user.operands = current.operands.reads;
            if (user.guard_slot) {
                user.operands.reset(*user.guard_slot);
            }
        }
        return user;
    }

    [[nodiscard]] State Empty() const {
        State state;
        state.is_reached = true;
        state.results = UserSet{users.size()};
        state.operands = UserSet{users.size()};
        state.stale = UserSet{users.size()};
        state.followers.assign(users.size() * NUM_SCOREBOARDS, u8{0});
        return state;
    }

    void Report(u32 index, Reason reason) {
        if (is_reporting) {
            findings.emplace(index, reason);
        }
    }

    /// A finding at `index` against what `user` left in flight.
    void Report(u32 index, Reason reason, size_t user) {
        if (is_reporting) {
            findings.emplace(index, reason);
            causes.try_emplace({index, reason}, users[user].index);
        }
    }

    void Enter(const Block* block, const State& state) {
        if (is_reporting || block == nullptr) {
            return;
        }
        State& known{entry_states[block]};
        bool has_changed{};
        if (!known.is_reached) {
            known = state;
            has_changed = true;
        } else {
            state.results.ForEach([&](size_t user) {
                if (!users[user].is_queued) {
                    return;
                }
                const bool is_new{!known.results.Test(user)};
                for (size_t slot = user * NUM_SCOREBOARDS; slot < (user + 1) * NUM_SCOREBOARDS; ++slot) {
                    if (is_new || state.followers[slot] < known.followers[slot]) {
                        has_changed = has_changed || known.followers[slot] != state.followers[slot];
                        known.followers[slot] = state.followers[slot];
                    }
                }
            });
            has_changed = known.results.Add(state.results) || has_changed;
            has_changed = known.operands.Add(state.operands) || has_changed;
            has_changed = known.stale.Add(state.stale) || has_changed;
        }
        if (has_changed && is_pending.insert(block).second) {
            pending.push_back(block);
        }
    }

    void Process(const Block& block) {
        State state{entry_states.at(&block)};
        block_begin = block.begin.value;
        for (u32 index = block.begin.value; index < block.end.value; ++index) {
            Issue(index, state);
        }
        Leave(block, state);
    }

    /// An instruction that runs: its waits, what it reads and writes, and what it leaves in flight.
    void Issue(u32 index, State& state) {
        const Decoded& current{decoded[index]};
        if (current.guard.IsNever()) {
            return;
        }
        ApplyWaits(index, state);
        CheckReads(index, state, current.operands.reads);
        CheckWrites(index, state, current.operands.writes);
        CheckMemory(index, state, current.effects);
        Produce(index, state);
        MarkStale(state, current.operands.writes);
    }

    /// The instruction a block's end tests or carries out.
    [[nodiscard]] static u32 ControlOf(const Block& block) noexcept {
        if (block.decided_by != Block::None) {
            return block.decided_by;
        }
        return block.is_virtual ? block.begin.value : Block::None;
    }

    /// A transfer that runs: its waits and what it reads.
    void IssueControl(u32 control, State& state) {
        ApplyWaits(control, state);
        CheckReads(control, state, decoded[control].operands.reads);
    }

    void Leave(const Block& block, State& state) {
        const u32 control{ControlOf(block)};
        if (control == Block::None) {
            Enter(block.branch_true, state);
            return;
        }
        const std::optional<u32> guard_slot{GuardSlot(code[control])};
        const bool is_transfer{decoded[control].effects.control != Control::None};
        if (!block.is_virtual && guard_slot) {
            // The first block of a guarded instruction reads the guard.
            CountGuardBehindOwnWait(control, state, *guard_slot);
            if (rules.waits_before_guard) {
                ApplyWaits(control, state);
            }
            if (rules.counts_guarded_users) {
                Age(control, state);
            }
            SlotSet guard;
            guard.set(*guard_slot);
            CheckReads(control, state, guard);
        }
        if (is_transfer && (block.is_virtual || !guard_slot)) {
            IssueControl(control, state);
        }
        switch (block.end_class) {
        case EndClass::Branch: {
            // A guarded branch without a second condition runs on the edge its guard lets through.
            const bool runs_when_taken{is_transfer && guard_slot && !block.is_virtual &&
                                       block.branch_true != nullptr && !block.branch_true->is_virtual};
            LeaveBranch(block, state, runs_when_taken ? control : Block::None);
            break;
        }
        case EndClass::Exit:
            // What is in flight when the thread ends is never read.
            break;
        case EndClass::Kill:
            Enter(block.branch_true, state);
            break;
        case EndClass::Call:
            Cross(control, state);
            Enter(cfg.Functions()[block.function_call].blocks.front(), state);
            if (returns[block.function_call]) {
                Enter(block.return_block, state);
            }
            break;
        case EndClass::Return:
            Cross(control, state);
            break;
        case EndClass::IndirectBranch:
            Cross(control, state);
            for (const Flow::IndirectTarget& target : block.indirect_branches) {
                Enter(target.block, state);
            }
            break;
        }
    }

    void LeaveBranch(const Block& block, State& state, u32 runs_when_taken) {
        if (block.cond == IR::Condition{true}) {
            Enter(block.branch_true, state);
            return;
        }
        const auto [pred, is_negated]{block.cond.GetPred()};
        const u32 slot{PredSlot(pred)};
        State taken{state};
        Refine(taken, slot, is_negated);
        if (runs_when_taken != Block::None) {
            IssueControl(runs_when_taken, taken);
        }
        Enter(block.branch_true, taken);
        Refine(state, slot, !is_negated);
        Enter(block.branch_false, state);
    }

    /// The predicate at `slot` is known to read true (or false, when negated) here: a user that
    /// ran under the opposite guard, with the predicate untouched since, has not run.
    void Refine(State& state, u32 slot, bool is_negated) const {
        if (!guard_slots.test(slot)) {
            return;
        }
        UserSet excluded{users.size()};
        const auto visit{[&](size_t user) {
            const BarrierUser& entry{users[user]};
            if (entry.guard_slot == slot && entry.is_guard_negated != is_negated && !state.stale.Test(user)) {
                excluded.Set(user);
            }
        }};
        state.results.ForEach(visit);
        state.operands.ForEach(visit);
        state.results.Remove(excluded);
        state.operands.Remove(excluded);
    }

    /// Calls, returns and table branches: nothing may be in flight across them.
    void Cross(u32 index, State& state) {
        if (state.results.Any() || state.operands.Any()) {
            Report(index, Reason::ScoreboardAcrossControlFlow);
        }
        state = Empty();
    }

    void ApplyWaits(u32 index, State& state) {
        Wait(index, state, decoded[index].fields.wait_mask);
        if (decoded[index].opcode == OPCODE_DEPBAR) {
            WaitDepbar(index, state);
        }
    }

    void Wait(u32 index, State& state, u32 mask) {
        if (mask == 0) {
            return;
        }
        for (size_t barrier = 0; barrier < NUM_WAITABLE; ++barrier) {
            if (((mask >> barrier) & 1) == 0) {
                continue;
            }
            if (is_reporting) {
                state.operands.ForEach([&](size_t user) {
                    const BarrierUser& entry{users[user]};
                    const bool by_result_only{entry.write_barrier == barrier &&
                                              ((mask >> entry.read_barrier) & 1) == 0};
                    tally.operands_released_by_result += by_result_only ? 1U : 0U;
                });
            }
            Release(index, state, barrier);
        }
        state.stale.KeepEither(state.results, state.operands);
    }

    /// Every user of the barrier is done.
    void Release(u32 index, State& state, size_t barrier) const {
        // A full wait may also prove an earlier, untagged texture result.
        // Check the pending requests before clearing the barrier's own users.
        if (verify_texture_waits && tally.queued_without_barrier != 0 && barrier < NUM_WAITABLE &&
            decoded[index].guard.IsAlways()) {
            ReleaseTexturePrefix(index, state, barrier, 0);
        }
        // A result that has arrived was computed from operands that have been read.
        state.results.Remove(behind_result[barrier]);
        state.operands.Remove(behind_result[barrier]);
        state.operands.Remove(behind_operands[barrier]);
        if (rules.counts_in_order) {
            ReleaseFollowed(state, barrier, 1);
        }
    }

    /// Queued results arrive in the order of issue: one with `needed` or more queued results
    /// behind the barrier since its issue, when at most `needed` - 1 users of the barrier are
    /// left, has arrived.
    void ReleaseFollowed(State& state, size_t barrier, u32 needed) const {
        UserSet arrived{users.size()};
        state.results.ForEach([&](size_t user) {
            if (users[user].is_queued && state.followers[user * NUM_SCOREBOARDS + barrier] >= needed) {
                arrived.Set(user);
            }
        });
        state.results.Remove(arrived);
        state.operands.Remove(arrived);
    }

    /// A wait permits the newest 'count' tagged results to be outstanding.
    /// Walk back over unconditional issues on this path. If an older result
    /// were still pending, all its younger siblings on the same pipeline would
    /// also be pending, contradicting the count (NVIDIA US9612836B2, Fig. 5).
    void ReleaseTexturePrefix(u32 index, State& state, size_t barrier, u32 count) const {
        u32 opcode{};
        bool younger_completed{};
        for (u32 pc = index; pc > block_begin;) {
            const u32 user{user_of[--pc]};
            if (user == NO_USER || !state.results.Test(user)) {
                continue;
            }
            // Untagged instructions never contribute to the count. They can only
            // follow a proof that a younger tagged result has already arrived.
            const u32 slot{users[user].write_barrier};
            if (slot != barrier && !(slot == ControlFields::NoBarrier && younger_completed)) {
                continue;
            }
            const Decoded& issue{decoded[pc]};
            if (!issue.guard.IsAlways() || !users[user].is_queued ||
                !HasOrderedTextureResult(issue.opcode) || (opcode != 0 && opcode != issue.opcode)) {
                break;
            }
            opcode = issue.opcode;
            if (count != 0) {
                --count;
                continue;
            }
            younger_completed = true;
            state.results.Reset(user);
            state.operands.Reset(user);
        }
        state.stale.KeepEither(state.results, state.operands);
    }

    /// DEPBAR.LE SBn, count, {list} waits for the barriers of the list (32-37) in full and until
    /// at most `count` (38-43) users of barrier n (44-46) are left. The table admits no other form.
    void WaitDepbar(u32 index, State& state) {
        const Instruction& instruction{code[index]};
        Wait(index, state, instruction.Bits(32, 6));
        const u32 barrier{instruction.Bits(44, 3)};
        const u32 count{instruction.Bits(38, 6)};
        if (barrier >= NUM_SCOREBOARDS) {
            return;
        }
        if (count == 0) {
            Release(index, state, barrier);
            state.stale.KeepEither(state.results, state.operands);
            return;
        }
        // Which of the users are left the count does not say.
        if (is_reporting) {
            ++tally.counted_waits;
            state.results.ForEach([&](size_t user) {
                if (users[user].write_barrier == barrier) {
                    tally.counted_queued_results += users[user].is_queued ? 1U : 0U;
                    tally.counted_other_results += users[user].is_queued ? 0U : 1U;
                }
            });
        }
        if (rules.counts_in_order) {
            ReleaseFollowed(state, barrier, count + 1 + rules.count_slack);
            state.stale.KeepEither(state.results, state.operands);
        } else if (verify_texture_waits && barrier < NUM_WAITABLE && decoded[index].guard.IsAlways()) {
            ReleaseTexturePrefix(index, state, barrier, count);
        }
    }

    void CheckReads(u32 index, const State& state, const SlotSet& reads) {
        state.results.ForEach([&](size_t user) {
            if ((users[user].writes & reads).any()) {
                Report(index, Reason::ScoreboardReadBeforeArrival, user);
            }
        });
    }

    void CheckWrites(u32 index, const State& state, const SlotSet& writes) {
        if (writes.none()) {
            return;
        }
        // A queued result is written after everything queued before it has read and written.
        const bool is_queued_writer{rules.counts_in_order && user_of[index] != NO_USER && users[user_of[index]].is_queued};
        state.results.ForEach([&](size_t user) {
            const bool is_in_order{is_queued_writer && users[user].is_queued};
            if (!is_in_order && (users[user].writes & writes).any()) {
                Report(index, Reason::ScoreboardDoubleWrite, user);
            }
        });
        state.operands.ForEach([&](size_t user) {
            const BarrierUser& entry{users[user]};
            if (is_queued_writer && entry.is_queued) {
                return;
            }
            const SlotSet held{entry.operands & writes};
            const bool hits_guard{entry.guard_slot && writes.test(*entry.guard_slot)};
            const bool hits_uniform{(held & uniform_bank).any()};
            const bool hits_general{(held & ~uniform_bank).any()};
            if (is_reporting) {
                tally.overwritten_guards += hits_guard ? 1U : 0U;
                tally.overwritten_uniform += hits_uniform ? 1U : 0U;
                tally.overwritten_general += hits_general ? 1U : 0U;
                tally.overwritten_by_delayed += hits_general && decoded[index].fields.HasWriteBarrier() ? 1U : 0U;
            }
            const bool is_hazard{hits_general || (hits_uniform && !rules.reads_uniform_at_issue) ||
                                 (hits_guard && !rules.reads_guard_at_issue)};
            if (is_hazard) {
                Report(index, Reason::ScoreboardOverwrittenSource, user);
            }
        });
    }

    /// A load issued early reads what a store in flight has not written yet, and the reverse.
    void CheckMemory(u32 index, const State& state, const Effects& effects) {
        if (!CanAlias(effects.memory) || effects.access == MemoryAccess::None) {
            return;
        }
        const u8 bit{ClassBit(effects.memory)};
        state.results.ForEach([&](size_t user) {
            const BarrierUser& entry{users[user]};
            const u8 others{effects.access == MemoryAccess::Load ? entry.stores
                                                                 : static_cast<u8>(entry.loads | entry.stores)};
            if ((others & bit) != 0) {
                Report(index, Reason::ScoreboardSideEffect, user);
            }
        });
    }

    void Produce(u32 index, State& state) {
        const u32 user{user_of[index]};
        if (user == NO_USER) {
            return;
        }
        const BarrierUser& entry{users[user]};
        // An earlier run of the same instruction that is still in flight keeps what is known of
        // its guard.
        if (!state.results.Test(user) && !state.operands.Test(user)) {
            state.stale.Reset(user);
        }
        if (!entry.guard_slot || !rules.counts_guarded_users) {
            Age(index, state);
        }
        if (entry.write_barrier != ControlFields::NoBarrier || entry.is_queued) {
            state.results.Set(user);
        }
        if (entry.is_queued) {
            for (size_t barrier = 0; barrier < NUM_SCOREBOARDS; ++barrier) {
                state.followers[user * NUM_SCOREBOARDS + barrier] = barrier == entry.write_barrier ? u8{1} : u8{0};
            }
        }
        if (entry.read_barrier != ControlFields::NoBarrier) {
            state.operands.Set(user);
        }
    }

    /// A queued result takes its place behind its barrier: the older ones have one more after them.
    void Age(u32 index, State& state) const {
        const u32 user{user_of[index]};
        if (user == NO_USER || !users[user].is_queued || users[user].write_barrier == ControlFields::NoBarrier) {
            return;
        }
        state.results.ForEach([&](size_t other) {
            u8& count{state.followers[other * NUM_SCOREBOARDS + users[user].write_barrier]};
            if (users[other].is_queued && count < MAX_FOLLOWERS) {
                ++count;
            }
        });
    }

    /// A predicate written again no longer says whether an instruction it guarded has run.
    void MarkStale(State& state, const SlotSet& writes) const {
        if ((writes & guard_slots).none()) {
            return;
        }
        const auto visit{[&](size_t user) {
            if (users[user].guard_slot && writes.test(*users[user].guard_slot)) {
                state.stale.Set(user);
            }
        }};
        state.results.ForEach(visit);
        state.operands.ForEach(visit);
    }

    /// Counts a guarded instruction whose guard is a result behind a barrier its own mask waits for.
    void CountGuardBehindOwnWait(u32 control, const State& state, u32 guard_slot) {
        if (!is_reporting) {
            return;
        }
        const u32 mask{decoded[control].fields.wait_mask};
        bool is_behind{};
        state.results.ForEach([&](size_t user) {
            const BarrierUser& entry{users[user]};
            is_behind = is_behind || (entry.writes.test(guard_slot) && ((mask >> entry.write_barrier) & 1) != 0);
        });
        tally.guards_behind_own_wait += is_behind ? 1U : 0U;
    }

    const Flow::CFG& cfg;
    std::span<const Decoded> decoded;
    std::span<const Instruction> code;
    ScoreboardRules rules;
    bool verify_texture_waits{};
    u32 block_begin{};
    SlotSet uniform_bank{UniformBank()};
    std::vector<BarrierUser> users;
    std::vector<u32> user_of;
    std::array<UserSet, NUM_SCOREBOARDS> behind_result;
    std::array<UserSet, NUM_SCOREBOARDS> behind_operands;
    /// Every predicate some user runs under.
    SlotSet guard_slots;
    /// Whether each function has a return.
    std::vector<bool> returns;
    std::unordered_map<const Block*, State> entry_states;
    std::vector<const Block*> pending;
    std::unordered_set<const Block*> is_pending;
    bool is_reporting{};
    FindingSet findings;
    std::map<std::pair<u32, Reason>, u32> causes;
    ScoreboardTally tally;
};

/// Decides whether the lanes of a warp may run one after the other. It follows, along every
/// path, whether the lanes that entered together are still together, which registers hold one
/// value in all of them, and where each reconvergence barrier brings them back.
///
/// A uniform register is one for the warp, so a lane may only read what it wrote itself. Without
/// an inferred rule that is proven only for a write all lanes make together. The inferred rule:
/// lanes that run an instruction together run on together, and no other lane runs, until some of
/// them part or wait. Under it a write the running lanes make alike is theirs until such a point.
class WarpAnalysis {
public:
    WarpAnalysis(const Flow::CFG& cfg_, std::span<const Decoded> decoded_, bool has_derivatives_)
        : cfg{cfg_}, decoded{decoded_}, code{cfg_.Code()}, has_derivatives{has_derivatives_},
          uniform_bank{UniformBank()} {
        const std::span<const Flow::Function> functions{cfg.Functions()};
        for (FunctionId id = 0; id < functions.size(); ++id) {
            for (const Block* const block : functions[id].blocks) {
                owner.emplace(block, id);
            }
        }
    }

    void Run(FindingSet& out, FindingSet& out_inferred, SemanticsCensus& census_,
             std::vector<UniformRefusal>& refused) {
        findings = &out;
        inferred = &out_inferred;
        census = &census_;
        uniform_refusals = &refused;
        ScanProgram(census_);
        size_t known_broken{};
        u64 known_regions{};
        do {
            known_broken = broken_targets.size();
            known_regions = regions_version;
            Solve();
        } while (broken_targets.size() != known_broken || regions_version != known_regions);
        is_solving = false;
        for (const auto& [block, state] : entry_states) {
            if (state.is_reached) {
                Process(*block);
            }
        }
    }

private:
    using ValueNames = std::array<u64, Slot::COUNT - Slot::UR>;
    static constexpr u64 NO_NAME{0};
    /// In a region: written while lanes are apart with values that do not share one name.
    static constexpr u64 MANY_NAMES{~u64{0}};

    struct Token {
        enum class Kind : u8 { Unset, Target, Conflict };

        Kind kind{Kind::Unset};
        /// Where the lanes meet again.
        u32 target{};
        /// Whether the lanes were already apart when the barrier was set.
        bool was_diverged{};

        bool operator==(const Token&) const noexcept = default;
    };

    struct State {
        bool is_reached{};
        /// Lanes that entered the program together may be at different instructions.
        bool is_diverged{};
        /// Some lanes may have left the program.
        bool is_partly_exited{};
        /// Registers and predicates that hold the same value in every lane.
        SlotSet uniform;
        /// Under the inferred rule: general registers and predicates the lanes running together
        /// wrote alike since they last parted or waited.
        SlotSet alike;
        /// Under the inferred rule: uniform registers and predicates that hold what the running
        /// lanes wrote themselves.
        SlotSet own;
        /// Those of `own` that some path carried past a conditional transfer.
        SlotSet carried;
        /// Those of `own` the running lanes wrote while apart from others: what the others
        /// find when these lanes part, wait or leave.
        SlotSet left_behind;
        /// Uniform slots no longer in `own`, by where they were lost: on the taken side of a
        /// transfer that parts lanes, on the other side, or at a wait.
        SlotSet lost_taken;
        SlotSet lost_untaken;
        SlotSet lost_waiting;
        /// For each uniform register and predicate, a name for the value it holds when that
        /// value follows from the constants of the program alone. Zero when it is not known to.
        ValueNames names{};
        std::array<Token, NUM_WARP_BARRIERS> tokens{};

        bool operator==(const State&) const noexcept = default;
    };

    [[nodiscard]] static State Join(const State& lhs, const State& rhs) {
        if (!lhs.is_reached) {
            return rhs;
        }
        if (!rhs.is_reached) {
            return lhs;
        }
        State joined{lhs};
        joined.is_diverged = lhs.is_diverged || rhs.is_diverged;
        joined.is_partly_exited = lhs.is_partly_exited || rhs.is_partly_exited;
        joined.uniform = lhs.uniform & rhs.uniform;
        joined.alike = lhs.alike & rhs.alike;
        joined.own = lhs.own & rhs.own;
        joined.carried = lhs.carried | rhs.carried;
        joined.left_behind = lhs.left_behind | rhs.left_behind;
        joined.lost_taken = lhs.lost_taken | rhs.lost_taken;
        joined.lost_untaken = lhs.lost_untaken | rhs.lost_untaken;
        joined.lost_waiting = lhs.lost_waiting | rhs.lost_waiting;
        for (size_t slot = 0; slot < joined.names.size(); ++slot) {
            if (lhs.names[slot] != rhs.names[slot]) {
                joined.names[slot] = NO_NAME;
            }
        }
        for (size_t barrier = 0; barrier < NUM_WARP_BARRIERS; ++barrier) {
            const Token& left{lhs.tokens[barrier]};
            const Token& right{rhs.tokens[barrier]};
            if (left.kind == Token::Kind::Target && right.kind == Token::Kind::Target &&
                left.target == right.target) {
                joined.tokens[barrier].was_diverged = left.was_diverged || right.was_diverged;
            } else if (left != right) {
                joined.tokens[barrier] = Token{Token::Kind::Conflict, 0, true};
            }
        }
        return joined;
    }

    void Report(u32 index, Reason reason) {
        if (!is_solving) {
            findings->emplace(index, reason);
        }
    }

    [[nodiscard]] u32 BarrierTarget(u32 index) const {
        const Instruction& instruction{code[index]};
        const u64 raw{instruction.words[1] | (u64{instruction.words[2] & 0x3ffff} << 32)};
        const s64 relative{static_cast<s64>(raw << 14) >> 14};
        return static_cast<u32>(s64{index} + 1 + relative / 16);
    }

    /// Counts what the program holds and checks what does not depend on the path.
    void ScanProgram(SemanticsCensus& census) {
        std::optional<u32> first_warp_sync;
        u8 read_classes{};
        for (u32 index = 0; index < code.size(); ++index) {
            const Decoded& current{decoded[index]};
            if (!cfg.IsReachable(InstIndex{index}) || current.guard.IsNever()) {
                continue;
            }
            if (current.effects.sync == Sync::Bssy) {
                ++census.reconvergence_scopes;
                CheckBarrierTarget(index);
            }
            if (current.effects.sync == Sync::WarpSync) {
                ++census.warp_syncs;
                if (!first_warp_sync) {
                    first_warp_sync = index;
                }
            }
            census.lane_operations += IsLaneOperation(current) ? 1U : 0U;
            census.uniform_writes += (current.operands.writes & uniform_bank).any() ? 1U : 0U;
            census.implicit_derivatives +=
                has_derivatives && current.effects.implicit_derivative ? 1U : 0U;
            if (IsSharedClass(current.effects.memory)) {
                if (current.effects.access != MemoryAccess::Load) {
                    ++census.shared_memory_writes;
                    written_classes = static_cast<u8>(written_classes | ClassBit(current.effects.memory));
                }
                if (current.effects.access != MemoryAccess::Store) {
                    read_classes = static_cast<u8>(read_classes | ClassBit(current.effects.memory));
                }
            }
            CheckMemoryOrdering(index, current);
        }
        talking_classes = static_cast<u8>(written_classes & read_classes);
        // What WARPSYNC does to the lanes and to memory is not known: it stays out of every
        // program in which lanes talk to each other.
        if (first_warp_sync && (census.lane_operations != 0 || talking_classes != 0)) {
            findings->emplace(*first_warp_sync, Reason::ReconvergenceWarpSync);
        }
    }

    /// BSSY Bn, T must name the instruction after a BSYNC Bn: only then does a lane that falls
    /// through the BSYNC go on where the barrier says.
    void CheckBarrierTarget(u32 index) {
        const u32 target{BarrierTarget(index)};
        const bool holds{target >= 1 && target <= code.size() &&
                         OpcodeOf(code[target - 1]) == OPCODE_BSYNC &&
                         GuardOf(code[target - 1]).IsAlways() &&
                         code[target - 1].Bits(16, 4) == code[index].Bits(16, 4)};
        if (!holds) {
            findings->emplace(index, Reason::ReconvergenceBarrierTarget);
        }
    }

    /// Barriers on memory whose scope or effect no source has confirmed, and copies that
    /// complete later than they are issued.
    void CheckMemoryOrdering(u32 index, const Decoded& current) {
        const Instruction& instruction{code[index]};
        switch (current.opcode) {
        case OPCODE_MEMBAR: {
            const u32 scope{instruction.Bits(76, 3)};
            const bool is_known{scope == 0 || scope == 2 || scope == 3 || scope == 5};
            if (!is_known || instruction.words[1] != 0 || instruction.words[2] != (scope << 12)) {
                findings->emplace(index, Reason::MemoryBarrierForm);
            }
            break;
        }
        case OPCODE_ERRBAR:
            findings->emplace(index, Reason::MemoryBarrierForm);
            break;
        case OPCODE_LDGSTS:
        case OPCODE_LDGDEPBAR:
            findings->emplace(index, Reason::AsyncCopyUntracked);
            break;
        default:
            break;
        }
    }

    void Solve() {
        is_solving = true;
        entry_states.clear();
        exit_states.assign(cfg.Functions().size(), State{});
        call_sites.assign(cfg.Functions().size(), {});
        State start;
        start.is_reached = true;
        start.uniform = uniform_bank;
        start.own = uniform_bank;
        leaving = NO_STRETCH;
        Enter(cfg.Functions()[0].blocks.front(), start);
        while (!pending.empty()) {
            const Block* const block{pending.back()};
            pending.pop_back();
            is_pending.erase(block);
            Process(*block);
        }
    }

    /// The stretch of a block up to the point inside it where the lanes come back together,
    /// and the stretch from there. Stretches that lanes may run while apart from each other
    /// are joined into one region.
    [[nodiscard]] u32 Head(const Block* block) {
        const auto [it, is_new]{stretch_of.try_emplace(block, static_cast<u32>(region_of.size()))};
        if (is_new) {
            region_of.push_back(it->second);
            region_of.push_back(it->second + 1);
            written_apart.resize(region_of.size());
            names_apart.resize(region_of.size());
        }
        return it->second;
    }

    [[nodiscard]] u32 Tail(const Block* block) {
        return Head(block) + 1;
    }

    [[nodiscard]] u32 RegionOf(u32 stretch) {
        while (region_of[stretch] != stretch) {
            region_of[stretch] = region_of[region_of[stretch]];
            stretch = region_of[stretch];
        }
        return stretch;
    }

    void JoinRegions(u32 lhs, u32 rhs) {
        const u32 kept{RegionOf(lhs)};
        const u32 gone{RegionOf(rhs)};
        if (kept == gone) {
            return;
        }
        region_of[gone] = kept;
        written_apart[kept] |= written_apart[gone];
        for (size_t slot = 0; slot < names_apart[kept].size(); ++slot) {
            NameApart(kept, slot, names_apart[gone][slot]);
        }
        ++regions_version;
    }

    /// One more value written to a uniform slot in a region while lanes are apart.
    void NameApart(u32 region, size_t slot, u64 name) {
        u64& known{names_apart[region][slot]};
        const u64 merged{known == NO_NAME ? name : (known == name ? known : MANY_NAMES)};
        if (merged != known) {
            known = merged;
            ++regions_version;
        }
    }

    /// A name for what an instruction writes to a uniform slot: the instruction without its
    /// scheduling fields and the names of what it reads. Nothing when a general register, a
    /// predicate of the lanes or memory the program can change goes into the value.
    [[nodiscard]] u64 NameOfValue(u32 index, const State& state, bool is_alike_value) const {
        const Decoded& current{decoded[index]};
        const bool is_constant_source{current.effects.access == MemoryAccess::None ||
                                      current.effects.memory == MemoryClass::Constant};
        if (!is_alike_value || !is_constant_source || (current.operands.reads & ~uniform_bank).any()) {
            return NO_NAME;
        }
        const Instruction& instruction{code[index]};
        u64 name{0x9e3779b97f4a7c15ULL};
        const auto mix{[&name](u64 value) {
            name ^= value + 0x9e3779b97f4a7c15ULL + (name << 6) + (name >> 2);
        }};
        mix(instruction.words[0]);
        mix(instruction.words[1]);
        mix(instruction.words[2]);
        mix(instruction.words[3] & ~SCHEDULING_BITS);
        for (u32 slot = Slot::UR; slot < Slot::COUNT; ++slot) {
            if (!current.operands.reads.test(slot)) {
                continue;
            }
            if (state.names[slot - Slot::UR] == NO_NAME) {
                return NO_NAME;
            }
            mix(state.names[slot - Slot::UR]);
        }
        return name == NO_NAME || name == MANY_NAMES ? 1 : name;
    }

    void Enter(const Block* block, const State& state) {
        if (!is_solving || block == nullptr) {
            return;
        }
        if (state.is_diverged && leaving != NO_STRETCH) {
            JoinRegions(leaving, Head(block));
        }
        State& known{entry_states[block]};
        const State joined{Join(known, state)};
        if (joined == known) {
            return;
        }
        known = joined;
        if (is_pending.insert(block).second) {
            pending.push_back(block);
        }
    }

    [[nodiscard]] static bool IsUniformCondition(const State& state, IR::Condition condition) {
        const IR::Pred pred{condition.GetPred().first};
        return pred == IR::Pred::PT || state.uniform.test(PredSlot(pred));
    }

    /// Whether the lanes running together all go the same way.
    [[nodiscard]] static bool IsAlikeCondition(const State& state, IR::Condition condition) {
        const IR::Pred pred{condition.GetPred().first};
        return pred == IR::Pred::PT || (state.uniform | state.alike).test(PredSlot(pred));
    }

    /// Some of the running lanes go elsewhere or wait: other lanes may run before these go on,
    /// and write what is written in this region while lanes are apart.
    void Part(State& state) {
        state.alike.reset();
        LeaveBehind(state);
        const SlotSet held{state.own};
        const u32 region{RegionOf(here)};
        for (u32 slot = Slot::UR; slot < Slot::COUNT; ++slot) {
            // Every lane that writes it here writes the value these lanes hold.
            const u64 name{names_apart[region][slot - Slot::UR]};
            const bool is_rewritten_alike{name != NO_NAME && name != MANY_NAMES &&
                                          name == state.names[slot - Slot::UR]};
            if (written_apart[region].test(slot) && !is_rewritten_alike) {
                state.own.reset(slot);
            }
        }
        state.carried &= state.own;
        state.left_behind &= state.own;
        state.lost_waiting |= held & ~state.own;
    }

    /// The other lanes of the region may now read what these lanes wrote.
    void LeaveBehind(const State& state) {
        const u32 region{RegionOf(here)};
        for (u32 slot = Slot::UR; slot < Slot::COUNT; ++slot) {
            if (state.left_behind.test(slot)) {
                const u64 name{state.names[slot - Slot::UR]};
                NameApart(region, slot, name == NO_NAME ? MANY_NAMES : name);
            }
        }
    }

    /// A lane reads a uniform register for the value it wrote itself.
    void CheckOwnReads(u32 index, const State& state, const SlotSet& reads) {
        if (is_solving) {
            return;
        }
        const SlotSet shared{reads & uniform_bank & written_anywhere_apart};
        if ((shared & ~state.own).any()) {
            inferred->emplace(index, Reason::UniformReadAcrossParting);
        }
        const SlotSet lost{shared & ~state.own};
        census->uniform_reads_across_parting += static_cast<u32>(lost.count());
        census->uniform_reads_lost_taken += static_cast<u32>((lost & state.lost_taken & ~state.lost_untaken & ~state.lost_waiting).count());
        census->uniform_reads_lost_untaken += static_cast<u32>((lost & state.lost_untaken & ~state.lost_taken & ~state.lost_waiting).count());
        census->uniform_reads_lost_waiting += static_cast<u32>((lost & state.lost_waiting & ~state.lost_taken & ~state.lost_untaken).count());
        if (state.is_diverged) {
            census->uniform_reads_in_run += static_cast<u32>((shared & state.own).count());
            census->uniform_reads_past_transfer += static_cast<u32>((shared & state.own & state.carried).count());
        }
    }

    /// The instruction a block's end tests or carries out.
    [[nodiscard]] static u32 ControlOf(const Block& block) noexcept {
        if (block.decided_by != Block::None) {
            return block.decided_by;
        }
        return block.is_virtual ? block.begin.value : Block::None;
    }

    void Process(const Block& block) {
        State state{entry_states.at(&block)};
        here = Head(&block);
        for (u32 index = block.begin.value; index < block.end.value; ++index) {
            const bool was_apart{state.is_diverged};
            Transfer(index, state);
            if (was_apart && !state.is_diverged) {
                here = Tail(&block);
            }
        }
        if (here == Head(&block)) {
            JoinRegions(Head(&block), Tail(&block));
        }
        here = Tail(&block);
        leaving = here;
        switch (block.end_class) {
        case EndClass::Branch:
            ProcessBranch(block, state);
            break;
        case EndClass::IndirectBranch: {
            const u32 reg{static_cast<u32>(block.branch_reg)};
            const u32 slot{reg >= Flow::UNIFORM_REG_BASE ? Slot::UR + (reg - Flow::UNIFORM_REG_BASE)
                                                         : Slot::R + reg};
            CheckOwnReads(block.begin.value, state, SlotSet{}.set(slot));
            if (!(state.uniform | state.alike).test(slot)) {
                Part(state);
            }
            state.is_diverged = state.is_diverged || !state.uniform.test(slot);
            for (const Flow::IndirectTarget& target : block.indirect_branches) {
                Enter(target.block, state);
            }
            break;
        }
        case EndClass::Call: {
            const FunctionId callee{block.function_call};
            if (is_solving) {
                call_sites[callee].insert(&block);
            }
            Enter(cfg.Functions()[callee].blocks.front(), state);
            if (exit_states[callee].is_reached) {
                Enter(block.return_block, exit_states[callee]);
            }
            break;
        }
        case EndClass::Return: {
            if (!is_solving) {
                break;
            }
            const FunctionId function{owner.at(&block)};
            const State joined{Join(exit_states[function], state)};
            if (joined != exit_states[function]) {
                exit_states[function] = joined;
                for (const Block* const call : call_sites[function]) {
                    Enter(call->return_block, joined);
                }
            }
            break;
        }
        case EndClass::Kill:
            // A discarded lane keeps running as a helper: the lanes stay together.
            Enter(block.branch_true, state);
            break;
        case EndClass::Exit:
            LeaveBehind(state);
            break;
        }
    }

    void ProcessBranch(const Block& block, State state) {
        if (block.cond == IR::Condition{true}) {
            Enter(block.branch_true, state);
            return;
        }
        const u32 control{ControlOf(block)};
        const Control kind{control == Block::None ? Control::Branch : decoded[control].effects.control};
        if (kind == Control::None) {
            // A guarded instruction masks lanes without sending them elsewhere.
            Transfer(control, state);
            Enter(block.branch_false, state);
            return;
        }
        if (control != Block::None) {
            CheckOwnReads(control, state, decoded[control].operands.reads);
        }
        const bool parts{!IsAlikeCondition(state, block.cond) && kind != Control::Exit && kind != Control::Kill};
        const SlotSet held{state.own};
        if (parts) {
            Part(state);
            state.lost_waiting &= ~(held & ~state.own);
        } else {
            state.carried = state.own;
        }
        State taken{state};
        State other{state};
        taken.lost_taken |= held & ~state.own;
        other.lost_untaken |= held & ~state.own;
        if (!IsUniformCondition(state, block.cond)) {
            if (kind == Control::Exit) {
                other.is_partly_exited = true;
            } else if (kind != Control::Kill) {
                taken.is_diverged = true;
                other.is_diverged = true;
            }
        }
        Enter(block.branch_true, taken);
        Enter(block.branch_false, other);
    }

    /// Whether the value an instruction produces can differ between lanes whose inputs agree.
    [[nodiscard]] bool IsVarying(const Decoded& current) const noexcept {
        const Effects& effects{current.effects};
        if (IsSharedClass(effects.memory) && effects.access == MemoryAccess::Load) {
            // Memory the program never writes reads the same for every lane.
            return (written_classes & ClassBit(effects.memory)) != 0;
        }
        if (effects.memory == MemoryClass::Texture) {
            return effects.implicit_derivative || (written_classes & ClassBit(MemoryClass::Image)) != 0;
        }
        return effects.varying_result;
    }

    void TransferBarrier(u32 index, State& state, const Decoded& current, bool is_masked) {
        const u32 barrier{code[index].Bits(16, 4)};
        switch (current.effects.sync) {
        case Sync::Bssy:
            if (is_masked) {
                Report(index, Reason::ReconvergenceTokenUntracked);
                state.tokens[barrier] = Token{Token::Kind::Conflict, 0, true};
            } else {
                state.tokens[barrier] = Token{Token::Kind::Target, BarrierTarget(index), state.is_diverged};
            }
            break;
        case Sync::Bsync: {
            if (state.is_diverged || is_masked) {
                // The lanes that arrive wait for the others.
                Part(state);
            }
            const Token token{state.tokens[barrier]};
            if (!is_masked && token.kind == Token::Kind::Target && token.target == index + 1) {
                // The lanes the barrier took are back, but for those a BREAK let go.
                state.is_diverged = token.was_diverged || broken_targets.contains(token.target);
            } else {
                Report(index, Reason::ReconvergenceTokenUntracked);
                state.is_diverged = true;
            }
            state.tokens[barrier] = Token{};
            break;
        }
        case Sync::Break: {
            const Token token{state.tokens[barrier]};
            if (token.kind == Token::Kind::Target) {
                broken_targets.insert(token.target);
            } else {
                Report(index, Reason::ReconvergenceTokenUntracked);
            }
            break;
        }
        case Sync::Bmov:
            Report(index, Reason::ReconvergenceTokenUntracked);
            state.tokens.fill(Token{Token::Kind::Conflict, 0, true});
            Part(state);
            break;
        case Sync::WarpSync:
        case Sync::Yield:
            Part(state);
            break;
        case Sync::None:
            break;
        }
    }

    void Transfer(u32 index, State& state) {
        const Decoded& current{decoded[index]};
        if (current.guard.IsNever()) {
            return;
        }
        const std::optional<u32> guard_slot{GuardSlot(code[index])};
        const bool is_masked{guard_slot && !state.uniform.test(*guard_slot)};
        const bool is_together{!state.is_diverged && !is_masked};
        TransferBarrier(index, state, current, is_masked);
        const bool is_lane_operation{IsLaneOperation(current)};
        if (is_lane_operation && !is_together) {
            Report(index, Reason::ReconvergenceLaneCrossing);
        } else if (is_lane_operation && state.is_partly_exited) {
            Report(index, Reason::ReconvergenceExitBeforeBarrier);
        }
        if (has_derivatives && current.effects.implicit_derivative && !is_together) {
            Report(index, Reason::ReconvergenceDerivative);
        }
        const bool talks{current.effects.access != MemoryAccess::None &&
                         (talking_classes & ClassBit(current.effects.memory)) != 0};
        if (talks && !is_together) {
            Report(index, Reason::ReconvergenceMemory);
            if (!is_solving) {
                const bool is_load{current.effects.access == MemoryAccess::Load};
                u32& under_guard{is_load ? census->memory_loads_under_guard : census->memory_writes_under_guard};
                ++(state.is_diverged ? census->memory_apart_by_branch : under_guard);
            }
        }
        if (!current.operands.described) {
            state.uniform &= uniform_bank;
            state.alike.reset();
            state.own.reset();
            state.names.fill(NO_NAME);
            return;
        }
        CheckOwnReads(index, state, current.operands.reads);
        // A lane operation reads every lane: its result does not need uniform inputs.
        const bool has_uniform_inputs{is_lane_operation ||
                                      (current.operands.reads & ~state.uniform).none()};
        const bool is_uniform_value{is_together && has_uniform_inputs && !IsVarying(current)};
        // The same for the lanes that run the instruction together, whichever they are.
        const SlotSet same{state.uniform | state.alike};
        const bool is_alike_masked{guard_slot && !same.test(*guard_slot)};
        const bool has_alike_inputs{is_lane_operation ? is_together : (current.operands.reads & ~same).none()};
        const bool is_alike_value{!is_alike_masked && has_alike_inputs && !IsVarying(current)};
        const SlotSet uniform_writes{current.operands.writes & uniform_bank};
        const u64 name{uniform_writes.any() ? NameOfValue(index, state, is_alike_value) : NO_NAME};
        for (u32 slot = Slot::UR; slot < Slot::COUNT; ++slot) {
            if (!uniform_writes.test(slot)) {
                continue;
            }
            // Two slots written by one instruction hold different halves.
            state.names[slot - Slot::UR] = name == NO_NAME ? NO_NAME : name * 31 + slot;
        }
        if (state.is_diverged) {
            state.left_behind |= uniform_writes;
        } else {
            state.left_behind &= ~uniform_writes;
        }
        if (state.is_diverged && (uniform_writes & ~written_apart[RegionOf(here)]).any()) {
            written_apart[RegionOf(here)] |= uniform_writes;
            written_anywhere_apart |= uniform_writes;
            ++regions_version;
        }
        if (uniform_writes.any() && !is_uniform_value) {
            Report(index, Reason::UniformWriteNotUniform);
            if (!is_solving && !is_alike_value) {
                inferred->emplace(index, Reason::UniformWriteNotUniform);
            }
            if (!is_solving) {
                uniform_refusals->push_back(UniformRefusal{
                    .index = index,
                    .is_diverged = state.is_diverged,
                    .is_masked = is_masked,
                    .is_varying = IsVarying(current),
                    .inputs = is_lane_operation ? SlotSet{} : current.operands.reads & ~state.uniform,
                    .stays = !is_alike_value,
                });
            }
        }
        // What the lanes then read is what they wrote, proven one value or not: the write
        // carries that finding.
        state.carried &= ~uniform_writes;
        state.own |= uniform_writes;
        state.lost_taken &= ~uniform_writes;
        state.lost_untaken &= ~uniform_writes;
        state.lost_waiting &= ~uniform_writes;
        const SlotSet general_writes{current.operands.writes & ~uniform_bank};
        if (is_uniform_value) {
            state.uniform |= general_writes;
        } else {
            state.uniform &= ~general_writes;
        }
        if (is_alike_value) {
            state.alike |= general_writes;
        } else {
            state.alike &= ~general_writes;
        }
    }

    const Flow::CFG& cfg;
    std::span<const Decoded> decoded;
    std::span<const Instruction> code;
    bool has_derivatives;
    SlotSet uniform_bank;
    FindingSet* findings{};
    /// The uniform register findings under the inferred rule.
    FindingSet* inferred{};
    SemanticsCensus* census{};
    std::vector<UniformRefusal>* uniform_refusals{};
    bool is_solving{};
    static constexpr u32 NO_STRETCH{~0U};
    /// The two stretches of each block, the region each stretch belongs to, and the uniform
    /// registers and predicates written in each region while the lanes may be apart.
    std::unordered_map<const Block*, u32> stretch_of;
    std::vector<u32> region_of;
    std::vector<SlotSet> written_apart;
    std::vector<ValueNames> names_apart;
    SlotSet written_anywhere_apart;
    u64 regions_version{};
    /// The stretch being processed, and the one the block being left ends in.
    u32 here{NO_STRETCH};
    u32 leaving{NO_STRETCH};
    /// Shared memory classes the program writes, and those it both writes and reads.
    u8 written_classes{};
    u8 talking_classes{};
    /// Reconvergence points some lane may have been released from by a BREAK.
    std::set<u32> broken_targets;
    std::unordered_map<const Block*, FunctionId> owner;
    std::unordered_map<const Block*, State> entry_states;
    std::vector<State> exit_states;
    std::vector<std::set<const Block*>> call_sites;
    std::vector<const Block*> pending;
    std::unordered_set<const Block*> is_pending;
};

/// Uniform registers may be used as temporaries by the lanes executing one
/// straight-line block (NVIDIA US10866806B2). Do not infer that a value belongs
/// to the same lanes across a branch, a wait for other lanes, or a later visit.
bool LocalUniformTemporaries(const Flow::CFG& cfg, std::span<const Decoded> decoded,
                             const SemanticsReport& report) {
    if (cfg.Functions().size() != 1 || report.uniform_refusals.empty()) {
        return false;
    }
    SlotSet temporaries;
    for (const UniformRefusal& write : report.uniform_refusals) {
        const Decoded& instruction{decoded[write.index]};
        if (!write.is_diverged || write.is_masked || write.is_varying || write.stays ||
            !instruction.guard.IsAlways()) {
            return false;
        }
        // Only the forms seen inside divergent sm_87 texture handle computations.
        switch (instruction.opcode) {
        case 0xab9: // ULDC
        case 0x292: // ULOP3
        case 0x899: // USHF
        case OPCODE_R2UR:
            break;
        default:
            return false;
        }
        temporaries |= instruction.operands.writes;
    }
    temporaries &= UniformBank();
    if (temporaries.none() || (temporaries >> Slot::UP).any()) {
        return false;
    }

    // A register can have an earlier warp-wide lifetime. No back edge may
    // reach its uses. A virtual block tests a second branch condition at
    // the same PC, so inspect its outgoing edge instead of treating it as a loop.
    u32 first_branch{Block::None};
    u32 first_revisited{Block::None};
    const auto& blocks{cfg.Functions().front().blocks};
    for (const Block* block : blocks) {
        if (block->end_class == EndClass::Call || block->end_class == EndClass::Return ||
            block->end_class == EndClass::IndirectBranch) {
            return false;
        }
        const u32 control{block->is_virtual ? block->begin.value : block->decided_by};
        if (control != Block::None && decoded[control].effects.control == Control::Branch) {
            first_branch = std::min(first_branch, control);
            const Block* target{block->branch_true};
            if (target && !target->is_virtual && target->begin.value <= control) {
                first_revisited = std::min(first_revisited, target->begin.value);
            }
        }
    }
    if (first_branch == Block::None) {
        return false;
    }
    for (const Block* block : blocks) {
        SlotSet local;
        for (u32 index = block->begin.value; index < block->end.value; ++index) {
            const Decoded& instruction{decoded[index]};
            const Effects& effects{instruction.effects};
            if (effects.sync == Sync::Break || effects.sync == Sync::Bmov ||
                effects.sync == Sync::WarpSync || effects.sync == Sync::Yield) {
                return false;
            }
            if (effects.sync != Sync::None || effects.memory_barrier || IsLaneOperation(instruction)) {
                local.reset();
            }
            const Operands& operands{instruction.operands};
            if (index >= first_revisited && ((operands.reads | operands.writes) & temporaries).any()) {
                return false;
            }
            if (index > first_branch && (operands.reads & temporaries & ~local).any()) {
                return false;
            }
            if (instruction.guard.IsAlways()) {
                local |= operands.writes & temporaries;
            } else {
                local &= ~operands.writes;
            }
        }
        if (block->decided_by != Block::None && block->decided_by >= first_branch &&
            (decoded[block->decided_by].operands.reads & temporaries).any()) {
            return false;
        }
    }
    return true;
}

/// One forward branch skips a straight-line shared-memory initializer. Both
/// paths meet at BSYNC, then all threads execute BAR.SYNC 0 before any load.
/// BSYNC alone does not make one thread's stores visible to another thread.
bool SharedInitialization(const Flow::CFG& cfg, std::span<const Decoded> decoded,
                          const SemanticsReport& report) {
    if (cfg.Functions().size() != 1 || report.census.reconvergence_scopes != 1) {
        return false;
    }
    const auto& blocks{cfg.Functions().front().blocks};
    const Block& entry{*blocks.front()};
    const Block* const join{entry.branch_true};
    const Block* const stores{entry.branch_false};
    if (entry.end_class != EndClass::Branch || entry.decided_by == Block::None ||
        decoded[entry.decided_by].effects.control != Control::Branch || !join || !stores ||
        stores->begin.value != entry.decided_by + 1 || stores->end.value != join->begin.value ||
        stores->end_class != EndClass::Branch || stores->decided_by != Block::None ||
        stores->branch_true != join || stores->branch_false != nullptr) {
        return false;
    }
    const u32 sync{join->begin.value};
    const u32 barrier{sync + 1};
    if (barrier >= join->end.value || decoded[sync].effects.sync != Sync::Bsync ||
        !decoded[sync].guard.IsAlways() || decoded[barrier].opcode != 0xb1d ||
        !decoded[barrier].guard.IsAlways()) {
        return false;
    }
    const Instruction& bar{cfg.Code()[barrier]};
    if (bar.words[0] != 0x7b1d || bar.words[1] != 0 || bar.words[2] != 0 ||
        (bar.words[3] & ~SCHEDULING_BITS) != 0) {
        return false;
    }
    for (const Block* block : blocks) {
        if (block->end_class == EndClass::Call || block->end_class == EndClass::Return ||
            block->end_class == EndClass::IndirectBranch) {
            return false;
        }
        if (block != &entry && block != stores) {
            for (const Block* next : {block->branch_true, block->branch_false}) {
                if (next && next->begin.value <= barrier) {
                    return false;
                }
            }
        }
    }
    for (const Finding& finding : report.findings) {
        if (finding.reason == Reason::ReconvergenceMemory &&
            (finding.index < stores->begin.value || finding.index >= sync ||
             decoded[finding.index].effects.memory != MemoryClass::Shared)) {
            return false;
        }
    }
    for (u32 index = 0; index < decoded.size(); ++index) {
        const Decoded& instruction{decoded[index]};
        if (instruction.effects.memory != MemoryClass::Shared) {
            continue;
        }
        if (index < barrier) {
            if (index < stores->begin.value || index >= sync || !instruction.guard.IsAlways() ||
                instruction.effects.access != MemoryAccess::Store) {
                return false;
            }
        } else if (instruction.effects.access != MemoryAccess::Load) {
            return false;
        }
    }
    return true;
}

void VerifyDependencies(const Flow::CFG& cfg, std::span<const Decoded> decoded, bool is_compute,
                        SemanticsReport& report) {
    bool waits{};
    bool uniforms{};
    bool shared{};
    for (const Finding& finding : report.findings) {
        switch (finding.reason) {
        case Reason::ScoreboardInferredRule:
            waits = true;
            break;
        case Reason::UniformInferredRule:
            uniforms = true;
            break;
        case Reason::ReconvergenceMemory:
            shared = true;
            break;
        default:
            return;
        }
    }
    if ((uniforms && !LocalUniformTemporaries(cfg, decoded, report)) ||
        (shared && (!is_compute || !SharedInitialization(cfg, decoded, report))) ||
        (waits && !Scoreboard{cfg, decoded, ScoreboardRules{}}.VerifyTextureWaits())) {
        return;
    }
    report.verified_texture_waits = waits;
    report.verified_uniform_temporaries = uniforms;
    report.verified_shared_initialization = shared;
}

std::vector<Decoded> DecodeReachable(const Flow::CFG& cfg) {
    const std::span<const Instruction> code{cfg.Code()};
    std::vector<Decoded> decoded(code.size());
    for (u32 index = 0; index < code.size(); ++index) {
        if (!cfg.IsReachable(InstIndex{index})) {
            continue;
        }
        const Instruction& instruction{code[index]};
        Decoded& entry{decoded[index]};
        entry.effects = EffectsOf(instruction);
        entry.fields = ControlFieldsOf(instruction);
        entry.guard = GuardOf(instruction);
        entry.opcode = OpcodeOf(instruction);
        if (const auto form{Decode(instruction, InstIndex{index})}) {
            entry.operands = OperandsOf(instruction, *form.Value());
        }
    }
    return decoded;
}

std::vector<Finding> InProgramOrder(const FindingSet& set) {
    std::vector<Finding> ordered;
    ordered.reserve(set.size());
    for (const auto& [index, reason] : set) {
        ordered.push_back(Finding{reason, index});
    }
    return ordered;
}

} // Anonymous namespace

std::optional<Error> SemanticsReport::Refusal(const Flow::CFG& cfg) const {
    if (findings.empty()) {
        return std::nullopt;
    }
    const Finding& first{findings.front()};
    const std::span<const Instruction> code{cfg.Code()};
    return Error{ErrorKind::SensitiveSemantics, first.reason, first.index,
                 first.index < code.size() ? code[first.index] : Instruction{}, {}};
}

namespace {

void CopyTally(SemanticsCensus& census, const ScoreboardTally& tally) {
    census.delayed_results = tally.delayed_results;
    census.held_sources = tally.held_sources;
    census.overwritten_guards = tally.overwritten_guards;
    census.overwritten_uniform = tally.overwritten_uniform;
    census.overwritten_general = tally.overwritten_general;
    census.overwritten_by_delayed = tally.overwritten_by_delayed;
    census.guards_behind_own_wait = tally.guards_behind_own_wait;
    census.operands_released_by_result = tally.operands_released_by_result;
    census.counted_waits = tally.counted_waits;
    census.counted_queued_results = tally.counted_queued_results;
    census.queued_without_barrier = tally.queued_without_barrier;
    census.counted_other_results = tally.counted_other_results;
}

} // Anonymous namespace

ScoreboardReport AnalyzeScoreboard(const Flow::CFG& cfg, const ScoreboardRules& rules) {
    const std::vector<Decoded> decoded{DecodeReachable(cfg)};
    const ScoreboardResult result{Scoreboard{cfg, decoded, rules}.Run()};
    ScoreboardReport report;
    report.findings = InProgramOrder(result.findings);
    for (const auto& [place, user] : result.causes) {
        report.causes.push_back(FindingCause{Finding{place.second, place.first}, user});
    }
    CopyTally(report.census, result.tally);
    return report;
}

SemanticsReport AnalyzeSemantics(const Flow::CFG& cfg, bool has_derivatives, bool is_compute) {
    const std::vector<Decoded> decoded{DecodeReachable(cfg)};
    SemanticsReport report;
    const ScoreboardResult strict{Scoreboard{cfg, decoded, ScoreboardRules{}}.Run()};
    const ScoreboardResult inferred{Scoreboard{cfg, decoded, INFERRED_RULES}.Run()};
    // A finding that only the inferred rules stand against is named for what it rests on.
    FindingSet verdict;
    for (const auto& [index, reason] : strict.findings) {
        const bool stays{inferred.findings.contains({index, reason})};
        verdict.emplace(index, stays ? reason : Reason::ScoreboardInferredRule);
    }
    FindingSet uniform;
    WarpAnalysis{cfg, decoded, has_derivatives}.Run(verdict, uniform, report.census, report.uniform_refusals);
    for (const auto& [index, reason] : FindingSet{verdict}) {
        if (reason == Reason::UniformWriteNotUniform && !uniform.contains({index, reason})) {
            verdict.erase({index, reason});
            verdict.emplace(index, Reason::UniformInferredRule);
        }
    }
    // A read the inferred rule does not cover stands with or without the rule.
    for (const auto& [index, reason] : uniform) {
        verdict.emplace(index, reason);
    }
    report.findings = InProgramOrder(verdict);
    VerifyDependencies(cfg, decoded, is_compute && !has_derivatives, report);
    report.inferred_uniform = InProgramOrder(uniform);
    report.inferred_scoreboard = InProgramOrder(inferred.findings);
    CopyTally(report.census, inferred.tally);
    return report;
}

} // namespace Shader::Ampere
