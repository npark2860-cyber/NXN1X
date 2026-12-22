// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Lane operations: VOTE, VOTEU, SHFL, MATCH, REDUX and FSWZADD. The semantics analysis translates
// a program holding them only when the lanes that run one run it together, so the IR's subgroup
// operations see the lanes the hardware sees. A form the existing path takes computes what its
// words compute through the Maxwell translator (vote.cpp, warp_shuffle.cpp,
// floating_point_swizzled_add.cpp). Where a field sits was read back from nvdisasm.

#include <optional>

#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

constexpr u32 WARP_SIZE = 32;
/// The clamp of a shuffle that may read any lane of the warp.
constexpr u32 LAST_LANE = 31;
/// The shuffle operand that Maxwell's translator turns into a quad operation in a fragment
/// program: segments of four lanes, clamp 3.
constexpr u32 QUAD_MASK = (28U << 8) | 3U;

/// Bits 72-73 of VOTE and VOTEU; 3 is INVALID3 to nvdisasm.
enum class VoteMode : u32 {
    All,
    Any,
    Equal,
};

/// Bits 58-59 of SHFL.
enum class ShuffleMode : u32 {
    Index,
    Up,
    Down,
    Butterfly,
};

/// Bits 78-80 of REDUX. nvdisasm names no operation for 0, and 6 and 7 are INVALID.
enum class ReduxOperation : u32 {
    Or = 1,
    Xor = 2,
    Sum = 3,
    Min = 4,
    Max = 5,
};

/// nvdisasm reads no field of these forms in bits 92-104 and 126-127 and bit 91 makes another
/// form; the existing path requires them clear where it checks them, and no corpus instruction
/// sets any of them.
void RequireHighBitsClear(Context& c) {
    c.RequireClear(91, 14, "encoding bits above the modifiers");
    c.RequireClear(126, 2, "bits above the scheduling fields");
}

/// A shuffle as Maxwell's translator makes it: the clamp in bits 0-4 of `mask`, the segment mask
/// in bits 8-12.
IR::U32 ShuffleResult(IR::IREmitter& ir, ShuffleMode mode, const IR::U32& value,
                      const IR::U32& index, const IR::U32& mask) {
    const IR::U32 clamp{ir.BitFieldExtract(mask, ir.Imm32(0), ir.Imm32(5))};
    const IR::U32 segment_mask{ir.BitFieldExtract(mask, ir.Imm32(8), ir.Imm32(5))};
    switch (mode) {
    case ShuffleMode::Index:
        return ir.ShuffleIndex(value, index, clamp, segment_mask);
    case ShuffleMode::Up:
        return ir.ShuffleUp(value, index, clamp, segment_mask);
    case ShuffleMode::Down:
        return ir.ShuffleDown(value, index, clamp, segment_mask);
    case ShuffleMode::Butterfly:
        break;
    }
    return ir.ShuffleButterfly(value, index, clamp, segment_mask);
}

/// `value` as lane `lane` holds it: the SHFL.IDX the existing path expands MATCH and REDUX into.
IR::U32 FromLane(IR::IREmitter& ir, const IR::U32& value, const IR::U32& lane) {
    return ir.ShuffleIndex(value, lane, ir.Imm32(LAST_LANE), ir.Imm32(0));
}

/// The lanes that run the instruction, one bit each.
IR::U32 RunningLanes(IR::IREmitter& ir) {
    return ir.SubgroupBallot(ir.Imm1(true));
}

IR::U1 VoteResult(IR::IREmitter& ir, VoteMode mode, const IR::U1& value) {
    switch (mode) {
    case VoteMode::All:
        return ir.VoteAll(value);
    case VoteMode::Any:
        return ir.VoteAny(value);
    case VoteMode::Equal:
        break;
    }
    return ir.VoteEqual(value);
}

/// The fields VOTE and VOTEU share: the mode (72-73), the predicate result (81-83) and the
/// predicate source with its negation (87-90).
void RequireVoteFields(Context& c) {
    if (c.Bits(72, 2) > 2) {
        c.Refuse("vote mode 3");
    }
    c.RequireClear(24, 8, "register field beside a vote's predicate source");
    c.RequireClear(32, 32, "fields beside a vote's predicate source");
    c.RequireClear(64, 8, "register field beside a vote's predicate source");
    c.RequireOnly(Modifier(72, 2) | Modifier(81, 3) | Modifier(87, 4));
    RequireHighBitsClear(c);
}

/// VOTE: the ballot of the predicate into Rd, the vote into Pd.
void Vote(Context& c) {
    RequireVoteFields(c);
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U1 value{c.PredicateAt(87)};
    const auto mode{static_cast<VoteMode>(c.Bits(72, 2))};
    c.SetP(c.Bits(81, 3), VoteResult(ir, mode, value));
    c.SetR(c.Bits(16, 8), ir.SubgroupBallot(value));
}

/// VOTEU: the same vote of an ordinary predicate, its ballot into URd and the vote into UPd.
void Voteu(Context& c) {
    RequireVoteFields(c);
    c.RequireClear(22, 2, "uniform register field above 63");
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const IR::U1 value{c.PredicateAt(87)};
    const auto mode{static_cast<VoteMode>(c.Bits(72, 2))};
    c.SetUP(c.Bits(81, 3), VoteResult(ir, mode, value));
    c.SetUR(c.Bits(16, 6), ir.SubgroupBallot(value));
}

/// A fragment program's shuffle inside groups of four lanes, which Maxwell's translator makes a
/// quad operation of; nothing for any other shuffle. Only the form with an immediate lane and
/// mask can be one.
std::optional<IR::U32> QuadShuffle(Context& c, ShuffleMode mode, const IR::U32& value) {
    const u32 lane{c.Bits(53, 5)};
    if (c.GetStage() != Stage::Fragment || c.Bits(40, 13) != QUAD_MASK) {
        return std::nullopt;
    }
    if (mode == ShuffleMode::Index && lane <= 3) {
        return c.ir.QuadBroadcast(value, c.Imm(lane));
    }
    if (mode == ShuffleMode::Butterfly && lane >= 1 && lane <= 3) {
        return c.ir.QuadSwap(value, c.Imm(lane - 1));
    }
    return std::nullopt;
}

/// The fields of the four SHFL forms besides Rd, Ra, the mode and Pd: 0x589 and 0x389 take the lane
/// from the register at 32, the others from bits 53-57; 0x989 and 0x389 take the clamp and segment
/// mask from the register at 64, the others from bits 40-52.
void RequireShuffleFields(Context& c, bool is_lane_register, bool is_mask_register) {
    if (is_lane_register) {
        c.RequireClear(53, 5, "immediate lane beside a lane register");
    } else {
        c.RequireClear(32, 8, "register field beside an immediate lane");
    }
    if (is_mask_register) {
        c.RequireClear(40, 13, "immediate mask beside a mask register");
    } else {
        c.RequireClear(64, 8, "register field beside an immediate mask");
    }
    c.RequireClear(60, 4, "bits beside a shuffle's mode");
    c.RequireOnly(Modifier(81, 3));
    RequireHighBitsClear(c);
}

/// SHFL: Rd from the lane the mode names; Pd whether that lane was inside the segment.
void Shfl(Context& c) {
    const u32 opcode{c.Opcode()};
    const bool is_lane_register{opcode == 0x389 || opcode == 0x589};
    const bool is_mask_register{opcode == 0x389 || opcode == 0x989};
    RequireShuffleFields(c, is_lane_register, is_mask_register);
    if (opcode == 0xf89 && c.Bits(81, 3) != PT) {
        // The existing path takes this form only without a predicate result.
        c.Refuse("shuffle of immediate lane and mask with a predicate result");
    }
    if (c.IsRefused()) {
        return;
    }
    if (opcode == 0x389) {
        c.MarkUnconfirmed("SHFL with lane and mask registers");
    }
    IR::IREmitter& ir{c.ir};
    const auto mode{static_cast<ShuffleMode>(c.Bits(58, 2))};
    const IR::U32 value{c.R(c.Bits(24, 8))};
    if (opcode == 0xf89) {
        if (const std::optional<IR::U32> quad{QuadShuffle(c, mode, value)}) {
            c.SetR(c.Bits(16, 8), *quad);
            return;
        }
    }
    const IR::U32 index{is_lane_register ? c.R(c.Bits(32, 8)) : c.Imm(c.Bits(53, 5))};
    const IR::U32 mask{is_mask_register ? c.R(c.Bits(64, 8)) : c.Imm(c.Bits(40, 13))};
    const IR::U32 result{ShuffleResult(ir, mode, value, index, mask)};
    c.SetP(c.Bits(81, 3), ir.GetInBoundsFromOp(result));
    c.SetR(c.Bits(16, 8), result);
}

/// MATCH.ALL as the existing path computes it: whether every running lane holds the value of the
/// lowest running lane. Only the predicate result is taken.
void MatchAll(Context& c, bool is_wide) {
    if (c.Bits(16, 8) != RZ) {
        c.Refuse("MATCH.ALL with a mask result");
    }
    if (c.Bits(81, 3) == PT) {
        c.Refuse("MATCH.ALL without a result");
    }
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const u32 source{c.Bits(24, 8)};
    const IR::U32 low{c.R(source)};
    const IR::U32 running{RunningLanes(ir)};
    const IR::U32 lowest_running{ir.BitwiseAnd(running, ir.INeg(running))};
    const IR::U32 first_lane{ir.FindUMsb(lowest_running)};
    IR::U1 is_equal{ir.IEqual(low, FromLane(ir, low, first_lane))};
    if (is_wide) {
        const IR::U32 high{c.R(source + 1)};
        is_equal = ir.LogicalAnd(ir.IEqual(high, FromLane(ir, high, first_lane)), is_equal);
    }
    c.SetP(c.Bits(81, 3), ir.VoteAll(is_equal));
}

/// MATCH.ANY: the mask of the running lanes that hold the same value (PTX match.any.sync). The
/// existing path has no case for it.
void MatchAny(Context& c, bool is_wide) {
    if (c.Bits(81, 3) != PT) {
        // nvdisasm reads no predicate in this form; the field holds PT where it was seen.
        c.Refuse("MATCH.ANY with a predicate field");
    }
    if (is_wide) {
        c.Refuse("MATCH.ANY.U64");
    }
    if (c.IsRefused()) {
        return;
    }
    c.MarkUnconfirmed("MATCH.ANY");
    IR::IREmitter& ir{c.ir};
    const IR::U32 value{c.R(c.Bits(24, 8))};
    IR::U32 same_lanes{ir.Imm32(0)};
    for (u32 lane = 0; lane < WARP_SIZE; ++lane) {
        const IR::U1 is_same{ir.IEqual(FromLane(ir, value, ir.Imm32(lane)), value)};
        const IR::U32 lane_bit{ir.Select(is_same, ir.Imm32(1U << lane), ir.Imm32(0))};
        same_lanes = ir.BitwiseOr(same_lanes, lane_bit);
    }
    // A lane that does not run takes no part: what a shuffle reads from it is undefined.
    c.SetR(c.Bits(16, 8), ir.BitwiseAnd(same_lanes, RunningLanes(ir)));
}

/// MATCH: .ANY on bit 79, .U64 (a register pair) on bit 73.
void Match(Context& c) {
    const bool is_wide{c.Bit(73)};
    c.RequireClear(32, 32, "fields beside a match's source");
    c.RequireClear(64, 8, "register field of a match");
    c.RequireOnly(Modifier(73) | Modifier(79) | Modifier(81, 3));
    RequireHighBitsClear(c);
    if (is_wide && c.Bits(24, 8) % 2 != 0) {
        c.Refuse("64-bit match from an odd register");
    }
    if (c.Bit(79)) {
        MatchAny(c, is_wide);
    } else {
        MatchAll(c, is_wide);
    }
}

/// What a lane that does not run adds to a reduction: the value that changes nothing.
u32 ReduxIdentity(ReduxOperation operation, bool is_signed) {
    switch (operation) {
    case ReduxOperation::Min:
        return is_signed ? 0x7fffffffU : 0xffffffffU;
    case ReduxOperation::Max:
        return is_signed ? 0x80000000U : 0U;
    case ReduxOperation::Or:
    case ReduxOperation::Xor:
    case ReduxOperation::Sum:
        break;
    }
    return 0U;
}

IR::U32 ReduxStep(IR::IREmitter& ir, ReduxOperation operation, bool is_signed,
                  const IR::U32& total, const IR::U32& term) {
    switch (operation) {
    case ReduxOperation::Or:
        return ir.BitwiseOr(total, term);
    case ReduxOperation::Xor:
        return ir.BitwiseXor(total, term);
    case ReduxOperation::Min:
        return ir.IMin(total, term, is_signed);
    case ReduxOperation::Max:
        return ir.IMax(total, term, is_signed);
    case ReduxOperation::Sum:
        break;
    }
    return ir.IAdd(total, term);
}

/// The REDUX fields besides URd and Ra: the operation (78-80) and .S32 (73), which the existing
/// path takes only for MIN and MAX.
void RequireReduxFields(Context& c) {
    const u32 operation{c.Bits(78, 3)};
    const bool is_ordered{operation == static_cast<u32>(ReduxOperation::Min) ||
                          operation == static_cast<u32>(ReduxOperation::Max)};
    if (operation < static_cast<u32>(ReduxOperation::Or) ||
        operation > static_cast<u32>(ReduxOperation::Max)) {
        c.Refuse("reduction operation without a name");
    }
    if (c.Bit(73) && !is_ordered) {
        c.Refuse("signed reduction other than MIN and MAX");
    }
    if (c.Bits(16, 6) == URZ) {
        c.Refuse("reduction into URZ");
    }
    c.RequireClear(22, 2, "uniform register field above 63");
    c.RequireClear(32, 32, "fields beside a reduction's source");
    c.RequireClear(64, 8, "register field of a reduction");
    c.RequireOnly(Modifier(73) | Modifier(78, 3));
    RequireHighBitsClear(c);
}

/// REDUX: Ra reduced over the running lanes into URd. As in the existing path, each lane's value
/// is read with a shuffle and a lane that does not run adds the identity.
void Redux(Context& c) {
    RequireReduxFields(c);
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const auto operation{static_cast<ReduxOperation>(c.Bits(78, 3))};
    const bool is_signed{c.Bit(73)};
    const IR::U32 value{c.R(c.Bits(24, 8))};
    const IR::U32 running{RunningLanes(ir)};
    const IR::U32 identity{ir.Imm32(ReduxIdentity(operation, is_signed))};
    IR::U32 total{identity};
    for (u32 lane = 0; lane < WARP_SIZE; ++lane) {
        const IR::U32 lane_bit{ir.BitwiseAnd(running, ir.Imm32(1U << lane))};
        const IR::U1 is_running{ir.INotEqual(lane_bit, ir.Imm32(0))};
        const IR::U32 lane_value{FromLane(ir, value, ir.Imm32(lane))};
        const IR::U32 term{ir.Select(is_running, lane_value, identity)};
        total = ReduxStep(ir, operation, is_signed, total, term);
    }
    c.SetUR(c.Bits(16, 6), total);
}

/// FSWZADD: Ra and Rb added with the signs the swizzle gives the lane's place in its quad. The
/// existing path takes it without .NDV (77), a rounding mode (78-79) or .FTZ (80).
void Fswzadd(Context& c) {
    c.RequireClear(40, 24, "bits beside the swizzle");
    c.RequireOnly(0);
    RequireHighBitsClear(c);
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const u32 swizzle{c.Bits(32, 8)};
    // The IR operation takes Maxwell's lane codes, where 1 and 2 are the other way round.
    const u32 maxwell_swizzle{((swizzle & 0x55U) << 1) | ((swizzle & 0xaaU) >> 1)};
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
    const IR::F32 a{c.F(c.Bits(24, 8))};
    const IR::F32 b{c.F(c.Bits(64, 8))};
    c.SetF(c.Bits(16, 8), ir.FSwizzleAdd(a, b, c.Imm(maxwell_swizzle), control));
}

} // Anonymous namespace

bool EmitWarp(Context& c) {
    switch (c.Opcode()) {
    case 0x806:
        Vote(c);
        return true;
    case 0x886:
        Voteu(c);
        return true;
    case 0x389:
    case 0x589:
    case 0x989:
    case 0xf89:
        Shfl(c);
        return true;
    case 0x3a1:
        Match(c);
        return true;
    case 0x3c4:
        Redux(c);
        return true;
    case 0x822:
        Fswzadd(c);
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
