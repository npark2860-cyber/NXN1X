// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <bitset>
#include <optional>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/instruction.h"

namespace Shader::Ampere {

/// One number for every register and predicate an instruction can name. RZ, URZ, PT and UPT have
/// no slot: reading them reads nothing and writing them writes nothing.
namespace Slot {
inline constexpr u32 R = 0;
inline constexpr u32 UR = 256;
inline constexpr u32 P = 320;
inline constexpr u32 UP = 328;
inline constexpr u32 COUNT = 336;

inline constexpr u32 NUM_R = 255;
inline constexpr u32 NUM_UR = 63;
inline constexpr u32 NUM_P = 7;

[[nodiscard]] constexpr bool IsUniform(u32 slot) noexcept {
    return (slot >= UR && slot < P) || slot >= UP;
}
} // namespace Slot

using SlotSet = std::bitset<Slot::COUNT>;

enum class Bank : u8 {
    R,
    UR,
    P,
    UP,
};

/// A register field as the instruction encodes it: the first register of the access.
struct Field {
    Bank bank;
    u8 bit;
    u8 number;
    bool is_write;
};

/// Everything an instruction reads and writes, the guard included. A multi-register access holds
/// every slot it touches.
struct Operands {
    SlotSet reads;
    SlotSet writes;
    boost::container::static_vector<Field, 16> fields;
    /// False when this file does not know the instruction: its sets are then empty, not exact.
    bool described{};
};

enum class Control : u8 {
    None,
    Branch,
    IndirectBranch,
    Call,
    Return,
    Exit,
    Kill,
};

/// The part an instruction plays in bringing the lanes of a warp back together.
enum class Sync : u8 {
    None,
    Bssy,
    Bsync,
    Break,
    Bmov,
    WarpSync,
    Yield,
};

/// The memory a lane of the same warp, or another one, can reach besides this one.
enum class MemoryClass : u8 {
    None,
    Constant,
    Attribute,
    Texture,
    Local,
    Shared,
    Global,
    Image,
};

enum class MemoryAccess : u8 {
    None,
    Load,
    Store,
    Atomic,
};

struct Effects {
    Control control{};
    Sync sync{};
    MemoryClass memory{};
    MemoryAccess access{};
    /// SHFL, VOTE, VOTEU, R2UR, REDUX, BAR: the result depends on which lanes run together.
    bool lane_crossing{};
    /// The value can differ between lanes even when every operand is the same in all of them.
    bool varying_result{};
    /// Reads the neighbours' coordinates for the level of detail.
    bool implicit_derivative{};
    /// MEMBAR and BAR: an ordering point for memory.
    bool memory_barrier{};
};

/// Whether the guard of this opcode names a uniform predicate.
[[nodiscard]] bool HasUniformGuard(u32 opcode) noexcept;

/// The slot of the guard, or nothing when the guard is PT or its negation.
[[nodiscard]] std::optional<u32> GuardSlot(const Instruction& instruction) noexcept;

[[nodiscard]] Operands OperandsOf(const Instruction& instruction, const Form& form);

[[nodiscard]] Effects EffectsOf(const Instruction& instruction);

} // namespace Shader::Ampere
