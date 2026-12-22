// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/instruction.h"

namespace Shader::Ampere {

/// A place in a native program: the instruction's number, which is its byte offset divided by 16.
struct InstIndex {
    u32 value{};

    constexpr auto operator<=>(const InstIndex&) const noexcept = default;

    [[nodiscard]] constexpr u32 ByteOffset() const noexcept {
        return value * static_cast<u32>(sizeof(Instruction));
    }
    [[nodiscard]] constexpr InstIndex Next() const noexcept {
        return InstIndex{value + 1};
    }
};

/// The stage of an attempt that failed. The path choice decides by it whether another path may be tried.
enum class ErrorKind : u8 {
    CorruptInput,
    UnsupportedForm,
    UnverifiedForm,
    UnresolvedControlFlow,
    SensitiveSemantics,
    FlowMismatch,
    UnrepresentableSemantics,
    InternalError,
};

/// What exactly was refused. Reports count programs by it.
enum class Reason : u8 {
    // CorruptInput
    EmptyProgram,
    ProgramTooLong,
    BranchTargetOutsideCode,
    BranchTargetMisaligned,
    FallsOffCode,
    JumpTableOutsideBuffer,
    JumpTableTargetInvalid,
    ContainerMalformed,
    ContainerVersion,
    // UnsupportedForm, UnverifiedForm
    NoTableRow,
    ModifierNotInTable,
    OpcodeRowOnly,
    /// The emitter has no reference for these field values.
    EmitterRefused,
    /// The existing path refuses the form and no device result confirms it yet.
    FormUnconfirmed,
    // UnresolvedControlFlow
    BranchMode,
    GuardedIndirectBranch,
    IndirectBranchNotAbsolute,
    IndirectBranchUntracked,
    IndirectBranchIndexUnbounded,
    IndirectBranchEntered,
    CallMode,
    CallLinkUnproven,
    CallLinkInconsistent,
    CallRecursion,
    TooManyFunctions,
    CallExpansionTooLarge,
    ReturnMode,
    ReturnOutsideFunction,
    ReturnLinkUnproven,
    ExitMode,
    KillMode,
    GeometryExitEnvelope,
    // SensitiveSemantics
    OperandsNotDescribed,
    ScoreboardReadBeforeArrival,
    ScoreboardOverwrittenSource,
    ScoreboardDoubleWrite,
    ScoreboardSideEffect,
    ScoreboardAcrossControlFlow,
    ScoreboardInferredRule,
    ReconvergenceBarrierTarget,
    ReconvergenceTokenUntracked,
    ReconvergenceLaneCrossing,
    ReconvergenceMemory,
    ReconvergenceDerivative,
    ReconvergenceWarpSync,
    ReconvergenceExitBeforeBarrier,
    UniformWriteNotUniform,
    UniformInferredRule,
    UniformReadAcrossParting,
    AsyncCopyUntracked,
    MemoryBarrierForm,
    // UnrepresentableSemantics
    /// Bound texture handles in more than one constant buffer, or in another than the
    /// environment's: the shared texture pass reads them from one.
    TextureBankDiffers,
    // FlowMismatch
    FlowOrderDiffers,
    FlowEndDiffers,
    FlowUnreachableReached,
    // InternalError
    InvariantBroken,
    StructurizationFailed,
    /// What the emitter read or wrote is not what the operand table, which the analysis
    /// relied on, says.
    OperandsDiffer,
    /// A shared pass or the structurizer threw.
    PassListException,
};

[[nodiscard]] std::string_view NameOf(ErrorKind kind) noexcept;
[[nodiscard]] std::string_view NameOf(Reason reason) noexcept;

/// The value the direct frontend returns at its boundary in place of an exception.
struct Error {
    static constexpr u32 NoIndex = ~0U;

    ErrorKind kind{};
    Reason reason{};
    u32 index{NoIndex};
    Instruction raw{};
    std::string message;
};

template <typename T>
class Result {
public:
    Result(T value_) : state{std::move(value_)} {}
    Result(Error error_) : state{std::move(error_)} {}

    [[nodiscard]] bool HasValue() const noexcept {
        return std::holds_alternative<T>(state);
    }
    explicit operator bool() const noexcept {
        return HasValue();
    }

    [[nodiscard]] T& Value() {
        return std::get<T>(state);
    }
    [[nodiscard]] const T& Value() const {
        return std::get<T>(state);
    }
    [[nodiscard]] const Error& GetError() const {
        return std::get<Error>(state);
    }

private:
    std::variant<T, Error> state;
};

} // namespace Shader::Ampere
