// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "shader_recompiler/frontend/ampere/errors.h"

namespace Shader::Ampere {

std::string_view NameOf(ErrorKind kind) noexcept {
    switch (kind) {
    case ErrorKind::CorruptInput:
        return "CorruptInput";
    case ErrorKind::UnsupportedForm:
        return "UnsupportedForm";
    case ErrorKind::UnverifiedForm:
        return "UnverifiedForm";
    case ErrorKind::UnresolvedControlFlow:
        return "UnresolvedControlFlow";
    case ErrorKind::SensitiveSemantics:
        return "SensitiveSemantics";
    case ErrorKind::FlowMismatch:
        return "FlowMismatch";
    case ErrorKind::UnrepresentableSemantics:
        return "UnrepresentableSemantics";
    case ErrorKind::InternalError:
        return "InternalError";
    }
    return "Unknown";
}

std::string_view NameOf(Reason reason) noexcept {
    switch (reason) {
    case Reason::EmptyProgram:
        return "EmptyProgram";
    case Reason::ProgramTooLong:
        return "ProgramTooLong";
    case Reason::BranchTargetOutsideCode:
        return "BranchTargetOutsideCode";
    case Reason::BranchTargetMisaligned:
        return "BranchTargetMisaligned";
    case Reason::FallsOffCode:
        return "FallsOffCode";
    case Reason::JumpTableOutsideBuffer:
        return "JumpTableOutsideBuffer";
    case Reason::JumpTableTargetInvalid:
        return "JumpTableTargetInvalid";
    case Reason::ContainerMalformed:
        return "ContainerMalformed";
    case Reason::ContainerVersion:
        return "ContainerVersion";
    case Reason::NoTableRow:
        return "NoTableRow";
    case Reason::ModifierNotInTable:
        return "ModifierNotInTable";
    case Reason::OpcodeRowOnly:
        return "OpcodeRowOnly";
    case Reason::EmitterRefused:
        return "EmitterRefused";
    case Reason::FormUnconfirmed:
        return "FormUnconfirmed";
    case Reason::BranchMode:
        return "BranchMode";
    case Reason::GuardedIndirectBranch:
        return "GuardedIndirectBranch";
    case Reason::IndirectBranchNotAbsolute:
        return "IndirectBranchNotAbsolute";
    case Reason::IndirectBranchUntracked:
        return "IndirectBranchUntracked";
    case Reason::IndirectBranchIndexUnbounded:
        return "IndirectBranchIndexUnbounded";
    case Reason::IndirectBranchEntered:
        return "IndirectBranchEntered";
    case Reason::CallMode:
        return "CallMode";
    case Reason::CallLinkUnproven:
        return "CallLinkUnproven";
    case Reason::CallLinkInconsistent:
        return "CallLinkInconsistent";
    case Reason::CallRecursion:
        return "CallRecursion";
    case Reason::TooManyFunctions:
        return "TooManyFunctions";
    case Reason::CallExpansionTooLarge:
        return "CallExpansionTooLarge";
    case Reason::ReturnMode:
        return "ReturnMode";
    case Reason::ReturnOutsideFunction:
        return "ReturnOutsideFunction";
    case Reason::ReturnLinkUnproven:
        return "ReturnLinkUnproven";
    case Reason::ExitMode:
        return "ExitMode";
    case Reason::KillMode:
        return "KillMode";
    case Reason::GeometryExitEnvelope:
        return "GeometryExitEnvelope";
    case Reason::OperandsNotDescribed:
        return "OperandsNotDescribed";
    case Reason::ScoreboardReadBeforeArrival:
        return "ScoreboardReadBeforeArrival";
    case Reason::ScoreboardOverwrittenSource:
        return "ScoreboardOverwrittenSource";
    case Reason::ScoreboardDoubleWrite:
        return "ScoreboardDoubleWrite";
    case Reason::ScoreboardSideEffect:
        return "ScoreboardSideEffect";
    case Reason::ScoreboardAcrossControlFlow:
        return "ScoreboardAcrossControlFlow";
    case Reason::ScoreboardInferredRule:
        return "ScoreboardInferredRule";
    case Reason::ReconvergenceBarrierTarget:
        return "ReconvergenceBarrierTarget";
    case Reason::ReconvergenceTokenUntracked:
        return "ReconvergenceTokenUntracked";
    case Reason::ReconvergenceLaneCrossing:
        return "ReconvergenceLaneCrossing";
    case Reason::ReconvergenceMemory:
        return "ReconvergenceMemory";
    case Reason::ReconvergenceDerivative:
        return "ReconvergenceDerivative";
    case Reason::ReconvergenceWarpSync:
        return "ReconvergenceWarpSync";
    case Reason::ReconvergenceExitBeforeBarrier:
        return "ReconvergenceExitBeforeBarrier";
    case Reason::UniformWriteNotUniform:
        return "UniformWriteNotUniform";
    case Reason::UniformInferredRule:
        return "UniformInferredRule";
    case Reason::UniformReadAcrossParting:
        return "UniformReadAcrossParting";
    case Reason::AsyncCopyUntracked:
        return "AsyncCopyUntracked";
    case Reason::MemoryBarrierForm:
        return "MemoryBarrierForm";
    case Reason::TextureBankDiffers:
        return "TextureBankDiffers";
    case Reason::FlowOrderDiffers:
        return "FlowOrderDiffers";
    case Reason::FlowEndDiffers:
        return "FlowEndDiffers";
    case Reason::FlowUnreachableReached:
        return "FlowUnreachableReached";
    case Reason::InvariantBroken:
        return "InvariantBroken";
    case Reason::StructurizationFailed:
        return "StructurizationFailed";
    case Reason::OperandsDiffer:
        return "OperandsDiffer";
    case Reason::PassListException:
        return "PassListException";
    }
    return "Unknown";
}

} // namespace Shader::Ampere
