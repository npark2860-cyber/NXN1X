// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <optional>
#include <span>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/emit.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ampere/semantics_analysis.h"
#include "shader_recompiler/frontend/ampere/structured_control_flow.h"
#include "shader_recompiler/frontend/ampere/translate_direct.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/profile.h"

namespace Shader::Ampere {
namespace {

/// Carries a refusal out of the block translator: the structurizer calls it with no way to stop.
struct Refused {
    Error error;
};

Error ErrorAt(ErrorKind kind, Reason reason, u32 index, std::span<const Instruction> code,
              std::string message) {
    const Instruction raw{index < code.size() ? code[index] : Instruction{}};
    return Error{kind, reason, index, raw, std::move(message)};
}

bool IsInferred(const Finding& finding) noexcept {
    return finding.reason == Reason::ScoreboardInferredRule ||
           finding.reason == Reason::UniformInferredRule;
}

/// The finding that stops the program: with the inferred rules allowed, the first one they do not
/// remove.
std::optional<Error> SemanticsRefusal(const SemanticsReport& report, const Flow::CFG& cfg,
                                      bool accept_inferred_rules) {
    if (report.IsSafeForTranslation()) {
        return std::nullopt;
    }
    if (!accept_inferred_rules) {
        return report.Refusal(cfg);
    }
    for (const Finding& finding : report.findings) {
        if (!IsInferred(finding)) {
            return ErrorAt(ErrorKind::SensitiveSemantics, finding.reason, finding.index,
                           cfg.Code(), {});
        }
    }
    return std::nullopt;
}

/// The shared texture pass reads every bound handle from the environment's one bank.
std::optional<Error> CheckTextureBank(const Flow::CFG& cfg, u32 environment_bank) {
    const std::span<const Instruction> code{cfg.Code()};
    for (u32 index = 0; index < code.size(); ++index) {
        if (!cfg.IsReachable(InstIndex{index})) {
            continue;
        }
        std::optional<u32> bank{BoundTextureBank(code[index])};
        if (!bank) {
            bank = BoundImageBank(code[index]);
        }
        if (bank && *bank != environment_bank) {
            return ErrorAt(ErrorKind::UnrepresentableSemantics, Reason::TextureBankDiffers, index,
                           code,
                           fmt::format("bound handle in c{}, the environment's in c{}", *bank,
                                       environment_bank));
        }
    }
    return std::nullopt;
}

/// The analysis took each instruction's reads and writes from the operand table; an emitter that
/// reads or writes anything else would invalidate what it proved.
std::optional<std::string> CompareOperands(const EmitOutcome& outcome,
                                           const Instruction& instruction, const Form& form) {
    const Operands operands{OperandsOf(instruction, form)};
    if (!operands.described) {
        return std::string{"the operand table does not describe the form"};
    }
    const SlotSet undescribed{outcome.reads & ~operands.reads};
    if (undescribed.any()) {
        return fmt::format("{} reads the operand table lacks", undescribed.count());
    }
    if (outcome.writes != operands.writes) {
        return fmt::format("{} writes differ from the operand table",
                           (outcome.writes ^ operands.writes).count());
    }
    return std::nullopt;
}

} // Anonymous namespace

bool HostPreservesFloatSpecials(const Profile& profile, const HostTranslateInfo& host_info) {
    // A host with halves keeps them in the program, and broken 16-bit controls then drop every width
    const bool drops_all = profile.has_broken_fp16_float_controls && host_info.support_float16;
    return profile.support_float_controls && profile.support_fp32_signed_zero_nan_preserve &&
           profile.support_fp64_signed_zero_nan_preserve && !drops_all;
}

Result<DirectProgram> TranslateDirect(ObjectPool<IR::Inst>& inst_pool,
                                      ObjectPool<IR::Block>& block_pool, Environment& env,
                                      std::span<const Instruction> code,
                                      const Flow::ConstantReader& constants,
                                      const HostTranslateInfo& host_info,
                                      const DirectOptions& options) {
    auto cfg{Flow::BuildCFGWithReader(code, constants)};
    if (!cfg) {
        return cfg.GetError();
    }
    if (std::optional<Error> broken = Flow::CheckInvariants(cfg.Value())) {
        return *std::move(broken);
    }
    DirectFacts facts;
    const SemanticsReport semantics{
        AnalyzeSemantics(cfg.Value(), env.ShaderStage() == Stage::Fragment,
                         env.ShaderStage() == Stage::Compute)};
    if (std::optional<Error> refusal =
            SemanticsRefusal(semantics, cfg.Value(), options.policy.accept_inferred_rules)) {
        return *std::move(refusal);
    }
    facts.used_inferred_rules = !semantics.IsSafeForTranslation();
    if (std::optional<Error> refusal = CheckTextureBank(cfg.Value(), env.TextureBoundBuffer())) {
        return *std::move(refusal);
    }
    for (const InstructionHook& hook : options.hooks) {
        // Guard bits 12-15 hold 7 for PT without negation: the instruction always runs.
        if (hook.index >= code.size() || code[hook.index].Bits(12, 4) != 7) {
            return ErrorAt(ErrorKind::UnsupportedForm, Reason::EmitterRefused, hook.index, code,
                           "a program exception at a guarded or missing instruction");
        }
    }
    const EmitSettings settings{
        .stage = env.ShaderStage(),
        .env = &env,
        .host_has_float64 = host_info.support_float64,
        .host_preserves_float_specials = options.host_preserves_float_specials,
    };
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& flow_block) {
        IR::IREmitter ir{block};
        for (u32 index = flow_block.begin.value; index < flow_block.end.value; ++index) {
            const Instruction& instruction{code[index]};
            for (const InstructionHook& hook : options.hooks) {
                if (hook.index == index) {
                    hook.emit(ir);
                }
            }
            const auto form{Decode(instruction, InstIndex{index})};
            if (!form) {
                throw Refused{form.GetError()};
            }
            const EmitOutcome outcome{EmitInstruction(ir, instruction, settings)};
            if (!outcome.IsEmitted()) {
                throw Refused{ErrorAt(ErrorKind::UnsupportedForm, Reason::EmitterRefused, index,
                                      code, std::string{outcome.refusal})};
            }
            if (!outcome.unconfirmed.empty()) {
                if (facts.unconfirmed.empty()) {
                    facts.unconfirmed = outcome.unconfirmed;
                    facts.unconfirmed_index = index;
                }
                if (!options.policy.accept_unconfirmed_forms) {
                    throw Refused{ErrorAt(ErrorKind::UnverifiedForm, Reason::FormUnconfirmed,
                                          index, code, std::string{outcome.unconfirmed})};
                }
            }
            facts.is_approximate |= outcome.is_approximate;
            if (std::optional<std::string> differs =
                    CompareOperands(outcome, instruction, *form.Value())) {
                throw Refused{ErrorAt(ErrorKind::InternalError, Reason::OperandsDiffer, index,
                                      code, *std::move(differs))};
            }
        }
        // A guarded EXIT ends in a virtual block of its own: it writes the outputs too.
        if (flow_block.end_class == Flow::EndClass::Exit) {
            const std::string_view refusal{EmitExitEpilogue(ir, settings)};
            if (!refusal.empty()) {
                throw Refused{ErrorAt(ErrorKind::UnsupportedForm, Reason::EmitterRefused,
                                      flow_block.end.value, code, std::string{refusal})};
            }
        }
    };
    try {
        IR::Program program{TranslateProgram(inst_pool, block_pool, env, cfg.Value(), host_info,
                                             options.storage, translate)};
        return DirectProgram{std::move(program), std::move(facts)};
    } catch (const Refused& refused) {
        return refused.error;
    } catch (const Exception& exception) {
        // A shared pass or the structurizer: its kind is unknown, so it is not an expected refusal.
        return Error{ErrorKind::InternalError, Reason::PassListException, Error::NoIndex, {},
                     exception.what()};
    }
}

} // namespace Shader::Ampere
