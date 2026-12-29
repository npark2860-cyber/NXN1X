// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "common/cityhash.h"
#include "common/logging.h"
#include "common/nx2_shader_setting.h"
#include "common/settings.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/emit.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "shader_recompiler/frontend/ampere/translate_direct.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/program_header.h"
#include "video_core/mkw_wave_workaround.h"
#include "video_core/native_lowering.h"

namespace VideoCommon {

using Shader::Ampere::Instruction;

namespace {
bool OotFoliageAtomic(std::span<const Instruction> native) {
    if (Settings::GetCurrentProgramID() != 0x0400486024DEC000ULL) return false;
    // v131072 foliage_mesh_turf (first two) and foliage_mesh_leaf. Only hash
    // programs of a matching length while loading the game's shader cache.
    static constexpr std::pair<size_t, u64> kernels[]{
        {0x8c60, 0x9732585f08a0ea5eULL}, {0x9030, 0xcc4742f8208ebe53ULL},
        {0x159d0, 0xe1803a1b04968e94ULL}, {0x162b0, 0xca7dc49ef86a2aefULL},
        {0x15d90, 0x00ff0f4b483fd024ULL}, {0x16500, 0xdac6f64b859224e1ULL},
    };
    for (const auto& [size, key] : kernels) {
        if (native.size_bytes() == size && Shader::Ampere::NativeProgramKey(native) == key) {
            return true;
        }
    }
    return false;
}

// amp: the hash tag of a direct container ("OUNCD", the direct frontend, and host ABI 1: the
// register, constant bank and storage descriptor layout its IR is made for)
constexpr u64 DIRECT_SHADER_HASH_TAG = 0x4f554e4344000001ULL;

// amp: what the direct frontend did this boot, and the programs already in the log
struct RescueLog {
    std::atomic<u64> kept{};
    std::atomic<u64> refused_by_stage{};
    std::atomic<u64> refused_by_flow{};
    std::atomic<u64> translated{};
    std::atomic<u64> refused{};
    std::mutex mutex;
    std::unordered_set<u64> logged;

    // One line and one count a program and outcome, however many pipelines use it
    [[nodiscard]] bool First(u64 key, u64 outcome) {
        std::scoped_lock lock{mutex};
        return logged.insert(key ^ (outcome * 0x9e3779b97f4a7c15ULL)).second;
    }
};

RescueLog& Rescues() {
    static RescueLog log;
    return log;
}

// The texture and image handle bank of a program, as the lowering requires one for all
// (required_texture_buffer): ~0U for none, nothing for two different ones
std::optional<u32> ProgramTextureBank(std::span<const Instruction> native) {
    u32 bank = ~0U;
    for (const Instruction& instruction : native) {
        std::optional<u32> found = Shader::Ampere::BoundTextureBank(instruction);
        if (!found) {
            found = Shader::Ampere::BoundImageBank(instruction);
        }
        if (!found) {
            continue;
        }
        if (bank != ~0U && bank != *found) {
            return std::nullopt;
        }
        bank = *found;
    }
    return bank;
}

// Mario Kart World: the IR of ApplyMkwZeroDepthFallback's three instructions (mkw_wave_workaround.h),
// in front of the same native instruction of the same program
void MkwZeroDepthFallback(Shader::IR::IREmitter& ir) {
    using Shader::IR::Reg;
    const Shader::IR::U32 either = ir.BitwiseOr(ir.GetReg(Reg::R8), ir.GetReg(Reg::R9));
    // 1.0 where both are zero (ISET.EQ.U32 with a float result), otherwise 0
    const Shader::IR::U32 empty{
        ir.Select(ir.IEqual(either, ir.Imm32(0)), ir.Imm32(0x3f800000), ir.Imm32(0))};
    ir.SetReg(Reg::R4, ir.BitwiseOr(ir.GetReg(Reg::R4), empty));
}
} // namespace

bool TraceNativeRejections() {
    return Settings::CurrentProgramIsSwitch2() &&
           Settings::GetCurrentProgramID() == 0x0400C76024710000ULL;
}

static void TraceRejectedInstruction(u64 key, const Shader::Ampere::Error& error) {
    if (!TraceNativeRejections()) return;
    const auto& w = error.raw.words;
    LOG_INFO(Shader, "amp reject {:016x} {} index={} words={:08x} {:08x} {:08x} {:08x} {}",
             key, Shader::Ampere::NameOf(error.reason), error.index, w[0], w[1], w[2], w[3],
             error.message);
}

NativeFrontend NativeFrontendMode() {
    static const std::optional<NativeFrontend> override_mode = []() -> std::optional<NativeFrontend> {
        const char* const value = std::getenv("NXN1X_AMPERE");
        const std::string_view name{value != nullptr ? value : ""};
        if (name.empty()) {
            return std::nullopt;
        }
        NativeFrontend chosen = NativeFrontend::Legacy;
        if (name == "rescue") {
            chosen = NativeFrontend::Rescue;
        } else if (!name.empty() && name != "legacy") {
            LOG_WARNING(Shader, "amp: NXN1X_AMPERE={} is not a mode of this build (legacy, rescue)",
                        name);
        }
        LOG_INFO(Shader, "amp: mode={}", chosen == NativeFrontend::Rescue ? "rescue" : "legacy");
        return chosen;
    }();
    if (override_mode) {
        return *override_mode;
    }
    return Settings::CurrentProgramIsSwitch2() && Settings::nx2_direct_shaders.GetValue()
               ? NativeFrontend::DirectFirst : NativeFrontend::Legacy;
}

bool NativeTexSplit() {
    static const int forced = [] {
        const char* const value = std::getenv("NXN1X_TEX_SPLIT");
        if (value == nullptr || value[0] == 0) return -1;
        return value[0] == '0' ? 0 : 1;
    }();
    if (forced >= 0) return forced != 0;
    // Zelda: Tears of the Kingdom (Switch 2 Edition): its sun shadow lookups lit every cave
    return Settings::GetCurrentProgramID() == 0x0400F2C0115B6001ULL;
}

bool NativeSurface1D() {
    static const int forced = [] {
        const char* const value = std::getenv("NXN1X_SURF_1D");
        if (value == nullptr || value[0] == 0) return -1;
        return value[0] == '0' ? 0 : 1;
    }();
    if (forced >= 0) return forced != 0;
    // Stellar Blade (Switch 2): 141 compute shaders read and add into buffer surfaces
    return Settings::GetCurrentProgramID() == 0x0400341027E14000ULL;
}

bool NativeExtendedForms() {
    static const int forced = [] {
        const char* const value = std::getenv("NXN1X_EXT_FORMS");
        if (value == nullptr || value[0] == 0) return -1;
        return value[0] == '0' ? 0 : 1;
    }();
    if (forced >= 0) return forced != 0;
    // Remaining opt-in texture and arithmetic forms. Geometry exit analysis
    // checks the operands of the actual instructions independently.
    return Settings::GetCurrentProgramID() == 0x0400341027E14000ULL;
}

std::vector<u32> NativeTrapOffsets(std::span<const Instruction> native) {
    std::vector<u32> offsets;
    for (u32 i = 0; i < native.size(); ++i)
        if (native[i].Bits(0, 12) == 0x95c)
            offsets.push_back(i * sizeof(Instruction));
    return offsets;
}

bool LoadsProgramCounter(std::span<const Instruction> native, bool geometry) {
    return geometry && std::ranges::any_of(native, [](const Instruction& instruction) {
               return instruction.Bits(0, 12) == 0x34e;
           });
}

Shader::Ampere::LoweredProgram LowerNativeProgram(std::span<const Instruction> native,
                                                  const NativeLoweringInputs& inputs) {
    const std::vector<u32> verified_traps = NativeTrapOffsets(native);
    return Shader::Ampere::LowerToMaxwell(native, {.geometry = inputs.geometry,
                                                   .tensor = true,
                                                   .compute = inputs.compute,
                                                   .native_code_address = inputs.native_code_address,
                                                   .verified_traps = verified_traps,
                                                   .tessellation_stage = inputs.tessellation_stage,
                                                   .foliage_atomic_cas = OotFoliageAtomic(native),
                                                   .tex_split = NativeTexSplit(),
                                                   .surface_1d = NativeSurface1D(),
                                                   .extended_forms = NativeExtendedForms()});
}

std::shared_ptr<LoweredNativeCode> MakeLoweredNativeCode(std::span<const Instruction> native,
                                                         const Shader::ProgramHeader& sph,
                                                         u32 header_size,
                                                         std::span<const u32> verified_traps,
                                                         Shader::Ampere::LoweredProgram& lowered) {
    VideoCommon::ApplyMkwZeroDepthFallback(native, lowered);
    const size_t trap_count =
        verified_traps.empty() ? 0 : verified_traps.back() / sizeof(Instruction) + 1;
    auto result = std::make_shared<LoweredNativeCode>();
    result->native_program_key = Shader::Ampere::NativeProgramKey(native);
    result->texture_bound = lowered.required_texture_buffer;
    result->source_size = header_size + lowered.source_size;
    result->trap_prefix.assign(native.begin(), native.begin() + trap_count);
    auto& lowered_code = result->code;
    lowered_code.resize(sizeof(sph) / sizeof(u64));
    std::memcpy(lowered_code.data(), &sph, sizeof(sph));
    for (const u64 instruction : lowered.instructions) {
        if ((lowered_code.size() * sizeof(u64)) % 32 == 0) {
            lowered_code.push_back(0); // Maxwell scheduling word, absent from native instructions.
        }
        lowered_code.push_back(instruction);
    }
    // Keep the original padding ABI, then retain the native address map as
    // unreachable data. Existing disk-cache serialization carries it with code.
    lowered_code.push_back(0);
    std::span<const u32> targets = lowered.source_instruction_offsets;
    size_t first_target = 0;
    if (native.size() >= 2 && native.front().words[0] == 0x734e && native.back().Bits(0, 12) == 0x947) {
        // Geometry BRX lookup happens later, when the environment can read
        // the table. Neither setup nor the exit handler is a legal table target.
        first_target = Shader::Ampere::GeometryExitSetupInstructions;
        const size_t handler = native[1].words[1] / sizeof(Instruction);
        targets = targets.first(std::min(handler, targets.size()));
    }
    Shader::Ampere::AppendNativeAddressMap(lowered_code, targets, first_target);
    return result;
}

u64 NativeShaderHash(std::span<const u64> code) {
    const u64 hash =
        Common::CityHash64(reinterpret_cast<const char*>(code.data()), code.size() * sizeof(u64));
    if (Shader::Ampere::HasDirectContainer(code)) {
        return hash ^ DIRECT_SHADER_HASH_TAG;
    }
    return hash ^ 0x4f554e4345000002ULL;
}

std::vector<Shader::Ampere::InstructionHook> NativeInstructionHooks(std::span<const Instruction> native) {
    // The program and instruction ApplyMkwZeroDepthFallback inserts in front of
    if (native.size_bytes() == 0x3b0 &&
        Shader::Ampere::NativeProgramKey(native) == 0x5a4f3726590efb17ULL) {
        return {{.index = 0x2d0 / sizeof(Instruction), .emit = MkwZeroDepthFallback}};
    }
    return {};
}

std::shared_ptr<LoweredNativeCode> MakeDirectNativeCode(const Shader::Ampere::NativeProgram& program,
                                                        std::span<const u32> verified_traps,
                                                        std::string_view lowering_error, bool direct_first) {
    RescueLog& rescues = Rescues();
    const u64 key = Shader::Ampere::NativeProgramKey(program.code);
    const auto cfg = Shader::Ampere::Flow::BuildCFG(program.code, program.constants);
    const std::optional<u32> bank = ProgramTextureBank(program.code);
    if (!cfg || !bank) {
        if (direct_first) {
            if (!cfg && (cfg.GetError().kind == Shader::Ampere::ErrorKind::CorruptInput ||
                         cfg.GetError().kind == Shader::Ampere::ErrorKind::InternalError)) {
                throw Shader::RuntimeError("amp: invalid direct capture {:016x}: {}", key,
                                           Shader::Ampere::NameOf(cfg.GetError().reason));
            }
            if (!cfg) TraceRejectedInstruction(key, cfg.GetError());
            LOG_INFO(Shader, "amp: direct capture {:016x} refused: {}", key,
                     cfg ? "TextureBankDiffers" : Shader::Ampere::NameOf(cfg.GetError().reason));
            return nullptr;
        }
        if (rescues.First(key, 0)) {
            rescues.refused_by_flow.fetch_add(1, std::memory_order_relaxed);
            const std::string_view kind =
                cfg ? "UnrepresentableSemantics" : Shader::Ampere::NameOf(cfg.GetError().kind);
            const std::string_view reason =
                cfg ? "TextureBankDiffers" : Shader::Ampere::NameOf(cfg.GetError().reason);
            LOG_WARNING(Shader, "amp: rescue {:016x} {} {} (lowering: {})", key, kind, reason,
                        lowering_error);
        }
        return nullptr;
    }
    const size_t trap_count =
        verified_traps.empty() ? 0 : verified_traps.back() / sizeof(Instruction) + 1;
    auto result = std::make_shared<LoweredNativeCode>();
    result->native_program_key = key;
    result->code = Shader::Ampere::Serialize(program, nullptr);
    result->trap_prefix.assign(program.code.begin(),
                               program.code.begin() + std::min(trap_count, program.code.size()));
    result->source_size = program.code_begin + program.code.size() * sizeof(Instruction);
    result->texture_bound = *bank;
    result->direct = program.code;
    if (!direct_first && rescues.First(key, 1)) {
        rescues.kept.fetch_add(1, std::memory_order_relaxed);
        LOG_INFO(Shader, "amp: rescue {:016x} kept for the direct frontend (lowering: {})", key,
                 lowering_error);
    }
    return result;
}

std::shared_ptr<LoweredNativeCode> KeepForRescue(const Shader::Ampere::NativeProgram& program,
                                                std::span<const u32> verified_traps,
                                                std::string_view lowering_error) {
    using Shader::Stage;
    if (program.stage == Stage::Compute || program.stage == Stage::VertexB ||
        program.stage == Stage::Fragment) {
        return MakeDirectNativeCode(program, verified_traps, lowering_error);
    }
    RescueLog& rescues = Rescues();
    const u64 key = Shader::Ampere::NativeProgramKey(program.code);
    if (rescues.First(key, 4)) {
        rescues.refused_by_stage.fetch_add(1, std::memory_order_relaxed);
        LOG_WARNING(Shader, "amp: rescue {:016x} UnverifiedStage stage {} (lowering: {})", key,
                    static_cast<u32>(program.stage), lowering_error);
    }
    return nullptr;
}

Shader::IR::Program TranslateDirectNative(Shader::ObjectPool<Shader::IR::Inst>& inst_pool,
                                          Shader::ObjectPool<Shader::IR::Block>& block_pool,
                                          Shader::Environment& env,
                                          const Shader::HostTranslateInfo& host_info,
                                          const Shader::Profile& profile, u32 storage_base,
                                          u32 storage_count) {
    const std::span<const Instruction> code = env.NativeInstructions();
    if (code.empty()) {
        throw Shader::RuntimeError("amp: a direct program without instructions (unreadable direct container)");
    }
    const u64 key = Shader::Ampere::NativeProgramKey(code);
    // Jump tables are read through the environment, as the Maxwell path reads them, so the
    // pipeline cache records them. Building the container checked them against constant buffer 1.
    const Shader::Ampere::Flow::ConstantReader constants = [&env](u32 offset) -> std::optional<u32> {
        return env.ReadCbufValue(1, offset);
    };
    Shader::Ampere::DirectOptions options;
    options.storage = {.base = storage_base, .count = storage_count};
    options.hooks = NativeInstructionHooks(code);
    options.host_preserves_float_specials = Shader::Ampere::HostPreservesFloatSpecials(profile, host_info);
    auto result = Shader::Ampere::TranslateDirect(inst_pool, block_pool, env, code, constants,
                                                  host_info, options);
    RescueLog& rescues = Rescues();
    const bool first = NativeFrontendMode() == NativeFrontend::DirectFirst;
    if (!result) {
        const Shader::Ampere::Error& error = result.GetError();
        if (first && (error.kind == Shader::Ampere::ErrorKind::CorruptInput ||
                      error.kind == Shader::Ampere::ErrorKind::InternalError)) {
            throw std::runtime_error(fmt::format("amp: {:016x} {}: {}", key,
                                     Shader::Ampere::NameOf(error.kind), error.message));
        }
        if (!first && rescues.First(key, 2)) {
            rescues.refused.fetch_add(1, std::memory_order_relaxed);
            LOG_WARNING(Shader, "amp: rescue {:016x} {} {} at {:#x}: {}", key,
                        Shader::Ampere::NameOf(error.kind), Shader::Ampere::NameOf(error.reason),
                        error.index == Shader::Ampere::Error::NoIndex ? 0 : error.index * 16,
                        error.message);
        }
        if (first) TraceRejectedInstruction(key, error);
        throw Shader::RuntimeError("amp: direct program {:016x} refused: {} {}", key,
                                   Shader::Ampere::NameOf(error.kind),
                                   Shader::Ampere::NameOf(error.reason));
    }
    if (!first && rescues.First(key, 3)) {
        rescues.translated.fetch_add(1, std::memory_order_relaxed);
        LOG_INFO(Shader, "amp: rescue {:016x} translated by the direct frontend", key);
    }
    return std::move(result.Value().program);
}

bool UsesNativeLocalMemory(std::span<const Instruction> native) {
    // LDL is 0x983, STL 0x387 and 0x987 (the uniform address form)
    return std::ranges::any_of(native, [](const Instruction& instruction) {
        const u32 opcode = instruction.Bits(0, 12);
        return opcode == 0x983 || opcode == 0x387 || opcode == 0x987;
    });
}

namespace {
struct ChoiceCounts {
    std::atomic<u64> direct{};
    std::atomic<u64> fallback{};
};
ChoiceCounts shader_choices, pipeline_choices;

void ReportChoices(const char* kind, ChoiceCounts& counts) {
    const u64 direct = counts.direct.exchange(0);
    const u64 fallback = counts.fallback.exchange(0);
    const u64 total = direct + fallback;
    if (total) {
        LOG_INFO(Shader, "amp: direct-first {} direct={} fallback={} rate={:.1f}%", kind,
                 direct, fallback, 100.0 * static_cast<double>(direct) / static_cast<double>(total));
    }
}
} // namespace

void NoteNativeChoice(u64 key, bool direct, std::string_view reason) {
    (direct ? shader_choices.direct : shader_choices.fallback).fetch_add(1, std::memory_order_relaxed);
    LOG_INFO(Shader, "amp: direct-first shader {:016x} {} {}", key, direct ? "direct" : "fallback", reason);
}

void NoteNativePipeline(u64 key, bool direct, std::string_view reason) {
    (direct ? pipeline_choices.direct : pipeline_choices.fallback).fetch_add(1, std::memory_order_relaxed);
    if (!direct) {
        LOG_WARNING(Shader, "amp: direct-first pipeline {:016x} retry Maxwell: {}", key, reason);
    }
}

void LogNativeFrontendSummary() {
    if (NativeFrontendMode() == NativeFrontend::DirectFirst) {
        ReportChoices("shader selections", shader_choices);
        ReportChoices("direct pipeline builds", pipeline_choices);
        return;
    }
    if (NativeFrontendMode() != NativeFrontend::Rescue) {
        return;
    }
    const RescueLog& rescues = Rescues();
    LOG_INFO(Shader,
             "amp: summary: {} programs kept for the direct frontend, {} of a stage it is not "
             "verified for, {} refused by its flow graph; {} programs translated by it, {} refused",
             rescues.kept.load(), rescues.refused_by_stage.load(), rescues.refused_by_flow.load(),
             rescues.translated.load(), rescues.refused.load());
}

} // namespace VideoCommon
