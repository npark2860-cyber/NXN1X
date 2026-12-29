// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/object_pool.h"

namespace Shader {
class Environment;
struct HostTranslateInfo;
struct Profile;
struct ProgramHeader;
} // namespace Shader

namespace Shader::Ampere {
struct InstructionHook;
struct LoweredProgram;
struct NativeProgram;
enum class TessellationStage;
} // namespace Shader::Ampere

namespace VideoCommon {

/// A native (Switch 2) program after capture and lowering to Maxwell code. The shader cache keeps
/// it so the environments built for the program's pipelines don't capture and lower it again.
struct LoweredNativeCode {
    u64 native_program_key{};
    /// Shader header, lowered instructions with Maxwell scheduling words, then the native
    /// address map (what the environment's `code` used to be filled with).
    std::vector<u64> code;
    std::vector<Shader::Ampere::Instruction> trap_prefix;
    /// Bytes of the native program that were read, header included.
    size_t source_size{};
    /// Constant buffer holding the texture handles if the program requires one, otherwise ~0U
    /// (the engine's register value is used).
    u32 texture_bound = ~0U;
    /// amp rescue: the instructions the direct frontend translates; `code` then holds the
    /// program's direct container in place of lowered code. Empty for a lowered program.
    std::vector<Shader::Ampere::Instruction> direct;
};

/// The explicit diagnostic override is process-wide. The UI selection is per game.
enum class NativeFrontend : u8 {
    /// Lowered to Maxwell code, as before the direct frontend. The default.
    Legacy,
    /// Lowered first; a program the lowering refuses goes to the direct frontend.
    Rescue,
    /// NVN2 tries the strict direct frontend before falling back to Maxwell.
    DirectFirst,
};

[[nodiscard]] NativeFrontend NativeFrontendMode();
[[nodiscard]] bool TraceNativeRejections();

/// Counts actual NVN2 choices. A retry is counted separately from a shader refusal.
void NoteNativeChoice(u64 key, bool direct, std::string_view reason);
void NoteNativePipeline(u64 key, bool direct, std::string_view reason);

/// What the lowering of a native program takes besides its instructions
struct NativeLoweringInputs {
    bool geometry{};
    bool compute{};
    Shader::Ampere::TessellationStage tessellation_stage{};
    /// Where the code is in guest memory. Only programs loading their own address read it (see
    /// LoadsProgramCounter).
    u64 native_code_address{};
};

/// texsplit: whether this boot lowers unpacked TEX as the hardware reads it (lower_to_maxwell.h
/// tex_split). The titles that have it so far; NXN1X_TEX_SPLIT=0 or 1 forces it for any title.
[[nodiscard]] bool NativeTexSplit();
// surf1d: bindless surface accesses on 1D/buffer/1D array surfaces are lowered (per title;
// NXN1X_SURF_1D=0/1 overrides).
[[nodiscard]] bool NativeSurface1D();
// TLD .LL and TXQ/SUST with a uniform handle, USHF.S32 and IMAD
// with -Rc (per title; NXN1X_EXT_FORMS=0/1 overrides).
[[nodiscard]] bool NativeExtendedForms();

/// Byte offsets of the trap instructions, whose guards the caller verifies before lowering
[[nodiscard]] std::vector<u32> NativeTrapOffsets(
    std::span<const Shader::Ampere::Instruction> native);

/// Whether the lowering puts the address of the code into it: geometry programs loading the
/// program counter
[[nodiscard]] bool LoadsProgramCounter(std::span<const Shader::Ampere::Instruction> native,
                                       bool geometry);

/// Lowers a captured native program. It depends on its instructions, `inputs` and this build's
/// lowering (see ShaderCacheV2::LoweringStamp) alone, so it can run again without guest memory.
[[nodiscard]] Shader::Ampere::LoweredProgram LowerNativeProgram(
    std::span<const Shader::Ampere::Instruction> native, const NativeLoweringInputs& inputs);

/// Applies the fix-ups for single programs to a successful lowering and lays it out as an
/// environment's code: the shader header, the lowered instructions with a Maxwell scheduling word
/// before every fourth word, one zero word, then the native address map. `verified_traps` are
/// those the program was lowered with (NativeTrapOffsets). The fix-ups change `lowered`.
[[nodiscard]] std::shared_ptr<LoweredNativeCode> MakeLoweredNativeCode(
    std::span<const Shader::Ampere::Instruction> native, const Shader::ProgramHeader& sph,
    u32 header_size, std::span<const u32> verified_traps, Shader::Ampere::LoweredProgram& lowered);

/// The shader hash of lowered native code (frame dump "shaders", pipeline cache keys), with a
/// version tag that isolates this experimental ABI. A direct container has a tag of its own.
[[nodiscard]] u64 NativeShaderHash(std::span<const u64> code);

/// amp rescue: keeps a program the lowering refused for the direct frontend, `code` being its
/// direct container. Null when the direct frontend's flow graph refuses it as well, or its
/// texture handles are in two constant buffers. `lowering_error` is the lowering's refusal.
[[nodiscard]] std::shared_ptr<LoweredNativeCode> MakeDirectNativeCode(
    const Shader::Ampere::NativeProgram& program, std::span<const u32> verified_traps,
    std::string_view lowering_error, bool direct_first = false);

/// amp rescue: MakeDirectNativeCode for the stages the GPU tests run the direct frontend's output
/// in (compute, vertex, fragment); null for another stage.
[[nodiscard]] std::shared_ptr<LoweredNativeCode> KeepForRescue(
    const Shader::Ampere::NativeProgram& program, std::span<const u32> verified_traps,
    std::string_view lowering_error);

/// Translates a program an environment keeps for the direct frontend (IsDirectNativeProgram).
/// `storage_base` and `storage_count` place a compute program's storage buffer table, zero for
/// the environment's own. A refusal throws Shader::RuntimeError: the pipeline then fails as the
/// lowering's refusal made it fail before.
[[nodiscard]] Shader::IR::Program TranslateDirectNative(
    Shader::ObjectPool<Shader::IR::Inst>& inst_pool,
    Shader::ObjectPool<Shader::IR::Block>& block_pool, Shader::Environment& env,
    const Shader::HostTranslateInfo& host_info, const Shader::Profile& profile, u32 storage_base = 0,
    u32 storage_count = 0);

/// The approved per-program exceptions of the direct frontend: the IR the lowering's fix-ups for
/// single programs (MakeLoweredNativeCode) add, in front of the same native instruction.
[[nodiscard]] std::vector<Shader::Ampere::InstructionHook> NativeInstructionHooks(
    std::span<const Shader::Ampere::Instruction> native);

/// Whether a native program loads or stores local memory (LDL, STL).
[[nodiscard]] bool UsesNativeLocalMemory(std::span<const Shader::Ampere::Instruction> native);

/// The counts of the direct frontend's work this boot, for the log at exit.
void LogNativeFrontendSummary();

} // namespace VideoCommon
