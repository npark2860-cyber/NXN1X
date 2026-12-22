// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs the product's capture and lowering on shader dump files and prints one JSON line a program:
// where the capture stopped, whether the lowering took the program, and the recipe hash the shader
// cache would key it with. The capture loop follows GenericEnvironment::LowerNativeCode for a
// program kept in host memory; everything it calls is the product's own code. Not replicated:
// the trap guard check (it needs the draw's constant buffers) and the per-title lowering switches
// (no title is running; NXN1X_TEX_SPLIT, NXN1X_SURF_1D and NXN1X_EXT_FORMS force them).
//
// Not part of the product build: amp_legacy.py builds and runs it.

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "shader_recompiler/program_header.h"
#include "video_core/native_lowering.h"
#include "video_core/nvn/nvn_shader_env.h"

namespace {

using Shader::Ampere::Instruction;
using Shader::Ampere::ProgramCaptureState;

namespace Control2 = VideoCommon::Nvn::Control2;

constexpr int StageGeometry = 2;
constexpr int StageTessellationControl = 3;
constexpr int StageTessellationEvaluation = 4;
constexpr int StageCompute = 5;

struct Probe {
    int stage{};
    size_t area_instructions{};
    size_t captured{};
    const char* capture = "code_end";
    size_t traps{};
    bool lowered{};
    std::string error;
    size_t error_index{};
    u32 error_opcode{};
    size_t lowered_instructions{};
    u64 program_key{};
    u64 recipe_hash{};
};

std::vector<u8> ReadFile(const char* path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

Shader::Ampere::TessellationStage TessellationOf(int stage) {
    if (stage == StageTessellationControl) {
        return Shader::Ampere::TessellationStage::Control;
    }
    if (stage == StageTessellationEvaluation) {
        return Shader::Ampere::TessellationStage::Evaluation;
    }
    return Shader::Ampere::TessellationStage::None;
}

// The product reads on to the end of the code area, constant data included, until the capture ends.
std::vector<Instruction> Capture(const std::vector<u8>& code, size_t header_size, Probe& probe) {
    std::vector<Instruction> native;
    ProgramCaptureState capture;
    for (u32 index = 0; index < ProgramCaptureState::MaximumInstructions; ++index) {
        const size_t offset = header_size + index * sizeof(Instruction);
        if (offset + sizeof(Instruction) > code.size()) {
            break;
        }
        Instruction instruction;
        std::memcpy(&instruction, code.data() + offset, sizeof(instruction));
        native.push_back(instruction);
        const auto status = capture.Observe(instruction, index);
        if (status == ProgramCaptureState::Result::InvalidTarget) {
            probe.capture = "invalid_target";
            break;
        }
        if (status == ProgramCaptureState::Result::Complete) {
            probe.capture = "complete";
            break;
        }
    }
    probe.captured = native.size();
    return native;
}

bool Run(const char* path, Probe& probe) {
    const std::vector<u8> file = ReadFile(path);
    if (file.size() <= Control2::READ_SIZE) {
        return false;
    }
    const std::vector<u8> code(file.begin() + Control2::READ_SIZE, file.end());
    probe.stage = file[Control2::STAGE];
    const size_t header_size = probe.stage == StageCompute ? 0 : Control2::GRAPHICS_HEADER;
    u32 c1_begin{};
    std::memcpy(&c1_begin, file.data() + Control2::C1_BEGIN, sizeof(c1_begin));
    if (c1_begin > code.size() || c1_begin < header_size) {
        return false;
    }
    probe.area_instructions = (c1_begin - header_size) / sizeof(Instruction);

    const std::vector<Instruction> native = Capture(code, header_size, probe);
    if (native.empty() || std::strcmp(probe.capture, "invalid_target") == 0) {
        return true;
    }
    const std::vector<u32> traps = VideoCommon::NativeTrapOffsets(native);
    probe.traps = traps.size();
    probe.program_key = Shader::Ampere::NativeProgramKey(native);
    const VideoCommon::NativeLoweringInputs inputs{.geometry = probe.stage == StageGeometry,
                                                   .tessellation_stage = TessellationOf(probe.stage),
                                                   .native_code_address = header_size};
    Shader::Ampere::LoweredProgram lowered = VideoCommon::LowerNativeProgram(native, inputs);
    probe.lowered = static_cast<bool>(lowered);
    if (!lowered) {
        probe.error = lowered.error;
        probe.error_index = lowered.error_offset / sizeof(Instruction);
        probe.error_opcode = probe.error_index < native.size() ? native[probe.error_index].Bits(0, 12) : 0;
        return true;
    }
    probe.lowered_instructions = lowered.instructions.size();
    Shader::ProgramHeader sph{};
    if (header_size != 0 && code.size() >= sizeof(sph)) {
        std::memcpy(&sph, code.data(), sizeof(sph));
    }
    const auto result = VideoCommon::MakeLoweredNativeCode(native, sph, static_cast<u32>(header_size), traps, lowered);
    probe.recipe_hash = VideoCommon::NativeShaderHash(result->code);
    return true;
}

const char* BaseName(const char* path) {
    const char* name = path;
    for (const char* at = path; *at != 0; ++at) {
        if (*at == '/' || *at == '\\') {
            name = at + 1;
        }
    }
    return name;
}

void Print(const char* path, const Probe& probe) {
    std::printf("{\"file\":\"%s\",\"stage\":%d,\"area_instructions\":%zu,\"captured\":%zu,\"capture\":\"%s\","
                "\"traps\":%zu,\"lowered\":%s,\"error\":\"%s\",\"error_index\":%zu,\"error_opcode\":\"0x%03x\","
                "\"lowered_instructions\":%zu,\"program_key\":\"%016llx\",\"recipe_hash\":\"%016llx\"}\n",
                BaseName(path), probe.stage, probe.area_instructions, probe.captured, probe.capture, probe.traps,
                probe.lowered ? "true" : "false", probe.error.c_str(), probe.error_index, probe.error_opcode,
                probe.lowered_instructions, static_cast<unsigned long long>(probe.program_key),
                static_cast<unsigned long long>(probe.recipe_hash));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: amp_legacy_probe <dump.bin>...\n");
        return 2;
    }
    int unreadable = 0;
    for (int index = 1; index < argc; ++index) {
        Probe probe;
        if (!Run(argv[index], probe)) {
            std::fprintf(stderr, "%s: not a shader dump\n", argv[index]);
            ++unreadable;
            continue;
        }
        Print(argv[index], probe);
    }
    return unreadable == 0 ? 0 : 1;
}
