// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Switch 2 shader files for the direct frontend's tests: the instruction area and the constants behind it,
// as the files of NXN1X_FAILED_SHADER_DUMP and NXN1X_AMP_CORPUS hold them. Nothing here lowers or captures.

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "video_core/nvn/nvn_shader_env.h"

namespace AmpereDirect {

using Shader::Ampere::Instruction;
namespace Control2 = VideoCommon::Nvn::Control2;

constexpr int NVN_STAGE_COMPUTE = 5;

struct CorpusProgram {
    std::string name;
    int stage{};
    std::vector<Instruction> code;
    std::vector<u8> c1;
    /// The control section and the bytes in front of the instructions, as the file holds them.
    std::vector<u8> control;
    std::vector<u8> header;
    u32 c1_begin{};
};

inline u32 WordAt(std::span<const u8> bytes, size_t offset) {
    u32 word{};
    std::memcpy(&word, bytes.data() + offset, sizeof(word));
    return word;
}

/// Empty when the file is not an NVN2 shader file whose boundaries hold.
inline std::optional<CorpusProgram> ParseCorpusProgram(std::span<const u8> bytes, std::string name) {
    if (bytes.size() <= Control2::READ_SIZE || !VideoCommon::Nvn::IsNvn2Control(bytes.data(), Control2::READ_SIZE)) {
        return std::nullopt;
    }
    const std::span<const u8> code = bytes.subspan(Control2::READ_SIZE);
    const u32 c1_begin = WordAt(bytes, Control2::C1_BEGIN);
    const u32 code_size = WordAt(bytes, Control2::CODE_SIZE);
    const int stage = bytes[Control2::STAGE];
    const u32 begin = stage == NVN_STAGE_COMPUTE ? 0 : Control2::GRAPHICS_HEADER;
    if (code_size != code.size() || c1_begin > code_size || begin > c1_begin || (c1_begin - begin) % sizeof(Instruction) != 0) {
        return std::nullopt;
    }
    CorpusProgram program;
    program.name = std::move(name);
    program.stage = stage;
    program.code.resize((c1_begin - begin) / sizeof(Instruction));
    if (!program.code.empty()) {
        std::memcpy(program.code.data(), code.data() + begin, c1_begin - begin);
    }
    program.c1.assign(code.begin() + c1_begin, code.end());
    program.control.assign(bytes.begin(), bytes.begin() + Control2::READ_SIZE);
    program.header.assign(code.begin(), code.begin() + begin);
    program.c1_begin = c1_begin;
    return program;
}

/// The program as the direct frontend keeps it. A file does not say where the code was in guest memory.
inline Shader::Ampere::NativeProgram ToNative(const CorpusProgram& program) {
    Shader::Ampere::NativeProgram native;
    native.stage = VideoCommon::Nvn::StageFromNvn(program.stage);
    native.control = program.control;
    native.header = program.header;
    native.code_begin = static_cast<u32>(program.header.size());
    native.code = program.code;
    native.constants_begin = program.c1_begin;
    native.constants = program.c1;
    return native;
}

inline std::vector<u8> ReadFile(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    const std::vector<char> bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    return {bytes.begin(), bytes.end()};
}

/// Every shader file of the folders NXN1X_AMP_DUMPS names (separated by ';'), each content once, in the order of the file names.
inline std::vector<CorpusProgram> LoadCorpus(std::string_view folders) {
    std::vector<std::filesystem::path> files;
    while (!folders.empty()) {
        const size_t end = folders.find(';');
        const std::string_view folder = folders.substr(0, end);
        folders.remove_prefix(end == std::string_view::npos ? folders.size() : end + 1);
        if (folder.empty()) {
            continue;
        }
        for (const auto& entry : std::filesystem::directory_iterator{std::filesystem::path{folder}}) {
            const std::string name = entry.path().filename().string();
            if (entry.is_regular_file() && entry.path().extension() == ".bin" && !name.starts_with("profile_")) {
                files.push_back(entry.path());
            }
        }
    }
    std::ranges::sort(files, {}, [](const std::filesystem::path& path) { return path.filename().string(); });
    std::vector<CorpusProgram> programs;
    std::set<std::pair<u64, size_t>> seen;
    for (const std::filesystem::path& file : files) {
        const std::vector<u8> bytes = ReadFile(file);
        if (bytes.empty()) {
            continue;
        }
        const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (!seen.emplace(hash, bytes.size()).second) {
            continue;
        }
        if (std::optional<CorpusProgram> program = ParseCorpusProgram(bytes, file.filename().string())) {
            programs.push_back(std::move(*program));
        }
    }
    return programs;
}

/// The words of an instruction as the tools print them: the high word first.
inline std::string HexOf(const Instruction& instruction) {
    return fmt::format("{:08x}{:08x}{:08x}{:08x}", instruction.words[3], instruction.words[2], instruction.words[1], instruction.words[0]);
}

/// An instruction from the text HexOf gives.
inline Instruction FromHex(std::string_view text) {
    Instruction instruction{};
    for (size_t word = 0; word < 4 && text.size() >= 32; ++word) {
        instruction.words[3 - word] = static_cast<u32>(std::strtoul(std::string{text.substr(word * 8, 8)}.c_str(), nullptr, 16));
    }
    return instruction;
}

} // namespace AmpereDirect
