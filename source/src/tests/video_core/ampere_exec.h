// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The product's path from a Switch 2 shader (NVN2 control section and code area) to SPIR-V, for tests:
// NvnEnvironment (capture and lowering), the flow graph, TranslateProgram with its passes, EmitSPIRV.
// Nothing here decodes or rewrites instructions; a test that wants another frontend compared with this
// path gives both the same source, query and host settings.

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nvn/nvn_shader_bridge.h"
#include "video_core/nvn/nvn_shader_env.h"

namespace AmpereExec {

using Shader::Ampere::Instruction;
namespace Control2 = VideoCommon::Nvn::Control2;

constexpr int NVN_STAGE_COMPUTE = 5;
constexpr std::string_view PROFILE_TAG = "AMPPROF1";   // nvn_shader_bridge.cpp CollectCorpusProfile

/// The translation settings a run uses: the product's own (profile_<title>.bin, written by a game run
/// with NXN1X_AMP_CORPUS=1) or a stand-in made from the test's device, good for checking the harness only.
struct HostSettings {
    Shader::Profile profile{};
    Shader::HostTranslateInfo host_info{};
    u64 program_id{};
    bool product{};
};

/// Empty when the file is missing, is not a profile record, or was written by a build whose structs
/// have another size.
inline std::optional<HostSettings> LoadProductSettings(const std::filesystem::path& path) {
    static_assert(std::is_trivially_copyable_v<Shader::Profile>);
    static_assert(std::is_trivially_copyable_v<Shader::HostTranslateInfo>);
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return std::nullopt;
    }
    std::array<char, 8> tag{};
    std::array<u32, 2> sizes{};
    HostSettings settings{};
    file.read(tag.data(), tag.size());
    file.read(reinterpret_cast<char*>(sizes.data()), sizeof(sizes));
    file.read(reinterpret_cast<char*>(&settings.program_id), sizeof(settings.program_id));
    file.read(reinterpret_cast<char*>(&settings.profile), sizeof(settings.profile));
    file.read(reinterpret_cast<char*>(&settings.host_info), sizeof(settings.host_info));
    const bool same_layout = sizes[0] == sizeof(settings.profile) && sizes[1] == sizeof(settings.host_info);
    if (!file || std::string_view{tag.data(), tag.size()} != PROFILE_TAG || !same_layout) {
        return std::nullopt;
    }
    settings.product = true;
    return settings;
}

/// A shader as the bridge keeps it (nvn_eden_shader_new): the first READ_SIZE control bytes and the code area.
inline VideoCommon::Nvn::NvnShaderSource MakeSource(std::span<const u8> control, std::span<const u8> code) {
    VideoCommon::Nvn::NvnShaderSource source{};
    source.nvn2 = true;
    source.control_size = static_cast<u32>((std::min<size_t>)(control.size(), Control2::READ_SIZE));
    std::memcpy(source.control.data(), control.data(), source.control_size);
    source.nvn_stage = source.control[Control2::STAGE];
    source.code.assign(code.begin(), code.end());
    return source;
}

/// A failed shader dump or collected shader file: READ_SIZE control bytes, then the code area.
inline std::optional<VideoCommon::Nvn::NvnShaderSource> LoadSource(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    const std::vector<char> bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    if (bytes.size() <= Control2::READ_SIZE) {
        return std::nullopt;
    }
    const auto* const data = reinterpret_cast<const u8*>(bytes.data());
    if (!VideoCommon::Nvn::IsNvn2Control(data, Control2::READ_SIZE)) {
        return std::nullopt;
    }
    return MakeSource({data, Control2::READ_SIZE}, {data + Control2::READ_SIZE, bytes.size() - Control2::READ_SIZE});
}

/// A compute shader made of the given instructions: no header in front, no constants behind.
inline VideoCommon::Nvn::NvnShaderSource MakeComputeSource(std::span<const Instruction> instructions,
                                                           std::array<u32, 3> workgroup) {
    const size_t code_size = instructions.size_bytes();
    std::array<u8, Control2::READ_SIZE> control{};
    const auto put = [&control](u32 offset, u32 value) {
        std::memcpy(control.data() + offset, &value, sizeof(value));
    };
    put(0, Control2::MAGIC);
    put(4, Control2::VERSION);
    put(Control2::C1_BEGIN, static_cast<u32>(code_size));
    put(Control2::CODE_SIZE, static_cast<u32>(code_size));
    control[Control2::STAGE] = static_cast<u8>(NVN_STAGE_COMPUTE);
    for (u32 axis = 0; axis < 3; ++axis) {
        put(Control2::WORKGROUP + 4 * axis, workgroup[axis]);
    }
    const auto* const code = reinterpret_cast<const u8*>(instructions.data());
    return MakeSource(control, {code, code_size});
}

/// The constant buffers a run gives the program, by bank (0 the c0 driver segment, 3 + r uniform buffer
/// slot r), as 32-bit words. The translation's queries and the run's uniform buffers read the same words.
class ConstantBanks {
public:
    void Set(u32 bank, u32 offset, u32 value) {
        std::vector<u32>& words = banks[bank];
        const size_t index = offset / sizeof(u32);
        if (words.size() <= index) {
            words.resize(index + 1);
        }
        words[index] = value;
    }

    [[nodiscard]] u32 Word(u32 bank, u32 offset) const {
        const auto it = banks.find(bank);
        const size_t index = offset / sizeof(u32);
        return it != banks.end() && index < it->second.size() ? it->second[index] : 0;
    }

    /// The bank's bytes, zero filled to `size`.
    [[nodiscard]] std::vector<u8> Image(u32 bank, size_t size) const {
        std::vector<u8> image(size);
        const auto it = banks.find(bank);
        if (it != banks.end()) {
            std::memcpy(image.data(), it->second.data(), (std::min)(size, it->second.size() * sizeof(u32)));
        }
        return image;
    }

    [[nodiscard]] nvn_eden_query Query() {
        nvn_eden_query query{};
        query.user = this;
        query.cbuf = [](void* user, int, uint32_t bank, uint32_t offset) -> uint32_t {
            return static_cast<const ConstantBanks*>(user)->Word(bank, offset);
        };
        query.texture = [](void*, uint32_t, int*, int*) -> int { return 0; };
        query.is_gpu_ptr = [](void*, uint64_t) -> int { return 0; };
        query.read_gpu_u64 = [](void*, uint64_t) -> uint64_t { return 0; };
        return query;
    }

private:
    std::map<u32, std::vector<u32>> banks;
};

struct Translation {
    std::vector<u32> spirv;
    Shader::Info info{};
    bool has_mapped_compute_range{};
    std::array<u32, 3> workgroup{};
    u64 program_hash{};   // GenericEnvironment::Analyze, the key the product's caches use
    std::string error;    // empty when SPIR-V came out

    [[nodiscard]] explicit operator bool() const noexcept {
        return error.empty();
    }
};

/// The steps of PipelineCache::NvnComputePipeline / CreateComputePipeline up to the SPIR-V words. A graphics
/// stage is translated on its own, with default runtime information: its SPIR-V is comparable between
/// frontends run through here, not with the module of a product pipeline.
inline Translation TranslateLegacy(const VideoCommon::Nvn::NvnShaderSource& source, const nvn_eden_query* query,
                                   const HostSettings& settings, std::optional<u32> mapped_c0 = std::nullopt) {
    Translation result{};
    try {
        VideoCommon::Nvn::NvnEnvironment env{source, query};
        if (mapped_c0) {
            env.nvn2_buffer_fetches.emplace(Shader::Environment::NvnC0RangeTag | *mapped_c0,
                                            Shader::TexelScalar::Uint);
        }
        result.program_hash = env.Analyze().value_or(0);
        Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
        Shader::ObjectPool<Shader::IR::Block> block_pool{32};
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
        // The flow graph starts where the product's two paths start it: compute at the environment's start
        // (CreateComputePipeline), a graphics stage past its program header (CreateGraphicsPipeline).
        const bool compute = env.ShaderStage() == Shader::Stage::Compute;
        const u32 flow_start = env.StartAddress() + (compute ? 0U : static_cast<u32>(sizeof(Shader::ProgramHeader)));
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, flow_start};
        Shader::IR::Program program = Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, settings.host_info,
                                                                        Shader::Maxwell::ComputeStorageBufferLayout{});
        result.workgroup = program.workgroup_size;
        result.has_mapped_compute_range = program.has_mapped_compute_range;
        if (program.stage == Shader::Stage::Compute) {
            result.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, program);
        } else {
            Shader::Backend::Bindings bindings{};
            result.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, Shader::RuntimeInfo{}, program, bindings);
        }
        result.info = program.info;
    } catch (const std::exception& e) {
        result.error = e.what();
        if (result.error.empty()) {
            result.error = "exception without a message";
        }
    }
    return result;
}

} // namespace AmpereExec
