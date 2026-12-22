// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What the shared translator (Maxwell frontend, IR passes, SPIR-V backend) makes of Switch 1 programs today,
// written down so that a later change to the shared parts can be compared with it. The programs come from a
// recipe cache file the product wrote (vulkan.sw1.v<n>.bin). The file is only read here, and not with the
// product's loader, which deletes a file it does not accept: give the test a copy all the same.

#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "ampere_exec.h"
#include "ampere_exec_record.h"
#include "ampere_exec_vulkan.h"
#include "common/cityhash.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/shader_environment.h"

namespace {
using namespace AmpereExec;

constexpr std::array<char, 8> RECIPE_MAGIC{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};   // vk_pipeline_cache.cpp
constexpr size_t PROGRAMS = 6;   // Maxwell3D::Regs::MaxShaderProgram: vertex A, vertex B, two tessellation, geometry, fragment
constexpr size_t VERTEX_A = 0;
constexpr size_t VERTEX_B = 1;
constexpr const char* RUNTIME = "stage of its recipe, default runtime information";

/// One record of the cache file: a compute program, or the programs of a graphics pipeline in stage order.
struct Recipe {
    std::vector<VideoCommon::FileEnvironment> envs;
    std::vector<u64> env_hashes;                 // of each environment's bytes in the file
    std::array<u64, PROGRAMS> unique_hashes{};   // the product's hash of each program's code; compute keeps it in [0]
    bool compute{};
};

struct StageResult {
    size_t program{};
    Shader::Stage stage{};
    u64 unique_hash{};
    u64 env_hash{};
    std::vector<u32> spirv;
    std::string error;
};

std::string ErrorText(const std::exception& e) {
    const std::string text = e.what();
    return text.empty() ? "exception without a message" : text;
}

/// The environment at the file's position, with the hash of the bytes it was read from.
VideoCommon::FileEnvironment ReadEnvironment(std::ifstream& file, u64& hash) {
    const std::streampos begin = file.tellg();
    VideoCommon::FileEnvironment env;
    env.Deserialize(file);
    const std::streampos end = file.tellg();
    std::vector<char> bytes(static_cast<size_t>(end - begin));
    file.seekg(begin);
    file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    hash = Common::CityHash64(bytes.data(), bytes.size());
    return env;
}

/// As VideoCommon::LoadPipelines reads a record: the environments, then the pipeline key.
Recipe ReadRecipe(std::ifstream& file) {
    Recipe recipe{};
    u32 num_envs{};
    file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
    for (u32 index = 0; index < num_envs; ++index) {
        u64 hash{};
        recipe.envs.push_back(ReadEnvironment(file, hash));
        recipe.env_hashes.push_back(hash);
    }
    recipe.compute = !recipe.envs.empty() && recipe.envs.front().ShaderStage() == Shader::Stage::Compute;
    if (recipe.compute) {
        Vulkan::ComputePipelineCacheKey key{};
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        recipe.unique_hashes[0] = key.unique_hash;
    } else {
        Vulkan::GraphicsPipelineCacheKey key{};
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        recipe.unique_hashes = key.unique_hashes;
    }
    return recipe;
}

/// The steps of PipelineCache::CreateComputePipeline up to the SPIR-V words, without a title's storage layout.
StageResult TranslateCompute(Recipe& recipe, const HostSettings& settings) {
    VideoCommon::FileEnvironment& env = recipe.envs.front();
    StageResult result{0, env.ShaderStage(), recipe.unique_hashes[0], recipe.env_hashes.front(), {}, {}};
    try {
        Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
        Shader::ObjectPool<Shader::IR::Block> block_pool{32};
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, env.StartAddress()};
        Shader::IR::Program program = Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, settings.host_info);
        result.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, program);
    } catch (const std::exception& e) {
        result.error = ErrorText(e);
    }
    return result;
}

/// The steps of PipelineCache::CreateGraphicsPipeline up to the SPIR-V words: the stages in order, vertex A merged
/// into vertex B, one set of bindings for the pipeline. The runtime information is the default one, not the one the
/// product makes from the pipeline key, and no layer passthrough stage is generated.
std::vector<StageResult> TranslateGraphics(Recipe& recipe, const HostSettings& settings) {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    std::array<Shader::IR::Program, PROGRAMS> programs;
    std::vector<StageResult> results;
    const bool uses_vertex_a = recipe.unique_hashes[VERTEX_A] != 0;
    const bool uses_vertex_b = recipe.unique_hashes[VERTEX_B] != 0;
    size_t env_index{};
    bool failed{};
    for (size_t index = 0; index < PROGRAMS && env_index < recipe.envs.size(); ++index) {
        if (recipe.unique_hashes[index] == 0) {
            continue;
        }
        VideoCommon::FileEnvironment& env = recipe.envs[env_index];
        results.push_back({index, env.ShaderStage(), recipe.unique_hashes[index], recipe.env_hashes[env_index], {}, {}});
        ++env_index;
        if (failed) {
            results.back().error = "an earlier stage of the recipe failed";
            continue;
        }
        try {
            const u32 start = static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader));
            Shader::Maxwell::Flow::CFG cfg{env, flow_pool, start, index == VERTEX_A};
            Shader::IR::Program program = Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, settings.host_info);
            programs[index] = uses_vertex_a && index == VERTEX_B
                                  ? Shader::Maxwell::MergeDualVertexPrograms(programs[VERTEX_A], program, env, settings.host_info)
                                  : std::move(program);
        } catch (const std::exception& e) {
            results.back().error = ErrorText(e);
            failed = true;
        }
    }
    Shader::Backend::Bindings bindings{};
    for (StageResult& result : results) {
        if (failed || (uses_vertex_a && uses_vertex_b && result.program == VERTEX_A)) {
            continue;   // vertex A leaves as part of vertex B
        }
        try {
            result.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, Shader::RuntimeInfo{}, programs[result.program], bindings);
        } catch (const std::exception& e) {
            result.error = ErrorText(e);
            failed = true;
        }
    }
    return results;
}

std::string JsonRecord(size_t recipe, const StageResult& result, bool product) {
    return fmt::format("{{\"recipe\":{},\"program\":{},\"stage\":{},\"unique_hash\":\"{:016x}\",\"env_hash\":\"{:016x}\",\"runtime\":\"{}\","
                       "\"profile\":\"{}\",\"error\":{},{}}}",
                       recipe, result.program, static_cast<u32>(result.stage), result.unique_hash, result.env_hash, RUNTIME,
                       product ? "product" : "stand-in", JsonText(result.error), ModuleJson(result.spirv));
}
} // Anonymous namespace

/// Run on request: ampere_tests "[.s1_baseline]", with NXN1X_S1_CACHE naming a copy of a Switch 1 recipe cache
/// file and NXN1X_S1_BASELINE_OUT the records file. NXN1X_AMP_PROFILE gives the product's settings as for the
/// Switch 2 records; the switch only Switch 2 programs get (nvn2_gmem_map) is cleared.
TEST_CASE("Switch 1 shared translator baseline records", "[.s1_baseline]") {
    const char* const cache_path = std::getenv("NXN1X_S1_CACHE");
    const char* const out_path = std::getenv("NXN1X_S1_BASELINE_OUT");
    if (cache_path == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_S1_CACHE and NXN1X_S1_BASELINE_OUT");
    }
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    settings->host_info.nvn2_gmem_map = false;

    std::ifstream file{cache_path, std::ios::binary | std::ios::ate};
    REQUIRE(file.is_open());
    const std::streampos end = file.tellg();
    file.seekg(0, std::ios::beg);
    file.exceptions(std::ifstream::failbit | std::ifstream::badbit);
    std::array<char, 8> magic{};
    u32 cache_version{};
    file.read(magic.data(), magic.size());
    file.read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
    REQUIRE(magic == RECIPE_MAGIC);

    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    std::set<std::vector<u64>> seen;
    size_t recipes{};
    size_t stages{};
    size_t translated{};
    while (file.tellg() != end) {
        Recipe recipe = ReadRecipe(file);
        ++recipes;
        if (recipe.envs.empty() || !seen.insert(recipe.env_hashes).second) {
            continue;   // the same programs with the same recorded values, under another pipeline state
        }
        const std::vector<StageResult> results = recipe.compute ? std::vector{TranslateCompute(recipe, *settings)}
                                                                : TranslateGraphics(recipe, *settings);
        for (const StageResult& result : results) {
            ++stages;
            translated += result.error.empty() && !result.spirv.empty() ? 1 : 0;
            // Each record reaches the file before the next recipe starts, so a stalled one is the one after the last record.
            out << JsonRecord(seen.size(), result, settings->product) << std::endl;
        }
    }
    out << fmt::format("{{\"summary\":true,\"cache_version\":{},\"recipes\":{},\"distinct_recipes\":{},\"stages\":{},\"modules\":{}}}\n",
                       cache_version, recipes, seen.size(), stages, translated);
    INFO(recipes << " recipes, " << seen.size() << " distinct, " << stages << " stages, " << translated << " modules");
    REQUIRE(recipes > 0);
    REQUIRE(out.good());
}
