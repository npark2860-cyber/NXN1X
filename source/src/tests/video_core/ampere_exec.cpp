// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ampere_exec.h"
#include "ampere_exec_record.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_vulkan.h"

namespace {
using namespace AmpereExec;

constexpr u32 STORAGE_TABLE = 0x310;   // c0: the compute storage buffer table (Environment::NvnComputeStorageBufferBase)
constexpr u64 STORAGE_ADDRESS = 0x1'4000'0000ULL;
constexpr u32 STORAGE_BYTES = 0x100;
constexpr u32 ADDEND_BANK = 3;
constexpr u32 ADDEND_OFFSET = 0x10;
constexpr u32 IMMEDIATE = 0x1234;

// R0:R1 = the first storage table entry's address, R3 = c3[0x10]; word 1 of that buffer = word 0 + R3 + 0x1234.
// The forms are the ones the collected compute programs use; STG is filled in from the lowering's decoder.
constexpr std::array PROGRAM{
    Instruction{{0xff007624, 0x0000c400, 0x078e00ff, 0x000fe400}},   // MOV R0, c0[0x310]
    Instruction{{0xff017624, 0x0000c500, 0x078e00ff, 0x000fe400}},   // MOV R1, c0[0x314]
    Instruction{{0xff037624, 0x00c00400, 0x078e00ff, 0x000fe400}},   // MOV R3, c3[0x10]
    Instruction{{0x00027381, 0x00000000, 0x001ea900, 0x000ea200}},   // LDG.E R2, [R0.64]
    Instruction{{0x02027210, 0x00000003, 0x07ffe0ff, 0x000fe200}},   // IADD3 R2, R2, R3, RZ
    Instruction{{0x02027810, IMMEDIATE, 0x07ffe0ff, 0x000fe200}},    // IADD3 R2, R2, 0x1234, RZ
    Instruction{{0x00007386, 0x00000402, 0x0010a900, 0x000fe200}},   // STG.E [R0.64+0x4], R2
    Instruction{{0x0000794d, 0x00000000, 0x03800000, 0x000fea00}},   // EXIT
    Instruction{{0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}},   // BRA to itself, as compilers end a program
};

/// One buffer per descriptor, at the binding the product's layout gives it. Empty when the program needs
/// something this harness does not bind.
std::string JsonRecord(const std::string& file, int stage, bool product, const Translation& translation) {
    // A graphics stage's module here is the stage alone under default runtime information, not a pipeline's.
    const char* const runtime = stage == NVN_STAGE_COMPUTE ? "compute" : "stage alone, default runtime information";
    return fmt::format("{{\"file\":{},\"stage\":{},\"runtime\":\"{}\",\"profile\":\"{}\",\"program_hash\":\"{:016x}\",\"error\":{},{}}}",
                       JsonText(file), stage, runtime, product ? "product" : "stand-in", translation.program_hash, JsonText(translation.error),
                       ModuleJson(translation ? std::span<const u32>{translation.spirv} : std::span<const u32>{}));
}

std::vector<std::filesystem::path> ShaderFilesIn(const std::filesystem::path& folder) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator{folder}) {
        const std::string name = entry.path().filename().string();
        if (entry.is_regular_file() && entry.path().extension() == ".bin" && !name.starts_with("profile_")) {
            files.push_back(entry.path());
        }
    }
    std::ranges::sort(files);
    return files;
}

} // namespace

/// Checks the harness end to end: a compute program goes through the product's capture, lowering, passes
/// and SPIR-V backend, runs on the GPU, and its store shows the value the instructions compute.
TEST_CASE("Ampere compute program runs through the product path on the GPU", "[video_core][ampere][amp_exec]") {
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const HostSettings settings = ChooseSettings(device.get()).value();
    INFO("device " << device->Properties().deviceName << ", " << (settings.product ? "product profile" : "stand-in profile"));
    const VideoCommon::Nvn::NvnShaderSource source = MakeComputeSource(PROGRAM, {1, 1, 1});
    for (const u32 input : {0U, 0x1000U, 0xfffffff0U}) {
        for (const u32 addend : {0U, 0x00010000U}) {
            ConstantBanks banks;
            banks.Set(0, STORAGE_TABLE, static_cast<u32>(STORAGE_ADDRESS));
            banks.Set(0, STORAGE_TABLE + 4, static_cast<u32>(STORAGE_ADDRESS >> 32));
            banks.Set(0, STORAGE_TABLE + 8, STORAGE_BYTES);
            banks.Set(ADDEND_BANK, ADDEND_OFFSET, addend);
            const nvn_eden_query query = banks.Query();
            const Translation translation = TranslateLegacy(source, &query, settings);
            REQUIRE(translation.error == "");
            const ModuleSummary module = Summarize(translation.spirv);
            REQUIRE(module.valid);
            REQUIRE(module.resources == LayoutOf(translation.info));
            REQUIRE(translation.info.storage_buffers_descriptors.size() == 1);

            std::vector<u8> storage(STORAGE_BYTES);
            std::memcpy(storage.data(), &input, sizeof(input));
            std::vector<BoundBuffer> buffers = BuffersFor(translation.info, banks, storage);
            REQUIRE_FALSE(buffers.empty());
            REQUIRE(device->Run(translation.spirv, buffers, {1, 1, 1}) == "");
            const std::vector<u8>& result = buffers.back().data;
            REQUIRE(WordAt(result, 0) == input);
            REQUIRE(WordAt(result, 4) == input + addend + IMMEDIATE);
        }
    }
}

TEST_CASE("NVN2 packed storage range can reach a second physical allocation", "[amp_sparse]") {
    std::string why;
    const auto device = ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    auto settings = ChooseSettings(device.get()).value();
    if (!settings.profile.support_int64 || !settings.host_info.support_int64) {
        SKIP("requires a 64-bit shader profile");
    }
    auto code = PROGRAM;
    // Access the second page using the guest LDG/STG immediate byte displacement.
    code[0].words[1] = (25U << 22); // packed vertex bank in c17 at 0x100
    code[1].words[1] = (25U << 22) + 0x100;
    code[2].words[1] = (25U << 22) + 0x300;
    code[3].words[1] = 0x10000U << 8;
    code[6].words[1] += 0x10000U << 8;
    ConstantBanks banks;
    banks.Set(17, 0x100, static_cast<u32>(STORAGE_ADDRESS));
    banks.Set(17, 0x104, static_cast<u32>(STORAGE_ADDRESS >> 32));
    banks.Set(17, 0x108, 2 * 65536);
    banks.Set(17, 0x10c, 7);
    auto query = banks.Query();
    query.is_gpu_ptr = [](void*, uint64_t addr) -> int { return addr == STORAGE_ADDRESS; };
    const auto source = MakeComputeSource(code, {1, 1, 1});
    for (int mode : {0, 1, 2}) {
        settings.host_info.nvn2_gmem_map = mode != 0;
        settings.host_info.max_per_stage_descriptor_storage_buffers = mode == 2 ? 1 : 16;
        const auto result = TranslateLegacy(source, &query, settings);
        REQUIRE(result.error == "");
        REQUIRE(Summarize(result.spirv).valid);
        const auto& buffers = result.info.storage_buffers_descriptors;
        INFO("mode=" << mode << " global=" << result.info.uses_global_memory);
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(buffers.front().cbuf_index == 17);
        REQUIRE(buffers.front().cbuf_offset == 0x100);
        REQUIRE(buffers.front().is_written);
        if (mode == 1) {
            CHECK(buffers.size() == 2);
            CHECK(buffers.back().cbuf_index == Shader::GMEM_MAP_CBUF_INDEX);
            CHECK(result.info.uses_global_memory);
        } else {
            CHECK(buffers.size() == 1);
            CHECK_FALSE(result.info.uses_global_memory);
        }
    }
}

TEST_CASE("NVN2 compute c0 range can reach a second physical allocation", "[amp_sparse]") {
    std::string why;
    const auto device = ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    auto settings = ChooseSettings(device.get()).value();
    if (!settings.profile.support_int64 || !settings.host_info.support_int64) {
        SKIP("requires a 64-bit shader profile");
    }
    auto code = PROGRAM;
    // Access the second page using the guest LDG/STG immediate byte displacement.
    code[0].words[1] = 0x10U << 6;
    code[1].words[1] = 0x14U << 6;
    code[2].words[1] = 0x1cU << 6;
    code[3].words[1] = 0x10000U << 8;
    code[6].words[1] += 0x10000U << 8;
    ConstantBanks banks;
    banks.Set(0, 0x10, static_cast<u32>(STORAGE_ADDRESS));
    banks.Set(0, 0x14, static_cast<u32>(STORAGE_ADDRESS >> 32));
    banks.Set(0, 0x18, 2 * 65536);
    banks.Set(0, 0x1c, 7);
    auto query = banks.Query();
    query.is_gpu_ptr = [](void*, uint64_t addr) -> int { return addr == STORAGE_ADDRESS; };
    const auto source = MakeComputeSource(code, {1, 1, 1});
    // Include both a different specialization and an ordinary contiguous buffer.
    for (int mode : {0, 1, 2, 3, 4}) {
        const std::optional<u32> offset = mode == 4 ? std::nullopt : std::optional{mode == 3 ? 0x20U : 0x10U};
        settings.host_info.nvn2_gmem_map = mode != 0;
        settings.host_info.max_per_stage_descriptor_storage_buffers = mode == 2 ? 1 : 16;
        const auto result = TranslateLegacy(source, &query, settings, offset);
        REQUIRE(result.error == "");
        CHECK(result.has_mapped_compute_range == (mode == 1));
        REQUIRE(Summarize(result.spirv).valid);
        const auto& buffers = result.info.storage_buffers_descriptors;
        INFO("mode=" << mode << " global=" << result.info.uses_global_memory);
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(buffers.front().cbuf_index == 0);
        REQUIRE(buffers.front().cbuf_offset == 0x10);
        REQUIRE(buffers.front().is_written);
        if (mode == 1) {
            CHECK(buffers.size() == 2);
            CHECK(buffers.back().cbuf_index == Shader::GMEM_MAP_CBUF_INDEX);
            CHECK(result.info.uses_global_memory);
        } else {
            CHECK(buffers.size() == 1);
            CHECK_FALSE(result.info.uses_global_memory);
        }
    }
}

/// Not a check: writes one record per shader file of NXN1X_AMP_DUMPS to NXN1X_AMP_BASELINE_OUT (the legacy
/// path's program hash, SPIR-V hash and declared bindings), for a later frontend to be compared with.
/// Run on request: ampere_tests "[.amp_baseline]".
TEST_CASE("Ampere legacy path baseline records", "[.amp_baseline]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_BASELINE_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_BASELINE_OUT");
    }
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    const std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    const std::vector<std::filesystem::path> files = ShaderFilesIn(dumps);
    // NXN1X_AMP_BASELINE_AFTER names the file a stopped run reached: the run goes on after it and adds to the records.
    const char* const after = std::getenv("NXN1X_AMP_BASELINE_AFTER");
    const bool resumed = after != nullptr && after[0] != 0;
    std::ofstream out{out_path, std::ios::binary | (resumed ? std::ios::app : std::ios::trunc)};
    REQUIRE(out.is_open());
    size_t translated{};
    bool reached = !resumed;
    for (const std::filesystem::path& file : files) {
        const std::string name = file.filename().string();
        if (!reached) {
            reached = name == after;
            continue;
        }
        const std::optional<VideoCommon::Nvn::NvnShaderSource> source = LoadSource(file);
        if (!source) {
            out << fmt::format("{{\"file\":{},\"error\":\"not an NVN2 shader file\"}}\n", JsonText(name));
            continue;
        }
        const Translation translation = TranslateLegacy(*source, nullptr, *settings);
        translated += translation ? 1 : 0;
        // Each record reaches the file before the next program starts, so a stalled program is the one after the last record.
        out << JsonRecord(name, source->nvn_stage, settings->product, translation) << std::endl;
    }
    INFO(files.size() << " files, " << translated << " translated");
    REQUIRE_FALSE(files.empty());
    REQUIRE(out.good());
}
