// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The direct frontend through the product's own glue (native_lowering.h, NvnEnvironment,
// FileEnvironment): a kept program is adopted, translated, run on the GPU, written to a pipeline
// record and read back to the same SPIR-V; a refusal ends in the product's shader error.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "ampere_direct_words.h"
#include "ampere_exec.h"
#include "ampere_exec_record.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_vulkan.h"
#include "common/settings.h"
#include "common/nx2_shader_setting.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "video_core/native_lowering.h"
#include "video_core/nvn/nvn_direct_first.h"
#include "video_core/shader_environment.h"

namespace {
using namespace AmpereExec;

constexpr u32 STORAGE_TABLE = 0x310;
constexpr u64 STORAGE_ADDRESS = 0x1'4000'0000ULL;
constexpr u32 STORAGE_BYTES = 0x100;
constexpr u32 ADDEND_BANK = 3;
constexpr u32 ADDEND_OFFSET = 0x10;
constexpr u32 IMMEDIATE = 0x1234;

// The program of ampere_exec.cpp: word 1 of the first storage buffer = word 0 + c3[0x10] + 0x1234.
// The LDG sets scoreboard 2 (control bits 110-112); the first IADD3 waits on it (wait mask bit 2,
// instruction bit 118), as compiled code does. The lowering ignores the control bits, the direct
// frontend's analysis does not.
constexpr std::array PROGRAM{
    Instruction{{0xff007624, 0x0000c400, 0x078e00ff, 0x000fe400}},   // MOV R0, c0[0x310]
    Instruction{{0xff017624, 0x0000c500, 0x078e00ff, 0x000fe400}},   // MOV R1, c0[0x314]
    Instruction{{0xff037624, 0x00c00400, 0x078e00ff, 0x000fe400}},   // MOV R3, c3[0x10]
    Instruction{{0x00027381, 0x00000000, 0x001ea900, 0x000ea200}},   // LDG.E R2, [R0.64]
    Instruction{{0x02027210, 0x00000003, 0x07ffe0ff, 0x004fe200}},   // IADD3 R2, R2, R3, RZ (waits on SB2)
    Instruction{{0x02027810, IMMEDIATE, 0x07ffe0ff, 0x000fe200}},    // IADD3 R2, R2, 0x1234, RZ
    Instruction{{0x00007386, 0x00000402, 0x0010a900, 0x000fe200}},   // STG.E [R0.64+0x4], R2
    Instruction{{0x0000794d, 0x00000000, 0x03800000, 0x000fea00}},   // EXIT
    Instruction{{0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}},   // BRA to itself
};

constexpr size_t FIRST_ADD = 4;
constexpr u32 WAIT_ON_SCOREBOARD_2 = 1U << 22;   // control word bit 20 + 2

// The same program without the wait: the flow graph keeps it, the analysis refuses it (the add
// would read R2 before the load's result arrives).
constexpr std::array<Instruction, PROGRAM.size()> UNWAITED = [] {
    std::array<Instruction, PROGRAM.size()> code = PROGRAM;
    code[FIRST_ADD].words[3] &= ~WAIT_ON_SCOREBOARD_2;
    return code;
}();

// Pipeline records carry the Switch 2 fields (storage pointer answers) only while a Switch 2 title runs
class Switch2Title {
public:
    Switch2Title() : was{Settings::CurrentProgramIsSwitch2()} {
        Settings::SetCurrentProgramIsSwitch2(true);
    }
    ~Switch2Title() {
        Settings::SetCurrentProgramIsSwitch2(was);
    }
    Switch2Title(const Switch2Title&) = delete;
    Switch2Title& operator=(const Switch2Title&) = delete;

private:
    bool was;
};

ConstantBanks MakeBanks(u32 addend) {
    ConstantBanks banks;
    banks.Set(0, STORAGE_TABLE, static_cast<u32>(STORAGE_ADDRESS));
    banks.Set(0, STORAGE_TABLE + 4, static_cast<u32>(STORAGE_ADDRESS >> 32));
    banks.Set(0, STORAGE_TABLE + 8, STORAGE_BYTES);
    banks.Set(ADDEND_BANK, ADDEND_OFFSET, addend);
    return banks;
}

bool SameInstructions(std::span<const Instruction> a, std::span<const Instruction> b) {
    return std::ranges::equal(a, b, {}, &Instruction::words, &Instruction::words);
}

std::shared_ptr<VideoCommon::LoweredNativeCode> KeepDirect(const VideoCommon::Nvn::NvnShaderSource& source,
                                                           std::span<const Instruction> native) {
    const Shader::Ampere::NativeProgram program = VideoCommon::Nvn::MakeNvn2NativeProgram(source, native, 0);
    return VideoCommon::MakeDirectNativeCode(program, VideoCommon::NativeTrapOffsets(native), "test");
}

struct DirectRun {
    std::vector<u32> spirv;
    Shader::Info info{};
};

DirectRun TranslateKept(Shader::Environment& env, const HostSettings& settings) {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::IR::Program program = VideoCommon::TranslateDirectNative(inst_pool, block_pool, env, settings.host_info, settings.profile);
    DirectRun run;
    run.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, program);
    run.info = program.info;
    return run;
}

std::vector<u8> ReadBytes(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

void WriteBytes(const std::filesystem::path& path, std::span<const u8> bytes) {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

VideoCommon::FileEnvironment ReadRecord(const std::filesystem::path& path) {
    VideoCommon::FileEnvironment env;
    std::ifstream file{path, std::ios::binary};
    env.Deserialize(file);
    return env;
}

// The base is a uniform pair, R1 supplies a byte displacement and R34 the data.
// Keep the observed STG word intact, including its STRONG.GPU memory order.
constexpr std::array UNIFORM_STORE{
    Instruction{{0x00047ab9, STORAGE_TABLE << 6, 0x00000a00, 0x000fe400}},
    Instruction{{0x00017802, 4, 0x00000f00, 0x000fe400}},
    Instruction{{0x00227802, IMMEDIATE, 0x00000f00, 0x000fe400}},
    Instruction{{0x01007986, 0x00000022, 0x0810e904, 0x000fe200}},
    PROGRAM[7], PROGRAM[8],
};

} // namespace

TEST_CASE("Ampere IMAD low word agrees across native and lowered compute", "[video_core][ampere]") {
    const Switch2Title title;
    std::string why;
    auto device = ComputeDevice::Open(why);
    if (!device) SKIP("no Vulkan device: " << why);
    const auto settings = ChooseSettings(device.get()).value();
    for (const bool immediate : {false, true}) {
        constexpr u32 multiplier = 0x8003fac1;
        // The captured register instruction aliases the multiplier and result.
        const Instruction imad = immediate
            ? Instruction{{0x02037824, multiplier, 0x078e0a05, 0x000fca00}}
            : Instruction{{0x02037224, 3, 0x078e0a05, 0x000fca00}};
        const std::array code{
            PROGRAM[0], PROGRAM[1], PROGRAM[2],
            Instruction{{0xff027624, 0x00c00500, 0x078e00ff, 0x000fe400}},
            Instruction{{0xff057624, 0x00c00600, 0x078e00ff, 0x000fe400}},
            imad, Instruction{{0x00007386, 0x00000403, 0x0010a900, 0x000fe200}},
            PROGRAM[7], PROGRAM[8]};
        auto banks = MakeBanks(multiplier);
        constexpr u32 a = 0x9135ffff, sub = 0x80000001;
        banks.Set(ADDEND_BANK, ADDEND_OFFSET + 4, a);
        banks.Set(ADDEND_BANK, ADDEND_OFFSET + 8, sub);
        const auto query = banks.Query();
        const auto source = MakeComputeSource(code, {1, 1, 1});
        const auto check = [&](const auto& run) {
            REQUIRE(run.info.storage_buffers_descriptors.size() == 1);
            std::vector<u8> storage(STORAGE_BYTES, 0xa5);
            auto buffers = BuffersFor(run.info, banks, storage);
            REQUIRE_FALSE(buffers.empty());
            REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
            constexpr u32 result = a * multiplier - sub;
            std::memcpy(storage.data() + 4, &result, sizeof(result));
            CHECK(buffers.back().data == storage);
        };
        const auto lowered = TranslateLegacy(source, &query, settings);
        REQUIRE(lowered.error.empty());
        check(lowered);
        VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, code)};
        check(TranslateKept(env, settings));
    }
}

TEST_CASE("Ampere uniform STG preserves GPU scope through storage conversion", "[video_core][ampere]") {
    const Switch2Title title;
    auto banks = MakeBanks(0);
    auto query = banks.Query();
    for (const bool gpu : {true, false}) {
        auto code = UNIFORM_STORE;
        if (!gpu) code[3].words[2] = 0x0810a904; // STRONG.SM
        const auto source = MakeComputeSource(code, {1, 1, 1});
        const auto check = [&](const auto& run) {
            REQUIRE(run.info.storage_buffers_descriptors.size() == 1);
            CHECK(run.info.requires_coherent_global_memory == gpu);
            CHECK(Summarize(run.spirv).valid);
        };
        {
            const auto run = TranslateLegacy(source, &query, HostSettings{});
            INFO(run.error);
            REQUIRE(static_cast<bool>(run));
            check(run);
        }
        {
            VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, code)};
            check(TranslateKept(env, HostSettings{}));
        }
    }
}

TEST_CASE("Ampere uniform STG writes the addressed word on the GPU", "[video_core][ampere]") {
    const Switch2Title title;
    std::string why;
    auto device = ComputeDevice::Open(why);
    if (!device) SKIP("no Vulkan device: " << why);
    const auto settings = ChooseSettings(device.get()).value();
    auto banks = MakeBanks(0);
    const auto query = banks.Query();
    const auto source = MakeComputeSource(UNIFORM_STORE, {1, 1, 1});
    const auto check = [&](const auto& run) {
        REQUIRE(run.info.storage_buffers_descriptors.size() == 1);
        std::vector<u8> storage(STORAGE_BYTES, 0xa5);
        auto buffers = BuffersFor(run.info, banks, storage);
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
        std::memcpy(storage.data() + 4, &IMMEDIATE, sizeof(IMMEDIATE));
        CHECK(buffers.back().data == storage);
    };
    const auto lowered = TranslateLegacy(source, &query, settings);
    REQUIRE(lowered.error.empty());
    check(lowered);
    VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, UNIFORM_STORE)};
    check(TranslateKept(env, settings));
}

TEST_CASE("Ampere direct: a kept program is adopted, hashed apart and run on the GPU", "[video_core][ampere][amp_direct]") {
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    const std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device: " << why);
    }
    const VideoCommon::Nvn::NvnShaderSource source = MakeComputeSource(PROGRAM, {1, 1, 1});
    ConstantBanks banks = MakeBanks(0x00010000U);
    const nvn_eden_query query = banks.Query();

    const std::shared_ptr<VideoCommon::LoweredNativeCode> kept = KeepDirect(source, PROGRAM);
    REQUIRE(kept != nullptr);
    REQUIRE(SameInstructions(kept->direct, PROGRAM));
    VideoCommon::Nvn::NvnEnvironment env{source, &query, kept};
    CHECK(env.IsDirectNativeProgram());
    CHECK(env.IsNativeProgram());
    CHECK(env.HasNativeInstructions());
    CHECK(SameInstructions(env.NativeInstructions(), PROGRAM));

    // The direct container's hash is tagged apart from the lowered program's
    const u64 direct_hash = env.Analyze().value_or(0);
    VideoCommon::Nvn::NvnEnvironment legacy_env{source, &query};
    const u64 legacy_hash = legacy_env.Analyze().value_or(0);
    CHECK(direct_hash == VideoCommon::NativeShaderHash(kept->code));
    CHECK(direct_hash != legacy_hash);
    CHECK_FALSE(legacy_env.IsDirectNativeProgram());

    const DirectRun run = TranslateKept(env, *settings);
    const ModuleSummary module = Summarize(run.spirv);
    REQUIRE(module.valid);
    REQUIRE(module.resources == LayoutOf(run.info));
    REQUIRE(run.info.storage_buffers_descriptors.size() == 1);
    if (!device) {
        SKIP("no Vulkan device to run on: " << why);
    }
    for (const u32 input : {0U, 0x1000U, 0xfffffff0U}) {
        std::vector<u8> storage(STORAGE_BYTES);
        std::memcpy(storage.data(), &input, sizeof(input));
        std::vector<BoundBuffer> buffers = BuffersFor(run.info, banks, storage);
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
        const std::vector<u8>& result = buffers.back().data;
        CHECK(WordAt(result, 0) == input);
        CHECK(WordAt(result, 4) == input + 0x00010000U + IMMEDIATE);
    }
}

TEST_CASE("Ampere direct: a counted texture wait permits only the completed prefix",
          "[video_core][ampere][amp_direct][amp_texture_wait]") {
    using namespace AmpereDirect::Words;
    constexpr u32 barrier = 5;
    constexpr u32 wait_all = 1U << barrier;
    std::array code{
        PROGRAM[0], PROGRAM[1], MovImm(10, 1), MovImm(11, 3),
        Schedule(Fetch(4, 10), barrier, NO_BARRIER, 0),
        Schedule(Fetch(6, 11), barrier, NO_BARRIER, 0),
        DepbarLe(barrier, 1), MovReg(2, 4),
        Schedule(MovReg(3, 6), NO_BARRIER, NO_BARRIER, wait_all),
        PROGRAM[6], Make(0x00007386, 0x00000803, 0x0010a900, 0x000fe200), // STG.E [R0.64+8], R3
        Exit(), PROGRAM.back(),
    };
    std::string why;
    const auto device = ComputeDevice::Open(why);
    const auto settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device: " << why);
    }
    ConstantBanks banks = MakeBanks(0);
    nvn_eden_query query = banks.Query();
    query.texture = [](void*, uint32_t, int* target, int* format) -> int {
        *target = 0xA; // NVN buffer texture
        *format = VK_FORMAT_R32_SFLOAT;
        return 1;
    };
    const auto translate = [&] {
        const auto source = MakeComputeSource(code, {1, 1, 1});
        VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, code)};
        return TranslateKept(env, *settings);
    };
    const DirectRun run = translate();
    const ModuleSummary module = Summarize(run.spirv);
    REQUIRE(module.valid);
    REQUIRE(module.resources == LayoutOf(run.info));
    REQUIRE(run.info.texture_buffer_descriptors.size() == 1);
    REQUIRE(run.info.storage_buffers_descriptors.size() == 1);

    code[7] = MovReg(2, 6); // The newest result may still be pending.
    CHECK_THROWS_WITH(translate(), Catch::Matchers::ContainsSubstring("ScoreboardReadBeforeArrival"));
}

TEST_CASE("NVN2 handle load uses the predicated table address after a uniform move",
          "[video_core][ampere][amp_handle_guard]") {
    using namespace AmpereDirect::Words;
    const Switch2Title title;
    for (const u32 guard : {2U, 10U, 6U, 14U}) {
        CAPTURE(guard);
        auto banks = MakeBanks((guard & 8U) ? 3U : 8U);
        auto query = banks.Query();
        query.is_gpu_ptr = [](void*, uint64_t address) -> int { return address == STORAGE_ADDRESS; };
        // R0 used to hold 1. Only a lane executing the new address load
        // can contribute the broadcast handle consumed by the guarded TLD.
        const auto code = std::array{
            MovImm(0, 1), PROGRAM[1], PROGRAM[2], MovImm(10, 0), MovImm(11, 0),
            ToUniform(6, 3), Compare(guard & 7U, 3),
            WithGuard(PROGRAM[0], guard), WithGuard(PROGRAM[3], guard),
            WithGuard(Schedule(ToUniform(6, 2), NO_BARRIER, NO_BARRIER, 1U << 2), guard),
            WithGuard(Schedule(Make(0x0a047f66, 0x3000060b, 0x089e01ff, 0x000fc200),
                               5, NO_BARRIER, 0), guard),
            Schedule(MovReg(2, 4, guard), NO_BARRIER, NO_BARRIER, 1U << 5),
            PROGRAM[0], WithGuard(PROGRAM[6], guard), Exit(), PROGRAM.back(),
        };
        const auto source = MakeComputeSource(code, {32, 1, 1});
        const auto run = TranslateLegacy(source, &query, HostSettings{});
        INFO(run.error);
        REQUIRE(static_cast<bool>(run));
        REQUIRE(run.info.texture_descriptors.size() == 1);
        const auto& binding = run.info.texture_descriptors.front();
        REQUIRE(binding.handle_program < run.info.handle_programs.size());
        const auto result = Shader::EvaluateHandleProgram(
            run.info.handle_programs[binding.handle_program],
            [&](u32 bank, u32 offset) { return banks.Word(bank, offset); },
            [](u32 slot, u32 offset) { return slot == 0 && offset == 0 ? 117U : 0U; });
        CHECK(result == 117U);
    }
}

TEST_CASE("NVN2 predicated uniform fetch reads the active handle table entry",
          "[video_core][ampere][amp_handle_guard]") {
    using namespace AmpereDirect::Words;
    const Switch2Title title;
    // P6 is saved and restored around each lowered R2UR. Other predicates survive
    // that same masked write. Check both polarities and the old value of UR6.
    const auto translate = [](u32 guard, u32 use_guard, ConstantBanks& banks) {
        auto query = banks.Query();
        query.is_gpu_ptr = [](void*, uint64_t address) -> int { return address == STORAGE_ADDRESS; };
        const auto code = std::array{
            PROGRAM[0], PROGRAM[1], PROGRAM[2], MovImm(10, 0), MovImm(11, 0),
            ToUniform(6, 3), Compare(guard & 7U, 3),
            WithGuard(PROGRAM[3], guard), // LDG.E R2, [R0.64]
            // Only one arm saves and restores the predicate. The join must
            // prove the same guard still holds before taking the table read.
            Compare(0, 3), Bra(9, 11, 0), ToUniform(8, 3),
            WithGuard(Schedule(ToUniform(6, 2), NO_BARRIER, NO_BARRIER, 1U << 2), guard),
            Make(0xff087e24, 6, 0x0f8e00ff, 0x000fc600), // IMAD.U32 R8, RZ, RZ, UR6
            WithGuard(ToUniform(6, 8), guard),
            // TLD.SCR.LZ RZ, R4, R10, R11, UR6, 2D
            WithGuard(Schedule(Make(0x0a047f66, 0x3000060b, 0x089e01ff, 0x000fc200),
                               5, NO_BARRIER, 0), use_guard),
            Schedule(MovReg(2, 4, use_guard), NO_BARRIER, NO_BARRIER, 1U << 5),
            WithGuard(PROGRAM[6], use_guard), Exit(), PROGRAM.back(),
        };
        const auto source = MakeComputeSource(code, {32, 1, 1});
        return TranslateLegacy(source, &query, HostSettings{});
    };
    for (const u32 guard : {2U, 10U, 6U, 14U}) {
        CAPTURE(guard);
        // R3 is uniform. Make the fetch active in all lanes.
        auto banks = MakeBanks((guard & 8U) ? 3U : 8U);
        const auto run = translate(guard, guard, banks);
        INFO(run.error);
        REQUIRE(static_cast<bool>(run));
        REQUIRE(run.info.texture_descriptors.size() == 1);
        const auto& binding = run.info.texture_descriptors.front();
        REQUIRE(binding.handle_program < run.info.handle_programs.size());
        const auto& program = run.info.handle_programs[binding.handle_program];
        for (const u32 handle : {17U, 93U}) {
            const auto result = Shader::EvaluateHandleProgram(
                program, [&](u32 bank, u32 offset) { return banks.Word(bank, offset); },
                [=](u32 slot, u32 offset) { return slot == 0 && offset == 0 ? handle : 0U; });
            CHECK(result == handle);
        }

        // With the opposite write predicate no lane updates UR6.
        const auto old = translate(guard ^ 8U, guard, banks);
        INFO(old.error);
        REQUIRE(static_cast<bool>(old));
        REQUIRE(old.info.texture_descriptors.size() == 1);
        const auto& original = old.info.texture_descriptors.front();
        CHECK(original.handle_program == ~0U);
        CHECK(original.cbuf_index == ADDEND_BANK);
        CHECK(original.cbuf_offset == ADDEND_OFFSET);
    }
}

TEST_CASE("NVN2 handle loads survive recomputed and saved branch conditions",
          "[video_core][ampere][amp_handle_guard]") {
    using namespace AmpereDirect::Words;
    const Switch2Title title;
    auto banks = MakeBanks(8);
    banks.Set(3, 12, 4);
    banks.Set(3, 8, 4);
    banks.Set(2, 12, 4);
    auto query = banks.Query();
    query.is_gpu_ptr = [](void*, uint64_t address) -> int { return address == STORAGE_ADDRESS; };
    // ISETP.GE.U32.AND Pd, PT, R3, c[bank][offset], PT
    const auto compare = [](u32 pred, u32 bank, u32 offset) {
        return Make(0x03007a0c, (bank << 22) | (offset << 6), 0x03f06070 | (pred << 17),
                    0x000fda00);
    };
    const auto translate = [&](Instruction test, u32 use_guard, bool uniform) {
        const auto code = std::array{
            PROGRAM[0], PROGRAM[1], PROGRAM[2], MovImm(10, 0), MovImm(11, 0),
            uniform ? ToUniform(6, 3) : MovReg(2, 3),
            compare(2, 3, 12),
            Make(0xff057807, 0x40, 10U << 23, 0x000fca00), // SEL R5, RZ, 0x40, !P2
            WithGuard(PROGRAM[3], 2), // @P2 LDG.E R2, [R0.64]
            uniform ? WithGuard(Schedule(ToUniform(6, 2), NO_BARRIER, NO_BARRIER, 1U << 2), 2)
                    : Schedule(MovReg(7, 2), NO_BARRIER, NO_BARRIER, 1U << 2),
            test,
            WithGuard(Schedule(uniform ? Make(0x0a047f66, 0x3000060b, 0x089e01ff, 0x000fc200)
                                       : Make(0x0a047367, 0x18000007, 0x009e01ff, 0x000fc200),
                               5, NO_BARRIER, 0), use_guard),
            Schedule(MovReg(2, 4, use_guard), NO_BARRIER, NO_BARRIER, 1U << 5),
            WithGuard(PROGRAM[6], use_guard), Exit(), PROGRAM.back(),
        };
        return TranslateLegacy(MakeComputeSource(code, {32, 1, 1}), &query, HostSettings{});
    };
    for (const bool uniform : {false, true}) {
        CAPTURE(uniform);
        auto restored = Compare(1, 5);
        restored.words[1] = 0; // P1 = R5 != 0
        for (const auto test : {compare(1, 3, 12), restored}) {
            CAPTURE(test.words[0]);
            const auto run = translate(test, 1, uniform);
            INFO(run.error);
            REQUIRE(static_cast<bool>(run));
            REQUIRE(run.info.texture_descriptors.size() == 1);
            const auto index = run.info.texture_descriptors.front().handle_program;
            REQUIRE(index < run.info.handle_programs.size());
            for (const u32 handle : {17U, 93U}) {
                const auto result = Shader::EvaluateHandleProgram(
                    run.info.handle_programs[index],
                    [&](u32 bank, u32 offset) { return banks.Word(bank, offset); },
                    [=](u32 slot, u32 offset) { return slot == 0 && offset == 0 ? handle : 0U; });
                CHECK(result == handle);
            }
        }
        // Equal runtime values in different words do not prove guard equivalence.
        for (const auto& [test, guard] : {std::pair{compare(1, 3, 8), 1U},
                                          std::pair{compare(1, 2, 12), 1U},
                                          std::pair{restored, 9U}}) {
            const auto run = translate(test, guard, uniform);
            INFO(run.error);
            REQUIRE(static_cast<bool>(run));
            REQUIRE(run.info.texture_descriptors.size() == 1);
            CHECK(run.info.texture_descriptors.front().handle_program == ~0U);
        }
    }
}


TEST_CASE("NVN2 combines the texture number in a storage buffer with a constant sampler",
          "[video_core][ampere][amp_direct][amp_material]") {
    using namespace AmpereDirect::Words;
    const Switch2Title title;
    const std::array code{
        PROGRAM[0], PROGRAM[1], MovImm(10, 1), PROGRAM[3],
        // R2 = R2 | c[3][0x10] after the memory read. The cbuf word supplies only the sampler.
        Schedule(Make(0x02027a12, 0x00c00400, 0x078efcff, 0x000fc200), NO_BARRIER,
                 NO_BARRIER, 1U << 2),
        Schedule(Make(0x0a047367, 0x18000002, 0x009e01ff, 0x000fc200), 5, NO_BARRIER, 0),
        Schedule(MovReg(2, 4), NO_BARRIER, NO_BARRIER, 1U << 5),
        PROGRAM[6], Exit(), PROGRAM.back(),
    };
    constexpr u32 sampler = 0x05200000U;
    auto banks = MakeBanks(sampler);
    auto query = banks.Query();
    query.is_gpu_ptr = [](void*, uint64_t address) -> int { return address == STORAGE_ADDRESS; };
    const auto source = MakeComputeSource(code, {1, 1, 1});
    const auto check = [&](const auto& run) {
        REQUIRE(run.info.texture_descriptors.size() == 1);
        const auto& binding = run.info.texture_descriptors.front();
        REQUIRE(binding.handle_program < run.info.handle_programs.size());
        for (const u32 texture : {17U, 93U}) {
            const auto handle = Shader::EvaluateHandleProgram(
                run.info.handle_programs[binding.handle_program],
                [&](u32 bank, u32 offset) { return banks.Word(bank, offset); },
                [=](u32 slot, u32 offset) { return slot == 0 && offset == 0 ? texture : 0U; });
            CHECK(handle == (texture | sampler));
        }
    };
    const auto lowered = TranslateLegacy(source, &query, HostSettings{});
    INFO(lowered.error);
    REQUIRE(static_cast<bool>(lowered));
    check(lowered);
    const auto kept = KeepDirect(source, code);
    VideoCommon::Nvn::NvnEnvironment env{source, &query, kept};
    check(TranslateKept(env, HostSettings{}));
    // The shader may first broadcast the texture word (R2UR), then add
    // the sampler. The broadcast does not turn the sampler into a handle.
    const std::array broadcast{
        code[0], code[1], code[2], code[3],
        Schedule(ToUniform(6, 2), NO_BARRIER, NO_BARRIER, 1U << 2),
        Make(0xff027e24, 6, 0x0f8e00ff, 0x000fc600), // IMAD.U32 R2, RZ, RZ, UR6
        Schedule(code[4], NO_BARRIER, NO_BARRIER, 0),
        code[5], code[6], code[7], code[8], code[9],
    };
    const auto shuffled = MakeComputeSource(broadcast, {32, 1, 1});
    const auto legacy = TranslateLegacy(shuffled, &query, HostSettings{});
    INFO(legacy.error);
    REQUIRE(static_cast<bool>(legacy));
    check(legacy);
}


TEST_CASE("NVN2 mesh handle fetches survive a pipeline cache round trip",
          "[video_core][ampere][amp_mesh_cache]") {
    const Switch2Title title;
    auto source = MakeComputeSource(PROGRAM, {1, 1, 1});
    source.nvn_stage = 7;
    source.code.insert(source.code.begin(), VideoCommon::Nvn::Control2::GRAPHICS_HEADER, u8{});
    VideoCommon::Nvn::NvnEnvironment live{source, nullptr};
    REQUIRE(live.ShaderStage() == Shader::Stage::Mesh);
    live.nvn2_buffer_fetches.emplace(0U, Shader::TexelScalar::Uint);
    live.nvn2_buffer_fetches.emplace(1U, Shader::TexelScalar::Float);
    const auto path = std::filesystem::temp_directory_path() / "nxn1x_amp_mesh_fetch.bin";
    {
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        live.Serialize(file);
        REQUIRE(file.good());
    }
    const auto restored = ReadRecord(path);
    std::filesystem::remove(path);
    CHECK(restored.ShaderStage() == Shader::Stage::Mesh);
    REQUIRE(restored.nvn2_buffer_fetches.size() == 2);
    CHECK(restored.nvn2_buffer_fetches.at(0U) == Shader::TexelScalar::Uint);
    CHECK(restored.nvn2_buffer_fetches.at(1U) == Shader::TexelScalar::Float);
}


TEST_CASE("NVN2 compute keeps the selected address when the other pointer is loaded dynamically",
          "[video_core][ampere][amp_split_address]") {
    namespace IR = Shader::IR;
    for (const bool mixed : {false, true}) {
        for (const u32 limit : {0U, 2U, 3U}) {
            const bool map = limit != 0;
            INFO("mixed=" << mixed << " limit=" << limit);
            ConstantBanks banks;
            for (const u32 offset : {0x48U, 0x58U}) {
                banks.Set(0, offset, static_cast<u32>(STORAGE_ADDRESS) + offset * 16);
                banks.Set(0, offset + 4, static_cast<u32>(STORAGE_ADDRESS >> 32));
            }
            auto query = banks.Query();
            query.is_gpu_ptr = [](void*, uint64_t addr) -> int { return addr != 0; };
            const auto source = MakeComputeSource(PROGRAM, {32, 1, 1});
            VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, PROGRAM)};
            Shader::ObjectPool<IR::Inst> pool{128};
            IR::Block block{pool};
            IR::IREmitter ir{block};
            const auto word = [&](u32 offset) { return ir.GetCbuf(ir.Imm32(0U), ir.Imm32(offset)); };
            const auto lane = ir.LocalInvocationIdX();
            const IR::U32 index{ir.IMul(lane, ir.Imm32(16U))};
            const auto table = ir.PackUint2x32(
                ir.CompositeConstruct(ir.IAdd(word(0x58), index), word(0x5c)));
            const auto entry = ir.LoadGlobal64(table);
            const auto condition = ir.IEqual(lane, ir.Imm32(0U));
            const auto low = mixed ? ir.Select(condition, ir.CompositeExtract(entry, 0), word(0x48))
                                   : IR::Value{word(0x48)};
            const auto high = mixed ? ir.Select(condition, ir.CompositeExtract(entry, 1), word(0x4c))
                                    : IR::Value{word(0x4c)};
            const auto address = ir.PackUint2x32(ir.CompositeConstruct(low, high));
            const auto result = ir.LoadGlobal32(address);
            IR::Program program{};
            program.stage = Shader::Stage::Compute;
            program.info.nvn_buffer_base = STORAGE_TABLE;
            program.info.nvn_buffer_count = 16;
            program.blocks = {&block};
            program.post_order_blocks = {&block};
            program.syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Block;
            program.syntax_list.back().data.block = &block;
            HostSettings settings{};
            settings.host_info.min_ssbo_alignment = 16;
            settings.host_info.nvn2_gmem_map = map;
            settings.host_info.max_per_stage_descriptor_storage_buffers = limit;
            Shader::Optimization::ResolveMemoryAndTextures(env, program, settings.host_info);
            const auto* op = result.InstRecursive();
            REQUIRE(op);
            if (mixed && map && limit > 2) {
                REQUIRE(op->GetOpcode() == IR::Opcode::LoadGlobal32);
                CHECK(op->Arg(0) == address);
                REQUIRE_FALSE(program.info.storage_buffers_descriptors.empty());
                CHECK(program.info.storage_buffers_descriptors.back().cbuf_index ==
                      Shader::GMEM_MAP_CBUF_INDEX);
            } else {
                CHECK(op->GetOpcode() == IR::Opcode::LoadStorage32);
            }
        }
    }
}

TEST_CASE("NVN2 compute distinguishes a handle-table buffer fetch from a real 1D texture",
          "[video_core][ampere][amp_direct][amp_buffer_fetch]") {
    using namespace AmpereDirect::Words;
    // LDG.E R2, [R0.64] supplies the handle to TLD.B.LZ R4, R10, R2, 1D.
    // Wait for both asynchronous results before consuming their registers.
    const std::array code{
        PROGRAM[0], PROGRAM[1], MovImm(10, 1), PROGRAM[3],
        Schedule(Make(0x0a047367, 0x18000002, 0x009e01ff, 0x000fc200), 5, NO_BARRIER, 1U << 2),
        Schedule(MovReg(2, 4), NO_BARRIER, NO_BARRIER, 1U << 5),
        PROGRAM[6], Exit(), PROGRAM.back(),
    };
    const Switch2Title title;
    std::string why;
    const auto device = ComputeDevice::Open(why);
    const auto settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device: " << why);
    }
    const auto source = MakeComputeSource(code, {1, 1, 1});
    auto banks = MakeBanks(0);
    auto query = banks.Query();
    // Only the address of the storage table is mapped in this fixture.
    query.is_gpu_ptr = [](void*, uint64_t address) -> int { return address == STORAGE_ADDRESS; };
    const auto kept = KeepDirect(source, code);
    VideoCommon::Nvn::NvnEnvironment image{source, &query, kept};
    const auto ordinary = TranslateKept(image, *settings);
    REQUIRE(ordinary.info.texture_descriptors.size() == 1);
    REQUIRE(ordinary.info.texture_buffer_descriptors.empty());
    const auto& binding = ordinary.info.texture_descriptors.front();
    REQUIRE(binding.type == Shader::TextureType::Color1D);
    REQUIRE(binding.handle_program != ~0U);

    const auto record = std::filesystem::temp_directory_path() / "nxn1x_amp_buffer_fetch.bin";
    std::vector<u32> previous = ordinary.spirv;
    for (auto scalar : {Shader::TexelScalar::Float, Shader::TexelScalar::Uint, Shader::TexelScalar::Sint}) {
        VideoCommon::Nvn::NvnEnvironment live{source, &query, kept};
        live.nvn2_buffer_fetches.emplace(binding.handle_program, scalar);
        const auto run = TranslateKept(live, *settings);
        const auto module = Summarize(run.spirv);
        REQUIRE(module.valid);
        CHECK(module.resources == LayoutOf(run.info));
        REQUIRE(run.info.texture_descriptors.empty());
        REQUIRE(run.info.texture_buffer_descriptors.size() == 1);
        const auto& buffer = run.info.texture_buffer_descriptors.front();
        CHECK(buffer.scalar == scalar);
        CHECK(buffer.handle_program == binding.handle_program);
        CHECK(run.info.handle_programs == ordinary.info.handle_programs);
        CHECK(run.spirv != previous);
        previous = run.spirv;
        {
            std::ofstream file{record, std::ios::binary | std::ios::trunc};
            live.Serialize(file);
            REQUIRE(file.good());
        }
        auto restored = ReadRecord(record);
        std::filesystem::remove(record);
        REQUIRE(restored.nvn2_buffer_fetches.size() == 1);
        CHECK(restored.nvn2_buffer_fetches.at(binding.handle_program) == scalar);
        CHECK(restored.MappedStoragePointerKeys() == live.MappedStoragePointerKeys());
        CHECK(TranslateKept(restored, *settings).spirv == run.spirv);
    }
    VideoCommon::Nvn::NvnEnvironment again{source, &query, kept};
    CHECK(TranslateKept(again, *settings).spirv == ordinary.spirv);
}

TEST_CASE("Ampere direct: divergent uniform temporaries and shared initialization on the GPU",
          "[video_core][ampere][amp_direct][amp_warp_proof]") {
    using namespace AmpereDirect::Words;
    std::string why;
    const auto device = ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const auto settings = ChooseSettings(device.get());
    REQUIRE(settings.has_value());
    ConstantBanks banks = MakeBanks(0);
    const nvn_eden_query query = banks.Query();
    // Two warps share the same workgroup. Only the first contains thread 3.
    constexpr u32 lanes = 64;
    static_assert(lanes * sizeof(u32) <= STORAGE_BYTES);
    const auto dispatch = [&](std::span<const Instruction> code, u32 shared) {
        auto source = MakeComputeSource(code, {lanes, 1, 1});
        std::memcpy(source.control.data() + Control2::SHARED_MEMORY, &shared, sizeof(shared));
        VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, code)};
        const DirectRun run = TranslateKept(env, *settings);
        REQUIRE(Summarize(run.spirv).valid);
        auto buffers = BuffersFor(run.info, banks, std::vector<u8>(STORAGE_BYTES));
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(buffers.back().type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
        return buffers.back().data;
    };
    // Each thread writes a distinct word. Compare sets P0 for every thread except 3.
    const auto advance = MulImm(5, 4, 4);
    const auto address = AddReg(0, 0, 5);
    const auto store = Make(0x00007386, 0x00000002, 0x0010a900, 0x000fe200); // STG.E [R0.64], R2
    SECTION("both arms reuse UR4 and UR5, only the ordinary result survives BSYNC") {
        const auto read = Make(0x00027c02, 5, 0x08000f00, 0x000fe200); // MOV R2, UR5
        const std::array code{
            PROGRAM[0], PROGRAM[1], ThreadNumber(4), Compare(0, 4), Bssy(4, 16, 0), Bra(5, 11, 0),
            MovImm(10, 7), ToUniform(4, 10), UniformShiftLeft2(5, 4), read, Bra(10, 15),
            MovImm(10, 13), ToUniform(4, 10), UniformShiftLeft2(5, 4), read, Bsync(0),
            advance, address, store, Exit(), PROGRAM.back(),
        };
        const auto result = dispatch(code, 0);
        for (u32 lane = 0; lane < lanes; ++lane) {
            CAPTURE(lane);
            CHECK(WordAt(result, 4 * lane) == (lane == 3 ? 28U : 52U));
        }
    }
    SECTION("a single lane initializes a word before the entire workgroup reads it") {
        const std::array code{
            PROGRAM[0], PROGRAM[1], ThreadNumber(4), Compare(0, 4), MovImm(8, 0),
            Bssy(5, 10, 0), Bra(6, 9, 0), MovImm(3, 0x3412), StoreRow(8, 0, 3), Bsync(0),
            Make(0x00007b1d, 0, 0, 0x000fec00), LoadRow(2, 8, 0), advance, address,
            store, Exit(), PROGRAM.back(),
        };
        const auto result = dispatch(code, 16);
        for (u32 lane = 0; lane < lanes; ++lane) {
            CAPTURE(lane);
            CHECK(WordAt(result, 4 * lane) == 0x3412);
        }
    }
}

TEST_CASE("NVN2 FMNMX.FTZ preserves signed zero in both translations",
          "[video_core][ampere][amp_ftz]") {
    using namespace AmpereDirect::Words;
    const Switch2Title title;
    std::string why;
    const auto device = ComputeDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    const auto settings = ChooseSettings(device.get());
    REQUIRE(settings);
    // Raw input and expected output bits. Never let host float modes decide the answer.
    struct Pair {
        u32 a, b, minimum, maximum;
    };
    constexpr std::array cases{
        Pair{0x807fffff, 0x3fc00000, 0x80000000, 0x3fc00000},
        Pair{0xbf800000, 0x007fffff, 0xbf800000, 0x00000000},
        Pair{0x00000001, 0x80000001, 0x80000000, 0x00000000},
        Pair{0x80000000, 0x00000000, 0x80000000, 0x00000000},
        Pair{0x00800000, 0x80800000, 0x80800000, 0x00800000},
        Pair{0x7f800000, 0xff800000, 0xff800000, 0x7f800000},
        Pair{0x80000001, 0x7fc01234, 0x80000000, 0x80000000},
        Pair{0x7f800001, 0x00000001, 0x00000000, 0x00000000},
    };
    constexpr u32 stride = 12;
    constexpr u32 lanes = cases.size();
    std::vector<u8> storage(lanes * stride, 0xa5);
    for (size_t i = 0; i < lanes; ++i) {
        std::memcpy(storage.data() + i * stride, &cases[i].a, sizeof(u32));
        std::memcpy(storage.data() + i * stride + 4, &cases[i].b, sizeof(u32));
    }
    auto banks = MakeBanks(0);
    banks.Set(0, STORAGE_TABLE + 8, lanes * stride);
    auto query = banks.Query();
    for (bool maximum : {false, true}) {
        const std::array code{
            PROGRAM[0], PROGRAM[1], ThreadNumber(4), MulImm(5, 4, stride), AddReg(0, 0, 5),
            PROGRAM[3], Make(0x00037381, 0x00000400, 0x001ea900, 0x000e6200),
            Make(0x02027209, 3, maximum ? 0x07810000 : 0x03810000, 0x006fca00),
            Make(0x00007386, 0x00000802, 0x0010a900, 0x000fe200), Exit(), PROGRAM.back(),
        };
        const auto source = MakeComputeSource(code, {lanes, 1, 1});
        VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, code)};
        const auto check = [&](const auto& run) {
            auto buffers = BuffersFor(run.info, banks, storage);
            REQUIRE_FALSE(buffers.empty());
            REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
            for (size_t i = 0; i < lanes; ++i) {
                CAPTURE(maximum, i);
                const u32 expected = maximum ? cases[i].maximum : cases[i].minimum;
                CHECK(WordAt(buffers.back().data, i * stride + 8) == expected);
            }
        };
        check(TranslateKept(env, *settings));
        const auto legacy = TranslateLegacy(source, &query, *settings);
        REQUIRE(legacy.error.empty());
        check(legacy);
    }
}

TEST_CASE("NVN2 direct-first selection is opt-in and rejects an unsafe shader",
          "[video_core][ampere][amp_first]") {
    using VideoCommon::NativeFrontend;
    using VideoCommon::NativeFrontendMode;
    const Switch2Title title;
    auto& setting = Settings::nx2_direct_shaders;
    struct Restore {
        bool global;
        bool value;
        ~Restore() {
            Settings::nx2_direct_shaders.SetValue(value);
            Settings::nx2_direct_shaders.SetGlobal(global);
        }
    };
    const bool global = setting.UsingGlobal();
    CHECK_FALSE(setting.GetValue(true));
    CHECK_FALSE(setting.RuntimeModifiable());
    setting.SetGlobal(false);
    const Restore restore{global, setting.GetValue()};
    setting.SetValue(true);
    CHECK_FALSE(setting.GetValue(true));
    if (const char* mode = std::getenv("NXN1X_AMPERE"); mode && *mode) {
        CHECK(NativeFrontendMode() == (std::string_view{mode} == "rescue" ? NativeFrontend::Rescue
                                                                        : NativeFrontend::Legacy));
        return;
    }
    CHECK(NativeFrontendMode() == NativeFrontend::DirectFirst);
    Settings::SetCurrentProgramIsSwitch2(false);
    CHECK(NativeFrontendMode() == NativeFrontend::Legacy);
    Settings::SetCurrentProgramIsSwitch2(true);
    setting.SetGlobal(true);
    CHECK(NativeFrontendMode() == NativeFrontend::Legacy);
    setting.SetGlobal(false);
    REQUIRE(NativeFrontendMode() == NativeFrontend::DirectFirst);

    std::string why;
    const auto device = ComputeDevice::Open(why);
    const auto settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device or recorded profile: " << why);
    }
    ConstantBanks banks = MakeBanks(17);
    const auto query = banks.Query();
    const auto choose = [&](const auto& source) {
        return VideoCommon::Nvn::SelectNvn2Frontend(source, &query, settings->host_info, settings->profile);
    };
    const auto source = MakeComputeSource(PROGRAM, {1, 1, 1});
    const auto selected = choose(source);
    REQUIRE(selected);
    // ProgramCaptureState finishes at the unconditional EXIT. The trailing
    // branch to itself belongs to the input padding, outside the capture.
    CAPTURE(selected->direct.size());
    REQUIRE(SameInstructions(selected->direct, std::span{PROGRAM}.first(PROGRAM.size() - 1)));

    // Register, immediate, constant bank and uniform register sources.
    using namespace AmpereDirect::Words;
    for (const auto& op : {Make(0x02027209, 3, 0x03810000, 0x004fe200),
                           Make(0x02027809, 0x3f800000, 0x03810000, 0x004fe200),
                           Make(0x02027a09, 0x00c00400, 0x03810000, 0x004fe200),
                           Make(0x02027c09, 5, 0x0b810000, 0x004fe200)}) {
        CAPTURE(op.words[0]);
        auto ftz = PROGRAM;
        ftz[FIRST_ADD] = op;
        if (op.Bits(0, 12) == 0xc09) {
            ftz[2] = UniformMov(5, 0x3f800000);
        }
        const auto result = choose(MakeComputeSource(ftz, {1, 1, 1}));
        REQUIRE(result);
        CHECK_FALSE(result->direct.empty());
    }

    VideoCommon::Nvn::NvnEnvironment direct{source, &query, selected};
    VideoCommon::Nvn::NvnEnvironment retry{source, &query};
    CHECK_FALSE(retry.IsDirectNativeProgram());
    REQUIRE(direct.Analyze() != retry.Analyze());
    const auto unready = MakeComputeSource(UNWAITED, {1, 1, 1});
    const auto fallback = choose(unready);
    REQUIRE(fallback);
    CHECK(fallback->direct.empty());
    VideoCommon::Nvn::NvnEnvironment original{unready, &query};
    CHECK(fallback->code == original.LoweredNative()->code);
    setting.SetValue(false);
    CHECK(NativeFrontendMode() == NativeFrontend::Legacy);
    CHECK_FALSE(choose(source));
    setting.SetValue(true);
    const DirectRun run = TranslateKept(direct, *settings);
    REQUIRE(Summarize(run.spirv).valid);
    if (!device) {
        SKIP("no Vulkan device: " << why);
    }
    auto buffers = BuffersFor(run.info, banks, std::vector<u8>(STORAGE_BYTES));
    REQUIRE_FALSE(buffers.empty());
    REQUIRE(device->Run(run.spirv, buffers, {1, 1, 1}) == "");
    CHECK(WordAt(buffers.back().data, 4) == IMMEDIATE + 17);
}

TEST_CASE("NVN2 direct-first separates cache files and retries a whole pipeline at most once",
          "[video_core][ampere][amp_first]") {
    using namespace VideoCommon::Nvn;
    CHECK(DirectFirstCacheName("vulkan", 24, false) == "vulkan.v24.direct1.bin");
    CHECK(DirectFirstCacheName("vulkan", 24, true) == "vulkan.v24.texsplit.direct1.bin");
    CHECK(DirectFirstCacheName("vulkan_pipelines", 24, false) == "vulkan_pipelines.v24.direct1.bin");
    for (const bool has_direct : {true, false}) {
        for (const bool failed : {true, false}) {
            for (const bool stopped : {true, false}) {
                int attempts = 0;
                int initial{}, fallback{};
                const auto build = [&](bool retry, bool& direct) -> int* {
                    CHECK_FALSE(direct);
                    CHECK(retry == (attempts != 0));
                    ++attempts;
                    direct = has_direct && !retry;
                    return retry ? &fallback : (failed ? nullptr : &initial);
                };
                const bool retry = failed && has_direct && !stopped;
                CHECK(BuildWithNvn2Fallback(build, [&] { return stopped; }) ==
                      (retry ? &fallback : (failed ? nullptr : &initial)));
                CHECK(attempts == (retry ? 2 : 1));
            }
        }
    }
    int attempts = 0;
    const auto failure = [&](bool retry, bool& direct) -> int* {
        direct = !retry;
        ++attempts;
        return nullptr;
    };
    CHECK_FALSE(BuildWithNvn2Fallback(failure, [] { return false; }));
    CHECK(attempts == 2);
}

TEST_CASE("Ampere cache: sampler changes preserve native texture metadata",
          "[video_core][ampere][amp_direct]") {
    const Switch2Title title;
    const auto source = MakeComputeSource(PROGRAM, {1, 1, 1});
    ConstantBanks banks = MakeBanks(0);
    auto query = banks.Query();
    query.texture = [](void*, u32 handle, int* target, int* format) {
        *target = handle == 0x10201234U ? 8 : 2;
        *format = 0;
        return 1;
    };
    VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, PROGRAM)};
    CHECK(env.ReadTextureType(0x10201234) == Shader::TextureType::ColorCube);
    const auto format = env.ReadTexturePixelFormat(0x10201234);
    env.ReadTextureType(0x10000045);
    const auto path = std::filesystem::temp_directory_path() / "nxn1x_amp_texture_record.bin";
    {
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        env.Serialize(file);
        REQUIRE(file.good());
    }
    auto replay = ReadRecord(path);
    CHECK(replay.ReadTextureType(0x12101234) == Shader::TextureType::ColorCube);
    CHECK(replay.ReadTextureType(0x45) == Shader::TextureType::Color3D);
    CHECK(replay.ReadTexturePixelFormat(0x12101234) == format);
    CHECK(replay.ReadTextureType(0x12000000) == Shader::TextureType::Color2D);
    CHECK(replay.ReadTexturePixelFormat(0x12000000) == Shader::TexturePixelFormat::A8B8G8R8_UNORM);
    CHECK_THROWS(replay.ReadTextureType(0x10201235));
    CHECK_THROWS(replay.ReadTexturePixelFormat(0x10201235));
    Settings::SetCurrentProgramIsSwitch2(false);
    auto foreign = ReadRecord(path);
    Settings::SetCurrentProgramIsSwitch2(true);
    std::filesystem::remove(path);
    CHECK_THROWS(foreign.ReadTextureType(0x12101234));
    CHECK_THROWS(foreign.ReadTexturePixelFormat(0x12000000));
}

TEST_CASE("Ampere direct: a pipeline record reads back to the same program and SPIR-V", "[video_core][ampere][amp_direct]") {
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    const std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device: " << why);
    }
    const Switch2Title title;
    const VideoCommon::Nvn::NvnShaderSource source = MakeComputeSource(PROGRAM, {1, 1, 1});
    ConstantBanks banks = MakeBanks(0);
    const nvn_eden_query query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, PROGRAM)};
    const DirectRun live = TranslateKept(env, *settings);

    const std::filesystem::path path = std::filesystem::temp_directory_path() / "nxn1x_amp_direct_record.bin";
    {
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        env.Serialize(file);
        REQUIRE(file.good());
    }
    VideoCommon::FileEnvironment replay = ReadRecord(path);
    CHECK(replay.IsDirectNativeProgram());
    CHECK(replay.IsNativeProgram());
    CHECK(replay.HasNativeInstructions());
    CHECK(SameInstructions(replay.NativeInstructions(), PROGRAM));
    const DirectRun replayed = TranslateKept(replay, *settings);
    CHECK(replayed.spirv == live.spirv);
    CHECK(LayoutOf(replayed.info) == LayoutOf(live.info));

    // Direct container bytes alone must never opt a Switch 1 cache reader into Ampere.
    Settings::SetCurrentProgramIsSwitch2(false);
    const VideoCommon::FileEnvironment foreign = ReadRecord(path);
    Settings::SetCurrentProgramIsSwitch2(true);
    CHECK_FALSE(foreign.IsDirectNativeProgram());
    CHECK_FALSE(foreign.IsNativeProgram());
    CHECK(foreign.NativeInstructions().empty());

    // A container this build cannot read is that pipeline's shader error, never a Maxwell program
    std::vector<u8> bytes = ReadBytes(path);
    const u64 magic = Shader::Ampere::DIRECT_CONTAINER_MAGIC;
    const auto* const magic_bytes = reinterpret_cast<const u8*>(&magic);
    const auto at = std::search(bytes.begin(), bytes.end(), magic_bytes, magic_bytes + sizeof(magic));
    REQUIRE(at != bytes.end());
    REQUIRE(at - bytes.begin() >= static_cast<std::ptrdiff_t>(sizeof(u64)));
    *(at - static_cast<std::ptrdiff_t>(sizeof(u64))) ^= 0x01;   // the container's format version
    WriteBytes(path, bytes);
    VideoCommon::FileEnvironment broken = ReadRecord(path);
    std::filesystem::remove(path);
    CHECK(broken.IsDirectNativeProgram());
    CHECK(broken.IsNativeProgram());
    CHECK(broken.NativeInstructions().empty());
    CHECK_THROWS_AS(TranslateKept(broken, *settings), Shader::RuntimeError);
}

TEST_CASE("Ampere direct: what the direct frontend refuses is the pipeline's shader error", "[video_core][ampere][amp_direct]") {
    std::string why;
    const std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    const std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no Vulkan device: " << why);
    }
    ConstantBanks banks = MakeBanks(0);
    const nvn_eden_query query = banks.Query();

    const VideoCommon::Nvn::NvnShaderSource refused_source = MakeComputeSource(UNWAITED, {1, 1, 1});
    const std::shared_ptr<VideoCommon::LoweredNativeCode> kept = KeepDirect(refused_source, UNWAITED);
    REQUIRE(kept != nullptr);
    VideoCommon::Nvn::NvnEnvironment env{refused_source, &query, kept};
    CHECK_THROWS_WITH(TranslateKept(env, *settings),
                      Catch::Matchers::ContainsSubstring("SensitiveSemantics ScoreboardReadBeforeArrival"));

    // The refusal leaves nothing behind for the next program
    const VideoCommon::Nvn::NvnShaderSource source = MakeComputeSource(PROGRAM, {1, 1, 1});
    VideoCommon::Nvn::NvnEnvironment good{source, &query, KeepDirect(source, PROGRAM)};
    CHECK(Summarize(TranslateKept(good, *settings).spirv).valid);
}

TEST_CASE("NVN2 compute scratch reads zero until each word is written",
          "[video_core][ampere][amp_direct][local_zero]") {
    namespace IR = Shader::IR;
    const Switch2Title title;
    std::string why;
    const auto device = ComputeDevice::Open(why);
    const auto settings = ChooseSettings(device.get());
    if (!device || !settings) {
        SKIP("no Vulkan device: " << why);
    }
    const auto source = MakeComputeSource(PROGRAM, {1, 1, 1});
    ConstantBanks banks = MakeBanks(0U);
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query, KeepDirect(source, PROGRAM)};
    Shader::ObjectPool<IR::Inst> inst_pool{8192};
    Shader::ObjectPool<IR::Block> block_pool{32};
    auto program = VideoCommon::TranslateDirectNative(inst_pool, block_pool, env,
                                                       settings->host_info, settings->profile);
    program.local_memory_size = 4096;
    bool tested = false;
    for (auto* block : program.blocks) {
        for (auto it = block->begin(); it != block->end(); ++it) {
            if (it->GetOpcode() != IR::Opcode::WriteGlobal32) {
                continue;
            }
            IR::IREmitter ir{*block, it};
            const auto idx = ir.BitwiseAnd(IR::U32{it->Arg(1)}, ir.Imm32(1023U));
            const auto next = ir.BitwiseXor(idx, ir.Imm32(1U));
            const auto far_word = ir.BitwiseXor(idx, ir.Imm32(32U));
            auto errors = ir.LoadLocal(idx);
            ir.WriteLocal(idx, ir.Imm32(0xa55a1234U));
            errors = ir.BitwiseOr(errors, ir.LoadLocal(next));
            errors = ir.BitwiseOr(errors, ir.LoadLocal(far_word));
            ir.WriteLocal(next, ir.Imm32(0x87654321U));
            errors = ir.BitwiseOr(errors, ir.BitwiseXor(ir.LoadLocal(idx), ir.Imm32(0xa55a1234U)));
            ir.WriteLocal(idx, ir.Imm32(0U));
            errors = ir.BitwiseOr(errors, ir.LoadLocal(idx));
            errors = ir.BitwiseOr(errors, ir.BitwiseXor(ir.LoadLocal(next), ir.Imm32(0x87654321U)));
            it->SetArg(1, errors);
            tested = true;
        }
    }
    REQUIRE(tested);
    const auto spirv = Shader::Backend::SPIRV::EmitSPIRV(settings->profile, program);
    REQUIRE(Summarize(spirv).valid);
    for (const u32 index : {0U, 1U, 31U, 32U, 63U, 64U, 1023U}) {
        CAPTURE(index);
        const u32 input = index - IMMEDIATE;
        std::vector<u8> storage(STORAGE_BYTES, 0xff);
        std::memcpy(storage.data(), &input, sizeof(input));
        auto buffers = BuffersFor(program.info, banks, storage);
        REQUIRE_FALSE(buffers.empty());
        REQUIRE(device->Run(spirv, buffers, {1, 1, 1}) == "");
        CHECK(WordAt(buffers.back().data, 4) == 0U);
    }
}
