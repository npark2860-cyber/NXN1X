// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Graphics stages of Switch 2 programs on the GPU (ampere_exec_graphics.h): a handmade fragment program through the
// product's path, the harness's own vertex stage read back through transform feedback, and the corpus's vertex and
// fragment programs through both frontends, compared bit for bit.

#include <array>
#include <bit>
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "ampere_direct_corpus.h"
#include "ampere_exec.h"
#include "ampere_exec_graphics.h"
#include "ampere_exec_record.h"
#include "ampere_exec_stage_io.h"
#include "common/cityhash.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/emit.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/varying_state.h"
#include "video_core/native_lowering.h"
#include "video_core/nvn/nvn_shader_env.h"

namespace {
using namespace AmpereExec;
using namespace AmpereExec::Graphics;
namespace IR = Shader::IR;
using VideoCommon::Nvn::NvnShaderSource;

constexpr int NVN_STAGE_VERTEX = 0;
constexpr int NVN_STAGE_FRAGMENT = 1;
constexpr size_t INST_POOL = 8192;   // the pool sizes of TranslateLegacy
constexpr size_t BLOCK_POOL = 32;
constexpr size_t FLOW_POOL = 32;
constexpr u32 ADDEND_BANK = 3;
constexpr u32 ADDEND_OFFSET = 0x10;
constexpr u32 ADDEND = 0x00010000;
constexpr u32 IMMEDIATE = 0x1234;
constexpr u32 CORPUS_BANKS = 18;   // c0..c17, every bank a stage can bind
constexpr u32 CORPUS_VALUES = 16;   // bank and storage words are 0..15 over and over
constexpr size_t CORPUS_STORAGE_BYTES = 0x1000;
constexpr u32 CAPTURE_VERTICES = 6;   // two triangles: a vertex program sees six vertex indices and input values
constexpr u32 TRIANGLE_VERTICES = 3;
constexpr u32 PROBE_GENERIC = 5;   // a generic besides 0 for the generated stage's self-check

// The handmade fragment program: render target 0 = (generic 0's x, c3[0x10], 0x1234, their 32-bit sum). Encodings
// checked with nvdis.py; the IADD3 waits for the IPA's scoreboard.
constexpr std::array FRAGMENT_PROGRAM{
    Instruction{{0x00007326, 0x000000ff, 0x000e4020, 0x000e2200}},   // IPA.CONSTANT R0, a[0x80]
    Instruction{{0x00017a02, 0x00c00400, 0x00000f00, 0x000fe200}},   // MOV R1, c[0x3][0x10]
    Instruction{{0x00027802, IMMEDIATE, 0x00000f00, 0x000fe200}},    // MOV R2, 0x1234
    Instruction{{0x00037210, 0x00000001, 0x07ffe0ff, 0x001fe200}},   // IADD3 R3, R0, R1, RZ
    Instruction{{0x0000794d, 0x00000000, 0x03800000, 0x000fea00}},   // EXIT
    Instruction{{0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}},   // BRA to itself
};

static_assert(sizeof(Shader::ProgramHeader) <= Control2::GRAPHICS_HEADER);

/// The code area's header of the handmade program: a pixel shader SPH (the fields as the corpus's fragment headers
/// carry them) reading generic 0's x flat and writing all four components of render target 0.
std::array<u8, Control2::GRAPHICS_HEADER> FragmentHeader() {
    constexpr u32 SPH_TYPE_PIXEL = 2;
    constexpr u32 SPH_VERSION = 4;
    constexpr u32 SHADER_TYPE_PIXEL = 5;
    constexpr u32 SASS_VERSION = 6;
    constexpr u32 TARGET0_RGBA = 0xf;
    Shader::ProgramHeader sph{};
    // Zero the bytes of every union member, not only the first one's
    std::memset(&sph, 0, sizeof(sph));
    sph.common0.sph_type.Assign(SPH_TYPE_PIXEL);
    sph.common0.version.Assign(SPH_VERSION);
    sph.common0.shader_type.Assign(SHADER_TYPE_PIXEL);
    sph.common0.mrt_enable.Assign(1);
    sph.common0.sass_version.Assign(SASS_VERSION);
    sph.ps.imap_generic_vector[0].x.Assign(Shader::PixelImap::Constant);
    sph.ps.omap.target = TARGET0_RGBA;
    std::array<u8, Control2::GRAPHICS_HEADER> header{};
    std::memcpy(header.data(), &sph, sizeof(sph));
    return header;
}

/// A code area as the NVN2 files hold it: header, instructions, c1.
std::vector<u8> AreaOf(std::span<const u8> header, std::span<const Instruction> code, std::span<const u8> c1) {
    std::vector<u8> area(header.begin(), header.end());
    const auto* const bytes = reinterpret_cast<const u8*>(code.data());
    area.insert(area.end(), bytes, bytes + code.size_bytes());
    area.insert(area.end(), c1.begin(), c1.end());
    return area;
}

NvnShaderSource MakeHandmadeFragment() {
    const std::array<u8, Control2::GRAPHICS_HEADER> header = FragmentHeader();
    const std::vector<u8> area = AreaOf(header, FRAGMENT_PROGRAM, {});
    std::array<u8, Control2::READ_SIZE> control{};
    const auto put = [&control](u32 offset, u32 value) {
        std::memcpy(control.data() + offset, &value, sizeof(value));
    };
    put(0, Control2::MAGIC);
    put(4, Control2::VERSION);
    put(Control2::C1_BEGIN, static_cast<u32>(area.size()));
    put(Control2::CODE_SIZE, static_cast<u32>(area.size()));
    control[Control2::STAGE] = static_cast<u8>(NVN_STAGE_FRAGMENT);
    return MakeSource(control, area);
}

std::string MessageOf(const std::exception& e) {
    const std::string message = e.what();
    return message.empty() ? std::string{"exception without a message"} : message;
}

/// A graphics stage translated to IR, kept to be emitted with the harness's runtime information. The pools outlive
/// the program, which points into them.
struct StageProgram {
    std::unique_ptr<Shader::ObjectPool<IR::Inst>> inst_pool = std::make_unique<Shader::ObjectPool<IR::Inst>>(INST_POOL);
    std::unique_ptr<Shader::ObjectPool<IR::Block>> block_pool = std::make_unique<Shader::ObjectPool<IR::Block>>(BLOCK_POOL);
    IR::Program program;
    u64 hash{};   // GenericEnvironment::Analyze
    std::vector<u32> spirv;
    std::string error;   // empty while it translates and emits
};

/// TranslateLegacy's steps (the product's CreateGraphicsPipeline up to TranslateProgram), the IR kept.
StageProgram TranslateLegacyStage(const NvnShaderSource& source, const nvn_eden_query* query, const HostSettings& settings) {
    StageProgram stage;
    try {
        VideoCommon::Nvn::NvnEnvironment env{source, query};
        stage.hash = env.Analyze().value_or(0);
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{FLOW_POOL};
        // The flow graph starts past the program header, as CreateGraphicsPipeline starts it
        const u32 flow_start = env.StartAddress() + static_cast<u32>(sizeof(Shader::ProgramHeader));
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, flow_start};
        stage.program = Shader::Maxwell::TranslateProgram(*stage.inst_pool, *stage.block_pool, env, cfg, settings.host_info);
    } catch (const std::exception& e) {
        stage.error = MessageOf(e);
    }
    return stage;
}

/// The capture of GenericEnvironment::LowerNativeCode for an NVN2 graphics stage: the instructions after the code area's
/// header, from program_base 0, until the capture completes or the code area ends.
std::vector<Instruction> CaptureGraphics(const NvnShaderSource& source) {
    using Shader::Ampere::ProgramCaptureState;
    std::vector<Instruction> native;
    ProgramCaptureState capture;
    for (u32 index = 0; index < ProgramCaptureState::MaximumInstructions; ++index) {
        const size_t address = Control2::GRAPHICS_HEADER + size_t{index} * sizeof(Instruction);
        if (address + sizeof(Instruction) > source.code.size()) {
            if (!native.empty()) {
                break;
            }
            throw Shader::RuntimeError("Native shader instruction past the code area at {:#x}", address);
        }
        Instruction instruction{};
        std::memcpy(&instruction, source.code.data() + address, sizeof(instruction));
        native.push_back(instruction);
        const ProgramCaptureState::Result status = capture.Observe(instruction, index);
        if (status == ProgramCaptureState::Result::InvalidTarget) {
            throw Shader::RuntimeError("Native shader branch outside capture bounds at +{:#x}", index * sizeof(Instruction));
        }
        if (status == ProgramCaptureState::Result::Complete) {
            break;
        }
    }
    return native;
}

/// Why MakeDirectNativeCode refused a program, in the words its log uses.
std::string FlowRefusalOf(const Shader::Ampere::NativeProgram& program) {
    const auto cfg = Shader::Ampere::Flow::BuildCFG(program.code, program.constants);
    if (cfg) {
        return "UnrepresentableSemantics TextureBankDiffers";
    }
    return fmt::format("{} {}", Shader::Ampere::NameOf(cfg.GetError().kind), Shader::Ampere::NameOf(cfg.GetError().reason));
}

/// "<ErrorKind> <Reason>" of TranslateDirectNative's refusal, else the whole message.
std::string RefusalOf(std::string_view message) {
    constexpr std::string_view MARK = " refused: ";
    const size_t at = message.find(MARK);
    return std::string{at == std::string_view::npos ? message : message.substr(at + MARK.size())};
}

/// The direct frontend as amp rescue reaches it (NvnEnvironment::RescueNativeCode), for a program the lowering takes
/// too: capture, MakeNvn2NativeProgram, MakeDirectNativeCode, an environment holding it, TranslateDirectNative.
StageProgram TranslateDirectStage(const NvnShaderSource& source, const nvn_eden_query* query, const HostSettings& settings) {
    StageProgram stage;
    try {
        const std::vector<Instruction> native = CaptureGraphics(source);
        const Shader::Ampere::NativeProgram program =
            VideoCommon::Nvn::MakeNvn2NativeProgram(source, native, Control2::GRAPHICS_HEADER);
        const std::shared_ptr<VideoCommon::LoweredNativeCode> kept =
            VideoCommon::MakeDirectNativeCode(program, VideoCommon::NativeTrapOffsets(native), "amp_graphics");
        if (!kept) {
            stage.error = FlowRefusalOf(program);
            return stage;
        }
        VideoCommon::Nvn::NvnEnvironment env{source, query, kept};
        stage.hash = env.Analyze().value_or(0);
        stage.program = VideoCommon::TranslateDirectNative(*stage.inst_pool, *stage.block_pool, env, settings.host_info,
                                                            settings.profile);
    } catch (const std::exception& e) {
        stage.error = RefusalOf(MessageOf(e));
    }
    return stage;
}

/// A first stage's runtime information, as MakeRuntimeInfo gives it: every earlier store set.
Shader::RuntimeInfo FirstStageRuntime() {
    Shader::RuntimeInfo runtime{};
    runtime.previous_stage_stores.mask.set();
    return runtime;
}

/// The product's last steps before SPIR-V (vk_pipeline_cache.cpp): legacy attributes to generics, then EmitSPIRV with
/// the stage's own bindings from 0.
void Emit(StageProgram& stage, const HostSettings& settings, const Shader::RuntimeInfo& runtime) {
    try {
        Shader::Maxwell::ConvertLegacyToGeneric(stage.program, runtime);
        Shader::Backend::Bindings bindings{};
        stage.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, runtime, stage.program, bindings);
    } catch (const std::exception& e) {
        stage.error = "emit: " + MessageOf(e);
    }
}

/// The generated vertex stage for fragment programs and their runtime information: it writes every generic any of them
/// loads, and their color targets are unsigned words, so the readback is the bits each program wrote.
struct FragmentPair {
    std::vector<u32> vertex;
    Shader::RuntimeInfo runtime{};
};

FragmentPair PairFragments(const Shader::Profile& profile, std::span<StageProgram* const> fragments) {
    std::bitset<IR::NUM_GENERICS> generics;
    for (StageProgram* const stage : fragments) {
        // Legacy inputs move to generics first, every generic counted as stored, so they take generics the stage does not load
        Shader::Maxwell::ConvertLegacyToGeneric(stage->program, FirstStageRuntime());
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (stage->program.info.loads.Generic(index)) {
                generics.set(index);
            }
        }
    }
    FragmentPair pair;
    Shader::VaryingState stores;
    pair.vertex = GenerateFullScreenVertex(profile, generics, stores);
    pair.runtime.previous_stage_stores = stores;
    pair.runtime.color_output_types.fill(Shader::AttributeType::UnsignedInt);
    return pair;
}

u32 WordOf(const StageOutputs::Output& output, u32 item, u32 component) {
    return output.words.at(size_t{item} * output.item_words + component);
}

} // namespace

TEST_CASE("Ampere graphics: distinguish fragment colour parameters from blit coordinates",
          "[video_core][ampere][amp_blit_constants]") {
    const auto source = MakeHandmadeFragment();
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.HasNativeInstructions());
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto word = [&](u32 offset) {
        return ir.BitCast<IR::F32>(ir.GetCbuf(ir.Imm32(17u), ir.Imm32(offset)));
    };
    const auto sample = [&](IR::F32 x) {
        IR::TextureInstInfo info{};
        info.type.Assign(Shader::TextureType::Color2D);
        const auto uv = ir.CompositeConstruct(x, ir.Imm32(0.5f));
        const auto rgba = ir.ImageSampleImplicitLod(ir.Imm32(0u), uv, {}, {}, {}, info);
        return IR::F32{ir.CompositeExtract(rgba, 0)};
    };
    const auto scale = word(0);
    const auto flag = word(12);
    bool blit{};
    SECTION("a colour transform uses a scale and an enable flag from the same table") {
        const auto channel = sample(ir.Imm32(0.5f));
        const auto adjusted = ir.FPMul(channel, scale);
        const auto enabled = ir.FPGreaterThan(flag, ir.Imm32(0.0f));
        ir.SetFragColor(0, 0, IR::F32{ir.Select(enabled, adjusted, channel)});
    }
    SECTION("a blit uses the same offsets to compute a texture coordinate") {
        blit = true;
        ir.SetFragColor(0, 0, sample(IR::F32{ir.FPMul(scale, flag)}));
    }
    Shader::Optimization::BlitConstantsPass(env, program);
    CHECK(program.info.uses_render_area == blit);
    const auto reads = std::ranges::count_if(block.Instructions(), [](const IR::Inst& inst) {
        return inst.GetOpcode() == IR::Opcode::GetCbufU32;
    });
    CHECK(reads == (blit ? 0 : 2));
}

TEST_CASE("Ampere graphics: bounded material IDs keep the shader-selected texture",
          "[video_core][ampere][amp_bounded_pool]") {
    const auto source = MakeHandmadeFragment();
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.IsNativeProgram());
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto uv = ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f));
    const auto sample = [&](IR::U32 handle) {
        IR::TextureInstInfo info{};
        info.type.Assign(Shader::TextureType::Color2D);
        ir.Reference(ir.ImageSampleImplicitLod(handle, uv, {}, {}, {}, info));
    };
    const auto sampler = ir.GetCbuf(ir.Imm32(2u), ir.Imm32(0x578u));
    const auto x = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(0x0u));
    u32 limit = 0x7eff, fallback = 256, cap = 65536;
    bool valid = false, use_other = false, enabled = true, signed_check = false;
    SECTION("exact upper bound") { valid = true; }
    SECTION("smaller bounded range") { valid = true; limit = 0x7f; }
    SECTION("first invalid texture") { limit = 0x7f00; }
    SECTION("fallback outside range") { fallback = 0x8000; }
    SECTION("different selected value") { use_other = true; }
    SECTION("negative inputs escape signed comparison") { signed_check = true; }
    SECTION("insufficient device limits") { cap = 2048; }
    SECTION("no nonuniform support") { enabled = false; }
    const auto delta = IR::U32{ir.IAdd(x, ir.Imm32(0xffffff00u))};
    const auto cond = ir.IGreaterThan(delta, ir.Imm32(limit), signed_check);
    const auto other = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(4u));
    const auto id = IR::U32{ir.Select(cond, ir.Imm32(fallback), use_other ? other : x)};
    sample(ir.BitwiseOr(id, sampler));
    sample(ir.BitwiseOr(sampler, id));
    auto host = HostSettings{}.host_info;
    host.support_handle_table_arrays = enabled;
    host.max_per_stage_descriptor_sampled_images = host.max_per_stage_resources =
        host.max_per_stage_descriptor_samplers = host.max_descriptor_set_samplers =
            host.max_descriptor_set_sampled_images = cap;
    Shader::Optimization::TexturePass(env, program, host);
    const auto& bindings = program.info.texture_descriptors;
    if (!valid) {
        for (const auto& entry : bindings) {
            CHECK_FALSE((entry.has_secondary && entry.secondary_cbuf_index == ~1U));
        }
        REQUIRE_FALSE(bindings.empty());
        return;
    }
    REQUIRE(bindings.size() == 1);
    const auto& b = bindings[0];
    CHECK(b.cbuf_index == 2);
    CHECK(b.cbuf_offset == 0x578);
    REQUIRE(b.has_secondary);
    CHECK(b.secondary_cbuf_index == ~1U);
    CHECK(b.secondary_cbuf_offset == 256);
    size_t matches{};
    for (auto& inst : block.Instructions()) {
        if (inst.GetOpcode() == IR::Opcode::ImageSampleImplicitLod &&
            inst.Arg(0).Resolve() == id) ++matches;
    }
    CHECK(matches == 2);
}

TEST_CASE("Ampere graphics: uniform indexed IPA and bound cube sampling",
          "[video_core][ampere][amp_indexed_ipa]") {
    using namespace Shader::Ampere;
    auto source = MakeHandmadeFragment();
    Shader::ProgramHeader header{};
    std::memcpy(&header, source.code.data(), sizeof(header));
    header.ps.imap_generic_vector[0].x.Assign(Shader::PixelImap::Perspective);
    std::memcpy(source.code.data(), &header, sizeof(header));
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    IR::IREmitter ir{block};
    const EmitSettings settings{Shader::Stage::Fragment, &env};
    Instruction ipa{{0x04297526, 0x000000ff, 0x080e0021, 0x000e6200}};
    bool perspective = true;
    SECTION("IPA.PASS R41, a[UR4+0x84]") {}
    SECTION("IPA.CONSTANT skips the perspective multiply") {
        ipa.words[2] |= 1u << 14;
        perspective = false;
    }
    SECTION("invalid uniform register is not treated as URZ") {
        ipa.words[0] |= 1u << 30;
        CHECK_FALSE(EmitInstruction(ir, ipa, settings).IsEmitted());
        return;
    }
    SECTION("TEX.LL.NODEP with ARRAY_CUBE and overlapping source and destination") {
        const Instruction tex{{0x20227b60, 0xe0800824, 0x059e0724, 0x101f4200}};
        REQUIRE(Decode(tex, InstIndex{0}).HasValue());
        const auto result = EmitInstruction(ir, tex, settings);
        INFO(result.refusal);
        REQUIRE(result.IsEmitted());
        CHECK(result.unconfirmed.empty());
        CHECK(result.reads.test(Slot::R + 36));
        CHECK(result.writes.test(Slot::R + 36));
        return;
    }
    const auto form = Decode(ipa, InstIndex{0});
    REQUIRE(form.HasValue());
    const auto operands = OperandsOf(ipa, *form.Value());
    REQUIRE(operands.described);
    CHECK(operands.reads.test(Slot::UR + 4));
    CHECK(operands.writes.test(Slot::R + 41));
    const auto result = EmitInstruction(ir, ipa, settings);
    INFO(result.refusal);
    REQUIRE(result.IsEmitted());
    CHECK(result.reads == operands.reads);
    CHECK(result.writes == operands.writes);
    unsigned indexed{}, multiplies{};
    for (const auto& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::GetAttributeIndexed) {
            ++indexed;
            const auto* address = inst.Arg(0).InstRecursive();
            REQUIRE(address->GetOpcode() == IR::Opcode::IAdd32);
            CHECK(address->Arg(1) == ir.Imm32(0x84u));
        }
        multiplies += inst.GetOpcode() == IR::Opcode::FPMul32;
    }
    CHECK(indexed == 1);
    CHECK(multiplies == (perspective ? 1u : 0u));
}

TEST_CASE("Ampere graphics: indexed fragment inputs track reachable components",
          "[video_core][ampere][amp_indexed_input]") {
    auto source = MakeHandmadeFragment();
    Shader::ProgramHeader header{};
    REQUIRE(source.code.size() >= sizeof(header));
    std::memcpy(&header, source.code.data(), sizeof(header));
    for (auto& vector : header.ps.imap_generic_vector) {
        vector.x.Assign(Shader::PixelImap::Perspective);
        vector.y.Assign(Shader::PixelImap::Perspective);
        vector.z.Assign(Shader::PixelImap::Perspective);
        vector.w.Assign(Shader::PixelImap::Perspective);
    }
    header.ps.imap_generic_vector[2].z.Assign(Shader::PixelImap::Unused);
    std::memcpy(source.code.data(), &header, sizeof(header));
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.IsNativeProgram());
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto index = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(0u));
    const IR::U32 base{ir.ShiftLeftLogical(index, ir.Imm32(4u))};
    for (const u32 offset : {132u, 128u, 136u}) {
        (void)ir.GetAttributeIndexed(IR::U32{ir.IAdd(base, ir.Imm32(offset))});
    }
    bool all_w = false;
    bool first_w = false;
    SECTION("aligned vector reads only XYZ") {}
    SECTION("explicit W read") {
        (void)ir.GetAttribute(IR::Attribute::Generic0W);
        first_w = true;
    }
    SECTION("indexed W read") {
        (void)ir.GetAttributeIndexed(IR::U32{ir.IAdd(ir.Imm32(140u), base)});
        all_w = true;
    }
    SECTION("unconstrained address") {
        (void)ir.GetAttributeIndexed(index);
        all_w = true;
    }
    Shader::Optimization::CollectShaderInfoPass(env, program);
    const auto& loads = program.info.loads;
    CHECK(program.info.loads_indexed_attributes);
    CHECK(loads.Generic(0, 0));
    CHECK(loads.Generic(0, 1));
    CHECK(loads.Generic(0, 2));
    CHECK(loads.Generic(0, 3) == (all_w || first_w));
    CHECK(loads.Generic(1, 3) == all_w);
    CHECK_FALSE(loads.Generic(2, 2));
}

TEST_CASE("Ampere graphics: packed uniform predicates preserve the pool range check",
          "[video_core][ampere][amp_bounded_pool]") {
    const auto source = MakeHandmadeFragment();
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto x = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(0u));
    const auto delta = IR::U32{ir.IAdd(x, ir.Imm32(0xffffff00u))};
    const auto cond = ir.IGreaterThan(delta, ir.Imm32(0x7effu), false);
    auto mask = ir.Imm32(~0x40u);
    bool bounded = false;
    SECTION("unrelated bit updated after save") { bounded = true; }
    SECTION("another writer may set the same bit") { mask = ir.Imm32(~0x20u); }
    SECTION("dynamic mask") { mask = x; }
    const auto saved = IR::U32{ir.Select(cond, ir.Imm32(0x40u), ir.Imm32(0u))};
    const auto packed = ir.BitwiseOr(ir.BitwiseAnd(x, mask), saved);
    const auto other = IR::U32{ir.Select(ir.IGreaterThan(x, ir.Imm32(1u), false),
                                         ir.Imm32(0x20u), ir.Imm32(0u))};
    const auto updated = ir.BitwiseOr(ir.BitwiseAnd(packed, ir.Imm32(~0x20u)), other);
    const auto zero = [&](IR::U32 word) {
        return ir.GetZeroFromOp(ir.BitFieldExtract(word, ir.Imm32(6u), ir.Imm32(1u)));
    };
    const auto restored = IR::U1{ir.Select(zero(ir.Imm32(0x40u)), ir.Imm1(false),
                                           ir.LogicalNot(zero(updated)))};
    const auto id = IR::U32{ir.Select(restored, ir.Imm32(256u), x)};
    const auto sampler = ir.GetCbuf(ir.Imm32(2u), ir.Imm32(0x568u));
    const auto uv = ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f));
    IR::TextureInstInfo info{};
    info.type.Assign(Shader::TextureType::Color2D);
    ir.Reference(ir.ImageSampleImplicitLod(ir.BitwiseOr(id, sampler), uv, {}, {}, {}, info));
    auto host = HostSettings{}.host_info;
    host.support_handle_table_arrays = true;
    host.max_per_stage_descriptor_sampled_images = host.max_per_stage_resources =
        host.max_per_stage_descriptor_samplers = host.max_descriptor_set_samplers =
            host.max_descriptor_set_sampled_images = 65536;
    Shader::Optimization::TexturePass(env, program, host);
    REQUIRE(program.info.texture_descriptors.size() == 1);
    CHECK(program.info.texture_descriptors.front().UsesNvn2Pool() == bounded);
}

TEST_CASE("Ampere graphics: bounded literal and cbuf samplers retain independent texture IDs",
          "[video_core][ampere][amp_bounded_pool]") {
    const auto source = MakeHandmadeFragment();
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto x = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(0u));
    const auto delta = IR::U32{ir.IAdd(x, ir.Imm32(0xffffff00u))};
    const auto cond = ir.IGreaterThan(delta, ir.Imm32(0x7effu), false);
    const auto id = IR::U32{ir.Select(cond, ir.Imm32(256u), x)};
    const auto sampler = ir.GetCbuf(ir.Imm32(2u), ir.Imm32(0x568u));
    const auto uv = ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f));
    IR::TextureInstInfo info{};
    info.type.Assign(Shader::TextureType::Color2D);
    const auto sample = [&](IR::U32 handle) {
        ir.Reference(ir.ImageSampleImplicitLod(handle, uv, {}, {}, {}, info));
    };
    u32 bits = 0x10400000u, fallback = 0x10400100u, cap = 98304;
    bool valid = false, outside = false;
    SECTION("sampler inside the range selection") { valid = true; }
    SECTION("sampler outside the range selection") { valid = outside = true; }
    SECTION("different fallback sampler") { fallback = 0x10800100u; }
    SECTION("texture bits in the sampler") { bits |= 1u; }
    SECTION("fallback outside the pool") { fallback = 0x10408000u; }
    SECTION("room for the cbuf pool only") { cap = 65536; }
    const auto handle = outside ? ir.BitwiseOr(ir.Imm32(bits), id)
                                : IR::U32{ir.Select(cond, ir.Imm32(fallback),
                                                   ir.BitwiseOr(x, ir.Imm32(bits)))};
    sample(handle);
    sample(ir.BitwiseOr(id, sampler));
    sample(handle);
    auto host = HostSettings{}.host_info;
    host.support_handle_table_arrays = true;
    host.max_per_stage_descriptor_sampled_images = host.max_per_stage_resources =
        host.max_per_stage_descriptor_samplers = host.max_descriptor_set_samplers =
            host.max_descriptor_set_sampled_images = cap;
    Shader::Optimization::TexturePass(env, program, host);
    size_t literals{}, cbufs{}, dynamic{};
    for (const auto& entry : program.info.texture_descriptors) {
        if (!entry.UsesNvn2Pool()) continue;
        CHECK(entry.secondary_cbuf_offset == 256);
        if (entry.cbuf_index == 0) {
            CHECK(entry.cbuf_offset == bits);
            ++literals;
        } else {
            CHECK(entry.cbuf_index == 2);
            CHECK(entry.cbuf_offset == 0x568);
            ++cbufs;
        }
    }
    CHECK(cbufs == 1);
    CHECK(literals == (valid ? 1 : 0));
    if (!valid) return;
    for (auto& inst : block.Instructions()) {
        if (inst.GetOpcode() != IR::Opcode::ImageSampleImplicitLod) continue;
        const auto index = inst.Arg(0).Resolve();
        if (dynamic++ == 1 || outside) {
            CHECK(index == id);
        } else {
            REQUIRE(index.TryInstRecursive());
            CHECK(index.InstRecursive()->GetOpcode() == IR::Opcode::BitwiseAnd32);
            CHECK(index.InstRecursive()->Arg(0).Resolve() == handle);
            CHECK(index.InstRecursive()->Arg(1).Resolve() == ir.Imm32(0xfffffu));
        }
    }
    CHECK(dynamic == 3);
}

TEST_CASE("Ampere compute: literal sampler through loop-carried texture handles",
          "[video_core][ampere][amp_sampler_literal]") {
    constexpr std::array code{Instruction{{0x0000794d, 0, 0x03800000, 0x000fea00}}}; // EXIT
    const auto source = MakeComputeSource(code, {1, 1, 1});
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.IsNativeProgram());
    REQUIRE(env.ShaderStage() == Shader::Stage::Compute);
    StageProgram stage;
    auto& program = stage.program;
    program.stage = Shader::Stage::Compute;
    IR::Block entry{*stage.inst_pool}, loop{*stage.inst_pool}, tail{*stage.inst_pool},
        exit{*stage.inst_pool};
    for (auto* block : {&entry, &loop, &tail, &exit}) program.blocks.push_back(block);
    for (auto* block : {&exit, &tail, &loop, &entry}) program.post_order_blocks.push_back(block);
    entry.AddBranch(&loop);
    loop.AddBranch(&tail);
    loop.AddBranch(&exit);
    tail.AddBranch(&loop);
    IR::IREmitter ir{entry};
    const auto word = ir.GetCbuf(ir.Imm32(0u), ir.Imm32(0xe0u));
    const auto handle = ir.BitwiseOr(word, ir.Imm32(0x10100000u));
    loop.AppendNewInst(IR::Opcode::Phi, {});
    auto& phi = loop.back();
    phi.SetFlags(IR::Type::U32);
    phi.AddPhiOperand(&entry, handle);
    bool invariant{};
    SECTION("invariant") {
        invariant = true;
        phi.AddPhiOperand(&tail, IR::U32{&phi});
    }
    SECTION("different sampler on the back edge") {
        phi.AddPhiOperand(&tail, ir.BitwiseOr(word, ir.Imm32(0x10200000u)));
    }
    IR::IREmitter tex{loop};
    const auto zero = tex.Imm32(0.0f);
    const auto uv = tex.CompositeConstruct(zero, zero);
    IR::TextureInstInfo info{};
    info.type.Assign(Shader::TextureType::Color2D);
    tex.Reference(tex.ImageSampleImplicitLod(IR::U32{&phi}, uv, {}, {}, {}, info));
    Shader::Optimization::TexturePass(env, program, HostSettings{}.host_info);
    const auto& bindings = program.info.texture_descriptors;
    REQUIRE(bindings.size() == 1);
    const auto& b = bindings.front();
    CHECK((b.has_secondary && b.secondary_cbuf_index == ~0U &&
           b.secondary_cbuf_offset == 0x10100000u && b.cbuf_index == 0 &&
           b.cbuf_offset == 0xe0) == invariant);
}

TEST_CASE("Ampere compute: preserve the sampler written under the same lane vote",
          "[video_core][ampere][amp_sampler_literal]") {
    constexpr std::array code{Instruction{{0x0000794d, 0, 0x03800000, 0x000fea00}}}; // EXIT
    const auto source = MakeComputeSource(code, {1, 1, 1});
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.IsNativeProgram());
    REQUIRE(env.ShaderStage() == Shader::Stage::Compute);
    StageProgram stage;
    auto& program = stage.program;
    program.stage = Shader::Stage::Compute;
    IR::Block head{*stage.inst_pool}, update{*stage.inst_pool}, join{*stage.inst_pool},
        sample{*stage.inst_pool}, end{*stage.inst_pool};
    for (auto* block : {&head, &update, &join, &sample, &end}) program.blocks.push_back(block);
    for (auto* block : {&end, &sample, &join, &update, &head}) program.post_order_blocks.push_back(block);
    head.AddBranch(&update);
    head.AddBranch(&join);
    update.AddBranch(&join);
    join.AddBranch(&sample);
    join.AddBranch(&end);
    sample.AddBranch(&end);
    IR::IREmitter ir{head};
    const auto x = ir.GetCbuf(ir.Imm32(3u), ir.Imm32(0u));
    const auto word = ir.GetCbuf(ir.Imm32(0u), ir.Imm32(0x80u));
    const auto lane = ir.INotEqual(x, ir.Imm32(0u));
    bool match = false;
    SECTION("same vote") { match = true; }
    SECTION("opposite vote") {}
    const auto vote = ir.VoteAny(match ? lane : ir.LogicalNot(lane));
    const auto bit = ir.Imm32(32u);
    const IR::U32 saved{ir.Select(vote, bit, ir.Imm32(0u))};
    const auto bits = ir.BitwiseOr(ir.BitwiseAnd(x, ir.Imm32(~32u)), saved);
    const auto read = [&](IR::U32 v) {
        return ir.GetZeroFromOp(ir.BitFieldExtract(v, ir.Imm32(5u), ir.Imm32(1u)));
    };
    const IR::U1 restored{ir.Select(read(bit), lane, ir.LogicalNot(read(bits)))};
    ir.ConditionRef(restored);
    join.AppendNewInst(IR::Opcode::Phi, {});
    auto& phi = join.back();
    phi.SetFlags(IR::Type::U32);
    phi.AddPhiOperand(&head, x);
    phi.AddPhiOperand(&update, ir.Imm32(0x10900000u));
    IR::IREmitter merge{join};
    const auto handle = merge.BitwiseOr(word, IR::U32{&phi});
    merge.ConditionRef(lane);
    IR::IREmitter tex{sample};
    const auto zero = tex.Imm32(0.0f);
    const auto uv = tex.CompositeConstruct(zero, zero);
    IR::TextureInstInfo info{};
    info.type.Assign(Shader::TextureType::Color2D);
    tex.Reference(tex.ImageSampleImplicitLod(handle, uv, {}, {}, {}, info));
    Shader::Optimization::TexturePass(env, program, HostSettings{}.host_info);
    const auto& bindings = program.info.texture_descriptors;
    REQUIRE(bindings.size() == 1);
    const auto& b = bindings.front();
    CHECK((b.has_secondary && b.secondary_cbuf_index == ~0U &&
           b.secondary_cbuf_offset == 0x10900000u && b.cbuf_index == 0 &&
           b.cbuf_offset == 0x80) == match);
}

TEST_CASE("Ampere graphics: literal samplers remain distinct on one separate texture",
          "[video_core][ampere][amp_sampler_literal]") {
    const auto source = MakeHandmadeFragment();
    ConstantBanks banks;
    const auto query = banks.Query();
    VideoCommon::Nvn::NvnEnvironment env{source, &query};
    REQUIRE(env.IsNativeProgram());
    StageProgram stage;
    IR::Block block{*stage.inst_pool};
    auto& program = stage.program;
    program.stage = Shader::Stage::Fragment;
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);
    IR::IREmitter ir{block};
    const auto uv = ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f));
    const auto tex = ir.GetCbuf(ir.Imm32(2u), ir.Imm32(0x1a0u));
    const auto sample = [&](IR::U32 handle) {
        IR::TextureInstInfo info{};
        info.type.Assign(Shader::TextureType::Color2D);
        ir.Reference(ir.ImageSampleImplicitLod(handle, uv, {}, {}, {}, info));
    };
    sample(ir.BitwiseOr(tex, ir.Imm32(0x10900000u)));
    sample(ir.BitwiseOr(ir.Imm32(0x10500000u), tex));
    sample(ir.BitwiseOr(ir.Imm32(0x10900000u), tex));
    sample(ir.BitwiseOr(tex, ir.GetCbuf(ir.Imm32(2u), ir.Imm32(0x568u))));
    Shader::Optimization::TexturePass(env, program, HostSettings{}.host_info);
    const auto& bindings = program.info.texture_descriptors;
    REQUIRE(bindings.size() == 3);
    u32 seen{};
    for (const auto& b : bindings) {
        CHECK(b.cbuf_index == 2);
        CHECK(b.cbuf_offset == 0x1a0);
        REQUIRE(b.has_secondary);
        if (b.secondary_cbuf_index == 2) {
            CHECK(b.secondary_cbuf_offset == 0x568);
            seen |= 1;
        } else {
            CHECK(b.secondary_cbuf_index == ~0U);
            if (b.secondary_cbuf_offset == 0x10500000u) seen |= 2;
            if (b.secondary_cbuf_offset == 0x10900000u) seen |= 4;
        }
    }
    CHECK(seen == 7);
}

TEST_CASE("Ampere graphics: early tests use only the NVN2 fragment control byte",
          "[video_core][ampere][amp_graphics]") {
    auto source = MakeHandmadeFragment();
    source.control[0x5a] = 1;
    source.control[0x5c] = 1;
    for (const u8 flag : std::array<u8, 3>{0, 1, 0x80}) {
        source.control[0x5b] = flag;
        const VideoCommon::Nvn::NvnEnvironment env{source, nullptr};
        CHECK(source.Nvn2EarlyFragmentTests() == (flag != 0));
        CHECK(env.EarlyFragmentTests() == (flag != 0));
    }
    source.control_size = 0x5b;
    CHECK_FALSE(source.Nvn2EarlyFragmentTests());
    source.control_size = 0x5c;
    CHECK(source.Nvn2EarlyFragmentTests());
    source.nvn_stage = 5; // compute workgroup size overlaps this byte
    CHECK_FALSE(source.Nvn2EarlyFragmentTests());
    source.nvn_stage = 1;
    source.nvn2 = false;
    CHECK_FALSE(source.Nvn2EarlyFragmentTests());
}

TEST_CASE("Ampere graphics: a handmade fragment program draws through the product path", "[video_core][ampere][amp_graphics]") {
    std::string why;
    const std::unique_ptr<GraphicsDevice> device = GraphicsDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device with a graphics queue: " << why);
    }
    const std::optional<HostSettings> settings = ChooseGraphicsSettings(why);
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    ConstantBanks banks;
    banks.Set(ADDEND_BANK, ADDEND_OFFSET, ADDEND);
    const nvn_eden_query query = banks.Query();
    const NvnShaderSource source = MakeHandmadeFragment();

    const Translation gate = TranslateLegacy(source, &query, *settings);
    INFO("TranslateLegacy: " << gate.error);
    REQUIRE(gate.error.empty());
    StageProgram legacy = TranslateLegacyStage(source, &query, *settings);
    REQUIRE(legacy.error.empty());
    const std::array stages{&legacy};
    const FragmentPair pair = PairFragments(settings->profile, stages);
    Emit(legacy, *settings, pair.runtime);
    INFO("emit: " << legacy.error);
    REQUIRE(legacy.error.empty());

    const StageRun run = RunFragment(*device, pair.vertex, legacy.spirv, legacy.program.info, banks, {});
    INFO("run: " << run.error);
    REQUIRE(run.error.empty());
    const auto color = run.outputs.outputs.find("location 0.0");
    REQUIRE(color != run.outputs.outputs.end());
    REQUIRE(color->second.words.size() == size_t{TARGET_PIXELS} * 4);
    // Generic 0 is flat: the first vertex's value on every pixel
    const u32 flat = std::bit_cast<u32>(GeneratedValue(0, 0, CornerOf(0)));
    const std::array expected{flat, ADDEND, IMMEDIATE, flat + ADDEND};
    size_t wrong{};
    for (size_t index = 0; index < color->second.words.size(); ++index) {
        wrong += color->second.words[index] != expected[index % expected.size()] ? 1 : 0;
    }
    INFO(fmt::format("pixel 0: {:#010x} {:#010x} {:#010x} {:#010x}", WordOf(color->second, 0, 0), WordOf(color->second, 0, 1),
                     WordOf(color->second, 0, 2), WordOf(color->second, 0, 3)));
    CHECK(wrong == 0);
}

TEST_CASE("Ampere graphics: the generated vertex stage reads back through transform feedback", "[video_core][ampere][amp_graphics]") {
    std::string why;
    const std::unique_ptr<GraphicsDevice> device = GraphicsDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device with a graphics queue: " << why);
    }
    if (!device->CanCapture()) {
        SKIP("no transform feedback on " << device->Properties().deviceName);
    }
    const std::optional<HostSettings> settings = ChooseGraphicsSettings(why);
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    std::bitset<IR::NUM_GENERICS> generics;
    generics.set(0);
    generics.set(PROBE_GENERIC);
    Shader::VaryingState stores;
    const std::vector<u32> vertex = GenerateFullScreenVertex(settings->profile, generics, stores);

    const StageRun run = RunVertex(*device, vertex, Shader::Info{}, ConstantBanks{}, {}, TRIANGLE_VERTICES);
    INFO("run: " << run.error);
    REQUIRE(run.error.empty());
    const auto& outputs = run.outputs.outputs;
    REQUIRE(outputs.contains("Position"));
    REQUIRE(outputs.contains("location 0.0"));
    REQUIRE(outputs.contains(fmt::format("location {}.0", PROBE_GENERIC)));
    for (u32 index = 0; index < TRIANGLE_VERTICES; ++index) {
        const u32 corner = CornerOf(index);
        for (u32 component = 0; component < 4; ++component) {
            CHECK(WordOf(outputs.at("Position"), index, component) == std::bit_cast<u32>(CornerPosition(corner)[component]));
            for (const u32 generic : {0U, PROBE_GENERIC}) {
                const StageOutputs::Output& output = outputs.at(fmt::format("location {}.0", generic));
                CHECK(WordOf(output, index, component) == std::bit_cast<u32>(GeneratedValue(generic, component, corner)));
            }
        }
    }
}

namespace {

/// How one corpus program compared.
struct Comparison {
    std::string status;   // ok, differs, skipped, error
    std::string reason;
    u64 legacy_hash{};
    u64 direct_hash{};
    u64 legacy_spirv{};
    u64 direct_spirv{};
};

u64 HashOf(std::span<const u32> spirv) {
    return spirv.empty() ? 0 : Common::CityHash64(reinterpret_cast<const char*>(spirv.data()), spirv.size_bytes());
}

/// The run-time inputs of a corpus program: every bank words 0..15 over and over, c1 the program's own words (the ones
/// the translation reads), every storage buffer words 0..15.
struct CorpusInputs {
    ConstantBanks banks;
    std::vector<u8> storage;
};

CorpusInputs BaseInputs() {
    CorpusInputs inputs;
    for (u32 bank = 0; bank < CORPUS_BANKS; ++bank) {
        for (u32 offset = 0; offset < CONSTANT_BUFFER_BYTES; offset += sizeof(u32)) {
            inputs.banks.Set(bank, offset, (offset / sizeof(u32)) % CORPUS_VALUES);
        }
    }
    inputs.storage.resize(CORPUS_STORAGE_BYTES);
    for (size_t offset = 0; offset < inputs.storage.size(); offset += sizeof(u32)) {
        const u32 word = static_cast<u32>((offset / sizeof(u32)) % CORPUS_VALUES);
        std::memcpy(inputs.storage.data() + offset, &word, sizeof(word));
    }
    return inputs;
}

ConstantBanks BanksFor(const CorpusInputs& base, std::span<const u8> c1) {
    ConstantBanks banks = base.banks;
    for (size_t offset = 0; offset + sizeof(u32) <= c1.size() && offset < CONSTANT_BUFFER_BYTES; offset += sizeof(u32)) {
        u32 word{};
        std::memcpy(&word, c1.data() + offset, sizeof(word));
        banks.Set(1, static_cast<u32>(offset), word);
    }
    return banks;
}

/// Both stages emitted, their resources ones the harness binds: empty, else the comparison's verdict.
std::optional<Comparison> Unrunnable(const StageProgram& legacy, const StageProgram& direct) {
    if (!legacy.error.empty() || !direct.error.empty()) {
        return Comparison{.status = "error", .reason = legacy.error.empty() ? "direct " + direct.error : "legacy " + legacy.error};
    }
    for (const StageProgram* const stage : {&legacy, &direct}) {
        if (const std::string missing = UnsuppliedResources(stage->program.info); !missing.empty()) {
            return Comparison{.status = "skipped", .reason = fmt::format("{} binds {}", stage == &legacy ? "legacy" : "direct", missing)};
        }
    }
    return std::nullopt;
}

Comparison Judge(const StageRun& legacy, const StageRun& direct, std::string_view item) {
    if (!legacy.error.empty()) {
        return {.status = "error", .reason = "legacy run: " + legacy.error};
    }
    if (!direct.error.empty()) {
        return {.status = "error", .reason = "direct run: " + direct.error};
    }
    std::string difference = FirstDifference(legacy.outputs, direct.outputs, item);
    return {.status = difference.empty() ? "ok" : "differs", .reason = std::move(difference)};
}

Comparison RunPrograms(GraphicsDevice& device, const AmpereDirect::CorpusProgram& file, const HostSettings& settings,
                       const ConstantBanks& banks, const CorpusInputs& base, StageProgram& legacy, StageProgram& direct) {
    if (file.stage == NVN_STAGE_FRAGMENT) {
        const std::array stages{&legacy, &direct};
        const FragmentPair pair = PairFragments(settings.profile, stages);
        Emit(legacy, settings, pair.runtime);
        Emit(direct, settings, pair.runtime);
        if (std::optional<Comparison> verdict = Unrunnable(legacy, direct)) {
            return *verdict;
        }
        const StageRun legacy_run = RunFragment(device, pair.vertex, legacy.spirv, legacy.program.info, banks, base.storage);
        const StageRun direct_run = RunFragment(device, pair.vertex, direct.spirv, direct.program.info, banks, base.storage);
        return Judge(legacy_run, direct_run, "pixel");
    }
    if (!device.CanCapture()) {
        return {.status = "skipped", .reason = "the device has no transform feedback"};
    }
    Emit(legacy, settings, FirstStageRuntime());
    Emit(direct, settings, FirstStageRuntime());
    if (std::optional<Comparison> verdict = Unrunnable(legacy, direct)) {
        return *verdict;
    }
    const StageRun legacy_run = RunVertex(device, legacy.spirv, legacy.program.info, banks, base.storage, CAPTURE_VERTICES);
    const StageRun direct_run = RunVertex(device, direct.spirv, direct.program.info, banks, base.storage, CAPTURE_VERTICES);
    return Judge(legacy_run, direct_run, "vertex");
}

/// Translated with no query (constant reads 0, as for a recipe built before a draw), as the baseline records are.
Comparison Compare(GraphicsDevice& device, const AmpereDirect::CorpusProgram& file, const HostSettings& settings,
                   const CorpusInputs& base) {
    try {
        const NvnShaderSource source = MakeSource(file.control, AreaOf(file.header, file.code, file.c1));
        const Translation gate = TranslateLegacy(source, nullptr, settings);
        if (!gate.error.empty()) {
            return {.status = "skipped", .reason = "legacy: " + gate.error};
        }
        StageProgram legacy = TranslateLegacyStage(source, nullptr, settings);
        StageProgram direct = TranslateDirectStage(source, nullptr, settings);
        const u64 legacy_hash = legacy.hash;
        const u64 direct_hash = direct.hash;
        Comparison result{.status = "skipped", .legacy_hash = legacy_hash, .direct_hash = direct_hash};
        if (!legacy.error.empty() || !direct.error.empty()) {
            result.reason = legacy.error.empty() ? "direct: " + direct.error : "legacy: " + legacy.error;
            return result;
        }
        const ConstantBanks banks = BanksFor(base, file.c1);
        result = RunPrograms(device, file, settings, banks, base, legacy, direct);
        result.legacy_hash = legacy_hash;
        result.direct_hash = direct_hash;
        result.legacy_spirv = HashOf(legacy.spirv);
        result.direct_spirv = HashOf(direct.spirv);
        return result;
    } catch (const std::exception& e) {
        return {.status = "error", .reason = MessageOf(e)};
    }
}

std::string JsonLine(const AmpereDirect::CorpusProgram& file, const Comparison& comparison) {
    return fmt::format("{{\"file\":{},\"stage\":\"{}\",\"status\":\"{}\",\"reason\":{},\"legacy_hash\":\"{:016x}\","
                       "\"direct_hash\":\"{:016x}\",\"legacy_spirv\":\"{:016x}\",\"direct_spirv\":\"{:016x}\"}}",
                       JsonText(file.name), file.stage == NVN_STAGE_VERTEX ? "vertex" : "fragment", comparison.status,
                       JsonText(comparison.reason), comparison.legacy_hash, comparison.direct_hash, comparison.legacy_spirv,
                       comparison.direct_spirv);
}

} // namespace

/// Run on request: ampere_tests "[.amp_graphics]" with NXN1X_AMP_DUMPS (corpus folders, ';' between) and
/// NXN1X_AMP_GRAPHICS_OUT (the folder graphics.jsonl goes to).
TEST_CASE("Ampere graphics: corpus vertex and fragment programs, legacy against direct", "[.amp_graphics]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_folder = std::getenv("NXN1X_AMP_GRAPHICS_OUT");
    if (dumps == nullptr || out_folder == nullptr || dumps[0] == '\0' || out_folder[0] == '\0') {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_GRAPHICS_OUT");
    }
    // In rescue mode the legacy path itself hands refused programs to the direct frontend
    if (VideoCommon::NativeFrontendMode() != VideoCommon::NativeFrontend::Legacy) {
        FAIL("NXN1X_AMPERE must be unset or legacy for this comparison");
    }
    std::string why;
    std::unique_ptr<GraphicsDevice> device = GraphicsDevice::Open(why);
    if (!device) {
        SKIP("no Vulkan device with a graphics queue: " << why);
    }
    const std::optional<HostSettings> settings = ChooseGraphicsSettings(why);
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    const std::vector<AmpereDirect::CorpusProgram> corpus = AmpereDirect::LoadCorpus(dumps);
    std::filesystem::create_directories(out_folder);
    std::ofstream out{std::filesystem::path{out_folder} / "graphics.jsonl", std::ios::binary | std::ios::trunc};
    REQUIRE(out.is_open());
    const CorpusInputs base = BaseInputs();
    std::map<std::string, size_t> counts;
    size_t compared{};
    for (const AmpereDirect::CorpusProgram& file : corpus) {
        if (file.stage != NVN_STAGE_VERTEX && file.stage != NVN_STAGE_FRAGMENT) {
            continue;
        }
        // A lost device, or one a draw never finished on, is not used again
        if (device->IsUnusable()) {
            device = GraphicsDevice::Open(why);
            if (!device) {
                FAIL("the Vulkan device could not be opened again: " << why);
            }
        }
        const Comparison comparison = Compare(*device, file, *settings, base);
        ++counts[comparison.status];
        ++compared;
        // Each line reaches the file before the next program starts, so a stalled program is the one after the last line
        out << JsonLine(file, comparison) << std::endl;
    }
    INFO(fmt::format("{} programs: ok {}, differs {}, skipped {}, error {}", compared, counts["ok"], counts["differs"],
                     counts["skipped"], counts["error"]));
    REQUIRE(compared > 0);
    REQUIRE(out.good());
}
