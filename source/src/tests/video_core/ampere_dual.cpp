// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// amp_dual: the two frontends of Switch 2 programs over the corpus, with the same source, constant banks and host
// settings. In legacy mode (NXN1X_AMPERE unset) every program goes through the lowering (TranslateLegacy) and through
// the direct frontend on the product's own pieces, one line each to <out>/dual.jsonl, compute programs also on the
// GPU. In rescue mode (NXN1X_AMPERE=rescue) every program goes through the product's environment, which lowers first
// and keeps a refused program for the direct frontend, one line each to <out>/rescue.jsonl.
// build/ampere/stage3/tools/dual_report.py joins the two files.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ampere_direct_corpus.h"
#include "ampere_exec.h"
#include "ampere_exec_record.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_vulkan.h"
#include "common/cityhash.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/native_program.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "video_core/native_lowering.h"

namespace {
using namespace AmpereExec;
namespace Nvn = VideoCommon::Nvn;

constexpr u32 STORAGE_TABLE = 0x310;   // c0: the compute storage buffer table, NvnEnvironment's default base
constexpr u32 STORAGE_SLOTS = 16;      // and its default count
constexpr u32 STORAGE_ENTRY = 16;      // bytes an entry: address, size, unused word
constexpr u64 STORAGE_ADDRESS = 0x1'4000'0000ULL;
constexpr u64 STORAGE_STRIDE = 0x1'0000;   // more than a buffer's size: no two slots overlap
constexpr u32 STORAGE_BYTES = 0x4000;
constexpr u32 PATTERN_WORDS = 16;
constexpr u32 HOST_BANKS = static_cast<u32>(Shader::Info::MAX_CBUFS);
constexpr u64 RUN_TIMEOUT_NS = 5'000'000'000ULL;
constexpr std::array<u32, 3> ONE_WORKGROUP{1, 1, 1};

/// Words 0, 4, ..., 60 repeated: small, so a loop a value drives stays short, and any two neighbours make an
/// aligned address that is not null, as a pointer the environment accepts must be.
u32 PatternWord(size_t index) {
    return static_cast<u32>(index % PATTERN_WORDS) * 4;
}

std::vector<u8> PatternBytes(size_t size) {
    std::vector<u8> bytes(size);
    for (size_t offset = 0; offset + sizeof(u32) <= size; offset += sizeof(u32)) {
        const u32 word = PatternWord(offset / sizeof(u32));
        std::memcpy(bytes.data() + offset, &word, sizeof(word));
    }
    return bytes;
}

/// The pattern in every host bank but c1, which is each program's own, and c0's storage table pointing at the
/// buffers a run binds, as ampere_exec.cpp sets it.
ConstantBanks BaseBanks() {
    ConstantBanks banks;
    for (u32 bank = 0; bank < HOST_BANKS; ++bank) {
        if (bank == 1) {
            continue;
        }
        for (u32 offset = 0; offset < CONSTANT_BUFFER_BYTES; offset += sizeof(u32)) {
            banks.Set(bank, offset, PatternWord(offset / sizeof(u32)));
        }
    }
    for (u32 slot = 0; slot < STORAGE_SLOTS; ++slot) {
        const u64 address = STORAGE_ADDRESS + slot * STORAGE_STRIDE;
        const u32 entry = STORAGE_TABLE + slot * STORAGE_ENTRY;
        banks.Set(0, entry, static_cast<u32>(address));
        banks.Set(0, entry + 4, static_cast<u32>(address >> 32));
        banks.Set(0, entry + 8, STORAGE_BYTES);
        banks.Set(0, entry + 12, 0);
    }
    return banks;
}

/// One program's banks and the query its translations read them through. Pinned: the query points at it.
class ProgramBanks {
public:
    ProgramBanks(const ConstantBanks& base, std::span<const u8> c1) : banks{base} {
        for (size_t offset = 0; offset < c1.size(); offset += sizeof(u32)) {
            u32 word{};
            std::memcpy(&word, c1.data() + offset, (std::min)(sizeof(u32), c1.size() - offset));
            banks.Set(1, static_cast<u32>(offset), word);
        }
        query.user = this;
        query.cbuf = [](void* user, int, uint32_t bank, uint32_t offset) -> uint32_t {
            return static_cast<const ProgramBanks*>(user)->banks.Word(bank, offset);
        };
        query.texture = [](void*, uint32_t, int*, int*) -> int { return 0; };
        // Every pointer is GPU memory, as for a translation without a query, and one read from memory is the first
        // table buffer: storage buffers are found as without a query, with real constants behind them.
        query.is_gpu_ptr = [](void*, uint64_t) -> int { return 1; };
        query.read_gpu_u64 = [](void*, uint64_t) -> uint64_t { return STORAGE_ADDRESS; };
    }

    ProgramBanks(const ProgramBanks&) = delete;
    ProgramBanks& operator=(const ProgramBanks&) = delete;

    [[nodiscard]] const ConstantBanks& Banks() const noexcept {
        return banks;
    }
    [[nodiscard]] const nvn_eden_query* Query() const noexcept {
        return &query;
    }

private:
    ConstantBanks banks;
    nvn_eden_query query{};
};

struct Capture {
    std::vector<Instruction> instructions;
    u32 header_size{};
    std::string error;   // empty when the capture succeeded
};

/// GenericEnvironment::LowerNativeCode's capture on the NVN2 path, where the program is the whole code area from
/// address 0 (InitNvn2): compute from its start, a graphics stage after its 0x80-byte header.
Capture CaptureNative(const Nvn::NvnShaderSource& source) {
    using Shader::Ampere::ProgramCaptureState;
    Capture capture;
    const bool compute = Nvn::StageFromNvn(source.nvn_stage) == Shader::Stage::Compute;
    capture.header_size = compute ? 0U : Nvn::Control2::GRAPHICS_HEADER;
    ProgramCaptureState state;
    for (u32 index = 0; index < ProgramCaptureState::MaximumInstructions; ++index) {
        const size_t address = capture.header_size + size_t{index} * sizeof(Instruction);
        if (address + sizeof(Instruction) > source.code.size()) {
            // The code area's end stops a capture that has read something
            if (capture.instructions.empty()) {
                capture.error = fmt::format("capture: no instruction inside the code area at {:#x}", address);
            }
            return capture;
        }
        Instruction instruction{};
        std::memcpy(&instruction, source.code.data() + address, sizeof(instruction));
        capture.instructions.push_back(instruction);
        const ProgramCaptureState::Result status = state.Observe(instruction, index);
        if (status == ProgramCaptureState::Result::InvalidTarget) {
            capture.error = fmt::format("capture: branch outside capture bounds at {:#x}", address);
            return capture;
        }
        if (status == ProgramCaptureState::Result::Complete) {
            return capture;
        }
    }
    return capture;
}

bool SameInstructions(std::span<const Instruction> a, std::span<const Instruction> b) {
    return std::ranges::equal(a, b, [](const Instruction& x, const Instruction& y) { return x.words == y.words; });
}

/// One frontend's translation and what the record needs besides AmpereExec::Translation.
struct Side {
    Translation translation;
    u32 shared_memory{};
    u32 local_memory{};
    /// The direct frontend's refusal; empty for any other failure.
    std::string kind;
    std::string reason;
    /// MakeDirectNativeCode did not keep the program: its flow graph or its texture banks.
    bool flow_refused{};
};

/// TranslateDirectNative's refusal: "amp: direct program <key> refused: <ErrorKind> <Reason>".
std::pair<std::string, std::string> ParseRefusal(std::string_view message) {
    constexpr std::string_view PREFIX = "amp: direct program ";
    constexpr std::string_view REFUSED = " refused: ";
    const size_t at = message.find(REFUSED);
    if (!message.starts_with(PREFIX) || at == std::string_view::npos) {
        return {};
    }
    const std::string_view names = message.substr(at + REFUSED.size());
    const size_t space = names.find(' ');
    if (space == std::string_view::npos) {
        return {};
    }
    return {std::string{names.substr(0, space)}, std::string{names.substr(space + 1)}};
}

void Refuse(Side& side, std::string_view message) {
    side.translation.spirv.clear();
    side.translation.error = message.empty() ? std::string{"exception without a message"} : std::string{message};
    std::tie(side.kind, side.reason) = ParseRefusal(message);
}

/// SPIR-V as TranslateLegacy emits it (compute alone, a graphics stage alone under default runtime information),
/// and the information after the backend, which sets some of it.
void Adopt(Side& side, Shader::IR::Program& program, const HostSettings& settings) {
    side.translation.workgroup = program.workgroup_size;
    if (program.stage == Shader::Stage::Compute) {
        side.translation.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, program);
    } else {
        Shader::Backend::Bindings bindings{};
        side.translation.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, Shader::RuntimeInfo{}, program, bindings);
    }
    side.translation.info = program.info;
    side.shared_memory = program.shared_memory_size;
    side.local_memory = program.local_memory_size;
}

/// TranslateLegacy, and the memory sizes its program took from its environment (translate_program.cpp: local memory
/// for every stage, shared memory for compute alone), read from a second environment of the same source.
Side TranslateLegacySide(const Nvn::NvnShaderSource& source, const nvn_eden_query* query, const HostSettings& settings) {
    Side side;
    side.translation = TranslateLegacy(source, query, settings);
    if (!side.translation) {
        return side;
    }
    try {
        Nvn::NvnEnvironment env{source, query};
        side.local_memory = env.LocalMemorySize();
        side.shared_memory = env.ShaderStage() == Shader::Stage::Compute ? env.SharedMemorySize() : 0U;
    } catch (const std::exception& e) {
        Refuse(side, fmt::format("a second environment failed: {}", e.what()));
    }
    return side;
}

/// MakeDirectNativeCode's own names for a program it does not keep.
void FlowRefusal(const Shader::Ampere::NativeProgram& native, Side& side) {
    const auto cfg = Shader::Ampere::Flow::BuildCFG(native.code, native.constants);
    side.flow_refused = true;
    side.kind = cfg ? std::string{"UnrepresentableSemantics"} : std::string{Shader::Ampere::NameOf(cfg.GetError().kind)};
    side.reason = cfg ? std::string{"TextureBankDiffers"} : std::string{Shader::Ampere::NameOf(cfg.GetError().reason)};
    side.translation.error = fmt::format("MakeDirectNativeCode: {} {}", side.kind, side.reason);
}

/// The direct frontend on the product's pieces, policy as shipped: the captured program as rescue keeps it
/// (MakeDirectNativeCode, for every stage), an environment adopting it, TranslateDirectNative with the environment's
/// storage table, as TranslateLegacy passes the Maxwell path no layout of its own.
Side TranslateDirectStrict(const Nvn::NvnShaderSource& source, const Capture& capture, const nvn_eden_query* query,
                           const HostSettings& settings) {
    Side side;
    if (!capture.error.empty()) {
        side.translation.error = capture.error;
        return side;
    }
    try {
        const Shader::Ampere::NativeProgram native = Nvn::MakeNvn2NativeProgram(source, capture.instructions, capture.header_size);
        const std::vector<u32> traps = VideoCommon::NativeTrapOffsets(capture.instructions);
        std::shared_ptr<const VideoCommon::LoweredNativeCode> kept = VideoCommon::MakeDirectNativeCode(native, traps, "none (amp_dual)");
        if (!kept) {
            FlowRefusal(native, side);
            return side;
        }
        Nvn::NvnEnvironment env{source, query, std::move(kept)};
        side.translation.program_hash = env.Analyze().value_or(0);
        Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
        Shader::ObjectPool<Shader::IR::Block> block_pool{32};
        Shader::IR::Program program = VideoCommon::TranslateDirectNative(inst_pool, block_pool, env, settings.host_info, settings.profile);
        Adopt(side, program, settings);
    } catch (const std::exception& e) {
        Refuse(side, e.what());
    }
    return side;
}

struct RescueSide {
    Side side;
    bool rescued{};
    /// Rescued programs only: whether NativeInstructions() is the capture replica.
    std::optional<bool> native_equal;
};

/// The product's path in rescue mode: the environment lowers, and keeps what the lowering refuses for the direct
/// frontend; a lowered program goes the Maxwell way TranslateLegacy goes.
RescueSide TranslateRescue(const Nvn::NvnShaderSource& source, const Capture& capture, const nvn_eden_query* query,
                           const HostSettings& settings) {
    RescueSide result;
    try {
        Nvn::NvnEnvironment env{source, query};
        result.rescued = env.IsDirectNativeProgram();
        if (result.rescued) {
            result.native_equal = capture.error.empty() && SameInstructions(env.NativeInstructions(), capture.instructions);
        }
        result.side.translation.program_hash = env.Analyze().value_or(0);
        Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
        Shader::ObjectPool<Shader::IR::Block> block_pool{32};
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
        std::optional<Shader::Maxwell::Flow::CFG> cfg;
        if (!result.rescued) {
            // TranslateLegacy's flow start: compute at the environment's start, a graphics stage past its header
            const bool compute = env.ShaderStage() == Shader::Stage::Compute;
            const u32 flow_start = env.StartAddress() + (compute ? 0U : static_cast<u32>(sizeof(Shader::ProgramHeader)));
            cfg.emplace(env, flow_pool, flow_start);
        }
        Shader::IR::Program program =
            cfg ? Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, *cfg, settings.host_info,
                                                    Shader::Maxwell::ComputeStorageBufferLayout{})
                : VideoCommon::TranslateDirectNative(inst_pool, block_pool, env, settings.host_info, settings.profile);
        Adopt(result.side, program, settings);
    } catch (const std::exception& e) {
        Refuse(result.side, e.what());
    }
    return result;
}

// Every Shader::Info member but the interface the record compares on its own (loads, stores, fragment outputs)
#define AMP_DUAL_OTHER_INFO_FIELDS(X)                                                                                     \
    X(is_task) X(is_mesh) X(uses_workgroup_id) X(uses_local_invocation_id) X(uses_invocation_id) X(uses_invocation_info) \
    X(uses_sample_id) X(uses_is_helper_invocation) X(uses_subgroup_invocation_id) X(uses_subgroup_shuffles)               \
    X(uses_quad_shuffles) X(uses_patches) X(interpolation) X(passthrough) X(legacy_stores_mapping)                        \
    X(loads_indexed_attributes) X(uses_fragment_shader_barycentric) X(per_vertex_generics) X(stores_tess_level_outer)     \
    X(stores_tess_level_inner) X(stores_indexed_attributes) X(stores_global_memory) X(uses_local_memory) X(uses_fp16)     \
    X(uses_fp64) X(uses_fp16_denorms_flush) X(uses_fp16_denorms_preserve) X(uses_fp32_denorms_flush)                      \
    X(uses_fp32_denorms_preserve) X(uses_int8) X(uses_int16) X(uses_int64) X(uses_image_1d) X(uses_sampled_1d)            \
    X(uses_sparse_residency) X(uses_demote_to_helper_invocation) X(uses_subgroup_vote) X(removed_conditional_barrier)     \
    X(uses_subgroup_mask) X(uses_fswzadd) X(uses_derivatives) X(uses_typeless_image_reads) X(uses_typeless_image_writes)  \
    X(uses_image_buffers) X(uses_shared_increment) X(uses_shared_decrement) X(uses_global_increment)                      \
    X(uses_global_decrement) X(uses_atomic_f32_add) X(uses_atomic_f16x2_add) X(uses_atomic_f16x2_min)                     \
    X(uses_atomic_f16x2_max) X(uses_atomic_f32x2_add) X(uses_atomic_f32x2_min) X(uses_atomic_f32x2_max)                   \
    X(uses_atomic_s32_min) X(uses_atomic_s32_max) X(uses_int64_bit_atomics) X(uses_global_memory)                        \
    X(requires_coherent_global_memory) X(requires_coherent_image_memory) X(binds_unmapped_pointer_word)                  \
    X(uses_cooperative_matrix) X(native_global_bounds) X(uses_atomic_image_u32) X(uses_shadow_lod)                        \
    X(uses_rescaling_uniform) X(uses_cbuf_indirect) X(uses_render_area) X(used_constant_buffer_types)                    \
    X(used_storage_buffer_types) X(used_indirect_cbuf_types) X(constant_buffer_mask) X(constant_buffer_used_sizes)       \
    X(nvn_buffer_base) X(nvn_buffer_count) X(nvn_buffer_used) X(requires_layer_emulation) X(emulated_layer)              \
    X(used_clip_distances) X(constant_buffer_descriptors) X(storage_buffers_descriptors) X(texture_buffer_descriptors)   \
    X(image_buffer_descriptors) X(texture_descriptors) X(handle_programs) X(image_descriptors)

bool InterfaceInfoEqual(const Shader::Info& a, const Shader::Info& b) {
    return a.loads == b.loads && a.stores == b.stores && a.stores_frag_color == b.stores_frag_color &&
           a.frag_color_components == b.frag_color_components && a.stores_sample_mask == b.stores_sample_mask &&
           a.stores_frag_depth == b.stores_frag_depth;
}

std::vector<std::string> InterfaceDifferences(const Side& legacy, const Side& direct) {
    const Shader::Info& a = legacy.translation.info;
    const Shader::Info& b = direct.translation.info;
    std::vector<std::string> names;
    const auto check = [&names](bool same, std::string_view name) {
        if (!same) {
            names.emplace_back(name);
        }
    };
    check(a.loads == b.loads, "loads");
    check(a.stores == b.stores, "stores");
    check(a.stores_frag_color == b.stores_frag_color, "stores_frag_color");
    check(a.frag_color_components == b.frag_color_components, "frag_color_components");
    check(a.stores_sample_mask == b.stores_sample_mask, "stores_sample_mask");
    check(a.stores_frag_depth == b.stores_frag_depth, "stores_frag_depth");
    check(legacy.translation.workgroup == direct.translation.workgroup, "workgroup_size");
    check(legacy.shared_memory == direct.shared_memory, "shared_memory");
    check(legacy.local_memory == direct.local_memory, "local_memory");
    return names;
}

std::vector<std::string> OtherInfoDifferences(const Shader::Info& a, const Shader::Info& b) {
    std::vector<std::string> names;
#define AMP_DUAL_COMPARE(field)     \
    if (!(a.field == b.field)) {    \
        names.emplace_back(#field); \
    }
    AMP_DUAL_OTHER_INFO_FIELDS(AMP_DUAL_COMPARE)
#undef AMP_DUAL_COMPARE
    // A member Shader::Info gained after the list above was written
    if (names.empty() && InterfaceInfoEqual(a, b) && !(a == b)) {
        names.emplace_back("(a member the list does not name)");
    }
    return names;
}

#undef AMP_DUAL_OTHER_INFO_FIELDS

/// Attributes `mine` has and `theirs` lacks, by name.
std::vector<std::string> OneSided(const Shader::VaryingState& mine, const Shader::VaryingState& theirs) {
    std::vector<std::string> names;
    for (size_t index = 0; index < mine.mask.size(); ++index) {
        if (mine.mask[index] && !theirs.mask[index]) {
            names.push_back(Shader::IR::NameOf(static_cast<Shader::IR::Attribute>(index)));
        }
    }
    return names;
}

/// LayoutOf as a multiset: the kind and count of each binding, whatever its number.
std::vector<Resource> LayoutMultiset(const Shader::Info& info) {
    std::vector<Resource> layout = LayoutOf(info);
    for (Resource& resource : layout) {
        resource.binding = 0;
    }
    std::ranges::sort(layout);
    return layout;
}

std::string JsonList(const std::vector<std::string>& names) {
    std::string list;
    for (const std::string& name : names) {
        list += (list.empty() ? "" : ",") + JsonText(name);
    }
    return list;
}

std::string HashText(u64 hash) {
    return fmt::format("\"{:016x}\"", hash);
}

std::string SideJson(const Side& side, std::string_view extra = {}) {
    const Translation& translation = side.translation;
    const std::span<const u32> spirv = translation ? std::span<const u32>{translation.spirv} : std::span<const u32>{};
    return fmt::format("{{{}\"ok\":{},\"error\":{},\"kind\":{},\"reason\":{},\"flow_refused\":{},\"program_hash\":{},\"valid\":{},"
                       "\"workgroup\":[{}],\"shared_memory\":{},\"local_memory\":{},{}}}",
                       extra, static_cast<bool>(translation), JsonText(translation.error), JsonText(side.kind), JsonText(side.reason),
                       side.flow_refused, HashText(translation.program_hash), Summarize(spirv).valid,
                       fmt::join(translation.workgroup, ","), side.shared_memory, side.local_memory, ModuleJson(spirv));
}

std::string CompareJson(const Side& legacy, const Side& direct) {
    if (!legacy.translation || !direct.translation) {
        return "null";
    }
    const Shader::Info& a = legacy.translation.info;
    const Shader::Info& b = direct.translation.info;
    const std::vector<std::string> interface_names = InterfaceDifferences(legacy, direct);
    const bool resources_equal = LayoutMultiset(a) == LayoutMultiset(b);
    const bool module_resources_equal = Summarize(legacy.translation.spirv).resources == Summarize(direct.translation.spirv).resources;
    return fmt::format("{{\"resources_equal\":{},\"module_resources_equal\":{},\"interface_equal\":{},\"interface_differs\":[{}],"
                       "\"loads_legacy_only\":[{}],\"loads_direct_only\":[{}],\"stores_legacy_only\":[{}],\"stores_direct_only\":[{}],"
                       "\"info_differs\":[{}]}}",
                       resources_equal, module_resources_equal, interface_names.empty(), JsonList(interface_names),
                       JsonList(OneSided(a.loads, b.loads)), JsonList(OneSided(b.loads, a.loads)), JsonList(OneSided(a.stores, b.stores)),
                       JsonList(OneSided(b.stores, a.stores)), JsonList(OtherInfoDifferences(a, b)));
}

std::string CaptureJson(const Capture& capture) {
    return fmt::format("{{\"ok\":{},\"error\":{},\"instructions\":{},\"traps\":{}}}", capture.error.empty(), JsonText(capture.error),
                       capture.instructions.size(), VideoCommon::NativeTrapOffsets(capture.instructions).size());
}

std::string_view RunEndName(RunEnd end) {
    switch (end) {
    case RunEnd::Ran:
        return "ran";
    case RunEnd::Failed:
        return "failed";
    case RunEnd::TimedOut:
        return "timed out";
    case RunEnd::DeviceLost:
        return "device lost";
    }
    return "unknown";
}

using StorageSlots = decltype(Shader::Info::storage_buffers_descriptors);

/// The same constant buffer words name the storage buffers in the same order: the runs' buffers then correspond.
bool SameStorageSlots(const StorageSlots& a, const StorageSlots& b) {
    return std::ranges::equal(a, b, [](const Shader::StorageBufferDescriptor& x, const Shader::StorageBufferDescriptor& y) {
        return x.cbuf_index == y.cbuf_index && x.cbuf_offset == y.cbuf_offset && x.count == y.count &&
               x.indirect_offset == y.indirect_offset;
    });
}

std::vector<const BoundBuffer*> StorageOf(const std::vector<BoundBuffer>& buffers) {
    std::vector<const BoundBuffer*> storage;
    for (const BoundBuffer& buffer : buffers) {
        if (buffer.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            storage.push_back(&buffer);
        }
    }
    return storage;
}

std::string Skipped(std::string_view reason) {
    return fmt::format("{{\"result\":\"skipped\",\"reason\":{}}}", JsonText(reason));
}

/// Every storage buffer after both runs, byte for byte.
std::string Compared(const std::vector<BoundBuffer>& legacy, const std::vector<BoundBuffer>& direct) {
    const std::vector<const BoundBuffer*> legacy_storage = StorageOf(legacy);
    const std::vector<const BoundBuffer*> direct_storage = StorageOf(direct);
    for (size_t index = 0; index < legacy_storage.size() && index < direct_storage.size(); ++index) {
        const std::vector<u8>& a = legacy_storage[index]->data;
        const std::vector<u8>& b = direct_storage[index]->data;
        const auto [at_a, at_b] = std::ranges::mismatch(a, b);
        if (at_a == a.end() && at_b == b.end()) {
            continue;
        }
        const size_t byte = static_cast<size_t>(at_a - a.begin());
        const size_t word = byte & ~size_t{3};
        const u32 legacy_word = word + sizeof(u32) <= a.size() ? WordAt(a, word) : 0U;
        const u32 direct_word = word + sizeof(u32) <= b.size() ? WordAt(b, word) : 0U;
        return fmt::format("{{\"result\":\"differs\",\"buffer\":{},\"byte\":{},\"legacy_word\":\"{:#010x}\",\"direct_word\":\"{:#010x}\"}}",
                           index, byte, legacy_word, direct_word);
    }
    return fmt::format("{{\"result\":\"equal\",\"buffers\":{}}}", legacy_storage.size());
}

/// Compute programs on the GPU: each module once, one workgroup, the program's banks and the same storage.
class GpuComparison {
public:
    GpuComparison(std::unique_ptr<ComputeDevice> device_, std::string why_) : device{std::move(device_)}, why{std::move(why_)} {}

    GpuComparison(const GpuComparison&) = delete;
    GpuComparison& operator=(const GpuComparison&) = delete;

    [[nodiscard]] std::string Json(int nvn_stage, const Side& legacy, const Side& direct, const ConstantBanks& banks) {
        if (Nvn::StageFromNvn(nvn_stage) != Shader::Stage::Compute) {
            return Skipped("not a compute program");
        }
        if (!legacy.translation || !direct.translation) {
            return Skipped("not translated by both frontends");
        }
        if (std::string unfit = Unfit(legacy, direct); !unfit.empty()) {
            return Skipped(unfit);
        }
        const std::vector<u8> storage = PatternBytes(STORAGE_BYTES);
        std::vector<BoundBuffer> legacy_buffers = BuffersFor(legacy.translation.info, banks, storage);
        std::vector<BoundBuffer> direct_buffers = BuffersFor(direct.translation.info, banks, storage);
        if (legacy_buffers.empty() || direct_buffers.empty()) {
            return Skipped("binds a texture or image, which the harness does not supply");
        }
        const std::optional<TimedRun> legacy_run = Run(legacy.translation.spirv, legacy_buffers);
        const std::optional<TimedRun> direct_run = Run(direct.translation.spirv, direct_buffers);
        const bool legacy_ran = legacy_run && legacy_run->end == RunEnd::Ran;
        const bool direct_ran = direct_run && direct_run->end == RunEnd::Ran;
        if (legacy_ran && direct_ran) {
            return Compared(legacy_buffers, direct_buffers);
        }
        const bool timed_out = (legacy_run && legacy_run->end == RunEnd::TimedOut) || (direct_run && direct_run->end == RunEnd::TimedOut);
        return fmt::format("{{\"result\":\"{}\",\"legacy\":\"{}\",\"direct\":\"{}\",\"legacy_error\":{},\"direct_error\":{}}}",
                           timed_out ? "timeout" : "error", State(legacy_run), State(direct_run), JsonText(legacy_run ? legacy_run->error : why),
                           JsonText(direct_run ? direct_run->error : why));
    }

private:
    /// Why the two modules cannot run here or cannot be compared; empty when they can.
    [[nodiscard]] std::string Unfit(const Side& legacy, const Side& direct) const {
        if (!device) {
            return fmt::format("no Vulkan device: {}", why);
        }
        const StorageSlots& legacy_slots = legacy.translation.info.storage_buffers_descriptors;
        const StorageSlots& direct_slots = direct.translation.info.storage_buffers_descriptors;
        if (legacy_slots.empty() && direct_slots.empty()) {
            return "no storage buffer";
        }
        if (!SameStorageSlots(legacy_slots, direct_slots)) {
            return "storage buffer descriptors differ";
        }
        if (!Summarize(legacy.translation.spirv).valid || !Summarize(direct.translation.spirv).valid) {
            return "a module is not a well-formed instruction stream";
        }
        // Past the device's limits the driver's behaviour is undefined, not an error to record
        const VkPhysicalDeviceLimits& limits = device->Properties().limits;
        const std::array<u32, 3>& size = legacy.translation.workgroup;
        const u64 invocations = u64{size[0]} * size[1] * size[2];
        const bool fits = size == direct.translation.workgroup && invocations != 0 &&
                          invocations <= limits.maxComputeWorkGroupInvocations && size[0] <= limits.maxComputeWorkGroupSize[0] &&
                          size[1] <= limits.maxComputeWorkGroupSize[1] && size[2] <= limits.maxComputeWorkGroupSize[2] &&
                          (std::max)(legacy.shared_memory, direct.shared_memory) <= limits.maxComputeSharedMemorySize;
        return fits ? std::string{} : fmt::format("workgroup {}x{}x{} or shared memory outside the device's limits", size[0], size[1], size[2]);
    }

    /// Empty when there is no device to run on.
    [[nodiscard]] std::optional<TimedRun> Run(std::span<const u32> spirv, std::vector<BoundBuffer>& buffers) {
        if (!device) {
            return std::nullopt;
        }
        TimedRun run = device->RunWithin(spirv, buffers, ONE_WORKGROUP, RUN_TIMEOUT_NS);
        if (run.end == RunEnd::TimedOut) {
            // The dispatch may still be running on it: destroying the device now is undefined behaviour
            static_cast<void>(device.release());
            device = ComputeDevice::Open(why);
        } else if (run.end == RunEnd::DeviceLost) {
            device = ComputeDevice::Open(why);
        }
        return run;
    }

    [[nodiscard]] static std::string_view State(const std::optional<TimedRun>& run) {
        return run ? RunEndName(run->end) : std::string_view{"not run"};
    }

    std::unique_ptr<ComputeDevice> device;
    std::string why;
};

bool WriteModule(const std::filesystem::path& path, const Side& side, bool wanted) {
    if (!wanted || !side.translation) {
        // A module an earlier run left would be validated as this run's
        std::error_code error;
        std::filesystem::remove(path, error);
        return !error;
    }
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    const std::vector<u32>& spirv = side.translation.spirv;
    file.write(reinterpret_cast<const char*>(spirv.data()), static_cast<std::streamsize>(spirv.size() * sizeof(u32)));
    return file.good();
}

struct ProgramRecord {
    std::string json;
    size_t unwritten_modules{};
};

std::string Head(const std::string& name, int nvn_stage, const HostSettings& settings) {
    return fmt::format("\"file\":{},\"stage\":{},\"profile\":\"{}\",\"query\":\"banks\"", JsonText(name), nvn_stage,
                       settings.product ? "product" : "stand-in");
}

ProgramRecord DualRecord(const std::string& name, const Nvn::NvnShaderSource& source, const ConstantBanks& base,
                         const HostSettings& settings, GpuComparison& gpu, const std::filesystem::path& modules) {
    const ProgramBanks banks{base, source.C1()};
    const Capture capture = CaptureNative(source);
    const Side legacy = TranslateLegacySide(source, banks.Query(), settings);
    const Side direct = TranslateDirectStrict(source, capture, banks.Query(), settings);
    ProgramRecord record;
    record.unwritten_modules += WriteModule(modules / (name + ".legacy.spv"), legacy, true) ? 0 : 1;
    record.unwritten_modules += WriteModule(modules / (name + ".direct.spv"), direct, true) ? 0 : 1;
    const std::string gpu_json = gpu.Json(source.nvn_stage, legacy, direct, banks.Banks());
    record.json = fmt::format("{{{},\"capture\":{},\"legacy\":{},\"direct\":{},\"compare\":{},\"gpu\":{}}}", Head(name, source.nvn_stage, settings),
                              CaptureJson(capture), SideJson(legacy), SideJson(direct), CompareJson(legacy, direct), gpu_json);
    return record;
}

ProgramRecord RescueRecord(const std::string& name, const Nvn::NvnShaderSource& source, const ConstantBanks& base,
                           const HostSettings& settings, const std::filesystem::path& modules) {
    const ProgramBanks banks{base, source.C1()};
    const Capture capture = CaptureNative(source);
    const RescueSide rescue = TranslateRescue(source, capture, banks.Query(), settings);
    ProgramRecord record;
    // A lowered program's module is the legacy one, which dual.jsonl's hash compares; only rescued ones are new
    record.unwritten_modules += WriteModule(modules / (name + ".rescue.spv"), rescue.side, rescue.rescued) ? 0 : 1;
    const std::string native_equal = rescue.native_equal ? fmt::format("{}", *rescue.native_equal) : std::string{"null"};
    const std::string extra = fmt::format("\"rescued\":{},\"native_equal\":{},", rescue.rescued, native_equal);
    record.json = fmt::format("{{{},\"capture\":{},\"rescue\":{}}}", Head(name, source.nvn_stage, settings), CaptureJson(capture),
                              SideJson(rescue.side, extra));
    return record;
}

struct CorpusFile {
    std::filesystem::path path;
    std::string name;   // unique among the files: the file name, its folder's name in front when two share it
};

/// The shader files of the folders NXN1X_AMP_DUMPS names as LoadCorpus takes them (sorted by name, each content once),
/// but not parsed: the legacy path may translate a file whose boundaries LoadCorpus refuses.
std::vector<CorpusFile> CorpusFiles(std::string_view folders) {
    std::vector<std::filesystem::path> paths;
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
                paths.push_back(entry.path());
            }
        }
    }
    std::ranges::sort(paths, {}, [](const std::filesystem::path& path) { return path.filename().string(); });
    std::vector<CorpusFile> files;
    std::set<std::pair<u64, size_t>> contents;
    std::set<std::string> names;
    for (const std::filesystem::path& path : paths) {
        const std::vector<u8> bytes = AmpereDirect::ReadFile(path);
        const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (bytes.empty() || !contents.emplace(hash, bytes.size()).second) {
            continue;
        }
        std::string name = path.filename().string();
        if (!names.insert(name).second) {
            name = path.parent_path().filename().string() + "__" + name;
            names.insert(name);
        }
        files.push_back({path, std::move(name)});
    }
    return files;
}

} // namespace

/// Not a check: records both frontends over every shader file of NXN1X_AMP_DUMPS in NXN1X_AMP_DUAL_OUT, for
/// dual_report.py. Run on request, once in each mode: ampere_tests "[.amp_dual]", then with NXN1X_AMPERE=rescue.
TEST_CASE("Ampere legacy and direct frontends compared over the corpus", "[.amp_dual]") {
    const char* const dumps = std::getenv("NXN1X_AMP_DUMPS");
    const char* const out_path = std::getenv("NXN1X_AMP_DUAL_OUT");
    if (dumps == nullptr || out_path == nullptr) {
        SKIP("set NXN1X_AMP_DUMPS and NXN1X_AMP_DUAL_OUT");
    }
    std::string why;
    std::unique_ptr<ComputeDevice> device = ComputeDevice::Open(why);
    const std::optional<HostSettings> settings = ChooseSettings(device.get());
    if (!settings) {
        SKIP("no product profile record and no Vulkan device for a stand-in: " << why);
    }
    const bool rescue = VideoCommon::NativeFrontendMode() == VideoCommon::NativeFrontend::Rescue;
    const std::filesystem::path out{out_path};
    const std::filesystem::path modules = out / "modules";
    std::filesystem::create_directories(modules);
    // NXN1X_AMP_DUAL_AFTER names the file a stopped run reached: the run goes on after it and adds to the records
    const char* const after = std::getenv("NXN1X_AMP_DUAL_AFTER");
    const bool resumed = after != nullptr && after[0] != 0;
    std::ofstream records{out / (rescue ? "rescue.jsonl" : "dual.jsonl"), std::ios::binary | (resumed ? std::ios::app : std::ios::trunc)};
    REQUIRE(records.is_open());
    GpuComparison gpu{std::move(device), why};
    const ConstantBanks base = BaseBanks();
    const std::vector<CorpusFile> files = CorpusFiles(dumps);
    size_t recorded{};
    size_t unwritten_modules{};
    bool reached = !resumed;
    for (const CorpusFile& file : files) {
        if (!reached) {
            reached = file.name == after;
            continue;
        }
        const std::optional<Nvn::NvnShaderSource> source = LoadSource(file.path);
        if (!source) {
            records << fmt::format("{{\"file\":{},\"error\":\"not an NVN2 shader file\"}}", JsonText(file.name)) << std::endl;
            continue;
        }
        const ProgramRecord record = rescue ? RescueRecord(file.name, *source, base, *settings, modules)
                                            : DualRecord(file.name, *source, base, *settings, gpu, modules);
        unwritten_modules += record.unwritten_modules;
        // Each record reaches the file before the next program starts: one that stops the run is the one after the last
        records << record.json << std::endl;
        ++recorded;
    }
    INFO(files.size() << " files, " << recorded << " programs recorded in " << (rescue ? "rescue" : "legacy") << " mode");
    REQUIRE_FALSE(files.empty());
    REQUIRE(unwritten_modules == 0);
    REQUIRE(records.good());
}
