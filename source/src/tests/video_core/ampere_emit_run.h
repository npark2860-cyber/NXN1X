// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Translates a native compute program with the direct frontend's emitter and runs it over rows of
// words on the GPU. A program is in the shape the recorded vectors have: every thread keeps its
// row in shared memory at its thread number times the row's size. The scaffolding here copies
// each row in from a storage buffer before the first instruction and back out where the program
// exits; nothing else is added to what the emitter writes.

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "ampere_direct_passes.h"
#include "ampere_exec.h"
#include "ampere_exec_record.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_vulkan.h"
#include "common/common_types.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/emit.h"
#include "shader_recompiler/frontend/ampere/errors.h"
#include "shader_recompiler/frontend/ampere/operands.h"
#include "shader_recompiler/frontend/ampere/semantics_analysis.h"
#include "shader_recompiler/frontend/ampere/translate_direct.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/object_pool.h"

namespace AmpereEmit {

using Shader::Ampere::Instruction;

constexpr u32 STORAGE_TABLE = 0x310;   // c0: the compute storage buffer table (Environment::NvnComputeStorageBufferBase)
constexpr u64 STORAGE_ADDRESS = 0x1'4000'0000ULL;
constexpr u32 LANES = 32;   // threads a group, as the vectors were recorded
constexpr u32 ROWS = 1024;
constexpr std::string_view PACK_MAGIC = "AMPORIN1";   // tools/ampere/amp_orin_pack.py

/// One operation of a recorded set: its program and a row of words for every thread, inputs first.
struct RecordedOp {
    std::string name;
    std::string ins;
    std::string outs;
    std::vector<Instruction> code;
    std::vector<u32> rows;

    [[nodiscard]] u32 Width() const noexcept {
        return static_cast<u32>(ins.size() + outs.size());
    }
};

/// Reads a packed set; empty when the file is not one.
inline std::vector<RecordedOp> LoadPack(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    const std::vector<char> bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    size_t at{};
    bool intact{bytes.size() >= PACK_MAGIC.size() && std::string_view{bytes.data(), PACK_MAGIC.size()} == PACK_MAGIC};
    at = PACK_MAGIC.size();
    const auto word = [&]() -> u32 {
        u32 value{};
        if (at + sizeof(value) > bytes.size()) {
            intact = false;
            return 0;
        }
        std::memcpy(&value, bytes.data() + at, sizeof(value));
        at += sizeof(value);
        return value;
    };
    const auto take = [&](void* out, size_t size) {
        if (at + size > bytes.size()) {
            intact = false;
            return;
        }
        std::memcpy(out, bytes.data() + at, size);
        at += size;
    };
    const auto text = [&]() -> std::string {
        std::string value(word(), '\0');
        take(value.data(), value.size());
        return value;
    };
    std::vector<RecordedOp> ops;
    const u32 count{intact ? word() : 0};
    for (u32 index = 0; index < count && intact; ++index) {
        RecordedOp op;
        op.name = text();
        op.ins = text();
        op.outs = text();
        op.code.resize(word() / 4);
        take(op.code.data(), op.code.size() * sizeof(Instruction));
        op.rows.resize(word());
        take(op.rows.data(), op.rows.size() * sizeof(u32));
        ops.push_back(std::move(op));
    }
    return intact ? ops : std::vector<RecordedOp>{};
}

/// A compute stage of LANES threads a group with a row of shared memory for each.
class RowEnvironment : public AmpereDirect::ComputeEnvironment {
public:
    explicit RowEnvironment(u32 width_) : width{width_} {}

    u32 SharedMemorySize() const override {
        return LANES * width * static_cast<u32>(sizeof(u32));
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {LANES, 1, 1};
    }

private:
    u32 width;
};

struct Refusal {
    u32 index;
    u32 opcode;
    std::string why;
};

struct DirectProgram {
    /// A failure outside the emitter; empty otherwise.
    std::string error;
    /// The instruction the form table has no row for, when the flow graph stopped at one.
    std::optional<Refusal> undecoded;
    /// The instructions the emitter did not take. The program is not run when there is one.
    std::vector<Refusal> refusals;
    /// What the semantics analysis says of the program: "neutral", "inferred" when only rules read
    /// off the corpus stand between it and neutral, else its first finding.
    std::string analysis;
    /// For "inferred": the scoreboard rules it is not clean without.
    std::string needed_rules;
    /// Where the emitter's reads and writes are not what the operand table says.
    std::vector<std::string> operand_notes;
    bool is_approximate{};
    std::vector<u32> spirv;
    Shader::Info info{};
};

namespace Detail {

namespace IR = Shader::IR;

inline IR::U32 Scaled(IR::IREmitter& ir, const IR::U32& value, u32 factor) {
    return ir.IMul(value, ir.Imm32(factor));
}

inline IR::U64 StorageAddress(IR::IREmitter& ir, const IR::U32& byte_offset) {
    const IR::U32 base{ir.GetCbuf(ir.Imm32(0U), ir.Imm32(STORAGE_TABLE))};
    const IR::U32 high{ir.GetCbuf(ir.Imm32(0U), ir.Imm32(STORAGE_TABLE + 4))};
    const IR::U32 low{ir.IAdd(base, byte_offset)};
    return ir.PackUint2x32(ir.CompositeConstruct(low, high));
}

/// Copies this thread's row between the storage buffer and its place in shared memory.
inline void CopyRow(IR::IREmitter& ir, u32 width, bool to_shared) {
    const u32 row_bytes{width * static_cast<u32>(sizeof(u32))};
    const IR::U32 thread{ir.LocalInvocationIdX()};
    const IR::U32 row{ir.IAdd(Scaled(ir, ir.WorkgroupIdX(), LANES), thread)};
    const IR::U32 in_storage{Scaled(ir, row, row_bytes)};
    const IR::U32 in_shared{Scaled(ir, thread, row_bytes)};
    for (u32 index = 0; index < width; ++index) {
        const IR::U32 offset{ir.Imm32(index * static_cast<u32>(sizeof(u32)))};
        const IR::U64 global{StorageAddress(ir, IR::U32{ir.IAdd(in_storage, offset)})};
        const IR::U32 shared{ir.IAdd(in_shared, offset)};
        if (to_shared) {
            ir.WriteShared(32, shared, ir.LoadGlobal32(global));
        } else {
            ir.WriteGlobal32(global, IR::U32{ir.LoadShared(32, false, shared)});
        }
    }
}

/// What the emitter read and wrote against the operand table. The guard is the flow graph's.
inline void CheckOperands(const Shader::Ampere::EmitOutcome& outcome, const Instruction& instruction,
                          const Shader::Ampere::Form& form, u32 index, std::vector<std::string>& notes) {
    using namespace Shader::Ampere;
    const Operands operands{OperandsOf(instruction, form)};
    if (!operands.described) {
        notes.push_back(fmt::format("@{} {:03x}: emitted, but the operand table does not describe it", index,
                                    instruction.words[0] & 0xfff));
        return;
    }
    SlotSet unread{operands.reads & ~outcome.reads};
    if (const std::optional<u32> guard = GuardSlot(instruction)) {
        unread.reset(*guard);
    }
    const SlotSet undescribed{outcome.reads & ~operands.reads};
    if (undescribed.any() || outcome.writes != operands.writes) {
        notes.push_back(fmt::format("@{} {:03x}: reads the table lacks {}, writes differ {}", index, instruction.words[0] & 0xfff,
                                    undescribed.count(), (outcome.writes ^ operands.writes).count()));
    } else if (unread.any()) {
        notes.push_back(fmt::format("@{} {:03x}: the table names {} sources the emitter does not read", index,
                                    instruction.words[0] & 0xfff, unread.count()));
    }
}

/// FADD, FMUL and FFMA's rounding field (78-79): 0 to nearest, 1 down, 2 up, 3 toward zero.
constexpr u32 ROUNDING_BIT = 78;
constexpr u32 ROUNDING_WORD_SHIFT = ROUNDING_BIT - 64;

/// The rounding a FADD, FMUL or FFMA asks for, when not to nearest.
inline std::optional<IR::FpRounding> DirectedRoundingOf(const Instruction& instruction, const Shader::Ampere::Form& form) {
    if (form.mnemonic != "FADD" && form.mnemonic != "FMUL" && form.mnemonic != "FFMA") {
        return std::nullopt;
    }
    switch (instruction.Bits(ROUNDING_BIT, 2)) {
    case 1:
        return IR::FpRounding::RM;
    case 2:
        return IR::FpRounding::RP;
    case 3:
        return IR::FpRounding::RZ;
    default:
        return std::nullopt;
    }
}

/// The instruction rounding to nearest, so that the emitter writes the one host operation.
inline Instruction Nearest(const Instruction& instruction) {
    Instruction nearest{instruction};
    nearest.words[2] &= ~(3U << ROUNDING_WORD_SHIFT);
    return nearest;
}

/// Gives the block's last float addition, product or fused product the rounding, as the Maxwell
/// frontend writes FADD, FMUL and FFMA: the existing path's input to LowerDirectedRounding.
inline void SetLastRounding(IR::Block& block, IR::FpRounding rounding) {
    for (auto it = block.rbegin(); it != block.rend(); ++it) {
        const IR::Opcode opcode{it->GetOpcode()};
        if (opcode == IR::Opcode::FPAdd32 || opcode == IR::Opcode::FPMul32 || opcode == IR::Opcode::FPFma32) {
            IR::FpControl control{it->Flags<IR::FpControl>()};
            control.rounding = rounding;
            it->SetFlags(control);
            return;
        }
    }
}

/// Test only (NXN1X_AMP_TURNS_FRACTION=1): the last sin or cos of the block takes 2 pi times the
/// turns' fraction, t - round(t) (exact), instead of 2 pi times the turns.
inline void ReduceLastTurns(IR::Block& block) {
    for (auto it = block.rbegin(); it != block.rend(); ++it) {
        const IR::Opcode opcode{it->GetOpcode()};
        if (opcode != IR::Opcode::FPSin && opcode != IR::Opcode::FPCos) {
            continue;
        }
        const IR::Value angle{it->Arg(0)};
        if (angle.IsImmediate() || angle.InstRecursive()->GetOpcode() != IR::Opcode::FPMul32) {
            return;
        }
        IR::Inst& product{*angle.InstRecursive()};
        IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(product)};
        const IR::FpControl exact{.no_contraction = true};
        const IR::F32 turns{product.Arg(0)};
        const IR::F32 whole{ir.FPRoundEven(turns, exact)};
        product.SetArg(0, ir.FPAdd(turns, ir.FPNeg(whole), exact));
        return;
    }
}

inline bool IsTurnsFraction() {
    const char* const value = std::getenv("NXN1X_AMP_TURNS_FRACTION");
    return value && *value == '1';
}

} // namespace Detail

/// The inferred scoreboard rules a program is not clean without, joined by '+'.
inline std::string NeededRules(const Shader::Ampere::Flow::CFG& cfg) {
    using Shader::Ampere::ScoreboardRules;
    struct Variant {
        std::string_view name;
        ScoreboardRules without;
    };
    static constexpr Variant VARIANTS[]{
        {"wait", {false, true, true, true, true, 0}},
        {"guard", {true, false, true, true, true, 0}},
        {"uniform", {true, true, false, true, true, 0}},
        {"guarded users", {true, true, true, true, false, 0}},
        {"order", {true, true, true, false, false, 0}},
    };
    std::string needs;
    for (const Variant& variant : VARIANTS) {
        if (!Shader::Ampere::AnalyzeScoreboard(cfg, variant.without).findings.empty()) {
            needs += fmt::format("{}{}", needs.empty() ? "" : "+", variant.name);
        }
    }
    return needs;
}

/// Flow graph, emitter, pass list, SPIR-V. `width` is the words of a thread's row. With
/// `existing_rounding` a directed FADD, FMUL or FFMA becomes the existing path's IR instead: the
/// host operation with the rounding in its control, which the pass list lowers.
inline DirectProgram TranslateDirect(std::span<const Instruction> code, u32 width, const AmpereExec::HostSettings& settings,
                                     bool existing_rounding = false) {
    using namespace Shader::Ampere;
    namespace IR = Shader::IR;
    DirectProgram result;
    const auto cfg = Flow::BuildCFG(code, {});
    if (!cfg) {
        const u32 index{cfg.GetError().index};
        result.error = fmt::format("flow graph: {} at {}", NameOf(cfg.GetError().reason), index);
        if (index < code.size() && !Decode(code[index], InstIndex{index})) {
            result.undecoded = Refusal{index, code[index].words[0] & 0xfff, std::string{NameOf(cfg.GetError().reason)}};
        }
        return result;
    }
    const SemanticsReport semantics{AnalyzeSemantics(cfg.Value(), false)};
    if (semantics.IsNeutral()) {
        result.analysis = "neutral";
    } else if (semantics.IsNeutralByInference()) {
        result.analysis = "inferred";
        result.needed_rules = NeededRules(cfg.Value());
    } else {
        const auto first = std::ranges::find_if(semantics.findings, [](const Finding& finding) {
            return finding.reason != Reason::ScoreboardInferredRule && finding.reason != Reason::UniformInferredRule;
        });
        result.analysis = fmt::format("{}@{}", NameOf(first->reason), first->index);
    }
    const u32 entry{cfg.Value().Functions().front().entry.value};
    // The host facts the product's emitter gets (translate_direct.cpp), for a compute stage without guest state
    const EmitSettings emit_settings{
        .host_has_float64 = settings.host_info.support_float64,
        .host_preserves_float_specials = HostPreservesFloatSpecials(settings.profile, settings.host_info),
    };
    bool is_seeded{};
    const BlockTranslator translate = [&](IR::Block& block, const Flow::Block& native) {
        IR::IREmitter ir{block};
        if (!is_seeded && !native.is_virtual && native.begin.value == entry) {
            Detail::CopyRow(ir, width, true);
            is_seeded = true;
        }
        for (u32 index = native.begin.value; index < native.end.value; ++index) {
            const Instruction& instruction = cfg.Value().Code()[index];
            const u32 opcode{instruction.words[0] & 0xfff};
            const auto form = Decode(instruction, InstIndex{index});
            if (!form) {
                result.refusals.push_back({index, opcode, fmt::format("form table: {}", NameOf(form.GetError().reason))});
                continue;
            }
            const std::optional<IR::FpRounding> directed{
                existing_rounding ? Detail::DirectedRoundingOf(instruction, *form.Value()) : std::nullopt};
            const EmitOutcome outcome{EmitInstruction(ir, directed ? Detail::Nearest(instruction) : instruction, emit_settings)};
            if (!outcome.IsEmitted()) {
                result.refusals.push_back({index, opcode, std::string{outcome.refusal}});
                continue;
            }
            if (directed) {
                Detail::SetLastRounding(block, *directed);
            }
            if (existing_rounding && Detail::IsTurnsFraction() && form.Value()->mnemonic == "MUFU") {
                Detail::ReduceLastTurns(block);
            }
            result.is_approximate |= outcome.is_approximate;
            Detail::CheckOperands(outcome, instruction, *form.Value(), index, result.operand_notes);
        }
        if (native.end_class == Flow::EndClass::Exit && !native.is_virtual) {
            Detail::CopyRow(ir, width, false);
        }
    };
    try {
        RowEnvironment env{width};
        Shader::ObjectPool<IR::Inst> inst_pool{8192};
        Shader::ObjectPool<IR::Block> block_pool{64};
        IR::Program program = TranslateProgram(inst_pool, block_pool, env, cfg.Value(), settings.host_info, {}, translate);
        if (!is_seeded) {
            result.error = "the entry block was not translated";
            return result;
        }
        if (result.refusals.empty()) {
            result.spirv = Shader::Backend::SPIRV::EmitSPIRV(settings.profile, program);
            result.info = program.info;
        }
    } catch (const std::exception& exception) {
        result.error = fmt::format("pass list: {}", exception.what());
    }
    return result;
}

/// The float execution modes a module asks its host for, as the SPIR-V specification names them.
inline std::string FloatModesOf(std::span<const u32> spirv) {
    constexpr u32 HEADER_WORDS = 5;
    constexpr u32 OP_EXECUTION_MODE = 16;
    constexpr u32 FIRST_FLOAT_MODE = 4459;
    constexpr std::array<std::string_view, 5> NAMES{
        "DenormPreserve", "DenormFlushToZero", "SignedZeroInfNanPreserve", "RoundingModeRTE", "RoundingModeRTZ",
    };
    std::string modes;
    for (size_t at = HEADER_WORDS; at < spirv.size();) {
        const u32 words{spirv[at] >> 16};
        if (words == 0 || at + words > spirv.size()) {
            break;
        }
        const bool is_mode{(spirv[at] & 0xffff) == OP_EXECUTION_MODE && words >= 4};
        if (is_mode && spirv[at + 2] >= FIRST_FLOAT_MODE && spirv[at + 2] < FIRST_FLOAT_MODE + NAMES.size()) {
            modes += fmt::format("{}{}:{}", modes.empty() ? "" : " ", NAMES[spirv[at + 2] - FIRST_FLOAT_MODE], spirv[at + 3]);
        }
        at += words;
    }
    return modes.empty() ? "none" : modes;
}

struct RunResult {
    std::string error;
    std::vector<u32> rows;
};

/// Runs a translated program over `rows`, ROWS rows of `width` words, and returns them as the program left them.
inline RunResult RunRows(const AmpereExec::ComputeDevice& device, const DirectProgram& program, std::span<const u32> rows, u32 width) {
    RunResult result;
    if (rows.size() != static_cast<size_t>(ROWS) * width) {
        result.error = "rows of another size";
        return result;
    }
    if (program.info.storage_buffers_descriptors.size() != 1) {
        result.error = fmt::format("{} storage buffers bound, one expected", program.info.storage_buffers_descriptors.size());
        return result;
    }
    AmpereExec::ConstantBanks banks;
    banks.Set(0, STORAGE_TABLE, static_cast<u32>(STORAGE_ADDRESS));
    banks.Set(0, STORAGE_TABLE + 4, static_cast<u32>(STORAGE_ADDRESS >> 32));
    banks.Set(0, STORAGE_TABLE + 8, static_cast<u32>(rows.size_bytes()));
    std::vector<u8> storage(rows.size_bytes());
    std::memcpy(storage.data(), rows.data(), storage.size());
    std::vector<AmpereExec::BoundBuffer> buffers = AmpereExec::BuffersFor(program.info, banks, storage);
    if (buffers.empty()) {
        result.error = "the module binds something the harness does not supply";
        return result;
    }
    result.error = device.Run(program.spirv, buffers, {ROWS / LANES, 1, 1});
    if (result.error.empty()) {
        result.rows.resize(rows.size());
        std::memcpy(result.rows.data(), buffers.back().data.data(), rows.size_bytes());
    }
    return result;
}

} // namespace AmpereEmit
