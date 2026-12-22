// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What a graphics module reads and writes, for the graphics harness (ampere_exec_graphics.h): its Input and Output
// variables read from the SPIR-V words, the same module with every output decorated for transform feedback, and a
// vertex stage made with Eden's IR that feeds a fragment stage under test.

#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/format.h>

#include "ampere_exec_spirv.h"
#include "common/common_types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/post_order.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/varying_state.h"

namespace AmpereExec::Graphics {

// The SPIR-V words this file reads or writes besides those ampere_exec_spirv.h names (SPIR-V 1.6 specification).
namespace SpvIo {
constexpr u32 OP_TYPE_INT = 21;
constexpr u32 OP_TYPE_FLOAT = 22;
constexpr u32 OP_TYPE_VECTOR = 23;
constexpr u32 OP_MEMBER_DECORATE = 72;
constexpr u32 OP_DECORATION_GROUP = 73;
constexpr u32 OP_GROUP_DECORATE = 74;
constexpr u32 OP_GROUP_MEMBER_DECORATE = 75;
constexpr u32 OP_DECORATE_ID = 332;
constexpr u32 OP_DECORATE_STRING = 5632;
constexpr u32 OP_MEMBER_DECORATE_STRING = 5633;
constexpr u32 CAPABILITY_TRANSFORM_FEEDBACK = 53;
constexpr u32 EXECUTION_MODE_XFB = 11;
constexpr u32 DECORATION_BUILT_IN = 11;
constexpr u32 DECORATION_LOCATION = 30;
constexpr u32 DECORATION_COMPONENT = 31;
constexpr u32 DECORATION_OFFSET = 35;
constexpr u32 DECORATION_XFB_BUFFER = 36;
constexpr u32 DECORATION_XFB_STRIDE = 37;
constexpr u32 STORAGE_INPUT = 1;
constexpr u32 STORAGE_OUTPUT = 3;
constexpr u32 BUILT_IN_FRAG_DEPTH = 22;
} // namespace SpvIo

enum class ScalarKind : u8 {
    Float,
    SignedInt,
    UnsignedInt,
    Other,
};

/// One Input or Output variable of a module.
struct StageVariable {
    u32 id{};
    u32 storage_class{};
    std::optional<u32> built_in;
    std::optional<u32> location;
    u32 component{};
    ScalarKind kind{ScalarKind::Other};
    /// 32-bit scalars the variable holds; 0 when its type is anything but 32-bit scalars, vectors and arrays of them
    u32 scalars{};
    /// Already decorated for transform feedback
    bool captured{};
};

struct StageInterface {
    bool valid{};
    u32 entry_point{};
    /// Word index after the last OpEntryPoint: where execution modes may be added
    size_t entry_points_end{};
    /// Word index of the first decoration: where decorations may be added
    size_t annotations_begin{};
    std::vector<StageVariable> variables;
};

[[nodiscard]] inline std::string BuiltInName(u32 built_in) {
    switch (built_in) {
    case 0:
        return "Position";
    case 1:
        return "PointSize";
    case 3:
        return "ClipDistance";
    case 4:
        return "CullDistance";
    case 9:
        return "Layer";
    case 10:
        return "ViewportIndex";
    case 20:
        return "SampleMask";
    case 22:
        return "FragDepth";
    default:
        return fmt::format("BuiltIn{}", built_in);
    }
}

/// The name an output is compared under: the same variable of two modules has the same key.
[[nodiscard]] inline std::string KeyOf(const StageVariable& variable) {
    if (variable.built_in) {
        return BuiltInName(*variable.built_in);
    }
    if (variable.location) {
        return fmt::format("location {}.{}", *variable.location, variable.component);
    }
    return fmt::format("variable %{}", variable.id);
}

namespace IoDetail {

struct IoType {
    u32 opcode{};
    std::vector<u32> operands;   // after the result id
};

struct IoTables {
    std::map<u32, IoType> types;
    std::map<u32, u32> constants;   // id -> first value word
    std::map<u32, u32> pointers;    // variable id -> pointer type
    std::map<u32, u32> built_ins;
    std::map<u32, u32> locations;
    std::map<u32, u32> components;
    std::map<u32, bool> captured;
};

[[nodiscard]] constexpr bool IsAnnotation(u32 opcode) {
    return opcode == Spv::OP_DECORATE || opcode == SpvIo::OP_MEMBER_DECORATE || opcode == SpvIo::OP_DECORATION_GROUP ||
           opcode == SpvIo::OP_GROUP_DECORATE || opcode == SpvIo::OP_GROUP_MEMBER_DECORATE || opcode == SpvIo::OP_DECORATE_ID ||
           opcode == SpvIo::OP_DECORATE_STRING || opcode == SpvIo::OP_MEMBER_DECORATE_STRING;
}

inline void ReadDecoration(std::span<const u32> operands, IoTables& tables) {
    if (operands.size() < 2) {
        return;
    }
    const u32 target = operands[0];
    const u32 decoration = operands[1];
    const u32 value = operands.size() > 2 ? operands[2] : 0;
    switch (decoration) {
    case SpvIo::DECORATION_BUILT_IN:
        tables.built_ins[target] = value;
        break;
    case SpvIo::DECORATION_LOCATION:
        tables.locations[target] = value;
        break;
    case SpvIo::DECORATION_COMPONENT:
        tables.components[target] = value;
        break;
    case SpvIo::DECORATION_OFFSET:
    case SpvIo::DECORATION_XFB_BUFFER:
    case SpvIo::DECORATION_XFB_STRIDE:
        tables.captured[target] = true;
        break;
    default:
        break;
    }
}

inline void ReadIo(u32 opcode, std::span<const u32> operands, size_t at, size_t next, IoTables& tables, StageInterface& io,
                   std::vector<std::pair<u32, u32>>& variables) {
    if (IsAnnotation(opcode) && io.annotations_begin == 0) {
        io.annotations_begin = at;
    }
    switch (opcode) {
    case Spv::OP_ENTRY_POINT:
        if (operands.size() >= 2) {
            io.entry_point = operands[1];
            io.entry_points_end = next;
        }
        break;
    case Spv::OP_DECORATE:
        ReadDecoration(operands, tables);
        break;
    case SpvIo::OP_TYPE_INT:
    case SpvIo::OP_TYPE_FLOAT:
    case SpvIo::OP_TYPE_VECTOR:
    case Spv::OP_TYPE_ARRAY:
    case Spv::OP_TYPE_POINTER:
        if (!operands.empty()) {
            tables.types[operands[0]] = IoType{opcode, {operands.begin() + 1, operands.end()}};
        }
        break;
    case Spv::OP_CONSTANT:
        if (operands.size() >= 3) {
            tables.constants[operands[1]] = operands[2];
        }
        break;
    case Spv::OP_VARIABLE:
        if (operands.size() >= 3 && (operands[2] == SpvIo::STORAGE_INPUT || operands[2] == SpvIo::STORAGE_OUTPUT)) {
            tables.pointers[operands[1]] = operands[0];
            variables.emplace_back(operands[1], operands[2]);
        }
        break;
    default:
        break;
    }
}

/// Fills kind and scalars from the pointee type: arrays of vectors of a 32-bit scalar, at most a few levels deep.
inline void Describe(const IoTables& tables, u32 type_id, StageVariable& variable) {
    constexpr int MOST_LEVELS = 4;
    u32 count = 1;
    for (int level = 0; level < MOST_LEVELS; ++level) {
        const auto type = tables.types.find(type_id);
        if (type == tables.types.end() || type->second.operands.empty()) {
            return;
        }
        const IoType& record = type->second;
        const bool nested = record.opcode == Spv::OP_TYPE_ARRAY || record.opcode == SpvIo::OP_TYPE_VECTOR;
        if (nested && record.operands.size() >= 2) {
            const auto length = tables.constants.find(record.operands[1]);
            count *= record.opcode == SpvIo::OP_TYPE_VECTOR ? record.operands[1]
                                                            : (length != tables.constants.end() ? length->second : 0);
            type_id = record.operands[0];
            continue;
        }
        if (record.operands[0] != 32) {
            return;
        }
        if (record.opcode == SpvIo::OP_TYPE_FLOAT) {
            variable.kind = ScalarKind::Float;
        } else if (record.opcode == SpvIo::OP_TYPE_INT && record.operands.size() >= 2) {
            variable.kind = record.operands[1] != 0 ? ScalarKind::SignedInt : ScalarKind::UnsignedInt;
        } else {
            return;
        }
        variable.scalars = count;
        return;
    }
}

} // namespace IoDetail

/// An entry point with no interface variables can have no decorations.
[[nodiscard]] inline StageInterface InterfaceOf(std::span<const u32> words) {
    StageInterface io{};
    if (words.size() < Spv::HEADER_WORDS || words[0] != Spv::MAGIC) {
        return io;
    }
    IoDetail::IoTables tables;
    std::vector<std::pair<u32, u32>> variables;   // id, storage class
    size_t at = Spv::HEADER_WORDS;
    while (at < words.size()) {
        const u32 word_count = words[at] >> 16;
        if (word_count == 0 || at + word_count > words.size()) {
            return io;
        }
        IoDetail::ReadIo(words[at] & 0xffff, words.subspan(at + 1, word_count - 1), at, at + word_count, tables, io, variables);
        at += word_count;
    }
    for (const auto& [id, storage_class] : variables) {
        StageVariable variable{.id = id, .storage_class = storage_class};
        if (const auto built_in = tables.built_ins.find(id); built_in != tables.built_ins.end()) {
            variable.built_in = built_in->second;
        }
        if (const auto location = tables.locations.find(id); location != tables.locations.end()) {
            variable.location = location->second;
        }
        variable.component = tables.components.contains(id) ? tables.components.at(id) : 0;
        variable.captured = tables.captured.contains(id);
        const auto pointer = tables.types.find(tables.pointers.at(id));
        if (pointer != tables.types.end() && pointer->second.operands.size() >= 2) {
            IoDetail::Describe(tables, pointer->second.operands[1], variable);
        }
        io.variables.push_back(variable);
    }
    io.valid = io.entry_point != 0 && (io.annotations_begin == 0 ? io.variables.empty()
                                                                 : io.entry_points_end <= io.annotations_begin);
    return io;
}

/// Where transform feedback puts one output of a vertex module in a vertex's record.
struct CaptureSlot {
    std::string key;
    u32 offset{};   // bytes into the record
    u32 scalars{};
    ScalarKind kind{};
};

struct CaptureLayout {
    std::vector<CaptureSlot> slots;
    u32 stride{};   // bytes a vertex
};

/// The module with every output decorated for transform feedback buffer 0, built-ins first, then by location, so two
/// modules with the same outputs get the same record. Empty with the reason in `why` when an output is not made of
/// 32-bit scalars or is captured already. The module's instructions are not changed.
[[nodiscard]] inline std::vector<u32> WithCapture(std::span<const u32> spirv, CaptureLayout& layout, std::string& why) {
    const StageInterface io = InterfaceOf(spirv);
    if (!io.valid || io.annotations_begin == 0) {
        why = "the module has no entry point or decorations to add to";
        return {};
    }
    std::vector<StageVariable> outputs;
    for (const StageVariable& variable : io.variables) {
        if (variable.storage_class == SpvIo::STORAGE_OUTPUT) {
            outputs.push_back(variable);
        }
    }
    const auto order = [](const StageVariable& variable) {
        return std::tuple{!variable.built_in.has_value(), variable.built_in.value_or(variable.location.value_or(~0U)), variable.component};
    };
    std::ranges::sort(outputs, {}, order);
    layout = CaptureLayout{};
    for (const StageVariable& output : outputs) {
        if (output.scalars == 0 || output.captured) {
            why = fmt::format("output {} is {}", KeyOf(output), output.captured ? "captured already" : "not 32-bit scalars");
            return {};
        }
        layout.slots.push_back({KeyOf(output), layout.stride, output.scalars, output.kind});
        layout.stride += output.scalars * static_cast<u32>(sizeof(u32));
    }
    const auto instruction = [](u32 opcode, std::initializer_list<u32> operands) {
        std::vector<u32> words{(static_cast<u32>(operands.size() + 1) << 16) | opcode};
        words.insert(words.end(), operands);
        return words;
    };
    std::vector<u32> decorations;
    for (size_t index = 0; index < outputs.size(); ++index) {
        const u32 id = outputs[index].id;
        for (const auto& words : {instruction(Spv::OP_DECORATE, {id, SpvIo::DECORATION_XFB_BUFFER, 0}),
                                  instruction(Spv::OP_DECORATE, {id, SpvIo::DECORATION_XFB_STRIDE, layout.stride}),
                                  instruction(Spv::OP_DECORATE, {id, SpvIo::DECORATION_OFFSET, layout.slots[index].offset})}) {
            decorations.insert(decorations.end(), words.begin(), words.end());
        }
    }
    const std::vector<u32> capability = instruction(Spv::OP_CAPABILITY, {SpvIo::CAPABILITY_TRANSFORM_FEEDBACK});
    const std::vector<u32> mode = instruction(Spv::OP_EXECUTION_MODE, {io.entry_point, SpvIo::EXECUTION_MODE_XFB});
    std::vector<u32> patched(spirv.begin(), spirv.begin() + Spv::HEADER_WORDS);
    patched.insert(patched.end(), capability.begin(), capability.end());
    patched.insert(patched.end(), spirv.begin() + Spv::HEADER_WORDS, spirv.begin() + io.entry_points_end);
    patched.insert(patched.end(), mode.begin(), mode.end());
    patched.insert(patched.end(), spirv.begin() + io.entry_points_end, spirv.begin() + io.annotations_begin);
    patched.insert(patched.end(), decorations.begin(), decorations.end());
    patched.insert(patched.end(), spirv.begin() + io.annotations_begin, spirv.end());
    return patched;
}

/// The corner of the full-screen triangle a vertex index draws: 1 and 2 are the far corners, every other index the first.
[[nodiscard]] constexpr u32 CornerOf(u32 vertex) {
    return vertex == 1 || vertex == 2 ? vertex : 0;
}

/// Clip positions (-1,-1), (3,-1), (-1,3): one triangle covers the whole target.
[[nodiscard]] constexpr std::array<float, 4> CornerPosition(u32 corner) {
    constexpr float NEAR_EDGE = -1.0f;
    constexpr float FAR_EDGE = 3.0f;
    constexpr float DEPTH = 0.5f;
    return {corner == 1 ? FAR_EDGE : NEAR_EDGE, corner == 2 ? FAR_EDGE : NEAR_EDGE, DEPTH, 1.0f};
}

/// What the generated vertex stage writes to a generic component at a corner: exact in binary, and different per
/// corner so smooth inputs vary over the target.
[[nodiscard]] constexpr float GeneratedValue(u32 generic, u32 component, u32 corner) {
    return 0.125f * static_cast<float>(4 * generic + component + 1) + 0.5f * static_cast<float>(corner);
}

/// A vertex stage made with Eden's IR for a fragment stage under test: the full-screen triangle (vertex indices 0-2),
/// GeneratedValue in all four components of every generic in `generics`. `stores` receives what it writes, which is the
/// fragment stage's RuntimeInfo::previous_stage_stores. Built as Maxwell::GenerateGeometryPassthrough builds its stage.
[[nodiscard]] inline std::vector<u32> GenerateFullScreenVertex(const Shader::Profile& profile, std::bitset<32> generics,
                                                               Shader::VaryingState& stores) {
    namespace IR = Shader::IR;
    Shader::ObjectPool<IR::Inst> inst_pool{256};
    Shader::ObjectPool<IR::Block> block_pool{4};
    IR::Program program;
    program.stage = Shader::Stage::VertexB;
    IR::Block* const body = block_pool.Create(inst_pool);
    IR::IREmitter ir{*body};
    const IR::U32 vertex = ir.GetAttributeU32(IR::Attribute::VertexId);
    const IR::U1 is_corner1 = ir.IEqual(vertex, ir.Imm32(1U));
    const IR::U1 is_corner2 = ir.IEqual(vertex, ir.Imm32(2U));
    const auto per_corner = [&](float at_corner0, float at_corner1, float at_corner2) {
        const IR::Value other = ir.Select(is_corner2, ir.Imm32(at_corner2), ir.Imm32(at_corner0));
        return IR::F32{ir.Select(is_corner1, ir.Imm32(at_corner1), other)};
    };
    stores = Shader::VaryingState{};
    for (u32 component = 0; component < 4; ++component) {
        const IR::Attribute attribute = IR::Attribute::PositionX + component;
        ir.SetAttribute(attribute, per_corner(CornerPosition(0)[component], CornerPosition(1)[component], CornerPosition(2)[component]),
                        ir.Imm32(0U));
        stores.Set(attribute);
    }
    for (u32 generic = 0; generic < IR::NUM_GENERICS; ++generic) {
        if (!generics.test(generic)) {
            continue;
        }
        for (u32 component = 0; component < 4; ++component) {
            const IR::Attribute attribute = IR::Attribute::Generic0X + (4 * generic + component);
            ir.SetAttribute(attribute,
                            per_corner(GeneratedValue(generic, component, 0), GeneratedValue(generic, component, 1),
                                       GeneratedValue(generic, component, 2)),
                            ir.Imm32(0U));
            stores.Set(attribute);
        }
    }
    IR::Block* const exit = block_pool.Create(inst_pool);
    IR::IREmitter{*exit}.Epilogue();
    body->AddBranch(exit);
    program.syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Block;
    program.syntax_list.back().data.block = body;
    program.syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Block;
    program.syntax_list.back().data.block = exit;
    program.syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Return;
    body->SetOrder(0);
    exit->SetOrder(1);
    program.blocks = {body, exit};
    program.post_order_blocks = IR::PostOrder(program.syntax_list.front());
    program.info.loads.Set(IR::Attribute::VertexId);
    program.info.stores = stores;
    // The first stage of a pipeline: MakeRuntimeInfo sets every previous store
    Shader::RuntimeInfo runtime{};
    runtime.previous_stage_stores.mask.set();
    Shader::Backend::Bindings bindings{};
    return Shader::Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
}

} // namespace AmpereExec::Graphics
