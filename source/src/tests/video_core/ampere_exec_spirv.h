// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What a SPIR-V module declares to the pipeline that runs it: its descriptor bindings, push constants,
// capabilities and extensions. Read from the words alone, so a baseline record and the harness's
// bindings do not depend on the translator that produced the module.

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"

namespace AmpereExec {

enum class ResourceKind : u32 {
    UniformBuffer,
    StorageBuffer,
    UniformTexelBuffer,
    StorageTexelBuffer,
    SampledImage,
    StorageImage,
    Sampler,
    Other,
};

[[nodiscard]] constexpr const char* NameOf(ResourceKind kind) {
    constexpr std::array NAMES{"uniform_buffer",       "storage_buffer", "uniform_texel_buffer",
                               "storage_texel_buffer", "sampled_image",  "storage_image",
                               "sampler",              "other"};
    return NAMES[static_cast<u32>(kind)];
}

struct Resource {
    u32 set{};
    u32 binding{};
    ResourceKind kind{};
    u32 count{};   // array elements; 0 for a runtime array

    auto operator<=>(const Resource&) const = default;
};

struct ModuleSummary {
    bool valid{};
    u32 version{};
    u32 execution_model{};
    std::array<u32, 3> local_size{};
    bool push_constants{};
    std::vector<Resource> resources;   // sorted, one entry per binding and kind
    std::vector<u32> capabilities;     // sorted
    std::vector<std::string> extensions;   // sorted
};

namespace Spv {
constexpr u32 MAGIC = 0x07230203;
constexpr u32 HEADER_WORDS = 5;
constexpr u32 OP_EXTENSION = 10;
constexpr u32 OP_ENTRY_POINT = 15;
constexpr u32 OP_EXECUTION_MODE = 16;
constexpr u32 OP_CAPABILITY = 17;
constexpr u32 OP_TYPE_IMAGE = 25;
constexpr u32 OP_TYPE_SAMPLER = 26;
constexpr u32 OP_TYPE_SAMPLED_IMAGE = 27;
constexpr u32 OP_TYPE_ARRAY = 28;
constexpr u32 OP_TYPE_RUNTIME_ARRAY = 29;
constexpr u32 OP_TYPE_STRUCT = 30;
constexpr u32 OP_TYPE_POINTER = 32;
constexpr u32 OP_CONSTANT = 43;
constexpr u32 OP_VARIABLE = 59;
constexpr u32 OP_DECORATE = 71;
constexpr u32 EXECUTION_MODE_LOCAL_SIZE = 17;
constexpr u32 DECORATION_BLOCK = 2;
constexpr u32 DECORATION_BUFFER_BLOCK = 3;
constexpr u32 DECORATION_BINDING = 33;
constexpr u32 DECORATION_DESCRIPTOR_SET = 34;
constexpr u32 STORAGE_UNIFORM_CONSTANT = 0;
constexpr u32 STORAGE_UNIFORM = 2;
constexpr u32 STORAGE_PUSH_CONSTANT = 9;
constexpr u32 STORAGE_STORAGE_BUFFER = 12;
constexpr u32 DIM_BUFFER = 5;
constexpr u32 IMAGE_SAMPLED_STORAGE = 2;
} // namespace Spv

namespace Detail {

struct TypeRecord {
    u32 opcode{};
    std::vector<u32> operands;   // after the result id
};

struct VariableRecord {
    u32 pointer_type{};
    u32 storage_class{};
};

struct ModuleTables {
    std::map<u32, TypeRecord> types;
    std::map<u32, u32> constants;   // id -> first value word
    std::map<u32, VariableRecord> variables;
    std::map<u32, u32> bindings;
    std::map<u32, u32> sets;
    std::set<u32> blocks;
    std::set<u32> buffer_blocks;
};

inline std::string LiteralString(std::span<const u32> words) {
    std::string text;
    for (const u32 word : words) {
        for (u32 shift = 0; shift < 32; shift += 8) {
            const char c = static_cast<char>((word >> shift) & 0xff);
            if (c == '\0') {
                return text;
            }
            text.push_back(c);
        }
    }
    return text;
}

inline ResourceKind ImageKind(const TypeRecord& image, bool combined) {
    // OpTypeImage operands: sampled type, dimension, depth, arrayed, multisampled, sampled, format
    const bool buffer = image.operands.size() > 1 && image.operands[1] == Spv::DIM_BUFFER;
    const bool storage = image.operands.size() > 5 && image.operands[5] == Spv::IMAGE_SAMPLED_STORAGE;
    if (storage && !combined) {
        return buffer ? ResourceKind::StorageTexelBuffer : ResourceKind::StorageImage;
    }
    return buffer ? ResourceKind::UniformTexelBuffer : ResourceKind::SampledImage;
}

inline Resource Classify(const ModuleTables& tables, u32 id, const VariableRecord& variable) {
    Resource resource{.set = tables.sets.contains(id) ? tables.sets.at(id) : 0,
                      .binding = tables.bindings.at(id),
                      .kind = ResourceKind::Other,
                      .count = 1};
    const auto pointer = tables.types.find(variable.pointer_type);
    if (pointer == tables.types.end() || pointer->second.operands.size() < 2) {
        return resource;
    }
    u32 type_id = pointer->second.operands[1];
    for (auto type = tables.types.find(type_id); type != tables.types.end(); type = tables.types.find(type_id)) {
        const TypeRecord& record = type->second;
        if (record.opcode == Spv::OP_TYPE_ARRAY && record.operands.size() >= 2) {
            const auto length = tables.constants.find(record.operands[1]);
            resource.count *= length != tables.constants.end() ? length->second : 0;
            type_id = record.operands[0];
            continue;
        }
        if (record.opcode == Spv::OP_TYPE_RUNTIME_ARRAY && !record.operands.empty()) {
            resource.count = 0;
            type_id = record.operands[0];
            continue;
        }
        if (record.opcode == Spv::OP_TYPE_STRUCT) {
            const bool storage = variable.storage_class == Spv::STORAGE_STORAGE_BUFFER || tables.buffer_blocks.contains(type_id);
            const bool uniform = variable.storage_class == Spv::STORAGE_UNIFORM && tables.blocks.contains(type_id);
            resource.kind = storage ? ResourceKind::StorageBuffer : uniform ? ResourceKind::UniformBuffer : ResourceKind::Other;
        } else if (record.opcode == Spv::OP_TYPE_SAMPLED_IMAGE && !record.operands.empty()) {
            const auto image = tables.types.find(record.operands[0]);
            resource.kind = image != tables.types.end() ? ImageKind(image->second, true) : ResourceKind::Other;
        } else if (record.opcode == Spv::OP_TYPE_IMAGE) {
            resource.kind = ImageKind(record, false);
        } else if (record.opcode == Spv::OP_TYPE_SAMPLER) {
            resource.kind = ResourceKind::Sampler;
        }
        break;
    }
    return resource;
}

inline void ReadInstruction(u32 opcode, std::span<const u32> operands, ModuleTables& tables, ModuleSummary& summary) {
    switch (opcode) {
    case Spv::OP_CAPABILITY:
        if (!operands.empty()) {
            summary.capabilities.push_back(operands[0]);
        }
        break;
    case Spv::OP_EXTENSION:
        summary.extensions.push_back(LiteralString(operands));
        break;
    case Spv::OP_ENTRY_POINT:
        if (!operands.empty()) {
            summary.execution_model = operands[0];
        }
        break;
    case Spv::OP_EXECUTION_MODE:
        if (operands.size() >= 5 && operands[1] == Spv::EXECUTION_MODE_LOCAL_SIZE) {
            summary.local_size = {operands[2], operands[3], operands[4]};
        }
        break;
    case Spv::OP_DECORATE:
        if (operands.size() >= 3 && operands[1] == Spv::DECORATION_BINDING) {
            tables.bindings[operands[0]] = operands[2];
        } else if (operands.size() >= 3 && operands[1] == Spv::DECORATION_DESCRIPTOR_SET) {
            tables.sets[operands[0]] = operands[2];
        } else if (operands.size() >= 2 && operands[1] == Spv::DECORATION_BLOCK) {
            tables.blocks.insert(operands[0]);
        } else if (operands.size() >= 2 && operands[1] == Spv::DECORATION_BUFFER_BLOCK) {
            tables.buffer_blocks.insert(operands[0]);
        }
        break;
    case Spv::OP_TYPE_IMAGE:
    case Spv::OP_TYPE_SAMPLER:
    case Spv::OP_TYPE_SAMPLED_IMAGE:
    case Spv::OP_TYPE_ARRAY:
    case Spv::OP_TYPE_RUNTIME_ARRAY:
    case Spv::OP_TYPE_STRUCT:
    case Spv::OP_TYPE_POINTER:
        if (!operands.empty()) {
            tables.types[operands[0]] = TypeRecord{opcode, {operands.begin() + 1, operands.end()}};
        }
        break;
    case Spv::OP_CONSTANT:
        if (operands.size() >= 3) {
            tables.constants[operands[1]] = operands[2];
        }
        break;
    case Spv::OP_VARIABLE:
        if (operands.size() >= 3) {
            tables.variables[operands[1]] = VariableRecord{operands[0], operands[2]};
        }
        break;
    default:
        break;
    }
}

} // namespace Detail

/// `valid` is false when the words are not a well-formed instruction stream.
[[nodiscard]] inline ModuleSummary Summarize(std::span<const u32> words) {
    ModuleSummary summary{};
    if (words.size() < Spv::HEADER_WORDS || words[0] != Spv::MAGIC) {
        return summary;
    }
    summary.version = words[1];
    Detail::ModuleTables tables;
    size_t position = Spv::HEADER_WORDS;
    while (position < words.size()) {
        const u32 word_count = words[position] >> 16;
        if (word_count == 0 || position + word_count > words.size()) {
            return summary;
        }
        Detail::ReadInstruction(words[position] & 0xffff, words.subspan(position + 1, word_count - 1), tables, summary);
        position += word_count;
    }
    std::set<Resource> resources;
    for (const auto& [id, variable] : tables.variables) {
        if (variable.storage_class == Spv::STORAGE_PUSH_CONSTANT) {
            summary.push_constants = true;
        } else if (tables.bindings.contains(id)) {
            resources.insert(Detail::Classify(tables, id, variable));
        }
    }
    summary.resources.assign(resources.begin(), resources.end());
    std::ranges::sort(summary.capabilities);
    std::ranges::sort(summary.extensions);
    summary.valid = true;
    return summary;
}

/// The bindings the product's pipeline layout gives a stage with this information
/// (pipeline_helper.h DescriptorLayoutBuilder::Add): one binding per descriptor, in this order.
[[nodiscard]] inline std::vector<Resource> LayoutOf(const Shader::Info& info) {
    std::vector<Resource> layout;
    u32 binding{};
    const auto add = [&layout, &binding](ResourceKind kind, const auto& descriptors) {
        for (const auto& descriptor : descriptors) {
            layout.push_back(Resource{.set = 0, .binding = binding++, .kind = kind, .count = descriptor.count});
        }
    };
    add(ResourceKind::UniformBuffer, info.constant_buffer_descriptors);
    add(ResourceKind::StorageBuffer, info.storage_buffers_descriptors);
    add(ResourceKind::UniformTexelBuffer, info.texture_buffer_descriptors);
    add(ResourceKind::StorageTexelBuffer, info.image_buffer_descriptors);
    add(ResourceKind::SampledImage, info.texture_descriptors);
    add(ResourceKind::StorageImage, info.image_descriptors);
    return layout;
}

} // namespace AmpereExec
