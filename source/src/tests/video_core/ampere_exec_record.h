// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What the baseline tests write down about a translation, and the settings they translate with.

#pragma once

#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ampere_exec.h"
#include "ampere_exec_spirv.h"
#include "ampere_exec_vulkan.h"
#include "common/cityhash.h"

namespace AmpereExec {

/// The product's settings when NXN1X_AMP_PROFILE names a profile record, else a stand-in from the device.
/// Empty when neither is at hand; fails the test when the named record cannot be used.
inline std::optional<HostSettings> ChooseSettings(const ComputeDevice* device) {
    const char* const path = std::getenv("NXN1X_AMP_PROFILE");
    if (path != nullptr && *path != '\0') {
        const std::optional<HostSettings> product = LoadProductSettings(path);
        if (!product) {
            FAIL("NXN1X_AMP_PROFILE is not a profile record of this build: " << path);
        }
        return product;
    }
    return device != nullptr ? std::optional{StandInSettings(*device)} : std::nullopt;
}

constexpr size_t CONSTANT_BUFFER_BYTES = 0x10000;   // a Maxwell constant buffer's size

/// The buffers a compute module binds: its constant buffers from `banks`, and `storage` for every storage buffer.
/// Empty when the module binds anything else.
inline std::vector<BoundBuffer> BuffersFor(const Shader::Info& info, const ConstantBanks& banks, const std::vector<u8>& storage) {
    std::vector<BoundBuffer> buffers;
    const std::vector<Resource> layout = LayoutOf(info);
    size_t next{};
    for (const auto& descriptor : info.constant_buffer_descriptors) {
        const Resource& resource = layout[next++];
        buffers.push_back({resource.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, banks.Image(descriptor.index, CONSTANT_BUFFER_BYTES)});
    }
    for (size_t index = 0; index < info.storage_buffers_descriptors.size(); ++index) {
        const Resource& resource = layout[next++];
        buffers.push_back({resource.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage});
    }
    return next == layout.size() ? buffers : std::vector<BoundBuffer>{};
}

inline u32 WordAt(const std::vector<u8>& bytes, size_t offset) {
    u32 word{};
    std::memcpy(&word, bytes.data() + offset, sizeof(word));
    return word;
}

inline std::string JsonText(std::string_view text) {
    std::string out{"\""};
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            out += fmt::format("\\u{:04x}", static_cast<unsigned>(c));
        } else {
            out += c;
        }
    }
    return out + "\"";
}

/// The fields of a record that describe a SPIR-V module: its size, hash, version and what it declares.
/// An empty module (a failed translation) gets hash 0.
inline std::string ModuleJson(std::span<const u32> spirv) {
    const ModuleSummary module = Summarize(spirv);
    const u64 spirv_hash = spirv.empty() ? 0 : Common::CityHash64(reinterpret_cast<const char*>(spirv.data()), spirv.size_bytes());
    std::string resources;
    for (const Resource& resource : module.resources) {
        resources += fmt::format("{}[{},{},\"{}\",{}]", resources.empty() ? "" : ",", resource.set, resource.binding, NameOf(resource.kind), resource.count);
    }
    std::string extensions;
    for (const std::string& extension : module.extensions) {
        extensions += (extensions.empty() ? "" : ",") + JsonText(extension);
    }
    return fmt::format("\"spirv_words\":{},\"spirv_hash\":\"{:016x}\",\"spirv_version\":\"{:#x}\",\"resources\":[{}],\"push_constants\":{},"
                       "\"capabilities\":[{}],\"extensions\":[{}]",
                       spirv.size(), spirv_hash, module.version, resources, module.push_constants, fmt::join(module.capabilities, ","),
                       extensions);
}

} // namespace AmpereExec
