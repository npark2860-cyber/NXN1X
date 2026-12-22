// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon::Nvn {

// Code and workgroup size do not determine whether an NVN2 constant-buffer
// word was translated as an address. Keep both positive and negative answers.
// Raw addresses change between runs and are deliberately not part of the key.
using StorageSignature = std::vector<std::pair<u64, bool>>;

template <class Environment>
StorageSignature StorageSignatureOf(const Environment& env) {
    StorageSignature result;
    for (const auto& [key, mapped] : env.StoragePointerTypes()) {
        result.emplace_back(key, mapped != 0);
    }
    std::ranges::sort(result);
    return result;
}

template <class Environment>
bool MatchesStorage(const StorageSignature& signature, Environment& env) {
    // Decode the direct and indirect keys recorded by MakeIndirectCbufKey.
    for (const auto& [key, expected] : signature) {
        const auto bank = static_cast<u32>((key >> 32) & 0xff);
        const auto offset = static_cast<u32>(key);
        const bool mapped = (key >> 63) != 0
            ? env.IsCbufIndirectStorageBufferPointer(bank, offset, (key >> 40) & 0x3fffff)
            : env.IsCbufStorageBufferPointer(bank, offset);
        if (mapped != expected) {
            return false;
        }
    }
    return true;
}

} // namespace VideoCommon::Nvn
