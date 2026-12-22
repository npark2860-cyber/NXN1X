// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone regression for NVN2 recipe identity. Build with C++20 and -Isource/src.
#include <cstdlib>
#include <iostream>
#include "video_core/nvn/nvn_storage_signature.h"

namespace {
using namespace VideoCommon::Nvn;
void Check(bool ok) {
    if (!ok) {
        std::abort();
    }
}
struct Inputs {
    StorageSignature records;
    bool direct{};
    bool indirect{};

    const auto& StoragePointerTypes() const { return records; }
    bool IsCbufStorageBufferPointer(u32 bank, u32 offset) const {
        Check(bank == 3 && offset == 0x90);
        return direct;
    }
    bool IsCbufIndirectStorageBufferPointer(u32 bank, u32 offset, u32 index) const {
        Check(bank == 7 && offset == 0x12345678 && index == 0x3fffff);
        return indirect;
    }
};
} // namespace

int main() {
    Inputs inputs{};
    Check(MatchesStorage(StorageSignatureOf(inputs), inputs));
    constexpr u64 word = 0x300000090ULL;
    constexpr u64 table = 0xbfffff0712345678ULL;
    std::vector<StorageSignature> variants;
    for (unsigned i = 0; i != 4; ++i) {
        inputs.records = {{table, bool(i & 2)}, {word, bool(i & 1)}};
        variants.push_back(StorageSignatureOf(inputs));
        std::ranges::reverse(inputs.records);
        Check(variants.back() == StorageSignatureOf(inputs));
    }
    // Try both insertion orders, including negative-to-positive and back.
    for (int pass = 0; pass != 2; ++pass) {
        for (unsigned i : {0, 1, 2, 3, 0, 3, 2, 1, 0}) {
            inputs.direct = (i & 1) != 0;
            inputs.indirect = (i & 2) != 0;
            unsigned hits{};
            for (const auto& variant : variants) {
                const bool matched = MatchesStorage(variant, inputs);
                Check(matched == (variant[0].second == inputs.direct &&
                                  variant[1].second == inputs.indirect));
                hits += matched;
            }
            Check(hits == 1);
        }
        std::ranges::reverse(variants);
    }
    std::cout << "PASS direct/indirect keys, empty, 4 variants, 2 orders, 72 lookups\n";
}
