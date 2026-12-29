// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

#include "core/arm/nce/patcher.h"
#include "core/arm/nce/windows_patch_code_metadata.h"

namespace {

void CheckSvcRelocation(size_t image_size, Core::NCE::PatchMode expected_mode) {
    using namespace Core::NCE;
    constexpr u64 LoadBase = 0x8000000;
    constexpr u32 SvcOffset = 0x24; // The module header precedes the first instruction.
    constexpr u32 Svc = 0xd40000c1;
    constexpr u32 Nop = 0xd503201f;
    constexpr size_t TextSize = SvcOffset + 2 * sizeof(u32);

    std::vector<u8> image(image_size);
    std::memcpy(image.data() + SvcOffset, &Svc, sizeof(Svc));
    std::memcpy(image.data() + SvcOffset + sizeof(Svc), &Nop, sizeof(Nop));
    Kernel::CodeSet::Segment text{.size = TextSize};
    Patcher patcher;
    REQUIRE(patcher.PatchText(image, text));
    REQUIRE(patcher.GetPatchMode() == expected_mode);
    REQUIRE(patcher.PatchedSiteCount() == 1);

    if (expected_mode == PatchMode::Split) {
        // The loader reserves the prefix before relocation. Only .text has data in this fixture.
        text.offset = patcher.GetPreSectionSize();
        image.resize(image_size + text.offset);
        std::memmove(image.data() + text.offset, image.data(), TextSize);
        std::fill_n(image.data(), text.offset, u8{});
    }
    EntryTrampolines handlers;
    REQUIRE(patcher.RelocateAndCopy(Common::ProcessAddress{LoadBase}, text, image, &handlers));

    // Decode the branch at the guest SVC and the return branch in its registered post-handler.
    const auto read_word = [&](u64 pc) {
        REQUIRE(pc >= LoadBase);
        REQUIRE(pc - LoadBase <= image.size() - sizeof(u32));
        u32 word{};
        std::memcpy(&word, image.data() + (pc - LoadBase), sizeof(word));
        return word;
    };
    const auto branch_target = [](u64 pc, u32 word) {
        const s64 displacement = static_cast<s64>((word & 0x03ffffffU) ^ 0x02000000U) - 0x02000000;
        return static_cast<u64>(static_cast<s64>(pc) + 4 * displacement);
    };
    const u64 svc_pc = LoadBase + text.offset + SvcOffset;
    const u64 next_pc = svc_pc + sizeof(u32);
    const u32 entry = read_word(svc_pc);
    REQUIRE((entry >> 26) == 0b000101U);
    REQUIRE(WindowsPatchCodeMetadata::Contains(branch_target(svc_pc, entry), handlers));
    REQUIRE(read_word(next_pc) == Nop);
    const auto handler = handlers.find(next_pc);
    REQUIRE(handler != handlers.end());
    const u64 resume_pc = handler->second;
    REQUIRE(WindowsPatchCodeMetadata::Contains(resume_pc, handlers));
    // The resume stub unlocks the context, reloads the guest registers and branches back.
    for (u64 pc = resume_pc; WindowsPatchCodeMetadata::Contains(pc, handlers); pc += sizeof(u32)) {
        const u32 word = read_word(pc);
        if ((word >> 26) == 0b000101U) {
            REQUIRE(branch_target(pc, word) == next_pc);
            return;
        }
    }
    FAIL("The post-SVC handler has no branch back to the guest");
}

} // namespace

TEST_CASE("NCE relocates SVC and resume branches in a post-data patch", "[core][nce]") {
    CheckSvcRelocation(0x1000, Core::NCE::PatchMode::PostData);
}

TEST_CASE("NCE relocates SVC and resume branches in a split patch", "[core][nce]") {
    CheckSvcRelocation(128 * 1024 * 1024 + 0x1000, Core::NCE::PatchMode::Split);
}

TEST_CASE("NCE keeps the branch-range boundary and retries oversized patch groups", "[core][nce]") {
    using namespace Core::NCE;
    constexpr size_t branch_range = 128 * 1024 * 1024;
    constexpr size_t page = 0x1000;
    const std::vector<u8> large(branch_range + page);
    const std::span<const u8> bytes{large};
    const Kernel::CodeSet::Segment text{.size = 0x24};

    Patcher shared;
    REQUIRE(shared.PatchText(bytes.first(page), text));
    REQUIRE(shared.PatchText(bytes.first(branch_range - page), text));
    CHECK(shared.GetPatchMode() == PatchMode::PostData);
    REQUIRE_FALSE(shared.PatchText(bytes.first(page), text));
    REQUIRE_FALSE(shared.PatchText(bytes, text));
    CHECK(shared.GetPatchMode() == PatchMode::PostData);

    Patcher single;
    REQUIRE(single.PatchText(bytes.first(branch_range), text));
    CHECK(single.GetPatchMode() == PatchMode::PostData);

    Patcher retry;
    REQUIRE(retry.PatchText(bytes, text));
    CHECK(retry.GetPatchMode() == PatchMode::Split);
    REQUIRE_FALSE(retry.PatchText(bytes.first(page), text));
    CHECK(retry.GetPatchMode() == PatchMode::Split);
}

TEST_CASE("NCE checks actual branch reach before extending a patch group", "[core][nce]") {
    using namespace Core::NCE;
    constexpr size_t branch_range = 128 * 1024 * 1024;
    constexpr size_t page = 0x1000;
    constexpr u32 svc_offset = 0x24;
    constexpr u32 svc = 0xd40000c1;
    std::vector<u8> image(branch_range - page);
    std::memcpy(image.data() + svc_offset, &svc, sizeof(svc));
    const Kernel::CodeSet::Segment text{.size = svc_offset + sizeof(svc)};
    const auto first_page = std::span<const u8>{image}.first(page);

    SECTION("an unreachable SVC leaves the previous group usable") {
        Patcher group;
        REQUIRE(group.PatchText(first_page, text));
        const auto patch_size = group.GetSectionSize();
        // The images fit exactly, but the first SVC jumps past the patch section's header.
        REQUIRE_FALSE(group.PatchText(image, text));
        CHECK(group.GetPatchMode() == PatchMode::PostData);
        CHECK(group.GetSectionSize() == patch_size);
        CHECK(group.PatchedSiteCount() == 1);
        REQUIRE(group.PatchText(first_page, text));
        CHECK(group.PatchedSiteCount() == 2);

        // Only the last accepted module gets the shared patch section.
        constexpr u64 base = 0x8000000;
        std::vector<u8> first(first_page.begin(), first_page.end());
        auto second = first;
        EntryTrampolines handlers;
        REQUIRE_FALSE(group.RelocateAndCopy(Common::ProcessAddress{base}, text, first, &handlers));
        REQUIRE(group.RelocateAndCopy(Common::ProcessAddress{base + page}, text, second, &handlers));
        CHECK(handlers.contains(base + text.size));
        CHECK(handlers.contains(base + page + text.size));
    }

    SECTION("a split caused by patch growth remains a standalone module") {
        // The image leaves a page of reach, but its SVC stubs need more than that.
        for (size_t offset = svc_offset; offset < page; offset += sizeof(svc)) {
            std::memcpy(image.data() + offset, &svc, sizeof(svc));
        }
        Patcher split;
        REQUIRE(split.PatchText(image, Kernel::CodeSet::Segment{.size = page}));
        REQUIRE(split.GetPatchMode() == PatchMode::Split);
        REQUIRE_FALSE(split.PatchText(first_page, text));
        CHECK(split.GetPatchMode() == PatchMode::Split);
    }
}
