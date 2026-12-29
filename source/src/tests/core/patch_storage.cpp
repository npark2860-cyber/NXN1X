// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <memory>
#include <vector>

#include "core/file_sys/fssystem/fssystem_indirect_storage.h"
#include "core/file_sys/vfs/vfs_vector.h"

namespace {
using namespace FileSys;

class NodeFile final : public VectorVfsFile {
public:
    using VectorVfsFile::VectorVfsFile;

    size_t Read(u8* data, size_t length, size_t offset) const override {
        end = offset + length;
        return VectorVfsFile::Read(data, length, offset);
    }

    mutable size_t end{};
};

constexpr size_t NodeBytes = IndirectStorage::NodeSize;
constexpr size_t HeaderBytes = sizeof(BucketTree::NodeHeader);

std::shared_ptr<NodeFile> MakeRoot(s32 count, s64 end) {
    auto root = std::make_shared<NodeFile>(std::vector<u8>(NodeBytes));
    const BucketTree::NodeHeader header{0, count, end};
    root->WriteObject(header);
    return root;
}

TEST_CASE("Bucket tree reads only used root offsets, including on cache refresh", "[core][file_sys]") {
    constexpr size_t entry_size = 24;
    constexpr s32 per_set = (NodeBytes - HeaderBytes) / entry_size;
    constexpr s32 capacity = (NodeBytes - HeaderBytes) / sizeof(s64);
    for (s32 sets : {1, 93, 520, capacity, capacity + 1}) {
        CAPTURE(sets);
        const bool two_levels = sets > capacity;
        auto root = MakeRoot(two_levels ? 1 : sets, sets);
        const size_t used = HeaderBytes + (two_levels ? capacity : sets) * sizeof(s64);
        // For a two-level tree, the root starts with child offsets, followed by
        // the offsets for sets that are still stored directly in the root.
        if (two_levels) {
            const s64 first_child = capacity - 1;
            root->WriteObject(first_child, HeaderBytes);
        }
        for (s32 i = 0; i < (two_levels ? capacity - 1 : sets); ++i) {
            const size_t index = static_cast<size_t>(i) + (two_levels ? 1 : 0);
            root->WriteObject(static_cast<s64>(i), HeaderBytes + index * sizeof(s64));
        }
        BucketTree tree;
        REQUIRE(R_SUCCEEDED(tree.Initialize(root, std::make_shared<VectorVfsFile>(), NodeBytes,
                                            entry_size, (sets - 1) * per_set + 1)));
        CHECK(root->end == used);
        root->end = 0;
        REQUIRE(R_SUCCEEDED(tree.InvalidateCache()));
        BucketTree::Offsets offsets{};
        REQUIRE(R_SUCCEEDED(tree.GetOffsets(&offsets)));
        CHECK(root->end == used);
        CHECK(offsets.start_offset == 0);
        CHECK(offsets.end_offset == sets);
    }
}

TEST_CASE("Bucket tree rejects a missing required offset and an excessive count", "[core][file_sys]") {
    auto root = MakeRoot(2, 128);
    root->WriteObject(s64{64}, HeaderBytes + sizeof(s64));
    auto entries = std::make_shared<VectorVfsFile>();
    BucketTree tree;
    constexpr size_t entry_size = 24;
    constexpr s32 two_sets = (NodeBytes - HeaderBytes) / entry_size + 1;
    SECTION("initial load") {
        root->Resize(HeaderBytes + sizeof(s64));
        CHECK(R_FAILED(tree.Initialize(root, entries, NodeBytes, entry_size, two_sets)));
    }
    SECTION("refresh cannot reuse missing offsets from an old root") {
        REQUIRE(R_SUCCEEDED(tree.Initialize(root, entries, NodeBytes, entry_size, two_sets)));
        REQUIRE(R_SUCCEEDED(tree.InvalidateCache()));
        root->Resize(HeaderBytes + sizeof(s64));
        BucketTree::Offsets offsets{};
        CHECK(R_FAILED(tree.GetOffsets(&offsets)));
        root->Resize(NodeBytes);
        root->WriteObject(s64{64}, HeaderBytes + sizeof(s64));
        REQUIRE(R_SUCCEEDED(tree.GetOffsets(&offsets)));
        CHECK(offsets.end_offset == 128);
    }
    SECTION("more offsets than sets") {
        CHECK(R_FAILED(tree.Initialize(root, entries, NodeBytes, entry_size, 1)));
    }
}

TEST_CASE("Indirect storage reports failure when a required segment cannot be read", "[core][file_sys]") {
    auto entries = std::make_shared<VectorVfsFile>(std::vector<u8>(NodeBytes));
    entries->WriteObject(BucketTree::NodeHeader{0, 2, 8});
    IndirectStorage::Entry patch{};
    patch.storage_index = 1;
    entries->WriteObject(patch, HeaderBytes);
    IndirectStorage::Entry original{};
    original.SetVirtualOffset(4);
    entries->WriteObject(original, HeaderBytes + sizeof(patch));

    IndirectStorage storage;
    REQUIRE(R_SUCCEEDED(storage.Initialize(MakeRoot(1, 8), entries, 2)));
    auto base = std::make_shared<VectorVfsFile>(std::vector<u8>(4, 7));
    storage.SetStorage(0, base);
    storage.SetStorage(1, std::make_shared<VectorVfsFile>(std::vector<u8>(4, 2)));
    std::array<u8, 8> data{};

    SECTION("all backing data present") {
        REQUIRE(storage.Read(data.data(), data.size(), 0) == data.size());
        CHECK((data == std::array<u8, 8>{2, 2, 2, 2, 7, 7, 7, 7}));
        CHECK(storage.Read(data.data(), 1, 8) == 0);
    }
    SECTION("missing original does not affect a patch-only request") {
        storage.SetStorage(0, std::make_shared<VectorVfsFile>());
        REQUIRE(storage.Read(data.data(), 4, 0) == 4);
        CHECK(storage.Read(data.data(), data.size(), 0) == 0);
        CHECK(storage.Read(data.data(), 4, 4) == 0);
    }
    SECTION("short backing read despite advertised size") {
        storage.SetStorage(0, base, 0, 4);
        base->Resize(2);
        CHECK(storage.Read(data.data(), 4, 4) == 0);
    }
}
} // namespace
