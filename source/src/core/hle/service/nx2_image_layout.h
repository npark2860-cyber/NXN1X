// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <span>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/framebuffer_config.h"

namespace Service {

// Pixel format IDs in InterModuleUserImagePreference word 6.
enum class Nx2NativeImageFormat : u32 {
    Rgba8 = 1,
    Rgb10A2 = 4,
    Rgba16Float = 5,
};

// The colour space of a presented native image. FP16 is linear scRGB by its format. RGB10A2 holds
// PQ BT.2020 only while the game was told the display is HDR: Fire Emblem: Fortune's Weave
// presents SDR in RGB10A2.
inline Tegra::ColorSpace Nx2NativeImageColorSpace(Nx2NativeImageFormat format, bool told_hdr) {
    switch (format) {
    case Nx2NativeImageFormat::Rgba16Float:
        return Tegra::ColorSpace::RGB709_Linear;
    case Nx2NativeImageFormat::Rgb10A2:
        return told_hdr ? Tegra::ColorSpace::RGB2020_PQ : Tegra::ColorSpace::RGB709;
    default:
        return Tegra::ColorSpace::RGB709;
    }
}

struct Nx2ImageLayout {
    u32 width;
    u32 height;
    u64 pitch;
    u32 block_height_log2;
    u64 size;
    u64 alignment;
};

inline Nx2ImageLayout Nx2CalculateImageLayout(const u32* preference) {
    Nx2ImageLayout layout{};
    layout.width = (preference[2] & 0xFFFF) + 1;
    layout.height = (preference[2] >> 16) + 1;
    const u64 pitch_gobs = preference[5];
    const u32 block_height_log2 = preference[4];
    const u32 bytes_per_pixel =
        static_cast<Nx2NativeImageFormat>(preference[6]) == Nx2NativeImageFormat::Rgba16Float ? 8 : 4;
    if (block_height_log2 <= 8 && pitch_gobs >= (u64{layout.width} * bytes_per_pixel + 63) / 64 &&
        pitch_gobs <= 4096) {
        layout.pitch = pitch_gobs * 64;
        layout.block_height_log2 = block_height_log2;
    } else {
        layout.pitch = Common::AlignUp(u64{layout.width} * bytes_per_pixel, 64);
        layout.block_height_log2 = 7;
    }
    const u64 block_rows = u64{1} << layout.block_height_log2;
    layout.size = layout.pitch * Common::AlignUp(u64{layout.height}, block_rows);
    layout.alignment = std::max<u64>(64 * block_rows, 0x1000);
    return layout;
}

using Nx2CpuImageDescriptor = std::array<u32, 32>;

// VI 361 takes a pool and a separate slot. BlankUserImage clears the byte range at +8/+12.
// Read/WriteUserImageRgba use the block grid and the block dimensions (in pixels) at +16.
inline std::optional<Nx2CpuImageDescriptor> Nx2MakeViCpuImageDescriptor(
    std::span<const u32, 16> preference, u32 count, u32 index, u64 capacity) {
    // vi2::MakeBufferPreference and vi2::sdk::MakeBufferPreference for SDR RGBA8.
    if (index >= count || (preference[1] != 1 && preference[1] != 2) || preference[6] != 0) {
        return std::nullopt;
    }

    const auto layout = Nx2CalculateImageLayout(preference.data());
    constexpr u32 GobBytesPerRow = 64;
    constexpr u32 BlockWidth = GobBytesPerRow / 4;
    const u32 block_height = 1U << layout.block_height_log2;
    const u64 columns = layout.pitch / GobBytesPerRow;
    const u64 rows = layout.size / (layout.pitch * block_height);
    // A GOB is eight rows high. The SDK addresses blocks with a 16-bit linear index.
    if (block_height < 8 || columns * rows > (1ULL << 16) ||
        layout.size > std::numeric_limits<u32>::max() || layout.size > capacity / count) {
        return std::nullopt;
    }
    const u64 offset = layout.size * index;
    if (offset > std::numeric_limits<u32>::max()) {
        return std::nullopt;
    }

    Nx2CpuImageDescriptor words{};
    words[0] = 11; // Block-linear RGBA8
    words[2] = static_cast<u32>(offset);
    words[3] = static_cast<u32>(layout.size);
    words[4] = static_cast<u32>(columns | (rows << 16));
    words[5] = BlockWidth | (block_height << 16);
    return words;
}

inline Nx2ImageLayout Nx2CalculateNativeImageRequirements(std::span<const u32, 16> preference,
                                                         u32 count) {
    auto layout = Nx2CalculateImageLayout(preference.data());
    if (count != 1 || preference[0] != 0 || preference[1] != 2 || preference[3] != 0 ||
        preference[4] < 3 || preference[4] > 8 || preference[6] != 1 || preference[7] != 1 ||
        layout.pitch != u64{preference[5]} * 64 ||
        std::any_of(preference.begin() + 8, preference.end(), [](u32 value) { return value != 0; })) {
        return layout;
    }
    layout.alignment = 0x1000;
    return layout;
}

}
