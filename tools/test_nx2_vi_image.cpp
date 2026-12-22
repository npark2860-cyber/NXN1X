// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cassert>
#include <limits>

#include "core/hle/service/nx2_image_layout.h"

int main() {
    using Service::Nx2MakeViCpuImageDescriptor;
    using Preference = std::array<u32, 16>;
    static_assert(sizeof(Service::Nx2CpuImageDescriptor) == 128);

    // vi2::sdk::MakeBufferPreference, 1920x1080, two buffers in the same allocation.
    constexpr Preference vi{0, 2, 0x0437077f, 1};
    constexpr u64 capacity = 0x10e0000;
    const auto first = Nx2MakeViCpuImageDescriptor(vi, 2, 0, capacity);
    const auto second = Nx2MakeViCpuImageDescriptor(vi, 2, 1, capacity);
    assert(first && second);
    constexpr Service::Nx2CpuImageDescriptor expected{11, 0, 0, 0x870000, 0x90078, 0x800010};
    assert(*first == expected);
    auto next = expected;
    next[2] = expected[3];
    assert(*second == next);
    assert((*second)[2] + (*second)[3] == capacity);

    // Non-integral edge blocks, and a row pitch wider than the visible pixels.
    constexpr Preference padded{0, 1, (8U << 16) | 16U, 0, 3, 3};
    const auto image = Nx2MakeViCpuImageDescriptor(padded, 3, 2, 3 * 3072);
    assert(image);
    assert((*image)[2] == 6144 && (*image)[3] == 3072);
    assert((*image)[4] == (2U << 16 | 3U) && (*image)[5] == (8U << 16 | 16U));

    assert(!Nx2MakeViCpuImageDescriptor(vi, 0, 0, capacity));
    assert(!Nx2MakeViCpuImageDescriptor(vi, 2, 2, capacity));
    assert(!Nx2MakeViCpuImageDescriptor(vi, 2, 0, capacity - 1));
    assert(!Nx2MakeViCpuImageDescriptor(vi, 2, 1, 0));
    constexpr auto large = std::numeric_limits<u64>::max();
    assert(!Nx2MakeViCpuImageDescriptor(vi, 1024, 1023, large));
    assert(!Nx2MakeViCpuImageDescriptor(Preference{0, 2, 0xffffffff}, 1, 0, large));
    assert(!Nx2MakeViCpuImageDescriptor(Preference{0, 1, 0, 0, 2, 1}, 1, 0, large));
    assert(!Nx2MakeViCpuImageDescriptor(Preference{0, 17, 0x0437077f}, 1, 0, large));
    assert(!Nx2MakeViCpuImageDescriptor(Preference{0, 2, 0, 0, 0, 0, 5}, 1, 0, large));
}
