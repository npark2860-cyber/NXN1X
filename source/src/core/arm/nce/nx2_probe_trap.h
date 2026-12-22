// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// The trap side of nx2_probe.h (Windows NCE only; included by arm_nce_windows.cpp after
// <windows.h>). Guest addresses are host addresses under NCE; every read is checked with
// VirtualQuery first so a bad pointer is skipped instead of faulting in the host.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "core/arm/nce/guest_context.h"
#include "core/arm/nce/nx2_probe.h"

namespace Core::NCE::Nx2Probe {

struct Record {
    u64 t_us{};
    u64 obj{};  // Free: the object; Event: the slot's buffer then; Alloc: the new buffer
    u64 slot{}; // Free: the heap; Event/Alloc: the slot
    u64 aux{};  // Free: [obj+0xC0]; Event: the handler's this; Alloc: the slot's old buffer
    std::array<u32, 4> frames{}; // module-relative return addresses (lr, then the x29 chain)
    u32 tid{};
    Site kind{};
    u8 event{};
    u8 index{};
    u8 active{};
};

struct TrapState {
    std::mutex mutex;
    std::vector<Record> ring; // 1 << 16 records (~3.5 MiB), allocated at the first record: only when NXN1X_NX2_PROBE put trap sites in
    u64 next{};
    std::unordered_set<u64> buffers; // every buffer stored at the Alloc site
    u32 reports{};
    u32 alloc_logs{};
    bool dumped{};
    std::array<u64, 256> event_counts{};
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
inline TrapState g_trap{};

[[nodiscard]] inline bool Readable(u64 address, size_t size) {
    MEMORY_BASIC_INFORMATION info{};
    if (address == 0 ||
        VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)) == 0 ||
        info.State != MEM_COMMIT || (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 ||
        info.Protect == 0) {
        return false;
    }
    const u64 end = reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize;
    return address + size <= end;
}

template <typename T>
[[nodiscard]] inline T ReadOr(u64 address, T fallback) {
    if (!Readable(address, sizeof(T))) {
        return fallback;
    }
    T value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(T));
    return value;
}

[[nodiscard]] inline std::string Describe(const Record& r) {
    const char* const kind = r.kind == Site::Free    ? "free"
                             : r.kind == Site::Event ? "event"
                                                     : "alloc";
    std::string frames;
    for (const u32 f : r.frames) {
        frames += f == 0xffffffffU ? " -" : fmt::format(" {:x}", f);
    }
    return fmt::format("t={}.{:06}s tid={} {} ev={} idx={} active={:#x} obj={:#x} slot={:#x} "
                       "aux={:#x} frames(main+):{}",
                       r.t_us / 1000000, r.t_us % 1000000, r.tid, kind, r.event, r.index,
                       r.active, r.obj, r.slot, r.aux, frames);
}

inline void Report(const Record& now) {
    auto& s = g_trap;
    LOG_WARNING(Core_ARM, "NX2PROBE double free #{}: {} (buffer from the alloc site: {})",
                s.reports, Describe(now), s.buffers.contains(now.obj));
    // Every earlier record of this object, then every event of the slots it was stored in.
    std::vector<const Record*> mine;
    std::unordered_set<u64> slots;
    const u64 count = std::min<u64>(s.next, s.ring.size());
    for (u64 i = 0; i < count; ++i) {
        const Record& r = s.ring[(s.next - count + i) % s.ring.size()];
        if (r.obj == now.obj) {
            mine.push_back(&r);
            if (r.kind != Site::Free) {
                slots.insert(r.slot);
            }
        }
    }
    const size_t first = mine.size() > 24 ? mine.size() - 24 : 0;
    for (size_t i = first; i < mine.size(); ++i) {
        LOG_WARNING(Core_ARM, "NX2PROBE   same object: {}", Describe(*mine[i]));
    }
    std::vector<const Record*> events;
    for (u64 i = 0; i < count; ++i) {
        const Record& r = s.ring[(s.next - count + i) % s.ring.size()];
        if (r.kind != Site::Free && slots.contains(r.slot) && r.obj != now.obj) {
            events.push_back(&r);
        }
    }
    const size_t first_event = events.size() > 40 ? events.size() - 40 : 0;
    for (size_t i = first_event; i < events.size(); ++i) {
        LOG_WARNING(Core_ARM, "NX2PROBE   same slot: {}", Describe(*events[i]));
    }
}

// At the first guest fault NCE emulates (a null read in this bug): the records just before it,
// with their threads, and how often each slot event has been seen.
inline void DumpRecent(u64 thread_id, u64 pc) {
    auto& s = g_trap;
    std::scoped_lock lock{s.mutex};
    if (s.dumped) {
        return;
    }
    s.dumped = true;
    const u64 base = g_state.module_base;
    LOG_WARNING(Core_ARM, "NX2PROBE first emulated fault: tid={} pc={:#x} (main+{:#x}), {} records",
                thread_id, pc, pc - base, s.next);
    std::string counts;
    for (size_t i = 0; i < s.event_counts.size(); ++i) {
        if (s.event_counts[i] != 0) {
            counts += fmt::format(" ev{}={}", i, s.event_counts[i]);
        }
    }
    LOG_WARNING(Core_ARM, "NX2PROBE   events so far:{}", counts);
    const u64 count = std::min<u64>(s.next, 64);
    for (u64 i = 0; i < count; ++i) {
        LOG_WARNING(Core_ARM, "NX2PROBE   recent: {}",
                    Describe(s.ring[(s.next - count + i) % s.ring.size()]));
    }
}

#if NXN1X_DIAGNOSTICS
// gxqueue (nx2_probe.h): the queue families Galaxy's Vulkan driver returned, as the game stored them.
inline void OnGalaxyQueueTrap(const GuestContext& guest, u64 thread_id) {
    static std::atomic<u32> logs{0};
    constexpr u32 MaxLogs = 4;
    constexpr u64 CountOffset = 1360;
    constexpr u64 FamiliesOffset = 1364;
    constexpr u64 FamilySize = 24;
    constexpr u32 MaxFamilies = 16;
    if (logs.fetch_add(1, std::memory_order_relaxed) >= MaxLogs) {
        return;
    }
    const u64 obj = guest.cpu_registers[19];
    const u32 count = ReadOr<u32>(obj + CountOffset, 0xffffffffU);
    LOG_ERROR(Core_ARM, "NX2PROBE gxqueue: tid={} obj={:#x} queue families={}", thread_id, obj, count);
    for (u32 i = 0; i < std::min(count, MaxFamilies); ++i) {
        const u64 f = obj + FamiliesOffset + i * FamilySize;
        LOG_ERROR(Core_ARM, "NX2PROBE gxqueue:   family {}: flags={:#x} queueCount={} timestampValidBits={} granularity={}x{}x{}", i,
                  ReadOr<u32>(f, 0xffffffffU), ReadOr<u32>(f + 4, 0xffffffffU), ReadOr<u32>(f + 8, 0xffffffffU),
                  ReadOr<u32>(f + 12, 0xffffffffU), ReadOr<u32>(f + 16, 0xffffffffU), ReadOr<u32>(f + 20, 0xffffffffU));
    }
}

// gxpipe (nx2_probe.h): running totals of pipeline creation calls (and their createInfoCount, x2) and of pipeline-cache
// reads in Galaxy's driver, logged at most every 5 s from the trapping thread.
inline void OnGalaxyPipeTrap(const GuestContext& guest, u64 thread_id) {
    static std::atomic<u64> graphics_calls{0};
    static std::atomic<u64> graphics_pipelines{0};
    static std::atomic<u64> compute_calls{0};
    static std::atomic<u64> compute_pipelines{0};
    static std::atomic<u64> cache_reads{0};
    static std::atomic<s64> next_log_ns{0};
    constexpr s64 IntervalNs = 5'000'000'000;
    const u64 count = guest.cpu_registers[2];
    if (guest.pc == g_state.galaxy_graphics_pipelines_pc) {
        graphics_calls.fetch_add(1, std::memory_order_relaxed);
        graphics_pipelines.fetch_add(count, std::memory_order_relaxed);
    } else if (guest.pc == g_state.galaxy_compute_pipelines_pc) {
        compute_calls.fetch_add(1, std::memory_order_relaxed);
        compute_pipelines.fetch_add(count, std::memory_order_relaxed);
    } else {
        cache_reads.fetch_add(1, std::memory_order_relaxed);
        LOG_ERROR(Core_ARM, "NX2PROBE gxpipe: tid={} vkGetPipelineCacheData cache={:#x} size_ptr={:#x} data={:#x}",
                  thread_id, guest.cpu_registers[1], guest.cpu_registers[2], guest.cpu_registers[3]);
    }
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    s64 due = next_log_ns.load(std::memory_order_relaxed);
    if (now_ns < due || !next_log_ns.compare_exchange_strong(due, now_ns + IntervalNs)) {
        return;
    }
    LOG_ERROR(Core_ARM, "NX2PROBE gxpipe: graphics calls={} pipelines={}, compute calls={} pipelines={}, cache reads={}",
              graphics_calls.load(), graphics_pipelines.load(), compute_calls.load(), compute_pipelines.load(),
              cache_reads.load());
}

// gxdev (nx2_probe.h): the device object's method 112 call in Galaxy's Vulkan driver, its arguments and its failure code.
inline void OnGalaxyDevTrap(const GuestContext& guest, u64 thread_id) {
    static std::atomic<u32> logs{0};
    constexpr u32 MaxLogs = 16;
    if (logs.fetch_add(1, std::memory_order_relaxed) >= MaxLogs) {
        return;
    }
    const auto& x = guest.cpu_registers;
    const auto dump = [](const char* name, u64 base, u64 size) {
        constexpr u64 RowSize = 0x20;
        for (u64 row = 0; row < size; row += RowSize) {
            std::string words;
            for (u64 offset = row; offset < row + RowSize; offset += sizeof(u32)) {
                words += fmt::format(" {:08x}", ReadOr<u32>(base + offset, 0xffffffffU));
            }
            LOG_ERROR(Core_ARM, "NX2PROBE gxdev {}+{:03x}:{}", name, row, words);
        }
    };
    if (guest.pc == g_state.galaxy_mode_build_pc) {
        const u64 device = x[0];
        const u64 versions = ReadOr<u64>(device + 88, 0);
        LOG_ERROR(Core_ARM, "NX2PROBE gxdev mode builder: tid={} device={:#x} [+56]={} [[+88]+16]={} compute_flags={:#x} "
                  "graphics_flags={:#x}", thread_id, device, ReadOr<u32>(device + 56, 0xffffffffU),
                  ReadOr<u32>(versions + 16, 0xffffffffU), ReadOr<u32>(device + 104, 0xffffffffU),
                  ReadOr<u32>(device + 108, 0xffffffffU));
        dump("device", device, 0x100);
        dump("device[+88]", versions, 0x40);
        return;
    }
    if (guest.pc == g_state.galaxy_modes_pc) {
        // x22: the device info. Its first 0x100 bytes map our characteristics onto it; then both mode lists.
        const u64 info = x[22];
        constexpr u64 DumpSize = 0x100;
        constexpr u64 RowSize = 0x20;
        LOG_ERROR(Core_ARM, "NX2PROBE gxdev modes: tid={} info={:#x} requested compute={} graphics={} flags={:#x}", thread_id, info,
                  x[21], x[24], x[23]);
        for (u64 row = 0; row < DumpSize; row += RowSize) {
            std::string words;
            for (u64 offset = row; offset < row + RowSize; offset += sizeof(u32)) {
                words += fmt::format(" {:08x}", ReadOr<u32>(info + offset, 0xffffffffU));
            }
            LOG_ERROR(Core_ARM, "NX2PROBE gxdev info+{:03x}:{}", row, words);
        }
        constexpr u64 MaxModes = 8;
        for (const auto [name, list_offset] : {std::pair{"graphics", u64{120}}, std::pair{"compute", u64{136}}}) {
            const u64 list = ReadOr<u64>(info + list_offset, ~0ULL);
            const u64 count = ReadOr<u64>(info + list_offset + 8, ~0ULL);
            std::string modes;
            for (u64 i = 0; i < std::min(count, MaxModes); ++i) {
                modes += fmt::format(" {:#x}", ReadOr<u32>(list + i * sizeof(u32), 0xffffffffU));
            }
            LOG_ERROR(Core_ARM, "NX2PROBE gxdev {} modes: list={:#x} count={} values:{}", name, list, count, modes);
        }
        return;
    }
    if (guest.pc == g_state.galaxy_ctrl_fail_pc) {
        constexpr u64 ArgsSize = 32;
        std::string args;
        for (u64 offset = 0; offset < ArgsSize; offset += sizeof(u32)) {
            args += fmt::format(" {:08x}", ReadOr<u32>(guest.sp + offset, 0xffffffffU));
        }
        // x21: the channel index, x22/x23: the per-channel tables the handle came from.
        LOG_ERROR(Core_ARM, "NX2PROBE gxdev control 0x20801210 failed: tid={} result={:#x} channel_index={} args:{}", thread_id,
                  static_cast<u32>(x[0]), x[21], args);
        return;
    }
    if (guest.pc == g_state.galaxy_dev_args_pc) {
        // x7 is set by the trapped instruction (sub x7, x9, #97); x9 is its source.
        LOG_ERROR(Core_ARM, "NX2PROBE gxdev call: tid={} x0={:#x} w1={:#x} w2={:#x} w3={:#x} w4={:#x} w5={:#x} x6={:#x} x7={:#x} "
                  "target={:#x} this_vtable={:#x}", thread_id, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[9] - 97, x[8],
                  ReadOr<u64>(x[0], ~0ULL));
        return;
    }
    // About 55 checks branch to this label; lr (the last call's return) and x8/x9 (the last compared values) name the one taken.
    LOG_ERROR(Core_ARM, "NX2PROBE gxdev failed: tid={} result={:#x} device={:#x}", thread_id, static_cast<u32>(x[0]), x[19]);
    std::string regs;
    for (size_t i = 0; i < 31; ++i) {
        regs += fmt::format(" x{}={:#x}", i, x[i]);
    }
    LOG_ERROR(Core_ARM, "NX2PROBE gxdev failed regs:{} sp={:#x}", regs, guest.sp);
}
#endif

inline void OnTrap(const GuestContext& guest, u64 thread_id) {
#if NXN1X_DIAGNOSTICS
    if (g_state.galaxy_queue_pc != 0) {
        if (guest.pc == g_state.galaxy_queue_pc) {
            OnGalaxyQueueTrap(guest, thread_id);
        }
        if (guest.pc == g_state.galaxy_dev_args_pc || guest.pc == g_state.galaxy_dev_fail_pc ||
            guest.pc == g_state.galaxy_ctrl_fail_pc || guest.pc == g_state.galaxy_modes_pc ||
            guest.pc == g_state.galaxy_mode_build_pc) {
            OnGalaxyDevTrap(guest, thread_id);
        }
        if (guest.pc == g_state.galaxy_graphics_pipelines_pc || guest.pc == g_state.galaxy_compute_pipelines_pc ||
            guest.pc == g_state.galaxy_cache_data_pc) {
            OnGalaxyPipeTrap(guest, thread_id);
        }
        return;
    }
#endif
    const u64 base = g_state.module_base;
    Site kind = Site::None;
    for (const auto& def : MkwSites) {
        if (guest.pc == base + def.offset) {
            kind = def.site;
        }
    }
    if (kind == Site::None) {
        return;
    }
    constexpr u64 AddressMask = (1ULL << 40) - 1; // drops the PAC bits of a signed lr
    const auto relative = [base](u64 address) {
        address &= AddressMask;
        return address >= base && address - base < 0x10000000 ? static_cast<u32>(address - base)
                                                               : 0xffffffffU;
    };
    const auto& x = guest.cpu_registers;
    Record r{};
    r.kind = kind;
    r.tid = static_cast<u32>(thread_id);
    r.frames.fill(0xffffffffU);
    r.frames[0] = relative(x[30]);
    u64 fp = x[29];
    for (size_t i = 1; i < r.frames.size() && Readable(fp, 16); ++i) {
        r.frames[i] = relative(ReadOr<u64>(fp + 8, 0));
        fp = ReadOr<u64>(fp, 0);
    }
    switch (kind) {
    case Site::Free:
        r.obj = x[1];
        r.slot = x[0];
        r.aux = ReadOr<u64>(x[1] + 0xC0, ~0ULL);
        break;
    case Site::Event: {
        r.event = static_cast<u8>(x[1]);
        r.index = ReadOr<u8>(x[4] + 8, 0xff);
        r.slot = x[0] + 400 + (r.index < 4 ? u64{r.index} * 496 : 0);
        r.obj = ReadOr<u64>(r.slot + 152, ~0ULL);
        r.active = ReadOr<u8>(r.slot + 492, 0xff);
        r.aux = x[0];
        break;
    }
    case Site::Alloc:
        r.obj = x[0];
        r.slot = x[21];
        r.aux = ReadOr<u64>(x[21] + 152, ~0ULL);
        break;
    case Site::None:
        return;
    }

    auto& s = g_trap;
    std::scoped_lock lock{s.mutex};
    r.t_us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - s.start)
                                  .count());
    if (kind == Site::Event) {
        ++s.event_counts[r.event];
    }
    if (kind == Site::Alloc) {
        s.buffers.insert(r.obj);
        if (s.alloc_logs < 16) {
            ++s.alloc_logs;
            LOG_WARNING(Core_ARM, "NX2PROBE {}", Describe(r));
        }
    }
    // Frees are recorded only for alloc-site buffers (the heap frees far more); a free that finds
    // the block pointer already 0 is reported whatever the object.
    if (kind != Site::Free || s.buffers.contains(r.obj)) {
        if (s.ring.empty()) s.ring.resize(1U << 16);
        s.ring[s.next % s.ring.size()] = r;
        ++s.next;
    }
    if (kind == Site::Free && r.aux == 0 && s.reports < 4) {
        ++s.reports;
        Report(r);
    }
}

} // namespace Core::NCE::Nx2Probe
