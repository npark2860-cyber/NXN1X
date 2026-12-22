// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/arm/nce/windows_x18_fallback_runner.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <limits>
#include <optional>

#if NXN1X_DIAGNOSTICS
#include <array>
#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#endif

#include "core/arm/dynarmic/arm_dynarmic_64.h"
#include "core/arm/dynarmic/dynarmic_exclusive_monitor.h"
#include "core/arm/nce/arm_nce.h"
#include "core/arm/nce/guest_context.h"
#include "core/arm/nce/windows_x18_fallback_trap.h"
#include "core/arm/nce/windows_nce_r2a_trace.h"
#include "core/arm/nce/windows_nce_stats.h"
#include "core/arm/nce/x18_host_fpcr.h"
#include "core/core.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"

namespace Core::NCE {

// nceresume R8 (arm_nce_windows.cpp): before the direct helper's guest return republishes windows_guest_stack_* (patcher.cpp, D2 handoff), they are
// refreshed for the guest SP the helper returns to (a fiber switch since the entry left them those of the entry stack). Host stack, host code
void WindowsNceRefreshGuestStackBounds(GuestContext& guest) noexcept;

#if NXN1X_DIAGNOSTICS
// x18trace (diagnostic builds only, log only, NXN1X_X18_TRACE=1): Galaxy 0400FD8022DAA000 dies 22 ms after the BRK fallback runs an x18 switch jump
// (sdk adr x18 / add x18 / br x18), calling a function pointer into data. The direct steps of this thread are kept in a small ring (no
// logging on that path); each BRK step logs (at Error level, which flushes the file before a crash) its own x18 before/after and the ring, so one run shows which step left x18 wrong.
namespace {
struct X18TraceStep {
    u64 pc, instruction, x18_before, x18_after, pc_after;
};
constexpr std::size_t X18TraceRingSize = 8;
constexpr u32 X18TraceMaxLogs = 64;
thread_local std::array<X18TraceStep, X18TraceRingSize> t_x18trace_ring{};
thread_local std::size_t t_x18trace_next = 0;
std::atomic<u32> g_x18trace_logs{0};

bool X18TraceOn() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("NXN1X_X18_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void X18TraceLogDispatch(const X18TraceStep& s, const GuestContext& guest) {
    const u32 n = g_x18trace_logs.fetch_add(1, std::memory_order_relaxed);
    if (n >= X18TraceMaxLogs) {
        return;
    }
    LOG_ERROR(Core_ARM, "x18trace brk #{}: pc {:#x} insn {:08x} x18 {:#x} -> {:#x} pc -> {:#x} | x0 {:#x} x8 {:#x} x17 {:#x} lr {:#x} sp {:#x}",
                n, s.pc, s.instruction, s.x18_before, s.x18_after, s.pc_after, guest.cpu_registers[0], guest.cpu_registers[8],
                guest.cpu_registers[17], guest.cpu_registers[30], guest.sp);
    for (std::size_t k = 0; k < X18TraceRingSize; ++k) {
        const auto& d = t_x18trace_ring[(t_x18trace_next + k) % X18TraceRingSize];
        if (d.pc == 0) {
            continue;
        }
        LOG_ERROR(Core_ARM, "x18trace brk #{}   earlier direct: pc {:#x} insn {:08x} x18 {:#x} -> {:#x} pc -> {:#x}", n, d.pc,
                    d.instruction, d.x18_before, d.x18_after, d.pc_after);
    }
    t_x18trace_ring = {};
}

// Every guest instruction that uses x18 and runs here (trapped or direct), by site (Galaxy 12-11: BR X18 jump tables trapped 3242 times
// at main+0x4b8a0 in the 20 ms before the device loss). For a BR X18 the target must equal x18: a mismatch is a wrong jump. Also the
// distinct targets of each site, and the farthest from it (a switch table lands within a few KiB).
constexpr std::size_t X18SiteSlots = 4096;
constexpr std::size_t X18Targets = 8;
constexpr std::size_t X18SitesShown = 24;
struct X18Site {
    u64 pc{};
    u32 instruction{};
    u64 trapped{};
    u64 direct{};
    u64 br_mismatch{};
    u64 far_targets{};
    u64 max_distance{};
    std::array<std::pair<u64, u64>, X18Targets> targets{};   // target, count
    u64 other_targets{};
};
std::mutex g_x18_site_mutex;
std::array<X18Site, X18SiteSlots> g_x18_sites{};
u64 g_x18_untracked{};
constexpr u64 X18FarTarget = 0x10000;

bool IsBrX18(u32 instruction) noexcept {
    return instruction == 0xD61F0240U;
}

void NoteX18Site(u64 pc, u32 instruction, bool trapped, u64 x18_before, u64 pc_after) noexcept {
    std::scoped_lock lock{g_x18_site_mutex};
    X18Site* site = nullptr;
    for (std::size_t probe = 0; probe < X18SiteSlots; ++probe) {
        X18Site& s = g_x18_sites[((pc >> 2) + probe) % X18SiteSlots];
        if (s.pc == pc || s.pc == 0) {
            site = &s;
            break;
        }
    }
    if (site == nullptr) {
        ++g_x18_untracked;
        return;
    }
    site->pc = pc;
    site->instruction = instruction;
    ++(trapped ? site->trapped : site->direct);
    if (!IsBrX18(instruction)) {
        return;
    }
    if (pc_after != x18_before) {
        ++site->br_mismatch;
    }
    const u64 distance = pc_after > pc ? pc_after - pc : pc - pc_after;
    site->max_distance = (std::max)(site->max_distance, distance);
    if (distance >= X18FarTarget) {
        ++site->far_targets;
    }
    for (auto& [target, count] : site->targets) {
        if (target == pc_after || count == 0) {
            target = pc_after;
            ++count;
            return;
        }
    }
    ++site->other_targets;
}
} // Anonymous namespace

void LogX18Sites() noexcept {
    std::scoped_lock lock{g_x18_site_mutex};
    std::vector<std::pair<u64, std::size_t>> used;
    u64 mismatches = 0;
    u64 far_total = 0;
    for (std::size_t i = 0; i < X18SiteSlots; ++i) {
        const X18Site& s = g_x18_sites[i];
        if (s.pc != 0) {
            used.emplace_back(s.trapped + s.direct, i);
            mismatches += s.br_mismatch;
            far_total += s.far_targets;
        }
    }
    std::sort(used.begin(), used.end(), std::greater<>{});
    LOG_INFO(Render_Vulkan, "X18_SITES sites={} untracked={} br_mismatch={} br_far={} (all executions, top {} below)", used.size(),
             g_x18_untracked, mismatches, far_total, X18SitesShown);
    for (std::size_t k = 0; k < used.size() && k < X18SitesShown; ++k) {
        const X18Site& s = g_x18_sites[used[k].second];
        std::string targets;
        for (const auto& [target, count] : s.targets) {
            if (count != 0) {
                targets += fmt::format(" {:+#x}x{}", static_cast<s64>(target - s.pc), count);
            }
        }
        LOG_INFO(Render_Vulkan, "X18_SITES   pc {:#x} insn {:08x} trapped {} direct {} br_mismatch {} far {} max_distance {:#x} targets:{}{}", s.pc,
                 s.instruction, s.trapped, s.direct, s.br_mismatch, s.far_targets, s.max_distance, targets,
                 s.other_targets != 0 ? fmt::format(" +{} other", s.other_targets) : std::string{});
    }
}
#endif

WindowsX18FallbackRunner::WindowsX18FallbackRunner(System& system, bool uses_wall_clock,
                                                   Kernel::KProcess* process,
                                                   std::size_t core_index)
    : m_exclusive_monitor{std::make_unique<DynarmicExclusiveMonitor>(
          process->GetMemory(), Core::Hardware::NUM_CPU_CORES)},
      m_backend{std::make_unique<ArmDynarmic64>(system, uses_wall_clock, process,
                                                *m_exclusive_monitor, core_index, true)} {
    m_backend->SetNceFallbackMode();
}

WindowsX18FallbackRunner::~WindowsX18FallbackRunner() = default;

WindowsX18FallbackDispatchResult WindowsX18FallbackRunner::Dispatch(
    u64 transition_result, Kernel::KThread* thread, GuestContext& guest,
    const X18FallbackMetadata& metadata, u64 private_stack_base,
    u64 private_stack_size) {
    WindowsX18FallbackDispatchResult result{};

    if (transition_result != WindowsX18FallbackTrap::ReturnMarker) {
        return result;
    }

    result.handled = true;
    const auto instruction = WindowsX18FallbackTrap::FindOriginalInstruction(guest.pc, metadata);
    if (!instruction) {
        return result;
    }

    result.metadata_found = true;

    if (private_stack_base != 0 && private_stack_size != 0) {
        m_backend->SetPrivateMemoryView(private_stack_base, private_stack_size);
    } else {
        m_backend->ClearPrivateMemoryView();
    }

#if NXN1X_DIAGNOSTICS
    X18TraceStep trace{guest.pc, *instruction, guest.cpu_registers[18], 0, 0};   // x18trace
#endif
    result.step = X18Fallback::Step(*m_backend, thread, guest, *instruction);
    m_backend->ClearPrivateMemoryView();
#if NXN1X_DIAGNOSTICS
    NoteX18Site(trace.pc, *instruction, true, trace.x18_before, guest.pc);
    if (X18TraceOn()) {
        trace.x18_after = guest.cpu_registers[18];
        trace.pc_after = guest.pc;
        X18TraceLogDispatch(trace, guest);
    }
#endif
    return result;
}

void WindowsX18FallbackRunner::SetDirectPrivateStackView(u64 base, u64 size) noexcept {
    if (base == 0 || size == 0 || base > std::numeric_limits<u64>::max() - size) {
        ClearDirectPrivateStackView();
        return;
    }
    m_direct_private_stack_base = base;
    m_direct_private_stack_size = size;
}

void WindowsX18FallbackRunner::ClearDirectPrivateStackView() noexcept {
    m_direct_private_stack_base = 0;
    m_direct_private_stack_size = 0;
}

X18FallbackStepResult WindowsX18FallbackRunner::ExecuteDirect(
    Kernel::KThread* thread, GuestContext& guest, u32 instruction) {
    if (m_direct_private_stack_base != 0 && m_direct_private_stack_size != 0) {
        m_backend->SetPrivateMemoryView(m_direct_private_stack_base,
                                        m_direct_private_stack_size);
    } else {
        m_backend->ClearPrivateMemoryView();
    }

#if NXN1X_DIAGNOSTICS
    const X18TraceStep before{guest.pc, instruction, guest.cpu_registers[18], 0, 0};   // x18trace
#endif
    const auto step = X18Fallback::Step(*m_backend, thread, guest, instruction);
    m_backend->ClearPrivateMemoryView();
#if NXN1X_DIAGNOSTICS
    NoteX18Site(before.pc, instruction, false, before.x18_before, guest.pc);
    if (X18TraceOn()) {
        auto& slot = t_x18trace_ring[t_x18trace_next % X18TraceRingSize];
        slot = before;
        slot.x18_after = guest.cpu_registers[18];
        slot.pc_after = guest.pc;
        ++t_x18trace_next;
    }
#endif
    return step;
}

namespace {
u64 ExecuteDirectX18(GuestContext* guest, u32 instruction) noexcept;
} // Anonymous namespace

extern "C" u64 WindowsNceExecuteDirectX18(GuestContext* guest, u32 instruction) noexcept {
#if NXN1X_DIAGNOSTICS
    // R2a: mark the direct helper for the delivery measurements; back to Transition on return.
    std::optional<R2a::PhaseScope> r2a_scope;
    if (guest != nullptr && guest->parent != nullptr) {
        r2a_scope.emplace(guest->parent->m_r2a_phase, R2a::Phase::DirectX18,
                          R2a::Phase::Transition);
    }
#endif
    // EDEN_NCE_X18_HOST_FPCR (x18_host_fpcr.h): counts only; the FPCR itself is set by the
    // trampoline. A null guest is left to ExecuteDirectX18.
    if (guest == nullptr || X18HostFpcr::GetMode() == X18HostFpcr::Mode::Off) {
        const u64 result = ExecuteDirectX18(guest, instruction);
        if (result == 0 && guest != nullptr) WindowsNceRefreshGuestStackBounds(*guest);   // nceresume R8
        return result;
    }
    X18HostFpcr::NoteEntry(guest->fpcr, guest->host_ctx.host_fpcr, X18HostFpcr::ReadLiveFpcr());
    const u64 result = ExecuteDirectX18(guest, instruction);
    X18HostFpcr::NoteResult(result, guest->host_ctx.host_fpcr, X18HostFpcr::ReadLiveFpcr());
    if (result == 0) WindowsNceRefreshGuestStackBounds(*guest);   // nceresume R8
    return result;
}

namespace {
u64 ExecuteDirectX18(GuestContext* guest, u32 instruction) noexcept {
    if (guest == nullptr || guest->parent == nullptr) {
        return static_cast<u64>(HaltReason::PrefetchAbort);
    }

    auto* const nce = guest->parent;
    auto* const thread = nce->m_running_thread;
    auto* const runner = nce->m_windows_x18_runner.get();
    if (thread == nullptr || runner == nullptr) {
        return static_cast<u64>(HaltReason::PrefetchAbort);
    }

    const u64 pending_before = guest->esr_el1.exchange(0, std::memory_order_acq_rel);
    if (pending_before != 0) {
        Stats::Add(Stats::DirectX18Pending);
        return pending_before;
    }

    // P3C: native guest code may change SP between direct-x18 sites without leaving the current
    // RunThread epoch. P3A/P3B removed the per-x18 host return that previously let RunThread
    // refresh the private stack lease and TEB bounds. Never execute a direct x18 against stale
    // stack metadata: request one internal RunThread refresh before this instruction instead.
    const u64 stack_limit = guest->windows_guest_stack_limit;
    const u64 stack_base = guest->windows_guest_stack_base;
    if (stack_limit == 0 || stack_base <= stack_limit ||
        guest->sp <= stack_limit || guest->sp > stack_base) {
        return WindowsX18FallbackRunner::DirectStackRefreshMarker;
    }

    Stats::RecordDirectSite(guest->pc, instruction);
    const u64 stats_direct_t0 = Stats::Now();
    const DWORD stats_direct_os_thread = GetCurrentThreadId();
    const auto step = runner->ExecuteDirect(thread, *guest, instruction);
    Stats::Add(Stats::DirectX18Steps);
    if (stats_direct_os_thread != GetCurrentThreadId()) {
        // The helper resumed on a different OS thread: something inside the Dynarmic step
        // rescheduled this host fiber.
        Stats::Add(Stats::DirectX18ThreadSwitch);
    }
    Stats::Add(Stats::DirectX18Nanos, Stats::Now() - stats_direct_t0);

    const u64 pending_after = guest->esr_el1.exchange(0, std::memory_order_acq_rel);
    if (pending_after != 0) {
        Stats::Add(Stats::DirectX18Pending);
        return pending_after;
    }

    const u64 halt_reason = static_cast<u64>(step.halt_reason);
    if (!step.completed && halt_reason == 0) {
        return static_cast<u64>(HaltReason::PrefetchAbort);
    }
    return halt_reason;
}
} // Anonymous namespace

} // namespace Core::NCE
