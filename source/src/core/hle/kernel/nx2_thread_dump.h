// SPDX-FileCopyrightText: Copyright 2026 NXN1X
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#if NXN1X_DIAGNOSTICS

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <string>

#include <fmt/format.h>

#include "common/logging.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/memory.h"

namespace Kernel::Nx2ThreadDump {

// NXN1X_THREAD_DUMP=1: every 5 s (called from the Switch 2 present path), log each thread of the
// game process with its state, wait reason, SVC, saved registers and a frame-pointer walk, to see
// what a stuck loading thread waits for. Reads only; changes no thread.
inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("NXN1X_THREAD_DUMP");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

inline const char* WaitReasonName(ThreadWaitReasonForDebugging reason) {
    switch (reason) {
    case ThreadWaitReasonForDebugging::None:
        return "none";
    case ThreadWaitReasonForDebugging::Sleep:
        return "sleep";
    case ThreadWaitReasonForDebugging::IPC:
        return "ipc";
    case ThreadWaitReasonForDebugging::Synchronization:
        return "sync";
    case ThreadWaitReasonForDebugging::ConditionVar:
        return "condvar";
    case ThreadWaitReasonForDebugging::Arbitration:
        return "arbitration";
    case ThreadWaitReasonForDebugging::Suspended:
        return "suspended";
    }
    return "?";
}

inline std::string FrameWalk(const KThread& thread, Core::Memory::Memory& memory) {
    constexpr u64 AddressMask = (1ULL << 40) - 1; // drops the PAC bits of a signed return address
    constexpr size_t MaxFrames = 12;
    std::string frames;
    u64 frame = thread.GetContext().fp;
    for (size_t i = 0; i < MaxFrames && frame != 0 && memory.IsValidVirtualAddressRange(frame, 16); ++i) {
        frames += fmt::format(" {:#x}", memory.Read64(frame + 8) & AddressMask);
        frame = memory.Read64(frame);
    }
    return frames;
}

inline void Tick(Core::System& system) {
    if (!Enabled()) {
        return;
    }
    using Clock = std::chrono::steady_clock;
    constexpr s64 IntervalNs = 5'000'000'000;
    static std::atomic<s64> next_ns{0};
    const s64 now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    s64 due = next_ns.load(std::memory_order_relaxed);
    if (now_ns < due || !next_ns.compare_exchange_strong(due, now_ns + IntervalNs)) {
        return;
    }
    auto* const process = system.ApplicationProcess();
    if (process == nullptr) {
        return;
    }
    auto& memory = process->GetMemory();
    auto& kernel = system.Kernel();
    constexpr u64 AddressMask = (1ULL << 40) - 1;
    // CPU time: the kernel's per-thread time in clock ticks, booked at each context switch. "cpu" is
    // the share of the interval since the last dump; a thread holding a core without switching is
    // booked at its next switch, so the core lines also show how long the current thread has held it.
    static std::map<u64, s64> previous_cpu;
    static std::array<s64, Core::Hardware::NUM_CPU_CORES> previous_idle{};
    static s64 previous_ticks = 0;
    const s64 ticks = system.CoreTiming().GetClockTicks();
    const s64 interval = previous_ticks != 0 && ticks > previous_ticks ? ticks - previous_ticks : 0;
    previous_ticks = ticks;
    const auto share = [interval](s64 delta) {
        return interval > 0 ? static_cast<double>(delta) * 100.0 / static_cast<double>(interval) : 0.0;
    };
    KScopedSchedulerLock lock{kernel};
    for (size_t core = 0; core < Core::Hardware::NUM_CPU_CORES; ++core) {
        const KScheduler& scheduler = kernel.Scheduler(core);
        const KThread* const current = scheduler.GetSchedulerCurrentThread();
        const KThread* const idle = scheduler.GetIdleThread();
        const s64 idle_cpu = idle != nullptr ? idle->GetCpuTime() : 0;
        const s64 idle_delta = idle_cpu - previous_idle[core];
        previous_idle[core] = idle_cpu;
        const bool current_is_idle = current == nullptr || current == idle;
        std::string owner = "idle";
        if (!current_is_idle) {
            const KProcess* const owner_process = current->GetOwnerProcess();
            owner = fmt::format("{} ({}, prio {}, cpu {:.1f}%, pc {:#x}{})", current->GetThreadId(),
                                owner_process != nullptr ? owner_process->GetName() : "no process",
                                current->GetPriority(), share(current->GetCpuTime() - previous_cpu[current->GetThreadId()]),
                                current->GetContext().pc, current->IsDummyThread() ? ", host" : "");
            previous_cpu[current->GetThreadId()] = current->GetCpuTime();
        }
        LOG_ERROR(Kernel, "thrdump core={} current={} held={:.1f}% idle={:.1f}%", core, owner,
                  share(ticks - scheduler.GetLastContextSwitchTime()), share(idle_delta));
    }
    for (const KThread& thread : process->GetThreadList()) {
        const auto& ctx = thread.GetContext();
        const s64 cpu = thread.GetCpuTime();
        auto [entry, inserted] = previous_cpu.try_emplace(thread.GetThreadId(), cpu);
        const s64 cpu_delta = inserted ? 0 : cpu - entry->second;
        entry->second = cpu;
        LOG_ERROR(Kernel, "thrdump tid={} prio={} core={} state={:#x} wait={} cpu={:.1f}% svc={:#x}{} pc={:#x} lr={:#x} "
                  "sp={:#x} x0={:#x} x1={:#x} x2={:#x} x3={:#x} frames:{}",
                  thread.GetThreadId(), thread.GetPriority(), thread.GetActiveCore(),
                  static_cast<u32>(thread.GetRawState()), WaitReasonName(thread.GetWaitReasonForDebugging()),
                  share(cpu_delta), thread.GetSvcId(), thread.IsCallingSvc() ? " (in svc)" : "", ctx.pc,
                  ctx.lr & AddressMask, ctx.sp, ctx.r[0], ctx.r[1], ctx.r[2], ctx.r[3], FrameWalk(thread, memory));
    }
}

} // namespace Kernel::Nx2ThreadDump

#endif
