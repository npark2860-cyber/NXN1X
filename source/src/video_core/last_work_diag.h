// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"

// lastwork (NXN1X_LAST_WORK_DIAG=1, log only, off by default): in the emulated GPU mode, keeps the
// last draws and dispatches written into command buffers and the submissions they went into.
// When no frame is shown for 5 s (and again at 20 s), or the device is lost, it logs the
// submissions the GPU has not finished with the shaders each one runs.
namespace VideoCommon::LastWorkDiag {

enum class Kind : u8 { Draw, Dispatch, Submit };

struct Event {
    Kind kind{};
    bool indirect{};
    std::array<u64, 6> hashes{}; // Draw: VA, VB, TC, TE, GS, FS. Dispatch: CS first.
    u64 first{};                 // Draw: vertices. Dispatch: groups. Submit: tick.
    u64 second{};                // Draw: instances. Submit: result.
    s64 time_ms{};
};

using GpuTickSource = u64 (*)(const void* context);

struct State {
    static constexpr size_t Capacity = 4096;
    std::mutex mutex;
    std::vector<Event> events = std::vector<Event>(Capacity);
    u64 written{};
    const void* tick_context{};
    GpuTickSource tick_source{};
    std::atomic<s64> last_present_ms{-1};
    std::atomic<u32> dumps_in_stall{};
};

inline s64 NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline State& Get() {
    static State* const state = new State; // never freed: the watch thread outlives static teardown
    return *state;
}

inline void Dump(const char* reason);

inline void WatchPresents() {
    constexpr s64 FirstDumpMs = 5000;
    constexpr s64 SecondDumpMs = 20000;
    State& state = Get();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds{1});
        const s64 last = state.last_present_ms.load(std::memory_order_relaxed);
        if (last < 0) {
            continue;
        }
        const s64 gap = NowMs() - last;
        const u32 dumps = state.dumps_in_stall.load(std::memory_order_relaxed);
        if ((dumps == 0 && gap >= FirstDumpMs) || (dumps == 1 && gap >= SecondDumpMs)) {
            state.dumps_in_stall.store(dumps + 1, std::memory_order_relaxed);
            Dump(dumps == 0 ? "no frame shown for 5 s" : "no frame shown for 20 s");
        }
    }
}

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("NXN1X_LAST_WORK_DIAG");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "lastwork: on, keeps the last {} draws, dispatches and "
                                    "submissions",
                     State::Capacity);
            std::thread{WatchPresents}.detach();
        }
        return on;
    }();
    return enabled;
}

inline void Note(const Event& event) {
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    Event& slot = state.events[state.written % State::Capacity];
    slot = event;
    slot.time_ms = NowMs();
    ++state.written;
}

inline void Draw(const std::array<u64, 6>& hashes, u64 vertices, u64 instances, bool indirect) {
    if (Enabled()) [[unlikely]] {
        Note({Kind::Draw, indirect, hashes, vertices, instances});
    }
}

inline void Dispatch(u64 hash, u64 groups, bool indirect) {
    if (Enabled()) [[unlikely]] {
        Note({Kind::Dispatch, indirect, {hash, 0, 0, 0, 0, 0}, groups, 0});
    }
}

inline void Submit(u64 tick, s64 result) {
    if (Enabled()) [[unlikely]] {
        Note({Kind::Submit, false, {}, tick, static_cast<u64>(result)});
    }
}

inline void NotePresent() {
    if (Enabled()) [[unlikely]] {
        State& state = Get();
        state.last_present_ms.store(NowMs(), std::memory_order_relaxed);
        state.dumps_in_stall.store(0, std::memory_order_relaxed);
    }
}

// The scheduler names where the last tick the GPU finished can be read; null context removes it.
inline void SetGpuTickSource(const void* context, GpuTickSource source) {
    if (Enabled()) {
        State& state = Get();
        std::scoped_lock lock{state.mutex};
        state.tick_context = context;
        state.tick_source = context != nullptr ? source : nullptr;
    }
}

struct ShaderUse {
    Event first;
    u64 uses{};
    u64 largest{};
};

inline void LogSubmission(const std::vector<Event>& work, const Event* submit, u64 gpu_tick,
                          s64 now_ms) {
    constexpr size_t MaxShaders = 40;
    std::vector<ShaderUse> shaders;
    u64 draws = 0;
    u64 dispatches = 0;
    for (const Event& event : work) {
        ++(event.kind == Kind::Draw ? draws : dispatches);
        const u64 size = event.kind == Kind::Draw ? event.first * event.second : event.first;
        ShaderUse* found = nullptr;
        for (ShaderUse& use : shaders) {
            if (use.first.kind == event.kind && use.first.hashes == event.hashes) {
                found = &use;
                break;
            }
        }
        if (found == nullptr) {
            found = &shaders.emplace_back(ShaderUse{event, 0, 0});
        }
        ++found->uses;
        found->largest = (std::max)(found->largest, size);
    }
    if (submit != nullptr) {
        LOG_INFO(Render_Vulkan,
                 "lastwork: submission tick {} ({}), submitted {} ms ago, result {}: {} draws, "
                 "{} dispatches, {} shader sets",
                 submit->first, submit->first <= gpu_tick ? "finished" : "NOT finished",
                 now_ms - submit->time_ms, static_cast<s64>(submit->second), draws, dispatches,
                 shaders.size());
    } else {
        LOG_INFO(Render_Vulkan,
                 "lastwork: not submitted yet: {} draws, {} dispatches, {} shader sets", draws,
                 dispatches, shaders.size());
    }
    for (size_t i = 0; i < shaders.size() && i < MaxShaders; ++i) {
        const ShaderUse& use = shaders[i];
        const auto& hashes = use.first.hashes;
        if (use.first.kind == Kind::Dispatch) {
            LOG_INFO(Render_Vulkan,
                     "lastwork:   compute {:016x} x{}, largest {} groups{}, first {} ms ago",
                     hashes[0], use.uses, use.largest, use.first.indirect ? " (indirect)" : "",
                     now_ms - use.first.time_ms);
            continue;
        }
        LOG_INFO(Render_Vulkan,
                 "lastwork:   draw vs {:016x} tc {:016x} te {:016x} gs {:016x} fs {:016x} x{}, "
                 "largest {} vertices x instances{}, first {} ms ago",
                 hashes[1] != 0 ? hashes[1] : hashes[0], hashes[2], hashes[3], hashes[4],
                 hashes[5], use.uses, use.largest, use.first.indirect ? " (indirect)" : "",
                 now_ms - use.first.time_ms);
    }
}

inline void Dump(const char* reason) {
    if (!Enabled()) {
        return;
    }
    constexpr size_t MaxFinishedShown = 2;
    constexpr size_t MaxUnfinishedShown = 8;
    State& state = Get();
    std::vector<Event> events;
    u64 gpu_tick = 0;
    {
        std::scoped_lock lock{state.mutex};
        const u64 count = (std::min<u64>)(state.written, State::Capacity);
        events.reserve(count);
        for (u64 i = state.written - count; i < state.written; ++i) {
            events.push_back(state.events[i % State::Capacity]);
        }
        if (state.tick_source != nullptr) {
            gpu_tick = state.tick_source(state.tick_context);
        }
    }
    const s64 now_ms = NowMs();
    struct Submission {
        std::vector<Event> work;
        Event submit;
    };
    std::vector<Submission> submissions;
    std::vector<Event> pending;
    for (const Event& event : events) {
        if (event.kind != Kind::Submit) {
            pending.push_back(event);
            continue;
        }
        submissions.push_back({std::move(pending), event});
        pending.clear();
    }
    size_t first_unfinished = submissions.size();
    for (size_t i = 0; i < submissions.size(); ++i) {
        if (submissions[i].submit.first > gpu_tick) {
            first_unfinished = i;
            break;
        }
    }
    LOG_INFO(Render_Vulkan,
             "lastwork: ===== {}: the GPU finished up to tick {}, {} of the {} kept submissions "
             "are not finished",
             reason, gpu_tick, submissions.size() - first_unfinished, submissions.size());
    const size_t begin =
        first_unfinished > MaxFinishedShown ? first_unfinished - MaxFinishedShown : 0;
    const size_t end = (std::min)(submissions.size(), first_unfinished + MaxUnfinishedShown);
    for (size_t i = begin; i < end; ++i) {
        LogSubmission(submissions[i].work, &submissions[i].submit, gpu_tick, now_ms);
    }
    if (end < submissions.size()) {
        LOG_INFO(Render_Vulkan, "lastwork: {} later submissions not listed",
                 submissions.size() - end);
    }
    LogSubmission(pending, nullptr, gpu_tick, now_ms);
}

} // namespace VideoCommon::LastWorkDiag
