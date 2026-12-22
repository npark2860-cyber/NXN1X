import os
import pathlib
import shutil
import subprocess
import tempfile
import time
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CLANGXX = pathlib.Path(r"C:\msys64\clangarm64\bin\clang++.exe")
BIN_DIR = REPO_ROOT / "build" / "release" / "bin"


def parse_callback_names() -> list[str]:
    names: list[str] = []
    def_path = REPO_ROOT / "source" / "src" / "nvn_host" / "nxn1x_exe_callbacks.def"
    for raw in def_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if (
            line
            and not line.startswith(";")
            and line.upper() not in ("EXPORTS",)
            and not line.upper().startswith("LIBRARY")
        ):
            names.append(line.split()[0])
    return names


class CleanShutdownTests(unittest.TestCase):
    @unittest.skipUnless(CLANGXX.is_file(), "ARM64 clang++ not installed")
    def test_nvn_display_copy_submission_and_shutdown(self) -> None:
        # Run the production handoff with a scheduler whose worker only submits
        # when explicitly drained. This makes the shutdown race deterministic.
        display = (REPO_ROOT / "source/src/video_core/renderer_vulkan/nvn_display.cpp").read_text(
            encoding="utf-8"
        )

        def function(name: str) -> str:
            start = display.index(f"void {name}(")
            return display[start : display.index("\n}", start) + 2]

        harness = r"""
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <latch>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <vector>
using u64 = uint64_t;
namespace Tegra { struct FramebufferConfig { u64 nvn_image, nvn_ticket; }; }
std::latch waiting{1}, complete{1}, released{2};
namespace Core::NvnLayer {
std::vector<u64> returned;
void OutputDone(u64 ticket) {
    returned.push_back(ticket);
    if (ticket == 41 || ticket == 42) released.count_down();
}
}
struct Release { u64 tick, ticket; };
struct MasterSemaphore {
    bool IsFree(u64) const { return complete.try_wait(); }
    void Wait(u64 tick);
};
struct Scheduler {
    u64 current = 1785, submitted = 1784;
    MasterSemaphore semaphore;
    MasterSemaphore& GetMasterSemaphore() { return semaphore; }
    u64 CurrentTick() const { return current; }
    u64 Flush() { return current++; }
    void WaitWorker() { submitted = current - 1; }
} scheduler;
void MasterSemaphore::Wait(u64 tick) {
    assert(tick < scheduler.CurrentTick());
    waiting.count_down();
    complete.wait();
    assert(scheduler.submitted >= tick);
}
struct Device {
    Device& GetLogical() { return *this; }
    void WaitIdle() { assert(scheduler.submitted == 1785); }
} device;
struct {
    Scheduler* scheduler = &::scheduler;
    Device* device = &::device;
    std::jthread thread;
    std::mutex mutex;
    std::condition_variable_any cv;
    std::vector<Release> copied_now;
    std::deque<Release> releases;
    u64 image = 1, view{}, active_image{}, active_view{}, active_width{}, active_height{};
    u64 copied_ticket = 0, copies = 0;
    u64 last_use_tick = 0;
} g;
#define LOG_INFO(...) ((void)0)
""" + "\n".join(map(function, ("ReleaseLoop", "Finish", "Shutdown"))) + r"""
int main(int, char** argv) {
    using Core::NvnLayer::returned;
    const std::string_view mode = argv[1];
    const Tegra::FramebufferConfig frames[] = {{1, 41}, {2, 42}, {3, 43}, {0, 0}};
    if (mode == "no-copy") {
        Finish(frames); // No copy. The compositor need not submit anything.
        assert(scheduler.current == 1785 && g.releases.empty());
        assert((returned == std::vector<u64>{41, 42, 43}));
        return 0;
    }
    if (mode == "split-no-present") {
        // The source copies completed in the preceding submission. A hidden
        // window still needs to submit the composite using the private copy.
        g.copied_now = {{1784, 41}, {1784, 42}};
        g.copied_ticket = 42;
        g.last_use_tick = scheduler.CurrentTick();
        Finish(frames);
        assert(scheduler.current == 1786 && g.releases.size() == 2);
        assert(g.releases.front().tick == 1784 && g.releases.back().tick == 1784);
        assert((returned == std::vector<u64>{43}));
        Shutdown();
        assert((returned == std::vector<u64>{43, 41, 42}));
        return 0;
    }
    // Both copies belong to one submission. A normal present already queued it.
    g.copied_now = {{1785, 41}, {1785, 42}};
    g.copied_ticket = 42;
    if (mode == "present") scheduler.Flush();
    Finish(frames);
    assert(scheduler.current == 1786 && g.releases.size() == 2);
    assert(g.releases.back().tick < scheduler.CurrentTick());
    assert((returned == std::vector<u64>{43}));
    if (mode == "wait-for-copy") {
        g.thread = std::jthread(ReleaseLoop);
        waiting.wait();
        assert((returned == std::vector<u64>{43}));
        scheduler.WaitWorker();
        complete.count_down();
        released.wait();
    }
    // In the other modes stop before either copy ticket has been consumed.
    // GPU idle only covers submissions which have reached the driver.
    Shutdown();
    assert((returned == std::vector<u64>{43, 41, 42}));
    assert(g.releases.empty() && g.copied_now.empty());
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "display.cpp"
            exe = src.with_suffix(".exe")
            src.write_text(harness, encoding="utf-8")
            subprocess.run([str(CLANGXX), "-std=c++20", "-static", str(src), "-o", str(exe)],
                           check=True, timeout=60)
            for mode in ("no-copy", "present", "no-present", "wait-for-copy", "split-no-present"):
                with self.subTest(mode=mode):
                    run = subprocess.run([str(exe), mode], capture_output=True, text=True, timeout=5)
                    self.assertEqual(run.returncode, 0, run.stderr)

    @unittest.skipUnless(CLANGXX.is_file(), "ARM64 clang++ not installed")
    def test_eventfd_poll_exits_on_socket_cancellation(self) -> None:
        # Drive the real Poll loop. Inject a write or cancellation at the wait
        # boundary so the test does not depend on timing or a live network.
        bsd = (REPO_ROOT / "source/src/core/hle/service/sockets/bsd.cpp").read_text(
            encoding="utf-8"
        )
        start = bsd.index("std::pair<s32, Errno> BSD::EventFdPoll(")
        poll = bsd[start : bsd.index("\n}", start) + 2]
        harness = r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
using u8 = uint8_t;
using u64 = uint64_t;
using s32 = int32_t;
using s64 = int64_t;
enum class Errno { SUCCESS };
enum PollEvents { In = 1, RdNorm = 2, Out = 4, Nval = 8 };
PollEvents& operator|=(PollEvents& a, int b) { return a = PollEvents(a | b); }
bool True(int x) { return x != 0; }
PollEvents Translate(PollEvents p) { return p; }
struct PollFD { int fd; PollEvents events, revents; };
namespace Network {
bool cancelled = false;
bool SocketOperationsCancelled() { return cancelled; }
using ::PollEvents;
struct PollFD { int* socket; PollEvents events, revents; };
void Poll(std::vector<PollFD>&, int timeout) { assert(timeout == 0); }
}
struct EventFdState {
    std::mutex m;
    u64 counter{};
    int waits{};
    bool write{};
    struct Wake {
        EventFdState& event;
        void wait_for(auto&, auto, auto) {
            ++event.waits;
            assert(event.waits == 1); // A cancelled poll must not sleep again.
            if (event.write) ++event.counter;
            else Network::cancelled = true;
        }
    } cv{*this};
};
struct FileDescriptor {
    std::shared_ptr<EventFdState> event;
    std::shared_ptr<int> socket;
};
struct BSD {
    static constexpr int MAX_FD = 2;
    std::shared_ptr<FileDescriptor> file_descriptors[MAX_FD];
    std::pair<s32, Errno> EventFdPoll(std::vector<u8>&, std::vector<PollFD>&, s32);
};
#define LOG_INFO(...) ((void)0)
""" + poll + r"""
int main() {
    BSD bsd;
    auto ev = std::make_shared<EventFdState>();
    bsd.file_descriptors[0] = std::make_shared<FileDescriptor>(ev, nullptr);
    bsd.file_descriptors[1] = std::make_shared<FileDescriptor>(nullptr, std::make_shared<int>());
    std::vector<PollFD> fds{{0, In, Out}};
    auto check = [&](int timeout, int ready, int waits) {
        ev->waits = 0;
        std::vector<u8> out(fds.size() * sizeof(PollFD));
        auto [n, err] = bsd.EventFdPoll(out, fds, timeout);
        assert(err == Errno::SUCCESS && n == ready && ev->waits == waits);
        assert(fds[0].revents == (ready ? In : 0));
        assert(std::memcmp(out.data(), fds.data(), out.size()) == 0);
    };
    check(0, 0, 0);
    check(-1, 0, 1); // Stop during an infinite eventfd-only poll.
    check(-1, 0, 0); // New request after shutdown started.
    fds.push_back({1, In, Out});
    Network::cancelled = false;
    check(-1, 0, 1); // Mixed socket and eventfd.
    Network::cancelled = false;
    ev->write = true;
    check(-1, 1, 1); // A write still wakes a running session.
    Network::cancelled = true;
    check(-1, 1, 0); // Preserve readiness if a write raced cancellation.
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "eventfd.cpp"
            exe = src.with_suffix(".exe")
            src.write_text(harness, encoding="utf-8")
            subprocess.run([str(CLANGXX), "-std=c++20", "-static", str(src), "-o", str(exe)],
                           check=True, timeout=60)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stderr)

    @unittest.skipUnless(CLANGXX.is_file(), "ARM64 clang++ not installed")
    def test_idle_debug_output_worker_exits_with_process(self) -> None:
        svc = (REPO_ROOT / "source/src/core/hle/kernel/svc/svc_debug_string.cpp").read_text(
            encoding="utf-8"
        )
        start = svc.index("    static struct DebugFlusher")
        worker = svc[start : svc.index("\n    {\n        std::lock_guard", start)]
        # Observe the second wait under the real mutex. Once the test acquires
        # that mutex the idle worker can only make progress if stop wakes it.
        worker = worker.replace(
            "flusher_data.msg_cv.wait(lock,",
            "if (printed) idle.count_down();\n                flusher_data.msg_cv.wait(lock,",
            1,
        )
        harness = r"""
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <latch>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
std::latch idle{1};
bool printed = false;
#define R_SUCCEED_IF(...) ((void)0)
#define LOG_INFO(category, format, msg) do { assert((msg) == "probe"); printed = true; } while (0)
""" + svc[svc.index("constexpr auto MAX_MSG_TIME") : svc.index("Result OutputDebugString(")] + r"""
int main() {
""" + worker + r"""
    {
        std::lock_guard lock{flusher_data.msg_mutex};
        flusher_data.msg_buffer = "probe\n";
        flusher_data.last_msg_time = std::chrono::steady_clock::now();
    }
    flusher_data.msg_cv.notify_one();
    idle.wait();
    std::lock_guard lock{flusher_data.msg_mutex};
    assert(printed && flusher_data.msg_buffer.empty());
    // Returning invokes the real static flusher's jthread destructor.
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "debug_output.cpp"
            exe = src.with_suffix(".exe")
            src.write_text(harness, encoding="utf-8")
            subprocess.run([str(CLANGXX), "-std=c++20", "-static", str(src), "-o", str(exe)],
                           check=True, timeout=60)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_nvn_output_shutdown_and_drain_wiring(self) -> None:
        output_cpp = (REPO_ROOT / "source" / "src" / "core" / "nvn" / "nvn_output.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("void OutputShutdown()", output_cpp)
        self.assertIn("if (!g_active.load(std::memory_order_acquire))", output_cpp)
        self.assertIn("nvnh_set_native_image(nullptr);", output_cpp)

        layer_cpp = (REPO_ROOT / "source" / "src" / "core" / "nvn" / "nvn_layer.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("void DrainHostWork()", layer_cpp)
        self.assertIn("void PrepareProcessExit()", layer_cpp)
        self.assertIn("GateDrainHostWork();", layer_cpp)
        self.assertIn("GateDetachHostHooks();", layer_cpp)

        core_cpp = (REPO_ROOT / "source" / "src" / "core" / "core.cpp").read_text(encoding="utf-8")
        suspend_idx = core_cpp.index("kernel.SuspendEmulation(true);")
        drain_idx = core_cpp.index("Core::NvnLayer::DrainHostWork();")
        close_idx = core_cpp.index("kernel.CloseServices();")
        gpu_reset_idx = core_cpp.index("gpu_core.reset();")
        self.assertLess(suspend_idx, drain_idx)
        self.assertLess(drain_idx, close_idx)
        self.assertLess(drain_idx, gpu_reset_idx)

    def test_svc_exit_process_terminates_calling_guest_thread(self) -> None:
        svc_process = (
            REPO_ROOT / "source" / "src" / "core" / "hle" / "kernel" / "svc" / "svc_process.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("thread.RequestSuspend(kernel, SuspendType::System);", svc_process)
        self.assertIn("system.GlobalSchedulerContext().RemoveThread(current_thread);", svc_process)
        self.assertIn("current_thread->Exit(kernel);", svc_process)

    def test_switch2_service_and_kernel_shutdown_waits(self) -> None:
        kernel_cpp = (
            REPO_ROOT / "source" / "src" / "core" / "hle" / "kernel" / "kernel.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("std::this_thread::yield();", kernel_cpp)

        nx2_gsv = (
            REPO_ROOT / "source" / "src" / "core" / "hle" / "service" / "nx2_gsv.h"
        ).read_text(encoding="utf-8")
        self.assertIn("m_cold_hint_cv.wait_for(lk, stop", nx2_gsv)
        self.assertIn("Core::NvnLayer::ClearNx2Compose(m_compose_owner);", nx2_gsv)
        self.assertIn("Core::NvnLayer::ClearNx2NativeImages(m_ni_owner);", nx2_gsv)
        self.assertIn("!system.IsShuttingDown()", nx2_gsv)
        self.assertIn("syncpoints.DeregisterGuestAction(fence_id, action);", nx2_gsv)

    def test_frontend_stop_and_main_process_exit_sequence(self) -> None:
        main_window = (REPO_ROOT / "source" / "src" / "yuzu" / "main_window.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("Settings::CurrentProgramIsSwitch2()", main_window)
        self.assertIn("Qt::UniqueConnection", main_window)
        self.assertIn("stopping_async", main_window)
        self.assertIn("shutting_down_sync", main_window)
        self.assertIn("closing_main_window", main_window)
        self.assertIn(
            "QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 10);",
            main_window,
        )

        emu_thread_h = (
            REPO_ROOT / "source" / "src" / "qt_common" / "render" / "emu_thread.h"
        ).read_text(encoding="utf-8")
        self.assertIn("m_stopped.Set();", emu_thread_h)
        self.assertIn("!m_stop_source.stop_requested()", emu_thread_h)

        main_cpp = (REPO_ROOT / "source" / "src" / "yuzu" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("Core::NvnLayer::PrepareProcessExit();", main_cpp)
        self.assertIn("QtCommon::system.reset();", main_cpp)
        self.assertIn("Common::Log::Stop();", main_cpp)
        self.assertIn("TerminateProcess(GetCurrentProcess(), static_cast<UINT>(rc));", main_cpp)

    def test_gpu_and_present_manager_shutdown_unblocks_before_streamline_teardown(self) -> None:
        gpu_cpp = (REPO_ROOT / "source" / "src" / "video_core" / "gpu.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("sync_request_cv.notify_all();", gpu_cpp)
        self.assertIn("renderer->NotifyShutdown();", gpu_cpp)

        pm_cpp = (
            REPO_ROOT / "source" / "src" / "video_core" / "renderer_vulkan" / "vk_present_manager.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("void PresentManager::NotifyShutdown()", pm_cpp)
        self.assertIn("void PresentManager::StopThread()", pm_cpp)
        self.assertIn("IsShuttingDown()", pm_cpp)

        rv_cpp = (
            REPO_ROOT / "source" / "src" / "video_core" / "renderer_vulkan" / "renderer_vulkan.cpp"
        ).read_text(encoding="utf-8")
        dtor_slice = rv_cpp[rv_cpp.index("RendererVulkan::~RendererVulkan()") :]
        stop_idx = dtor_slice.index("present_manager.StopThread();")
        idle_idx = dtor_slice.index("idle_result = device.GetLogical().WaitIdle();")
        sl_idx = dtor_slice.index("NvnStreamline::Shutdown();")
        self.assertLess(stop_idx, idle_idx)
        self.assertLess(idle_idx, sl_idx)

    @unittest.skipUnless(
        CLANGXX.is_file()
        and (BIN_DIR / "nxn1x_nvn_sw1.dll").is_file()
        and (BIN_DIR / "nxn1x_nvn_sw2.dll").is_file(),
        "clang++ or modular NVN DLLs not built",
    )
    def test_live_backend_drain_sequence_sw1_and_sw2(self) -> None:
        stubs = ["#include <cstdint>", 'extern "C" {']
        for sym in parse_callback_names():
            if sym == "nvn_fg_hold_fps":
                stubs.append("__declspec(dllexport) double nvn_fg_hold_fps(void) { return 0.0; }")
            else:
                stubs.append(f"__declspec(dllexport) uint64_t {sym}(void) {{ return 0; }}")
        stubs.append("}")

        harness_src = "\n".join(stubs) + r"""

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <windows.h>

struct Record {
    std::atomic<uint64_t> count;
    void* fn;
};

static uint64_t CallWithRecord(const Record* record, const std::array<uint64_t, 8>& args) {
    register uint64_t x0 asm("x0") = args[0];
    register uint64_t x1 asm("x1") = args[1];
    register uint64_t x2 asm("x2") = args[2];
    register uint64_t x3 asm("x3") = args[3];
    register uint64_t x4 asm("x4") = args[4];
    register uint64_t x5 asm("x5") = args[5];
    register uint64_t x6 asm("x6") = args[6];
    register uint64_t x7 asm("x7") = args[7];
    register uint64_t x16 asm("x16") = reinterpret_cast<uint64_t>(record);
    register uint64_t x17 asm("x17") = reinterpret_cast<uint64_t>(record->fn);
    asm volatile("blr x17"
                 : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4), "+r"(x5), "+r"(x6), "+r"(x7),
                   "+r"(x16), "+r"(x17)
                 :
                 : "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x30", "memory", "cc",
                   "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                   "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                   "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return x0;
}

static void NoopLog(const char*) noexcept {}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    HMODULE mod = LoadLibraryA(argv[1]);
    if (!mod) return 3;

    auto nfunc = reinterpret_cast<unsigned (*)()>(GetProcAddress(mod, "nvnh_nfunc"));
    auto name_fn = reinterpret_cast<const char* (*)(unsigned)>(GetProcAddress(mod, "nvnh_name"));
    auto slot_fn = reinterpret_cast<void* (*)(unsigned)>(GetProcAddress(mod, "nvnh_slot"));
    auto set_log = reinterpret_cast<void (*)(void (*)(const char*))>(GetProcAddress(mod, "nvnh_set_log"));
    auto set_ksleep = reinterpret_cast<void (*)(int (*)(uint64_t))>(GetProcAddress(mod, "nvnh_set_ksleep"));
    auto set_core = reinterpret_cast<void (*)(int (*)(int*))>(GetProcAddress(mod, "nvnh_set_core_state"));
    auto set_defer = reinterpret_cast<void (*)(void*)>(GetProcAddress(mod, "nvnh_set_defer_call"));
    auto present_done = reinterpret_cast<void (*)(uint64_t)>(GetProcAddress(mod, "nvnh_present_done"));
    if (!nfunc || !name_fn || !slot_fn || !set_log || !set_ksleep || !set_core || !set_defer || !present_done) {
        return 4;
    }

    set_log(&NoopLog);
    const unsigned total = nfunc();
    auto find_rec = [&](const char* target) -> const Record* {
        for (unsigned i = 0; i < total; ++i) {
            const char* nm = name_fn(i);
            if (nm && std::strcmp(nm, target) == 0) {
                return reinterpret_cast<const Record*>(slot_fn(i));
            }
        }
        return nullptr;
    };

    const Record* q_fin = find_rec("nvnQueueFinalize");
    const Record* s_init = find_rec("nvnSyncInitialize");
    const Record* f_sync = find_rec("nvnQueueFenceSync");
    const Record* s_wait = find_rec("nvnSyncWait");
    if (!q_fin || !s_init || !f_sync || !s_wait) return 5;

    const auto t0 = std::chrono::steady_clock::now();
    alignas(64) std::array<uint8_t, 256> dummy_queue{};
    CallWithRecord(q_fin, {reinterpret_cast<uint64_t>(dummy_queue.data())});

    alignas(64) std::array<uint8_t, 64> sync_storage{};
    const uint64_t sp = reinterpret_cast<uint64_t>(sync_storage.data());
    if (CallWithRecord(s_init, {sp, 0}) != 1) return 6;
    CallWithRecord(f_sync, {0, sp, 0, 0});
    const uint64_t res = CallWithRecord(s_wait, {sp, 2000000000ULL});
    if (res != 0 && res != 1) return 7;

    present_done(1);
    set_ksleep(nullptr);
    set_core(nullptr);
    set_defer(nullptr);
    set_log(&NoopLog);
    const double drain_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    std::printf("DRAIN_OK ms=%.3f\n", drain_ms);
    std::fflush(stdout);
    if (drain_ms >= 200.0) return 8;
    TerminateProcess(GetCurrentProcess(), 0);
    return 0;
}
"""
        env = os.environ.copy()
        env["DM_VK_LINK"] = "0"
        env["PATH"] = r"C:\msys64\clangarm64\bin" + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            src_path = tmp_dir / "drain_harness.cpp"
            exe_path = tmp_dir / "NXN1X.exe"
            src_path.write_text(harness_src, encoding="utf-8")
            shutil.copy2(BIN_DIR / "nxn1x_nvn_sw1.dll", tmp_dir / "nxn1x_nvn_sw1.dll")
            shutil.copy2(BIN_DIR / "nxn1x_nvn_sw2.dll", tmp_dir / "nxn1x_nvn_sw2.dll")
            subprocess.run(
                [
                    str(CLANGXX),
                    "-std=c++20",
                    "-O2",
                    "-static",
                    str(src_path),
                    str(REPO_ROOT / "source" / "src" / "nvn_host" / "nxn1x_exe_callbacks.def"),
                    "-o",
                    str(exe_path),
                ],
                check=True,
                env=env,
                timeout=30,
            )
            for dll_name in ("nxn1x_nvn_sw1.dll", "nxn1x_nvn_sw2.dll"):
                proc = subprocess.run(
                    [str(exe_path), str(tmp_dir / dll_name)],
                    cwd=str(tmp_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Drain harness failed for {dll_name}: rc={proc.returncode}, out={proc.stdout}, stderr={proc.stderr}",
                )
                self.assertIn("DRAIN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
