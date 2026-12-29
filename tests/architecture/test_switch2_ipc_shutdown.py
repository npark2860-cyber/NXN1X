import pathlib
import subprocess
import tempfile
import unittest


CORE = pathlib.Path(__file__).resolve().parents[2] / "source/src/core"
CLANGXX = pathlib.Path(r"C:\msys64\clangarm64\bin\clang++.exe")


class IpcShutdownTests(unittest.TestCase):
    @unittest.skipUnless(CLANGXX.is_file(), "ARM64 clang++ not installed")
    def test_reply_lifetime_during_shutdown(self) -> None:
        # Until suspension completes, either guest can resume from a successful
        # IPC call. Its command buffer must already contain the service reply.
        core = (CORE / "core.cpp").read_text(encoding="utf-8")
        service = (CORE / "hle/service/service.cpp").read_text(encoding="utf-8")
        start = core.index("void ShutdownMainProcess()")
        stop = core[start : core.index("kernel.ShutdownCores();", start)]
        handler = service.index("Result ServiceFrameworkBase::HandleSyncRequest(")
        start = service.index("if (system.IsPoweredOn())", handler)
        reply = service[start : service.index("return result;", start)]

        harness = r"""
#include <atomic>
#include <cassert>
namespace Settings {
bool switch2;
bool CurrentProgramIsSwitch2() { return switch2; }
namespace NpuSession { void Stopping() {} }
}
namespace Common::ADPF { void Shutdown() {} }
std::atomic_bool is_powered_on;
bool stopping, suspended, exit_locked, exit_requested;
void SetShuttingDown(bool value) { stopping = value; }
struct System { bool IsPoweredOn() const { return is_powered_on.load(); } };
struct Request {
    bool written = false;
    void WriteToOutgoingCommandBuffer() { written = true; }
};
void Complete(bool expected) {
    System system;
    Request ctx;
    @REPLY@
    assert(ctx.written == expected);
}
namespace Core::Sv1 {
void StopWatchdog() { assert(stopping); Complete(true); }
}
namespace Core::NvnLayer {
void OnShutdown() { Complete(true); }
void DrainHostWork() { assert(suspended); Complete(false); }
}
struct Gpu { void NotifyShutdown() { Complete(true); } } gpu, *gpu_core = &gpu;
struct Stop { void request_stop() { Complete(true); } } stop_event;
struct Timing { void SyncPause(bool) { Complete(true); } } core_timing;
namespace Network { void CancelPendingSocketOperations() { Complete(true); } }
struct Kernel {
    void SuspendEmulation(bool value) {
        assert(value && stopping);
        Complete(true);
        suspended = true;
    }
    void CloseServices() { assert(suspended); Complete(false); }
} kernel;
@STOP@
}
int main() {
    for (int i = 0; i < 3; ++i) {
        Settings::switch2 = i != 1;
        stopping = suspended = false;
        is_powered_on = true;
        Complete(true);
        ShutdownMainProcess();
        assert(suspended);
        Complete(false);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "ipc_shutdown.cpp"
            exe = src.with_suffix(".exe")
            fixture = harness.replace("@REPLY@", reply).replace("@STOP@", stop)
            src.write_text(fixture, encoding="utf-8")
            subprocess.run(
                [str(CLANGXX), "-std=c++20", "-static", str(src), "-o", str(exe)],
                check=True,
                timeout=60,
            )
            subprocess.run([str(exe)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
