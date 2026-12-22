// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-FileCopyrightText: 2021 Skyline Team and Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "core/hle/service/nvdrv/nvdata.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "core/hle/service/nvdrv/nvdrv_interface.h"
#if NXN1X_DIAGNOSTICS
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <span>
#include <string>
#include <fmt/format.h>
#include "core/hle/kernel/k_thread.h"
#include "core/memory.h"
#endif

namespace Service::Nvidia {

void NVDRV::Open(HLERequestContext& ctx) {
    LOG_DEBUG(Service_NVDRV, "called");
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);

    if (!is_initialized) {
        rb.Push<DeviceFD>(0);
        rb.PushEnum(NvResult::NotInitialized);

        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    const auto& buffer = ctx.ReadBuffer();
    const std::string device_name(Common::StringFromBuffer(buffer));
    LOG_DEBUG(Service_NVDRV, "device_name={}", device_name);

    // Switch 2 lists nvhost-prof-gpu with the other GPU nodes and the CUDA driver (Fire
    // Emblem's subsdk1) opens it, so only refuse it to Switch 1 callers. Switch 2 opens get
    // the logged stub device.
    if (device_name == "/dev/nvhost-prof-gpu" && !Devices::g_nx2_driver) {
        rb.Push<DeviceFD>(0);
        rb.PushEnum(NvResult::NotSupported);

        LOG_WARNING(Service_NVDRV, "/dev/nvhost-prof-gpu cannot be opened in production");
        return;
    }

    DeviceFD fd = nvdrv->Open(device_name, session_id);

    rb.Push<DeviceFD>(fd);
    rb.PushEnum(fd != INVALID_NVDRV_FD ? NvResult::Success : NvResult::FileOperationFailed);
}

void NVDRV::ServiceError(HLERequestContext& ctx, NvResult result) {
    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(result);
}

#if NXN1X_DIAGNOSTICS
// ioctlfail (diagnostic builds only): ioctl results other than Success are otherwise not logged. Super Mario Galaxy
// 0400FD8022DAA000's vkCreateDevice tears its channels down right after setting them up; this names the call that failed.
static void LogFailedIoctl(const char* entry, DeviceFD fd, Ioctl command, NvResult result) {
    if (result == NvResult::Success) {
        return;
    }
    LOG_ERROR(Service_NVDRV, "ioctlfail {} fd={} ioctl={:08X} group={:02X} cmd={:02X} result={:#x}", entry, fd,
              command.raw, command.group, command.cmd, static_cast<u32>(result));
}

// ioctlio (diagnostic builds only, NXN1X_IOCTL_IO=1): every ioctl with its input and output bytes, and at a TSG
// unbind (C0045402, how Galaxy's driver tears a channel down) the calling guest thread's frame chain.
static bool IoctlIoOn() {
    static const bool on = std::getenv("NXN1X_IOCTL_IO") != nullptr;
    return on;
}

static std::string IoctlHex(std::span<const u8> bytes) {
    constexpr size_t MaxBytes = 128;
    std::string text;
    const size_t count = std::min(bytes.size(), MaxBytes);
    for (size_t i = 0; i < count; ++i) {
        text += fmt::format("{}{:02x}", (i != 0 && i % 4 == 0) ? " " : "", bytes[i]);
    }
    if (bytes.size() > MaxBytes) {
        text += fmt::format(" ..(+{})", bytes.size() - MaxBytes);
    }
    return text;
}

static void LogIoctlIo(HLERequestContext& ctx, const char* entry, DeviceFD fd, Ioctl command, NvResult result,
                       std::span<const u8> in, std::span<const u8> in_inline, std::span<const u8> out,
                       std::span<const u8> out_inline) {
    static std::atomic<u32> logs{0};
    constexpr u32 MaxLogs = 2000;
    if (!IoctlIoOn() || logs.fetch_add(1, std::memory_order_relaxed) >= MaxLogs) {
        return;
    }
    LOG_ERROR(Service_NVDRV, "ioctlio {} fd={} ioctl={:08X} result={:#x} in=[{}] in_inline=[{}] out=[{}] out_inline=[{}]",
              entry, fd, command.raw, static_cast<u32>(result), IoctlHex(in), IoctlHex(in_inline), IoctlHex(out),
              IoctlHex(out_inline));
    constexpr u32 TsgUnbindChannel = 0xC0045402;
    if (command.raw != TsgUnbindChannel) {
        return;
    }
    auto& thread = ctx.GetThread();
    const auto& guest = thread.GetContext();
    auto& memory = thread.GetOwnerProcess()->GetMemory();
    constexpr u64 AddressMask = (1ULL << 40) - 1; // drops the PAC bits of a signed return address
    constexpr size_t MaxFrames = 32;
    std::string frames;
    u64 frame = guest.fp;
    for (size_t i = 0; i < MaxFrames && frame != 0 && memory.IsValidVirtualAddressRange(frame, 16); ++i) {
        frames += fmt::format(" {:#x}", memory.Read64(frame + 8) & AddressMask);
        frame = memory.Read64(frame);
    }
    LOG_ERROR(Service_NVDRV, "ioctlio tsg unbind from tid={} pc={:#x} lr={:#x} sp={:#x} fp={:#x} frames:{}",
              thread.GetThreadId(), guest.pc, guest.lr & AddressMask, guest.sp, guest.fp, frames);
}
#endif

void NVDRV::Ioctl1(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const auto fd = rp.Pop<DeviceFD>();
    const auto command = rp.PopRaw<Ioctl>();
    LOG_DEBUG(Service_NVDRV, "called fd={}, ioctl={:#08x}", fd, command.raw);

    if (!is_initialized) {
        ServiceError(ctx, NvResult::NotInitialized);
        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    // Check device
    output_buffer.resize_destructive(ctx.GetWriteBufferSize(0));
    const auto input_buffer = ctx.ReadBuffer(0);

    const auto nv_result = nvdrv->Ioctl1(fd, command, input_buffer, output_buffer);
#if NXN1X_DIAGNOSTICS
    LogFailedIoctl("Ioctl1", fd, command, nv_result);
    LogIoctlIo(ctx, "Ioctl1", fd, command, nv_result, input_buffer, {}, output_buffer, {});
#endif
    if (command.is_out != 0) {
        ctx.WriteBuffer(output_buffer);
    }

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(nv_result);
}

void NVDRV::Ioctl2(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const auto fd = rp.Pop<DeviceFD>();
    const auto command = rp.PopRaw<Ioctl>();
    LOG_DEBUG(Service_NVDRV, "called fd={}, ioctl={:#08x}", fd, command.raw);

    if (!is_initialized) {
        ServiceError(ctx, NvResult::NotInitialized);
        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    const auto input_buffer = ctx.ReadBuffer(0);
    const auto input_inlined_buffer = ctx.ReadBuffer(1);
    output_buffer.resize_destructive(ctx.GetWriteBufferSize(0));

    const auto nv_result =
        nvdrv->Ioctl2(fd, command, input_buffer, input_inlined_buffer, output_buffer);
#if NXN1X_DIAGNOSTICS
    LogFailedIoctl("Ioctl2", fd, command, nv_result);
    LogIoctlIo(ctx, "Ioctl2", fd, command, nv_result, input_buffer, input_inlined_buffer, output_buffer, {});
#endif
    if (command.is_out != 0) {
        ctx.WriteBuffer(output_buffer);
    }

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(nv_result);
}

void NVDRV::Ioctl3(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const auto fd = rp.Pop<DeviceFD>();
    const auto command = rp.PopRaw<Ioctl>();
    LOG_DEBUG(Service_NVDRV, "called fd={}, ioctl={:#08x}", fd, command.raw);

    if (!is_initialized) {
        ServiceError(ctx, NvResult::NotInitialized);
        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    const auto input_buffer = ctx.ReadBuffer(0);
    output_buffer.resize_destructive(ctx.GetWriteBufferSize(0));
    inline_output_buffer.resize_destructive(ctx.GetWriteBufferSize(1));

    const auto nv_result =
        nvdrv->Ioctl3(fd, command, input_buffer, output_buffer, inline_output_buffer);
#if NXN1X_DIAGNOSTICS
    LogFailedIoctl("Ioctl3", fd, command, nv_result);
    LogIoctlIo(ctx, "Ioctl3", fd, command, nv_result, input_buffer, {}, output_buffer, inline_output_buffer);
#endif
    if (command.is_out != 0) {
        ctx.WriteBuffer(output_buffer, 0);
        ctx.WriteBuffer(inline_output_buffer, 1);
    }

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(nv_result);
}

void NVDRV::Close(HLERequestContext& ctx) {
    LOG_DEBUG(Service_NVDRV, "called");

    if (!is_initialized) {
        ServiceError(ctx, NvResult::NotInitialized);
        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    IPC::RequestParser rp{ctx};
    const auto fd = rp.Pop<DeviceFD>();
    const auto result = nvdrv->Close(fd);

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(result);
}

void NVDRV::Initialize(HLERequestContext& ctx) {
    LOG_WARNING(Service_NVDRV, "(STUBBED) called");
    IPC::ResponseBuilder rb{ctx, 3};
    SCOPE_EXIT {
        rb.Push(ResultSuccess);
        rb.PushEnum(NvResult::Success);
    };

    if (is_initialized) {
        // No need to initialize again
        return;
    }

    IPC::RequestParser rp{ctx};
    const auto process_handle{ctx.GetCopyHandle(0)};
    // The transfer memory is lent to nvdrv as a work buffer since nvdrv is
    // unable to allocate as much memory on its own. For HLE it's unnecessary to handle it
    [[maybe_unused]] const auto transfer_memory_handle{ctx.GetCopyHandle(1)};
    [[maybe_unused]] const auto transfer_memory_size = rp.Pop<u32>();

    auto& container = nvdrv->GetContainer();
    auto process = ctx.GetObjectFromHandle<Kernel::KProcess>(process_handle);
    session_id = container.OpenSession(process.GetPointerUnsafe());

    is_initialized = true;
}

void NVDRV::InitializeForProcess(Kernel::KProcess* process) {
    if (is_initialized) {
        return;
    }
    session_id = nvdrv->GetContainer().OpenSession(process);
    is_initialized = true;
}

void NVDRV::QueryEvent(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const auto fd = rp.Pop<DeviceFD>();
    const auto event_id = rp.Pop<u32>();

    if (!is_initialized) {
        ServiceError(ctx, NvResult::NotInitialized);
        LOG_ERROR(Service_NVDRV, "NvServices is not initialized!");
        return;
    }

    Kernel::KEvent* event = nullptr;
    NvResult result = nvdrv->QueryEvent(fd, event_id, event);

    if (result == NvResult::Success) {
        IPC::ResponseBuilder rb{ctx, 3, 1};
        rb.Push(ResultSuccess);
        auto& readable_event = event->GetReadableEvent();
        rb.PushCopyObjects(ctx, readable_event);
        rb.PushEnum(NvResult::Success);
    } else {
        LOG_ERROR(Service_NVDRV, "Invalid event request!");
        IPC::ResponseBuilder rb{ctx, 3};
        rb.Push(ResultSuccess);
        rb.PushEnum(result);
    }
}

void NVDRV::SetAruid(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    pid = rp.Pop<u64>();
    LOG_WARNING(Service_NVDRV, "(STUBBED) called, pid={:#x}", pid);

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(NvResult::Success);
}

void NVDRV::SetGraphicsFirmwareMemoryMarginEnabled(HLERequestContext& ctx) {
    LOG_WARNING(Service_NVDRV, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 2};
    rb.Push(ResultSuccess);
}

void NVDRV::GetStatus(HLERequestContext& ctx) {
    LOG_WARNING(Service_NVDRV, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.PushEnum(NvResult::Success);
}

void NVDRV::DumpGraphicsMemoryInfo(HLERequestContext& ctx) {
    // According to SwitchBrew, this has no inputs and no outputs, so effectively does nothing on
    // retail hardware.
    LOG_DEBUG(Service_NVDRV, "called");

    IPC::ResponseBuilder rb{ctx, 2};
    rb.Push(ResultSuccess);
}

NVDRV::NVDRV(Core::System& system_, std::shared_ptr<Module> nvdrv_, const char* name)
    : ServiceFramework{system_, name}, nvdrv{std::move(nvdrv_)} {
    static const FunctionInfo functions[] = {
        {0, &NVDRV::Open, "Open"},
        {1, &NVDRV::Ioctl1, "Ioctl"},
        {2, &NVDRV::Close, "Close"},
        {3, &NVDRV::Initialize, "Initialize"},
        {4, &NVDRV::QueryEvent, "QueryEvent"},
        {5, nullptr, "MapSharedMem"},
        {6, &NVDRV::GetStatus, "GetStatus"},
        {7, nullptr, "SetAruidForTest"},
        {8, &NVDRV::SetAruid, "SetAruid"},
        {9, &NVDRV::DumpGraphicsMemoryInfo, "DumpGraphicsMemoryInfo"},
        {10, nullptr, "InitializeDevtools"},
        {11, &NVDRV::Ioctl2, "Ioctl2"},
        {12, &NVDRV::Ioctl3, "Ioctl3"},
        {13, &NVDRV::SetGraphicsFirmwareMemoryMarginEnabled,
         "SetGraphicsFirmwareMemoryMarginEnabled"},
    };
    RegisterHandlers(functions);
}

NVDRV::~NVDRV() {
    if (is_initialized) {
        auto& container = nvdrv->GetContainer();
        container.CloseSession(session_id);
    }
}

} // namespace Service::Nvidia
