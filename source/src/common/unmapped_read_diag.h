// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

#ifdef _WIN32
extern "C" char __ImageBase;
extern "C" unsigned short RtlCaptureStackBackTrace(unsigned long frames_to_skip,
                                                   unsigned long frames_to_capture,
                                                   void** back_trace, unsigned long* hash);
#endif

// unmapdiag (NXN1X_UNMAPPED_READ_DIAG=1, log only, off by default): names what was being read
// when a device read hits unmapped pages. A reader that knows its object (a texture upload)
// declares it with a Scope on its own thread; every report also carries the host call stack as
// offsets into NXN1X.exe, for readers that declare nothing.
namespace Common::UnmappedReadDiag {

struct Reader {
    const char* what{};
    u64 address{};
    u64 size{};
    u32 width{};
    u32 height{};
    u32 depth{};
    u32 levels{};
    u32 layers{};
    u32 format{};
    u32 type{};
};

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("NXN1X_UNMAPPED_READ_DIAG");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

inline thread_local const Reader* current_reader{};

class Scope {
public:
    explicit Scope(const Reader& reader) : previous{current_reader} {
        if (Enabled()) {
            current_reader = &reader;
        }
    }
    ~Scope() {
        current_reader = previous;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    const Reader* previous;
};

// One line per read (start address), the first 48 of a run.
inline void Report(u64 unmapped_address, u64 start_address, u64 size) {
    if (!Enabled()) {
        return;
    }
    static std::atomic<u64> last_start{~0ULL};
    static std::atomic<u32> reports{0};
    if (last_start.exchange(start_address, std::memory_order_relaxed) == start_address) {
        return;
    }
    if (reports.fetch_add(1, std::memory_order_relaxed) >= 48) {
        return;
    }
    std::string stack;
#ifdef _WIN32
    void* frames[20]{};
    const unsigned short count = RtlCaptureStackBackTrace(1, 20, frames, nullptr);
    for (unsigned short i = 0; i < count; ++i) {
        stack += fmt::format(" {:#x}", static_cast<u64>(static_cast<const char*>(frames[i]) -
                                                        &__ImageBase));
    }
#endif
    if (const Reader* const reader = current_reader; reader != nullptr) {
        LOG_INFO(HW_Memory,
                 "unmapdiag: read at {:#x} +{:#x} hit unmapped {:#x}; reader {}: GPU address "
                 "{:#x} +{:#x}, {}x{}x{}, {} levels, {} layers, format {}, type {}; stack{}",
                 start_address, size, unmapped_address, reader->what, reader->address,
                 reader->size, reader->width, reader->height, reader->depth, reader->levels,
                 reader->layers, reader->format, reader->type, stack);
    } else {
        LOG_INFO(HW_Memory,
                 "unmapdiag: read at {:#x} +{:#x} hit unmapped {:#x}; reader not declared; stack{}",
                 start_address, size, unmapped_address, stack);
    }
}

} // namespace Common::UnmappedReadDiag
