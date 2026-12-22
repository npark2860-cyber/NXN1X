// The S gate can park a guest thread while the host finishes an NVN ticket.
#pragma once

#include <stdint.h>

// Same polling cadence and fallback budget as the present-return wait.
enum { NVN_GUEST_SLICE_NS = 1000000, NVN_GUEST_BUDGET_NS = 100000000 };

static inline int nvn_wait_fence_guest(uint64_t ticket, uint64_t timeout_ns,
                                      int (*wait_host)(uint64_t, uint64_t),
                                      int (*sleep_guest)(uint64_t), uint64_t (*clock_ns)(void)) {
    // Preserve polls and finite deadlines exactly. The host poll includes both
    // ticket publication and GPU completion with host writeback.
    if (!ticket || timeout_ns != UINT64_MAX || !sleep_guest)
        return wait_host(ticket, timeout_ns);
    if (wait_host(ticket, 0)) return 1;

    const uint64_t start = clock_ns();
    // No submission lock may span a guest switch. Bound early wakeups too,
    // including termination, when the guest sleep can return immediately.
    for (unsigned i = 0; i < NVN_GUEST_BUDGET_NS / NVN_GUEST_SLICE_NS; ++i) {
        if (!sleep_guest(NVN_GUEST_SLICE_NS)) break;
        if (wait_host(ticket, 0)) return 1;
        if (clock_ns() - start >= NVN_GUEST_BUDGET_NS) break;
    }
    return wait_host(ticket, timeout_ns);
}
