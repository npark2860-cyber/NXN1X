// Switch 2 NVN. Exercise the real wait policy without a Vulkan device.
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../nvn/nvn_guest_wait.h"

static struct {
    uint64_t elapsed, advance, last_timeout;
    unsigned polls, waits, sleeps, published, completed, refuse;
    int result, in_host;
} state;

static void reset(void) {
    memset(&state, 0, sizeof state);
    state.advance = NVN_GUEST_SLICE_NS;
    state.completed = UINT32_MAX;
}

static uint64_t clock_ns(void) { return state.elapsed; }

static int wait_host(uint64_t ticket, uint64_t timeout) {
    assert(ticket == 7 || !ticket);
    state.in_host = 1;
    state.last_timeout = timeout;
    if (timeout) ++state.waits;
    else ++state.polls;
    state.in_host = 0;
    return !ticket || (timeout ? state.result :
           state.sleeps >= state.published && state.sleeps >= state.completed);
}

static int sleep_guest(uint64_t ns) {
    assert(!state.in_host && ns == NVN_GUEST_SLICE_NS);
    state.elapsed += state.advance;
    return ++state.sleeps != state.refuse;
}

static int run(uint64_t timeout) {
    return nvn_wait_fence_guest(7, timeout, wait_host, sleep_guest, clock_ns);
}

int main(void) {
    reset();
    assert(nvn_wait_fence_guest(0, UINT64_MAX, wait_host, sleep_guest, clock_ns));
    assert(!state.sleeps);
    reset();
    assert(!run(0) && state.polls == 1 && !state.sleeps);
    assert(!run(40000000) && state.last_timeout == 40000000 && !state.sleeps);
    assert(!nvn_wait_fence_guest(7, UINT64_MAX, wait_host, NULL, clock_ns));
    assert(state.waits == 2 && state.polls == 1);

    reset();
    state.completed = 0;
    assert(run(UINT64_MAX) && state.polls == 1 && !state.sleeps && !state.waits);
    reset();
    state.published = 2;
    state.completed = 5;
    assert(run(UINT64_MAX) && state.sleeps == 5 && !state.waits);

    reset();
    state.refuse = 1;
    assert(!run(UINT64_MAX) && state.sleeps == 1 && state.waits == 1);
    reset();
    state.refuse = 2;
    state.result = 1;
    assert(run(UINT64_MAX) && state.sleeps == 2 && state.waits == 1);

    reset();
    state.advance = NVN_GUEST_BUDGET_NS;
    assert(!run(UINT64_MAX) && state.sleeps == 1 && state.waits == 1);
    reset();
    state.advance = 0; // Repeated immediate wakeups must fall back to the host.
    assert(!run(UINT64_MAX) && state.waits == 1 && state.last_timeout == UINT64_MAX);
    assert(state.sleeps == NVN_GUEST_BUDGET_NS / NVN_GUEST_SLICE_NS);
    puts("Switch 2 guest fence wait PASS");
}
