// Standalone NVN2 queue test. Use hle_nvn.c's include paths and a CPU recorder
// in place of Vulkan so a missed wait is deterministic.
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "nvn_obj.h"
#include "nvn_event_index.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure at %d: %s\n", __LINE__, #x); exit(1); } } while (0)
typedef struct { int ll, n; uint64_t serial, api, *h; nvn_event_index events; } s46_job;
static _Atomic int g_event_pending, g_event_waits;
static _Atomic uint64_t g_replaying_job;
static uint64_t g_s46_rd[12], g_nvn_fs_ticket, done, sent, commits[16], trace[32];
static int g_nvn_fs_skip, dm_host_work, used;
static uint64_t vk_fence_done(void) { return done; }
uint64_t vk_fence_next(void) { return sent + 1; }
static uint64_t mtl_last_fence(void) { return sent; }
static uint64_t mtl_sub_commit(void) { return ++sent; }
static void api_committed(uint64_t ticket, uint64_t fence) {
    CHECK(ticket < 16 && !commits[ticket] && fence);
    commits[ticket] = fence;
}
static void nvn_submit_free(int n, uint64_t *h) {
    for (int i = 0; i < n; ++i) free((void *)(uintptr_t)h[i]);
    free(h);
}
void mtl_exec(const uint8_t *list) {
    for (;;) {
        op_hdr hd; memcpy(&hd, list, 8);
        if (hd.op == OP_END) break;
        CHECK(hd.op == OP_PIECE && hd.size == 24);
        p_piece pc; memcpy(&pc, list + 8, 16);
        for (uint64_t i = 0; i < pc.len; i += hd.size) {
            const uint8_t *at = (const uint8_t *)(uintptr_t)pc.addr + i;
            CHECK(nvn_piece_next(at, pc.len-i, &hd) == 1);
            if (hd.op == OP_BARRIER) {
                CHECK(used < 32);
                memcpy(&trace[used++], at + 8, 8);
            }
        }
        list += 24;
    }
}
#define die(msg) abort()
#define LOG(...) ((void)0)
#define now_ns() 0
#define mtl_queue_activate(...) ((void)0)
#define mtl_set_queue_origin_lower_left(...) ((void)0)
#define mtl_sub_begin() ((void)0)
#define nvn_ft_poll() ((void)0)
#define mtl_sub_index(...) ((void)0)
#define mtl_exec_rest(...) ((void)0)
#define nvn_cap_submit(...) ((void)0)
#define s46_mark(...) ((void)0)
#define dm_host_mutex_lock(...) ((void)0)
#define pthread_mutex_unlock(...) ((void)0)
#define mtl_prepare() ((void)0)
#define gfx_enter() ((void)0)
#define gfx_leave() ((void)0)
#include "nvn_event_replay.inc"

typedef struct { op_hdr hdr; uint64_t payload; uint32_t mode, value; } record;
#define STEP(id) {{OP_BARRIER, 24},id,0,0}
#define EVENT(op, w, m, v) {{op, 24},(uintptr_t)&(w),m,v}
#define LEN(a) (sizeof(a)/sizeof((a)[0]))
static uint64_t handle(record *data, size_t n) {
    uint8_t *list = malloc(32);
    op_hdr start = {OP_PIECE,24}, end = {OP_END,8};
    p_piece pc = {(uintptr_t)data,n*sizeof *data};
    memcpy(list,&start,8); memcpy(list+8,&pc,16); memcpy(list+24,&end,8);
    return (uintptr_t)list;
}
static void submit(int queue, int api, uint64_t first, uint64_t second) {
    s46_job job = {.serial=queue,.api=api,.n=second?2:1,.h=calloc(2,sizeof(uint64_t))};
    job.h[0]=first; job.h[1]=second;
    job.events.indexed = getenv("TEST_EVENT_INDEX") != NULL;
    for (int i = 0; job.events.indexed && i < job.n; ++i) {
        const uint8_t *piece = (const uint8_t *)(uintptr_t)job.h[i];
        p_piece pc; memcpy(&pc, piece + 8, sizeof pc);
        const record *data = (const record *)(uintptr_t)pc.addr;
        for (size_t k = 0; k < pc.len / sizeof *data; ++k)
            if (data[k].hdr.op == OP_SIGNAL_EVENT || data[k].hdr.op == OP_WAIT_EVENT)
                nvn_event_note(&job.events, piece, (const uint8_t *)&data[k]);
    }
    replay_submit(job, api & 1, NULL);
}
int main(void) {
    CHECK(ev_predicate(0, NVN_EVENT_WAIT_MODE_GEQUAL_WRAP, UINT32_MAX));
    CHECK(!ev_predicate(UINT32_MAX, NVN_EVENT_WAIT_MODE_GEQUAL_WRAP, 0));
    CHECK(!ev_predicate(0x80000000u, NVN_EVENT_WAIT_MODE_GEQUAL_WRAP, 0));
    CHECK(!ev_predicate(2, NVN_EVENT_WAIT_MODE_EQUAL, 1));
    g_event_waits = 1;
    uint32_t upload=0, ack=0, cpu=0, stale=1;
    record a[]={STEP(1), EVENT(OP_WAIT_EVENT,upload,1,195), STEP(3),
                EVENT(OP_SIGNAL_EVENT,ack,0,1), EVENT(OP_WAIT_EVENT,upload,1,300), STEP(5)};
    record b[]={STEP(6)};
    record c[]={STEP(2), EVENT(OP_SIGNAL_EVENT,upload,0,237), EVENT(OP_WAIT_EVENT,ack,0,1)};
    record d[]={STEP(4), EVENT(OP_SIGNAL_EVENT,upload,0,300)};
    submit(2,1,handle(a,LEN(a)),0);
    submit(2,2,handle(b,LEN(b)),0);
    CHECK(used==1 && !commits[1] && !commits[2]);
    submit(1,3,handle(c,LEN(c)),handle(d,LEN(d)));
    CHECK(used==6 && commits[3]<commits[1] && commits[1]<commits[2] && !event_jobs);
    record reset[]={EVENT(OP_SIGNAL_EVENT,stale,0,0)};
    record wait[]={EVENT(OP_WAIT_EVENT,stale,0,1), STEP(7), EVENT(OP_WAIT_EVENT,cpu,0,1)};
    record add[]={EVENT(OP_SIGNAL_EVENT,stale,1,1)};
    submit(1,4,handle(reset,1),0);
    submit(2,5,handle(wait,LEN(wait)),0);
    CHECK(used==6 && !commits[5]);
    submit(1,6,handle(add,1),0);
    CHECK(used==7 && !commits[5]);
    cpu=1; ev_resume();
    CHECK(commits[5] && !event_jobs && !g_event_pending);
    for (int i=0; i<used; ++i) CHECK(trace[i] == (uint64_t)(i+1));
    done=sent; ev_forget(1); CHECK(!event_writes);
    cpu=0; submit(2,7,handle(wait,LEN(wait)),0);
    CHECK(event_jobs && g_event_pending);
    ev_forget(0);
    CHECK(!event_jobs && !event_writes && !g_event_pending && !g_event_waits);
    puts("PASS: two-way queue waits, submission order, wrap, CPU signal, reset, add, completion and drain");
    return 0;
}
