// Standalone NVN2 queue test. Use hle_nvn.c's include paths and a CPU recorder
// in place of Vulkan so a missed wait is deterministic.
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "nvn_obj.h"
#include "nvn_event_index.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failure at %d: %s\n", __LINE__, #x); exit(1); } } while (0)
typedef struct { int ll, n; uint64_t serial, api, wait_api, *h; nvn_event_index events; } s46_job;
static _Atomic int g_event_pending, g_event_waits;
static _Atomic uint64_t g_replaying_job;
static uint64_t g_s46_rd[12], g_nvn_fs_ticket, done, sent, commits[40], trace[32];
static int g_nvn_fs_skip, dm_host_work, used;
static uint64_t vk_fence_done(void) { return done; }
uint64_t vk_fence_next(void) { return sent + 1; }
static uint64_t mtl_last_fence(void) { return sent; }
static uint64_t mtl_sub_commit(void) { return ++sent; }
static void api_committed(uint64_t ticket, uint64_t fence) {
    CHECK(ticket < 40 && !commits[ticket] && fence);
    commits[ticket] = fence;
}
static void mtl_tex_job_begin(uint64_t job) { CHECK(job && g_replaying_job == job); }
static uint64_t nvn_pending_reader(uint64_t after, uint64_t through) {
    CHECK(after + 1 == through && through < 40);
    return commits[through] ? 0 : through;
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

static uint64_t images[8], at_step[8];
static unsigned shown;
static void observe(const s46_job *j, const tex_t *t) {
    (void)j;
    CHECK(shown < LEN(images));
    images[shown] = t ? t->serial : 0;
    at_step[shown++] = used ? trace[used-1] : 0;
}
static void test_present_order(void) {
    uint32_t gate = 0, gate2 = 0;
    record first[] = {STEP(10), EVENT(OP_WAIT_EVENT,gate,0,1), STEP(20)};
    record second[] = {EVENT(OP_WAIT_EVENT,gate2,0,1), STEP(30)};
    record next[] = {STEP(40)};
    record signal[] = {EVENT(OP_SIGNAL_EVENT,gate,0,1)};
    const s46_job a = {.serial=1}, b = {.serial=2};
    tex_t image = {.serial=101};

    g_event_waits = 1;
    submit(1,8,handle(first,LEN(first)),0);
    ev_present(&b,&image,observe);  // an unrelated queue has no dependency
    CHECK(shown==1 && at_step[0]==10);
    submit(1,9,handle(second,LEN(second)),0);
    image.serial=102;
    ev_present(&a,&image,observe);
    image.serial=103;
    ev_present(&b,&image,observe);  // keep ticket order, but let B signal A
    image.serial=104;
    submit(1,10,handle(next,LEN(next)),0);
    submit(2,11,handle(signal,LEN(signal)),0);
    CHECK(shown==1 && commits[8] && !commits[9] && !commits[10]);
    gate2=1;
    ev_resume();
    CHECK(shown==3 && images[1]==102 && images[2]==103);
    CHECK(at_step[1]==30 && at_step[2]==30 && trace[used-1]==40);
    CHECK(!event_presents && !g_event_pending);
    done=sent;
    ev_forget(0);

    // A queue cancellation retires the ticket without showing stale data.
    // A whole-session drain must not call the compositor at all.
    g_event_waits=1;
    gate=0;
    submit(1,12,handle(first,LEN(first)),0);
    ev_present(&a,&image,observe);
    ev_present(&b,&image,observe);
    CHECK(ev_forget(1)==0 && shown==5 && !images[3] && images[4]==104);
    submit(1,13,handle(first,LEN(first)),0);
    ev_present(&a,&image,observe);
    CHECK(ev_forget(0)==1 && shown==5 && !event_presents && !event_jobs);
}

static void wait_for(int queue, int api, int predecessor) {
    s46_job job = {.serial=queue, .api=api, .wait_api=predecessor};
    replay_submit(job, api & 1, NULL);
}

static void test_queue_sync(void) {
    uint32_t x=0, y=0;
    record a[]={STEP(61), EVENT(OP_WAIT_EVENT,x,0,1), STEP(62)};
    record b[]={EVENT(OP_WAIT_EVENT,y,0,1), STEP(63)};
    record draw[]={STEP(64)};
    record release[]={EVENT(OP_SIGNAL_EVENT,x,0,1)};
    tex_t image = {.serial=201};
    const s46_job display = {.serial=4};

    // Two fences, then a third queue waiting on the wait itself. Signal
    // the second fence first. Neither a partial commit nor a later ticket
    // may release the dependent draw or its present.
    used=shown=0;
    g_event_waits=1;
    submit(1,14,handle(a,LEN(a)),0);
    submit(2,15,handle(b,LEN(b)),0);
    wait_for(3,16,14);
    wait_for(3,17,15);
    wait_for(4,18,17);
    submit(4,19,handle(draw,LEN(draw)),0);
    ev_present(&display,&image,observe);
    CHECK(used==1 && trace[0]==61 && !shown && !commits[14]);
    y=1; ev_resume();
    CHECK(used==2 && trace[1]==63 && commits[15] && !commits[17] && !shown);
    submit(5,20,handle(release,LEN(release)),0);
    CHECK(used==4 && trace[2]==62 && trace[3]==64 && !event_jobs);
    CHECK(commits[16]==commits[14] && commits[17]==commits[16] && commits[18]==commits[17]);
    CHECK(commits[19]>commits[18] && shown==1 && images[0]==201 && at_step[0]==64);
    done=sent; ev_forget(0);

    // A cancelled producer cannot silently release dependent work. A
    // separate queue can still signal, present and finish.
    used=shown=0; g_event_waits=1; x=y=0;
    submit(1,21,handle(a,LEN(a)),0);
    wait_for(3,22,21);
    wait_for(4,23,22);
    submit(4,24,handle(draw,LEN(draw)),0);
    ev_present(&display,&image,observe);
    submit(2,25,handle(b,LEN(b)),0);
    ev_present(&(s46_job){.serial=2},&image,observe);
    CHECK(!shown && used==1);
    CHECK(!ev_forget(1) && shown==1 && !images[0] && used==1 && commits[24] && !commits[25]);
    y=1; ev_resume();
    CHECK(shown==2 && images[1]==201 && used==2 && trace[1]==63 && !event_jobs);
    done=sent; ev_forget(0);
    CHECK(!g_replaying_job && !g_event_pending && !event_presents);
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
    test_present_order();
    puts("PASS: queue-local presentation dependencies, ticket order, cancellation and shutdown");
    test_queue_sync();
    puts("PASS: multiple queue fences, transitive waits, independent signals, cascade cancellation");
    return 0;
}
