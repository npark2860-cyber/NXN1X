// Run with python -B modules/nvn_sw2/tests/test_gmem_map.py on Windows ARM64.
// Compile this unit in place of gfx_vk_core.c and
// again with GMEM_TEST_DEVICE in place of gfx_vk_exec.c. The latter reuses
// the existing Vulkan device fixture and Khronos synchronization validation.
#if defined(GMEM_TEST_DEVICE)
#define main dlssmap_fixture_main
#include "../dm/windows/tests/dlssmap_sample_vulkan_test.c"
#undef main
void gmem_test_device(void) {
    nvnh_set_nvn2(1, NULL, NULL, 0);
    attach_vulkan();
}
unsigned gmem_test_errors(void) { return __atomic_load_n(&validation_errors, __ATOMIC_RELAXED); }
#else
// Stop just after the caller captured the old buffer and memory, before its
// normal view retirement. No Vulkan handles are fabricated or freed twice.
#define vk_tbuf_forget gmem_test_before_forget
#include "../dm/windows/gfx_vk_core.c"
#undef vk_tbuf_forget
#include <windows.h>
#include <stdio.h>

void vk_tbuf_forget(VkBuffer);
void gmem_test_device(void);
unsigned gmem_test_errors(void);
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"FAIL %d %s\n",__LINE__,#x); fflush(NULL); ExitProcess(2); } } while (0)

static HANDLE captured, competing, resume_first, published;
static VkBuffer old_buffer;
static volatile LONG captures;
static _Thread_local int lookup_id;

void gmem_test_before_forget(VkBuffer buffer) {
    if (old_buffer && buffer == old_buffer) {
        InterlockedIncrement(&captures);
        if (lookup_id == 1) {
            SetEvent(captured);
            REQUIRE(WaitForSingleObject(resume_first, 5000) == WAIT_OBJECT_0);
        } else if (lookup_id == 2) {
            SetEvent(competing);
            REQUIRE(WaitForSingleObject(published, 5000) == WAIT_OBJECT_0);
        }
    }
    vk_tbuf_forget(buffer);
}

typedef struct { int id; HANDLE start, entered; VkBuffer result; VkDeviceSize bytes; } lookup;
static DWORD WINAPI run_lookup(void *ctx) {
    lookup *q = ctx;
    lookup_id = q->id;
    if (q->start) REQUIRE(WaitForSingleObject(q->start, 5000) == WAIT_OBJECT_0);
    if (q->entered) SetEvent(q->entered);
    REQUIRE(vk_gmem_map(&q->result, &q->bytes));
    if (lookup_id == 1 && old_buffer) SetEvent(published);
    return 0;
}

static void next_generation(void) {
    pool_wrlock();
    __atomic_add_fetch(&g_pool_gen, 1, __ATOMIC_RELEASE);
    pool_unlock();
}

static void check_round(lookup *q, int count, VkBuffer old, VkDeviceMemory mem, uint64_t builds, VkDeviceSize bytes) {
    vksub_t *s = cur();
    REQUIRE(s->ndf == 1);
    REQUIRE(s->df[0].kind == 0 && s->df[0].a == (void *)old && s->df[0].b == (void *)mem);
    REQUIRE(g_gmem_buf && g_gmem_buf != old && g_gmem_mem && g_gmem_mem != mem);
    REQUIRE(g_gmem_rebuilds == builds + 1);
    for (int k = 0; k < count; ++k) REQUIRE(q[k].result == g_gmem_buf && q[k].bytes == bytes);
    VkBuffer cached = VK_NULL_HANDLE;
    VkDeviceSize size;
    REQUIRE(vk_gmem_map(&cached,&size) && cached == g_gmem_buf && size == bytes);
    REQUIRE(s->ndf == 1 && g_gmem_rebuilds == builds + 1);
    // This test only builds CPU-populated tables. None are submitted to a GPU.
    REQUIRE(slot_release_deferred(s, UINT_MAX, 0) == 1 && s->ndf == 0);
}

// Keep the slot open, just as the replay thread does until workers join.
// First isolate lost appends with a preallocated array. Only after that
// succeeds exercise the normal growth path. Verify handles before freeing.
enum { WRITERS = 4, ITEMS = 512 };
static VkBuffer test_buffers[WRITERS][ITEMS];
static HANDLE append_start;
static volatile LONG waiting;
static DWORD WINAPI append_batch(void *arg) {
    VkBuffer *buffers = arg;
    if (InterlockedIncrement(&waiting) == WRITERS) SetEvent(append_start);
    REQUIRE(WaitForSingleObject(append_start, 10000) == WAIT_OBJECT_0);
    for (int i = 0; i < ITEMS; ++i) df_add(0, (void *)buffers[i], NULL);
    return 0;
}
static void check_appends(int preallocate) {
    const VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 256,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
    vksub_t *s = cur();
    REQUIRE(!s->ndf && !s->df);
    if (preallocate) {
        s->capdf = WRITERS * ITEMS;
        s->df = calloc(s->capdf, sizeof *s->df);
        REQUIRE(s->df);
    }
    waiting = 0;
    append_start = CreateEventW(NULL,TRUE,FALSE,NULL);
    REQUIRE(append_start);
    HANDLE thread[WRITERS];
    for (int i = 0; i < WRITERS; ++i) {
        for (int j = 0; j < ITEMS; ++j)
            REQUIRE(vkCreateBuffer(V.dev,&info,NULL,&test_buffers[i][j]) == VK_SUCCESS);
        thread[i] = CreateThread(NULL,0,append_batch,test_buffers[i],0,NULL);
        REQUIRE(thread[i]);
    }
    REQUIRE(WaitForMultipleObjects(WRITERS,thread,TRUE,10000) == WAIT_OBJECT_0);
    for (int i = 0; i < WRITERS; ++i) CloseHandle(thread[i]);
    CloseHandle(append_start);
    printf("GMEM parallel retirements: preallocated=%d expected=%d actual=%d\n",
           preallocate, WRITERS * ITEMS, s->ndf);
    REQUIRE(s->ndf == WRITERS * ITEMS);
    for (int i = 0; i < WRITERS; ++i) for (int j = 0; j < ITEMS; ++j) {
        int found = 0;
        for (int k = 0; k < s->ndf; ++k)
            if (!s->df[k].kind && s->df[k].a == (void *)test_buffers[i][j] && !s->df[k].b) ++found;
        REQUIRE(found == 1);
    }
    REQUIRE(slot_release_deferred(s,UINT_MAX,0) == WRITERS * ITEMS && s->ndf == 0);
    free(s->df);
    s->df = NULL;
    s->capdf = 0;
}

static void check_pool_growth(void) {
    // No GPU allocations. Exercise the real registry across the former 16K limit
    // and the 16-bit index boundary, with a cached pointer from the first block.
    REQUIRE(!g_npool && !g_pool_indexed);
    vkpool_t *first = NULL;
    pool_wrlock();
    const int count = 65537;
    for (int i = 0; i < count; ++i) {
        vkpool_t *p = pool_next_slot();
        if (!i) first = p;
        p->lo = 0x10000ull + 0x2000ull * i;
        p->hi = p->lo + 0x1000;
        ++g_npool;
        pool_ord_make();
    }
    REQUIRE(first == pool_at(0) && first->lo == 0x10000);
    REQUIRE(g_pool_ord[count - 1] == count - 1);
    REQUIRE(g_pool_max_hi == pool_at(count - 1)->hi);
    vkpool_t *overlap = pool_next_slot();
    overlap->lo = first->lo + 0x800;
    overlap->hi = first->lo + 0x3000;
    ++g_npool;
    pool_ord_make();
    REQUIRE(pool_slot_at(0)->overlaps && pool_slot_at(1)->overlaps);
    REQUIRE(g_pool_ord[1] == count && g_pool_pmax_hi[1] == overlap->hi);
    REQUIRE(!pool_slot_at(2)->overlaps);
    --g_npool;
    *pool_at(1) = *pool_at(g_npool);
    pool_ord_remove(1);
    REQUIRE(g_pool_ord[1] == 1 && pool_slot_at(0)->overlaps);
    --g_npool;
    *pool_at(1) = *pool_at(g_npool);
    pool_ord_remove(1);
    REQUIRE(g_pool_ord[g_npool - 1] == 1 && !pool_slot_at(0)->overlaps);
    pool_unlock();
    REQUIRE(pool_find(first->lo, 0x1000) == first);
    REQUIRE(pool_find(pool_at(1)->lo, 0x1000) == pool_at(1));
    REQUIRE(!pool_find(first->hi, 1));
    pool_wrlock();
    g_npool = g_pool_indexed = 0;
    pool_ord_make();
    __atomic_fetch_add(&g_pool_gen, 1, __ATOMIC_RELEASE);
    pool_unlock();
    REQUIRE(!g_pool_max_hi && g_pool_min_lo == ~0ull);
}

static void check_page_mapping(void) {
    const uint64_t page = 0x1050000;
    const uint64_t delta = 0x400000000ull;
    const gmem_ent_t full = {page, page + 65536, delta};
    REQUIRE(gmem_page_base(&full, page) == page + delta);
    const gmem_ent_t larger = {page - 4096, page + 131072, delta};
    REQUIRE(gmem_page_base(&larger, page + 65536) == page + 65536 + delta);
    const gmem_ent_t partial[] = {
        {page, page + 65535, delta},
        {page + 1, page + 65536, delta},
        {page, page + 65536, delta + 4},
        {page, page + 65536, 0ull - page},
    };
    for (size_t i = 0; i < sizeof partial / sizeof *partial; ++i)
        REQUIRE(!gmem_page_base(&partial[i], page));

    // Virtual neighbors can only share a page shortcut when their physical
    // addresses are adjacent in the same order after compaction.
    gmem_ent_t runs[] = {{page, page + 4096, delta}, {page + 4096, page + 65536, delta + 65536}};
    REQUIRE(gmem_compact(runs, 2, 2) == 2);
    REQUIRE(!gmem_page_base(runs, page) && !gmem_page_base(runs + 1, page));
    runs[1].delta = delta;
    REQUIRE(gmem_compact(runs, 2, 2) == 1);
    REQUIRE(gmem_page_base(runs, page) == page + delta);
}

static void check_table_order(void) {
    gmem_ent_t ranges[] = {{60, 80, 1}, {10, 30, 2}, {40, 45, 3},
                           {0, 20, 4}, {30, 40, 2}, {45, 55, 3}, {70, 90, 5}};
    const gmem_ent_t expected[] = {{0, 20, 4}, {20, 40, 2}, {40, 55, 3},
                                   {60, 80, 1}, {80, 90, 5}};
    REQUIRE(gmem_compact(ranges, 7, 3) == 5);
    REQUIRE(!memcmp(ranges, expected, sizeof expected));
    gmem_ent_t equal[] = {{8, 12, 5}, {0, 8, 2}, {8, 12, 3}}, reference[3];
    memcpy(reference, equal, sizeof equal);
    qsort(reference, 3, sizeof *reference, gmem_ent_cmp);
    gmem_order(equal, 3, 1);
    REQUIRE(!memcmp(equal, reference, sizeof equal));
}

static void check_staging_reuse(void) {
    // After a scene change, neither of the two recurring readback sizes
    // matched the 16 buffers left by loading.
    s56_buf slots[16], small, large, next;
    REQUIRE(!g_s56_nkeep && !g_s56_keep_bytes);
    for (int i = 0; i < 16; ++i)
        REQUIRE(s56_buf_get(i < 14 ? 65536 : i == 14 ? 262144 : 524288, &slots[i]));
    vkCmdFillBuffer(vk_cmd(), slots[1].b, 0, 4, 0);
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < 16; ++i) s56_buf_put_locked(&slots[i], 0);
    pthread_mutex_unlock(&g_s56_mu);
    REQUIRE(s56_buf_get(2, &small) && small.b == slots[0].b);
    REQUIRE(s56_buf_get(115200, &large) && large.b == slots[14].b);
    REQUIRE(g_s56_keep_bytes == 13 * 65536 + 524288);
    pthread_mutex_lock(&g_s56_mu);
    s56_buf_put_locked(&small, 0);
    s56_buf_put_locked(&large, 0);
    pthread_mutex_unlock(&g_s56_mu);

    // The oldest buffer is referenced by the open submission. Its retirement
    // must follow the fence even though the cache needs its slot now.
    const int pending = cur()->ndf;
    REQUIRE(s56_buf_get(1u << 20, &next));
    REQUIRE(cur()->ndf == pending + 1);
    REQUIRE(cur()->df[pending].a == (void *)slots[1].b);
    REQUIRE(cur()->df[pending].b == (void *)slots[1].m);
    pthread_mutex_lock(&g_s56_mu);
    s56_buf_put_locked(&next, 0);
    pthread_mutex_unlock(&g_s56_mu);
    REQUIRE(s56_buf_get(1u << 20, &large) && large.b == next.b);
    vk_defer_free_buffer(large.b, large.m);
    REQUIRE(g_s56_nkeep == 15);
    for (int i = 0; i < 15; ++i) {
        REQUIRE(s56_buf_get(1, &small));
        vk_defer_free_buffer(small.b, small.m);
    }
    REQUIRE(!g_s56_nkeep && !g_s56_keep_bytes);

    // The byte limit can bind before the slot count.
    for (int i = 0; i < 4; ++i) REQUIRE(s56_buf_get(4u << 20, &slots[i]));
    pthread_mutex_lock(&g_s56_mu);
    for (int i = 0; i < 4; ++i) s56_buf_put_locked(&slots[i], 0);
    pthread_mutex_unlock(&g_s56_mu);
    REQUIRE(s56_buf_get(8u << 20, &large));
    REQUIRE(g_s56_nkeep == 2 && g_s56_keep_bytes == (8u << 20));
    vk_defer_free_buffer(large.b, large.m);
    for (int i = 0; i < 2; ++i) {
        REQUIRE(s56_buf_get(4u << 20, &small) && small.b == slots[i + 2].b);
        vk_defer_free_buffer(small.b, small.m);
    }
    REQUIRE(!g_s56_nkeep && !g_s56_keep_bytes);
    puts("GMEM staging: best fit, size accounting and deferred eviction passed");
}

int main(void) {
    check_table_order();
    check_page_mapping();
    check_pool_growth();
    gmem_test_device();
    REQUIRE(V.has_bda);
    mtl_sub_begin();
    REQUIRE(cur()->ndf == 0);
    check_appends(1);
    check_appends(0);
    VkDeviceSize bytes;
    REQUIRE(vk_gmem_map(&old_buffer, &bytes) && old_buffer);
    REQUIRE(bytes == (VkDeviceSize)DMSH_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY);
    VkDeviceMemory old_mem = g_gmem_mem;
    uint64_t builds = g_gmem_rebuilds;
    next_generation();
    captured = CreateEventW(NULL, TRUE, FALSE, NULL);
    competing = CreateEventW(NULL, TRUE, FALSE, NULL);
    resume_first = CreateEventW(NULL, TRUE, FALSE, NULL);
    published = CreateEventW(NULL, TRUE, FALSE, NULL);
    HANDLE started = CreateEventW(NULL, TRUE, FALSE, NULL);
    REQUIRE(captured && competing && resume_first && published && started);
    lookup q[2] = {{.id = 1}, {.id = 2, .entered = started}};
    HANDLE t1 = CreateThread(NULL, 0, run_lookup, q, 0, NULL);
    REQUIRE(t1 && WaitForSingleObject(captured, 5000) == WAIT_OBJECT_0);
    HANDLE t2 = CreateThread(NULL, 0, run_lookup, q+1, 0, NULL);
    REQUIRE(t2 && WaitForSingleObject(started, 5000) == WAIT_OBJECT_0);
    DWORD overlap = WaitForSingleObject(competing, 500);
    REQUIRE(overlap == WAIT_OBJECT_0 || overlap == WAIT_TIMEOUT);
    SetEvent(resume_first);
    REQUIRE(WaitForSingleObject(t1, 5000) == WAIT_OBJECT_0);
    REQUIRE(WaitForSingleObject(t2, 5000) == WAIT_OBJECT_0);
    CloseHandle(t1); CloseHandle(t2); CloseHandle(started);
    CloseHandle(captured); CloseHandle(competing); CloseHandle(resume_first); CloseHandle(published);
    printf("GMEM old=%p/%p bytes=%llu captures=%ld rebuilds=%llu pending=%d same_result=%d\n",
           (void *)old_buffer, (void *)old_mem, (unsigned long long)bytes, (long)captures,
           (unsigned long long)(g_gmem_rebuilds - builds), cur()->ndf, q[0].result == q[1].result);
    for (int i = 0; i < cur()->ndf; ++i)
        printf("GMEM df[%d]=%d %p/%p\n", i, cur()->df[i].kind, cur()->df[i].a, cur()->df[i].b);
    fflush(stdout);
    REQUIRE(captures == 1);
    check_round(q,2,old_buffer,old_mem,builds,bytes);
    old_buffer = VK_NULL_HANDLE;
    enum { ROUNDS = 64, READERS = 4 };
    for (int r = 0; r < ROUNDS; ++r) {
        VkBuffer old = g_gmem_buf;
        old_mem = g_gmem_mem; builds = g_gmem_rebuilds;
        next_generation();
        HANDLE start = CreateEventW(NULL, TRUE, FALSE, NULL), threads[READERS];
        REQUIRE(start);
        lookup many[READERS] = {0};
        for (int i = 0; i < READERS; ++i) {
            many[i].start = start;
            threads[i] = CreateThread(NULL, 0, run_lookup, &many[i], 0, NULL);
            REQUIRE(threads[i]);
        }
        SetEvent(start);
        REQUIRE(WaitForMultipleObjects(READERS,threads,TRUE,10000) == WAIT_OBJECT_0);
        for (int i = 0; i < READERS; ++i) CloseHandle(threads[i]);
        CloseHandle(start);
        check_round(many,READERS,old,old_mem,builds,bytes);
    }
    check_staging_reuse();
    REQUIRE(mtl_wait(mtl_sub_commit(), 2000000000ull));
    REQUIRE(!gmem_test_errors());
    printf("GMEM PASS %d rounds x %d readers, one retirement and one publication per change, validation errors 0\n", ROUNDS, READERS);
    fflush(NULL);
    ExitProcess(0);
}
#endif
