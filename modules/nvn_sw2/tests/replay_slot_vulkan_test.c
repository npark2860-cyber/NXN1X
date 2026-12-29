// ARM64 NVN2 regression fixture. Link like index_span_vulkan_test.c with
// automatic FG collection enabled in the host stub, no worker override.
// Also exercise an explicitly fixed 6/12-slot ring via DM_VK_NSLOT.
#define NVN_TEST_MESH_ARGS 1
#define main dlssmap_fixture_main
#include "../dm/windows/tests/dlssmap_sample_vulkan_test.c"
#undef main

void mtl_sub_begin(void);
uint64_t mtl_sub_commit(void);
static uint8_t *memory;
static vkpool_t *pool;
static vkshader_t vs = {.key = 0x123, .eden_sw = 1};
static vkshader_t ms = {.key = 0x456, .eden_sw = 1, .stage = 7};
static vkshader_t *fragment;
typedef struct { op_hdr h; p_draw_idx d; } elem;
typedef struct { op_hdr h; p_draw d; } task;
enum { RUN = 64 };
static struct { elem records[RUN]; op_hdr end; } indexed;
static struct { task records[RUN]; op_hdr end; } meshes;

static void records_init(void) {
    const uint64_t base = (uintptr_t)memory;
    for (unsigned i = 0; i < RUN; ++i) {
        indexed.records[i] = (elem){{OP_DRAW_IDX, sizeof(elem)},
            {.prim = 4, .itype = 2, .ibuf = base + 4096, .ind = base + 20*i, .mdi_cnt = base + 2048 + 4*i}};
        meshes.records[i] = (task){{OP_DRAW, sizeof(task)},
            {.prim = DM_PRIM_MESH_TASKS, .ind = base + 16*i, .mesh_3d = 1}};
    }
    indexed.end = meshes.end = (op_hdr){OP_END, sizeof(op_hdr)};
}

// Exercise inherited depth with a resident, already resolved target. Do not
// require the graphics compiler or observe guest data from a worker.
static unsigned eligible(const void *list, int mesh, int dt, int acquired) {
    const op_hdr end = {OP_END, sizeof end};
    memset(&S, 0, sizeof S);
    S.sh[mesh ? 4 : 0] = mesh ? &ms : &vs;
    S.sh[1] = fragment;
    S.rt_has_dep = 1;
    S.ds.dt = dt;
    g_sd.mode = 3;
    seg_dry((const uint8_t *)&end);
    static const vkimg_t depth = {.fmt = VK_FORMAT_D32_SFLOAT, .aspect = VK_IMAGE_ASPECT_DEPTH_BIT};
    g_sd.pk_ok = 1;
    g_sd.pk_im = &depth;
    g_sd.rec = 0;
    seg_dry_list(list, NULL, 0);
    CHECK(g_sd.ok);
    g_seg_dec = g_sd.dec;
    g_seg_flow = g_sd.flow;
    fg_auto.camera = acquired;
    fg_auto.frame = g_tex_frame + 1;
    unsigned draws = 0;
    for (unsigned i = 0; i < g_sd.nseg; ++i) {
        seg_desc *s = &g_sd.seg[i];
        if (!seg_par_why(s, WR_FG)) {
            CHECK(!mesh || s->has_bar);
            CHECK(seg_par_why(s, WR_DIAG | WR_FG) & WR_DIAG);
            draws += s->ndraw;
        }
    }
    g_seg_flow = NULL;
    g_seg_dec = NULL;
    fg_auto.camera = 0;
    memset(&S, 0, sizeof S);
    return draws;
}

static void test_classification(void) {
    CHECK(nvn_fg_collecting() && !nvn_fg_get_profile());
    const unsigned a = eligible(&indexed, 0, 0, 0);
    const unsigned b = eligible(&meshes, 1, 1, 0);
    printf("REPLAY eligible indexed %u/%d mesh %u/%d\n", a, RUN, b, RUN);
#ifdef BEFORE
    CHECK(!a && !b);
#else
    CHECK(a == RUN && b == RUN);
    CHECK(!eligible(&indexed, 0, 1, 0));   // actual observation
    CHECK(!eligible(&indexed, 0, 0, 1));   // automatic pass-level motion
    CHECK(!eligible(&meshes, 1, 1, 1));
    const uint64_t address = indexed.records[0].d.ind;
    for (int i = 0; i < RUN; ++i) {
        indexed.records[i].d.mdi_i = i;
        indexed.records[i].d.mdi_cnt = indexed.records[0].d.mdi_cnt;
    }
    CHECK(eligible(&indexed, 0, 0, 0) == RUN);
    CHECK(g_sd.nseg == 1 && g_sd.seg[0].ncb == 1);
    indexed.records[1].d.ind = address + 16;
    CHECK(!eligible(&indexed, 0, 0, 0));
    records_init();
    for (unsigned i = 0; i < RUN; ++i) indexed.records[i].d.mdi_cnt++;
    CHECK(!eligible(&indexed, 0, 0, 0));
    records_init();
    indexed.records[RUN-1].d.mdi_cnt = pool->hi;
    CHECK(eligible(&indexed, 0, 0, 0) == RUN-1);  // retain valid prefix
    records_init();
    for (unsigned i = 0; i < RUN; ++i) meshes.records[i].d.ind = pool->hi - 8;
    CHECK(!eligible(&meshes, 1, 1, 0)); // 3D needs a full 12 bytes
    for (unsigned i = 0; i < RUN; ++i) meshes.records[i].d.mesh_3d = 0;
    CHECK(eligible(&meshes, 1, 1, 0) == RUN);
    records_init();
    vs.eden_sw = 2;
    CHECK(!eligible(&indexed, 0, 0, 0)); // storage write
    vs.eden_sw = 1;
    // A learned staging binding blocks ordinary draws. Inline GPU-count
    // calls with the same shader have no window and must still track writes.
    static vkshader_t fs = {.key = 0x567, .eden_sw = 3, .fst_state = 1, .fst_n = 1};
    fragment = &fs;
    CHECK(fst_prog(&fs));
    CHECK(eligible(&indexed, 0, 0, 0) == RUN);
    CHECK(g_sd.seg[0].has_ssbo_w);
    CHECK(!eligible(&indexed, 0, 1, 0));
    CHECK(!eligible(&indexed, 0, 0, 1));
    for (unsigned i = 0; i < RUN; ++i) indexed.records[i].d.mdi_cnt = 0;
    CHECK(!eligible(&indexed, 0, 0, 0));
    records_init();
    for (unsigned i = 0; i < RUN; ++i) indexed.records[i].d.mdi_cnt++;
    CHECK(!eligible(&indexed, 0, 0, 0));
    records_init();
    fragment = NULL;

    const typeof(g_st_ser) serial = g_st_ser;
    const typeof(g_pst) parallel = g_pst;
    indexed.records[11].h = indexed.end;
    g_st_ser.draw_ind_n = 915;
    g_st_ser.draw_ind_ns = 42150000;
    g_pst.handed = 13;
    g_pst.handout_ns = 900000;
    g_pst.wait_ns = 3300000;
    CHECK(eligible(&indexed, 0, 0, 0) == 11);
    CHECK(g_sd.seg[0].indirect_heads == 11);
    CHECK(!eligible(&indexed, 0, 1, 0));
    g_pst.wait_ns = 12000000;
    CHECK(!eligible(&indexed, 0, 0, 0));
    g_pst.wait_ns = 3300000;
    for (unsigned i = 1; i < 11; ++i) {
        indexed.records[i].d.mdi_i = i;
        indexed.records[i].d.mdi_cnt = indexed.records[0].d.mdi_cnt;
    }
    CHECK(!eligible(&indexed, 0, 0, 0)); // one call with ten followers
    g_st_ser = serial;
    g_pst = parallel;
    records_init();
#endif
}

// Hold the real queue. The CPU can fill the unused physical half of the
// ring during one present. A different present must wait for logical i-6.
static VkSemaphore gate;
static DWORD WINAPI signal_later(void *arg) {
    Sleep(200);
    release_queue((VkSemaphore)arg);
    return 0;
}
static void test_slots(void) {
    const char *env = getenv("DM_VK_NSLOT");
    const int fixed = env && *env ? atoi(env) : 0;
    int capacity = fixed ? fixed : 12;
#ifdef BEFORE
    if (!fixed) capacity = 6;
#endif
    for (int pass = 0; pass < 2; ++pass) {
        g_tex_frame += 1;
        gate = hold_queue();
        HANDLE signal = CreateThread(NULL, 0, signal_later, (void *)gate, 0, NULL);
        CHECK(signal);
        VkSemaphore second = VK_NULL_HANDLE;
        unsigned used = 0;
        int count = capacity;
        uint64_t first = 0, last = 0, previous[12];
        for (int i = 0; i < count; ++i) {
            if (pass && i == 6 && !fixed) second = hold_queue();
            mtl_sub_begin();
            int slot = vk_sub_slot();
            CHECK(slot >= 0 && slot < 12 && !(used & (1u << slot)));
            used |= 1u << slot;
            vkCmdFillBuffer(vk_cmd(), pool->buf, 8192 + i*4, 4, 0x5500 + pass*64 + i);
            previous[i] = last = mtl_sub_commit();
            if (!i) first = last;
        }
        CHECK(vk_fence_done() < first);
        if (pass) ++g_tex_frame;
        if (second) {
            // The original physical half is free. The newer occupants of
            // those same logical positions have yet to pass their fence.
            CHECK(mtl_wait(previous[5], 5000000000ull));
            CHECK(WaitForSingleObject(signal, 3000) == WAIT_OBJECT_0);
            CloseHandle(signal);
            CHECK(vk_fence_done() < previous[6]);
            signal = CreateThread(NULL, 0, signal_later, (void *)second, 0, NULL);
            CHECK(signal);
        }
        mtl_sub_begin();   // blocked until the signal thread releases the queue
        CHECK(vk_fence_done() >= previous[pass && !fixed ? count - 6 : 0]);
        CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull));
        CHECK(WaitForSingleObject(signal, 3000) == WAIT_OBJECT_0);
        CloseHandle(signal);
        if (second) destroy_semaphore(V.dev, second, NULL);
        destroy_semaphore(V.dev, gate, NULL);
        for (int i = 0; i < count; ++i)
            CHECK(*(uint32_t *)(memory + 8192 + i*4) == 0x5500u + pass*64 + i);
        printf("RING held %d unique slots mask %x, %s wait, data intact\n", count, used, pass ? "cross-frame" : "full");
    }
}

// The real semaphore succeeds first. Only its reported result is replaced,
// so no shader, GPU or driver fault is required to exercise the loss path.
static PFN_vkWaitSemaphores driver_wait;
static PFN_vkResetCommandBuffer driver_reset;
static uint64_t injected_fence, last_good;
static _Atomic unsigned after_error, resets;
static VkResult VKAPI_CALL report_loss(VkDevice device, const VkSemaphoreWaitInfo *info, uint64_t ns) {
    VkResult r = driver_wait(device, info, ns);
    if (r == VK_SUCCESS && info->semaphoreCount == 1 && info->pValues[0] == injected_fence) {
        atomic_store(&after_error, 1);
        return VK_ERROR_DEVICE_LOST;
    }
    return r;
}
static VkResult VKAPI_CALL count_resets(VkCommandBuffer cb, VkCommandBufferResetFlags flags) {
    if (atomic_load(&after_error)) atomic_fetch_add(&resets, 1);
    return driver_reset(cb, flags);
}
static void observed_loss(void) {
    printf("WAIT ERROR injected %llu last_good %llu done %llu resets %u validation errors %u message %s\n",
           (unsigned long long)injected_fence, (unsigned long long)last_good,
           (unsigned long long)vk_fence_done(), atomic_load(&resets), validation_errors, dm_fatal_msg);
    CHECK(atomic_load(&after_error) && !atomic_load(&resets));
    CHECK(vk_fence_done() == last_good && !validation_errors);
    CHECK(strstr(dm_fatal_msg, "vkWaitSemaphores") && strstr(dm_fatal_msg, "-4"));
    fflush(NULL);
    ExitProcess(0);
}
static void test_failed_wait(void) {
    last_good = vk_fence_done();
    injected_fence = last_good + 1;
    driver_wait = vkWaitSemaphores;
    driver_reset = vkResetCommandBuffer;
    vkWaitSemaphores = report_loss;
    vkResetCommandBuffer = count_resets;
    dm_fatal_hook = observed_loss;
    mtl_sub_begin();
    vkCmdFillBuffer(vk_cmd(), pool->buf, 4096, 4, 0xe147);
    uint64_t f = mtl_sub_commit();
    CHECK(f == injected_fence);
    int ok = mtl_wait(f, 5000000000ull);
    printf("WAIT ERROR incorrectly accepted %d injected %llu done %llu resets %u validation errors %u\n",ok,
           (unsigned long long)f,(unsigned long long)vk_fence_done(),atomic_load(&resets),validation_errors);
    fflush(NULL);
    ExitProcess(4);
}

int main(void) {
    nvnh_set_nvn2(1, NULL, NULL, 0);
    nvnh_set_title(0x0400C76024710000ull);
    attach_vulkan();
    const size_t n = 1u<<20;
    memory = VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(memory);
    mtl_pool_add(memory, n);
    g_tex_frame = 1;
    mtl_sub_begin();
    pool = vk_pool_of((uintptr_t)memory, n);
    CHECK(pool && pool->zero_copy && pool->lo == (uintptr_t)memory && vk_par_workers() == 6);
    records_init();
    test_classification();
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull));
    test_slots();
    if (getenv("TEST_FAILED_WAIT")) test_failed_wait();
    printf("TEST validation errors %u warnings %u\n", validation_errors, validation_warnings);
    fflush(NULL);
    ExitProcess(validation_errors ? 3 : 0);
}
