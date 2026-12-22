// Exercise mesh argument staging against the NVN2 command decoder and a real GPU.
#define NVN_TEST_MESH_ARGS 1
#define main dlssmap_fixture_main
#include "../dm/windows/tests/dlssmap_sample_vulkan_test.c"
#undef main

void mtl_sub_begin(void);
uint64_t mtl_sub_commit(void);

typedef struct { op_hdr h; p_draw d; } mesh_record;
static mesh_record records[70];

static void check_plan(const vkpool_t *pool) {
    mesh_xyz_batch plan = {0};
    g_xo_next = (const uint8_t *)records;
    g_xo_end = g_xo_next + sizeof records;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == MESH_XYZ_BATCH);
    CHECK(plan.copies[1].srcOffset == 32 && plan.copies[1].size == 12);
    g_xo_end = g_xo_next + 2 * sizeof *records - 1;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    g_xo_end = g_xo_next + 3 * sizeof *records;
    const mesh_record old = records[1];
    const unsigned stop[] = {OP_BARRIER, OP_UPDATE_UB, OP_COPY_B2B, OP_DISPATCH, OP_PIECE,
                             OP_SET_RT, OP_JUMP, OP_END, OP_CALL, OP_CLEAR_BUF, OP_DRAW_IDX};
    for (size_t i = 0; i < sizeof stop / sizeof *stop; ++i) {
        records[1].h.op = stop[i];
        CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    }
    records[1].h.op = OP_BIND_STATE;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 3);
    records[1] = old;
    records[1].d.ind = pool->hi - 8;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    records[1].d.ind = pool->hi - 12;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 4);
    records[1] = old;
    records[1].d.first = 1;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    records[1] = old;
    records[1].d.mdi_cnt = 1;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    records[1] = old;
    records[1].d.mesh_3d = 0;
    CHECK(mesh_xyz_plan(&plan, pool, 0) == 2);
    records[1] = old;
}

static const uint32_t *read_args(void) {
    VkBuffer dst;
    VkDeviceSize offset;
    const uint32_t *result = vk_scratch(16, 4, &dst, &offset);
    idx_before_copy(vk_cmd());
    VkBufferCopy region = {mesh_draw_args.offset, offset, 16};
    vkCmdCopyBuffer(vk_cmd(), mesh_draw_args.buffer, dst, 1, &region);
    return result;
}

int main(void) {
    nvnh_set_nvn2(1, NULL, NULL, 0);
    attach_vulkan();
    const size_t size = 1u << 20;
    uint8_t *data = VirtualAlloc(NULL, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(data);
    mtl_pool_add(data, size);
    mtl_sub_begin();
    const uint64_t base = (uintptr_t)data;
    vkpool_t *pool = vk_pool_of(base, size);
    CHECK(pool && pool->zero_copy && pool->lo == base);
    for (unsigned i = 0; i < sizeof records / sizeof *records; ++i)
        records[i] = (mesh_record){{OP_DRAW, sizeof *records},
            {.prim = DM_PRIM_MESH_TASKS, .mesh_3d = 1, .ind = base + (i + 1) * 32}};
    check_plan(pool);
    const p_draw initial = {.prim = DM_PRIM_MESH_TASKS, .mesh_3d = 1, .ind = base};
    const uint32_t gpu[] = {2,3,5,999, 0,0,0,0, 7,11,13,777};
    VkBuffer buf = pool->buf;
    vkCmdUpdateBuffer(vk_cmd(), buf, 0, sizeof gpu, gpu);
    g_xo_op = OP_DRAW;
    mesh_stage_args(&initial, buf, 0, 0, 1, 8);
    const VkDescriptorBufferInfo first = mesh_draw_args;
    // Simulate the pass bookkeeping without starting a graphics pipeline.
    g_sub_pass++; g_oser++;
    S.pass_open = 1;
    g_xo_next += sizeof *records;
    mesh_stage_args(&records[0].d, buf, 32, 0, 1, 8);
    S.pass_open = 0;
    CHECK(mesh_draw_args.buffer == first.buffer && mesh_draw_args.offset == first.offset + 16);
    const uint32_t *second = read_args();
    mesh_draw_args = first;
    const uint32_t *one = read_args();
    // A later write must be observed even with the same source buffer and next draw serial.
    vk_img_barrier_all(vk_cmd());
    vkCmdFillBuffer(vk_cmd(), buf, 64, 12, 23);
    g_oser++; g_xo_next += sizeof *records;
    mesh_stage_args(&records[1].d, buf, 64, 0, 1, 8);
    const uint32_t *changed = read_args();
    p_draw legacy = initial;
    legacy.mesh_3d = 0;
    mesh_stage_args(&legacy, buf, 0, 0, 1, 8);
    const uint32_t *xy = read_args();
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull));
    CHECK(one[0] == 2 && one[1] == 3 && one[2] == 5 && one[3] == 0);
    CHECK(second[0] == 7 && second[1] == 11 && second[2] == 13 && second[3] == 0);
    CHECK(changed[0] == 23 && changed[1] == 23 && changed[2] == 23 && changed[3] == 0);
    CHECK(xy[0] == 2 && xy[1] == 1 && xy[2] == 1 && xy[3] == 3);
    printf("MESH batch bounds, command boundaries, GPU XYZ, firstTask, intervening write. validation errors %u warnings %u\n",
           validation_errors, validation_warnings);
    fflush(NULL);
    ExitProcess(validation_errors ? 3 : 0);
}
