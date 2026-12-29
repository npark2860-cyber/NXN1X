// Windows ARM64. Compile once in place of hle_nvn.c with INDEX_TEST_MAPPING,
// once in place of gfx_vk_exec.c without it. Use the NVN2 page table and the existing Vulkan validation fixture.
// Run with DM_VK_PARALLEL=0 and with DM_VK_PARALLEL=6 to cover an idle worker pool.
#ifdef INDEX_TEST_MAPPING
#include "../dm/gfx/nvn/hle_nvn.c"
static pool_t test_pool;
uint64_t test_reserve(void) {
    test_pool.flags = 0x200;
    test_pool.size = 2u << 20;
    return (uintptr_t)vpool_reserve(&test_pool);
}
void test_map(uint64_t offset, size_t size, const void *physical) {
    pthread_mutex_lock(&g_vp_mu);
    vpt_set(test_pool.vp, offset, size, physical);
    pthread_mutex_unlock(&g_vp_mu);
}
#else
// Change a mapping between resolving the first physical range and the
// next. The guest can perform this on another thread during replay.
#define vk_pool_of test_pool_of
#define main dlssmap_fixture_main
#include "../dm/windows/tests/dlssmap_sample_vulkan_test.c"
#undef main
#undef vk_pool_of
uint64_t test_reserve(void);
void test_map(uint64_t, size_t, const void *);
vkpool_t *vk_pool_of(uint64_t, uint64_t);
static uint64_t remap_at, remap_offset;
static const void *remap_to;
vkpool_t *test_pool_of(uint64_t addr, uint64_t n) {
    vkpool_t *p = vk_pool_of(addr, n);
    if (remap_at && addr == remap_at) {
        remap_at = 0;
        test_map(remap_offset, 4096, remap_to);
    }
    return p;
}
void mtl_pool_add(const void *, uint64_t);
void mtl_sub_begin(void);
uint64_t mtl_sub_commit(void);

int nvn_vpool_written(uint64_t, uint64_t, int (*)(uint64_t, uint64_t));
static uint64_t changed;
static int intersects(uint64_t base, uint64_t n) {
    return changed >= base && changed - base < n;
}

static const uint8_t *snapshot_span(uint64_t addr, unsigned size, unsigned quad_width, int texel) {
    VkDeviceSize offset;
    VkBuffer buffer;
    CHECK(input_span_copy(addr, size, &buffer, &offset, texel));
    if (texel) CHECK(offset % V.props.limits.minTexelBufferOffsetAlignment == 0);
    if (quad_width) {
        idx_expand_quads(size / quad_width / 4, quad_width, &buffer, &offset);
        size = size / quad_width / 4 * 24;
    }
    VkDeviceSize dest;
    VkBuffer readback;
    uint8_t *p = vk_scratch(size, 4, &readback, &dest);
    idx_before_copy(vk_cmd());
    VkBufferCopy copy = {offset, dest, size};
    vkCmdCopyBuffer(vk_cmd(), buffer, readback, 1, &copy);
    return p;
}

static const uint8_t *snapshot(uint64_t addr, unsigned size, unsigned quad_width) {
    return snapshot_span(addr, size, quad_width, 0);
}

static PFN_vkCmdCopyBuffer forward_copy;
static unsigned copy_count;
static void VKAPI_PTR count_copy(VkCommandBuffer cb, VkBuffer src, VkBuffer dst,
                                 uint32_t count, const VkBufferCopy *regions) {
    ++copy_count;
    forward_copy(cb, src, dst, count, regions);
}

static const uint32_t *check_shared_input(uint64_t address, size_t bytes, unsigned pieces,
                                          uint8_t *physical, size_t at) {
    struct rec_ctx *ctx = rec_cur();
    vkshader_t vs = {.vpull_known = 1, .vpull_inputs = 31};
    S.sh[0] = &vs;
    for (unsigned i = 0; i < 5; ++i) {
        const va_st attr = {.fmt = 1, .stream = i};
        memcpy(&S.vattr[i], &attr, sizeof attr);
        S.vbuf[i] = (NVNbufferRange){.address = address, .size = bytes};
    }
    // No jobs are in flight. One gather must serve all five vertex slots
    // and an aligned index range irrespective of the configured worker count.
    ctx->vertex_span_mask = 0;
    copy_count = 0;
    forward_copy = vkCmdCopyBuffer;
    vkCmdCopyBuffer = count_copy;
    CHECK(prepare_vertex_spans(ctx) && ctx->vertex_span_mask == 31);
    vkCmdCopyBuffer = forward_copy;
    printf("INDEX workers %d, five slots, %u buffer copies\n", vk_par_workers(), copy_count);
    CHECK(copy_count == pieces);
    const typeof(ctx->vertex_span[0]) first = ctx->vertex_span[0];
    for (unsigned i = 1; i < 5; ++i)
        CHECK(ctx->vertex_span[i].buffer == first.buffer && ctx->vertex_span[i].offset == first.offset);
    VkBuffer buf;
    VkDeviceSize off;
    CHECK(gather_input(address + 4, bytes - 8, &buf, &off));
    CHECK(buf == first.buffer && off == first.offset + 4);

    // Neither a slot hit nor a lookup by range may skip a pending store.
    const uint32_t value = 0x79797979u;
    uint32_t *readback = vk_scratch(16, 4, &buf, &off);
    for (unsigned i = 0; i < 4; ++i) {
        const size_t where = at + (i == 1 ? 4 : 0);
        if (i < 2) {
            vk_sub_update((uintptr_t)physical + where, &value, 4);
        } else {
            // Two writes to the same physical range can share a write
            // version. A disjoint prefix must not validate the entire slot.
            VkBuffer dst;
            VkDeviceSize pos;
            CHECK(vk_buf_at((uintptr_t)physical + at, 16, &dst, &pos));
            vk_img_barrier_all(vk_cmd());
            vkCmdFillBuffer(vk_cmd(), dst, pos, 16, i == 2 ? 0x88888888u : 0x99999999u);
            vk_sub_wrote((uintptr_t)physical + at, 16);
            CHECK(gather_input(address, at, &dst, &pos));
        }
        VkBuffer src;
        VkDeviceSize start;
        if (i != 1) {
            vs.vpull_inputs = 1;
            ctx->vertex_span_mask = 0;
            CHECK(prepare_vertex_spans(ctx) && ctx->vertex_span_mask == 1);
            src = ctx->vertex_span[0].buffer;
            start = ctx->vertex_span[0].offset;
        } else {
            CHECK(gather_input(address, bytes, &src, &start));
        }
        idx_before_copy(vk_cmd());
        const VkBufferCopy region = {start + where, off + i * 4, 4};
        vkCmdCopyBuffer(vk_cmd(), src, buf, 1, &region);
    }
    S.sh[0] = NULL;
    return readback;
}

int main(void) {
    nvnh_set_nvn2(1, NULL, NULL, 0);
    attach_vulkan();
    // A finalized pool must not supply a view when its address is reused.
    extern void vk_tex_drop_pool(const void *);
    pool_t old_pool = {0}, other_pool = {0};
    tex_t registration = {.pool = &old_pool, .serial = 1};
    registration.d.target = NVN_TEXTURE_TARGET_BUFFER;
    const tex_t *picked = NULL;
    mtl_reg_tex(1, &registration, NULL);
    CHECK(vk_tex_by_id(1, NULL, &picked) && picked->serial == 1);
    registration.pool = &other_pool;
    registration.serial = 2;
    mtl_reg_tex(2, &registration, NULL);
    vk_tex_drop_pool(&old_pool);
    CHECK(!vk_tex_by_id(1, NULL, &picked));
    CHECK(vk_tex_by_id(2, NULL, &picked) && picked->serial == 2);
    registration.pool = &old_pool;
    registration.serial = 3;
    mtl_reg_tex(1, &registration, NULL);
    CHECK(vk_tex_by_id(1, NULL, &picked) && picked->serial == 3);
    // A serial-less registration must expire too. Evicting the old
    // version after address reuse must not unlink the new lifetime.
    registration.serial = 0;
    mtl_reg_tex(3, &registration, NULL);
    vk_tex_drop_pool(&old_pool);
    CHECK(!vk_tex_by_id(3, NULL, &picked));
    mtl_reg_tex(4, &registration, NULL);
    mtl_reg_tex(3, NULL, NULL);
    CHECK(vk_tex_by_id(4, NULL, &picked));
    vk_tex_drop_pool(&old_pool);
    CHECK(!vk_tex_by_id(4, NULL, &picked));
    CHECK(vk_tex_by_id(2, NULL, &picked));
    printf("INDEX texture registration, pool finalization and reuse verified\n");
    const VkPhysicalDeviceTexelBufferAlignmentProperties alignment = {
        .uniformTexelBufferOffsetAlignmentBytes = 16, .uniformTexelBufferOffsetSingleTexelAlignment = VK_TRUE,
        .storageTexelBufferOffsetAlignmentBytes = 8, .storageTexelBufferOffsetSingleTexelAlignment = VK_FALSE};
    CHECK(1288 % eden_texel_alignment(&alignment, 16, 4, 0) == 0);
    CHECK(1290 % eden_texel_alignment(&alignment, 16, 4, 0) != 0);
    CHECK(eden_texel_alignment(&alignment, 16, 12, 0) == 4);
    CHECK(eden_texel_alignment(&alignment, 16, 4, 1) == 8);
    CHECK(eden_texel_alignment(&(VkPhysicalDeviceTexelBufferAlignmentProperties){0}, 16, 4, 0) == 16);
    enum { size = 0x400000, start = 0x3f2e08, bytes = 89004, first = size - start };
    uint8_t *data = VirtualAlloc(NULL, 3 * size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(data);
    uint8_t *tail = data + 2 * size;
    mtl_pool_add(data, size);
    mtl_pool_add(tail, size);
    uint64_t va = test_reserve();
    CHECK(va && dm_sdk_ounce());
    test_map(0, 0xe000, data + 0x3f2000);
    test_map(0xe000, 0x9000, tail);
    mtl_sub_begin();
    VkBuffer a, b;
    VkDeviceSize ao, bo;
    CHECK(!vk_buf_at(va + 0xe08, bytes, &a, &ao));
    CHECK(vk_buf_at(va + 0xe08, 1, &a, &ao) && ao == start);
    CHECK(vk_buf_at(va + 0xe000, bytes - first, &b, &bo) && bo == 0 && b != a);
    vk_img_barrier_all(vk_cmd());
    vkCmdFillBuffer(vk_cmd(), a, ao, first, 0x12121212u);
    vkCmdFillBuffer(vk_cmd(), b, bo, bytes - first, 0x34343434u);
    // A single Vulkan buffer can extend beyond a virtual discontinuity.
    // Fill the adjacent physical page and the actual next page differently.
    const uint64_t mesh = va + 0x140000, indices = mesh + 4096 - 8;
    test_map(0x140000, 4096, data + 0x21000);
    test_map(0x141000, 4096, tail + 0x20000);
    VkBuffer physical, next, stream, copy;
    VkDeviceSize po, no, so, co;
    uint64_t run = 0;
    const uint64_t pa = nvn_vpool_phys(indices, &run);
    CHECK(run == 8 && pa == (uintptr_t)(data + 0x21ff8));
    CHECK(vk_buf_at(pa, 16, &physical, &po));
    CHECK(vk_buf_at(indices + 8, 8, &next, &no));
    vk_img_barrier_all(vk_cmd());
    vkCmdFillBuffer(vk_cmd(), physical, po, 8, 0x11111111);
    vkCmdFillBuffer(vk_cmd(), physical, po + 8, 8, 0x22222222);
    vkCmdFillBuffer(vk_cmd(), next, no, 8, 0x33333333);
    CHECK(idx_span_copy(mesh, 8192, &stream, &so));
    VkBuffer selected = physical;
    VkDeviceSize start_at = po;
    struct rec_ctx *const ctx = rec_cur();
    const typeof(ctx->vertex_span[0]) saved0 = ctx->vertex_span[0], saved1 = ctx->vertex_span[1];
    const uint32_t saved_mask = ctx->vertex_span_mask;
    ctx->vertex_span[0] = (typeof(saved0)){.addr = mesh, .size = 8192, .buffer = stream, .offset = so};
    ctx->vertex_span[1] = (typeof(saved1)){.addr = mesh, .size = 4096, .buffer = physical, .offset = po};
    ctx->vertex_span_mask = 2;
    CHECK(!gathered_index_binding(ctx, indices, 2, run, &selected, &start_at));
    ctx->vertex_span_mask = 3;
    CHECK(!gathered_index_binding(ctx, indices + 1, 2, run, &selected, &start_at));
    CHECK(!gathered_index_binding(ctx, mesh - 1, 1, 0, &selected, &start_at));
    CHECK(!gathered_index_binding(ctx, mesh + 8192, 1, 0, &selected, &start_at));
    CHECK(!gathered_index_binding(ctx, indices, 4, 4104, &selected, &start_at));
    CHECK(selected == physical && start_at == po);
    CHECK(gathered_index_binding(ctx, indices, 2, run, &selected, &start_at));
    CHECK(selected == stream && start_at == so + 4088);
    ctx->vertex_span[1] = saved1;
    ctx->vertex_span[0] = saved0;
    ctx->vertex_span_mask = saved_mask;
    uint8_t *const result = vk_scratch(16, 4, &copy, &co);
    idx_before_copy(vk_cmd());
    const VkBufferCopy read_indices = {start_at, co, 16};
    vkCmdCopyBuffer(vk_cmd(), selected, copy, 1, &read_indices);
    const uint8_t *old = snapshot(va + 0xe08, bytes, 0);
    vkCmdFillBuffer(vk_cmd(), b, bo, bytes - first, 0x56565656u);
    const uint8_t *now = snapshot(va + 0xe08, bytes, 0);
    // An unrelated page update must not drop a valid mesh input.
    remap_offset = 0x100000;
    remap_to = data;
    remap_at = (uintptr_t)data + start;
    const uint8_t *parallel = snapshot_span(va + 0xe08, bytes, 0, 1);
    CHECK(!remap_at);
    // A change to the next page must not mix mappings within the draw.
    remap_offset = 0xe000;
    remap_to = NULL;
    remap_at = (uintptr_t)data + start;
    const uint8_t *coherent = snapshot(va + 0xe08, bytes, 0);
    CHECK(!remap_at);
    CHECK(!idx_span_copy(va + 0xe08, bytes, &a, &ao));
    test_map(0xe000, 4096, tail);
    // Second failure in the original DLL, with a different pool placement.
    test_map(0x20000, 0x5000, data + 0x3fb000);
    test_map(0x25000, 0x2000, tail);
    const uint8_t *second = snapshot(va + 0x20388, 25992, 0);
    changed = (uintptr_t)tail;
    CHECK(nvn_vpool_written(va + 0xe08, bytes, intersects));
    CHECK(!nvn_vpool_written(va + 0xe08, first, intersects));
    test_map(0xe000, 4096, NULL);
    CHECK(!nvn_vpool_written(va + 0xe08, bytes, intersects));
    changed += 4096;
    CHECK(nvn_vpool_written(va + 0xe08, bytes, intersects));
    const uint8_t *texels = snapshot_span(va + 0xe08, bytes, 0, 1);
    CHECK(!idx_span_copy(va + 0xe08, bytes, &a, &ao));
    CHECK(!idx_span_copy(UINT64_MAX - 2, 4, &a, &ao));
    for (int i = 0; i < 12; i++) test_map(i * 4096, 4096, i & 1 ? tail : data + size - 4096);
    const uint8_t *many = snapshot(va + 4095, 10 * 4096 + 2, 0);
    // Exceed the inline page array, retaining the holes and both endpoints.
    test_map(0x80000, 4096, data + size - 4096);
    test_map(0xc0000, 4096, tail);
    const uint8_t *large = snapshot_span(va + 0x80ffc, 63 * 4096 + 8, 0, 1);
    // Two complete physical pages surrounding a gap. Change a GPU source
    // between snapshots. A later gather must see the new contents.
    const uint8_t *all_pages = snapshot_span(va + 0x80000, 65 * 4096, 0, 1);
    if (V.has_bda) CHECK(span_gather.state == 1);
    VkMemoryBarrier refill = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &refill, 0, NULL, 0, NULL);
    vkCmdFillBuffer(vk_cmd(), b, bo, 4096, 0xa5a5a5a5u);
    const uint8_t *after_write = snapshot_span(va + 0x80000, 65 * 4096, 0, 1);
    vkCmdPipelineBarrier(vk_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &refill, 0, NULL, 0, NULL);
    vkCmdFillBuffer(vk_cmd(), b, bo, 4096, 0x56565656u);
    // Read an unaligned row start and a tail around a 63-page hole, and
    // reuse both destinations after changing the physical page on the GPU.
    enum { txsize = 65 * 4096 - 8, txw = 257, txh = (txsize / 4 + txw - 1) / txw };
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D,
        VK_FORMAT_R32_UINT, {txw, txh, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VkImage im;
    CHECK(!vkCreateImage(V.dev, &ci, NULL, &im));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(V.dev, im, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
        vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    VkDeviceMemory mem, bm;
    CHECK(!vkAllocateMemory(V.dev, &ai, NULL, &mem));
    CHECK(!vkBindImageMemory(V.dev, im, mem, 0));
    VkBuffer tx;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, txsize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    CHECK(!vkCreateBuffer(V.dev, &bi, NULL, &tx));
    vkGetBufferMemoryRequirements(V.dev, tx, &req);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    CHECK(!vkAllocateMemory(V.dev, &ai, NULL, &bm));
    CHECK(!vkBindBufferMemory(V.dev, tx, bm, 0));
    uint8_t *rows[3], *flat[3];
    for (int pass = 0; pass < 3; ++pass) {
        vk_img_barrier_all(vk_cmd());
        vkCmdFillBuffer(vk_cmd(), b, bo, 4096, pass == 1 ? 0xababababu : 0x56565656u);
        uint64_t addr = va + (pass == 2 ? 0x180000 : 0x80000) + 4;
        CHECK(vk_sparse_texels(addr, txsize, vk_cmd(), tx, NULL, 0, 0, 0));
        CHECK(vk_sparse_texels(addr, txsize, vk_cmd(), NULL, im, txw, 4, pass != 0));
        VkBuffer outbuf;
        VkDeviceSize offset;
        rows[pass] = vk_scratch(txw * txh * 4, 16, &outbuf, &offset);
        VkBufferImageCopy region = {offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            {0, 0, 0}, {txw, txh, 1}};
        vkCmdCopyImageToBuffer(vk_cmd(), im, VK_IMAGE_LAYOUT_GENERAL, outbuf, 1, &region);
        flat[pass] = vk_scratch(txsize, 16, &outbuf, &offset);
        VkBufferCopy cp = {0, offset, txsize};
        vkCmdCopyBuffer(vk_cmd(), tx, outbuf, 1, &cp);
    }

    // A byte-wide fetch starts inside a page. The final gap has a partial word.
    CHECK(vk_sparse_texels(va + 0x80001, 8193, vk_cmd(), tx, NULL, 0, 0, 0));
    VkBuffer odd_buffer;
    VkDeviceSize odd_start;
    uint8_t *odd = vk_scratch(8193, 4, &odd_buffer, &odd_start);
    const VkBufferCopy odd_copy = {0, odd_start, 8193};
    vkCmdCopyBuffer(vk_cmd(), tx, odd_buffer, 1, &odd_copy);
    // Seven physically adjacent allocations, one virtual storage input.
    // The first pool covers only the first 64 KiB of the descriptor.
    enum { block = 65536, blocks = 7 };
    uint8_t *const adjacent = data + size;
    const uint64_t storage = va + 0x180000;
    test_map(0x180000, blocks * block, adjacent);
    for (unsigned i = 0; i < blocks; ++i) {
        uint8_t *part = adjacent + i * block;
        mtl_pool_add(part, block);
        VkBuffer buf;
        VkDeviceSize off;
        CHECK(vk_buf_at((uintptr_t)part, block, &buf, &off));
        vkCmdFillBuffer(vk_cmd(), buf, off, block, (i + 1) * 0x01010101u);
    }
    CHECK(!vk_pool_of((uintptr_t)adjacent, blocks * block));
    const uint64_t packed[] = {storage, (uintptr_t)(adjacent + block)};
    memcpy(S.push_gfx[0], packed, sizeof packed);
    CHECK(eden_storage_size(0, 17, 0) == 0);
    const uint64_t length = blocks * block;
    memcpy(S.push_gfx[0] + 8, &length, sizeof length);
    CHECK(eden_storage_size(0, 17, 0) == length);
    CHECK(prepare_storage_span(rec_e_cur(), storage, length));
    const mesh_span *span = mesh_span_find(storage, length);
    CHECK(span && span->bytes == length);
    CHECK(span->offset % V.props.limits.minStorageBufferOffsetAlignment == 0);
    VkBuffer storage_copy;
    VkDeviceSize destination;
    const uint8_t *gathered = vk_scratch(length, 4, &storage_copy, &destination);
    idx_before_copy(vk_cmd());
    const VkBufferCopy read_storage = {span->offset, destination, length};
    vkCmdCopyBuffer(vk_cmd(), span->buffer, storage_copy, 1, &read_storage);

    const uint32_t *q[3];
    for (unsigned i = 0; i < 3; i++)
        q[i] = (const uint32_t *)snapshot(va + 4096 - (2u << i), 4u << i, 1u << i);
    // Staging a texel atomic must preserve the original view on a later alias.
    tex_t tex = {0};
    tex.mem = tail;
    tex.d.format = NVN_FORMAT_R32UI;
    tex.d.width = 1024;
    tex.L.size = 4096;
    const nvn_eden_bind atomic = {.kind = NVN_EB_IMG_TBUF, .is_written = 1, .is_atomic = 1};
    const VkBufferView view = vk_tbuf_view_in(&tex, b, bo);
    CHECK(view != VK_NULL_HANDLE);
    eden_entry entry = {.texel = view};
    hy3_dispatch_begin(NULL, 0);
    hy3_texel(&atomic, &tex, &entry, 0, 1);
    CHECK(entry.texel != VK_NULL_HANDLE && entry.texel != view);
    hy3_other((uintptr_t)tail + 128, (uintptr_t)tail + 512);
    CHECK(entry.texel == view && g_hy3.abort && !g_hy3w.ns);
    if (V.has_bda) {
        const VkDescriptorBufferInfo bi = {b, bo, 4096};
        eden_addr_of(&entry, &bi, VK_FORMAT_R32_UINT);
        const VkDeviceAddress original = entry.addr.address;
        CHECK(original);
        hy3_dispatch_begin(NULL, 0);
        hy3_texel(&atomic, &tex, &entry, 1, 1);
        CHECK(entry.addr.address && entry.addr.address != original);
        CHECK(entry.addr.range == 4096 && entry.addr.format == VK_FORMAT_R32_UINT);
        hy3_cancel();
        CHECK(entry.addr.address == original && entry.addr.range == 4096);
        CHECK(entry.addr.format == VK_FORMAT_R32_UINT && !g_hy3w.ns);
    }
    const uint32_t *updated = check_shared_input(storage, length, blocks, adjacent, 3 * block);
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull));
    CHECK(updated[0] == 0x79797979u && updated[1] == 0x79797979u);
    CHECK(updated[2] == 0x88888888u && updated[3] == 0x99999999u);
    for (int pass = 0; pass < 3; ++pass) {
        for (unsigned i = 0; i < txsize; ++i) {
            const uint8_t expected = pass == 2 ? 0 : i + 4 < 4096 ? 0x12 :
                i + 4 < 64 * 4096 ? 0 : pass ? 0xab : 0x56;
            CHECK(rows[pass][i] == expected);
            CHECK(flat[pass][i] == expected);
        }
    }
    vkDestroyImage(V.dev, im, NULL);
    vkDestroyBuffer(V.dev, tx, NULL);
    vkFreeMemory(V.dev, mem, NULL);
    vkFreeMemory(V.dev, bm, NULL);
    printf("INDEX texel rows and buffer, partial rows, GPU rewrite and unmap: %u bytes verified\n", txsize * 6);
    for (unsigned i = 0; i < 8193; ++i) CHECK(odd[i] == (i < 4095 ? 0x12 : 0));
    for (unsigned i = 0; i < 65 * 4096; ++i) {
        CHECK(all_pages[i] == (i < 4096 ? 0x12 : i < 64 * 4096 ? 0 : 0x56));
        CHECK(after_write[i] == (i < 4096 ? 0x12 : i < 64 * 4096 ? 0 : 0xa5));
    }
    for (unsigned i = 0; i < 16; ++i)
        CHECK(result[i] == (i < 8 ? 0x11 : 0x33));
    for (unsigned i = 0; i < bytes; ++i) {
        CHECK(old[i] == (i < first ? 0x12 : 0x34));
        CHECK(parallel[i] == (i < first ? 0x12 : 0x56));
        CHECK(coherent[i] == (i < first ? 0x12 : 0x56));
        CHECK(now[i] == (i < first ? 0x12 : 0x56));
        CHECK(texels[i] == (i < first ? 0x12 : i < first + 4096 ? 0 : 0x56));
    }
    for (unsigned i = 0; i < 25992; ++i)
        CHECK(second[i] == (i < 19576 ? 0x12 : 0x56));
    for (unsigned i = 0; i < 10 * 4096 + 2; ++i)
        CHECK(many[i] == (((4095 + i) / 4096) & 1 ? 0x56 : 0x12));
    for (unsigned i = 0; i < 63 * 4096 + 8; ++i)
        CHECK(large[i] == (i < 4 ? 0x12 : i < 63 * 4096 + 4 ? 0 : 0x56));
    for (unsigned i = 0; i < 3; ++i) {
        const uint32_t mask = UINT32_MAX >> (32 - (8u << i));
        for (int k = 0; k < 6; k++)
            CHECK(q[i][k] == ((k < 2 || k == 3 ? 0x12121212u : 0x56565656u) & mask));
    }
    for (unsigned i = 0; i < length; ++i) CHECK(gathered[i] == 1 + i / block);
    const unsigned order[] = {3, 0, 6, 2, 1, 5, 4};
    unsigned removed = 0;
    for (unsigned i = 0; i < blocks; ++i) {
        mtl_pool_del(adjacent + block * order[i]);
        removed |= 1u << order[i];
        for (unsigned k = 0; k < blocks; ++k) {
            CHECK(!!vk_pool_of((uintptr_t)(adjacent + block * k), block) == !(removed & (1u << k)));
        }
        CHECK(vk_pool_of((uintptr_t)data, 1) && vk_pool_of((uintptr_t)tail, 1));
    }
    printf("INDEX storage 7 pools, 112 pages, packed pointers and pool removal verified\n");
    printf("INDEX 44502 x 2, 53752+35252, 12996 x 2, 19576+6416, two GPU versions, remap, hole, overflow, 12 pages, quads 8/16/32. validation errors %u warnings %u\n",
           validation_errors, validation_warnings);
    fflush(NULL);
    ExitProcess(validation_errors ? 3 : 0);
}
#endif
