// Index and vertex input spans. A virtual address can have no CPU alias, and even
// a readable alias cannot see writes still queued in the current submission.
extern size_t nvn_vpool_snapshot(uint64_t a, uint64_t n, uint64_t *pages, size_t capacity);
extern uint64_t nvn_sparse_gen(void);

static uint32_t idx_width(int type) {
    return type == 0 ? 1 : type == 1 ? 2 : 4;
}

static void idx_before_copy(VkCommandBuffer cb) {
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                               VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &barrier, 0, NULL, 0, NULL);
}

static void idx_after_copy(VkCommandBuffer cb) {
    // Also order source reads before later writes to those pools.
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &barrier, 0, NULL, 0, NULL);
}

#include "span_gather_comp.spv.h"

typedef struct {
    VkBuffer buffer;
    VkBufferCopy region;
    VkDeviceAddress gpu;
} span_piece;

static struct {
    int state;
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipeline;
} span_gather;

// Only the serial mesh preparation path can enter here. Do not disturb push
// constants or the graphics descriptor bindings of the interrupted draw.
static int span_gather_ready(void) {
    if (span_gather.state) return span_gather.state > 0;
    span_gather.state = -1;
    VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          NULL, 0, 2, bindings};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &span_gather.set)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout, const VkDescriptorSetLayoutBinding *, uint32_t);
    vk_dsl_register(span_gather.set, bindings, 2);
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0,
                                     1, &span_gather.set, 0, NULL};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &span_gather.layout)) return 0;
    VkShaderModule module;
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                    sizeof span_gather_comp_spv, span_gather_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &module)) return 0;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
         VK_SHADER_STAGE_COMPUTE_BIT, module, "main", NULL}, span_gather.layout, VK_NULL_HANDLE, -1};
    VkResult result = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &span_gather.pipeline);
    vkDestroyShaderModule(V.dev, module, NULL);
    if (result != VK_SUCCESS) return 0;
    span_gather.state = 1;
    return 1;
}

VkBuffer vk_hy3_mem(VkDeviceSize n, VkDeviceSize al, VkDeviceSize *off);

static int gather_texel_pages(VkCommandBuffer cb, const span_piece *pieces, size_t count,
                              VkDeviceSize bytes, VkBuffer *dst, VkDeviceSize *offset) {
    const VkDeviceSize pages = bytes / 4096;
    VkDeviceSize alignment = V.props.limits.minStorageBufferOffsetAlignment;
    if (alignment < 16) alignment = 16;
    if (!V.has_bda || count <= 1 || bytes % 4096 ||
        bytes > V.props.limits.maxStorageBufferRange ||
        pages > V.props.limits.maxComputeWorkGroupCount[0]) return 0;
    for (size_t i = 0; i < count; ++i) {
        const VkBufferCopy *r = &pieces[i].region;
        if (!pieces[i].gpu || ((pieces[i].gpu + r->srcOffset) & 15) ||
            ((r->dstOffset | r->size) & 4095)) return 0;
    }
    if (!span_gather_ready()) return 0;
    // The gather shader writes every destination page, including holes.
    // Only the address table needs a CPU mapping. The slot arena is serial.
    VkDeviceSize dst_align = V.props.limits.minTexelBufferOffsetAlignment;
    if (dst_align < alignment) dst_align = alignment;
    *dst = !g_wk && !vk_par_workers() ? vk_hy3_mem(bytes, dst_align, offset) : VK_NULL_HANDLE;
    if (!*dst) vk_scratch(bytes, dst_align, dst, offset);
    VkBuffer table;
    VkDeviceSize start;
    const VkDeviceSize size = pages * sizeof(VkDeviceAddress);
    VkDeviceAddress *base = vk_scratch(size, alignment, &table, &start);
    memset(base, 0, size);
    for (size_t i = 0; i < count; ++i) {
        const VkBufferCopy *r = &pieces[i].region;
        for (VkDeviceSize j = 0; j < r->size; j += 4096)
            base[(r->dstOffset + j) / 4096] = pieces[i].gpu + r->srcOffset + j;
    }
    VkDescriptorSet set = vk_alloc_set(span_gather.set);
    VkDescriptorBufferInfo buffers[2] = {{table, start, size}, {*dst, *offset, bytes}};
    VkWriteDescriptorSet writes[2];
    for (uint32_t i = 0; i < 2; ++i)
        writes[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i,
            0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &buffers[i], NULL};
    vkUpdateDescriptorSets(V.dev, 2, writes, 0, NULL);
    VkMemoryBarrier before = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                              VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &before, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, span_gather.pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, span_gather.layout, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, (uint32_t)pages, 1, 1);
    VkMemoryBarrier after = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &after, 0, NULL, 0, NULL);
    return 1;
}


// Texture uploads are recorded outside render passes. Resolve the physical
// pages before taking the upload lock (pool operations can take it too).
typedef struct {
    VkCommandBuffer cmd;
    VkBuffer buffer;
    VkImage image;
    uint32_t width, bpb;
    int ready;
} texel_upload;

static int upload_texel_pieces(const texel_upload *u, const span_piece *pieces,
                               size_t count, uint64_t bytes) {
    uint64_t mapped = 0, unaligned = bytes & 3;
    for (size_t i = 0; i < count; ++i) {
        const VkBufferCopy *r = &pieces[i].region;
        if (u->image && (r->srcOffset % u->bpb || r->dstOffset % u->bpb || r->size % u->bpb))
            return 0;
        mapped += r->size;
        unaligned |= (r->dstOffset | r->size) & 3;
    }
    if (!u->cmd) vk_up_lock();
    VkCommandBuffer cb = u->cmd ? u->cmd : vk_upload_cmd();
    vk_img_barrier_all(cb);
    if (u->image) {
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!u->ready) {
            VkImageMemoryBarrier init = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, u->image, range};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, NULL, 0, NULL, 1, &init);
        }
        if (mapped != bytes) {
            const VkClearColorValue zero = {0};
            vkCmdClearColorImage(cb, u->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            if (count) vk_img_barrier_all(cb);
        }
        for (size_t i = 0; i < count; ++i) {
            const VkBufferCopy *r = &pieces[i].region;
            uint64_t pos = r->dstOffset / u->bpb, left = r->size / u->bpb;
            VkDeviceSize src = r->srcOffset;
            // A run covers at most a partial row, full rows and a tail.
            VkBufferImageCopy regions[3];
            uint32_t nr = 0;
            while (left) {
                const uint32_t x = pos % u->width;
                const uint32_t w = left < u->width - x ? (uint32_t)left : u->width - x;
                const uint32_t h = w == u->width ? (uint32_t)(left / w) : 1;
                regions[nr++] = (VkBufferImageCopy){src, 0, 0,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {(int32_t)x, (int32_t)(pos / u->width), 0},
                    {w, h, 1}};
                const uint64_t n = (uint64_t)w * h;
                pos += n;
                left -= n;
                src += n * u->bpb;
            }
            vkCmdCopyBufferToImage(cb, pieces[i].buffer, u->image, VK_IMAGE_LAYOUT_GENERAL, nr, regions);
        }
    } else {
        // Fill only gaps. Sub-word gaps require a whole, padded clear
        // before copying the resident bytes back over it.
        if (unaligned && mapped != bytes) {
            vkCmdFillBuffer(cb, u->buffer, 0, VK_WHOLE_SIZE, 0);
            if (count) vk_img_barrier_all(cb);
        }
        uint64_t end = 0;
        for (size_t i = 0; i < count; ++i) {
            const VkBufferCopy *r = &pieces[i].region;
            if (!unaligned && r->dstOffset > end)
                vkCmdFillBuffer(cb, u->buffer, end, r->dstOffset - end, 0);
            vkCmdCopyBuffer(cb, pieces[i].buffer, u->buffer, 1, r);
            end = r->dstOffset + r->size;
        }
        if (!unaligned && bytes > end) vkCmdFillBuffer(cb, u->buffer, end, bytes - end, 0);
    }
    vk_img_barrier_all(cb);
    if (!u->cmd) vk_up_unlock();
    return 1;
}

static int input_span_copy_impl(uint64_t address, uint64_t bytes, VkBuffer *ib, VkDeviceSize *io,
                                int texel, const texel_upload *upload) {
    // Resolve all pieces before allocating scratch or recording any copies.
    span_piece local[8], *pieces = local;
    size_t count = 0, capacity = sizeof local / sizeof *local;
    uint64_t local_pages[64], *pages = local_pages;
    size_t page_count = 0, next = 0;
    uint64_t physical = 0, remaining = 0;
    int ok = 0;
    if (!address || !bytes || bytes > UINT64_MAX - address) return 0;
    for (uint64_t done = 0; done < bytes;) {
        vkpool_t *pool = NULL;
        if (!page_count) {
            physical = address + done;
            remaining = bytes - done;
            pool = vk_pool_of(physical, 1);
            if (!pool && dm_sdk_ounce()) {
                // Independent page lookups could mix mappings. Rejecting the
                // whole span on a global generation change also dropped draws
                // when an unrelated pool was updated during the walk.
                const size_t cap = sizeof local_pages / sizeof *local_pages;
                page_count = nvn_vpool_snapshot(physical, remaining, pages, cap);
                if (page_count > cap) {
                    if (page_count > SIZE_MAX / sizeof *pages) goto out;
                    pages = malloc(page_count * sizeof *pages);
                    if (!pages || nvn_vpool_snapshot(physical, remaining, pages, page_count) != page_count)
                        goto out;
                }
                if (!page_count) goto out;
                remaining = 0;
            }
        }
        if (page_count) {
            if (!remaining) {
                if (next == page_count) goto out;
                const uint64_t offset = (address + done) & 4095;
                physical = pages[next++];
                remaining = 4096 - offset;
                if (!physical) {
                    if (!texel) goto out;
                    done += remaining < bytes - done ? remaining : bytes - done;
                    remaining = 0;
                    continue;
                }
                physical += offset;
                while (next < page_count && pages[next] == physical + remaining) {
                    remaining += 4096;
                    ++next;
                }
            }
            pool = vk_pool_of(physical, 1);
        }
        uint64_t run = remaining < bytes - done ? remaining : bytes - done;
        if (!pool || !pool->buf || physical < pool->lo || physical >= pool->hi) goto out;
        if (run > pool->hi - physical) run = pool->hi - physical;
        if (count == capacity) {
            if (capacity > SIZE_MAX / 2 / sizeof *pieces) goto out;
            span_piece *next = malloc(2 * capacity * sizeof *pieces);
            if (!next) goto out;
            memcpy(next, pieces, count * sizeof *pieces);
            if (pieces != local) free(pieces);
            pieces = next;
            capacity *= 2;
        }
        pieces[count++] = (span_piece){pool->buf, {physical - pool->lo, done, run}, pool->gpu};
        done += run;
        physical += run;
        remaining -= run;
    }
    if (upload) {
        ok = upload_texel_pieces(upload, pieces, count, bytes);
        goto out;
    }
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd();
    VkDeviceSize alignment = texel ? V.props.limits.minTexelBufferOffsetAlignment : 4;
    if (texel && alignment < V.props.limits.minStorageBufferOffsetAlignment)
        alignment = V.props.limits.minStorageBufferOffsetAlignment;
    if (texel && gather_texel_pages(cb, pieces, count, bytes, ib, io)) {
        ok = 1;
        goto out;
    }
    if (texel) {
        uint8_t *dst = vk_scratch(bytes, alignment < 4 ? 4 : alignment, ib, io);
        uint64_t end = 0;
        for (size_t i = 0; i < count; ++i) {
            const VkBufferCopy *r = &pieces[i].region;
            if (r->dstOffset > end) memset(dst + end, 0, r->dstOffset - end);
            end = r->dstOffset + r->size;
        }
        if (bytes > end) memset(dst + end, 0, bytes - end);
    } else {
#if defined(DM_NXN1X)
        // Non-texel ranges have no holes and are fully written by the GPU.
        extern void vk_scratch_span(VkDeviceSize, VkBuffer *, VkDeviceSize *);
        if (nvnh_re_engine_replay()) vk_scratch_span(bytes, ib, io);
        else vk_scratch(bytes, alignment < 4 ? 4 : alignment, ib, io);
#else
        vk_scratch(bytes, 4, ib, io);
#endif
    }
    idx_before_copy(cb);
    for (size_t i = 0; i < count; i++) {
        pieces[i].region.dstOffset += *io;
        vkCmdCopyBuffer(cb, pieces[i].buffer, *ib, 1, &pieces[i].region);
    }
    idx_after_copy(cb);
    ok = 1;
out:
    if (pages != local_pages) free(pages);
    if (pieces != local) free(pieces);
    return ok;
}

static int input_span_copy(uint64_t address, uint64_t bytes, VkBuffer *ib, VkDeviceSize *io,
                           int texel) {
    return input_span_copy_impl(address, bytes, ib, io, texel, NULL);
}

int vk_sparse_texels(uint64_t addr, uint64_t bytes, VkCommandBuffer cb, VkBuffer buffer,
                     VkImage image, uint32_t width, uint32_t bpb, int ready) {
    const texel_upload upload = {cb, buffer, image, width, bpb, ready};
    return input_span_copy_impl(addr, bytes, NULL, NULL, 1, &upload);
}

static int idx_span_copy(uint64_t address, uint64_t bytes, VkBuffer *ib, VkDeviceSize *io) {
    return input_span_copy(address, bytes, ib, io, 0);
}

// Preserve the old 32-bit {0,1,2,0,2,3} expansion, including zero extension.
// Read the bound GPU buffer, which may itself be the result of the gather.
static void idx_expand_quads(uint32_t quads, uint32_t width, VkBuffer *ib, VkDeviceSize *io) {
    VkBuffer src = *ib;
    VkDeviceSize start = *io, size = (VkDeviceSize)quads * 6 * 4;
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd();
    void *dst = vk_scratch(size, 4, ib, io);
    if (width < 4) memset(dst, 0, (size_t)size);
    idx_before_copy(cb);
    for (uint32_t q = 0; q < quads;) {
        VkBufferCopy regions[6 * 32];
        uint32_t n = 0;
        for (; q < quads && n < 6 * 32; ++q) {
            static const unsigned pattern[6] = {0, 1, 2, 0, 2, 3};
            for (unsigned k = 0; k < 6; ++k) {
                regions[n++] = (VkBufferCopy){start + ((VkDeviceSize)q * 4 + pattern[k]) * width,
                                             *io + ((VkDeviceSize)q * 6 + k) * 4, width};
            }
        }
        vkCmdCopyBuffer(cb, src, *ib, n, regions);
    }
    idx_after_copy(cb);
}
