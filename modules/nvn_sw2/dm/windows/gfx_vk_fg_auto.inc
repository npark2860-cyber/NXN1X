#include "gfx_vk_fg_native.h"

typedef struct {
    uint64_t frame, net, depth, motion;
    unsigned w, h, found, draws, conflict;
    fg_native_pair pair;
    fg_native_history history;
    fg_native_shared_clip clip;
    unsigned clip_draws, clip_w, clip_h;
    fg_native_camera scene;
    unsigned translated, attempts;
    fg_native_camera affine;
    uint64_t affine_depth;
    unsigned layouts[32], layout_count, affine_found, affine_conflict;
    fg_native_camera packed[8];
    unsigned packed_count, overflow;
} fg_native_inputs;

// All discovery state belongs to the serial NVN replay stream. One outstanding
// readback of 16 depth/motion texels; never wait for it on the rendering thread.
static struct {
    uint64_t frame, shader, draw_frame, last_depth, motion_shader;
    unsigned bank, budget, slot, width, height, votes, convention;
    uint64_t sampled_frame, searched[4], camera_address;
    VkFormat format;
    fg_offsets offsets;
    fg_matrix view, projection, previous_clip, current_clip;
    int camera, history, pass_camera;
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint64_t fence;
    fg_matrix sampled_transform, sampled_projection;
    VkFormat depth_format;
    fg_native_inputs native;
} fg_auto;

static struct {
    unsigned draws, depth_draws, buffers, cameras, motion_passes, usable_pairs, tags, samples, useful;
} fg_counts;

// One previous native request predicts which attachments to inspect. Require
// the current request to name the very same textures before consuming a pair.
// Serial replay only. Reset with fg_auto on drain.
// Explicit target/format fields are common even for a full-image RT.
// Check the resolved resource and subresource, not the presence of a view.
static int fg_native_attachment(unsigned slot, const view_t *v) {
    const vkimg_t *im = P_att[slot].im;
    return im && im->vtype == VK_IMAGE_VIEW_TYPE_2D && im->samples == 1 &&
           im->levels == 1 && im->layers == 1 && P_att[slot].fmt == im->fmt &&
           (!v || ((!v->set_levels || !v->base_level) && (!v->set_layers || !v->min_layer) &&
                   !v->set_swizzle && !v->set_dsmode));
}

static void fg_native_draw(void) {
    fg_native_inputs *n = &fg_auto.native;
    if (!n->net || n->frame + 1 != g_tex_frame || !S.sh[0] ||
        !S.rt_has_dep || !S.rt_dep.serial || !P_da.imageView ||
        !S.ds.dt || P_ri.layerCount != 1 ||
        !fg_native_attachment(8, S.rt_has_dview ? &S.rt_dview : NULL)) return;
    // Some renderers reconstruct velocity later, outside the depth pass.
    // Match that pass to the current SR request at replay, including jitter.
    const int same_depth = S.rt_dep.serial == n->depth;
    const int scene = same_depth && !n->translated && n->attempts < 8 && nvn_fg_collecting();
    // A dynamic viewport may be smaller than its fixed-size depth and motion
    // attachments. Check its extent against this frame's request at replay.
    const float vw = S.vp[0][2], vh = fabsf(S.vp[0][3]);
    const int origin = S.vp[0][0] == 0 && (S.vp[0][3] < 0 ? S.vp[0][1] == vh : S.vp[0][1] == 0);
    const int viewport = same_depth && n->clip_draws < 4 && !n->clip.conflict && origin &&
        vw > 0 && vh > 0 && vw <= S.pass_w && vh <= S.pass_h &&
        vw == floorf(vw) && vh == floorf(vh);
    const int full = same_depth && n->draws < 4 && S.pass_w == n->w && S.pass_h == n->h;
    // A renderer may rotate depth while reusing velocity. Follow the depth
    // actually bound with that velocity, then require its serial at OP_DLSS.
    const int grid = origin && vw == n->w && vh == n->h && vw <= S.pass_w && vh <= S.pass_h;
    const int seek = !n->affine_depth && grid && !n->translated && !n->found;
    int paired = 0, clip = 0;
    if (!n->conflict && (full || viewport || seek)) {
        for (int slot = 0; slot < S.ncol; ++slot) {
            if (S.rt_has_col[slot] && S.rt_col[slot].serial == n->motion && P_ca[slot].imageView &&
                fg_native_attachment(slot, S.rt_has_cview[slot] ? &S.rt_cview[slot] : NULL)) {
                if (seek && nvn_fg_collecting()) n->affine_depth = S.rt_dep.serial;
                if (full) { paired = 1; ++n->draws; }
                if (viewport && nvn_fg_collecting()) {
                    clip = 1;
                    ++n->clip_draws;
                }
                break;
            }
        }
    }
    // Hundreds of instances can precede the camera, including depth-only
    // draws. Budget distinct UBO layouts instead of individual instances.
    const unsigned limit = sizeof n->layouts / sizeof n->layouts[0];
    const int affine = grid && n->affine_depth == S.rt_dep.serial && !n->affine_conflict &&
        n->layout_count < limit && !n->translated && !n->found && !n->clip.confirmed;
    const int prefix_only = !paired && !scene && !clip;
    if (prefix_only && !affine) return;
    if (scene) ++n->attempts;
    extern int vk_gpu_pending(uint64_t, uint64_t);
    for (unsigned bank = 0; bank < 16; ++bank) {
        const p_bind_buf *u = &S.ubo[0][bank];
        unsigned bytes = u->size < 4096 ? (unsigned)u->size : 4096;
        int inspect = affine && u->addr && bytes >= 56 * sizeof(float) && n->layout_count < limit;
        const unsigned layout = (bytes << 4) | bank;
        if (inspect)
            for (unsigned i = 0; i < n->layout_count; ++i)
                if (n->layouts[i] == layout) { inspect = 0; break; }
        if (prefix_only && !inspect) continue;
        if (prefix_only) bytes = 56 * sizeof(float);
        if (!u->addr || bytes < 128 || u->addr > UINT64_MAX - bytes || !vk_pool_of(u->addr, bytes) ||
            vk_gpu_pending(u->addr, bytes)) continue;
        float data[1024];
        ubo_read_bound(0, (int)bank, 0, bytes, (uint8_t *)data);
        fg_native_camera candidate;
        if (inspect) n->layouts[n->layout_count++] = layout;
        if (inspect && fg_native_affine(data, bytes/4, n->w, n->h, &candidate)) {
            if (n->affine_found && (!fg_native_same(&n->affine, &candidate) ||
                n->affine.shift[0] != candidate.shift[0] || n->affine.shift[1] != candidate.shift[1]))
                n->affine_conflict = 1;
            n->affine = candidate;
            n->affine_found = 1;
        }
        if (scene && !n->translated && fg_native_translated(data, bytes/4, &n->scene)) {
            n->translated = 1;
            if (!paired && !clip) return;
        }
        if (clip && !n->found) {
            if (!n->clip.address) { n->clip_w = (unsigned)vw; n->clip_h = (unsigned)vh; }
            if (n->clip_w == vw && n->clip_h == vh)
                fg_native_observe_clip(&n->clip, data, u->addr, n->clip_w, n->clip_h);
        }
        if (!paired) continue;
        fg_native_pair pair;
        if (!fg_native_find(data, bytes/4, S.pass_w, S.pass_h, &pair)) continue;
        if (n->found &&
            (fabsf(n->pair.c[0].shift[0]-pair.c[0].shift[0]) > 4*FLT_EPSILON*n->w ||
             fabsf(n->pair.c[0].shift[1]-pair.c[0].shift[1]) > 4*FLT_EPSILON*n->h ||
             !fg_native_same(&n->pair.c[0], &pair.c[0]) ||
             !fg_native_same(&n->pair.c[1], &pair.c[1]))) {
            n->conflict = 1;
            return;
        }
        n->pair = pair;
        n->found = 1;
        return;
    }
}

// A compute pass may carry the full camera even when velocity is generated
// separately. Only accept a unique match for the current SR sample at replay.
static void fg_native_compute(void) {
    fg_native_inputs *n = &fg_auto.native;
    if (!n->net || n->frame + 1 != g_tex_frame || !S.sh[5] || n->overflow ||
        !nvn_fg_collecting()) return;
    extern int vk_gpu_pending(uint64_t, uint64_t);
    for (unsigned bank = 0; bank < 16; ++bank) {
        const p_bind_buf *u = &S.ubo[5][bank];
        float block[96];
        if (!u->addr || u->size < sizeof block || u->addr > UINT64_MAX - sizeof block ||
            !vk_pool_of(u->addr, sizeof block) || vk_gpu_pending(u->addr, sizeof block)) continue;
        ubo_read_bound(5, (int)bank, 0, sizeof block, (uint8_t *)block);
        fg_native_camera c;
        if (!fg_native_packed(block, 96, n->w, n->h, &c)) continue;
        unsigned i = 0;
        while (i < n->packed_count && memcmp(&c, &n->packed[i], sizeof c)) ++i;
        if (i != n->packed_count) continue;
        if (i == sizeof n->packed/sizeof n->packed[0]) {
            n->overflow = 1;
            return;
        }
        n->packed[n->packed_count++] = c;
    }
}

static fg_native_match fg_native_replay(p_dlss *p, fg_native_camera *camera) {
    fg_native_inputs *n = &fg_auto.native;
    const tex_t *depth = p->tex[DLSS_DEPTH], *motion = p->tex[DLSS_MOTION];
    const int valid = p->net && depth && motion && depth->serial && motion->serial && p->iw > 0 && p->ih > 0 &&
        (p->view_info & ~0x3fu) == DLSS_VIEW_INFO &&
        !(p->view_info & ((1u << DLSS_DEPTH) | (1u << DLSS_MOTION))) &&
        !p->base[DLSS_DEPTH][0] && !p->base[DLSS_DEPTH][1] &&
        !p->base[DLSS_MOTION][0] && !p->base[DLSS_MOTION][1];
    // A long 2D menu can exhaust automatic discovery before the first native
    // request. The guest has now identified the actual depth and motion inputs.
    if (valid && !n->net && !nvn_fg_collecting()) nvn_fg_explicit_source();
    fg_native_match ready = FG_NATIVE_NO_MATCH;
    const int request = valid && !p->reset && n->net == p->net && n->frame + 1 == g_tex_frame &&
        n->motion == motion->serial &&
        !(fg_auto.camera && fg_auto.frame == g_tex_frame + 1);
    const int current = request && n->depth == depth->serial;
    if (current && n->w == (unsigned)p->iw && n->h == (unsigned)p->ih && n->found && !n->conflict) {
        if (fg_native_resolve(&n->history, &n->pair, p->iw, p->ih, p->jitter, camera))
            ready = FG_NATIVE_REQUEST_JITTER;
    } else {
        n->history.count = 0;
    }
    if (!ready && current && n->translated &&
        fabsf(n->scene.projection.v[5]/n->scene.projection.v[0] - (float)p->iw/p->ih) < .02f &&
        fg_close(n->scene.shift[0]*p->iw*.5f, p->jitter[0]) &&
        fg_close(-n->scene.shift[1]*p->ih*.5f, p->jitter[1])) {
        *camera = n->scene;
        nvn_fg_keep_history_on_resize();
        ready = FG_NATIVE_REQUEST_JITTER;
    }
    if (!ready && current && !n->overflow && !n->conflict &&
        n->w == (unsigned)p->iw && n->h == (unsigned)p->ih) {
        const fg_native_camera *match = NULL;
        for (unsigned i = 0; i < n->packed_count; ++i) {
            const fg_native_camera *c = &n->packed[i];
            if (!fg_close(c->shift[0]*p->iw*.5f, p->jitter[0]) ||
                !fg_close(-c->shift[1]*p->ih*.5f, p->jitter[1])) continue;
            if (match && !fg_native_same(match, c)) {
                match = NULL;
                break;
            }
            match = c;
        }
        if (match) {
            *camera = *match;
            ready = FG_NATIVE_REQUEST_JITTER;
        }
    }
    // SR can trim the last odd row/column of the viewport to an even grid.
    // Keep the projection in viewport pixels and the tagged images at their
    // exact guest extents.
    if (!ready && current && !n->conflict && !n->found && !n->overflow &&
        p->ow > 0 && p->oh > 0 &&
        (n->clip_w == (unsigned)p->iw || (n->clip_w & ~1u) == (unsigned)p->iw) &&
        (n->clip_h == (unsigned)p->ih || (n->clip_h & ~1u) == (unsigned)p->ih)) {
        ready = fg_native_combined(&n->clip, p->jitter, n->clip_w, n->clip_h, p->ow, p->oh);
        if (ready) *camera = n->clip.camera;
    }
    if (!ready && request && n->affine_depth == depth->serial &&
        !n->conflict && !n->found && !n->overflow && n->affine_found && !n->affine_conflict &&
        n->w == (unsigned)p->iw && n->h == (unsigned)p->ih &&
        fg_close(n->affine.shift[0]*p->iw*.5f, p->jitter[0]) &&
        fg_close(-n->affine.shift[1]*p->ih*.5f, p->jitter[1])) {
        *camera = n->affine;
        ready = FG_NATIVE_REQUEST_JITTER;
    }
    n->affine_depth = 0;
    n->layout_count = n->affine_found = n->affine_conflict = 0;
    n->clip = (fg_native_shared_clip){0};
    n->clip_draws = n->clip_w = n->clip_h = 0;
    n->packed_count = n->overflow = 0;
    n->translated = n->attempts = 0;
    n->net = valid ? p->net : 0;
    n->depth = valid ? depth->serial : 0;
    n->motion = valid ? motion->serial : 0;
    n->w = valid ? (unsigned)p->iw : 0;
    n->h = valid ? (unsigned)p->ih : 0;
    n->frame = g_tex_frame;
    n->found = n->draws = n->conflict = 0;
    return ready;
}

static void fg_auto_draw(void) {
    ++fg_counts.draws;
    if (!S.sh[0] || !P_da.imageView || !S.ds.dt || S.pass_w < 320 || S.pass_w <= S.pass_h || !S.ncol)
        return;
    ++fg_counts.depth_draws;
    uint64_t frame = g_tex_frame + 1, shader = S.sh[0]->key;
    if (fg_auto.frame != frame) {
        fg_auto.history = fg_auto.camera && fg_auto.frame + 1 == frame;
        fg_auto.previous_clip = fg_auto.current_clip;
        fg_auto.camera = fg_auto.pass_camera = 0;
        fg_auto.frame = frame;
        fg_auto.budget = 4;
        memset(fg_auto.searched, 0, sizeof fg_auto.searched);
    }
    if (fg_auto.camera) {
        if (shader != fg_auto.shader || !P_att[8].im || P_att[8].im->residency_id != fg_auto.last_depth)
            return;
        fg_auto.pass_camera = 1;
        if (S.ubo[0][fg_auto.bank].addr == fg_auto.camera_address)
            return;
    }
    if (fg_auto.shader && shader != fg_auto.shader) {
        if (frame - fg_auto.draw_frame < 8)
            return;
        fg_auto.shader = 0;
        fg_auto.history = 0;
    }
    if (!fg_auto.budget)
        return;
    if (!fg_auto.camera)
        for (unsigned i = 0; i < 4; ++i)
            if (fg_auto.searched[i] == shader)
                return;
    if (!fg_auto.shader && ((shader ^ frame) & 3))
        return;
    fg_auto.searched[4 - fg_auto.budget] = shader;
    --fg_auto.budget;
    extern int vk_gpu_pending(uint64_t, uint64_t);
    for (unsigned bank = 0; bank < 16; ++bank) {
        if (fg_auto.shader && bank != fg_auto.bank)
            continue;
        const p_bind_buf *u = &S.ubo[0][bank];
        unsigned bytes = u->size < 4096 ? (unsigned)u->size : 4096;
        if (!u->addr || bytes < 176 || u->addr > UINT64_MAX - bytes || !vk_pool_of(u->addr, bytes) ||
            vk_gpu_pending(u->addr, bytes))
            continue;
        ++fg_counts.buffers;
        float data[1024];
        ubo_read_bound(0, (int)bank, 0, bytes, (uint8_t *)data);   // ubosnap4
        fg_offsets o = fg_auto.offsets;
        if (!fg_auto.shader) {
            if (!fg_find_camera(data, bytes / 4, &o))
                continue;
        } else if (o.view + (o.transposed ? 12 : 16) > bytes / 4 || o.projection + 16 > bytes / 4 || o.combined + 16 > bytes / 4)
            continue;
        fg_matrix view = fg_decode(data, o.view, o.transposed, 1), p = fg_decode(data, o.projection, o.transposed, 0);
        fg_matrix combined = fg_decode(data, o.combined, o.transposed, 0);
        if (!fg_rigid(&view) || !fg_projection(&p) || !fg_matrix_match(fg_product(view, p), combined)) {
            if (frame - fg_auto.draw_frame >= 8)
                fg_auto.shader = 0;
            continue;
        }
        const float aspect = fabsf(p.v[5] / p.v[0]);
        if (fabsf(aspect - (float)S.pass_w / S.pass_h) > .08f * aspect)
            continue;
        // A relative view with infinite far plane cannot supply world motion.
        if (!p.v[10] && fg_auto.native.translated && fg_auto.native.frame + 1 == g_tex_frame) continue;
        if (!P_att[8].im)
            return;
        fg_matrix world = fg_inverse_rigid(view);
        if (!fg_auto.shader) {
            fg_auto.votes = 0;
            VKLOG("FG auto camera candidate VS %016llx UBO %u", (unsigned long long)shader, bank);
        }
        fg_auto.shader = shader;
        fg_auto.bank = bank;
        fg_auto.offsets = o;
        fg_auto.camera_address = u->addr;
        fg_auto.draw_frame = frame;
        fg_auto.last_depth = P_att[8].im->residency_id;
        fg_auto.camera = fg_auto.pass_camera = 1;
        fg_auto.view = world;
        fg_auto.projection = p;
        fg_auto.current_clip = combined;
        ++fg_counts.cameras;
        nvn_fg_camera(world.v, p.v);
        return;
    }
}

static void fg_auto_dispose(void) {
    if (fg_auto.buffer)
        vkDestroyBuffer(V.dev, fg_auto.buffer, NULL);
    if (fg_auto.memory)
        vkFreeMemory(V.dev, fg_auto.memory, NULL);
    fg_auto.buffer = VK_NULL_HANDLE;
    fg_auto.memory = VK_NULL_HANDLE;
    fg_auto.fence = 0;
}
void vk_fg_auto_drain(void) {
    if (fg_auto.fence && fg_auto.fence > vk_fence_done())
        return;
    fg_auto_dispose();
    memset(&fg_auto, 0, sizeof fg_auto);
}
static void fg_auto_poll(void) {
    if (!fg_auto.fence || fg_auto.fence > vk_fence_done())
        return;
    void *raw = NULL;
    if (vkMapMemory(V.dev, fg_auto.memory, 0, VK_WHOLE_SIZE, 0, &raw) == VK_SUCCESS) {
        unsigned hits[12] = {0}, useful = 0;
        for (unsigned i = 0; i < 16; ++i) {
            const uint8_t *d = (uint8_t *)raw + 16 * i;
            float z, mx, my;
            if (fg_auto.depth_format == VK_FORMAT_D16_UNORM) {
                uint16_t n;
                memcpy(&n, d, 2);
                z = n / 65535.f;
            } else if (fg_auto.depth_format == VK_FORMAT_D24_UNORM_S8_UINT) {
                uint32_t n;
                memcpy(&n, d, 4);
                z = (n & 0xffffff) / 16777215.f;
            } else
                memcpy(&z, d, 4);
            if (fg_auto.format == VK_FORMAT_R32G32_SFLOAT) {
                memcpy(&mx, d + 8, 4);
                memcpy(&my, d + 12, 4);
            } else if (fg_auto.format == VK_FORMAT_R16G16_SNORM) {
                int16_t xy[2];
                memcpy(xy, d + 8, 4);
                mx = xy[0] / 32767.f;
                my = xy[1] / 32767.f;
            } else {
                _Float16 xy[2];
                memcpy(xy, d + 8, 4);
                mx = xy[0];
                my = xy[1];
            }
            float u = ((unsigned)((2 * (i % 4) + 1) * fg_auto.width / 8) + .5f) / fg_auto.width;
            float v = ((unsigned)((2 * (i / 4) + 1) * fg_auto.height / 8) + .5f) / fg_auto.height, dx, dy;
            if (!fg_expected_motion(u, v, z, fg_auto.sampled_projection, fg_auto.sampled_transform, &dx, &dy))
                continue;
            float px = dx * fg_auto.width, py = dy * fg_auto.height;
            if (fabsf(px) + fabsf(py) < 2 || !isfinite(mx) || !isfinite(my))
                continue;
            ++useful;
            for (unsigned c = 0; c < 12; ++c) {
                float sx, sy;
                fg_motion_units(c, fg_auto.width, fg_auto.height, &sx, &sy);
                if (fabsf(mx * sx * fg_auto.width - px) + fabsf(my * sy * fg_auto.height - py) <
                    .6f + .08f * (fabsf(px) + fabsf(py)))
                    ++hits[c];
            }
        }
        ++fg_counts.samples;
        fg_counts.useful += useful;
        int best = fg_winning_convention(hits, useful);
        if (best >= 0) {
            if (fg_auto.convention != best)
                fg_auto.votes = 0;
            fg_auto.convention = best;
            if (fg_auto.votes < 3 && ++fg_auto.votes == 3)
                VKLOG("FG auto motion confirmed FS %016llx attachment %u convention %u",
                      (unsigned long long)fg_auto.motion_shader, fg_auto.slot, best);
        } else if (useful >= 8 && hits[fg_auto.convention] * 2 < useful)
            fg_auto.votes = 0;
        vkUnmapMemory(V.dev, fg_auto.memory);
    }
    fg_auto_dispose();
}
static void fg_auto_sample(vkimg_t *depth, vkimg_t *motion) {
    if (fg_auto.buffer || !fg_auto.history || fg_auto.sampled_frame == fg_auto.frame)
        return;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             NULL,
                             0,
                             256,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &bi, NULL, &fg_auto.buffer) != VK_SUCCESS)
        return;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, fg_auto.buffer, &req);
    uint32_t type = vk_mem_type(
        req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, type};
    if (type == UINT32_MAX || vkAllocateMemory(V.dev, &ai, NULL, &fg_auto.memory) != VK_SUCCESS ||
        vkBindBufferMemory(V.dev, fg_auto.buffer, fg_auto.memory, 0) != VK_SUCCESS) {
        fg_auto_dispose();
        return;
    }
    VkCommandBuffer cb = vk_cmd();
    vk_img_barrier_all(cb);
    for (unsigned j = 0; j < 2; ++j) {
        vkimg_t *im = j ? motion : depth;
        VkBufferImageCopy copies[16];
        for (unsigned i = 0; i < 16; ++i)
            copies[i] = (VkBufferImageCopy){
                16 * i + 8 * j,
                0,
                0,
                {j ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                {(int)((2 * (i % 4) + 1) * im->w / 8), (int)((2 * (i / 4) + 1) * im->h / 8), 0},
                {1, 1, 1}};
        vkCmdCopyImageToBuffer(cb, im->img, im->layout, fg_auto.buffer, 16, copies);
        im->last_use = mtl_last_fence() + 1;
    }
    VkBufferMemoryBarrier visible = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                     NULL,
                                     VK_ACCESS_TRANSFER_WRITE_BIT,
                                     VK_ACCESS_HOST_READ_BIT,
                                     VK_QUEUE_FAMILY_IGNORED,
                                     VK_QUEUE_FAMILY_IGNORED,
                                     fg_auto.buffer,
                                     0,
                                     VK_WHOLE_SIZE};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1,
                         &visible, 0, NULL);
    vk_img_barrier_all(cb);
    fg_auto.fence = mtl_last_fence() + 1;
    fg_auto.sampled_frame = fg_auto.frame;
    fg_auto.depth_format = depth->fmt;
    fg_auto.sampled_projection = fg_auto.projection;
    fg_auto.sampled_transform = fg_product(fg_auto.view, fg_auto.previous_clip);
}
