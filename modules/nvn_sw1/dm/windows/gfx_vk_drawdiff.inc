// NVN draw inputs as bound by the Eden replay. Called after both descriptor-reuse paths converge.
static const unsigned dd_nvn_stage[] = {1, 5, 4, 2, 3};

static const uint8_t *dd_pool_data(const vkpool_t *pool, uint64_t address, uint64_t size) {
    if (!pool || !pool->buf || address < pool->lo || address > pool->hi ||
        size > pool->hi - address || vk_gpu_pending(address, size) || vk_sub_gw_overlaps(address, size)) {
        return NULL;
    }
    // A device-local pool's upload shadow is its exact baseline only after outstanding writes merge.
    if (pool->dl) {
        if (!pool->synced || pool->rb_sub || pool->pc_wfence > vk_fence_done()) return NULL;
    } else if (pool->noncoh) return NULL;
    if (pool->zero_copy) return (const uint8_t *)(uintptr_t)address;
    return pool->shadow ? pool->shadow + (address - pool->lo) : NULL;
}

static const uint8_t *dd_guest_data(uint64_t address, uint64_t size) {
    const vkpool_t *pool = vk_drawdiff_pool(&address, size);
    return dd_pool_data(pool, address, size);
}

static const uint8_t *dd_ring_data(uint64_t address, uint64_t size) {
    const eden_ring *ring = g_rec_e->uring;
    for (int i = 0; i < ring->n; ++i) {
        const eden_chunk *chunk = &ring->c[i];
        if (address >= chunk->a && address - chunk->a < EDEN_CHUNK &&
            size <= EDEN_CHUNK - (address - chunk->a)) {
            return chunk->p + (address - chunk->a);
        }
    }
    return NULL;
}

static void dd_nvn_uniform(dd_record *record, unsigned stage, unsigned bank,
                           const eden_entry *entry, int dbuf, int *queries_known) {
    const unsigned shader = dd_nvn_stage[stage];
    const uint64_t size = dbuf ? entry->addr.range : entry->buffer.range;
    const uint64_t va = dbuf ? entry->addr.address : 0;
    const int push = is_push_bank((int)bank) && dm_sdk_ounce();
    const char *source = bank <= 2 ? "driver" : push ? "push" : "game";
    const int64_t bound_size = size == VK_WHOLE_SIZE ? DD_WHOLE : (int64_t)size;
    const p_bind_buf *slot = bank >= 3 && bank < 19 && !push ? &S.ubo[stage][bank - 3] : NULL;
    uint64_t address = slot ? slot->addr : 0;
    const vkpool_t *pool = vk_drawdiff_pool(&address, 1);
    const uint8_t *data = NULL;
    uint8_t *padded = NULL;
    if (size && size <= 65536 + 256) {
        data = dbuf ? dd_ring_data(va, size) : vk_drawdiff_scratch(entry->buffer.buffer, entry->buffer.offset, size);
        if (!data && pool) {
            uint64_t offset = 0;
            const int matches = dbuf ? pool->gpu && va >= pool->gpu && va - pool->gpu < pool->hi - pool->lo :
                                       entry->buffer.buffer == pool->buf;
            if (matches) {
                offset = dbuf ? va - pool->gpu : entry->buffer.offset;
                if (offset < pool->hi - pool->lo) {
                    address = pool->lo + offset;
                    data = dd_pool_data(pool, address, size);
                }
            }
        }
        if (!data && !dbuf && bank == 1) {
            const vkshader_t *s = S.sh[stage];
            if (s && s->c1 && s->c1_len && s->c1_buf && s->c1_buf == entry->buffer.buffer &&
                s->c1_off == entry->buffer.offset && s->c1_len <= size && size <= 65536) {
                if (s->c1_len == size) data = s->c1;
                else if ((padded = calloc(1, (size_t)size)) != NULL) {
                    memcpy(padded, s->c1, s->c1_len);
                    data = padded;
                }
            }
        }
    }
    dd_cbuf(record, shader, bank, bound_size, data, data ? (size_t)size : 0, source);
    if (slot && slot->addr) {
        if (pool && size && size != VK_WHOLE_SIZE) dd_queries_for_buffer(record, shader, bank, address, size, data, data ? size : 0);
        else *queries_known = 0;
    }
    if (!data) dd_note(record, "constant buffer contents unavailable at replay");
    free(padded);
}

static void dd_nvn_texel_bytes(dd_record *record, unsigned stage, unsigned ordinal, const tex_t *tex,
                               const eden_entry *entry, int dbuf) {
    if (!tex || !tex->mem || tex->d.target != NVN_TEXTURE_TARGET_BUFFER) return;
    const vkfmt_t *format = vk_fmt(tex->d.format);
    if (!format || !format->bpb) return;
    const uint64_t size = dbuf ? entry->addr.range : (uint64_t)tex->d.width * format->bpb;
    if (!size || size > 1024 * 1024) return;
    uint64_t address = (uintptr_t)tex->mem;
    const vkpool_t *pool = vk_drawdiff_pool(&address, size);
    if (!pool) return;
    const uint64_t offset = address - pool->lo;
    if (dbuf) {
        if (!pool->gpu || entry->addr.address < pool->gpu || entry->addr.address - pool->gpu != offset ||
            entry->addr.format != format->vk) return;
    } else if (!vk_drawdiff_texel_matches(entry->texel, pool->buf, offset, size, format->vk)) return;
    const uint8_t *bytes = dd_pool_data(pool, address, size);
    if (bytes) dd_texture_bytes(record, stage, ordinal, bytes, (size_t)size);
}

// Diagnostic (MP4 dark arm cannon, 12-02): an image texture's guest bytes (hash and first 16) and the host
// image's state, so a capture shows whether the game's data and the image the draw samples disagree.
enum { DD_IMAGE_HASH_MAX = 1024 * 1024 };
static uint64_t dd_words_hash(const uint8_t *bytes, uint64_t size) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint64_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        memcpy(&w, bytes + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
    }
    for (; i < size; i++) h = (h ^ bytes[i]) * 0x100000001b3ull;
    return h;
}
// Why the GPU-side copy of a guest range cannot be read now (the same tests dd_pool_data makes), or "readable"
static const char *dd_pool_state(uint64_t address, uint64_t size) {
    const vkpool_t *pool = vk_drawdiff_pool(&address, size);
    if (!pool) return "no single pool chunk";
    if (vk_gpu_pending(address, size)) return "GPU write pending";
    if (vk_sub_gw_overlaps(address, size)) return "GPU-written in this submission";
    if (pool->dl) {
        if (!pool->synced) return "device-local copy not synced";
        if (pool->rb_sub || pool->pc_wfence > vk_fence_done()) return "device-local copy readback pending";
        return "readable (device-local copy)";
    }
    if (pool->noncoh) return "non-coherent pool";
    if (pool->zero_copy) return "readable (zero-copy)";
    return pool->shadow ? "readable (shadow)" : "no shadow";
}
static void dd_hex16(char out[33], const uint8_t *bytes, uint64_t size) {
    out[0] = 0;
    for (unsigned i = 0; i < 16 && i < size; i++) snprintf(out + 2 * i, 3, "%02x", bytes[i]);
}
// The game's bytes are read from guest memory itself (the CPU's view), whatever state the GPU copy is in.
static void dd_nvn_image_contents(dd_record *record, unsigned stage, unsigned ordinal, const tex_t *tex) {
    if (!tex || !tex->mem || tex->d.target == NVN_TEXTURE_TARGET_BUFFER) return;
    uint64_t size = tex->L.size < DD_IMAGE_HASH_MAX ? tex->L.size : DD_IMAGE_HASH_MAX;
    const pool_t *pool = tex->pool;
    const int inside = pool && pool->mem && !pool->vp && tex->mem >= pool->mem &&
                       (uint64_t)(tex->mem - pool->mem) <= pool->size;
    if (!inside) size = 0;
    else if (size > pool->size - (uint64_t)(tex->mem - pool->mem)) size = pool->size - (uint64_t)(tex->mem - pool->mem);
    char head[33] = "";
    if (size) dd_hex16(head, tex->mem, size);
    const vkimg_t *im = vk_tex_peek(tex);
    char note[384];
    snprintf(note, sizeof note,
             "image %u:%u: guest %llu of %llu bytes hash %016llx head %s; GPU copy %s; host %s packaged %d gpu_w %d scaled %d pool %#llx+%#llx",
             stage, ordinal, (unsigned long long)size, (unsigned long long)tex->L.size,
             (unsigned long long)(size ? dd_words_hash(tex->mem, size) : 0), size ? head : "not in a plain pool",
             size ? dd_pool_state((uint64_t)(uintptr_t)tex->mem, size) : "-", im ? "image" : "none",
             im ? im->packaged : -1, im ? im->gpu_w : -1, im && im->scaled ? 1 : 0,
             (unsigned long long)(im ? im->pool : 0), (unsigned long long)(im ? im->off : 0));
    dd_note(record, note);
}
// A storage buffer the shader reads through c[cbuf][offset] (eden_ssbo): its address and size, the pool found for it, the buffer the
// descriptor really holds (the zero stand-in when no pool was found), and the game's first bytes there.
static void dd_nvn_storage(dd_record *record, unsigned stage, const nvn_eden_bind *b, uint32_t k, const eden_entry *e, int dbuf) {
    char note[384];
    if (b->cbuf == 0xFE || b->cbuf == 0xFF || b->indirect_offset != ~0u) {
        snprintf(note, sizeof note, "storage %u:c%u+%#x[%u]: special binding (cbuf %#x, indirect %#x)", dd_nvn_stage[stage], b->cbuf, b->offset, k,
                 b->cbuf, b->indirect_offset);
        dd_note(record, note);
        return;
    }
    const uint32_t off = b->offset + 16 * k;
    const uint64_t a = (uint64_t)eden_cbuf_word((int)stage, b->cbuf, off) | (uint64_t)eden_cbuf_word((int)stage, b->cbuf, off + 4) << 32;
    const uint64_t n = eden_cbuf_word((int)stage, b->cbuf, off + 8);
    const vkpool_t *p = a ? ((n ? vk_pool_of(a, n) : NULL) ?: vk_pool_of(a, 1)) : NULL;
    const char *bound = "?";
    if (!dbuf) {
        bound = e->buffer.buffer == vk_zero_buffer() ? "ZERO stand-in" : e->buffer.buffer == vk_wsink_buffer() ? "write sink" :
                p && e->buffer.buffer == p->buf ? "its pool buffer" : "another buffer";
    } else {
        bound = p && p->gpu && e->addr.address >= p->gpu && e->addr.address - p->gpu <= p->hi - p->lo ? "its pool buffer (address)" : "another address";
    }
    const uint64_t avail = p && a >= p->lo && a < p->hi ? p->hi - a : 0;
    const uint64_t take = avail < 64 ? avail : 64;
    char head[33] = "";
    if (take) dd_hex16(head, (const uint8_t *)(uintptr_t)a, take);
    const uint64_t hashed = avail < n ? avail : n < DD_IMAGE_HASH_MAX ? n : DD_IMAGE_HASH_MAX;
    uint64_t nonzero = 0, first_nonzero = UINT64_MAX;
    for (uint64_t i = 0; i < hashed; i++) {
        if (!((const uint8_t *)(uintptr_t)a)[i]) continue;
        nonzero++;
        if (first_nonzero == UINT64_MAX) first_nonzero = i;
    }
    snprintf(note, sizeof note,
             "storage %u:c%u+%#x[%u]%s: address %#llx size %llu; pool %s (chunk %#llx-%#llx, dl %d zero_copy %d synced %d); bound %s range %llu; "
             "guest hash %016llx over %llu (nonzero bytes %llu, first at %#llx) head %s; GPU copy %s",
             dd_nvn_stage[stage], b->cbuf, off, k, b->is_written || b->is_atomic ? " WRITTEN" : "", (unsigned long long)a, (unsigned long long)n, p ? "found" : "NONE",
             (unsigned long long)(p ? p->lo : 0), (unsigned long long)(p ? p->hi : 0), p ? p->dl : -1, p ? p->zero_copy : -1, p ? p->synced : -1,
             bound, (unsigned long long)(dbuf ? e->addr.range : e->buffer.range),
             (unsigned long long)(hashed ? dd_words_hash((const uint8_t *)(uintptr_t)a, hashed) : 0), (unsigned long long)hashed,
             (unsigned long long)nonzero, (unsigned long long)(first_nonzero == UINT64_MAX ? 0 : first_nonzero), take ? head : "-",
             hashed ? dd_pool_state(a, hashed) : "-");
    dd_note(record, note);
}

static void dd_nvn_texture(dd_record *record, unsigned stage, unsigned ordinal,
                           const nvn_eden_bind *binding, uint32_t element, const eden_entry *entry, int dbuf) {
    const uint64_t host = eden_handle((int)stage, binding, element);
    const int tid = host & 0xfffff;
    const int sid = (host >> 20) & 0xfff;
    const int sampled = binding->kind == NVN_EB_TEX;
    // The host registration tables concatenate NVN pools. GPU TIC/TSC indices start at the bound pool.
    const int ti = tid >= S.tex_base ? tid - S.tex_base : tid;
    const int si = sid >= S.samp_base ? sid - S.samp_base : sid;
    const uint64_t handle = (uint32_t)ti | (sampled ? ((uint64_t)(uint32_t)si << 20) : 0);
    const view_t *view = NULL;
    const tex_t *texture = NULL;
    if (tid) vk_tex_by_id(tid, &view, &texture);
    vk_drawdiff_view info = {DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN};
    const int texel = binding->kind == NVN_EB_TBUF || binding->kind == NVN_EB_IMG_TBUF;
    if (texel && !dbuf && vk_drawdiff_dummy_texel(entry->texel)) {
        info = (vk_drawdiff_view){16384, 1, 1, VK_FORMAT_R32_UINT, 1, 1, DD_UNKNOWN};
    } else if (texel && texture && texture->d.target == NVN_TEXTURE_TARGET_BUFFER) {
        const vkfmt_t *format = vk_fmt(texture->d.format);
        if (format && format->bpb && (dbuf ? entry->addr.address != 0 : entry->texel != VK_NULL_HANDLE)) {
            const int64_t width = dbuf ? (int64_t)(entry->addr.range / format->bpb) : texture->d.width;
            info = (vk_drawdiff_view){width, 1, 1, dbuf ? entry->addr.format : format->vk, 1, 1, DD_UNKNOWN};
        }
    } else if (!texel && texture) {
        vk_drawdiff_image_view(vk_tex_peek(texture), entry->image.imageView, &info);
    }
    dd_texture(record, dd_nvn_stage[stage], ordinal, handle, sampled ? si : DD_UNKNOWN, info.width,
               info.height, info.depth, info.format, info.levels, info.layers, info.type);
    if (texel) dd_nvn_texel_bytes(record, dd_nvn_stage[stage], ordinal, texture, entry, dbuf);
    else dd_nvn_image_contents(record, dd_nvn_stage[stage], ordinal, texture);
    if (info.width == DD_UNKNOWN) dd_note(record, "bound texture view unavailable");
}

static void dd_nvn_resources(dd_record *record, const nvn_eden_pipeline_info *pi, const eden_entry *entries) {
    unsigned ordinal[5] = {0};
    int queries_known = 1;
    for (uint32_t i = 0; i < pi->num_binds; ++i) {
        const nvn_eden_bind *binding = &pi->binds[i];
        const unsigned stage = binding->nvn_stage;
        if (stage >= 5) continue;
        if (binding->kind == NVN_EB_SSBO) {
            for (uint32_t j = 0; j < binding->count; ++j) {
                const uint64_t at = (uint64_t)binding->first_entry + j;
                if (at < pi->num_entries && at < EDEN_MAXE) dd_nvn_storage(record, stage, binding, j, &entries[at], pi->descriptor_buffer);
            }
            continue;
        }
        for (uint32_t j = 0; j < binding->count; ++j) {
            if (binding->first_entry >= pi->num_entries || j >= pi->num_entries - binding->first_entry ||
                binding->first_entry + j >= EDEN_MAXE) {
                dd_note(record, "reflected descriptor outside captured payload");
                queries_known = 0;
                break;
            }
            const eden_entry *entry = &entries[binding->first_entry + j];
            if (binding->kind == NVN_EB_UBO) {
                dd_nvn_uniform(record, stage, binding->cbuf + j, entry, pi->descriptor_buffer, &queries_known);
            } else {
                dd_nvn_texture(record, stage, ordinal[stage]++, binding, j, entry, pi->descriptor_buffer);
            }
        }
    }
    dd_query_coverage(record, queries_known);
}

static void dd_nvn_vertices(dd_record *record, const nvn_eden_pipeline_info *pi, const nvn_eden_draw_state *state) {
    uint32_t streams = 0;
    for (uint32_t i = 0; i < state->num_attribs; ++i) {
        const typeof(state->attrib[0]) *a = &state->attrib[i];
        if (a->stream >= 16 || !(pi->vs_inputs & (1u << a->location))) continue;
        va_st attr;
        memcpy(&attr, &S.vattr[a->location], sizeof attr);
        const int bytes = nvn_fmt_bpb(attr.fmt, NULL, NULL);
        dd_attribute(record, a->location, a->stream, a->vk_format, a->offset, bytes ? bytes : DD_UNKNOWN);
        streams |= 1u << a->stream;
    }
    for (unsigned stream = 0; stream < 16; ++stream) {
        if (!(streams & (1u << stream))) continue;
        int64_t bound = DD_UNKNOWN;
        if (pi->vertex_pull) {
            bound = g_vpull_tab[stream].size;
        } else if (g_eden_vbm[stream].gen == g_cmd_gen && g_eden_vbm[stream].b) {
            const VkDeviceSize length = g_eden_vbm[stream].len;
            bound = pi->vertex_buffer_sizes && length ? (int64_t)length : DD_WHOLE;
        }
        dd_stream(record, stream, state->stream[stream].stride, state->stream[stream].divisor,
                  S.vbuf[stream].size, bound);
    }
}

static void dd_nvn_state(dd_record *record, const nvn_eden_pipeline_info *pi,
                         const nvn_eden_draw_state *state, const nvn_eden_dyn *dyn) {
    dd_state(record, "viewport_indexed", pi->viewport_indexed);
    dd_state(record, "depth_test", dyn->depth_test);
    dd_state(record, "depth_write", dyn->depth_write);
    dd_state(record, "depth_func", dyn->depth_compare);
    dd_state(record, "stencil_test", dyn->stencil_test);
    dd_state(record, "cull_mode", dyn->cull_mode);
    dd_state(record, "front_face", dyn->front_face);
    dd_state(record, "depth_clamp", state->depth_clamp);
    dd_state(record, "rasterizer_discard", dyn->rasterizer_discard);
    for (int face = 0; face < 2; ++face) {
        static const char *const names[2][7] = {
            {"stencil_front_func", "stencil_front_fail", "stencil_front_pass", "stencil_front_depth_fail",
             "stencil_front_ref", "stencil_front_mask", "stencil_front_write_mask"},
            {"stencil_back_func", "stencil_back_fail", "stencil_back_pass", "stencil_back_depth_fail",
             "stencil_back_ref", "stencil_back_mask", "stencil_back_write_mask"},
        };
        dd_state(record, names[face][0], vk_compare_op(state->stencil_func[face]));
        dd_state(record, names[face][1], sop(state->stencil_fail[face]));
        dd_state(record, names[face][2], sop(state->stencil_zpass[face]));
        dd_state(record, names[face][3], sop(state->stencil_zfail[face]));
        dd_state(record, names[face][4], (uint32_t)S.sref[face]);
        dd_state(record, names[face][5], (uint32_t)S.smask[face]);
        dd_state(record, names[face][6], (uint32_t)S.swmask[face]);
    }
    for (unsigned i = 0; i < state->num_colors && i < 8; ++i) {
        if (!state->color_format[i]) continue;
        const typeof(state->blend[0]) *blend = &state->blend[i];
        unsigned mask = state->channel_mask[i];
        if ((pi->dyn & (NVN_ED_EDS3_BLEND | NVN_ED_COLOR_WRITE_ENABLE)) && dyn->mask_unwritten &&
            !(pi->frag_outputs & (1u << i))) mask = 0;
        int enabled = (state->blend_enable >> i) & 1;
        if ((pi->dyn & NVN_ED_EDS3_BLEND) && nvn_eden_color_is_integer(state->color_format[i])) enabled = 0;
        dd_blend(record, i, enabled, bfac(blend->func_src),
                 bfac(blend->func_dst), bop(blend->eq), bfac(blend->func_src_a),
                 bfac(blend->func_dst_a), bop(blend->eq_a), mask);
        dd_target(record, i, (int64_t)P_att[i].w * pass_scale, (int64_t)P_att[i].h * pass_scale, P_att[i].fmt);
    }
    if (state->depth_format) {
        dd_target(record, -1, (int64_t)P_att[8].w * pass_scale, (int64_t)P_att[8].h * pass_scale, P_att[8].fmt);
    }
    for (uint32_t i = 0; i < pi->num_viewports && i < 16; ++i) {
        const VkViewport vp = i && (S.vp_set & (1u << i)) ? make_vk_viewport((int)i) : g_bc.vp;
        const VkRect2D sc = i && (S.sc_m_set & (1u << i)) ? physical_rect(scissor_rect_i((int)i)) : g_bc.sc;
        dd_viewport(record, i, vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth);
        dd_scissor(record, i, sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height);
    }
}

static void dd_nvn_args(dd_draw *draw, const p_draw *arrays, const p_draw_idx *elements,
                        uint64_t indirect_address, int64_t restart) {
    draw->indexed = elements != NULL;
    draw->indirect = indirect_address != 0;
    draw->args_known = 1;
    const int prim = elements ? elements->prim : arrays->prim;
    const int mesh = prim == DM_PRIM_MESH_TASKS;
    draw->topology = mesh ? DD_UNKNOWN : (int64_t)topo(prim == 7 ? 4 : prim);
    draw->restart = restart;
    draw->index_bits = elements && elements->itype >= 0 && elements->itype <= 2 ? 8 << elements->itype : DD_UNKNOWN;
    draw->count = elements ? elements->count : arrays->count;
    draw->instances = elements ? elements->instances : arrays->instances;
    if (!draw->instances) draw->instances = 1;
    draw->first_vertex = elements ? 0 : arrays->first;
    draw->first_index = 0;
    draw->base_vertex = elements ? elements->base_vertex : 0;
    draw->base_instance = elements ? elements->base_instance : arrays->base_instance;
    if (!draw->indirect) return;
    const size_t bytes = elements ? 20 : mesh ? 8 : 16;
    const uint8_t *data = dd_guest_data(indirect_address, bytes);
    if (!data) {
        draw->args_known = 0;
        draw->count = draw->instances = draw->first_index = draw->first_vertex = DD_UNKNOWN;
        draw->base_vertex = draw->base_instance = DD_UNKNOWN;
        return;
    }
    uint32_t values[5] = {0};
    memcpy(values, data, bytes);
    draw->count = values[0];
    draw->instances = mesh ? 1 : values[1];
    if (elements) {
        draw->first_index = values[2];
        draw->base_vertex = (int32_t)values[3];
        draw->base_instance = values[4];
    } else {
        draw->first_vertex = mesh ? values[1] : values[2];
        draw->base_instance = mesh ? 0 : values[3];
    }
}

static void dd_nvn_indices(dd_record *record, const dd_draw *draw, const p_draw_idx *elements) {
    if (!elements || !draw->args_known || !draw->count) return;
    if (draw->index_bits == DD_UNKNOWN || draw->count < 0 || draw->first_index < 0) {
        dd_note(record, "invalid index format or arguments");
        return;
    }
    const uint64_t width = draw->index_bits / 8;
    const uint64_t offset = (uint64_t)draw->first_index * width;
    const uint64_t size = (uint64_t)draw->count * width;
    const uint8_t *bytes = offset <= UINT64_MAX - elements->ibuf ? dd_guest_data(elements->ibuf + offset, size) : NULL;
    if (!bytes) {
        dd_note(record, "index bytes unavailable or GPU-written");
        return;
    }
    const uint32_t marker = UINT32_MAX >> (32 - draw->index_bits);
    dd_indices(record, bytes, size, draw->index_bits, draw->restart == 1, marker);
}

static void drawdiff_capture(uint64_t frame, const p_draw *arrays, const p_draw_idx *elements,
                             const nvn_eden_pipeline_info *pi, const nvn_eden_draw_state *state,
                             const nvn_eden_dyn *dyn, const eden_entry *entries, const char *reason) {
    const uint64_t indirect = elements ? elements->ind : arrays->ind;
    const uint64_t count_address = elements ? elements->mdi_cnt : arrays->mdi_cnt;
    const int mesh = arrays && arrays->prim == DM_PRIM_MESH_TASKS;
    uint32_t count = 1;
    uint64_t stride = 0;
    if (indirect && mesh && (count_address || arrays->count > 1)) {
        count = arrays->count > 4096 ? 4096u : arrays->count > 0 ? (uint32_t)arrays->count : 1u;
        stride = g_mdi_stride >= 8 ? g_mdi_stride : 8;
    } else if (count_address && count_address == g_mdi_cnt && g_mdi_n > 0 && mdi_on()) {
        count = (uint32_t)g_mdi_n;
        stride = g_mdi_stride;
    }
    int unknown_count = 0;
    if (count_address && ((mesh && indirect) || (count_address == g_mdi_cnt && mdi_on()))) {
        const uint8_t *bytes = dd_guest_data(count_address, 4);
        if (bytes) {
            uint32_t live;
            memcpy(&live, bytes, sizeof live);
            if (live < count) count = live;
        } else {
            unknown_count = 1;
            count = 1;
        }
    }
    uint64_t hashes[6] = {0};
    if (pi) memcpy(hashes, pi->unique_hashes, sizeof hashes);
    else for (unsigned st = 0; st < 5; ++st) {
        if (S.sh[st] && S.sh[st]->eden) hashes[dd_nvn_stage[st]] = nvn_eden_shader_hash(S.sh[st]->eden);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (i && stride > (UINT64_MAX - indirect) / i) break;
        dd_draw draw = {0};
        dd_nvn_args(&draw, arrays, elements, indirect + i * stride, dyn ? dyn->primitive_restart : DD_UNKNOWN);
        if (unknown_count) {
            draw.args_known = 0;
            draw.count = draw.instances = draw.first_vertex = draw.first_index = DD_UNKNOWN;
            draw.base_vertex = draw.base_instance = DD_UNKNOWN;
        }
        dd_record *record = dd_begin(DD_NVN, frame, &draw, hashes);
        if (!record) return;
        for (unsigned st = 0; st < 5; ++st) {
            if (S.sh[st]) dd_guest_shader(record, dd_nvn_stage[st], S.sh[st]->key);
        }
        if (!draw.args_known) dd_note(record, "indirect arguments or live draw count unavailable");
        if (pi) {
            dd_nvn_indices(record, &draw, elements);
            dd_nvn_vertices(record, pi, state);
            dd_nvn_resources(record, pi, entries);
            dd_nvn_state(record, pi, state, dyn);
        } else {
            dd_bindings_unavailable(record, reason);
        }
        dd_end(record);
    }
}

static void drawdiff_unavailable(const p_draw *arrays, const p_draw_idx *elements, const char *reason) {
    const uint64_t frame = __atomic_load_n(&vk_drawdiff_frame, __ATOMIC_ACQUIRE);
    if (frame != UINT64_MAX) drawdiff_capture(frame, arrays, elements, NULL, NULL, NULL, NULL, reason);
}
