// fgrecon (NPARK 11-29: Xenoblade Chronicles 3 at 2X, held to 30 fps, with DLSS frame generation to 60). Reference: xc3-recomp
// (github.com/jmars125/xc3-recomp, MIT) runtime/vk_tup.c and vk_exec_draw.c tup_draw, runtime/vk_sl.cpp's camera constants.
//
// The game draws its scene at half the output size and brings it to the output size with a temporal reconstruction of its own: five
// full-screen draws whose fragment shaders sample the tonemapped colour (texture slot 0), its motion vectors (slot 2, an RGB10A2 G-buffer
// target) and the scene depth (slot 3). DLSS-G needs exactly that depth and motion. At the first of those draws in a frame (found by its
// textures, not by a shader key: our keys are not xc3-recomp's SPIR-V hashes), before its pass opens, a compute pass (fgr_prep.comp)
// copies the depth to R32F and decodes the motion to UV offsets (RG16F) in images of ours, and both go to DLSS-G (nvn_fg_tag) with a
// camera: the world matrix the identity and a projection from the game's field of view (xc3-recomp: 70 degrees, near 0.1) with a far
// plane, so the clip-to-previous-clip matrix is the identity and the motion vectors carry all of the motion (cameraMotionIncluded).
// The jitter: the game alternates a quarter pixel each frame; its phase is the reconstruction's block c4 [2].z.
// The game's own reconstruction draws are left as they are. Anything unexpected (a texture missing, another format or size, the pass
// not made) skips the frame with the reason in the log, and DLSS-G then stands aside for it (optical interpolation as before).
// Policy fg_recon (nvnh_policy.c, Xenoblade 3), NXN1X_FG_RECON=0 off. Only while frame generation collects (nvn_fg_collecting)
static uint64_t c2_handle(int st, int off);   // (below: the driver's handle table c2)
enum { FGR_DEPTH, FGR_MOTION, FGR_NIMG, FGR_NO = 4096 };
static const VkFormat k_fgr_fmt[FGR_NIMG] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
static struct {
    int state;   // 0 not made, 1 ready, -1 failed
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkSampler nearest;
    VkImage img[FGR_NIMG]; VkDeviceMemory mem[FGR_NIMG]; VkImageView view[FGR_NIMG]; uint32_t w, h; int fresh;
    uint64_t frame, last_tag, tags, frames_seen;
    uint64_t seen[4];   // the search (fgr_search_line): shaders looked at, with all three textures, a depth in slot 3, an RGB10A2 in slot 2
    int said_source;
    uint64_t fs_yes[8]; int nyes; int ds[8], ds2[8], ms[8];   // reconstruction shaders found, with their two depth slots and their motion slot
    int depth_slot_said;   // the depth slot last logged as this frame's
    int ndepth_said;
    int cam_said;   // the camera in use last logged: 1 the game's, 0 the fixed one
    uint64_t fs_no[FGR_NO];   // fragment shaders that are not the reconstruction (open addressing; a full table forgets nothing, it only stops adding)
    char why[192];
} g_fgr;
// policy fg_recon (Xenoblade 3), and NXN1X_FG_RECON=0 turns it off live too (a DM_CTL "env" line: read again when the environment changes)
static int fgr_policy(void) {
    static long gen = -1;
    static int off;
    if (gen != dm_env_gen) {
        gen = dm_env_gen;
        const char *e = getenv("NXN1X_FG_RECON");
        const int was = off;
        off = e && *e == '0';
        if (off != was) VKLOG("fgrecon: %s (NXN1X_FG_RECON, live)", off ? "off" : "on");
    }
    return !off && nvnh_opt(NVNH_OPT_FG_RECON) != 0;
}
static int fgr_owner(void) { return fgr_policy() && g_fgr.tags && g_tex_frame <= g_fgr.last_tag + 2; }   // fg_auto stands aside (one camera a frame)
static void fgr_why(const char *w) {
    if (!strcmp(w, g_fgr.why)) return;
    snprintf(g_fgr.why, sizeof g_fgr.why, "%s", w);
    VKLOG("fgrecon: %s", w);
}
static int fgr_ready(void) {
    if (g_fgr.state) return g_fgr.state > 0;
    g_fgr.state = -1;
    VkDescriptorSetLayoutBinding b[4];
    for (uint32_t i = 0; i < 4; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 4, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_fgr.dsl)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
    vk_dsl_register(g_fgr.dsl, b, 4);
    const VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};   // size, the sign source (fgr_prep.comp)
    const VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_fgr.dsl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_fgr.pl)) return 0;
    VkShaderModule m;
    const VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fgr_prep_comp_spv, fgr_prep_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) return 0;
    const VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_fgr.pl, VK_NULL_HANDLE, -1};
    const VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_fgr.pipe);
    vkDestroyShaderModule(V.dev, m, NULL);
    if (r) return 0;
    const VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (vkCreateSampler(V.dev, &si, NULL, &g_fgr.nearest)) return 0;
    g_fgr.state = 1;
    VKLOG("fgrecon: ready (depth and motion pass made)");
    return 1;
}
static int fgr_images(uint32_t w, uint32_t h) {   // ours at the render size; made again when it changes (the device idle first)
    if (g_fgr.img[0] && g_fgr.w == w && g_fgr.h == h) return 1;
    if (g_fgr.img[0]) {
        vkDeviceWaitIdle(V.dev);
        for (int i = 0; i < FGR_NIMG; i++) {
            vkDestroyImageView(V.dev, g_fgr.view[i], NULL);
            vkDestroyImage(V.dev, g_fgr.img[i], NULL);
            vkFreeMemory(V.dev, g_fgr.mem[i], NULL);
            g_fgr.img[i] = VK_NULL_HANDLE;
        }
    }
    for (int i = 0; i < FGR_NIMG; i++)
        if (!ootdl_img(w, h, k_fgr_fmt[i], 0, &g_fgr.img[i], &g_fgr.mem[i], &g_fgr.view[i])) return 0;
    g_fgr.w = w;
    g_fgr.h = h;
    g_fgr.fresh = 1;
    VKLOG("fgrecon: depth and motion images %ux%u made", w, h);
    return 1;
}
static int fgr_known(const uint64_t *keys, int n, uint64_t k) {
    for (int i = 0; i < n; i++) if (keys[i] == k) return 1;
    return 0;
}
// the not-the-reconstruction table: one probe run per draw (most draws' shaders are in it after their first draw)
static uint32_t fgr_no_slot(uint64_t k) { return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 52) & (FGR_NO - 1); }
static int fgr_is_no(uint64_t k) {
    for (uint32_t i = fgr_no_slot(k), n = 0; n < 16; i = (i + 1) & (FGR_NO - 1), n++) {
        if (g_fgr.fs_no[i] == k) return 1;
        if (!g_fgr.fs_no[i]) return 0;
    }
    return 0;
}
static void fgr_add_no(uint64_t k) {
    for (uint32_t i = fgr_no_slot(k), n = 0; n < 16; i = (i + 1) & (FGR_NO - 1), n++)
        if (!g_fgr.fs_no[i]) { g_fgr.fs_no[i] = k; return; }
}
// The texture of fragment texture slot s (the driver's handle table c2 at 0x20 + 8 s), copied into t / v (vk_tex_by_id answers presence only,
// with pointers into one thread-local copy that the next lookup overwrites), and its image if one exists (vk_tex_peek: nothing made or uploaded)
typedef struct { tex_t t; view_t v; int has_v; } fgr_tex;
static vkimg_t *fgr_slot(int s, fgr_tex *out) {
    const uint64_t h = c2_handle(1, 0x20 + 8 * s);
    if (!h) return NULL;
    const tex_t *t = NULL;
    const view_t *v = NULL;
    if (!vk_tex_by_id((int)(h & 0xfffff), &v, &t) || !t) return NULL;
    out->t = *t;
    out->has_v = v != NULL;
    if (v) out->v = *v;
    return vk_tex_peek(&out->t);
}
static int fgr_is_depth(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
// prepare_draw_body, the replay thread, before the draw's pass opens
// Live knobs (DM_CTL "env" lines, read again when the environment changes; logged when they change), to settle the conventions in one run:
//   NXN1X_FG_MVSIGN  bit 0 flips the motion's x, bit 1 its y (default 0)
//   NXN1X_FG_MVSCALE the motion's scale (default 1: UV offsets)
//   NXN1X_FG_DEPTH   -1 the depth rendered to last (default), 0 the first depth slot, 1 the second
//   NXN1X_FG_JITTER  0 none (default), 1 a quarter pixel alternating with the frame's parity, 2 the same with the other phase
//   NXN1X_FG_SIGNSRC where the motion's signs are: 1 the 2-bit alpha (default: with blue, xc3-recomp's reading, one direction of each axis judders), 0 blue,
//                    2 blue with x and y swapped, 3 alpha swapped
static struct { long gen; int sign, depth, jitter, signsrc; float scale; } g_fgk = {-1, 0, -1, 0, 1, 1.0f};
static void fgr_knobs(void) {
    if (g_fgk.gen == dm_env_gen) return;
    g_fgk.gen = dm_env_gen;
    const char *e;
    const int sign = (e = getenv("NXN1X_FG_MVSIGN")) ? atoi(e) & 3 : 0;
    const float scale = (e = getenv("NXN1X_FG_MVSCALE")) && atof(e) > 0 ? (float)atof(e) : 1.0f;
    const int depth = (e = getenv("NXN1X_FG_DEPTH")) && *e ? atoi(e) : -1;
    const int jitter = (e = getenv("NXN1X_FG_JITTER")) ? atoi(e) : 0;
    const int signsrc = (e = getenv("NXN1X_FG_SIGNSRC")) ? atoi(e) & 3 : 1;
    if (sign != g_fgk.sign || scale != g_fgk.scale || depth != g_fgk.depth || jitter != g_fgk.jitter || signsrc != g_fgk.signsrc)
        VKLOG("fgrecon: knobs: motion sign %d, motion scale %g, depth %d, jitter %d, sign source %d", sign, scale, depth, jitter, signsrc);
    g_fgk.sign = sign;
    g_fgk.scale = scale;
    g_fgk.depth = depth;
    g_fgk.jitter = jitter;
    g_fgk.signsrc = signsrc;
}
static void fgr_search_line(void) {   // every 600 presents while nothing was found: what the search saw
    static uint64_t at;
    if (g_fgr.tags || g_tex_frame < at + 600) return;
    at = g_tex_frame;
    VKLOG("fgrecon: no reconstruction draw found yet (present %llu): shaders looked at %llu, with a depth and an RGB10A2 %llu, with a depth %llu, with an RGB10A2 %llu (slots 0-11); "
          "frame generation collecting %d",
          (unsigned long long)g_tex_frame, (unsigned long long)g_fgr.seen[0], (unsigned long long)g_fgr.seen[1], (unsigned long long)g_fgr.seen[2],
          (unsigned long long)g_fgr.seen[3], nvn_fg_collecting());
}
static void fgr_draw(void) {
    if (g_wk || !fgr_policy() || !S.sh[1]) return;
    if (!g_fgr.said_source) {
        g_fgr.said_source = 1;
        nvn_fg_explicit_source();   // fgquit would stop collecting before the first scene
    }
    fgr_knobs();
    fgr_search_line();
    if (!nvn_fg_collecting()) return;
    if (g_fgr.frame == g_tex_frame) return;   // one hand-over a frame: the first reconstruction draw
    const uint64_t fs = S.sh[1]->key;
    if (!fs || fgr_is_no(fs)) return;
    // the slots: xc3-recomp names 0 colour, 2 motion, 3 depth, but our handle table's slot order did not match (11-29 run). So the fragment
    // texture slots 0-11 are searched for a depth and an RGB10A2 image of the same size, and a shader that has them keeps its two slots
    int yes = -1;
    for (int i = 0; i < g_fgr.nyes; i++) if (g_fgr.fs_yes[i] == fs) yes = i;
    int ds = yes >= 0 ? g_fgr.ds[yes] : -1, ms = yes >= 0 ? g_fgr.ms[yes] : -1;
    fgr_tex mt, dt;
    vkimg_t *mim = NULL, *dim = NULL;
    if (yes < 0) {
        enum { FGR_SLOTS = 12 };
        fgr_tex all[FGR_SLOTS];
        vkimg_t *im[FGR_SLOTS];
        int depth = 0, packed = 0;
        for (int s = 0; s < FGR_SLOTS; s++) {
            im[s] = fgr_slot(s, &all[s]);
            if (im[s] && im[s]->samples <= 1 && fgr_is_depth(im[s]->fmt) && ds < 0) ds = s;
            depth += im[s] && fgr_is_depth(im[s]->fmt);
            packed += im[s] && (im[s]->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || im[s]->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        }
        for (int s = 0; s < FGR_SLOTS && ds >= 0 && ms < 0; s++)
            if (im[s] && im[s]->samples <= 1 && (im[s]->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || im[s]->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) &&
                im[s]->w == im[ds]->w && im[s]->h == im[ds]->h)
                ms = s;
        g_fgr.seen[0]++;
        g_fgr.seen[1] += depth && packed;
        g_fgr.seen[2] += depth != 0;
        g_fgr.seen[3] += packed != 0;
        if (depth && g_fgr.ndepth_said < 24) {   // what samples a depth: the search's view of it (log only)
            char b[400];
            int o = 0;
            for (int s = 0; s < FGR_SLOTS && o < (int)sizeof b - 40; s++)
                if (im[s]) o += snprintf(b + o, sizeof b - (size_t)o, " %d:%ux%u/%d", s, im[s]->w, im[s]->h, (int)im[s]->fmt);
            g_fgr.ndepth_said++;
            VKLOG("fgrecon: fragment shader %016llx samples a depth; its slots (slot:size/format):%s", (unsigned long long)fs, b);
        }
        // the reconstruction samples targets drawn earlier in its frame, so all of them exist whenever it runs: any other shader is not it
        // the reconstruction reads this frame's depth and the previous one: a deferred lighting pass also samples a depth and RGB10A2 G-buffer targets of
        // the scene's size, but one depth only. Two depths of that size are required (the first slot taken as this frame's; the depth log shows both)
        int same_depths = 0;
        for (int s = 0; s < FGR_SLOTS && ds >= 0; s++) same_depths += im[s] && fgr_is_depth(im[s]->fmt) && im[s]->w == im[ds]->w && im[s]->h == im[ds]->h;
        if (ds < 0 || ms < 0 || same_depths < 2) {
            fgr_add_no(fs);
            return;
        }
        if (g_fgr.nyes >= 8) return;
        yes = g_fgr.nyes++;
        g_fgr.fs_yes[yes] = fs;
        g_fgr.ds2[yes] = -1;
        for (int s = 0; s < FGR_SLOTS; s++)
            if (s != ds && im[s] && fgr_is_depth(im[s]->fmt) && im[s]->w == im[ds]->w && im[s]->h == im[ds]->h && g_fgr.ds2[yes] < 0) g_fgr.ds2[yes] = s;
        g_fgr.ds[yes] = ds;
        g_fgr.ms[yes] = ms;
        dt = all[ds];
        mt = all[ms];
        dim = im[ds];
        mim = im[ms];
        VKLOG("fgrecon: reconstruction draw found: fragment shader %016llx, depth in slot %d (%ux%u fmt %d), motion in slot %d (fmt %d)",
              (unsigned long long)fs, ds, dim->w, dim->h, (int)dim->fmt, ms, (int)mim->fmt);
    } else {
        dim = fgr_slot(ds, &dt);
        mim = fgr_slot(ms, &mt);
    }
    // the two depths are this frame's and the frame before's, and they swap slots between frames: the one rendered to last is this frame's (2X: the
    // scaled image is the one rendered to). With the older one DLSS-G saw last frame's depth, wrong most where it changes fast: near ground, looking down
    {
        fgr_tex d2t;
        const int s2 = g_fgr.ds2[yes];
        vkimg_t *d2 = s2 >= 0 ? fgr_slot(s2, &d2t) : NULL;
        if (d2 && dim && fgr_is_depth(d2->fmt) && d2->w == dim->w && d2->h == dim->h) {
            const vkimg_t *a = dim->scaled_valid && dim->scaled ? dim->scaled : dim, *b = d2->scaled_valid && d2->scaled ? d2->scaled : d2;
            int used = ds;
            fgr_knobs();
            if (g_fgk.depth == 1 || (g_fgk.depth < 0 && b->wseq > a->wseq)) {
                dim = d2;
                dt = d2t;
                used = s2;
            }
            if (used != g_fgr.depth_slot_said) {
                g_fgr.depth_slot_said = used;
                if (g_fgr.tags < 16) VKLOG("fgrecon: this frame's depth is slot %d (rendered to last: %llu against %llu)", used,
                                           (unsigned long long)(used == ds ? a->wseq : b->wseq), (unsigned long long)(used == ds ? b->wseq : a->wseq));
            }
        }
    }
    const int fits = mim && dim && fgr_is_depth(dim->fmt) && dim->samples <= 1 && mim->samples <= 1 &&
                     (mim->fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || mim->fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) &&
                     mim->w == dim->w && mim->h == dim->h;
    if (!fits) { fgr_why("a reconstruction draw's textures are not as expected this frame: frame skipped"); return; }
    g_fgr.frame = g_tex_frame;
    if (!fgr_ready()) { VKRED_ONCE(200, "fgrecon: its pass could not be made: frame generation without these inputs"); return; }
    if (S.pass_open) vk_end_pass_land();
    vkimg_t *dimv = NULL, *mimv = NULL;
    VkImageView dview = vk_tex_view(&dt.t, dt.has_v ? &dt.v : NULL, 1, 0, VK_VIEW_SAMPLED, &dimv);
    VkImageView mview = vk_tex_view(&mt.t, mt.has_v ? &mt.v : NULL, 1, 0, VK_VIEW_SAMPLED, &mimv);
    if (!dview || !mview || !dimv || !mimv || !(dimv->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) { fgr_why("no sampled view of the depth or the motion: frame skipped"); return; }
    // at 2X the targets the game drew are the scaled images (what the game's own draws sample, tex_desc_for)
    if (dimv->scaled_valid && dimv->scaled) {
        const VkImageView v = vk_rescaled_view(dimv, &dt.t, dt.has_v ? &dt.v : NULL, 1, 0, 0);
        if (v) { dview = v; dimv = dimv->scaled; }
    }
    if (mimv->scaled_valid && mimv->scaled) {
        const VkImageView v = vk_rescaled_view(mimv, &mt.t, mt.has_v ? &mt.v : NULL, 1, 0, 0);
        if (v) { mview = v; mimv = mimv->scaled; }
    }
    if (dimv->w != mimv->w || dimv->h != mimv->h) { fgr_why("the depth and the motion are of different sizes (one scaled, one not): frame skipped"); return; }
    const uint32_t w = dimv->w, h = dimv->h;
    if (!fgr_images(w, h)) { VKRED_ONCE(201, "fgrecon: its %ux%u images could not be made", w, h); return; }
    // the jitter's phase and the sizes (block c4 of the reconstruction: [0].xy the scene's size, [1].xy the output's, [2].z the phase)
    float c4[12];
    ubo_read_bound(1, 1, 0, sizeof c4, (uint8_t *)c4);
    if (g_fgr.frames_seen++ < 2) {
        VKLOG("fgrecon: c4 %g %g %g %g | %g %g %g %g | %g %g %g %g (images %ux%u)", c4[0], c4[1], c4[2], c4[3], c4[4], c4[5], c4[6], c4[7], c4[8], c4[9],
              c4[10], c4[11], w, h);
        // where the reconstruction's blocks are (log only): every bound uniform register of its vertex and fragment stages, size and first 12 floats, to place
        // the jitter phase (xc3-recomp: c4 [2].z) and the camera block (c3) for real camera constants
        for (int st = 0; st < 2; st++)
            for (int reg = 0; reg < 8; reg++) {
                const p_bind_buf *u = &S.ubo[st][reg];
                if (!u->addr) continue;
                float f[12];
                ubo_read_bound(st, reg, 0, sizeof f, (uint8_t *)f);
                VKLOG("fgrecon: stage %d register %d (%llu bytes): %g %g %g %g | %g %g %g %g | %g %g %g %g", st, reg, (unsigned long long)u->size,
                      f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11]);
            }
    }
    VkCommandBuffer cb = vk_cmd();
    wb_use(dimv, WB_COPY);
    wb_use(mimv, WB_COPY);
    // no vk_tex_prepare: these are the game's targets, already drawn this frame. Its barrier starts from UNDEFINED when an image's layout field is not
    // GENERAL (a 2X scaled image's is not kept), which threw the depth and motion away: black ground behind the grass in the next passes
    const uint64_t lu = mtl_last_fence() + 1;
    dimv->last_use = lu;
    mimv->last_use = lu;
    if (g_fgr.fresh) {
        g_fgr.fresh = 0;
        VkImageMemoryBarrier ib[FGR_NIMG];
        for (int i = 0; i < FGR_NIMG; i++)
            ib[i] = (VkImageMemoryBarrier){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_fgr.img[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, FGR_NIMG, ib);
    }
    vk_img_barrier_all(cb);
    {
        const VkDescriptorSet set = vk_alloc_set(g_fgr.dsl);
        const VkDescriptorImageInfo ii[4] = {{g_fgr.nearest, dview, VK_IMAGE_LAYOUT_GENERAL}, {g_fgr.nearest, mview, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, g_fgr.view[FGR_DEPTH], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, g_fgr.view[FGR_MOTION], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[4];
        for (uint32_t i = 0; i < 4; i++)
            wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i, 0, 1,
                                           i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[i], NULL, NULL};
        vkUpdateDescriptorSets(V.dev, 4, wr, 0, NULL);
        const int32_t pc[3] = {(int32_t)w, (int32_t)h, g_fgk.signsrc};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_fgr.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_fgr.pl, 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, g_fgr.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    }
    vk_img_barrier_all(cb);
    // the camera (xc3-recomp vk_sl.cpp): the identity as the world matrix, a projection of the game's field of view (row vectors, depth 0 near, 1 far)
    const float far_z = 1000000.0f, aspect = (float)w / (float)h;
    float near_z = 0.1f;   // the game's when its camera block is read (below)
    float sx = 1.0f / tanf(1.222f * 0.5f) / aspect, sy = 1.0f / tanf(1.222f * 0.5f);
    fg_matrix W = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    // the game's camera (11-29 register map): vertex register 3 holds the view's rows scaled by the projection, x by P00 and y by P11, z as it is, each
    // with its translation (rows 0-2: P00 0.80 and P11 1.43, their ratio the 16:9 aspect, 70 degrees). Taken when it checks out (an orthonormal rotation
    // once the scales are taken off, the ratio the aspect); else the fixed camera above. NXN1X_FG_RECON_CAM=0 (live): the fixed camera
    const char *ce = getenv("NXN1X_FG_RECON_CAM");
    int cam_ok = 0;
    if (!(ce && *ce == '0') && S.ubo[0][3].addr && S.ubo[0][3].size >= 64) {
        float r[16];   // the view-projection's rows x, y, z, w (column vectors): z = w - near, an infinite far plane (depth 0 near, 1 far)
        ubo_read_bound(0, 3, 0, sizeof r, (uint8_t *)r);
        const float n0 = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]), n1 = sqrtf(r[4] * r[4] + r[5] * r[5] + r[6] * r[6]);
        const float n2 = sqrtf(r[8] * r[8] + r[9] * r[9] + r[10] * r[10]);
        if (n0 > 0.1f && n1 > 0.1f && fabsf(n2 - 1.0f) < 0.02f && fabsf(n1 / n0 - aspect) < 0.05f * aspect) {
            fg_matrix V = {{r[0] / n0, r[1] / n0, r[2] / n0, r[3] / n0, r[4] / n1, r[5] / n1, r[6] / n1, r[7] / n1, r[8], r[9], r[10], r[11], 0, 0, 0, 1}}, Vt;
            const float d01 = V.v[0] * V.v[4] + V.v[1] * V.v[5] + V.v[2] * V.v[6], d02 = V.v[0] * V.v[8] + V.v[1] * V.v[9] + V.v[2] * V.v[10];
            if (fabsf(d01) < 0.02f && fabsf(d02) < 0.02f) {
                for (int i = 0; i < 4; i++)
                    for (int k = 0; k < 4; k++) Vt.v[i * 4 + k] = V.v[k * 4 + i];
                W = fg_inverse_rigid(Vt);
                sx = n0;
                sy = n1;
                cam_ok = 1;
                const float nz = r[15] - r[11];
                if (nz > 0.001f && nz < 100.0f) near_z = nz;
            }
        }
    }
    if (cam_ok != g_fgr.cam_said) {
        g_fgr.cam_said = cam_ok;
        VKLOG("fgrecon: camera %s (P00 %.3f, P11 %.3f, near %.3f)", cam_ok ? "from the game's vertex register 3" : "fixed (70 degrees, no movement: the motion vectors carry it all)", sx, sy, near_z);
    }
    const fg_matrix P = {{sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, far_z / (far_z - near_z), 1, 0, 0, -near_z * far_z / (far_z - near_z), 0}};
    nvn_fg_camera(W.v, P.v);
    if (g_fgr.frames_seen <= 2 && S.ubo[0][3].size >= 240) {   // the whole block, to place the jitter (log only)
        float b[60];
        ubo_read_bound(0, 3, 0, sizeof b, (uint8_t *)b);
        for (int i = 0; i < 60; i += 12)
            VKLOG("fgrecon: vertex register 3 floats %d-%d: %g %g %g %g | %g %g %g %g | %g %g %g %g", i, i + 11, b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4],
                  b[i + 5], b[i + 6], b[i + 7], b[i + 8], b[i + 9], b[i + 10], b[i + 11]);
    }
    const nvn_fg_image fd = {g_fgr.img[FGR_DEPTH], g_fgr.mem[FGR_DEPTH], g_fgr.view[FGR_DEPTH], w, h, (uint32_t)k_fgr_fmt[FGR_DEPTH], VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, 0, 0};
    const nvn_fg_image fm = {g_fgr.img[FGR_MOTION], g_fgr.mem[FGR_MOTION], g_fgr.view[FGR_MOTION], w, h, (uint32_t)k_fgr_fmt[FGR_MOTION], VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, 0, 0};
    // motion in UV offsets: nvn_fg_tag divides the scale by the size, so the size itself gives a scale of 1
    // (the knobs: sign and scale fold into it; the jitter's place is not known yet, so none unless a knob asks for one)
    fgr_knobs();
    const float scale[2] = {(float)w * g_fgk.scale * (g_fgk.sign & 1 ? -1.0f : 1.0f), (float)h * g_fgk.scale * (g_fgk.sign & 2 ? -1.0f : 1.0f)};
    const float jq = g_fgk.jitter ? ((g_tex_frame & 1) ^ (g_fgk.jitter == 2) ? 0.25f : -0.25f) : 0.0f;
    const float jitter[2] = {jq, jq};
    (void)c4;
    const int reset = g_fgr.last_tag + 1 != g_tex_frame;
    nvn_fg_tag(cb, &fd, &fm, w, h, scale, jitter, reset, 1);
    vk_img_barrier_all(cb);
    g_fgr.tags++;
    g_fgr.last_tag = g_tex_frame;
    if (g_fgr.tags == 1 || !(g_fgr.tags % 1800)) VKLOG("fgrecon: depth and motion handed to DLSS-G, %llu frames so far", (unsigned long long)g_fgr.tags);
    fgr_why("handing DLSS-G the reconstruction's depth and motion");
}
