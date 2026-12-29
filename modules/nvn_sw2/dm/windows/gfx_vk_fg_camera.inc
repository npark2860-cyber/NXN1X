// fgcamera (NPARK 11-29: Zelda: Tears of the Kingdom at 2X, held to 30 fps, with DLSS frame generation to 60). Reference: totk_recomp
// (references/totk-pc-recomp-0.4.0) runtime/vk_dlaa.c and runtime/shaders/dlaa_mv.comp.
//
// TotK keeps no motion vectors (no temporal anti-aliasing). Its frame, as vk_dlaa.c measured it: the G-buffer passes draw with the scene depth (D32F
// at the scene size); lighting and the transparents then draw into one colour target (R11G11B10F, RGBA16F in some places) with that depth attached;
// the first pass at most a quarter as wide starts the bloom chain and ends the scene. The scene's vertex shaders bind the camera block as c4 (0x940
// bytes, vec4 rows 3-6 the view-projection, row-major, OpenGL clip depth).
// Here: the camera block is noted from the scene draws, a pass of one such colour target with the D32F depth arms the frame with that depth, and
// before the first narrow pass opens a compute pass (fgc_mv.comp) copies the depth to R32F and writes the camera's motion (RG16F, render pixels)
// through last frame's view-projection times the inverse of this one (double precision, as vk_dlaa.c: TotK's world coordinates are in the thousands).
// Both go to DLSS-G (nvn_fg_tag) with the camera taken apart from the view-projection (checked; else a fixed one: the vectors carry the motion).
// Objects that move on their own get the camera's motion only (vk_dlaa.c's per-object pass is not ported). A frame without the camera, the armed
// depth or a view of it is skipped with the reason in the log.
// Bayonetta 3 (Witch-Time runtime/nvn_vk_fsr.c, GPL-3, read for the frame's layout only): its scene draws have an HDR colour target (R11G11B10F or
// RGBA16F) of the depth's size and the camera as c3 of the vertex stage (floats 0-15 view, 16-31 projection, 32-47 view-projection, rows; the
// projection's row 3 is 0, 0, -1, 0); the depth is z/w itself (0..1); the scene ends at the first draw that samples that colour (the first bloom
// downsample or the tonemap). The titles differ in the profile below (policy fg_camera: 1 TotK, 2 Bayonetta 3, 3 TotK Switch 2 Edition).
// TotK's Switch 2 Edition keeps the same frame: the camera block c4 of 0x940 bytes with the view-projection at float 12, the light pass with the
// D32F scene depth, a quarter-wide pass after it. Its dynamic resolution has a wider range (profile 3: wide_range).
// BotW Switch 2 uses c3 and a separate scaling draw at lower resolutions.
// This profile also runs for SR alone when frame generation is disabled.
// Policy fg_camera (nvnh_policy.c), NXN1X_FG_CAMERA=0 off (live). Frame generation uses nvn_fg_collecting
enum { FGC_DEPTH, FGC_MOTION, FGC_NIMG, FGC_SCENE_MIN_W = 640 };
typedef struct {
    const char *name;
    int cam_reg;         // the camera block's uniform register of the vertex stage (user banks from c3 on: 0 c3, 1 c4)
    uint32_t cam_size;   // its size when known (0: any of at least cam_need bytes)
    uint32_t cam_need;   // bytes read from its start
    uint32_t vp_float;   // the view-projection's first float in it
    int cam_first;       // 1: a frame keeps the first camera of its scene draws; 0: the last
    int depth_gl;        // 1: OpenGL clip depth (depth = z/w * 0.5 + 0.5); 0: depth = z/w
    int one_colour;      // 1: the arming pass has exactly one colour target and a D32F depth; 0: colour 0 HDR of the depth's size, any depth
    int end_by_sample;   // 1: the scene ends at a draw sampling its colour; 0: at a pass at most a quarter as wide
    int wide_range;      // 1: the dynamic resolution goes below 60 % of the widest scene: any depth wider than half the widest arms; 0: one at least 60 % as wide
} fgc_profile;
enum { FGC_TRANSLATED = 4, FGC_BOTW, FGC_NPROF };
static const fgc_profile k_fgc_prof[FGC_NPROF] = {
    {"none", 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {"Zelda: Tears of the Kingdom", 1, 0x940, 112, 12, 0, 1, 1, 0, 0},
    {"Bayonetta 3", 0, 0, 192, 32, 1, 0, 0, 1, 0},
    {"Zelda: Tears of the Kingdom (Switch 2)", 1, 0x940, 112, 12, 0, 1, 1, 0, 1},
    {"Sonic Racing: CrossWorlds", 1, 5728, 1184, 0, 1, 0, 0, 0, 0},
    {"Zelda: Breath of the Wild (Switch 2)", 0, 0x920, 112, 12, 0, 1, 1, 0, 1},
};
static const fgc_profile *fgc_prof(void) {
    const int v = nvnh_opt(NVNH_OPT_FG_CAMERA);
    if (v == FGC_BOTW && nvnh_title_id() != 0x04007EF00011E001ULL) return &k_fgc_prof[1];
    return &k_fgc_prof[v >= 1 && v < FGC_NPROF ? v : 1];
}
typedef struct {
    fg_matrix world, lens;
    double clip[16];
} fgc_translated_camera;

// The position shader adds both parts of PreViewTranslation before multiplying
// by the first 16 words. Check that matrix against the view, inverse and lens.
static int fgc_decode_translated(const float *b, unsigned bytes, unsigned w, unsigned h,
                                 fgc_translated_camera *out) {
    if (bytes < 1184 || !w || !h) return 0;
    const fg_matrix clip = fg_matrix_at(b, 0), view = fg_matrix_at(b, 192/4);
    const fg_matrix inverse = fg_matrix_at(b, 256/4), lens = fg_matrix_at(b, 448/4);
    if (!fg_rigid(&view) || !fg_matrix_match(fg_inverse_rigid(view), inverse) ||
        !fg_projection(&lens) || lens.v[11] != 1 || lens.v[10] != 0 || lens.v[14] <= 0 ||
        lens.v[0] <= 0 || lens.v[5] <= 0 || lens.v[8] || lens.v[9] ||
        fabsf(lens.v[5]/lens.v[0] - (float)w/h) > .01f ||
        !fg_matrix_match(fg_product(view, lens), clip)) return 0;
    double shift[3];
    out->world = inverse;
    for (int i = 0; i < 3; ++i) {
        shift[i] = (double)b[1152/4+i] + b[1168/4+i];
        if (!fg_close(view.v[12+i], 0) || !fg_close((float)-shift[i], b[1120/4+i])) return 0;
        out->world.v[12+i] = (float)-shift[i];
    }
    // fgc_mv uses column vectors. Preserve both parts of the translation
    // until after multiplying the previous transform by the current inverse.
    for (int r = 0; r < 4; ++r) {
        double t = clip.v[12+r];
        for (int k = 0; k < 3; ++k) {
            out->clip[4*r+k] = clip.v[4*k+r];
            t += shift[k] * clip.v[4*k+r];
        }
        out->clip[4*r+3] = t;
    }
    out->lens = lens;
    // CameraConstants needs a finite far plane. As in fg_native_translated,
    // adjust only the SDK copy, leaving depth and reprojection unchanged.
    out->lens.v[10] = -FLT_MIN * fmaxf(1.f, lens.v[14]);
    return 1;
}
static const VkFormat k_fgc_fmt[FGC_NIMG] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
static struct {
    int state;   // 0 not made, 1 ready, -1 failed
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkSampler nearest;
    VkImage img[FGC_NIMG]; VkDeviceMemory mem[FGC_NIMG]; VkImageView view[FGC_NIMG]; uint32_t w, h; int fresh;
    // the targets last looked at (worked out again only when they change: one compare a draw otherwise)
    uint64_t key_col, key_dep; int key_n, kind;   // kind: 0 other, 1 scene depth, 2 light target with the scene depth (arms), 3 narrow (ends the scene)
    // this frame
    uint64_t cam_frame, arm_frame, done_frame, cam_addr;
    float vp[16];   // the camera block's view-projection rows (as the game wrote them)
    fgc_translated_camera translated;
    tex_t dep; view_t dview; int has_dview; uint32_t arm_w, scene_max;   // arm_w: this frame's armed width; scene_max: the widest scene depth armed so far
    const vkimg_t *arm_col;   // the scene's colour image (Bayonetta 3: the scene ends where a draw samples it)
    double prev_vp[16]; int prev_ok; uint64_t prev_frame;
    uint64_t tags, last_tag, nothing_said;
    int cam_said;
    char why[160];
} g_fgc;
static int fgc_policy(void) {
    static long gen = -1;
    static int off;
    if (gen != dm_env_gen) {
        gen = dm_env_gen;
        const char *e = getenv("NXN1X_FG_CAMERA");
        const int was = off;
        off = e && *e == '0';
        if (off != was) VKLOG("fgcamera: %s (NXN1X_FG_CAMERA, live)", off ? "off" : "on");
    }
    return !off && nvnh_opt(NVNH_OPT_FG_CAMERA) != 0;
}
static int fgc_translated(void) { return nvnh_opt(NVNH_OPT_FG_CAMERA) == FGC_TRANSLATED && fgc_policy(); }
static int fgc_botw(void) {
    return nvnh_opt(NVNH_OPT_FG_CAMERA) == FGC_BOTW && nvnh_title_id() == 0x04007EF00011E001ULL && fgc_policy();
}
static int fgc_owner(void) { return fgc_botw() || fgc_translated() || (fgc_policy() && g_fgc.tags && g_tex_frame <= g_fgc.last_tag + 2); }
static void fgc_why(const char *w) {
    if (!strcmp(w, g_fgc.why)) return;
    snprintf(g_fgc.why, sizeof g_fgc.why, "%s", w);
    VKLOG("fgcamera: %s", w);
}
static int fgc_ready(void) {
    if (g_fgc.state) return g_fgc.state > 0;
    g_fgc.state = -1;
    VkDescriptorSetLayoutBinding b[3];
    for (uint32_t i = 0; i < 3; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i, i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    const VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_fgc.dsl)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
    vk_dsl_register(g_fgc.dsl, b, 3);
    const VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 80};   // the matrix's rows, the size, the depth convention (fgc_mv.comp)
    const VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_fgc.dsl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_fgc.pl)) return 0;
    VkShaderModule m;
    const VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fgc_mv_comp_spv, fgc_mv_comp_spv};
    if (vkCreateShaderModule(V.dev, &mi, NULL, &m)) return 0;
    const VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL}, g_fgc.pl, VK_NULL_HANDLE, -1};
    const VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_fgc.pipe);
    vkDestroyShaderModule(V.dev, m, NULL);
    if (r) return 0;
    const VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (vkCreateSampler(V.dev, &si, NULL, &g_fgc.nearest)) return 0;
    g_fgc.state = 1;
    VKLOG("fgcamera: ready (camera motion pass made)");
    return 1;
}
// ours, at least the depth's size: TotK's dynamic resolution moves the scene size every few frames (416 sizes in one 11-29 run, each a device wait
// and a DLSS-G reset), so they are made once at 3840x2160 or more and only grow; DLSS-G reads the scene's part of them (nvn_fg_tag extents)
enum { FGC_MIN_W = 3840, FGC_MIN_H = 2160 };
static int fgc_images(uint32_t w, uint32_t h) {
    if (g_fgc.img[0] && g_fgc.w >= w && g_fgc.h >= h) return 1;
    if (w < FGC_MIN_W) w = FGC_MIN_W;
    if (h < FGC_MIN_H) h = FGC_MIN_H;
    if (g_fgc.img[0] && g_fgc.w > w) w = g_fgc.w;
    if (g_fgc.img[0] && g_fgc.h > h) h = g_fgc.h;
    if (g_fgc.img[0]) {
        vkDeviceWaitIdle(V.dev);
        for (int i = 0; i < FGC_NIMG; i++) {
            vkDestroyImageView(V.dev, g_fgc.view[i], NULL);
            vkDestroyImage(V.dev, g_fgc.img[i], NULL);
            vkFreeMemory(V.dev, g_fgc.mem[i], NULL);
            g_fgc.img[i] = VK_NULL_HANDLE;
        }
    }
    for (int i = 0; i < FGC_NIMG; i++)
        if (!ootdl_img(w, h, k_fgc_fmt[i], 0, &g_fgc.img[i], &g_fgc.mem[i], &g_fgc.view[i])) return 0;
    g_fgc.w = w;
    g_fgc.h = h;
    g_fgc.fresh = 1;
    VKLOG("fgcamera: depth and motion images %ux%u made", w, h);
    return 1;
}
static int fgc_inv4(const double *m, double *o) {   // Gauss-Jordan with partial pivoting, row-major
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 8; k++) a[r][k] = k < 4 ? m[r * 4 + k] : (k - 4 == r);
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++) if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-12) return 0;
        if (piv != col)
            for (int k = 0; k < 8; k++) { const double t = a[col][k]; a[col][k] = a[piv][k]; a[piv][k] = t; }
        const double d = a[col][col];
        for (int k = 0; k < 8; k++) a[col][k] /= d;
        for (int r = 0; r < 4; r++) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int k = 0; k < 8; k++) a[r][k] -= f * a[col][k];
        }
    }
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) o[r * 4 + k] = a[r][k + 4];
    return 1;
}
static VkFormat fgc_fmt(const tex_t *t) {
    const vkimg_t *im = vk_tex_peek(t);
    return im ? im->fmt : VK_FORMAT_UNDEFINED;
}
// what the draw's targets are; worked out again only when they change
static int fgc_kind(void) {
    const uint64_t kc = S.rt_n > 0 && S.rt_has_col[0] ? S.rt_col[0].serial : 0, kd = S.rt_has_dep ? S.rt_dep.serial : 0;
    if (kc == g_fgc.key_col && kd == g_fgc.key_dep && S.rt_n == g_fgc.key_n) return g_fgc.kind;
    g_fgc.key_col = kc;
    g_fgc.key_dep = kd;
    g_fgc.key_n = S.rt_n;
    int ncol = 0;
    for (int i = 0; i < S.rt_n && i < 8; i++) ncol += S.rt_has_col[i] != 0;
    const fgc_profile *pf = fgc_prof();
    const VkFormat df = kd ? fgc_fmt(&S.rt_dep) : VK_FORMAT_UNDEFINED;
    const int depth_ok = pf->one_colour ? df == VK_FORMAT_D32_SFLOAT : fgr_is_depth(df);
    const int scene_depth = kd && S.rt_dep.d.width >= FGC_SCENE_MIN_W && depth_ok;
    int kind = scene_depth ? 1 : 0;
    if (scene_depth && kc && (!pf->one_colour || ncol == 1)) {
        const VkFormat f = fgc_fmt(&S.rt_col[0]);
        if ((f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_R16G16B16A16_SFLOAT) && S.rt_col[0].d.width == S.rt_dep.d.width &&
            S.rt_col[0].d.height == S.rt_dep.d.height)
            kind = 2;
    }
    if (!pf->end_by_sample && !scene_depth && kc && g_fgc.arm_w && S.rt_col[0].d.width * 4 <= g_fgc.arm_w) kind = 3;
    g_fgc.kind = kind;
    return kind;
}
// the camera block of a scene draw: read once a frame (TotK: again if the block moves; the view-projection)
static void fgc_note_camera(void) {
    const fgc_profile *pf = fgc_prof();
    const p_bind_buf *u = &S.ubo[0][pf->cam_reg];
    if (!u->addr || (pf->cam_size ? u->size != pf->cam_size : u->size < pf->cam_need)) return;
    if (g_fgc.cam_frame == g_tex_frame && (pf->cam_first || g_fgc.cam_addr == u->addr)) return;
    float b[48];
    ubo_read_bound(0, pf->cam_reg, 0, pf->cam_need, (uint8_t *)b);
    if (!pf->one_colour && !(b[28] == 0.0f && b[29] == 0.0f && b[30] < -0.5f && b[31] == 0.0f)) return;   // Bayonetta 3: a perspective camera (projection row 3)
    memcpy(g_fgc.vp, b + pf->vp_float, sizeof g_fgc.vp);
    g_fgc.cam_frame = g_tex_frame;
    g_fgc.cam_addr = u->addr;
}
// DLSS-G's camera from the view-projection (rows x, y, z, w; OpenGL: w the distance along the view, z/w the clip depth): x and y are the view's right
// and up rows scaled by P00 and P11, w its forward row (unit length). The depth, d = (z/w) * 0.5 + 0.5 = a' + b'/w, gives DLSS-G a left-handed
// projection (row vectors) with that same depth. 0 when it does not check out (the caller uses a fixed camera)
static int fgc_camera(const float *r, float aspect, int depth_gl, fg_matrix *W, fg_matrix *P) {
    const float n0 = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]), n1 = sqrtf(r[4] * r[4] + r[5] * r[5] + r[6] * r[6]);
    const float n3 = sqrtf(r[12] * r[12] + r[13] * r[13] + r[14] * r[14]);
    if (n0 < 0.1f || n1 < 0.1f || fabsf(n3 - 1.0f) > 0.02f || fabsf(n1 / n0 - aspect) > 0.05f * aspect) return 0;
    fg_matrix V = {{r[0] / n0, r[1] / n0, r[2] / n0, r[3] / n0, r[4] / n1, r[5] / n1, r[6] / n1, r[7] / n1, r[12], r[13], r[14], r[15], 0, 0, 0, 1}}, Vt;
    const float d01 = V.v[0] * V.v[4] + V.v[1] * V.v[5] + V.v[2] * V.v[6], d03 = V.v[0] * V.v[8] + V.v[1] * V.v[9] + V.v[2] * V.v[10];
    const float d13 = V.v[4] * V.v[8] + V.v[5] * V.v[9] + V.v[6] * V.v[10];
    if (fabsf(d01) > 0.02f || fabsf(d03) > 0.02f || fabsf(d13) > 0.02f) return 0;
    const float a = (r[8] * r[12] + r[9] * r[13] + r[10] * r[14]) / (n3 * n3), b = r[11] - a * r[15];
    const float p22 = depth_gl ? 0.5f * a + 0.5f : a, p32 = depth_gl ? 0.5f * b : b;
    if (!isfinite(p22) || !isfinite(p32) || fabsf(p32) < 1e-6f || fabsf(p22) < 1e-6f || fabsf(p22 - 1.0f) < 1e-6f) return 0;
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++) Vt.v[i * 4 + k] = V.v[k * 4 + i];
    *W = fg_inverse_rigid(Vt);
    *P = (fg_matrix){{n0, 0, 0, 0, 0, n1, 0, 0, 0, 0, p22, 1, 0, 0, p32, 0}};
    return 1;
}
// BotW Switch 2 binds c3 (0x920 bytes) on the deferred geometry draws.
// Keep its camera, depth and reconstruction local to a single presentation.
static struct {
    uint64_t frame, z, inputs, scene, saved, attempt, displayed, count;
    unsigned iw, ih, sw, sh, ow, oh, scene_w, fit_w, fit_h;
    int sr, reset, scaled;
    float jitter[2];
    nvn_fg_image depth, motion, clean, out;
} g_botw;
static float odl_halton(int i, int b);
static void mkdl_publish(unsigned on, unsigned sw, unsigned sh, unsigned oh);
static int botw_target(int kind) {
    const uint64_t frame = g_tex_frame;
    if (kind == 3) {
        if (S.rt_has_dep || g_fgc.arm_frame != frame || g_botw.frame != frame ||
            g_botw.z != g_fgc.dep.serial) return 0;
        const double ratio = (double)S.rt_col[0].d.width * g_fgc.dep.d.height;
        const double expected = (double)S.rt_col[0].d.height * g_fgc.arm_w;
        return expected > 0 && fabs(ratio - expected) <= expected * 0.05;
    }
    if (kind != 1 && kind != 2) return 0;
    const unsigned w = S.rt_dep.d.width, h = S.rt_dep.d.height;
    const p_bind_buf *u = &S.ubo[0][0];
    if (S.rt_n >= 3 && w > h && h && u->addr && u->size == fgc_prof()->cam_size &&
        (g_botw.frame != frame || w > g_botw.scene_w) && S.rt_has_col[0] &&
        S.rt_col[0].d.width == w && S.rt_col[0].d.height == h) {
        fg_matrix world, lens;
        fgc_note_camera();
        if (g_fgc.cam_frame != frame || !fgc_camera(g_fgc.vp, (float)w / h, 1, &world, &lens)) return 0;
        g_botw.scene_w = w;
        g_botw.frame = frame;
        g_botw.z = S.rt_dep.serial;
        g_botw.scene = g_botw.saved = 0;
        g_botw.scaled = 0;
        g_botw.sr = V.props.vendorID == 0x10DE && nvn_dlss_sr_wanted();
        g_botw.jitter[0] = g_botw.jitter[1] = 0;
        if (g_botw.sr && g_botw.count && g_botw.displayed + 1 == frame) {
            const int phases = (int)ceil(8.0 * g_botw.ow * g_botw.ow / ((double)w * w));
            const int phase = (int)(g_botw.count % phases) + 1;
            g_botw.jitter[0] = odl_halton(phase, 2) - 0.5f;
            g_botw.jitter[1] = odl_halton(phase, 3) - 0.5f;
        }
    }
    return g_botw.frame == frame && g_botw.z == S.rt_dep.serial;
}
static void botw_viewport(VkViewport *vp) {
    if (g_wk || !g_botw.sr || g_botw.frame != g_tex_frame || pass_scale != 1 ||
        !S.rt_has_dep || S.rt_dep.serial != g_botw.z || S.ubo[0][0].addr != g_fgc.cam_addr ||
        S.ubo[0][0].size != k_fgc_prof[FGC_BOTW].cam_size) return;
    vp->x += g_botw.jitter[0];
    vp->y += g_botw.jitter[1];
}
static void fgc_run(void) {
    g_fgc.done_frame = g_tex_frame;
    if (g_fgc.cam_frame != g_tex_frame) { fgc_why("no camera block this frame: frame skipped"); g_fgc.prev_ok = 0; return; }
    if (!fgc_ready()) { VKRED_ONCE(202, "fgcamera: its pass could not be made: frame generation without these inputs"); return; }
    if (S.pass_open) vk_end_pass_land();
    vkimg_t *dim = NULL;
    VkImageView dview = vk_tex_view(&g_fgc.dep, g_fgc.has_dview ? &g_fgc.dview : NULL, 1, 0, VK_VIEW_SAMPLED, &dim);
    if (!dview || !dim || !(dim->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) { fgc_why("no sampled view of the scene depth: frame skipped"); return; }
    if (dim->scaled_valid && dim->scaled) {   // at 2X: the 4K depth the scene drew
        const VkImageView v = vk_rescaled_view(dim, &g_fgc.dep, g_fgc.has_dview ? &g_fgc.dview : NULL, 1, 0, 0);
        if (v) { dview = v; dim = dim->scaled; }
    }
    const uint32_t w = dim->w, h = dim->h;
    if (!fgc_images(w, h)) { VKRED_ONCE(203, "fgcamera: its %ux%u images could not be made", w, h); return; }
    // this frame's clip -> last frame's: last view-projection times the inverse of this one (double precision); the identity without a last frame
    double cur[16], inv[16], m[16];
    const int translated = fgc_translated();
    for (int i = 0; i < 16; i++) cur[i] = translated ? g_fgc.translated.clip[i] : g_fgc.vp[i];
    const int history = translated ? g_fgc.prev_frame + 1 == g_tex_frame : g_fgc.prev_frame + 2 >= g_tex_frame;
    const int have_prev = g_fgc.prev_ok && history && fgc_inv4(cur, inv);
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) {
            double v = 0;
            if (have_prev) for (int j = 0; j < 4; j++) v += g_fgc.prev_vp[r * 4 + j] * inv[j * 4 + k];
            else v = r == k;
            m[r * 4 + k] = v;
        }
    memcpy(g_fgc.prev_vp, cur, sizeof cur);
    g_fgc.prev_ok = 1;
    g_fgc.prev_frame = g_tex_frame;
    VkCommandBuffer cb = vk_cmd();
    wb_use(dim, WB_COPY);
    dim->last_use = mtl_last_fence() + 1;
    if (g_fgc.fresh) {
        g_fgc.fresh = 0;
        VkImageMemoryBarrier ib[FGC_NIMG];
        for (int i = 0; i < FGC_NIMG; i++)
            ib[i] = (VkImageMemoryBarrier){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_fgc.img[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, FGC_NIMG, ib);
    }
    vk_img_barrier_all(cb);
    {
        const VkDescriptorSet set = vk_alloc_set(g_fgc.dsl);
        const VkDescriptorImageInfo ii[3] = {{g_fgc.nearest, dview, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, g_fgc.view[FGC_DEPTH], VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, g_fgc.view[FGC_MOTION], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[3];
        for (uint32_t i = 0; i < 3; i++)
            wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i, 0, 1,
                                           i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[i], NULL, NULL};
        vkUpdateDescriptorSets(V.dev, 3, wr, 0, NULL);
        struct { float m[16]; int32_t size[2], gl, pad; } pc = {.gl = fgc_prof()->depth_gl};
        for (int i = 0; i < 16; i++) pc.m[i] = (float)m[i];
        pc.size[0] = (int32_t)w;
        pc.size[1] = (int32_t)h;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_fgc.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_fgc.pl, 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, g_fgc.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    }
    vk_img_barrier_all(cb);
    // DLSS-G's camera: taken apart from the view-projection when it checks out, else the identity and a fixed 70-degree projection (the vectors carry
    // the motion). NXN1X_FG_CAMERA_MATRIX=0 (live): the fixed one
    const float aspect = (float)w / (float)h;
    fg_matrix W = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}, P;
    const char *ce = getenv("NXN1X_FG_CAMERA_MATRIX");
    if (translated) {
        W = g_fgc.translated.world;
        P = g_fgc.translated.lens;
    }
    const int cam_ok = !(ce && *ce == '0') && (translated || fgc_camera(g_fgc.vp, aspect, fgc_prof()->depth_gl, &W, &P));
    if (!cam_ok) {
        const float far_z = 1000000.0f, near_z = 0.1f, sy = 1.0f / tanf(1.222f * 0.5f);
        W = (fg_matrix){{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
        P = (fg_matrix){{sy / aspect, 0, 0, 0, 0, sy, 0, 0, 0, 0, far_z / (far_z - near_z), 1, 0, 0, -near_z * far_z / (far_z - near_z), 0}};
    }
    if (cam_ok != g_fgc.cam_said || !g_fgc.tags) {
        g_fgc.cam_said = cam_ok;
        VKLOG("fgcamera: camera %s (P00 %.3f, P11 %.3f, depth %.4f + %.4f / distance); view-projection rows %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g",
              cam_ok ? "from the game's block" : "fixed (the motion vectors carry it all)", P.v[0], P.v[5], P.v[10], P.v[14],
              g_fgc.vp[0], g_fgc.vp[1], g_fgc.vp[2], g_fgc.vp[3], g_fgc.vp[4], g_fgc.vp[5], g_fgc.vp[6], g_fgc.vp[7],
              g_fgc.vp[8], g_fgc.vp[9], g_fgc.vp[10], g_fgc.vp[11], g_fgc.vp[12], g_fgc.vp[13], g_fgc.vp[14], g_fgc.vp[15]);
    }
    const int botw = fgc_botw();
    if (botw && !cam_ok) { g_fgc.prev_ok = 0; fgc_why("invalid scene projection"); return; }
    const int tag = !botw || nvn_fg_collecting();
    if (tag) nvn_fg_camera(W.v, P.v);
    const nvn_fg_image fd = {g_fgc.img[FGC_DEPTH], g_fgc.mem[FGC_DEPTH], g_fgc.view[FGC_DEPTH], g_fgc.w, g_fgc.h, (uint32_t)k_fgc_fmt[FGC_DEPTH], VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, 0, 0};
    const nvn_fg_image fm = {g_fgc.img[FGC_MOTION], g_fgc.mem[FGC_MOTION], g_fgc.view[FGC_MOTION], g_fgc.w, g_fgc.h, (uint32_t)k_fgc_fmt[FGC_MOTION], VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, 0, 0};
    // motion in render pixels: nvn_fg_tag divides the scale by the size, so a scale of 1 makes them UV offsets
    const float scale[2] = {1.0f, 1.0f}, jitter[2] = {0.0f, 0.0f};
    const int reset = !have_prev || (botw ? g_botw.inputs : g_fgc.last_tag) + 1 != g_tex_frame;
    if (botw) {
        g_botw.depth = fd;
        g_botw.motion = fm;
        g_botw.iw = w;
        g_botw.ih = h;
        g_botw.reset = reset;
        g_botw.inputs = g_tex_frame;
    }
    if (!tag) return;
    nvn_fg_tag(cb, &fd, &fm, w, h, scale, botw ? g_botw.jitter : jitter, reset, 1);
    vk_img_barrier_all(cb);
    g_fgc.tags++;
    g_fgc.last_tag = g_tex_frame;
    if (g_fgc.tags == 1 || !(g_fgc.tags % 1800)) VKLOG("fgcamera: depth %ux%u and camera motion handed to DLSS-G, %llu frames so far", w, h, (unsigned long long)g_fgc.tags);
    fgc_why("handing DLSS-G the scene depth and the camera's motion");
}
// Bayonetta 3: does this draw's fragment stage sample the scene's colour (its first 8 texture slots)? Asked only between the arming and the
// end of the scene, for draws into other targets
static int fgc_samples_scene(void) {
    for (int s = 0; s < 8; s++) {
        fgr_tex t;
        if (fgr_slot(s, &t) == g_fgc.arm_col) return 1;
    }
    return 0;
}
// The scene draws use guest c4 or c5 (NVN slots 1 and 2). The first
// half-resolution bloom draw follows the last scene depth consumer. Small
// square lighting passes earlier in the frame must not trigger reprojection.
enum { FGC_NONE, FGC_SCENE, FGC_BLOOM };
static int fgc_translated_target(const rec_state_t *s) {
    if (s->rt_n <= 0 || !s->rt_has_col[0]) return FGC_NONE;
    const tex_t *col = &s->rt_col[0];
    const vkfmt_t *fmt = vk_fmt(col->d.format);
    if (!fmt || col->d.width <= col->d.height) return FGC_NONE;
    if (!s->rt_has_dep)
        return s->rt_n == 1 && col->d.width >= FGC_SCENE_MIN_W/2 &&
               fmt->vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? FGC_BLOOM : FGC_NONE;
    const tex_t *dep = &s->rt_dep;
    if (fmt->vk != VK_FORMAT_R16G16B16A16_SFLOAT || col->d.width < FGC_SCENE_MIN_W ||
        col->d.width != dep->d.width || col->d.height != dep->d.height) return FGC_NONE;
    const vkfmt_t *df = vk_fmt(dep->d.format);
    return df && fgr_is_depth(df->vk) ? FGC_SCENE : FGC_NONE;
}
static int fgc_view_block(const p_bind_buf *u) {
    return u->addr && u->size >= k_fgc_prof[FGC_TRANSLATED].cam_size &&
           u->addr <= UINT64_MAX - k_fgc_prof[FGC_TRANSLATED].cam_need;
}
// Keep one draw for each new depth and view binding on the replay thread,
// plus the bloom hand-off. The rest of the scene can still compile in parallel.
typedef struct { uint64_t depth, addr[2]; } fgc_bindings;
static int fgc_serial_draw(const rec_state_t *s, fgc_bindings *last) {
    const int target = fgc_translated_target(s);
    if (target != FGC_SCENE) return target == FGC_BLOOM;
    if (!s->sh[0] || !s->ds.dt) return 0;
    fgc_bindings next = {.depth = s->rt_dep.serial};
    for (int i = 0; i < 2; ++i)
        if (fgc_view_block(&s->ubo[0][i+1])) next.addr[i] = s->ubo[0][i+1].addr;
    if (!(next.addr[0] || next.addr[1]) || !memcmp(last, &next, sizeof next)) return 0;
    *last = next;
    return 1;
}
static void fgc_translated_draw(void) {
    const int target = fgc_translated_target(&S);
    if (target == FGC_BLOOM && g_fgc.arm_frame == g_tex_frame && g_fgc.arm_w &&
        (g_fgc.arm_w + 1)/2 == S.rt_col[0].d.width &&
        (g_fgc.dep.d.height + 1)/2 == S.rt_col[0].d.height) {
        vk_seg_part_join();
        fgc_run();
        return;
    }
    if (target != FGC_SCENE || !S.sh[0] || !S.ds.dt) return;
    const unsigned w = S.rt_dep.d.width, h = S.rt_dep.d.height;
    if (g_fgc.arm_frame == g_tex_frame && g_fgc.arm_w >= w) return;
    for (int reg = 1; reg <= 2; ++reg) {
        const p_bind_buf *u = &S.ubo[0][reg];
        float b[1184/4] = {0};
        if (!fgc_view_block(u) || !vk_pool_of(u->addr, sizeof b) || vk_gpu_pending(u->addr, sizeof b)) continue;
        ubo_read_bound(0, reg, 0, sizeof b, (uint8_t *)b);
        fgc_translated_camera cam;
        if (!fgc_decode_translated(b, sizeof b, w, h, &cam)) continue;
        g_fgc.translated = cam;
        for (int i = 0; i < 16; ++i) g_fgc.vp[i] = (float)cam.clip[i];
        g_fgc.cam_frame = g_fgc.arm_frame = g_tex_frame;
        g_fgc.cam_addr = u->addr;
        g_fgc.dep = S.rt_dep;
        g_fgc.has_dview = S.rt_has_dview;
        if (S.rt_has_dview) g_fgc.dview = S.rt_dview;
        if (g_fgc.arm_w != w)
            VKLOG("fgcamera: translated view c%d, depth %ux%u, reversed infinite projection", reg+3, w, h);
        g_fgc.arm_w = w;
        return;
    }
}
static void fgc_declare_source(void) {
    static int said_source;
    if (!said_source) {
        said_source = 1;
        nvn_fg_explicit_source();   // fgquit would stop collecting before the first scene
        nvn_fg_keep_history_on_resize();   // the dynamic resolution moves the scene size every few frames: DLSS-G keeps its history
    }
}
#include "botw_hud_comp.spv.h"
static struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    int tried;
    nvn_fg_image raw, depth, motion;
} botw_hud;

static int botw_hud_ready(void) {
    if (botw_hud.tried) return botw_hud.pipeline != VK_NULL_HANDLE;
    botw_hud.tried = 1;
    VkDescriptorSetLayoutBinding bindings[3];
    for (unsigned i = 0; i < 3; ++i)
        bindings[i] = (VkDescriptorSetLayoutBinding){i, i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE :
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    const VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, bindings};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &botw_hud.dsl)) return 0;
    void vk_dsl_register(VkDescriptorSetLayout, const VkDescriptorSetLayoutBinding *, uint32_t);
    vk_dsl_register(botw_hud.dsl, bindings, 3);
    const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    const VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &botw_hud.dsl, 1, &range};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &botw_hud.layout)) return 0;
    const VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
        sizeof botw_hud_comp_spv, botw_hud_comp_spv};
    VkShaderModule module;
    if (vkCreateShaderModule(V.dev, &mi, NULL, &module)) return 0;
    const VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", NULL},
        botw_hud.layout, VK_NULL_HANDLE, -1};
    const VkResult r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &botw_hud.pipeline);
    vkDestroyShaderModule(V.dev, module, NULL);
    return r == VK_SUCCESS;
}

// The scene size changes independently of the UI grid. Use a subrect for
// inputs and an exact-size output (the final draw uses normalized UVs).
static int botw_image(VkCommandBuffer cb, nvn_fg_image *im, unsigned w, unsigned h, VkFormat fmt) {
    if (im->image) return w == im->width && h == im->height;
    VkImage img;
    VkImageView view;
    VkDeviceMemory mem;
    if (!ootdl_img(w, h, fmt, 0, &img, &mem, &view)) return 0;
    *im = (nvn_fg_image){img, mem, view, w, h, fmt, VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    const VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         0, NULL, 0, NULL, 1, &barrier);
    return 1;
}
static void botw_blit(VkCommandBuffer cb, VkImage from, uint32_t w, uint32_t h, VkImage to, uint32_t dw, uint32_t dh, VkFilter filter) {
    const VkImageBlit region = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int)w, (int)h, 1}},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int)dw, (int)dh, 1}}};
    vk_img_barrier_all(cb);
    vkCmdBlitImage(cb, from, VK_IMAGE_LAYOUT_GENERAL, to, VK_IMAGE_LAYOUT_GENERAL, 1, &region,
                   filter);
    vk_img_barrier_all(cb);
}

static void botw_bound(void) {
    if (g_botw.displayed == g_tex_frame) return;
    g_botw.displayed = g_tex_frame;
    mkdl_publish(1, g_botw.fit_w, g_botw.fit_h, g_botw.oh);
    if (++g_botw.count == 1 || !(g_botw.count % 600))
        VKLOG("BotW SR: scene %ux%u, DLSS %ux%u -> %ux%u, HUD %ux%u, %llu display bindings",
              g_botw.iw, g_botw.ih, g_botw.fit_w, g_botw.fit_h, g_botw.ow, g_botw.oh,
              g_botw.sw, g_botw.sh, (unsigned long long)g_botw.count);
}
static int botw_colour(const vkimg_t *im) {
    return im && im->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && im->vtype == VK_IMAGE_VIEW_TYPE_2D &&
           im->samples == 1 && im->levels == 1 && im->layers == 1 && !im->scaled_valid &&
           im->layout == VK_IMAGE_LAYOUT_GENERAL && (im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
}
static int botw_capture(vkimg_t *im) {
    if (!botw_colour(im) || im->w > FGC_MIN_W || im->h > FGC_MIN_H) return 0;
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd();
    if (!botw_image(cb, &g_botw.clean, im->w, im->h, VK_FORMAT_R16G16B16A16_SFLOAT)) return 0;
    wb_use(im, WB_COPY);
    im->last_use = mtl_last_fence() + 1;
    botw_blit(cb, im->img, im->w, im->h, g_botw.clean.image, im->w, im->h, VK_FILTER_NEAREST);
    g_botw.sw = im->w;
    g_botw.sh = im->h;
    g_botw.saved = g_botw.scene;
    botw_input = im->img;
    return 1;
}

// After bloom, the final HDR target loses its depth attachment for the HUD.
// Capture before the first such draw and verify the source again at scanout.
static void botw_scene(void) {
    if (S.rt_n != 1 || !S.rt_has_col[0]) return;
    const tex_t *col = &S.rt_col[0];
    if (S.rt_has_dep) {
        if (S.rt_dep.serial == g_botw.z && fgc_fmt(col) == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            g_botw.scene = col->serial;
            g_botw.saved = 0;
            g_botw.scaled = 0;
        }
        return;
    }
    if (!g_botw.scene) return;
    if (col->serial == g_botw.scene) {
        if (!g_botw.saved && !botw_capture(vk_tex_peek(col))) g_botw.scene = 0;
        return;
    }
    if (!S.sh[1]) return;
    if (!(col->d.flags & NVN_TEXTURE_FLAGS_DISPLAY)) {
        // At lower resolutions the game scales the final scene into a
        // separate HUD target. Do not mistake that first draw for UI.
        if (!g_botw.scaled && !g_botw.saved && col->d.width > g_botw.iw && col->d.width <= FGC_MIN_W &&
            (uint64_t)col->d.width * g_botw.ih == (uint64_t)col->d.height * g_botw.iw &&
            fgc_fmt(col) == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            fgr_tex source;
            vkimg_t *raw = fgr_slot(0, &source);
            if (!botw_colour(raw) || source.t.serial != g_botw.scene ||
                raw->w != g_botw.iw || raw->h != g_botw.ih) return;
            // Take the real scene before the spatial upscale. The original
            // upscale still runs to give the HUD its unmodified background.
            vk_end_pass_land();
            VkCommandBuffer cb = vk_cmd();
            uint32_t fit[2] = {raw->w, raw->h};
            if (g_botw.ow && g_botw.oh) nvn_sr_fit(raw->w, raw->h, g_botw.ow, g_botw.oh, fit);
            if (fit[0] > col->d.width || fit[1] > col->d.height ||
                !botw_image(cb, &botw_hud.raw, col->d.width, col->d.height, VK_FORMAT_R16G16B16A16_SFLOAT)) return;
            wb_use(raw, WB_COPY);
            raw->last_use = mtl_last_fence() + 1;
            botw_blit(cb, raw->img, raw->w, raw->h, botw_hud.raw.image, fit[0], fit[1], VK_FILTER_LINEAR);
            g_botw.fit_w = fit[0];
            g_botw.fit_h = fit[1];
            g_botw.scaled = 1;
            g_botw.scene = col->serial;
        }
        return;
    }
    fgr_tex sampled;
    vkimg_t *im = fgr_slot(0, &sampled);
    if (!botw_colour(im) || sampled.t.serial != g_botw.scene) return;
    g_botw.attempt = g_tex_frame;
    const int hud = g_botw.saved == sampled.t.serial;
    if (!hud && !botw_capture(im)) return;
    if (im->img != botw_input || im->w != g_botw.sw || im->h != g_botw.sh) return;
    const unsigned w = g_botw.iw, h = g_botw.ih, ow = col->d.width, oh = col->d.height;
    if (!w || !h || ow > FGC_MIN_W || oh > FGC_MIN_H || w > ow || h > oh ||
        (uint64_t)ow * h != (uint64_t)oh * w || (uint64_t)ow * im->h != (uint64_t)oh * im->w) return;
    vk_end_pass_land();
    VkCommandBuffer cb = vk_cmd();
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!botw_image(cb, &g_botw.out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT)) return;
    if (hud) {
        vkimg_t *bound = NULL;
        VkImageView view = vk_tex_view(&sampled.t, NULL, 1, 0, VK_VIEW_SAMPLED, &bound);
        if (!view || bound != im || !botw_hud_ready()) return;
        wb_use(im, WB_COPY);
        im->last_use = mtl_last_fence() + 1;
        set = vk_alloc_set(botw_hud.dsl);
        if (!set) return;
        const VkDescriptorImageInfo ii[] = {{g_fgc.nearest, g_botw.clean.view, VK_IMAGE_LAYOUT_GENERAL},
            {g_fgc.nearest, view, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, g_botw.out.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[3];
        for (unsigned i = 0; i < 3; ++i)
            wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i, 0, 1,
                i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[i]};
        vkUpdateDescriptorSets(V.dev, 3, wr, 0, NULL);
    }
    nvn_fg_image images[6] = {g_botw.clean, g_botw.depth, g_botw.motion, g_botw.out};
    // Align all inputs to the same grid. Even with a fixed UI surface,
    // the depth and camera motion track the actual scene resolution.
    if (g_botw.scaled) {
        images[0] = botw_hud.raw;
    } else {
        if (im->w != w || im->h != h) return;
        g_botw.fit_w = w;
        g_botw.fit_h = h;
    }
    const uint32_t dw = g_botw.fit_w, dh = g_botw.fit_h;
    if (dw > ow || dh > oh) return;
    if (dw != w || dh != h) {
        if (!botw_image(cb, &botw_hud.depth, dw, dh, k_fgc_fmt[FGC_DEPTH]) ||
            !botw_image(cb, &botw_hud.motion, dw, dh, k_fgc_fmt[FGC_MOTION])) return;
        botw_blit(cb, g_botw.depth.image, w, h, botw_hud.depth.image, dw, dh, VK_FILTER_NEAREST);
        botw_blit(cb, g_botw.motion.image, w, h, botw_hud.motion.image, dw, dh, VK_FILTER_NEAREST);
        images[1] = botw_hud.depth;
        images[2] = botw_hud.motion;
    }
    const float scale[2] = {(float)dw / w, (float)dh / h};
    const float jitter[2] = {g_botw.jitter[0] * scale[0], g_botw.jitter[1] * scale[1]};
    g_botw.ow = ow;
    g_botw.oh = oh;
    const int reset = g_botw.reset || g_botw.displayed + 1 != g_tex_frame;
    vk_img_barrier_all(cb);
    const int result = nvn_sr_evaluate(cb, images, dw, dh, ow, oh, scale, jitter, 1.0f,
                                       (1u << 31) | 1u | 2u | 64u, reset, nvnh_title_id());
    g_cmd_gen++;
    vk_img_barrier_all(cb);
    if (result) { fgc_why("BotW SR unavailable; retaining the game's display input"); return; }
    if (hud) {
        const uint32_t size[4] = {im->w, im->h, ow, oh};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, botw_hud.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, botw_hud.layout, 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, botw_hud.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof size, size);
        vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
        vk_img_barrier_all(cb);
    }
    botw_result = g_botw.out.view;
}
// prepare_draw_body, the replay thread, before the draw's pass opens
static void fgc_draw(void) {
    botw_result = VK_NULL_HANDLE;
    if (g_wk || !fgc_policy()) return;
    fgc_declare_source();
    if (!g_fgc.tags && g_tex_frame >= g_fgc.nothing_said + 600) {   // every 600 presents until the first hand-over: how far it got
        g_fgc.nothing_said = g_tex_frame;
        VKLOG("fgcamera (%s): nothing handed yet (present %llu): camera seen at present %llu, depth armed at %llu, scene width %u, frame generation collecting %d",
              fgc_prof()->name, (unsigned long long)g_tex_frame, (unsigned long long)g_fgc.cam_frame, (unsigned long long)g_fgc.arm_frame, g_fgc.arm_w, nvn_fg_collecting());
    }
    const int botw = fgc_botw();
    if (botw && g_botw.inputs && g_botw.inputs == g_tex_frame) {
        if (g_botw.sr && g_botw.attempt != g_tex_frame) botw_scene();
        return;
    }
    if (g_fgc.done_frame == g_tex_frame || (!nvn_fg_collecting() && !(botw && nvn_dlss_sr_wanted()))) return;
    if (fgc_translated()) { fgc_translated_draw(); return; }
    const int kind = fgc_kind();
    if (botw) {
        if (!botw_target(kind)) return;
    } else if (kind == 1 || kind == 2) fgc_note_camera();
    // the light target with the scene depth: this frame's depth. Another pass of that shape at half the scene's size (800x448 RGBA16F, 11-29 run) took it
    // 21 times: only a depth at least 60 % as wide as the widest so far arms (the dynamic resolution goes down to 80 %), and a wider one later in
    // the frame takes over. The Switch 2 Edition's scene goes from 2560 down to 1480 wide (57.8 %): there any depth wider than half the widest arms
    // (the half-size pass is never wider than that)
    const uint32_t dw = S.rt_dep.d.width;
    if (kind == 2 && dw > g_fgc.scene_max) g_fgc.scene_max = dw;
    const int wide_enough = fgc_prof()->wide_range ? dw * 2 > g_fgc.scene_max : dw * 10 >= g_fgc.scene_max * 6;
    if (kind == 2 && wide_enough && (g_fgc.arm_frame != g_tex_frame || dw > g_fgc.arm_w)) {
        g_fgc.arm_frame = g_tex_frame;
        g_fgc.dep = S.rt_dep;
        g_fgc.arm_col = vk_tex_peek(&S.rt_col[0]);
        g_fgc.has_dview = S.rt_has_dview;
        if (S.rt_has_dview) g_fgc.dview = S.rt_dview;
        if (g_fgc.arm_w != S.rt_dep.d.width) {
            g_fgc.arm_w = S.rt_dep.d.width;
            g_fgc.key_col = g_fgc.key_dep = ~0ull;   // the narrow test depends on the armed width: worked out again
            VKLOG("fgcamera: scene depth %ux%u armed (light target format %d)", S.rt_dep.d.width, S.rt_dep.d.height, (int)fgc_fmt(&S.rt_col[0]));
        }
    }
    if (kind == 3 && g_fgc.arm_frame == g_tex_frame) fgc_run();
    if (kind == 0 && fgc_prof()->end_by_sample && g_fgc.arm_frame == g_tex_frame && g_fgc.arm_col && S.sh[1] && fgc_samples_scene()) fgc_run();   // Bayonetta 3: the first draw that samples the finished scene
}
