// mkdlaa (NPARK 12-07: Mario Kart World DLAA). From adriadam10/mkw-recomp pull request 462 (MIT): gfx/vk/exec/vk_temporal.c and
// shaders/temporal/tmp_mv.comp, read for the frame's layout and the method; the passes are ootdlss's (ootdl_prep.comp, ootdl_out.comp).
//
// The frame (NXN1X_TMPSCAN, 12-07 run): the scene draws into a 2560x1440 B10G11R11 target with a D24S8 depth, their vertex stage binding the
// camera block as c4 (0x980 bytes); bloom, the tonemap, then SMAA's three passes: edges (fs 0e423e497f1e3355), weights (9f6e1f0fb59db67c) and the
// blend (vs 7eb55d684ac7fa92, fs f9b50f0536b57926), whose texture slot 0 is the tonemapped scene and whose target is the scene-size picture the
// last pass scales to the screen. 3D and target are the same size: no upscale dispatch, so this is the pull request's native mode (DLAA).
//  - jitter: the scene's draws (the camera block bound, a pass of the scene's size with a depth) get a sub-pixel offset of their viewport, a Halton
//    (2, 3) sequence of 8 phases (set_dynamic: mkdl_viewport), only while DLSS ran in the last 2 presents
//  - motion: the camera block holds this frame's matrices and the frame before's (rows 0-2 view, 3-6 view-projection, 7-10 projection, 18 the
//    render size, 24-27 the frame before's view-projection): the scene depth through the frame before's view-projection times the inverse of this
//    frame's jittered one (odl_reprojection); ootdl_prep.comp's depth check keeps pixels that kept their place on screen still (the player's kart)
//  - DLSS (nvn_sr_evaluate, DLAA at 1:1) runs in place of the SMAA blend, its picture written into the blend's target; the HUD drawn after it
//    stays sharp and unjittered
// The blend draw is kept on the replay thread (seg_draw_why: SW_MKDL). Policy mkw_dlaa (nvnh_policy.c), NXN1X_MKW_DLAA=0 off (live); with the
// setting "NVIDIA DLSS Super Resolution" (its hotkey too) on an NVIDIA GPU, as ootdlss
#define MKDL_CAM 0x980u    // the scene camera block's size (vertex c4)
#define MKDL_READ 0x200u   // rows 0-31 read from it
static const uint64_t k_mkdl_blend_vs = 0x7eb55d684ac7fa92ull, k_mkdl_blend_fs = 0xf9b50f0536b57926ull;
// mkdlup (NPARK 12-08: no DLSS on another course; tmpscan 12-08): under dynamic resolution (1692x948 to 1880x1056 seen) the game leaves SMAA out and this draw scales
// the tonemapped scene (texture slot 0) to the 2560x1440 target the HUD is drawn into; there DLSS super resolution runs in its place. At the full size it only copies
// and the SMAA blend follows (DLSS runs at the blend, as before)
static const uint64_t k_mkdl_up_vs = 0x1ee7ea5a03bdd780ull, k_mkdl_up_fs = 0xa0a411c3a1c20ae4ull;
// Bananza uses the same camera layout at c3, but its NDSR dispatch consumes the
// scene before HUD composition. Keep the last successful VP across resolution steps.
static struct {
    int dk; float prev_vp[16]; uint32_t out_w, out_h; VkImage depth;
    long gen; int env, on, said;
    pthread_mutex_t mu;   // the scene camera and the overlay snapshot
    struct { uint64_t frame; unsigned on, sw, sh, oh; } overlay;
    uint64_t cam_frame; int cam_ok; uint32_t cw, ch; float c[MKDL_READ / 4]; tex_t dep; view_t dview; int has_dview;
    const char *reject; uint64_t reject_frame, rejects;
    // the replay thread's (set at the blend; the scene draws of the next frame read jw, jh, jx, jy, evals and last_eval)
    uint64_t evals, last_eval, done_frame, jit_n, wk_miss; uint32_t jw, jh; int hdr; char why[160];
    // this present's jitter, fixed by mkdl_refresh before any of its draws is recorded: workers may still record the scene when the replay thread reaches the blend
    uint64_t lf; int fj; float fx, fy;
} g_mkdl = {.gen = -1, .mu = PTHREAD_MUTEX_INITIALIZER, .lf = ~0ull};
// Both the Bananza NDSR replacement and MKW's blend/scale feed DLSS at the
// render size. Publish one coherent result to the UI, independent of OoT's switch.
static void mkdl_publish(unsigned on, unsigned sw, unsigned sh, unsigned oh) {
    pthread_mutex_lock(&g_mkdl.mu);
    g_mkdl.overlay.on = on;
    g_mkdl.overlay.frame = g_tex_frame;
    g_mkdl.overlay.sw = sw;
    g_mkdl.overlay.sh = sh;
    g_mkdl.overlay.oh = oh;
    pthread_mutex_unlock(&g_mkdl.mu);
}
static int mkdl_info(unsigned out[6]) {
    pthread_mutex_lock(&g_mkdl.mu);
    const int on = g_mkdl.overlay.on;
    if (on) {
        const uint64_t now = __atomic_load_n(&g_tex_frame, __ATOMIC_RELAXED);
        const int running = g_mkdl.overlay.sw && now - g_mkdl.overlay.frame <= 2;
        out[0] = 1;
        out[1] = running;
        out[2] = out[4] = running ? g_mkdl.overlay.sw : 0;
        out[3] = running ? g_mkdl.overlay.sh : 0;
        out[5] = running ? g_mkdl.overlay.oh : 0;
    }
    pthread_mutex_unlock(&g_mkdl.mu);
    return on;
}
void vk_seg_part_join(void);
static void mkhl_note_prev_present(uint64_t prev_frame);
static void mkdl_refresh(void) {   // the replay thread: the policy, the live switch and the DLSS setting, once a present
    static uint64_t seen = ~0ull;
    if (seen == g_tex_frame && g_mkdl.gen == dm_env_gen) return;
    if (seen != ~0ull && seen != g_tex_frame) mkhl_note_prev_present(seen);
    seen = g_tex_frame;
    if (g_mkdl.gen != dm_env_gen) {
        g_mkdl.gen = dm_env_gen;
        const char *e = getenv("NXN1X_MKW_DLAA");
        g_mkdl.env = e && *e ? (atoi(e) != 0) : -1;
    }
    const int policy = g_mkdl.env >= 0 ? g_mkdl.env : nvnh_opt(NVNH_OPT_MKW_DLAA) != 0;
    const int dk = nvnh_title_id() == 0x040074A01BF12000ull; // Bananza only; other NDSR titles have different cameras.
    if (dk != g_mkdl.dk) {
        mkdl_publish(0, 0, 0, 0);
        g_mkdl.dk = dk; g_mkdl.evals = 0; g_mkdl.cam_ok = 0; g_mkdl.hdr = 0;
        g_mkdl.done_frame = g_mkdl.lf = ~0ull; g_mkdl.said = g_mkdl.on = 0;
        g_mkdl.fj = 0; g_mkdl.jit_n = 0; g_mkdl.depth = VK_NULL_HANDLE;
    }
    if (!dk && !policy && !g_mkdl.said) return;   // (other titles: nothing asked, nothing logged)
    const int s = nvn_dlss_sr_wanted();
    const int on = (dk || policy) && s && V.props.vendorID == 0x10DE;
    if (on != g_mkdl.on || !g_mkdl.said) {
        mkdl_publish(on && !g_odl.off_run, 0, 0, 0);
        g_mkdl.said = 1;
        if (dk) VKLOG("dksr: DLSS SR in place of NDSR %s", on ? "on" : "off");
        else VKLOG("mkdlaa: DLSS (DLAA) in place of the SMAA blend %s (policy mkw_dlaa %d, NXN1X_MKW_DLAA %s, setting %s, vendor %#x)", on ? "on" : "off",
              nvnh_opt(NVNH_OPT_MKW_DLAA), g_mkdl.env < 0 ? "unset" : g_mkdl.env ? "1" : "0", s ? "on" : "off", V.props.vendorID);
    }
    if (on && !g_mkdl.on) {
        nvn_fg_explicit_source();
        // Both depth and motion use the active subrect of fixed output-size images.
        if (dk) nvn_fg_keep_history_on_resize();
    }
    if (dk && !on) g_mkdl.evals = 0;
    g_mkdl.on = on;
    if (g_mkdl.lf == g_tex_frame) return;   // (a live switch read again mid-present keeps the present's jitter)
    // jittered while DLSS ran in the last 2 presents (their blends were recorded before this present's first draw)
    g_mkdl.fj = on && g_mkdl.evals && (dk ? g_tex_frame == g_mkdl.last_eval + 1 && !g_odl.off_run : g_tex_frame <= g_mkdl.last_eval + 2);
    if (g_mkdl.fj) {   // Halton (2, 3), 8 phases at 1:1 (the pull request's next_jitter), in render pixels
        unsigned phases = 8;
        if (dk) {
            const double ratio = (double)g_mkdl.out_w / g_mkdl.jw;
            phases = (unsigned)fmin(72, fmax(16, ceil(8 * ratio * ratio - 1e-6)));
        }
        const int i = (int)(g_mkdl.jit_n++ % phases) + 1;
        g_mkdl.fx = odl_halton(i, 2) - 0.5f;
        g_mkdl.fy = odl_halton(i, 3) - 0.5f;
    }
    __atomic_store_n(&g_mkdl.lf, g_tex_frame, __ATOMIC_RELEASE);
}
static void mkdl_why(const char *w) {   // why the blend ran this time, logged when it changes
    mkdl_publish(g_mkdl.on && !g_odl.off_run, 0, 0, 0);
    if (!strcmp(g_mkdl.why, w)) return;
    snprintf(g_mkdl.why, sizeof g_mkdl.why, "%s", w);
    if (g_mkdl.dk) VKLOG("dksr: NDSR at present %llu: %s", (unsigned long long)g_tex_frame, w);
    else VKLOG("mkdlaa: the SMAA blend runs at present %llu: %s (%llu DLSS evaluations so far)", (unsigned long long)g_tex_frame, w, (unsigned long long)g_mkdl.evals);
}
// fg_observe_draw (every draw, replay thread and workers): this frame's scene camera, the first draw of the largest scene target
static void mkdl_draw(void) {
    if (!g_wk) mkdl_refresh();
    if (!g_mkdl.on || pass_scale != 1 || !P_att[0].im || !P_att[8].im || P_att[0].fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || !S.rt_has_dep) return;
    const int slot = g_mkdl.dk ? 0 : 1;
    const p_bind_buf *u = &S.ubo[0][slot];
    const uint32_t w = P_att[0].w, h = P_att[0].h;
    if (g_mkdl.dk && (P_att[8].w != w || P_att[8].h != h || P_att[8].fmt != VK_FORMAT_D32_SFLOAT)) return;
    if (!u->addr || u->size != MKDL_CAM || w < 640 || !vk_pool_of(u->addr, MKDL_READ)) return;
    const uint64_t now = g_tex_frame;
    pthread_mutex_lock(&g_mkdl.mu);
    const int skip = g_mkdl.cam_ok && g_mkdl.cam_frame == now && (uint64_t)w * h <= (uint64_t)g_mkdl.cw * g_mkdl.ch;
    pthread_mutex_unlock(&g_mkdl.mu);
    if (skip) return;
    float c[MKDL_READ / 4];
    ubo_read_bound(0, slot, 0, MKDL_READ, (uint8_t *)c);   // ubosnap4: the submit's camera
    const int wrong_size = !g_mkdl.dk && (c[18 * 4] != (float)w || c[18 * 4 + 1] != (float)h);
    const char *bad = wrong_size ? "its row 18 is not the target's size" : odl_cam_bad(c, w, h);
    if (!g_mkdl.dk) {
        for (int i = 21 * 4; i < 28 * 4 && !bad; i++) if (!isfinite(c[i])) bad = "the frame before's camera (rows 21-27) is not finite";
    }
    pthread_mutex_lock(&g_mkdl.mu);
    if (bad) { g_mkdl.reject = bad; g_mkdl.reject_frame = now; g_mkdl.rejects++; }
    else if (!(g_mkdl.cam_ok && g_mkdl.cam_frame == now && (uint64_t)w * h <= (uint64_t)g_mkdl.cw * g_mkdl.ch)) {
        g_mkdl.cam_frame = now; g_mkdl.cam_ok = 1; g_mkdl.cw = w; g_mkdl.ch = h; memcpy(g_mkdl.c, c, sizeof c);
        g_mkdl.dep = S.rt_dep; g_mkdl.has_dview = S.rt_has_dview; if (S.rt_has_dview) g_mkdl.dview = S.rt_dview;
    }
    pthread_mutex_unlock(&g_mkdl.mu);
}
// set_dynamic (every draw): a scene draw's viewport takes this present's jitter (mkdl_refresh); the scene is the size DLSS last ran at, with a
// depth and the camera block bound
static void mkdl_viewport(VkViewport *vp) {
    if (!g_mkdl.on) return;
    if (__atomic_load_n(&g_mkdl.lf, __ATOMIC_ACQUIRE) != g_tex_frame) {
        if (g_wk) return;   // (not reached: the dry pass fixes it before the hand-out)
        mkdl_refresh();
    }
    if (!g_mkdl.fj) return;
    if (pass_scale != 1 || !S.rt_has_dep || S.pass_w != g_mkdl.jw || S.pass_h != g_mkdl.jh) return;
    if (g_mkdl.dk) {
        if (!P_att[8].im || P_att[8].im->img != g_mkdl.depth) return;
    } else {
        const p_bind_buf *u = &S.ubo[0][1];
        if (!u->addr || u->size != MKDL_CAM) return;
    }
    vp->x += g_mkdl.fx;   // (render pixels: the picture moves right)
    vp->y += g_mkdl.fy;   // (the picture moves down, whichever way the viewport's height points)
}
// DLSS-G (NPARK 12-07): while DLAA is on it hands frame generation the frame's camera, depth and motion (mkdl_blend); fg_auto stands aside and the
// draws may go to the workers (seg_worker_refuse)
static int mkdl_fg_owner(void) { return g_mkdl.on; }
static int mkdl_up_prog(vkshader_t *const *sh) { return sh[0] && sh[1] && sh[0]->key == k_mkdl_up_vs && sh[1]->key == k_mkdl_up_fs; }   // mkdlup: the scale draw
static int mkdl_blend_prog(vkshader_t *const *sh) {   // the SMAA blend's program, or the scale draw (seg_draw_why: kept on the replay thread)
    if (!g_wk) mkdl_refresh();   // (the dry pass sees every draw on the replay thread, even when the workers record them all)
    return !g_mkdl.dk && g_mkdl.on && sh[0] && sh[1] && ((sh[0]->key == k_mkdl_blend_vs && sh[1]->key == k_mkdl_blend_fs) || mkdl_up_prog(sh));
}
// mkhl (NPARK 12-07: DLSS-G's picture without the HUD, kBufferTypeHUDLessColor). From mkw-recomp vk_temporal.c (MIT, its HL.snap / HL.out): the HUD is drawn into
// the blend's target after DLSS, and the last pass (vs a6430615519b0e2f, fs 359ddaa5bb1e298e) scales that target to the window texture. DLSS's picture is copied
// before the HUD (mkhl_snap), and the last pass is recorded a second time with the copy in place of the target it samples and an image of its own in place
// of the window texture (vk_mkhl_swap through vk_tex_view): the window texture's picture without the HUD, handed to the core (nvn_fg_hudless), which composites
// it as the frame. Only while DLSS-G takes one (nvn_fg_hudless_wanted: frame generation on, DLSS 5 Neural Rendering off). NXN1X_MKW_HUDLESS=0 off (live)
#define MKHL_RING 4u     // pictures in turn: one is drawn while the ones before may still be composited
#define MKHL_RETIRE 32u  // resized pictures wait 16+ presents for host compositing before deferred destruction
#define MKHL_RETIRE_AGE 16u
static const uint64_t k_mkhl_vs = 0xa6430615519b0e2full, k_mkhl_fs = 0x359ddaa5bb1e298eull;
static struct {
    long gen; int env;
    vkimg_t *snap, *src, *dst, *out[MKHL_RING];
    vkimg_t *retired[MKHL_RETIRE];
    uint64_t retired_frame[MKHL_RETIRE];
    unsigned ring, retire_w, frame_redos;
    uint64_t snap_frame, done_frame, try_frame, redo_frame, swaps, redos, published;
    const char *pending_why;
    char why[160];
} g_mkhl = {.gen = -1, .snap_frame = ~0ull, .done_frame = ~0ull, .try_frame = ~0ull, .redo_frame = ~0ull};
__thread int tl_mkhl_swap;
static void mkhl_why_at(uint64_t frame, const char *w) {   // why no picture without the HUD was made, logged when it changes
    if (!w || !strcmp(g_mkhl.why, w)) return;
    snprintf(g_mkhl.why, sizeof g_mkhl.why, "%s", w);
    VKLOG("mkhl: no picture without the HUD at present %llu: %s (%llu made so far)", (unsigned long long)frame, w, (unsigned long long)g_mkhl.published);
}
static void mkhl_why(const char *w) {
    g_mkhl.try_frame = g_tex_frame;
    g_mkhl.pending_why = w;
}
static void mkhl_drain_retired(void) {
    for (unsigned i = 0; i < MKHL_RETIRE; i++) {
        if (g_mkhl.retired[i] && g_tex_frame >= g_mkhl.retired_frame[i] + MKHL_RETIRE_AGE) {
            vk_img_private_drop(g_mkhl.retired[i]);
            g_mkhl.retired[i] = NULL;
        }
    }
}
static void mkhl_retire_out(vkimg_t *im) {
    if (!im) return;
    mkhl_drain_retired();
    const unsigned s = g_mkhl.retire_w++ % MKHL_RETIRE;
    if (g_mkhl.retired[s]) vk_img_private_drop(g_mkhl.retired[s]);
    g_mkhl.retired[s] = im;
    g_mkhl.retired_frame[s] = g_tex_frame;
}
static void mkhl_note_prev_present(uint64_t prev_frame) {
    mkhl_drain_retired();
    if (g_mkhl.try_frame == prev_frame && g_mkhl.done_frame != prev_frame && g_mkhl.pending_why)
        mkhl_why_at(prev_frame, g_mkhl.pending_why);
}
static int mkhl_on(void) {
    if (!g_mkdl.on) return 0;
    // Bananza shares the final composite program, not the MKW environment option.
    if (g_mkdl.dk) return nvn_fg_hudless_wanted();
    if (g_mkhl.gen != dm_env_gen) {
        g_mkhl.gen = dm_env_gen;
        const char *e = getenv("NXN1X_MKW_HUDLESS");
        g_mkhl.env = !(e && *e == '0');
        VKLOG("mkhl: the picture without the HUD for DLSS-G %s (NXN1X_MKW_HUDLESS=0 off)", g_mkhl.env ? "on" : "off");
    }
    return g_mkhl.env && nvn_fg_hudless_wanted();
}
// mkdl_blend, after DLSS wrote the blend's target: that picture, before the HUD is drawn into it
static void mkhl_snap(VkCommandBuffer cb, const tex_t *tout, vkimg_t *oim) {
    if (!mkhl_on()) return;
    if (g_mkhl.snap && (g_mkhl.snap->w != oim->w || g_mkhl.snap->h != oim->h || g_mkhl.snap->fmt != oim->fmt)) {
        vk_img_private_drop(g_mkhl.snap);
        g_mkhl.snap = NULL;
    }
    if (!g_mkhl.snap) g_mkhl.snap = vk_img_private(tout);
    if (!g_mkhl.snap || g_mkhl.snap->w != oim->w || g_mkhl.snap->h != oim->h || g_mkhl.snap->fmt != oim->fmt) {
        vk_img_private_drop(g_mkhl.snap);
        g_mkhl.snap = NULL;
        mkhl_why("the copy of DLSS's picture could not be made");
        return;
    }
    vk_tex_prepare(cb, g_mkhl.snap);
    const VkImageCopy rc = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {oim->w, oim->h, 1}};
    vkCmdCopyImage(cb, oim->img, VK_IMAGE_LAYOUT_GENERAL, g_mkhl.snap->img, VK_IMAGE_LAYOUT_GENERAL, 1, &rc);
    vk_img_barrier_all(cb);
    g_mkhl.snap->last_use = mtl_last_fence() + 1;
    g_mkhl.src = oim;
    g_mkhl.snap_frame = g_tex_frame;
}
// vk_tex_view during the redo: the blend's target sampled is the copy, the window texture drawn into is this present's own picture; anything else as it is
vkimg_t *vk_mkhl_swap(vkimg_t *im, const tex_t *t, int role) {
    (void)t;
    if (role == VK_VIEW_SAMPLED && im == g_mkhl.src && g_mkhl.snap) { g_mkhl.swaps++; return g_mkhl.snap; }
    if (role == VK_VIEW_ATTACHMENT && im == g_mkhl.dst) return g_mkhl.out[g_mkhl.ring % MKHL_RING];
    return im;
}
static int mkhl_prog(vkshader_t *const *sh) {   // the last pass's program (seg_draw_why: kept on the replay thread)
    return g_mkdl.on && sh[0] && sh[1] && sh[0]->key == k_mkhl_vs && sh[1]->key == k_mkhl_fs &&
           (!g_mkdl.dk || nvn_fg_hudless_wanted());
}
// draw / draw_idx, after the last pass's draw was recorded: the same draw again, into the picture without the HUD
static int mkhl_begin(void) {
    if (g_wk || !mkhl_prog((vkshader_t *const *)S.sh) || g_mkhl.done_frame == g_tex_frame || !mkhl_on()) return 0;
    if (g_mkhl.snap_frame != g_tex_frame) { mkhl_why("DLSS did not run before the HUD this present"); return 0; }
    if (S.pass_open != 1 || pass_scale != 1 || S.rt_n != 1 || !S.rt_has_col[0] || S.rt_has_dep || !P_att[0].im) {
        mkhl_why("the last pass is not one colour target at 1X");
        return 0;
    }
    vkimg_t *dst = P_att[0].im;
    if (!g_mkhl.src || dst == g_mkhl.src || dst->w < g_mkhl.src->w || dst->h < g_mkhl.src->h) {
        mkhl_why("the pass target is not the window picture after DLSS");
        return 0;
    }
    if (g_mkhl.redo_frame != g_tex_frame) { g_mkhl.redo_frame = g_tex_frame; g_mkhl.frame_redos = 0; }
    if (g_mkhl.frame_redos >= 4u) return 0;
    g_mkhl.frame_redos++;
    vkimg_t **o = &g_mkhl.out[g_mkhl.ring % MKHL_RING];
    if (*o && ((*o)->w != dst->w || (*o)->h != dst->h || (*o)->fmt != dst->fmt)) {
        mkhl_retire_out(*o);
        *o = NULL;
    }
    if (!*o) {
        *o = vk_img_private(&S.rt_col[0]);
        if (!*o || (*o)->w != dst->w || (*o)->h != dst->h || (*o)->fmt != dst->fmt) {
            vk_img_private_drop(*o);
            *o = NULL;
            mkhl_why("the picture's image could not be made like the window texture's");
            return 0;
        }
    }
    vk_end_pass();
    if (((*o)->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && (*o)->samples == 1) {
        VkCommandBuffer cb = vk_cmd();
        vk_tex_prepare(cb, *o);
        const VkClearColorValue zero = {{0}};
        const VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, (*o)->img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rg);
        vk_img_barrier_all(cb);
    }
    g_mkhl.dst = dst;
    g_mkhl.swaps = 0;
    tl_mkhl_swap = 1;
    __atomic_add_fetch(&g_tex_gen, 1, __ATOMIC_ACQ_REL);   // (views and descriptor sets made again, through vk_mkhl_swap)
    g_cmd_gen++;
    return 1;
}
static void mkhl_end(void) {
    vkimg_t *o = g_mkhl.out[g_mkhl.ring % MKHL_RING];
    const int drew = S.pass_open == 1 && P_att[0].im == o;
    vk_end_pass();
    tl_mkhl_swap = 0;
    g_mkhl.dst = NULL;
    __atomic_add_fetch(&g_tex_gen, 1, __ATOMIC_ACQ_REL);   // (the game's own views again for what follows)
    g_cmd_gen++;
    g_mkhl.redos++;
    if (!drew) { mkhl_why("the second recording opened no pass on its own picture"); return; }
    if (!g_mkhl.swaps) { mkhl_why("the last pass did not sample DLSS's picture"); return; }
    const VkImageView ov = vk_img_private_view(o);
    if (!ov) { mkhl_why("the picture's sampled view could not be made"); return; }
    o->last_use = mtl_last_fence() + 1;
    const nvn_fg_image img = {o->img, NULL, (void *)ov, o->w, o->h, (uint32_t)o->fmt, VK_IMAGE_LAYOUT_GENERAL, o->usage, o->cflags, 0, 0};
    nvn_fg_hudless(&img);
    g_mkhl.done_frame = g_tex_frame;
    g_mkhl.pending_why = NULL;
    g_mkhl.ring++;
    g_mkhl.published++;
    g_mkhl.why[0] = 0;
    if (g_mkhl.published <= 2 || !(g_mkhl.published % 1800))
        VKLOG("mkhl: picture without the HUD %ux%u (vk format %d) at present %llu (%llu made, %llu tries)", o->w, o->h, (int)o->fmt, (unsigned long long)g_tex_frame,
              (unsigned long long)g_mkhl.published, (unsigned long long)g_mkhl.redos);
}
static void mkhl_after(const p_draw *d, const p_draw_idx *di) {
    if (!g_mkdl.on || g_wk || !mkhl_begin()) return;
    if (d) draw_body(d);
    else draw_idx_body(di);
    if (g_occ2) vk_occ2_end();
    mkhl_end();
}
static int mkdl_resolve(tex_t tin, const view_t *vi, tex_t tout, const view_t *vo, int up, uint64_t net);
static int dksr_enabled(void) { return g_mkdl.dk && g_mkdl.on && !g_odl.off_run; }

// Only recognized NDSR kernels reach here. c24 contains inclusive source and
// destination rectangles. Never replace a partial write or an unknown view.
static int dksr_dispatch(const vkshader_t *cs) {
    if (g_wk || g_dispatch_ind || !g_dispatch[0] || !g_dispatch[1] || g_dispatch[2] != 1 || g_mkdl.done_frame == g_tex_frame) return 0;
    const uint32_t *p = (const uint32_t *)(const void *)S.push[1];
    if (p[0] || p[1] || p[4] || p[5] || p[2] >= p[6] || p[3] >= p[7]) return 0;
    tex_t t[2];
    for (int i = 0; i < 2; ++i) {
        const int id = (int)(c2_handle(5, i ? 0x128 : 0x20) & 0xfffff);
        const tex_t *tex = NULL; const view_t *v = NULL;
        if (!id || !vk_tex_by_id(id, &v, &tex) || !tex ||
            tex->d.width != p[i * 4 + 2] + 1 || tex->d.height != p[i * 4 + 3] + 1 ||
            tex->d.format != 0x3f || (v && ((v->set_levels && v->base_level) ||
            (v->set_layers && v->min_layer) || (v->set_format && v->format != tex->d.format)))) return 0;
        t[i] = *tex; // vk_tex_by_id reuses its thread-local slot
    }
    return mkdl_resolve(t[0], NULL, t[1], NULL, 1, cs->key);
}

// prepare_draw_body, before the blend's pass opens: 1 when DLSS wrote the blend's target (the draw is left out)
static int mkdl_blend(void) {
    if (!mkdl_blend_prog((vkshader_t *const *)S.sh)) return 0;
    if (g_wk) {   // (seg_draw_why keeps it off the workers; counted if one gets it anyway)
        const uint64_t n = __atomic_add_fetch(&g_mkdl.wk_miss, 1, __ATOMIC_RELAXED);
        if (n <= 4) VKLOG("[RED] mkdlaa: the SMAA blend recorded on a worker (%llu): the blend runs", (unsigned long long)n);
        return 0;
    }
    if (g_mkdl.done_frame == g_tex_frame) return 0;   // (one evaluation a present)
    if (g_odl.off_run) { mkdl_why("DLSS off for this run (its output stood still)"); return 0; }
    if (S.rt_n < 1 || !S.rt_has_col[0]) { mkdl_why("the blend has no colour target"); return 0; }
    const tex_t tout = S.rt_col[0];
    view_t vout0; const view_t *vo = NULL;
    if (S.rt_has_cview[0]) { vout0 = S.rt_cview[0]; vout0.set_format = 0; vo = &vout0; }
    tex_t tin; view_t vin0; const view_t *vi = NULL;
    {   // the fragment stage's texture slot 0: the tonemapped scene before SMAA (copied at once: vk_tex_by_id's slot is the thread's)
        const tex_t *t = NULL; const view_t *v = NULL; const uint64_t hin = c2_handle(1, 0x20);
        if (!(hin & 0xfffff) || !vk_tex_by_id((int)(hin & 0xfffff), &v, &t) || !t) { mkdl_why("the blend's colour texture is not found"); return 0; }
        tin = *t;
        if (v) { vin0 = *v; vin0.set_format = 0; vi = &vin0; }
    }
    const uint32_t ow = tout.d.width, oh = tout.d.height;
    const int up = mkdl_up_prog((vkshader_t *const *)S.sh);   // mkdlup
    if (up && tin.d.width >= ow && tin.d.height >= oh) return 0;   // (the full size: a copy, the SMAA blend follows)
    if (!up && (tin.d.width != ow || tin.d.height != oh)) { mkdl_why("the blend's input is not its target's size"); return 0; }
    if (up && (tin.d.width > ow || tin.d.height > oh)) { mkdl_why("the scale draw's input is larger than its target"); return 0; }
    return mkdl_resolve(tin, vi, tout, vo, up, up ? k_mkdl_up_fs : k_mkdl_blend_fs);
}

static int mkdl_resolve(tex_t tin, const view_t *vi, tex_t tout, const view_t *vo, int up, uint64_t net) {
    const uint32_t ow = tout.d.width, oh = tout.d.height;
    const int dk = g_mkdl.dk;
    { const vkfmt_t *fi = vk_fmt(tin.d.format), *fo = vk_fmt(tout.d.format);
      if (!fi || fi->vk == VK_FORMAT_R32_UINT || !fo || fo->vk != VK_FORMAT_B10G11R11_UFLOAT_PACK32) { mkdl_why("the blend's input or target format is not a float picture (B10G11R11 target)"); return 0; } }
    if (!ootdl_ready()) { mkdl_why("the DLSS passes could not be made"); return 0; }
    vk_end_pass_land();   // (the weights' pass, or the blend's own pending one with its clears)
    // parallel recording: the replay thread reaches the blend while workers may still record this frame's scene draws, whose camera is read below
    // (the part's handed-out segments joined here, no pass open, as gfx_vk_core.c's occaudit join; nothing when none is out)
    vk_seg_part_join();
    float c[MKDL_READ / 4]; uint32_t sw = 0, sh = 0; tex_t dep; view_t dview; int has_dview = 0;
    pthread_mutex_lock(&g_mkdl.mu);
    const int have = g_mkdl.cam_ok && g_mkdl.cam_frame == g_tex_frame;
    if (have) { memcpy(c, g_mkdl.c, sizeof c); sw = g_mkdl.cw; sh = g_mkdl.ch; dep = g_mkdl.dep; has_dview = g_mkdl.has_dview; if (has_dview) dview = g_mkdl.dview; }
    const char *rej = g_mkdl.reject_frame == g_tex_frame ? g_mkdl.reject : NULL;
    pthread_mutex_unlock(&g_mkdl.mu);
    if (!have) { char w[200]; snprintf(w, sizeof w, "no scene camera this frame%s%s", rej ? ": the camera check failed, " : "", rej ? rej : ""); mkdl_why(w); return 0; }
    if (tin.d.width != sw || tin.d.height != sh) { mkdl_why("the input is not the scene's size"); return 0; }
    vkimg_t *iim = NULL, *dim = NULL, *oim = NULL;
    const VkImageView iv = vk_tex_view(&tin, vi, 1, 0, VK_VIEW_SAMPLED, &iim);
    const VkImageView dv = vk_tex_view(&dep, has_dview ? &dview : NULL, 1, 0, VK_VIEW_SAMPLED, &dim);
    const int want0 = g_vk_storage_want; g_vk_storage_want = 0;
    const VkImageView ov = vk_tex_view(&tout, vo, 1, 0, VK_VIEW_STORAGE, &oim);
    g_vk_storage_want = want0;
    if (dk && (!iim || !oim || iim->samples > 1 || iim->w != sw || iim->h != sh || oim->w != ow || oim->h != oh)) return 0;
    if (!iv || !dv || !ov || !iim || !dim || !oim || !(dim->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || dim->w != sw || dim->h != sh || oim->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
        oim->samples > 1 || dim->samples > 1 || iim == oim) { mkdl_why("a view of the input, the depth or the target is not as expected"); return 0; }
    odl_size *e = ootdl_size(sw, sh, ow, oh);
    if (!e) { mkdl_why("the DLSS images could not be made"); return 0; }
    VkCommandBuffer cb = vk_cmd();
    ck_mark(cb, 3, net, 0, ow, oh);   // gpuck
    wb_use(iim, WB_COPY); wb_use(dim, WB_COPY); wb_use(oim, WB_OTHER);
    vk_tex_prepare(cb, iim); vk_tex_prepare(cb, dim); vk_tex_prepare(cb, oim);
    const uint64_t lu = mtl_last_fence() + 1; iim->last_use = lu; dim->last_use = lu; oim->last_use = lu;
    if (e->fresh) {
        e->fresh = 0; VkImageMemoryBarrier ib[ODL_NIMG];
        for (int i = 0; i < ODL_NIMG; i++) ib[i] = (VkImageMemoryBarrier){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                                     VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, e->img[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, ODL_NIMG, ib);
    }
    vk_img_barrier_all(cb);
    // the jitter this present's scene draws took (mkdl_viewport: its jitter, fixed at its start, at the size DLSS last ran at), in clip units: x right, y up
    const int jittered = (!dk || g_mkdl.depth == dim->img) && g_mkdl.lf == g_tex_frame && g_mkdl.fj && g_mkdl.jw == sw && g_mkdl.jh == sh;
    const float jx = jittered ? g_mkdl.fx : 0.0f, jy = jittered ? g_mkdl.fy : 0.0f;
    const float jit[2] = {2.0f * jx / (float)sw, -2.0f * jy / (float)sh};
    // this frame's jittered view-projection (rows 3-6, the jitter added in clip space) and the previous VP (Bananza: retained on success, MKW: rows 24-27)
    float vpj[16], prev[16];
    memcpy(vpj, c + 3 * 4, sizeof vpj); memcpy(prev, dk ? g_mkdl.prev_vp : c + 24 * 4, sizeof prev);
    for (int k = 0; k < 4; k++) { vpj[k] += jit[0] * vpj[12 + k]; vpj[4 + k] += jit[1] * vpj[12 + k]; }
    odl_prep_pc pc; memset(&pc, 0, sizeof pc);
    const int continuous = !dk || (g_tex_frame == g_mkdl.last_eval + 1 && ow == g_mkdl.out_w && oh == g_mkdl.out_h);
    int have_m = continuous && g_mkdl.evals > 0 && odl_reprojection(vpj, prev, pc.m), seen = 0;
    if (have_m && odl_camera_cut(pc.m, c + 7 * 4, &seen)) {   // (a camera cut: DLSS's history starts again, with no motion)
        have_m = 0; static uint64_t cuts; const uint64_t n = ++cuts;
        if (n <= 20 || n % 100 == 0) VKLOG("%s: a camera cut at present %llu (%llu so far): %d of 75 points were in the frame before's: the history starts again", dk ? "dksr" : "mkdlaa", (unsigned long long)g_tex_frame, (unsigned long long)n, seen);
    }
    ootdl_stats();   // (the NaN guard's counts of the evaluations before; the largest input colour)
    if (!g_mkdl.hdr && g_odl.in_max_seen > 1.05f) {   // the tonemapped picture goes over 1 (an HDR10 window; 5 % kept for rounding): DLSS's HDR feature, colour unclamped
        g_mkdl.hdr = 1; g_odl.force_reset = 1;
        VKLOG("%s: the scene's colour reached %g: DLSS takes it as HDR (unclamped, auto exposure) from now on", dk ? "dksr" : "mkdlaa", (double)g_odl.in_max_seen);
    }
    if (dk && g_odl.off_run) { mkdl_publish(0, 0, 0, 0); return 0; }
    const int hdr = g_mkdl.hdr;
    pc.jit[0] = jit[0]; pc.jit[1] = jit[1]; pc.size[0] = (int32_t)sw; pc.size[1] = (int32_t)sh;
    pc.dz[0] = c[9 * 4 + 2]; pc.dz[1] = c[9 * 4 + 3]; pc.dz[2] = c[10 * 4 + 2]; pc.dz[3] = c[10 * 4 + 3];   // the projection's [2][2] [2][3] [3][2] [3][3]
    if (e->dw != sw || e->dh != sh) { e->dist_ok = 0; e->dw = sw; e->dh = sh; }
    const int show_mv = odl_show_motion();
    pc.flags = (have_m ? 1 : 0) | 2 | (have_m && e->dist_ok ? 4 : 0) | (hdr ? 64 : 0) | (show_mv ? 16 : 0); pc.zmask = 0.65f;
    // Row 31 is the previous projection's w row. The current one was checked by odl_cam_bad.
    // MKW has no object vectors here. Test screen-relative motion only
    // against the immediately preceding evaluation at this render size.
    if (!dk && have_m && e->dist_ok && !g_odl.force_reset && g_tex_frame == g_mkdl.last_eval + 1 &&
        sw == g_mkdl.jw && sh == g_mkdl.jh && ow == g_mkdl.out_w && oh == g_mkdl.out_h &&
        c[31 * 4] == 0 && c[31 * 4 + 1] == 0 && c[31 * 4 + 2] == -1 && c[31 * 4 + 3] == 0)
        pc.flags |= 128;
    const int dprev = e->cur ? ODL_DIST1 : ODL_DIST0, dcur = e->cur ? ODL_DIST0 : ODL_DIST1;
    const uint32_t slot = (uint32_t)(g_odl.runs++ % ODL_SLOTS);   // NaN guard: this evaluation's stats slot, zeroed first
    g_odl.slot_fence[slot] = 0; vkCmdFillBuffer(cb, g_odl.stat, (VkDeviceSize)slot * 32, 32, 0); vk_img_barrier_all(cb);
    const VkDescriptorBufferInfo sbi = {g_odl.stat, (VkDeviceSize)slot * 32, 32};
    {
        VkDescriptorSet set = vk_alloc_set(g_odl.dsl[0]);
        VkDescriptorImageInfo ii[8] = {{g_odl.linear, iv, VK_IMAGE_LAYOUT_GENERAL}, {g_odl.nearest, dv, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, e->view[ODL_COLOR], VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, e->view[ODL_DEPTH], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, e->view[ODL_MV], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, e->view[ODL_MASK], VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, e->view[dprev], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, e->view[dcur], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[9];
        for (uint32_t i = 0; i < 8; i++) wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, i, 0, 1, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[i], NULL, NULL};
        wr[8] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &sbi, NULL};
        vkUpdateDescriptorSets(V.dev, 9, wr, 0, NULL);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_odl.pipe[0]); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_odl.pl[0], 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, g_odl.pl[0], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc); vkCmdDispatch(cb, (sw + 7) / 8, (sh + 7) / 8, 1);
    }
    vk_img_barrier_all(cb);
    nvn_fg_image res[6]; memset(res, 0, sizeof res);
    const int roles[5] = {ODL_COLOR, ODL_DEPTH, ODL_MV, ODL_OUT, ODL_MASK};   // nvn_sr_evaluate: colour, depth, motion, output, bias mask (no exposure)
    for (int i = 0; i < 5; i++) {
        const int k = roles[i];
        res[i] = (nvn_fg_image){e->img[k], e->mem[k], e->view[k], k == ODL_OUT ? ow : e->iw, k == ODL_OUT ? oh : e->ih, (uint32_t)k_odl_fmt[k], VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (k == ODL_MV ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0), 0, 0, 0};
    }
    const float mvs[2] = {1.0f, 1.0f};   // (motion in render pixels)
    const float jpx[2] = {jx, jy};       // (render pixels, x right, y down: as the viewport moved the picture)
    const int reset = !have_m || g_odl.force_reset;
    g_odl.force_reset = 0;
    // DLSS-G: the camera and the depth and motion SR takes, before the SR evaluation (its frame token; ootdlss D2). Row-vector matrices (gfx_vk_fg_math.h):
    // the projection (rows 7-10) transposed, as it is (the jitter is in the viewport, not in it), the camera-to-world the inverse of the view (rows 0-2)
    if (nvn_fg_collecting()) {
        fg_matrix V = {{c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], 0, 0, 0, 1}}, Vt, P;
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++) {
                Vt.v[i * 4 + k] = V.v[k * 4 + i];
                P.v[i * 4 + k] = c[7 * 4 + k * 4 + i];
            }
        const fg_matrix W = fg_inverse_rigid(Vt);
        nvn_fg_camera(W.v, P.v);
        const float one[2] = {1.0f, 1.0f};   // (motion in render pixels: nvn_fg_tag divides by the size)
        nvn_fg_tag(cb, &res[1], &res[2], sw, sh, one, jpx, reset, 1);
        vk_img_barrier_all(cb);
        g_odl.fg_tags++;
    }
    const int r = nvn_sr_evaluate(cb, res, sw, sh, ow, oh, mvs, jpx, 1.0f, hdr ? (1u | 64u) : 0u, reset, dk ? k_ndsr[0] : k_mkdl_blend_fs);   // (one id for both places: the same picture, a size change keeps the history)
    vk_img_barrier_all(cb);
    g_cmd_gen++;   // (Streamline recorded into this command buffer: the bind caches start again)
    e->cur ^= 1; e->dist_ok = 1;
    g_mkdl.done_frame = g_tex_frame;
    if (r != 0) { char w[96]; snprintf(w, sizeof w, "Streamline's DLSS evaluation returned %d", r); mkdl_why(w); g_mkdl.evals = 0; return 0; }
    {   // DLSS's picture into the blend's target, as it is (square 0: LDR or HDR, it is the tonemapped picture)
        VkDescriptorSet set = vk_alloc_set(g_odl.dsl[1]);
        VkDescriptorImageInfo ii[2] = {{g_odl.linear, e->view[ODL_OUT], VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[0], NULL, NULL},
                                      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], NULL, NULL},
                                      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &sbi, NULL}};
        vkUpdateDescriptorSets(V.dev, 3, wr, 0, NULL);
        const int32_t sz[3] = {(int32_t)ow, (int32_t)oh, 0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_odl.pipe[1]); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_odl.pl[1], 0, 1, &set, 0, NULL);
        vkCmdPushConstants(cb, g_odl.pl[1], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof sz, sz); vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
    }
    vk_img_barrier_all(cb);
    if (dk) {
        memcpy(g_mkdl.prev_vp, c + 3 * 4, sizeof g_mkdl.prev_vp);
        g_mkdl.depth = dim->img;
    }
    g_mkdl.out_w = ow; g_mkdl.out_h = oh;
    mkhl_snap(cb, &tout, oim);   // mkhl: DLSS's picture before the HUD, for the picture without it
    {   // NaN guard: the stats to the host (ootdl_stats)
        VkBufferCopy bc = {(VkDeviceSize)slot * 32, (VkDeviceSize)slot * 32, 32}; vkCmdCopyBuffer(cb, g_odl.stat, g_odl.stat_rb, 1, &bc);
        VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
        g_odl.slot_fence[slot] = mtl_last_fence() + 1; g_odl.slot_w[slot] = sw; g_odl.slot_h[slot] = sh; g_odl.slot_rw[slot] = sw; g_odl.slot_ow[slot] = ow; g_odl.slot_oh[slot] = oh; g_odl.slot_reset[slot] = (uint32_t)reset;
    }
    vk_tex_content_changed(oim); oim->gpu_w = 1; vk_tex_gpu_mark(&tout);
    g_mkdl.evals++; g_mkdl.last_eval = g_tex_frame; g_mkdl.why[0] = 0;
    mkdl_publish(!g_odl.off_run, sw, sh, oh);
    g_mkdl.jw = sw; g_mkdl.jh = sh;   // (the size the next presents' scene draws are jittered at)
    if (g_mkdl.evals <= 2 || !(g_mkdl.evals % 600))
        VKLOG("%s: DLSS %ux%u -> %ux%u (%s) at present %llu (%llu evaluations), jitter %+.3f %+.3f px%s, motion %s, colour %s, camera near %g far %g (%llu camera blocks refused so far)",
              dk ? "dksr" : "mkdlaa", sw, sh, ow, oh, dk ? "in place of NDSR" : up ? "in place of the scale draw" : "in place of the SMAA blend", (unsigned long long)g_tex_frame, (unsigned long long)g_mkdl.evals, jpx[0], jpx[1], reset ? " (new history)" : "", have_m ? "reprojected" : "none",
              hdr ? "HDR" : "LDR", (double)c[14 * 4], (double)c[14 * 4 + 1], (unsigned long long)g_mkdl.rejects);
    return 1;
}
