// ootdlss actor motion (NPARK 11-30: with frame generation on, Link breaks apart when he jumps; the camera is fine). ootdl_prep.comp's motion is the
// camera's alone (the scene depth reprojected through the two cameras), so what moves by itself has the camera's motion and DLSS-G builds its frames
// between with it. Ported whole from Longshot (C:\Users\angel\Documents\longshot, GPL-3.0; NPARK 11-30 "롱샷 액터 모션 통째로 그대로 포팅"):
//  - gpu/vk/vk_draw.cpp skin_check (oda_skin_check: which draws are skinned and where their bones are);
//  - gpu/vk/vk_draw.cpp hidden_depth_draw with gpu/vk/hidden_mesh.h (oda_draw, gfx_vk_ootdl_longshot.cpp): the depth draws of a skinned mesh the game
//    has stopped showing (colour before, then kHiddenAfter frames of depth draws and no colour) are left out until its colour is back, so the depth and
//    the actor motion have no invisible body in front of the room; never a draw the game asks about with an occlusion query;
//  - gpu/vk/vk_temporal.cpp temporal_note_skinned_draw, bones_used and actor_motion (oda_note, oda_bones_used, oda_pass): each draw's pose read at the
//    draw, its key the model and its n-th draw since the last upscale (dlss_actor::key), paired with the frame before's by place (dlss_actor::place_of,
//    pair_by_place: longshot/dlss_actor.h, copied unchanged) or by the same key, only with poses of the frame the camera before was taken at, drawn
//    again into the motion;
//  - gpu/vk/shaders/dlss_actor.vert/.frag (ootdl_actor.vert/.frag).
// What NXN1X does its own way: the poses and cameras in a host-visible ring (ODA_SLOTS) in place of Longshot's two pose buffers and staging ring; the
// shaders' addresses as uvec2 and the scene depth texel found as ootdl_prep.comp finds it (srfit); several recording threads, so Longshot's draw order is
// the stream serial (g_oser) sorted at the upscale and the hidden-mesh table is under a mutex; a draw noted after its frame's upscale is dropped (late).
// OoT's characters are indexed draws of one vertex stream: the position at attribute 0 (RGB32F or RGBA16F), the weights at 4 (and 5) and the joints at 6
// (and 7), the bone palette in the vertex stage's uniform buffer 3 (3 x 4 row-major matrices), the object's origin in its uniform buffer 1 at 0x40.
// Checks while the game runs: a draw that cannot be redrawn (no frame before's pose, an address outside the pools, the ring slot still in use) keeps
// the camera's motion, counted in the "actor motion" line; the pass not made (no buffer device address or dynamic rendering, a Vulkan call failing)
// leaves the camera's motion for the run, logged once. DM_VK_OOT_ACTOR=0 (live): off, the camera's motion alone and no depth draw left out.
#include "ootdl_actor_vert.spv.h"
#include "ootdl_actor_frag.spv.h"
#include "gfx_vk_ootdl_longshot.h"

#define ODA_MAX 512u                 // skinned draws kept since the last upscale (Longshot: emptied when it reaches 512)
#define ODA_MAX_BONES 280u           // a palette holds up to 280 bones
#define ODA_SLOTS 6u                 // ring slots of the poses and cameras, one a frame in flight
#define ODA_SLOT_BYTES (8u << 20)    // a slot: the cameras, then this frame's and the frame before's poses of the redrawn draws
#define ODA_HEAD_BYTES 256u          // the cameras' block at a slot's start (36 words used)
#define ODA_TOLERANCE 64u            // depth float steps within which a pixel is the redrawn draw's (Longshot RX_VK_DLSS_ACTOR_TOL default)
#define ODA_SPEED 60.0f              // world units a second within which copies of a model pair (Longshot RX_VK_DLSS_ACTOR_REACH default)
#define ODA_POSE_BYTES (4u << 20)    // Longshot kPoseBytes: the poses of one upscale
#define ODA_MODELS 4096u             // the bones-used table
#define ODA_LOG_EVERY 600u           // passes between the counts' lines

enum { ODA_HALF_POS = 1, ODA_BYTE_JOINTS = 2, ODA_SINGLE = 8, ODA_PAIR = 32, ODA_NO_WEIGHT = 128 };   // oda_push.formats (shift by the set for 2..128)

typedef struct {   // ootdl_actor.vert's push constants
    uint32_t vertices[2], indices[2], origins[2][2];
    uint32_t nbones, stride, count, first, itype; int32_t base_vertex;
    uint32_t pos, sets, joints[2], weights[2], formats, tolerance;
} oda_push;
_Static_assert(sizeof(oda_push) == 88, "ootdl_actor.vert's push constants");

typedef struct {
    uint64_t model, key, frame, ser, dep, vbuf, vsize, ibuf, program;   // model: dlss_actor::key with nth 0; key: with its n-th
    uint32_t w, h, stride, pos, joints[2], weights[2], formats, nbones, pose;
    int32_t sets, itype, count, base_vertex, nth;
    float place[3];
} oda_skin;

typedef struct { uint64_t key, frame; uint32_t at, nbones; float place[3]; } oda_pose;   // Longshot State::Pose (all read at the draw: placed)

static struct {
    pthread_mutex_t mu;
    oda_skin cur[ODA_MAX]; uint32_t ncur; uint64_t taken_frame; uint8_t *cur_bytes; size_t cur_len, cur_cap;   // noted since the last upscale (oda_note)
    oda_pose prev[ODA_MAX]; uint32_t nprev; uint8_t *prev_bytes; size_t prev_cap; uint64_t poses_ns;          // the poses kept by the last upscale
    struct { uint64_t model; uint32_t nb; } mb[ODA_MODELS];   // bones a model's vertices use (0: unreadable)
    int state; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe;   // state 0 not made, 1 ready, -1 failed
    VkBuffer ring[ODA_SLOTS]; VkDeviceMemory ring_mem[ODA_SLOTS]; uint8_t *ring_map[ODA_SLOTS]; VkDeviceAddress ring_bda[ODA_SLOTS]; uint64_t ring_fence[ODA_SLOTS]; uint32_t ring_at;
    uint64_t noted, late, passes, drawn, skipped, noaddr, busy, ns, total_passes, left, dup;   // since the last line
    long gen; int sw, said;
} g_oda = {.mu = PTHREAD_MUTEX_INITIALIZER, .gen = -1, .said = -1};

static int oda_on(void) {
    if (g_oda.gen != dm_env_gen) {
        g_oda.gen = dm_env_gen;
        const char *e = getenv("DM_VK_OOT_ACTOR");
        g_oda.sw = !(e && *e == '0');
        if (g_oda.said != g_oda.sw) { g_oda.said = g_oda.sw; VKLOG("ootdlss actor motion: %s (DM_VK_OOT_ACTOR %s)", g_oda.sw ? "on, the skinned draws get their own motion, hidden meshes' depth draws left out" : "off, the camera's motion alone", e && *e ? e : "unset"); }
    }
    return g_oda.sw && g_oda.state >= 0 && ootdl_on();
}

void oda_log_line(const char *line) { VKLOG("%s", line); }   // gfx_vk_ootdl_longshot.cpp's logf

// A guest range as host memory (the NVN address is the host's, or the Switch 2 SDK's pool address mapped by nvn_vpool_phys), NULL outside the pools
static const uint8_t *oda_host(uint64_t a, uint64_t n) {
    if (vk_pool_of(a, n)) return (const uint8_t *)(uintptr_t)a;
    if (!dm_sdk_ounce()) return NULL;
    uint64_t avail = 0; const uint64_t pa = nvn_vpool_phys(a, &avail);
    return pa && avail >= n && vk_pool_of(pa, n) ? (const uint8_t *)(uintptr_t)pa : NULL;
}
// Its device address as the draws bind it (the pool's buffer), 0 outside the pools or without one
static VkDeviceAddress oda_bda(uint64_t a, uint64_t n) {
    vkpool_t *p = vk_pool_of(a, n);
    if (!p && dm_sdk_ounce()) { uint64_t avail = 0; const uint64_t pa = nvn_vpool_phys(a, &avail); if (pa && avail >= n) { p = vk_pool_of(pa, n); a = pa; } }
    return p && p->gpu ? (VkDeviceAddress)(p->gpu + (a - p->lo)) : 0;
}

// Longshot bones_used: the bones a skinned draw's vertices use (the largest joint with a weight, plus one), read once a model; 0 when its buffers
// cannot be read
static uint32_t oda_bones_used(const oda_skin *k) {
    if (k->count <= 0 || k->count > (1 << 20) || k->itype < 0 || k->itype > 2 || !k->stride) return 0;
    const uint8_t *ix = oda_host(k->ibuf, (uint64_t)k->count << k->itype);
    if (!ix) return 0;
    uint32_t lo = UINT32_MAX, hi = 0;
    for (int i = 0; i < k->count; i++) {
        uint32_t v = 0; memcpy(&v, ix + ((size_t)i << k->itype), (size_t)1 << k->itype);
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const int64_t first = (int64_t)k->base_vertex + lo, n = (int64_t)hi - lo + 1;
    if (first < 0 || n > (1 << 20) || (uint64_t)(first + n) * k->stride > k->vsize) return 0;
    const uint8_t *vb = oda_host(k->vbuf + (uint64_t)first * k->stride, (uint64_t)n * k->stride);
    if (!vb) return 0;
    uint32_t most = 0;
    for (int64_t i = 0; i < n; i++) {
        const uint8_t *q = vb + (size_t)i * k->stride;
        for (int set = 0; set < k->sets; set++) {
            const int m = (k->formats & (ODA_SINGLE << set)) ? 1 : (k->formats & (ODA_PAIR << set)) ? 2 : 4;
            for (int j = 0; j < m; j++) {   // (one in a single set, two in a pair; a set without weights weighs 1)
                if (!(k->formats & (ODA_NO_WEIGHT << set)) && !q[k->weights[set] + j]) continue;
                uint32_t joint = 0;
                if (k->formats & (ODA_BYTE_JOINTS << set)) joint = q[k->joints[set] + j];
                else memcpy(&joint, q + k->joints[set] + 2 * j, 2);
                if (joint + 1 > most) most = joint + 1;
            }
        }
    }
    return most;
}

// A depth target's identity: its storage (Longshot compares the image, Texture*). Not the NVN texture object's serial: the game initializes a new texture
// object over the same depth memory between passes, so the scene camera's draw and Link's sheath and shield, drawn later into the same depth, had other
// serials (NPARK 11-30 22:28 log: 53456 against the camera's 53454) and were never drawn again into the motion
static uint64_t oda_dep_id(const tex_t *t) { return t->mem ? (uint64_t)(uintptr_t)t->mem : (uint64_t)(uintptr_t)t->pool + (uint64_t)t->off; }

// Longshot skin_check: a skinned draw into the scene, its vertex layout and buffers into k; 0 when the draw is not one
static int oda_skin_check(int prim, const p_draw_idx *d, oda_skin *k, const char **why) {   // why (diag): the first check that failed
    memset(k, 0, sizeof *k);
    *why = "not an indexed, direct, single-instance draw";
    if (!d || prim == DM_PRIM_MESH_TASKS || d->ind || d->instances > 1 || !S.sh[0]) return 0;
    *why = "not into a B10G11R11 target with depth at scale 1";
    if (!P_att[0].im || !P_att[8].im || P_att[0].fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || pass_scale != 1 || !S.rt_has_dep) return 0;   // (the scene's size and format)
    int nattr = 0;
    for (int i = 0; i < 16; i++) if (S.vattr[i]) nattr = i + 1;
    *why = "fewer than 7 vertex attributes";
    if (nattr < 7) return 0;
    va_st a[16]; memcpy(a, S.vattr, sizeof a);
    const va_st pos = a[0];
    *why = "position not RGB32F or RGBA16F on stream 0";
    if ((pos.fmt != NVN_FORMAT_RGB32F && pos.fmt != NVN_FORMAT_RGBA16F) || pos.stream != 0) return 0;
    const p_bind_buf *bones = &S.ubo[0][3];
    *why = "no bone palette in vertex uniform buffer 3";
    if (!bones->addr || bones->size < 48 || bones->size % 48) return 0;
    k->formats = pos.fmt == NVN_FORMAT_RGBA16F ? ODA_HALF_POS : 0;
    for (int set = 0; set < 2 && 6 + set < nattr; set++) {
        const va_st w = a[4 + set], j = a[6 + set];
        // a second set of one influence: an R8 weight and an R8UI or R16UI joint (Link's draws: a fifth bone, his cap's among them)
        if (set == 1 && w.fmt == NVN_FORMAT_R8 && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !w.stream && !j.stream) {
            k->formats |= ODA_SINGLE << set;
            if (j.fmt == NVN_FORMAT_R8UI) k->formats |= ODA_BYTE_JOINTS << set;
            k->weights[set] = w.offset; k->joints[set] = j.offset; k->sets = set + 1;
            break;
        }
        // a rigid model on one bone: a joint and no weight (Navi's body, props, held items); and two-bone skinning, RG8 weights with RG8UI joints
        if (set == 0 && !w.fmt && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !j.stream) {
            k->formats |= (ODA_SINGLE | ODA_NO_WEIGHT) << set;
            if (j.fmt == NVN_FORMAT_R8UI) k->formats |= ODA_BYTE_JOINTS << set;
            k->weights[set] = 0; k->joints[set] = j.offset; k->sets = set + 1;
            break;
        }
        if (w.fmt == NVN_FORMAT_RG8 && j.fmt == NVN_FORMAT_RG8UI && !w.stream && !j.stream) {
            k->formats |= (ODA_PAIR | ODA_BYTE_JOINTS) << set;
            k->weights[set] = w.offset; k->joints[set] = j.offset; k->sets = set + 1;
            continue;
        }
        if (w.fmt != NVN_FORMAT_RGBA8 || (j.fmt != NVN_FORMAT_RGBA16UI && j.fmt != NVN_FORMAT_RGBA8UI) || w.stream || j.stream || w.offset % 4 || j.offset % 4) break;
        if (j.fmt == NVN_FORMAT_RGBA8UI) k->formats |= ODA_BYTE_JOINTS << set;
        k->weights[set] = w.offset; k->joints[set] = j.offset; k->sets = set + 1;
    }
    const uint32_t stride = S.vstream[0].stride;
    *why = "vertex layout not a known skin";
    if (!k->sets || !stride || stride % 4 || pos.offset % 4 || !S.vbuf[0].address) return 0;
    k->dep = oda_dep_id(&S.rt_dep); k->w = P_att[0].w; k->h = P_att[0].h;
    k->vbuf = S.vbuf[0].address; k->vsize = S.vbuf[0].size; k->stride = stride; k->pos = pos.offset;
    k->ibuf = d->ibuf; k->itype = d->itype; k->count = d->count; k->base_vertex = d->base_vertex;
    *why = "skinned";
    k->program = S.sh[0]->key;
    return 1;
}

// The model's bones used, from the table (computed once a model)
static uint32_t oda_model_bones(const oda_skin *k) {
    pthread_mutex_lock(&g_oda.mu);
    uint32_t i = (uint32_t)(k->model >> 20) & (ODA_MODELS - 1), tries = 0;
    while (g_oda.mb[i].model && g_oda.mb[i].model != k->model && tries++ < 16) i = (i + 1) & (ODA_MODELS - 1);
    if (g_oda.mb[i].model != k->model) {
        if (g_oda.mb[i].model) memset(g_oda.mb, 0, sizeof g_oda.mb);   // (Longshot: more than 4096 models, the table starts again)
        g_oda.mb[i].model = k->model; g_oda.mb[i].nb = oda_bones_used(k);
    }
    const uint32_t nb = g_oda.mb[i].nb;
    pthread_mutex_unlock(&g_oda.mu);
    return nb;
}

// Longshot temporal_note_skinned_draw: a skinned draw into the scene, kept with its pose as the draw reads it (the stream's bytes: ubosnap4)
static void oda_note(oda_skin *k) {
    const p_bind_buf *bones = &S.ubo[0][3], *obj = &S.ubo[0][1];
    if (!obj->addr || obj->size < 0x4c) return;
    k->model = ls_actor_key(k->vbuf, k->ibuf, k->count, k->base_vertex, k->program, 0);
    uint32_t nb = (uint32_t)(bones->size / 48);
    if (nb > ODA_MAX_BONES) nb = ODA_MAX_BONES;
    const uint32_t used = oda_model_bones(k);
    if (used < nb) nb = used;
    if (!nb) return;
    k->nbones = nb; k->frame = g_tex_frame; k->ser = g_oser;
    static _Thread_local uint8_t pose[16 + ODA_MAX_BONES * 48];
    const size_t bytes = 16 + (size_t)nb * 48;
    memset(pose, 0, 16);
    ubo_read_bound(0, 1, 0x40, 12, pose);
    ubo_read_bound(0, 3, 0, (uint64_t)nb * 48, pose + 16);
    pthread_mutex_lock(&g_oda.mu);
    if (k->frame == g_oda.taken_frame) { g_oda.late++; pthread_mutex_unlock(&g_oda.mu); return; }   // (the frame's upscale is made: recorded after it)
    if (g_oda.ncur >= ODA_MAX) { g_oda.ncur = 0; g_oda.cur_len = 0; }   // (no upscale for a while: what was kept is stale)
    if (g_oda.cur_len + bytes > g_oda.cur_cap) {
        const size_t cap = (g_oda.cur_len + bytes) * 2;
        uint8_t *q = realloc(g_oda.cur_bytes, cap);
        if (q) { g_oda.cur_bytes = q; g_oda.cur_cap = cap; }
    }
    if (g_oda.cur_len + bytes <= g_oda.cur_cap) {
        uint32_t at = g_oda.ncur;   // (a segment recorded again after an abort: the same draw again, in its place)
        for (uint32_t i = 0; i < g_oda.ncur; i++) if (g_oda.cur[i].frame == k->frame && g_oda.cur[i].ser == k->ser) { at = i; g_oda.dup++; break; }
        k->pose = (uint32_t)g_oda.cur_len;
        memcpy(g_oda.cur_bytes + g_oda.cur_len, pose, bytes);
        g_oda.cur_len += bytes;
        g_oda.cur[at] = *k;
        if (at == g_oda.ncur) g_oda.ncur++;
        g_oda.noted++;
    }
    pthread_mutex_unlock(&g_oda.mu);
}

// DM_VK_OOT_ACTOR_TOL=<steps> (live; Longshot RX_VK_DLSS_ACTOR_TOL): the depth float steps within which a pixel is the redrawn draw's, 64 unset.
// NPARK 11-30 22:46: the sheath and shield are drawn again now and their trail stays; a large value shows whether their pixels fail the depth test
static uint32_t oda_tolerance(void) {
    static long gen = -1; static uint32_t v = ODA_TOLERANCE;
    if (gen != dm_env_gen) {
        gen = dm_env_gen;
        const char *e = getenv("DM_VK_OOT_ACTOR_TOL");
        const uint32_t n = e && *e ? (uint32_t)strtoul(e, NULL, 10) : ODA_TOLERANCE;
        if (n != v) VKLOG("ootdlss actor motion: depth tolerance %u float steps (DM_VK_OOT_ACTOR_TOL %s)", n, e && *e ? e : "unset");
        v = n;
    }
    return v;
}

// DM_VK_OOT_ACTOR_DIAG=1 (live, off by default; NPARK 11-30 22:14: the sheath and shield trail the same with actor motion on or off): every 30th pass, a line
// for each draw of the sheath's and the shield's vertex programs (found by DM_VK_X_SKIPVS): in the scene or not, paired or why not, drawn or why not, and its pose
// against the frame before's (origin, place, the largest bone translation change)
#define ODA_DIAG_EVERY 30u
static const uint64_t oda_diag_vs[2] = {0x1c2e997a2edb685cull, 0x02f3286e93dfbe3bull};   // sheath, shield
static int oda_diag_on(void) {
    static long gen = -1; static int v;
    if (gen != dm_env_gen) {
        gen = dm_env_gen;
        const char *e = getenv("DM_VK_OOT_ACTOR_DIAG");
        const int n = e && *e == '1';
        if (n != v) VKLOG("ootdlss actor motion diag: %s (DM_VK_OOT_ACTOR_DIAG)", n ? "the sheath's and the shield's draws, every 30th pass" : "off");
        v = n;
    }
    return v;
}
static void oda_diag_line(const oda_skin *k, const char *what, int j, uint64_t last, const uint8_t *pose) {
    if (k->program != oda_diag_vs[0] && k->program != oda_diag_vs[1]) return;
    float o[3]; memcpy(o, pose, sizeof o);
    float po[3] = {0, 0, 0}, pp[3] = {0, 0, 0}, dt = -1;
    uint64_t pf = 0;
    if (j >= 0) {
        const oda_pose *p = &g_oda.prev[j];
        const uint8_t *q = g_oda.prev_bytes + p->at;
        memcpy(po, q, sizeof po); memcpy(pp, p->place, sizeof pp); pf = p->frame;
        if (p->nbones == k->nbones) {
            dt = 0;
            for (uint32_t b = 0; b < k->nbones; b++) {
                float m[12], n[12]; memcpy(m, pose + 16 + (size_t)b * 48, 48); memcpy(n, q + 16 + (size_t)b * 48, 48);
                for (int c = 3; c < 12; c += 4) if (fabsf(m[c] - n[c]) > dt) dt = fabsf(m[c] - n[c]);
            }
        }
    }
    VKLOG("ootdlss actor motion diag: present %llu vs %016llx (%s) %u bones formats %#x count %d: %s; origin %.2f %.2f %.2f (before %.2f %.2f %.2f), place %.2f %.2f %.2f (before %.2f %.2f %.2f, frame %llu, camera before %llu), largest bone translation change %.3f",
          (unsigned long long)g_tex_frame, (unsigned long long)k->program, k->program == oda_diag_vs[0] ? "sheath" : "shield", k->nbones, k->formats, k->count, what,
          o[0], o[1], o[2], po[0], po[1], po[2], k->place[0], k->place[1], k->place[2], pp[0], pp[1], pp[2], (unsigned long long)pf, (unsigned long long)last, dt);
}

// Longshot vk_draw.cpp: whether this frame's scene depth is the target (temporal_scene_depth_is: the camera of this frame, its depth)
static int oda_scene_is(uint64_t target) {
    pthread_mutex_lock(&g_odc.mu);
    const int r = target && g_odc.valid && g_odc.frame == g_tex_frame && (oda_dep_id(&g_odc.dep) == target || (g_odc.dep2_frame == g_tex_frame && oda_dep_id(&g_odc.dep2) == target));   // (depcopy: its copy too)
    pthread_mutex_unlock(&g_odc.mu);
    return r;
}

// DM_VK_OOT_ACTOR_DIAG (NPARK 11-30 22:22: no line came for the game's own sheath): every draw of the two programs at the draw, every 30th present: the skin
// check's answer, its vertex attributes 0 and 4-7, the bone buffer, the target and its depth against this frame's scene camera
static void oda_diag_draw(const char *why) {
    if (g_tex_frame % ODA_DIAG_EVERY) return;
    va_st a[16]; memcpy(a, S.vattr, sizeof a);
    pthread_mutex_lock(&g_odc.mu);
    const int cam = g_odc.valid && g_odc.frame == g_tex_frame;
    const uint64_t cdep = oda_dep_id(&g_odc.dep); const uint32_t cw = g_odc.w, ch = g_odc.h;
    pthread_mutex_unlock(&g_odc.mu);
    VKLOG("ootdlss actor motion diag: present %llu draw of vs %016llx (%s): %s; attributes 0 %#x@%u/s%u, 4 %#x@%u/s%u, 5 %#x@%u/s%u, 6 %#x@%u/s%u, 7 %#x@%u/s%u, stride %u; bones %#llx +%llu; "
          "target %ux%u fmt %d depth %d at %#llx scale %d; scene camera %s %ux%u depth at %#llx",
          (unsigned long long)g_tex_frame, (unsigned long long)S.sh[0]->key, S.sh[0]->key == oda_diag_vs[0] ? "sheath" : "shield", why,
          a[0].fmt, a[0].offset, a[0].stream, a[4].fmt, a[4].offset, a[4].stream, a[5].fmt, a[5].offset, a[5].stream, a[6].fmt, a[6].offset, a[6].stream, a[7].fmt, a[7].offset, a[7].stream,
          S.vstream[0].stride, (unsigned long long)S.ubo[0][3].addr, (unsigned long long)S.ubo[0][3].size,
          P_att[0].im ? P_att[0].w : 0, P_att[0].im ? P_att[0].h : 0, (int)P_att[0].fmt, S.rt_has_dep, (unsigned long long)(S.rt_has_dep ? oda_dep_id(&S.rt_dep) : 0), pass_scale,
          cam ? "this frame" : "none yet", cw, ch, (unsigned long long)cdep);
}

// DM_VK_OOT_ACTOR_DIAG (NPARK 11-30 22:35: the sheath and shield draw into a second depth of the scene's size, 0x...f77e00 against the camera's 0x...617000):
// every 300th present, the depths that the frame's draws into B10G11R11 targets used (storage, size, draws, skinned and colour draws, first and last stream
// serial, the camera's or not) and the depth copies of that frame (copy_t2t: source and destination storage), to find which depth holds the scene
#define ODA_DT_N 8
#define ODA_DT_COPIES 6
#define ODA_DT_EVERY 300u
static struct {
    pthread_mutex_t mu; uint64_t frame;
    struct { uint64_t id, first, last; uint32_t w, h, draws, skinned, colour; } d[ODA_DT_N]; int n;
    struct { uint64_t src, dst, ser; uint32_t w, h; } c[ODA_DT_COPIES]; int nc;
} g_odt = {.mu = PTHREAD_MUTEX_INITIALIZER, .frame = ~0ull};
static void oda_dt_flush(void) {   // (under g_odt.mu) the frame's table, once its present is over
    if (g_odt.frame == ~0ull || (!g_odt.n && !g_odt.nc)) return;
    pthread_mutex_lock(&g_odc.mu);
    const uint64_t cam = g_odc.valid && g_odc.frame == g_odt.frame ? oda_dep_id(&g_odc.dep) : 0;
    pthread_mutex_unlock(&g_odc.mu);
    char line[1600]; int o = 0;
    for (int i = 0; i < g_odt.n && o < (int)sizeof line - 200; i++)
        o += snprintf(line + o, sizeof line - (size_t)o, " [depth %#llx %ux%u%s: %u draws (%u skinned, %u with colour), stream serials %llu-%llu]",
                      (unsigned long long)g_odt.d[i].id, g_odt.d[i].w, g_odt.d[i].h, g_odt.d[i].id == cam ? " = the scene camera's" : "", g_odt.d[i].draws, g_odt.d[i].skinned,
                      g_odt.d[i].colour, (unsigned long long)g_odt.d[i].first, (unsigned long long)g_odt.d[i].last);
    for (int i = 0; i < g_odt.nc && o < (int)sizeof line - 120; i++)
        o += snprintf(line + o, sizeof line - (size_t)o, " [copy %#llx -> %#llx %ux%u at stream serial %llu]", (unsigned long long)g_odt.c[i].src, (unsigned long long)g_odt.c[i].dst,
                      g_odt.c[i].w, g_odt.c[i].h, (unsigned long long)g_odt.c[i].ser);
    VKLOG("ootdlss actor motion diag: present %llu depths of the B10G11R11 draws:%s", (unsigned long long)g_odt.frame, line);
}
static int oda_dt_take(void) {   // (under g_odt.mu) 1: this present is one whose table is kept
    if (g_odt.frame != g_tex_frame) { oda_dt_flush(); g_odt.frame = g_tex_frame; g_odt.n = 0; g_odt.nc = 0; }
    return !(g_tex_frame % ODA_DT_EVERY);
}
static void oda_dt_draw(int skinned, int colour) {   // a draw into a B10G11R11 target with depth (oda_draw)
    if (!oda_diag_on() || !S.rt_has_dep || !P_att[0].im || P_att[0].fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32) return;
    const uint64_t id = oda_dep_id(&S.rt_dep);
    pthread_mutex_lock(&g_odt.mu);
    if (oda_dt_take()) {
        int i = 0;
        while (i < g_odt.n && g_odt.d[i].id != id) i++;
        if (i == g_odt.n && g_odt.n < ODA_DT_N) { memset(&g_odt.d[i], 0, sizeof g_odt.d[i]); g_odt.d[i].id = id; g_odt.d[i].w = P_att[0].w; g_odt.d[i].h = P_att[0].h; g_odt.d[i].first = g_oser; g_odt.n++; }
        if (i < g_odt.n) {
            g_odt.d[i].draws++; g_odt.d[i].skinned += skinned != 0; g_odt.d[i].colour += colour != 0;
            if (g_oser < g_odt.d[i].first) g_odt.d[i].first = g_oser;
            if (g_oser > g_odt.d[i].last) g_odt.d[i].last = g_oser;
        }
    }
    pthread_mutex_unlock(&g_odt.mu);
}
static void oda_dt_copy(const tex_t *src, const tex_t *dst) {   // copy_t2t: a copy into or out of a depth image
    if (!oda_diag_on() || !src || !dst) return;
    vkimg_t *s = vk_tex_peek(src), *d = vk_tex_peek(dst);
    if (!(s && (s->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) && !(d && (d->aspect & VK_IMAGE_ASPECT_DEPTH_BIT))) return;
    pthread_mutex_lock(&g_odt.mu);
    if (oda_dt_take() && g_odt.nc < ODA_DT_COPIES) {
        g_odt.c[g_odt.nc].src = oda_dep_id(src); g_odt.c[g_odt.nc].dst = oda_dep_id(dst); g_odt.c[g_odt.nc].ser = g_oser;
        g_odt.c[g_odt.nc].w = d ? d->w : 0; g_odt.c[g_odt.nc].h = d ? d->h : 0; g_odt.nc++;
    }
    pthread_mutex_unlock(&g_odt.mu);
}

// depcopy (NPARK 11-30 22:39 log: each frame the game copies the scene depth 0x...417000 into 0x...d77e00, 1280x720, and draws on into the copy, 700-900
// draws with colour, Link's sheath and shield among them; Longshot takes only the camera's depth, so those draws keep the camera's motion there too): a copy
// of the scene camera's depth into a depth image of the same size is kept as the frame's second scene depth. The actor motion takes the draws into it as the
// scene's, and its pixel test reads that copy, which holds the scene's depth and what was drawn after the copy. DLSS's depth input stays the camera's.
// Off with DM_VK_OOT_ACTOR=0; a copy whose image is not a depth of the scene's size is not taken
static void odl_depth_copy(const p_copy_t2t *c) {   // copy_t2t, any recording thread
    if (!c || !c->src || !c->dst || !oda_on()) return;
    vkimg_t *d = vk_tex_peek(c->dst);
    if (!d || !(d->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || d->samples > 1) return;
    pthread_mutex_lock(&g_odc.mu);
    const uint64_t src = oda_dep_id(c->src);
    const int of_scene = g_odc.valid && (src == oda_dep_id(&g_odc.dep) || (g_odc.dep2_frame == g_tex_frame && src == oda_dep_id(&g_odc.dep2)));   // (the scene depth's address stays the same frame to frame)
    if (of_scene && d->w == g_odc.w && d->h == g_odc.h) {
        static int said;
        if (!said) { said = 1; VKLOG("ootdlss actor motion: the scene depth is copied into another depth of its size (%#llx -> %#llx, %ux%u): draws into the copy are the scene's too (depcopy)",
                                     (unsigned long long)src, (unsigned long long)oda_dep_id(c->dst), d->w, d->h); }
        g_odc.dep2 = *c->dst; g_odc.dep2_frame = g_tex_frame;
    }
    pthread_mutex_unlock(&g_odc.mu);
}

static _Thread_local int tl_oda_left;   // this draw is a hidden mesh's depth draw: left out (draw_body / draw_idx_body)
int vk_occ_counting_now(void);

// Every draw (prepare_draw, any recording thread), as Longshot's draw(): skin_check, then hidden_depth_draw (a left-out draw is not given to actor
// motion), then temporal_note_skinned_draw
static void oda_draw(int prim, const p_draw_idx *d) {
    tl_oda_left = 0;
    if (!oda_on()) return;
    oda_skin k;
    const char *why = "";
    const int skinned = oda_skin_check(prim, d, &k, &why);
    if (S.sh[0] && (S.sh[0]->key == oda_diag_vs[0] || S.sh[0]->key == oda_diag_vs[1]) && oda_diag_on()) oda_diag_draw(why);
    ls_hidden_draw x; memset(&x, 0, sizeof x);
    int reads_stream0 = 0;   // (a draw with no vertex input from stream 0 keeps the buffer the draw before bound: its colour is not that mesh's)
    for (int i = 0; i < 16 && !reads_stream0; i++) { va_st a; memcpy(&a, &S.vattr[i], 4); reads_stream0 = a.fmt && a.stream == 0; }
    x.key = prim != DM_PRIM_MESH_TASKS && reads_stream0 ? S.vbuf[0].address : 0;
    x.program = S.sh[0] ? S.sh[0]->key : 0;
    const int has_depth = S.rt_has_dep && P_att[8].im && (S.daspect & VK_IMAGE_ASPECT_DEPTH_BIT);
    x.target = has_depth ? oda_dep_id(&S.rt_dep) : 0;
    x.skinned = skinned;
    // Longshot target_write_mask: the channel mask and the components the fragment stage stores. An Eden pipeline's fragment stage says it
    // (stores_frag_color, frag_color_components: nvn_eden_pipeline_color_writes); its vkshader_t has no out_locs (gfx_vk.h: unused with eden)
    const uint32_t fs_writes = tl_eden_draw_pipe ? nvn_eden_pipeline_color_writes(tl_eden_draw_pipe) : 0;
    for (int i = 0; i < S.ncol && i < 8 && !x.colour; i++) {
        const uint32_t stores = tl_eden_draw_pipe ? fs_writes >> (4 * i) & 0xf : S.sh[1] && (S.sh[1]->out_locs >> i & 1) ? 0xf : 0;
        x.colour = S.cfmt[i] && !S.rast_discard && ((S.chmask.mask >> (4 * i)) & stores & 0xf);
    }
    x.depth_write = has_depth && S.ds.dw;
    x.stencil = has_depth && (S.daspect & VK_IMAGE_ASPECT_STENCIL_BIT) && S.ds.st;
    x.query = vk_occ_counting_now();
    oda_dt_draw(skinned, x.colour);   // (diag)
    if (ls_hidden_depth_draw(g_tex_frame, &x, oda_scene_is)) { tl_oda_left = 1; __atomic_fetch_add(&g_oda.left, 1, __ATOMIC_RELAXED); return; }
    if (skinned) oda_note(&k);
}
static int oda_left_out(void) { return tl_oda_left; }

static void oda_fail(const char *what) { g_oda.state = -1; VKLOG("[RED] ootdlss actor motion: %s: the camera's motion alone for this run", what); }
static int oda_pipeline(void) {
    const VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
                                               {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL}};
    const VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
    if (vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_oda.dsl)) { oda_fail("descriptor set layout failed"); return 0; }
    void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
    vk_dsl_register(g_oda.dsl, b, 2);
    const VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(oda_push)};
    const VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_oda.dsl, 1, &pr};
    if (vkCreatePipelineLayout(V.dev, &pi, NULL, &g_oda.pl)) { oda_fail("pipeline layout failed"); return 0; }
    VkShaderModule m[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    const uint32_t *code[2] = {ootdl_actor_vert_spv, ootdl_actor_frag_spv};
    const size_t bytes[2] = {sizeof ootdl_actor_vert_spv, sizeof ootdl_actor_frag_spv};
    for (int i = 0; i < 2; i++) {
        const VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, bytes[i], code[i]};
        if (vkCreateShaderModule(V.dev, &mi, NULL, &m[i])) { if (m[0]) vkDestroyShaderModule(V.dev, m[0], NULL); oda_fail("shader module failed"); return 0; }
    }
    const VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, m[0], "main", NULL},
                                                   {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, m[1], "main", NULL}};
    const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    const VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState ba; memset(&ba, 0, sizeof ba);
    ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1; cbs.pAttachments = &ba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
    const VkFormat fmt = VK_FORMAT_R16G16_SFLOAT;
    const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &fmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.pNext = &ri; gi.stageCount = 2; gi.pStages = st; gi.pVertexInputState = &vi; gi.pInputAssemblyState = &ia; gi.pViewportState = &vps;
    gi.pRasterizationState = &rs; gi.pMultisampleState = &ms; gi.pColorBlendState = &cbs; gi.pDynamicState = &ds; gi.layout = g_oda.pl; gi.basePipelineIndex = -1;
    const VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &gi, NULL, &g_oda.pipe);
    vkDestroyShaderModule(V.dev, m[0], NULL); vkDestroyShaderModule(V.dev, m[1], NULL);
    if (r) { char w[64]; snprintf(w, sizeof w, "graphics pipeline failed (%d)", r); oda_fail(w); return 0; }
    return 1;
}
static int oda_ring(void) {   // the poses' and cameras' ring: host-visible, read by the shaders through their device addresses
    for (uint32_t s = 0; s < ODA_SLOTS; s++) {
        const VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, ODA_SLOT_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
        if (vkCreateBuffer(V.dev, &bi, NULL, &g_oda.ring[s])) { oda_fail("pose buffer failed"); return 0; }
        VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_oda.ring[s], &rq);
        VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        const VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &af, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        if (vkAllocateMemory(V.dev, &ai, NULL, &g_oda.ring_mem[s]) || vkBindBufferMemory(V.dev, g_oda.ring[s], g_oda.ring_mem[s], 0) ||
            vkMapMemory(V.dev, g_oda.ring_mem[s], 0, VK_WHOLE_SIZE, 0, (void **)&g_oda.ring_map[s])) { oda_fail("pose memory failed"); return 0; }
        const VkBufferDeviceAddressInfo da = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, g_oda.ring[s]};
        g_oda.ring_bda[s] = vkGetBufferDeviceAddress(V.dev, &da);
        if (!g_oda.ring_bda[s]) { oda_fail("pose buffer has no device address"); return 0; }
    }
    return 1;
}
static int oda_ready(void) {
    if (g_oda.state) return g_oda.state > 0;
    if (!V.has_bda) { oda_fail("no buffer device addresses"); return 0; }
    if (!V.has_dynrender) { oda_fail("no dynamic rendering"); return 0; }
    if (!oda_pipeline() || !oda_ring()) return 0;
    g_oda.state = 1;
    VKLOG("ootdlss actor motion: ready (skinned draws drawn again into the motion, %u ring slots of %u MB)", ODA_SLOTS, ODA_SLOT_BYTES >> 20);
    return 1;
}

static void oda_addr(uint32_t out[2], VkDeviceAddress a) { out[0] = (uint32_t)a; out[1] = (uint32_t)(a >> 32); }

static int oda_order_cmp(const void *pa, const void *pb) {   // Longshot's draw order: the frame, then the stream serial
    const oda_skin *a = pa, *b = pb;
    if (a->frame != b->frame) return a->frame < b->frame ? -1 : 1;
    return a->ser < b->ser ? -1 : a->ser > b->ser;
}
// The draws noted since the last upscale into work[], their poses into *wbytes, in draw order with their keys (Longshot: each draw's n-th among the
// draws of its model noted before it); emptied for the next. Returns how many
static uint32_t oda_take(uint64_t now, oda_skin *work, uint8_t **wbytes, size_t *wcap) {
    uint32_t n = 0;
    pthread_mutex_lock(&g_oda.mu);
    g_oda.taken_frame = now;
    if (g_oda.cur_len > *wcap) { uint8_t *q = realloc(*wbytes, g_oda.cur_len); if (q) { *wbytes = q; *wcap = g_oda.cur_len; } }
    if (g_oda.cur_len <= *wcap) {
        for (uint32_t i = 0; i < g_oda.ncur; i++) work[n++] = g_oda.cur[i];
        if (g_oda.cur_len) memcpy(*wbytes, g_oda.cur_bytes, g_oda.cur_len);
    }
    g_oda.ncur = 0; g_oda.cur_len = 0;
    pthread_mutex_unlock(&g_oda.mu);
    qsort(work, n, sizeof work[0], oda_order_cmp);
    for (uint32_t i = 0; i < n; i++) {
        int nth = 0;
        for (uint32_t j = 0; j < i; j++) nth += work[j].model == work[i].model;
        work[i].nth = nth;
        work[i].key = ls_actor_key(work[i].vbuf, work[i].ibuf, work[i].count, work[i].base_vertex, work[i].program, nth);
    }
    return n;
}
static int oda_prev_find(uint64_t key) { for (uint32_t j = 0; j < g_oda.nprev; j++) if (g_oda.prev[j].key == key) return (int)j; return -1; }

// Longshot actor_motion: which of the frame before's poses each of this frame's draws into the scene pairs with (pair_of[i]: an index into prev, -1 none).
// By place (pair_by_place) all copies of a model at once, within the reach; a model with no copy the frame before: the same key, unless that pose was
// already taken by place
static void oda_match(const oda_skin *work, const int *in_scene, uint32_t n, float reach, int *pair_of) {
    static float np[ODA_MAX * 3], tp[ODA_MAX * 3]; static int nn_th[ODA_MAX], tn_th[ODA_MAX], nidx[ODA_MAX], tidx[ODA_MAX], out[ODA_MAX];
    static char done[ODA_MAX], taken[ODA_MAX], model_has_then[ODA_MAX];
    memset(done, 0, n); memset(taken, 0, ODA_MAX); memset(model_has_then, 0, n);
    for (uint32_t i = 0; i < n; i++) pair_of[i] = -1;
    for (uint32_t a = 0; a < n; a++) {
        if (!in_scene[a] || done[a]) continue;
        const uint64_t model = work[a].key >> 8;
        int nn = 0, nt = 0;
        for (uint32_t i = a; i < n; i++) if (in_scene[i] && work[i].key >> 8 == model) {
            done[i] = 1; nidx[nn] = (int)i; memcpy(np + 3 * nn, work[i].place, 12); nn_th[nn] = (int)(work[i].key & 0xff); nn++; }
        for (uint32_t j = 0; j < g_oda.nprev; j++) if (g_oda.prev[j].key >> 8 == model) {
            tidx[nt] = (int)j; memcpy(tp + 3 * nt, g_oda.prev[j].place, 12); tn_th[nt] = (int)(g_oda.prev[j].key & 0xff); nt++; }
        if (!nt) continue;
        for (int i = 0; i < nn; i++) model_has_then[nidx[i]] = 1;
        ls_pair_by_place(np, nn_th, nn, tp, tn_th, nt, reach, out);
        for (int i = 0; i < nn; i++) if (out[i] >= 0) { pair_of[nidx[i]] = tidx[out[i]]; taken[tidx[out[i]]] = 1; }
    }
    for (uint32_t i = 0; i < n; i++) {   // (no copy of the model the frame before: its key, as before)
        if (!in_scene[i] || model_has_then[i]) continue;
        const int j = oda_prev_find(work[i].key);
        if (j >= 0 && !taken[j]) pair_of[i] = j;
    }
}
static void oda_record(VkCommandBuffer cb, odl_size *e, uint32_t slot, VkImageView dv, uint32_t dw, uint32_t dh, const oda_push *push, const uint32_t *counts, uint32_t np) {
    VkDescriptorSet set = vk_alloc_set(g_oda.dsl);
    const VkDescriptorBufferInfo bi = {g_oda.ring[slot], 0, ODA_HEAD_BYTES};
    const VkDescriptorImageInfo ii = {g_odl.nearest, dv, VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet wr[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi, NULL},
                                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii, NULL, NULL}};
    vkUpdateDescriptorSets(V.dev, 2, wr, 0, NULL);
    VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = e->view[ODL_MV]; ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL; ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = (VkRect2D){{0, 0}, {dw, dh}}; ri.layerCount = 1; ri.colorAttachmentCount = 1; ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_oda.pipe);
    const VkViewport vpt = {0, 0, (float)dw, (float)dh, 0.0f, 1.0f};
    const VkRect2D sc = {{0, 0}, {dw, dh}};
    vkCmdSetViewport(cb, 0, 1, &vpt); vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_oda.pl, 0, 1, &set, 0, NULL);
    for (uint32_t i = 0; i < np; i++) {   // (vertex i of a draw is its i-th index)
        vkCmdPushConstants(cb, g_oda.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push[i], &push[i]);
        vkCmdDraw(cb, counts[i], 1, 0, 0);
    }
    vkCmdEndRendering(cb);
    S.bound_pipe = VK_NULL_HANDLE; g_cmd_gen++;   // (the replay's bind caches: another pipeline, viewport and sets were bound here)
}
static void oda_log(void) {
    g_oda.total_passes++;
    if (g_oda.total_passes != 2 && g_oda.passes < ODA_LOG_EVERY) return;
    const double f = g_oda.passes ? (double)g_oda.passes : 1.0;
    VKLOG("ootdlss actor motion (last %llu passes): per frame %.1f skinned draws noted, %.1f drawn again with their own motion; kept the camera's: skipped (no frame before's pose) %.1f, no device address %.2f, ring slot busy %.3f; noted after the pass %.2f, noted again %.2f; hidden meshes' depth draws left out %.2f; %.3f ms CPU",
          (unsigned long long)g_oda.passes, (double)g_oda.noted / f, (double)g_oda.drawn / f, (double)g_oda.skipped / f, (double)g_oda.noaddr / f, (double)g_oda.busy / f, (double)g_oda.late / f,
          (double)g_oda.dup / f, (double)__atomic_load_n(&g_oda.left, __ATOMIC_RELAXED) / f, (double)g_oda.ns / f * 1e-6);
    if (g_oda.passes >= ODA_LOG_EVERY) { g_oda.noted = g_oda.late = g_oda.drawn = g_oda.skipped = g_oda.noaddr = g_oda.busy = g_oda.ns = g_oda.dup = 0; __atomic_store_n(&g_oda.left, 0, __ATOMIC_RELAXED); g_oda.passes = 0; }
}



// Longshot actor_motion: the draws noted since the last upscale into the scene's depth (dep, sw x sh) drawn again into e's motion over the camera's
// (ootdl_dispatch, the replay thread, after the prep pass). vp: this frame's view-projection as drawn; prevu: the frame before's without its jitter
// (NULL: no history, nothing drawn); last: the frame that camera was taken at (only poses kept at that frame pair); jit: this frame's jitter in clip
// space; dw x dh: the DLSS input size the motion is in. Returns the draws drawn
static int oda_pass(VkCommandBuffer cb, odl_size *e, const float *vp, const float *prevu, uint64_t last, const float jit[2], uint32_t dw, uint32_t dh,
                    VkImageView dv, uint64_t dep, uint64_t dep2, uint32_t sw, uint32_t sh) {   // dep2 (depcopy): the scene depth's copy this frame, 0 none; dv then its view
    if (!oda_on()) return 0;
    const uint64_t t0 = tnow(), now = g_tex_frame;
    static oda_skin work[ODA_MAX]; static uint8_t *wbytes; static size_t wcap;
    static oda_push push[ODA_MAX]; static uint32_t counts[ODA_MAX]; static int pair_of[ODA_MAX], in_scene[ODA_MAX];
    static oda_pose kept[ODA_MAX]; static uint8_t *kbytes; static size_t kcap;
    const uint32_t n = oda_take(now, work, &wbytes, &wcap);
    g_oda.passes++;
    if (!n || !oda_ready()) { g_oda.nprev = 0; g_oda.ns += tnow() - t0; oda_log(); return 0; }   // (Longshot: the frame before's poses go too)
    // the reach: ODA_SPEED a second times the time between the two poses, taken as 1/60 s at the least and 1/30 s at the most
    double between = g_oda.poses_ns ? (double)(t0 - g_oda.poses_ns) * 1e-9 : 1.0 / 60.0;
    g_oda.poses_ns = t0;
    if (between < 1.0 / 60.0) between = 1.0 / 60.0;
    if (between > 1.0 / 30.0) between = 1.0 / 30.0;
    for (uint32_t i = 0; i < n; i++) {
        in_scene[i] = (work[i].dep == dep || (dep2 && work[i].dep == dep2)) && work[i].w == sw && work[i].h == sh;
        if (in_scene[i]) ls_place_of(wbytes + work[i].pose, work[i].nbones, work[i].place);
    }
    oda_match(work, in_scene, n, ODA_SPEED * (float)between, pair_of);
    const uint32_t slot = g_oda.ring_at;
    const int slot_free = !g_oda.ring_fence[slot] || g_oda.ring_fence[slot] <= vk_fence_done();
    uint8_t *map = g_oda.ring_map[slot]; const VkDeviceAddress base = g_oda.ring_bda[slot];
    uint32_t np = 0, nk = 0, at = ODA_HEAD_BYTES; size_t kat = 0; int busy = 0;
    const int diag = oda_diag_on() && !(now % ODA_DIAG_EVERY);
    const uint32_t tol = oda_tolerance();
    for (uint32_t i = 0; i < n; i++) {
        const oda_skin *k = &work[i];
        if (!in_scene[i]) {
            if (diag) { char w[160]; snprintf(w, sizeof w, "not into this frame's scene depth (its depth at %#llx %ux%u, the scene's %#llx %ux%u, noted at present %llu)", (unsigned long long)k->dep, k->w, k->h, (unsigned long long)dep, sw, sh, (unsigned long long)k->frame); oda_diag_line(k, w, -1, last, wbytes + k->pose); }
            continue;
        }
        const uint32_t bytes = 16 + k->nbones * 48;
        if (kat + bytes > ODA_POSE_BYTES) break;
        if (kat + bytes > kcap) { const size_t cap = ODA_POSE_BYTES; uint8_t *q = realloc(kbytes, cap); if (!q) break; kbytes = q; kcap = cap; }
        memcpy(kbytes + kat, wbytes + k->pose, bytes);   // (kept for the next frame)
        kept[nk] = (oda_pose){k->key, now, (uint32_t)kat, k->nbones, {k->place[0], k->place[1], k->place[2]}}; nk++;
        kat += (bytes + 15) & ~15u;
        const int j = pair_of[i];
        if (!prevu || j < 0 || g_oda.prev[j].frame != last || g_oda.prev[j].nbones != k->nbones) {
            if (diag) oda_diag_line(k, !prevu ? "skipped: no camera before" : j < 0 ? "skipped: no pose before paired" : g_oda.prev[j].frame != last ? "skipped: the pose before is of another frame" : "skipped: other bone count", j, last, wbytes + k->pose);
            g_oda.skipped++; continue;
        }
        if (!slot_free) { if (diag) oda_diag_line(k, "ring slot busy", j, last, wbytes + k->pose); busy = 1; continue; }
        const uint32_t step = (bytes + 15) & ~15u;
        if (at + 2 * step > ODA_SLOT_BYTES) continue;
        const VkDeviceAddress va = oda_bda(k->vbuf, k->vsize), ia = oda_bda(k->ibuf, (uint64_t)k->count << k->itype);
        if (!va || !ia || va % 4 || k->count <= 0 || k->itype < 0 || k->itype > 2) { if (diag) oda_diag_line(k, "no device address", j, last, wbytes + k->pose); g_oda.skipped++; g_oda.noaddr++; continue; }
        memcpy(map + at, wbytes + k->pose, bytes);
        memcpy(map + at + step, g_oda.prev_bytes + g_oda.prev[j].at, bytes);
        oda_push *q = &push[np]; memset(q, 0, sizeof *q);
        oda_addr(q->vertices, va);
        oda_addr(q->indices, ia & ~3ull); q->first = (uint32_t)((ia & 3) >> k->itype);
        oda_addr(q->origins[0], base + at); oda_addr(q->origins[1], base + at + step);
        q->nbones = k->nbones; q->stride = k->stride / 4; q->count = (uint32_t)(k->vsize / k->stride); q->itype = (uint32_t)k->itype; q->base_vertex = k->base_vertex;
        q->pos = k->pos; q->sets = (uint32_t)k->sets; q->joints[0] = k->joints[0]; q->joints[1] = k->joints[1]; q->weights[0] = k->weights[0]; q->weights[1] = k->weights[1];
        q->formats = k->formats; q->tolerance = tol;
        if (diag) oda_diag_line(k, "drawn again with its own motion", j, last, wbytes + k->pose);
        counts[np++] = (uint32_t)k->count;
        at += 2 * step;
    }
    // this frame's poses are the next frame's frame before (Longshot s.poses)
    if (kat > g_oda.prev_cap) { uint8_t *q = realloc(g_oda.prev_bytes, kat); if (q) { g_oda.prev_bytes = q; g_oda.prev_cap = kat; } }
    g_oda.nprev = 0;
    if (kat <= g_oda.prev_cap) { if (kat) memcpy(g_oda.prev_bytes, kbytes, kat); memcpy(g_oda.prev, kept, nk * sizeof kept[0]); g_oda.nprev = nk; }
    int drawn = 0;
    if (busy) g_oda.busy++;
    if (np) {
        float head[36];
        memcpy(head, vp, 64); memcpy(head + 16, prevu, 64); head[32] = jit[0]; head[33] = jit[1]; head[34] = (float)dw; head[35] = (float)dh;
        memcpy(map, head, sizeof head);
        g_oda.ring_fence[slot] = mtl_last_fence() + 1; g_oda.ring_at = (slot + 1) % ODA_SLOTS;
        oda_record(cb, e, slot, dv, dw, dh, push, counts, np);
        drawn = (int)np;
    }
    g_oda.drawn += (uint64_t)drawn;
    g_oda.ns += tnow() - t0;
    oda_log();
    return drawn;
}
