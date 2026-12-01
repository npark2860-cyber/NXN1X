// ootdlss actor motion: Longshot's own code for the parts gfx_vk_ootdl_actor.inc calls from C (NPARK 11-30: "롱샷 액터 모션 통째로 그대로 포팅").
// longshot/dlss_actor.h and longshot/hidden_mesh.h are Longshot's gpu/vk headers copied unchanged (GPL-3.0, Longshot LICENSE). HiddenMeshes,
// hidden_meshes_log and the body of hidden_depth_draw are Longshot's gpu/vk/vk_draw.cpp, and temporal_hidden_mesh_mode its vk_temporal.cpp, copied
// with these changes only: the draw's fields come from C (ls_hidden_draw), a mutex in place of Longshot's replay_mu (NXN1X records on several threads),
// logf goes to NXN1X's log, and the switch is DM_VK_OOT_ACTOR (gfx_vk_ootdl_actor.inc) with the detailed lines always on (each is once a run).
#include "longshot/dlss_actor.h"
#include "longshot/hidden_mesh.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <vector>

#include "gfx_vk_ootdl_longshot.h"

extern "C" void oda_log_line(const char *line);   // gfx_vk_ootdl_actor.inc: one line into NXN1X's log

namespace nxn1x_ls {

void logf(const char *fmt, ...) {
    char b[1024];
    va_list a;
    va_start(a, fmt);
    vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
    oda_log_line(b);
}

namespace hidden_mesh = mkwvk::hidden_mesh;

// ---- Longshot vk_temporal.cpp temporal_hidden_mesh_mode (its switches: DM_VK_OOT_ACTOR=0 turns the rule off with actor motion) ----
int temporal_hidden_mesh_mode() {
    static const int mode = [] {
        logf("vk: upscaler: faded: while a temporal upscaler or frame generation draws, the depth draws of a skinned mesh "
             "that had colour and has had none for %u frames are left out until its colour is back (DM_VK_OOT_ACTOR=0 "
             "draws them)", hidden_mesh::kHiddenAfter);
        return 1 | 2;
    }();
    return mode;
}

// ---- Longshot vk_draw.cpp: the temporal upscalers' depth with a hidden character (its comment there has the why) ----
struct HiddenMeshes {
    hidden_mesh::Tracker t;
    bool said_first = false, said_out = false, said_query = false, said_gone = false;   // (the detailed lines, once a run)
    // (what was left out: one line for each stretch of kHiddenStretch frames that had any, kHiddenStretches lines a run)
    uint64_t stretch_start = 0, stretch_last = 0, stretch_draws = 0, stretch_key = 0, stretch_program = 0;
    uint64_t stretch_stencil = 0, stretch_back = 0;
    uint32_t stretch_frames = 0, stretch_most = 0;
    int stretches = 0;
};
constexpr int kHiddenStretches = 300;
constexpr uint64_t kHiddenStretch = 600;
HiddenMeshes* hidden_meshes_one = nullptr;   // (made at the first skinned draw; under hidden_mu)
std::mutex hidden_mu;

/// A frame is over: its stretch line when one is due, and with the detailed lines on (mode's bit 1) the counts of the first
/// frames and why a hidden mesh's draws were drawn
static void hidden_meshes_log(HiddenMeshes& h, const hidden_mesh::Summary& s, int mode) {
    if (!s.f) return;
    const hidden_mesh::Frame& f = *s.f;
    if (f.left_out) {   // (into the stretch that is being counted)
        if (!h.stretch_draws) h.stretch_start = f.frame, h.stretch_key = f.out_key, h.stretch_program = f.out_program;
        h.stretch_draws += f.left_out, h.stretch_frames++, h.stretch_last = f.frame;
        h.stretch_most = std::max(h.stretch_most, f.left_out);
        h.stretch_stencil += f.stencil, h.stretch_back += f.back;
    }
    if (h.stretch_draws && f.frame - h.stretch_start >= kHiddenStretch) {
        // (back: a mesh's colour came in a frame with its depth draws left out, which the game's EQUAL colour test then
        // does not show: once for each of its meshes each time the camera leaves Link, 30; more is a mesh that blinks)
        if (h.stretches < kHiddenStretches)
            logf("vk: upscaler: faded: frames %llu to %llu: %llu depth draws of hidden meshes left out, in %u frames, %u in a "
                 "frame at most, %llu of them with a stencil test; %llu times a mesh's colour came back in a frame with them "
                 "left out; the first of vertex buffer %llx, program %016llx%s",
                 (unsigned long long)h.stretch_start, (unsigned long long)h.stretch_last, (unsigned long long)h.stretch_draws,
                 h.stretch_frames, h.stretch_most, (unsigned long long)h.stretch_stencil, (unsigned long long)h.stretch_back,
                 (unsigned long long)h.stretch_key, (unsigned long long)h.stretch_program,
                 ++h.stretches == kHiddenStretches ? " (the last of these lines for this run)" : "");
        h.stretch_draws = 0, h.stretch_frames = 0, h.stretch_most = 0, h.stretch_stencil = 0, h.stretch_back = 0;
    }
    if (!(mode & 2)) return;
    // (once: the first frame with a followed mesh; and once: the first frame with a draw left out)
    const bool first = !h.said_first && (s.meshes || s.colour_only), first_out = !h.said_out && f.left_out;
    if (first || first_out) {
        h.said_first = true, h.said_out |= f.left_out != 0;
        logf("vk: upscaler: faded: frame %llu: %u meshes with %u depth draws into the scene; %u of them got colour in the frame "
             "(%u colour draws on the scene's depth target, %u on others), %u got none, %u of those hidden in the next frame; "
             "%u more meshes had colour and no depth draw; %u depth draws left out, %u drawn for a query; %u draws of more "
             "meshes than the table holds; one %s: vertex buffer %llx, program %016llx",
             (unsigned long long)f.frame, s.meshes, f.depth_draws, s.coloured, f.scene_colour, f.other_colour, s.bare, s.hidden,
             s.colour_only, f.left_out, f.kept_query, f.over, s.hidden ? "hidden" : "without colour",
             (unsigned long long)(s.one ? s.one->key : 0), (unsigned long long)(s.one ? s.one->program : 0));
    }
    // (meshes the frame before left hidden, and none of their depth draws left out in this one: why not, each answer once)
    if ((mode & 1) && s.inherited && !f.left_out) {
        if (f.kept_query && !h.said_query) {
            h.said_query = true;
            logf("vk: upscaler: faded: frame %llu: %u meshes were hidden, and no depth draw of theirs was left out: %u were "
                 "drawn because the game asks about them with an occlusion query",
                 (unsigned long long)f.frame, s.inherited, f.kept_query);
        } else if (!f.kept_query && !h.said_gone) {
            h.said_gone = true;
            logf("vk: upscaler: faded: frame %llu: %u meshes were hidden, and no depth draw of theirs was left out: none of "
                 "them had a depth draw into the scene in it", (unsigned long long)f.frame, s.inherited);
        }
    }
}

} // namespace nxn1x_ls

extern "C" {

uint64_t ls_actor_key(uint64_t vbuf, uint64_t ibuf, int count, int base_vertex, uint64_t program, int nth) {
    return dlss_actor::key(vbuf, ibuf, count, base_vertex, program, nth);
}

void ls_place_of(const uint8_t *pose, uint32_t nbones, float place[3]) { dlss_actor::place_of(pose, nbones, place); }

void ls_pair_by_place(const float *now_place, const int *now_nth, int nn, const float *then_place, const int *then_nth, int nt,
                      float reach, int *out) {
    std::vector<dlss_actor::Placed> now((size_t)nn), then((size_t)nt);
    for (int i = 0; i < nn; i++) now[i] = {{now_place[3 * i], now_place[3 * i + 1], now_place[3 * i + 2]}, now_nth[i]};
    for (int j = 0; j < nt; j++) then[j] = {{then_place[3 * j], then_place[3 * j + 1], then_place[3 * j + 2]}, then_nth[j]};
    const std::vector<int> pairs = dlss_actor::pair_by_place(now, then, reach);
    for (int i = 0; i < nn; i++) out[i] = pairs[i];
}

// Longshot vk_draw.cpp hidden_depth_draw, from where it builds x (the caller filled d as Longshot does there)
int ls_hidden_depth_draw(uint64_t frame, const ls_hidden_draw *d, int (*is_scene)(uint64_t target)) {
    using namespace nxn1x_ls;
    static const int mode = temporal_hidden_mesh_mode();   // (bit 0: leave out; bit 1: the detailed lines; 0: nothing runs)
    if (!mode) return 0;
    std::lock_guard<std::mutex> lk(hidden_mu);
    // (no mesh followed in this frame or the one before: nothing to look up; always so without an upscaler)
    if (!d->skinned && (!hidden_meshes_one || !hidden_meshes_one->t.active())) return 0;
    if (!hidden_meshes_one) hidden_meshes_one = new HiddenMeshes();   // (kept for the run)
    HiddenMeshes& h = *hidden_meshes_one;
    if (h.t.now.frame != frame) hidden_meshes_log(h, h.t.begin(frame), mode);
    hidden_mesh::Draw x;
    x.key = d->key;
    x.program = d->program;
    x.target = d->target;
    x.skinned = d->skinned != 0;
    x.colour = d->colour != 0;
    x.depth_write = d->depth_write != 0;
    x.stencil = d->stencil != 0;
    x.query = d->query != 0;
    return h.t.draw(x, (mode & 1) != 0, [is_scene](uint64_t target) { return is_scene(target) != 0; }) ? 1 : 0;
}

} // extern "C"
