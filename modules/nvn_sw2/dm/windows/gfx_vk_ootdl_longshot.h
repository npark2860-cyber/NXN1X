// ootdlss actor motion: the C side of gfx_vk_ootdl_longshot.cpp (Longshot's dlss_actor.h and hidden_mesh.h, copied unchanged, GPL-3.0)
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// dlss_actor::key: a draw's name across frames (model, then its n-th draw of the frame in the low byte)
uint64_t ls_actor_key(uint64_t vbuf, uint64_t ibuf, int count, int base_vertex, uint64_t program, int nth);
// dlss_actor::place_of: the origin plus the mean of the bones' translations (pose: origin, 4 bytes of padding, nbones 3 x 4 matrices)
void ls_place_of(const uint8_t *pose, uint32_t nbones, float place[3]);
// dlss_actor::pair_by_place: places as xyz triples; out[i] an index into then, or -1
void ls_pair_by_place(const float *now_place, const int *now_nth, int nn, const float *then_place, const int *then_nth, int nt,
                      float reach, int *out);

// hidden_mesh::Draw as Longshot's hidden_depth_draw fills it
typedef struct {
    uint64_t key;       // vertex stream 0's address; 0: a mesh-shader draw, or one that reads no vertex from stream 0
    uint64_t program;
    uint64_t target;    // its depth target (any number that names it); 0: none
    int skinned;        // a skinned draw into the scene (skin_check)
    int colour;         // it writes colour, into any target
    int depth_write;
    int stencil;        // its stencil test is on
    int query;          // the game asks about it with an occlusion query
} ls_hidden_draw;
// 1: a hidden mesh's depth draw, to be left out. is_scene: whether a depth target is the scene's in this frame
int ls_hidden_depth_draw(uint64_t frame, const ls_hidden_draw *d, int (*is_scene)(uint64_t target));

#ifdef __cplusplus
}
#endif
