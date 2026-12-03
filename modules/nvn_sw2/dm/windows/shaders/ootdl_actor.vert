#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
// ootdlss actor motion (gfx_vk_ootdl_actor.inc): a skinned draw of Ocarina of Time's scene drawn again, each vertex skinned with this frame's bones and
// the frame before's, so the pixels it covers get their own motion instead of the camera's alone.
// From Longshot's gpu/vk/shaders/dlss_actor.vert (refer\Longshot, GPL-3.0). Addresses are uvec2 (low, high) so no 64-bit integers are needed.
// The game skins in model space and adds the object's origin: world = sum(w * B[j] * p) + origin. The cameras (row major, clip = M * position) are
// this frame's view-projection as drawn (jittered) and the frame before's without its jitter.
layout(std430, binding = 0) readonly buffer Data { uint w[]; } data;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };
layout(push_constant) uniform P {
    uvec2 vertices;    // the vertex stream's device address
    uvec2 indices;     // the index buffer's, 4-aligned down; first: the draw's first index from there
    uvec2 origins[2];  // the draw's origin (xyz): this frame's, the frame before's; its bones follow at +16
    uint nbones;
    uint stride;       // in words
    uint count;        // vertices in the stream: an index past them draws nothing
    uint first;
    uint itype;        // 0: 8-bit, 1: 16-bit, 2: 32-bit indices
    int base_vertex;
    uint pos, sets;    // byte offset of the position; joint and weight sets (1 or 2)
    uint joints[2], weights[2];
    uint formats;      // 1: position RGBA16F (else RGB32F); 2 << set: joints RGBA8UI (else RGBA16UI); 8 << set: one influence; 32 << set: two; 128 << set: no weight
    uint tolerance;    // the fragment stage's
} pc;
layout(location = 0) out vec4 before;

uvec2 add(uvec2 a, uint b) { uint carry; const uint lo = uaddCarry(a.x, b, carry); return uvec2(lo, a.y + carry); }
float f(uint i) { return uintBitsToFloat(data.w[i]); }
vec4 f4(uint i) { return vec4(f(i), f(i + 1u), f(i + 2u), f(i + 3u)); }
mat4 camera(uint at) { return transpose(mat4(f4(at), f4(at + 4u), f4(at + 8u), f4(at + 12u))); }   // row major in the buffer
vec4 row(Words m, uint i) { return uintBitsToFloat(uvec4(m.w[i], m.w[i + 1u], m.w[i + 2u], m.w[i + 3u])); }
void skin(Words palette, uvec4 j, vec4 wt, vec4 p, inout vec3 acc) {
    for (int k = 0; k < 4; k++) {
        if (wt[k] <= 0.0 || j[k] >= pc.nbones) continue;
        const uint b = j[k] * 12u;
        acc += wt[k] * vec3(dot(row(palette, b), p), dot(row(palette, b + 4u), p), dot(row(palette, b + 8u), p));
    }
}
uint byte_at(Words vb, uint o) { return (vb.w[o / 4u] >> ((o & 3u) * 8u)) & 0xffu; }
uint short_at(Words vb, uint o) { return (o & 3u) == 3u ? (byte_at(vb, o) | (byte_at(vb, o + 1u) << 8)) : ((vb.w[o / 4u] >> ((o & 3u) * 8u)) & 0xffffu); }
void main() {
    const uint at = pc.first + uint(gl_VertexIndex);
    Words ib = Words(pc.indices);
    uint index;
    if (pc.itype == 2u) index = ib.w[at];
    else if (pc.itype == 1u) index = (ib.w[at >> 1] >> ((at & 1u) * 16u)) & 0xffffu;
    else index = (ib.w[at >> 2] >> ((at & 3u) * 8u)) & 0xffu;
    const int vi = pc.base_vertex + int(index);
    if (vi < 0 || uint(vi) >= pc.count) { gl_Position = vec4(0.0, 0.0, 0.0, -1.0); before = vec4(0.0); return; }   // outside the stream: its triangle dropped
    Words vb = Words(add(pc.vertices, uint(vi) * pc.stride * 4u));
    const uint q = pc.pos / 4u;
    const vec4 p = (pc.formats & 1u) != 0u ? vec4(unpackHalf2x16(vb.w[q]), unpackHalf2x16(vb.w[q + 1u]).x, 1.0)
                                           : vec4(uintBitsToFloat(vb.w[q]), uintBitsToFloat(vb.w[q + 1u]), uintBitsToFloat(vb.w[q + 2u]), 1.0);
    vec3 now = vec3(0.0), then = vec3(0.0);
    float set0_weight = 0.0;
    for (uint s = 0u; s < pc.sets; s++) {
        const uint n = (pc.formats & (8u << s)) != 0u ? 1u : (pc.formats & (32u << s)) != 0u ? 2u : 4u;
        const bool byte_joints = (pc.formats & (2u << s)) != 0u, no_weight = (pc.formats & (128u << s)) != 0u;
        uvec4 j = uvec4(0u);
        vec4 wt = vec4(0.0);
        for (uint k = 0u; k < n; k++) {
            j[k] = byte_joints ? byte_at(vb, pc.joints[s] + k) : short_at(vb, pc.joints[s] + 2u * k);
            wt[k] = no_weight ? 1.0 : float(byte_at(vb, pc.weights[s] + k)) / 255.0;
        }
        // (Longshot 12-03: Link's sheath, arms and legs) four RGBA8 weights whose first three already weigh 1: the fourth is not a
        // weight (OoT's skinned meshes keep 255 there), so its bone is left out. Counted, every such vertex was skinned twice over
        // and drawn far off, away from its pixels: they kept the camera's motion. (The three bytes sum to 1 within rounding,
        // 252/255 and up, so a 255 there with any weight before it is the marker.)
        if (n == 4u && !no_weight && wt.w >= 1.0 && wt.x + wt.y + wt.z > 0.0) wt.w = 0.0;
        // (and a second set that would bring the weight to 2 is not more influences: OoT's 225-bone meshes have two RGBA8 sets
        // that each weigh 1; counted both, they were skinned twice over too. A real fifth bone brings it to 1)
        const float here = wt.x + wt.y + wt.z + wt.w;
        if (s == 0u) set0_weight = here;
        else if (set0_weight + here > 1.5) continue;
        skin(Words(add(pc.origins[0], 16u)), j, wt, p, now);
        skin(Words(add(pc.origins[1], 16u)), j, wt, p, then);
    }
    const vec3 o0 = row(Words(pc.origins[0]), 0u).xyz, o1 = row(Words(pc.origins[1]), 0u).xyz;
    const vec4 clip = camera(0u) * vec4(now + o0, 1.0);
    before = camera(16u) * vec4(then + o1, 1.0);
    gl_Position = vec4(clip.x, -clip.y, (clip.z + clip.w) * 0.5, clip.w);   // the game's clip space (y up, depth -1..1) to Vulkan's (y down, 0..1)
}
