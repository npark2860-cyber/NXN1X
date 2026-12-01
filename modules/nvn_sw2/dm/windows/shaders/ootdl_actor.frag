#version 450
// ootdlss actor motion (ootdl_actor.vert): where the redrawn draw is what the scene shows (its depth within pc.tolerance float steps of the scene's), the
// motion from where it is now (the pixel, the jitter taken off) to where it was, in DLSS input pixels as ootdl_prep.comp makes them (then - now, y down).
// From Longshot's gpu/vk/shaders/dlss_actor.frag (refer\Longshot, GPL-3.0); the scene depth texel is found as ootdl_prep.comp finds it (srfit: the DLSS
// input may be larger than the render size).
layout(std430, binding = 0) readonly buffer Data { uint w[]; } data;
layout(binding = 1) uniform sampler2D scene_depth;
layout(push_constant) uniform P {
    uvec2 vertices;
    uvec2 indices;
    uvec2 origins[2];
    uint nbones;
    uint stride;
    uint count;
    uint first;
    uint itype;
    int base_vertex;
    uint pos, sets;
    uint joints[2], weights[2];
    uint formats;
    uint tolerance;
} pc;
layout(location = 0) in vec4 before;
layout(location = 0) out vec2 motion;

void main() {
    const vec2 size = vec2(uintBitsToFloat(data.w[34]), uintBitsToFloat(data.w[35]));
    const vec2 jitter = vec2(uintBitsToFloat(data.w[32]), uintBitsToFloat(data.w[33]));
    const ivec2 g = ivec2(gl_FragCoord.xy);
    const ivec2 rs = textureSize(scene_depth, 0);
    const ivec2 dq = min(((2 * g + 1) * rs) / (2 * ivec2(size)), rs - 1);
    const uint scene = floatBitsToUint(texelFetch(scene_depth, dq, 0).r);
    const uint here = floatBitsToUint(gl_FragCoord.z);
    if (max(scene, here) - min(scene, here) > pc.tolerance || before.w <= 1e-6) discard;
    const vec2 now = vec2(gl_FragCoord.x / size.x * 2.0 - 1.0, 1.0 - gl_FragCoord.y / size.y * 2.0) - jitter;
    const vec2 then = before.xy / before.w;
    const vec2 px = vec2(then.x - now.x, now.y - then.y) * 0.5 * size;
    if (!all(lessThan(abs(px), vec2(16384.0)))) discard;
    motion = px;
}
