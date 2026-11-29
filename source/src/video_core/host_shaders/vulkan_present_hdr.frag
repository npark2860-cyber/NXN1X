// SPDX-FileCopyrightText: Copyright 2026 NXN1X Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout(location = 0) in vec2 frag_tex_coord;
layout(location = 0) out vec4 out_color;

layout(binding = 0) uniform sampler2D color_texture;

layout(push_constant) uniform HdrPushConstants {
    vec4 uv_rect;      // x0, y0, x1, y1
    float paper_white; // SDR reference white in nits (80..400, default 200)
    float peak_nits;   // HDR peak brightness in nits (400..4000, default 1000)
    float knee;        // Highlight expansion knee in linear light (default 0.5)
    float mode;        // 0.0 = RTX HDR / SDR-to-HDR10 expansion, 1.0 = Native PQ passthrough
} pc;

const float PQ_M1 = 0.1593017578125;
const float PQ_M2 = 78.84375;
const float PQ_C1 = 0.8359375;
const float PQ_C2 = 18.8515625;
const float PQ_C3 = 18.6875;
const vec3 Y2020 = vec3(0.2627, 0.6780, 0.0593);

vec3 srgb_to_linear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 pq_encode(vec3 nits) {
    const vec3 l = pow(clamp(nits / 10000.0, 0.0, 1.0), vec3(PQ_M1));
    return pow((PQ_C1 + PQ_C2 * l) / (1.0 + PQ_C3 * l), vec3(PQ_M2));
}

// Triangular Interleaved Gradient Noise dither (±0.5 LSB at 10-bit) to prevent PQ banding.
float triangular_dither_10bit(vec2 pixel) {
    const float u1 = fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
    const float u2 = fract(52.9829189 * fract(dot(pixel + vec2(17.0, 31.0), vec2(0.06711056, 0.00583715))));
    return (u1 + u2 - 1.0) / 1023.0;
}

void main() {
    const vec3 c = texture(color_texture, frag_tex_coord).rgb;
    if (pc.mode >= 0.5) {
        out_color = vec4(clamp(c, 0.0, 1.0), 1.0);
        return;
    }

    const vec3 lin = srgb_to_linear(clamp(c, 0.0, 1.0));
    const float white = max(pc.paper_white, 80.0);
    const float peak = max(pc.peak_nits, white);

    // Smooth RTX HDR / inverse-tonemapped highlight expansion above knee up to peak_nits.
    const float y = dot(lin, vec3(0.2126, 0.7152, 0.0722));
    const float over = clamp((y - pc.knee) / max(1.0 - pc.knee, 1e-3), 0.0, 1.0);
    const float gain = 1.0 + (peak / white - 1.0) * over * over;

    // ITU-R BT.2087 Rec.709 -> Rec.2020 gamut conversion.
    const mat3 to2020 = mat3(
        0.6274, 0.0691, 0.0164,
        0.3293, 0.9195, 0.0880,
        0.0433, 0.0114, 0.8956
    );
    vec3 nits = max(to2020 * lin, vec3(0.0)) * (white * gain);

    // Hue-preserving peak limiter.
    const float yn = dot(nits, Y2020);
    if (yn > peak) {
        nits *= peak / yn;
    }

    const vec3 encoded = pq_encode(nits) + vec3(triangular_dither_10bit(gl_FragCoord.xy));
    out_color = vec4(clamp(encoded, 0.0, 1.0), 1.0);
}
