// SPDX-FileCopyrightText: Copyright 2026 NXN1X Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout(push_constant) uniform HdrPushConstants {
    vec4 uv_rect; // x0, y0, x1, y1
    float paper_white;
    float peak_nits;
    float knee;
    float mode;
} pc;

layout(location = 0) out vec2 frag_tex_coord;

void main() {
    const float x = float((gl_VertexIndex & 1) << 2);
    const float y = float((gl_VertexIndex & 2) << 1);
    gl_Position = vec4(x - 1.0, y - 1.0, 0.0, 1.0);
    const vec2 t = vec2(x, y) * 0.5;
    frag_tex_coord = mix(pc.uv_rect.xy, pc.uv_rect.zw, t);
}
