#pragma once
#include <float.h>
#include "gfx_vk_fg_math.h"

// A native upscaler can supply depth and velocity without a separate view or
// projection. Both world-to-clip matrices in a temporal draw can carry the
// CURRENT sample offset. Streamline needs a pinhole projection plus pixels.
typedef struct {
    fg_matrix view, projection;
    float shift[2];
} fg_native_camera;

typedef struct {
    fg_native_camera c[2];
} fg_native_pair;

static double fg_native_dot(const float *a, const float *b) {
    return (double)a[0]*b[0] + (double)a[4]*b[4] + (double)a[8]*b[8];
}

static int fg_native_decode_samples(const float *m, unsigned w, unsigned h, unsigned samples,
                                    fg_native_camera *out) {
    const double ww = fg_native_dot(m+3, m+3);
    if (!(fabs(ww - 1.) < 32*FLT_EPSILON) || !w || !h) return 0;
    // Row vectors. W is the unit camera forward axis. Removing the component
    // parallel to W from X,Y must also remove it from their translation.
    const double x = fg_native_dot(m, m+3)/ww, y = fg_native_dot(m+1, m+3)/ww;
    if (!(fabs(x)*w <= samples + .001 && fabs(y)*h <= samples + .001)) return 0;
    const double a = fg_native_dot(m+2, m+3)/ww, b = m[14] - a*m[15];
    if (!isfinite(a) || !isfinite(b) || a == 0 || a == 1 || !b) return 0;
    const double z0 = -b/a, z1 = b/(1.-a);
    if (!(z0 > 0 && z1 > 0 && z0 <= FLT_MAX && z1 <= FLT_MAX)) return 0;
    for (int i = 0; i < 12; i += 4)
        if (!(fabs(m[i+2] - a*m[i+3]) <= 32*FLT_EPSILON*fabs(a))) return 0;
    const double sx = sqrt(fg_native_dot(m,m)-x*x*ww), sy = sqrt(fg_native_dot(m+1,m+1)-y*y*ww);
    if (!(sx >= .1 && sy >= .1 && fabs(sy/sx - (double)w/h) < .01*w/h)) return 0;
    fg_matrix v = {0}, p = {0};
    for (int i = 0; i < 16; i += 4) {
        v.v[i] = (float)((m[i] - x*m[i+3])/sx);
        v.v[i+1] = (float)((m[i+1] - y*m[i+3])/sy);
        v.v[i+2] = m[i+3];
    }
    v.v[15] = 1;
    if (!fg_rigid(&v)) return 0;
    const float hand = (v.v[0]*v.v[5]-v.v[1]*v.v[4])*v.v[10] +
                       (v.v[4]*v.v[9]-v.v[5]*v.v[8])*v.v[2] +
                       (v.v[8]*v.v[1]-v.v[9]*v.v[0])*v.v[6] < 0 ? -1.f : 1.f;
    for (int i = 2; i < 16; i += 4) v.v[i] *= hand;
    p.v[0] = (float)sx;
    p.v[5] = (float)sy;
    p.v[10] = (float)(a*hand);
    p.v[11] = hand;
    p.v[14] = (float)b;
    if (!fg_projection(&p) || !p.v[10] || p.v[10] == hand) return 0;
    *out = (fg_native_camera){v, p, {(float)(x*w*.5), (float)(-y*h*.5)}};
    return 1;
}

static int fg_native_decode(const float *m, unsigned w, unsigned h, fg_native_camera *out) {
    return fg_native_decode_samples(m, w, h, 1, out);
}

// Translated-world rendering also supplies a world-space clip transform with
// the same basis. Require both transforms and an adjacent unjittered lens or inverse projection.
static int fg_native_translated(const float *data, unsigned count, fg_native_camera *out) {
    for (unsigned i = 0; i + 32 <= count; i += 4) {
        if (data[i+11] != 1 || data[i+10] != 0 || data[i+14] <= 0 ||
            !(fabsf(data[i+8])+fabsf(data[i+9]) > 0)) continue;
        fg_matrix p = fg_matrix_at(data, i);
        const float x = p.v[8], y = p.v[9];
        p.v[8] = p.v[9] = 0;
        if (!fg_projection(&p) || !(p.v[0] > 0 && p.v[5] > 0)) continue;
        const fg_matrix adjacent = fg_matrix_at(data, i+16);
        if (!fg_matrix_match(p, adjacent)) {
            // Some view blocks pair the jittered projection with its inverse.
            const fg_matrix lens = fg_matrix_at(data, i);
            const fg_matrix identity = {{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
            if (!fg_matrix_match(fg_product(lens, adjacent), identity) ||
                !fg_matrix_match(fg_product(adjacent, lens), identity)) continue;
        }
        for (unsigned j = 0; j + 16 <= count; j += 4) {
            const float *m = data+j;
            if (m[14] != p.v[14] || !(m[12] || m[13] || m[15])) continue;
            fg_matrix v = {0};
            for (int k = 0; k < 16; k += 4) {
                v.v[k] = (float)((m[k] - (double)x*m[k+3]) / p.v[0]);
                v.v[k+1] = (float)((m[k+1] - (double)y*m[k+3]) / p.v[5]);
                v.v[k+2] = m[k+3];
            }
            v.v[15] = 1;
            if (!fg_rigid(&v)) continue;
            fg_matrix r = v;
            r.v[12] = r.v[13] = r.v[14] = 0;
            const fg_matrix inv = fg_inverse_rigid(r);
            for (unsigned k = 0; k + 32 <= count; k += 4) {
                if (!fg_matrix_match(r, fg_matrix_at(data,k)) ||
                    !fg_matrix_match(inv, fg_matrix_at(data,k+16))) continue;
                const fg_matrix lens = fg_matrix_at(data,i);
                if (!fg_matrix_match(fg_product(v,lens), fg_matrix_at(data,j))) continue;
                // Streamline needs finite near/far values. Keep -near / p[10]
                // finite even for near > 1, with a normal coefficient that
                // survives flush-to-zero. Only the SDK copy is adjusted.
                p.v[10] = -FLT_MIN * fmaxf(1.f, p.v[14]);
                *out = (fg_native_camera){v,p,{x,y}};
                return 1;
            }
        }
    }
    return 0;
}

static int fg_native_same(const fg_native_camera *a, const fg_native_camera *b) {
    // Subtracting subpixel offsets from a large world translation costs a few ulps.
    const float *u = a->view.v, *v = b->view.v;
    const float scale = 1.f + fabsf(u[12]) + fabsf(u[13]) + fabsf(u[14]);
    for (int i = 0; i < 15; ++i)
        if (fabsf(u[i]-v[i]) > 8*FLT_EPSILON*(i < 12 ? 1.f : scale)) return 0;
    // Near and far can be encoded in very small reversed-Z coefficients.
    for (int i = 10; i <= 14; i += 4)
        if (fabsf(a->projection.v[i]-b->projection.v[i]) > 32*FLT_EPSILON*fabsf(a->projection.v[i])) return 0;
    return fg_matrix_match(a->projection, b->projection);
}

static int fg_native_find(const float *data, unsigned count, unsigned w, unsigned h, fg_native_pair *pair) {
    unsigned found = 0;
    for (unsigned i = 0; i + 16 <= count; i += 4) {
        fg_native_camera c;
        if (!fg_native_decode(data+i, w, h, &c)) continue;
        if (found && (fabsf(c.shift[0]-pair->c[0].shift[0]) > 4*FLT_EPSILON*w ||
                      fabsf(c.shift[1]-pair->c[0].shift[1]) > 4*FLT_EPSILON*h)) continue;
        if (found == 2) return 0;
        pair->c[found++] = c;
        i += 12;
    }
    return found == 2;
}

// Recognize a second centered Halton(2,3) sample multiplied into an already
// jittered projection. Never divide by a sample (either axis may be zero),
// derive a phase from a frame counter, or manufacture the replacement offset.
static float fg_native_radical(unsigned n, unsigned base) {
    float value = 0, weight = 1.f;
    for (; n; n /= base) {
        weight /= base;
        value += weight*(n % base);
    }
    return value - .5f;
}

// The projection can use the guest sample alone or add a second Halton
// offset in output pixels with Y inverted. Require the same clip transform
// in independent draw buffers before testing the sample coordinates.
typedef struct {
    fg_native_camera camera;
    unsigned long long address;
    int confirmed, conflict;
} fg_native_shared_clip;

static void fg_native_observe_clip(fg_native_shared_clip *clip, const float *data,
                                   unsigned long long address, unsigned w, unsigned h) {
    fg_native_camera c;
    if (clip->conflict || !address || !fg_native_decode_samples(data, w, h, 2, &c)) return;
    if (!clip->address) {
        clip->camera = c;
        clip->address = address;
    } else if (!fg_native_same(&clip->camera, &c) ||
               !fg_close(clip->camera.shift[0], c.shift[0]) ||
               !fg_close(clip->camera.shift[1], c.shift[1])) {
        clip->conflict = 1;
    } else if (address != clip->address) {
        clip->confirmed = 1;
    }
}

typedef enum {
    FG_NATIVE_NO_MATCH,
    FG_NATIVE_REQUEST_JITTER,
    FG_NATIVE_DUAL_JITTER,
} fg_native_match;

static fg_native_match fg_native_combined(const fg_native_shared_clip *clip, const float jitter[2],
                                          unsigned w, unsigned h, unsigned ow, unsigned oh) {
    if (!clip->confirmed || clip->conflict || !w || !h || !ow || !oh) return FG_NATIVE_NO_MATCH;
    const float eps = 2*FLT_EPSILON*((float)w+h);
    const float dx = clip->camera.shift[0] - jitter[0];
    const float dy = jitter[1] - clip->camera.shift[1];
    const int single = fabsf(dx) <= eps && fabsf(dy) <= eps;
    int guest = 0, extra = single;
    for (unsigned n = 1; n <= 256; ++n) {
        const float x = fg_native_radical(n, 2), y = fg_native_radical(n, 3);
        if (fabsf(x-jitter[0]) <= eps && fabsf(y-jitter[1]) <= eps) guest = 1;
        if (fabsf(x*w/ow-dx) <= eps && fabsf(y*h/oh-dy) <= eps) extra = 1;
        if (guest && extra) return single ? FG_NATIVE_REQUEST_JITTER : FG_NATIVE_DUAL_JITTER;
    }
    return FG_NATIVE_NO_MATCH;
}

static int fg_native_product(const float raw[2], const float shift[2], float eps) {
    if (!isfinite(raw[0]) || !isfinite(raw[1]) || (!raw[0] && !raw[1])) return 0;
    int sample = 0, product = 0;
    // Bounded validation only. Longer or unrecognized patterns retain guest data.
    for (unsigned n = 1; n <= 256; ++n) {
        const float x = fg_native_radical(n, 2), y = fg_native_radical(n, 3);
        if (fabsf(x-shift[0]) <= eps && fabsf(y-shift[1]) <= eps) sample = 1;
        if (fabsf(x*shift[0]-raw[0]) <= eps && fabsf(y*shift[1]-raw[1]) <= eps) product = 1;
        if (sample && product) return 1;
    }
    return 0;
}

typedef struct {
    fg_native_pair last;
    unsigned count;
} fg_native_history;

static int fg_native_resolve(fg_native_history *history, const fg_native_pair *pair,
                             unsigned w, unsigned h, float jitter[2], fg_native_camera *out) {
    // Identify the previous matrix by continuity, regardless of buffer order.
    int a = 0, b = 0;
    for (unsigned i = 0; i < history->count; ++i) {
        a |= fg_native_same(&history->last.c[i], &pair->c[0]);
        b |= fg_native_same(&history->last.c[i], &pair->c[1]);
    }
    const fg_native_camera *now = &pair->c[a ? 1 : 0];
    const float eps = 2*FLT_EPSILON*((float)w+h);
    const int match = fabsf(now->shift[0]-jitter[0]) <= eps && fabsf(now->shift[1]-jitter[1]) <= eps;
    if (!match && !fg_native_product(jitter, now->shift, eps)) {
        history->count = 0;
        return 0;
    }
    if ((!a && !b) || (a && b && !fg_native_same(&pair->c[0], &pair->c[1]))) {
        history->last = *pair;
        history->count = 2;
        return 0;
    }
    history->last.c[0] = *out = *now;
    history->count = 1;
    if (!match) memcpy(jitter, now->shift, sizeof now->shift);
    return 1;
}

// Three float4 columns of view, the jittered lens, their product, and
// three columns of inverse view. Check the product before removing jitter.
static int fg_native_affine(const float *d, unsigned count, unsigned w, unsigned h,
                            fg_native_camera *out) {
    if (count < 56 || !w || !h || fabsf(d[26]) != 1 || d[27] != 0) return 0;
    const fg_matrix view = fg_decode(d, 0, 1, 1), world = fg_decode(d, 44, 1, 1);
    fg_matrix p = fg_decode(d, 12, 1, 0);
    const float x = p.v[8]/p.v[11], y = p.v[9]/p.v[11];
    if (!(p.v[0] > 0 && p.v[5] > 0 && fabsf(x)*w <= 1.001f && fabsf(y)*h <= 1.001f) ||
        !fg_close(p.v[5]/p.v[0], (float)w/h) ||
        !fg_rigid(&view) || !fg_rigid(&world) ||
        !fg_matrix_match(fg_inverse_rigid(view), world) ||
        !fg_matrix_match(fg_product(view, p), fg_decode(d, 28, 1, 0))) return 0;
    p.v[8] = p.v[9] = 0;
    if (!fg_projection(&p) || !p.v[10] || p.v[10] == p.v[11]) return 0;
    const float z0 = -p.v[14]/p.v[10], z1 = p.v[14]/(p.v[11]-p.v[10]);
    if (!(z0*p.v[11] > 0 && z1*p.v[11] > 0 && isfinite(z0) && isfinite(z1))) return 0;
    *out = (fg_native_camera){view,p,{x,y}};
    return 1;
}

// A compact lens follows two affine transforms stored as float4 columns.
// Require both inverse and clip redundancy before considering a camera.
static int fg_native_packed(const float *d, unsigned count, unsigned w, unsigned h,
                            fg_native_camera *out) {
    if (count < 96 || !w || !h || d[92] != (float)w || d[93] != (float)h ||
        !fg_close(d[94]*w, 1) || !fg_close(d[95]*h, 1) ||
        !(d[40] > 0 && d[41] > 0) || fabsf(d[45]) != 1 || d[47] != 0 ||
        !fg_close(d[41]/d[40], (float)w/h)) return 0;
    const fg_matrix view = fg_decode(d, 16, 1, 1), world = fg_decode(d, 28, 1, 1);
    if (!fg_rigid(&view) || !fg_rigid(&world) ||
        !fg_matrix_match(fg_inverse_rigid(view), world)) return 0;
    fg_matrix p = {{d[40],0,0,0, 0,d[41],0,0, d[42],d[43],d[44],d[45], 0,0,d[46],0}};
    const float x = d[42]/d[45], y = d[43]/d[45];
    if (!(fabsf(x)*w <= 1.001f && fabsf(y)*h <= 1.001f) ||
        !fg_matrix_match(fg_product(view, p), fg_matrix_at(d, 0))) return 0;
    p.v[8] = p.v[9] = 0;
    if (!fg_projection(&p) || !d[44] || d[44] == d[45]) return 0;
    const float z0 = -d[46]/d[44], z1 = d[46]/(d[45]-d[44]);
    if (!(z0*d[45] > 0 && z1*d[45] > 0 && isfinite(z0) && isfinite(z1))) return 0;
    *out = (fg_native_camera){view,p,{x,y}};
    return 1;
}
