#include "../gfx_vk_fg_native.h"
#include <assert.h>
#include <stdio.h>

static fg_matrix vp(float tx, float jx, float jy, float hand) {
    fg_matrix view = {{.8f,0,.6f,0, 0,1,0,0, -.6f,0,.8f,0, tx,-4000,30000,1}};
    fg_matrix p = {{1,0,0,0, 0,1.6f,0,0, hand*jx/640,-hand*jy/400,-hand*1.e-6f,hand, 0,0,.1f,0}};
    return fg_product(view,p);
}

static fg_native_pair pair(float a, float b, float x, float y) {
    float data[64] = {0};
    fg_matrix m = vp(a,x,y,-1), n = vp(b,x,y,-1);
    memcpy(data+4,m.v,sizeof m);
    memcpy(data+44,n.v,sizeof n);
    fg_native_pair found;
    assert(!fg_native_find(data,59,1280,800,&found));
    assert(fg_native_find(data,64,1280,800,&found));
    return found;
}

static void translated_world(void) {
    const fg_matrix view = {{.8f,0,.6f,0, 0,1,0,0, -.6f,0,.8f,0, 5000,-4000,30000,1}};
    fg_matrix lens = {{1,0,0,0, 0,1.6f,0,0, .25f/640,.125f/400,0,1, 0,0,10,0}};
    fg_matrix rotation = view;
    rotation.v[12] = rotation.v[13] = rotation.v[14] = 0;
    float data[80];
    const fg_matrix clip = fg_product(view, lens), inverse = fg_inverse_rigid(rotation);
    memcpy(data, clip.v, sizeof clip);
    memcpy(data+16, rotation.v, sizeof rotation);
    memcpy(data+32, inverse.v, sizeof inverse);
    memcpy(data+48, lens.v, sizeof lens);
    lens.v[8] = lens.v[9] = 0;
    memcpy(data+64, lens.v, sizeof lens);
    fg_native_camera c;
    assert(!fg_native_translated(data, 79, &c));
    assert(fg_native_translated(data, 80, &c));
    assert(fg_matrix_match(view, c.view));
    assert(c.projection.v[8] == 0 && c.projection.v[9] == 0);
    assert(c.projection.v[10] < 0 && isfinite(-10.f / c.projection.v[10]));
    assert(fg_close(c.shift[0]*640, .25f) && fg_close(-c.shift[1]*400, -.125f));
    // Inverse lens layout, with the jitter still present in the projection.
    fg_matrix inv = {{1,0,0,0, 0,1/1.6f,0,0, 0,0,0,.1f,
                      -data[56],-data[57]/1.6f,1,0}};
    memcpy(data+64, inv.v, sizeof inv);
    assert(fg_native_translated(data, 80, &c));
    assert(fg_matrix_match(view, c.view));
    assert(fg_close(c.shift[0]*640, .25f) && fg_close(-c.shift[1]*400, -.125f));
    assert(!fg_native_translated(data, 79, &c));
    data[79] = NAN;
    assert(!fg_native_translated(data, 80, &c));
    data[79] = 0;
    data[76] = 0;
    assert(!fg_native_translated(data, 80, &c));
    memcpy(data+64, lens.v, sizeof lens);
    data[32] = NAN;
    assert(!fg_native_translated(data, 80, &c));
    data[32] = inverse.v[0];
    data[64] += .01f;
    assert(!fg_native_translated(data, 80, &c));
    data[64] = lens.v[0];
    data[12] = data[13] = data[15] = 0;
    assert(!fg_native_translated(data, 80, &c));
}

static void test_packed_camera(void) {
    const float jx = -.1875f, jy = -.12963f;
    const unsigned w = 960, h = 540;
    fg_matrix v = {{.8f,0,.6f,0, 0,1,0,0, -.6f,0,.8f,0, -102,27,233,1}};
    fg_matrix world = fg_inverse_rigid(v);
    fg_matrix p = {{.9f,0,0,0, 0,1.6f,0,0, -2*jx/w,2*jy/h,.0001f,-1, 0,0,.10001f,0}};
    float data[96] = {0};
    fg_matrix clip = fg_product(v,p);
    memcpy(data,clip.v,sizeof clip);
    for (unsigned i = 0; i < 12; ++i) {
        data[16+i] = v.v[4*(i%4)+i/4];
        data[28+i] = world.v[4*(i%4)+i/4];
    }
    data[40] = p.v[0]; data[41] = p.v[5];
    memcpy(data+42, p.v+8, 4*sizeof(float));
    data[46] = p.v[14];
    data[92] = w; data[93] = h; data[94] = 1.f/w; data[95] = 1.f/h;
    fg_native_camera c;
    assert(fg_native_packed(data,96,w,h,&c));
    assert(fg_matrix_match(c.view,v));
    assert(fg_close(c.shift[0]*w*.5f,jx) && fg_close(-c.shift[1]*h*.5f,jy));
    assert(!c.projection.v[8] && !c.projection.v[9] && c.projection.v[11] == -1);
    assert(!fg_native_packed(data,95,w,h,&c));
    assert(!fg_native_packed(data,96,2*w,2*h,&c));
    const int bad[] = {0,12,16,28,31,40,43,45,46,47,94};
    for (unsigned i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        float saved = data[bad[i]];
        data[bad[i]] = saved + .5f;
        assert(!fg_native_packed(data,96,w,h,&c));
        data[bad[i]] = NAN;
        assert(!fg_native_packed(data,96,w,h,&c));
        data[bad[i]] = saved;
    }
}


int main(void) {
    test_packed_camera();
    translated_world();
    fg_native_camera camera;
    for (int hand = -1; hand <= 1; hand += 2) {
        fg_matrix m = vp(5000,.25f,-.125f,(float)hand);
        assert(fg_native_decode(m.v,1280,800,&camera));
        assert(fabsf(camera.shift[0]-.25f) < .0001f);
        assert(fabsf(camera.shift[1]+.125f) < .0001f);
        assert(camera.projection.v[11] == hand);
        assert(fabsf(camera.view.v[12]-5000) < .01f);
        assert(fg_projection(&camera.projection) && fg_rigid(&camera.view));
        assert(!fg_native_decode(m.v,1280,720,&camera));
        m.v[2] += .001f;
        assert(!fg_native_decode(m.v,1280,800,&camera));
        m = vp(0,1,0,hand);
        assert(!fg_native_decode(m.v,1280,800,&camera));
        m = vp(0,0,0,hand);
        m.v[12] = NAN;
        assert(!fg_native_decode(m.v,1280,800,&camera));
    }

    fg_native_history h = {0};
    fg_native_pair first = pair(1000,1000,0,-1.f/6);
    float warm[2] = {0,-1.f/6};
    assert(!fg_native_resolve(&h,&first,1280,800,warm,&camera));
    // Two centered samples multiplied at the call site. Losing one axis to
    // zero must not lose the projected sample or cause division by zero.
    fg_native_pair next = pair(1001,1000,-.25f,1.f/6);
    float raw[2] = {0,-1.f/36};
    assert(fg_native_resolve(&h,&next,1280,800,raw,&camera));
    assert(fabsf(raw[0]+.25f) < .0001f && fabsf(raw[1]-1.f/6) < .0001f);
    assert(fabsf(camera.view.v[12]-1001) < .01f);
    // Opposite buffer order and correct, non-Halton input.
    fg_native_pair reverse = pair(1001,1002,.181f,-.212f);
    float normal[2] = {.181f,-.212f};
    assert(fg_native_resolve(&h,&reverse,1280,800,normal,&camera));
    assert(normal[0] == .181f && normal[1] == -.212f);
    assert(fabsf(camera.view.v[12]-1002) < .01f);
    // Discontinuity and unrelated input must not reuse an old camera.
    fg_native_pair cut = pair(9,10,.181f,-.212f);
    assert(!fg_native_resolve(&h,&cut,1280,800,normal,&camera));
    float other[2] = {.1f,.2f};
    assert(!fg_native_resolve(&h,&cut,1280,800,other,&camera));
    assert(h.count == 0 && other[0] == .1f && other[1] == .2f);
    puts("native VP, jitter, history and rejection tests passed");
    return 0;
}
