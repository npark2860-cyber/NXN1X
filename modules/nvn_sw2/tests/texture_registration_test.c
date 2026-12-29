// Switch 2, Windows ARM64. Compile this file instead of hle_nvn.c and
// link the ordinary Vulkan backend. No game, device or shader inputs.
// Only the issue/commit order is simulated. Both the registration table
// and the replay ticket map are the production implementations.
#include "../dm/gfx/nvn/hle_nvn.c"

struct vkimg;
struct vkimg *vk_tex_by_id(int tid, const view_t **view, const tex_t **texture);
unsigned vk_sampled_slots(int base, unsigned lo, unsigned end, uint64_t job, uint16_t *ids, int target);
void vk_tex_drop_pool(const void *pool);
void nvnh_set_title(unsigned long long id);

#define VERIFY(x) do { if (!(x)) { fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); exit(1); } } while (0)
static pool_t storage;
static uint16_t ids[32768];
static unsigned checks;

static uint64_t issue(void) {
    return atomic_fetch_add(&g_api_issued, 1) + 1;
}

static void put_id(int id, uint64_t serial, unsigned level) {
    tex_t t = {.serial=serial, .pool=&storage};
    view_t view = {.set_levels=1, .base_level=level, .nlevels=1};
    t.d.target = NVN_TEXTURE_TARGET_2D;
    mtl_reg_tex(id, &t, &view);
}

static void expect_id(uint64_t job, int id, uint64_t serial, unsigned level) {
    const view_t *view = NULL;
    const tex_t *t = NULL;
    atomic_store(&g_replaying_job, job);
    const int found = vk_tex_by_id(id, &view, &t) != NULL;
    const unsigned count = vk_sampled_slots(0, id, id+1, job, ids, NVN_TEXTURE_TARGET_2D);
    if (found != (serial != 0) || count != (serial != 0) ||
        (serial && (!t || t->serial != serial || !view || view->base_level != level || ids[0] != id))) {
        fprintf(stderr, "FAIL job %llu id %d expected %llu/%u got %llu/%u array count %u\n",
                (unsigned long long)job, id, (unsigned long long)serial, level,
                (unsigned long long)(t ? t->serial : 0), view ? view->base_level : 0, count);
        exit(1);
    }
    // Exercise full-range enumeration as well as single-ID lookup.
    const unsigned n = vk_sampled_slots(0, id, 32768, job, ids, NVN_TEXTURE_TARGET_2D);
    VERIFY((n && ids[0] == id) == (serial != 0));
    atomic_store(&g_replaying_job, 0);
    ++checks;
}

int main(void) {
    nvnh_set_nvn2(1, NULL, NULL, 0);
    nvnh_set_title(getenv("TITLE") ? strtoull(getenv("TITLE"), NULL, 16) : 0);
    put_id(257,40,1);
    const uint64_t first=issue(), second=issue();
    for (unsigned i=0; i<4; ++i) put_id(257,50+i,2);
    expect_id(first,257,40,1);
    expect_id(second,257,40,1);
    put_id(258,60,3);
    expect_id(first,258,0,0);
    const uint64_t third=issue();
    put_id(257,53,4);  // same serial, new view
    const uint64_t fourth=issue();
    mtl_reg_tex(257,NULL,NULL);
    const uint64_t missing=issue();
    put_id(257,90,5);
    put_id(16000,200,7);  // grow the table with outstanding readers
    expect_id(0,257,90,5);
    expect_id(missing,257,0,0);
    expect_id(third,257,53,2);
    expect_id(fourth,257,53,4);
    expect_id(third,258,60,3);
    api_committed(second,0);
    api_committed(fourth,0);
    api_committed(missing,0);
    expect_id(first,257,40,1);
    expect_id(third,257,53,2);
    api_committed(third,0);

    // Keep one event-stalled reader beyond the initial ticket map and
    // retire each of the other readers out of order.
    for (unsigned i=0; i<S46_MAP+32; ++i) {
        const uint64_t reader=issue();
        put_id(257,91+i,i%8);
        expect_id(reader,257,90+i,i ? (i-1)%8 : 5);
        api_committed(reader,0);
        if (!(i%32)) expect_id(first,257,40,1);
    }
    expect_id(first,257,40,1);
    api_committed(first,0);
    VERIFY(atomic_load(&g_api_done)==atomic_load(&g_api_issued));

    // More than three different generations must remain live together.
    // Releasing tickets in non-FIFO order must leave the other versions intact.
    uint64_t pending[16];
    for (unsigned i=0; i<16; ++i) {
        put_id(259,3000+i,i%8);
        pending[i]=issue();
    }
    put_id(259,3100,0);
    for (unsigned n=0; n<16; ++n) {
        const unsigned i=(n*7)%16;
        expect_id(pending[i],259,3000+i,i%8);
        api_committed(pending[i],0);
    }

    // The last user of a copied descriptor may still be paused on an
    // event. Replaying the finalizer after another issue cannot move
    // the visibility cutoff. Check the list on a rewind and advance.
    put_id(260,3200,4);
    const uint64_t before_release=issue(), after_release=issue();
    tex_t token={.serial=3200,.pool=&storage};
    token.d.target=NVN_TEXTURE_TARGET_2D;
    mtl_tex_release_after(&token,before_release);
    VERIFY(!vk_sampled_slots(0,260,32768,after_release,ids,NVN_TEXTURE_TARGET_2D) || ids[0]!=260);
    expect_id(before_release,260,3200,4);
    VERIFY(!vk_sampled_slots(0,260,32768,after_release,ids,NVN_TEXTURE_TARGET_2D) || ids[0]!=260);
    put_id(260,3201,5);
    expect_id(before_release,260,3200,4);
    VERIFY(!vk_sampled_slots(0,260,261,after_release,ids,NVN_TEXTURE_TARGET_2D));
    api_committed(after_release,0);
    api_committed(before_release,0);

    // A finalized pool can never regain validity through address reuse.
    const uint64_t last=issue();
    vk_tex_drop_pool(&storage);
    put_id(257,5000,3);
    expect_id(last,257,0,0);
    expect_id(0,257,5000,3);
    api_committed(last,0);
    vk_tex_drop_pool(&storage);
    expect_id(0,257,0,0);
    printf("PASS %u scalar/array checks: views, unregister, reordering, growth, pool reuse\n",checks);
    return 0;
}
