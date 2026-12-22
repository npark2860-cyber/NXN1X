// dlssmap recorder of the Switch 1 module (NXN1X_DLSSMAP=1, default off, log only). It writes down what a frame is made of so that
// tools/dlssmap.py can work out where DLSS fits. Nothing here writes guest memory or changes what is drawn. The file format is in
// docs/DLSSMAP.md (schema 2). The Switch 2 module has its own recorder file: the two share the format and nothing else.
#if defined(DM_NXN1X)
#include <stdarg.h>

enum {
    DLM_OFF = 0,
    DLM_TRACK = 1,     // one line per present
    DLM_CAPTURE = 2,   // every event of the frame, recorded on the replay thread
};
enum {
    DLM_SCHEMA = 2,
    DLM_RING_BYTES = 128 << 20,
    DLM_MSG_MAX = 1 << 20,
    DLM_OUT_BYTES = 2 << 20,
    DLM_CUR_BYTES = 256 << 10,
    DLM_VER_BITS = 17,
    DLM_VER_PROBE = 48,
    DLM_GRID_X = 16,
    DLM_GRID_Y = 9,
    DLM_STAGE_BYTES = 24 << 20,
    DLM_STAGE_SAMPLES = 8192,   // a frame of several hundred passes asks for a few thousand samples
    DLM_PENDING_MAX = 8,
    DLM_BLOB_MAX = 65536,
    DLM_BLOB_SLOTS = 1 << 16,
    DLM_FRAME_BLOB_BUDGET = 96 << 20,
    DLM_SET_BYTE_BUDGET = 768 << 20,
    DLM_SETS_MANUAL = 4,
    DLM_SETS_AUTO = 4,
    DLM_IR_MAX = 4096,
    DLM_IR_PER_PRESENT = 8,
    DLM_PIPE_SLOTS = 4096,
    DLM_TEXMEMO_SLOTS = 4096,
    DLM_SAMPLED_SLOTS = 1024,
    DLM_PASS_SHADERS = 16,
    DLM_PASS_READS = 48,
    DLM_CAM_BLOCKS = 6,
    DLM_CAM_WORDS = 256,
    DLM_ARRAY_ELEMS = 16,
    DLM_STILL_FRAMES = 32,
    DLM_MOVE_FRAMES = 8,
    DLM_ROTATE_READY_MS = 4000,   // after a cue the player needs time to start the motion: a capture waits this long, then for a moving camera
    DLM_ROTATE_LATEST_MS = 8000,
    DLM_WALK_READY_MS = 5000,
    DLM_WALK_LATEST_MS = 9000,
    DLM_OBJECT_READY_MS = 3000,
    DLM_OBJECT_WAIT_MS = 5000,
    DLM_AUTO_FRAMES = 4,
    DLM_AUTO_STABLE = 45,
    DLM_AUTO_GAP = 600,
    DLM_HEALTH_EVERY = 600,
    DLM_SKIP_REASONS = 12,
};
enum dlm_phase {
    DLM_P_TRACK,
    DLM_P_GUARD,         // workers already refused; the lists planned before the trigger run out
    DLM_P_STILL,
    DLM_P_WAIT_ROTATE,
    DLM_P_ROTATE,
    DLM_P_WAIT_WALK,
    DLM_P_WALK,
    DLM_P_WAIT_OBJECT,
    DLM_P_OBJECT,
    DLM_P_AUTO,
    DLM_P_DRAIN,         // sample readbacks and shader listings still owed
    DLM_P_COUNT,
};
static const char *const dlm_phase_name[DLM_P_COUNT] = {
    "track", "guard", "still", "wait_rotate", "rotate", "wait_walk", "walk", "wait_object", "object", "auto", "drain",
};
enum { DLM_STREAM_LINES, DLM_STREAM_BLOBS, DLM_STREAM_SAMPLES, DLM_STREAMS };

int g_vk_dlm;          // DLM_OFF / DLM_TRACK / DLM_CAPTURE: what the hooks do for the frame being replayed
int g_vk_dlm_serial;   // 1: segments stay on the replay thread (seg_worker_refuse), so events are seen in stream order

typedef struct {
    char *p;
    size_t n, cap;
    int bad;   // an append did not fit: the record is dropped and counted
} dlm_buf;
typedef struct {
    uint64_t id;      // vkimg residency_id, 0 empty
    uint32_t ver;     // writes noted since the recorder first saw the image
    uint32_t set;     // the capture set its resource line was last written for
    uint64_t touch;   // present of its last use here (a crowded table reuses the oldest)
    uint8_t gpu;      // a GPU write was noted (not only uploads)
} dlm_ver_t;
typedef struct {
    uint64_t hash;
    uint64_t off;
    uint32_t bytes;
} dlm_blob_t;
typedef struct {
    uint64_t seq, frame, image;
    uint32_t ver, off, bytes, w, h, fmt;
    uint16_t gx, gy, level, layer;
    uint8_t texel, depth, scaled, slot;
    char at[12];
} dlm_smp_t;
typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint64_t fence;
    uint32_t used, count;
    dlm_smp_t smp[DLM_STAGE_SAMPLES];
} dlm_stage_t;
typedef struct {
    uint64_t vs;
    int reg;
    uint32_t words, seen_frames;
    uint64_t frame;
    uint32_t ref[DLM_CAM_WORDS], last[DLM_CAM_WORDS];
    uint8_t vary[DLM_CAM_WORDS];   // words that change while the player stands still (jitter, timers)
} dlm_cam_t;
typedef struct {
    uint64_t sig[4];
    uint32_t passes, draws, worker_passes, msaa_passes;
    uint32_t scene_w, scene_h, scene_scale;
    float vp[4];
    int has_vp;
    uint32_t dlss_evals, dlss_resets;
    int32_t dlss_in[2], dlss_out[2];
    float dlss_jitter[2];
    uint32_t present_w, present_h;
} dlm_track_t;
typedef struct {
    uint64_t lines, dropped_records, ring_overflow, ring_overflow_bytes, worker_hooks, foreign_writes, ver_evicted;
    uint64_t blobs, blob_bytes, blob_dedup, blob_budget, uniform_unread;
    uint64_t samples_asked, samples_done, samples_failed, sample_skip[DLM_SKIP_REASONS];
    uint64_t ir_asked, ir_done, ir_failed, ir_overflow, pipe_overflow;
    uint64_t capture_frames, detail_frames, track_frames;
} dlm_health_t;

static struct {
    int init;                       // 0 unread, 1 on, -1 off or failed
    char dir[768], trigger[1024];
    uint64_t t0;
    pthread_t owner;                // the thread that presents: the only one that writes records
    // writer
    pthread_mutex_t ring_mu;
    pthread_cond_t ring_cv;
    pthread_t writer;
    uint8_t *ring;
    uint64_t head, tail;
    uint64_t stream_bytes[DLM_STREAMS];
    FILE *file[DLM_STREAMS];
    int writer_failed;
    // record assembly (replay thread)
    dlm_buf out, pre, cur, tex;
    // image versions (any thread)
    pthread_mutex_t ver_mu;
    dlm_ver_t *ver;
    // per-frame track (any thread)
    pthread_mutex_t track_mu;
    dlm_track_t tr;
    uint32_t msaa_passes;   // of the frame that just ended (replay thread)
    // capture state (replay thread)
    enum dlm_phase phase;
    int phase_idx, guard_left, detail, set, set_auto, sets_manual, sets_auto, set_motion[3];
    uint64_t phase_t0, seq, frame_lines, set_bytes0, frame_blob_bytes, last_set_frame;
    int draw_sub;
    uint32_t bt_id;
    struct {
        uint64_t vs[DLM_PASS_SHADERS];
        int nvs, first;
        vkimg_t *rd[DLM_PASS_READS];
        int nrd;
    } pass;
    uint64_t sampled[DLM_SAMPLED_SLOTS];
    uint64_t cam_pass_key;
    dlm_cam_t cam[DLM_CAM_BLOCKS];
    int ncam, cam_watch, cam_ref_taken, cam_moved;
    uint64_t auto_sig, auto_seen[32];
    int auto_run, nauto_seen;
    dlm_blob_t *blob;
    uint64_t pipe[DLM_PIPE_SLOTS];
    uint64_t texmemo[DLM_TEXMEMO_SLOTS][2];
    uint32_t samp_set[4096 / 32];
    uint64_t ir_key[DLM_IR_MAX];
    uint8_t ir_stage[DLM_IR_MAX];
    int ir_n, ir_done;
    dlm_stage_t *stage;                       // the frame's open staging buffer
    dlm_stage_t *pending[DLM_PENDING_MAX];
    int npending;
    dlm_health_t h;
} g_dlm;

static const char *const dlm_skip_name[DLM_SKIP_REASONS] = {
    "no_image", "level_or_layer", "msaa", "3d", "layout", "usage", "format", "frame_budget", "stage_full", "no_stage", "pending_full", "no_submission",
};
void vk_samp_describe(int sid, char *out, size_t n);
struct nvn_eden_shader *vk_shader_eden(uint64_t key);
int vk_cmd_parts_left(void);
uint64_t mtl_last_fence(void);
void mtl_sub_begin(void);
uint64_t mtl_sub_commit(void);

// ---- writer thread: the replay thread only copies into the ring; a full ring drops the record and the capture is marked incomplete
static void dlm_ring_copy(uint64_t at, void *out, const void *in, size_t bytes) {   // exactly one of out / in is given
    const size_t offset = (size_t)(at % DLM_RING_BYTES);
    const size_t first = DLM_RING_BYTES - offset < bytes ? DLM_RING_BYTES - offset : bytes;
    if (in) {
        memcpy(g_dlm.ring + offset, in, first);
        memcpy(g_dlm.ring, (const uint8_t *)in + first, bytes - first);
    } else {
        memcpy(out, g_dlm.ring + offset, first);
        memcpy((uint8_t *)out + first, g_dlm.ring, bytes - first);
    }
}
static void *dlm_writer_main(void *arg) {
    (void)arg;
    uint8_t *chunk = malloc(DLM_MSG_MAX);
    if (!chunk) {
        g_dlm.writer_failed = 1;
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&g_dlm.ring_mu);
        if (g_dlm.head == g_dlm.tail) {   // caught up: what was written reaches the disk before the wait (the process may end at any time)
            pthread_mutex_unlock(&g_dlm.ring_mu);
            for (int s = 0; s < DLM_STREAMS; s++) fflush(g_dlm.file[s]);
            pthread_mutex_lock(&g_dlm.ring_mu);
            while (g_dlm.head == g_dlm.tail) pthread_cond_wait(&g_dlm.ring_cv, &g_dlm.ring_mu);
        }
        uint32_t header[2];
        dlm_ring_copy(g_dlm.tail, header, NULL, sizeof header);
        dlm_ring_copy(g_dlm.tail + sizeof header, chunk, NULL, header[0]);
        g_dlm.tail += sizeof header + header[0];
        pthread_mutex_unlock(&g_dlm.ring_mu);
        if (fwrite(chunk, 1, header[0], g_dlm.file[header[1]]) != header[0]) g_dlm.writer_failed = 1;
    }
    return NULL;
}
// Returns the stream offset the bytes will have, UINT64_MAX when the ring had no room.
static uint64_t dlm_put(uint32_t stream, const void *data, size_t bytes) {
    uint64_t at = UINT64_MAX;
    const uint8_t *src = data;
    const size_t messages = (bytes + DLM_MSG_MAX - 1) / DLM_MSG_MAX;
    const uint64_t need = bytes + messages * 8;
    if (!bytes) return g_dlm.stream_bytes[stream];
    pthread_mutex_lock(&g_dlm.ring_mu);
    if (DLM_RING_BYTES - (g_dlm.head - g_dlm.tail) >= need) {
        at = g_dlm.stream_bytes[stream];
        for (size_t left = bytes; left;) {
            const uint32_t part = (uint32_t)(left > DLM_MSG_MAX ? DLM_MSG_MAX : left);
            const uint32_t header[2] = {part, stream};
            dlm_ring_copy(g_dlm.head, NULL, header, sizeof header);
            dlm_ring_copy(g_dlm.head + sizeof header, NULL, src, part);
            g_dlm.head += sizeof header + part;
            src += part;
            left -= part;
        }
        g_dlm.stream_bytes[stream] += bytes;
        pthread_cond_signal(&g_dlm.ring_cv);
    } else {
        g_dlm.h.ring_overflow++;
        g_dlm.h.ring_overflow_bytes += bytes;
    }
    pthread_mutex_unlock(&g_dlm.ring_mu);
    return at;
}

// ---- record assembly
static void dlm_bf(dlm_buf *b, const char *fmt, ...) {
    if (b->bad) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(b->p + b->n, b->cap - b->n, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= b->cap - b->n) {
        b->bad = 1;
        return;
    }
    b->n += (size_t)n;
}
static void dlm_out_flush(void) {
    if (!g_dlm.out.n) return;
    (void)dlm_put(DLM_STREAM_LINES, g_dlm.out.p, g_dlm.out.n);
    g_dlm.out.n = 0;
}
// The record in `cur` is complete: the lines it needs first (`pre`: resources, pipelines, samplers) go before it.
static void dlm_end(void) {
    dlm_buf *const out = &g_dlm.out;
    const size_t need = g_dlm.pre.n + g_dlm.cur.n + 1;
    if (g_dlm.pre.bad || g_dlm.cur.bad || need >= out->cap) {
        g_dlm.h.dropped_records++;
    } else if (need > 1) {
        if (out->n + need >= out->cap) dlm_out_flush();
        memcpy(out->p + out->n, g_dlm.pre.p, g_dlm.pre.n);
        out->n += g_dlm.pre.n;
        if (g_dlm.cur.n) {
            memcpy(out->p + out->n, g_dlm.cur.p, g_dlm.cur.n);
            out->n += g_dlm.cur.n;
            out->p[out->n++] = '\n';
            g_dlm.h.lines++;
            g_dlm.frame_lines++;
        }
    }
    g_dlm.pre.n = g_dlm.cur.n = 0;
    g_dlm.pre.bad = g_dlm.cur.bad = 0;
}
#define DLM(...) dlm_bf(&g_dlm.cur, __VA_ARGS__)
static void dlm_float(float v) {   // JSON has no NaN or Inf
    if (isfinite(v)) DLM("%.9g", (double)v);
    else DLM("null");
}
static void dlm_floats(const float *v, int n) {
    DLM("[");
    for (int i = 0; i < n; i++) {
        if (i) DLM(",");
        dlm_float(v[i]);
    }
    DLM("]");
}
static uint64_t dlm_hash(const void *data, size_t bytes) {
    const uint8_t *p = data;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)bytes;
    for (; bytes >= 8; bytes -= 8, p += 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    uint64_t tail = 0;
    memcpy(&tail, p, bytes);
    h = (h ^ tail) * 0xc4ceb9fe1a85ec53ull;
    return h ^ (h >> 29);
}
// Records are written by the presenting thread only. A hook reached on a parallel-recording worker in a capture frame means the frame was not
// kept serial: counted, and the capture set is marked incomplete.
static int dlm_mine(void) {
    if (!g_wk && pthread_equal(pthread_self(), g_dlm.owner)) return 1;
    if (g_wk) __atomic_fetch_add(&g_dlm.h.worker_hooks, 1, __ATOMIC_RELAXED);
    return 0;
}

// ---- image content versions. The engine's own content_serial stands still for Switch 1 programs, so writes are counted here:
// every GPU write is announced through note_image_write and every CPU upload through content_cpu_upload (gfx_vk_tex.c)
static dlm_ver_t *dlm_ver_slot(uint64_t id) {   // ver_mu held
    const uint64_t mask = (1ull << DLM_VER_BITS) - 1;
    const uint64_t home = (id * 0x9E3779B97F4A7C15ull) >> (64 - DLM_VER_BITS);
    dlm_ver_t *oldest = NULL;
    for (uint64_t i = 0; i < DLM_VER_PROBE; i++) {
        dlm_ver_t *s = &g_dlm.ver[(home + i) & mask];
        if (s->id == id) return s;
        if (!s->id) {
            s->id = id;
            return s;
        }
        if (!oldest || s->touch < oldest->touch) oldest = s;
    }
    g_dlm.h.ver_evicted++;
    *oldest = (dlm_ver_t){.id = id};
    return oldest;
}
// The image's current version; its resource line is written once per capture set, before the record that names it.
static uint32_t dlm_res(const vkimg_t *im) {
    pthread_mutex_lock(&g_dlm.ver_mu);
    dlm_ver_t *s = dlm_ver_slot(im->residency_id);
    s->touch = g_tex_frame;
    const uint32_t ver = s->ver;
    const int first = s->set != (uint32_t)g_dlm.set;
    s->set = (uint32_t)g_dlm.set;
    pthread_mutex_unlock(&g_dlm.ver_mu);
    if (!first) return ver;
    const vkimg_t *twin = im->scaled;
    dlm_bf(&g_dlm.pre, "{\"k\":\"res\",\"set\":%d,\"i\":%llu,\"pool\":\"%llx\",\"off\":%lld,\"size\":%lld,\"w\":%u,\"h\":%u,\"d\":%u,\"layers\":%u,\"levels\":%u,"
           "\"samples\":%u,\"fmt\":%d,\"nfmt\":%d,\"usage\":%u,\"vtype\":%d,\"aspect\":%u,\"layout\":%d,\"made\":%llu,\"twin\":[%u,%u]}\n",
           g_dlm.set, (unsigned long long)im->residency_id, (unsigned long long)im->pool, (long long)im->off, (long long)im->size, im->w, im->h, im->d,
           im->layers, im->levels, im->samples, (int)im->fmt, im->nvn_format, (unsigned)im->usage, (int)im->vtype, (unsigned)im->aspect, (int)im->layout,
           (unsigned long long)im->made, twin ? twin->w : 0, twin ? twin->h : 0);
    return ver;
}
static int dlm_gpu_written(const vkimg_t *im) {
    pthread_mutex_lock(&g_dlm.ver_mu);
    const int gpu = dlm_ver_slot(im->residency_id)->gpu;
    pthread_mutex_unlock(&g_dlm.ver_mu);
    return gpu;
}
static int dlm_parts_left(void) {
    return vk_sub_open() ? vk_cmd_parts_left() : -1;
}
// What every event line starts with: frame, stream order, the submission it is recorded into and how many parts that one can still be cut into
// (an upload goes into the part's upload command buffer, which runs before the part's other commands).
static void dlm_event(const char *op) {
    DLM("{\"k\":\"ev\",\"op\":\"%s\",\"f\":%llu,\"q\":%llu,\"sub\":%llu,\"part\":%d,\"pn\":%d", op, (unsigned long long)g_tex_frame,
        (unsigned long long)g_dlm.seq, (unsigned long long)(mtl_last_fence() + 1), dlm_parts_left(), g_sub_pass);
}
static void dlm_texref(const char *name, const tex_t *t) {
    if (!t) {
        DLM(",\"%s\":null", name);
        return;
    }
    const tex_t copy = *t;   // the game may rewrite the object
    const vkimg_t *im = vk_tex_peek(&copy);
    const uint32_t ver = im ? dlm_res(im) : 0;
    DLM(",\"%s\":{\"pool\":\"%llx\",\"off\":%lld,\"w\":%u,\"h\":%u,\"nfmt\":%d,\"serial\":%llu,\"i\":%llu,\"v\":%u}", name,
        (unsigned long long)(uintptr_t)copy.pool, (long long)copy.off, copy.d.width, copy.d.height, copy.d.format, (unsigned long long)copy.serial,
        (unsigned long long)(im ? im->residency_id : 0), ver);
}
static void dlm_region(const char *name, const NVNcopyRegion *r) {
    DLM(",\"%s\":[%d,%d,%d,%d,%d,%d]", name, r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth);
}

void vk_dlm_image_write(vkimg_t *im, int upload) {   // gfx_vk_tex.c note_image_write (0) and content_cpu_upload (1), any thread
    if (!im || g_dlm.init != 1) return;
    pthread_mutex_lock(&g_dlm.ver_mu);
    dlm_ver_t *s = dlm_ver_slot(im->residency_id);
    s->touch = g_tex_frame;
    s->gpu |= (uint8_t)!upload;
    const uint32_t ver = ++s->ver;
    pthread_mutex_unlock(&g_dlm.ver_mu);
    if (g_vk_dlm < DLM_CAPTURE) return;
    if (!dlm_mine()) {   // the version still moved: the analyzer sees a version nobody is recorded as writing
        __atomic_fetch_add(&g_dlm.h.foreign_writes, 1, __ATOMIC_RELAXED);
        return;
    }
    (void)dlm_res(im);
    DLM("{\"k\":\"w\",\"f\":%llu,\"q\":%llu,\"i\":%llu,\"v\":%u,\"up\":%d,\"part\":%d}", (unsigned long long)g_tex_frame, (unsigned long long)g_dlm.seq,
        (unsigned long long)im->residency_id, ver, upload, dlm_parts_left());
    dlm_end();
}

// ---- texel samples. Same gate as fg_capture_image: single-sampled, not 3D, already in GENERAL, made with TRANSFER_SRC, a known texel size. The image's
// usage and layout are never changed for a sample; the copy is recorded outside a pass and read only after its submission's fence.
static unsigned dlm_texel_bytes(VkFormat f) {
    const unsigned known = fg_texel_bytes(f);
    if (known) return known;
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: return 1;
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: return 2;
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return 4;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R32G32_UINT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    default: return 0;
    }
}
static void dlm_stage_free(dlm_stage_t *st) {
    if (st->buffer) vkDestroyBuffer(V.dev, st->buffer, NULL);
    if (st->memory) vkFreeMemory(V.dev, st->memory, NULL);
    free(st);
}
// The frame's staging buffer. *reason: why there is none (a sample-skip reason).
static dlm_stage_t *dlm_stage_open(int *reason) {
    if (g_dlm.stage) return g_dlm.stage;
    *reason = 10;
    if (g_dlm.npending == DLM_PENDING_MAX) return NULL;   // (so a sealed buffer always has a slot: it cannot be freed before its copies ran)
    *reason = 9;
    dlm_stage_t *st = calloc(1, sizeof *st);
    if (!st) return NULL;
    const VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, DLM_STAGE_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(V.dev, &info, NULL, &st->buffer) != VK_SUCCESS) {
        free(st);
        return NULL;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, st->buffer, &req);
    const uint32_t type = vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    const VkMemoryAllocateInfo alloc = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, type};
    if (type == UINT32_MAX || vkAllocateMemory(V.dev, &alloc, NULL, &st->memory) != VK_SUCCESS ||
        vkBindBufferMemory(V.dev, st->buffer, st->memory, 0) != VK_SUCCESS) {
        dlm_stage_free(st);
        return NULL;
    }
    g_dlm.stage = st;
    return st;
}
static int dlm_sample_skip(const vkimg_t *im, const char *at, unsigned slot, int reason) {
    g_dlm.h.sample_skip[reason]++;
    DLM("{\"k\":\"s\",\"f\":%llu,\"q\":%llu,\"at\":\"%s\",\"slot\":%u,\"i\":%llu,\"skip\":\"%s\"}", (unsigned long long)g_tex_frame,
        (unsigned long long)g_dlm.seq, at, slot, (unsigned long long)(im ? im->residency_id : 0), dlm_skip_name[reason]);
    dlm_end();
    return 0;
}
// 1: this version of the image had no sample yet in this frame (and now counts as sampled).
static int dlm_sample_new(uint64_t id, uint32_t ver) {
    const uint64_t key = (id * 0x9E3779B97F4A7C15ull) ^ ver ^ 1ull << 63;
    for (unsigned i = 0; i < 8; i++) {
        uint64_t *slot = &g_dlm.sampled[(key + i) % DLM_SAMPLED_SLOTS];
        if (*slot == key) return 0;
        if (!*slot) {
            *slot = key;
            return 1;
        }
    }
    return 1;
}
static int dlm_sample_gate(const vkimg_t *base, const vkimg_t *im, unsigned level, unsigned layer) {
    if (!im || !base) return 0;
    if (level >= im->levels || layer >= im->layers) return 1;
    if (im->samples != 1) return 2;
    if (im->vtype == VK_IMAGE_VIEW_TYPE_3D) return 3;
    if (im->layout != VK_IMAGE_LAYOUT_GENERAL) return 4;
    if (!(im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) return 5;
    if (!dlm_texel_bytes(im->fmt)) return 6;
    if (!vk_sub_open()) return 11;
    return -1;
}
// A grid of single texels of one image level. `base` names the image (its version is the base image's); `im` is the image copied, the base or its 2X twin.
// Returns 1 when the copy was recorded.
static int dlm_sample(const vkimg_t *base, vkimg_t *im, unsigned level, unsigned layer, const char *at, unsigned slot) {
    g_dlm.h.samples_asked++;
    int reason = dlm_sample_gate(base, im, level, layer);
    if (reason >= 0) return dlm_sample_skip(base, at, slot, reason);
    dlm_stage_t *st = dlm_stage_open(&reason);
    if (!st) return dlm_sample_skip(base, at, slot, reason);
    const unsigned texel = dlm_texel_bytes(im->fmt);
    const uint32_t w = im->w >> level ? im->w >> level : 1;
    const uint32_t h = im->h >> level ? im->h >> level : 1;
    const uint32_t gx = w < DLM_GRID_X ? w : DLM_GRID_X;
    const uint32_t gy = h < DLM_GRID_Y ? h : DLM_GRID_Y;
    const uint32_t bytes = gx * gy * texel;
    if (st->count == DLM_STAGE_SAMPLES) return dlm_sample_skip(base, at, slot, 7);
    if (st->used + bytes > DLM_STAGE_BYTES) return dlm_sample_skip(base, at, slot, 8);
    const int depth = (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkBufferImageCopy region[DLM_GRID_X * DLM_GRID_Y];
    for (uint32_t y = 0; y < gy; y++) {
        for (uint32_t x = 0; x < gx; x++) {
            const uint32_t k = y * gx + x;
            const int32_t px = (int32_t)(((uint64_t)(2 * x + 1) * w) / (2 * gx));
            const int32_t py = (int32_t)(((uint64_t)(2 * y + 1) * h) / (2 * gy));
            region[k] = (VkBufferImageCopy){st->used + k * texel, 0, 0, {aspect, level, layer, 1}, {px, py, 0}, {1, 1, 1}};
        }
    }
    const VkCommandBuffer cb = vk_cmd();
    vk_img_barrier_all(cb);
    vkCmdCopyImageToBuffer(cb, im->img, im->layout, st->buffer, gx * gy, region);
    vk_img_barrier_all(cb);
    const uint64_t fence = mtl_last_fence() + 1;
    if (im->last_use < fence) im->last_use = fence;   // as fg_capture_image: the image outlives its copy
    if (st->fence < fence) st->fence = fence;
    const uint32_t ver = dlm_res(base);
    (void)dlm_sample_new(base->residency_id, ver);
    dlm_smp_t *s = &st->smp[st->count++];
    *s = (dlm_smp_t){.seq = g_dlm.seq, .frame = g_tex_frame, .image = base->residency_id, .ver = ver, .off = st->used, .bytes = bytes,
                     .w = w, .h = h, .fmt = (uint32_t)im->fmt, .gx = (uint16_t)gx, .gy = (uint16_t)gy, .level = (uint16_t)level, .layer = (uint16_t)layer,
                     .texel = (uint8_t)texel, .depth = (uint8_t)depth, .scaled = (uint8_t)(im != base), .slot = (uint8_t)slot};
    snprintf(s->at, sizeof s->at, "%s", at);
    st->used += bytes;
    dlm_end();   // (a resource line, when this was the image's first appearance)
    return 1;
}
static void dlm_stage_seal(void) {   // the frame ended: its staging buffer waits for the fence (dlm_stage_open kept a slot free)
    if (!g_dlm.stage) return;
    g_dlm.pending[g_dlm.npending++] = g_dlm.stage;
    g_dlm.stage = NULL;
}
static void dlm_readback(uint64_t done_fence) {
    for (int i = 0; i < g_dlm.npending;) {
        dlm_stage_t *st = g_dlm.pending[i];
        if (st->fence > done_fence) {
            i++;
            continue;
        }
        void *data = NULL;
        if (st->count && vkMapMemory(V.dev, st->memory, 0, VK_WHOLE_SIZE, 0, &data) != VK_SUCCESS) data = NULL;
        for (uint32_t k = 0; k < st->count; k++) {
            const dlm_smp_t *s = &st->smp[k];
            const uint8_t *texels = data ? (const uint8_t *)data + s->off : NULL;
            const uint64_t at = texels ? dlm_put(DLM_STREAM_SAMPLES, texels, s->bytes) : UINT64_MAX;
            if (at == UINT64_MAX) {
                g_dlm.h.samples_failed++;
                continue;
            }
            g_dlm.h.samples_done++;
            DLM("{\"k\":\"s\",\"f\":%llu,\"q\":%llu,\"at\":\"%s\",\"slot\":%u,\"i\":%llu,\"v\":%u,\"sc\":%u,\"fmt\":%u,\"depth\":%u,\"lv\":%u,\"ly\":%u,"
                "\"w\":%u,\"h\":%u,\"gx\":%u,\"gy\":%u,\"texel\":%u,\"fence\":%llu,\"so\":%llu,\"sn\":%u,\"sh\":\"%016llx\"}",
                (unsigned long long)s->frame, (unsigned long long)s->seq, s->at, s->slot, (unsigned long long)s->image, s->ver, s->scaled, s->fmt, s->depth,
                s->level, s->layer, s->w, s->h, s->gx, s->gy, s->texel, (unsigned long long)st->fence, (unsigned long long)at, s->bytes,
                (unsigned long long)dlm_hash(texels, s->bytes));
            dlm_end();
        }
        if (data) vkUnmapMemory(V.dev, st->memory);
        dlm_stage_free(st);
        g_dlm.pending[i] = g_dlm.pending[--g_dlm.npending];
    }
}

// ---- uniform bytes and bindings
// The bytes the binding's descriptor points at, found as drawdiff finds them (dd_nvn_uniform). source: where they were read.
// "ring" and "scratch" are the copies the GPU reads; "pool" is guest memory at replay, which the game may have moved on from.
static const uint8_t *dlm_uniform_bytes(unsigned stage, unsigned bank, const eden_entry *entry, int dbuf, uint64_t size, uint64_t *guest,
                                        const char **source, uint8_t **padded) {
    struct rec_ctx *const g_rec = rec_cur();
    const int push = is_push_bank((int)bank) && dm_sdk_ounce();
    const p_bind_buf *slot = bank >= 3 && bank < 19 && !push ? &S.ubo[stage][bank - 3] : NULL;
    uint64_t address = slot ? slot->addr : 0;
    *guest = address;
    *source = "unread";
    *padded = NULL;
    if (!size) return NULL;
    const uint64_t va = dbuf ? entry->addr.address : 0;
    const uint8_t *data = dbuf ? dd_ring_data(va, size) : vk_drawdiff_scratch(entry->buffer.buffer, entry->buffer.offset, size);
    if (data) {
        *source = dbuf ? "ring" : "scratch";
        return data;
    }
    const vkpool_t *pool = vk_drawdiff_pool(&address, 1);
    if (pool) {
        const int matches = dbuf ? pool->gpu && va >= pool->gpu && va - pool->gpu < pool->hi - pool->lo : entry->buffer.buffer == pool->buf;
        const uint64_t offset = dbuf ? va - pool->gpu : entry->buffer.offset;
        if (matches && offset < pool->hi - pool->lo) data = dd_pool_data(pool, pool->lo + offset, size);
        if (data) {
            *source = "pool";
            return data;
        }
    }
    const vkshader_t *s = stage < 6 ? S.sh[stage] : NULL;
    if (!dbuf && bank == 1 && s && s->c1 && s->c1_len && s->c1_buf && s->c1_buf == entry->buffer.buffer && s->c1_off == entry->buffer.offset &&
        s->c1_len <= size) {
        *source = "driver";
        if (s->c1_len == size) return s->c1;
        *padded = calloc(1, (size_t)size);
        if (*padded) memcpy(*padded, s->c1, s->c1_len);
        return *padded;
    }
    return NULL;
}
// Identical bytes are stored once; every use still gets its own line. must: not held back by the frame's budget (a pass's first uses).
static int dlm_blob(const uint8_t *data, uint32_t bytes, int must, uint64_t *off, uint64_t *hash) {
    *hash = dlm_hash(data, bytes);
    dlm_blob_t *slot = &g_dlm.blob[*hash & (DLM_BLOB_SLOTS - 1)];
    if (slot->hash == *hash && slot->bytes == bytes) {
        *off = slot->off;
        g_dlm.h.blob_dedup++;
        return 1;
    }
    if (!must && g_dlm.frame_blob_bytes + bytes > DLM_FRAME_BLOB_BUDGET) {
        g_dlm.h.blob_budget++;
        return 0;
    }
    *off = dlm_put(DLM_STREAM_BLOBS, data, bytes);
    if (*off == UINT64_MAX) return 0;
    *slot = (dlm_blob_t){*hash, *off, bytes};
    g_dlm.frame_blob_bytes += bytes;
    g_dlm.h.blobs++;
    g_dlm.h.blob_bytes += bytes;
    return 1;
}
static void dlm_bind_uniform(unsigned stage, unsigned bank, uint32_t index, const eden_entry *entry, int dbuf, int must) {
    const uint64_t range = dbuf ? entry->addr.range : entry->buffer.range;
    const uint64_t size = range > DLM_BLOB_MAX ? DLM_BLOB_MAX : range;   // (a longer block keeps its first 64 KB; "n" is the bound size)
    uint64_t guest, off = 0, hash = 0;
    const char *source;
    uint8_t *padded;
    const uint8_t *data = dlm_uniform_bytes(stage, bank, entry, dbuf, size, &guest, &source, &padded);
    const int stored = data && dlm_blob(data, (uint32_t)size, must, &off, &hash);
    if (!data) g_dlm.h.uniform_unread++;
    DLM("{\"k\":\"b\",\"q\":%llu,\"di\":%d,\"st\":%u,\"c\":%u,\"e\":%u,\"n\":%lld,\"a\":\"%llx\",\"src\":\"%s\"", (unsigned long long)g_dlm.seq, g_dlm.draw_sub,
        stage, bank, index, range == VK_WHOLE_SIZE ? -1ll : (long long)range, (unsigned long long)guest, stored || !data ? source : "budget");
    if (stored) DLM(",\"bo\":%llu,\"bn\":%u,\"bh\":\"%016llx\"", (unsigned long long)off, (unsigned)size, (unsigned long long)hash);
    DLM("}");
    dlm_end();
    free(padded);
}
static void dlm_sampler(int sid) {
    if (sid <= 0 || sid >= 4096) return;
    if (g_dlm.samp_set[sid / 32] & (1u << (sid % 32))) return;
    g_dlm.samp_set[sid / 32] |= 1u << (sid % 32);
    char text[256];
    vk_samp_describe(sid, text, sizeof text);
    for (char *c = text; *c; c++) if (*c == '"' || *c == '\\' || (unsigned char)*c < 0x20) *c = ' ';
    dlm_bf(&g_dlm.pre, "{\"k\":\"samp\",\"set\":%d,\"sid\":%d,\"d\":\"%s\"}\n", g_dlm.set, sid, text);
}
// A texture a pass reads that the GPU wrote: sampled at the pass's end (a copy cannot be recorded inside the pass).
static void dlm_note_read(vkimg_t *im) {
    if (!g_dlm.detail || g_dlm.pass.nrd == DLM_PASS_READS || !dlm_gpu_written(im)) return;
    for (int i = 0; i < g_dlm.pass.nrd; i++) if (g_dlm.pass.rd[i] == im) return;
    g_dlm.pass.rd[g_dlm.pass.nrd++] = im;
}
// One texture, image or texel-buffer binding element, into `b` (the draw's texture lines are compared with earlier draws' before they are written).
static void dlm_bind_texture(dlm_buf *b, unsigned stage, const nvn_eden_bind *bind, uint32_t element, uint32_t index) {
    const uint64_t handle = eden_handle((int)stage, bind, element);
    const int tid = (int)(handle & 0xfffff);
    const int sid = (int)(handle >> 20 & 0xfff);
    const view_t *view = NULL;
    const tex_t *texture = NULL;
    if (tid) (void)vk_tex_by_id(tid, &view, &texture);
    static const char *const kind[6] = {"u", "s", "tb", "itb", "t", "i"};   // NVN_EB_UBO .. NVN_EB_IMG
    dlm_bf(b, "{\"t\":\"%s\",\"st\":%u,\"c\":%u,\"x\":%u,\"e\":%u,\"el\":%u,\"tid\":%d,\"sid\":%d,\"wr\":%u,\"dim\":%u", bind->kind < 6 ? kind[bind->kind] : "?",
           stage, bind->cbuf, bind->offset, index, element, tid, bind->kind == NVN_EB_TEX ? sid : 0, bind->is_written, bind->dim);
    if (texture) {
        const tex_t copy = *texture;   // (vk_tex_by_id's results live in a per-thread slot: taken before the next lookup)
        const int has_view = view != NULL;
        const view_t vcopy = has_view ? *view : (view_t){0};
        vkimg_t *im = copy.d.target != NVN_TEXTURE_TARGET_BUFFER ? vk_tex_peek(&copy) : NULL;
        dlm_bf(b, ",\"w\":%u,\"h\":%u,\"nfmt\":%d,\"serial\":%llu", copy.d.width, copy.d.height, copy.d.format, (unsigned long long)copy.serial);
        if (im) {
            dlm_bf(b, ",\"i\":%llu,\"v\":%u,\"twin_valid\":%u", (unsigned long long)im->residency_id, dlm_res(im), im->scaled_valid);
            dlm_note_read(im);
        }
        if (has_view && (vcopy.set_levels || vcopy.set_layers || vcopy.set_format))
            dlm_bf(b, ",\"view\":[%u,%u,%u,%u,%u]", vcopy.set_levels ? vcopy.base_level : 0, vcopy.set_levels ? vcopy.nlevels : 0,
                   vcopy.set_layers ? vcopy.min_layer : 0, vcopy.set_layers ? vcopy.nlayers : 0, vcopy.set_format ? vcopy.format : 0);
    }
    dlm_bf(b, "}");
    if (bind->kind == NVN_EB_TEX) dlm_sampler(sid);
}
// The pipeline's reflection, once: its id is made of its shaders, so a reused pipeline object cannot be mistaken for another.
static uint64_t dlm_pipe(const nvn_eden_pipeline_info *pi, const uint64_t shader[6]) {
    uint64_t words[13];
    memcpy(words, shader, 6 * sizeof *words);
    memcpy(words + 6, pi->unique_hashes, 6 * sizeof *words);
    words[12] = (uint64_t)pi->num_binds << 32 | pi->num_entries;
    const uint64_t id = dlm_hash(words, sizeof words) | 1;
    uint64_t *slot = &g_dlm.pipe[id % DLM_PIPE_SLOTS];
    for (int i = 0; i < 8 && *slot && *slot != id; i++) slot = &g_dlm.pipe[(id + i + 1) % DLM_PIPE_SLOTS];
    if (*slot == id) return id;
    if (*slot) g_dlm.h.pipe_overflow++;   // (listed again by a later draw: harmless)
    else *slot = id;
    dlm_buf *b = &g_dlm.pre;
    dlm_bf(b, "{\"k\":\"pipe\",\"p\":\"%016llx\",\"compute\":%d,\"sh\":[", (unsigned long long)id, pi->compute);
    for (int i = 0; i < 6; i++) dlm_bf(b, "%s\"%016llx\"", i ? "," : "", (unsigned long long)shader[i]);
    dlm_bf(b, "],\"eden\":[");
    for (int i = 0; i < 6; i++) dlm_bf(b, "%s\"%016llx\"", i ? "," : "", (unsigned long long)pi->unique_hashes[i]);
    dlm_bf(b, "],\"vs_in\":%u,\"fs_out\":%u,\"entries\":%u,\"dbuf\":%d,\"binds\":[", pi->vs_inputs, pi->frag_outputs, pi->num_entries, pi->descriptor_buffer != 0);
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *bind = &pi->binds[i];
        dlm_bf(b, "%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", i ? "," : "", bind->nvn_stage, bind->kind, bind->cbuf, bind->offset, bind->count, bind->first_entry,
               bind->dim, bind->is_depth, bind->is_ms, bind->is_written);
    }
    dlm_bf(b, "]}\n");
    for (int st = 0; st < 6; st++) {   // each shader's IR is listed after the capture (a translation each)
        if (!shader[st]) continue;
        int known = 0;
        for (int i = 0; i < g_dlm.ir_n && !known; i++) known = g_dlm.ir_key[i] == shader[st];
        if (known) continue;
        if (g_dlm.ir_n == DLM_IR_MAX) {
            g_dlm.h.ir_overflow++;
            continue;
        }
        g_dlm.ir_key[g_dlm.ir_n] = shader[st];
        g_dlm.ir_stage[g_dlm.ir_n++] = (uint8_t)st;
        g_dlm.h.ir_asked++;
    }
    return id;
}
// Every binding of the pipeline. vertex_only: the light frames keep only the vertex stage's uniform blocks (the camera).
static void dlm_binds(const nvn_eden_pipeline_info *pi, const eden_entry *entries, int vertex_only, int must) {
    dlm_buf *const tex = &g_dlm.tex;
    tex->n = 0;
    tex->bad = 0;
    uint32_t ntex = 0;
    for (uint32_t i = 0; i < pi->num_binds; i++) {
        const nvn_eden_bind *bind = &pi->binds[i];
        const unsigned stage = bind->nvn_stage;
        if (stage >= 6) continue;
        if (vertex_only && (stage != 0 || bind->kind != NVN_EB_UBO)) continue;
        const uint32_t count = bind->count < DLM_ARRAY_ELEMS ? bind->count : DLM_ARRAY_ELEMS;
        for (uint32_t j = 0; j < count; j++) {
            const uint32_t index = bind->first_entry + j;
            if (index >= pi->num_entries || index >= EDEN_MAXE) break;
            if (bind->kind == NVN_EB_UBO) {
                dlm_bind_uniform(stage, bind->cbuf + j, index, &entries[index], pi->descriptor_buffer, must);
            } else if (bind->kind == NVN_EB_SSBO) {
                dlm_bf(tex, "%s{\"t\":\"s\",\"st\":%u,\"c\":%u,\"x\":%u,\"e\":%u,\"wr\":%u}", ntex++ ? "," : "", stage, bind->cbuf, bind->offset, index, bind->is_written);
            } else {
                if (ntex++) dlm_bf(tex, ",");
                dlm_bind_texture(tex, stage, bind, j, index);
            }
        }
    }
    if (!ntex) return;
    if (tex->bad) {
        DLM("{\"k\":\"bt\",\"q\":%llu,\"di\":%d,\"dropped\":1}", (unsigned long long)g_dlm.seq, g_dlm.draw_sub);
        g_dlm.h.dropped_records++;
        dlm_end();
        return;
    }
    // Most draws of a pass bind the textures of an earlier draw: those name that draw's line instead of repeating it.
    const uint64_t hash = dlm_hash(tex->p, tex->n);
    uint64_t *memo = g_dlm.texmemo[hash % DLM_TEXMEMO_SLOTS];
    if (memo[0] == hash && memo[1] >> 32 == (uint32_t)g_tex_frame) {
        DLM("{\"k\":\"bt\",\"q\":%llu,\"di\":%d,\"same\":%u}", (unsigned long long)g_dlm.seq, g_dlm.draw_sub, (unsigned)memo[1]);
        dlm_end();
        return;
    }
    const uint32_t id = ++g_dlm.bt_id;
    DLM("{\"k\":\"bt\",\"q\":%llu,\"di\":%d,\"id\":%u,\"l\":[%.*s]}", (unsigned long long)g_dlm.seq, g_dlm.draw_sub, id, (int)tex->n, tex->p);
    memo[0] = hash;
    memo[1] = (uint64_t)(uint32_t)g_tex_frame << 32 | id;
    dlm_end();
}

// ---- camera watch (while workers are refused): the vertex stage's uniform blocks at the first draw of each pass with a depth target.
// Words that change while the player stands still (jitter, timers) do not count as motion afterwards. It only times the guided captures:
// what moved is worked out offline from the recorded blocks.
static int dlm_word_differs(uint32_t a, uint32_t b) {
    if (a == b) return 0;
    float fa, fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    if (!isfinite(fa) || !isfinite(fb)) return 1;
    const float scale = fmaxf(1.0f, fmaxf(fabsf(fa), fabsf(fb)));
    return fabsf(fa - fb) > 1e-5f * scale;
}
static void dlm_cam_note(void) {
    struct rec_ctx *const g_rec = rec_cur();
    if (!P_att[8].im || !S.sh[0]) return;
    const uint64_t pass_key = (mtl_last_fence() + 1) << 16 | (uint32_t)g_sub_pass;
    if (pass_key == g_dlm.cam_pass_key) return;
    g_dlm.cam_pass_key = pass_key;
    const int learning = g_dlm.phase == DLM_P_GUARD || g_dlm.phase == DLM_P_STILL;
    for (int reg = 0; reg < 4; reg++) {
        const p_bind_buf *u = &S.ubo[0][reg];
        if (!u->addr || u->size < 64) continue;
        dlm_cam_t *c = NULL;
        for (int i = 0; i < g_dlm.ncam && !c; i++) if (g_dlm.cam[i].vs == S.sh[0]->key && g_dlm.cam[i].reg == reg) c = &g_dlm.cam[i];
        if (!c && g_dlm.ncam < DLM_CAM_BLOCKS && learning) {
            c = &g_dlm.cam[g_dlm.ncam++];
            *c = (dlm_cam_t){.vs = S.sh[0]->key, .reg = reg, .words = (uint32_t)(u->size / 4 < DLM_CAM_WORDS ? u->size / 4 : DLM_CAM_WORDS)};
        }
        if (!c || c->frame == g_tex_frame + 1) continue;   // (the block's first use of the frame)
        c->frame = g_tex_frame + 1;
        uint32_t now[DLM_CAM_WORDS];
        const uint64_t bytes = (uint64_t)c->words * 4;
        const uint8_t *snap = S.ubo_snap[0][reg] ? nvn_ubosnap_get2(S.ubo_snap[0][reg], u->addr, bytes, NULL) : NULL;   // as ubo_read_bound, without its counters
        if (snap) vk_ubd_read_from(u->addr, bytes, (uint8_t *)now, snap);
        else vk_ubd_read(u->addr, bytes, (uint8_t *)now);
        for (uint32_t w = 0; w < c->words && c->seen_frames; w++) {
            if (learning) c->vary[w] |= (uint8_t)dlm_word_differs(c->last[w], now[w]);
            else if (g_dlm.cam_ref_taken && !c->vary[w] && dlm_word_differs(c->ref[w], now[w])) g_dlm.cam_moved = 1;
        }
        memcpy(c->last, now, bytes);
        c->seen_frames++;
    }
}
static void dlm_cam_take_ref(void) {
    for (int i = 0; i < g_dlm.ncam; i++) memcpy(g_dlm.cam[i].ref, g_dlm.cam[i].last, sizeof g_dlm.cam[i].ref);
    g_dlm.cam_ref_taken = 1;
    g_dlm.cam_moved = 0;
}

// ---- hooks: draws, dispatches and the other records of the stream
// 1: the first draw of the pass with this vertex shader (the light frames keep its vertex blocks).
static int dlm_pass_new_shader(uint64_t vs) {
    for (int i = 0; i < g_dlm.pass.nvs; i++) if (g_dlm.pass.vs[i] == vs) return 0;
    if (g_dlm.pass.nvs == DLM_PASS_SHADERS) return 0;
    g_dlm.pass.vs[g_dlm.pass.nvs++] = vs;
    return 1;
}
void vk_dlm_draw(const p_draw *arrays, const p_draw_idx *elements, const nvn_eden_pipeline_info *pi, const nvn_eden_draw_state *state,
                 const nvn_eden_dyn *dyn, const eden_entry *entries) {   // gfx_vk_eden.inc eden_draw, beside drawdiff's capture
    struct rec_ctx *const g_rec = rec_cur();
    if (!dlm_mine()) return;
    if (g_dlm.cam_watch) dlm_cam_note();
    if (g_vk_dlm < DLM_CAPTURE || !pi || (!arrays && !elements)) return;
    uint64_t shader[6] = {0};
    for (int st = 0; st < 5; st++) shader[st] = S.sh[st] ? S.sh[st]->key : 0;
    const int first = g_dlm.pass.first;
    const int fresh = dlm_pass_new_shader(shader[0]);
    g_dlm.pass.first = 0;
    const uint64_t pipe = dlm_pipe(pi, shader);
    dlm_event("draw");
    DLM(",\"di\":%d,\"p\":\"%016llx\",\"vs\":\"%016llx\",\"fs\":\"%016llx\",\"ix\":%d,\"prim\":%d,\"cnt\":%d,\"inst\":%d,\"ind\":%d", g_dlm.draw_sub,
        (unsigned long long)pipe, (unsigned long long)shader[0], (unsigned long long)shader[1], elements != NULL,
        elements ? elements->prim : arrays->prim, elements ? elements->count : arrays->count, elements ? elements->instances : arrays->instances,
        (elements ? elements->ind : arrays->ind) != 0);
    const float viewport[6] = {g_bc.vp.x, g_bc.vp.y, g_bc.vp.width, g_bc.vp.height, g_bc.vp.minDepth, g_bc.vp.maxDepth};
    DLM(",\"vp\":");
    dlm_floats(viewport, 6);
    DLM(",\"sc\":[%d,%d,%u,%u],\"ps\":%d", g_bc.sc.offset.x, g_bc.sc.offset.y, g_bc.sc.extent.width, g_bc.sc.extent.height, pass_scale);
    if (dyn) DLM(",\"dt\":%d,\"dw\":%d,\"df\":%d,\"cull\":%d", dyn->depth_test, dyn->depth_write, dyn->depth_compare, dyn->cull_mode);
    if (state) {
        DLM(",\"be\":%u,\"cm\":[", state->blend_enable);
        for (uint32_t i = 0; i < state->num_colors && i < 8; i++) DLM("%s%u", i ? "," : "", state->channel_mask[i]);
        DLM("],\"b0\":[%u,%u,%u,%u,%u,%u],\"stride\":%u,\"zmode\":%u", state->blend[0].func_src, state->blend[0].func_dst, state->blend[0].eq,
            state->blend[0].func_src_a, state->blend[0].func_dst_a, state->blend[0].eq_a, state->stream[0].stride, state->depth_mode_minus_one_to_one);
    }
    DLM(",\"vb\":[\"%llx\",%llu]", (unsigned long long)S.vbuf[0].address, (unsigned long long)S.vbuf[0].size);
    if (elements) DLM(",\"ib\":\"%llx\"", (unsigned long long)elements->ibuf);
    DLM("}");
    dlm_end();
    if (g_dlm.detail) dlm_binds(pi, entries, 0, first);
    else if (fresh) dlm_binds(pi, entries, 1, 1);
    g_dlm.draw_sub++;
    if (g_dlm.out.n > DLM_OUT_BYTES / 2) dlm_out_flush();
}
// Textures the GPU wrote that the pass (or dispatch) reads, each version once a frame. Recorded outside a pass.
static void dlm_sample_reads(void) {
    for (int i = 0; i < g_dlm.pass.nrd; i++) {
        vkimg_t *im = g_dlm.pass.rd[i];
        if (!dlm_sample_new(im->residency_id, dlm_res(im))) continue;
        (void)dlm_sample(im, im->scaled_valid && im->scaled ? im->scaled : im, 0, 0, "tex", (unsigned)i);
    }
    g_dlm.pass.nrd = 0;
    dlm_end();
}
void vk_dlm_dispatch(const vkshader_t *cs, const p_dispatch *d, const nvn_eden_pipeline_info *pi, const eden_entry *entries) {   // dispatch_, after its payload
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine() || !cs || !pi) return;
    uint64_t shader[6] = {0};
    shader[5] = cs->key;
    const uint64_t pipe = dlm_pipe(pi, shader);
    dlm_event("dispatch");
    DLM(",\"p\":\"%016llx\",\"cs\":\"%016llx\",\"grid\":[%d,%d,%d],\"ind\":%d}", (unsigned long long)pipe, (unsigned long long)cs->key, d->x, d->y, d->z,
        d->ind != 0);
    dlm_end();
    g_dlm.pass.nrd = 0;
    dlm_binds(pi, entries, 0, 1);
    if (g_dlm.detail) dlm_sample_reads();   // (what it reads, before it runs: the pass before it has ended)
}
static void dlm_op_dlss(const p_dlss *p) {
    dlm_event("dlss");
    DLM(",\"in\":[%d,%d],\"out\":[%d,%d],\"mv\":", p->iw, p->ih, p->ow, p->oh);
    dlm_floats(p->mv, 2);
    DLM(",\"jitter\":");
    dlm_floats(p->jitter, 2);
    DLM(",\"pre_exposure\":");
    dlm_float(p->pre_exposure);
    DLM(",\"flags\":%u,\"reset\":%u,\"view_info\":%u,\"net\":\"%llx\",\"base\":[", p->flags, p->reset, p->view_info, (unsigned long long)p->net);
    for (int i = 0; i < DLSS_TEXTURES; i++) DLM("%s[%d,%d]", i ? "," : "", p->base[i][0], p->base[i][1]);
    DLM("]");
    static const char *const role[DLSS_TEXTURES] = {"color", "depth", "motion", "output", "bias", "exposure"};
    for (int i = 0; i < DLSS_TEXTURES; i++) dlm_texref(role[i], p->tex[i]);
    DLM("}");
    dlm_end();
}
static void dlm_op_draw_tex(const p_draw_tex *p) {
    const int tid = (int)(p->h & 0xfffff);
    const view_t *view = NULL;
    const tex_t *texture = NULL;
    if (tid) (void)vk_tex_by_id(tid, &view, &texture);
    dlm_event("draw_tex");
    DLM(",\"tid\":%d,\"sid\":%d,\"d\":[%.9g,%.9g,%.9g,%.9g],\"s\":[%.9g,%.9g,%.9g,%.9g]", tid, (int)(p->h >> 20 & 0xfff), (double)p->d.x0, (double)p->d.y0,
        (double)p->d.x1, (double)p->d.y1, (double)p->s.x0, (double)p->s.y0, (double)p->s.x1, (double)p->s.y1);
    dlm_texref("src", texture);
    DLM("}");
    dlm_end();
}
void vk_dlm_dlss_result(int result, int eligible) {   // replay_dlss, after the evaluation: 0 the network ran, otherwise the spatial copy
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine()) return;
    DLM("{\"k\":\"dlss_result\",\"f\":%llu,\"q\":%llu,\"result\":%d,\"eligible\":%d}", (unsigned long long)g_tex_frame, (unsigned long long)g_dlm.seq, result,
        eligible);
    dlm_end();
}
void vk_dlm_op(int op, const uint8_t *a) {   // exec_ops, before each record: OP_DLSS always, the others in capture frames
    if (op == OP_DLSS) {
        const p_dlss *p = (const p_dlss *)a;
        pthread_mutex_lock(&g_dlm.track_mu);
        g_dlm.tr.dlss_evals++;
        g_dlm.tr.dlss_resets += p->reset != 0;
        g_dlm.tr.dlss_in[0] = p->iw;
        g_dlm.tr.dlss_in[1] = p->ih;
        g_dlm.tr.dlss_out[0] = p->ow;
        g_dlm.tr.dlss_out[1] = p->oh;
        g_dlm.tr.dlss_jitter[0] = p->jitter[0];
        g_dlm.tr.dlss_jitter[1] = p->jitter[1];
        pthread_mutex_unlock(&g_dlm.track_mu);
    }
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine()) return;
    g_dlm.seq++;
    g_dlm.draw_sub = 0;
    switch (op) {
    case OP_SET_RT: {
        const p_set_rt *r = (const p_set_rt *)a;
        dlm_event("set_rt");
        DLM(",\"n\":%d", r->n);
        static const char *const name[8] = {"c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"};
        for (int i = 0; i < r->n && i < 8; i++) dlm_texref(name[i], r->color[i]);
        dlm_texref("depth", r->depth);
        DLM("}");
        dlm_end();
    } break;
    case OP_CLEAR_COLOR: {
        const p_clear_color *c = (const p_clear_color *)a;
        dlm_event("clear_color");
        DLM(",\"index\":%d,\"mask\":%d,\"rgba\":", c->index, c->mask);
        dlm_floats(c->rgba, 4);
        DLM("}");
        dlm_end();
    } break;
    case OP_CLEAR_DS: {
        const p_clear_ds *c = (const p_clear_ds *)a;
        dlm_event("clear_ds");
        DLM(",\"depth\":");
        dlm_float(c->depth);
        DLM(",\"depth_mask\":%d,\"stencil\":%d,\"stencil_mask\":%d}", c->depth_mask, c->stencil, c->stencil_mask);
        dlm_end();
    } break;
    case OP_CLEAR_TEX: {
        const p_clear_tex *c = (const p_clear_tex *)a;
        dlm_event("clear_tex");
        dlm_texref("dst", c->tex);
        dlm_region("dr", &c->r);
        DLM(",\"mask\":%d}", c->mask);
        dlm_end();
    } break;
    case OP_COPY_T2T: {
        const p_copy_t2t *c = (const p_copy_t2t *)a;
        dlm_event("copy_t2t");
        dlm_texref("src", c->src);
        dlm_texref("dst", c->dst);
        dlm_region("sr", &c->sr);
        dlm_region("dr", &c->dr);
        DLM(",\"flags\":%d}", c->flags);
        dlm_end();
    } break;
    case OP_COPY_B2T: case OP_COPY_T2B: {
        const p_copy_b2t *c = (const p_copy_b2t *)a;
        dlm_event(op == OP_COPY_B2T ? "copy_b2t" : "copy_t2b");
        dlm_texref(op == OP_COPY_B2T ? "dst" : "src", c->tex);
        dlm_region(op == OP_COPY_B2T ? "dr" : "sr", &c->r);
        DLM(",\"buffer\":\"%llx\"}", (unsigned long long)c->src);
        dlm_end();
    } break;
    case OP_DRAW_TEX:
        dlm_op_draw_tex((const p_draw_tex *)a);
        break;
    case OP_DLSS:
        dlm_op_dlss((const p_dlss *)a);
        break;
    case OP_BARRIER:
        dlm_event("barrier");
        DLM("}");
        dlm_end();
        break;
    default:
        break;
    }
}
static const view_t *dlm_att_view(const struct rec_ctx *g_rec, int slot) {
    if (slot == 8) return S.rt_has_dview ? &S.rt_dview : NULL;
    return S.rt_has_cview[slot] ? &S.rt_cview[slot] : NULL;
}
static int dlm_att_used(const struct rec_ctx *g_rec, int slot) {
    if (!P_att[slot].im) return 0;
    if (slot == 8) return P_da.imageView != VK_NULL_HANDLE;
    return slot < S.ncol && P_ca[slot].imageView != VK_NULL_HANDLE;
}
void vk_dlm_pass_begin(void) {   // pass_commit: the pass's targets are resolved and its scale chosen (any thread)
    struct rec_ctx *const g_rec = rec_cur();
    const uint64_t words[4] = {(uint64_t)S.pass_w << 32 | S.pass_h, (uint64_t)P_att[0].fmt << 32 | P_att[8].fmt, (uint64_t)S.ncol, (uint64_t)pass_scale};
    const uint64_t bit = dlm_hash(words, sizeof words) & 255;
    int multisampled = 0;
    for (int i = 0; i < 9; i++) multisampled |= dlm_att_used(g_rec, i) && P_att[i].im->samples != 1;
    pthread_mutex_lock(&g_dlm.track_mu);
    g_dlm.tr.sig[bit >> 6] |= 1ull << (bit & 63);
    g_dlm.tr.passes++;
    g_dlm.tr.worker_passes += g_wk != 0;
    g_dlm.tr.msaa_passes += (uint32_t)multisampled;
    if (P_att[8].im && S.pass_w != S.pass_h && (uint64_t)S.pass_w * S.pass_h > (uint64_t)g_dlm.tr.scene_w * g_dlm.tr.scene_h) {
        g_dlm.tr.scene_w = S.pass_w;
        g_dlm.tr.scene_h = S.pass_h;
        g_dlm.tr.scene_scale = (uint32_t)pass_scale;
        g_dlm.tr.has_vp = 0;
    }
    pthread_mutex_unlock(&g_dlm.track_mu);
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine()) return;
    g_dlm.pass.nvs = 0;
    g_dlm.pass.nrd = 0;
    g_dlm.pass.first = 1;
    dlm_event("pass");
    DLM(",\"w\":%u,\"h\":%u,\"ps\":%d,\"ra\":[%d,%d,%u,%u],\"att\":[", S.pass_w, S.pass_h, pass_scale, P_ri.renderArea.offset.x, P_ri.renderArea.offset.y,
        P_ri.renderArea.extent.width, P_ri.renderArea.extent.height);
    int listed = 0;
    for (int i = 0; i < 9; i++) {
        if (!dlm_att_used(g_rec, i)) continue;
        const vkimg_t *im = P_att[i].im;
        const view_t *v = dlm_att_view(g_rec, i);
        DLM("%s{\"slot\":%d,\"i\":%llu,\"v\":%u,\"fmt\":%u,\"load\":%d,\"lv\":%u,\"ly\":%u,\"w\":%u,\"h\":%u}", listed++ ? "," : "", i,
            (unsigned long long)im->residency_id, dlm_res(im), P_att[i].fmt, (int)(i == 8 ? P_da.loadOp : P_ca[i].loadOp), v && v->set_levels ? v->base_level : 0,
            v && v->set_layers ? v->min_layer : 0, P_att[i].w, P_att[i].h);
    }
    DLM("]}");
    dlm_end();
}
void vk_dlm_pass_end(void) {   // vk_end_pass, after the pass's last command (any thread)
    struct rec_ctx *const g_rec = rec_cur();
    pthread_mutex_lock(&g_dlm.track_mu);
    g_dlm.tr.draws += (uint32_t)g_pass_draws;
    if (P_att[8].im && S.pass_w == g_dlm.tr.scene_w && S.pass_h == g_dlm.tr.scene_h && g_pass_draws && !g_dlm.tr.has_vp) {
        g_dlm.tr.vp[0] = g_bc.vp.x;
        g_dlm.tr.vp[1] = g_bc.vp.y;
        g_dlm.tr.vp[2] = g_bc.vp.width;
        g_dlm.tr.vp[3] = g_bc.vp.height;
        g_dlm.tr.has_vp = 1;
    }
    pthread_mutex_unlock(&g_dlm.track_mu);
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine()) return;
    g_dlm.seq++;
    dlm_event("pass_end");
    DLM(",\"draws\":%llu}", (unsigned long long)g_pass_draws);
    dlm_end();
    if (!g_dlm.detail) return;
    for (int i = 0; i < 9; i++) {
        if (!dlm_att_used(g_rec, i)) continue;
        vkimg_t *im = P_att[i].im;
        const view_t *v = dlm_att_view(g_rec, i);
        (void)dlm_sample(im, pass_scale == 2 && im->scaled ? im->scaled : im, v && v->set_levels ? v->base_level : 0, v && v->set_layers ? v->min_layer : 0, "att", (unsigned)i);
    }
    dlm_sample_reads();
}
void vk_dlm_present(vkimg_t *im) {   // vk_pd_present: the image handed to the screen
    if (!im || g_dlm.init != 1) return;
    pthread_mutex_lock(&g_dlm.track_mu);
    g_dlm.tr.present_w = im->w;
    g_dlm.tr.present_h = im->h;
    pthread_mutex_unlock(&g_dlm.track_mu);
    if (g_vk_dlm < DLM_CAPTURE || !dlm_mine()) return;
    g_dlm.seq++;
    const uint32_t ver = dlm_res(im);
    DLM("{\"k\":\"present\",\"f\":%llu,\"q\":%llu,\"i\":%llu,\"v\":%u,\"w\":%u,\"h\":%u,\"fmt\":%d,\"twin_valid\":%u}", (unsigned long long)g_tex_frame,
        (unsigned long long)g_dlm.seq, (unsigned long long)im->residency_id, ver, im->w, im->h, (int)im->fmt, im->scaled_valid);
    dlm_end();
    if (!g_dlm.detail || !dlm_sample_new(im->residency_id, ver)) return;
    const int own = !vk_sub_open();   // as the frame-generation capture beside this hook
    if (own) mtl_sub_begin();
    (void)dlm_sample(im, im->scaled_valid && im->scaled ? im->scaled : im, 0, 0, "present", 0);
    if (own) mtl_sub_commit();
}

// ---- the per-present step: readbacks, the track line, and what the next frame records
static void dlm_status(void) {
    char path[1024];
    if (snprintf(path, sizeof path, "%s/status.txt", g_dlm.dir) >= (int)sizeof path) return;
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "phase=%s set=%d auto=%d frame=%llu\n", dlm_phase_name[g_dlm.phase], g_dlm.set, g_dlm.set_auto, (unsigned long long)g_tex_frame);
    fclose(f);
}
static int dlm_clean(void) {
    const dlm_health_t *h = &g_dlm.h;
    return !h->ring_overflow && !h->dropped_records && !h->worker_hooks && !h->samples_failed && !g_dlm.writer_failed;
}
static void dlm_health(const char *why) {
    const dlm_health_t *h = &g_dlm.h;
    DLM("{\"k\":\"health\",\"why\":\"%s\",\"set\":%d,\"auto\":%d,\"complete\":%d,\"f\":%llu,\"lines\":%llu,\"dropped_records\":%llu,\"ring_overflow\":%llu,"
        "\"ring_overflow_bytes\":%llu,\"worker_hooks\":%llu,\"foreign_writes\":%llu,\"ver_evicted\":%llu,\"writer_failed\":%d,\"blobs\":%llu,\"blob_bytes\":%llu,"
        "\"blob_dedup\":%llu,\"blob_budget\":%llu,\"uniform_unread\":%llu,\"samples_asked\":%llu,\"samples_done\":%llu,\"samples_failed\":%llu,"
        "\"samples_pending\":%d,\"ir_asked\":%llu,\"ir_done\":%llu,\"ir_failed\":%llu,\"ir_overflow\":%llu,\"pipe_overflow\":%llu,\"capture_frames\":%llu,"
        "\"detail_frames\":%llu,\"track_frames\":%llu,\"motion\":[%d,%d,%d],\"sample_skip\":{",
        why, g_dlm.set, g_dlm.set_auto, dlm_clean(), (unsigned long long)g_tex_frame, (unsigned long long)h->lines, (unsigned long long)h->dropped_records,
        (unsigned long long)h->ring_overflow, (unsigned long long)h->ring_overflow_bytes, (unsigned long long)h->worker_hooks,
        (unsigned long long)h->foreign_writes, (unsigned long long)h->ver_evicted, g_dlm.writer_failed, (unsigned long long)h->blobs,
        (unsigned long long)h->blob_bytes, (unsigned long long)h->blob_dedup, (unsigned long long)h->blob_budget, (unsigned long long)h->uniform_unread,
        (unsigned long long)h->samples_asked, (unsigned long long)h->samples_done, (unsigned long long)h->samples_failed, g_dlm.npending,
        (unsigned long long)h->ir_asked, (unsigned long long)h->ir_done, (unsigned long long)h->ir_failed, (unsigned long long)h->ir_overflow,
        (unsigned long long)h->pipe_overflow, (unsigned long long)h->capture_frames, (unsigned long long)h->detail_frames, (unsigned long long)h->track_frames,
        g_dlm.set_motion[0], g_dlm.set_motion[1], g_dlm.set_motion[2]);
    for (int i = 0; i < DLM_SKIP_REASONS; i++) DLM("%s\"%s\":%llu", i ? "," : "", dlm_skip_name[i], (unsigned long long)h->sample_skip[i]);
    DLM("}}");
    dlm_end();
    dlm_out_flush();
}
static void dlm_track_line(uint64_t now) {
    pthread_mutex_lock(&g_dlm.track_mu);
    const dlm_track_t tr = g_dlm.tr;
    memset(&g_dlm.tr, 0, sizeof g_dlm.tr);
    pthread_mutex_unlock(&g_dlm.track_mu);
    const uint64_t sig = tr.sig[0] ^ (tr.sig[1] << 13 | tr.sig[1] >> 51) ^ (tr.sig[2] << 29 | tr.sig[2] >> 35) ^ (tr.sig[3] << 43 | tr.sig[3] >> 21);
    g_dlm.auto_run = sig == g_dlm.auto_sig ? g_dlm.auto_run + 1 : 1;
    g_dlm.auto_sig = sig;
    g_dlm.msaa_passes = tr.msaa_passes;
    g_dlm.h.track_frames++;
    DLM("{\"k\":\"track\",\"f\":%llu,\"t\":%llu,\"mode\":%d,\"detail\":%d,\"phase\":\"%s\",\"set\":%d,\"serial\":%d,\"sig\":\"%016llx\",\"passes\":%u,\"draws\":%u,"
        "\"worker_passes\":%u,\"msaa_passes\":%u,\"scene\":[%u,%u,%u],\"present\":[%u,%u],\"moved\":%d",
        (unsigned long long)g_tex_frame, (unsigned long long)(now - g_dlm.t0), g_vk_dlm, g_dlm.detail, dlm_phase_name[g_dlm.phase],
        g_dlm.phase == DLM_P_TRACK ? 0 : g_dlm.set, g_vk_dlm_serial, (unsigned long long)sig, tr.passes, tr.draws, tr.worker_passes, tr.msaa_passes, tr.scene_w, tr.scene_h,
        tr.scene_scale, tr.present_w, tr.present_h, g_dlm.cam_moved);
    if (tr.has_vp) {
        DLM(",\"vp\":");
        dlm_floats(tr.vp, 4);
    }
    if (tr.dlss_evals) {
        DLM(",\"dlss\":{\"evals\":%u,\"resets\":%u,\"in\":[%d,%d],\"out\":[%d,%d],\"jitter\":", tr.dlss_evals, tr.dlss_resets, tr.dlss_in[0], tr.dlss_in[1],
            tr.dlss_out[0], tr.dlss_out[1]);
        dlm_floats(tr.dlss_jitter, 2);
        DLM("}");
    }
    DLM("}");
    dlm_end();
}
static int dlm_trigger_taken(void) {
    if (g_tex_frame % 6) return 0;
    FILE *f = fopen(g_dlm.trigger, "rb");
    if (!f) return 0;
    fclose(f);
    remove(g_dlm.trigger);
    return 1;
}
// A scene the run has not captured yet whose passes stayed the same for a while: a short capture without the player.
static int dlm_auto_due(void) {
    if (g_dlm.sets_auto == DLM_SETS_AUTO || g_dlm.auto_run != DLM_AUTO_STABLE) return 0;
    if (g_tex_frame - g_dlm.last_set_frame < DLM_AUTO_GAP) return 0;
    for (int i = 0; i < g_dlm.nauto_seen; i++) if (g_dlm.auto_seen[i] == g_dlm.auto_sig) return 0;
    if (g_dlm.nauto_seen < 32) g_dlm.auto_seen[g_dlm.nauto_seen++] = g_dlm.auto_sig;
    return 1;
}
static void dlm_set_begin(int is_auto) {
    g_dlm.set++;
    g_dlm.set_auto = is_auto;
    if (is_auto) g_dlm.sets_auto++;
    else g_dlm.sets_manual++;
    g_dlm.phase = DLM_P_GUARD;
    g_dlm.guard_left = 2;
    g_dlm.ncam = 0;
    g_dlm.cam_ref_taken = 0;
    g_dlm.cam_moved = 0;
    g_dlm.set_motion[0] = g_dlm.set_motion[1] = g_dlm.set_motion[2] = -1;
    g_dlm.set_bytes0 = g_dlm.stream_bytes[DLM_STREAM_LINES] + g_dlm.stream_bytes[DLM_STREAM_BLOBS];
    memset(g_dlm.samp_set, 0, sizeof g_dlm.samp_set);
    if (!is_auto && g_dlm.nauto_seen < 32) g_dlm.auto_seen[g_dlm.nauto_seen++] = g_dlm.auto_sig;
    VKLOG("dlssmap: capture set %d (%s) begins after present %llu", g_dlm.set, is_auto ? "automatic" : "trigger", (unsigned long long)g_tex_frame);
}
static void dlm_pictures(void) {   // the existing pass dump (DM_VK_PASSDUMP), armed once per triggered set, into the set's own folder
    char path[1024];
    if (snprintf(path, sizeof path, "%s/pics_set%d", g_dlm.dir, g_dlm.set) >= (int)sizeof path) return;
    if (g_dlm.msaa_passes) {   // the pass dump copies a pass's first colour target whatever its sample count: not valid for a multisampled one
        DLM("{\"k\":\"pics\",\"set\":%d,\"skip\":\"msaa\",\"msaa_passes\":%u}", g_dlm.set, g_dlm.msaa_passes);
        dlm_end();
        return;
    }
    mkdir(path);
    setenv("NXN1X_PASSDUMP_DIR", path, 1);
    setenv("DM_VK_PASSDUMP", "1", 1);
    DLM("{\"k\":\"pics\",\"set\":%d,\"armed_f\":%llu,\"dir\":\"pics_set%d\"}", g_dlm.set, (unsigned long long)g_tex_frame, g_dlm.set);
    dlm_end();
}
static void dlm_ir_step(void) {
    for (int n = 0; n < DLM_IR_PER_PRESENT && g_dlm.ir_done < g_dlm.ir_n; n++) {
        const int i = g_dlm.ir_done++;
        struct nvn_eden_shader *eden = vk_shader_eden(g_dlm.ir_key[i]);
        const int ok = eden ? nvn_eden_dump_ir(eden, &g_eden_q, g_dlm.ir_key[i]) : 0;   // (the existing listing: nvn2_ir_<key>.txt in the log folder)
        if (ok) g_dlm.h.ir_done++;
        else g_dlm.h.ir_failed++;
        DLM("{\"k\":\"ir\",\"key\":\"%016llx\",\"st\":%u,\"ok\":%d,\"file\":\"nvn2_ir_%016llx.txt\"}", (unsigned long long)g_dlm.ir_key[i], g_dlm.ir_stage[i], ok,
            (unsigned long long)g_dlm.ir_key[i]);
        dlm_end();
    }
}
static enum dlm_phase dlm_phase_next(uint64_t waited) {
    const uint64_t ms = 1000000ull;
    const int over_budget = g_dlm.stream_bytes[DLM_STREAM_LINES] + g_dlm.stream_bytes[DLM_STREAM_BLOBS] - g_dlm.set_bytes0 > DLM_SET_BYTE_BUDGET;
    const int frames = g_dlm.phase_idx + 1;
    switch (g_dlm.phase) {
    case DLM_P_TRACK:
        if (g_dlm.sets_manual < DLM_SETS_MANUAL && dlm_trigger_taken()) dlm_set_begin(0);
        else if (dlm_auto_due()) dlm_set_begin(1);
        return g_dlm.phase;
    case DLM_P_GUARD:
        if (--g_dlm.guard_left > 0) return DLM_P_GUARD;
        return g_dlm.set_auto ? DLM_P_AUTO : DLM_P_STILL;
    case DLM_P_STILL:
        return frames >= DLM_STILL_FRAMES || over_budget ? DLM_P_WAIT_ROTATE : DLM_P_STILL;
    case DLM_P_WAIT_ROTATE:   // the camera has to be moving after the ready time, not at its first twitch
        if (!g_dlm.cam_ref_taken && waited > DLM_ROTATE_READY_MS * ms) dlm_cam_take_ref();
        if (!(g_dlm.cam_ref_taken && g_dlm.cam_moved) && waited <= DLM_ROTATE_LATEST_MS * ms) return DLM_P_WAIT_ROTATE;
        g_dlm.set_motion[0] = g_dlm.cam_moved;
        return DLM_P_ROTATE;
    case DLM_P_ROTATE:
        return frames >= DLM_MOVE_FRAMES || over_budget ? DLM_P_WAIT_WALK : DLM_P_ROTATE;
    case DLM_P_WAIT_WALK:   // the player reads the next step and stops turning first
        if (!g_dlm.cam_ref_taken && waited > DLM_WALK_READY_MS * ms) dlm_cam_take_ref();
        if (!(g_dlm.cam_ref_taken && g_dlm.cam_moved) && waited <= DLM_WALK_LATEST_MS * ms) return DLM_P_WAIT_WALK;
        g_dlm.set_motion[1] = g_dlm.cam_moved;
        return DLM_P_WALK;
    case DLM_P_WALK:
        return frames >= DLM_MOVE_FRAMES || over_budget ? DLM_P_WAIT_OBJECT : DLM_P_WALK;
    case DLM_P_WAIT_OBJECT:   // an object's motion is not in the camera's block: a fixed wait
        if (!g_dlm.cam_ref_taken && waited > DLM_OBJECT_READY_MS * ms) dlm_cam_take_ref();
        if (waited <= DLM_OBJECT_WAIT_MS * ms) return DLM_P_WAIT_OBJECT;
        g_dlm.set_motion[2] = g_dlm.cam_moved;
        return DLM_P_OBJECT;
    case DLM_P_OBJECT:
        return frames >= DLM_MOVE_FRAMES || over_budget ? DLM_P_DRAIN : DLM_P_OBJECT;
    case DLM_P_AUTO:
        return frames >= DLM_AUTO_FRAMES || over_budget ? DLM_P_DRAIN : DLM_P_AUTO;
    case DLM_P_DRAIN:
        dlm_ir_step();
        if (g_dlm.npending || g_dlm.ir_done < g_dlm.ir_n || frames < 2) return DLM_P_DRAIN;
        dlm_health("set_end");
        VKLOG("dlssmap: capture set %d ended at present %llu (%s)", g_dlm.set, (unsigned long long)g_tex_frame, dlm_clean() ? "complete" : "INCOMPLETE");
        g_dlm.last_set_frame = g_tex_frame;
        return DLM_P_TRACK;
    default:
        return DLM_P_TRACK;
    }
}
// Which frames of a phase record everything (the others keep events and the camera's blocks only).
static int dlm_detail_frame(enum dlm_phase phase, int i) {
    switch (phase) {
    case DLM_P_STILL: return i < 3 || i == 16 || i == 17;
    case DLM_P_ROTATE: case DLM_P_WALK: case DLM_P_OBJECT: return i >= 1 && i <= 3;
    case DLM_P_AUTO: return i == 1 || i == 2;
    default: return 0;
    }
}
// What the next frame is, decided at the present that ends this one.
static void dlm_step(uint64_t now) {
    const enum dlm_phase before = g_dlm.phase;
    const enum dlm_phase next = dlm_phase_next(now - g_dlm.phase_t0);
    if (next == before && g_dlm.phase == before) {
        g_dlm.phase_idx++;
    } else {
        if (g_dlm.phase == before) g_dlm.phase = next;   // (dlm_set_begin sets the guard phase itself)
        g_dlm.phase_idx = 0;
        g_dlm.phase_t0 = now;
        g_dlm.cam_moved = 0;
        if (g_dlm.phase == DLM_P_STILL) dlm_pictures();
        if (g_dlm.phase == DLM_P_WAIT_ROTATE || g_dlm.phase == DLM_P_WAIT_WALK || g_dlm.phase == DLM_P_WAIT_OBJECT) g_dlm.cam_ref_taken = 0;
        dlm_status();
    }
    const enum dlm_phase p = g_dlm.phase;
    const int capturing = p == DLM_P_STILL || p == DLM_P_ROTATE || p == DLM_P_WALK || p == DLM_P_OBJECT || p == DLM_P_AUTO;
    g_dlm.detail = dlm_detail_frame(p, g_dlm.phase_idx);
    g_vk_dlm_serial = p != DLM_P_TRACK && p != DLM_P_DRAIN;
    g_dlm.cam_watch = g_vk_dlm_serial && !g_dlm.set_auto;
    g_vk_dlm = capturing ? DLM_CAPTURE : DLM_TRACK;
}
static int dlm_buf_make(dlm_buf *b, size_t cap) {
    b->p = malloc(cap);
    b->cap = cap;
    b->n = 0;
    b->bad = 0;
    return b->p != NULL;
}
static int dlm_open_files(void) {
    static const char *const name[DLM_STREAMS] = {"dlssmap.jsonl", "blobs.bin", "samples.bin"};
    int ok = 1;
    for (int s = 0; s < DLM_STREAMS; s++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", g_dlm.dir, name[s]);
        g_dlm.file[s] = fopen(path, "wb");
        ok &= g_dlm.file[s] != NULL;
    }
    return ok;
}
static void dlm_manifest(void) {
    char device[sizeof V.props.deviceName];
    snprintf(device, sizeof device, "%s", V.props.deviceName);
    for (char *c = device; *c; c++) if (*c == '"' || *c == '\\' || (unsigned char)*c < 0x20) *c = ' ';
    DLM("{\"k\":\"manifest\",\"schema\":%d,\"module\":\"sw1\",\"title\":\"%016llx\",\"built\":\"%s %s\",\"device\":\"%s\",\"vendor\":%u,\"sdk_nvn2\":%d,"
        "\"scale2x\":%d,\"grid\":[%d,%d],\"start_frame\":%llu,\"limits\":{\"still\":%d,\"move\":%d,\"auto\":%d,\"sets\":[%d,%d],\"blob_max\":%d,"
        "\"array_elems\":%d}}",
        DLM_SCHEMA, (unsigned long long)nvnh_title_id(), __DATE__, __TIME__, device, V.props.vendorID, dm_sdk_ounce() != 0, vk_scale2x_on(),
        DLM_GRID_X, DLM_GRID_Y, (unsigned long long)g_tex_frame, DLM_STILL_FRAMES, DLM_MOVE_FRAMES, DLM_AUTO_FRAMES, DLM_SETS_MANUAL, DLM_SETS_AUTO,
        DLM_BLOB_MAX, DLM_ARRAY_ELEMS);
    dlm_end();
}
static void dlm_init(void) {
    g_dlm.init = -1;
    const char *on = getenv("NXN1X_DLSSMAP");
    const char *dir = getenv("NXN1X_DLSSMAP_DIR");
    if (!on || !*on || *on == '0') return;
    if (!dir || !*dir || strlen(dir) >= sizeof g_dlm.dir) {
        VKLOG("dlssmap: NXN1X_DLSSMAP_DIR is not set (or too long): nothing is recorded");
        return;
    }
    snprintf(g_dlm.dir, sizeof g_dlm.dir, "%s", dir);
    const char *trigger = getenv("NXN1X_DLSSMAP_TRIGGER");
    if (trigger && *trigger && strlen(trigger) < sizeof g_dlm.trigger) snprintf(g_dlm.trigger, sizeof g_dlm.trigger, "%s", trigger);
    else snprintf(g_dlm.trigger, sizeof g_dlm.trigger, "%s/capture.trigger", dir);
    g_dlm.ring = malloc(DLM_RING_BYTES);
    g_dlm.ver = calloc((size_t)1 << DLM_VER_BITS, sizeof *g_dlm.ver);
    g_dlm.blob = calloc(DLM_BLOB_SLOTS, sizeof *g_dlm.blob);
    int ok = g_dlm.ring && g_dlm.ver && g_dlm.blob && dlm_open_files();
    ok = ok && dlm_buf_make(&g_dlm.out, DLM_OUT_BYTES) && dlm_buf_make(&g_dlm.pre, DLM_CUR_BYTES) && dlm_buf_make(&g_dlm.cur, DLM_CUR_BYTES) &&
         dlm_buf_make(&g_dlm.tex, DLM_CUR_BYTES);
    pthread_mutex_init(&g_dlm.ring_mu, NULL);
    pthread_mutex_init(&g_dlm.ver_mu, NULL);
    pthread_mutex_init(&g_dlm.track_mu, NULL);
    pthread_cond_init(&g_dlm.ring_cv, NULL);
    if (!ok || pthread_create(&g_dlm.writer, NULL, dlm_writer_main, NULL)) {
        VKLOG("dlssmap: could not open %s or start the writer: nothing is recorded", g_dlm.dir);
        return;
    }
    g_dlm.t0 = tick();
    g_dlm.owner = pthread_self();
    g_dlm.init = 1;
    dlm_manifest();
    dlm_status();
    g_vk_dlm = DLM_TRACK;
    VKLOG("dlssmap: recording into %s (NXN1X_DLSSMAP, log only); a capture starts when %s appears", g_dlm.dir, g_dlm.trigger);
}
void vk_dlm_poll(uint64_t done_fence) {   // vk_pass_dump_poll, every present
    if (!g_dlm.init) dlm_init();
    if (g_dlm.init != 1) return;
    g_dlm.owner = pthread_self();
    const uint64_t now = tick();
    const int was_capture = g_vk_dlm >= DLM_CAPTURE;
    const enum dlm_phase phase_before = g_dlm.phase;
    dlm_stage_seal();
    dlm_readback(done_fence);
    dlm_track_line(now);
    if (was_capture) {
        g_dlm.h.capture_frames++;
        g_dlm.h.detail_frames += g_dlm.detail != 0;
        DLM("{\"k\":\"mark\",\"f\":%llu,\"set\":%d,\"detail\":%d,\"frame_lines\":%llu,\"blob_bytes\":%llu,\"sample_bytes\":%llu}", (unsigned long long)g_tex_frame,
            g_dlm.set, g_dlm.detail, (unsigned long long)g_dlm.frame_lines, (unsigned long long)g_dlm.stream_bytes[DLM_STREAM_BLOBS],
            (unsigned long long)g_dlm.stream_bytes[DLM_STREAM_SAMPLES]);
        dlm_end();
    }
    dlm_step(now);
    g_dlm.frame_lines = 0;
    g_dlm.frame_blob_bytes = 0;
    g_dlm.cam_pass_key = 0;
    g_dlm.bt_id = 0;
    memset(g_dlm.sampled, 0, sizeof g_dlm.sampled);
    if (g_dlm.phase == DLM_P_TRACK && !(g_tex_frame % DLM_HEALTH_EVERY)) dlm_health("periodic");
    const int set_moved = g_dlm.phase != phase_before || g_dlm.phase == DLM_P_DRAIN;   // a set's last lines are on disk before the player is told it ended
    if (was_capture || set_moved || !(g_tex_frame % 120)) dlm_out_flush();
}
#else
int g_vk_dlm;
int g_vk_dlm_serial;
void vk_dlm_image_write(vkimg_t *im, int upload) { (void)im; (void)upload; }
void vk_dlm_op(int op, const uint8_t *a) { (void)op; (void)a; }
void vk_dlm_pass_begin(void) {}
void vk_dlm_pass_end(void) {}
void vk_dlm_present(vkimg_t *im) { (void)im; }
void vk_dlm_dlss_result(int result, int eligible) { (void)result; (void)eligible; }
void vk_dlm_poll(uint64_t done_fence) { (void)done_fence; }
#endif
