// Serialized by g_sub_mu. A wait applies to the rest of this queue only.
// Keep the submit's pinned command storage until its last piece is replayed.
typedef struct event_job {
    s46_job j;
    int pos, cancelled;
    uint8_t *cursor;
    volatile uint32_t *word;
    uint32_t mode, target;
    struct event_job *next;
} event_job;
static event_job *event_jobs;

// The display backend has one ticket stream. Keep its order, but never
// block the replay thread: a later submit on another queue may signal us.
// Only the last outstanding submit on the presenting queue is a dependency.
// Queue order guarantees all its predecessors have committed by then.
typedef void (*event_present_fn)(const s46_job *, const tex_t *);
typedef struct event_present {
    s46_job job;
    tex_t image;
    uint64_t after;
    int cancelled;
    event_present_fn send;
    struct event_present *next;
} event_present;
static event_present *event_presents;

static void ev_present(const s46_job *j, const tex_t *t, event_present_fn send) {
    uint64_t after = 0;
    for (event_job *p = event_jobs; p; p = p->next)
        if (p->j.serial == j->serial) after = p->j.api;
    if (!after && !event_presents) {
        send(j, t);
        return;
    }
    event_present **slot = &event_presents;
    while (*slot) slot = &(*slot)->next;
    event_present *p = calloc(1, sizeof *p);
    if (!p) die("NVN event present");
    p->job = *j;
    p->image = *t;
    p->after = after;
    p->send = send;
    *slot = p;
}

static void ev_flush_presents(void) {
    while (event_presents && !event_presents->after) {
        event_present *p = event_presents;
        event_presents = p->next;
        p->send(&p->job, p->cancelled ? NULL : &p->image);
        free(p);
    }
}

extern uint64_t vk_fence_next(void);
typedef struct event_write {
    volatile uint32_t *word;
    uint64_t fence;
    uint32_t value;
    struct event_write *next;
} event_write;
static event_write *event_writes;
static int ev_predicate(uint32_t value, uint32_t mode, uint32_t target) {
    return mode == NVN_EVENT_WAIT_MODE_GEQUAL_WRAP ? (value - target) < 0x80000000u : value == target;
}
static event_write *ev_lookup(volatile uint32_t *word) {
    const uint64_t done = vk_fence_done();
    event_write **p = &event_writes;
    while (*p) {
        event_write *e = *p;
        if (e->fence <= done) { *p = e->next; free(e); }
        else if (e->word == word) return e;
        else p = &e->next;
    }
    return NULL;
}
static uint32_t ev_current(volatile uint32_t *word) {
    event_write *e = ev_lookup(word);
    return e ? e->value : __atomic_load_n(word, __ATOMIC_ACQUIRE);
}
static void ev_publish(volatile uint32_t *word, uint32_t mode, uint32_t value) {
    event_write *e = ev_lookup(word);
    if (mode == NVN_EVENT_SIGNAL_MODE_ADD) value += e ? e->value : __atomic_load_n(word, __ATOMIC_ACQUIRE);
    if (!e) {
        e = malloc(sizeof *e);
        if (!e) die("NVN event write");
        e->word = word; e->next = event_writes; event_writes = e;
    }
    e->value = value; e->fence = vk_fence_next();
    for (event_job *p = event_jobs; p; p = p->next)
        if (p->word == word && ev_predicate(value, p->mode, p->target)) p->word = NULL;
}
// All queue continuations ultimately use the same Vulkan queue. Its next
// submission is ordered after the writes satisfying this wait. CPU visibility
// of the event still follows completion in gfx_vk_core.c.
static uint64_t replay_lists(const s46_job *j, uint64_t *lists, int count, int marked, uint64_t *clock) {
    // Synchronous submits can also race a registration on another thread.
    atomic_store(&g_replaying_job, j->api);
    mtl_tex_job_begin(j->api);
    mtl_queue_activate(j->serial);
    mtl_set_queue_origin_lower_left(j->ll);
    g_nvn_fs_ticket = j->api; g_nvn_fs_skip = marked;
    mtl_sub_begin();
    if (clock) { uint64_t n = now_ns(); g_s46_rd[3] += n - *clock; *clock = n; }
    nvn_ft_poll();
    mtl_sub_index(lists, count);
    if (clock) { uint64_t n = now_ns(); g_s46_rd[4] += n - *clock; *clock = n; }
    for (int i = 0; i < count; i++) {
        mtl_exec_rest(lists + i + 1, count - i - 1);
        mtl_exec((const uint8_t *)(uintptr_t)lists[i]);
    }
    mtl_exec_rest(NULL, 0);
    if (clock) { uint64_t n = now_ns(); g_s46_rd[5] += n - *clock; *clock = n; }
    uint64_t f = mtl_sub_commit();
    g_nvn_fs_skip = 0;
    atomic_store(&g_replaying_job, 0);
    return f;
}
// Split a host list at the unsatisfied wait. Only the host-owned OP_PIECE view changes.
static int ev_advance(event_job *p, uint64_t *clock) {
    s46_job *j = &p->j;
    int first = p->pos;
    uint64_t *lists = first ? j->h + first : j->h;
    uint64_t original = first < j->n ? *lists : 0;
    // Rebase just the first list for this replay. Restore its allocation
    // address before returning so nvn_submit_free always owns the original.
    if (p->cursor) *lists = (uintptr_t)p->cursor;
    for (; p->pos < j->n; p->pos++) {
        uint8_t *start = (uint8_t *)(uintptr_t)j->h[p->pos];
        for (uint8_t *at = start; ; at += 24) {
            op_hdr hdr; memcpy(&hdr, at, 8);
            if (hdr.op != OP_PIECE) break;
            p_piece piece; memcpy(&piece, at + 8, 16);
            const uint8_t *base = (const uint8_t *)(uintptr_t)piece.addr;
            op_hdr op;
            nvn_event_index *events = &j->events;
            for (uint64_t off = 0; ; off += op.size) {
                if (events->indexed) {
                    if (events->next == events->count || events->items[events->next].piece != at) break;
                    // A previous wait may have advanced this piece's base.
                    off = (uintptr_t)events->items[events->next++].record - piece.addr;
                }
                if (off >= piece.len || nvn_piece_next(base + off, piece.len - off, &op) <= 0) break;
                if ((op.op != OP_SIGNAL_EVENT && op.op != OP_WAIT_EVENT) || op.size != 24) continue;
                volatile uint32_t *word; uint32_t mode, value;
                memcpy(&word, base + off + 8, 8);
                memcpy(&mode, base + off + 16, 4);
                memcpy(&value, base + off + 20, 4);
                if (!word) continue;
                if (op.op == OP_SIGNAL_EVENT) { ev_publish(word, mode, value); continue; }
                if (ev_predicate(ev_current(word), mode, value)) continue;
                p->word = word; p->target = value; p->mode = mode;
                op_hdr end = { OP_END, 8 }, saved;
                uint8_t *cut = at + (off ? 24 : 0);
                memcpy(&saved, cut, 8); memcpy(cut, &end, 8);
                if (off) memcpy(at + 16, &off, 8);
                int count = p->pos - first + (cut != start);
                if (count) replay_lists(j, lists, count, 1, clock);
                memcpy(cut, &saved, 8);
                piece.addr += off + op.size;
                piece.len -= off + op.size;
                memcpy(at + 8, &piece, 16);
                p->cursor = piece.len ? at : at + 24;
                *lists = original;
                return 0;
            }
        }
    }
    // A wait ticket is a queue position, not a GPU submission. Its
    // predecessor and this queue's earlier commands have now committed.
    uint64_t f = j->wait_api ? mtl_last_fence() : replay_lists(j, lists, j->n - first, 1, clock);
    if (first < j->n) *lists = original;
    api_committed(j->api, f);
    // A prefix at an unsatisfied wait must not release the image. Hand it
    // off here, before the next ready command list can change the image.
    if (event_presents) {
        for (event_present *q = event_presents; q; q = q->next)
            if (q->after == j->api) q->after = 0;
        ev_flush_presents();
    }
    free(j->events.items); if (j->h) nvn_submit_free(j->n, j->h);
    return 1;
}
// Only the oldest pending job on each queue may advance. Recheck earlier
// queues after every prefix, including a prefix ending in another wait.
static void ev_pump(uint64_t *clock) {
    for (;;) {
        event_job **slot = &event_jobs;
        while (*slot) {
            event_job *p = *slot, *prior = event_jobs;
            while (prior != p && prior->j.serial != p->j.serial) prior = prior->next;
            const uint64_t after = p->j.wait_api;
            if (prior == p && (!after || !nvn_pending_reader(after - 1, after)) &&
                (!p->word || ev_predicate(ev_current(p->word), p->mode, p->target))) break;
            slot = &p->next;
        }
        if (!*slot) break;
        event_job *p = *slot;
        p->word = NULL;
        if (ev_advance(p, clock)) { *slot = p->next; free(p); }
    }
    atomic_store(&g_event_pending, event_jobs != NULL);
}
static void replay_submit(s46_job j, int async, uint64_t *clock) {
    if (!j.wait_api) nvn_cap_submit(j.n, j.h);
    if (!j.wait_api && !atomic_load(&g_event_waits)) {
        uint64_t f = replay_lists(&j, j.h, j.n, async, clock);
        api_committed(j.api, f);
        free(j.events.items); nvn_submit_free(j.n, j.h);
        return;
    }
    // FenceSync must already name its submit when a synchronous caller
    // returns with some commands still waiting on a different queue.
    if (!async) for (int i = 0; i < j.n; i++) s46_mark((const uint8_t *)(uintptr_t)j.h[i], NULL, 0, j.api);
    event_job **tail = &event_jobs;
    while (*tail) tail = &(*tail)->next;
    *tail = calloc(1, sizeof **tail);
    if (!*tail) die("NVN event queue");
    (*tail)->j = j;
    atomic_store(&g_event_pending, 1);
    ev_pump(clock);
}
static void ev_resume(void) {
    dm_host_mutex_lock(&g_sub_mu);
    if (event_jobs) {
        dm_host_work++; mtl_prepare(); dm_host_work--;
        gfx_enter();
        ev_pump(NULL);
        gfx_leave();
    }
    pthread_mutex_unlock(&g_sub_mu);
}
static uint64_t ev_forget(uint64_t serial) {
    uint64_t discarded = 0;
    event_job **slot = &event_jobs;
    while (*slot) {
        event_job *p = *slot;
        if (serial && p->j.serial != serial && !p->cancelled) { slot = &p->next; continue; }
        if (serial) {
            // Never release a dependent draw or present as if a discarded
            // producer had written its result. Leave unrelated queues live.
            for (event_job *q = p->next; q; q = q->next)
                if (q->j.serial == p->j.serial || q->j.wait_api == p->j.api) q->cancelled = 1;
            for (event_present *q = event_presents; q; q = q->next) {
                if (q->after != p->j.api) continue;
                q->cancelled = 1;
                q->after = 0;
            }
        }
        if (serial) LOG("[RED] queue finalized with an outstanding event wait (submit %llu)", (unsigned long long)p->j.api);
        *slot = p->next;
        api_committed(p->j.api, mtl_last_fence());
        free(p->j.events.items); if (p->j.h) nvn_submit_free(p->j.n, p->j.h);
        free(p);
    }
    atomic_store(&g_event_pending, event_jobs != NULL);
    if (serial) {
        ev_lookup(NULL);   // retire completed writes
        // An invalidated queue must not display an unfinished image. Keep
        // its ticket ordered, using the backend's no-image completion.
        for (event_present *p = event_presents; p; p = p->next) {
            if (p->job.serial != serial) continue;
            p->cancelled = 1;
            p->after = 0;
        }
        if (event_presents && !event_presents->after) {
            gfx_enter();
            ev_flush_presents();
            gfx_leave();
        }
    } else {
        // The host's zero-serial drain is the last replay before guest RAM is unmapped.
        while (event_writes) {
            event_write *w = event_writes;
            event_writes = w->next;
            free(w);
        }
        while (event_presents) {
            event_present *p = event_presents;
            event_presents = p->next;
            free(p);
            discarded++;
        }
        atomic_store(&g_event_waits, 0);
    }
    return discarded;
}
