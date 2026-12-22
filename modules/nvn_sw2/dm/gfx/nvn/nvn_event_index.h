#pragma once
#include <stdint.h>
#include <stdlib.h>

// Host piece headers are private to a submit. The referenced records are
// pinned until its final continuation. Keep locations, never event values.
typedef struct { const uint8_t *piece, *record; } nvn_event_location;
typedef struct {
    nvn_event_location *items;
    size_t count, capacity, next;
    int indexed;
} nvn_event_index;

static inline void nvn_event_note(nvn_event_index *index, const uint8_t *piece, const uint8_t *record) {
    if (!index->indexed) return;
    if (index->count == index->capacity) {
        size_t cap = index->capacity ? 2 * index->capacity : 4;
        if (cap < index->capacity || cap > SIZE_MAX / sizeof *index->items) { index->indexed = 0; return; }
        void *items = realloc(index->items, cap * sizeof *index->items);
        if (!items) { index->indexed = 0; return; }
        index->items = items;
        index->capacity = cap;
    }
    index->items[index->count++] = (nvn_event_location){piece, record};
}
