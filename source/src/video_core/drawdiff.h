// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum dd_path { DD_NVN, DD_EMU };
#define DD_UNKNOWN INT64_MIN
#define DD_WHOLE ((int64_t)-1)
#define DD_MAX_TEXTURE_HASH_BYTES (1U << 20)

// Call at frame zero and at each present. Only the returned flag belongs on the hot draw path.
int dd_frame_begin(enum dd_path path, uint64_t frame);
int dd_configured(enum dd_path path);
void dd_session_end(enum dd_path path);

typedef struct dd_record dd_record;
typedef struct dd_draw {
    int indexed, indirect, args_known;
    int64_t count, instances, first_index, first_vertex, base_vertex, base_instance;
    int64_t index_bits, topology, restart; // Vulkan topology, index width in bits
} dd_draw;

// Six Eden hashes in VA, VB, TC, TE, GS, FS order. Inactive stages use zero.
dd_record* dd_begin(enum dd_path path, uint64_t frame, const dd_draw* draw,
                    const uint64_t hashes[6]);
void dd_end(dd_record* record);
void dd_note(dd_record* record, const char* unavailable);
void dd_bindings_unavailable(dd_record* record, const char* reason);
void dd_guest_shader(dd_record* record, unsigned stage, uint64_t key);

// Feed successive chunks of complete little-endian index elements. The writer computes
// min/max, excludes the active restart value, and retains the first eight raw indices.
void dd_indices(dd_record* record, const void* data, size_t bytes, unsigned bits,
                int restart_enabled, uint32_t restart_value);
void dd_attribute(dd_record* record, unsigned location, unsigned stream, int64_t vk_format,
                  int64_t offset, int64_t element_bytes);
// bound_size = DD_WHOLE for a Vulkan binding extending to the end of its backing buffer.
void dd_stream(dd_record* record, unsigned slot, int64_t stride, int64_t divisor,
               int64_t guest_size, int64_t bound_size);
void dd_stream_rate(dd_record* record, unsigned slot, int per_instance);

// Stage indexes follow hashes[]. Banks are Eden hardware numbers (game slot = bank - 3).
// Complete contents and prefix come from the same snapshot. data may be null if unavailable.
void dd_cbuf(dd_record* record, unsigned stage, unsigned bank, int64_t bound_size,
             const void* data, size_t bytes, const char* source);
void dd_query(dd_record* record, unsigned stage, unsigned bank, int64_t byte_offset,
              int64_t value); // one 32-bit report word in this binding; DD_UNKNOWN if unreadable
void dd_query_coverage(dd_record* record, int complete);
// Producers use the same address space for report events and UBO snapshots.
void dd_report_address(enum dd_path path, uint64_t word_address);
void dd_report_overwrite(enum dd_path path, uint64_t address, uint64_t size);
void dd_report_copy(enum dd_path path, uint64_t src, uint64_t dst, uint64_t size);
void dd_queries_for_buffer(dd_record* record, unsigned stage, unsigned bank, uint64_t address,
                           uint64_t bound_size, const void* data, size_t bytes);
void dd_texture(dd_record* record, unsigned stage, unsigned binding, uint64_t handle,
                int64_t sampler, int64_t width, int64_t height, int64_t depth,
                int64_t vk_format, int64_t levels, int64_t layers, int64_t vk_view_type);
void dd_texture_bytes(dd_record* record, unsigned stage, unsigned binding, const void* data,
                      size_t bytes);
void dd_target(dd_record* record, int slot, int64_t width, int64_t height, int64_t vk_format);
// slot -1 is the depth/stencil target. Vulkan enums and sample-space viewport/scissor units.
void dd_state(dd_record* record, const char* name, int64_t value);
void dd_blend(dd_record* record, unsigned slot, int64_t enable, int64_t src_color,
              int64_t dst_color, int64_t color_op, int64_t src_alpha, int64_t dst_alpha,
              int64_t alpha_op, int64_t write_mask);
void dd_viewport(dd_record* record, unsigned slot, double x, double y, double width,
                 double height, double min_depth, double max_depth);
void dd_scissor(dd_record* record, unsigned slot, int64_t x, int64_t y,
                int64_t width, int64_t height);

#ifdef __cplusplus
}
#endif
