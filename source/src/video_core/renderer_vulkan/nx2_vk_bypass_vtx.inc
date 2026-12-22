// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 Vulkan bypass, diagnostics build only: vertex and index ranges (included by nx2_vk_bypass_diag.inc after
// nx2_vk_bypass_life.inc). Galaxy 12-11: three device losses at three different ordinary draws, no freed resource in use, and a burst of
// BR X18 jump-table traps in a size-summing loop just before the loss. If the game's CPU-written vertex/index data is wrong, a draw reads
// past its buffers. At each game submission this reads the indices of every recorded draw from the mapped index buffer and checks the
// highest vertex each draw reaches against the bound vertex buffers' sizes (the pipeline's strides and attribute ends). Nothing here
// changes what the game's calls do.

constexpr u32 VertexBindings = 32;
constexpr u64 RangeWarnings = 16;

struct VertexLayout {
    std::array<u32, VertexBindings> stride{};
    std::array<u32, VertexBindings> attribute_end{};   // the highest byte an attribute of the binding reads in one element
    std::array<bool, VertexBindings> instanced{};
    std::array<bool, VertexBindings> used{};
    bool dynamic_stride{};
};

struct VertexBinding {
    u64 buffer{};
    u64 offset{};
};

struct DrawCheck {
    u64 marker{};
    u64 pipeline{};
    bool indexed{};
    u64 index_buffer{};
    u64 index_offset{};
    VkIndexType index_type{};
    u32 first{};   // first index or first vertex
    u32 count{};
    s32 vertex_offset{};
    u32 instances{};
    u32 first_instance{};
    std::array<VertexBinding, VertexBindings> vertex{};
};

struct VtxCmd {
    u64 index_buffer{};
    u64 index_offset{};
    VkIndexType index_type{};
    std::array<VertexBinding, VertexBindings> vertex{};
    std::vector<DrawCheck> draws;
};

struct VtxState {
    std::unordered_map<u64, VertexLayout> layouts;   // pipeline -> vertex input
    std::unordered_map<u64, VtxCmd> commands;
    std::unordered_map<u64, std::pair<u64, u64>> buffers;   // buffer -> size, memory offset
    std::unordered_map<u64, u64> map_base;                 // memory -> host address of its byte 0 while mapped
    u64 draws_checked{};
    u64 draws_unreadable{};   // index buffer not in mapped memory
    u64 index_overruns{};
    u64 vertex_overruns{};
};
VtxState g_vtx;

// ---- all below: g_diag.mutex held ----
void VtxBeginLocked(u64 cmd) {
    g_vtx.commands[cmd] = VtxCmd{};
}

void VtxLayoutLocked(u64 pipeline, const VkGraphicsPipelineCreateInfo& info) {
    VertexLayout layout{};
    if (info.pDynamicState != nullptr) {
        for (u32 i = 0; i < info.pDynamicState->dynamicStateCount; ++i) {
            const VkDynamicState d = info.pDynamicState->pDynamicStates[i];
            layout.dynamic_stride |= d == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE || d == VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
        }
    }
    if (const VkPipelineVertexInputStateCreateInfo* input = info.pVertexInputState; input != nullptr) {
        for (u32 i = 0; i < input->vertexBindingDescriptionCount; ++i) {
            const VkVertexInputBindingDescription& b = input->pVertexBindingDescriptions[i];
            if (b.binding < VertexBindings) {
                layout.stride[b.binding] = b.stride;
                layout.instanced[b.binding] = b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
            }
        }
        for (u32 i = 0; i < input->vertexAttributeDescriptionCount; ++i) {
            const VkVertexInputAttributeDescription& a = input->pVertexAttributeDescriptions[i];
            if (a.binding < VertexBindings) {
                layout.used[a.binding] = true;
                layout.attribute_end[a.binding] =
                    (std::max)(layout.attribute_end[a.binding], a.offset + static_cast<u32>(vkuFormatTexelBlockSize(a.format)));
            }
        }
    }
    g_vtx.layouts[pipeline] = layout;
}

void VtxBindIndexLocked(u64 cmd, u64 buffer, u64 offset, VkIndexType type) {
    VtxCmd& c = g_vtx.commands[cmd];
    c.index_buffer = buffer;
    c.index_offset = offset;
    c.index_type = type;
}

void VtxBindVertexLocked(u64 cmd, u32 first, u32 count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
    VtxCmd& c = g_vtx.commands[cmd];
    for (u32 i = 0; i < count && first + i < VertexBindings; ++i) {
        c.vertex[first + i] = VertexBinding{reinterpret_cast<u64>(buffers[i]), offsets[i]};
    }
}

void VtxDrawLocked(u64 cmd, u64 marker, u64 pipeline, bool indexed, u32 first, u32 count, s32 vertex_offset, u32 instances,
                   u32 first_instance) {
    VtxCmd& c = g_vtx.commands[cmd];
    c.draws.push_back(DrawCheck{marker, pipeline, indexed, c.index_buffer, c.index_offset, c.index_type, first, count, vertex_offset, instances,
                                first_instance, c.vertex});
}

void VtxBufferLocked(u64 buffer, u64 size) {
    g_vtx.buffers[buffer] = {size, 0};
}

void VtxBufferMemoryLocked(u64 buffer, u64 offset) {
    g_vtx.buffers[buffer].second = offset;
}

void VtxMapLocked(u64 memory, u64 base) {
    if (base == 0) {
        g_vtx.map_base.erase(memory);
    } else {
        g_vtx.map_base[memory] = base;
    }
}

// The host address of a buffer's byte 0, or 0 when its memory is not mapped
u64 BufferHostLocked(u64 buffer) {
    const auto object = g_life.objects.find(buffer);
    const auto info = g_vtx.buffers.find(buffer);
    if (object == g_life.objects.end() || info == g_vtx.buffers.end()) {
        return 0;
    }
    const auto base = g_vtx.map_base.find(object->second.memory);
    return base != g_vtx.map_base.end() ? base->second + info->second.second : 0;
}

u64 BufferSizeLocked(u64 buffer) {
    const auto it = g_vtx.buffers.find(buffer);
    return it != g_vtx.buffers.end() ? it->second.first : 0;
}

// The highest index a draw reads (restart values skipped); false when the indices cannot be read
bool MaxIndexLocked(const DrawCheck& d, u64& max_index) {
    const u64 size = d.index_type == VK_INDEX_TYPE_UINT32 ? 4 : d.index_type == VK_INDEX_TYPE_UINT8_EXT ? 1 : 2;
    const u64 buffer_size = BufferSizeLocked(d.index_buffer);
    const u64 end = d.index_offset + (u64{d.first} + d.count) * size;
    if (buffer_size != 0 && end > buffer_size) {
        const u64 n = ++g_vtx.index_overruns;
        if (n <= RangeWarnings) {
            LOG_WARNING(Render_Vulkan, "nx2vk vtx: marker #{} reads indices to byte {} of a {}-byte index buffer {:#x} [#{}]", d.marker, end, buffer_size,
                        d.index_buffer, n);
        }
        return false;
    }
    const u64 host = BufferHostLocked(d.index_buffer);
    if (host == 0) {
        ++g_vtx.draws_unreadable;
        return false;
    }
    const u64 restart = size == 4 ? 0xFFFFFFFFULL : size == 2 ? 0xFFFFULL : 0xFFULL;
    max_index = 0;
    const u8* p = reinterpret_cast<const u8*>(host + d.index_offset + u64{d.first} * size);
    for (u32 i = 0; i < d.count; ++i) {
        u64 v = 0;
        std::memcpy(&v, p + i * size, size);
        if (v != restart) {
            max_index = (std::max)(max_index, v);
        }
    }
    return true;
}

void CheckDrawLocked(const DrawCheck& d) {
    const auto layout = g_vtx.layouts.find(d.pipeline);
    if (layout == g_vtx.layouts.end() || layout->second.dynamic_stride || d.count == 0) {
        return;
    }
    u64 max_vertex = u64{d.first} + d.count - 1;
    if (d.indexed) {
        u64 max_index = 0;
        if (!MaxIndexLocked(d, max_index)) {
            return;
        }
        max_vertex = static_cast<u64>(static_cast<s64>(max_index) + d.vertex_offset);
    }
    ++g_vtx.draws_checked;
    const VertexLayout& l = layout->second;
    for (u32 b = 0; b < VertexBindings; ++b) {
        if (!l.used[b]) {
            continue;
        }
        const u64 element = l.instanced[b] ? u64{d.first_instance} + (d.instances != 0 ? d.instances - 1 : 0) : max_vertex;
        const u64 need = d.vertex[b].offset + element * l.stride[b] + l.attribute_end[b];
        const u64 have = BufferSizeLocked(d.vertex[b].buffer);
        if (have == 0 || need <= have) {
            continue;
        }
        const u64 n = ++g_vtx.vertex_overruns;
        if (n <= RangeWarnings) {
            LOG_WARNING(Render_Vulkan,
                        "nx2vk vtx: marker #{} pipeline {:#x} binding {} reads to byte {} of a {}-byte vertex buffer {:#x} ({} {}, stride {}, "
                        "attribute end {}, offset {}) [#{}]",
                        d.marker, d.pipeline, b, need, have, d.vertex[b].buffer, l.instanced[b] ? "instance" : "vertex", element, l.stride[b],
                        l.attribute_end[b], d.vertex[b].offset, n);
        }
    }
}

void VtxSubmitLocked(u64 cmd) {
    const auto it = g_vtx.commands.find(cmd);
    if (it == g_vtx.commands.end()) {
        return;
    }
    for (const DrawCheck& d : it->second.draws) {
        CheckDrawLocked(d);
    }
}

void LogVertexRanges() {
    LOG_CRITICAL(Render_Vulkan, "nx2vk vtx: draws checked {}, not readable {}, index buffer overruns {}, vertex buffer overruns {}",
                 g_vtx.draws_checked, g_vtx.draws_unreadable, g_vtx.index_overruns, g_vtx.vertex_overruns);
}
