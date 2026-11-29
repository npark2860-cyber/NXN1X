// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "common/settings.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/drawdiff.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/texture_cache.h"

namespace Vulkan {
namespace {
using Maxwell = Tegra::Engines::Maxwell3D::Regs;
using DrawState = Tegra::Engines::Maxwell3D::DrawManager::State;

bool Mapped(Tegra::MemoryManager& memory, GPUVAddr address, u64 size) {
    return size && address && size - 1 <= std::numeric_limits<u64>::max() - address &&
           memory.IsWithinGPUAddressRange(address + size - 1) &&
           memory.IsFullyMappedRange(address, size);
}

std::span<const u8> Captured(const auto& ranges, DAddr address, size_t size) {
    for (const auto& range : ranges) {
        if (address >= range.address) {
            const u64 offset = address - range.address;
            if (offset <= range.bytes.size() && size <= range.bytes.size() - offset) {
                return std::span<const u8>{range.bytes}.subspan(offset, size);
            }
        }
    }
    return {};
}

void RecordIndices(dd_record* record, const dd_draw& draw, const DrawState& state,
                   Tegra::MaxwellDeviceMemoryManager& memory, BufferCache& buffers,
                   const auto& ranges) {
    if (!draw.indexed || !draw.args_known || !draw.count) {
        return;
    }
    if (draw.index_bits == DD_UNKNOWN) {
        dd_note(record, "index format unavailable");
        return;
    }
    const u32 bits = static_cast<u32>(draw.index_bits);
    const u32 element_size = bits / 8;
    const u64 offset = static_cast<u64>(draw.first_index) * element_size;
    const u64 size = static_cast<u64>(draw.count) * element_size;
    const u32 restart = UINT32_MAX >> (32 - bits);

    if (!state.inline_index_draw_indexes.empty()) {
        const auto& inlined = state.inline_index_draw_indexes;
        if (offset <= inlined.size() && size <= inlined.size() - offset) {
            dd_indices(record, inlined.data() + offset, size, bits, draw.restart != 0, restart);
        } else {
            dd_note(record, "inline index range exceeds its binding");
        }
        return;
    }
    const auto& binding = buffers.IndexBinding();
    if (!binding.device_addr || offset > binding.size || size > binding.size - offset) {
        dd_note(record, "index bytes exceed the synchronized Vulkan source binding");
        return;
    }
    const DAddr address = binding.device_addr + offset;
    const auto snapshot = Captured(ranges, address, size);
    if (!snapshot.empty()) {
        dd_indices(record, snapshot.data(), snapshot.size(), bits, draw.restart != 0, restart);
        return;
    }
    if (buffers.IsRegionGpuModified(address, size)) {
        dd_note(record, "index bytes unavailable for the complete draw");
        return;
    }
    std::array<u8, 16384> chunk;
    for (size_t consumed = 0; consumed < size;) {
        const size_t n = std::min(chunk.size(), size - consumed);
        memory.ReadBlockUnsafe(address + consumed, chunk.data(), n);
        dd_indices(record, chunk.data(), n, bits, draw.restart != 0, restart);
        consumed += n;
    }
}

void RecordVertexInputs(dd_record* record, const GraphicsPipeline& pipeline, const Maxwell& regs,
                        const Device& device, const BufferCache& buffers, bool native_turing) {
    std::array<bool, Maxwell::NumVertexArrays> used{};
    const auto& inputs = pipeline.NvnStageInfos()[0].loads;
    for (u32 location = 0; location < regs.vertex_attrib_format.size(); ++location) {
        const auto& attribute = regs.vertex_attrib_format[location];
        if (!inputs.Generic(location) || attribute.constant ||
            attribute.size == Maxwell::VertexAttribute::Size::Invalid) {
            continue;
        }
        const u32 stream = attribute.buffer;
        used[stream] = true;
        dd_attribute(record, location, stream,
                     MaxwellToVK::VertexFormat(device, attribute.type, attribute.size),
                     attribute.offset, attribute.SizeInBytes());
    }
    for (u32 slot = 0; slot < used.size(); ++slot) {
        if (!used[slot]) {
            continue;
        }
        const auto& stream = regs.vertex_streams[slot];
        const auto& binding = buffers.VertexBinding(slot);
        const u64 start = stream.Address();
        const u64 limit = regs.vertex_stream_limits[slot].Address();
        const s64 guest_size = !stream.IsEnabled() ? 0
                               : native_turing     ? s64(regs.NativeVertexStreamSize(slot))
                               : limit >= start    ? s64(limit - start + 1)
                                                   : DD_UNKNOWN;
        const s64 divisor =
            regs.vertex_stream_instances.IsInstancingEnabled(slot) ? stream.frequency : 0;
        s64 actual_size = binding.size;
        if (pipeline.PullsVertices()) {
            // The pulling table carries its shader-side range instead of using a Vulkan vertex
            // binding.
            actual_size = guest_size;
        } else if (binding.size && !device.IsExtExtendedDynamicStateSupported()) {
            actual_size = DD_WHOLE;
        }
        dd_stream(record, slot, stream.stride, divisor, guest_size, actual_size);
        dd_stream_rate(record, slot, regs.vertex_stream_instances.IsInstancingEnabled(slot));
    }
}

// Query provenance and uniform bindings use Maxwell device addresses, so GPU VA aliases agree.
void RecordUniforms(dd_record* record, unsigned stage, unsigned trace_stage,
                    const Shader::Info& info, const VideoCommon::GraphicsUniformSpans& uploads,
                    BufferCache& buffers, Tegra::MaxwellDeviceMemoryManager& memory,
                    const auto& ranges) {
    std::vector<u8> bytes;
    for (const auto& desc : info.constant_buffer_descriptors) {
        for (u32 element = 0; element < desc.count; ++element) {
            const u32 bank = desc.index + element;
            if (bank >= VideoCommon::NUM_GRAPHICS_UNIFORM_BUFFERS) {
                dd_note(record, "uniform bank exceeds the renderer binding table");
                continue;
            }
            const auto& binding = buffers.GraphicsUniformBinding(stage, bank);
            const u32 size = std::min(binding.size, info.constant_buffer_used_sizes[bank]);
            const auto upload = uploads[stage][bank];
            const char* source = bank < 3                                            ? "driver"
                                 : bank == 17 && Settings::CurrentProgramIsSwitch2() ? "push"
                                                                                     : "game";
            auto contents = Captured(ranges, binding.device_addr, size);
            if (size && upload.size() == size) {
                contents = upload;
            } else if (contents.empty() && size && binding.device_addr &&
                       !buffers.IsRegionGpuModified(binding.device_addr, size)) {
                bytes.resize(size);
                memory.ReadBlockUnsafe(binding.device_addr, bytes.data(), bytes.size());
                contents = bytes;
            } else if (contents.empty() && size) {
                dd_note(record, "uniform bytes unavailable");
            }
            dd_cbuf(record, trace_stage, bank, size, contents.data(), contents.size(), source);
            if (binding.device_addr && size) {
                dd_queries_for_buffer(record, trace_stage, bank, binding.device_addr, size,
                                      contents.data(), contents.size());
            }
        }
    }
}

s64 ViewType(Shader::TextureType type) {
    using Type = Shader::TextureType;
    switch (type) {
    case Type::Color1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case Type::Color2D:
    case Type::Color2DRect:
        return VK_IMAGE_VIEW_TYPE_2D;
    case Type::Color3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case Type::ColorCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case Type::ColorArray1D:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Type::ColorArray2D:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case Type::ColorArrayCube:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case Type::Buffer:
        return DD_UNKNOWN;
    }
    return DD_UNKNOWN;
}

void RecordTextures(dd_record* record, u32 stage, u32 trace_stage, const Shader::Info& info,
                    Tegra::Engines::Maxwell3D& engine, Tegra::MemoryManager& memory,
                    TextureCache& textures, BufferCache& buffers, const Device& device) {
    const auto& regs = engine.regs;
    const auto& cbufs = engine.state.shader_stages[stage].const_buffers;
    const bool via_header = regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding;
    u32 ordinal{};
    const auto read_word = [&](u32 bank, u32 offset, u32& word) {
        if (bank >= cbufs.size()) {
            return false;
        }
        const auto& cb = cbufs[bank];
        if (!cb.enabled || offset > cb.size || cb.size - offset < sizeof(word) ||
            !Mapped(memory, cb.address + offset, sizeof(word))) {
            return false;
        }
        word = memory.Read<u32>(cb.address + offset);
        return true;
    };
    const auto collect = [&](const auto& descriptors, bool sampled) {
        for (const auto& desc : descriptors) {
            for (u32 i = 0; i < desc.count; ++i) {
                const u32 binding = ordinal++;
                const u32 array_offset = i << desc.size_shift;
                u32 raw;
                if (!read_word(desc.cbuf_index, desc.cbuf_offset + array_offset, raw)) {
                    dd_note(record, "texture handle source is unavailable");
                    continue;
                }
                if constexpr (requires { desc.has_secondary; }) {
                    if (desc.has_secondary) {
                        u32 rhs;
                        if (!read_word(desc.secondary_cbuf_index,
                                       desc.secondary_cbuf_offset + array_offset, rhs)) {
                            dd_note(record, "secondary texture handle source is unavailable");
                            continue;
                        }
                        raw = (raw << desc.shift_left) | (rhs << desc.secondary_shift_left);
                    }
                }
                const auto [tic, tsc] = Tegra::Texture::TexturePair(raw, via_header);
                const s64 sampler = sampled ? static_cast<s64>(tsc) : DD_UNKNOWN;
                const u64 handle = sampled ? tic | (static_cast<u64>(tsc) << 20) : tic;
                if (tic > regs.tex_header.limit) {
                    dd_texture(record, trace_stage, binding, handle, sampler, DD_UNKNOWN,
                               DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN,
                               DD_UNKNOWN);
                    continue;
                }
                const auto& view = textures.GetImageView(tic);
                if (!view.gpu_addr) {
                    dd_texture(record, trace_stage, binding, handle, sampler, DD_UNKNOWN,
                               DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN,
                               DD_UNKNOWN);
                    continue;
                }
                const auto kind = view.IsBuffer() ? FormatType::Buffer : FormatType::Optimal;
                auto pixel_format = view.format;
                if constexpr (requires { desc.format; }) {
                    pixel_format = PixelFormatFromImageFormat(desc.format).value_or(pixel_format);
                }
                VkFormat format =
                    MaxwellToVK::SurfaceFormat(device, kind, true, pixel_format).format;
                s64 view_type = DD_UNKNOWN;
                s64 layers = view.range.extent.layers;
                if constexpr (requires { desc.type; }) {
                    view_type = ViewType(desc.type);
                    switch (view_type) {
                    case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
                    case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
                    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
                        break;
                    case VK_IMAGE_VIEW_TYPE_CUBE:
                        layers = sampled ? 6 : 1;
                        break;
                    default:
                        layers = 1;
                        break;
                    }
                    if constexpr (requires { desc.is_depth; }) {
                        if (!view.Handle(desc.type)) {
                            dd_texture(record, trace_stage, binding, handle, sampler, DD_UNKNOWN,
                                       DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN,
                                       view_type);
                            dd_note(record, "sampled descriptor selected the null image view");
                            continue;
                        }
                        const bool compare = desc.is_depth && !view.SupportsDepthComparison() &&
                                             tsc <= regs.tex_sampler.limit &&
                                             textures.GetSampler(tsc, false)->HasDepthComparison();
                        format = view.BoundViewFormat(format, desc.type, compare);
                    }
                }
                const bool scaled = !view.IsBuffer() && view.IsRescaled();
                const auto& resolution = Settings::values.resolution_info;
                const u32 width = scaled ? resolution.ScaleUp(view.size.width) : view.size.width;
                const u32 height = scaled ? resolution.ScaleUp(view.size.height) : view.size.height;
                dd_texture(record, trace_stage, binding, handle, sampler, width, height,
                           view.size.depth, format, view.range.extent.levels, layers, view_type);
                if (view.IsBuffer()) {
                    const size_t size = view.BufferSize();
                    if (size && size <= DD_MAX_TEXTURE_HASH_BYTES &&
                        Mapped(memory, view.gpu_addr, size) &&
                        memory.IsContinuousRange(view.gpu_addr, size)) {
                        const auto address = memory.GpuToCpuAddress(view.gpu_addr);
                        if (address && !buffers.IsRegionGpuModified(*address, size)) {
                            std::vector<u8> contents(size);
                            memory.ReadBlockUnsafe(view.gpu_addr, contents.data(), size);
                            dd_texture_bytes(record, trace_stage, binding, contents.data(), size);
                        }
                    }
                }
            }
        }
    };
    collect(info.texture_buffer_descriptors, false);
    collect(info.image_buffer_descriptors, false);
    collect(info.texture_descriptors, true);
    collect(info.image_descriptors, false);
}

void RecordRenderState(dd_record* record, const Maxwell& regs, const Device& device,
                       const Framebuffer& targets, const TextureCache& textures) {
    dd_state(record, "depth_test", regs.depth_test_enable != 0);
    dd_state(record, "depth_write", regs.depth_write_enabled != 0);
    dd_state(record, "depth_func", MaxwellToVK::DepthComparisonOp(regs.depth_test_func));
    dd_state(record, "stencil_test", regs.stencil_enable != 0);
    const auto& front = regs.stencil_front_op;
    const bool separate = regs.stencil_two_side_enable != 0;
    const auto& back = separate ? regs.stencil_back_op : front;
    dd_state(record, "stencil_front_func", MaxwellToVK::ComparisonOp(front.func));
    dd_state(record, "stencil_front_fail", MaxwellToVK::StencilOp(front.fail));
    dd_state(record, "stencil_front_pass", MaxwellToVK::StencilOp(front.zpass));
    dd_state(record, "stencil_front_depth_fail", MaxwellToVK::StencilOp(front.zfail));
    dd_state(record, "stencil_front_ref", regs.stencil_front_ref);
    dd_state(record, "stencil_front_mask", regs.stencil_front_func_mask);
    dd_state(record, "stencil_front_write_mask", regs.stencil_front_mask);
    dd_state(record, "stencil_back_func", MaxwellToVK::ComparisonOp(back.func));
    dd_state(record, "stencil_back_fail", MaxwellToVK::StencilOp(back.fail));
    dd_state(record, "stencil_back_pass", MaxwellToVK::StencilOp(back.zpass));
    dd_state(record, "stencil_back_depth_fail", MaxwellToVK::StencilOp(back.zfail));
    dd_state(record, "stencil_back_ref", separate ? regs.stencil_back_ref : regs.stencil_front_ref);
    dd_state(record, "stencil_back_mask",
             separate ? regs.stencil_back_func_mask : regs.stencil_front_func_mask);
    dd_state(record, "stencil_back_write_mask",
             separate ? regs.stencil_back_mask : regs.stencil_front_mask);
    dd_state(record, "cull_mode",
             regs.gl_cull_test_enabled ? MaxwellToVK::CullFace(regs.gl_cull_face)
                                       : VK_CULL_MODE_NONE);
    const auto front_face = MaxwellToVK::FrontFace(regs.gl_front_face);
    dd_state(record, "front_face", static_cast<u32>(front_face) ^ (regs.window_origin.flip_y != 0));
    using Clip = Maxwell::ViewportClipControl::GeometryClip;
    const auto clip = regs.viewport_clip_control.geometry_clip.Value();
    dd_state(record, "depth_clamp",
             clip != Clip::Passthrough && clip != Clip::FrustumXYZ && clip != Clip::FrustumZ);
    dd_state(record, "rasterizer_discard", !regs.rasterize_enable);
    const auto& key = targets.RenderPassKeyBase();
    const auto& bindings = textures.CurrentRenderTargets();
    const auto target = [&](int slot, VideoCommon::ImageViewId id, VkFormat format) {
        if (!id) {
            dd_target(record, slot, DD_UNKNOWN, DD_UNKNOWN, format);
            return;
        }
        const auto& view = textures.GetImageView(id);
        const auto& resolution = Settings::values.resolution_info;
        const u32 width =
            bindings.is_rescaled ? resolution.ScaleUp(view.size.width) : view.size.width;
        const u32 height =
            bindings.is_rescaled ? resolution.ScaleUp(view.size.height) : view.size.height;
        dd_target(record, slot, width, height,
                  view.BoundViewFormat(format, Shader::TextureType::Buffer, false));
    };
    for (u32 slot = 0; slot < key.color_formats.size(); ++slot) {
        if (key.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        const auto format =
            MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, key.color_formats[slot])
                .format;
        target(slot, bindings.color_buffer_ids[slot], format);
        FixedPipelineState::BlendingAttachment blend{};
        blend.Refresh(regs, slot);
        const u32 mask =
            blend.mask_r | (blend.mask_g << 1) | (blend.mask_b << 2) | (blend.mask_a << 3);
        if (blend.enable) {
            dd_blend(record, slot, 1, MaxwellToVK::BlendFactor(blend.SourceRGBFactor()),
                     MaxwellToVK::BlendFactor(blend.DestRGBFactor()),
                     MaxwellToVK::BlendEquation(blend.EquationRGB()),
                     MaxwellToVK::BlendFactor(blend.SourceAlphaFactor()),
                     MaxwellToVK::BlendFactor(blend.DestAlphaFactor()),
                     MaxwellToVK::BlendEquation(blend.EquationAlpha()), mask);
        } else {
            dd_blend(record, slot, 0, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN, DD_UNKNOWN,
                     DD_UNKNOWN, mask);
        }
    }
    if (key.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        const auto format =
            MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, key.depth_format).format;
        target(-1, bindings.depth_buffer_id, format);
    }
}
} // namespace

bool GraphicsPipeline::DrawDiffViewportIndexed() const noexcept {
    const auto& hashes = ShaderHashes();
    if (IsMeshPipeline() || (!hashes[0] && !hashes[1])) {
        return true;
    }
    for (size_t stage = 0; stage + 1 < stage_infos.size(); ++stage) {
        const auto& info = stage_infos[stage];
        if (info.stores[Shader::IR::Attribute::ViewportIndex] ||
            info.stores[Shader::IR::Attribute::ViewportMask] || info.stores_indexed_attributes ||
            info.passthrough.mask.any()) {
            return true;
        }
    }
    return false;
}

VkFormat ImageView::BoundViewFormat(VkFormat requested, Shader::TextureType type,
                                    bool compare_depth) const noexcept {
    if (!slot_images || !image_handle) {
        return requested;
    }
    const auto& image = (*slot_images)[image_id];
    if (compare_depth && !image.IsRescaled() && depth_compare_twin && !depth_compare_twin->failed &&
        depth_compare_twin->source == image.Handle() &&
        depth_compare_twin->views[static_cast<size_t>(type)]) {
        return VK_FORMAT_D32_SFLOAT;
    }
    return image.AllowsViewFormat(requested) ? requested : image.KeptViewFormats().front();
}

bool RasterizerVulkan::ReadDrawDiffBytes(DAddr address, std::span<u8> out) {
    if (out.empty()) {
        return true;
    }
    std::scoped_lock lock{buffer_cache.mutex};
    if (!buffer_cache.IsRegionGpuModified(address, out.size())) {
        device_memory.ReadBlockUnsafe(address, out.data(), out.size());
        return true;
    }
    // A diagnostic copy must not publish GPU-written data back into guest memory.
    constexpr size_t chunk_limit = 1U << 20;
    while (!out.empty()) {
        const size_t prefix = address % 4;
        const size_t size = std::min(out.size(), chunk_limit - prefix);
        const u32 transfer = static_cast<u32>((prefix + size + 3) & ~size_t{3});
        const auto [source, offset] = buffer_cache.ObtainCPUBuffer(
            address - prefix, transfer, VideoCommon::ObtainBufferSynchronize::FullSynchronize,
            VideoCommon::ObtainBufferOperation::DoNothing);
        if (!source || !source->Handle() || offset > source->SizeBytes() ||
            transfer > source->SizeBytes() - offset) {
            return false;
        }
        if (drawdiff_staging_size < transfer) {
            const VkBufferCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = transfer,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            try {
                drawdiff_staging = memory_allocator.CreateBuffer(info, MemoryUsage::Download);
            } catch (const std::exception&) {
                drawdiff_staging_size = 0;
                return false;
            }
            drawdiff_staging_size = transfer;
        }
        if (!drawdiff_staging.IsHostVisible()) {
            return false;
        }
        source->MarkUsage(offset, transfer);
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([src = source->Handle(), dst = *drawdiff_staging, offset,
                          transfer](vk::CommandBuffer cmd) {
            const VkMemoryBarrier before{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            };
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, before);
            cmd.CopyBuffer(src, dst, VkBufferCopy{offset, 0, transfer});
            const VkMemoryBarrier after{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                after);
        });
        scheduler.Finish();
        if (!drawdiff_staging.IsHostCoherent()) {
            drawdiff_staging.Invalidate();
        }
        std::memcpy(out.data(), drawdiff_staging.Mapped().data() + prefix, size);
        address += size;
        out = out.subspan(size);
    }
    return true;
}

void RasterizerVulkan::SnapshotDrawDiffInputs(const GraphicsPipeline& pipeline, bool indexed,
                                              std::span<const dd_draw> indirect) {
    drawdiff_ranges.clear();
    const auto snapshot = [this](DAddr address, size_t size) {
        if (!address || !size || !buffer_cache.IsRegionGpuModified(address, size) ||
            !Captured(drawdiff_ranges, address, size).empty()) {
            return;
        }
        DrawDiffRange range{address, std::vector<u8>(size)};
        if (ReadDrawDiffBytes(address, range.bytes)) {
            drawdiff_ranges.push_back(std::move(range));
        }
    };
    for (size_t stage = 0; stage < pipeline.NvnStageInfos().size(); ++stage) {
        const auto& info = pipeline.NvnStageInfos()[stage];
        for (const auto& desc : info.constant_buffer_descriptors) {
            for (u32 i = 0; i < desc.count; ++i) {
                const u32 bank = desc.index + i;
                if (bank < VideoCommon::NUM_GRAPHICS_UNIFORM_BUFFERS) {
                    const auto& binding = buffer_cache.GraphicsUniformBinding(stage, bank);
                    snapshot(binding.device_addr,
                             std::min(binding.size, info.constant_buffer_used_sizes[bank]));
                }
            }
        }
    }
    const auto& state = maxwell3d->draw_manager.draw_state;
    if (!indexed || !state.inline_index_draw_indexes.empty()) {
        return;
    }
    const auto indices = [&](u64 first, u64 count) {
        const u64 element = state.index_buffer.FormatSizeInBytes();
        const u64 offset = first * element;
        const u64 size = count * element;
        const GPUVAddr start = state.index_buffer.StartAddress();
        const auto physical = gpu_memory->GpuToCpuAddress(start);
        if (physical && offset <= UINT64_MAX - start && Mapped(*gpu_memory, start + offset, size)) {
            snapshot(*physical + offset, size);
        }
    };
    if (indirect.empty()) {
        indices(state.index_buffer.first, state.index_buffer.count);
    } else {
        for (const auto& draw : indirect) {
            if (draw.args_known) {
                indices(draw.first_index, draw.count);
            }
        }
    }
}

void RasterizerVulkan::RecordDrawDiffCommand(const GraphicsPipeline* pipeline, u64 frame,
                                             bool indexed, u32 instances,
                                             const std::vector<dd_draw>* indirect,
                                             const char* skipped, bool before_sync) {
    if (indirect) {
        for (const dd_draw& draw : *indirect) {
            RecordDrawDiff(pipeline, draw, frame, skipped, before_sync);
        }
        return;
    }
    const auto& state = maxwell3d->draw_manager.draw_state;
    dd_draw draw{};
    draw.args_known = 1;
    draw.indexed = indexed;
    draw.count = indexed ? state.index_buffer.count : state.vertex_buffer.count;
    draw.instances = instances;
    draw.first_index = indexed ? state.index_buffer.first : 0;
    draw.first_vertex = indexed ? 0 : state.vertex_buffer.first;
    draw.base_vertex = indexed ? static_cast<s32>(state.base_index) : 0;
    draw.base_instance = state.base_instance;
    RecordDrawDiff(pipeline, draw, frame, skipped, before_sync);
}

void RasterizerVulkan::RecordDrawDiff(const GraphicsPipeline* pipeline, dd_draw draw, u64 frame,
                                      const char* skipped, bool before_sync) {
    const auto& state = maxwell3d->draw_manager.draw_state;
    const auto& regs = maxwell3d->regs;
    draw.index_bits = !draw.indexed ? 0
                      : state.index_buffer.format <= Maxwell::IndexFormat::UnsignedInt
                          ? static_cast<s64>(state.index_buffer.FormatSizeInBytes() * 8)
                          : DD_UNKNOWN;
    if (state.topology <= Maxwell::PrimitiveTopology::Patches) {
        draw.topology = MaxwellToVK::PrimitiveTopology(device, state.topology);
        draw.restart = draw.indexed && PrimitiveRestartEnabled(regs);
    } else {
        draw.topology = DD_UNKNOWN;
        draw.restart = DD_UNKNOWN;
    }
    const auto& keys =
        pipeline ? pipeline->ShaderHashes() : pipeline_cache.CurrentGraphicsShaderHashes();
    const std::unique_ptr<dd_record, decltype(&dd_end)> owner{
        dd_begin(DD_EMU, frame, &draw, keys.data()), &dd_end};
    auto* record = owner.get();
    if (!record) {
        return;
    }
    if (!draw.args_known) {
        dd_note(record, before_sync
                            ? "indirect arguments unavailable before graphics input synchronization"
                            : "indirect arguments unavailable");
    }
    if (skipped) {
        dd_bindings_unavailable(record, skipped);
        return;
    }
    if (pipeline->IsMeshPipeline()) {
        dd_note(record, draw.indirect ? "indirect mesh draw skipped" : "task/mesh workgroup draw");
    }
    RecordIndices(record, draw, state, device_memory, buffer_cache, drawdiff_ranges);
    RecordVertexInputs(record, *pipeline, regs, device, buffer_cache,
                       maxwell3d->GetNativeMacroEngine().native_turing);
    dd_state(record, "viewport_indexed", pipeline->DrawDiffViewportIndexed());
    dd_query_coverage(record, 1);
    const auto& infos = pipeline->NvnStageInfos();
    for (u32 stage = 0; stage < infos.size(); ++stage) {
        const u32 trace_stage = stage == 0 && keys[1] == 0 ? 0 : stage + 1;
        if (!keys[trace_stage]) {
            continue;
        }
        RecordUniforms(record, stage, trace_stage, infos[stage], *drawdiff_uploads, buffer_cache,
                       device_memory, drawdiff_ranges);
        RecordTextures(record, stage, trace_stage, infos[stage], *maxwell3d, *gpu_memory,
                       texture_cache, buffer_cache, device);
    }
    RecordRenderState(record, regs, device, *texture_cache.GetFramebuffer(), texture_cache);
    RecordDrawDiffViewports(record);
}

std::vector<dd_draw> RasterizerVulkan::ReadDrawDiffIndirect(bool allow_gpu_readback) {
    const auto& params = maxwell3d->draw_manager.indirect_state;
    dd_draw unknown{};
    unknown.indexed = params.is_indexed;
    unknown.indirect = 1;
    unknown.count = unknown.instances = unknown.first_index = unknown.first_vertex =
        unknown.base_vertex = unknown.base_instance = DD_UNKNOWN;
    const auto read = [this, allow_gpu_readback](GPUVAddr addr, void* out, size_t size) {
        if (!Mapped(*gpu_memory, addr, size)) {
            return false;
        }
        auto dst = std::span<u8>{static_cast<u8*>(out), size};
        for (const auto& [mapped, bytes] : gpu_memory->GetSubmappedRange(addr, size)) {
            const auto physical = gpu_memory->GpuToCpuAddress(mapped);
            if (!physical ||
                (!allow_gpu_readback && buffer_cache.IsRegionGpuModified(*physical, bytes)) ||
                !ReadDrawDiffBytes(*physical, dst.subspan(mapped - addr, bytes))) {
                return false;
            }
        }
        return true;
    };
    if (params.is_byte_count) {
        u32 bytes{};
        if (!params.stride || !read(params.indirect_start_address, &bytes, sizeof(bytes))) {
            return {unknown};
        }
        dd_draw draw{};
        draw.args_known = 1;
        draw.indirect = 1;
        draw.count = bytes / params.stride;
        draw.instances = 1;
        return {draw};
    }
    u32 count = static_cast<u32>(params.max_draw_counts);
    if (params.include_count) {
        u32 actual{};
        if (!read(params.count_start_address, &actual, sizeof(actual))) {
            return {unknown};
        }
        count = std::min(count, actual);
    }
    const size_t command_size =
        params.is_indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
    if (count &&
        (params.buffer_size < command_size ||
         (count > 1 && (params.stride < command_size ||
                        count - 1 > (params.buffer_size - command_size) / params.stride)))) {
        return {unknown};
    }
    std::vector<dd_draw> draws;
    for (u32 i = 0; i < count; ++i) {
        const u64 offset = static_cast<u64>(i) * params.stride;
        std::array<u32, 5> words{};
        if (offset > UINT64_MAX - params.indirect_start_address ||
            !read(params.indirect_start_address + offset, words.data(), command_size)) {
            draws.push_back(unknown);
            continue;
        }
        dd_draw draw{};
        draw.args_known = 1;
        draw.indexed = params.is_indexed;
        draw.indirect = 1;
        draw.count = words[0];
        draw.instances = words[1];
        draw.first_index = params.is_indexed ? words[2] : 0;
        draw.first_vertex = params.is_indexed ? 0 : words[2];
        draw.base_vertex = params.is_indexed ? std::bit_cast<s32>(words[3]) : 0;
        draw.base_instance = params.is_indexed ? words[4] : words[3];
        draws.push_back(draw);
    }
    return draws;
}
} // namespace Vulkan
