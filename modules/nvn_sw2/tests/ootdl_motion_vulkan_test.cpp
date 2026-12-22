// Offline Switch 2 regression. Build with the Vulkan SDK, no game or DLSS runtime needed.
// clang++ -std=c++20 -O2 modules/nvn_sw2/tests/ootdl_motion_vulkan_test.cpp -lvulkan-1 -o build/ootdl_motion_test.exe
#include <vulkan/vulkan.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "../dm/windows/vkgen/ootdl_prep_comp.spv.h"

namespace {
constexpr int W = 160, H = 88, pixels = W * H;
constexpr auto layout = vk::ImageLayout::eGeneral;
constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
constexpr vk::ImageSubresourceRange range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
constexpr vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
constexpr vk::Extent3D extent{W, H, 1};

struct Push {
    float matrix[16], jitter[2];
    int size[2];
    float dz[4];
    int flags;
    float bias;
};
static_assert(sizeof(Push) == 104);

// P * inverse(yaw) * inverse(P) in the shader's row-major convention.
Push pan(float degrees, int flags) {
    const float t = degrees * 0.01745329252f, c = std::cos(t), s = std::sin(t);
    constexpr float fx = 1.2f, a = -1.000008f, b = -0.2000008f;
    return {{c, 0, 0, fx * s, 0, 1, 0, 0, a * s / fx, 0, 1, a * (1 - c), -s / fx, 0, 0, c},
            {},
            {W, H},
            {a, b, -1, 0},
            flags,
            0.65f};
}
} // namespace

int main() {
    const vk::ApplicationInfo app{"SW2 motion test", 1, nullptr, 0, VK_API_VERSION_1_1};
    auto instance = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
    const auto gpu = instance->enumeratePhysicalDevices().at(0);
    const auto families = gpu.getQueueFamilyProperties();
    uint32_t family = 0;
    while (!(families.at(family).queueFlags & vk::QueueFlagBits::eCompute))
        ++family;
    const float priority = 1;
    const vk::DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
    vk::PhysicalDeviceFeatures features{};
    features.shaderStorageImageExtendedFormats = true;
    auto dev =
        gpu.createDeviceUnique(vk::DeviceCreateInfo({}, 1, &queueInfo, 0, nullptr, 0, nullptr, &features));
    const auto queue = dev->getQueue(family, 0);
    const auto types = gpu.getMemoryProperties();
    auto allocate = [&](vk::MemoryRequirements req, vk::MemoryPropertyFlags need) {
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (types.memoryTypes[i].propertyFlags & need) == need)
                return dev->allocateMemoryUnique({req.size, i});
        throw std::runtime_error("No matching memory type");
    };

    const auto r = vk::Format::eR32Sfloat, rgb = vk::Format::eR16G16B16A16Sfloat;
    const vk::Format formats[]{rgb, r, rgb, r, vk::Format::eR16G16Sfloat, vk::Format::eR8Unorm, r, r};
    std::array<vk::UniqueDeviceMemory, 8> memory;
    std::array<vk::UniqueImage, 8> images;
    std::array<vk::UniqueImageView, 8> views;
    auto sampler = dev->createSamplerUnique({});
    std::array<vk::DescriptorImageInfo, 8> infos;
    for (unsigned i = 0; i < 8; ++i) {
        const auto usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
                           (i < 2 ? vk::ImageUsageFlagBits::eSampled : vk::ImageUsageFlagBits::eStorage);
        images[i] = dev->createImageUnique({{},
                                            vk::ImageType::e2D,
                                            formats[i],
                                            extent,
                                            1,
                                            1,
                                            vk::SampleCountFlagBits::e1,
                                            vk::ImageTiling::eOptimal,
                                            usage});
        memory[i] =
            allocate(dev->getImageMemoryRequirements(*images[i]), vk::MemoryPropertyFlagBits::eDeviceLocal);
        dev->bindImageMemory(*images[i], *memory[i], 0);
        views[i] =
            dev->createImageViewUnique({{}, *images[i], vk::ImageViewType::e2D, formats[i], {}, range});
        infos[i] = vk::DescriptorImageInfo(*sampler, *views[i], layout);
    }
    vk::UniqueDeviceMemory host;
    auto buf = dev->createBufferUnique(
        {{},
         32 + 9 * pixels,
         vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst});
    host = allocate(dev->getBufferMemoryRequirements(*buf),
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    dev->bindBufferMemory(*buf, *host, 0);
    const vk::DescriptorBufferInfo stats(*buf, 0, 32);
    const vk::DescriptorPoolSize sizes[]{{vk::DescriptorType::eCombinedImageSampler, 2},
                                         {vk::DescriptorType::eStorageImage, 6},
                                         {vk::DescriptorType::eStorageBuffer, 1}};
    std::array<vk::DescriptorSetLayoutBinding, 9> bindings;
    for (unsigned i = 0; i < 9; ++i)
        bindings[i] = vk::DescriptorSetLayoutBinding(i, sizes[i < 2 ? 0 : i == 8 ? 2 : 1].type, 1, stage);
    auto sl = dev->createDescriptorSetLayoutUnique({{}, bindings});
    auto pool = dev->createDescriptorPoolUnique({{}, 1, 3, sizes});
    auto set = dev->allocateDescriptorSets({*pool, 1, &*sl}).front();
    std::array<vk::WriteDescriptorSet, 9> writes;
    for (unsigned i = 0; i < 9; ++i)
        writes[i] = vk::WriteDescriptorSet(set, i, 0, 1, bindings[i].descriptorType,
                                           i < 8 ? &infos[i] : nullptr, i == 8 ? &stats : nullptr);
    dev->updateDescriptorSets(writes, {});
    const vk::PushConstantRange push(stage, 0, sizeof(Push));
    auto pl = dev->createPipelineLayoutUnique({{}, 1, &*sl, 1, &push});
    auto shader = dev->createShaderModuleUnique({{}, sizeof(ootdl_prep_comp_spv), ootdl_prep_comp_spv});
    auto pipeline = dev->createComputePipelineUnique({}, {{}, {{}, stage, *shader, "main"}, *pl}).value;
    auto commands =
        dev->createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family});
    auto cmd = dev->allocateCommandBuffers({*commands, vk::CommandBufferLevel::ePrimary, 1}).front();

    const auto barrier = [&] {
        const auto access = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead;
        const auto all = vk::PipelineStageFlagBits::eAllCommands;
        cmd.pipelineBarrier(all, all, {}, vk::MemoryBarrier(access, access), {}, {});
    };
    const auto dispatch = [&](Push pc) {
        cmd.pushConstants(*pl, stage, 0, sizeof(pc), &pc);
        cmd.dispatch(W / 8, H / 8, 1);
        barrier();
    };
    const auto clear = [&](int i, float value) {
        vk::ClearColorValue color(std::array<float, 4>{value, 0, 0, 0});
        cmd.clearColorImage(*images[i], layout, color, range);
    };
    const auto capture = [&](unsigned image, unsigned offset) {
        cmd.copyImageToBuffer(*images[image], layout, *buf,
                              vk::BufferImageCopy(offset, 0, 0, layer, {}, extent));
        barrier();
    };

    // At the centre, the current surface is at distance 5 for the layered tests.
    // The matching patch in history is smaller than the camera shift. Outside it
    // we either see background (50) or an occluder (1).
    enum History { Flat, Foreground, Occluded, Unmatched };
    auto run = [&](int color, float angle, float depth, History history) {
        cmd.begin(vk::CommandBufferBeginInfo{});
        for (auto &image : images) {
            const vk::ImageMemoryBarrier init(
                {}, vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
                vk::ImageLayout::eUndefined, layout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, *image,
                range);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                                vk::PipelineStageFlagBits::eAllCommands, {}, {}, {}, init);
        }
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pl, 0, set, {});
        cmd.fillBuffer(*buf, 0, 32, 0);
        clear(0, 0);
        clear(1, depth);
        barrier();
        // First draw supplies both the camera-only reference and the previous view distances.
        dispatch(pan(angle, color | 3));
        capture(4, 32);
        if (history != Flat) {
            clear(6, history == Occluded ? 1.f : 50.f);
            barrier();
        }
        if (history != Unmatched) {
            const bool all = history == Flat;
            const vk::Offset3D corner = all ? vk::Offset3D{} : vk::Offset3D{W / 2 - 2, H / 2 - 2, 0};
            const vk::ImageCopy copy(layer, corner, layer, corner, all ? extent : vk::Extent3D{5, 5, 1});
            cmd.copyImage(*images[7], layout, *images[6], layout, copy);
            barrier();
        }
        dispatch(pan(angle, color | 7));
        capture(4, 32 + 4 * pixels);
        capture(5, 32 + 8 * pixels);
        const vk::MemoryBarrier readback(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eHostRead);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {},
                            readback, {}, {});
        cmd.end();
        queue.submit(vk::SubmitInfo({}, {}, cmd));
        queue.waitIdle();
        const auto ref = static_cast<const uint32_t *>(dev->mapMemory(*host, 0, VK_WHOLE_SIZE)) + 8;
        const auto result = ref + pixels;
        const auto mask = reinterpret_cast<const uint8_t *>(result + pixels);
        constexpr int center = H / 2 * W + W / 2;
        const bool still = (result[center] & 0x7fff7fffU) == 0;
        bool ok = (ref[center] & 0x7fff7fffU) != 0;
        if (history == Flat) {
            ok &= std::memcmp(ref, result, pixels * sizeof(*ref)) == 0;
            for (int i = 0; i < pixels; i++)
                ok &= mask[i] == 0;
        } else {
            ok &= (history == Foreground ? still : result[center] == ref[center]);
            ok &= mask[center] == 166; // 65% current-colour bias in R8_UNORM
        }
        dev->unmapMemory(*host);
        if (!ok)
            std::fprintf(stderr, "FAIL mode=%d angle=%g depth=%g history=%d\n", color, angle, depth, history);
        return ok;
    };
    bool pass = true;
    for (int color : {8, 0, 64}) { // OoT, MK SDR, MK HDR
        for (float angle : {-5.f, 5.f}) {
            for (float depth : {1.f, 0.99999f, 0.98f})
                pass &= run(color, angle, depth, Flat);
            for (auto history : {Foreground, Occluded, Unmatched})
                pass &= run(color, angle, 0.98f, history);
        }
    }
    if (pass)
        std::puts("PASS: 36 motion and history mask cases");
    return pass ? 0 : 1;
}
