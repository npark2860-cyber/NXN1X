#include "oot_flash_sample_comp.spv.h"

static struct {
    VkDescriptorSetLayout descriptors;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    VkSampler sampler;
} oot_flash_gpu;
static pthread_once_t oot_flash_gpu_once = PTHREAD_ONCE_INIT;

static void oot_flash_prepare(void) {
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    const VkDescriptorSetLayoutCreateInfo descriptors = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, bindings,
    };
    const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 3 * sizeof(uint32_t)};
    const VkPipelineLayoutCreateInfo layout = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &oot_flash_gpu.descriptors, 1, &range,
    };
    const VkSamplerCreateInfo sampler = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    if (vkCreateDescriptorSetLayout(V.dev, &descriptors, NULL, &oot_flash_gpu.descriptors) != VK_SUCCESS ||
        vkCreatePipelineLayout(V.dev, &layout, NULL, &oot_flash_gpu.layout) != VK_SUCCESS ||
        vkCreateSampler(V.dev, &sampler, NULL, &oot_flash_gpu.sampler) != VK_SUCCESS) return;
    const VkShaderModuleCreateInfo shader = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
        sizeof oot_flash_sample_comp_spv, oot_flash_sample_comp_spv,
    };
    VkShaderModule module;
    if (vkCreateShaderModule(V.dev, &shader, NULL, &module) != VK_SUCCESS) return;
    const VkComputePipelineCreateInfo pipeline = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", NULL},
        oot_flash_gpu.layout, VK_NULL_HANDLE, -1,
    };
    const VkResult result = vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &oot_flash_gpu.pipeline);
    vkDestroyShaderModule(V.dev, module, NULL);
    if (result != VK_SUCCESS) { oot_flash_gpu.pipeline = VK_NULL_HANDLE; return; }
    void vk_dsl_register(VkDescriptorSetLayout, const VkDescriptorSetLayoutBinding *, uint32_t);
    vk_dsl_register(oot_flash_gpu.descriptors, bindings, 2);
}

static void oot_flash_sample_filtered(VkCommandBuffer cb, VkImageView view, VkSampler sampler, uint32_t w, uint32_t h,
                                      unsigned stage, uint64_t key, uint64_t eval, const char *status,
                                      VkImageUsageFlags raw_flags, VkResult view_result, uint64_t pinned_frame,
                                      uint64_t pinned_recorded_frame, uint32_t source_width, uint32_t source_height) {
    if (stage > OOT_FLASH_COMPOSE_BLOOM || !vk_oot_flash_enabled()) return;
    const uint64_t frame = pinned_frame ? pinned_frame : vk_oot_flash_frame();
    VkBuffer buffer;
    VkDeviceSize offset;
    vk_oot_flash_record *record = vk_scratch(sizeof *record, V.props.limits.minStorageBufferOffsetAlignment,
                                             &buffer, &offset);
    *record = (vk_oot_flash_record){.frame = frame, .recorded_frame = pinned_frame ? pinned_recorded_frame : g_tex_frame,
        .capture_ns = vk_monotonic_ns(),
        .key = key, .eval = eval, .width = w, .height = h, .stage = stage, .status = status,
        .raw_flags = raw_flags, .view_result = view_result, .source_width = source_width, .source_height = source_height};
    if (!record->status && (!view || !w || !h || w > UINT32_MAX / 31u || h > UINT32_MAX / 31u))
        record->status = "view_unavailable";
    if (!record->status) {
        pthread_once(&oot_flash_gpu_once, oot_flash_prepare);
        if (!oot_flash_gpu.pipeline) record->status = "pipeline_unavailable";
    }
    vk_oot_flash_post(record);
    if (record->status) return;

    VkDescriptorSet set = vk_alloc_set(oot_flash_gpu.descriptors);
    const VkDescriptorImageInfo image = {sampler ? sampler : oot_flash_gpu.sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo output = {buffer, offset, sizeof record->values};
    const VkWriteDescriptorSet writes[] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &output, NULL},
    };
    vkUpdateDescriptorSets(V.dev, 2, writes, 0, NULL);
    const VkMemoryBarrier read = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &read, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, oot_flash_gpu.pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, oot_flash_gpu.layout, 0, 1, &set, 0, NULL);
    const uint32_t extent[] = {w, h, sampler != VK_NULL_HANDLE};
    vkCmdPushConstants(cb, oot_flash_gpu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof extent, extent);
    vkCmdDispatch(cb, 1, 1, 1);
    const VkBufferMemoryBarrier host = {
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, buffer, offset, sizeof record->values,
    };
    // The execution dependency also prevents any diagnostic image read from
    // overtaking the next game write to a reused image.
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, NULL, 1, &host, 0, NULL);
    g_cmd_gen++;
}

static void oot_flash_sample(VkCommandBuffer cb, VkImageView view, uint32_t w, uint32_t h,
                             unsigned stage, uint64_t key, uint64_t eval, const char *status,
                             VkImageUsageFlags raw_flags, VkResult view_result) {
    oot_flash_sample_filtered(cb, view, VK_NULL_HANDLE, w, h, stage, key, eval, status, raw_flags, view_result, 0, 0, w, h);
}

void vk_oot_flash_sample(VkCommandBuffer cb, VkImageView view, uint32_t w, uint32_t h,
                         unsigned stage, uint64_t key, uint64_t eval) {
    oot_flash_sample(cb, view, w, h, stage, key, eval, NULL, 0, VK_NOT_READY);
}
