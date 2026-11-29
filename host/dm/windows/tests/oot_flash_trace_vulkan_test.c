// No-game fixture for the production OoT flash sampler and Vulkan completion path.
#include <windows.h>
#include "gfx_vk.h"
#include "nvn_exposure_meter.h"
#include "nvnh_api.h"
#include "nvnh_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Exercise the private production selection at the end of hdr_compose.
#include "../gfx_vk_exec.c"

void nvnh_set_title(unsigned long long id);

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); ExitProcess(2); } } while (0)

enum { WIDTH = 32, HEIGHT = 16 };
enum { COLOR_STAGES = OOT_FLASH_DLSS_OUT + 1 };
enum { INPUT_VIEW_MISSING = 1u << COLOR_STAGES, LIGHTING_AMBIGUOUS = 2u << COLOR_STAGES };
static const uint64_t title_oot = UINT64_C(0x0400486024DEC000);
static const uint64_t title_other = UINT64_C(0x04007ef01f8ae000);
static const uint64_t shader[COLOR_STAGES] = {
    UINT64_C(0x99d1ecbf2947464b), UINT64_C(0xa335c1db6270c355), UINT64_C(0xd99fbeeb53d38847),
};
static const uint64_t meter_shader = UINT64_C(0x6e28359aa3558f61);
static const VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
static unsigned validation_errors, validation_warnings;
static CRITICAL_SECTION queue_mutex;
static PFN_vkSignalSemaphore signal_semaphore;
static PFN_vkDestroySemaphore destroy_semaphore;
static VkBuffer meter_buffer;
static VkDeviceMemory meter_memory;

static void log_line(const char *line) {
    puts(line);
    fflush(stdout);
}

static void lock_queue(void *arg) { EnterCriticalSection(arg); }
static void unlock_queue(void *arg) { LeaveCriticalSection(arg); }

static VkBool32 VKAPI_CALL validation_line(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *info, void *ctx) {
    (void)ctx;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        __atomic_fetch_add(&validation_errors, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&validation_warnings, 1, __ATOMIC_RELAXED);
    fprintf(stderr, "VALIDATION %u %s\n", type, info->pMessage);
    return VK_FALSE;
}

static void attach_vulkan(void) {
    HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
    CHECK(dll);
    nvnh_vk_device d = {0};
    d.gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
    CHECK(d.gipa);
#define FN(f) ((PFN_##f)d.gipa(d.inst, #f))
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char *instance_ext[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME};
    const VkDebugUtilsMessengerCreateInfoEXT debug = {
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, NULL, 0,
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT, validation_line, NULL,
    };
    const VkValidationFeatureEnableEXT sync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    const VkValidationFeaturesEXT validate = {VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT, &debug, 1, &sync, 0, NULL};
    const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "NXN1X flash trace test", 1, NULL, 0, VK_API_VERSION_1_3};
    const VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, &validate, 0, &app, 1, layers, 2, instance_ext};
    CHECK(FN(vkCreateInstance)(&ici, NULL, &d.inst) == VK_SUCCESS);
    VkDebugUtilsMessengerEXT messenger;
    CHECK(FN(vkCreateDebugUtilsMessengerEXT)(d.inst, &debug, NULL, &messenger) == VK_SUCCESS);
    unsigned count;
    CHECK(FN(vkEnumeratePhysicalDevices)(d.inst, &count, NULL) == VK_SUCCESS && count);
    VkPhysicalDevice *devices = calloc(count, sizeof *devices);
    CHECK(devices && FN(vkEnumeratePhysicalDevices)(d.inst, &count, devices) == VK_SUCCESS);
    for (unsigned i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props;
        FN(vkGetPhysicalDeviceProperties)(devices[i], &props);
        if (props.vendorID == 0x10de && props.deviceID == 0x2e03) {
            d.pd = devices[i];
            printf("device %s, synchronization validation enabled\n", props.deviceName);
            break;
        }
    }
    free(devices);
    CHECK(d.pd);
    FN(vkGetPhysicalDeviceQueueFamilyProperties)(d.pd, &count, NULL);
    VkQueueFamilyProperties *family = calloc(count, sizeof *family);
    CHECK(family);
    FN(vkGetPhysicalDeviceQueueFamilyProperties)(d.pd, &count, family);
    const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (d.qf = 0; d.qf < count && (family[d.qf].queueFlags & required) != required; ++d.qf) {}
    free(family);
    CHECK(d.qf < count);
    const float priority = 1;
    const VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, d.qf, 1, &priority};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    FN(vkGetPhysicalDeviceFeatures2)(d.pd, &features);
    static const char *const extensions[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    d.ext = extensions;
    d.n_ext = 1;
    const VkDeviceCreateInfo ci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &qi, 0, NULL, d.n_ext, d.ext, NULL};
    CHECK(FN(vkCreateDevice)(d.pd, &ci, NULL, &d.dev) == VK_SUCCESS);
    FN(vkGetDeviceQueue)(d.dev, d.qf, 0, &d.q);
    d.core = features.features;
    d.timeline = f12.timelineSemaphore;
    d.bda = f12.bufferDeviceAddress;
    d.imageless = f12.imagelessFramebuffer;
    d.dynrender = f13.dynamicRendering;
    CHECK(d.timeline);
    InitializeCriticalSection(&queue_mutex);
    d.queue_lock = lock_queue;
    d.queue_unlock = unlock_queue;
    d.queue_ctx = &queue_mutex;
    const PFN_vkGetDeviceProcAddr get_device_fn = FN(vkGetDeviceProcAddr);
    CHECK(get_device_fn);
    signal_semaphore = (PFN_vkSignalSemaphore)get_device_fn(d.dev, "vkSignalSemaphore");
    destroy_semaphore = (PFN_vkDestroySemaphore)get_device_fn(d.dev, "vkDestroySemaphore");
    CHECK(signal_semaphore && destroy_semaphore);
    nvnh_set_log(log_line);
    CHECK(nvnh_vk_use_device(&d) == 0);
    vk_init();
#undef FN
}

typedef struct {
    VkImage image;
    VkImageView view;
    VkDeviceMemory memory;
    int initialized;
} image;

#define GUEST(type, name) ((PFNNVN##type##PROC)nvnh_bootstrap_loader("nvn" #name))
static NVNdevice guest_device;
static NVNmemoryPool lighting_pool;
static NVNtexture lighting_texture;
static void *lighting_backing;

static void make_guest_color(NVNtexture *texture, int w, int h, ptrdiff_t offset) {
    NVNtextureBuilder builder = {0};
    GUEST(TEXTUREBUILDERSETDEFAULTS, TextureBuilderSetDefaults)(&builder);
    GUEST(TEXTUREBUILDERSETDEVICE, TextureBuilderSetDevice)(&builder, &guest_device);
    GUEST(TEXTUREBUILDERSETTARGET, TextureBuilderSetTarget)(&builder, NVN_TEXTURE_TARGET_2D);
    GUEST(TEXTUREBUILDERSETSIZE2D, TextureBuilderSetSize2D)(&builder, w, h);
    GUEST(TEXTUREBUILDERSETFORMAT, TextureBuilderSetFormat)(&builder, NVN_FORMAT_R11G11B10F);
    GUEST(TEXTUREBUILDERSETFLAGS, TextureBuilderSetFlags)(&builder, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
    GUEST(TEXTUREBUILDERSETSTORAGE, TextureBuilderSetStorage)(&builder, &lighting_pool, offset);
    CHECK(GUEST(TEXTUREINITIALIZE, TextureInitialize)(texture, &builder));
}

static void make_lighting_target(void) {
    NVNdeviceBuilder device_builder = {0};
    GUEST(DEVICEBUILDERSETDEFAULTS, DeviceBuilderSetDefaults)(&device_builder);
    CHECK(GUEST(DEVICEINITIALIZE, DeviceInitialize)(&guest_device, &device_builder));
    NVNmemoryPoolBuilder pool_builder = {0};
    const size_t bytes = 64 * 1024;
    lighting_backing = VirtualAlloc(NULL, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(lighting_backing);
    GUEST(MEMORYPOOLBUILDERSETDEFAULTS, MemoryPoolBuilderSetDefaults)(&pool_builder);
    GUEST(MEMORYPOOLBUILDERSETDEVICE, MemoryPoolBuilderSetDevice)(&pool_builder, &guest_device);
    GUEST(MEMORYPOOLBUILDERSETSTORAGE, MemoryPoolBuilderSetStorage)(&pool_builder, lighting_backing, bytes);
    GUEST(MEMORYPOOLBUILDERSETFLAGS, MemoryPoolBuilderSetFlags)(&pool_builder,
        NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED);
    CHECK(GUEST(MEMORYPOOLINITIALIZE, MemoryPoolInitialize)(&lighting_pool, &pool_builder));
    make_guest_color(&lighting_texture, WIDTH, HEIGHT, 0);
}

static void free_lighting_target(void) {
    GUEST(TEXTUREFINALIZE, TextureFinalize)(&lighting_texture);
    GUEST(MEMORYPOOLFINALIZE, MemoryPoolFinalize)(&lighting_pool);
    GUEST(DEVICEFINALIZE, DeviceFinalize)(&guest_device);
    CHECK(VirtualFree(lighting_backing, 0, MEM_RELEASE));
}

static image make_image(VkFormat format) {
    image result = {0};
    const VkImageCreateInfo ci = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, format,
        {WIDTH, HEIGHT, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED,
    };
    CHECK(vkCreateImage(V.dev, &ci, NULL, &result.image) == VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(V.dev, result.image, &req);
    const VkMemoryAllocateInfo ai = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
        vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
    };
    CHECK(vkAllocateMemory(V.dev, &ai, NULL, &result.memory) == VK_SUCCESS);
    CHECK(vkBindImageMemory(V.dev, result.image, result.memory, 0) == VK_SUCCESS);
    const VkImageViewCreateInfo vi = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, result.image, VK_IMAGE_VIEW_TYPE_2D, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY}, color_range,
    };
    CHECK(vkCreateImageView(V.dev, &vi, NULL, &result.view) == VK_SUCCESS);
    return result;
}

static void prepare_image(VkCommandBuffer cb, image *texture, float value) {
    VkImageMemoryBarrier barrier = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL,
        texture->initialized ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT : 0,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        texture->initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, texture->image, color_range,
    };
    vkCmdPipelineBarrier(cb, texture->initialized ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &barrier);
    const VkClearColorValue color = {.float32 = {value, value, value, 1.0f}};
    vkCmdClearColorImage(cb, texture->image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &color_range);
    texture->initialized = 1;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
}

static VkSemaphore hold_queue(void) {
    const VkSemaphoreTypeCreateInfo type = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    const VkSemaphoreCreateInfo ci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    VkSemaphore gate;
    CHECK(vkCreateSemaphore(V.dev, &ci, NULL, &gate) == VK_SUCCESS);
    const uint64_t value = 1;
    const VkTimelineSemaphoreSubmitInfo timeline = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 1, &value, 0, NULL};
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    const VkSubmitInfo block = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &timeline, 1, &gate, &stage, 0, NULL, 0, NULL};
    lock_queue(&queue_mutex);
    const VkResult submitted = vkQueueSubmit(V.q, 1, &block, VK_NULL_HANDLE);
    unlock_queue(&queue_mutex);
    CHECK(submitted == VK_SUCCESS);
    return gate;
}

static void release_queue(VkSemaphore gate) {
    const VkSemaphoreSignalInfo signal = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, NULL, gate, 1};
    CHECK(signal_semaphore(V.dev, &signal) == VK_SUCCESS);
}

static void make_meter_buffer(void) {
    const VkBufferCreateInfo ci = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, NVN_METER_BYTES,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, NULL,
    };
    CHECK(vkCreateBuffer(V.dev, &ci, NULL, &meter_buffer) == VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, meter_buffer, &req);
    const VkMemoryAllocateInfo ai = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
        vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
    };
    CHECK(vkAllocateMemory(V.dev, &ai, NULL, &meter_memory) == VK_SUCCESS);
    CHECK(vkBindBufferMemory(V.dev, meter_buffer, meter_memory, 0) == VK_SUCCESS);
}

static void record_meter(VkCommandBuffer cb, int value) {
    const unsigned mode = (unsigned)vk_exposure_mode();
    if (!value || !(mode & NVN_METER_FLASH_TRACE)) return;
    CHECK(mode == NVN_METER_FLASH_TRACE);
    if (value < 0) {
        vk_exposure_trace_skipped(meter_shader, mode, 2, NVN_METER_AMBIGUOUS_BINDING);
        return;
    }
    VkBufferMemoryBarrier barrier = {
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, meter_buffer, 0, NVN_METER_BYTES,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 1, &barrier, 0, NULL);
    const float words[] = {(float)value, 2.f * value, 3.f * value, 4.f * value};
    vkCmdUpdateBuffer(cb, meter_buffer, 0, NVN_METER_BYTES, words);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 1, &barrier, 0, NULL);
    vk_exposure_sample(cb, meter_buffer, 0, 0x1000, 0x1000, 1, meter_shader, mode, 0, 0);
}

typedef struct {
    uint64_t frame, fence;
    float *witness;
} submission;

static void record_lighting(VkCommandBuffer cb, float color, int ambiguous) {
    struct rec_ctx *const g_rec = rec_cur();
    vkshader_t fragment = {.key = shader[OOT_FLASH_LIGHTING] ^ 1};
    const tex_t *tex = (const tex_t *)&lighting_texture;
    vkimg_t *attachment = NULL;
    const VkImageView view = vk_tex_view(tex, NULL, 1, 0, VK_VIEW_ATTACHMENT, &attachment);
    CHECK(view && attachment && attachment->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    CHECK((attachment->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ==
          (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT));
    CHECK(attachment->full == VK_NULL_HANDLE);
    static int saw_lazy_attachment;
    if (!saw_lazy_attachment++) puts("Guest NVN render target has attachment view and no eager sampled view");
    vk_tex_prepare(cb, attachment);
    vk_img_barrier_all(cb);
    S.sh[1] = &fragment;
    S.ncol = 1;
    S.dfmt = VK_FORMAT_D32_SFLOAT;
    S.rt_has_col[0] = 1;
    S.rt_col[0] = *tex;
    P_att[0].im = attachment;
    P_att[0].v = view;
    P_att[0].fmt = attachment->fmt;
    P_att[0].layers = 1;
    P_ca[0] = (VkRenderingAttachmentInfo){
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue.color.float32 = {color, color, color, 1.0f},
    };
    P_ri = (VkRenderingInfo){
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {WIDTH, HEIGHT}}, .layerCount = 1,
        .colorAttachmentCount = 1, .pColorAttachments = P_ca,
    };
    vkCmdBeginRendering(cb, &P_ri);
    vkCmdEndRendering(cb);
    g_pass_draws = ambiguous ? 2 : 1;
    oot_flash_lighting_draw();
    CHECK(!g_rec->oot_flash_lighting);
    oot_flash_lighting_end();
    fragment.key = shader[OOT_FLASH_LIGHTING];
    oot_flash_lighting_draw();
    CHECK(!!g_rec->oot_flash_lighting == !!vk_oot_flash_enabled());
    oot_flash_lighting_end();
    CHECK(!g_rec->oot_flash_lighting);
    S.sh[1] = NULL;
    S.ncol = 0;
    S.dfmt = VK_FORMAT_UNDEFINED;
    S.rt_has_col[0] = 0;
    P_att[0].im = NULL;
    P_ca[0].imageView = VK_NULL_HANDLE;
    g_pass_draws = 0;
}

static void test_compose(void) {
    CHECK(oot_compose_enabled() && V.has_bda);
    NVNtexture sources[2] = {{0}, {0}};
    make_guest_color(&sources[0], WIDTH, HEIGHT, 0x1000);
    make_guest_color(&sources[1], WIDTH / 4, HEIGHT / 4, 0x2000);
    const samp_par sampler = {.minf = NVN_MIN_FILTER_LINEAR, .magf = NVN_MAG_FILTER_LINEAR, .aniso = 1};
    mtl_reg_samp(258, &sampler);
    for (int role = 0; role < 2; ++role)
        mtl_reg_tex(0x102 + role, (const tex_t *)&sources[role], NULL);
    for (int dbuf = 0; dbuf <= 1; ++dbuf) {
        mtl_sub_begin();
        VkCommandBuffer cb = vk_cmd();
        for (int role = 0; role < 2; ++role) {
            vkimg_t *im = NULL;
            CHECK(vk_tex_view((const tex_t *)&sources[role], NULL, 1, 0, VK_VIEW_ATTACHMENT, &im) && im);
            vk_tex_prepare(cb, im);
            vk_img_barrier_all(cb);
            const float v = role ? 2.0f : 0.25f;
            const VkClearColorValue color = {.float32 = {v, v, v, 1.0f}};
            vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &color_range);
        }
        const uint64_t addr = (uintptr_t)lighting_backing + 0x4000;
        VkBuffer buffer;
        VkDeviceSize offset;
        CHECK(vk_buf_at(addr, 64, &buffer, &offset));
        const float gain = dbuf ? 2.25f : 1.5f;
        const float words[15] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0.625f, gain};
        vkCmdUpdateBuffer(cb, buffer, offset, sizeof words, words);
        vkshader_t fragment = {.key = shader[OOT_FLASH_LIGHTING]};
        S.sh[1] = &fragment;
        S.ubo[1][0] = (p_bind_buf){.addr = addr, .size = sizeof words};
        S.tex[1][0] = (258ull << 20) | 0x102;
        S.tex[1][1] = (258ull << 20) | 0x103;
        const nvn_eden_bind binds[] = {
            {.kind = NVN_EB_UBO, .nvn_stage = 1, .cbuf = 3, .count = 1, .first_entry = 0},
            {.kind = NVN_EB_TEX, .nvn_stage = 1, .cbuf = 2, .offset = 0x20, .count = 1, .first_entry = 1, .dim = 1},
            {.kind = NVN_EB_TEX, .nvn_stage = 1, .cbuf = 2, .offset = 0x28, .count = 1, .first_entry = 2, .dim = 1},
        };
        const nvn_eden_pipeline_info pi = {.descriptor_buffer = dbuf, .num_binds = 3, .num_entries = 3, .binds = binds};
        eden_entry entries[3];
        uint32_t scale[4];
        g_pd_draw = 1;
        CHECK(eden_payload(&pi, entries, scale));
        g_pd_draw = 0;
        CHECK(g_rec->oot_compose.gain.buffer == buffer && g_rec->oot_compose.gain.offset == offset);
        CHECK(g_rec->oot_compose.input[0].descriptor.sampler == vk_samp_by_id(258) &&
              g_rec->oot_compose.input[1].descriptor.sampler == vk_samp_by_id(258));
        CHECK(g_rec->oot_compose.input[0].descriptor.imageView == entries[1].image.imageView &&
              g_rec->oot_compose.input[1].descriptor.imageView == entries[2].image.imageView);
        record_lighting(cb, 0.75f, 0);
        const uint64_t fence = mtl_sub_commit();
        CHECK(mtl_present(NULL, 0, NULL) == (uint64_t)dbuf + 1);
        CHECK(mtl_wait(fence, UINT64_C(2000000000)));
    }
    for (int role = 0; role < 2; ++role)
        GUEST(TEXTUREFINALIZE, TextureFinalize)(&sources[role]);
}

static submission record_colors(image textures[COLOR_STAGES], image *witness, uint64_t ticket,
                                const float values[COLOR_STAGES], unsigned stages, int meter, int check_readback) {
    mtl_sub_begin();
    const VkCommandBuffer cb = vk_cmd();
    const uint64_t frame = vk_oot_flash_frame();
    record_meter(cb, meter);
    if (stages & ((1u << OOT_FLASH_LIGHTING) | LIGHTING_AMBIGUOUS))
        record_lighting(cb, values[OOT_FLASH_LIGHTING], (stages & LIGHTING_AMBIGUOUS) != 0);
    for (unsigned stage = OOT_FLASH_DLSS_IN; stage < COLOR_STAGES; ++stage) {
        prepare_image(cb, &textures[stage], values[stage]);
        if (stages & (1u << stage))
            vk_oot_flash_sample(cb, textures[stage].view, WIDTH, HEIGHT, stage, shader[stage], frame);
    }
    if (stages & INPUT_VIEW_MISSING)
        vk_oot_flash_sample(cb, VK_NULL_HANDLE, WIDTH, HEIGHT, OOT_FLASH_DLSS_IN, shader[OOT_FLASH_DLSS_IN], frame);
    float *readback = NULL;
    if (check_readback) {
        prepare_image(cb, witness, 0.625f);
        VkDeviceSize offset;
        VkBuffer buffer;
        readback = vk_scratch(16, 16, &buffer, &offset);
        CHECK(readback);
        const VkBufferImageCopy region = {
            offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1},
        };
        vkCmdCopyImageToBuffer(cb, witness->image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &region);
        const VkBufferMemoryBarrier barrier = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, buffer, offset, 16,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             0, NULL, 1, &barrier, 0, NULL);
    }
    const uint64_t fence = mtl_sub_commit();
    CHECK(fence && mtl_last_fence() == fence);
    printf("EXPECT frame=%llu fence=%llu stages=%u lighting=%.6f dlss_input=%.6f dlss_output=%.6f meter=%d\n",
           (unsigned long long)frame, (unsigned long long)fence, stages, values[0], values[1], values[2], meter);
    fflush(stdout);
    if (ticket) CHECK(mtl_present(NULL, 0, NULL) == ticket);
    return (submission){frame, fence, readback};
}

static void verify_witness(submission completed) {
    CHECK(mtl_wait(completed.fence, UINT64_C(2000000000)));
    CHECK(completed.witness && completed.witness[0] == 0.625f &&
          completed.witness[1] == 0.625f && completed.witness[2] == 0.625f &&
          completed.witness[3] == 1.0f);
}

static void free_image(image *texture) {
    vkDestroyImageView(V.dev, texture->view, NULL);
    vkDestroyImage(V.dev, texture->image, NULL);
    vkFreeMemory(V.dev, texture->memory, NULL);
}

int main(int argc, char **argv) {
    CHECK(argc == 2 || argc == 3);
    const char *profile = argv[1];
    const int oot = !strcmp(profile, "oot");
    const int other = !strcmp(profile, "other");
    CHECK(oot || other || !strcmp(profile, "unknown"));
    if (oot || other) nvnh_set_title(oot ? title_oot : title_other);
    nvnh_set_nvn2(1, NULL, NULL, 0);
    attach_vulkan();
    const int enabled = vk_oot_flash_enabled();
    printf("fixture profile=%s trace=%d\n", profile, enabled);
    CHECK(((unsigned)vk_exposure_mode() & NVN_METER_FLASH_TRACE) == (enabled ? NVN_METER_FLASH_TRACE : 0));
    if (enabled) make_meter_buffer();
    make_lighting_target();
    if (argc == 3 && !strcmp(argv[2], "compose")) {
        test_compose();
        free_lighting_target();
        printf("validation errors %u warnings %u\n", validation_errors, validation_warnings);
        fflush(NULL);
        ExitProcess(validation_errors ? 3 : 0);
    }
    image textures[COLOR_STAGES] = {
        [OOT_FLASH_DLSS_IN] = make_image(VK_FORMAT_R16G16B16A16_SFLOAT),
        [OOT_FLASH_DLSS_OUT] = make_image(VK_FORMAT_B10G11R11_UFLOAT_PACK32),
    };
    image witness = make_image(VK_FORMAT_R32G32B32A32_SFLOAT);
    const float baseline[] = {0.25f, 0.25f, 0.25f};
    const unsigned all = (1u << COLOR_STAGES) - 1;
    const unsigned lighting_only_mask = 1u << OOT_FLASH_LIGHTING;
    const submission early = enabled ? record_colors(textures, NULL, 0, baseline, lighting_only_mask, 1, 0) : (submission){0};
    const unsigned first_stages = enabled ? all & ~lighting_only_mask : all;
    const submission first = record_colors(textures, &witness, 1, baseline, first_stages, 0, 1);
    if (enabled) CHECK(early.frame == first.frame && early.fence + 1 == first.fence);
    verify_witness(first);
    if (enabled) {
        const float lighting_only[] = {4.0f, 0.25f, 0.25f};
        const float input_only[] = {0.25f, 4.0f, 0.25f};
        const float output_only[] = {0.25f, 0.25f, 4.0f};
        const VkSemaphore delayed = hold_queue();
        const submission a = record_colors(textures, NULL, 2, lighting_only, all, 1, 0);
        const submission b = record_colors(textures, NULL, 3, input_only, all, 1, 0);
        CHECK(a.frame == first.frame + 1 && b.frame == a.frame + 1);
        CHECK(b.fence == a.fence + 1 && !mtl_wait(a.fence, UINT64_C(2000000)));
        puts("GPU held while two recorded frame keys and fences were already accepted");
        release_queue(delayed);
        CHECK(mtl_wait(b.fence, UINT64_C(2000000000)));
        destroy_semaphore(V.dev, delayed, NULL);

        const submission c = record_colors(textures, &witness, 4, output_only, all, 1, 1);
        verify_witness(c);
        const unsigned missing_input = (all & ~(1u << OOT_FLASH_DLSS_IN)) | INPUT_VIEW_MISSING;
        const submission gap = record_colors(textures, &witness, 5, baseline, missing_input, -1, 1);
        verify_witness(gap);
        verify_witness(record_colors(textures, &witness, 6, baseline, all, 32, 1));
        verify_witness(record_colors(textures, &witness, 7, baseline, LIGHTING_AMBIGUOUS, 0, 1));
        // Reuse more than the replay's configured slot ring while sampling the
        // same image handles with changing contents and deliberately missing stages.
        for (uint64_t ticket = 8; ticket <= 20; ++ticket) {
            const float v = (float)ticket / 16.0f;
            const float values[] = {v, v, v};
            const unsigned mask = 1u << (ticket % COLOR_STAGES);
            verify_witness(record_colors(textures, &witness, ticket, values, mask, 0, 1));
        }
        vkDestroyBuffer(V.dev, meter_buffer, NULL);
        vkFreeMemory(V.dev, meter_memory, NULL);
    }
    free_image(&witness);
    for (unsigned i = OOT_FLASH_DLSS_IN; i < COLOR_STAGES; ++i) free_image(&textures[i]);
    free_lighting_target();
    printf("validation errors %u warnings %u\n", validation_errors, validation_warnings);
    fflush(NULL);
    ExitProcess(validation_errors ? 3 : 0);
}
