// No-game check of the dlssmap recorder (gfx_vk_dlssmap.inc, NXN1X_DLSSMAP): a whole guided capture over a real NVN command stream on a real
// Vulkan device under the validation layer. Every frame clears a known value into each grid cell of a colour, a two-channel and a depth target, so
// tools/test_dlssmap_gpu.py can compare each recorded texel with the value its frame must hold. Built and run by that script only.
#include <windows.h>
#include "gfx_vk.h"
#include "nvnh_api.h"
#include "nvnh_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef DT_TOP   // winuser.h has a DrawText flag of this name, gfx_vk_exec.c an enumerator
#include "../gfx_vk_exec.c"

void nvnh_set_title(unsigned long long id);
vkimg_t *vk_tex_peek(const tex_t *t);
uint64_t vk_fence_done(void);
void vk_pass_frame(void);
void vk_tex_sweep(void);

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); fflush(NULL); ExitProcess(2); } } while (0)
#define GUEST(type, name) ((PFNNVN##type##PROC)nvnh_bootstrap_loader("nvn" #name))

enum { CELL = 4, WIDTH = DLM_GRID_X * CELL, HEIGHT = DLM_GRID_Y * CELL };
enum { POOL_BYTES = 1 << 20, COMMAND_BYTES = 1 << 20, CONTROL_BYTES = 1 << 18 };
enum { WARM_FRAMES = 20, TAIL_FRAMES = 8, FRAME_SLEEP_MS = 3, RUN_LIMIT_MS = 120000 };

static unsigned validation_errors, validation_warnings;
static CRITICAL_SECTION queue_mutex;
static PFN_vkSignalSemaphore signal_semaphore;
static PFN_vkDestroySemaphore destroy_semaphore;
static NVNdevice guest_device;
static NVNmemoryPool target_pool, command_pool;
static NVNtexture color_target, motion_target, depth_target, multisample_target;
static NVNcommandBuffer commands;
static NVNqueue queue;
static void *target_backing, *command_backing, *control_memory;
static int multisample_pass;   // DLSSMAP_TEST_MSAA=1: every frame ends with a pass on a multisampled target

static void log_line(const char *line) {
    puts(line);
    fflush(stdout);
}
static void lock_queue(void *arg) { EnterCriticalSection(arg); }
static void unlock_queue(void *arg) { LeaveCriticalSection(arg); }

static VkBool32 VKAPI_CALL validation_line(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT type,
                                           const VkDebugUtilsMessengerCallbackDataEXT *info, void *ctx) {
    (void)ctx;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) __atomic_fetch_add(&validation_errors, 1, __ATOMIC_RELAXED);
    else __atomic_fetch_add(&validation_warnings, 1, __ATOMIC_RELAXED);
    fprintf(stderr, "VALIDATION %u %s\n", type, info->pMessage);
    return VK_FALSE;
}

// As oot_flash_trace_vulkan_test.c: the Khronos validation layer with synchronization validation, the device handed to the module.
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
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT, validation_line, NULL,
    };
    const VkValidationFeatureEnableEXT sync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    const VkValidationFeaturesEXT validate = {VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT, &debug, 1, &sync, 0, NULL};
    const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "NXN1X dlssmap test", 1, NULL, 0, VK_API_VERSION_1_3};
    const VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, &validate, 0, &app, 1, layers, 2, instance_ext};
    CHECK(FN(vkCreateInstance)(&ici, NULL, &d.inst) == VK_SUCCESS);
    VkDebugUtilsMessengerEXT messenger;
    CHECK(FN(vkCreateDebugUtilsMessengerEXT)(d.inst, &debug, NULL, &messenger) == VK_SUCCESS);
    unsigned count;
    CHECK(FN(vkEnumeratePhysicalDevices)(d.inst, &count, NULL) == VK_SUCCESS && count);
    VkPhysicalDevice *devices = calloc(count, sizeof *devices);
    CHECK(devices && FN(vkEnumeratePhysicalDevices)(d.inst, &count, devices) == VK_SUCCESS);
    for (unsigned i = 0; i < count && !d.pd; ++i) {
        VkPhysicalDeviceProperties props;
        FN(vkGetPhysicalDeviceProperties)(devices[i], &props);
        if (props.vendorID != 0x10de) continue;
        d.pd = devices[i];
        printf("device %s, synchronization validation enabled\n", props.deviceName);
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
#if defined(NVN_TEST_MESH_ARGS)
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    f13.pNext = &mesh;
#endif
    FN(vkGetPhysicalDeviceFeatures2)(d.pd, &features);
#if defined(NVN_TEST_MESH_ARGS)
    CHECK(mesh.meshShader && mesh.taskShader);
    mesh = (VkPhysicalDeviceMeshShaderFeaturesEXT){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
                                                   .taskShader = VK_TRUE, .meshShader = VK_TRUE};
    static const char *const extensions[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, VK_EXT_MESH_SHADER_EXTENSION_NAME};
#else
    static const char *const extensions[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
#endif
    d.ext = extensions;
    d.n_ext = sizeof extensions / sizeof *extensions;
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

static void make_pool(NVNmemoryPool *pool, void **backing, size_t bytes, int flags) {
    NVNmemoryPoolBuilder builder = {0};
    *backing = VirtualAlloc(NULL, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(*backing);
    GUEST(MEMORYPOOLBUILDERSETDEFAULTS, MemoryPoolBuilderSetDefaults)(&builder);
    GUEST(MEMORYPOOLBUILDERSETDEVICE, MemoryPoolBuilderSetDevice)(&builder, &guest_device);
    GUEST(MEMORYPOOLBUILDERSETSTORAGE, MemoryPoolBuilderSetStorage)(&builder, *backing, bytes);
    GUEST(MEMORYPOOLBUILDERSETFLAGS, MemoryPoolBuilderSetFlags)(&builder, flags);
    CHECK(GUEST(MEMORYPOOLINITIALIZE, MemoryPoolInitialize)(pool, &builder));
}
static void make_target(NVNtexture *texture, NVNformat format, int samples, ptrdiff_t offset) {
    NVNtextureBuilder builder = {0};
    GUEST(TEXTUREBUILDERSETDEFAULTS, TextureBuilderSetDefaults)(&builder);
    GUEST(TEXTUREBUILDERSETDEVICE, TextureBuilderSetDevice)(&builder, &guest_device);
    GUEST(TEXTUREBUILDERSETTARGET, TextureBuilderSetTarget)(&builder, samples > 1 ? NVN_TEXTURE_TARGET_2D_MULTISAMPLE : NVN_TEXTURE_TARGET_2D);
    GUEST(TEXTUREBUILDERSETSIZE2D, TextureBuilderSetSize2D)(&builder, WIDTH, HEIGHT);
    GUEST(TEXTUREBUILDERSETFORMAT, TextureBuilderSetFormat)(&builder, format);
    GUEST(TEXTUREBUILDERSETFLAGS, TextureBuilderSetFlags)(&builder, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
    if (samples > 1) GUEST(TEXTUREBUILDERSETSAMPLES, TextureBuilderSetSamples)(&builder, samples);
    GUEST(TEXTUREBUILDERSETSTORAGE, TextureBuilderSetStorage)(&builder, &target_pool, offset);
    CHECK(GUEST(TEXTUREINITIALIZE, TextureInitialize)(texture, &builder));
}
static void make_guest(void) {
    NVNdeviceBuilder device_builder = {0};
    GUEST(DEVICEBUILDERSETDEFAULTS, DeviceBuilderSetDefaults)(&device_builder);
    CHECK(GUEST(DEVICEINITIALIZE, DeviceInitialize)(&guest_device, &device_builder));
    make_pool(&target_pool, &target_backing, POOL_BYTES, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED);
    make_pool(&command_pool, &command_backing, COMMAND_BYTES, NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED);
    make_target(&color_target, NVN_FORMAT_RGBA8, 1, 0x00000);
    make_target(&motion_target, NVN_FORMAT_RG16F, 1, 0x10000);
    make_target(&depth_target, NVN_FORMAT_DEPTH32F, 1, 0x20000);
    make_target(&multisample_target, NVN_FORMAT_RGBA8, 4, 0x40000);
    control_memory = malloc(CONTROL_BYTES);
    CHECK(control_memory);
    CHECK(GUEST(COMMANDBUFFERINITIALIZE, CommandBufferInitialize)(&commands, &guest_device));
    NVNqueueBuilder queue_builder = {0};
    GUEST(QUEUEBUILDERSETDEVICE, QueueBuilderSetDevice)(&queue_builder, &guest_device);
    GUEST(QUEUEBUILDERSETDEFAULTS, QueueBuilderSetDefaults)(&queue_builder);
    CHECK(GUEST(QUEUEINITIALIZE, QueueInitialize)(&queue, &queue_builder));
}

// The values of frame f, cell (x, y). tools/test_dlssmap_gpu.py computes the same.
static void cell_color(uint64_t f, int x, int y, float out[4]) {
    out[0] = (float)(x * 16) / 255.0f;
    out[1] = (float)(y * 28) / 255.0f;
    out[2] = (float)((f * 7) % 256) / 255.0f;
    out[3] = 1.0f;
}
static void cell_motion(uint64_t f, int x, int y, float out[4]) {
    out[0] = (float)(x - 8) / 64.0f;
    out[1] = (float)(y + (int)(f % 16)) / 32.0f;
    out[2] = 0.0f;
    out[3] = 0.0f;
}
static float cell_depth(uint64_t f, int x, int y) { return (float)(1 + x + 16 * y) / 256.0f + (float)(f % 8) / 4096.0f; }

// One frame as a game records it: the three targets, a scissored clear of every grid cell, then (DLSSMAP_TEST_MSAA) a pass on a multisampled target.
static void draw_frame(void) {
    const uint64_t f = g_tex_frame;
    GUEST(COMMANDBUFFERADDCOMMANDMEMORY, CommandBufferAddCommandMemory)(&commands, &command_pool, 0, COMMAND_BYTES);
    GUEST(COMMANDBUFFERADDCONTROLMEMORY, CommandBufferAddControlMemory)(&commands, control_memory, CONTROL_BYTES);
    GUEST(COMMANDBUFFERBEGINRECORDING, CommandBufferBeginRecording)(&commands);
    const NVNtexture *const colors[2] = {&color_target, &motion_target};
    GUEST(COMMANDBUFFERSETRENDERTARGETS, CommandBufferSetRenderTargets)(&commands, 2, colors, NULL, &depth_target, NULL);
    GUEST(COMMANDBUFFERSETVIEWPORT, CommandBufferSetViewport)(&commands, 0, 0, WIDTH, HEIGHT);
    for (int y = 0; y < DLM_GRID_Y; y++) {
        for (int x = 0; x < DLM_GRID_X; x++) {
            float value[4];
            GUEST(COMMANDBUFFERSETSCISSOR, CommandBufferSetScissor)(&commands, x * CELL, y * CELL, CELL, CELL);
            cell_color(f, x, y, value);
            GUEST(COMMANDBUFFERCLEARCOLOR, CommandBufferClearColor)(&commands, 0, value, NVN_CLEAR_COLOR_MASK_RGBA);
            cell_motion(f, x, y, value);
            GUEST(COMMANDBUFFERCLEARCOLOR, CommandBufferClearColor)(&commands, 1, value, NVN_CLEAR_COLOR_MASK_RGBA);
            GUEST(COMMANDBUFFERCLEARDEPTHSTENCIL, CommandBufferClearDepthStencil)(&commands, cell_depth(f, x, y), 1, 0, 0);
        }
    }
    if (multisample_pass) {
        const NVNtexture *const multisampled[1] = {&multisample_target};
        const float grey[4] = {0.5f, 0.5f, 0.5f, 1.0f};
        GUEST(COMMANDBUFFERSETRENDERTARGETS, CommandBufferSetRenderTargets)(&commands, 1, multisampled, NULL, NULL, NULL);
        GUEST(COMMANDBUFFERSETSCISSOR, CommandBufferSetScissor)(&commands, 0, 0, CELL, CELL);
        GUEST(COMMANDBUFFERCLEARCOLOR, CommandBufferClearColor)(&commands, 0, grey, NVN_CLEAR_COLOR_MASK_RGBA);
    }
    const NVNcommandHandle handle = GUEST(COMMANDBUFFERENDRECORDING, CommandBufferEndRecording)(&commands);
    GUEST(QUEUESUBMITCOMMANDS, QueueSubmitCommands)(&queue, 1, &handle);
}
// What gfx_vk_present.c mtl_present does for a shown image, without a window.
static void end_frame(void) {
    vkimg_t *shown = vk_tex_peek((const tex_t *)&color_target);
    CHECK(shown);
    vk_pd_present(shown);
    vk_pass_dump_poll(vk_fence_done());
    vk_pass_frame();
    vk_tex_sweep();
}
static void frame(void) {
    draw_frame();
    end_frame();
}

// Two fully recorded frames while the GPU is held: their copies are accepted, and nothing is read before their fence.
static void frames_with_held_gpu(void) {
    CHECK(g_dlm.phase == DLM_P_STILL && g_dlm.phase_idx == 0 && g_dlm.detail);
    const uint64_t done = g_dlm.h.samples_done, asked = g_dlm.h.samples_asked;
    const VkSemaphore gate = hold_queue();
    frame();
    CHECK(g_dlm.detail);
    frame();
    const uint64_t last = mtl_last_fence();
    CHECK(g_dlm.h.samples_done + g_dlm.h.samples_failed <= g_dlm.h.samples_asked && g_dlm.h.samples_asked >= asked + 6);
    CHECK(g_dlm.npending == 2 && g_dlm.h.samples_done == done);
    CHECK(!mtl_wait(last, UINT64_C(2000000)));
    puts("GPU held: two fully recorded frames accepted, no sample read back before their fence");
    release_queue(gate);
    CHECK(mtl_wait(last, UINT64_C(5000000000)));
    frame();
    CHECK(g_dlm.h.samples_done >= done + 6 && g_dlm.npending <= 1);
    destroy_semaphore(V.dev, gate, NULL);
}
static void wait_for_writer(void) {
    dlm_out_flush();
    for (int i = 0; i < 1000; i++) {
        pthread_mutex_lock(&g_dlm.ring_mu);
        const int empty = g_dlm.head == g_dlm.tail;
        pthread_mutex_unlock(&g_dlm.ring_mu);
        if (empty) break;
        Sleep(5);
    }
    Sleep(300);   // (the writer flushes its files once it has caught up)
}

int main(void) {
    const char *dir = getenv("NXN1X_DLSSMAP_DIR");
    CHECK(dir && getenv("NXN1X_DLSSMAP"));
    const char *msaa = getenv("DLSSMAP_TEST_MSAA");
    multisample_pass = msaa && atoi(msaa);
    nvnh_set_title(UINT64_C(0x01000000D1550000));
    nvnh_set_nvn2(1, NULL, NULL, 0);
    attach_vulkan();
    make_guest();
    char trigger[1024];
    CHECK(snprintf(trigger, sizeof trigger, "%s/capture.trigger", dir) < (int)sizeof trigger);
    const ULONGLONG start = GetTickCount64();
    int frames = 0, held = 0, tail = 0;
    while (tail < TAIL_FRAMES) {
        CHECK(GetTickCount64() - start < RUN_LIMIT_MS);
        if (g_dlm.init == 1 && !held && g_dlm.phase == DLM_P_STILL && g_dlm.phase_idx == 0) {
            frames_with_held_gpu();
            frames += 3;
            held = 1;
            continue;
        }
        frame();
        frames++;
        if (frames == WARM_FRAMES) {
            CHECK(g_dlm.init == 1 && g_vk_dlm == DLM_TRACK);
            FILE *file = fopen(trigger, "w");
            CHECK(file);
            fclose(file);
        }
        if (held && g_dlm.set == 1 && g_dlm.phase == DLM_P_TRACK) tail++;
        Sleep(FRAME_SLEEP_MS);
    }
    wait_for_writer();
    const dlm_health_t *h = &g_dlm.h;
    printf("dlssmap gpu test: frames %d capture %llu detail %llu samples asked %llu done %llu failed %llu ring_overflow %llu dropped %llu worker_hooks %llu "
           "foreign_writes %llu\n", frames, (unsigned long long)h->capture_frames, (unsigned long long)h->detail_frames, (unsigned long long)h->samples_asked,
           (unsigned long long)h->samples_done, (unsigned long long)h->samples_failed, (unsigned long long)h->ring_overflow, (unsigned long long)h->dropped_records,
           (unsigned long long)h->worker_hooks, (unsigned long long)h->foreign_writes);
    printf("validation errors %u warnings %u\n", validation_errors, validation_warnings);
    fflush(NULL);
    ExitProcess(validation_errors ? 3 : 0);
}
