#include <stdarg.h>
#if defined(_WIN32)
#include <windows.h>
#include <wchar.h>
#undef GW_MAX // winuser.h uses this name for GetWindow, the Vulkan replay uses it for its write table.
#endif

static FILE *g_oot_flash_sidecar;
static pthread_once_t g_oot_flash_log_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_oot_flash_log_mu = PTHREAD_MUTEX_INITIALIZER;

#if defined(_WIN32)
static pthread_once_t g_oot_flash_portable_once = PTHREAD_ONCE_INIT;
static wchar_t g_oot_flash_portable_path[32768];
static size_t g_oot_flash_portable_dir;

static void oot_flash_find_portable_marker(void) {
    const size_t capacity = sizeof g_oot_flash_portable_path / sizeof g_oot_flash_portable_path[0];
    const DWORD count = GetModuleFileNameW(NULL, g_oot_flash_portable_path, (DWORD)capacity);
    if (!count || count >= capacity) return;
    wchar_t *name = wcsrchr(g_oot_flash_portable_path, L'\\');
    if (!name) return;
    ++name;
    const size_t directory = (size_t)(name - g_oot_flash_portable_path);
    if (directory + 96 >= capacity) return;
    wcscpy(name, L"NXN1X-Ocarina-Diagnostic.txt");
    const DWORD attrs = GetFileAttributesW(g_oot_flash_portable_path);
    if (attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY))
        g_oot_flash_portable_dir = directory;
}

static FILE *oot_flash_open_portable_log(void) {
    const size_t capacity = sizeof g_oot_flash_portable_path / sizeof g_oot_flash_portable_path[0];
    wchar_t *suffix = g_oot_flash_portable_path + g_oot_flash_portable_dir;
    wcscpy(suffix, L"captures");
    if (!CreateDirectoryW(g_oot_flash_portable_path, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) return NULL;
    SYSTEMTIME time;
    GetLocalTime(&time);
    const int length = swprintf(suffix, capacity - g_oot_flash_portable_dir,
        L"captures\\%04u%02u%02u_%02u%02u%02u_%03u_%lu", (unsigned)time.wYear, (unsigned)time.wMonth,
        (unsigned)time.wDay, (unsigned)time.wHour, (unsigned)time.wMinute, (unsigned)time.wSecond,
        (unsigned)time.wMilliseconds, (unsigned long)GetCurrentProcessId());
    if (length < 0 || !CreateDirectoryW(g_oot_flash_portable_path, NULL)) return NULL;
    wcscpy(suffix + length, L"\\flash-stage.log");
    return _wfopen(g_oot_flash_portable_path, L"w");
}
#endif

int vk_oot_flash_portable_enabled(void) {
#if defined(_WIN32)
    pthread_once(&g_oot_flash_portable_once, oot_flash_find_portable_marker);
    return g_oot_flash_portable_dir != 0;
#else
    return 0;
#endif
}

static void oot_flash_log_init(void) {
#if defined(_WIN32)
    const wchar_t *path = _wgetenv(L"DM_VK_OOT_FLASH_FILE");
    if (path && *path) g_oot_flash_sidecar = _wfopen(path, L"w");
    if (!g_oot_flash_sidecar && vk_oot_flash_portable_enabled()) {
        g_oot_flash_sidecar = oot_flash_open_portable_log();
        if (!g_oot_flash_sidecar) VKLOG("oot-flash-stage: automatic_sidecar_open_failed");
    }
#else
    const char *path = getenv("DM_VK_OOT_FLASH_FILE");
    if (path && *path) g_oot_flash_sidecar = fopen(path, "w");
#endif
    if (path && *path && !g_oot_flash_sidecar)
        VKLOG("oot-flash-stage: sidecar_open_failed");
}

void vk_oot_flash_log(const char *format, ...) {
    char row[3072];
    va_list args;
    va_start(args, format);
    const int length = vsnprintf(row, sizeof row, format, args);
    va_end(args);
    if (length < 0 || length >= (int)sizeof row) {
        VKLOG("oot-flash-stage: invalid_trace_row");
        return;
    }
    pthread_once(&g_oot_flash_log_once, oot_flash_log_init);
    if (g_oot_flash_sidecar) {
        pthread_mutex_lock(&g_oot_flash_log_mu);
        fprintf(g_oot_flash_sidecar, "[vk] oot-flash-stage: %s\n", row);
        fflush(g_oot_flash_sidecar);
        pthread_mutex_unlock(&g_oot_flash_log_mu);
    } else VKLOG("oot-flash-stage: %s", row);
}
