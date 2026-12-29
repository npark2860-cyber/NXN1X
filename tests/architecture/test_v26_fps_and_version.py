"""Regression tests for NXN1X 2.6 process name/version, Fortune's Weave 60 FPS patch, and Switch 2 deferred NVN acquire."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = REPO_ROOT / "build/release/bin"
CLANGXX = Path("C:/msys64/clangarm64/bin/clang++.exe")
CLANG = Path("C:/msys64/clangarm64/bin/clang.exe")


def query_pe_version_strings(pe_path: Path) -> dict[str, str]:
    ver = ctypes.WinDLL("version")
    ver.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    ver.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    ver.GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID]
    ver.GetFileVersionInfoW.restype = wintypes.BOOL
    ver.VerQueryValueW.argtypes = [
        wintypes.LPCVOID,
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.UINT),
    ]
    ver.VerQueryValueW.restype = wintypes.BOOL

    dummy = wintypes.DWORD(0)
    size = ver.GetFileVersionInfoSizeW(str(pe_path), ctypes.byref(dummy))
    if not size:
        raise RuntimeError(f"GetFileVersionInfoSizeW failed for {pe_path}")
    buf = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(str(pe_path), 0, size, buf):
        raise RuntimeError(f"GetFileVersionInfoW failed for {pe_path}")

    ptr = ctypes.c_void_p()
    length = wintypes.UINT(0)
    if not ver.VerQueryValueW(buf, r"\VarFileInfo\Translation", ctypes.byref(ptr), ctypes.byref(length)) or length.value < 4:
        raise RuntimeError("Missing VarFileInfo Translation")
    lang, codepage = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint16 * 2)).contents
    prefix = f"\\StringFileInfo\\{lang:04x}{codepage:04x}\\"

    result: dict[str, str] = {}
    for key in ("FileDescription", "ProductName", "FileVersion", "ProductVersion", "OriginalFilename"):
        s_ptr = ctypes.c_void_p()
        s_len = wintypes.UINT(0)
        if ver.VerQueryValueW(buf, prefix + key, ctypes.byref(s_ptr), ctypes.byref(s_len)) and s_len.value > 0:
            result[key] = ctypes.wstring_at(s_ptr.value)
    return result


FE_PATCH_CPP_HARNESS = r"""
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "fortune_weave_fps_patch.h"

namespace {

void WriteU32(std::vector<uint8_t>& img, size_t off, uint32_t v) {
    std::memcpy(img.data() + off, &v, 4);
}
void WriteU64(std::vector<uint8_t>& img, size_t off, uint64_t v) {
    std::memcpy(img.data() + off, &v, 8);
}
void WriteI64(std::vector<uint8_t>& img, size_t off, int64_t v) {
    std::memcpy(img.data() + off, &v, 8);
}

uint32_t EncodeAdrp(uint32_t rd, uint64_t pc, uint64_t target) {
    const int64_t pages = static_cast<int64_t>(target >> 12) - static_cast<int64_t>(pc >> 12);
    const uint32_t imm = static_cast<uint32_t>(pages) & 0x1FFFFFU;
    return 0x90000000U | ((imm & 3U) << 29) | ((imm >> 2) << 5) | rd;
}

uint32_t EncodeLdrX(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0xF9400000U | ((byte_off / 8U) << 10) | (rn << 5) | rt;
}

uint32_t EncodeAddX(uint32_t rd, uint32_t rn, uint32_t imm12) {
    return 0x91000000U | ((imm12 & 0xFFFU) << 10) | (rn << 5) | rd;
}

uint32_t EncodeLdrS(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0xBD400000U | ((byte_off / 4U) << 10) | (rn << 5) | rt;
}

uint32_t EncodeStrW(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0xB9000000U | ((byte_off / 4U) << 10) | (rn << 5) | rt;
}

// Build synthetic NSO image:
//   [0x0000 .. text_size) : .text (zero-padded up to 0x2000)
//   [0x2000 .. 0x3000)    : .rodata + MOD0 + dynamic + RELA/RELR + GOT at 0x2800
//   [0x4000 .. 0x5000)    : .data (global gxc* at 0x4000)
std::vector<uint8_t> BuildSyntheticImage(bool use_relr, size_t n_readers, bool second_candidate,
                                         uint32_t store_base_reg, size_t text_size = 0x900) {
    std::vector<uint8_t> img(0x5000, 0);
    WriteU32(img, 4, 0x2000); // MOD0 offset
    std::memcpy(img.data() + 0x2000, "MOD0", 4);
    const int32_t dyn_rel = 0x100; // dynamic at 0x2100
    std::memcpy(img.data() + 0x2004, &dyn_rel, 4);

    if (!use_relr) {
        // DT_RELA (7) = 0x2200, DT_RELASZ (8) = 48 (2 entries)
        WriteI64(img, 0x2100, 7);  WriteU64(img, 0x2108, 0x2200);
        WriteI64(img, 0x2110, 8);  WriteU64(img, 0x2118, 48);
        WriteI64(img, 0x2120, 0);  WriteU64(img, 0x2128, 0);
        // Entry 0: GOT[0x2800] -> 0x4000 (R_AARCH64_RELATIVE = 1027)
        WriteU64(img, 0x2200, 0x2800);
        WriteU64(img, 0x2208, 1027ULL);
        WriteI64(img, 0x2210, 0x4000);
        // Entry 1: GOT[0x2808] -> 0x4100
        WriteU64(img, 0x2218, 0x2808);
        WriteU64(img, 0x2220, 1027ULL);
        WriteI64(img, 0x2228, 0x4100);
    } else {
        // DT_RELRSZ (35) = 8, DT_RELR (36) = 0x2200
        WriteI64(img, 0x2100, 35); WriteU64(img, 0x2108, 8);
        WriteI64(img, 0x2110, 36); WriteU64(img, 0x2118, 0x2200);
        WriteI64(img, 0x2120, 0);  WriteU64(img, 0x2128, 0);
        WriteU64(img, 0x2200, 0x2800); // even entry: address 0x2800
        WriteU64(img, 0x2800, 0x4000); // in-place addend at 0x2800
    }

    size_t pc = 0x40;
    for (size_t r = 0; r < n_readers; ++r) {
        WriteU32(img, pc + 0,  EncodeAdrp(10, pc + 0, 0x2800));
        WriteU32(img, pc + 4,  EncodeLdrX(10, 10, 0x800));       // ldr x10, [x10, #0x800] (GOT)
        WriteU32(img, pc + 8,  EncodeLdrX(11, 10, 0));           // ldr x11, [x10]
        WriteU32(img, pc + 12, 0x52A84E08U);                     // movz w8, #0x4270, lsl #16 (60.0f)
        WriteU32(img, pc + 16, 0x1E270101U);                     // fmov s1, w8
        WriteU32(img, pc + 20, EncodeLdrS(0, 11, 0x1DC));        // ldr s0, [x11, #0x1dc]
        WriteU32(img, pc + 24, 0x5E21D800U);                     // scvtf s0, s0
        WriteU32(img, pc + 28, 0x1E201822U);                     // fdiv s2, s1, s0
        WriteU32(img, pc + 32, 0xD65F03C0U);                     // ret
        pc += 0x30;
    }

    // Menu 60 FPS store at pc
    WriteU32(img, pc + 0,  EncodeAdrp(10, pc + 0, 0x2800));
    WriteU32(img, pc + 4,  EncodeLdrX(10, 10, 0x800));
    WriteU32(img, pc + 8,  EncodeLdrX(store_base_reg, 10, 0));
    WriteU32(img, pc + 12, 0x52800788U);                         // movz w8, #60
    WriteU32(img, pc + 16, EncodeStrW(8, store_base_reg, 0x1DC));
    WriteU32(img, pc + 20, 0xD65F03C0U);
    pc += 0x20;

    // Gameplay 30 FPS store function at fixed offset 0x600:
    pc = 0x600;
    WriteU32(img, pc + 0,  EncodeAdrp(10, pc + 0, 0x2800));
    WriteU32(img, pc + 4,  EncodeLdrX(10, 10, 0x800));
    WriteU32(img, pc + 8,  EncodeLdrX(store_base_reg, 10, 0));
    WriteU32(img, pc + 12, 0x528003C8U);                         // movz w8, #30
    WriteU32(img, pc + 16, EncodeStrW(8, store_base_reg, 0x1DC));// str w8, [xB, #0x1dc]
    WriteU32(img, pc + 20, 0x2A0803E0U);                         // mov w0, w8 (verifies w8 stays 30!)
    WriteU32(img, pc + 24, 0xD65F03C0U);                         // ret

    if (second_candidate) {
        pc = 0x680;
        for (size_t r = 0; r < 8; ++r) {
            WriteU32(img, pc + 0,  EncodeAdrp(10, pc + 0, 0x4100));
            WriteU32(img, pc + 4,  EncodeAddX(10, 10, 0x100));
            WriteU32(img, pc + 8,  EncodeLdrX(11, 10, 0));
            WriteU32(img, pc + 12, 0x52A84E08U);
            WriteU32(img, pc + 16, 0x1E270101U);
            WriteU32(img, pc + 20, EncodeLdrS(0, 11, 0x20));
            WriteU32(img, pc + 24, 0x5E21D800U);
            WriteU32(img, pc + 28, 0x1E201822U);
            pc += 0x20;
        }
        WriteU32(img, pc + 0,  EncodeAdrp(10, pc + 0, 0x4100));
        WriteU32(img, pc + 4,  EncodeAddX(10, 10, 0x100));
        WriteU32(img, pc + 8,  EncodeLdrX(11, 10, 0));
        WriteU32(img, pc + 12, 0x528003C8U);
        WriteU32(img, pc + 16, EncodeStrW(8, 11, 0x20));
    }
    (void)text_size;
    return img;
}

void TestSiliconExecution(uint32_t base_reg) {
    auto img = BuildSyntheticImage(false, 9, false, base_reg, 0x900);
    const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
    assert(res.status == Loader::FortuneWeavePatchStatus::PatchedTrampoline);
    assert(res.global_offset == 0x4000);
    assert(res.field_offset == 0x1DC);
    assert(res.reader_count == 9);
    assert(res.patched_sites == 1);
    assert(res.stub_offset == 0x900);

    // Map image into executable memory, simulate relocation of GOT[0x2800] -> exec + 0x4000,
    // and point [exec + 0x4000] to a gxc buffer!
    uint8_t* exec = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, img.size(), MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    assert(exec != nullptr);
    std::memcpy(exec, img.data(), img.size());

    alignas(16) uint8_t gxc_obj[0x200] = {};
    const uint64_t global_slot_va = reinterpret_cast<uint64_t>(exec + 0x4000);
    const uint64_t gxc_va = reinterpret_cast<uint64_t>(gxc_obj);
    std::memcpy(exec + 0x2800, &global_slot_va, 8);
    std::memcpy(exec + 0x4000, &gxc_va, 8);
    FlushInstructionCache(GetCurrentProcess(), exec, img.size());

    // Call patched gameplay function at exec + 0x600 while verifying x16, x17, sp, NZCV, and w0 (== w8 == 30)!
    void* fn_addr = exec + 0x600;
    uint64_t ret_w0 = 0, out_x16 = 0, out_x17 = 0, out_nzcv = 0, sp_before = 0, sp_after = 0;
    __asm__ volatile(
        "mov %[sp0], sp\n\t"
        "movz x16, #0xBEEF\n\t"
        "movk x16, #0xDEAD, lsl #16\n\t"
        "movz x17, #0xCAFE\n\t"
        "movk x17, #0xFACE, lsl #16\n\t"
        "cmp x16, x16\n\t"          // sets Z=1, C=1, N=0, V=0
        "blr %[fn]\n\t"
        "mrs %[nzcv], nzcv\n\t"
        "mov %[w0], x0\n\t"
        "mov %[r16], x16\n\t"
        "mov %[r17], x17\n\t"
        "mov %[sp1], sp\n\t"
        : [w0] "=r"(ret_w0), [r16] "=r"(out_x16), [r17] "=r"(out_x17),
          [nzcv] "=r"(out_nzcv), [sp0] "=r"(sp_before), [sp1] "=r"(sp_after)
        : [fn] "r"(fn_addr)
        : "x0", "x8", "x9", "x10", "x11", "x16", "x17", "x30", "cc", "memory");

    uint32_t written_fps = 0;
    std::memcpy(&written_fps, gxc_obj + 0x1DC, 4);
    assert(written_fps == 60U);          // target FPS redirected 30 -> 60!
    assert((ret_w0 & 0xFFFFFFFFU) == 30U); // caller's w8 remained 30!
    if (base_reg != 16U) {
        assert(out_x16 == 0xDEADBEEFULL);
    }
    assert(out_x17 == 0xFACECAFEULL);
    assert(sp_before == sp_after);
    assert(((out_nzcv >> 30) & 1ULL) == 1ULL); // Z flag preserved!

    VirtualFree(exec, 0, MEM_RELEASE);
}

} // namespace

int main() {
    // 1. Silicon trampoline execution for normal base reg (x9 -> scratch x16) and x16 base reg (-> scratch x17)
    TestSiliconExecution(9);
    TestSiliconExecution(16);

    // 2. DT_RELR relocation path
    {
        auto img = BuildSyntheticImage(true, 8, false, 9);
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::PatchedTrampoline);
        assert(res.global_offset == 0x4000 && res.field_offset == 0x1DC);
    }

    // 3. Disabled (NXN1X_FE_60FPS=0) leaves image byte-for-byte untouched
    {
        auto img = BuildSyntheticImage(false, 9, false, 9);
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, false);
        assert(res.status == Loader::FortuneWeavePatchStatus::Disabled);
        assert(img == copy);
    }

    // 4. Too few readers (< 8) -> NotFound, untouched
    {
        auto img = BuildSyntheticImage(false, 7, false, 9);
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::NotFound);
        assert(img == copy);
    }

    // 5. Ambiguous (2 qualifying fields) -> Ambiguous, untouched
    {
        auto img = BuildSyntheticImage(false, 8, true, 9);
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::Ambiguous);
        assert(img == copy);
    }

    // 6. Zero .text tail padding: NoStubRoom when w8 is read after store, PatchedInPlace when followed by ret
    {
        auto img = BuildSyntheticImage(false, 8, false, 9, 0x1000);
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x1000, 0x1000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::NoStubRoom);
        assert(img == copy);

        WriteU32(img, 0x600 + 20, 0xD65F03C0U); // ret immediately after str w8, [x9, #0x1dc]
        const auto res2 = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x1000, 0x1000, 0x4000, true);
        assert(res2.status == Loader::FortuneWeavePatchStatus::PatchedInPlace);
        uint32_t patched_mov = 0;
        std::memcpy(&patched_mov, img.data() + 0x600 + 12, 4);
        assert(patched_mov == 0x52800788U); // movz w8, #60
    }

    // 7. Control-flow boundary & MOVK/LDP clobber guards:
    //    - A `ret` between `movz w8, #30` and `str w8, [x9, #0x1dc]` must NOT match as a 30-store.
    //    - A `movk w8, #1, lsl #16` between `movz w8, #30` and `str w8` must NOT match as a 30-store.
    {
        auto img = BuildSyntheticImage(false, 9, false, 9);
        // Insert `ret` at 0x600 + 12 and push `movz w8, #30` to 0x600 + 8 (before `ret`),
        // with the setter reloading `x9` after `ret`:
        WriteU32(img, 0x5EC, 0x528003C8U); // movz w8, #30 in previous function
        WriteU32(img, 0x5F0, 0xD65F03C0U); // ret ending previous function
        WriteU32(img, 0x5F4, EncodeAdrp(10, 0x5F4, 0x2800));
        WriteU32(img, 0x5F8, EncodeLdrX(10, 10, 0x800));
        WriteU32(img, 0x5FC, EncodeLdrX(9, 10, 0));
        WriteU32(img, 0x600, EncodeStrW(8, 9, 0x1DC)); // dynamic store of incoming w8!
        for (size_t off = 0x604; off <= 0x618; off += 4) WriteU32(img, off, 0xD503201FU); // nop
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::NotFound);
        assert(img == copy);
    }
    {
        auto img = BuildSyntheticImage(false, 9, false, 9);
        // movz w8, #30; movk w8, #1, lsl #16 -> value is 0x1001E, NOT 30!
        WriteU32(img, 0x600 + 12, 0x528003C8U); // movz w8, #30
        WriteU32(img, 0x600 + 16, 0x72A00028U); // movk w8, #1, lsl #16
        WriteU32(img, 0x600 + 20, EncodeStrW(8, 9, 0x1DC));
        const auto copy = img;
        const auto res = Loader::ApplyFortuneWeave60FpsPatch(img, 0, 0x900, 0x2000, 0x4000, true);
        assert(res.status == Loader::FortuneWeavePatchStatus::NotFound);
        assert(img == copy);
    }

    std::puts("FE_PATCH_TESTS_OK");
    return 0;
}
"""


SW2_DEFERRED_ACQ_C_HARNESS_TEMPLATE = r"""
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Export stub callbacks required by nxn1x_nvn_sw2.dll imports from NXN1X.exe
{CALLBACK_STUBS}

static uint64_t host_now_ns(void) {{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (uint64_t)((unsigned __int128)c.QuadPart * 1000000000u / (uint64_t)f.QuadPart);
}}

// Mirror win_t / sync_t / queue_t prefix layouts from modules/nvn_sw2/dm/gfx/nvn/nvn_obj.h
typedef struct {{ uint32_t magic, fenced; uint64_t fence; }} test_sync_t;
typedef struct {{ uint32_t magic; void *dev; uint64_t submits; int origin_ll; uint64_t serial; _Atomic uint64_t wait_acq; }} test_queue_t;
typedef struct {{
    uint32_t magic;
    int independent_pair;
    void *native;
    int32_t ntex, interval, next, active, crop[4];
    void *tex[4];
    uint64_t presents, avail[4], pace, ticket[4], render_fence[4];
    uint64_t pending_acq;
}} test_win_t;

typedef void *(*pfn_bootstrap)(const char *);
typedef void (*pfn_set_ksleep)(int (*)(uint64_t));
typedef void (*pfn_set_title)(unsigned long long);
typedef void (*pfn_win_defaults)(void *);
typedef void (*pfn_win_set_tex)(void *, int, void *const *);
typedef uint8_t (*pfn_win_init)(void *, const void *);
typedef void (*pfn_win_fin)(void *);
typedef int (*pfn_win_acq)(void *, void *, int *);
typedef uint8_t (*pfn_sync_init)(void *, void *);
typedef int (*pfn_sync_wait)(const void *, uint64_t);
typedef uint8_t (*pfn_queue_wait_sync)(void *, const void *);

static pfn_queue_wait_sync g_qws;
static pfn_win_fin g_wfin;
static pfn_sync_wait g_swait;
static void *g_reent_queue;
static void *g_reent_sync_a;
static void *g_reent_sync_b;
static void *g_reent_win;
static int g_ksleep_mode;
static int g_ksleep_reentered;

// Simulates NCE S52::KSleep yielding Core 0 while acq_pace_do is mid-flight on the stack,
// scheduling another guest fiber on the SAME OS thread that triggers acq_ensure_present_returned
// (Zelda: Ocarina of Time S2 deadlock at frame 71) or nvnWindowFinalize.
static int fake_ksleep(uint64_t ns) {{
    if (g_ksleep_mode == 1 && !g_ksleep_reentered) {{
        g_ksleep_reentered = 1;
        assert(g_qws(g_reent_queue, g_reent_sync_a) == 1);
        // Second QueueWaitSync flushes sync_a through s46_queue_wait_acq -> acq_ensure_present_returned
        // on this exact OS thread while sync_a is mid-pace: old state==1 cond_wait deadlocked 100%!
        assert(g_qws(g_reent_queue, g_reent_sync_b) == 1);
        // Polling the same sync with timeout=0 from another fiber must also return TIMEOUT_EXPIRED (2) immediately
        assert(g_swait(g_reent_sync_a, 0) == 2);
        Sleep((DWORD)(ns / 1000000ull));
        return 1;
    }}
    if (g_ksleep_mode == 2 && !g_ksleep_reentered) {{
        g_ksleep_reentered = 1;
        // Same-core nvnWindowFinalize while acq_pace_do is mid-sleep on this window must never deadlock or UAF!
        g_wfin(g_reent_win);
        return 1;
    }}
    return 0;
}}

int main(int argc, char **argv) {{
    assert(argc == 2);
    HMODULE dll = LoadLibraryW(L"nxn1x_nvn_sw2.dll");
    if (!dll) {{
        fprintf(stderr, "LoadLibraryW failed: %lu\n", (unsigned long)GetLastError());
        return 2;
    }}
    pfn_bootstrap boot = (pfn_bootstrap)(void *)GetProcAddress(dll, "nvnh_bootstrap_loader");
    pfn_set_ksleep set_ksleep = (pfn_set_ksleep)(void *)GetProcAddress(dll, "nvnh_set_ksleep");
    pfn_set_title set_title = (pfn_set_title)(void *)GetProcAddress(dll, "nvnh_set_title");
    assert(boot != NULL && set_ksleep != NULL && set_title != NULL);

    pfn_win_defaults win_defaults = (pfn_win_defaults)boot("nvnWindowBuilderSetDefaults");
    pfn_win_set_tex win_set_tex = (pfn_win_set_tex)boot("nvnWindowBuilderSetTextures");
    pfn_win_init win_init = (pfn_win_init)boot("nvnWindowInitialize");
    pfn_win_fin win_fin = (pfn_win_fin)boot("nvnWindowFinalize");
    pfn_win_acq win_acq = (pfn_win_acq)boot("nvnWindowAcquireTexture");
    pfn_sync_init sync_init = (pfn_sync_init)boot("nvnSyncInitialize");
    pfn_sync_wait sync_wait = (pfn_sync_wait)boot("nvnSyncWait");
    pfn_queue_wait_sync queue_wait_sync = (pfn_queue_wait_sync)boot("nvnQueueWaitSync");
    assert(win_defaults && win_set_tex && win_init && win_fin && win_acq && sync_init && sync_wait && queue_wait_sync);

    _Alignas(64) uint8_t wb[128] = {{0}};
    _Alignas(64) uint8_t win_buf[384] = {{0}};
    _Alignas(64) uint8_t sync_buf[64] = {{0}};
    _Alignas(64) uint8_t sync2_buf[64] = {{0}};
    _Alignas(64) uint8_t queue_buf[8192] = {{0}};
    void *null_tex[2] = {{NULL, NULL}};

    win_defaults(wb);
    win_set_tex(wb, 2, null_tex);
    assert(win_init(win_buf, wb) == 1);
    assert(sync_init(sync_buf, NULL) == 1);
    assert(sync_init(sync2_buf, NULL) == 1);

    test_win_t *w = (test_win_t *)win_buf;
    test_sync_t *s = (test_sync_t *)sync_buf;
    test_sync_t *s2 = (test_sync_t *)sync2_buf;
    test_queue_t *q = (test_queue_t *)queue_buf;

    // 1) Zelda: Ocarina of Time S2 (0400486024DEC000) MUST use 054bb87 synchronous acquire pacing:
    //    nvnWindowAcquireTexture sleeps synchronously until avail[slot] and marks fenced == 2u.
    set_title(0x0400486024DEC000ULL);
    const uint64_t t_oot0 = host_now_ns();
    w->avail[0] = t_oot0 + 30000000ull;
    int idx = -1;
    assert(win_acq(win_buf, sync_buf, &idx) == 0);
    assert(idx == 0);
    assert((host_now_ns() - t_oot0) >= 20000000ull);
    assert(s->fenced == 2u);
    assert(w->pending_acq == 0);
    w->next = 0;

    // 2) Super Mario Bros. Wonder S2 (040015100B514001):
    //    Schedule slot 0 release 35 ms in the future: AcquireTexture MUST return immediately (deferred),
    //    poll(0) MUST return TIMEOUT_EXPIRED (2), and blocking SyncWait(-1) MUST sleep and return CONDITION_SATISFIED (1).
    set_title(0x040015100B514001ULL);
    const uint64_t t0 = host_now_ns();
    w->avail[0] = t0 + 35000000ull;
    idx = -1;
    assert(win_acq(win_buf, sync_buf, &idx) == 0);
    const uint64_t t_after_acq = host_now_ns();
    assert(idx == 0);
    assert((t_after_acq - t0) < 15000000ull); // returned immediately (< 15 ms, typically < 0.2 ms)
    assert(s->fenced == 4u);
    assert((s->fence & (1ull << 62)) != 0);

    // Non-consuming poll while deadline is still in the future -> TIMEOUT_EXPIRED (2)
    assert(sync_wait(sync_buf, 0) == 2);

    // QueueWaitSync records the deferred acquire ID on queue->wait_acq
    assert(queue_wait_sync(queue_buf, sync_buf) == 1);
    assert(q->wait_acq == s->fence);

    // Blocking SyncWait waits out the remaining ~35 ms -> CONDITION_SATISFIED (1)
    assert(sync_wait(sync_buf, UINT64_MAX) == 1);
    assert((host_now_ns() - t0) >= 25000000ull);

    // Subsequent poll sees completed state -> ALREADY_SIGNALED (0)
    assert(sync_wait(sync_buf, 0) == 0);
    assert(w->pending_acq == 0);

    // WindowFinalize cancels an unwaited pending acquire without blocking 500 ms
    const uint64_t tf0 = host_now_ns();
    w->avail[1] = tf0 + 500000000ull;
    assert(win_acq(win_buf, sync2_buf, &idx) == 0);
    assert(idx == 1);
    win_fin(win_buf);
    assert(sync_wait(sync2_buf, UINT64_MAX) == 0); // canceled window: already done, 0 ms wait
    assert((host_now_ns() - tf0) < 50000000ull);

    // Zelda: Ocarina of Time S2 (0400486024DEC000) regression:
    // Re-entering acq_ensure_present_returned or nvnWindowFinalize from inside S52::KSleep
    // while acq_pace_do is mid-flight on the same core MUST NEVER deadlock!
    _Alignas(64) uint8_t win2_buf[384] = {{0}};
    _Alignas(64) uint8_t win3_buf[384] = {{0}};
    _Alignas(64) uint8_t sync_a_buf[64] = {{0}};
    _Alignas(64) uint8_t sync_b_buf[64] = {{0}};
    assert(win_init(win2_buf, wb) == 1);
    assert(win_init(win3_buf, wb) == 1);
    assert(sync_init(sync_a_buf, NULL) == 1);
    assert(sync_init(sync_b_buf, NULL) == 1);
    test_win_t *w2 = (test_win_t *)win2_buf;
    test_win_t *w3 = (test_win_t *)win3_buf;
    g_qws = queue_wait_sync;
    g_wfin = win_fin;
    g_swait = sync_wait;
    g_reent_queue = queue_buf;
    g_reent_sync_a = sync_a_buf;
    g_reent_sync_b = sync_b_buf;
    g_reent_win = win2_buf;
    set_ksleep(fake_ksleep);

    // Subtest A: acq_ensure_present_returned re-entered while sync_a is mid-pace in S52::KSleep
    g_ksleep_mode = 1;
    g_ksleep_reentered = 0;
    const uint64_t tz0 = host_now_ns();
    w2->avail[0] = tz0 + 25000000ull;
    w3->avail[0] = 0;
    assert(win_acq(win2_buf, sync_a_buf, &idx) == 0 && idx == 0);
    assert(win_acq(win3_buf, sync_b_buf, &idx) == 0 && idx == 0);
    assert(sync_wait(sync_a_buf, UINT64_MAX) == 1);
    assert(g_ksleep_reentered == 1);
    assert(sync_wait(sync_b_buf, UINT64_MAX) == 0);
    win_fin(win3_buf);

    // Subtest B: nvnWindowFinalize re-entered while sync_a is mid-pace in S52::KSleep
    g_ksleep_mode = 2;
    g_ksleep_reentered = 0;
    const uint64_t tz1 = host_now_ns();
    w2->avail[1] = tz1 + 25000000ull;
    assert(win_acq(win2_buf, sync_a_buf, &idx) == 0 && idx == 1);
    assert(sync_wait(sync_a_buf, UINT64_MAX) == 1 || sync_wait(sync_a_buf, 0) == 0);
    assert(g_ksleep_reentered == 1);
    assert((host_now_ns() - tz1) < 100000000ull);
    set_ksleep(NULL);

    puts("SW2_DEFERRED_ACQ_OK");
    fflush(stdout);
    TerminateProcess(GetCurrentProcess(), 0);
    return 0;
}}
"""


def parse_callback_names() -> list[str]:
    names: list[str] = []
    for raw in (REPO_ROOT / "source/src/nvn_host/nxn1x_exe_callbacks.def").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith(";") and line.upper() not in ("EXPORTS",) and not line.upper().startswith("LIBRARY"):
            names.append(line.split()[0])
    return names


def parse_zero_context_diff(diff_text: str) -> tuple[list[str], list[int]]:
    """Removed lines and the new-side line numbers of added lines, from a `git diff -U0` of one file."""
    removed: list[str] = []
    added_lines: list[int] = []
    new_line = 0
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            new_start = line.split("+", 1)[1].split(" ", 1)[0]
            new_line = int(new_start.split(",", 1)[0])
        elif line.startswith("+++") or line.startswith("---"):
            continue
        elif line.startswith("-"):
            removed.append(line[1:])
        elif line.startswith("+"):
            added_lines.append(new_line)
            new_line += 1
    return removed, added_lines


def camera_cut_line_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """1-based inclusive ranges of the v2.6.1 OoT DLSS camera cut: odl_camera_cut and its block in ootdl_dispatch."""
    ranges: list[tuple[int, int]] = []
    for i, text in enumerate(lines):
        if text.startswith("// camera cut (Longshot"):
            end = next(j for j in range(i, len(lines)) if lines[j] == "}")
            ranges.append((i + 1, end + 1))
        elif text == "        have_m = odl_reprojection(vp, prev, pc.m);":
            end = next(j for j in range(i, len(lines)) if "the history starts again" in lines[j])
            ranges.append((i + 1, end + 1))
    return ranges


class V26FpsAndVersionTests(unittest.TestCase):
    @unittest.skipUnless((BIN_DIR / "NXN1X.exe").is_file(), "NXN1X.exe not built yet")
    def test_exe_version_info_and_process_name_cleanup(self) -> None:
        info = query_pe_version_strings(BIN_DIR / "NXN1X.exe")
        self.assertEqual(info.get("FileDescription"), "NXN1X")
        self.assertEqual(info.get("ProductName"), "NXN1X")
        self.assertEqual(info.get("FileVersion"), "3.0.1.0")
        self.assertEqual(info.get("ProductVersion"), "3.0.1.0")
        self.assertEqual(info.get("OriginalFilename"), "NXN1X.exe")

        scm_rev = (REPO_ROOT / "build/release/src/common/scm_rev.cpp").read_text(encoding="utf-8")
        self.assertIn('#define BUILD_VERSION "3.0.1"', scm_rev)
        self.assertIn('#define BUILD_FULLNAME "NXN1X"', scm_rev)

        main_cpp = (REPO_ROOT / "source/src/yuzu/main.cpp").read_text(encoding="utf-8")
        self.assertIn("RefreshWindowsMuiCacheFriendlyName", main_cpp)
        self.assertIn("SetCurrentProcessExplicitAppUserModelID", main_cpp)
        self.assertIn(".FriendlyAppName", main_cpp)

    def test_sw1_hyrule_warriors_2x_array_stripe_fix_ported(self) -> None:
        sw1_vk_h = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk.h").read_text(encoding="utf-8")
        sw1_tex_c = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_tex.c").read_text(encoding="utf-8")
        sw1_exec_c = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_exec.c").read_text(encoding="utf-8")
        self.assertIn("int vk_rescale_array_on(void);", sw1_vk_h)
        self.assertIn("SCALE2X_ARRAY_MAX_LAYERS = 16", sw1_tex_c)
        self.assertIn("NXN1X_SCALE2X_ARRAY", sw1_tex_c)
        self.assertIn("im->layers ? im->layers : 1", sw1_tex_c)
        self.assertIn("if (arrays && !singles) return;", sw1_exec_c)
        self.assertIn("2X array: %ux%u target of %u layers", sw1_exec_c)
        if (BIN_DIR / "nxn1x_nvn_sw1.dll").is_file():
            dll_bytes = (BIN_DIR / "nxn1x_nvn_sw1.dll").read_bytes()
            self.assertIn(b"NXN1X_SCALE2X_ARRAY", dll_bytes)

    def test_streamline_explicit_fg_source_survives_fgquit_and_resets_per_boot(self) -> None:
        sl_cpp = (REPO_ROOT / "source/src/video_core/renderer_vulkan/nvn_streamline.cpp").read_text(encoding="utf-8")
        self.assertIn("0x0400486024DEC000ULL", sl_cpp)
        self.assertIn("explicit_source.load(std::memory_order_relaxed)", sl_cpp)
        self.assertGreaterEqual(sl_cpp.count("discovery_quit.store(false"), 4)

    @unittest.skipUnless(CLANGXX.is_file(), "MSYS2 clang++ not available")
    def test_fortune_weave_60fps_patch_and_arm64_trampoline_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "test_fe_patch.cpp"
            exe = tmp_dir / "test_fe_patch.exe"
            src.write_text(FE_PATCH_CPP_HARNESS, encoding="utf-8")
            subprocess.check_call([
                str(CLANGXX),
                "-std=c++20",
                "-O2",
                "-static",
                f"-I{REPO_ROOT / 'source/src/core/loader'}",
                str(src),
                "-o",
                str(exe),
            ])
            env = os.environ.copy()
            env["PATH"] = f"{CLANGXX.parent}{os.pathsep}{env.get('PATH', '')}"
            out = subprocess.check_output([str(exe)], env=env, text=True)
            self.assertIn("FE_PATCH_TESTS_OK", out)

    @unittest.skipUnless(CLANG.is_file() and (BIN_DIR / "nxn1x_nvn_sw2.dll").is_file(),
                         "clang or nxn1x_nvn_sw2.dll not available")
    def test_sw2_dll_deferred_acquire_sync_live_execution(self) -> None:
        stubs = []
        for sym in parse_callback_names():
            if sym == "nvn_fg_hold_fps":
                stubs.append("__declspec(dllexport) double nvn_fg_hold_fps(void) { return 0.0; }")
            else:
                stubs.append(f"__declspec(dllexport) uint64_t {sym}(void) {{ return 0; }}")

        c_code = SW2_DEFERRED_ACQ_C_HARNESS_TEMPLATE.format(CALLBACK_STUBS="\n".join(stubs))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "host_stub.c"
            # Must be named NXN1X.exe so nxn1x_nvn_sw2.dll resolves its PE import table against the host module
            exe = tmp_dir / "NXN1X.exe"
            src.write_text(c_code, encoding="utf-8")
            shutil.copy2(BIN_DIR / "nxn1x_nvn_sw2.dll", tmp_dir / "nxn1x_nvn_sw2.dll")
            subprocess.check_call([
                str(CLANG),
                "-std=c11",
                "-O2",
                str(src),
                str(REPO_ROOT / "source/src/nvn_host/nxn1x_exe_callbacks.def"),
                "-o",
                str(exe),
            ])
            env = os.environ.copy()
            env["DM_VK_LINK"] = "0"
            env["DM_CRASH_CATCH"] = "0"
            env["PATH"] = f"{CLANG.parent}{os.pathsep}{env.get('PATH', '')}"
            out = subprocess.check_output([str(exe), "run"], cwd=str(tmp_dir), env=env, text=True, timeout=15)
            self.assertIn("SW2_DEFERRED_ACQ_OK", out)

    def test_oot_baseline_restored_and_wonder_defer_scoped(self) -> None:
        # v2.6.1 + v2.7 (user-approved 12-07): OoT DLSS camera cut (odl_camera_cut and its ootdl_dispatch block)
        # must stay intact and unmodified from 51807b3, and Yoshi's vsmir / pkg_level_upload must remain default-off.
        exec_rel = "modules/nvn_sw2/dm/windows/gfx_vk_exec.c"
        current = (REPO_ROOT / exec_rel).read_text(encoding="utf-8").splitlines()
        allowed = camera_cut_line_ranges(current)
        self.assertEqual(len(allowed), 2, "odl_camera_cut and its ootdl_dispatch block must both be present")

        exec_diff_from_261 = subprocess.check_output(
            ["git", "diff", "-U0", "51807b3", "--", exec_rel],
            cwd=str(REPO_ROOT),
            text=True,
            encoding="utf-8",
        )
        _, added_since_261 = parse_zero_context_diff(exec_diff_from_261)
        touched_oot_cut = [n for n in added_since_261 if any(lo <= n <= hi for lo, hi in allowed)]
        self.assertEqual(touched_oot_cut, [], "OoT camera-cut / ootdl_dispatch lines must remain untouched from 2.6.1")

        policy_c = (REPO_ROOT / "modules/nvn_sw2/dm/nxn1x/nvnh_policy.c").read_text(encoding="utf-8")
        self.assertIn("v[NVNH_OPT_PKG_LEVEL_UPLOAD]    = 0;", policy_c)
        self.assertIn("v[NVNH_OPT_VS_MIRROR]           = 0;", policy_c)
        self.assertIn("0x0400245021D2C000ull", policy_c)

        hle_c = (REPO_ROOT / "modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c").read_text(encoding="utf-8")
        self.assertIn("tid == 0x040015100B514001ULL", hle_c)
        self.assertNotIn("present_unpaced", hle_c)

        sl_cpp = (
            REPO_ROOT / "source/src/video_core/renderer_vulkan/nvn_streamline.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("sl::ResourceLifecycle::eOnlyValidNow", sl_cpp)
        self.assertIn("cadence.Multiplier(target, max_generated)", sl_cpp)
        self.assertNotIn("BeforePresentLocked", sl_cpp)

        sc_cpp = (
            REPO_ROOT / "source/src/video_core/renderer_vulkan/vk_swapchain.cpp"
        ).read_text(encoding="utf-8")
        self.assertNotIn("dlss_frame_generation", sc_cpp)
        self.assertNotIn("NvnStreamline::Lock", sc_cpp)

        pm_cpp = (
            REPO_ROOT / "source/src/video_core/renderer_vulkan/vk_present_manager.cpp"
        ).read_text(encoding="utf-8")
        self.assertNotIn("NvnStreamline::Lock", pm_cpp)


if __name__ == "__main__":
    unittest.main()
