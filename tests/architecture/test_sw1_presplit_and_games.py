"""Regression tests for Switch 1 pre-split parity, s3 occlusion default, Catherine Full Body, and FF12 2X safety."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLANG = Path("C:/msys64/clangarm64/bin/clang.exe")
CLANGXX = Path("C:/msys64/clangarm64/bin/clang++.exe")


class Switch1PreSplitAndGameFixesTests(unittest.TestCase):
    def test_gmem_map_entries_matches_shader_recompiler_abi(self) -> None:
        shader_info = (REPO_ROOT / "source/src/shader_recompiler/shader_info.h").read_text(encoding="utf-8")
        sw1_abi = (REPO_ROOT / "modules/nvn_sw1/dm/gfx/nvn/dmsh_abi.h").read_text(encoding="utf-8")
        sw2_abi = (REPO_ROOT / "modules/nvn_sw2/dm/gfx/nvn/dmsh_abi.h").read_text(encoding="utf-8")

        m_log2 = re.search(r"GMEM_MAP_ENTRIES_LOG2\s*=\s*(\d+)", shader_info)
        self.assertIsNotNone(m_log2, "GMEM_MAP_ENTRIES_LOG2 missing in shader_info.h")
        expected_entries = 1 << int(m_log2.group(1))

        m_sw1 = re.search(r"#define\s+DMSH_GMEM_MAP_ENTRIES\s+(\d+)", sw1_abi)
        m_sw2 = re.search(r"#define\s+DMSH_GMEM_MAP_ENTRIES\s+(\d+)", sw2_abi)
        self.assertIsNotNone(m_sw1)
        self.assertIsNotNone(m_sw2)
        self.assertEqual(int(m_sw1.group(1)), expected_entries)
        self.assertEqual(int(m_sw2.group(1)), expected_entries)

    def test_sw1_presplit_ports_present(self) -> None:
        vk_core = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_core.c").read_text(encoding="utf-8")
        hle_nvn = (REPO_ROOT / "modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c").read_text(encoding="utf-8")
        vk_h = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk.h").read_text(encoding="utf-8")
        vk_tex = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_tex.c").read_text(encoding="utf-8")
        vk_exec = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_exec.c").read_text(encoding="utf-8")
        vk_eden = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_eden.inc").read_text(encoding="utf-8")

        # 1. occs3all default s3 occlusion mode for FF Resonance, Octopath Traveler, Triangle Strategy
        self.assertIn("occ-s3: default for every title (occs3all", vk_core)

        # 2. fghold for DLSS-G frame pacing on uncapped Switch 1 games
        self.assertIn("nvn_fg_hold_fps()", hle_nvn)

        # 3. rtrule generalized block-compressed & E5B9G9R9 render-target views
        self.assertIn("vk_raw_block_view", vk_h)
        self.assertIn("vk_rt_reinterp", vk_h)
        self.assertIn("no_rt_upgrade", vk_h)
        self.assertIn("int vk_raw_block_view(VkFormat img, VkFormat view)", vk_tex)
        self.assertIn("int vk_rt_reinterp(VkFormat f)", vk_tex)
        self.assertIn("vk_raw_block_view(im->fmt, vk_view_fmt)", vk_exec)
        self.assertIn("rtskip: draw with no usable render target skipped", vk_exec)

        # 4. csskip 500 ms compute pipeline compile cap
        self.assertIn("CSSKIP_WAIT_NS", vk_eden)
        self.assertIn("eden_dispatch_ready(c->ep, cs->key)", vk_eden)

    def test_catherine_and_sw1_policy_profiles(self) -> None:
        policy_c = (REPO_ROOT / "modules/nvn_sw1/dm/nxn1x/nvnh_policy.c").read_text(encoding="utf-8")
        for tid in ("0x0100BC4010896000", "0x0100BF00112C0000", "0x010018E00A146000"):
            self.assertIn(tid.lower(), policy_c.lower(), f"Missing Catherine profile {tid} in SW1 nvnh_policy.c")
        self.assertIn("v[NVNH_OPT_OCC_S3] = 1;", policy_c)

    def test_sw1_pipeline_cache_bumped_without_touching_sw2_cache(self) -> None:
        cache_cpp = (REPO_ROOT / "source/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp").read_text(encoding="utf-8")
        self.assertIn("constexpr u32 CACHE_VERSION = 24;", cache_cpp)
        self.assertIn("constexpr u32 SW1_CACHE_GENERATION = 25;", cache_cpp)
        self.assertIn('fmt::format("{}.sw1.v{}.bin", stem, SW1_CACHE_GENERATION)', cache_cpp)

    def test_sw1_2x_scaling_null_and_self_blit_guards(self) -> None:
        vk_h = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk.h").read_text(encoding="utf-8")
        vk_tex = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_tex.c").read_text(encoding="utf-8")
        vk_exec = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_exec.c").read_text(encoding="utf-8")

        self.assertIn("void vk_scale_drop_img(vkimg_t *im);", vk_h)
        self.assertIn("vk_scale_drop_img(im);", vk_tex)
        self.assertIn("if (!src || !dst || !src->img || !dst->img) return;", vk_tex)
        self.assertIn("if (attachment != VK_VIEW_ATTACHMENT || g_vk_tex_wk) return VK_NULL_HANDLE;", vk_tex)
        self.assertIn("s != d && s->scaled_valid && s->scaled", vk_exec)
        self.assertIn("d->scaled && s->scaled && d->scaled->img && s->scaled->img", vk_exec)

    @unittest.skipUnless(CLANGXX.is_file(), "MSYS2 clang++ required for native C++ shader merge test")
    def test_vertex_ab_merge_and_c1_slice_execution(self) -> None:
        env_h = REPO_ROOT / "source/src/video_core/nvn/nvn_shader_env.h"
        env_cpp = REPO_ROOT / "source/src/video_core/nvn/nvn_shader_env.cpp"
        self.assertIn("MergedVertexAB", env_h.read_text(encoding="utf-8"))
        self.assertIn("MergedVertexAB", env_cpp.read_text(encoding="utf-8"))

        # Compile and run a standalone C++ test exercising the exact VertexA + VertexB binary merge & C1 slice rules
        harness = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

// Include the extracted pure merge header under test
#include "video_core/nvn/nvn_vertex_ab.h"

int main() {
    using namespace VideoCommon::Nvn;

    // Build a synthetic Catherine: Full Body two-part VertexA + VertexB shader:
    // Header: 0x30 bytes (magic 0x12345678)
    // Part A SPH: 0x50 bytes at 0x30 (shader type 0 in bits 10..13, version 1 in bits 0..4)
    // Part A code: 32 bytes (1 bundle: [sched, NOP, EXIT (CC.T), SELF_BRA]) -> a_len = 0x50 + 0x20 = 0x70
    // Part B header: 0x30 bytes at c1_offset = 0x30 + 0x70 = 0xa0 -> b_sph = 0xd0
    // Part B SPH: 0x50 bytes at 0xd0 (shader type 1 in bits 10..13, version 1 in bits 0..4)
    // Part B code: 32 bytes (1 bundle: [sched, MOV, EXIT (CC.T), SELF_BRA]) -> b_len = 0x70
    // C1 constants: 16 bytes at 0xd0 + 0x70 = 0x140..0x150
    std::vector<u8> code(0x150, 0);
    const u32 magic = 0x12345678u;
    std::memcpy(code.data(), &magic, 4);

    const u32 a_sph = 0x30u, a_len = 0x70u;
    const u32 c1_off_ctl = 0xa0u;
    const u32 b_sph = c1_off_ctl + 0x30u, b_len = 0x70u;

    // SPH A: type 0, lmem = 0x20, imap word 5 = 0x0000000f
    const u32 sa0 = 1u | (0u << 10) | (1u << 24);
    const u32 sa1 = 0x20u;
    const u32 sa5 = 0x0000000fu;
    std::memcpy(code.data() + a_sph + 0, &sa0, 4);
    std::memcpy(code.data() + a_sph + 4, &sa1, 4);
    std::memcpy(code.data() + a_sph + 20, &sa5, 4);

    // Part A bundle at 0x80:
    // +0x00: scheduling word containing 0xe30...0xf pattern that MUST NOT be rewritten!
    const u64 fake_sched = (0xe30ull << 52) | 0xfull;
    const u64 predicated_fcsm_exit = (0xe30ull << 52) | 0x15ull; // CC != 0xf -> untouched
    const u64 uncond_exit = (0xe30ull << 52) | (0x7ull << 16) | 0xfull; // CC == 0xf -> rewritten to BRA +16!
    const u64 self_bra = 0xE2400FFFFF87000FULL;
    std::memcpy(code.data() + 0x80, &fake_sched, 8);
    std::memcpy(code.data() + 0x88, &predicated_fcsm_exit, 8);
    std::memcpy(code.data() + 0x90, &uncond_exit, 8);
    std::memcpy(code.data() + 0x98, &self_bra, 8);

    // SPH B: type 1, lmem = 0x10 (smaller than A's 0x20!), imap word 5 = 0x000000f0
    const u32 sb0 = 1u | (1u << 10) | (2u << 24);
    const u32 sb1 = 0x10u | (0xaaull << 24);
    const u32 sb5 = 0x000000f0u;
    std::memcpy(code.data() + b_sph + 0, &sb0, 4);
    std::memcpy(code.data() + b_sph + 4, &sb1, 4);
    std::memcpy(code.data() + b_sph + 20, &sb5, 4);

    // Part B bundle at 0x120:
    const u64 b_sched = 0x001f8000fc0007e0ull;
    const u64 b_inst0 = 0x5c98078000570000ull;
    std::memcpy(code.data() + 0x120, &b_sched, 8);
    std::memcpy(code.data() + 0x128, &b_inst0, 8);
    std::memcpy(code.data() + 0x130, &uncond_exit, 8);
    std::memcpy(code.data() + 0x138, &self_bra, 8);

    // Real C1 at 0x140..0x150:
    for (u32 i = 0; i < 16; ++i) {
        code[0x140 + i] = static_cast<u8>(0xA0 + i);
    }

    std::array<u8, 0x880> ctl{};
    const u32 c1_sz_ctl = 0x10u;
    const u32 code_sz_ctl = static_cast<u32>(code.size());
    const u32 prog_start = 0x30u;
    std::memcpy(ctl.data() + 0x6fc, &c1_sz_ctl, 4);
    std::memcpy(ctl.data() + 0x700, &c1_off_ctl, 4);
    std::memcpy(ctl.data() + 0x704, &code_sz_ctl, 4);
    std::memcpy(ctl.data() + 0x708, &prog_start, 4);
    std::memcpy(ctl.data() + 0x748, &a_sph, 4);
    std::memcpy(ctl.data() + 0x74c, &a_len, 4);
    std::memcpy(ctl.data() + 0x754, &b_sph, 4);
    std::memcpy(ctl.data() + 0x758, &b_len, 4);

    const auto merged = TryMergeVertexAB(code, std::span<const u8>(ctl.data(), 0x760));
    assert(merged.has_value());
    // Merged program starts with 0x50 SPH + 0x20 A + 0x20 B = 0x90 bytes
    assert(merged->program.size() == 0x90u);

    // Verify merged SPH word 0 has shader type 1 (from B) and ORed high flags from A & B
    u32 mw0 = 0, mw1 = 0, mw5 = 0;
    std::memcpy(&mw0, merged->program.data() + 0, 4);
    std::memcpy(&mw1, merged->program.data() + 4, 4);
    std::memcpy(&mw5, merged->program.data() + 20, 4);
    assert(((mw0 >> 10) & 0xfu) == 1u);
    assert((mw0 >> 24) == 3u);
    assert((mw1 & 0xffffffu) == 0x20u); // max(0x20, 0x10)
    assert((mw1 >> 24) == 0xaau);       // top byte from B
    assert(mw5 == 0xffu);               // ORed attribute map

    // Verify scheduling word at +0x50 was NOT rewritten, and Part A's SELF_BRANCH became NOP
    // while Part B's SELF_BRANCH remained intact for GenericEnvironment::TryFindSize()!
    u64 out_sched = 0, out_fcsm = 0, out_bra = 0, out_a_nop = 0, out_b_inst0 = 0, out_b_self = 0;
    std::memcpy(&out_sched, merged->program.data() + 0x50, 8);
    std::memcpy(&out_fcsm, merged->program.data() + 0x58, 8);
    std::memcpy(&out_bra, merged->program.data() + 0x60, 8);
    std::memcpy(&out_a_nop, merged->program.data() + 0x68, 8);
    std::memcpy(&out_b_inst0, merged->program.data() + 0x78, 8);
    std::memcpy(&out_b_self, merged->program.data() + 0x88, 8);
    assert(out_sched == fake_sched);
    assert(out_fcsm == predicated_fcsm_exit);
    // At o = 0x10 inside A (len 0x20), target offset = 0x20 - (0x10 + 8) = 8!
    assert((out_bra >> 52) == 0xe24ull);
    assert(((out_bra >> 20) & 0xffffffull) == 8ull);
    assert((out_bra & 0xfffffull) == (uncond_exit & 0xfffffull));
    assert(out_a_nop == 0x50B0000000070F00ULL);
    assert(out_b_inst0 == b_inst0);
    assert(out_b_self == self_bra);

    // Verify non-allocating TryVertexABC1 agrees with merged->c1
    const auto c1_fast = TryVertexABC1(code, std::span<const u8>(ctl.data(), 0x760));
    assert(c1_fast.has_value());
    assert(c1_fast->size() == 16u && (*c1_fast)[0] == 0xA0u && (*c1_fast)[15] == 0xAFu);

    // Verify C1 points to 0x140..0x150 (16 bytes), NOT Part B at 0xa0!
    assert(merged->c1.size() == 16u);
    assert(merged->c1[0] == 0xA0u && merged->c1[15] == 0xAFu);

    // Verify single-part type-0 shader (all-zero +0x748) returns nullopt cleanly
    auto ctl_single = ctl;
    std::memset(ctl_single.data() + 0x748, 0, 24);
    assert(!TryMergeVertexAB(code, std::span<const u8>(ctl_single.data(), 0x760)).has_value());

    // Verify malformed b_sph past code end returns nullopt cleanly (never aborts)
    auto ctl_bad = ctl;
    const u32 huge_b = 0x9000u;
    std::memcpy(ctl_bad.data() + 0x754, &huge_b, 4);
    assert(!TryMergeVertexAB(code, std::span<const u8>(ctl_bad.data(), 0x760)).has_value());

    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "test_vertex_ab.cpp"
            exe = tmp_dir / "test_vertex_ab.exe"
            src.write_text(harness, encoding="utf-8")
            env = os.environ.copy()
            env["PATH"] = str(CLANGXX.parent) + os.pathsep + env.get("PATH", "")
            subprocess.check_call([
                str(CLANGXX), "-std=c++20", "-O2",
                f"-I{REPO_ROOT / 'source/src'}",
                str(src), "-o", str(exe),
            ], env=env)
            subprocess.check_call([str(exe)], env=env)

    def test_ff_resonance_nvn_s3_and_color_slot_depth_guard(self) -> None:
        settings_h = (REPO_ROOT / "source/src/common/settings.h").read_text(encoding="utf-8")
        nvn_layer_h = (REPO_ROOT / "source/src/core/nvn/nvn_layer.h").read_text(encoding="utf-8")
        nvn_layer_cpp = (REPO_ROOT / "source/src/core/nvn/nvn_layer.cpp").read_text(encoding="utf-8")
        rom_dir_cpp = (REPO_ROOT / "source/src/core/loader/deconstructed_rom_directory.cpp").read_text(encoding="utf-8")
        policy_c = (REPO_ROOT / "modules/nvn_sw1/dm/nxn1x/nvnh_policy.c").read_text(encoding="utf-8")
        vk_exec = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_exec.c").read_text(encoding="utf-8")

        # 1. Default nce_gpu_path must be NceGpuPath::Nvn so custom .ini files with nce_gpu_path\default=true
        #    do not silently reset Switch 1 titles back to Emulation.
        self.assertRegex(
            settings_h,
            r"SwitchableSetting<NceGpuPath,\s*true>\s+nce_gpu_path\{\s*linkage,\s*NceGpuPath::Nvn,",
        )

        # 2. Loader passes title_id into OnAppLoad and FF Resonance (KR/Asian & WW) routes to NVN s3.
        self.assertIn("void OnAppLoad(u64 title_id = 0);", nvn_layer_h)
        self.assertIn("Core::NvnLayer::OnAppLoad(metadata.GetTitleID());", rom_dir_cpp)
        for tid in ("0x0100B8A026F14000", "0x0100606026F12000"):
            self.assertIn(tid.lower(), nvn_layer_cpp.lower())
            self.assertIn(tid.lower(), policy_c.lower())

        # 3. SW1 pass_resolve_targets_on must reject non-colour-aspect views in colour slots (D24S8 in slot 1)
        #    before vk_tex_view marks gpu_w, and verify aspect after lookup so FF Resonance draws are not skipped.
        self.assertIn("if (!cf || cf->depth || cf->stencil)", vk_exec)
        self.assertIn("im->aspect != VK_IMAGE_ASPECT_COLOR_BIT", vk_exec)

    def test_ff12_gpu_path_preserves_2x_resolution(self) -> None:
        settings_cpp = (REPO_ROOT / "source/src/common/settings.cpp").read_text(encoding="utf-8")
        core_cpp = (REPO_ROOT / "source/src/core/core.cpp").read_text(encoding="utf-8")
        main_window_cpp = (REPO_ROOT / "source/src/yuzu/main_window.cpp").read_text(encoding="utf-8")
        nvn_layer_cpp = (REPO_ROOT / "source/src/core/nvn/nvn_layer.cpp").read_text(encoding="utf-8")
        policy_c = (REPO_ROOT / "modules/nvn_sw1/dm/nxn1x/nvnh_policy.c").read_text(encoding="utf-8")
        vk_h = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk.h").read_text(encoding="utf-8")
        vk_eden = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_eden.inc").read_text(encoding="utf-8")
        vk_exec = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_exec.c").read_text(encoding="utf-8")
        vk_tex = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_tex.c").read_text(encoding="utf-8")

        # FF12 routes to NCE + Vulkan Emulation GPU path AND keeps 2X scaling enabled!
        for tid in ("0x0100EB100AB42000", "0x0100BC000CB4A000"):
            self.assertIn(tid.lower(), nvn_layer_cpp.lower(), f"Missing FF12 GPU path rule for {tid}")
            self.assertNotIn(tid.lower(), settings_cpp.lower(), f"FF12 must NOT be locked to 1X in settings.cpp ({tid})")
            self.assertNotIn(tid.lower(), policy_c.lower(), f"FF12 must NOT force NVNH_OPT_SCALE2X_OFF ({tid})")

        self.assertIn("Settings::SetCurrentProgramID(title_id);", main_window_cpp)
        self.assertIn("Settings::SetCurrentProgramID(params.program_id);\n        Settings::UpdateRescalingInfo();", core_cpp)
        self.assertIn("Settings::SetCurrentProgramID(0);\n        Settings::UpdateRescalingInfo();", core_cpp)
        self.assertIn("vk_scale2x_on(void)", vk_h)
        self.assertNotIn("nvn_eden_resolution_x2()", vk_eden)
        self.assertNotIn("nvn_eden_resolution_x2()", vk_exec)
        self.assertNotIn("nvn_eden_resolution_x2()", vk_tex)

    def test_ff_resonance_bc_zero_fill_and_async_stream_upload(self) -> None:
        vk_h = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk.h").read_text(encoding="utf-8")
        vk_tex = (REPO_ROOT / "modules/nvn_sw1/dm/windows/gfx_vk_tex.c").read_text(encoding="utf-8")

        # 1. vkimg_t tracks async-streamed block-compressed textures whose storage was all-zero at first bind.
        self.assertRegex(vk_h, r"uint8_t\s+bc_wait_cpu;")

        # 2. zero_fill must zero-initialize single-sample block-compressed color images via zero_xfer_buf + vkCmdCopyBufferToImage
        #    instead of leaving uninitialized NVIDIA VRAM bytes that decode into 4x4 rainbow noise.
        self.assertIn("zero_xfer_buf(", vk_tex)
        zf_start = vk_tex.index("static void zero_fill(vkimg_t *im, const vkfmt_t *f) {")
        zf_body = vk_tex[zf_start : vk_tex.index("static int init_fill(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {", zf_start)]
        self.assertNotIn("if (!on || im->samples > 1 || f->compressed || f->bw > 1 || f->bh > 1) { vk_up_unlock(); return; }", zf_body)
        self.assertIn("vkCmdCopyBufferToImage(", zf_body)

        # 3. vk_tex lock-free fast path and cpu_first_use re-check bc_wait_cpu textures periodically until CPU texels arrive
        #    or GPU ownership takes over.
        self.assertIn("im->bc_wait_cpu", vk_tex)
        cfu_start = vk_tex.index("static int cpu_first_use(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {")
        cfu_body = vk_tex[cfu_start:zf_start]
        self.assertIn("bc_wait_cpu", cfu_body)
        self.assertIn("pkg_vframe", cfu_body)


if __name__ == "__main__":
    unittest.main()


