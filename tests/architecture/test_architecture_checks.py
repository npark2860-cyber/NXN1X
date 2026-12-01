"""Positive and negative tests for NXN1X modular architecture guardrails (G0 / G1)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_ARCH = REPO_ROOT / "tools" / "architecture"
if str(TOOLS_ARCH) not in sys.path:
    sys.path.insert(0, str(TOOLS_ARCH))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_fixture_repo(root: Path) -> None:
    sw1_dm = root / "modules/nvn_sw1/dm/gfx/nvn"
    sw2_dm = root / "modules/nvn_sw2/dm/gfx/nvn"
    src_dir = root / "source/src/core"
    inc_dir = root / "source/src/nvn_host/include"
    for d in (sw1_dm, sw2_dm, src_dir, inc_dir, root / "baselines", root / "config",
              root / "tools/architecture", root / "build/sl-sdk/include"):
        d.mkdir(parents=True, exist_ok=True)

    (root / "tools/build_ffmpeg_av1.sh").write_bytes(b"#!/bin/sh\necho ok\n")
    (root / "build/sl-sdk/include/sl.h").write_bytes(b"#pragma once\n")
    (root / "source/cpmfile.json").write_bytes(b'{"fmt": "12.1.0"}\n')
    (inc_dir / "nvnh_api.h").write_text("#pragma once\n", encoding="utf-8")
    (src_dir / "core.cpp").write_text('#include "nvnh_api.h"\nint f() { return 0; }\n', encoding="utf-8")
    (sw1_dm / "hle_nvn.c").write_text("int sw1(void) { return 1; }\n", encoding="utf-8")
    (sw2_dm / "hle_nvn.c").write_bytes(b"int sw2(void) { return 2; }\n")

    entries = []
    for f in sorted(p for p in (root / "modules/nvn_sw2/dm").rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        entries.append((rel, sha256_bytes(f.read_bytes())))
    sha_path = root / "baselines/nvn_sw2_files.sha256"
    sha_path.write_text("".join(f"{d}  {r}\n" for r, d in entries), encoding="utf-8", newline="\n")

    sw2_manifest = {
        "module_id": "nvn_sw2",
        "status": "FROZEN",
        "module_root": "modules/nvn_sw2/dm",
        "frozen_file_count": len(entries),
        "freeze_manifest": "baselines/nvn_sw2_files.sha256",
        "freeze_manifest_sha256": sha256_bytes(sha_path.read_bytes()),
    }
    (root / "baselines/switch2.json").write_text(json.dumps(sw2_manifest, indent=2) + "\n", encoding="utf-8")

    cpm_sha = sha256_bytes((root / "source/cpmfile.json").read_bytes())
    ff_sha = sha256_bytes((root / "tools/build_ffmpeg_av1.sh").read_bytes())
    sl_sha = sha256_bytes((root / "build/sl-sdk/include/sl.h").read_bytes())
    lock = {
        "schema_version": 1,
        "policy": "opt_in_pinned_per_core",
        "shared_platform_modules": {},
        "cores": {
            "switch1": {
                "cpmfile_path": "source/cpmfile.json",
                "cpmfile_sha256": cpm_sha,
                "ffmpeg_recipe_path": "tools/build_ffmpeg_av1.sh",
                "ffmpeg_recipe_sha256": ff_sha,
                "streamline_sl_h_sha256": sl_sha,
                "pinned_platform_modules": {},
            },
            "switch2": {
                "cpmfile_path": "source/cpmfile.json",
                "cpmfile_sha256": cpm_sha,
                "ffmpeg_recipe_path": "tools/build_ffmpeg_av1.sh",
                "ffmpeg_recipe_sha256": ff_sha,
                "streamline_sl_h_sha256": sl_sha,
                "pinned_platform_modules": {},
            },
        },
    }
    (root / "config/common_versions.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def populate_valid_build(root: Path) -> None:
    bdir = root / "build/release"
    sl_dir = bdir / "bin/streamline"
    sl_dir.mkdir(parents=True, exist_ok=True)
    r_posix = root.resolve().as_posix()

    cc = [
        {
            "directory": bdir.resolve().as_posix(),
            "command": f'clang++.exe -DNXN1X_STREAMLINE_SDK -I"{r_posix}/source/src" -c "{r_posix}/source/src/nvn_streamline.cpp"',
            "file": f"{r_posix}/source/src/nvn_streamline.cpp",
        },
        {
            "directory": bdir.resolve().as_posix(),
            "command": f'clang.exe -I"{r_posix}/modules/nvn_sw1/dm" -c "{r_posix}/modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c"',
            "file": f"{r_posix}/modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c",
        },
        {
            "directory": bdir.resolve().as_posix(),
            "command": f'clang.exe -I"{r_posix}/modules/nvn_sw2/dm" -c "{r_posix}/modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c"',
            "file": f"{r_posix}/modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c",
        },
    ]
    (bdir / "compile_commands.json").write_text(json.dumps(cc, indent=2), encoding="utf-8")

    for art in ("NXN1X.exe", "nxn1x_nvn_sw1.dll", "nxn1x_nvn_sw2.dll", "nxn1x_zbic.dll",
                "streamline/sl.interposer.dll", "streamline/nvngx_dlss.dll", "streamline/nvngx_dlssg.dll"):
        p = bdir / "bin" / art
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"MZ_TEST")


class ModularGuardrailTests(unittest.TestCase):
    def test_frozen_sw2_module_detects_edit_add_delete_and_tamper(self) -> None:
        import check_frozen_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_fixture_repo(root)
            self.assertTrue(check_frozen_core.verify_frozen_core(root).ok)

            target = root / "modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c"
            orig = target.read_bytes()
            target.write_bytes(orig + b"// bad\n")
            self.assertFalse(check_frozen_core.verify_frozen_core(root).ok)
            target.write_bytes(orig)

            extra = root / "modules/nvn_sw2/dm/extra.h"
            extra.write_text("#pragma once\n", encoding="utf-8")
            self.assertFalse(check_frozen_core.verify_frozen_core(root).ok)
            extra.unlink()

            target.unlink()
            self.assertFalse(check_frozen_core.verify_frozen_core(root).ok)
            target.write_bytes(orig)

    def test_module_dependencies_block_cross_module_and_private_includes(self) -> None:
        import check_core_dependencies

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_fixture_repo(root)
            populate_valid_build(root)
            self.assertTrue(check_core_dependencies.verify_core_dependencies(root).ok)

            # 1. sw1 including sw2 -> FAIL
            sw1 = root / "modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c"
            orig_sw1 = sw1.read_text(encoding="utf-8")
            sw1.write_text('#include "../../../../nvn_sw2/dm/gfx/nvn/hle_nvn.c"\n' + orig_sw1, encoding="utf-8")
            self.assertFalse(check_core_dependencies.verify_core_dependencies(root).ok)
            sw1.write_text(orig_sw1, encoding="utf-8")

            # 2. source/src bypassing ABI include dir -> FAIL
            core_cpp = root / "source/src/core/core.cpp"
            orig_core = core_cpp.read_text(encoding="utf-8")
            core_cpp.write_text('#include "../../../../modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c"\n', encoding="utf-8")
            self.assertFalse(check_core_dependencies.verify_core_dependencies(root).ok)
            core_cpp.write_text(orig_core, encoding="utf-8")

    def test_allowed_paths_and_build_verifier_and_cli(self) -> None:
        import check_allowed_paths
        import check_common_versions
        import check_core_dependencies
        import check_frozen_core
        import verify_core_build

        self.assertTrue(
            check_allowed_paths.evaluate_changed_paths(["modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c"], scope="switch1").ok
        )
        self.assertFalse(
            check_allowed_paths.evaluate_changed_paths(["modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c"], scope="switch1").ok
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_fixture_repo(root)
            populate_valid_build(root)
            self.assertEqual(check_frozen_core.main(["--root", str(root)]), 0)
            self.assertEqual(check_core_dependencies.main(["--root", str(root)]), 0)
            self.assertEqual(check_common_versions.main(["--root", str(root), "--require-local-sdks"]), 0)
            self.assertEqual(verify_core_build.main(["--root", str(root)]), 0)

            (root / "build/release/bin/nxn1x_nvn_sw1.dll").unlink()
            self.assertEqual(verify_core_build.main(["--root", str(root)]), 1)


if __name__ == "__main__":
    unittest.main()
