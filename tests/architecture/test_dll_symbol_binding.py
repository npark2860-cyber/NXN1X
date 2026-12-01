"""Verify PE export/import tables and runtime isolation of NXN1X.exe, nxn1x_nvn_sw1.dll, and nxn1x_nvn_sw2.dll."""
from __future__ import annotations

import hashlib
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = REPO_ROOT / "build/release/bin"
OBJDUMP = Path("C:/msys64/clangarm64/bin/llvm-objdump.exe")


def parse_def_exports(def_path: Path) -> set[str]:
    exports: set[str] = set()
    in_exports = False
    for raw in def_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.upper() == "EXPORTS":
            in_exports = True
            continue
        if in_exports:
            exports.add(line.split()[0])
    return exports


def pe_headers_dump(binary: Path) -> str:
    return subprocess.check_output([str(OBJDUMP), "-p", str(binary)], text=True, errors="replace")


def extract_pe_exports(dump_text: str) -> set[str]:
    exports: set[str] = set()
    in_table = False
    for line in dump_text.splitlines():
        if line.strip().startswith("Ordinal") and "Name" in line:
            in_table = True
            continue
        if in_table:
            if not line.strip():
                break
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                exports.add(parts[-1])
    return exports


def extract_pe_import_dlls(dump_text: str) -> set[str]:
    return {
        m.group(1).lower()
        for m in re.finditer(r"DLL Name:\s*(\S+)", dump_text)
    }


def extract_pe_imports_for_dll(dump_text: str, dll_name_lower: str) -> set[str]:
    imports: set[str] = set()
    current_dll = ""
    for line in dump_text.splitlines():
        m = re.search(r"DLL Name:\s*(\S+)", line)
        if m:
            current_dll = m.group(1).lower()
            continue
        if current_dll == dll_name_lower:
            parts = line.strip().split()
            if len(parts) == 2 and parts[0].isdigit():
                imports.add(parts[1])
    return imports


@unittest.skipUnless((BIN_DIR / "NXN1X.exe").is_file() and (BIN_DIR / "nxn1x_nvn_sw2.dll").is_file(),
                     "Built binaries not yet present in build/release/bin")
class DllSymbolBindingTests(unittest.TestCase):
    def test_exe_exports_all_69_callbacks_and_does_not_eagerly_import_backend_dlls(self) -> None:
        exe_dump = pe_headers_dump(BIN_DIR / "NXN1X.exe")
        exe_exports = extract_pe_exports(exe_dump)
        expected_cb = parse_def_exports(REPO_ROOT / "source/src/nvn_host/nxn1x_exe_callbacks.def")
        missing = sorted(expected_cb - exe_exports)
        self.assertEqual(missing, [], f"NXN1X.exe missing exported callbacks: {missing}")

        exe_imports = extract_pe_import_dlls(exe_dump)
        self.assertNotIn("nxn1x_nvn_sw1.dll", exe_imports)
        self.assertNotIn("nxn1x_nvn_sw2.dll", exe_imports)

    def test_sw1_and_sw2_dlls_export_contracts_and_never_cross_import(self) -> None:
        sw1_path = BIN_DIR / "nxn1x_nvn_sw1.dll"
        sw2_path = BIN_DIR / "nxn1x_nvn_sw2.dll"
        self.assertTrue(sw1_path.is_file())
        self.assertTrue(sw2_path.is_file())

        sw1_dump = pe_headers_dump(sw1_path)
        sw2_dump = pe_headers_dump(sw2_path)

        sw1_exports = extract_pe_exports(sw1_dump)
        sw2_exports = extract_pe_exports(sw2_dump)

        exp_sw1 = parse_def_exports(REPO_ROOT / "source/src/nvn_host/nvn_sw1_exports.def")
        exp_sw2 = parse_def_exports(REPO_ROOT / "source/src/nvn_host/nvn_sw2_exports.def")

        self.assertEqual(sorted(exp_sw1 - sw1_exports), [])
        self.assertEqual(sorted(exp_sw2 - sw2_exports), [])
        self.assertIn("nvnh_set_defer_pending", sw2_exports)
        self.assertNotIn("nvnh_set_defer_pending", sw1_exports)

        previously_weak_required = {
            "nvn_pwait_enter",
            "nvn_pwait_leave",
            "nvnh_dlss_info",
            "nvnh_res_info",
            "nvnh_tex_mark",
            "nvnh_vic_output_written",
        }
        self.assertTrue(previously_weak_required.issubset(sw1_exports))
        self.assertTrue(previously_weak_required.issubset(sw2_exports))

        sw1_imports = extract_pe_import_dlls(sw1_dump)
        sw2_imports = extract_pe_import_dlls(sw2_dump)
        self.assertNotIn("nxn1x_nvn_sw2.dll", sw1_imports)
        self.assertNotIn("nxn1x_nvn_sw1.dll", sw2_imports)
        self.assertIn("nxn1x.exe", sw1_imports)
        self.assertIn("nxn1x.exe", sw2_imports)

        sw1_exe_syms = extract_pe_imports_for_dll(sw1_dump, "nxn1x.exe")
        sw2_exe_syms = extract_pe_imports_for_dll(sw2_dump, "nxn1x.exe")
        self.assertIn("nxn1x_guest_counter_ns", sw1_exe_syms)
        self.assertIn("nxn1x_guest_counter_ns", sw2_exe_syms)

        sw1_sha = hashlib.sha256(sw1_path.read_bytes()).hexdigest()
        sw2_sha = hashlib.sha256(sw2_path.read_bytes()).hexdigest()
        self.assertNotEqual(sw1_sha, sw2_sha)


if __name__ == "__main__":
    unittest.main()
