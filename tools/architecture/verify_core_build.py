"""Verify modular NXN1X.exe + nxn1x_nvn_sw1.dll + nxn1x_nvn_sw2.dll + Streamline DLSS build outputs."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REQUIRED_BIN_ARTIFACTS = (
    "NXN1X.exe",
    "nxn1x_nvn_sw1.dll",
    "nxn1x_nvn_sw2.dll",
    "nxn1x_zbic.dll",
    "streamline/sl.interposer.dll",
    "streamline/nvngx_dlss.dll",
    "streamline/nvngx_dlssg.dll",
)


@dataclass(frozen=True)
class BuildVerifyResult:
    ok: bool
    errors: tuple[str, ...]


def verify_build(repo_root: Path, build_rel: str = "build/release") -> BuildVerifyResult:
    bdir = repo_root / build_rel
    errors: list[str] = []

    cc_path = bdir / "compile_commands.json"
    if not cc_path.is_file():
        return BuildVerifyResult(ok=False, errors=(f"Missing compile_commands.json in {bdir}",))

    entries = json.loads(cc_path.read_text(encoding="utf-8"))
    saw_streamline = False
    saw_sw1 = False
    saw_sw2 = False

    for item in entries:
        f_posix = str(item.get("file", "")).replace("\\", "/")
        cmd = str(item.get("command", "") or " ".join(item.get("arguments", []))).replace("\\", "/")
        if f_posix.endswith("nvn_streamline.cpp") and "NXN1X_STREAMLINE_SDK" in cmd:
            saw_streamline = True
        if "/modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c" in f_posix:
            saw_sw1 = True
        if "/modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c" in f_posix:
            saw_sw2 = True

    if not saw_streamline:
        errors.append("nvn_streamline.cpp was NOT compiled with NXN1X_STREAMLINE_SDK")
    if not saw_sw1:
        errors.append("modules/nvn_sw1/dm/gfx/nvn/hle_nvn.c missing from compile_commands.json")
    if not saw_sw2:
        errors.append("modules/nvn_sw2/dm/gfx/nvn/hle_nvn.c missing from compile_commands.json")

    bin_dir = bdir / "bin"
    for rel_art in REQUIRED_BIN_ARTIFACTS:
        art = bin_dir / rel_art
        if not art.is_file() or art.stat().st_size == 0:
            errors.append(f"Missing or empty runtime artifact: {art}")

    return BuildVerifyResult(ok=len(errors) == 0, errors=tuple(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--build-dir", default="build/release")
    args = parser.parse_args(argv)
    result = verify_build(args.root.resolve(), args.build_dir)
    if not result.ok:
        for err in result.errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print("[PASS] verify_core_build: single NXN1X.exe + nxn1x_nvn_sw1.dll + nxn1x_nvn_sw2.dll + DLSS verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
