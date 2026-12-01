"""Verify strict isolation between modules/nvn_sw1, modules/nvn_sw2, and source/src."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".inc", ".s", ".S", ".asm"})
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)


@dataclass(frozen=True)
class DependencyResult:
    ok: bool
    errors: tuple[str, ...]


def _check_module_tree(repo_root: Path, own_mod: str, other_mod: str) -> list[str]:
    own_root = (repo_root / "modules" / own_mod).resolve()
    other_root = (repo_root / "modules" / other_mod).resolve()
    if not own_root.is_dir():
        return [f"Missing module root: {own_root}"]

    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(own_root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for dname in list(dirnames):
            dpath = current / dname
            if dpath.is_symlink() or dpath.resolve().is_relative_to(other_root):
                errors.append(f"{own_mod}: forbidden symlink/junction to {other_mod}: {dpath}")
                dirnames.remove(dname)
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink() or fpath.resolve().is_relative_to(other_root):
                errors.append(f"{own_mod}: forbidden file link into {other_mod}: {fpath}")
                continue
            if fpath.suffix in SOURCE_SUFFIXES:
                text = fpath.read_text(encoding="utf-8", errors="replace")
                for match in INCLUDE_RE.finditer(text):
                    inc = match.group(1).replace("\\", "/")
                    if other_mod in inc or (fpath.parent / inc).resolve().is_relative_to(other_root):
                        errors.append(
                            f"{fpath.relative_to(repo_root).as_posix()}: cross-module #include '{inc}' into {other_mod}"
                        )
    return errors


def _check_core_source_includes(repo_root: Path) -> list[str]:
    src_root = repo_root / "source/src"
    if not src_root.is_dir():
        return [f"Missing source/src directory: {src_root}"]

    sw1_root = (repo_root / "modules/nvn_sw1").resolve()
    sw2_root = (repo_root / "modules/nvn_sw2").resolve()
    errors: list[str] = []

    for fpath in src_root.rglob("*"):
        if not fpath.is_file() or fpath.suffix not in SOURCE_SUFFIXES:
            continue
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for match in INCLUDE_RE.finditer(text):
            inc = match.group(1).replace("\\", "/")
            resolved = (fpath.parent / inc).resolve()
            if "nvn_sw1" in inc or "nvn_sw2" in inc or resolved.is_relative_to(sw1_root) or resolved.is_relative_to(sw2_root):
                errors.append(
                    f"{fpath.relative_to(repo_root).as_posix()}: source/src must use nvn_host/include ABI headers, not '{inc}'"
                )
    return errors


def _check_compile_commands(repo_root: Path) -> list[str]:
    cc_path = repo_root / "build/release/compile_commands.json"
    if not cc_path.is_file():
        return []
    try:
        entries = json.loads(cc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Failed reading {cc_path}: {exc}"]

    errors: list[str] = []
    for idx, item in enumerate(entries):
        f_posix = str(item.get("file", "")).replace("\\", "/")
        cmd = str(item.get("command", "") or " ".join(item.get("arguments", []))).replace("\\", "/")
        if "/modules/nvn_sw1/" in f_posix and "/modules/nvn_sw2/" in cmd:
            errors.append(f"compile_commands[{idx}]: nvn_sw1 translation unit includes nvn_sw2 path: {f_posix}")
        if "/modules/nvn_sw2/" in f_posix and "/modules/nvn_sw1/" in cmd:
            errors.append(f"compile_commands[{idx}]: nvn_sw2 translation unit includes nvn_sw1 path: {f_posix}")
        if "/source/src/" in f_posix and ("/modules/nvn_sw1/" in cmd or "/modules/nvn_sw2/" in cmd):
            errors.append(f"compile_commands[{idx}]: source/src translation unit leaks private module include: {f_posix}")
    return errors


def verify_core_dependencies(repo_root: Path) -> DependencyResult:
    errors: list[str] = []
    errors.extend(_check_module_tree(repo_root, "nvn_sw1", "nvn_sw2"))
    errors.extend(_check_module_tree(repo_root, "nvn_sw2", "nvn_sw1"))
    errors.extend(_check_core_source_includes(repo_root))
    errors.extend(_check_compile_commands(repo_root))
    return DependencyResult(ok=len(errors) == 0, errors=tuple(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    result = verify_core_dependencies(args.root.resolve())
    if not result.ok:
        for err in result.errors[:50]:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print("[PASS] check_core_dependencies: nvn_sw1, nvn_sw2, and source/src boundaries verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
