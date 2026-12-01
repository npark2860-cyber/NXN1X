"""Verify that the frozen Switch 2 module (modules/nvn_sw2/dm) matches baselines/nvn_sw2_files.sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

IGNORED_DIR_NAMES = frozenset({"__pycache__"})
IGNORED_SUFFIXES = frozenset({".pyc"})


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    checked_count: int
    errors: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_sha256_manifest(manifest_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{manifest_path}:{line_no}: malformed SHA-256 entry")
        entries[parts[1]] = parts[0]
    return entries


def _is_ignored_transient(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if any(part in IGNORED_DIR_NAMES for part in parts):
        return True
    if any(rel_posix.endswith(suffix) for suffix in IGNORED_SUFFIXES):
        return True
    return "/bin/Release/" in rel_posix or "/obj/Release/" in rel_posix or "/obj/project." in rel_posix


def _collect_module_files(root: Path, mod_root: Path) -> tuple[list[str], list[str]]:
    found: list[str] = []
    link_errors: list[str] = []
    resolved_mod = mod_root.resolve()
    for dirpath, dirnames, filenames in os.walk(mod_root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for dname in list(dirnames):
            dpath = current / dname
            if dpath.is_symlink() or not dpath.resolve().is_relative_to(resolved_mod):
                link_errors.append(f"Forbidden symlink/junction directory inside frozen module: {dpath}")
                dirnames.remove(dname)
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink() or not fpath.resolve().is_relative_to(resolved_mod):
                link_errors.append(f"Forbidden symlink file inside frozen module: {fpath}")
                continue
            rel = fpath.relative_to(root).as_posix()
            if not _is_ignored_transient(rel):
                found.append(rel)
    return sorted(found), link_errors


def verify_frozen_core(repo_root: Path) -> CheckResult:
    meta_path = repo_root / "baselines/switch2.json"
    if not meta_path.is_file():
        return CheckResult(ok=False, checked_count=0, errors=(f"Missing baseline metadata: {meta_path}",))

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckResult(ok=False, checked_count=0, errors=(f"Invalid baseline JSON {meta_path}: {exc}",))

    manifest_rel = meta.get("freeze_manifest", "baselines/nvn_sw2_files.sha256")
    manifest_path = repo_root / manifest_rel
    if not manifest_path.is_file():
        return CheckResult(ok=False, checked_count=0, errors=(f"Missing freeze manifest: {manifest_path}",))

    actual_manifest_sha = _sha256_file(manifest_path)
    expected_manifest_sha = meta.get("freeze_manifest_sha256", "")
    if expected_manifest_sha and actual_manifest_sha != expected_manifest_sha:
        return CheckResult(
            ok=False,
            checked_count=0,
            errors=(f"Freeze manifest tamper/mismatch: expected {expected_manifest_sha}, got {actual_manifest_sha}",),
        )

    try:
        expected_files = _parse_sha256_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        return CheckResult(ok=False, checked_count=0, errors=(str(exc),))

    mod_rel = meta.get("module_root", "modules/nvn_sw2/dm")
    mod_root = repo_root / mod_rel
    if not mod_root.is_dir():
        return CheckResult(ok=False, checked_count=0, errors=(f"Missing frozen module directory: {mod_root}",))

    actual_paths, errors = _collect_module_files(repo_root, mod_root)
    actual_set = set(actual_paths)
    expected_set = set(expected_files.keys())

    for missing in sorted(expected_set - actual_set):
        errors.append(f"Missing frozen file: {missing}")
    for extra in sorted(actual_set - expected_set):
        errors.append(f"Unexpected extra file in frozen module: {extra}")

    checked = 0
    for rel in sorted(expected_set & actual_set):
        checked += 1
        actual_hash = _sha256_file(repo_root / rel)
        if actual_hash != expected_files[rel]:
            errors.append(f"Hash mismatch in frozen file {rel}: expected {expected_files[rel]}, got {actual_hash}")

    expected_count = int(meta.get("frozen_file_count", len(expected_files)))
    if len(expected_files) != expected_count:
        errors.append(f"Frozen file count mismatch: manifest has {len(expected_files)}, metadata expects {expected_count}")

    return CheckResult(ok=len(errors) == 0, checked_count=checked, errors=tuple(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    result = verify_frozen_core(args.root.resolve())
    if not result.ok:
        for err in result.errors[:50]:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print(f"[PASS] check_frozen_core: {result.checked_count} frozen Switch 2 module files verified intact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
