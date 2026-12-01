"""Verify that per-core dependency manifests and shared platform pins match config/common_versions.lock.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LockResult:
    ok: bool
    errors: tuple[str, ...]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_common_versions(repo_root: Path, require_local_sdks: bool = False) -> LockResult:
    lock_path = repo_root / "config/common_versions.lock.json"
    if not lock_path.is_file():
        return LockResult(ok=False, errors=(f"Missing version lock file: {lock_path}",))

    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return LockResult(ok=False, errors=(f"Invalid JSON in {lock_path}: {exc}",))

    errors: list[str] = []
    shared_modules = lock.get("shared_platform_modules", {})
    cores = lock.get("cores", {})
    for core_name in ("switch1", "switch2"):
        spec = cores.get(core_name)
        if not isinstance(spec, dict):
            errors.append(f"Missing core '{core_name}' in {lock_path}")
            continue

        for path_key, hash_key in (
            ("cpmfile_path", "cpmfile_sha256"),
            ("ffmpeg_recipe_path", "ffmpeg_recipe_sha256"),
        ):
            rel = spec.get(path_key, "")
            expected = spec.get(hash_key, "")
            fpath = repo_root / rel
            if not fpath.is_file():
                errors.append(f"{core_name}: missing pinned file {rel}")
                continue
            actual = _sha256(fpath)
            if actual != expected:
                errors.append(f"{core_name}: {rel} SHA-256 drift (expected {expected}, got {actual})")

        sl_header = repo_root / "build/sl-sdk/include/sl.h"
        expected_sl = spec.get("streamline_sl_h_sha256", "")
        if sl_header.is_file():
            actual_sl = _sha256(sl_header)
            if expected_sl and actual_sl != expected_sl:
                errors.append(f"{core_name}: Streamline sl.h SHA-256 drift (expected {expected_sl}, got {actual_sl})")
        elif require_local_sdks:
            errors.append(f"{core_name}: required local Streamline SDK missing at {sl_header}")

        pinned_mods = spec.get("pinned_platform_modules", {})
        for mod_name, pinned_sha in pinned_mods.items():
            mod_entry = shared_modules.get(mod_name)
            if not isinstance(mod_entry, dict):
                errors.append(f"{core_name}: pinned module '{mod_name}' missing from shared_platform_modules")
                continue
            mod_path = repo_root / mod_entry.get("path", "")
            if not mod_path.exists():
                errors.append(f"{core_name}: pinned module '{mod_name}' path missing: {mod_path}")
                continue
            if mod_path.is_file() and _sha256(mod_path) != pinned_sha:
                errors.append(f"{core_name}: pinned module '{mod_name}' hash mismatch against lock")

    return LockResult(ok=len(errors) == 0, errors=tuple(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--require-local-sdks", action="store_true")
    args = parser.parse_args(argv)
    result = verify_common_versions(args.root.resolve(), require_local_sdks=args.require_local_sdks)
    if not result.ok:
        for err in result.errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print("[PASS] check_common_versions: per-core dependency locks verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
