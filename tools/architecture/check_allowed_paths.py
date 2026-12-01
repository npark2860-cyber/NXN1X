"""Verify that working-tree or branch changes stay inside the permitted module scope."""
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PROTECTED_EXACT_PATHS = frozenset({
    "AGENTS.md",
    "CLAUDE.md",
    "baselines/switch2.json",
    "baselines/nvn_sw2_files.sha256",
    "config/common_versions.lock.json",
})

PROTECTED_PREFIXES = (
    "modules/nvn_sw2/",
    "tools/architecture/",
)

SCOPE_PREFIXES: dict[str, tuple[str, ...]] = {
    "switch1": ("modules/nvn_sw1/", "source/src/core/platform_policy/sw1_core_policy.cpp", "tests/"),
    "core": ("source/src/", "tests/"),
    "docs": ("docs/",),
    "architecture": (
        "tools/architecture/",
        "tests/architecture/",
        ".github/workflows/",
        "config/",
        "AGENTS.md",
        "CLAUDE.md",
    ),
}


@dataclass(frozen=True)
class ScopeResult:
    ok: bool
    scope: str
    errors: tuple[str, ...]


def _normalize_rel(path_str: str) -> str:
    cleaned = path_str.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _matches_prefix(rel_path: str, allowed: tuple[str, ...]) -> bool:
    for prefix in allowed:
        if prefix.endswith("/") and rel_path.startswith(prefix):
            return True
        if not prefix.endswith("/") and rel_path == prefix:
            return True
    return False


def evaluate_changed_paths(
    changed_paths: list[str],
    scope: str,
    allow_docs: bool = False,
) -> ScopeResult:
    if scope not in SCOPE_PREFIXES:
        return ScopeResult(ok=False, scope=scope, errors=(f"Unknown scope '{scope}'. Valid: {sorted(SCOPE_PREFIXES)}",))

    allowed = SCOPE_PREFIXES[scope] + (("docs/",) if allow_docs else ())
    errors: list[str] = []

    for raw in changed_paths:
        rel = _normalize_rel(raw)
        if not rel:
            continue
        if scope != "architecture":
            if rel in PROTECTED_EXACT_PATHS or any(rel.startswith(p) for p in PROTECTED_PREFIXES):
                errors.append(f"Scope '{scope}' cannot modify protected path: {rel}")
                continue
        else:
            if rel.startswith("modules/nvn_sw2/") or rel.startswith("baselines/nvn_sw2") or rel == "baselines/switch2.json":
                errors.append(f"Scope 'architecture' cannot modify frozen Switch 2 baseline: {rel}")
                continue
        if not _matches_prefix(rel, allowed):
            errors.append(f"Out-of-scope path for '{scope}': {rel} (allowed: {allowed})")

    return ScopeResult(ok=len(errors) == 0, scope=scope, errors=tuple(errors))


def collect_git_changes(repo_root: Path, base_ref: str | None) -> list[str]:
    paths: set[str] = set()
    status_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    for line in status_out.splitlines():
        if len(line) > 3:
            entry = line[3:]
            if " -> " in entry:
                old_p, new_p = entry.split(" -> ", 1)
                paths.add(_normalize_rel(old_p))
                paths.add(_normalize_rel(new_p))
            else:
                paths.add(_normalize_rel(entry))
    if base_ref:
        diff_out = subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}...HEAD"],
            text=True,
        )
        for line in diff_out.splitlines():
            if line.strip():
                paths.add(_normalize_rel(line))
    return sorted(paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scope", required=True, choices=sorted(SCOPE_PREFIXES.keys()))
    parser.add_argument("--base-ref", default=None)
    parser.add_argument("--allow-docs", action="store_true")
    args = parser.parse_args(argv)

    changed = collect_git_changes(args.root.resolve(), args.base_ref)
    result = evaluate_changed_paths(changed, scope=args.scope, allow_docs=args.allow_docs)
    if not result.ok:
        for err in result.errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print(f"[PASS] check_allowed_paths: {len(changed)} changed path(s) valid under scope '{args.scope}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
