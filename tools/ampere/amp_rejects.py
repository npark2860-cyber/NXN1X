"""List every reason the Ampere lowering gives for refusing a program, with the opcodes it guards.

Reads lower_to_maxwell.h and geometry_exit.h as text. A reason is a string literal passed to fail()
or stored in operand_error. Each one is tied to the opcode cases of the switch it sits in; a reason
outside any opcode case is a program-level reason. The result is the lowering's refusal taxonomy,
which the direct frontend must cover form by form.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import amp_forms

LOG = logging.getLogger("amp_rejects")

SCHEMA_VERSION = 1
AMPERE_DIR = amp_forms.REPO_ROOT / "source/src/shader_recompiler/frontend/ampere"
DEFAULT_SOURCES = (AMPERE_DIR / "lower_to_maxwell.h", AMPERE_DIR / "geometry_exit.h")

_STRING = re.compile(r'"((?:\\.|[^"\\])*)"')
_CHAR = re.compile(r"'(?:\\.|[^'\\])'")
_LINE_COMMENT = re.compile(r"//.*")
_OPCODE_SWITCH = re.compile(r"^\s*switch \((?:opcode|instruction\.Bits\(0, 12\))\) \{")
_CASE_LABELS = re.compile(r"^\s*((?:case 0x[0-9A-Fa-f]+:\s*|default:\s*)+)(.*)$")
_CASE_VALUE = re.compile(r"case 0x([0-9A-Fa-f]+):")
_FAIL_CALL = re.compile(r"\bfail\(")
_OPERAND_ERROR = re.compile(r"\boperand_error\s*=\s*\"((?:\\.|[^\"\\])*)\"")


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    message: str
    opcodes: tuple[int, ...]


@dataclass
class Scan:
    sites: list[Site] = field(default_factory=list)
    forwarding_calls: int = 0


def _code_only(line: str) -> str:
    """The line without string and character literals and without a trailing comment."""
    return _LINE_COMMENT.sub("", _CHAR.sub("''", _STRING.sub('""', line)))


def opcode_cases_by_line(lines: list[str]) -> list[tuple[int, ...]]:
    """For each line, the opcode cases of the enclosing opcode switch (empty outside one)."""
    result: list[tuple[int, ...]] = []
    depth = 0
    body_depth: int | None = None
    current: tuple[int, ...] = ()
    previous_was_label = False
    for line in lines:
        code = _code_only(line)
        if body_depth is None and _OPCODE_SWITCH.match(code):
            body_depth = depth + 1
            current = ()
        else:
            labels = _CASE_LABELS.match(code) if depth == body_depth else None
            if labels:
                values = tuple(int(value, 16) for value in _CASE_VALUE.findall(labels.group(1)))
                current = current + values if previous_was_label else values
            # Labels stacked on consecutive lines share one body; a body line ends the stack.
            previous_was_label = labels is not None and labels.group(2).strip() == ""
        result.append(current if body_depth is not None else ())
        depth += code.count("{") - code.count("}")
        if body_depth is not None and depth < body_depth:
            body_depth = None
            current = ()
    return result


def _call_end(text: str, open_paren: int) -> int:
    """Index just past the parenthesis that closes the call opened at open_paren."""
    depth = 0
    index = open_paren
    while index < len(text):
        character = text[index]
        literal = _STRING.match(text, index) if character == '"' else None
        if literal:
            index = literal.end()
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    raise ValueError("unbalanced fail( call")


def scan_source(path: Path) -> Scan:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    cases = opcode_cases_by_line(lines)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))
    scan = Scan()

    def add_site(offset: int, message: str) -> None:
        line = bisect.bisect_right(line_starts, offset) - 1
        scan.sites.append(Site(path.name, line + 1, message, cases[line]))

    without_comments = _LINE_COMMENT.sub(lambda found: " " * len(found.group()), text)
    for call in _FAIL_CALL.finditer(without_comments):
        literals = list(_STRING.finditer(text, call.end(), _call_end(text, call.end() - 1)))
        if not literals:
            scan.forwarding_calls += 1
        for literal in literals:
            add_site(literal.start(), literal.group(1))
    for assignment in _OPERAND_ERROR.finditer(without_comments):
        add_site(assignment.start(), assignment.group(1))
    return scan


def _message_row(message: str, sites: list[Site], mnemonics: dict[int, str]) -> dict:
    opcodes = sorted({opcode for site in sites for opcode in site.opcodes})
    return {
        "message": message,
        "sites": len(sites),
        "program_level_sites": sum(1 for site in sites if not site.opcodes),
        "opcodes": [f"0x{opcode:03x}" for opcode in opcodes],
        "mnemonics": sorted({mnemonics.get(opcode, "") for opcode in opcodes} - {""}),
        "where": [f"{site.file}:{site.line}" for site in sites],
    }


def build_report(sources: tuple[Path, ...], forms: tuple[amp_forms.Form, ...]) -> dict:
    mnemonics = {form.value & amp_forms.OPCODE_MASK: form.mnemonic for form in forms if form.scope == "Opcode"}
    scans = [scan_source(path) for path in sources]
    by_message: dict[str, list[Site]] = {}
    for scan in scans:
        for site in scan.sites:
            by_message.setdefault(site.message, []).append(site)
    messages = [_message_row(message, by_message[message], mnemonics) for message in sorted(by_message)]
    return {
        "schema": SCHEMA_VERSION,
        "sources": [{"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sources],
        "sites": sum(len(scan.sites) for scan in scans),
        "forwarding_calls": sum(scan.forwarding_calls for scan in scans),
        "distinct_messages": len(messages),
        "messages_tied_to_opcodes": sum(1 for row in messages if row["opcodes"]),
        "messages_program_level_only": sum(1 for row in messages if not row["opcodes"]),
        "messages": messages,
    }


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, default=amp_forms.DEFAULT_TABLE)
    parser.add_argument("--out", type=Path, required=True, help="folder for rejects.json")
    arguments = parser.parse_args(argv)
    report = build_report(DEFAULT_SOURCES, amp_forms.load(arguments.table))
    arguments.out.mkdir(parents=True, exist_ok=True)
    target = arguments.out / "rejects.json"
    target.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    summary = {key: value for key, value in report.items() if key not in ("messages", "sources", "schema")}
    sys.stdout.write(f"{summary}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
