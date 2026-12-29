"""Reader and checks for the Ampere encoding form table (frontend/ampere/encoding_table.inc)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AMPERE_DIR = REPO_ROOT / "source/src/shader_recompiler/frontend/ampere"
DEFAULT_TABLE = AMPERE_DIR / "encoding_table.inc"

OPCODE_MASK = 0xFFF
SCOPES = frozenset({"Opcode", "Form"})
ENCODING_STATES = frozenset({"Unverified", "Verified"})
SEEN_IN_CODES = frozenset("LEN")
# Independent sources a verified row may name. nvdisasm: NVIDIA's disassembler for SM86 (amp_verify.py).
SOURCES = frozenset({"nvdisasm"})
GENERATED_BEGIN = "// --- rows below are written by tools/ampere/amp_verify.py: rerun it instead of editing them ---"
GENERATED_END = "// --- end of the written rows ---"

_HEX = r"0x([0-9A-Fa-f]{1,16})"
_ROW = re.compile(
    r"^AMP_FORM\(\s*(\w+)\s*,\s*\"([^\"]*)\"\s*,\s*"
    + r"\s*,\s*".join([_HEX] * 4)
    + r"\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*\"([^\"]*)\"\s*,\s*\"([^\"]*)\"\s*\)\s*$"
)


class FormTableError(ValueError):
    """The table file has a row that cannot be used; the message names the line."""


@dataclass(frozen=True)
class Form:
    form_id: str
    mnemonic: str
    mask: int
    value: int
    scope: str
    encoding: str
    seen_in: str
    source: str
    line: int

    def matches(self, instruction: int) -> bool:
        return instruction & self.mask == self.value

    def contains(self, other: Form) -> bool:
        """True when this row fixes every bit the other fixes, and more."""
        return self.mask != other.mask and self.mask & other.mask == other.mask


@dataclass(frozen=True)
class Collision:
    first: Form
    second: Form
    reason: str


def load(path: Path = DEFAULT_TABLE) -> tuple[Form, ...]:
    forms: list[Form] = []
    seen_ids: dict[str, int] = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        form = _parse_row(line, number)
        if form.form_id in seen_ids:
            raise FormTableError(f"line {number}: id {form.form_id} already used on line {seen_ids[form.form_id]}")
        seen_ids[form.form_id] = number
        forms.append(form)
    return tuple(forms)


def _parse_row(line: str, number: int) -> Form:
    match = _ROW.match(line)
    if match is None:
        raise FormTableError(f"line {number}: not an AMP_FORM row")
    form_id, mnemonic, mask_hi, mask_lo, value_hi, value_lo, scope, encoding, seen_in, source = match.groups()
    mask = (int(mask_hi, 16) << 64) | int(mask_lo, 16)
    value = (int(value_hi, 16) << 64) | int(value_lo, 16)
    if value & ~mask:
        raise FormTableError(f"line {number}: {form_id} has value bits outside its mask")
    if mask & OPCODE_MASK != OPCODE_MASK:
        raise FormTableError(f"line {number}: {form_id} does not fix the whole opcode field")
    if scope not in SCOPES:
        raise FormTableError(f"line {number}: {form_id} has unknown scope {scope}")
    if scope == "Opcode" and mask != OPCODE_MASK:
        raise FormTableError(f"line {number}: {form_id} is opcode scope but fixes other bits")
    if encoding not in ENCODING_STATES:
        raise FormTableError(f"line {number}: {form_id} has unknown encoding state {encoding}")
    if scope == "Opcode" and encoding == "Verified":
        raise FormTableError(f"line {number}: {form_id} is opcode scope and cannot be verified")
    if set(seen_in) - SEEN_IN_CODES:
        raise FormTableError(f"line {number}: {form_id} has unknown seen_in code in {seen_in!r}")
    if encoding == "Verified" and source not in SOURCES:
        raise FormTableError(f"line {number}: {form_id} is verified but names no known source")
    if encoding == "Unverified" and source:
        raise FormTableError(f"line {number}: {form_id} names a source but is not verified")
    return Form(form_id, mnemonic, mask, value, scope, encoding, seen_in, source, number)


def format_row(form: Form) -> str:
    halves = (form.mask >> 64, form.mask & (2**64 - 1), form.value >> 64, form.value & (2**64 - 1))
    fields = ", ".join(f"0x{half:016X}" for half in halves)
    return (f'AMP_FORM({form.form_id}, "{form.mnemonic}", {fields}, {form.scope}, {form.encoding}, '
            f'"{form.seen_in}", "{form.source}")')


def rewrite(path: Path, written: list[Form], labels: dict[int, str]) -> None:
    """Replaces the written block with these rows and gives the opcode rows named in labels their new label."""
    kept: list[str] = []
    inside = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.strip() == GENERATED_BEGIN:
            inside = True
        elif raw_line.strip() == GENERATED_END:
            inside = False
        elif not inside:
            kept.append(_relabelled(raw_line, labels))
    while kept and not kept[-1].strip():
        kept.pop()
    lines = [*kept, "", GENERATED_BEGIN, *map(format_row, written), GENERATED_END]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    load(path)


def _relabelled(raw_line: str, labels: dict[int, str]) -> str:
    match = _ROW.match(raw_line.strip())
    if match is None or match.group(7) != "Opcode":
        return raw_line
    opcode = int(match.group(6), 16) & OPCODE_MASK
    if opcode not in labels:
        return raw_line
    form = _parse_row(raw_line.strip(), 0)
    return format_row(Form(form.form_id, labels[opcode], form.mask, form.value, form.scope, form.encoding, form.seen_in,
                           form.source, 0))


def find_collisions(forms: tuple[Form, ...]) -> list[Collision]:
    """Rows that can match the same instruction without one being a narrower case of the other."""
    collisions: list[Collision] = []
    for group in _group_by_opcode(forms).values():
        for index, first in enumerate(group):
            for second in group[index + 1 :]:
                reason = _collision_reason(first, second)
                if reason:
                    collisions.append(Collision(first, second, reason))
    return collisions


def _group_by_opcode(forms: tuple[Form, ...]) -> dict[int, list[Form]]:
    groups: dict[int, list[Form]] = {}
    for form in forms:
        groups.setdefault(form.value & OPCODE_MASK, []).append(form)
    return groups


def _collision_reason(first: Form, second: Form) -> str:
    shared = first.mask & second.mask
    if (first.value ^ second.value) & shared:
        return ""
    if first.mask == second.mask:
        return "identical fixed bits"
    if first.contains(second) or second.contains(first):
        return ""
    return "overlap with neither row narrower"


class Matcher:
    """Finds the narrowest row for an instruction."""

    def __init__(self, forms: tuple[Form, ...]) -> None:
        self._by_opcode = {
            opcode: sorted(group, key=lambda form: form.mask.bit_count(), reverse=True)
            for opcode, group in _group_by_opcode(forms).items()
        }

    def match(self, instruction: int) -> Form | None:
        for form in self._by_opcode.get(instruction & OPCODE_MASK, ()):
            if form.matches(instruction):
                return form
        return None
