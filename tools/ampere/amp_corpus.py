"""Merge Switch 2 shader containers from several sources into one manifest and count what they use.

Sources are folders of container files (amp_container.py): failed-shader dumps, programs collected
at run time, and programs extracted from game files. The same program found in several sources is
listed once with every place it came from. Nothing is left out of the counts silently: files that
do not parse, opcodes with no table row and padding are each reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import amp_container
import amp_forms

LOG = logging.getLogger("amp_corpus")

SCHEMA_VERSION = 1
SOURCE_KINDS = ("dump", "collected", "static")
STAGE_PREFIX = re.compile(r"^(\d)_")
# The run-time collection keeps the title's translation settings beside the shaders (profile_<title id>.bin).
SETTINGS_RECORD_PREFIX = "profile_"

PREDICATE_SHIFT = 12
PREDICATE_MASK = 0xF
PREDICATE_NEVER = 0xF
PREDICATE_ALWAYS = 0x7

# Dependency fields of every instruction (Mesa NAK sm70 encoding: write barrier, read barrier, wait mask).
WRITE_BARRIER_SHIFT = 110
READ_BARRIER_SHIFT = 113
BARRIER_MASK = 0x7
BARRIER_NONE = 0x7
WAIT_MASK_SHIFT = 116
WAIT_MASK_MASK = 0x3F

OPCODE_EXIT = 0x94D
BRANCH_OPCODES = frozenset({0x944, 0x947, 0x949, 0x94D, 0x950, 0x958})
# A terminating EXIT has these fields at 7 and 0 (Eglantine 053efc79 program_capture.h).
EXIT_CONDITION_SHIFT = 87
EXIT_CONDITION_MASK = 0xF
EXIT_CONDITION_NONE = 0x7
EXIT_MODE_SHIFT = 84
EXIT_MODE_MASK = 0x3
# BRX and BRXU jump to a table value plus a base: the address after the instruction plus this signed field
# (the field's place agrees with nvdisasm, amp_verify.py). The lowering takes the branch only when the base is 0.
INDIRECT_BRANCH_OPCODES = frozenset({0x949, 0x958})
BRANCH_OFFSET_SHIFT = 32
BRANCH_OFFSET_BITS = 50
INSTRUCTION_BYTES = 16


@dataclass(frozen=True)
class SourceFolder:
    kind: str
    path: Path


@dataclass
class Program:
    container: amp_container.Container
    origins: list[dict[str, str]] = field(default_factory=list)


@dataclass
class SourceReport:
    kind: str
    path: str
    files: int = 0
    parsed: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)


def collect(folders: list[SourceFolder]) -> tuple[dict[str, Program], list[SourceReport]]:
    programs: dict[str, Program] = {}
    reports: list[SourceReport] = []
    for folder in folders:
        report = SourceReport(kind=folder.kind, path=str(folder.path))
        for file_path in sorted(folder.path.glob("*.bin")):
            if file_path.name.startswith(SETTINGS_RECORD_PREFIX):
                continue
            report.files += 1
            _add_file(file_path, folder.kind, programs, report)
        reports.append(report)
    return programs, reports


def _add_file(file_path: Path, kind: str, programs: dict[str, Program], report: SourceReport) -> None:
    prefix = STAGE_PREFIX.match(file_path.name)
    stage_hint = int(prefix.group(1)) if prefix else None
    try:
        container = amp_container.parse(file_path.read_bytes(), stage_hint)
    except amp_container.ContainerError as error:
        report.failed.append({"file": file_path.name, "error": str(error)})
        LOG.warning("%s: %s", file_path, error)
        return
    report.parsed += 1
    program = programs.setdefault(container.raw_identity, Program(container))
    program.origins.append({"kind": kind, "file": file_path.name})


def build_manifest(programs: dict[str, Program], reports: list[SourceReport], table_path: Path) -> dict:
    forms = amp_forms.load(table_path)
    entries = []
    for identity in sorted(programs):
        program = programs[identity]
        container = program.container
        entries.append(
            {
                "raw_identity": identity,
                "code_identity": container.code_identity,
                "stage": container.stage,
                "instruction_count": container.instruction_count,
                "c1_size": len(container.c1),
                "sources": program.origins,
            }
        )
    return {
        "schema": SCHEMA_VERSION,
        "table": {
            "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
            "rows": len(forms),
            "form_rows": sum(1 for form in forms if form.scope == "Form"),
            "verified_rows": sum(1 for form in forms if form.encoding == "Verified"),
        },
        "sources": [vars(report) for report in reports],
        "programs": entries,
    }


@dataclass
class OpcodeCount:
    instructions: int = 0
    not_pt_instructions: int = 0
    programs: int = 0
    forms: Counter = field(default_factory=Counter)


@dataclass
class Census:
    opcodes: dict[int, OpcodeCount] = field(default_factory=dict)
    totals: Counter = field(default_factory=Counter)
    stages: Counter = field(default_factory=Counter)
    control_fields: Counter = field(default_factory=Counter)
    not_pt_branches: dict[int, Counter] = field(default_factory=dict)
    exits: Counter = field(default_factory=Counter)
    indirect_branches: Counter = field(default_factory=Counter)


def take_census(programs: dict[str, Program], matcher: amp_forms.Matcher) -> Census:
    census = Census()
    for identity in sorted(programs):
        container = programs[identity].container
        census.stages[container.stage] += 1
        _count_program(container, matcher, census)
    return census


def _count_program(container: amp_container.Container, matcher: amp_forms.Matcher, census: Census) -> None:
    opcodes_here: set[int] = set()
    flags: set[str] = set()
    for index, instruction in enumerate(container.instructions()):
        census.totals["instructions"] += 1
        if instruction == 0:
            census.totals["zero"] += 1
            continue
        opcode = instruction & amp_forms.OPCODE_MASK
        count = census.opcodes.setdefault(opcode, OpcodeCount())
        opcodes_here.add(opcode)
        if (instruction >> PREDICATE_SHIFT) & PREDICATE_MASK == PREDICATE_NEVER:
            _count_not_pt(opcode, count, census, flags)
            continue
        census.totals["executable"] += 1
        count.instructions += 1
        form = matcher.match(instruction)
        count.forms[form.form_id if form else ""] += 1
        _count_control_fields(instruction, census, flags)
        _count_exit(instruction, opcode, census, flags)
        _count_indirect_branch(instruction, opcode, index, census, flags)
    for opcode in opcodes_here:
        census.opcodes[opcode].programs += 1
    _count_program_flags(flags, census)


def _count_not_pt(opcode: int, count: OpcodeCount, census: Census, flags: set[str]) -> None:
    census.totals["not_pt"] += 1
    count.not_pt_instructions += 1
    if opcode in BRANCH_OPCODES:
        census.not_pt_branches.setdefault(opcode, Counter())["instructions"] += 1
        flags.add(f"not_pt_branch:{opcode}")


def _count_control_fields(instruction: int, census: Census, flags: set[str]) -> None:
    if (instruction >> WAIT_MASK_SHIFT) & WAIT_MASK_MASK:
        census.control_fields["wait_mask_instructions"] += 1
        flags.add("wait_mask")
    if (instruction >> WRITE_BARRIER_SHIFT) & BARRIER_MASK != BARRIER_NONE:
        census.control_fields["write_barrier_instructions"] += 1
        flags.add("write_barrier")
    if (instruction >> READ_BARRIER_SHIFT) & BARRIER_MASK != BARRIER_NONE:
        census.control_fields["read_barrier_instructions"] += 1
        flags.add("read_barrier")


def _count_exit(instruction: int, opcode: int, census: Census, flags: set[str]) -> None:
    if opcode != OPCODE_EXIT:
        return
    census.exits["exit_instructions"] += 1
    if (instruction >> PREDICATE_SHIFT) & PREDICATE_MASK != PREDICATE_ALWAYS:
        return
    census.exits["always_predicate"] += 1
    condition = (instruction >> EXIT_CONDITION_SHIFT) & EXIT_CONDITION_MASK
    mode = (instruction >> EXIT_MODE_SHIFT) & EXIT_MODE_MASK
    if condition != EXIT_CONDITION_NONE or mode != 0:
        census.exits["always_predicate_with_condition_bits"] += 1
        flags.add("conditional_exit")


def indirect_branch_base(instruction: int, index: int) -> int:
    """The address a table value is added to, for the BRX or BRXU at this place in its program."""
    offset = (instruction >> BRANCH_OFFSET_SHIFT) & ((1 << BRANCH_OFFSET_BITS) - 1)
    if offset >> (BRANCH_OFFSET_BITS - 1):
        offset -= 1 << BRANCH_OFFSET_BITS
    return (index + 1) * INSTRUCTION_BYTES + offset


def _count_indirect_branch(instruction: int, opcode: int, index: int, census: Census, flags: set[str]) -> None:
    if opcode not in INDIRECT_BRANCH_OPCODES:
        return
    census.indirect_branches["instructions"] += 1
    flags.add("indirect_branch")
    if (instruction >> PREDICATE_SHIFT) & PREDICATE_MASK != PREDICATE_ALWAYS:
        census.indirect_branches["under_a_predicate"] += 1
    if indirect_branch_base(instruction, index) != 0:
        census.indirect_branches["base_not_zero"] += 1


def _count_program_flags(flags: set[str], census: Census) -> None:
    for flag in flags:
        if flag.startswith("not_pt_branch:"):
            census.not_pt_branches[int(flag.split(":")[1])]["programs"] += 1
        elif flag == "conditional_exit":
            census.exits["programs_with_condition_bits"] += 1
        elif flag == "indirect_branch":
            census.indirect_branches["programs"] += 1
        else:
            census.control_fields[f"programs_with_{flag}"] += 1


def census_report(census: Census, forms: tuple[amp_forms.Form, ...]) -> dict:
    opcode_rows = {form.value & amp_forms.OPCODE_MASK: form for form in forms if form.scope == "Opcode"}
    by_id = {form.form_id: form for form in forms}
    known = []
    unknown = []
    for opcode in sorted(census.opcodes):
        count = census.opcodes[opcode]
        row = {
            "opcode": f"0x{opcode:03x}",
            "instructions": count.instructions,
            "not_pt_instructions": count.not_pt_instructions,
            "programs": count.programs,
        }
        if opcode not in opcode_rows and not any(count.forms):
            unknown.append(row)
            continue
        label = opcode_rows.get(opcode)
        row["mnemonic"] = label.mnemonic if label else ""
        row["seen_in"] = label.seen_in if label else ""
        row["forms"] = _form_counts(count.forms, by_id)
        known.append(row)
    return {
        "schema": SCHEMA_VERSION,
        "programs": sum(census.stages.values()),
        "programs_by_stage": {str(stage): census.stages[stage] for stage in sorted(census.stages)},
        "instructions": dict(sorted(census.totals.items())),
        "distinct_opcodes": {"with_table_row": len(known), "without_table_row": len(unknown)},
        "opcodes": known,
        "opcodes_without_table_row": unknown,
        "control_fields": dict(sorted(census.control_fields.items())),
        "observations": {
            "not_pt_branch_opcodes": {
                f"0x{opcode:03x}": dict(sorted(counter.items())) for opcode, counter in sorted(census.not_pt_branches.items())
            },
            "exit": dict(sorted(census.exits.items())),
            "indirect_branch": dict(sorted(census.indirect_branches.items())),
        },
    }


def _form_counts(counts: Counter, by_id: dict[str, amp_forms.Form]) -> list[dict]:
    rows = []
    for form_id in sorted(counts):
        form = by_id.get(form_id)
        rows.append(
            {
                "form": form_id or "(no row matches)",
                "scope": form.scope if form else "",
                "encoding": form.encoding if form else "",
                "instructions": counts[form_id],
            }
        )
    return rows


def summary_lines(manifest: dict, report: dict) -> list[str]:
    lines = [f"programs: {report['programs']} (by stage {report['programs_by_stage']})"]
    for source in manifest["sources"]:
        lines.append(f"source {source['kind']}: {source['files']} files, {source['parsed']} parsed, {len(source['failed'])} failed")
    lines.append(f"instructions: {report['instructions']}")
    lines.append(f"distinct opcodes: {report['distinct_opcodes']}")
    table = manifest["table"]
    lines.append(f"table: {table['rows']} rows, {table['form_rows']} at form scope, {table['verified_rows']} verified")
    lines.append(f"control fields: {report['control_fields']}")
    lines.append(f"observations: {report['observations']}")
    return lines


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for kind in SOURCE_KINDS:
        parser.add_argument(f"--{kind}", action="append", default=[], type=Path, metavar="DIR", help=f"folder of {kind} containers")
    parser.add_argument("--table", type=Path, default=amp_forms.DEFAULT_TABLE)
    parser.add_argument("--out", type=Path, required=True, help="folder for manifest.json and census.json")
    return parser.parse_args(argv)


def _source_folders(arguments: argparse.Namespace) -> list[SourceFolder] | None:
    folders = [SourceFolder(kind, path) for kind in SOURCE_KINDS for path in getattr(arguments, kind)]
    if not folders:
        LOG.error("no source folder given")
        return None
    missing = [str(folder.path) for folder in folders if not folder.path.is_dir()]
    if missing:
        LOG.error("not a folder: %s", ", ".join(missing))
        return None
    return folders


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arguments = _parse_arguments(argv)
    folders = _source_folders(arguments)
    if folders is None:
        return 2
    forms = amp_forms.load(arguments.table)
    collisions = amp_forms.find_collisions(forms)
    for collision in collisions:
        LOG.error("table rows %s and %s: %s", collision.first.form_id, collision.second.form_id, collision.reason)
    if collisions:
        return 1
    programs, reports = collect(folders)
    manifest = build_manifest(programs, reports, arguments.table)
    report = census_report(take_census(programs, amp_forms.Matcher(forms)), forms)
    arguments.out.mkdir(parents=True, exist_ok=True)
    _write_json(arguments.out / "manifest.json", manifest)
    _write_json(arguments.out / "census.json", report)
    sys.stdout.write("\n".join(summary_lines(manifest, report)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
