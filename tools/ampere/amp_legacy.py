"""Record what the current capture and lowering do with every program of the corpus.

Builds amp_legacy_probe.cpp against the product's own lowering object and runs it over shader dump
folders. For each program the record keeps where the capture stopped, what lies between that point
and the end of the instruction area, whether the lowering took the program and the recipe hash. It
also runs a few hand-made programs that show how the capture treats never-executed branches,
conditional EXIT and a self-branch after a computed branch.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import amp_container
import amp_corpus
import amp_forms

LOG = logging.getLogger("amp_legacy")

SCHEMA_VERSION = 1
BUILD_DIR = amp_forms.REPO_ROOT / "build/release"
PROBE_SOURCE = Path(__file__).with_name("amp_legacy_probe.cpp")
LOWERING_SOURCE = "video_core/native_lowering.cpp"
LOWERING_OBJECT = BUILD_DIR / "src/video_core/CMakeFiles/video_core.dir/native_lowering.cpp.obj"
# native_lowering.cpp also contains TranslateDirectNative, even for a legacy probe.
LINK_INPUTS = (
    BUILD_DIR / "src/shader_recompiler/libshader_recompiler.a",
    BUILD_DIR / "src/common/libcommon.a",
    BUILD_DIR / "_deps/fmt-build/libfmt.a",
)
SYSTEM_LIBRARIES = ("-lole32", "-luuid", "-lshell32")
SWITCHES = ("NXN1X_EXT_FORMS", "NXN1X_SURF_1D", "NXN1X_TEX_SPLIT", "NXN1X_LDG_PRED", "EDEN_NX2_EXPERIMENTAL_GEOMETRY")
FILES_PER_RUN = 200

OPCODE_BRA = 0x947
OPCODE_BRX = 0x949
OPCODE_EXIT = 0x94D
OPCODE_NOP = 0x918
PREDICATE_TRUE = 0x7 << 12
PREDICATE_NEVER = 0xF << 12
CONDITION_SHIFT = 87
CONDITION_NONE = 0x7
NO_BARRIERS = (0x7 << 110) | (0x7 << 113)
BRANCH_OFFSET_BITS = 50
PADDING_KINDS = frozenset({"zero", "nop", "self_branch"})


class ProbeError(Exception):
    """The probe could not be built or did not run."""


def compile_arguments(compile_commands: Path) -> list[str]:
    """The product's compile flags for the lowering, without its file, output and dependency parts."""
    for entry in json.loads(compile_commands.read_text(encoding="utf-8")):
        if not entry["file"].replace("\\", "/").endswith(LOWERING_SOURCE):
            continue
        kept: list[str] = []
        parts = iter(shlex.split(entry["command"], posix=False)[1:])
        for part in parts:
            if part in ("-o", "-MF", "-MT"):
                next(parts)
            elif part not in ("-MD", "-c") and not part.replace("\\", "/").endswith(LOWERING_SOURCE):
                kept.append(part)
        return kept
    raise ProbeError(f"{compile_commands} has no entry for {LOWERING_SOURCE}")


def build_probe(work: Path, compiler: str) -> Path:
    """Compile the probe with the product's flags and link it with the product's lowering object."""
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    executable = work / "amp_legacy_probe.exe"
    inputs = (PROBE_SOURCE, LOWERING_OBJECT, *LINK_INPUTS)
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise ProbeError(f"build the product first; missing {', '.join(missing)}")
    if executable.is_file() and all(executable.stat().st_mtime >= path.stat().st_mtime for path in inputs):
        return executable
    response = work / "compile.rsp"
    response.write_text("\n".join(compile_arguments(BUILD_DIR / "compile_commands.json")), encoding="utf-8")
    probe_object = work / "amp_legacy_probe.obj"
    link_inputs = [str(probe_object), str(LOWERING_OBJECT), *map(str, LINK_INPUTS), *SYSTEM_LIBRARIES]
    commands = (
        [compiler, f"@{response}", "-c", str(PROBE_SOURCE), "-o", str(probe_object)],
        [compiler, "-static", *link_inputs, "-o", str(executable)],
    )
    for command in commands:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise ProbeError(f"{command[0]} failed:\n{done.stderr[-2000:]}")
    return executable


def run_probe(executable: Path, files: list[Path], switches: dict[str, str]) -> list[dict]:
    """One record a file, in the order given. The lowering switches come from switches alone."""
    environment = {name: value for name, value in os.environ.items() if name not in SWITCHES}
    environment.update(switches)
    rows: list[dict] = []
    for start in range(0, len(files), FILES_PER_RUN):
        command = [str(executable), *map(str, files[start:start + FILES_PER_RUN])]
        done = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
        if done.returncode != 0:
            raise ProbeError(f"probe exit {done.returncode}: {done.stderr[-2000:]}")
        rows.extend(json.loads(line) for line in done.stdout.splitlines())
    if len(rows) != len(files):
        raise ProbeError(f"probe answered {len(rows)} of {len(files)} files")
    return rows


def branch(opcode: int, relative: int, predicate: int = PREDICATE_TRUE) -> int:
    """A relative branch whose target is relative bytes after the next instruction."""
    offset = relative & ((1 << BRANCH_OFFSET_BITS) - 1)
    return opcode | predicate | (offset << 32) | (CONDITION_NONE << CONDITION_SHIFT) | NO_BARRIERS


def self_branch() -> int:
    return branch(OPCODE_BRA, -amp_container.INSTRUCTION_SIZE)


def exit_instruction(condition: int = CONDITION_NONE) -> int:
    return OPCODE_EXIT | PREDICATE_TRUE | (condition << CONDITION_SHIFT) | NO_BARRIERS


def tail_kinds(instructions: list[int], captured: int) -> Counter[str]:
    """What the instruction area holds after the capture end: padding, the closing self-branch, or code."""
    closing = self_branch() & ~NO_BARRIERS
    kinds: Counter[str] = Counter()
    for instruction in instructions[captured:]:
        opcode = instruction & amp_forms.OPCODE_MASK
        if instruction == 0:
            kinds["zero"] += 1
        elif opcode == OPCODE_NOP:
            kinds["nop"] += 1
        elif instruction & ~NO_BARRIERS == closing:
            kinds["self_branch"] += 1
        else:
            kinds[f"0x{opcode:03x}"] += 1
    return kinds


NOP = OPCODE_NOP | PREDICATE_TRUE | NO_BARRIERS
SYNTHETIC_CONSTANTS = {"never_executed_branch_with_constants": bytes(4 * amp_container.INSTRUCTION_SIZE)}

SYNTHETIC = {
    # The reference: the capture ends on the unconditional EXIT.
    "plain_exit": [NOP, NOP, exit_instruction(), self_branch(), NOP, NOP],
    # The same with a branch that never executes in front of the EXIT.
    "never_executed_branch_before_exit": [
        NOP, branch(OPCODE_BRA, 0x40, PREDICATE_NEVER), exit_instruction(), self_branch(), NOP, NOP],
    # The same again in a program whose constant data follows the instructions.
    "never_executed_branch_with_constants": [
        NOP, branch(OPCODE_BRA, 0x40, PREDICATE_NEVER), exit_instruction(), self_branch(), NOP, NOP],
    # EXIT with an extra condition in bits 87-90, then code and the real end.
    "conditional_exit_then_code": [NOP, exit_instruction(condition=0x3), NOP, exit_instruction(), self_branch(), NOP],
    # A self-branch after a computed branch, with a forward branch that reaches past it.
    "self_branch_after_computed_branch": [
        branch(OPCODE_BRX, 0), branch(OPCODE_BRA, 0x30), self_branch(), NOP, NOP, exit_instruction()],
}


def observe_synthetic(executable: Path, switches: dict[str, str]) -> list[dict]:
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for name, instructions in SYNTHETIC.items():
            path = Path(folder) / f"{name}.bin"
            constants = SYNTHETIC_CONSTANTS.get(name, b"")
            path.write_bytes(amp_container.build(amp_container.STAGE_COMPUTE, instructions, constants))
            files.append(path)
        rows = run_probe(executable, files, switches)
    keys = ("area_instructions", "captured", "capture", "lowered", "error", "error_index")
    return [{"case": name, **{key: row[key] for key in keys}} for name, row in zip(SYNTHETIC, rows)]


def record_corpus(executable: Path, programs: dict[str, amp_corpus.Program], switches: dict[str, str]) -> list[dict]:
    identities = sorted(programs)
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for identity in identities:
            container = programs[identity].container
            path = Path(folder) / f"{identity}.bin"
            path.write_bytes(container.control + container.code)
            files.append(path)
        rows = run_probe(executable, files, switches)
    records = []
    for identity, row in zip(identities, rows):
        instructions = list(programs[identity].container.instructions())
        record = {key: value for key, value in row.items() if key != "file"}
        record["raw_identity"] = identity
        record["tail"] = dict(sorted(tail_kinds(instructions, row["captured"]).items()))
        records.append(record)
    return records


def summarize(records: list[dict]) -> dict:
    capture = Counter(record["capture"] for record in records)
    verdict = Counter("lowered" if record["lowered"] else f"refused: {record['error']}" for record in records)
    tail: Counter[str] = Counter()
    for record in records:
        tail.update(record["tail"])
    return {
        "programs": len(records),
        "capture": dict(sorted(capture.items())),
        "capture_reads_past_instruction_area": sum(1 for r in records if r["captured"] > r["area_instructions"]),
        "programs_with_code_after_capture_end": sum(1 for r in records if set(r["tail"]) - PADDING_KINDS),
        "tail_instructions": dict(sorted(tail.items())),
        "lowering": dict(sorted(verdict.items())),
        "distinct_recipe_hashes": len({r["recipe_hash"] for r in records if r["lowered"]}),
    }


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for kind in amp_corpus.SOURCE_KINDS:
        parser.add_argument(f"--{kind}", type=Path, action="append", default=[], metavar="DIR")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a lowering switch")
    parser.add_argument("--label", required=True, help="names the output file: legacy_<label>.json")
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arguments = _parse_arguments(argv)
    switches = dict(item.split("=", 1) for item in arguments.set)
    unknown = sorted(set(switches) - set(SWITCHES))
    if unknown:
        LOG.error("not a lowering switch: %s", ", ".join(unknown))
        return 2
    folders = [amp_corpus.SourceFolder(kind, path) for kind in amp_corpus.SOURCE_KINDS for path in getattr(arguments, kind)]
    programs, _ = amp_corpus.collect(folders)
    try:
        executable = build_probe(arguments.out / "probe", arguments.compiler)
        records = record_corpus(executable, programs, switches)
        synthetic = observe_synthetic(executable, switches)
    except ProbeError as error:
        LOG.error("%s", error)
        return 1
    report = {
        "schema": SCHEMA_VERSION,
        "switches": {name: switches.get(name, "") for name in SWITCHES},
        "summary": summarize(records),
        "synthetic": synthetic,
        "programs": records,
    }
    target = arguments.out / f"legacy_{arguments.label}.json"
    target.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps({"summary": report["summary"], "synthetic": synthetic}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
