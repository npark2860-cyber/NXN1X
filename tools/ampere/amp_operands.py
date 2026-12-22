"""Hold the register fields the direct frontend reads out of an instruction against NVIDIA's disassembler.

The input is the file the hidden test [.amp_operands_dump] of ampere_tests writes: one distinct corpus instruction a
line, with the form's id and the register fields operands.cpp finds in it (bank, number, bit, read or write). Every
instruction is disassembled, and the registers and predicates nvdisasm prints are compared with those fields. The zero
registers are left out on both sides: nvdisasm does not print every one of them. What a field is used for (source or
result, how many registers an access spans) is not something the text shows, so this checks where the fields are and
which bank they name, the guard's bank included.

nvdisasm and what it prints stay on this machine: the report goes to the output folder under build/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import amp_verify

LOG = logging.getLogger("amp_operands")

SCHEMA_VERSION = 1
BATCH = 4000
EXAMPLES_KEPT = 6
ZERO_REGISTER = {"R": 255, "UR": 63, "P": 7, "UP": 7}
_FIELD = re.compile(r"^(UR|UP|R|P)(\d+)@(\d+)([rw])$")
_TOKEN = re.compile(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)(?![A-Za-z0-9_])")


class OperandsError(Exception):
    """The field file cannot be read as the test writes it."""


@dataclass(frozen=True)
class Line:
    word: int
    form: str
    described: bool
    fields: tuple[tuple[str, int], ...]


def parse_line(text: str) -> Line:
    parts = text.split()
    if len(parts) < 2 or len(parts[0]) != 32:
        raise OperandsError(f"not a field line: {text!r}")
    described = True
    fields: list[tuple[str, int]] = []
    for part in parts[2:]:
        if part == "?":
            described = False
            continue
        match = _FIELD.match(part)
        if match is None:
            raise OperandsError(f"not a field: {part!r}")
        fields.append((match.group(1), int(match.group(2))))
    return Line(int(parts[0], 16), parts[1], described, tuple(fields))


def named(fields: tuple[tuple[str, int], ...]) -> Counter:
    """The fields that name a register: the zero registers and the true predicate name none."""
    return Counter((bank, number) for bank, number in fields if number != ZERO_REGISTER[bank])


def printed(decode: amp_verify.Decode) -> Counter:
    """Every register and predicate in what nvdisasm prints for an instruction, its guard included."""
    entry = json.loads(decode.text)
    text = " ".join(str(value) for key, value in entry.items() if key != "opcode")
    return Counter((bank, int(number)) for bank, number in _TOKEN.findall(text))


def compare(lines: list[Line], results: list[amp_verify.Result]) -> dict:
    checked: Counter = Counter()
    undescribed: Counter = Counter()
    refused: Counter = Counter()
    differing: Counter = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    for line, result in zip(lines, results):
        if not line.described:
            undescribed[line.form] += 1
            continue
        if isinstance(result, amp_verify.Reject):
            refused[line.form] += 1
            continue
        checked[line.form] += 1
        ours = named(line.fields)
        theirs = printed(result)
        if ours == theirs:
            continue
        differing[line.form] += 1
        if len(examples[line.form]) < EXAMPLES_KEPT:
            examples[line.form].append({
                "word": f"{line.word:032x}",
                "only_ours": sorted(f"{bank}{number}" for bank, number in (ours - theirs).elements()),
                "only_nvdisasm": sorted(f"{bank}{number}" for bank, number in (theirs - ours).elements()),
                "text": f"{result.mnemonic} {result.operands}",
            })
    return {
        "schema": SCHEMA_VERSION,
        "summary": {
            "instructions": len(lines),
            "checked": sum(checked.values()),
            "forms_checked": len(checked),
            "differing": sum(differing.values()),
            "forms_differing": len(differing),
            "undescribed": sum(undescribed.values()),
            "forms_undescribed": len(undescribed),
            "refused_by_nvdisasm": sum(refused.values()),
        },
        "differing": dict(sorted(differing.items())),
        "undescribed": dict(sorted(undescribed.items())),
        "refused": dict(sorted(refused.items())),
        "examples": dict(sorted(examples.items())),
    }


def disassemble(disassembler: amp_verify.Disassembler, lines: list[Line], workers: int) -> list[amp_verify.Result]:
    batches = [lines[begin : begin + BATCH] for begin in range(0, len(lines), BATCH)]

    def one(item: tuple[int, list[Line]]) -> list[amp_verify.Result]:
        number, batch = item
        return disassembler.run([line.word for line in batch], f"operands_{number}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [result for batch in pool.map(one, enumerate(batches)) for result in batch]


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fields", type=Path, required=True, help="the file [.amp_operands_dump] wrote")
    parser.add_argument("--nvdisasm", type=Path, help=f"the tool; by default the newest under {amp_verify.DEFAULT_TOOL_FOLDER}")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--out", type=Path, required=True, help="folder for operands_nvdisasm.json and the work files")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arguments = _parse_arguments(argv)
    try:
        lines = [parse_line(text) for text in arguments.fields.read_text(encoding="utf-8").splitlines() if text.strip()]
        tool = arguments.nvdisasm or amp_verify.find_tool(amp_verify.DEFAULT_TOOL_FOLDER)
        disassembler = amp_verify.Disassembler(tool, arguments.out / "nvdisasm_work")
        result = compare(lines, disassemble(disassembler, lines, arguments.workers))
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "operands_nvdisasm.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        LOG.info("%s", json.dumps(result["summary"]))
    except (OperandsError, amp_verify.VerifyError, OSError) as error:
        LOG.error("%s", error)
        return 1
    return 1 if result["summary"]["differing"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
