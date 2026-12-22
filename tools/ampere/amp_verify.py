"""Check the Ampere encoding table against NVIDIA's disassembler (nvdisasm, SM86) and derive verified form rows.

nvdisasm is an independent source for the encodings: it is neither the lowering nor a project that shares its lineage.
Every executable instruction of the corpus is disassembled, and nvdisasm is made to name the encoding form of each
(it names the form when a field holds a value the form does not have, and one scheduling value is such a value for
every form). For some instructions of each form every bit is flipped in turn: a bit whose flip leaves the form is a
fixed bit, the others carry fields. A row made that way is then checked against every corpus instruction it matches.

nvdisasm and what it prints stay on this machine: the tool is not part of the repository, its text and its form names
go to the output folder under build/, and a table row keeps only the fixed bits, the operation name and the source.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import amp_corpus
import amp_forms

LOG = logging.getLogger("amp_verify")

SCHEMA_VERSION = 1
INSTRUCTION_BITS = 128
INSTRUCTION_BYTES = 16
ARCHITECTURE = "SM86"
SOURCE_NAME = "nvdisasm"
DEFAULT_TOOL_FOLDER = amp_forms.REPO_ROOT / "build/ampere/nvdisasm"
TOOL_FILE = "nvdisasm.exe"
# NOP under the always-true predicate, as the corpus pads with it: stands in for an instruction nvdisasm refused.
FILLER = 0x000FC000_00000000_00000000_00007918
# The scheduling bits 105-109 at this value are a combination no form has, so nvdisasm answers with the form's name.
FORM_QUERY_MASK = 0x1F << 105
FORM_QUERY_VALUE = 0x10 << 105
ERROR_PREFIX = "nvdisasm error   : "
_ADDRESS = re.compile(r"at address 0x([0-9a-fA-F]+)")
_OPCLASS = re.compile(r"Opclass '([^']+)'")
_HEX = re.compile(r"0x([0-9a-fA-F]+)")
PREDICATE_SHIFT = 12
PREDICATE_NEVER = 0xF
MAX_ROUNDS = 8
WINDOW_SIZES = range(2, 9)
STRAYS_KEPT = 8
SHAPES_KEPT = 12
REFUSED_KEPT = 200


class VerifyError(Exception):
    """nvdisasm could not be used or answered in a way this tool does not understand."""


@dataclass(frozen=True)
class Decode:
    mnemonic: str
    operands: str
    text: str
    position: int

    def relocated(self) -> str:
        """The text with every number moved back by the instruction's place, so a branch target compares as an offset."""
        place = self.position * INSTRUCTION_BYTES
        return _HEX.sub(lambda match: f"{int(match.group(1), 16) - place:#x}", self.text)


@dataclass(frozen=True)
class Reject:
    message: str

    @property
    def opclass(self) -> str:
        match = _OPCLASS.search(self.message)
        return match.group(1) if match else ""


Result = Decode | Reject


class Disassembler:
    """Runs nvdisasm on raw instruction words and gives one result a word, also when it refuses some of them."""

    def __init__(self, tool: Path, work: Path) -> None:
        if not tool.is_file():
            raise VerifyError(f"nvdisasm not found at {tool}")
        self._tool = tool
        self._work = work
        self._work.mkdir(parents=True, exist_ok=True)
        self.runs = 0
        if not isinstance(self.run([FILLER], "self_check")[0], Decode):
            raise VerifyError("nvdisasm refuses the filler instruction")
        if not self.form_names([FILLER], "self_check")[0]:
            raise VerifyError("nvdisasm does not name the filler's form at the query value")

    def version(self) -> str:
        done = subprocess.run([str(self._tool), "--version"], capture_output=True, text=True, check=False)
        return " ".join(done.stdout.split())

    def run(self, instructions: list[int], name: str) -> list[Result]:
        results: list[Result | None] = [None] * len(instructions)
        for index, instruction in enumerate(instructions):
            if instruction == 0:
                results[index] = Reject("all-zero word")
        self._resolve(instructions, [index for index, result in enumerate(results) if result is None], results, name)
        return [result for result in results if result is not None]

    def form_names(self, instructions: list[int], name: str) -> list[str]:
        """nvdisasm's name for the form of each instruction; empty where it knows no form for the word."""
        queries = [(word & ~FORM_QUERY_MASK) | FORM_QUERY_VALUE if word else 0 for word in instructions]
        return [result.opclass if isinstance(result, Reject) else "" for result in self.run(queries, name)]

    def _resolve(self, instructions: list[int], indices: list[int], results: list[Result | None], name: str) -> None:
        refused: dict[int, str] = {}
        while indices:
            words = [FILLER if index in refused else instructions[index] for index in indices]
            decoded, errors = self._invoke(words, name)
            if decoded is not None:
                for index, decode in zip(indices, decoded):
                    results[index] = Reject(refused[index]) if index in refused else decode
                return
            located = self._located(errors, indices, refused)
            if located:
                refused.update(located)
                continue
            self._split(instructions, [index for index in indices if index not in refused], results, name, errors)
            for index, message in refused.items():
                results[index] = Reject(message)
            return

    @staticmethod
    def _located(errors: list[str], indices: list[int], refused: dict[int, str]) -> dict[int, str]:
        located: dict[int, str] = {}
        for message in errors:
            match = _ADDRESS.search(message)
            if match is None:
                continue
            position = int(match.group(1), 16) // INSTRUCTION_BYTES
            if position < len(indices) and indices[position] not in refused:
                located.setdefault(indices[position], message)
        return located

    def _split(self, instructions: list[int], indices: list[int], results: list[Result | None], name: str,
               errors: list[str]) -> None:
        """nvdisasm named no address: halve until the refused words stand alone."""
        if len(indices) == 1:
            results[indices[0]] = Reject("; ".join(dict.fromkeys(errors)) or "refused without a message")
            return
        middle = len(indices) // 2
        self._resolve(instructions, indices[:middle], results, name)
        self._resolve(instructions, indices[middle:], results, name)

    def _invoke(self, words: list[int], name: str) -> tuple[list[Decode] | None, list[str]]:
        raw = self._work / f"{name}.bin"
        raw.write_bytes(b"".join(word.to_bytes(INSTRUCTION_BYTES, "little") for word in words))
        self.runs += 1
        done = subprocess.run([str(self._tool), "-b", ARCHITECTURE, "-ndf", "-json", str(raw)],
                              capture_output=True, text=True, check=False)
        raw.unlink()
        errors = [line.removeprefix(ERROR_PREFIX).strip() for line in done.stderr.splitlines() if line.strip()]
        if not done.stdout.strip():
            if not errors:
                raise VerifyError(f"nvdisasm gave neither output nor an error (exit {done.returncode})")
            return None, errors
        listed = [entry for function in json.loads(done.stdout)[1] for entry in function["sass-instructions"]]
        if len(listed) != len(words):
            raise VerifyError(f"nvdisasm listed {len(listed)} instructions for {len(words)} words")
        decoded = [Decode(entry["opcode"], entry.get("operands", ""), json.dumps(entry, sort_keys=True), position)
                   for position, entry in enumerate(listed)]
        return decoded, errors


_REGISTER = re.compile(r"\b(U?[RP])(\d+|[ZT])\b")
_BARRIER_REGISTER = re.compile(r"\bB\d+\b")
_SPECIAL_NUMBER = re.compile(r"[+-]?(INF|QNAN|SNAN|NAN)\b")
_NUMBER = re.compile(r"[+-]?(0x[0-9a-fA-F]+|\d+(\.\d+)?(e[+-]?\d+)?)")
_OFFSET = re.compile(r"(?<=[#\]])\+(0x[0-9a-fA-F]+|\d+)")
_UNARY = re.compile(r"[-~!|]")


def base_name(mnemonic: str) -> str:
    """The operation without its modifiers (IMAD.MOV.U32 is IMAD)."""
    return mnemonic.split(".")[0]


def operand_shape(operands: str) -> str:
    """The kinds of the operands without their values: R#,R#,c[#][#]."""
    shape = operands.replace(".reuse", "").replace(" ", "")
    shape = _REGISTER.sub(r"\1#", shape)
    shape = _BARRIER_REGISTER.sub("B#", shape)
    shape = _OFFSET.sub("", shape)
    shape = _SPECIAL_NUMBER.sub("#", shape)
    shape = _NUMBER.sub("#", shape)
    return _UNARY.sub("", shape)


@dataclass(frozen=True)
class GroupKey:
    opcode: int
    form_name: str


@dataclass
class Group:
    instructions: set[int] = field(default_factory=set)
    count: int = 0
    names: Counter = field(default_factory=Counter)
    shapes: Counter = field(default_factory=Counter)


@dataclass
class CorpusDecode:
    groups: dict[GroupKey, Group] = field(default_factory=dict)
    refused: Counter = field(default_factory=Counter)
    unnamed: Counter = field(default_factory=Counter)
    instructions: int = 0


def executable(instructions: list[int]) -> list[int]:
    """Without zero words and words under the never-true predicate, as the census counts."""
    return [word for word in instructions if word != 0 and (word >> PREDICATE_SHIFT) & 0xF != PREDICATE_NEVER]


def decode_corpus(disassembler: Disassembler, programs: dict[str, list[int]], workers: int) -> CorpusDecode:
    """programs: an id and the instruction words of each program."""
    def one(item: tuple[str, list[int]]) -> tuple[list[int], list[Result], list[str]]:
        identity, words = item
        words = executable(words)
        name = f"program_{identity[:24]}"
        return words, disassembler.run(words, name), disassembler.form_names(words, name + "_forms")

    corpus = CorpusDecode()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for words, results, form_names in pool.map(one, programs.items()):
            corpus.instructions += len(words)
            for word, result, form_name in zip(words, results, form_names):
                _count_instruction(corpus, word, result, form_name)
    return corpus


def _count_instruction(corpus: CorpusDecode, word: int, result: Result, form_name: str) -> None:
    if isinstance(result, Reject):
        corpus.refused[(word, result.message)] += 1
        return
    if not form_name:
        corpus.unnamed[word] += 1
        return
    group = corpus.groups.setdefault(GroupKey(word & amp_forms.OPCODE_MASK, form_name), Group())
    group.instructions.add(word)
    group.count += 1
    group.names[base_name(result.mnemonic)] += 1
    group.shapes[operand_shape(result.operands)] += 1


FIXED = "X"     # with the bit flipped the word is another form or no form
FIELD = "f"     # the same form: another operand value or modifier, or a value the form's field does not have
SILENT = "."    # the same form and nothing nvdisasm prints changes


@dataclass(frozen=True)
class Probe:
    instruction: int
    key: GroupKey
    bits: str

    @property
    def mask(self) -> int:
        fixed = sum(1 << bit for bit, kind in enumerate(self.bits) if kind == FIXED)
        return fixed | amp_forms.OPCODE_MASK


def classify_flip(form_name: str, original: Decode, flipped: Result, flipped_form: str, relocate: bool) -> str:
    """flipped: what nvdisasm says of the word; flipped_form: the form it names at the query value.

    A refusal that names this form is a field value the form does not have. Any other refusal means the word is
    no instruction of this form, also where the query still names the form (it is asked before the full match).
    """
    if isinstance(flipped, Reject):
        return FIELD if flipped.opclass == form_name else FIXED
    if flipped_form != form_name:
        return FIXED
    same = flipped.relocated() == original.relocated() if relocate else flipped.text == original.text
    return SILENT if same else FIELD


def probe(disassembler: Disassembler, instruction: int, key: GroupKey, name: str) -> Probe:
    """Flips each bit of one instruction and sorts the bits by what nvdisasm then says."""
    flips = [instruction ^ (1 << bit) for bit in range(INSTRUCTION_BITS)]
    results = disassembler.run([instruction, instruction, *flips], name)
    first, second = results[0], results[1]
    if not isinstance(first, Decode) or not isinstance(second, Decode):
        raise VerifyError(f"nvdisasm refuses the instruction {instruction:032x} it decoded before")
    # The same word at two places reads differently when it holds a place-relative operand.
    relocate = first.text != second.text
    forms = disassembler.form_names(flips, name + "_forms")
    bits = "".join(classify_flip(key.form_name, first, flipped, form, relocate) for flipped, form in zip(results[2:], forms))
    return Probe(instruction, key, bits)


@dataclass
class Row:
    key: GroupKey
    mask: int
    value: int
    probes: list[Probe] = field(default_factory=list)
    # A part of a form's row, cut so that it stands apart from another form's row: it fixes bits the form leaves free.
    part: bool = False

    def matches(self, word: int) -> bool:
        return word & self.mask == self.value

    def absorb(self, new: Probe) -> bool:
        """Takes a probe of the same form whose word agrees on every bit either side fixes; the fixed bits add up."""
        if new.key != self.key or (new.instruction ^ self.value) & (self.mask | new.mask):
            return False
        self.mask |= new.mask
        self.value = new.instruction & self.mask
        self.probes.append(new)
        return True


def add_probe(rows: list[Row], new: Probe) -> None:
    if not any(row.absorb(new) for row in rows):
        rows.append(Row(new.key, new.mask, new.instruction & new.mask, [new]))


def unordered_overlap(first: Row, second: Row) -> bool:
    """One word can match both rows and neither row's fixed bits contain the other's: the table does not allow that."""
    if (first.value ^ second.value) & first.mask & second.mask:
        return False
    return first.mask & ~second.mask != 0 and second.mask & ~first.mask != 0


def overlap_owner(disassembler: Disassembler, first: Row, second: Row, name: str) -> GroupKey | None:
    """The form nvdisasm gives a word that both rows match; None when it decodes no such word."""
    free = second.probes[0].instruction & ~(first.mask | second.mask)
    word = free | first.value | second.value
    if isinstance(disassembler.run([word], name)[0], Reject):
        return None
    form_name = disassembler.form_names([word], name + "_form")[0]
    return GroupKey(word & amp_forms.OPCODE_MASK, form_name) if form_name else None


def cut(row: Row, other: Row) -> list[Row]:
    """The words of row that other does not match: one part for each bit only other fixes."""
    parts: list[Row] = []
    mask, value = row.mask, row.value
    for bit in range(INSTRUCTION_BITS):
        chosen = 1 << bit
        if not other.mask & ~row.mask & chosen:
            continue
        parts.append(Row(row.key, mask | chosen, value | (~other.value & chosen), row.probes, True))
        mask |= chosen
        value |= other.value & chosen
    return parts


def shared_part(owner: Row, other: Row) -> Row:
    """The words both rows match, as a row of owner: it fixes more bits than other, so it is the one that matches."""
    return Row(owner.key, owner.mask | other.mask, owner.value | other.value, owner.probes, True)


def _first_unordered_overlap(rows: list[Row]) -> tuple[Row, Row] | None:
    for index, first in enumerate(rows):
        for second in rows[index + 1:]:
            if unordered_overlap(first, second):
                return first, second
    return None


def resolve_overlaps(disassembler: Disassembler, rows_by_opcode: dict[int, list[Row]]) -> list[Row]:
    """Cuts rows that overlap out of order into parts, after asking nvdisasm whose the shared words are.

    Returns the rows that still overlap when the rounds end.
    """
    unresolved: list[Row] = []
    for opcode, rows in rows_by_opcode.items():
        for attempt in range(MAX_ROUNDS):
            pair = _first_unordered_overlap(rows)
            if pair is None:
                break
            first, second = pair
            owner = overlap_owner(disassembler, first, second, f"overlap_{opcode:03x}_{attempt}")
            parts = {id(first): cut(first, second), id(second): cut(second, first)}
            if owner == first.key:
                parts[id(first)].append(shared_part(first, second))
                parts[id(second)] = [second]
            elif owner == second.key:
                parts[id(second)].append(shared_part(second, first))
                parts[id(first)] = [first]
            rows[:] = [part for row in rows for part in parts.get(id(row), [row])]
        pair = _first_unordered_overlap(rows)
        if pair is not None:
            unresolved.extend(pair)
    return unresolved


def narrowest(rows: list[Row], word: int) -> Row | None:
    matching = [row for row in rows if row.matches(word)]
    return max(matching, key=lambda row: row.mask.bit_count()) if matching else None


@dataclass
class Standing:
    """How the rows of one opcode stand against the corpus instructions of that opcode."""
    unmatched: dict[GroupKey, list[int]] = field(default_factory=dict)
    claimed_by_other_form: dict[GroupKey, list[int]] = field(default_factory=dict)
    # Rows that take a word of another form: their fixed bits are too few, so they are not written to the table.
    loose_rows: list[Row] = field(default_factory=list)
    # Words made by setting or clearing a run of a row's free bits for which nvdisasm has no form.
    formless_near_rows: int = 0


def check_rows(rows_by_opcode: dict[int, list[Row]], groups: dict[GroupKey, Group]) -> Standing:
    standing = Standing()
    for key, group in groups.items():
        rows = rows_by_opcode.get(key.opcode, [])
        for word in sorted(group.instructions):
            row = narrowest(rows, word)
            if row is None:
                standing.unmatched.setdefault(key, []).append(word)
            elif row.key != key:
                standing.claimed_by_other_form.setdefault(key, []).append(word)
                if not any(row is loose for loose in standing.loose_rows):
                    standing.loose_rows.append(row)
    return standing


def _farthest(words: list[int], origin: int) -> int:
    return max(words, key=lambda word: ((word ^ origin).bit_count(), word))


def first_representatives(groups: dict[GroupKey, Group]) -> list[tuple[GroupKey, int]]:
    """Two words a form where it has them: the lowest and the one that differs from it in most bits."""
    chosen: list[tuple[GroupKey, int]] = []
    for key, group in groups.items():
        words = sorted(group.instructions)
        chosen.append((key, words[0]))
        far = _farthest(words, words[0])
        if far != words[0]:
            chosen.append((key, far))
    return chosen


def window_words(row: Row) -> list[int]:
    """A word of the row with each run of 2 to 8 free bits all set and all clear.

    Flipping one bit never reaches a field's special value (all ones is the zero register, the true predicate),
    and a form may leave that value to another form.
    """
    base = (row.probes[0].instruction & ~row.mask) | row.value
    words: set[int] = set()
    for size in WINDOW_SIZES:
        for low in range(INSTRUCTION_BITS - size + 1):
            window = ((1 << size) - 1) << low
            if not window & row.mask:
                words.update((base | window, base & ~window))
    words.discard(base)
    return sorted(words)


def add_neighbours(disassembler: Disassembler, rows_by_opcode: dict[int, list[Row]], groups: dict[GroupKey, Group],
                   workers: int, name: str) -> tuple[int, int]:
    """Looks next to every row for words nvdisasm gives to a form whose row does not take them, and adds them to groups.

    Returns how many words were added and how many words next to a row have no form at all.
    """
    def one(item: tuple[int, Row]) -> list[tuple[int, str]]:
        index, row = item
        words = window_words(row)
        return list(zip(words, disassembler.form_names(words, f"{name}_{index}")))

    rows = [row for opcode_rows in rows_by_opcode.values() for row in opcode_rows]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = [pair for pairs in pool.map(one, enumerate(rows)) for pair in pairs]
    formless = sum(1 for _, form_name in found if not form_name)
    strays: dict[GroupKey, list[int]] = {}
    for word, form_name in found:
        key = GroupKey(word & amp_forms.OPCODE_MASK, form_name)
        taker = narrowest(rows_by_opcode.get(key.opcode, []), word)
        if form_name and (taker is None or taker.key != key) and len(strays.setdefault(key, [])) < STRAYS_KEPT:
            strays[key].append(word)
    added = 0
    for key, words in strays.items():
        decoded = [(word, result) for word, result in zip(words, disassembler.run(words, f"{name}_decode"))
                   if isinstance(result, Decode)]
        if not decoded:
            LOG.info("form %s of opcode 0x%03x: no word found next to a row decodes, left out", key.form_name, key.opcode)
            continue
        word, result = decoded[0]
        group = groups.setdefault(key, Group())
        if word not in group.instructions:
            group.instructions.add(word)
            group.names.setdefault(base_name(result.mnemonic), 0)
            added += 1
    return added, formless


def _probe_until_matched(disassembler: Disassembler, groups: dict[GroupKey, Group], rows_by_opcode: dict[int, list[Row]],
                         wanted: list[tuple[GroupKey, int]], workers: int, name: str) -> int:
    """Probes the wanted words, then a word of every form the rows do not yet take right, until none is left."""
    probed: set[tuple[GroupKey, int]] = set()
    for round_number in range(MAX_ROUNDS):
        wanted = [item for item in wanted if item not in probed]
        if not wanted:
            break

        def one(item: tuple[int, tuple[GroupKey, int]]) -> Probe:
            index, (key, word) = item
            return probe(disassembler, word, key, f"{name}_{round_number}_{index}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(one, enumerate(wanted)))
        probed.update(wanted)
        for new in done:
            add_probe(rows_by_opcode.setdefault(new.key.opcode, []), new)
        standing = check_rows(rows_by_opcode, groups)
        LOG.info("%s round %d: %d probes, %d forms with unmatched words, %d with words another form's row takes",
                 name, round_number, len(done), len(standing.unmatched), len(standing.claimed_by_other_form))
        wanted = [(key, words[0]) for key, words in standing.unmatched.items()]
        wanted += [(key, words[0]) for key, words in standing.claimed_by_other_form.items()]
    return len(probed)


def derive_rows(disassembler: Disassembler, groups: dict[GroupKey, Group], workers: int) -> tuple[dict[int, list[Row]], Standing, int]:
    """Makes rows until each takes the corpus words of its form and the words next to it that nvdisasm gives the form.

    Forms that are not in the corpus but take words next to a row are added to groups, with no instruction counted.
    """
    rows_by_opcode: dict[int, list[Row]] = {}
    wanted = first_representatives(groups)
    probes = 0
    formless = 0
    unresolved: list[Row] = []
    for scan in range(MAX_ROUNDS):
        probes += _probe_until_matched(disassembler, groups, rows_by_opcode, wanted, workers, f"probe_{scan}")
        unresolved = resolve_overlaps(disassembler, rows_by_opcode)
        added, formless = add_neighbours(disassembler, rows_by_opcode, groups, workers, f"near_{scan}")
        LOG.info("scan %d: %d words next to a row belong to a form whose row does not take them, %d have no form",
                 scan, added, formless)
        if not added:
            break
        again = check_rows(rows_by_opcode, groups)
        wanted = [(key, words[0]) for key, words in (again.unmatched | again.claimed_by_other_form).items()]
    standing = check_rows(rows_by_opcode, groups)
    standing.loose_rows.extend(row for row in unresolved if not any(row is loose for loose in standing.loose_rows))
    standing.formless_near_rows = formless
    return rows_by_opcode, standing, probes


def table_rows(rows_by_opcode: dict[int, list[Row]], groups: dict[GroupKey, Group], forms: tuple[amp_forms.Form, ...],
               standing: Standing) -> list[amp_forms.Form]:
    """The rows as table entries: the id is the opcode, the operation and a running number. Loose rows are left out."""
    seen_in = {form.value & amp_forms.OPCODE_MASK: form.seen_in for form in forms if form.scope == "Opcode"}
    entries: list[amp_forms.Form] = []
    for opcode in sorted(rows_by_opcode):
        ordered = sorted(rows_by_opcode[opcode], key=lambda row: (row.value, row.mask))
        for number, row in enumerate(ordered):
            if any(row is loose for loose in standing.loose_rows):
                continue
            operation = "_".join(sorted(groups[row.key].names))
            form_id = f"F{opcode:03X}_{operation}_{number}"
            entries.append(amp_forms.Form(form_id, operation.replace("_", "/"), row.mask, row.value, "Form", "Verified",
                                          seen_in.get(opcode, ""), SOURCE_NAME, 0))
    return entries


def label_corrections(groups: dict[GroupKey, Group], forms: tuple[amp_forms.Form, ...]) -> dict[int, tuple[str, str]]:
    """Opcode rows whose label is not the one operation nvdisasm shows for that opcode: opcode -> (label, operation)."""
    names: dict[int, set[str]] = {}
    for key, group in groups.items():
        names.setdefault(key.opcode, set()).update(group.names)
    corrections: dict[int, tuple[str, str]] = {}
    for form in forms:
        seen = names.get(form.value & amp_forms.OPCODE_MASK, set())
        if form.scope == "Opcode" and len(seen) == 1 and form.mnemonic not in seen:
            corrections[form.value & amp_forms.OPCODE_MASK] = (form.mnemonic, next(iter(seen)))
    return corrections


def report(disassembler: Disassembler, corpus: CorpusDecode, rows_by_opcode: dict[int, list[Row]], standing: Standing,
           probes: int, forms: tuple[amp_forms.Form, ...]) -> dict:
    covered = 0
    form_reports = []
    for key in sorted(corpus.groups, key=lambda key: (key.opcode, key.form_name)):
        group = corpus.groups[key]
        rows = [row for row in rows_by_opcode.get(key.opcode, []) if row.key == key]
        loose = len(standing.unmatched.get(key, [])) + len(standing.claimed_by_other_form.get(key, []))
        covered += group.count if not loose else 0
        form_reports.append({
            "opcode": f"0x{key.opcode:03x}",
            "form_name": key.form_name,
            "operations": dict(group.names),
            "shapes": dict(group.shapes.most_common(SHAPES_KEPT)),
            "instructions": group.count,
            "distinct_words": len(group.instructions),
            "words_no_row_of_this_form_takes": loose,
            "rows": [{"mask": f"{row.mask:032x}", "value": f"{row.value:032x}", "part_of_a_cut_row": row.part,
                      "probes": [{"word": f"{one.instruction:032x}", "bits_0_to_127": one.bits} for one in row.probes]}
                     for row in rows],
        })
    table_opcodes = {form.value & amp_forms.OPCODE_MASK for form in forms}
    seen_opcodes = {key.opcode for key in corpus.groups}
    refused = [{"word": f"{word:032x}", "message": message, "instructions": count}
               for (word, message), count in corpus.refused.most_common(REFUSED_KEPT)]
    return {
        "schema": SCHEMA_VERSION,
        "source": disassembler.version(),
        "architecture": ARCHITECTURE,
        "summary": {
            "executable_instructions": corpus.instructions,
            "instructions_nvdisasm_refuses": sum(corpus.refused.values()),
            "instructions_with_no_form_name": sum(corpus.unnamed.values()),
            "forms": len(corpus.groups),
            "forms_not_in_the_corpus_found_next_to_a_row": sum(1 for group in corpus.groups.values() if not group.count),
            "words_next_to_a_row_with_no_form": standing.formless_near_rows,
            "opcodes_seen": len(seen_opcodes),
            "opcodes_seen_without_table_row": sorted(f"0x{opcode:03x}" for opcode in seen_opcodes - table_opcodes),
            "table_opcodes_not_in_corpus": len(table_opcodes - seen_opcodes),
            "rows": sum(len(rows) for rows in rows_by_opcode.values()),
            "rows_that_are_parts_of_a_cut_row": sum(row.part for rows in rows_by_opcode.values() for row in rows),
            "probes": probes,
            "nvdisasm_runs": disassembler.runs,
            "forms_with_words_no_row_takes": len(standing.unmatched) + len(standing.claimed_by_other_form),
            "rows_left_out_for_taking_another_forms_words": len(standing.loose_rows),
            "instructions_on_forms_fully_matched": covered,
        },
        "label_corrections": {f"0x{opcode:03x}": {"table": old, "nvdisasm": new}
                              for opcode, (old, new) in sorted(label_corrections(corpus.groups, forms).items())},
        "refused": refused,
        "forms": form_reports,
    }


def forms_without_written(forms: tuple[amp_forms.Form, ...]) -> tuple[amp_forms.Form, ...]:
    """The table's rows that an earlier run of this tool did not write."""
    return tuple(form for form in forms if form.source != SOURCE_NAME)


def corpus_programs(folders: list[amp_corpus.SourceFolder]) -> dict[str, list[int]]:
    programs, _ = amp_corpus.collect(folders)
    return {identity: list(program.container.instructions()) for identity, program in programs.items()}


def find_tool(folder: Path) -> Path:
    found = sorted(folder.rglob(TOOL_FILE))
    if not found:
        raise VerifyError(f"no {TOOL_FILE} under {folder}")
    return found[-1]


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for kind in amp_corpus.SOURCE_KINDS:
        parser.add_argument(f"--{kind}", type=Path, action="append", default=[], metavar="DIR")
    parser.add_argument("--table", type=Path, default=amp_forms.DEFAULT_TABLE)
    parser.add_argument("--nvdisasm", type=Path, help=f"the tool; by default the newest under {DEFAULT_TOOL_FOLDER}")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--write-table", action="store_true", help="put the verified rows and label corrections in the table")
    parser.add_argument("--out", type=Path, required=True, help="folder for verify_nvdisasm.json and the work files")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arguments = _parse_arguments(argv)
    folders = [amp_corpus.SourceFolder(kind, path) for kind in amp_corpus.SOURCE_KINDS for path in getattr(arguments, kind)]
    try:
        if not folders:
            raise VerifyError("no source folder given")
        tool = arguments.nvdisasm or find_tool(DEFAULT_TOOL_FOLDER)
        disassembler = Disassembler(tool, arguments.out / "nvdisasm_work")
        forms = amp_forms.load(arguments.table)
        corpus = decode_corpus(disassembler, corpus_programs(folders), arguments.workers)
        LOG.info("%d instructions, %d forms, %d refused", corpus.instructions, len(corpus.groups), sum(corpus.refused.values()))
        rows_by_opcode, standing, probes = derive_rows(disassembler, corpus.groups, arguments.workers)
        result = report(disassembler, corpus, rows_by_opcode, standing, probes, forms)
        (arguments.out / "verify_nvdisasm.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        LOG.info("%s", json.dumps(result["summary"]))
        if arguments.write_table:
            entries = table_rows(rows_by_opcode, corpus.groups, forms, standing)
            collisions = amp_forms.find_collisions((*forms_without_written(forms), *entries))
            if collisions:
                raise VerifyError(f"{len(collisions)} rows would collide in the table, the first: {collisions[0]}")
            amp_forms.rewrite(arguments.table, entries, {opcode: new for opcode, (_, new) in label_corrections(corpus.groups, forms).items()})
            LOG.info("table: %d verified rows written", len(entries))
    except (VerifyError, amp_forms.FormTableError, OSError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
