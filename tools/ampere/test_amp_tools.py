"""Tests for the Ampere corpus tools. Run from this folder: python -m unittest test_amp_tools"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import amp_baseline
import amp_container
import amp_corpus
import amp_forms
import amp_legacy
import amp_rejects
import amp_verify

PT = 0x7 << 12
NOT_PT = 0xF << 12
NO_BARRIERS = (0x7 << 110) | (0x7 << 113)
MOV = 0x202 | PT | NO_BARRIERS
PLAIN_EXIT = 0x94D | PT | NO_BARRIERS | (0x7 << 87)


def table_row(form_id: str, mask: int, value: int, scope: str = "Form", encoding: str = "Unverified", source: str = "") -> str:
    halves = (mask >> 64, mask & (2**64 - 1), value >> 64, value & (2**64 - 1))
    fields = ", ".join(f"0x{half:016X}" for half in halves)
    return f'AMP_FORM({form_id}, "X", {fields}, {scope}, {encoding}, "L", "{source}")'


def write_table(folder: Path, rows: list[str]) -> Path:
    path = folder / "table.inc"
    path.write_text("// header\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


class ContainerTest(unittest.TestCase):
    def test_graphics_container_round_trips_with_header_and_c1(self) -> None:
        data = amp_container.build(1, [MOV, PLAIN_EXIT], c1=b"\x01\x02\x03\x04")
        container = amp_container.parse(data, stage_hint=1)
        self.assertEqual(container.stage, 1)
        self.assertEqual(container.instruction_begin, amp_container.GRAPHICS_HEADER_SIZE)
        self.assertEqual(list(container.instructions()), [MOV, PLAIN_EXIT])
        self.assertEqual(container.c1, b"\x01\x02\x03\x04")

    def test_compute_container_has_no_header(self) -> None:
        container = amp_container.parse(amp_container.build(amp_container.STAGE_COMPUTE, [MOV]))
        self.assertEqual(container.instruction_begin, 0)
        self.assertEqual(container.instruction_count, 1)

    def test_rejects_wrong_magic(self) -> None:
        data = bytearray(amp_container.build(5, [MOV]))
        data[0] ^= 0xFF
        with self.assertRaisesRegex(amp_container.ContainerError, "magic"):
            amp_container.parse(bytes(data))

    def test_rejects_code_size_that_disagrees_with_the_file(self) -> None:
        data = amp_container.build(5, [MOV]) + b"\x00"
        with self.assertRaisesRegex(amp_container.ContainerError, "control says"):
            amp_container.parse(data)

    def test_rejects_c1_past_the_code_area(self) -> None:
        data = bytearray(amp_container.build(5, [MOV]))
        struct.pack_into("<I", data, amp_container.C1_BEGIN_OFFSET, 0x1000)
        with self.assertRaisesRegex(amp_container.ContainerError, "past the code area"):
            amp_container.parse(bytes(data))

    def test_rejects_instruction_area_that_is_not_whole_instructions(self) -> None:
        data = bytearray(amp_container.build(5, [MOV], c1=bytes(8)))
        struct.pack_into("<I", data, amp_container.C1_BEGIN_OFFSET, 24)
        with self.assertRaisesRegex(amp_container.ContainerError, "multiple"):
            amp_container.parse(bytes(data))

    def test_rejects_stage_hint_that_disagrees_with_control(self) -> None:
        with self.assertRaisesRegex(amp_container.ContainerError, "disagrees"):
            amp_container.parse(amp_container.build(1, [MOV]), stage_hint=0)

    def test_raw_identity_covers_control_while_code_identity_does_not(self) -> None:
        first = amp_container.build(5, [MOV])
        changed = bytearray(first)
        changed[0x58] = 9
        one = amp_container.parse(first)
        two = amp_container.parse(bytes(changed))
        self.assertEqual(one.code_identity, two.code_identity)
        self.assertNotEqual(one.raw_identity, two.raw_identity)


class FormTableTest(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.folder = Path(self._folder.name)

    def test_repository_table_loads_without_collisions(self) -> None:
        forms = amp_forms.load()
        self.assertGreater(len(forms), 200)
        self.assertEqual(amp_forms.find_collisions(forms), [])

    def test_rejects_value_bits_outside_the_mask(self) -> None:
        path = write_table(self.folder, [table_row("A", 0xFFF, 0x1202)])
        with self.assertRaisesRegex(amp_forms.FormTableError, "outside its mask"):
            amp_forms.load(path)

    def test_rejects_opcode_scope_row_that_fixes_other_bits(self) -> None:
        path = write_table(self.folder, [table_row("A", 0xFFFF, 0x7202, scope="Opcode")])
        with self.assertRaisesRegex(amp_forms.FormTableError, "opcode scope"):
            amp_forms.load(path)

    def test_rejects_verified_row_at_opcode_scope(self) -> None:
        path = write_table(self.folder, [table_row("A", 0xFFF, 0x202, scope="Opcode", encoding="Verified")])
        with self.assertRaisesRegex(amp_forms.FormTableError, "cannot be verified"):
            amp_forms.load(path)

    def test_rejects_duplicate_id(self) -> None:
        path = write_table(self.folder, [table_row("A", 0xFFF, 0x202), table_row("A", 0xFFF, 0x203)])
        with self.assertRaisesRegex(amp_forms.FormTableError, "already used"):
            amp_forms.load(path)

    def test_rejects_line_that_is_not_a_row(self) -> None:
        path = write_table(self.folder, ["AMP_FORM(A, X)"])
        with self.assertRaisesRegex(amp_forms.FormTableError, "line 3"):
            amp_forms.load(path)

    def test_reports_rows_with_identical_fixed_bits(self) -> None:
        forms = amp_forms.load(write_table(self.folder, [table_row("A", 0xFFF, 0x202), table_row("B", 0xFFF, 0x202)]))
        self.assertEqual([found.reason for found in amp_forms.find_collisions(forms)], ["identical fixed bits"])

    def test_reports_partial_overlap(self) -> None:
        rows = [table_row("A", 0x1FFF, 0x1202), table_row("B", 0x2FFF, 0x2202)]
        forms = amp_forms.load(write_table(self.folder, rows))
        self.assertEqual([found.reason for found in amp_forms.find_collisions(forms)], ["overlap with neither row narrower"])

    def test_allows_narrower_row_and_matches_it_first(self) -> None:
        rows = [table_row("WIDE", 0xFFF, 0x202), table_row("NARROW", 0x1FFF, 0x1202)]
        forms = amp_forms.load(write_table(self.folder, rows))
        self.assertEqual(amp_forms.find_collisions(forms), [])
        matcher = amp_forms.Matcher(forms)
        self.assertEqual(matcher.match(0x1202).form_id, "NARROW")
        self.assertEqual(matcher.match(0x0202).form_id, "WIDE")
        self.assertIsNone(matcher.match(0x0203))

    def test_rows_with_different_fixed_values_do_not_collide(self) -> None:
        rows = [table_row("A", 0x1FFF, 0x1202), table_row("B", 0x1FFF, 0x0202)]
        forms = amp_forms.load(write_table(self.folder, rows))
        self.assertEqual(amp_forms.find_collisions(forms), [])


class CorpusTest(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.folder = Path(self._folder.name)
        rows = [table_row("OP_202", 0xFFF, 0x202, "Opcode"), table_row("OP_94D", 0xFFF, 0x94D, "Opcode")]
        self.table = write_table(self.folder, rows)

    def source(self, kind: str, files: dict[str, bytes]) -> amp_corpus.SourceFolder:
        path = self.folder / kind
        path.mkdir()
        for name, data in files.items():
            (path / name).write_bytes(data)
        return amp_corpus.SourceFolder(kind, path)

    def census(self, instructions: list[int]) -> dict:
        folders = [self.source("dump", {"5_a.bin": amp_container.build(5, instructions)})]
        programs, _ = amp_corpus.collect(folders)
        forms = amp_forms.load(self.table)
        return amp_corpus.census_report(amp_corpus.take_census(programs, amp_forms.Matcher(forms)), forms)

    def test_same_program_from_two_sources_is_listed_once_with_both_origins(self) -> None:
        program = amp_container.build(5, [MOV, PLAIN_EXIT])
        folders = [self.source("dump", {"5_a.bin": program}), self.source("collected", {"x.bin": program})]
        programs, reports = amp_corpus.collect(folders)
        manifest = amp_corpus.build_manifest(programs, reports, self.table)
        self.assertEqual(len(manifest["programs"]), 1)
        self.assertEqual([origin["kind"] for origin in manifest["programs"][0]["sources"]], ["dump", "collected"])

    def test_file_that_does_not_parse_is_reported_not_dropped(self) -> None:
        folders = [self.source("dump", {"5_bad.bin": b"short", "5_ok.bin": amp_container.build(5, [MOV])})]
        programs, reports = amp_corpus.collect(folders)
        self.assertEqual((reports[0].files, reports[0].parsed, len(reports[0].failed)), (2, 1, 1))
        self.assertEqual(reports[0].failed[0]["file"], "5_bad.bin")
        self.assertEqual(len(programs), 1)

    def test_manifest_is_the_same_for_the_same_input(self) -> None:
        files = {"5_b.bin": amp_container.build(5, [MOV]), "5_a.bin": amp_container.build(5, [PLAIN_EXIT])}
        folders = [self.source("dump", files)]
        first = amp_corpus.build_manifest(*amp_corpus.collect(folders), self.table)
        second = amp_corpus.build_manifest(*amp_corpus.collect(folders), self.table)
        self.assertEqual(first, second)
        identities = [entry["raw_identity"] for entry in first["programs"]]
        self.assertEqual(identities, sorted(identities))

    def test_census_separates_padding_never_executed_and_unknown_opcodes(self) -> None:
        unknown = 0x123 | PT | NO_BARRIERS
        report = self.census([MOV, MOV, 0, 0x202 | NOT_PT | NO_BARRIERS, unknown, PLAIN_EXIT])
        self.assertEqual(report["instructions"], {"executable": 4, "instructions": 6, "not_pt": 1, "zero": 1})
        self.assertEqual(report["distinct_opcodes"], {"with_table_row": 2, "without_table_row": 1})
        self.assertEqual(report["opcodes_without_table_row"][0]["opcode"], "0x123")
        mov = next(row for row in report["opcodes"] if row["opcode"] == "0x202")
        self.assertEqual((mov["instructions"], mov["not_pt_instructions"], mov["programs"]), (2, 1, 1))

    def test_census_counts_dependency_fields(self) -> None:
        waits = 0x202 | PT | NO_BARRIERS | (0x1 << 116)
        writes_barrier = 0x202 | PT | (0x2 << 110) | (0x7 << 113)
        report = self.census([waits, writes_barrier, PLAIN_EXIT])
        fields = report["control_fields"]
        self.assertEqual(fields["wait_mask_instructions"], 1)
        self.assertEqual(fields["write_barrier_instructions"], 1)
        self.assertEqual(fields["programs_with_wait_mask"], 1)
        self.assertNotIn("read_barrier_instructions", fields)

    def test_census_observes_never_executed_branch_opcodes(self) -> None:
        report = self.census([MOV, 0x947 | NOT_PT | NO_BARRIERS, PLAIN_EXIT])
        self.assertEqual(report["observations"]["not_pt_branch_opcodes"], {"0x947": {"instructions": 1, "programs": 1}})

    def test_census_observes_always_predicated_exit_with_condition_bits(self) -> None:
        conditional = 0x94D | PT | NO_BARRIERS | (0x3 << 87)
        predicated = 0x94D | (0x2 << 12) | NO_BARRIERS | (0x7 << 87)
        report = self.census([conditional, predicated, PLAIN_EXIT])
        expected = {
            "always_predicate": 2,
            "always_predicate_with_condition_bits": 1,
            "exit_instructions": 3,
            "programs_with_condition_bits": 1,
        }
        self.assertEqual(report["observations"]["exit"], expected)

    def test_census_observes_indirect_branches_their_predicate_and_base(self) -> None:
        def offset(value: int) -> int:
            return (value & (1 << 50) - 1) << 32

        # The second instruction ends at address 32: an offset of -32 gives base 0.
        base_zero = 0x949 | PT | NO_BARRIERS | offset(-32)
        base_other = 0x958 | PT | NO_BARRIERS | offset(-16)
        predicated = 0x949 | (0x2 << 12) | NO_BARRIERS | offset(-64)
        report = self.census([MOV, base_zero, base_other, predicated, PLAIN_EXIT])
        expected = {"base_not_zero": 1, "instructions": 3, "programs": 1, "under_a_predicate": 1}
        self.assertEqual(report["observations"]["indirect_branch"], expected)
        self.assertEqual(amp_corpus.indirect_branch_base(base_other, 2), 32)


SNIPPET = """\
    const auto fail = [&](u32 index, std::string_view reason) { return reason; };
    if (bad) return fail(0, "program level reason");
    // return fail(0, "commented out");
        switch (opcode) {
        case 0x100:
        case 0x101: { // two stacked labels
            if (x) return fail(index, "stacked reason");
            switch (op) {
            case 0x7: return fail(index, "nested reason");
            }
            break;
        }
        case 0x200: return fail(index, y ? "first choice"
                                         : "second choice");
        case 0x300: {
            operand_error = "operand reason";
            return fail(index, operand_error);
        }
        default:
            return fail(index, "default reason");
        }
    return fail(0, "after the switch");
"""


class RejectsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.path = Path(self._folder.name) / "snippet.h"
        self.path.write_text(SNIPPET, encoding="utf-8")
        self.scan = amp_rejects.scan_source(self.path)
        self.by_message = {site.message: site for site in self.scan.sites}

    def test_reason_outside_the_switch_has_no_opcode(self) -> None:
        self.assertEqual(self.by_message["program level reason"].opcodes, ())
        self.assertEqual(self.by_message["after the switch"].opcodes, ())

    def test_commented_out_call_is_ignored(self) -> None:
        self.assertNotIn("commented out", self.by_message)

    def test_stacked_labels_share_the_body(self) -> None:
        self.assertEqual(self.by_message["stacked reason"].opcodes, (0x100, 0x101))

    def test_nested_switch_cases_are_not_opcodes(self) -> None:
        self.assertEqual(self.by_message["nested reason"].opcodes, (0x100, 0x101))

    def test_both_literals_of_a_call_spanning_lines_are_sites(self) -> None:
        self.assertEqual(self.by_message["first choice"].opcodes, (0x200,))
        self.assertEqual(self.by_message["second choice"].opcodes, (0x200,))
        self.assertEqual(self.by_message["second choice"].line, self.by_message["first choice"].line + 1)

    def test_operand_error_literal_is_a_site_and_its_forwarding_call_is_counted(self) -> None:
        self.assertEqual(self.by_message["operand reason"].opcodes, (0x300,))
        self.assertEqual(self.scan.forwarding_calls, 1)

    def test_default_case_is_program_level(self) -> None:
        self.assertEqual(self.by_message["default reason"].opcodes, ())

    def test_report_counts_messages_by_scope(self) -> None:
        report = amp_rejects.build_report((self.path,), amp_forms.load())
        self.assertEqual(report["sites"], 8)
        self.assertEqual(report["distinct_messages"], 8)
        self.assertEqual(report["messages_program_level_only"], 3)
        self.assertEqual(report["messages_tied_to_opcodes"], 5)


class LegacyTest(unittest.TestCase):
    def test_branch_offset_is_relative_to_the_next_instruction(self) -> None:
        forward = amp_legacy.branch(amp_legacy.OPCODE_BRA, 0x40)
        self.assertEqual(forward & 0xFFF, 0x947)
        self.assertEqual((forward >> 32) & 0xFFFFFFFF, 0x40)
        backward = amp_legacy.self_branch()
        self.assertEqual((backward >> 32) & 0xFFFFFFFF, 0xFFFFFFF0)
        self.assertEqual((backward >> 64) & 0x3FFFF, 0x3FFFF)

    def test_tail_separates_padding_from_code(self) -> None:
        instructions = [MOV, PLAIN_EXIT, amp_legacy.self_branch(), amp_legacy.NOP, 0, MOV]
        self.assertEqual(amp_legacy.tail_kinds(instructions, 2), {"self_branch": 1, "nop": 1, "zero": 1, "0x202": 1})
        self.assertEqual(amp_legacy.tail_kinds(instructions, 6), {})

    def test_summary_counts_programs_whose_tail_holds_code(self) -> None:
        base = {"capture": "complete", "lowered": True, "error": "", "area_instructions": 6}
        records = [
            {**base, "captured": 3, "tail": {"nop": 2, "self_branch": 1}, "recipe_hash": "a"},
            {**base, "captured": 2, "tail": {"0x202": 1}, "recipe_hash": "a"},
            {**base, "captured": 8, "tail": {}, "lowered": False, "error": "why", "recipe_hash": "0"},
        ]
        summary = amp_legacy.summarize(records)
        self.assertEqual(summary["programs_with_code_after_capture_end"], 1)
        self.assertEqual(summary["capture_reads_past_instruction_area"], 1)
        self.assertEqual(summary["lowering"], {"lowered": 2, "refused: why": 1})
        self.assertEqual(summary["distinct_recipe_hashes"], 1)

    def test_compile_arguments_drop_the_file_output_and_dependency_parts(self) -> None:
        command = "clang++.exe -DX=1 -Ifoo -O3 -MD -MT a.obj -MF a.obj.d -o a.obj -c C:/s/video_core/native_lowering.cpp"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "compile_commands.json"
            path.write_text(json.dumps([{"file": "C:/s/video_core/native_lowering.cpp", "command": command}]), encoding="utf-8")
            self.assertEqual(amp_legacy.compile_arguments(path), ["-DX=1", "-Ifoo", "-O3"])
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(amp_legacy.ProbeError):
                amp_legacy.compile_arguments(path)

    def test_capture_observations_on_the_product_code(self) -> None:
        if not amp_legacy.LOWERING_OBJECT.is_file():
            self.skipTest("the product is not built")
        with tempfile.TemporaryDirectory() as folder:
            executable = amp_legacy.build_probe(Path(folder), "clang++")
            cases = {row["case"]: row for row in amp_legacy.observe_synthetic(executable, {})}
        self.assertEqual((cases["plain_exit"]["captured"], cases["plain_exit"]["capture"]), (3, "complete"))
        # A branch that never executes keeps the capture going: to the end of the code, constants included.
        self.assertEqual(cases["never_executed_branch_before_exit"]["capture"], "code_end")
        with_constants = cases["never_executed_branch_with_constants"]
        self.assertGreater(with_constants["captured"], with_constants["area_instructions"])
        # A conditional EXIT ends the capture; the lowering then refuses the cut program.
        conditional = cases["conditional_exit_then_code"]
        self.assertEqual((conditional["captured"], conditional["lowered"]), (2, False))
        # After a computed branch the self-branch ends the capture before the forward branch's target.
        self.assertEqual(cases["self_branch_after_computed_branch"]["captured"], 3)


# Stands in for the test executable: one record a file, no record for a file that stalls or ends the run.
RECORD_RUN_STAND_IN = """
import json, os, sys, time
folder, out, after = (os.environ[name] for name in ("NXN1X_AMP_DUMPS", "NXN1X_AMP_BASELINE_OUT", "NXN1X_AMP_BASELINE_AFTER"))
names = sorted(name for name in os.listdir(folder) if name.endswith(".bin") and not name.startswith("profile_"))
reached = not after
with open(out, "a" if after else "w", encoding="utf-8") as stream:
    for name in names:
        if not reached:
            reached = name == after
            continue
        if "stall" in name:
            time.sleep(60)
        if "crash" in name:
            sys.exit(3)
        stream.write(json.dumps({"file": name, "stage": 5, "profile": "stand-in", "error": "", "spirv_hash": name}) + "\\n")
        stream.flush()
"""


class BaselineTest(unittest.TestCase):
    def _plan(self, folder: Path, names: list[str], command: tuple[str, ...]) -> amp_baseline.RunPlan:
        shaders = folder / "shaders"
        shaders.mkdir()
        for name in names:
            (shaders / name).write_bytes(b"")
        return amp_baseline.RunPlan(command, shaders, folder / "records.jsonl", dict(os.environ), limit_seconds=1.0)

    def test_stalled_and_ended_programs_are_given_up_and_the_rest_recorded(self) -> None:
        names = ["a.bin", "b_stall.bin", "c.bin", "d_crash.bin", "e.bin", "profile_0.bin"]
        with tempfile.TemporaryDirectory() as folder:
            stand_in = Path(folder) / "stand_in.py"
            stand_in.write_text(RECORD_RUN_STAND_IN, encoding="utf-8")
            plan = self._plan(Path(folder), names, (sys.executable, str(stand_in)))
            log = amp_baseline.run(plan)
            records = amp_baseline.read_records(plan.output)
            summary = amp_baseline.summarize(amp_baseline.shader_files(plan.folder), records, log)
        self.assertEqual([record["file"] for record in records], names[:5])
        self.assertEqual((log.timed_out, log.ended_without_record), (["b_stall.bin"], ["d_crash.bin"]))
        self.assertEqual([bool(record["error"]) for record in records], [False, True, False, True, False])
        self.assertEqual((summary["files"], summary["translated"], summary["files_without_exactly_one_record"]), (5, 3, []))
        self.assertEqual(summary["errors"], {"no result within 1 s": 1, "run ended without a record (exit 3)": 1})

    def test_a_run_that_never_gives_a_record_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self._plan(Path(folder), ["a.bin", "b.bin", "c.bin", "d.bin"], (sys.executable, "-c", "raise SystemExit(4)"))
            with self.assertRaises(amp_baseline.BaselineError):
                amp_baseline.run(plan)

    def test_a_folder_without_shader_files_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self._plan(Path(folder), ["profile_0.bin"], (sys.executable, "-c", "pass"))
            with self.assertRaises(amp_baseline.BaselineError):
                amp_baseline.run(plan)



class FormSourceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.folder = Path(self._folder.name)

    def tearDown(self) -> None:
        self._folder.cleanup()

    def test_verified_row_must_name_a_known_source(self) -> None:
        for source in ("", "hearsay"):
            path = write_table(self.folder, [table_row("A", 0x1FFF, 0x1202, encoding="Verified", source=source)])
            with self.assertRaises(amp_forms.FormTableError):
                amp_forms.load(path)
        path = write_table(self.folder, [table_row("A", 0x1FFF, 0x1202, encoding="Verified", source="nvdisasm")])
        self.assertEqual(amp_forms.load(path)[0].source, "nvdisasm")

    def test_unverified_row_names_no_source(self) -> None:
        path = write_table(self.folder, [table_row("A", 0x1FFF, 0x1202, source="nvdisasm")])
        with self.assertRaises(amp_forms.FormTableError):
            amp_forms.load(path)

    def test_rewrite_replaces_the_written_rows_and_relabels_opcode_rows(self) -> None:
        path = write_table(self.folder, [table_row("OP_202", 0xFFF, 0x202, "Opcode"), table_row("OP_203", 0xFFF, 0x203, "Opcode")])
        first = amp_forms.Form("F202_MOV_0", "MOV", 0x1FFF, 0x1202, "Form", "Verified", "L", "nvdisasm", 0)
        second = amp_forms.Form("F202_MOV_0", "MOV", 0x2FFF, 0x2202, "Form", "Verified", "L", "nvdisasm", 0)
        amp_forms.rewrite(path, [first], {0x202: "MOV"})
        amp_forms.rewrite(path, [second], {})
        forms = {form.form_id: form for form in amp_forms.load(path)}
        self.assertEqual(sorted(forms), ["F202_MOV_0", "OP_202", "OP_203"])
        self.assertEqual((forms["F202_MOV_0"].mask, forms["OP_202"].mnemonic, forms["OP_203"].mnemonic), (0x2FFF, "MOV", "X"))
        self.assertTrue(path.read_text(encoding="utf-8").startswith("// header\n"))


# A made-up instruction set for the checks below. Opcode 0x210: bit 20 chooses between two forms, bits 16-19 are a
# register, bits 24-25 a mode whose value 3 neither form has, bit 30 is zero in both. Opcode 0x947 is a branch whose
# printed target counts from its place. Opcode 0xFFF is refused without an address, like an all-zero word.
# Opcode 0x981 has a form for register 15 whatever bit 20 holds, and one for bit 20 clear whatever the register:
# their fixed bits overlap without one set containing the other.
# Opcode 0x386 gives register 15 to a form of its own, which no single flipped bit of another register reaches.
FAKE_ADD = 0x210
FAKE_STORE = 0x386
FAKE_BRANCH = 0x947
FAKE_LOAD = 0x981
FAKE_SILENT_REFUSAL = 0xFFF
FAKE_MNEMONICS = {"alpha": "ADD", "beta": "SUB", "wide": "LD", "zero": "LD", "plain": "ST", "special": "ST"}


def fake_form(word: int) -> str:
    opcode = word & 0xFFF
    if opcode == FAKE_BRANCH:
        return "branch"
    if opcode == FAKE_ADD:
        return "beta" if word >> 20 & 1 else "alpha"
    if opcode == FAKE_STORE:
        return "special" if word >> 16 & 0xF == 0xF else "plain"
    if opcode == FAKE_LOAD and word >> 16 & 0xF == 0xF:
        return "zero"
    if opcode == FAKE_LOAD and not word >> 20 & 1:
        return "wide"
    return ""


def fake_answer(word: int, position: int) -> amp_verify.Decode | str:
    """What the made-up disassembler says of one word: a decode, or an error line."""
    place = f"at address 0x{position * 16:08x}"
    form = fake_form(word)
    if word == amp_verify.FILLER:
        return amp_verify.Decode("NOP", "", "NOP", position)
    if word & 0xFFF == FAKE_SILENT_REFUSAL:
        return "Illegal instruction found"
    if not form:
        return f"Unrecognized operation for functional unit 'uC' {place}"
    if word & amp_verify.FORM_QUERY_MASK == amp_verify.FORM_QUERY_VALUE:
        return f"Opclass '{form}', undefined value 0x10 for table 'TABLES_opex_0' {place}"
    if form == "branch":
        target = position * 16 + 16 + (word >> 32 & 0xFF)
        return amp_verify.Decode("BRA", f"0x{target:x}", f"BRA 0x{target:x}", position)
    if word >> 30 & 1:
        return f"Unrecognized operation for functional unit 'uC' {place}"
    if word >> 24 & 3 == 3:
        return f"Opclass '{form}', undefined value 0x3 for table 'TABLES_mode' {place}"
    mnemonic = FAKE_MNEMONICS[form] + ("", ".A", ".B")[word >> 24 & 3]
    operands = f"R{word >> 16 & 0xF}"
    return amp_verify.Decode(mnemonic, operands, f"{mnemonic} {operands}", position)


class FakeDisassembler(amp_verify.Disassembler):
    def __init__(self) -> None:
        self.runs = 0

    def _invoke(self, words: list[int], name: str) -> tuple[list[amp_verify.Decode] | None, list[str]]:
        self.runs += 1
        answers = [fake_answer(word, position) for position, word in enumerate(words)]
        errors = [answer for answer in answers if isinstance(answer, str)]
        if errors:
            return None, errors
        return [answer for answer in answers if isinstance(answer, amp_verify.Decode)], []


class VerifyTest(unittest.TestCase):
    def test_every_word_gets_a_result_when_some_are_refused(self) -> None:
        words = [FAKE_ADD | 3 << 16, 0, 0x123, FAKE_SILENT_REFUSAL, FAKE_ADD | 3 << 24, FAKE_ADD | 1 << 20, FAKE_SILENT_REFUSAL]
        results = FakeDisassembler().run(words, "t")
        kinds = [result.mnemonic if isinstance(result, amp_verify.Decode) else result.message.split(" ")[0] for result in results]
        self.assertEqual(kinds, ["ADD", "all-zero", "Unrecognized", "Illegal", "Opclass", "SUB", "Illegal"])
        self.assertEqual(results[4].opclass, "alpha")

    def test_form_names_come_from_the_query_value(self) -> None:
        names = FakeDisassembler().form_names([FAKE_ADD, FAKE_ADD | 1 << 20, 0x123, FAKE_BRANCH, 0], "t")
        self.assertEqual(names, ["alpha", "beta", "", "branch", ""])

    def test_operand_shape_drops_values_and_keeps_kinds(self) -> None:
        self.assertEqual(amp_verify.operand_shape("R2,-R3.reuse,|RZ|,c[0x0][0x310]"), "R#,R#,R#,c[#][#]")
        self.assertEqual(amp_verify.operand_shape("R2,[R0+0x4]"), amp_verify.operand_shape("R7,[R1]"))
        self.assertEqual(amp_verify.operand_shape("P0,!PT,R1,1.5,+INF"), "P#,P#,R#,#,#")
        self.assertEqual(amp_verify.base_name("IMAD.MOV.U32"), "IMAD")

    def test_probe_tells_fixed_bits_from_field_bits(self) -> None:
        word = FAKE_ADD | 5 << 16
        found = amp_verify.probe(FakeDisassembler(), word, amp_verify.GroupKey(FAKE_ADD, "alpha"), "t")
        self.assertTrue(all(found.bits[bit] == amp_verify.FIXED for bit in (*range(12), 20, 30)))
        self.assertTrue(all(found.bits[bit] == amp_verify.FIELD for bit in (16, 17, 18, 19, 24, 25)))
        # A query bit answers with the form's name, which is a field value the form does not have.
        self.assertEqual(found.bits[109], amp_verify.FIELD)
        self.assertTrue(all(found.bits[bit] == amp_verify.SILENT for bit in (12, 21, 31, 64, 127)))
        self.assertEqual(found.mask, 0xFFF | 1 << 20 | 1 << 30)

    def test_probe_reads_a_branch_target_as_an_offset(self) -> None:
        word = FAKE_BRANCH | 0x20 << 32
        found = amp_verify.probe(FakeDisassembler(), word, amp_verify.GroupKey(FAKE_BRANCH, "branch"), "t")
        self.assertEqual((found.bits[33], found.bits[50]), (amp_verify.FIELD, amp_verify.SILENT))

    def test_relocated_text_counts_from_the_instruction(self) -> None:
        self.assertEqual(amp_verify.Decode("BRA", "0x40", "BRA 0x40", 3).relocated(), "BRA 0x10")
        self.assertEqual(amp_verify.Decode("BRA", "0x10", "BRA 0x10", 3).relocated(), "BRA -0x20")

    def _corpus(self) -> amp_verify.CorpusDecode:
        programs = {"a": [FAKE_ADD | 1 << 16, FAKE_ADD | 2 << 16 | 1 << 24, 0, FAKE_ADD | 1 << 20 | 9 << 16],
                    "b": [FAKE_ADD | 1 << 16, FAKE_BRANCH | 0x10 << 32, FAKE_SILENT_REFUSAL, FAKE_ADD | 0xF << 12]}
        return amp_verify.decode_corpus(FakeDisassembler(), programs, workers=2)

    def test_corpus_is_grouped_by_opcode_and_form(self) -> None:
        corpus = self._corpus()
        counts = {(key.opcode, key.form_name): (group.count, len(group.instructions)) for key, group in corpus.groups.items()}
        self.assertEqual(counts, {(FAKE_ADD, "alpha"): (3, 2), (FAKE_ADD, "beta"): (1, 1), (FAKE_BRANCH, "branch"): (1, 1)})
        # Zero words and the never-true predicate are not executable; the refused word is counted apart.
        self.assertEqual((corpus.instructions, sum(corpus.refused.values())), (6, 1))
        self.assertEqual(dict(corpus.groups[amp_verify.GroupKey(FAKE_ADD, "alpha")].names), {"ADD": 3})

    def test_rows_take_every_corpus_word_of_their_own_form_only(self) -> None:
        corpus = self._corpus()
        rows_by_opcode, standing, probes = amp_verify.derive_rows(FakeDisassembler(), corpus.groups, workers=2)
        self.assertEqual((standing.unmatched, standing.claimed_by_other_form, standing.loose_rows), ({}, {}, []))
        self.assertEqual(sorted(row.key.form_name for row in rows_by_opcode[FAKE_ADD]), ["alpha", "beta"])
        self.assertEqual({row.mask for row in rows_by_opcode[FAKE_ADD]}, {0xFFF | 1 << 20 | 1 << 30})
        self.assertGreaterEqual(probes, 3)

    def test_a_row_with_too_few_fixed_bits_is_found_and_left_out(self) -> None:
        corpus = self._corpus()
        alpha, beta = amp_verify.GroupKey(FAKE_ADD, "alpha"), amp_verify.GroupKey(FAKE_ADD, "beta")
        loose = amp_verify.Row(alpha, 0xFFF, FAKE_ADD)
        standing = amp_verify.check_rows({FAKE_ADD: [loose]}, corpus.groups)
        self.assertEqual((list(standing.claimed_by_other_form), standing.loose_rows), ([beta], [loose]))
        forms = (amp_forms.Form("OP_210", "ADD", 0xFFF, FAKE_ADD, "Opcode", "Unverified", "L", "", 1),)
        self.assertEqual(amp_verify.table_rows({FAKE_ADD: [loose]}, corpus.groups, forms, standing), [])

    def test_rows_that_overlap_out_of_order_are_cut_after_asking_whose_the_shared_words_are(self) -> None:
        wide_word, zero_word, shared_word = FAKE_LOAD | 5 << 16, FAKE_LOAD | 0xF << 16 | 1 << 20, FAKE_LOAD | 0xF << 16
        corpus = amp_verify.decode_corpus(FakeDisassembler(), {"a": [wide_word, zero_word]}, workers=1)
        rows_by_opcode, standing, _ = amp_verify.derive_rows(FakeDisassembler(), corpus.groups, workers=1)
        rows = rows_by_opcode[FAKE_LOAD]
        self.assertEqual((standing.unmatched, standing.claimed_by_other_form, standing.loose_rows), ({}, {}, []))
        self.assertEqual(sorted((row.key.form_name, row.part) for row in rows), [("wide", False), ("zero", True), ("zero", True)])
        self.assertEqual(amp_verify.narrowest(rows, shared_word).key.form_name, "zero")
        self.assertEqual(amp_verify.narrowest(rows, wide_word).key.form_name, "wide")
        self.assertEqual(amp_verify.narrowest(rows, zero_word).key.form_name, "zero")
        forms = (amp_forms.Form("OP_981", "LD", 0xFFF, FAKE_LOAD, "Opcode", "Unverified", "L", "", 1),)
        entries = amp_verify.table_rows(rows_by_opcode, corpus.groups, forms, standing)
        self.assertEqual(amp_forms.find_collisions((*forms, *entries)), [])
        self.assertEqual(amp_forms.Matcher((*forms, *entries)).match(shared_word).form_id, entries[1].form_id)

    def test_a_form_that_is_not_in_the_corpus_is_found_next_to_a_row(self) -> None:
        plain_word, special_word = FAKE_STORE | 5 << 16, FAKE_STORE | 0xF << 16
        corpus = amp_verify.decode_corpus(FakeDisassembler(), {"a": [plain_word, FAKE_STORE | 2 << 16]}, workers=1)
        self.assertEqual([key.form_name for key in corpus.groups], ["plain"])
        rows_by_opcode, standing, _ = amp_verify.derive_rows(FakeDisassembler(), corpus.groups, workers=2)
        rows = rows_by_opcode[FAKE_STORE]
        self.assertEqual((standing.unmatched, standing.claimed_by_other_form, standing.loose_rows), ({}, {}, []))
        self.assertEqual(sorted(row.key.form_name for row in rows), ["plain", "special"])
        self.assertEqual(amp_verify.narrowest(rows, special_word).key.form_name, "special")
        self.assertEqual(amp_verify.narrowest(rows, plain_word).key.form_name, "plain")
        special = corpus.groups[amp_verify.GroupKey(FAKE_STORE, "special")]
        self.assertEqual((special.count, dict(special.names)), (0, {"ST": 0}))

    def test_window_words_set_and_clear_runs_of_free_bits_only(self) -> None:
        key = amp_verify.GroupKey(FAKE_STORE, "plain")
        bits = "".join(amp_verify.FIXED if bit < 12 or bit == 30 else amp_verify.SILENT for bit in range(128))
        row = amp_verify.Row(key, 0xFFF | 1 << 30, FAKE_STORE, [amp_verify.Probe(FAKE_STORE | 5 << 16, key, bits)])
        words = amp_verify.window_words(row)
        self.assertIn(FAKE_STORE | 0xF << 16, words)
        self.assertIn(FAKE_STORE | 1 << 16, words)
        self.assertTrue(all(row.matches(word) for word in words))
        self.assertNotIn(FAKE_STORE | 5 << 16, words)

    def test_cut_leaves_only_words_the_other_row_does_not_match(self) -> None:
        key = amp_verify.GroupKey(FAKE_LOAD, "zero")
        row = amp_verify.Row(key, 0xFFF | 0xF << 16, FAKE_LOAD | 0xF << 16)
        other = amp_verify.Row(amp_verify.GroupKey(FAKE_LOAD, "wide"), 0xFFF | 3 << 20, FAKE_LOAD | 1 << 20)
        parts = amp_verify.cut(row, other)
        self.assertEqual([(part.mask >> 20 & 3, part.value >> 20 & 3) for part in parts], [(1, 0), (3, 3)])
        for bits in range(4):
            word = FAKE_LOAD | 0xF << 16 | bits << 20
            self.assertEqual(sum(part.matches(word) for part in parts), 0 if other.matches(word) else 1)

    def test_table_rows_and_label_corrections(self) -> None:
        corpus = self._corpus()
        rows_by_opcode, standing, _ = amp_verify.derive_rows(FakeDisassembler(), corpus.groups, workers=1)
        forms = (amp_forms.Form("OP_210", "ADD", 0xFFF, FAKE_ADD, "Opcode", "Unverified", "LE", "", 1),
                 amp_forms.Form("OP_947", "JMP", 0xFFF, FAKE_BRANCH, "Opcode", "Unverified", "L", "", 2))
        entries = amp_verify.table_rows(rows_by_opcode, corpus.groups, forms, standing)
        self.assertEqual([entry.form_id for entry in entries], ["F210_ADD_0", "F210_SUB_1", "F947_BRA_0"])
        self.assertTrue(all((entry.scope, entry.encoding, entry.source) == ("Form", "Verified", "nvdisasm") for entry in entries))
        self.assertEqual(entries[0].seen_in, "LE")
        # Opcode 0x210 shows two operations, so its label stays; 0x947 shows one that is not the label.
        self.assertEqual(amp_verify.label_corrections(corpus.groups, forms), {FAKE_BRANCH: ("JMP", "BRA")})

    def test_a_probe_joins_a_row_only_when_the_words_agree_on_all_fixed_bits(self) -> None:
        key = amp_verify.GroupKey(FAKE_ADD, "alpha")
        bits = "".join(amp_verify.FIXED if bit < 12 else amp_verify.SILENT for bit in range(128))
        wider = bits[:40] + amp_verify.FIXED + bits[41:]
        rows: list[amp_verify.Row] = []
        amp_verify.add_probe(rows, amp_verify.Probe(FAKE_ADD, key, bits))
        amp_verify.add_probe(rows, amp_verify.Probe(FAKE_ADD | 1 << 16, key, wider))
        amp_verify.add_probe(rows, amp_verify.Probe(FAKE_ADD | 1 << 40, key, bits))
        self.assertEqual([(row.mask, row.value, len(row.probes)) for row in rows],
                         [(0xFFF | 1 << 40, FAKE_ADD, 2), (0xFFF, FAKE_ADD, 1)])


if __name__ == "__main__":
    unittest.main()
