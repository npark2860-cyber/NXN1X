"""Regression fixtures for the two-producer draw trace comparison."""

import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import drawdiff as dd
else:
    import drawdiff as dd


WALL = "4209073e8f17b373"
WALL2 = "6486411c0692aef5"
CARPET = "2079ff245078dcc1"
FRAGMENT = "018a0754404a8265"


def draw(vs=WALL, count=354):
    return {
        "kind": "draw", "shaders": [dd.ZERO_HASH, vs, dd.ZERO_HASH, dd.ZERO_HASH, dd.ZERO_HASH, FRAGMENT],
        "draw": {"indexed": True, "indirect": False, "args_known": True, "count": count, "instances": 1,
                 "first_index": 0, "base_vertex": 0, "base_instance": 0, "first_vertex": None,
                 "index_bits": 16, "topology": 3, "restart": 0},
        "indices": {"first": [0, 1, 2], "min": 0, "max": 82, "read": count, "complete": True},
        "guest_shaders": {}, "attributes": {}, "streams": {}, "cbufs": {}, "textures": {}, "targets": {},
        "state": {}, "blends": {}, "viewports": {}, "scissors": {}, "queries": {}, "query_complete": True,
        "notes": [],
    }


def ubo(data, size=32, digest=None):
    head = struct.pack("<" + "I" * len(data), *data).hex()
    return {"head": head, "hash": digest or head[:16], "bound_size": size, "bytes": size,
            "complete": True, "source": "game"}


def indexed_material(i):
    row = draw()
    row["cbufs"]["5:10"] = ubo([i, 0, 0, 0, 0, 0, 0, 0], digest=f"{i:016x}")
    return row


def records(role, frames, start=100, requested=None, status="complete"):
    result = [{"kind": "header", "version": 1, "path": role, "title": "0400d4201c6ea000", "start": start,
               "count": len(frames) if requested is None else requested}]
    for i, rows in enumerate(frames, start):
        result.append({"kind": "frame", "frame": i})
        result.extend(dict(row, frame=i, seq=j) for j, row in enumerate(rows))
    if status:
        result.append({"kind": "end", "status": status, "draws": sum(len(rows) for rows in frames), "frames": len(frames)})
    return result


def as_text(events):
    return "".join(json.dumps(v) + "\n" for v in events)


def trace(events):
    return dd.Trace(io.StringIO(as_text(events)), events[0].get("path", "session"))


def compare(left, right, **kwargs):
    return dd.compare(trace(records("nvn", left)), trace(records("emu", right, start=950)), **kwargs)


class DrawDiffTests(unittest.TestCase):
    def test_old_vertex_range_on_both_wall_shaders(self):
        nvn, emu = [], []
        for vs, native in ((WALL, "ba1b1b7223c82f34"), (WALL2, "b92f6222e9ae32a0")):
            a = draw(vs)
            a["guest_shaders"] = {"1": native}
            a["streams"] = {"0": {"guest_size": 996, "bound_size": "whole", "stride": 12, "divisor": 0, "oob": False}}
            b = copy.deepcopy(a)
            b["streams"]["0"]["bound_size"] = 996
            b["guest_shaders"] = {}
            nvn.append(a)
            emu.append(b)
        result, report = compare([nvn], [emu], examples=1)
        self.assertEqual(result.findings["range"].draws, 2)
        for token in ("ba1b1b7223c82f34", "b92f6222e9ae32a0", "whole", "996", "nvn_eden_cmd_vertex_buffers"):
            self.assertIn(token, report)

    def test_carpet_query_words_and_emu_padding(self):
        nvn, emu = draw(CARPET, 1296), draw(CARPET, 1296)
        nvn["shaders"][5] = emu["shaders"][5] = "e740f0765b86c361"
        nvn["cbufs"]["5:10"] = ubo([1, 0, 0, 0, 0, 0, 0x3F800000, 0], 528, "3333333333333333")
        emu["cbufs"]["5:10"] = ubo([1, 0, 0, 0, 0, 0x21, 0xD41332D4, 0x4B], 768, "4444444444444444")
        nvn["queries"]["5:10:20"] = 0
        emu["queries"]["5:10:20"] = 33
        result, report = compare([[nvn]], [[emu]])
        for key in ("cb_bind", "cb_value", "query"):
            self.assertEqual(result.findings[key].draws, 1)
        for token in ("FS c10 (game slot 7)", "+0x14 0x00000000 / 0x00000021",
                      "+0x18 0x3f800000 / 0xd41332d4", "rounded to 256"):
            self.assertIn(token, report)

    def test_padding_does_not_prove_data_changes(self):
        a, b = indexed_material(1), indexed_material(1)
        b["cbufs"]["5:10"].update(bound_size=256, bytes=256, hash="ffffffffffffffff")
        result, _ = compare([[a]], [[b]])
        self.assertEqual(set(result.findings), {"cb_bind"})

    def test_close_floats_and_opaque_tail_are_separate(self):
        a, b = draw(), draw()
        a["cbufs"]["1:5"] = ubo([0x3F800000, 0, 0, 0, 0, 0, 0, 0], 128, "1111111111111111")
        b["cbufs"]["1:5"] = ubo([0x3F800001, 0, 0, 0, 0, 0, 0, 0], 128, "2222222222222222")
        a["cbufs"]["5:10"] = ubo([0] * 8, 96, "3333333333333333")
        b["cbufs"]["5:10"] = ubo([0] * 8, 96, "4444444444444444")
        result, report = compare([[a]], [[b]])
        self.assertEqual(set(result.findings), {"float", "cb_tail"})
        self.assertIn("first 32 B match", report)
        self.assertFalse(dd.close_word(0, 0x21))

    def test_repeated_key_insert_keeps_materials_aligned(self):
        a = [indexed_material(i) for i in (2, 3, 4, 8)]
        b = [indexed_material(i) for i in (2, 7, 3, 4, 8)]
        result, report = compare([a], [b])
        self.assertEqual(result.matched, 4)
        self.assertFalse(result.findings)
        self.assertIn("EMU only (1)", report)
        self.assertIn("first frame +0, draw 1", report)

    def test_large_duplicate_groups_and_long_insert_run(self):
        a = [indexed_material(i) for i in range(100)]
        b = a[:35] + [indexed_material(800 + i) for i in range(20)] + a[35:]
        pairs = list(dd.match_group(a, b))
        self.assertEqual(pairs, [(i, i if i < 35 else i + 20) for i in range(100)])
        repeated = [draw() for _ in range(100)]
        self.assertEqual(list(dd.match_group(repeated, repeated)), list(enumerate(range(100))))

    def test_camera_drift_preserves_material_anchors(self):
        a = [indexed_material(i) for i in range(100)]
        b = copy.deepcopy(a[:30] + [indexed_material(600 + i) for i in range(40)] + a[30:])
        for i, row in enumerate(a):
            row["cbufs"]["1:5"] = ubo([0x40000000 + i] * 8)
        for i, row in enumerate(b):
            row["cbufs"]["1:5"] = ubo([0x41000000 + i] * 8)
        self.assertEqual(list(dd.match_group(a, b)), [(i, i if i < 30 else i + 40) for i in range(100)])

    def test_query_unknown_is_not_report_absence(self):
        a, b = draw(), draw()
        a["query_complete"] = False
        b["queries"]["5:10:20"] = 9
        a["state"]["stencil_front_ref"] = None
        b["state"]["stencil_front_ref"] = 0
        result, report = compare([[a]], [[b]])
        self.assertEqual(set(result.findings), {"coverage"})
        self.assertIn("report observed only on EMU", report)
        a["query_complete"] = True
        result, _ = compare([[a]], [[b]])
        self.assertEqual(result.findings["query"].draws, 1)

    def test_missing_pipeline_keeps_known_shaders_and_arguments(self):
        a, b = draw(), draw()
        a["bindings_known"] = False
        a["shaders"][4] = "1111111111111111"
        b["shaders"][4] = "2222222222222222"
        a["draw"].update(base_vertex=5, first_index=None)
        a["indices"].update(complete=False, read=0)
        a["query_complete"] = False
        b["state"]["depth_test"] = 1
        b["queries"]["5:10:20"] = 33
        b["cbufs"]["5:10"] = ubo([10] * 8)
        b["streams"]["0"] = {"bound_size": 996}
        b["textures"]["5:0"] = {"format": 44}
        observed = list(dd.changes(a, b))
        self.assertEqual([(item.code, item.field) for item in observed],
                         [("stage", "GS"), ("args", "draw base_vertex"), ("coverage", "pipeline bindings")])
        result, report = compare([[a]], [[b]])
        self.assertEqual(result.matched, 1)
        self.assertIn("pipeline bindings and state unavailable on NVN", report)
        a["cbufs"]["1:0"] = ubo([1] * 8)
        self.assertEqual(dd.signature(a), {})
        b["bindings_known"] = False
        self.assertIn("NVN and EMU", list(dd.changes(a, b))[-1].detail)

    def test_unmatched_missing_pipeline_and_legacy_availability(self):
        a, b = draw(), draw()
        a["bindings_known"] = False
        a["shaders"] = [dd.ZERO_HASH] * 6
        result, report = compare([[a]], [[b]])
        self.assertEqual(result.matched, 0)
        self.assertIn("bindings unavailable on 1", report)
        a = draw()
        a["streams"]["0"] = {"bound_size": "whole"}
        b["streams"]["0"] = {"bound_size": 996}
        for flag in (True, None):
            if flag is True:
                b["bindings_known"] = True
            else:
                b.pop("bindings_known")
            result, _ = compare([[a]], [[b]])
            self.assertEqual(set(result.findings), {"range"})

    def test_state_textures_args_distinct_and_once_per_draw(self):
        a = draw()
        a["state"] = {"stencil_front_ref": 2, "stencil_back_ref": 2, "depth_write": 1}
        a["textures"] = {"5:0": {"handle": "0000000000000001", "width": 16, "sampler": 5}}
        b = copy.deepcopy(a)
        b["state"] = {"stencil_front_ref": 5, "stencil_back_ref": 5, "depth_write": 0}
        b["textures"]["5:0"].update(handle="0000000000000002", width=32)
        b["draw"]["base_vertex"] = -2
        result, _ = compare([[a]], [[b]])
        self.assertEqual(set(result.findings), {"stencil_ref", "state", "handle", "texture", "args"})
        self.assertEqual(result.findings["stencil_ref"].draws, 1)

    def test_bound_overrun_and_partial_viewport(self):
        a = draw()
        a["streams"]["0"] = {"guest_size": 20, "bound_size": 20, "stride": 12, "divisor": 0,
                             "oob": True, "bound_oob": None}
        a["viewports"]["0"] = [None, 0, 100, 50, 0, 1]
        b = copy.deepcopy(a)
        b["streams"]["0"]["bound_oob"] = True
        b["viewports"]["0"][0] = 0
        result, _ = compare([[a]], [[b]])
        self.assertEqual(set(result.findings), {"coverage", "oob"})
        self.assertEqual(result.findings["oob"].draws, 1)

    def test_inactive_depth_stencil_and_blend_fields_remain_in_raw_trace(self):
        a = draw()
        a["state"].update(depth_test=0, depth_func=2, depth_write=1, stencil_test=0,
                          stencil_front_ref=33, stencil_back_write_mask=0xFF)
        a["blends"]["0"] = dict(enable=0, write_mask=15, src_color=2, dst_color=4, color_op=0,
                                 src_alpha=1, dst_alpha=3, alpha_op=1)
        b = copy.deepcopy(a)
        b["state"].update(depth_func=None, depth_write=0, stencil_front_ref=0, stencil_back_write_mask=0)
        b["blends"]["0"].update(src_color=0, dst_color=1, color_op=1, src_alpha=4, dst_alpha=0, alpha_op=0)
        original = copy.deepcopy((a, b))
        self.assertEqual(list(dd.changes(a, b)), [])
        self.assertEqual((a, b), original)
        b["blends"]["0"]["write_mask"] = 7
        b["state"]["depth_clamp"] = 1
        a["state"]["depth_clamp"] = 0
        self.assertEqual({change.field for change in dd.changes(a, b)}, {"blend 0 write_mask", "state depth_clamp"})

    def test_unknown_or_active_state_keeps_comparing_dependencies(self):
        a = draw()
        a["state"].update(depth_test=0, depth_write=1, stencil_test=0, stencil_front_ref=48)
        a["blends"]["0"] = dict(enable=0, src_color=2)
        for flag in (None, 1):
            b = copy.deepcopy(a)
            b["state"].update(depth_test=flag, depth_write=0, stencil_test=flag, stencil_front_ref=0)
            b["blends"]["0"].update(enable=flag, src_color=1)
            changed = {item.field for item in dd.changes(a, b)}
            self.assertTrue({"state depth_test", "state depth_write", "state stencil_test", "state stencil_front_ref",
                             "blend 0 enable", "blend 0 src_color"} <= changed)

    def test_unindexed_viewports_keep_slot_zero_and_stream_bounds(self):
        a = draw()
        a["state"]["viewport_indexed"] = 0
        a["viewports"] = {"0": [0, 0, 100, 50, 0, 1], "2": [0, 0, 100, 50, 0, 1]}
        a["scissors"] = {"0": [0, 0, 100, 50], "1": [0, 0, 100, 50]}
        a["streams"]["0"] = {"bound_size": "whole"}
        b = copy.deepcopy(a)
        b["streams"]["0"]["bound_size"] = 996
        b["viewports"]["0"][3] = 80
        b["viewports"]["2"][3] = 80
        b["scissors"].pop("1")
        changed = {item.field for item in dd.changes(a, b)}
        self.assertEqual(changed, {"viewports 0 height", "stream 0 bound_size"})
        for flag in (1, None):
            b["state"]["viewport_indexed"] = flag
            changed = {item.field for item in dd.changes(a, b)}
            self.assertTrue({"viewports 2 height", "scissors 1"} <= changed)

    def test_index_only_arguments_on_nonindexed_draws(self):
        a = draw()
        a["draw"].update(indexed=False, first_vertex=20)
        b = copy.deepcopy(a)
        b["draw"].update(index_bits=None, restart=1, first_index=100, first_vertex=21)
        self.assertEqual({item.field for item in dd.changes(a, b)}, {"draw first_vertex"})
        b["draw"]["indexed"] = True
        self.assertTrue({"draw first_index", "draw index_bits", "draw restart"} <=
                        {item.field for item in dd.changes(a, b)})

    def test_no_cross_frame_or_unknown_indirect_pairs(self):
        unknown = draw()
        unknown["draw"].update(indirect=True, args_known=False, count=None)
        result, report = compare([[draw(), unknown], []], [[unknown], [draw()]])
        self.assertEqual(result.matched, 0)
        self.assertIn("Low scene overlap", report)
        self.assertIn("arguments unavailable", report)
        self.assertIn("NVN only (2)", report)
        self.assertIn("EMU only (2)", report)

    def test_empty_frame_and_missing_footer(self):
        a = trace(records("nvn", [[], [draw()]], status=None))
        b = trace(records("emu", [[], [draw()]], start=500))
        result, report = dd.compare(b, a)
        self.assertEqual((result.frames, result.matched), (2, 1))
        self.assertTrue(a.partial)
        self.assertIn("missing end record", report)

    def test_truncated_final_line_retains_verified_draws(self):
        a = dd.Trace(io.StringIO(as_text(records("nvn", [[draw()]], status=None)) + '{"ki'), "cut file")
        result, report = dd.compare(a, trace(records("emu", [[draw()]])))
        self.assertEqual(result.matched, 1)
        self.assertTrue(a.partial)
        self.assertIn("last JSON record is truncated", report)

    def test_rejects_frame_and_footer_corruption(self):
        for key in ("seq", "frame", "draws"):
            a = records("nvn", [[draw()]])
            a[-1 if key == "draws" else 2][key] = 1000
            with self.subTest(key=key), self.assertRaises(dd.TraceError):
                dd.compare(trace(a), trace(records("emu", [[draw()]])))

    def test_cli_writes_utf8_and_preserves_invalid_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            a, b, out = [folder / f for f in ("nvn.jsonl", "emu.jsonl", "report.md")]
            a.write_text(as_text(records("nvn", [[draw()]])), encoding="utf-8")
            b.write_text(as_text(records("emu", [[draw()]])), encoding="utf-8")
            self.assertEqual(dd.main([str(a), str(b), "-o", str(out)]), 0)
            self.assertIn("Matched **1**", out.read_text(encoding="utf-8"))
            b.write_text(as_text(records("emu", [[draw()]], requested=5, status="ended_early")), encoding="utf-8")
            self.assertEqual(dd.main([str(a), str(b), "-o", str(out)]), 1)
            self.assertIn("captured 1 of 5", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
