"""Tests of the dlssmap analyzer against synthetic recordings with known answers (tools/dlssmap_fixtures/synth.py)."""

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "dlssmap_fixtures"))

import dlssmap  # noqa: E402
import synth  # noqa: E402


class Recorded(unittest.TestCase):
    """Builds each variant once per run."""

    _cache = {}
    _tmp = None

    @classmethod
    def setUpClass(cls):
        if Recorded._tmp is None:
            Recorded._tmp = tempfile.TemporaryDirectory(prefix="dlssmap_test_")

    def profile(self, **options):
        key = json.dumps(options, sort_keys=True)
        if key not in Recorded._cache:
            folder = Path(Recorded._tmp.name) / ("case_%d" % len(Recorded._cache))
            synth.make(folder, **options)
            session = dlssmap.load_session(folder)
            Recorded._cache[key] = (dlssmap._plain(dlssmap.analyze(session)), folder)
        return Recorded._cache[key][0]

    def folder(self, **options):
        self.profile(**options)
        return Recorded._cache[json.dumps(options, sort_keys=True)][1]


class FullGame(Recorded):
    def test_clean_recording_has_no_notes(self):
        integrity = self.profile()["integrity"]
        self.assertTrue(integrity["clean"])
        self.assertEqual(integrity["notes"], [])
        self.assertEqual(integrity["frames"], 56)
        self.assertEqual(integrity["detail_frames"], 14)

    def test_scene_pass_is_the_depth_pass_with_most_draws(self):
        scene = self.profile()["findings"]["scene"]
        self.assertEqual(scene["status"], "validated")
        self.assertEqual(scene["size"], [1280, 720])
        self.assertEqual(scene["color_image"], synth.SCENE)
        self.assertEqual(scene["depth_image"], synth.DEPTH)

    def test_projection_and_view_are_found_where_they_were_put(self):
        camera = self.profile()["findings"]["camera"]
        self.assertEqual(camera["status"], "validated")
        self.assertEqual((camera["projection"]["cbuf"], camera["projection"]["offset"], camera["projection"]["layout"]), (3, 64, "row"))
        self.assertEqual((camera["view"]["cbuf"], camera["view"]["offset"], camera["view"]["layout"]), (3, 0, "row"))
        self.assertEqual(camera["projection"]["shader_use"], "reaches_position")

    def test_model_matrix_is_not_taken_for_the_view(self):
        self.assertEqual(self.profile()["findings"]["camera"]["view"]["cbuf"], 3)

    def test_jitter_sequence_and_period(self):
        jitter = self.profile()["findings"]["jitter"]
        self.assertEqual((jitter["status"], jitter["kind"], jitter["period"]), ("validated", "projection_jitter", 8))
        self.assertLessEqual(jitter["max_pixels"], 0.5)
        self.assertEqual(len(jitter["sequence_ndc"]), 8)

    def test_previous_view_matrix_location(self):
        previous = self.profile()["findings"]["previous"]
        self.assertEqual(previous["status"], "validated")
        self.assertEqual(previous["current"], {"cbuf": 3, "offset": 0})
        self.assertEqual(previous["previous"], {"stage": 0, "cbuf": 3, "offset": 128})

    def test_reversed_depth_from_three_agreeing_signs(self):
        depth = self.profile()["findings"]["depth"]
        self.assertEqual((depth["status"], depth["convention"], depth["format"]), ("validated", "reversed", "D32_SFLOAT"))

    def test_dense_motion_target(self):
        motion = self.profile()["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"], motion["image"]), ("validated", "native_dense", synth.MOTION))

    def test_temporal_pass_reads_its_own_earlier_output(self):
        temporal = self.profile()["findings"]["temporal"]
        self.assertEqual((temporal["status"], temporal["fs"]), ("validated", synth.FS_TAA))
        self.assertIn(synth.SCENE, temporal["inputs_this_frame"])

    def test_upscale_step_sizes(self):
        step = self.profile()["findings"]["upscale"]["steps"][0]
        self.assertEqual((step["fs"], step["from"], step["to"]), (synth.FS_UP, [1280, 720], [1920, 1080]))

    def test_hud_is_a_separate_pass_and_the_tonemap_is_named(self):
        findings = self.profile()["findings"]
        self.assertEqual((findings["hud"]["status"], findings["hud"]["kind"]), ("validated", "separate_pass"))
        self.assertEqual(findings["colour"]["tonemap"]["fs"], synth.FS_TONE)
        self.assertTrue(findings["colour"]["scene_is_hdr"])

    def test_cards_are_ready(self):
        profile = self.profile()
        self.assertEqual(profile["cards"]["sr_dlaa"]["readiness"], "ready_for_implementation")
        self.assertEqual(profile["cards"]["fg"]["readiness"], "ready_for_implementation")
        self.assertFalse(profile["no_verified_insertion"])
        self.assertEqual([item["status"] for item in profile["insertion_candidates"]], ["validated", "validated"])


class CounterExamples(Recorded):
    def test_no_jitter_blocks_super_resolution(self):
        profile = self.profile(jitter="none")
        self.assertEqual(profile["findings"]["jitter"]["kind"], "absent_in_observed_path")
        self.assertEqual(profile["cards"]["sr_dlaa"]["readiness"], "blocked")
        self.assertIn("sub-pixel jitter (absent_in_observed_path)", profile["cards"]["sr_dlaa"]["missing"])

    def test_constant_projection_offset_is_not_a_jitter(self):
        jitter = self.profile(jitter="constant")["findings"]["jitter"]
        self.assertEqual((jitter["status"], jitter["kind"]), ("candidate", "constant_offset"))

    def test_static_camera_only_stays_ambiguous(self):
        profile = self.profile(guided=False, auto_sets=2)
        findings = profile["findings"]
        self.assertEqual(findings["camera"]["view"]["status"], "candidate")
        self.assertIn("ambiguous_static", findings["camera"]["view"]["why"])
        self.assertEqual(findings["previous"].get("why"), "ambiguous_static")
        self.assertEqual(findings["motion"]["kind"], "unverified")
        self.assertNotEqual(profile["cards"]["sr_dlaa"]["readiness"], "ready_for_implementation")
        self.assertNotEqual(profile["cards"]["fg"]["readiness"], "ready_for_implementation")

    def test_two_channel_normals_are_not_motion(self):
        motion = self.profile(motion="normals")["findings"]["motion"]
        self.assertNotIn(motion["kind"], ("native_dense", "native_split", "native_camera_only", "native_object_only"))
        self.assertEqual(motion["candidates"][0]["kind"], "rejected")

    def test_normals_with_a_temporal_pass_point_to_shader_computed_motion(self):
        motion = self.profile(motion="normals")["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"]), ("candidate", "shader_computed"))

    def test_no_motion_and_no_temporal_pass_is_absent(self):
        motion = self.profile(motion="none", taa="none")["findings"]["motion"]
        self.assertEqual(motion["kind"], "absent_in_observed_path")

    def test_camera_only_motion_is_not_dense(self):
        profile = self.profile(motion="camera_only")
        self.assertEqual(profile["findings"]["motion"]["kind"], "native_camera_only")
        self.assertEqual(profile["cards"]["fg"]["readiness"], "blocked")

    def test_object_only_and_split_motion(self):
        self.assertEqual(self.profile(motion="object_only")["findings"]["motion"]["kind"], "native_object_only")
        self.assertEqual(self.profile(motion="split")["findings"]["motion"]["kind"], "native_split")

    def test_motion_packed_in_a_ten_bit_target_read_by_the_temporal_pass(self):
        motion = self.profile(motion="packed")["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"], motion["image"]), ("validated", "native_dense", synth.MOTION))
        self.assertEqual((motion["format"], motion["candidates"][0]["units"]), ("A2B10G10R10_UNORM", "magnitude_only"))

    def test_motion_is_judged_on_the_version_the_temporal_pass_reads(self):
        motion = self.profile(motion_rewrites="both")["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"]), ("validated", "native_dense"))

    def test_motion_stays_unverified_without_a_sample_of_the_version_read(self):
        motion = self.profile(motion_rewrites="early_only")["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"]), ("candidate", "unverified"))

    def test_object_segment_with_a_moving_camera_does_not_prove_object_motion(self):
        profile = self.profile(object_camera_moved=True)
        self.assertEqual(profile["findings"]["motion"]["kind"], "native_camera_only")
        self.assertIn("dense motion vectors (native_camera_only)", profile["cards"]["fg"]["missing"])

    def test_ten_bit_packed_texels_are_decoded_in_both_channel_orders(self):
        word = struct.pack("<I", 1023 | 0 << 10 | 341 << 20 | 2 << 30)
        self.assertEqual(dlssmap.decode_texels(64, 4, word), [(1.0, 0.0, 341 / 1023.0, 2 / 3.0)])
        self.assertEqual(dlssmap.decode_texels(58, 4, word), [(341 / 1023.0, 0.0, 1.0, 2 / 3.0)])

    def test_hud_mixed_into_the_last_pass_is_a_recommendation_for_frame_generation(self):
        profile = self.profile(hud="mixed")
        self.assertEqual(profile["findings"]["hud"]["kind"], "mixed_in_pass")
        self.assertEqual(profile["cards"]["fg"]["recommended"], ["an image without the HUD"])
        self.assertEqual((profile["cards"]["fg"]["readiness"], profile["cards"]["fg"]["missing"]), ("ready_for_implementation", []))

    def test_square_two_channel_map_is_not_a_picture_of_the_screen(self):
        motion = self.profile(motion="none", taa="none", wind_map=True)["findings"]["motion"]
        self.assertEqual((motion["kind"], motion["candidates"][0]["kind"]), ("absent_in_observed_path", "rejected"))
        self.assertIn("not the scene's shape", motion["candidates"][0]["why"])

    def test_motion_target_made_anew_by_a_dynamic_resolution_stays_one_candidate(self):
        motion = self.profile(motion_remade=True)["findings"]["motion"]
        self.assertEqual((motion["status"], motion["kind"]), ("validated", "native_dense"))
        self.assertEqual(motion["candidates"][0]["images"], [synth.MOTION, synth.MOTION_AGAIN])

    def test_hud_drawn_before_the_final_full_screen_pass_is_found(self):
        findings = self.profile(hud="before_scale")["findings"]
        hud = findings["hud"]
        self.assertEqual((hud["status"], hud["kind"], hud["image"]), ("validated", "separate_pass", synth.BEFORE_SCALE))
        self.assertEqual((hud["hudless_pass"], hud["hud_passes"], hud["final_passes"]), (3, [5, 7], [8]))
        self.assertEqual(findings["colour"]["tonemap"]["fs"], synth.FS_TONE)

    def test_enlarging_pass_off_the_way_to_the_screen_is_no_insertion_point(self):
        profile = self.profile(side_upscale=True)
        self.assertEqual([step["fs"] for step in profile["findings"]["upscale"]["steps"]], [synth.FS_UP])
        self.assertNotIn(synth.FS_SIDE, [item["fs"] for item in profile["insertion_candidates"]])

    def test_full_screen_pass_fed_by_one_texel_is_no_upscale(self):
        upscale = self.profile(exposure_apply=True)["findings"]["upscale"]
        self.assertNotIn(synth.FS_EXPOSE, [step["fs"] for step in upscale["steps"]])

    def test_no_hud_is_reported_as_seen_not_as_a_boundary(self):
        hud = self.profile(hud="none")["findings"]["hud"]
        self.assertEqual((hud["status"], hud["kind"]), ("observed", "no_hud_seen"))

    def test_history_kept_by_a_copy_is_still_a_temporal_pass(self):
        temporal = self.profile(taa="copy")["findings"]["temporal"]
        self.assertEqual((temporal["status"], temporal["fs"]), ("validated", synth.FS_TAA))

    def test_no_temporal_and_no_upscale_leaves_no_insertion_point(self):
        profile = self.profile(taa="none", upscale=False, out_size=(1280, 720))
        self.assertTrue(profile["no_verified_insertion"])
        self.assertEqual(profile["cards"]["sr_dlaa"]["readiness"], "blocked")

    def test_tonemap_that_also_enlarges_is_an_upscale_step(self):
        step = self.profile(taa="none", upscale=False)["findings"]["upscale"]["steps"][0]
        self.assertEqual((step["fs"], step["to"]), (synth.FS_TONE, [1920, 1080]))

    def test_standard_depth_and_column_major(self):
        findings = self.profile(reversed_z=False, layout="column")["findings"]
        self.assertEqual(findings["depth"]["convention"], "standard")
        self.assertEqual(findings["camera"]["projection"]["layout"], "column")
        self.assertEqual(findings["camera"]["view"]["layout"], "column")
        self.assertEqual(findings["jitter"]["period"], 8)

    def test_uniforms_read_from_guest_memory_cap_the_camera(self):
        camera = self.profile(ubo_src="pool")["findings"]["camera"]
        self.assertEqual(camera["status"], "candidate")
        self.assertEqual(camera["projection"]["status"], "candidate")

    def test_matrix_words_the_shader_does_not_use_for_position_are_lowered(self):
        camera = self.profile(ir="unrelated")["findings"]["camera"]
        self.assertEqual(camera["projection"]["shader_use"], "not_read_for_position")
        self.assertEqual(camera["status"], "candidate")

    def test_missing_shader_listing_is_said(self):
        camera = self.profile(ir="none")["findings"]["camera"]
        self.assertEqual(camera["projection"]["shader_use"], "no_listing")
        self.assertEqual(camera["status"], "validated")

    def test_native_dlss_call_names_its_inputs(self):
        profile = self.profile(native_dlss=True, taa="none", upscale=False)
        native = profile["findings"]["native_dlss"]
        self.assertEqual(native["status"], "observed")
        self.assertEqual(native["inputs"]["motion"]["image"], synth.MOTION)
        self.assertEqual(native["jitter_period"], 8)
        self.assertEqual(profile["cards"]["sr_dlaa"]["readiness"], "ready_for_implementation")
        self.assertFalse(profile["no_verified_insertion"])

    def test_dynamic_resolution_is_seen_in_the_track(self):
        resolution = self.profile(drs=True)["findings"]["resolution"]
        self.assertEqual(resolution["kind"], "dynamic_target_size")
        self.assertEqual({tuple(item["size"]) for item in resolution["scene_sizes"]}, {(1280, 720), (1600, 900)})

    def test_images_sharing_memory_are_listed(self):
        aliases = self.profile(alias=True)["findings"]["aliases"]
        self.assertEqual(aliases["pairs"], 1)
        self.assertEqual(aliases["on_render_targets"], [[synth.SCENE, synth.ALIAS]])


class DamagedRecordings(Recorded):
    def assert_nothing_validated(self, profile):
        self.assertFalse(profile["integrity"]["clean"])
        for name, finding in profile["findings"].items():
            self.assertNotEqual(finding["status"], "validated", name)
        self.assertEqual(profile["cards"]["sr_dlaa"]["readiness"], "unverified")
        self.assertEqual(profile["cards"]["fg"]["readiness"], "unverified")

    def test_run_that_stopped_inside_a_set(self):
        profile = self.profile(truncate=True)
        self.assert_nothing_validated(profile)
        self.assertTrue(any("cut short" in note for note in profile["integrity"]["notes"]))
        self.assertTrue(any("no end record" in note for note in profile["integrity"]["notes"]))

    def test_dropped_records(self):
        profile = self.profile(dropped=3)
        self.assert_nothing_validated(profile)
        self.assertIn("dropped_records = 3", profile["integrity"]["notes"])

    def test_broken_line_in_the_middle(self):
        profile = self.profile(bad_line=True)
        self.assert_nothing_validated(profile)
        self.assertTrue(any("unreadable" in note for note in profile["integrity"]["notes"]))

    def test_frame_without_end_mark_is_left_out(self):
        profile = self.profile(unfinished_frame=True)
        self.assertEqual(profile["integrity"]["incomplete_frames"], 1)
        self.assertEqual(profile["integrity"]["frames"], 56)

    def test_short_blob_file(self):
        folder = self.folder(jitter="none", hud="none")
        copy = Path(Recorded._tmp.name) / "short_blobs"
        copy.mkdir()
        for name in ("dlssmap.jsonl", "samples.bin"):
            (copy / name).write_bytes((folder / name).read_bytes())
        (copy / "blobs.bin").write_bytes((folder / "blobs.bin").read_bytes()[:100])
        profile = dlssmap._plain(dlssmap.analyze(dlssmap.load_session(copy)))
        self.assertFalse(profile["integrity"]["clean"])
        self.assertTrue(any("blobs.bin is shorter" in note for note in profile["integrity"]["notes"]))

    def test_missing_folder_is_an_error_not_a_report(self):
        self.assertEqual(dlssmap.main([str(Path(Recorded._tmp.name) / "nowhere")]), 2)

    def test_record_without_its_fields_is_counted(self):
        self.assertIsNone(dlssmap.record_problem({"k": "w", "f": 1, "q": 2, "i": 3, "v": 4, "up": 0}))
        self.assertIn("lacks v", dlssmap.record_problem({"k": "w", "f": 1, "q": 2, "i": 3, "up": 0}))
        self.assertIn("lacks load", dlssmap.record_problem({"k": "ev", "op": "pass", "f": 1, "q": 2, "w": 4, "h": 4, "att": [{"slot": 0, "i": 1, "v": 1, "fmt": 37, "w": 4, "h": 4}]}))
        self.assertIn("unknown kind", dlssmap.record_problem({"k": "later"}))


class CombinedCamera(unittest.TestCase):
    """Synthetic native draws with a known VP and two different sample rates."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = s = dlssmap.Session(folder.name)
        s.manifest = {"module": "sw2"}
        self.listing = s.dir / "nvn2_ir_ab12.txt"
        lines = []
        for i in range(16):
            lines.append("[%06x] %%%d = GetCbufF32 #3, #%d (uses: 1)" % (2*i, i+1, 16+4*i))
            lines.append("[%06x] SetAttribute PositionX, %%%d, #0" % (2*i+1, i+1))
        self.listing.write_text("\n".join(lines), encoding="utf-8")
        samples = [(0, -1/6), (-1/4, 1/6), (1/4, -7/18), (-3/8, -1/18)]
        s.blobs = bytearray()
        for n in range(8):
            jx, jy = samples[n % 2]
            ex, ey = samples[n % 4]
            # Render at 75% of the output resolution. Rotate about the Y axis.
            x, y = (jx + .75*ex)/480, -(jy - .75*ey)/270
            c, t = math.cos(n/10), math.sin(n/10)
            matrix = (c+x*t, y*t, -.01*t, t, 0, 16/9, 0, 0,
                      -t+x*c, y*c, -.01*c, c, 2+3*x, 3*y, .97, 3)
            offset = len(s.blobs)
            s.blobs.extend(bytes(16) + struct.pack("<16f", *matrix))
            draws = [{"vs": "ab12", "dt": 1, "vp": [0, 540, 960, -540],
                      "_binds": [{"st": 0, "c": 3, "a": address, "bo": offset, "bn": 80, "src": "pool"}]}
                     for address in ("1000", "2000")]
            targets = [{"slot": 8, "i": 7}, {"slot": 2, "i": 8}]
            call = {"op": "dlss", "q": 13, "depth": {"i": 7}, "motion": {"i": 8},
                    "in": [960, 540], "out": [1280, 720], "jitter": [jx, jy]}
            s.frames[n] = {"f": n, "mark": {}, "lines": [call],
                           "passes": [{"ev": {"q": 1, "att": targets}, "end": True, "draws": draws}]}
            s.phase[n] = dlssmap.ROTATE

    def result(self, clean=True):
        return dlssmap.find_combined_camera(self.session, self.session.dir, clean)

    def test_factored_camera_and_two_scaled_cycles(self):
        result = self.result()
        camera, jitter = result["camera"], result["jitter"]
        self.assertEqual((camera["status"], camera["view"]["offset"]), ("validated", 16))
        self.assertAlmostEqual(camera["view"]["matrix"][3][0], 2, places=5)
        self.assertAlmostEqual(camera["projection"]["b"], 1, places=5)
        self.assertEqual((jitter["status"], jitter["native_period"], jitter["additional_period"]), ("validated", 2, 4))

    def test_no_independent_address(self):
        for frame in self.session.frames.values():
            frame["passes"][0]["draws"][1]["_binds"][0]["a"] = "1000"
        self.assertFalse(self.result())

    def test_requires_paired_motion_and_shader_use(self):
        for frame in self.session.frames.values():
            frame["lines"][0]["motion"]["i"] = 9
        self.assertFalse(self.result())
        for frame in self.session.frames.values():
            frame["lines"][0]["motion"]["i"] = 8
        self.listing.write_text("", encoding="utf-8")
        self.assertFalse(self.result())

    def test_conflicting_camera(self):
        self.session.frames[0]["passes"][0]["draws"][1]["_binds"][0]["bo"] = 80
        camera = self.result()["camera"]
        self.assertEqual((camera["status"], camera["rejected"]), ("candidate", {"conflict": 1}))

    def test_mismatched_jitter_and_missing_frame(self):
        self.session.frames[2]["lines"][0]["jitter"][0] += .01
        result = self.result()
        self.assertEqual(result["camera"]["rejected"], {"unmatched": 1})
        self.assertEqual(result["jitter"]["status"], "candidate")
        del self.session.frames[2]
        self.assertIsNone(self.result()["jitter"]["additional_period"])

    def test_dirty_or_static_data_never_validates_camera(self):
        self.assertEqual(self.result(clean=False)["camera"]["status"], "candidate")
        self.session.phase.clear()
        self.assertEqual(self.result()["camera"]["status"], "candidate")

    def test_invalid_matrix_and_zero_extent(self):
        self.assertIsNone(dlssmap._decode_clip([float("nan")]*16, 960, 540))
        self.assertIsNone(dlssmap._clip_samples((0, 0), (0, 0), (960, 540), (0, 720)))


class Pieces(unittest.TestCase):
    def test_texel_decoding(self):
        self.assertEqual(dlssmap.decode_texels(83, 4, struct.pack("<2e", 0.5, -0.25)), [(0.5, -0.25)])
        self.assertEqual(dlssmap.decode_texels(126, 4, struct.pack("<f", 0.75)), [(0.75,)])
        self.assertEqual(dlssmap.decode_texels(129, 4, struct.pack("<I", 0xAB000000 | 0xFFFFFF)), [(1.0,)])
        self.assertEqual(dlssmap.decode_texels(17, 2, struct.pack("<2b", -128, 127)), [(-1.0, 1.0)])
        self.assertIsNone(dlssmap.decode_texels(122, 4, bytes(4)))
        self.assertIsNone(dlssmap.decode_texels(83, 4, bytes(6)))

    def test_shader_listing_as_the_recompiler_writes_it(self):
        text = "\n".join([
            "host key 4209073e8f17b373 eden hash 1f2e workgroup 0 0 0 shared 0 local 0", "Block $0",
            "[0000a0] %7     = GetCbufF32 #4, #20 (uses: 1)", "[0000a4] %66    = GetAttribute Generic0X (uses: 2)", "[0000a8] %67    = GetCbufU32x2 #6, %66 (uses: 1)",
            "[0000ac] %70    = FPMul32 %7, %66 (uses: 1)", "[0000b0] %71    = Phi [ %70, {Block $0} ], [ #65536, {Block $1} ] (uses: 2)",
            "[0000b4]          SetAttribute PositionX, %71, #0", "[0000b8]          SetAttribute Generic4X, %67, %70",
            "[0000bc] %493   = ImageSampleImplicitLod <null>, %70, #0, <null> (uses: 1)", "[0000c0] %494   = GetCbufF32 #5, #8 (uses: 1)",
            "[0000c4]          SetFragColor #0, #0, %494"])
        ir = dlssmap.parse_ir(text)
        self.assertEqual(ir["cbuf_reads"], {(4, 20), (5, 8)})
        self.assertEqual(ir["dynamic_cbuf"], {6})
        self.assertEqual(ir["position_words"], {(4, 20)})
        self.assertEqual(ir["color_words"], {(5, 8)})
        self.assertEqual(ir["samples"], 1)

    def test_projection_is_not_found_in_noise_or_in_an_orthographic_matrix(self):
        ortho = struct.pack("<16f", 0.002, 0, 0, 0, 0, 0.003, 0, 0, 0, 0, -0.01, 0, 0, 0, 0, 1)
        self.assertEqual(dlssmap.find_projections(ortho + bytes(64)), [])
        self.assertEqual(dlssmap.find_projections(struct.pack("<32f", *[0.001 * i for i in range(32)])), [])

    def test_scaled_matrix_is_not_a_rotation(self):
        scaled = struct.pack("<16f", 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1)
        self.assertEqual(dlssmap.find_rotations(scaled), [])

    def test_report_is_written(self):
        with tempfile.TemporaryDirectory(prefix="dlssmap_report_") as folder:
            synth.make(folder)
            self.assertEqual(dlssmap.main([folder]), 0)
            report = (Path(folder) / "report.md").read_text(encoding="utf-8")
            profile = json.loads((Path(folder) / "profile.json").read_text(encoding="utf-8"))
        self.assertIn("구현 착수 가능", report)
        self.assertEqual(profile["schema"], 2)
        self.assertEqual(profile["session"]["module"], "sw2")


if __name__ == "__main__":
    unittest.main()
