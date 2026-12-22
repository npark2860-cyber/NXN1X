"""Synthetic dlssmap recordings for tools/test_dlssmap.py.

Each one is a made-up game frame written in the recorder's schema 2 (docs/DLSSMAP.md), with one property
switched so the analyzer's rules can be checked against known answers, including the cases that look like
a DLSS input and are not.
"""

import hashlib
import json
import math
import struct
from pathlib import Path

VS_SCENE, FS_SCENE = "00000000000a0001", "00000000000b0001"
VS_QUAD, FS_TAA, FS_UP, FS_TONE, FS_HUD = "00000000000a0002", "00000000000b0002", "00000000000b0003", "00000000000b0004", "00000000000b0005"
FS_WIND, FS_FINAL, FS_MAP, FS_SIDE_SOURCE, FS_SIDE = "00000000000b0006", "00000000000b0007", "00000000000b0008", "00000000000b0009", "00000000000b000a"
FS_METER, FS_EXPOSE = "00000000000b000b", "00000000000b000c"
RGBA16F, RG16F, RGBA8, D32F, RGB10A2, RG8 = 97, 83, 37, 126, 64, 16
SCENE, DEPTH, MOTION, HIST_A, HIST_B, UPSCALED, SCREEN, ALIAS = 1, 2, 3, 4, 5, 6, 7, 8
WIND, MOTION_AGAIN, BEFORE_SCALE, MINIMAP, SIDE_SMALL, SIDE_LARGE, EXPOSURE, EXPOSED = 9, 10, 11, 12, 13, 14, 15, 16
GRID = (16, 9)
STILL_DETAIL = (0, 1, 2, 16, 17)
MOVE_DETAIL = (1, 2, 3)
AUTO_DETAIL = (1, 2)
HALTON8 = [(0.5, 1 / 3), (0.25, 2 / 3), (0.75, 1 / 9), (0.125, 4 / 9), (0.625, 7 / 9), (0.375, 2 / 9), (0.875, 5 / 9), (0.0625, 8 / 9)]

DEFAULTS = {
    "size": (1280, 720), "out_size": (1920, 1080), "jitter": "halton8", "motion": "dense", "taa": "pingpong", "upscale": True, "hud": "separate",
    "reversed_z": True, "layout": "row", "guided": True, "auto_sets": 0, "native_dlss": False, "drs": False, "alias": False, "ubo_src": "ring",
    "ir": "position", "truncate": False, "dropped": 0, "bad_line": False, "unfinished_frame": False, "module": "sw2",
    "motion_rewrites": False, "object_camera_moved": False, "wind_map": False, "motion_remade": False, "side_upscale": False, "exposure_apply": False,
}


def _hash(data):
    return hashlib.blake2b(bytes(data), digest_size=8).hexdigest()


def packed_motion(x, y, signs):
    """A 10:10:10:2 word as a game packs a motion vector into it: the square root of each magnitude, the two sign bits in alpha."""
    return (round(math.sqrt(abs(x)) * 1023) | round(math.sqrt(abs(y)) * 1023) << 10 | signs << 30,)


def _mat_bytes(rows, layout):
    flat = [value for row in rows for value in row]
    if layout == "column":
        flat = [rows[c][r] for r in range(4) for c in range(4)]
    return struct.pack("<16f", *flat)


def view_matrix(angle, shift, layout):
    c, s = math.cos(angle), math.sin(angle)
    return _mat_bytes([[c, 0.0, s, 1.5 + shift], [0.0, 1.0, 0.0, -2.0], [-s, 0.0, c, 4.0 + shift], [0.0, 0.0, 0.0, 1.0]], layout)


def projection_matrix(size, jitter, reversed_z, layout):
    aspect = size[0] / size[1]
    sy = 1.0 / math.tan(math.radians(30.0))
    near, far = 0.1, 1000.0
    a, b = (0.0, near) if reversed_z else (-(far + near) / (far - near), -2.0 * far * near / (far - near))
    return _mat_bytes([[sy / aspect, 0.0, jitter[0], 0.0], [0.0, sy, jitter[1], 0.0], [0.0, 0.0, a, b], [0.0, 0.0, -1.0, 0.0]], layout)


class Synth:
    def __init__(self, folder, **options):
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise ValueError("unknown options: %s" % sorted(unknown))
        self.o = dict(DEFAULTS, **options)
        self.dir = Path(folder)
        self.lines = []
        self.blobs = bytearray()
        self.samples = bytearray()
        self.blob_at = {}
        self.ver = {}
        self.res = {}
        self.frame = 1000
        self.q = 0
        self.set = 0
        self.scene_size = self.o["size"]
        self.counts = {"capture": 0, "detail": 0, "track": 0, "samples": 0}
        self.prev_view = view_matrix(0.0, 0.0, self.o["layout"])
        self.history = [HIST_A, HIST_B]
        self.bt_id = 0
        self.index = 0
        self.motion_image = MOTION

    # ---- records
    def put(self, record):
        self.lines.append(json.dumps(record, separators=(",", ":")))

    def event(self, op, **fields):
        self.put(dict({"k": "ev", "op": op, "f": self.frame, "q": self.q, "sub": self.frame * 2, "part": 0, "pn": 0}, **fields))

    def texref(self, image):
        res = self.res[image]
        return {"pool": res["pool"], "off": res["off"], "w": res["w"], "h": res["h"], "nfmt": 1, "serial": 0, "i": image, "v": self.ver.get(image, 0)}

    def write(self, image, upload=0):
        self.ver[image] = self.ver.get(image, 0) + 1
        self.put({"k": "w", "f": self.frame, "q": self.q, "i": image, "v": self.ver[image], "up": upload, "part": 0})

    def blob(self, data):
        key = bytes(data)
        if key not in self.blob_at:
            self.blob_at[key] = len(self.blobs)
            self.blobs += key
        return {"bo": self.blob_at[key], "bn": len(key), "bh": _hash(key)}

    def uniform(self, stage, cbuf, data, src=None):
        record = {"k": "b", "q": self.q, "di": 0, "st": stage, "c": cbuf, "e": 0, "n": len(data), "a": "8000%04x" % cbuf, "src": src or self.o["ubo_src"]}
        record.update(self.blob(data))
        self.put(record)

    def textures(self, images):
        self.bt_id += 1
        entries = []
        for slot, image in enumerate(images):
            res = self.res[image]
            entries.append({"t": "t", "st": 1, "c": slot, "x": 0, "e": slot, "el": 0, "tid": 100 + image, "sid": 1, "wr": 0, "dim": 1, "w": res["w"], "h": res["h"],
                            "nfmt": 1, "serial": 0, "i": image, "v": self.ver.get(image, 0), "twin_valid": 0, "view": [0, 1, 0, 1, res["fmt"]]})
        self.put({"k": "bt", "q": self.q, "di": 0, "id": self.bt_id, "l": entries})

    def sample(self, image, texels, code, at="att", slot=0):
        res = self.res[image]
        data = b"".join(struct.pack("<" + code, *texel) for texel in texels)
        self.put({"k": "s", "f": self.frame, "q": self.q, "at": at, "slot": slot, "i": image, "v": self.ver.get(image, 0), "sc": 0, "fmt": res["fmt"],
                  "depth": int(res["fmt"] == D32F), "lv": 0, "ly": 0, "w": res["w"], "h": res["h"], "gx": GRID[0], "gy": GRID[1], "texel": struct.calcsize(code),
                  "fence": self.frame * 2, "so": len(self.samples), "sn": len(data), "sh": _hash(data)})
        self.samples += data
        self.counts["samples"] += 1

    # ---- the frame
    def draw(self, vs, fs, count, blend=0, depth=False):
        self.q += 1
        compare = 6 if self.o["reversed_z"] else 3
        self.event("draw", di=0, p="%016x" % (int(vs, 16) ^ int(fs, 16)), vs=vs, fs=fs, ix=1, prim=3, cnt=count, inst=1, ind=0, vp=[0, 0, 1280, 720, 0, 1],
                   sc=[0, 0, 1280, 720], ps=1, dt=int(depth), dw=int(depth), df=compare if depth else 7, cull=1, be=blend, cm=[15], b0=[1, 0, 0, 1, 0, 0], stride=32,
                   zmode=0, vb=["90000000", 4096], ib="90010000")

    def begin_pass(self, targets, size, load=2):
        """targets: [(slot, image)]. The targets are written before the pass record, as the recorder sees them."""
        for _, image in targets:
            self.write(image)
        att = [{"slot": slot, "i": image, "v": self.ver[image], "fmt": self.res[image]["fmt"], "load": load, "lv": 0, "ly": 0, "w": size[0], "h": size[1]}
               for slot, image in targets]
        self.event("pass", w=size[0], h=size[1], ps=1, ra=[0, 0, size[0], size[1]], att=att)

    def end_pass(self, draws):
        self.q += 1
        self.event("pass_end", draws=draws)

    def packed_texels(self, phase):
        """Motion as a game packs it, with what a real run adds: a rest that is not exactly still, and one still frame where the camera was bumped."""
        cells = GRID[0] * GRID[1]
        rest = [packed_motion(0.0, 0.0, 0) if i % 5 < 3 else ((i % 4 + 1) | (i % 3 + 1) << 10 | (i % 4) << 30,) for i in range(cells)]
        if phase in ("rotate", "walk") or (phase == "still" and self.index == STILL_DETAIL[2]):
            return [packed_motion(0.04, 0.003, 2)] * cells
        if phase == "object":
            return [packed_motion(0.03, 0.0, 1) if 40 <= i < 52 else rest[i] for i in range(cells)]
        return rest

    def motion_texels(self, phase):
        kind = self.o["motion"]
        cells = GRID[0] * GRID[1]
        if kind == "normals":
            return [(math.sin(i * 0.37), math.cos(i * 0.11)) for i in range(cells)]
        if phase in ("rotate", "walk"):
            if kind in ("dense", "camera_only"):
                return [(0.0125, -0.004)] * cells
            if kind == "object_only":
                return [(0.02, 0.01) if i < 6 else (0.0, 0.0) for i in range(cells)]
            if kind == "split":
                return [(0.0125, 0.0) if i % 3 == 0 else (0.0, 0.0) for i in range(cells)]
        if phase == "object" and kind in ("dense", "object_only"):
            return [(0.03, 0.0) if 40 <= i < 52 else (0.0, 0.0) for i in range(cells)]
        return [(0.0, 0.0)] * cells

    def scene_pass(self, phase, detail, view, proj):
        o = self.o
        has_motion = o["motion"] != "none"
        self.q += 1
        MOTION = self.motion_image
        self.event("set_rt", n=2 if has_motion else 1, c0=self.texref(SCENE), c1=self.texref(MOTION) if has_motion else None, depth=self.texref(DEPTH))
        self.q += 1
        self.event("clear_ds", depth=0.0 if o["reversed_z"] else 1.0, depth_mask=1, stencil=0, stencil_mask=0)
        targets = [(0, SCENE)] + ([(1, MOTION)] if has_motion else []) + [(8, DEPTH)]
        if o["motion_rewrites"]:   # an earlier, half-drawn state of the motion target, sampled in the same frame
            self.write(MOTION)
            if detail:
                self.sample(MOTION, [(0.3 * math.sin(i), 0.3 * math.cos(i)) for i in range(GRID[0] * GRID[1])], "2e", slot=1)
        self.begin_pass(targets, self.scene_size)
        model = view_matrix(0.3 if phase != "object" else 0.3 + 0.01 * self.frame, 0.0, o["layout"])
        for index in range(40):
            self.draw(VS_SCENE, FS_SCENE, 300 + index, depth=True)
            if index == 0 or detail:
                self.uniform(0, 3, view + proj + self.prev_view + bytes(64))
                self.uniform(0, 4, model + bytes(16))
            if detail:
                self.textures([ALIAS] if o["alias"] else [])
        self.end_pass(40)
        if not detail:
            return
        if o["motion"] == "packed":
            self.sample(MOTION, self.packed_texels(phase), "I", slot=1)
        elif has_motion and o["motion_rewrites"] != "early_only":
            self.sample(MOTION, self.motion_texels(phase), "2e", slot=1)
        step = 0.002 if o["reversed_z"] else -0.002
        self.sample(DEPTH, [((0.0 if o["reversed_z"] else 1.0) + step * i,) for i in range(GRID[0] * GRID[1])], "f", slot=8)

    def quad_pass(self, fs, target, size, reads, detail, fragment_block=None):
        self.begin_pass([(0, target)], size)
        self.draw(VS_QUAD, fs, 3)
        if detail:
            if fragment_block:
                self.uniform(1, 5, fragment_block, src="ring")
            self.textures(reads)
        self.end_pass(1)

    def resolve_passes(self, detail):
        """TAA, upscale. Returns the image the screen pass reads."""
        o = self.o
        current = SCENE
        motion = [self.motion_image] if o["motion"] != "none" else []
        if o["taa"] == "pingpong":
            history, target = self.history
            self.quad_pass(FS_TAA, target, self.scene_size, [current, history, DEPTH] + motion, detail, bytes(32) + self.prev_view)
            self.history = [target, history]
            current = target
        elif o["taa"] == "copy":
            self.quad_pass(FS_TAA, HIST_A, self.scene_size, [current, HIST_B, DEPTH] + motion, detail, bytes(32) + self.prev_view)
            self.q += 1
            region = [0, 0, 0, self.scene_size[0], self.scene_size[1], 1]
            self.event("copy_t2t", src=self.texref(HIST_A), dst=self.texref(HIST_B), sr=region, dr=region, flags=0)
            self.write(HIST_B)
            current = HIST_A
        if o["upscale"]:
            self.quad_pass(FS_UP, UPSCALED, o["out_size"], [current], detail)
            current = UPSCALED
        return current

    def screen_passes(self, source, detail):
        o = self.o
        out = o["out_size"]
        if o["exposure_apply"]:   # a full-screen pass whose only recorded input is one texel: on the way to the screen, and it enlarges no picture
            self.quad_pass(FS_METER, EXPOSURE, (1, 1), [], detail)
            self.quad_pass(FS_EXPOSE, EXPOSED, out, [EXPOSURE], detail)
            source = EXPOSED
        if o["hud"] == "before_scale":   # the HUD goes onto the picture in two passes, each with its own small map; one full-screen pass then carries it to the screen
            self.quad_pass(FS_TONE, BEFORE_SCALE, out, [source], detail)
            for _ in range(2):
                self.quad_pass(FS_MAP, MINIMAP, (384, 384), [], detail)
                self.begin_pass([(0, BEFORE_SCALE)], out, load=0)
                for _ in range(5):
                    self.draw(VS_QUAD, FS_HUD, 6, blend=1)
                if detail:
                    self.textures([MINIMAP])
                self.end_pass(5)
            self.quad_pass(FS_FINAL, SCREEN, out, [BEFORE_SCALE], detail)
            return
        if o["hud"] == "mixed":
            self.begin_pass([(0, SCREEN)], out)
            self.draw(VS_QUAD, FS_TONE, 3)
            if detail:
                self.textures([source])
            for _ in range(5):
                self.draw(VS_QUAD, FS_HUD, 6, blend=1)
            self.end_pass(6)
            return
        self.quad_pass(FS_TONE, SCREEN, out, [source], detail)
        if o["hud"] == "separate":
            self.begin_pass([(0, SCREEN)], out, load=0)
            for _ in range(5):
                self.draw(VS_QUAD, FS_HUD, 6, blend=1)
            self.end_pass(5)

    def native_dlss(self, jitter):
        o = self.o
        self.q += 1
        self.event("dlss", **{"in": list(self.scene_size), "out": list(o["out_size"]), "mv": [1.0, 1.0], "jitter": list(jitter), "pre_exposure": 1.0, "flags": 3,
                              "reset": 0, "view_info": 1, "net": "1", "base": [[0, 0]] * 6, "color": self.texref(SCENE), "depth": self.texref(DEPTH),
                              "motion": self.texref(MOTION), "output": self.texref(UPSCALED), "bias": None, "exposure": None})
        self.write(UPSCALED)
        self.put({"k": "dlss_result", "f": self.frame, "q": self.q, "result": 0, "eligible": 1})

    def wind_pass(self, detail):
        """A square two-channel map that is no picture of the screen: at rest at mid grey, a few texels changing every frame."""
        self.begin_pass([(0, WIND)], (256, 256))
        self.draw(VS_QUAD, FS_WIND, 3)
        self.end_pass(1)
        if detail:
            self.sample(WIND, [(127 + self.frame % 50, 200) if i < 4 else (127, 127) for i in range(GRID[0] * GRID[1])], "2B")

    def camera(self, phase, index):
        o = self.o
        angle = 0.02 * (index + 1) if phase == "rotate" else 0.0
        shift = 0.05 * (index + 1) if phase == "walk" else 0.0
        jitter = (0.0, 0.0)
        if o["jitter"] == "halton8":
            x, y = HALTON8[self.frame % 8]
            jitter = ((x - 0.5) * 2.0 / self.scene_size[0], (y - 0.5) * 2.0 / self.scene_size[1])
        elif o["jitter"] == "constant":
            jitter = (0.01, 0.0)
        return view_matrix(angle, shift, o["layout"]), projection_matrix(self.scene_size, jitter, o["reversed_z"], o["layout"]), jitter

    def track_line(self, phase, mode, detail, dlss_jitter=None):
        o = self.o
        record = {"k": "track", "f": self.frame, "t": self.frame * 16666667, "mode": mode, "detail": int(detail), "phase": phase, "set": self.set, "serial": self.set,
                  "sig": "00000000000000aa", "passes": 5, "draws": 47, "worker_passes": 0, "scene": [self.scene_size[0], self.scene_size[1], 1],
                  "present": list(o["out_size"]), "moved": 0, "vp": [0, 0, self.scene_size[0], self.scene_size[1]]}
        if dlss_jitter is not None:
            record["dlss"] = {"evals": 1, "resets": 0, "in": list(self.scene_size), "out": list(o["out_size"]), "jitter": list(dlss_jitter)}
        self.put(record)
        self.counts["track"] += 1

    def capture_frame(self, phase, index, detail, finish=True):
        o = self.o
        self.bt_id = 0
        self.index = index
        self.motion_image = MOTION_AGAIN if o["motion_remade"] and phase in ("rotate", "walk", "object") else MOTION   # a dynamic resolution makes the target anew
        view, proj, jitter = self.camera(phase, index)
        if o["wind_map"]:
            self.wind_pass(detail)
        self.scene_pass(phase, detail, view, proj)
        if o["side_upscale"]:   # a small buffer enlarged into another small buffer, never on the way to the screen
            self.quad_pass(FS_SIDE_SOURCE, SIDE_SMALL, (256, 256), [], detail)
            self.quad_pass(FS_SIDE, SIDE_LARGE, (576, 324), [SIDE_SMALL], detail)
        if o["native_dlss"]:
            self.native_dlss(jitter)
            source = UPSCALED
        else:
            source = self.resolve_passes(detail)
        self.screen_passes(source, detail)
        self.q += 1
        self.put({"k": "present", "f": self.frame, "q": self.q, "i": SCREEN, "v": self.ver[SCREEN], "w": o["out_size"][0], "h": o["out_size"][1], "fmt": RGBA8, "twin_valid": 0})
        self.track_line(phase, 2, detail, jitter if o["native_dlss"] else None)
        if finish:
            self.put({"k": "mark", "f": self.frame, "set": self.set, "detail": int(detail), "frame_lines": 100, "blob_bytes": len(self.blobs), "sample_bytes": len(self.samples)})
            self.counts["capture"] += 1
            self.counts["detail"] += int(detail)
        self.prev_view = view
        self.frame += 1

    def idle(self, phase, frames):
        for _ in range(frames):
            if self.o["drs"]:
                self.scene_size = (1280, 720) if self.frame % 3 else (1600, 900)
            jitter = self.camera(phase, 0)[2] if self.o["native_dlss"] else None
            self.track_line(phase, 1, False, jitter)
            self.frame += 1
        self.scene_size = self.o["size"]

    def health(self, why, complete=1, auto=0):
        zero = ("ring_overflow", "ring_overflow_bytes", "worker_hooks", "foreign_writes", "ver_evicted", "writer_failed", "blob_dedup", "blob_budget", "uniform_unread",
                "samples_failed", "samples_pending", "ir_failed", "ir_overflow", "pipe_overflow")
        record = {"k": "health", "why": why, "set": self.set, "auto": auto, "complete": complete, "f": self.frame, "lines": len(self.lines), "dropped_records": self.o["dropped"]}
        record.update({name: 0 for name in zero})
        record.update({"blobs": len(self.blob_at), "blob_bytes": len(self.blobs), "samples_asked": self.counts["samples"], "samples_done": self.counts["samples"], "ir_asked": 1,
                       "ir_done": 1, "capture_frames": self.counts["capture"], "detail_frames": self.counts["detail"], "track_frames": self.counts["track"],
                       "motion": [1, 1, int(self.o["object_camera_moved"])] if not auto else [-1, -1, -1], "sample_skip": {}})
        self.put(record)

    def resources(self):
        size, out = self.o["size"], self.o["out_size"]

        def res(image, pool, off, w, h, fmt, bytes_):
            return {"k": "res", "set": self.set, "i": image, "pool": pool, "off": off, "size": bytes_, "w": w, "h": h, "d": 1, "layers": 1, "levels": 1, "samples": 1,
                    "fmt": fmt, "nfmt": 1, "usage": 22, "vtype": 1, "aspect": 2 if fmt == D32F else 1, "layout": 1, "made": 10, "twin": [0, 0]}

        scene_bytes = size[0] * size[1] * 8
        table = [res(SCENE, "a0", 0, size[0], size[1], RGBA16F, scene_bytes), res(DEPTH, "a1", 0, size[0], size[1], D32F, size[0] * size[1] * 4),
                 res(MOTION, "a2", 0, size[0], size[1], RGB10A2 if self.o["motion"] == "packed" else RG16F, size[0] * size[1] * 4), res(HIST_A, "a3", 0, size[0], size[1], RGBA16F, scene_bytes),
                 res(HIST_B, "a4", 0, size[0], size[1], RGBA16F, scene_bytes), res(UPSCALED, "a5", 0, out[0], out[1], RGBA16F, out[0] * out[1] * 8),
                 res(SCREEN, "a6", 0, out[0], out[1], RGBA8, out[0] * out[1] * 4)]
        if self.o["alias"]:
            table.append(res(ALIAS, "a0", scene_bytes // 2, size[0] // 2, size[1] // 2, RGBA16F, scene_bytes // 4))
        table += [res(WIND, "a7", 0, 256, 256, RG8, 256 * 256 * 2), res(MOTION_AGAIN, "a8", 0, size[0], size[1], RG16F, size[0] * size[1] * 4),
                  res(BEFORE_SCALE, "a9", 0, out[0], out[1], RGBA8, out[0] * out[1] * 4), res(MINIMAP, "aa", 0, 384, 384, RGBA8, 384 * 384 * 4),
                  res(SIDE_SMALL, "ab", 0, 256, 256, RGBA8, 256 * 256 * 4), res(SIDE_LARGE, "ac", 0, 576, 324, RGBA8, 576 * 324 * 4),
                  res(EXPOSURE, "ad", 0, 1, 1, RGBA16F, 8), res(EXPOSED, "ae", 0, out[0], out[1], RGBA16F, out[0] * out[1] * 8)]
        self.res = {record["i"]: record for record in table}
        for record in table:
            self.put(record)

    def guided_set(self):
        self.set += 1
        self.resources()
        self.put({"k": "pics", "set": self.set, "armed_f": self.frame, "dir": "pics_set%d" % self.set})
        self.idle("guard", 2)
        for index in range(32):
            self.capture_frame("still", index, index in STILL_DETAIL)
        for phase in ("rotate", "walk", "object"):
            self.idle("wait_" + phase, 6)
            for index in range(8):
                self.capture_frame(phase, index, index in MOVE_DETAIL)
        self.idle("drain", 3)
        self.put({"k": "ir", "key": VS_SCENE, "st": 0, "ok": 1, "file": "nvn2_ir_%s.txt" % VS_SCENE})
        self.health("set_end")

    def auto_set(self):
        self.set += 1
        self.resources()
        self.idle("guard", 2)
        for index in range(4):
            self.capture_frame("auto", index, index in AUTO_DETAIL)
        self.idle("drain", 2)
        self.health("set_end", auto=1)

    def shader_listing(self):
        """The scene vertex shader as the recompiler lists it: the position computed from the named words of cbuf 3."""
        words = {"position": (64, 68, 84, 0, 4), "unrelated": (200, 204)}.get(self.o["ir"])
        if words is None:
            return
        lines = ["host key %s eden hash 1 workgroup 0 0 0 shared 0 local 0" % VS_SCENE, "Block $0", "[000000] %1     = GetAttribute Generic0X (uses: 4)"]
        total = "%1"
        for index, word in enumerate(words):
            lines.append("[%06x] %%%d     = GetCbufF32 #3, #%d (uses: 1)" % (index * 2 + 1, index * 2 + 2, word))
            lines.append("[%06x] %%%d     = FPFma32 %%%d, %s, %%1 (uses: 1)" % (index * 2 + 2, index * 2 + 3, index * 2 + 2, total))
            total = "%%%d" % (index * 2 + 3)
        lines.append("[0000f0]          SetAttribute PositionX, %s, #0" % total)
        lines.append("[0000f1]          SetAttribute Generic4X, %1, #0")
        (self.dir / ("nvn2_ir_%s.txt" % VS_SCENE)).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def build(self):
        o = self.o
        self.dir.mkdir(parents=True, exist_ok=True)
        self.put({"k": "manifest", "schema": 2, "module": o["module"], "title": "0100000000001000", "built": "Dec 11 2026 10:00:00", "device": "synthetic", "vendor": 4318,
                  "sdk_nvn2": 1, "scale2x": 0, "grid": list(GRID), "start_frame": self.frame,
                  "limits": {"still": 32, "move": 8, "auto": 4, "sets": [4, 4], "blob_max": 65536, "array_elems": 16}})
        self.idle("track", 30)
        for _ in range(o["auto_sets"]):
            self.auto_set()
            self.idle("track", 20)
        if o["guided"]:
            self.guided_set()
        if o["unfinished_frame"]:
            self.capture_frame("still", 0, True, finish=False)
        self.idle("track", 10)
        self.health("periodic")
        lines = self.lines
        if o["bad_line"]:
            half = len(lines) // 2
            lines = lines[:half] + ['{"k":"ev","op":"draw","f":'] + lines[half:]
        text = "\n".join(lines) + "\n"
        if o["truncate"]:
            text = text[:text.rfind('{"k":"health","why":"set_end"') + 40]
        (self.dir / "dlssmap.jsonl").write_bytes(text.encode("utf-8"))
        (self.dir / "blobs.bin").write_bytes(bytes(self.blobs))
        (self.dir / "samples.bin").write_bytes(bytes(self.samples))
        self.shader_listing()
        return self.dir


def make(folder, **options):
    return Synth(folder, **options).build()
