"""Offline analyzer for dlssmap recordings (NXN1X_DLSSMAP=1, docs/DLSSMAP.md).

It reads one session folder (dlssmap.jsonl, blobs.bin, samples.bin, nvn2_ir_*.txt) and writes report.md and
profile.json: what the game's frame is made of and what an NVIDIA DLSS integration could take from it.
Every finding carries a status. "validated" needs evidence from the recording itself (motion segments,
consecutive frames, texel samples); a pattern that only looks right stays "candidate".
"""

import argparse
import collections
import json
import math
import mmap
import re
import statistics
import struct
import sys
from pathlib import Path

SCHEMA = 2
STILL, ROTATE, WALK, OBJECT, AUTO = "still", "rotate", "walk", "object", "auto"

# VkFormat -> (name, channels, texel kind)
FORMATS = {
    9: ("R8_UNORM", 1, "unorm8"), 10: ("R8_SNORM", 1, "snorm8"), 16: ("R8G8_UNORM", 2, "unorm8"), 17: ("R8G8_SNORM", 2, "snorm8"),
    37: ("R8G8B8A8_UNORM", 4, "unorm8"), 38: ("R8G8B8A8_SNORM", 4, "snorm8"), 43: ("R8G8B8A8_SRGB", 4, "unorm8"),
    44: ("B8G8R8A8_UNORM", 4, "unorm8"), 50: ("B8G8R8A8_SRGB", 4, "unorm8"), 51: ("A8B8G8R8_UNORM", 4, "unorm8"),
    57: ("A8B8G8R8_SRGB", 4, "unorm8"), 58: ("A2R10G10B10_UNORM", 4, "a2r10g10b10"), 64: ("A2B10G10R10_UNORM", 4, "a2b10g10r10"),
    70: ("R16_UNORM", 1, "unorm16"), 71: ("R16_SNORM", 1, "snorm16"), 74: ("R16_UINT", 1, "uint"), 76: ("R16_SFLOAT", 1, "float16"),
    77: ("R16G16_UNORM", 2, "unorm16"), 78: ("R16G16_SNORM", 2, "snorm16"), 81: ("R16G16_UINT", 2, "uint"),
    83: ("R16G16_SFLOAT", 2, "float16"), 91: ("R16G16B16A16_UNORM", 4, "unorm16"), 92: ("R16G16B16A16_SNORM", 4, "snorm16"),
    97: ("R16G16B16A16_SFLOAT", 4, "float16"), 98: ("R32_UINT", 1, "uint"), 99: ("R32_SINT", 1, "uint"), 100: ("R32_SFLOAT", 1, "float32"),
    101: ("R32G32_UINT", 2, "uint"), 103: ("R32G32_SFLOAT", 2, "float32"), 109: ("R32G32B32A32_SFLOAT", 4, "float32"),
    122: ("B10G11R11_UFLOAT", 3, "packed"), 123: ("E5B9G9R9_UFLOAT", 3, "packed"), 124: ("D16_UNORM", 1, "depth16"),
    125: ("X8_D24_UNORM", 1, "depth24"), 126: ("D32_SFLOAT", 1, "float32"), 128: ("D16_UNORM_S8_UINT", 1, "depth16"),
    129: ("D24_UNORM_S8_UINT", 1, "depth24"), 130: ("D32_SFLOAT_S8_UINT", 1, "float32"),
}
HDR_FORMATS = {76, 83, 97, 100, 103, 109, 122, 123}
TWO_CHANNEL = {16, 17, 77, 78, 83, 103}
TEN_BIT_RED_SHIFT = {"a2b10g10r10": 0, "a2r10g10b10": 20}   # 10:10:10:2 words: where red sits; green is in the middle, alpha on top
TEXEL_UNITS = {"unorm8": ("B", 255.0), "snorm8": ("b", 127.0), "unorm16": ("H", 65535.0), "snorm16": ("h", 32767.0),
               "float16": ("e", 1.0), "float32": ("f", 1.0), "depth16": ("H", 65535.0)}
COMPARE_REVERSED = {4, 6}   # VkCompareOp GREATER, GREATER_OR_EQUAL
COMPARE_STANDARD = {1, 3}   # LESS, LESS_OR_EQUAL
LOAD_OP_LOAD = 0            # VK_ATTACHMENT_LOAD_OP_LOAD


def format_name(fmt):
    return FORMATS.get(fmt, ("VkFormat(%s)" % fmt, 0, "unknown"))[0]


def decode_texels(fmt, texel, data):
    """The sample's texels as tuples of floats, or None when the format is not decoded here."""
    info = FORMATS.get(fmt)
    if not info or not texel or len(data) % texel:
        return None
    _, channels, kind = info
    if kind == "depth24":
        return [((word & 0xFFFFFF) / 16777215.0,) for (word,) in struct.iter_unpack("<I", data)]
    if kind in TEN_BIT_RED_SHIFT and texel == 4:
        red = TEN_BIT_RED_SHIFT[kind]
        return [((word >> red & 1023) / 1023.0, (word >> 10 & 1023) / 1023.0, (word >> (20 - red) & 1023) / 1023.0, (word >> 30) / 3.0)
                for (word,) in struct.iter_unpack("<I", data)]
    unit = TEXEL_UNITS.get(kind)
    if not unit:
        return None
    code, scale = unit
    if struct.calcsize(code) * channels > texel:
        return None
    signed = kind.startswith("snorm")
    out = []
    for index in range(len(data) // texel):
        values = struct.unpack_from("<%d%s" % (channels, code), data, index * texel)
        out.append(tuple(max(value / scale, -1.0) if signed else value / scale for value in values))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# loading


class Session:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.manifest = None
        self.res = {}
        self.pipes = {}
        self.samplers = {}
        self.track = []
        self.frames = collections.OrderedDict()
        self.health = []
        self.ir = {}
        self.samples = collections.defaultdict(list)   # image id -> sample records
        self.sample_skips = collections.Counter()
        self.pics = []
        self.bad_lines = 0
        self.bad_examples = []
        self.truncated = False
        self.problems = []
        self.blobs = b""
        self.sample_bytes = b""
        self.prod = {}
        self.phase = {}
        self.set_of = {}

    def blob(self, bind):
        offset, size = bind.get("bo"), bind.get("bn")
        if offset is None or size is None or offset + size > len(self.blobs):
            return None
        return bytes(self.blobs[offset:offset + size])

    def texels(self, sample):
        offset, size = sample.get("so"), sample.get("sn")
        if offset is None or size is None or offset + size > len(self.sample_bytes):
            return None
        return decode_texels(sample["fmt"], sample["texel"], bytes(self.sample_bytes[offset:offset + size]))


REQUIRED = {
    "manifest": ("schema", "module", "title"), "res": ("i", "pool", "off", "size", "w", "h", "fmt"), "pipe": ("p",), "samp": ("sid",),
    "track": ("f", "phase", "set", "sig", "scene", "present"), "ev": ("op", "f", "q"), "w": ("f", "q", "i", "v", "up"), "b": ("q", "st", "c", "src"),
    "bt": ("q",), "s": ("f", "i"), "present": ("f", "i", "v", "w", "h", "fmt"), "dlss_result": ("f", "result"), "mark": ("f", "set", "detail"),
    "health": ("why", "set"), "ir": ("key", "ok"), "pics": ("set",),
}
EVENT_REQUIRED = {"pass": ("w", "h", "att"), "pass_end": ("draws",), "draw": ("vs", "fs", "cnt"), "dispatch": ("cs",), "set_rt": ("n",), "clear_ds": ("depth_mask",),
                  "copy_t2t": ("src", "dst"), "dlss": ("in", "out", "jitter")}
ATT_REQUIRED = ("slot", "i", "v", "fmt", "load", "w", "h")


def record_problem(record):
    """None when the record has the fields this tool reads; else what is missing."""
    kind = record.get("k")
    if kind not in REQUIRED:
        return "unknown kind %r" % (kind,)
    need = REQUIRED[kind] + (EVENT_REQUIRED.get(record.get("op"), ()) if kind == "ev" else ())
    missing = [name for name in need if name not in record]
    if kind == "ev" and record.get("op") == "pass" and not missing:
        missing = sorted({name for att in record["att"] for name in ATT_REQUIRED if name not in att})
    return "%s lacks %s" % (kind, ", ".join(missing)) if missing else None


def _map_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        return b""
    with open(path, "rb") as handle:
        return mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)


def _frame(session, number):
    frame = session.frames.get(number)
    if frame is None:
        frame = {"f": number, "lines": [], "passes": [], "present": None, "mark": None, "bt": {}, "open": None}
        session.frames[number] = frame
    return frame


def _attach_event(session, record, state):
    frame = _frame(session, record["f"])
    frame["lines"].append(record)
    op = record.get("op")
    record["_binds"] = []
    record["_tex"] = []
    if op == "pass":
        frame["open"] = {"ev": record, "draws": [], "end": None, "index": len(frame["passes"]), "f": record["f"]}
        frame["passes"].append(frame["open"])
    elif op == "pass_end":
        if frame["open"] is not None:
            frame["open"]["end"] = record
        frame["open"] = None
    elif op == "draw":
        if frame["open"] is not None:
            frame["open"]["draws"].append(record)
        state["cur"] = record
        state["frame"] = frame
    elif op == "dispatch":
        state["cur"] = record
        state["frame"] = frame


def _attach_texture_line(record, state):
    cur, frame = state["cur"], state["frame"]
    if cur is None or frame is None:
        return
    if "same" in record:
        cur["_tex"] = frame["bt"].get(record["same"], [])
    elif "l" in record:
        cur["_tex"] = record["l"]
        frame["bt"][record["id"]] = record["l"]


def _attach_line(session, record, state):
    kind = record.get("k")
    if kind == "manifest":
        session.manifest = record
    elif kind == "res":
        session.res[record["i"]] = record
    elif kind == "pipe":
        session.pipes[record["p"]] = record
    elif kind == "samp":
        session.samplers[record["sid"]] = record.get("d", "")
    elif kind == "track":
        session.track.append(record)
        session.phase[record["f"]] = record.get("phase", "track")
        session.set_of[record["f"]] = record.get("set", 0)
    elif kind == "ev":
        _attach_event(session, record, state)
    elif kind in ("w", "dlss_result"):
        _frame(session, record["f"])["lines"].append(record)
    elif kind == "b":
        if state["cur"] is not None:
            state["cur"]["_binds"].append(record)
    elif kind == "bt":
        _attach_texture_line(record, state)
    elif kind == "s":
        if "skip" in record:
            session.sample_skips[record["skip"]] += 1
        else:
            session.samples[record["i"]].append(record)
    elif kind == "present":
        frame = _frame(session, record["f"])
        frame["present"] = record
        frame["lines"].append(record)
    elif kind == "mark":
        _frame(session, record["f"])["mark"] = record
    elif kind == "health":
        session.health.append(record)
    elif kind == "ir":
        session.ir[record["key"]] = record
    elif kind == "pics":
        session.pics.append(record)


def load_session(folder):
    session = Session(folder)
    path = session.dir / "dlssmap.jsonl"
    if not path.is_file():
        session.problems.append("dlssmap.jsonl is missing")
        return session
    lines = path.read_bytes().split(b"\n")
    if lines and lines[-1] != b"":
        session.truncated = True   # the last line has no newline: the process ended while it was written
    state = {"cur": None, "frame": None}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if index != len(lines) - 1:
                session.bad_lines += 1
            continue
        problem = record_problem(record) if isinstance(record, dict) else "not an object"
        if problem:
            session.bad_lines += 1
            session.bad_examples.append("line %d: %s" % (index + 1, problem))
            continue
        _attach_line(session, record, state)
    session.blobs = _map_file(session.dir / "blobs.bin")
    session.sample_bytes = _map_file(session.dir / "samples.bin")
    return session


# ---------------------------------------------------------------------------------------------------------------------
# integrity


def _health_notes(last, notes):
    clean = True
    for name in ("dropped_records", "ring_overflow", "worker_hooks", "samples_failed", "writer_failed"):
        if last.get(name):
            notes.append("%s = %s" % (name, last[name]))
            clean = False
    for name in ("foreign_writes", "ver_evicted", "blob_budget", "uniform_unread", "ir_failed", "ir_overflow"):
        if last.get(name):
            notes.append("%s = %s (some evidence is missing; findings that needed it say so)" % (name, last[name]))
    return clean


def check_integrity(session):
    """What the recording can and cannot support. clean=False caps every finding at "candidate"."""
    out = {"clean": True, "notes": [], "sets": [], "frames": 0, "detail_frames": 0, "incomplete_frames": 0}
    notes = out["notes"]
    if session.manifest is None:
        notes.append("no manifest line: not a dlssmap recording, or cut before its first line")
        out["clean"] = False
        return out
    if session.manifest.get("schema") != SCHEMA:
        notes.append("schema %s, this tool reads schema %d" % (session.manifest.get("schema"), SCHEMA))
        out["clean"] = False
    if session.truncated:
        notes.append("the last line is cut short (the process ended while writing)")
    if session.bad_lines:
        notes.append("%d unreadable lines inside the file (%s)" % (session.bad_lines, "; ".join(session.bad_examples[:3]) or "not JSON"))
        out["clean"] = False
    for frame in session.frames.values():
        if frame["mark"] is None:
            out["incomplete_frames"] += 1
            continue
        out["frames"] += 1
        out["detail_frames"] += 1 if frame["mark"].get("detail") else 0
    if out["incomplete_frames"]:
        notes.append("%d capture frames have no end mark and are left out" % out["incomplete_frames"])
    for health in session.health:
        if health.get("why") == "set_end":
            out["sets"].append({"set": health.get("set"), "auto": health.get("auto"), "complete": health.get("complete"), "motion": health.get("motion")})
    if not session.health:
        notes.append("no health line: counters of dropped records are unknown")
        out["clean"] = False
    elif not _health_notes(session.health[-1], notes):
        out["clean"] = False
    sets_seen = {session.set_of.get(number) for number, frame in session.frames.items() if frame["mark"] is not None}
    sets_ended = {entry["set"] for entry in out["sets"]}
    for missing in sorted(value for value in sets_seen - sets_ended if value):
        notes.append("capture set %s has no end record (the run stopped inside it)" % missing)
        out["clean"] = False
    need_blob = max((b["bo"] + b["bn"] for frame in session.frames.values() for line in frame["lines"] for b in line.get("_binds", ()) if "bo" in b), default=0)
    need_sample = max((r["so"] + r["sn"] for records in session.samples.values() for r in records), default=0)
    if need_blob > len(session.blobs):
        notes.append("blobs.bin is shorter than the records need (%d of %d bytes)" % (len(session.blobs), need_blob))
        out["clean"] = False
    if need_sample > len(session.sample_bytes):
        notes.append("samples.bin is shorter than the records need (%d of %d bytes)" % (len(session.sample_bytes), need_sample))
        out["clean"] = False
    return out


# ---------------------------------------------------------------------------------------------------------------------
# frame graph


PRODUCER_KIND = {"copy_t2t": "copy", "copy_b2t": "copy", "clear_tex": "clear", "clear_color": "clear", "clear_ds": "clear", "dispatch": "dispatch", "dlss": "dlss", "draw_tex": "draw_tex"}


def complete_frames(session):
    return [frame for frame in session.frames.values() if frame["mark"] is not None]


def build_graph(session):
    """session.prod: (image, version) -> who wrote it. A pass that lists a version as its target owns it."""
    prod = {}
    for frame in session.frames.values():
        last_event = None
        for line in frame["lines"]:
            kind = line.get("k")
            if kind == "ev":
                last_event = line
                if line.get("op") == "pass":
                    owner = next((p for p in frame["passes"] if p["ev"] is line), None)
                    for att in line.get("att", ()):
                        prod[(att["i"], att["v"])] = {"kind": "pass", "f": frame["f"], "pass": owner, "slot": att["slot"]}
            elif kind == "w":
                key = (line["i"], line["v"])
                if line.get("up"):
                    prod[key] = {"kind": "upload", "f": frame["f"], "part": line.get("part")}
                elif key not in prod:
                    same = last_event is not None and last_event.get("q") == line.get("q")
                    what = PRODUCER_KIND.get(last_event.get("op"), "unlisted") if same else "unlisted"
                    prod[key] = {"kind": what, "f": frame["f"], "ev": last_event if same else None}
    session.prod = prod
    return prod


def origin(session, key):
    """Who made the image version, looking through whole-image copies to what was copied."""
    producer = session.prod.get(key)
    for _ in range(4):
        source = (producer or {}).get("ev") or {}
        if not producer or producer["kind"] != "copy" or not isinstance(source.get("src"), dict):
            break
        producer = session.prod.get((source["src"].get("i"), source["src"].get("v")))
    return producer


def pass_reads(pass_):
    reads = {}
    for draw in pass_["draws"]:
        for entry in draw["_tex"]:
            if "i" in entry and not entry.get("wr"):
                reads[(entry["i"], entry["v"])] = entry
    return reads


def pass_fs(pass_):
    return pass_["draws"][0].get("fs") if pass_["draws"] else None


def is_fullscreen(pass_):
    draws = pass_["draws"]
    return 0 < len(draws) <= 2 and all(draw.get("cnt", 0) <= 6 for draw in draws)


def find_aliases(session):
    """Images whose guest memory overlaps: a write to one changes the other without a recorded write."""
    by_pool = collections.defaultdict(list)
    for res in session.res.values():
        if res.get("size", 0) > 0:
            by_pool[res["pool"]].append(res)
    pairs = []
    for group in by_pool.values():
        group.sort(key=lambda r: r["off"])
        for index, first in enumerate(group):
            for second in group[index + 1:]:
                if second["off"] >= first["off"] + first["size"]:
                    break
                pairs.append((first["i"], second["i"]))
    return pairs


def find_scene(session):
    """The pass that draws the 3D scene: depth target, most draws, not a square (shadow) target, in each frame."""
    votes = collections.Counter()
    per_frame = {}
    for frame in complete_frames(session):
        best = None
        for pass_ in frame["passes"]:
            ev = pass_["ev"]
            slots = {att["slot"] for att in ev.get("att", ())}
            if 8 not in slots or not (slots - {8}) or not pass_["draws"]:
                continue
            score = (ev["w"] != ev["h"], len(pass_["draws"]), ev["w"] * ev["h"])
            if best is None or score > best[0]:
                best = (score, pass_)
        if best:
            per_frame[frame["f"]] = best[1]
            color = next(att for att in best[1]["ev"]["att"] if att["slot"] != 8)
            votes[(best[1]["ev"]["w"], best[1]["ev"]["h"], color["fmt"])] += 1
    if not votes:
        return {"status": "unknown", "evidence": ["no pass with a depth target and draws in the complete capture frames"], "per_frame": {},
                "size": [0, 0], "color_image": None, "color_fmt": None, "depth_image": None, "depth_format": None}
    (width, height, fmt), count = votes.most_common(1)[0]
    sizes = collections.Counter()
    for (w, h, _), frames in votes.items():
        sizes[(w, h)] += frames
    sample = next(p for p in per_frame.values() if p["ev"]["w"] == width and p["ev"]["h"] == height)
    depth = next(att for att in sample["ev"]["att"] if att["slot"] == 8)
    color = next(att for att in sample["ev"]["att"] if att["slot"] != 8)
    return {"status": "validated" if count >= 2 else "observed", "size": [width, height], "pass_scale": sample["ev"].get("ps", 1), "color_format": format_name(fmt),
            "color_fmt": fmt, "color_image": color["i"], "depth_image": depth["i"], "depth_format": format_name(depth["fmt"]), "draws": len(sample["draws"]),
            "evidence": ["%d of %d capture frames have this pass as the largest depth pass" % (count, len(per_frame))]
            + (["its size changes: " + ", ".join("%dx%d in %d frames" % (w, h, n) for (w, h), n in sizes.most_common(8))] if len(sizes) > 1 else []),
            "per_frame": per_frame}


# ---------------------------------------------------------------------------------------------------------------------
# camera, previous matrices, jitter


def floats_of(data):
    return struct.unpack_from("<%df" % (len(data) // 4), data)


def _scale_ok(value):
    return math.isfinite(value) and 0.05 < abs(value) < 50.0


def _projection_at(words, start, layout):
    m = words[start:start + 16]
    if layout == "row":
        zeros = (m[1], m[3], m[4], m[7], m[8], m[9], m[12], m[13], m[15])
        jx, jy, a, b, w = m[2], m[6], m[10], m[11], m[14]
    else:
        zeros = (m[1], m[2], m[3], m[4], m[6], m[7], m[12], m[13], m[15])
        jx, jy, a, b, w = m[8], m[9], m[10], m[14], m[11]
    if any(zeros) or not _scale_ok(m[0]) or not _scale_ok(m[5]) or b == 0 or not math.isfinite(b) or abs(jx) >= 0.5 or abs(jy) >= 0.5:
        return None
    return {"off": start * 4, "layout": layout, "sx": m[0], "sy": m[5], "jx": jx, "jy": jy, "a": a, "b": b, "w": w}


def find_projections(data):
    """Perspective projection matrices in a uniform block: both storage orders, at any 4-byte offset."""
    words = floats_of(data)
    found = {}
    for needle in (b"\x00\x00\x80\x3f", b"\x00\x00\x80\xbf"):   # the +-1 that copies z into w
        at = data.find(needle)
        while at >= 0:
            if at % 4 == 0:
                for layout, one in (("row", 14), ("column", 11)):
                    start = at // 4 - one
                    if start < 0 or start + 16 > len(words) or (start, layout) in found:
                        continue
                    hit = _projection_at(words, start, layout)
                    if hit:
                        found[(start, layout)] = hit
            at = data.find(needle, at + 1)
    return list(found.values())


def find_rotations(data, limit=4096):
    """3x3 orthonormal blocks at 16-byte steps (a view matrix, or an unscaled model matrix): (offset, storage order)."""
    words = floats_of(data[:limit])
    found = []
    for start in range(0, len(words) - 11, 4):
        m = words[start:start + 12]
        if not all(math.isfinite(value) for value in m):
            continue
        rows = (m[0:3], m[4:7], m[8:11])
        if any(abs(sum(x * x for x in row) - 1.0) > 2e-3 for row in rows):
            continue
        dots = (sum(a * b for a, b in zip(rows[0], rows[1])), sum(a * b for a, b in zip(rows[0], rows[2])), sum(a * b for a, b in zip(rows[1], rows[2])))
        if any(abs(dot) >= 2e-3 for dot in dots):
            continue
        tail = words[start + 12:start + 15]
        if any(m[3::4]) and not any(tail):
            layout = "row"       # the translation is the fourth column
        elif any(tail) and not any(m[3::4]):
            layout = "column"    # the translation is the fourth row
        else:
            layout = "unknown"   # a transposed rotation is a rotation too: only the translation tells the storage order
        found.append((start * 4, layout))
    return found


def scene_blocks(session, pass_):
    """The scene pass's vertex-stage uniform blocks: (vs, cbuf) -> bytes, where they were read, and their hash."""
    blocks = {}
    for draw in pass_["draws"]:
        for bind in draw["_binds"]:
            if bind.get("st") != 0 or "bo" not in bind:
                continue
            key = (draw.get("vs"), bind["c"])
            if key not in blocks:
                data = session.blob(bind)
                if data:
                    blocks[key] = {"data": data, "src": bind.get("src"), "hash": bind["bh"], "c": bind["c"], "vs": draw.get("vs")}
    return blocks


def _phase_frames(session, scene):
    """Frames with a scene pass, by capture phase."""
    out = collections.defaultdict(list)
    for number in sorted(scene.get("per_frame", {})):
        out[session.phase.get(number, "track")].append(number)
    return out


def _pick_view(rotations, still, turning, clean):
    best = None
    for key, by_frame in rotations.items():
        still_values = {data for number, data in by_frame.items() if number in still}
        turn_values = {data for number, data in by_frame.items() if number in turning}
        steady = len(still_values) == 1
        moved = bool(turn_values) and bool(still_values) and not turn_values <= still_values
        score = (moved and steady, moved, len(by_frame))
        if best is None or score > best[0]:
            best = (score, key, steady, moved, len(by_frame))
    if best is None:
        return None
    _, key, steady, moved, count = best
    if moved and steady:
        status, why = ("validated" if clean else "candidate"), "constant while still, changed while the camera turned"
    elif not turning:
        status, why = "candidate", "ambiguous_static: no frame with a moving camera, so a view matrix cannot be told from a model matrix"
    else:
        status, why = "candidate", "an orthonormal 3x3 that did not follow the camera segments"
    return {"status": status, "vs": key[0], "cbuf": key[1], "offset": key[2], "frames": count, "why": why}


def find_camera(session, scene, clean):
    out = {"status": "unknown", "evidence": [], "projection": None, "view": None, "blocks_by_frame": {}, "projection_hits": {}}
    per_frame = scene.get("per_frame") or {}
    if not per_frame:
        out["evidence"].append("no scene pass")
        return out
    hits = collections.defaultdict(list)       # (vs, c, off, layout) -> [(frame, projection)]
    rotations = collections.defaultdict(dict)  # (vs, c, off) -> {frame: bytes}
    layouts = {}
    sources = collections.Counter()
    for number in sorted(per_frame):
        blocks = scene_blocks(session, per_frame[number])
        out["blocks_by_frame"][number] = blocks
        for (vs, cbuf), block in blocks.items():
            sources[block["src"]] += 1
            for proj in find_projections(block["data"]):
                hits[(vs, cbuf, proj["off"], proj["layout"])].append((number, proj))
            for offset, layout in find_rotations(block["data"]):
                rotations[(vs, cbuf, offset)][number] = block["data"][offset:offset + 48]
                if layout != "unknown":
                    layouts[(vs, cbuf, offset)] = layout
    out["projection_hits"] = hits
    width, height = scene["size"]
    if hits:
        key, series = max(hits.items(), key=lambda item: len(item[1]))
        proj = series[0][1]
        aspect_ok = abs(abs(proj["sy"] / proj["sx"]) - width / height) < 0.03 * width / height
        status = "validated" if len(series) >= 3 and aspect_ok and clean else "candidate"
        out["projection"] = {"status": status, "vs": key[0], "cbuf": key[1], "offset": key[2], "layout": key[3], "frames": len(series),
                             "sx": proj["sx"], "sy": proj["sy"], "a": proj["a"], "b": proj["b"], "w": proj["w"], "aspect_matches_scene": aspect_ok}
        out["evidence"].append("perspective matrix at cbuf %d offset %d (%s-major) in %d frames; sy/sx %s the scene's aspect"
                               % (key[1], key[2], key[3], len(series), "matches" if aspect_ok else "does not match"))
    phases = _phase_frames(session, scene)
    out["view"] = _pick_view(rotations, set(phases[STILL]), set(phases[ROTATE]) | set(phases[WALK]), clean)
    if out["view"]:
        out["view"]["layout"] = layouts.get((out["view"]["vs"], out["view"]["cbuf"], out["view"]["offset"]), "unknown")
        out["evidence"].append("orthonormal 3x3 at cbuf %d offset %d (%s-major): %s" % (out["view"]["cbuf"], out["view"]["offset"], out["view"]["layout"], out["view"]["why"]))
    if sources.get("pool"):
        out["evidence"].append("%d of %d blocks were read from guest memory at replay, not from the GPU's copy: capped at candidate" % (sources["pool"], sum(sources.values())))
        for name in ("projection", "view"):
            if out[name] and out[name]["status"] == "validated":
                out[name]["status"] = "candidate"
    parts = [out[name]["status"] for name in ("projection", "view") if out[name]]
    if len(parts) == 2 and all(part == "validated" for part in parts):
        out["status"] = "validated"
    elif parts:
        out["status"] = "candidate"
    return out


def _decode_clip(m, width, height):
    """Factor a row-vector world-to-clip transform, including its subpixel shift."""
    if not all(map(math.isfinite, m)) or min(width, height) <= 0:
        return None
    # W is the camera forward axis. X and Y each contain a multiple of W
    # due to jitter. Z must be parallel to W apart from the depth translation.
    w = m[3:12:4]
    ww = sum(v*v for v in w)
    if abs(ww - 1) > 32 * 2**-23:
        return None
    x, y, a = (sum(u*v for u, v in zip(m[j:12:4], w)) / ww for j in range(3))
    b = m[14] - a*m[15]
    if (abs(x)*width > 2.001 or abs(y)*height > 2.001 or a in (0, 1)
            or min(-b/a, b/(1-a)) <= 0
            or any(abs(u-a*v) > 32 * 2**-23 * abs(a) for u, v in zip(m[2:12:4], w))):
        return None
    right = [m[i] - x*m[i+3] for i in range(0, 16, 4)]
    up = [m[i+1] - y*m[i+3] for i in range(0, 16, 4)]
    sx, sy = math.hypot(*right[:3]), math.hypot(*up[:3])
    if not (_scale_ok(sx) and _scale_ok(sy) and abs(sy/sx * height/width - 1) < .01):
        return None
    if abs(sum(u*v for u, v in zip(right[:3], up[:3]))) > 1e-4*sx*sy:
        return None
    r = [u/sx for u in right]
    u = [v/sy for v in up]
    det = sum(w[i] * (r[(i+1)%3]*u[(i+2)%3] - r[(i+2)%3]*u[(i+1)%3]) for i in range(3))
    hand = math.copysign(1, det)
    view = [[r[i], u[i], hand*m[4*i+3], float(i == 3)] for i in range(4)]
    return {"view": view, "projection": {"sx": sx, "sy": sy, "a": a*hand, "b": b, "w": hand},
            "shift": (x*width/2, -y*height/2)}


def _halton(index, base):
    value, weight = -.5, 1.
    while index:
        index, digit = divmod(index, base)
        weight /= base
        value += digit * weight
    return value


def _sample_index(x, y, tolerance):
    for n in range(1, 257):
        if abs(_halton(n, 2) - x) <= tolerance and abs(_halton(n, 3) - y) <= tolerance:
            return n
    return None


def _clip_samples(shift, jitter, viewport, output):
    # Native jitter is in input pixels. The second sequence uses output
    # pixels and the opposite vertical axis. Never fit X and Y separately.
    width, height = viewport
    ow, oh = output
    if min(width, height, ow, oh) <= 0 or not all(map(math.isfinite, (*viewport, *output, *jitter))):
        return None
    eps = 2**-22 * (width + height)
    dx, dy = shift[0] - jitter[0], jitter[1] - shift[1]
    first = _sample_index(*jitter, eps)
    second = _sample_index(dx*ow/width, dy*oh/height, 2**-22 * (ow + oh))
    if first and second:
        return first, second
    return None


def _clip_frame(session, frame, call, positions):
    depth = (call.get("depth") or {}).get("i")
    motion = (call.get("motion") or {}).get("i")
    if not depth or not motion or depth == motion or call.get("reset"):
        return None
    if any(len(call.get(key, [])) != 2 for key in ("in", "out", "jitter")) or min(call["in"]) <= 0:
        return "invalid_request"
    matrices = collections.defaultdict(dict)
    paired = False
    for p in frame["passes"]:
        ev = p["ev"]
        if ev["q"] >= call["q"] or not p["end"]:
            continue
        targets = {t["slot"]: t["i"] for t in ev["att"] if t.get("lv", 0) == t.get("ly", 0) == 0}
        if targets.get(8) != depth or motion not in targets.values():
            continue
        paired = True
        for draw in p["draws"]:
            vp = draw.get("vp", [])
            if not draw.get("dt") or len(vp) < 4 or vp[0] or vp[1] != max(0, -vp[3]):
                continue
            size = (vp[2], abs(vp[3]))
            if any(not math.isfinite(v) or v <= 0 or int(v) != v or n not in (v, int(v) & ~1)
                   for v, n in zip(size, call["in"])):
                continue
            for bind in draw["_binds"]:
                if bind["st"] != 0 or bind.get("bn", 0) < 64 or bind.get("bo", -1) < 0:
                    continue
                vs, c = draw["vs"], bind["c"]
                address = int(str(bind.get("a", 0)), 16)
                if address <= 0:
                    continue
                data = session.blob(bind)
                if not data:
                    continue
                for offset in positions(vs, c):
                    if offset < 0 or offset + 64 > len(data):
                        continue
                    m = struct.unpack_from("<16f", data, offset)
                    camera = _decode_clip(m, *size)
                    if camera:
                        matrices[m, size][address + offset] = (vs, c, offset, bind["src"], camera)
    if not matrices:
        return "no_transform" if paired else "no_paired_pass"
    if len(matrices) != 1:
        return "conflict"
    (_, size), sources = next(iter(matrices.items()))
    if max(sources) - min(sources) < 64:
        return "unconfirmed"
    vs, c, offset, _, camera = next(iter(sources.values()))
    samples = _clip_samples(camera["shift"], call["jitter"], size, call["out"])
    if not samples:
        return "unmatched"
    return dict(camera, vs=vs, cbuf=c, offset=offset, samples=samples, buffers=len(sources),
                guest=any(row[3] == "pool" for row in sources.values()), viewport=size)


def _halton_cycle(rows, index):
    # Gaps between recorded segments cannot count towards two complete cycles.
    period = max(row["samples"][index] for row in rows.values())
    run = longest = 1
    for f, row in rows.items():
        if f-1 not in rows:
            run = 1
            continue
        prev = rows[f-1]["samples"][index]
        if row["samples"][index] != prev % period + 1:
            return None
        run += 1
        longest = max(longest, run)
    return period if period > 1 and longest >= 2*period else None


def find_combined_camera(session, ir_dir, clean):
    """Require a shared transform feeding vertex positions and two independently repeating sequences."""
    cache = {}

    def positions(vs, c):
        if vs not in cache:
            ir = load_ir(ir_dir, vs)
            words = ir["position_words"] if ir else set()
            cache[vs] = [(bank, start) for bank, start in words if start % 16 == 0 and
                         all((bank, start+i) in words for i in range(0, 64, 4))]
        return sorted(start for bank, start in cache[vs] if bank == c)

    rows = {}
    rejected = collections.Counter()
    for frame in complete_frames(session):
        calls = [line for line in frame["lines"] if line.get("op") == "dlss"]
        if len(calls) != 1:
            continue
        row = _clip_frame(session, frame, calls[0], positions)
        if isinstance(row, dict):
            rows[frame["f"]] = row
        else:
            rejected[row or "no_inputs"] += 1
    if not rows:
        return {}
    guest, extra = (_halton_cycle(rows, i) for i in range(2))
    first = next(iter(rows.values()))
    moving = any(n-1 in rows and session.phase.get(n) in (ROTATE, WALK) and
                 any(abs(a[2]-b[2]) > 1e-3 for a, b in zip(rows[n-1]["view"][:3], row["view"][:3]))
                 for n, row in rows.items())
    reliable = clean and guest and extra and not (set(rejected) - {"no_paired_pass", "no_inputs"})
    status = "validated" if reliable and moving else "candidate"
    count = len(rows)
    source = dict(vs=first["vs"], cbuf=first["cbuf"], offset=first["offset"], layout="row",
                  frames=count, status=status, shader_use="reaches_position", derived_from="world_to_clip")
    minimum = min(row["buffers"] for row in rows.values())
    pool = sum(row["guest"] for row in rows.values())
    evidence = [
        f"게임 DLSS 호출 {count + sum(rejected.values())}프레임 중 {count}프레임에서 깊이·모션 대상과 결합 행렬이 일치했다.",
        f"프레임마다 서로 다른 버퍼 최소 {minimum}개에서 동일한 행렬을 확인했고 16개 성분 모두 정점 위치 계산에 쓰였다.",
        f"대표 표본은 {next(iter(rows))}프레임의 정점 상수 버퍼 {first['cbuf']}, 오프셋 {first['offset']}바이트다.",
    ]
    reasons = {"no_paired_pass": "깊이와 모션을 함께 쓰는 패스 없음", "no_inputs": "입력 누락 또는 리셋",
               "no_transform": "정점 위치 계산에 쓰이는 결합 행렬 미확인", "conflict": "서로 다른 카메라",
               "unconfirmed": "독립된 버퍼 부족", "unmatched": "지터 불일치", "invalid_request": "잘못된 입력 크기"}
    for key, n in rejected.items():
        evidence.append(f"{n}프레임을 제외했다({reasons[key]}).")
    if pool:
        evidence.append(f"{pool}프레임에 게스트 메모리 표본이 포함됐다. GPU 사본과의 바이트 일치는 확인하지 않았다.")
    if not moving:
        evidence.append("회전·이동 구간에서 시선 방향 변화를 확인하지 못했다.")
    camera = dict(status=status, kind="combined_view_projection", evidence=evidence, rejected=dict(rejected),
                  frame=next(iter(rows)), frames=count, min_buffers=minimum, guest_memory_frames=pool,
                  view=dict(source, matrix=first["view"]), projection=dict(source, **first["projection"]))
    jitter = dict(status="validated" if reliable else "candidate", kind="dual_halton", frames=count,
                  native_period=guest, additional_period=extra, period=math.lcm(guest, extra) if guest and extra else None,
                  evidence=[f"게임 지터 주기(프레임) {guest or '미확인'} · 추가 지터 주기(프레임) {extra or '미확인'}",
                            "추가 Halton(2, 3) 표본은 출력 픽셀에서 뷰포트 픽셀로 환산하고 Y축 부호를 반전했다."])
    if reliable:
        jitter["evidence"].append("두 수열 모두 연속된 프레임에서 두 주기 이상 반복됐다.")
    return {"camera": camera, "jitter": jitter}


def frame_blobs(session, frame):
    """Every distinct uniform block of the frame: hash -> (bytes, (stage, cbuf))."""
    out = {}
    for line in frame["lines"]:
        for bind in line.get("_binds", ()):
            if "bo" in bind and bind["bh"] not in out:
                data = session.blob(bind)
                if data:
                    out[bind["bh"]] = (data, (bind.get("st"), bind.get("c")))
    return out


def _copies_of_changed(old_block, new_block, blobs_after, cbuf, hits):
    """Count where 48-byte runs of the earlier frame's block appear in the later frame. 1: the block changed."""
    old, new = old_block["data"], new_block["data"]
    windows = [offset for offset in range(0, min(len(old), len(new), 4096) - 47, 16) if old[offset:offset + 48] != new[offset:offset + 48]][:24]
    for offset in windows:
        needle = old[offset:offset + 48]
        if not any(needle):
            continue
        for blob_hash, (data, where) in blobs_after.items():
            at = data.find(needle)
            while at >= 0:
                if at % 4 == 0 and not (blob_hash == new_block["hash"] and at == offset):
                    hits[(cbuf, offset, where[0], where[1], at)] += 1
                at = data.find(needle, at + 1)
    return bool(windows)


def find_previous(session, camera, clean):
    """A run of the camera block that appears again, byte for byte, somewhere in the next frame: last frame's matrix."""
    blocks_by_frame = camera.get("blocks_by_frame") or {}
    numbers = sorted(blocks_by_frame)
    pairs = [(a, b) for a, b in zip(numbers, numbers[1:]) if b == a + 1]
    if not pairs:
        return {"status": "unknown", "evidence": ["no two consecutive capture frames"]}
    hits = collections.Counter()
    changed_pairs = 0
    for before, after in pairs:
        blobs_after = frame_blobs(session, session.frames[after])
        changed = False
        for key, block in blocks_by_frame[before].items():
            now = blocks_by_frame[after].get(key)
            if now is not None and now["hash"] != block["hash"]:
                changed |= _copies_of_changed(block, now, blobs_after, key[1], hits)
        changed_pairs += changed and session.phase.get(after) in (ROTATE, WALK)   # a still frame's change is its jitter
    if not changed_pairs and not hits:
        return {"status": "candidate", "why": "ambiguous_static",
                "evidence": ["no two consecutive frames with a moving camera: a previous-frame matrix cannot be told from the current one"]}
    if not hits:
        return {"status": "unknown", "why": "absent_in_observed_path",
                "evidence": ["%d frame pairs with a changed camera block, and no copy of the earlier bytes in the later frame" % changed_pairs]}
    (cbuf, offset, stage, to_cbuf, to_offset), count = min(hits.items(), key=lambda item: (-item[1], item[0][1], item[0][2]))
    status = "validated" if count >= 2 and changed_pairs and clean else "candidate"
    return {"status": status, "current": {"cbuf": cbuf, "offset": offset}, "previous": {"stage": stage, "cbuf": to_cbuf, "offset": to_offset}, "pairs": count,
            "evidence": ["48 bytes at cbuf %d offset %d of frame n are found at stage %s cbuf %s offset %d of frame n+1, in %d of %d moving frame pairs"
                         % (cbuf, offset, stage, to_cbuf, to_offset, count, max(changed_pairs, count))]}


def _period(series):
    for period in range(1, len(series) // 2 + 1):
        if all(abs(a[0] - b[0]) < 1e-7 and abs(a[1] - b[1]) < 1e-7 for a, b in zip(series, series[period:])):
            return period
    return None


def find_jitter(session, scene, camera, clean):
    still = _phase_frames(session, scene)[STILL]
    proj = camera.get("projection")
    if not proj or len(still) < 4:
        return {"status": "unknown", "evidence": ["needs a projection matrix and at least 4 still frames (have %d)" % len(still)]}
    by_frame = dict(camera["projection_hits"][(proj["vs"], proj["cbuf"], proj["offset"], proj["layout"])])
    series = [(by_frame[number]["jx"], by_frame[number]["jy"]) for number in still if number in by_frame]
    if len(series) < 4:
        return {"status": "unknown", "evidence": ["the projection matrix was recorded in only %d still frames" % len(series)]}
    width, height = scene["size"]
    pixels = max(max(abs(jx) * width / 2, abs(jy) * height / 2) for jx, jy in series)
    if all(jx == 0 and jy == 0 for jx, jy in series):
        return {"status": "validated" if clean and len(series) >= 8 else "candidate", "kind": "absent_in_observed_path", "frames": len(series),
                "evidence": ["the projection's offset terms are zero in all %d still frames" % len(series)]}
    if len(set(series)) == 1:
        return {"status": "candidate", "kind": "constant_offset", "offset": list(series[0]),
                "evidence": ["a constant off-centre projection in %d still frames: not a jitter" % len(series)]}
    period = _period(series)
    sub_pixel = pixels <= 1.0 + 1e-3
    status = "validated" if clean and sub_pixel and period and len(series) >= 2 * period else "candidate"
    return {"status": status, "kind": "projection_jitter", "period": period, "max_pixels": pixels, "frames": len(series),
            "sequence_ndc": [list(pair) for pair in series[:period or 16]], "where": {"cbuf": proj["cbuf"], "offset": proj["offset"], "layout": proj["layout"]},
            "evidence": ["the projection's offset terms change every still frame, at most %.3f px, %s"
                         % (pixels, "period %d" % period if period else "no period inside %d frames" % len(series))]}


# ---------------------------------------------------------------------------------------------------------------------
# depth, motion vectors


def _depth_votes(session, scene):
    compare = collections.Counter()
    clears = collections.Counter()
    for number, pass_ in scene["per_frame"].items():
        for draw in pass_["draws"]:
            if draw.get("dt") and draw.get("dw"):
                compare[draw.get("df")] += 1
        depth_image = next(att["i"] for att in pass_["ev"]["att"] if att["slot"] == 8)
        target = None
        for line in session.frames[number]["lines"]:
            if line.get("op") == "set_rt":
                target = (line.get("depth") or {}).get("i")
            elif line.get("op") == "clear_ds" and line.get("depth_mask") and target == depth_image and line.get("depth") is not None:
                clears[line["depth"]] += 1
    return compare, clears


def find_depth(session, scene, camera, clean):
    if not scene.get("per_frame"):
        return {"status": "unknown", "evidence": ["no scene pass"]}
    compare, clears = _depth_votes(session, scene)
    votes = []
    evidence = []
    if compare:
        func = compare.most_common(1)[0][0]
        if func in COMPARE_REVERSED or func in COMPARE_STANDARD:
            votes.append("reversed" if func in COMPARE_REVERSED else "standard")
        evidence.append("depth compare of the scene's depth-writing draws: VkCompareOp %s" % func)
    if clears:
        value = clears.most_common(1)[0][0]
        if value in (0.0, 1.0):
            votes.append("reversed" if value == 0.0 else "standard")
        evidence.append("the depth target is cleared to %g" % value)
    proj = camera.get("projection")
    if proj:
        votes.append("reversed" if proj["b"] > 0 and abs(proj["a"]) < 0.01 else "standard")
        evidence.append("projection depth terms a=%g b=%g" % (proj["a"], proj["b"]))
    samples = [texel[0] for record in session.samples.get(scene["depth_image"], ()) for texel in (session.texels(record) or ())]
    if samples:
        evidence.append("%d depth texels sampled, %.6f .. %.6f" % (len(samples), min(samples), max(samples)))
    if not votes:
        status, convention = "unknown", None
    elif len(set(votes)) > 1:
        status, convention = "candidate", "conflicting"
    else:
        status, convention = ("validated" if len(votes) >= 2 and clean else "candidate"), votes[0]
    return {"status": status, "image": scene["depth_image"], "format": scene["depth_format"], "size": scene["size"], "convention": convention, "evidence": evidence}


REST_SHARE = 0.9      # at rest, this share of a still frame's texels is within the rest spread
MOTION_FLOOR = 1e-4
NOISE_MARGIN = 4.0    # a texel moves when it is this many rest spreads away from the rest value


def temporal_reads(session, temporal):
    """(image, frame) -> the version of the image the temporal pass read in that frame."""
    shader = temporal.get("fs")
    reads = {}
    for frame in complete_frames(session) if shader else ():
        for pass_ in frame["passes"]:
            if pass_fs(pass_) == shader:
                reads.update({(image, frame["f"]): version for image, version in pass_reads(pass_)})
    return reads


def _temporal_inputs(session, scene, temporal, reads):
    """Images the temporal pass reads that can hold motion in two channels: not its own targets (its history), not the scene colour."""
    shader = temporal.get("fs")
    own = {att["i"] for frame in complete_frames(session) for pass_ in frame["passes"] if pass_fs(pass_) == shader for att in pass_["ev"].get("att", ())}
    images = []
    for image in sorted({image for image, _ in reads}):
        res = session.res.get(image)
        info = FORMATS.get(res["fmt"]) if res else None
        if info and info[1] >= 2 and (info[2] in TEXEL_UNITS or info[2] in TEN_BIT_RED_SHIFT) and image not in own and image != scene.get("color_image"):
            images.append(image)
    return images


def _frame_texels(session, images, frames, reads):
    """frame -> the first two channels of the role's image: of the version the temporal pass read, or else of the last version sampled in the frame."""
    chosen = {}
    for image in images:
        for record in session.samples.get(image, ()):
            frame = record["f"]
            if frame not in frames or reads.get((image, frame), record["v"]) != record["v"]:
                continue
            if frame not in chosen or record["v"] > chosen[frame]["v"]:
                chosen[frame] = record
    texels = {frame: session.texels(record) for frame, record in chosen.items()}
    return {frame: [texel[:2] for texel in values] for frame, values in texels.items() if values}


def _motion_roles(session, scene, frames, inputs):
    """Candidates by role: (format, the shader that writes the target, slot, size against the scene's). A dynamic resolution makes a target anew under another id."""
    roles = {}
    placed = set()
    for frame in frames:
        scene_pass = scene.get("per_frame", {}).get(frame["f"])
        for pass_ in frame["passes"]:
            for att in pass_["ev"].get("att", ()):
                image = att["i"]
                if image in placed or not (att["fmt"] in TWO_CHANNEL or image in inputs):
                    continue
                placed.add(image)
                key = (att["fmt"], pass_fs(pass_), att["slot"], round(scene_pass["ev"]["w"] / att["w"])) if scene_pass else ("image", image)
                role = roles.setdefault(key, {"image": image, "images": [], "format": format_name(att["fmt"]), "fmt": att["fmt"], "size": [att["w"], att["h"]]})
                role["images"].append(image)
    for image in sorted(set(inputs) - placed):   # read by the temporal pass, written in no recorded pass
        res = session.res[image]
        roles[("image", image)] = {"image": image, "images": [image], "format": format_name(res["fmt"]), "fmt": res["fmt"], "size": [res["w"], res["h"]]}
    return list(roles.values())


def _screen_shaped(size, scene_size):
    """A picture of the screen has the scene's shape, whatever its scale."""
    if not (scene_size and scene_size[0] and scene_size[1] and size[1]):
        return True
    return abs(size[0] * scene_size[1] / (size[1] * scene_size[0]) - 1.0) <= 0.03


def _away(texels, rest):
    return [max(abs(first - rest[0]), abs(second - rest[1])) for first, second in texels]


def _rest_spread(still, rest):
    """How far from the rest value REST_SHARE of a still frame's texels reach. The middle frame decides, so one disturbed frame does not."""
    reach = []
    for texels in still.values():
        ordered = sorted(_away(texels, rest))
        reach.append(ordered[max(0, math.ceil(REST_SHARE * len(ordered)) - 1)])
    return statistics.median_low(reach)


def classify_motion(session, images, phases, reads, steady_object):
    """(kind, why, details) for a role's first two channels, from its texels in the still, turning and object segments."""
    still = _frame_texels(session, images, phases[STILL], reads)
    if not still:
        return "unverified", "no texel sample, in a still frame, of the version that is read", {}
    rest = collections.Counter(texel for texels in still.values() for texel in texels).most_common(1)[0][0]
    spread = _rest_spread(still, rest)
    moving_from = max(MOTION_FLOOR, NOISE_MARGIN * spread)

    def segment(frames):
        away = [value for texels in _frame_texels(session, images, frames, reads).values() for value in _away(texels, rest)]
        if not away:
            return None, 0.0, 0.0
        moving = [value for value in away if value > moving_from]
        return len(moving) / len(away), max(moving, default=0.0), statistics.median(away)

    disturbed, _, _ = segment(phases[STILL])
    turn, turn_peak, turn_middle = segment(phases[ROTATE])
    walk, _, _ = segment(phases[WALK])
    obj, obj_peak, _ = segment(steady_object)
    details = {"zero": list(rest), "rest_spread": spread, "still_constant": 1.0 - disturbed, "rotate_coverage": turn, "walk_coverage": walk, "object_coverage": obj,
               "peak": max(turn_peak, obj_peak)}
    if spread > MOTION_FLOOR and turn is None:
        return "unverified", "its texels vary while nothing moves, and no sample from the turning segment tells noise from content", details
    if spread > MOTION_FLOOR and turn_middle <= moving_from:
        return "rejected", "its texels vary while nothing moves about as much as while the camera turns (%.3g against %.3g): not a motion buffer" % (spread, turn_middle), details
    if turn is None:
        return "unverified", "at rest while still, but no texel sample while the camera turned", details
    if turn >= 0.6:
        if obj is None:
            missing = "the camera also moved in the object segment" if phases[OBJECT] - steady_object else "no sample from the object segment"
            return "native_camera_only", "covers the screen while the camera turns; %s, so object motion is unverified" % missing, details
        if obj > 0:
            return "native_dense", "covers the screen while the camera turns and moves on part of it while only an object moves", details
        return "native_camera_only", "covers the screen while the camera turns, and stays at rest in the object segment", details
    if turn < 0.1:
        if (obj or 0) > 0 or turn > 0:
            return "native_object_only", "stays at rest for most of the screen while the camera turns; only some texels move", details
        return "rejected", "at rest in every segment: not a motion buffer in the observed path", details
    return "native_split", "moves on part of the screen (%.0f%%) while the camera turns" % (100 * turn), details


def _motion_units(fmt, rest, peak):
    kind = FORMATS.get(fmt, ("", 0, ""))[2]
    if (kind.startswith("unorm") or kind in TEN_BIT_RED_SHIFT) and max(rest) == 0.0:
        return "magnitude_only"
    return "pixels" if peak > 1.5 else "fraction_of_screen_or_ndc"


MOTION_ORDER = ["native_dense", "native_split", "native_camera_only", "native_object_only", "unverified", "rejected"]


def find_motion(session, scene, temporal, previous, integrity):
    frames = complete_frames(session)
    phases = collections.defaultdict(set)
    for frame in frames:
        phases[session.phase.get(frame["f"], "track")].add(frame["f"])
    moved_sets = {item["set"] for item in integrity["sets"] if (item.get("motion") or [0, 0, 0])[2] == 1}
    steady_object = {frame for frame in phases[OBJECT] if session.set_of.get(frame) not in moved_sets}   # an object segment testifies only with the camera at rest
    reads = temporal_reads(session, temporal)
    read_images = {image for image, _ in reads}
    results = []
    for info in _motion_roles(session, scene, frames, _temporal_inputs(session, scene, temporal, reads)):   # what the temporal pass reads is judged whatever its format
        if _screen_shaped(info["size"], scene.get("size")):
            kind, why, details = classify_motion(session, info["images"], phases, reads, steady_object)
        else:
            kind, why, details = "rejected", "%dx%d is not the scene's shape: not a picture of the screen" % tuple(info["size"]), {}
        if "peak" in details:
            details["units"] = _motion_units(info["fmt"], details["zero"], details["peak"])
        results.append(dict(info, kind=kind, why=why, read_by_temporal=bool(read_images & set(info["images"])), **details))
    results.sort(key=lambda item: MOTION_ORDER.index(item["kind"]))
    told = ["image %s%s (%s%s): %s" % (item["image"], " and %d more ids of the same target" % (len(item["images"]) - 1) if len(item["images"]) > 1 else "", item["format"],
                                       ", read by the temporal pass" if item["read_by_temporal"] else "", item["why"]) for item in results]
    capped = "validated" if integrity["clean"] else "candidate"
    if results and results[0]["kind"] not in ("rejected", "unverified"):
        best = results[0]
        if best.get("units") == "magnitude_only":
            told.append("image %s: unsigned and at rest at 0, so the two channels hold magnitudes; the direction is in another channel or in the game's decode" % best["image"])
        return {"status": capped, "kind": best["kind"], "image": best["image"], "format": best["format"], "size": best["size"], "candidates": results, "evidence": told}
    if any(item["kind"] == "unverified" for item in results):
        return {"status": "candidate", "kind": "unverified", "candidates": results, "evidence": told}
    if not integrity["detail_frames"]:
        return {"status": "unknown", "kind": "not_observed", "candidates": results, "evidence": ["no frame was recorded in full"] + told}
    if temporal.get("status") in ("validated", "candidate") and previous.get("previous"):
        return {"status": "candidate", "kind": "shader_computed", "candidates": results,
                "evidence": ["no motion target, but a temporal pass exists and last frame's matrix is passed to stage %s: motion is likely computed from depth in the shader"
                             % previous["previous"]["stage"]] + told}
    return {"status": capped, "kind": "absent_in_observed_path", "candidates": results,
            "evidence": ["no image behaves as motion in the recorded frames"] + told}


# ---------------------------------------------------------------------------------------------------------------------
# temporal resolve, upscale, colour, HUD, resolution, resets, native DLSS


def find_temporal(session, clean):
    """A pass that reads what the same shader wrote in an earlier frame: an accumulation (TAA, temporal upscale)."""
    seen = collections.defaultdict(list)
    cross = 0
    for frame in complete_frames(session):
        for pass_ in frame["passes"]:
            shader = pass_fs(pass_)
            reads = pass_reads(pass_)
            for key in reads:
                producer = origin(session, key)
                if not producer or producer["f"] >= frame["f"] or producer["kind"] != "pass" or producer["pass"] is None:
                    continue
                cross += 1
                if pass_fs(producer["pass"]) == shader:
                    now = [k[0] for k in reads if (session.prod.get(k) or {}).get("f") == frame["f"]]
                    seen[shader].append({"f": frame["f"], "pass": pass_["index"], "history": key[0], "inputs_this_frame": now,
                                         "output": [att["i"] for att in pass_["ev"]["att"]], "size": [pass_["ev"]["w"], pass_["ev"]["h"]]})
    if not seen:
        why = "%d reads of an earlier frame's image, none by the shader that wrote it" % cross if cross else "no pass reads an image written in an earlier frame"
        return {"status": "unknown", "evidence": [why], "passes": []}
    shader, uses = max(seen.items(), key=lambda item: len(item[1]))
    frames = sorted({use["f"] for use in uses})
    consecutive = any(b == a + 1 for a, b in zip(frames, frames[1:]))
    return {"status": "validated" if consecutive and clean else "candidate", "fs": shader, "frames": len(frames), "size": uses[0]["size"],
            "history_image": uses[0]["history"], "inputs_this_frame": uses[0]["inputs_this_frame"], "output": uses[0]["output"], "pass_index": uses[0]["pass"],
            "passes": [{"fs": key, "frames": len({u["f"] for u in value})} for key, value in seen.items()],
            "evidence": ["fragment shader %s reads its own earlier output in %d capture frames%s" % (shader, len(frames), "" if consecutive else " (never in two consecutive frames)")]}


def find_upscale(session, clean):
    seen = collections.defaultdict(list)
    aside = collections.Counter()
    for frame in complete_frames(session):
        on_the_way = {step["pass_index"] for step in _chain_from_screen(session, frame) if "pass_index" in step} if frame["present"] else set()
        for pass_ in frame["passes"]:
            if not is_fullscreen(pass_):
                continue
            inputs = [session.res.get(key[0]) for key in pass_reads(pass_) if (session.prod.get(key) or {}).get("kind") in ("pass", "dispatch", "copy", "dlss")]
            inputs = [res for res in inputs if res]
            if not inputs:
                continue
            widest = max(inputs, key=lambda res: res["w"] * res["h"])
            ev = pass_["ev"]
            if ev["w"] * ev["h"] <= widest["w"] * widest["h"] * 1.05:
                continue
            if pass_["index"] not in on_the_way or not _screen_shaped([widest["w"], widest["h"]], [ev["w"], ev["h"]]):   # an effect's buffer, or no picture at all
                aside[pass_fs(pass_)] += 1
                continue
            seen[pass_fs(pass_)].append({"f": frame["f"], "from": [widest["w"], widest["h"]], "to": [ev["w"], ev["h"]], "pass": pass_["index"]})
    left_out = ["%d other shaders enlarge a buffer that is not on the way to the screen or not of the picture's shape: left out" % len(aside)] if aside else []
    if not seen:
        return {"status": "unknown", "evidence": ["no full-screen pass on the way to the screen writes a larger target than it reads"] + left_out, "steps": []}
    steps = [{"fs": shader, "from": uses[0]["from"], "to": uses[0]["to"], "from_sizes": sorted({tuple(use["from"]) for use in uses}), "frames": len({use["f"] for use in uses}),
              "pass_index": uses[0]["pass"]} for shader, uses in seen.items()]
    steps.sort(key=lambda step: step["from"][0] * step["from"][1])
    status = "validated" if clean and all(step["frames"] >= 2 for step in steps) else "candidate"
    told = ["%s: %dx%d -> %dx%d in %d frames%s" % (s["fs"], s["from"][0], s["from"][1], s["to"][0], s["to"][1], s["frames"],
                                                   " (%d input sizes, from %dx%d)" % ((len(s["from_sizes"]),) + s["from_sizes"][0]) if len(s["from_sizes"]) > 1 else "") for s in steps]
    return {"status": status, "steps": steps, "evidence": told + left_out}


def _chain_from_screen(session, frame):
    """The passes behind the presented image, newest first, following each pass's largest input of the same frame."""
    chain = []
    key = (frame["present"]["i"], frame["present"]["v"])
    while key in session.prod and len(chain) < 64:
        producer = session.prod[key]
        if producer["kind"] != "pass" or producer["pass"] is None or producer["f"] != frame["f"]:
            chain.append({"kind": producer["kind"], "image": key[0]})
            break
        pass_ = producer["pass"]
        target = next(att for att in pass_["ev"]["att"] if att["i"] == key[0])
        chain.append({"kind": "pass", "pass_index": pass_["index"], "fs": pass_fs(pass_), "image": key[0], "version": target["v"], "fmt": target["fmt"],
                      "format": format_name(target["fmt"])})
        inputs = [k for k in pass_reads(pass_) if (session.prod.get(k) or {}).get("f") == frame["f"] and k[0] != key[0]]
        if target["load"] == LOAD_OP_LOAD and (not inputs or _draws_on_top(pass_, key[0])):
            key = (key[0], target["v"] - 1)   # blended onto what the image already held: the picture is underneath, not in a texture
            continue
        if not inputs:
            break
        key = max(inputs, key=lambda k: (session.res.get(k[0]) or {}).get("w", 0) * (session.res.get(k[0]) or {}).get("h", 0))
    return chain


def find_colour(session, scene):
    """Where the picture leaves floating point on its way to the screen."""
    hdr = scene.get("color_fmt") in HDR_FORMATS
    for frame in reversed(complete_frames(session)):
        if not frame["present"] or not frame["mark"].get("detail") or frame["f"] not in scene.get("per_frame", {}):
            continue
        chain = _chain_from_screen(session, frame)
        tonemap = None
        for later, earlier in zip(chain, chain[1:]):
            if later.get("fmt") not in HDR_FORMATS and earlier.get("fmt") in HDR_FORMATS:
                tonemap = later
        return {"status": "observed" if chain else "unknown", "chain_from_screen": chain, "scene_is_hdr": hdr, "tonemap": tonemap,
                "evidence": ["frame %d, from the screen back: %s%s" % (frame["f"], " <- ".join(c.get("format", c["kind"]) for c in chain[:8]),
                                                                     " <- ... (%d more)" % (len(chain) - 8) if len(chain) > 8 else "")]}
    return {"status": "unknown", "evidence": ["no fully recorded frame with both a present and a scene pass"], "chain_from_screen": [], "scene_is_hdr": hdr, "tonemap": None}


FINAL_PASSES = 2   # full-screen passes that may follow the HUD: the scale and the conversion to the screen


def _draws_on_top(pass_, image):
    """A pass that loads the image and blends onto it from its first draw on."""
    target = next(att for att in pass_["ev"]["att"] if att["i"] == image)
    return not is_fullscreen(pass_) and target["load"] == LOAD_OP_LOAD and bool(pass_["draws"]) and bool(pass_["draws"][0].get("be"))


def _hud_text(kind, detail):
    if kind == "no_hud_seen":
        return "no run of blended draws on the picture behind the presented image"
    if kind == "mixed_in_pass":
        return "blended draws share pass %s with earlier draws: no image without the HUD exists in the observed path" % detail["hud_pass"]
    after = " and before the final full-screen pass %s" % ", ".join(str(index) for index in detail["final_passes"]) if detail["final_passes"] else ""
    return ("the HUD is drawn by its own passes (%s) on image %s, after pass %s%s: the image version before them has no HUD"
            % (", ".join(str(index) for index in detail["hud_passes"]), detail["image"], detail["hudless_pass"], after))


def find_hud(session, clean):
    """Blended draws on the picture after its last full-screen pass: where the picture is still without them."""
    votes = collections.Counter()
    details = {}
    for frame in complete_frames(session):
        chain = _chain_from_screen(session, frame) if frame["present"] else []
        steps = [(frame["passes"][step["pass_index"]], step["image"]) for step in chain if "pass_index" in step]   # the chain can end at a pass of an earlier frame
        if not chain or "pass_index" not in chain[0]:
            continue
        final = 0
        while final < min(FINAL_PASSES, len(steps)) and is_fullscreen(steps[final][0]):
            final += 1
        if final == len(steps) and not frame["mark"].get("detail"):   # without the frame's texture bindings the picture cannot be followed behind a full-screen pass
            continue
        last, image = steps[final] if final < len(steps) else (None, None)
        blended = [draw for draw in last["draws"] if draw.get("be")] if last else []
        if len(blended) < 3 or is_fullscreen(last):
            votes["no_hud_seen"] += 1
            continue
        if not _draws_on_top(last, image):
            votes["mixed_in_pass"] += 1
            details["mixed_in_pass"] = {"image": image, "hud_pass": last["index"], "first_blended_draw": last["draws"].index(blended[0]), "hud_draws": len(blended)}
            continue
        run = [last]
        for pass_, under in steps[final + 1:]:   # a HUD drawn in several passes: back to the first of them
            if under != image or not _draws_on_top(pass_, image):
                break
            run.append(pass_)
        first = next(att for att in run[-1]["ev"]["att"] if att["i"] == image)
        producer = session.prod.get((image, first["v"] - 1))
        votes["separate_pass"] += 1
        details["separate_pass"] = {"image": image, "hud_pass": run[-1]["index"], "hud_passes": sorted(pass_["index"] for pass_ in run), "hud_draws": sum(len(pass_["draws"]) for pass_ in run),
                                    "final_passes": sorted(pass_["index"] for pass_, _ in steps[:final]), "hudless_version": first["v"] - 1,
                                    "hudless_written_by": producer["kind"] if producer else "unknown",
                                    "hudless_pass": producer["pass"]["index"] if producer and producer.get("pass") else None}
    if not votes:
        return {"status": "unknown", "evidence": ["no complete frame whose presented image a recorded pass wrote"]}
    kind, count = votes.most_common(1)[0]
    detail = details.get(kind, {})
    if kind == "no_hud_seen":
        status = "observed"
    else:
        status = "validated" if clean and count >= 2 and kind == "separate_pass" else "candidate"
    return dict(detail, status=status, kind=kind, frames=count, evidence=["%s (%d frames)" % (_hud_text(kind, detail), count)])


def find_resolution(session):
    sizes = collections.Counter()
    viewports = collections.Counter()
    presents = collections.Counter()
    for line in session.track:
        if line.get("scene", [0])[0]:
            sizes[tuple(line["scene"][:2])] += 1
            if line.get("vp"):
                viewports[(round(line["vp"][2]), round(line["vp"][3]))] += 1
        if line.get("present", [0])[0]:
            presents[tuple(line["present"])] += 1
    if not sizes:
        return {"status": "unknown", "evidence": ["no present with a scene-sized depth pass"]}
    kind = "dynamic_target_size" if len(sizes) > 1 else ("dynamic_viewport" if len(viewports) > 1 else "fixed")
    return {"status": "observed", "kind": kind, "scene_sizes": [{"size": list(k), "frames": v} for k, v in sizes.most_common(8)],
            "viewports": [{"size": list(k), "frames": v} for k, v in viewports.most_common(8)],
            "present_sizes": [{"size": list(k), "frames": v} for k, v in presents.most_common(4)],
            "evidence": ["%d scene sizes and %d viewport sizes over %d presents" % (len(sizes), len(viewports), len(session.track))]
            + (["scene sizes: " + ", ".join("%dx%d in %d presents" % (k[0], k[1], v) for k, v in sizes.most_common(8))] if len(sizes) > 1 else [])}


def find_resets(session):
    pairs = list(zip(session.track, session.track[1:]))
    cuts = sum(1 for a, b in pairs if a.get("sig") != b.get("sig"))
    size_changes = sum(1 for a, b in pairs if a.get("scene") != b.get("scene") and a.get("scene", [0])[0] and b.get("scene", [0])[0])
    dlss_resets = sum(line.get("dlss", {}).get("resets", 0) for line in session.track)
    return {"status": "observed" if session.track else "unknown", "pass_set_changes": cuts, "scene_size_changes": size_changes, "native_dlss_resets": dlss_resets,
            "evidence": ["%d changes of the pass set, %d scene size changes, %d resets asked by the game's own DLSS call" % (cuts, size_changes, dlss_resets)]}


DLSS_ROLES = ("color", "depth", "motion", "output", "bias", "exposure")


def find_native_dlss(session):
    calls = [line for frame in session.frames.values() for line in frame["lines"] if line.get("op") == "dlss"]
    tracked = [line["dlss"] for line in session.track if line.get("dlss")]
    if not calls and not tracked:
        return {"status": "not_applicable", "evidence": ["the game made no DLSS call (NVN2 OP_DLSS) in this run"]}
    out = {"status": "observed", "frames_with_calls": len(tracked), "evidence": []}
    if tracked:
        sizes = collections.Counter((tuple(t["in"]), tuple(t["out"])) for t in tracked)
        jitters = [tuple(t["jitter"]) for t in tracked]
        out["sizes"] = [{"in": list(k[0]), "out": list(k[1]), "frames": v} for k, v in sizes.most_common(6)]
        out["jitter_distinct"] = len(set(jitters))
        out["jitter_period"] = _period(jitters[:64]) if len(set(jitters)) > 1 else None
        out["evidence"].append("%d presents with a call; %d input/output size pairs; %d distinct jitters" % (len(tracked), len(sizes), len(set(jitters))))
    if calls:
        call = calls[-1]
        out["call"] = {name: call.get(name) for name in ("in", "out", "mv", "jitter", "pre_exposure", "flags", "reset", "view_info", "base")}
        out["inputs"] = {name: {"image": call[name].get("i"), "size": [call[name].get("w"), call[name].get("h")]} for name in DLSS_ROLES if call.get(name)}
        out["results"] = dict(collections.Counter(str(line.get("result")) for frame in session.frames.values() for line in frame["lines"] if line.get("k") == "dlss_result"))
        out["evidence"].append("its inputs in a capture frame: %s" % ", ".join("%s=image %s" % (k, v["image"]) for k, v in out["inputs"].items()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# shader listings (the recompiler's IR text, nvn2_ir_<key>.txt)


IR_LINE = re.compile(r"^\[[0-9a-f]+\]\s+(?:(%\d+)\s*=\s*)?([A-Za-z0-9]+)\s*(.*?)(?:\s*\(uses: \d+\))?\s*$")


def _constant_read(op, args):
    if op.startswith("GetCbuf") and len(args) >= 2 and args[0].startswith("#") and args[1].startswith("#"):
        return (int(args[0][1:]), int(args[1][1:]))
    return None


def _reach(defs, roots):
    """Constant-buffer words that the given values are computed from."""
    words = set()
    seen = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        op, args = defs[name]
        word = _constant_read(op, args)
        if word:
            words.add(word)
        stack.extend(arg for arg in args if arg.startswith("%"))
    return words


def parse_ir(text):
    """What a shader reads and writes: constant-buffer words, texture sample count, and which words reach the position."""
    defs = {}
    outputs = collections.defaultdict(list)
    samples = 0
    cbuf_reads = set()
    dynamic_cbuf = set()
    for line in text.splitlines():
        match = IR_LINE.match(line)
        if not match:
            continue
        result, op, rest = match.groups()
        args = re.findall(r"[%#]-?\d+", rest)
        if result:
            defs[result] = (op, args)
        values = [arg for arg in args if arg.startswith("%")]
        if op.startswith("GetCbuf"):
            word = _constant_read(op, args)
            if word:
                cbuf_reads.add(word)
            elif args and args[0].startswith("#"):
                dynamic_cbuf.add(int(args[0][1:]))
        elif op.startswith("ImageSample") or op in ("ImageFetch", "ImageGather", "ImageGatherDref"):
            samples += 1
        elif op == "SetAttribute":
            outputs["position" if rest.split(",")[0].strip().startswith("Position") else "attribute"].extend(values)
        elif op in ("SetFragColor", "SetFragDepth"):
            outputs["color"].extend(values)
    return {"cbuf_reads": cbuf_reads, "dynamic_cbuf": dynamic_cbuf, "samples": samples, "position_words": _reach(defs, outputs["position"]),
            "color_words": _reach(defs, outputs["color"]), "writes_position": bool(outputs["position"])}


def load_ir(ir_dir, key):
    if not key or not ir_dir:
        return None
    path = Path(ir_dir) / ("nvn2_ir_%s.txt" % key)
    if not path.is_file():
        return None
    return parse_ir(path.read_text(encoding="utf-8", errors="replace"))


def check_camera_with_ir(camera, ir_dir):
    """Does the vertex shader's position really depend on the words where the matrices were found?"""
    notes = []
    for name, size in (("projection", 64), ("view", 48)):
        found = camera.get(name)
        if not found:
            continue
        ir = load_ir(ir_dir, found.get("vs"))
        if ir is None:
            found["shader_use"] = "no_listing"
            continue
        inside = [word for word in ir["position_words"] if word[0] == found["cbuf"] and found["offset"] <= word[1] < found["offset"] + size]
        if inside:
            found["shader_use"] = "reaches_position"
            notes.append("%s: %d of its words reach the vertex position in the shader listing" % (name, len(inside)))
        elif found["cbuf"] in ir["dynamic_cbuf"]:
            found["shader_use"] = "indexed_reads"
        else:
            found["shader_use"] = "not_read_for_position"
            if found["status"] == "validated":
                found["status"] = "candidate"
            notes.append("%s: the shader listing does not read these words for the position: lowered to candidate" % name)
    if camera.get("status") == "validated" and any(camera[name] and camera[name]["status"] != "validated" for name in ("projection", "view")):
        camera["status"] = "candidate"
    return notes


# ---------------------------------------------------------------------------------------------------------------------
# cards


def _is(finding, *statuses):
    return finding.get("status") in statuses


def _insertion_candidates(temporal, upscale):
    out = []
    if _is(temporal, "validated", "candidate"):
        out.append({"where": "replace the temporal pass", "fs": temporal["fs"], "pass_index": temporal["pass_index"], "inputs": temporal["inputs_this_frame"],
                    "output": temporal["output"], "status": temporal["status"]})
    for step in upscale.get("steps", ()):
        out.append({"where": "replace the upscale pass", "fs": step["fs"], "pass_index": step["pass_index"], "from": step["from"], "to": step["to"], "status": upscale["status"]})
    return out


def build_cards(f, integrity):
    """What each DLSS feature needs, what the recording gave, and whether an implementation can start from it."""
    scene, camera, depth, motion, jitter, hud, native = f["scene"], f["camera"], f["depth"], f["motion"], f["jitter"], f["hud"], f["native_dlss"]
    insertion = _insertion_candidates(f["temporal"], f["upscale"])
    verified = [item for item in insertion if item["status"] == "validated"]
    dense = motion.get("kind") == "native_dense" and _is(motion, "validated")

    def readiness(missing):
        if not integrity["clean"] or not integrity["detail_frames"]:
            return "unverified"
        return "blocked" if missing else "ready_for_implementation"

    missing_sr = []
    if not _is(scene, "validated"):
        missing_sr.append("scene pass")
    if not _is(depth, "validated"):
        missing_sr.append("depth convention")
    if not dense:
        missing_sr.append("dense motion vectors (%s)" % motion.get("kind", "unknown"))
    if jitter.get("kind") != "projection_jitter" or not _is(jitter, "validated"):
        missing_sr.append("sub-pixel jitter (%s)" % jitter.get("kind", "unknown"))
    if not verified:
        missing_sr.append("a verified insertion point")
    if native.get("status") == "observed":
        sr = {"readiness": "ready_for_implementation" if integrity["clean"] else "unverified", "path": "the game's own DLSS call (NVN2): its inputs are named by the game", "missing": []}
    else:
        sr = {"readiness": readiness(missing_sr), "path": "insert in place of the game's temporal or upscale pass", "missing": missing_sr}
    missing_fg = []
    if not _is(depth, "validated"):
        missing_fg.append("depth convention")
    if not dense:
        missing_fg.append("dense motion vectors (%s)" % motion.get("kind", "unknown"))
    recommended_fg = []   # frame generation runs without an image free of the HUD; with one, the HUD does not smear
    if hud.get("kind") == "mixed_in_pass":
        recommended_fg.append("an image without the HUD")
    elif hud.get("kind") == "separate_pass" and not _is(hud, "validated"):
        recommended_fg.append("the HUD boundary (seen, not verified)")
    if not _is(camera, "validated"):
        missing_fg.append("camera matrices")
    fg = {"readiness": readiness(missing_fg), "missing": missing_fg, "recommended": recommended_fg, "hudless": hud.get("kind")}
    common = {"scene_size": scene.get("size"), "scene_format": scene.get("color_format"), "depth": depth.get("convention"), "resolution": f["resolution"].get("kind"),
              "camera": camera.get("status"), "previous_matrix": f["previous"].get("status"), "colour": "hdr" if f["colour"].get("scene_is_hdr") else "sdr_or_unknown"}
    return {"common": common, "sr_dlaa": sr, "fg": fg}, insertion, not verified and native.get("status") != "observed"


# ---------------------------------------------------------------------------------------------------------------------
# driver and report


NO_SCENE = {"per_frame": {}, "size": [0, 0], "color_image": None, "color_fmt": None, "depth_image": None, "depth_format": None}
NO_CAMERA = {"projection": None, "view": None, "blocks_by_frame": {}, "projection_hits": {}}


def analyze(session, ir_dir=None):
    integrity = check_integrity(session)
    build_graph(session)
    clean = integrity["clean"]
    failed = []

    def rule(name, fallback, function, *args):
        """One rule's failure on an unexpected recording must not cost the others: it is reported and the rule reads unknown."""
        try:
            return function(*args)
        except (KeyError, TypeError, ValueError, IndexError, StopIteration, struct.error, ZeroDivisionError) as error:
            failed.append("rule %s failed on this recording: %s: %s" % (name, type(error).__name__, error))
            return dict(fallback, status="unknown", evidence=[failed[-1]])

    f = {}
    f["native_dlss"] = rule("native_dlss", {}, find_native_dlss, session)
    f["scene"] = rule("scene", NO_SCENE, find_scene, session)
    if f["scene"]["status"] == "validated" and not clean:
        f["scene"]["status"] = "candidate"
    f["camera"] = rule("camera", NO_CAMERA, find_camera, session, f["scene"], clean)
    f["jitter"] = rule("jitter", {}, find_jitter, session, f["scene"], f["camera"], clean)
    f["camera"]["evidence"].extend(rule("camera_ir", {}, check_camera_with_ir, f["camera"], ir_dir or session.dir) if f["camera"]["projection"] or f["camera"]["view"] else [])
    if (session.manifest or {}).get("module") == "sw2" and f["native_dlss"]["status"] == "observed" and f["camera"]["status"] != "validated":
        combined = rule("combined_camera", {}, find_combined_camera, session, ir_dir or session.dir, clean)
        if "camera" in combined:
            combined["camera"]["blocks_by_frame"] = f["camera"]["blocks_by_frame"]
            f.update(combined)
    f["previous"] = rule("previous", {}, find_previous, session, f["camera"], clean)
    f["depth"] = rule("depth", {}, find_depth, session, f["scene"], f["camera"], clean)
    f["temporal"] = rule("temporal", {"passes": []}, find_temporal, session, clean)
    f["motion"] = rule("motion", {"kind": "unverified", "candidates": []}, find_motion, session, f["scene"], f["temporal"], f["previous"], integrity)
    f["upscale"] = rule("upscale", {"steps": []}, find_upscale, session, clean)
    f["colour"] = rule("colour", {"chain_from_screen": [], "tonemap": None}, find_colour, session, f["scene"])
    f["hud"] = rule("hud", {}, find_hud, session, clean)
    f["resolution"] = rule("resolution", {}, find_resolution, session)
    f["resets"] = rule("resets", {}, find_resets, session)
    if failed:
        integrity["notes"].extend(failed)
        integrity["clean"] = False
    aliases = find_aliases(session)
    targets = {att["i"] for frame in complete_frames(session) for p in frame["passes"] for att in p["ev"].get("att", ())}
    f["aliases"] = {"status": "observed", "pairs": len(aliases), "on_render_targets": [list(pair) for pair in aliases if pair[0] in targets or pair[1] in targets][:32],
                    "evidence": ["%d image pairs share guest memory; a write to one changes the other without a recorded write" % len(aliases)]}
    for value in f.values():
        for private in ("per_frame", "blocks_by_frame", "projection_hits"):
            value.pop(private, None)
    cards, insertion, no_verified = build_cards(f, integrity)
    manifest = session.manifest or {}
    coverage = {"presents": len(session.track), "capture_frames": integrity["frames"], "detail_frames": integrity["detail_frames"],
                "sample_skips": dict(session.sample_skips), "shader_listings": sum(1 for r in session.ir.values() if r.get("ok"))}
    return {"schema": SCHEMA, "session": {key: manifest.get(key) for key in ("title", "module", "device", "built", "sdk_nvn2", "scale2x")},
            "integrity": integrity, "coverage": coverage, "findings": f, "cards": cards, "insertion_candidates": insertion, "no_verified_insertion": no_verified}


STATUS_KO = {"validated": "검증됨", "observed": "관측됨", "candidate": "후보", "unknown": "미확인", "not_applicable": "해당 없음"}
READY_KO = {"ready_for_implementation": "구현 착수 가능", "blocked": "막힘", "unverified": "미검증"}
TITLES_KO = [("native_dlss", "게임 자체 DLSS 호출"), ("scene", "장면 패스"), ("camera", "카메라 행렬"), ("previous", "이전 프레임 행렬"), ("jitter", "지터"),
             ("depth", "깊이"), ("motion", "모션 벡터"), ("temporal", "시간 누적 패스"), ("upscale", "업스케일 단계"), ("colour", "색 영역"), ("hud", "HUD 경계"),
             ("resolution", "해상도"), ("resets", "리셋"), ("aliases", "메모리를 공유하는 이미지")]


def write_report(profile, path):
    session, coverage, integrity, cards = profile["session"], profile["coverage"], profile["integrity"], profile["cards"]
    lines = ["# dlssmap 보고서", ""]
    lines.append("타이틀 %s, 모듈 %s, 장치 %s, 빌드 %s" % (session.get("title"), session.get("module"), session.get("device"), session.get("built")))
    lines.append("")
    lines.append("프레젠트 %d, 캡처 프레임 %d (전체 기록 %d), 셰이더 목록 %d"
                 % (coverage["presents"], coverage["capture_frames"], coverage["detail_frames"], coverage["shader_listings"]))
    lines += ["", "## 기록 상태", "", "깨끗함" if integrity["clean"] else "불완전: 아래 판정은 모두 후보 이하로 제한됨"]
    lines += ["- " + note for note in integrity["notes"]]
    lines += ["", "## 카드", ""]
    lines.append("- 공통: " + json.dumps(cards["common"], ensure_ascii=False))
    lines.append("- SR / DLAA: %s. 경로: %s. 부족한 것: %s" % (READY_KO[cards["sr_dlaa"]["readiness"]], cards["sr_dlaa"]["path"], ", ".join(cards["sr_dlaa"]["missing"]) or "없음"))
    lines.append("- FG: %s. 부족한 것: %s. 권장: %s"
                 % (READY_KO[cards["fg"]["readiness"]], ", ".join(cards["fg"]["missing"]) or "없음", ", ".join(cards["fg"]["recommended"]) or "없음"))
    lines += ["", "## 삽입 지점 후보", ""]
    if profile["no_verified_insertion"]:
        lines.append("검증된 삽입 지점 없음 (no_verified_insertion)")
    for item in profile["insertion_candidates"]:
        lines.append("- [%s] %s: 패스 %s, 셰이더 %s" % (STATUS_KO.get(item["status"], item["status"]), item["where"], item.get("pass_index"), item.get("fs")))
    lines += ["", "## 판정", ""]
    for key, title in TITLES_KO:
        finding = profile["findings"][key]
        kind = finding.get("kind") or finding.get("convention") or ""
        lines.append("### %s: %s%s" % (title, STATUS_KO.get(finding["status"], finding["status"]), " (%s)" % kind if kind else ""))
        lines += ["- " + text for text in finding.get("evidence", [])]
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze a dlssmap recording folder.")
    parser.add_argument("session", help="folder with dlssmap.jsonl, blobs.bin and samples.bin")
    parser.add_argument("--out", help="where report.md and profile.json go (default: the session folder)")
    parser.add_argument("--ir", help="folder with nvn2_ir_<key>.txt shader listings (default: the session folder)")
    args = parser.parse_args(argv)
    session = load_session(args.session)
    if session.problems:
        print("dlssmap: " + "; ".join(session.problems), file=sys.stderr)
        return 2
    profile = _plain(analyze(session, args.ir))
    out = Path(args.out or args.session)
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(profile, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(profile, out / "report.md")
    cards = profile["cards"]
    print("dlssmap: SR/DLAA %s, FG %s, record %s -> %s"
          % (cards["sr_dlaa"]["readiness"], cards["fg"]["readiness"], "clean" if profile["integrity"]["clean"] else "INCOMPLETE", out / "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
