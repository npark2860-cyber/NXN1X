"""Compare two NXN1X drawdiff v1 JSONL captures, one frame at a time."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile


ZERO_HASH = "0000000000000000"
STAGES = ("VA", "VS", "TCS", "TES", "GS", "FS")
MISSING = object()


class TraceError(ValueError):
    pass


class Trace:
    def __init__(self, stream, path):
        self.stream = stream
        self.path = path
        self.line = 0
        self.frames_read = 0
        self.draws_read = 0
        self.warnings = []
        self.partial = False
        self.header = self.read_record()
        if not self.header or self.header.get("kind") != "header":
            self.fail("missing drawdiff header")
        if self.header.get("version") != 1 or self.header.get("path") not in ("nvn", "emu"):
            self.fail("expected a version 1 NVN or EMU capture")
        for key, minimum in (("start", 0), ("count", 1)):
            if type(self.header.get(key)) is not int or self.header[key] < minimum:
                self.fail(f"invalid capture window {key}")

    def fail(self, message):
        raise TraceError(f"{self.path} (line {self.line}): {message}")

    def read_record(self):
        for line in self.stream:
            self.line += 1
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if self.line > 1 and not line.endswith(("\n", "\r")):
                    self.incomplete("last JSON record is truncated")
                    return None
                self.fail(f"invalid JSON at column {error.colno}: {error.msg}")
            if not isinstance(record, dict):
                self.fail("expected a JSON object")
            return record
        return None

    def incomplete(self, reason):
        self.partial = True
        self.warnings.append(f"{self.header['path'].upper()} capture: {reason}")

    def frames(self):
        start, count = self.header["start"], self.header["count"]
        current = None
        rows = []
        while (record := self.read_record()) is not None:
            kind = record.get("kind")
            if kind == "end":
                if record.get("draws") != self.draws_read or record.get("frames") != self.frames_read:
                    self.fail("footer totals do not match the recorded draws and frames")
                if record.get("status") not in ("complete", "ended_early"):
                    self.fail("unknown capture status")
                if record["status"] == "ended_early" or self.frames_read != count:
                    self.incomplete(f"captured {self.frames_read} of {count} requested frames ({record['status']})")
                if self.read_record() is not None:
                    self.fail("unexpected record after the footer")
                break
            frame = record.get("frame")
            if type(frame) is not int or not start <= frame < start + count:
                self.fail("frame outside the capture window")
            if kind == "frame":
                if current is not None:
                    if frame <= current:
                        self.fail("frame markers must be strictly increasing")
                    yield current - start, rows
                current = frame
                rows = []
                self.frames_read += 1
            elif kind == "draw":
                if frame != current:
                    self.fail("draw without its frame marker")
                if type(record.get("seq")) is not int or record["seq"] != len(rows):
                    self.fail("missing, duplicate or out-of-order draw sequence")
                stages = record.get("shaders")
                if not isinstance(stages, list) or len(stages) != 6 or not isinstance(record.get("draw"), dict):
                    self.fail("draw missing the six shader stages or draw arguments")
                if not all(isinstance(h, str) and len(h) == 16 and all(c in "0123456789abcdefABCDEF" for c in h)
                           for h in stages):
                    self.fail("invalid shader hash")
                record["shaders"] = [h.lower() for h in stages]
                rows.append(record)
                self.draws_read += 1
            else:
                self.fail(f"unknown record kind {kind!r}")
        else:
            self.incomplete("missing end record; the last frame may be incomplete")
        if current is not None:
            yield current - start, rows


def shader_pair(row):
    va, vs, _, _, _, fs = row["shaders"]
    return (va if vs == ZERO_HASH else vs), fs


def draw_key(row):
    args = row["draw"]
    if not args.get("args_known") or args.get("count") is None or args.get("instances") is None:
        return None
    if all(shader == ZERO_HASH for shader in row["shaders"]):
        return None
    return (*shader_pair(row), args["count"], args["instances"])


def prefix(ubo):
    return bytes.fromhex(ubo.get("head") or "")


def close_word(left, right):
    if left == right:
        return True
    a, b = struct.unpack("<ff", struct.pack("<II", left, right))
    # Small integers (notably query reports) also encode IEEE subnormals.
    if any(not math.isfinite(x) or (x != 0 and abs(x) < 1e-20) for x in (a, b)):
        return False
    return math.isclose(a, b, rel_tol=0.001, abs_tol=0.0001)


def words(data):
    return tuple(w[0] for w in struct.iter_unpack("<I", data[:len(data) // 4 * 4]))


def signature(row):
    result = {}
    if row.get("bindings_known") is False:
        return result
    for slot, ubo in row.get("cbufs", {}).items():
        head = prefix(ubo)
        digest = ubo.get("hash") if ubo.get("complete") else None
        if head or digest:
            result[slot] = (ubo.get("bound_size"), digest, head, words(head))
    return result


def distance(left, right):
    if left and left == right:
        return 0.0
    scores = []
    for slot in left.keys() & right.keys():
        size_a, hash_a, head_a, words_a = left[slot]
        size_b, hash_b, head_b, words_b = right[slot]
        if hash_a is not None and hash_a == hash_b and size_a == size_b:
            scores.append(0.0)
        elif head_a and head_a == head_b:
            scores.append(0.15)
        else:
            active = [(a, b) for a, b in zip(words_a, words_b) if a or b]
            if active:
                changed = [(a, b) for a, b in active if a != b]
                cost = sum(0.2 if close_word(a, b) else 1 for a, b in changed)
                scores.append(cost / len(active))
    return sum(scores) / len(scores) if scores else 0.85


def align_small(left, right):
    """Minimum-cost monotone alignment. Equal-cost choices keep the earliest pair."""
    n, m = len(left), len(right)
    gap = 0.67
    choices = [bytearray(m) for _ in range(n)]
    below = [(m - j) * gap for j in range(m + 1)]
    for i in range(n - 1, -1, -1):
        here = [0.0] * m + [(n - i) * gap]
        for j in range(m - 1, -1, -1):
            pair = below[j + 1] + distance(left[i], right[j])
            skip_left, skip_right = below[j] + gap, here[j + 1] + gap
            best = min(pair, skip_left, skip_right)
            here[j] = best
            if pair > best + 1e-9:
                choices[i][j] = 1 if skip_left <= skip_right else 2
        below = here
    i = j = 0
    while i < n and j < m:
        step = choices[i][j]
        if step == 0:
            yield i, j
        i += step != 2
        j += step != 1


def unique_anchors(left, right):
    """Find increasing matches unique on both sides in O(n log n)."""
    def positions(items):
        seen = {}
        for i, sig in enumerate(items):
            if not sig:
                continue
            banks = tuple(sorted((slot, value[2] or value[1]) for slot, value in sig.items()))
            # A material can remain identifiable when the camera bank changes.
            for token in (*banks, ("all", banks)):
                seen[token] = -1 if token in seen else i
        return seen

    a, b = positions(left), positions(right)
    votes = defaultdict(Counter)
    for token in a.keys() & b.keys():
        if a[token] >= 0 and b[token] >= 0:
            votes[a[token]][b[token]] += 1
    pairs = []
    for i, candidates in sorted(votes.items()):
        j = min(candidates, key=lambda j: (-candidates[j], abs(j * len(left) - i * len(right)), j))
        pairs.append((i, j))
    ends, tails, previous = [], [], []
    for k, (_, j) in enumerate(pairs):
        p = bisect_left(ends, j)
        previous.append(tails[p - 1] if p else -1)
        if p == len(ends):
            ends.append(j)
            tails.append(k)
        else:
            ends[p] = j
            tails[p] = k
    result = []
    k = tails[-1] if tails else -1
    while k >= 0:
        result.append(pairs[k])
        k = previous[k]
    return reversed(result)


def align_region(a, b):
    if not a or not b:
        return
    if len(a) * len(b) <= 4096:
        yield from align_small(a, b)
        return
    # Repeated shaders can draw thousands of indistinguishable instances per frame.
    # Exact anchors have been exhausted here. Bound the local search for inserts.
    i = j = 0
    while i < len(a) and j < len(b):
        cost = distance(a[i], b[j])
        if cost > 0.35:
            options = [(cost, 0, 0)]
            for skip in range(1, 9):
                if i + skip < len(a):
                    options.append((distance(a[i + skip], b[j]) + 0.12 * skip, skip, 0))
                if j + skip < len(b):
                    options.append((distance(a[i], b[j + skip]) + 0.12 * skip, 0, skip))
            _, skip_left, skip_right = min(options)
            i += skip_left
            j += skip_right
        yield i, j
        i += 1
        j += 1


def match_group(left, right):
    if len(left) == len(right) == 1:
        yield 0, 0
        return
    a, b = [signature(r) for r in left], [signature(r) for r in right]
    if a == b or (not any(a) and not any(b)):
        yield from zip(range(len(a)), range(len(b)))
        return
    anchors = list(unique_anchors(a, b)) if len(a) * len(b) > 4096 else []
    lo = ro = 0
    for hi, end in [*anchors, (len(a), len(b))]:
        for i, j in align_region(a[lo:hi], b[ro:end]):
            yield lo + i, ro + j
        if hi < len(a):
            yield hi, end
        lo, ro = hi + 1, end + 1


# Names on the right are places to inspect when a category differs.
FINDINGS = {
    "range": ("Vertex binding length", "nvn_eden_cmd_vertex_buffers / BindVertexBuffers2EXT"),
    "oob": ("Vertex fetch outside the declared stream", "draw_idx / nvn_eden_cmd_vertex_buffers"),
    "vertex": ("Vertex layout or stream", "eden_draw / nvn_eden_cmd_vertex_buffers"),
    "args": ("Draw arguments", "draw / draw_idx / indirect command decoding"),
    "stage": ("Shader stages", "nvn_eden graphics pipeline key"),
    "indices": ("Index values", "draw_idx / index-buffer binding"),
    "cb_bind": ("Constant bank binding or length", "eden_ubo / cbuf_desc"),
    "cb_value": ("Constant buffer contents", "eden_ubo / cbuf_desc / bank mapping"),
    "cb_tail": ("Equal constant prefix, different full hash", "eden_ubo / cbuf_desc"),
    "query": ("Samples-passed report locations or values", "vk_occ2_bind_read / query reporting"),
    "texture": ("Texture properties or binding", "eden_image / texture view selection"),
    "handle": ("Texture or sampler handle", "texture and sampler binding"),
    "target": ("Render target", "render-target binding / view selection"),
    "stencil_ref": ("Stencil reference", "dynamic stencil reference binding"),
    "state": ("Render state", "eden_draw / NVN dynamic state"),
    "float": ("Similar sampled float values", "possible camera or animation timing"),
    "coverage": ("Unavailable or partial observations", "capture coverage"),
}


def display(value):
    if value is MISSING:
        return "not recorded"
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ", ".join(display(item) for item in value) + "]"
    return str(value)


@dataclass(frozen=True)
class Change:
    code: str
    field: str
    detail: str


def difference(code, name, a, b):
    if a is MISSING or b is MISSING or a is None or b is None:
        code = "coverage"
    return Change(code, name, f"{name}: NVN {display(a)} | EMU {display(b)}")


def fields(left, right, name, code, keys=None, inactive=()):
    keys = sorted(left.keys() | right.keys()) if keys is None else keys
    for key in keys:
        if key in inactive:
            continue
        a, b = left.get(key, MISSING), right.get(key, MISSING)
        if a != b:
            yield difference(code(key) if callable(code) else code, f"{name} {key}", a, b)


def both_off(a, b, flag):
    return a.get(flag) == 0 and b.get(flag) == 0


def resources(left, right, section, label, code, compare):
    a, b = left.get(section, {}), right.get(section, {})
    for slot in sorted(a.keys() | b.keys()):
        name = f"{label} {slot}"
        if slot not in a or slot not in b:
            side = "NVN" if slot in a else "EMU"
            yield Change(code, name, f"{name}: recorded only on {side}")
        else:
            yield from compare(name, a[slot], b[slot])


def bank_name(slot, source=None):
    stage, bank = map(int, slot.split(":"))
    stage_name = STAGES[stage] if 0 <= stage < len(STAGES) else f"stage {stage}"
    label = f"{stage_name} c{bank}"
    if source == "game" and bank >= 3:
        label += f" (game slot {bank - 3})"
    return label


def compare_cbuf(slot, a, b):
    name = bank_name(slot, a.get("source") or b.get("source"))
    size_a, size_b = a.get("bound_size"), b.get("bound_size")
    if size_a != size_b:
        change = difference("cb_bind", name + " bound_size", size_a, size_b)
        if isinstance(size_a, int) and size_b == (size_a + 255) // 256 * 256:
            change = Change(change.code, change.field, change.detail + " (EMU length is rounded to 256 B)")
        yield change
    source_a, source_b = a.get("source"), b.get("source")
    if source_a != source_b and {source_a, source_b} <= {"game", "driver", "push"}:
        yield difference("cb_bind", name + " source", source_a, source_b)
    head_a, head_b = prefix(a), prefix(b)
    common = min(len(head_a), len(head_b))
    first, second = head_a[:common], head_b[:common]
    if first != second:
        differences = []
        near = True
        for i, (x, y) in enumerate(zip(words(first), words(second))):
            if x != y:
                differences.append(f"+0x{i * 4:02x} 0x{x:08x} / 0x{y:08x}")
                near = near and close_word(x, y)
        for i in range(common // 4 * 4, common):
            if first[i] != second[i]:
                near = False
                differences.append(f"+0x{i:02x} 0x{first[i]:02x} / 0x{second[i]:02x}")
        detail = f"{name} (NVN / EMU): " + ", ".join(differences)
        yield Change("float" if near else "cb_value", name, detail)
    elif a.get("complete") and b.get("complete") and size_a == size_b and a.get("hash") and b.get("hash"):
        if a["hash"] != b["hash"]:
            yield Change("cb_tail", name, f"{name}: first {common} B match; full hashes {a['hash']} / {b['hash']}")
    if (not a.get("complete") or not b.get("complete")) and (size_a or size_b):
        yield Change("coverage", name, f"{name}: captured {a.get('bytes')} / {b.get('bytes')} B (NVN / EMU)")


def compare_stream(name, a, b):
    yield from fields(a, b, name, lambda k: "range" if k in ("bound_size", "guest_size") else "vertex",
                      ("bound_size", "guest_size", "stride", "divisor", "per_instance"))
    for field, extent in (("oob", "guest"), ("bound_oob", "Vulkan binding")):
        oob_a, oob_b = a.get(field), b.get(field)
        label = f"{name} outside {extent} range"
        if oob_a is True or oob_b is True:
            yield Change("oob", label, f"{label}: NVN {display(oob_a)} | EMU {display(oob_b)}")
        elif oob_a != oob_b:
            yield difference("coverage", label, oob_a, oob_b)


def compare_indices(a, b):
    left, right = a.get("first") or [], b.get("first") or []
    common = min(len(left), len(right))
    if left[:common] != right[:common]:
        yield difference("indices", "first indices", left, right)
    if a.get("complete") and b.get("complete"):
        yield from fields(a, b, "index", "indices", ("min", "max", "read"))
    else:
        yield Change("coverage", "indices", f"partial index scan; read {a.get('read')} / {b.get('read')} (NVN / EMU)")


def compare_queries(left, right):
    qa, qb = left.get("queries", {}), right.get("queries", {})
    for slot in sorted(qa.keys() | qb.keys()):
        a, b = qa.get(slot, MISSING), qb.get(slot, MISSING)
        if a == b:
            continue
        bank, offset = slot.rsplit(":", 1)
        name = f"{bank_name(bank)} +0x{int(offset):02x}"
        if a is MISSING or b is MISSING:
            missing, side = (left, "EMU") if a is MISSING else (right, "NVN")
            code = "query" if missing.get("query_complete") else "coverage"
            found = b if a is MISSING else a
            value = "unknown" if found is None else f"0x{found:08x}"
            yield Change(code, name, f"{name}: report observed only on {side} ({value})")
        else:
            x = None if a is None else f"0x{a:08x}"
            y = None if b is None else f"0x{b:08x}"
            yield difference("query", name, x, y)
    if not left.get("query_complete") or not right.get("query_complete"):
        yield Change("coverage", "query tracking", "query provenance incomplete on " +
                     ", ".join(side for side, row in (("NVN", left), ("EMU", right)) if not row.get("query_complete")))


def compare_rects(left, right, section, components):
    a, b = left.get(section, {}), right.get(section, {})
    first_only = both_off(left.get("state", {}), right.get("state", {}), "viewport_indexed")
    for slot in sorted(a.keys() | b.keys()):
        if first_only and int(slot) > 0:
            continue
        name = f"{section} {slot}"
        if slot not in a or slot not in b:
            yield difference("coverage", name, a.get(slot, MISSING), b.get(slot, MISSING))
            continue
        for i, field in enumerate(components):
            x = a[slot][i] if i < len(a[slot]) else MISSING
            y = b[slot][i] if i < len(b[slot]) else MISSING
            if x != y:
                yield difference("state", f"{name} {field}", x, y)


def compare_state(a, b):
    keys = a.keys() | b.keys()
    if both_off(a, b, "depth_test"):
        keys.difference_update(("depth_write", "depth_func"))
    if both_off(a, b, "stencil_test"):
        keys = {k for k in keys if not k.startswith(("stencil_front_", "stencil_back_"))}
    yield from fields(a, b, "state", lambda k: "stencil_ref" if "stencil" in k and "ref" in k else "state",
                      keys=sorted(keys))


def compare_blend(name, a, b):
    inactive = ("src_color", "dst_color", "color_op", "src_alpha", "dst_alpha", "alpha_op")
    yield from fields(a, b, name, "state", inactive=inactive if both_off(a, b, "enable") else ())


def changes(left, right):
    for i, (a, b) in enumerate(zip(left["shaders"], right["shaders"])):
        if a != b:
            yield difference("stage", STAGES[i], a, b)
    args_a, args_b = left["draw"], right["draw"]
    index_args = ("index_bits", "restart", "first_index")
    arg_changes = fields(args_a, args_b, "draw", "args", inactive=index_args if both_off(args_a, args_b, "indexed") else ())
    unknown = [side for side, row in (("NVN", left), ("EMU", right)) if row.get("bindings_known") is False]
    if unknown:
        yield from (change for change in arg_changes if change.code == "args")
        yield Change("coverage", "pipeline bindings", "pipeline bindings and state unavailable on " + " and ".join(unknown))
        return
    yield from arg_changes
    if left["draw"].get("indexed") and right["draw"].get("indexed"):
        yield from compare_indices(left.get("indices", {}), right.get("indices", {}))
    yield from resources(left, right, "attributes", "attribute", "vertex",
                         lambda name, a, b: fields(a, b, name, "vertex"))
    yield from resources(left, right, "streams", "stream", "vertex", compare_stream)
    u, v = left.get("cbufs", {}), right.get("cbufs", {})
    for slot in sorted(u.keys() | v.keys()):
        if slot in u and slot in v:
            yield from compare_cbuf(slot, u[slot], v[slot])
        else:
            side, value = ("NVN", u[slot]) if slot in u else ("EMU", v[slot])
            name = bank_name(slot, value.get("source"))
            yield Change("cb_bind", name, f"{name}: binding recorded only on {side}")
    yield from compare_queries(left, right)
    yield from resources(left, right, "textures", "texture", "texture",
                         lambda name, a, b: fields(a, b, name, lambda k: "handle" if k in ("handle", "sampler") else "texture"))
    yield from resources(left, right, "targets", "target", "target",
                         lambda name, a, b: fields(a, b, name, "target"))
    yield from compare_state(left.get("state", {}), right.get("state", {}))
    yield from resources(left, right, "blends", "blend", "state", compare_blend)
    rect = ("x", "y", "width", "height")
    yield from compare_rects(left, right, "viewports", (*rect, "min_depth", "max_depth"))
    yield from compare_rects(left, right, "scissors", rect)


@dataclass
class Finding:
    draws: int = 0
    shaders: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)


@dataclass
class Unmatched:
    count: int
    first: str
    last_frame: int
    unknown_bindings: int = 0


class Comparison:
    def __init__(self, examples):
        self.examples = examples
        self.frames = 0
        self.matched = 0
        self.findings = defaultdict(Finding)
        self.one_sided = {"nvn": {}, "emu": {}}
        self.shader_sets = {"nvn": set(), "emu": set()}
        self.guest_keys = defaultdict(set)
        self.notes = {"nvn": Counter(), "emu": Counter()}
        self.bank_evidence = {}

    def describe_vs(self, vs):
        keys = sorted(self.guest_keys.get(vs, ()))
        return vs + (" (NVN " + "/".join(keys) + ")" if keys else "")

    def group(self, side, rows):
        groups = defaultdict(list)
        for row in rows:
            vs, fs = shader_pair(row)
            if vs != ZERO_HASH or fs != ZERO_HASH:
                self.shader_sets[side].add((vs, fs))
            if side == "nvn":
                host = row.get("guest_shaders", {})
                native = host.get("1") or host.get("0")
                if native and native != ZERO_HASH:
                    self.guest_keys[vs].add(native)
            self.notes[side].update(set(row.get("notes", [])))
            groups[draw_key(row)].append(row)
        return groups

    def unmatched(self, side, rel, row):
        args = row["draw"]
        key = (*shader_pair(row), args.get("count"), args.get("instances"), args.get("args_known"))
        first = f"frame +{rel}, draw {row['seq']}"
        entry = self.one_sided[side].setdefault(key, Unmatched(0, first, rel))
        entry.count += 1
        entry.last_frame = rel
        if row.get("bindings_known") is False:
            entry.unknown_bindings += 1

    def pair(self, rel, a, b):
        self.matched += 1
        vs, fs = shader_pair(a)
        shown = set()
        for change in changes(a, b):
            finding = self.findings[change.code]
            sample = (rel, a["seq"], b["seq"], vs, fs, change.detail)
            if change.code not in shown:
                finding.draws += 1
                finding.shaders[vs] += 1
                shown.add(change.code)
                if len(finding.examples) < self.examples:
                    finding.examples.append(sample)
                elif finding.shaders[vs] == 1:
                    existing = [s[3] for s in finding.examples]
                    for i in range(len(existing) - 1, 0, -1):
                        if existing[i] in existing[:i]:
                            finding.examples[i] = sample
                            break
            if change.code in ("cb_value", "cb_tail", "query"):
                self.bank_evidence.setdefault((vs, change.code, change.field), sample)

    def frame(self, rel, left, right):
        a, b = self.group("nvn", left), self.group("emu", right)
        for key in dict.fromkeys([*a, *b]):
            nvn, emu = a.get(key, []), b.get(key, [])
            pairs = match_group(nvn, emu) if key is not None and nvn and emu else ()
            used_nvn, used_emu = set(), set()
            for i, j in pairs:
                self.pair(rel, nvn[i], emu[j])
                used_nvn.add(i)
                used_emu.add(j)
            for side, rows, used in (("nvn", nvn, used_nvn), ("emu", emu, used_emu)):
                for index, row in enumerate(rows):
                    if index not in used:
                        self.unmatched(side, rel, row)

    def example(self, sample):
        frame, n, e, vs, fs, detail = sample
        return f"frame +{frame}, draw {n}/{e}, VS {self.describe_vs(vs)}, FS {fs} — {detail}"

    def render(self, nvn, emu):
        a, b = self.shader_sets["nvn"], self.shader_sets["emu"]
        union = len(a | b)
        common = len(a & b)
        total = nvn.draws_read + emu.draws_read
        ratio = 2 * self.matched / total if total else 0
        lines = ["# NVN / EMULATED draw comparison", ""]
        for trace in (nvn, emu):
            h = trace.header
            lines.append(f"- {h['path'].upper()} · {trace.path} · title {h.get('title') or 'unknown'} · "
                         f"start {h['start']}, {trace.frames_read}/{h['count']} frames, {trace.draws_read} draws")
        lines += ["", f"Matched **{self.matched}** draw pairs ({ratio:.1%} of both traces) across "
                  f"{self.frames} overlapping capture frames. Common VS/FS combinations: {common}/{union}.",
                  "Frames are relative to each capture start. Example draw numbers and values are in NVN / EMU order."]
        warnings = list(nvn.warnings + emu.warnings)
        t1, t2 = nvn.header.get("title"), emu.header.get("title")
        if t1 and t2 and t1 != t2:
            warnings.append(f"Different title IDs in the two captures ({t1} / {t2}).")
        if not total:
            warnings.append("Both captures contain zero draws.")
        elif not union or common < 0.5 * union or ratio < 0.5:
            warnings.append("Low scene overlap. Check the camera, location and capture window before attributing differences to the renderer.")
        if nvn.header["count"] != emu.header["count"]:
            warnings.append("Capture windows have different lengths. Frames outside their overlap appear one-sided.")
        if warnings:
            lines += ["", "## Capture warnings", ""] + [f"- {message}" for message in warnings]
        lines += ["", "## Differences and candidate functions", ""]
        if self.findings:
            lines += ["| Observation | Affected draw pairs | Inspect |", "|---|---:|---|"]
            for code, (label, candidate) in FINDINGS.items():
                if code in self.findings:
                    lines.append(f"| {label} | {self.findings[code].draws} | {candidate} |")
            lines += ["", "A draw is counted once in each applicable category. Render-state fields are skipped when both "
                      "paths explicitly disable the feature that uses them. Float similarity describes only the captured "
                      "prefix. Resource handles can vary between runs."]
        elif self.matched:
            lines.append("No differences in comparable fields.")
        else:
            lines.append("No matched draws to compare.")
        for code, (label, _) in FINDINGS.items():
            if code not in self.findings:
                continue
            finding = self.findings[code]
            lines += ["", f"### {label}", ""]
            if code != "coverage":
                lines.append("Affected VS: " + ", ".join(f"{self.describe_vs(v)} ×{n}" for v, n in finding.shaders.most_common()) + ".")
                lines.append("")
            lines.extend("- " + self.example(sample) for sample in finding.examples)
        if self.bank_evidence:
            lines += ["", "## Constant and query evidence by vertex shader and bank", ""]
            for key in sorted(self.bank_evidence):
                lines.append("- " + self.example(self.bank_evidence[key]))
        lines += ["", "## One-sided draws", ""]
        for side, groups in self.one_sided.items():
            side_count = sum(entry.count for entry in groups.values())
            lines += [f"### {side.upper()} only ({side_count})", ""]
            if not groups:
                lines.append("None.")
            for (vs, fs, count, instances, known), entry in groups.items():
                flag = "" if known else " (arguments unavailable)"
                missing = f", bindings unavailable on {entry.unknown_bindings}" if entry.unknown_bindings else ""
                lines.append(f"- VS {self.describe_vs(vs)}, FS {fs}, count {count}, instances {instances}{flag} · "
                             f"{entry.count} draws · first {entry.first}, last frame +{entry.last_frame}{missing}")
            lines.append("")
        if any(self.notes.values()):
            lines += ["## Producer notes", ""]
            for side, counts in self.notes.items():
                lines.extend(f"- {side.upper()} · {count} draws · {note}" for note, count in counts.most_common())
        return "\n".join(lines).rstrip() + "\n"


def compare(nvn, emu, examples=3):
    if nvn.header["path"] == "emu":
        nvn, emu = emu, nvn
    if nvn.header["path"] != "nvn" or emu.header["path"] != "emu":
        raise TraceError("supply one NVN and one EMU capture")
    result = Comparison(examples)
    a_iter, b_iter = nvn.frames(), emu.frames()
    a, b = next(a_iter, None), next(b_iter, None)
    while a is not None or b is not None:
        if a is not None and b is not None and a[0] == b[0]:
            result.frames += 1
            result.frame(a[0], a[1], b[1])
            a, b = next(a_iter, None), next(b_iter, None)
        elif b is None or (a is not None and a[0] < b[0]):
            result.frame(a[0], a[1], [])
            a = next(a_iter, None)
        else:
            result.frame(b[0], [], b[1])
            b = next(b_iter, None)
    return result, result.render(nvn, emu)


def write_report(path, text):
    # A disk error should leave the previous report intact.
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                            delete=False, mode="w", encoding="utf-8")
    try:
        with temporary:
            temporary.write(text)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvn", type=Path, help="NVN capture (.jsonl)")
    parser.add_argument("emu", type=Path, help="EMU capture (.jsonl)")
    parser.add_argument("--output", "-o", type=Path, help="write the UTF-8 Markdown report to this file")
    parser.add_argument("--examples", type=int, default=3, help="examples per category (default: 3)")
    args = parser.parse_args(argv)
    if args.examples < 1:
        parser.error("--examples must be positive")
    try:
        if args.output and args.output.exists() and any(args.output.samefile(p) for p in (args.nvn, args.emu)):
            raise TraceError("the report path refers to an input capture")
        with args.nvn.open(encoding="utf-8-sig") as a, args.emu.open(encoding="utf-8-sig") as b:
            nvn, emu = Trace(a, args.nvn), Trace(b, args.emu)
            _, report = compare(nvn, emu, args.examples)
        if args.output:
            write_report(args.output, report)
        else:
            sys.stdout.write(report)
        return 1 if nvn.partial or emu.partial else 0
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        print(f"drawdiff: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
