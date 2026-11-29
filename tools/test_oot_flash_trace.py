"""Run the no-game OoT trace fixture with an existing Windows ARM64 NXN1X build.

    python tools/test_oot_flash_trace.py

The Vulkan run requires the Khronos validation layer. Test products and logs
are written to build/oot-flash-trace-test.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "host/dm/windows/tests/oot_flash_trace_vulkan_test.c"
COLORS = ("lighting", "dlss_input", "dlss_output")
COLOR_SHADERS = ("99d1ecbf2947464b", "a335c1db6270c355", "d99fbeeb53d38847")
STAGE_ROW = "[vk] oot-flash-stage: "


def windows_argv(command):
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    free = ctypes.windll.kernel32.LocalFree
    free.argtypes = (ctypes.c_void_p,)
    free.restype = ctypes.c_void_p
    count = ctypes.c_int()
    argv = parse(command, ctypes.byref(count))
    if not argv:
        raise ctypes.WinError()
    try:
        return [argv[i] for i in range(count.value)]
    finally:
        free(ctypes.cast(argv, ctypes.c_void_p))


def build_fixture(build, output):
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    exec_entry = next(entry for entry in commands if Path(entry["file"]).name == "gfx_vk_exec.c")
    cxx_entry = next(entry for entry in commands if Path(entry["file"]).name == "nvn_shader_bridge.cpp")
    cc, *args = windows_argv(exec_entry["command"])
    cxx = windows_argv(cxx_entry["command"])[0]
    toolchain = Path(cc).parent
    env = {**os.environ, "PATH": os.pathsep.join((str(build / "bin"), str(toolchain), os.environ["PATH"]))}
    output.mkdir(parents=True, exist_ok=True)
    obj = output / "oot_flash_trace_vulkan_test.obj"
    subprocess.run([cc, *args[:args.index("-o")], "-c", str(SOURCE), "-o", str(obj)], cwd=build, env=env, check=True)
    ninja = (build / "build.ninja").read_text(encoding="utf-8")
    target = re.search(r"^build bin/NXN1X\.exe: \S+ (.+)\n((?:  [^\n]+\n)+)", ninja, re.M)
    if not target:
        raise ValueError("missing bin/NXN1X.exe link rule")
    inputs = target[1].split(" |", 1)[0].split()
    main = next(item for item in inputs if item.endswith("/main.cpp.obj"))
    inputs[inputs.index(main)] = obj.as_posix()
    fields = dict(re.findall(r"^  (\w+) = (.*)$", target[2], re.M))
    flags = fields["LINK_FLAGS"].replace("--subsystem,windows", "--subsystem,console")
    rsp = output / "oot-flash-trace-test.rsp"
    rsp.write_text(" ".join((fields["FLAGS"], flags, subprocess.list2cmdline(inputs),
                             fields.get("LINK_PATH", ""), fields["LINK_LIBRARIES"])), encoding="utf-8")
    exe = output / "oot-flash-trace-test.exe"
    subprocess.run([cxx, "@" + str(rsp), "-o", str(exe)], cwd=build, env=env, check=True)
    return exe, env, toolchain


def run_fixture(exe, env, output, profile, setting):
    name = f"{profile}-{setting or 'unset'}"
    env = {**env, "NXN1X_POOL_MODE": "import", "DM_VK_NSLOT": "3"}
    for key in ("DM_VK_OOT_FLASH_TRACE", "DM_VK_OOT_FLASH_FILE", "DM_VK_OOT_COMPOSE_TRACE", "DM_VK_EXPOSURE_METER",
                "DM_VK_EXPOSURE_TRACE", "DM_VK_EXPOSURE_HOLD", "DM_VK_EXPOSURE_WAIT_US"):
        env.pop(key, None)
    env["DM_VK_EXPOSURE_METER"] = "0"  # Exercise the diagnostic independently of the default meter fix.
    if setting is not None:
        env["DM_VK_OOT_FLASH_TRACE"] = setting
    log = output / f"{name}.log"
    with log.open("wb") as fp:
        result = subprocess.run([str(exe), profile], cwd=output, env=env, stdout=fp,
                                stderr=subprocess.STDOUT, timeout=30)
    data = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{name}: exit {result.returncode}\n{data}")
    enabled = profile == "oot" and setting == "1"
    if f"profile={profile} trace={int(enabled)}" not in data or "validation errors 0" not in data:
        raise AssertionError(f"{name}: wrong trace gate or validation failure")
    if "Guest NVN render target has attachment view and no eager sampled view" not in data:
        raise AssertionError(f"{name}: did not exercise the real lazy render-target view")
    check_trace(data, enabled)
    print(f"{name}: fixture completed ({log})", flush=True)
    return data


def fields(line):
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def check_trace(data, enabled):
    lines = data.splitlines()
    actual = [(i, fields(line.split(STAGE_ROW, 1)[1])) for i, line in enumerate(lines) if STAGE_ROW in line]
    if not enabled:
        if actual:
            raise AssertionError(f"disabled trace emitted {len(actual)} records")
        return
    held = next(i for i, line in enumerate(lines) if line.startswith("GPU held while two"))
    expected = {}
    present_fences = {}
    for line in lines:
        if not line.startswith("EXPECT "):
            continue
        record = fields(line)
        frame = int(record["frame"])
        fence = int(record["fence"])
        mask = int(record["stages"])
        present_fences[frame] = fence
        for index, stage in enumerate(COLORS):
            if mask & (1 << index):
                expected[(frame, fence, stage)] = ("ok", float(record[stage]), COLOR_SHADERS[index])
        if mask & (1 << len(COLORS)):
            expected[(frame, fence, "dlss_input")] = ("view_unavailable", None, COLOR_SHADERS[1])
        if mask & (2 << len(COLORS)):
            expected[(frame, fence, "lighting")] = ("ambiguous_compose_pass", None, COLOR_SHADERS[0])
        meter = int(record["meter"])
        if meter:
            expected[(frame, fence, "meter_output")] = meter
    if list(present_fences) != list(range(1, 21)):
        raise AssertionError(f"recorded frame sequence {list(present_fences)}")
    if sum(1 for key in expected if key[2] == "meter_output") != 6:
        raise AssertionError("meter-only spike and the missing meter were not both exercised")
    for frame, fence in present_fences.items():
        expected[(frame, fence, "present")] = None
    seen = set()
    for pos, row in actual:
        frame, fence, stage = int(row["frame"]), int(row["fence"]), row["stage"]
        key = (frame, fence, stage)
        if key not in expected or key in seen:
            raise AssertionError(f"missing, duplicate or wrongly attributed sample {row}")
        seen.add(key)
        if frame in (2, 3) and stage != "present" and pos < held:
            raise AssertionError(f"sample emitted before releasing the timeline semaphore {row}")
        if stage == "present":
            if row["status"] != "issued":
                raise AssertionError(row)
        elif stage == "meter_output":
            verify_meter(row, expected[key])
        else:
            status, value, shader = expected[key]
            if int(row["eval"]) != (0 if stage == "lighting" else frame):
                raise AssertionError(f"wrong evaluation identity {row}")
            if value is None:
                if (row["status"], row["shader"], row["samples"]) != (status, shader, "0"):
                    raise AssertionError(f"unavailable stage produced a scalar {row}")
                if stage == "lighting" and row.get("view_result") != "1":
                    raise AssertionError(f"ambiguous target attempted sampled view creation {row}")
                continue
            if (row["status"] != "ok" or row["shader"] != shader or int(row["samples"]) != 256 or
                    int(row["valid"]) != 256 or int(row["nonfinite"]) != 0):
                raise AssertionError(row)
            if abs(float(row["mean"]) - value) > 0.001 or abs(float(row["peak"]) - value) > 0.001:
                raise AssertionError(f"frame {frame} {stage} read wrong image data, expected {value}, got {row}")
            if int(row["white"]) != (256 if value >= 0.95 else 0) or int(row["capped"]) != 0:
                raise AssertionError(f"frame {frame} {stage} wrong clipping/white counts {row}")
            if stage == "lighting" and (row.get("view_result") != "0" or int(row["raw_flags"], 0) & 0x14 != 0x14):
                raise AssertionError(f"sampled view result or attachment usage mismatch {row}")
    if expected.keys() - seen:
        raise AssertionError(f"missing trace samples {expected.keys() - seen}")
    print(f"matched {len(seen)} frame/fence/stage records, including delayed completions and isolated spikes")


def verify_meter(row, expected):
    if int(row["fix"]) != 0 or row["shader"] != "6e28359aa3558f61":
        raise AssertionError(f"trace implicitly enabled the fix or changed shader identity {row}")
    if expected < 0:
        if (row["status"], row["reason"], row["valid"], row["raw_words"]) != ("missing", "ambiguous_binding", "0", "-"):
            raise AssertionError(f"ambiguous meter produced a scalar {row}")
        return
    words = ",".join(f"{struct.unpack('<I', struct.pack('<f', expected * i))[0]:08x}" for i in range(1, 5))
    if (row["status"], row["valid"], row["raw_words"]) != ("available", "1", words):
        raise AssertionError(f"meter readback expected {words}, got {row}")


def run_compose(exe, env, output):
    settings = {**env, "DM_VK_OOT_FLASH_TRACE": "1", "DM_VK_OOT_COMPOSE_TRACE": "1",
                "DM_VK_EXPOSURE_METER": "0", "NXN1X_POOL_MODE": "import"}
    settings.pop("DM_VK_OOT_FLASH_FILE", None)
    log = output / "compose.log"
    with log.open("wb") as fp:
        result = subprocess.run([str(exe), "oot", "compose"], cwd=output, env=settings,
                                stdout=fp, stderr=subprocess.STDOUT, timeout=30)
    data = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode != 0 or "validation errors 0" not in data:
        raise AssertionError(data)
    rows = [fields(line.split(STAGE_ROW, 1)[1]) for line in data.splitlines() if STAGE_ROW in line]
    groups = {}
    for row in rows:
        if row["stage"] != "present":
            group = groups.setdefault(row["frame"], {})
            if row["stage"] in group:
                raise AssertionError(row)
            group[row["stage"]] = row
    if set(groups) != {"1", "2"}:
        raise AssertionError(groups)
    for frame, expected_gain in (("1", 1.5), ("2", 2.25)):
        group = groups[frame]
        if set(group) != {"lighting", "compose_scene", "compose_bloom", "applied_gain"}:
            raise AssertionError(group)
        keys = {(r["key"] if "key" in r else r["shader"], r["recorded_frame"], r["fence"], r["eval"]) for r in group.values()}
        if len(keys) != 1 or {r["status"] for r in group.values()} != {"ok"}:
            raise AssertionError(group)
        gain = group["applied_gain"]
        constants = [struct.unpack("<f", struct.pack("<I", int(w, 16)))[0] for w in gain["c3_words"].split(",")]
        if float(gain["value"]) != expected_gain or constants != [*range(1, 14), 0.625, expected_gain]:
            raise AssertionError(gain)
        for stage, expected_mean, extent in (("lighting", 0.75, ("32", "16")),
                ("compose_scene", 0.25, ("32", "16")), ("compose_bloom", 2.0, ("8", "4"))):
            row = group[stage]
            if float(row["mean"]) != expected_mean or (row["source_image_width"], row["source_image_height"]) != extent:
                raise AssertionError(row)
    print(f"matched compose groups for exact scene, bloom, final UBO and output across both descriptor representations ({log})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvn-build", type=Path, default=ROOT / "build/release")
    parser.add_argument("--output", type=Path, default=ROOT / "build/oot-flash-trace-test")
    parser.add_argument("--layer-path", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    exe, env, toolchain = build_fixture(args.nvn_build.resolve(), output)
    env["VK_LAYER_PATH"] = str(args.layer_path or toolchain)
    for profile, setting in (("oot", "1"), ("oot", "0"), ("oot", None), ("other", "1"), ("unknown", "1")):
        run_fixture(exe, env, output, profile, setting)
    run_compose(exe, env, output)


if __name__ == "__main__":
    main()
