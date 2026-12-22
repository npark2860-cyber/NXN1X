"""Run the Switch 2 address-table and deferred-retirement tests on Windows ARM64.

    python -B modules/nvn_sw2/tests/test_gmem_map.py

Needs a current build/release and the Khronos validation layer. Reuse the
module's compiled objects and host callback stand-ins, without loading the app.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/release"
OUT = ROOT / "build/gmem-map-test"
WIN = HERE.parent / "dm/windows"
sys.path.insert(0, str(ROOT / "tools"))
from test_dlssmap_gpu import windows_argv, write_stand_ins  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    commands = json.loads((BUILD / "compile_commands.json").read_text(encoding="utf-8"))
    # Ask Ninja for the Switch 2 link inputs. Never run the DLL link command.
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", "bin/nxn1x_nvn_sw2.dll"], cwd=BUILD, encoding="utf-8"
    ).splitlines()
    link = windows_argv(next(part for part in lines[-1].split(" && ") if "-shared" in part))
    objects = [arg for arg in link if arg.endswith(".obj")]
    libs = [arg for arg in link if arg.startswith(("-l", "-static")) or arg in ("-Wl,-Bstatic", "-pthread")]
    toolchain = Path(link[0]).parent
    env = {**os.environ, "PATH": str(toolchain) + os.pathsep + os.environ["PATH"]}

    def compile_or_link(args):
        subprocess.run(args, cwd=BUILD, env=env, check=True)

    for name, flags in (("gfx_vk_core.c", []), ("gfx_vk_exec.c", ["-DGMEM_TEST_DEVICE=1"])):
        entry = next(item for item in commands if Path(item["file"]) == WIN / name)
        cc, *args = windows_argv(entry["command"])
        obj = OUT / (name + ".obj")
        compile_or_link([cc, *args[:args.index("-o")], *flags, "-c", HERE / "gmem_map_vulkan_test.c", "-o", obj])
        original, = [item for item in objects if Path(item).name == obj.name]
        objects[objects.index(original)] = obj

    stubs = OUT / "callbacks.c"
    write_stand_ins(stubs)
    compile_or_link([toolchain / "clang.exe", "-c", stubs, "-o", stubs.with_suffix(".obj")])
    exe = OUT / "gmem_map_vulkan_test.exe"
    compile_or_link([link[0], "-o", exe, *objects, stubs.with_suffix(".obj"), *libs])
    log = OUT / "result.log"
    env.setdefault("VK_LAYER_PATH", str(toolchain))
    with log.open("wb") as handle:
        result = subprocess.run([exe], cwd=OUT, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=60)
    print(log)
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("GMEM", "FAIL", "VALIDATION", "device ")):
            print(line)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
