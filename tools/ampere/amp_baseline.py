"""Record the legacy path's SPIR-V for every shader file of a folder, with a time limit for each program.

Drives the test executable's record run (ampere_tests "[.amp_baseline]", source/src/tests/video_core/ampere_exec.cpp),
which translates each file through the product's capture, lowering, passes and SPIR-V backend and writes one JSON line
a file. A program that gives no record within the limit is recorded as timed out, the run is stopped and started again
after that file, so one program cannot hold up the rest. Nothing is left out: every file ends with one record.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import amp_corpus
import amp_forms
import amp_legacy

LOG = logging.getLogger("amp_baseline")

SCHEMA_VERSION = 1
TEST_EXECUTABLE = amp_forms.REPO_ROOT / "build/tests/bin/ampere_tests.exe"
TEST_FILTER = "[.amp_baseline]"
FOLDER_VARIABLE = "NXN1X_AMP_DUMPS"
OUTPUT_VARIABLE = "NXN1X_AMP_BASELINE_OUT"
AFTER_VARIABLE = "NXN1X_AMP_BASELINE_AFTER"
PROFILE_VARIABLE = "NXN1X_AMP_PROFILE"
DEFAULT_LIMIT_SECONDS = 30.0
POLL_SECONDS = 0.2
# A run that ends with no new record this many times in a row is not failing on one program: the run itself is broken.
MAX_EMPTY_RUNS = 3
ERROR_HEAD_LENGTH = 70


class BaselineError(Exception):
    """The record run could not be carried out."""


@dataclass(frozen=True)
class RunPlan:
    command: tuple[str, ...]
    folder: Path
    output: Path
    environment: dict[str, str]
    limit_seconds: float = DEFAULT_LIMIT_SECONDS


@dataclass
class RunLog:
    starts: int = 0
    timed_out: list[str] = field(default_factory=list)
    ended_without_record: list[str] = field(default_factory=list)


def shader_files(folder: Path) -> list[str]:
    """The file names in the order the test executable takes them."""
    names = (path.name for path in folder.glob("*.bin"))
    return sorted(name for name in names if not name.startswith(amp_corpus.SETTINGS_RECORD_PREFIX))


def read_records(output: Path) -> list[dict]:
    if not output.exists():
        return []
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_record(output: Path, record: dict) -> None:
    with output.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record) + "\n")


def _size(output: Path) -> int:
    return output.stat().st_size if output.exists() else 0


def _wait(process: subprocess.Popen, output: Path, limit_seconds: float) -> bool:
    """True when the run ended by itself, false when it was stopped for writing nothing within the limit."""
    last_size = _size(output)
    last_growth = time.monotonic()
    while process.poll() is None:
        time.sleep(POLL_SECONDS)
        size = _size(output)
        if size != last_size:
            last_size = size
            last_growth = time.monotonic()
        elif time.monotonic() - last_growth > limit_seconds:
            process.kill()
            process.wait()
            return False
    return True


def run(plan: RunPlan) -> RunLog:
    """Leaves one record a file in plan.output and tells which files had to be given up."""
    names = shader_files(plan.folder)
    if not names:
        raise BaselineError(f"no shader files in {plan.folder}")
    if plan.output.exists():
        plan.output.unlink()
    log = RunLog()
    environment = dict(plan.environment)
    environment[FOLDER_VARIABLE] = str(plan.folder)
    environment[OUTPUT_VARIABLE] = str(plan.output)
    recorded = 0
    empty_runs = 0
    while recorded < len(names):
        environment[AFTER_VARIABLE] = names[recorded - 1] if recorded else ""
        process = subprocess.Popen(plan.command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log.starts += 1
        ended = _wait(process, plan.output, plan.limit_seconds)
        now_recorded = len(read_records(plan.output))
        empty_runs = empty_runs + 1 if now_recorded == recorded else 0
        if empty_runs >= MAX_EMPTY_RUNS:
            raise BaselineError(f"{MAX_EMPTY_RUNS} runs in a row gave no record, last exit {process.returncode}")
        recorded = now_recorded
        if recorded >= len(names):
            break
        stopped_at = names[recorded]
        if ended:
            error = f"run ended without a record (exit {process.returncode})"
            log.ended_without_record.append(stopped_at)
        else:
            error = f"no result within {plan.limit_seconds:g} s"
            log.timed_out.append(stopped_at)
        LOG.warning("%s: %s", stopped_at, error)
        _append_record(plan.output, {"file": stopped_at, "error": error, "given_up": True})
        recorded += 1
    return log


def summarize(names: list[str], records: list[dict], log: RunLog) -> dict:
    by_file = Counter(record["file"] for record in records)
    translated = [record for record in records if not record["error"]]
    errors = Counter(record["error"][:ERROR_HEAD_LENGTH] for record in records if record["error"])
    return {
        "schema": SCHEMA_VERSION,
        "files": len(names),
        "records": len(records),
        "files_without_exactly_one_record": sorted(name for name in names if by_file[name] != 1),
        "translated": len(translated),
        "translated_by_stage": dict(sorted(Counter(str(record["stage"]) for record in translated).items())),
        "distinct_spirv": len({record["spirv_hash"] for record in translated}),
        "profiles": dict(Counter(record.get("profile", "none") for record in records)),
        "errors": dict(errors.most_common()),
        "timed_out": log.timed_out,
        "ended_without_record": log.ended_without_record,
        "starts": log.starts,
    }


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True, help="folder of shader files")
    parser.add_argument("--profile", type=Path, help="the product's settings record (profile_<title id>.bin)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a lowering switch")
    parser.add_argument("--limit", type=float, default=DEFAULT_LIMIT_SECONDS, help="seconds a program may take")
    parser.add_argument("--executable", type=Path, default=TEST_EXECUTABLE)
    parser.add_argument("--out", type=Path, required=True, help="the records file (.jsonl); a summary goes beside it")
    return parser.parse_args(argv)


def _environment(arguments: argparse.Namespace) -> dict[str, str]:
    """The lowering switches come from --set alone, as in amp_legacy."""
    environment = {name: value for name, value in os.environ.items() if name not in amp_legacy.SWITCHES}
    environment.pop(PROFILE_VARIABLE, None)
    for setting in arguments.set:
        name, _, value = setting.partition("=")
        if name not in amp_legacy.SWITCHES:
            raise BaselineError(f"{name} is not a lowering switch")
        environment[name] = value
    if arguments.profile is not None:
        environment[PROFILE_VARIABLE] = str(arguments.profile)
    return environment


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arguments = _parse_arguments(argv)
    try:
        plan = RunPlan(
            command=(str(arguments.executable), TEST_FILTER),
            folder=arguments.folder,
            output=arguments.out,
            environment=_environment(arguments),
            limit_seconds=arguments.limit,
        )
        log = run(plan)
    except (BaselineError, OSError) as error:
        LOG.error("%s", error)
        return 1
    summary = summarize(shader_files(arguments.folder), read_records(arguments.out), log)
    summary_path = arguments.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    LOG.info("%s", json.dumps({key: value for key, value in summary.items() if key != "errors"}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
