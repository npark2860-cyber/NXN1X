#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Packs a set of vectors recorded on a device into one flat file for ampere_tests.

The set is a folder with manifest.json and ampere_orin.u32.gz: for every operation a native
program and the rows it produced on the device, one row a thread, inputs first. The packed file
is local test input: it holds recorded programs and stays out of the repository.

Layout, little endian: "AMPORIN1", u32 operations, then for each operation
  name, ins, outs      each u32 length and that many bytes
  u32 words, the program's words
  u32 words, the rows' words
"""

import argparse
import gzip
import json
import struct
import sys
from pathlib import Path

MAGIC = b"AMPORIN1"


def text(value):
    data = value.encode("ascii")
    return struct.pack("<I", len(data)) + data


def words(data):
    if len(data) % 4:
        raise ValueError("a block of the set is not whole words")
    return struct.pack("<I", len(data) // 4) + data


def pack(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    blob = gzip.decompress((folder / "ampere_orin.u32.gz").read_bytes())
    out = [MAGIC, struct.pack("<I", len(manifest["ops"]))]
    for op in manifest["ops"]:
        program_at, program_size = op["prog"]
        rows_at, rows_size = op["rows"]
        out.append(text(op["name"]))
        out.append(text(op["ins"]))
        out.append(text(op["outs"]))
        out.append(words(blob[program_at:program_at + program_size]))
        out.append(words(blob[rows_at:rows_at + rows_size]))
    return b"".join(out), len(manifest["ops"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder of the recorded set")
    parser.add_argument("output", type=Path, help="the packed file to write")
    arguments = parser.parse_args()
    packed, count = pack(arguments.folder)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(packed)
    print(f"{count} operations, {len(packed)} bytes: {arguments.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
