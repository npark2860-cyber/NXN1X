"""Switch 2 (NVN2) shader container: the control bytes the bridge keeps, followed by the code area.

The layout mirrors Control2 in source/src/video_core/nvn/nvn_shader_env.h and the file written by
NXN1X_FAILED_SHADER_DUMP (nvn_shader_bridge.cpp DumpFailedShader).
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

MAGIC = 0x98761234
VERSION = 0xC9
CONTROL_READ_SIZE = 0xBC
C1_BEGIN_OFFSET = 0x40
CODE_SIZE_OFFSET = 0x44
STAGE_OFFSET = 0x56
GRAPHICS_HEADER_SIZE = 0x80
INSTRUCTION_SIZE = 16
MAXIMUM_INSTRUCTIONS = 65536

STAGE_COMPUTE = 5
STAGE_TASK = 6
STAGE_MESH = 7
HEADERLESS_STAGES = frozenset({STAGE_COMPUTE})


class ContainerError(ValueError):
    """The bytes are not a usable NVN2 container; the message says which check failed."""


@dataclass(frozen=True)
class Container:
    control: bytes
    code: bytes
    stage: int
    c1_begin: int
    instruction_begin: int

    @property
    def raw_identity(self) -> str:
        """Identity of the unchanged guest input kept by the bridge (control bytes and code area)."""
        return hashlib.sha256(self.control + self.code).hexdigest()

    @property
    def code_identity(self) -> str:
        return hashlib.sha256(self.code).hexdigest()

    @property
    def c1(self) -> bytes:
        return self.code[self.c1_begin :]

    @property
    def instruction_bytes(self) -> bytes:
        return self.code[self.instruction_begin : self.c1_begin]

    @property
    def instruction_count(self) -> int:
        return (self.c1_begin - self.instruction_begin) // INSTRUCTION_SIZE

    def instructions(self):
        """Yield each 128-bit instruction as an int (little endian)."""
        area = self.instruction_bytes
        for offset in range(0, len(area), INSTRUCTION_SIZE):
            yield int.from_bytes(area[offset : offset + INSTRUCTION_SIZE], "little")


def _control_word(control: bytes, offset: int) -> int:
    return struct.unpack_from("<I", control, offset)[0]


def parse(data: bytes, stage_hint: int | None = None) -> Container:
    """Split a dump into control and code and check every boundary it states.

    The stage is the control section's stage byte (NVN stage numbers; 5 compute, 6 task, 7 mesh).
    stage_hint is a stage the caller knows from elsewhere, such as the dump's file name; a
    disagreement is an error.
    """
    if len(data) < CONTROL_READ_SIZE:
        raise ContainerError(f"shorter than the control bytes ({len(data)} < {CONTROL_READ_SIZE})")
    control = data[:CONTROL_READ_SIZE]
    if _control_word(control, 0) != MAGIC:
        raise ContainerError("control magic mismatch")
    if _control_word(control, 4) != VERSION:
        raise ContainerError(f"control version {_control_word(control, 4):#x}")
    code = data[CONTROL_READ_SIZE:]
    code_size = _control_word(control, CODE_SIZE_OFFSET)
    if code_size != len(code):
        raise ContainerError(f"code area is {len(code)} bytes, control says {code_size}")
    c1_begin = _control_word(control, C1_BEGIN_OFFSET)
    if c1_begin > code_size:
        raise ContainerError(f"c1 begins at {c1_begin:#x}, past the code area ({code_size:#x})")
    stage = _resolve_stage(control[STAGE_OFFSET], stage_hint)
    instruction_begin = 0 if stage in HEADERLESS_STAGES else GRAPHICS_HEADER_SIZE
    if instruction_begin > c1_begin:
        raise ContainerError("stage header does not fit before c1")
    span = c1_begin - instruction_begin
    if span % INSTRUCTION_SIZE:
        raise ContainerError(f"instruction area of {span} bytes is not a multiple of {INSTRUCTION_SIZE}")
    if span // INSTRUCTION_SIZE > MAXIMUM_INSTRUCTIONS:
        raise ContainerError(f"{span // INSTRUCTION_SIZE} instructions exceed the capture limit")
    return Container(control=control, code=code, stage=stage, c1_begin=c1_begin, instruction_begin=instruction_begin)


def _resolve_stage(control_stage: int, stage_hint: int | None) -> int:
    if control_stage > STAGE_MESH:
        raise ContainerError(f"control stage byte {control_stage} out of range")
    if stage_hint is not None and stage_hint != control_stage:
        raise ContainerError(f"stage hint {stage_hint} disagrees with control stage byte {control_stage}")
    return control_stage


def build(stage: int, instructions: list[int], c1: bytes = b"") -> bytes:
    """Make a container from parts. Used by tests and by tools that wrap extracted programs."""
    header = b"" if stage in HEADERLESS_STAGES else bytes(GRAPHICS_HEADER_SIZE)
    body = b"".join(value.to_bytes(INSTRUCTION_SIZE, "little") for value in instructions)
    code = header + body + c1
    control = bytearray(CONTROL_READ_SIZE)
    struct.pack_into("<II", control, 0, MAGIC, VERSION)
    struct.pack_into("<I", control, C1_BEGIN_OFFSET, len(header) + len(body))
    struct.pack_into("<I", control, CODE_SIZE_OFFSET, len(code))
    control[STAGE_OFFSET] = stage
    return bytes(control) + code
