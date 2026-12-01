"""Names module offsets (sdk+0x..., main+0x...) from NSO images dumped by NXN1X_DUMP_MODULES, using each module's dynamic symbol table.
usage: symres.py <modules dir> <text with module+0xoffset tokens>"""
import re
import struct
import sys
from bisect import bisect_right
from pathlib import Path


def dyn_symbols(img: bytes):
    mod0 = struct.unpack_from("<I", img, 4)[0]
    if img[mod0:mod0 + 4] != b"MOD0":
        return []
    dyn = mod0 + struct.unpack_from("<i", img, mod0 + 4)[0]
    tags = {}
    off = dyn
    while off + 16 <= len(img):
        tag, val = struct.unpack_from("<qQ", img, off)
        off += 16
        if tag == 0:
            break
        tags.setdefault(tag, val)
    symtab, strtab = tags.get(6), tags.get(5)
    if symtab is None or strtab is None:
        return []
    nsyms = (strtab - symtab) // 24 if strtab > symtab else 0
    if 4 in tags:  # DT_HASH: nchain
        nsyms = struct.unpack_from("<I", img, tags[4] + 4)[0]
    out = []
    for i in range(nsyms):
        name_off, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", img, symtab + i * 24)
        if not value or shndx == 0 or (info & 0xF) != 2:
            continue
        end = img.find(b"\0", strtab + name_off)
        out.append((value, size, img[strtab + name_off:end].decode("ascii", "replace")))
    out.sort()
    return out


def main():
    mods = Path(sys.argv[1])
    text = Path(sys.argv[2]).read_text(errors="replace")
    tables = {}
    for tok in sorted(set(re.findall(r"\b(sdk|main|subsdk0|rtld)\+0x([0-9a-f]+)", text))):
        name, off = tok[0], int(tok[1], 16)
        if name not in tables:
            p = mods / f"{name}.bin"
            tables[name] = dyn_symbols(p.read_bytes()) if p.exists() else []
        syms = tables[name]
        keys = [s[0] for s in syms]
        i = bisect_right(keys, off) - 1
        label = "?"
        if i >= 0:
            v, sz, nm = syms[i]
            label = f"{nm}+{off - v:#x}" + ("" if not sz or off - v < sz else " (past its size)")
        print(f"{name}+{off:#x}\t{label}")


main()
