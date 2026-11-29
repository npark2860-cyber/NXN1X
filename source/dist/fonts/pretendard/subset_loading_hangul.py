"""Regenerate the loading font with FontTools and upstream v1.3.9's Pretendard-Medium.otf.

    python subset_loading_hangul.py path/to/Pretendard-Medium.otf
"""

import sys
from pathlib import Path
from xml.etree import ElementTree

from fontTools import subset
from fontTools.ttLib import TTFont


def main(source):
    directory = Path(__file__).resolve().parent
    catalog = ElementTree.parse(directory.parents[1] / "languages" / "ko_KR.ts")
    messages = catalog.findall(".//context[name='LoadingScreen']/message/translation")
    hangul = {ord(c) for message in messages for c in "".join(message.itertext()) if "가" <= c <= "힣"}
    font = TTFont(source, recalcTimestamp=False)
    if not hangul or not hangul.issubset(font.getBestCmap()):
        raise ValueError("The source font must cover the Korean loading messages")

    options = subset.Options()
    options.name_IDs = list(range(18))
    options.layout_features = []
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=hangul | {0x20})
    subsetter.subset(font)

    family = "NXN1X Loading Hangul"
    full_name = family + " Medium"
    ps_name = "NXN1XLoadingHangul-Medium"
    names = {
        1: full_name, 3: ps_name, 4: full_name, 6: ps_name, 16: family,
        13: (directory / "LICENSE.txt").read_text(encoding="utf-8"),
    }
    for record in font["name"].names:
        if record.nameID in names:
            record.string = names[record.nameID].encode(record.getEncoding())
    cff = font["CFF "].cff
    cff.fontNames[0] = ps_name
    top = cff.topDictIndex[0]
    top.FamilyName, top.FullName = family, full_name
    for fd in top.FDArray:
        fd.FontName = ps_name
    font.save(directory / "LoadingHangul-Medium.otf")


if __name__ == "__main__":
    main(sys.argv[1])
