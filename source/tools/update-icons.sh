#!/bin/sh -ex

# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# Updates main icons for eden

which magick || exit
which optipng || exit

VARIATION=${VARIATION:-base}

EDEN_BASE_SVG="dist/icon_variations/${VARIATION}.svg"
[ -f "$EDEN_BASE_SVG" ] || { echo "Error: missing ${VARIATION}.svg" >&2; exit; }

# Desktop / Windows / Qt icons

EDEN_DESKTOP_SVG="dist/dev.eden_emu.eden.svg"

cp "$EDEN_BASE_SVG" "$EDEN_DESKTOP_SVG"

magick -density 256x256 -background transparent "$EDEN_BASE_SVG" -define icon:auto-resize -colors 256 dist/eden.ico || exit
magick -density 256x256 -background transparent "$EDEN_BASE_SVG" -resize 256x256 dist/eden.bmp || exit

magick -size 256x256 -background transparent "$EDEN_BASE_SVG" -resize 256x256 dist/qt_themes/default/icons/256x256/eden.png || exit

optipng -o7 dist/qt_themes/default/icons/256x256/eden.png

# macOS
# TODO: Update Assets.car too

TMP_PNG="dist/eden-tmp.png"

magick -size 1024x1024 -background none "$EDEN_BASE_SVG" "$TMP_PNG" || exit

png2icns dist/eden.icns "$TMP_PNG" || echo 'non fatal'

rm "$TMP_PNG"
