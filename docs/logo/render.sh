#!/usr/bin/env bash
# Render the PNG and ICO exports with headless Chromium and ImageMagick.
# Usage: CHROME=/path/to/chrome docs/logo/render.sh
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-chromium}"
mkdir -p png

shot() { # svg png width height
  # Chromium will not load a file from a data: page, so use a page on disk.
  echo "<body style='margin:0'><img src='$1' width='$3' height='$4'>" > .shot.html
  "$CHROME" --headless --no-sandbox --disable-gpu --hide-scrollbars \
    --default-background-color=00000000 --window-size="$3,$4" \
    --screenshot="$PWD/$2" "file://$PWD/.shot.html" >/dev/null 2>&1
}
trap 'rm -f .shot.html' EXIT

for f in pybkt-mark*.svg; do
  shot "$f" "png/${f%.svg}-512.png" 512 512
done
for f in pybkt-logo-horizontal*.svg; do
  shot "$f" "png/${f%.svg}.png" 980 400
done
for f in pybkt-logo-stacked*.svg; do
  shot "$f" "png/${f%.svg}.png" 480 524
done
shot pybkt-avatar.svg png/pybkt-avatar-512.png 512 512
shot pybkt-avatar.svg png/apple-touch-icon.png 180 180
shot overview.svg png/overview.png 1100 1170
shot social-preview.svg png/social-preview.png 1280 640
for size in 16 32 48; do
  shot pybkt-mark-small.svg "png/favicon-$size.png" "$size" "$size"
done
convert png/favicon-16.png png/favicon-32.png png/favicon-48.png favicon.ico
