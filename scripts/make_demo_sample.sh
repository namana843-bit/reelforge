#!/usr/bin/env bash
# Build a demo "reel" from a Creative Commons street clip and burn in a caption
# that contains an @handle, so handle-swap has something realistic to work on.
#
#   ./scripts/make_demo_sample.sh [out.mp4]
#
# Source clip: "Walk behind street sweeper" (Wikimedia Commons, CC BY-SA).
# The burned-in caption is added here; it is not part of the original video.
set -euo pipefail

OUT="${1:-examples/sample_in.mp4}"
SRC_URL="https://upload.wikimedia.org/wikipedia/commons/6/66/Walk_behind_street_sweeper.webm"
SRC="${TMPDIR:-/tmp}/handleswap_demo_source.webm"
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OLD_HANDLE="@filmyard"

mkdir -p "$(dirname "$OUT")"
if [ ! -f "$SRC" ]; then
  echo "downloading demo clip -> $SRC"
  curl -sL --max-time 120 -o "$SRC" "$SRC_URL"
fi

# Crop the 16:9 source to a 9:16 window and scale to 1080x1920, 8 seconds.
# Caption 1 (@handle alone) shows 1.5s-3.6s, caption 2 (sentence with the
# handle) shows 4.2s-6.8s so the tool has to handle two regions.
ffmpeg -v error -y -i "$SRC" -t 8 \
  -vf "crop=608:1080:656:0,scale=1080:1920:flags=lanczos,\
drawtext=fontfile=${FONT}:text='${OLD_HANDLE}':fontcolor=white:fontsize=86:borderw=6:bordercolor=black@0.85:x=(w-text_w)/2:y=1330:enable='between(t,1.5,3.6)',\
drawtext=fontfile=${FONT}:text='follow ${OLD_HANDLE} for more':fontcolor=white:fontsize=62:borderw=5:bordercolor=black@0.85:x=(w-text_w)/2:y=1330:enable='between(t,4.2,6.8)'" \
  -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p -c:a aac -b:a 96k -movflags +faststart \
  "$OUT"

echo "wrote $OUT"
