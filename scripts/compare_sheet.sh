#!/usr/bin/env bash
# Golden-vs-candidate contact sheet: 6 evenly spaced frames of each video, golden on top, candidate below.
# The reviewer and the maker look at this before any hand-off (docs/taste/GOLDEN.md). CPU only, ~2 s.
# Faint red boxes mark Instagram's overlay zones on every frame (header y<140, action rail x>920 for y 760-1530,
# caption/nav y>=1530) so occluded payoffs show in the sheet. NO_OVERLAY=1 turns them off.
# Usage: scripts/compare_sheet.sh GOLDEN.mp4 CANDIDATE.mp4 OUT.png [frames=6]
set -euo pipefail
g=$1; c=$2; out=$3; n=${4:-6}
row() {
  local d; d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$1")
  local ov="drawbox=0:0:1080:140:red@0.22:fill,drawbox=920:760:160:770:red@0.22:fill,drawbox=0:1530:1080:390:red@0.22:fill,"
  [ -n "${NO_OVERLAY:-}" ] && ov=""
  ffmpeg -v error -y -i "$1" -vf "${ov}fps=$n/$d,scale=270:-1,tile=${n}x1" -frames:v 1 "$2"
}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
row "$g" "$tmp/g.png"; row "$c" "$tmp/c.png"
ffmpeg -v error -y -i "$tmp/g.png" -i "$tmp/c.png" -filter_complex vstack "$out"
echo "$out (top: golden $g, bottom: $c)"
