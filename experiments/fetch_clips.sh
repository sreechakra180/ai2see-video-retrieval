#!/usr/bin/env bash
# Rebuild the one-minute clips from the public CC BY 4.0 MEVA originals at the
# offsets listed in CREDIT.txt, so the supplied MP4s never leave the reviewer's machine.
# usage: fetch_clips.sh OUTDIR ID OFFSET_S URL [ID OFFSET_S URL ...]
set -euo pipefail
out=$1; shift; mkdir -p "$out"
while [ $# -ge 3 ]; do
  [ -f "$out/$1.mp4" ] || ffmpeg -nostdin -loglevel error -y -ss "$2" -i "$3" -t 60 -an \
    -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$out/$1.mp4" &
  shift 3
done
wait
ls -la "$out"
