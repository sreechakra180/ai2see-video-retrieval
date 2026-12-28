#!/usr/bin/env bash
# Cropped, time-ordered strips for checking an answer against the footage.
# usage: strip.sh VIDEO START_S DURATION_S FPS CROP(w:h:x:y) TILE(cxr) OUT.jpg
set -euo pipefail
ffmpeg -nostdin -loglevel error -y -ss "$2" -i "$1" -t "$3" \
  -vf "fps=$4,crop=$5,drawtext=text='%{pts\:flt\:$2}':fontsize=28:fontcolor=yellow:box=1:boxcolor=black,tile=$6" \
  -frames:v 1 -q:v 3 "$7"
