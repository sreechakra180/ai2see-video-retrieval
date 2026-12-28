#!/usr/bin/env bash
# Run the unmodified Stage 1 commit on the current clips and queries.
# usage: run_frozen.sh VIDEOS OUTDIR
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd); videos=$1; out=$2; mkdir -p "$out"
bash "$repo/experiments/clips.sh" "$videos"
[ -d /tmp/frozen ] || git -C "$repo" worktree add -f /tmp/frozen a53ceb79a6aa618c48d6b04d506051594635216b
for v in V3 V4; do
  ffmpeg -nostdin -loglevel error -y -i "$videos/$v.mp4" -vf "fps=1/5,scale=960:-1,tile=3x4" -frames:v 1 -q:v 3 "$out/$v.jpg"
done
cd /tmp/frozen
python main.py index --videos "$videos" --out /tmp/index_frozen 2>"$out/err.txt"
python main.py search --index /tmp/index_frozen --queries "$repo/queries.json" --out "$out/answers.json" --sheet "$out/sheet.jpg" 2>>"$out/err.txt"
python experiments/q05_probe.py /tmp/index_frozen "$repo/queries.json" 2>>"$out/err.txt" | tee "$out/top5.txt"
