#!/usr/bin/env bash
# Rebuild a fresh GPU machine: clips and weights in parallel, then the index. usage: setup.sh WORKDIR
set -euo pipefail
W="$1"; mkdir -p "$W"; cd "$(dirname "$0")/.."
bash experiments/clips.sh "$W/videos" > "$W/clips.txt" 2>&1 &
python - > "$W/weights.txt" 2>&1 <<'P' &
from huggingface_hub import snapshot_download
for m in ("google/siglip2-so400m-patch14-384", "Qwen/Qwen3-VL-2B-Instruct"):
    print(snapshot_download(m), flush=True)
P
for j in $(jobs -p); do wait "$j"; done
ls -la "$W/videos"
python main.py index --videos "$W/videos" --out "$W/index" 2> "$W/index_err.txt" | tail -14
