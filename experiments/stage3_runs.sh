#!/usr/bin/env bash
# Frozen Stage 2 answers on 20 queries (GPU 0) and calibration scores (GPU 1), in parallel.
set -uo pipefail
cd "$(dirname "$0")/.."; W="$1"; O="$W/s3"; mkdir -p "$O"
rm -rf /tmp/frozen2; git worktree prune; git worktree add -f /tmp/frozen2 481393f > /dev/null 2>&1
cp queries.json /tmp/q20.json
(cd /tmp/frozen2 && CUDA_VISIBLE_DEVICES=0 python main.py search --index "$W/index" --queries /tmp/q20.json --out "$O/baseline/answers.json" --sheet "$O/baseline/contact_sheet.jpg" > "$O/baseline.txt" 2> "$O/baseline_err.txt") &
CUDA_VISIBLE_DEVICES=1 python experiments/dump_odds.py "$W/index" "$O" Qwen/Qwen3-VL-2B-Instruct:1 experiments/calibration.json > "$O/calib.txt" 2>&1 &
bash experiments/strip.sh "$W/videos/V4.mp4" 0 60 1 640:560:760:280 10x6 "$O/v4_table.jpg" &
wait
tail -n 3 "$O/baseline.txt" "$O/calib.txt"; (cd "$W" && zip -qr /kaggle/working/s3.zip s3)
