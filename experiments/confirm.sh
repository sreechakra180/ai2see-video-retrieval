#!/usr/bin/env bash
# confirm.py with both model sizes in parallel, calibration queries only. usage: confirm.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; O="$W/s3c"; mkdir -p "$O"; C="$W/s3/2B-ctx1_calibration.json"
CUDA_VISIBLE_DEVICES=0 python experiments/confirm.py "$W/index" "$O/2B.json" Qwen/Qwen3-VL-2B-Instruct "$C" > "$O/2B.txt" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python experiments/confirm.py "$W/index" "$O/4B.json" Qwen/Qwen3-VL-4B-Instruct "$C" > "$O/4B.txt" 2>&1 &
wait; tail -qn 1 "$O"/*.txt; cd "$W" && zip -qr /kaggle/working/s3c.zip s3c
