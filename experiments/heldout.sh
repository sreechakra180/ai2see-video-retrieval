#!/usr/bin/env bash
# Scan and strict scores for heldout.json, half per GPU. usage: heldout.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; O="$W/s3e"; mkdir -p "$O"
python -c "import json; q=json.load(open('experiments/heldout.json')); [json.dump(q[i::2], open(f'$O/held{i}.json','w')) for i in (0,1)]"
half() { CUDA_VISIBLE_DEVICES=$1 python experiments/dump_odds.py "$W/index" "$O" Qwen/Qwen3-VL-2B-Instruct:1 "$O/held$1.json" > "$O/dump$1.txt" 2>&1
         CUDA_VISIBLE_DEVICES=$1 python experiments/confirm_top3.py "$W/index" "$O/top3_held$1.json" "$O/2B-ctx1_held$1.json" > "$O/log$1.txt" 2>&1; }
half 0 & half 1 & wait
python experiments/decide.py "$W"/s3d/top3_calibration.json "$O"/top3_held?.json "$W"/s3d/top3_half?.json
cd "$W" && zip -qr /kaggle/working/s3e.zip s3d s3e
