#!/usr/bin/env bash
# usage: confirm_top3.sh WORKDIR   (calibration on GPU 0 and the 20 queries split over both GPUs)
cd "$(dirname "$0")/.."; W="$1"; O="$W/s3d"; mkdir -p "$O"
python -c "import json; q=json.load(open('queries.json')); [json.dump(q[i::2], open(f'$O/half{i}.json','w')) for i in (0,1)]"
half() { CUDA_VISIBLE_DEVICES=$1 python experiments/dump_odds.py "$W/index" "$O" Qwen/Qwen3-VL-2B-Instruct:1 "$O/half$1.json" > "$O/dump$1.txt" 2>&1
         CUDA_VISIBLE_DEVICES=$1 python experiments/confirm_top3.py "$W/index" "$O/top3_half$1.json" "$O/2B-ctx1_half$1.json" > "$O/log$1.txt" 2>&1; }
CUDA_VISIBLE_DEVICES=0 python experiments/confirm_top3.py "$W/index" "$O/top3_calibration.json" "$W/s3/2B-ctx1_calibration.json" > "$O/calib.txt" 2>&1
half 0 & half 1 & wait
grep -hE "^[PNQ][0-9]+|Error" "$O"/calib.txt "$O"/log*.txt; cd "$W" && zip -qr /kaggle/working/s3d.zip s3d
