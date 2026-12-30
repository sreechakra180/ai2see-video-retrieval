#!/usr/bin/env bash
# Freeze the Stage 3 system (a82dc2c) on all 24 public queries, answers first, then latency. usage: stage4_baseline.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; O="$W/s4base"; mkdir -p "$O"
rm -rf "$W/frozen"; git worktree prune; git worktree add -q -f "$W/frozen" a82dc2ce6f4523e5f9dbc9181cbfd739f393380b
(cd "$W/frozen" && python main.py search --index "$W/index" --queries "$OLDPWD/queries.json" --out "$O/answers.json" --sheet "$O/contact_sheet.jpg") > "$O/search.txt" 2> "$O/err.txt" &
CUDA_VISIBLE_DEVICES=1 python experiments/dump_odds.py "$W/index" "$O" Qwen/Qwen3-VL-2B-Instruct:1 queries.json > "$O/dump.txt" 2>&1 &
wait
cat "$O/search.txt"; python -c "import json,sys; [print(x) for x in json.load(open(sys.argv[1]))[-4:]]" "$O/answers.json"
cd "$W" && zip -qr /kaggle/working/s4base.zip s4base
