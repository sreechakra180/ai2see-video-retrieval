#!/usr/bin/env bash
# Tests, CLI search and before/after sheets, in parallel. usage: final_run.sh INDEX QUERIES OUTDIR "IDS"
set -uo pipefail
mkdir -p "$3"; cd "$(dirname "$0")/.."
python -m pytest -q tests > "$3/tests.txt" 2>&1 &
CUDA_VISIBLE_DEVICES=0 python main.py search --index "$1" --queries "$2" --out "$3/answers.json" --sheet "$3/contact_sheet.jpg" > "$3/search.txt" 2> "$3/search_err.txt" &
[ -n "${4:-}" ] && CUDA_VISIBLE_DEVICES=1 python experiments/before_after.py "$1" "$2" "$3" $4 > "$3/ba.txt" 2>&1 &
wait
python -c "import json,sys; m=json.load(open(sys.argv[1]+'/meta.json')); m.pop('frames'); print(json.dumps(m))" "$1" > "$3/index_stats.txt"
du -sm "$1" >> "$3/index_stats.txt"
tail -n 3 "$3/tests.txt" "$3/search.txt" "$3/ba.txt" "$3/index_stats.txt" 2>/dev/null
(cd "$3/.." && zip -qr "/kaggle/working/$(basename "$3").zip" "$(basename "$3")")
