#!/usr/bin/env bash
# End-to-end errors and speed of each candidate. usage: stage4_side.sh WORKDIR SET NAME=OPTIONS ...
#   SET is "select" (calibration + D) or "guard" (held-out + H); the baseline always runs too.
#   "screen" was rejected and its code removed; check out 6f7c80b to repeat that candidate.
cd "$(dirname "$0")/.."; W="$1"; O="$W/s4side/$2"; mkdir -p "$O"; SET="$2"; shift 2
if [ "$SET" = select ] && [ $# = 0 ]; then
  set -- "screen=--screen 8 --screen-side 640" s1088="--scan-side 1088" s960="--scan-side 960" s800="--scan-side 800" s640="--scan-side 640"
fi
[ "$SET" = guard ] && [ $# = 0 ] && set -- s800="--scan-side 800"  # chosen on "select"
python - "$SET" "$O/q.json" <<'P'
import json, sys
name, letter = {"select": ("calibration", "D"), "guard": ("heldout", "H")}[sys.argv[1]]
load = lambda f: json.load(open(f"experiments/{f}.json", encoding="utf-8"))
json.dump([{"id": q["id"], "text": q["text"]} for q in load(name) + [q for q in load("temporal") if q["id"][0] == letter]], open(sys.argv[2], "w"))
P
worker() { g=$1; shift; for c in "$@"; do
  CUDA_VISIBLE_DEVICES=$g python main.py search --index "$W/index" --queries "$O/q.json" --out "$O/${c%%=*}.json" ${c#*=} > "$O/${c%%=*}.txt" 2> "$O/${c%%=*}.err"
done; }
A=(); B=(); i=0; for c in "baseline=--scan-side 0" "$@"; do if [ $((i % 2)) = 0 ]; then A+=("$c"); else B+=("$c"); fi; i=$((i + 1)); done
worker 0 "${A[@]}" & worker 1 "${B[@]}" & wait
for c in "baseline=" "$@"; do n="${c%%=*}"; tail -n 1 "$O/$n.txt"; python experiments/evaluate.py "$O/$n.json" || tail -n 3 "$O/$n.err"; done | tee "$O/table.txt"
cd "$W" && zip -qr /kaggle/working/s4side.zip s4side
