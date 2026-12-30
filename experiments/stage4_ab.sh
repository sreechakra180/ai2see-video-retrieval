#!/usr/bin/env bash
# End-to-end answers of three systems on held-out + H + D: submitted, new without screening, new with screening (repo defaults).
# usage: stage4_ab.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; O="$W/s4ab"; mkdir -p "$O"
[ -d "$W/frozen" ] || git worktree add -q -f "$W/frozen" a82dc2ce6f4523e5f9dbc9181cbfd739f393380b
python - "$O" <<'P'
import json, sys
rows = [q for f in ("heldout", "temporal") for q in json.load(open(f"experiments/{f}.json", encoding="utf-8"))]
json.dump([{"id": q["id"], "text": q["text"]} for q in rows], open(sys.argv[1] + "/all.json", "w"))
P
run() { (cd "$2" && CUDA_VISIBLE_DEVICES=$1 python main.py search --index "$W/index" --queries "${Q:-$O/all.json}" --out "$O/$3.json" "${@:4}") > "$O/$3.txt" 2> "$O/$3.err"; }
(run 0 . new_screen; run 0 . new_noscreen --screen 0) &
(run 1 "$W/frozen" submitted; Q="$PWD/queries.json" run 1 . q24_noscreen --screen 0) &
wait
tail -qn 2 "$O"/*.err | cut -c1-200; tail -qn 3 "$O"/*.txt
python - "$O" <<'P'
import json, sys
for n in ("submitted", "new_noscreen", "new_screen"):  # one file per set, so evaluate.py prints them separately
    a = json.load(open(f"{sys.argv[1]}/{n}.json"))
    for s, ids in (("heldout", "PN"), ("H", "H"), ("D", "D")):
        json.dump([r for r in a if r["id"][0] in ids], open(f"{sys.argv[1]}/{n}-{s}.json", "w"))
P
python experiments/evaluate.py "$O"/*-*.json "$O/q24_noscreen.json"
cd "$W" && zip -qr /kaggle/working/s4ab.zip s4ab
