#!/usr/bin/env bash
# Order-window comparison (three parsers), then the screening sweep on both GPUs. usage: stage4_select.sh WORKDIR
# Needs the rejected parsers and screening code, so check out b4f0767 to repeat it.
cd "$(dirname "$0")/.."; W="$1"; O="$W/s4sel"; mkdir -p "$O/sweep"
Q="queries.json experiments/temporal.json"; T="python experiments/order_table.py $W/index"
[ -d "$W/frozen" ] || git worktree add -q -f "$W/frozen" a82dc2ce6f4523e5f9dbc9181cbfd739f393380b
CUDA_VISIBLE_DEVICES=0 $T "$O/order_submitted.json" $Q --repo "$W/frozen" > "$O/order_submitted.txt" 2> "$O/err0.txt" &
CUDA_VISIBLE_DEVICES=1 $T "$O/order_full.json" $Q > "$O/order_full.txt" 2> "$O/err1.txt" &
wait
CUDA_VISIBLE_DEVICES=0 $T "$O/order_simple.json" $Q --parser experiments/query_simple.py > "$O/order_simple.txt" 2> "$O/err2.txt" &
CUDA_VISIBLE_DEVICES=1 python experiments/order_probe.py "$W/index" $Q > "$O/probe_full.txt" 2> "$O/err3.txt" &
wait
for v in submitted simple full; do echo "== $v"; cat "$O/order_$v.txt"; done; tail -n 2 "$O"/err?.txt | cut -c1-300
S="experiments/calibration.json experiments/heldout.json"
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g python experiments/screen_sweep.py "$W/index" "$O/sweep" $S --shard $g/2 > "$O/sweep$g.txt" 2>&1 & done
wait
tail -n 2 "$O"/sweep?.txt; python experiments/screen_table.py "$O"/sweep/*.json | tee "$O/screen_table.txt"

# Full answers of each version on the event-order requests and the 24 public queries, screening off
rm -rf "$W/simple"; git worktree prune; git worktree add -q -f --detach "$W/simple" HEAD; cp experiments/query_simple.py "$W/simple/vidsearch/query.py"
python -c "import json,sys; json.dump([{'id':q['id'],'text':q['text']} for f in sys.argv[2:] for q in json.load(open(f,encoding='utf-8'))], open(sys.argv[1],'w'))" "$O/order_q.json" $Q
run() { (cd "$2" && CUDA_VISIBLE_DEVICES=$1 python main.py search --index "$W/index" --queries "$O/order_q.json" --out "$O/answers_$3.json") > "$O/answers_$3.txt" 2> "$O/answers_$3.err"; }
(run 0 "$W/frozen" submitted; run 0 "$PWD" full) & run 1 "$W/simple" simple & wait
tail -qn 1 "$O"/answers_*.txt; for v in submitted simple full; do python - "$O" $v <<'P'
import json, sys
a = json.load(open(f"{sys.argv[1]}/answers_{sys.argv[2]}.json"))
for s in "QDH":
    json.dump([r for r in a if r["id"][0] == s], open(f"{sys.argv[1]}/{sys.argv[2]}-{s}.json", "w"))
P
python experiments/evaluate.py "$O/$v-Q.json" "$O/$v-D.json" "$O/$v-H.json"; done | tee "$O/answers_table.txt"
cd "$W" && zip -qr /kaggle/working/s4sel.zip s4sel
