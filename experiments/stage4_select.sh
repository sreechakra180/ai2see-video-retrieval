#!/usr/bin/env bash
# Order-window comparison (three parsers), then the screening sweep on both GPUs. usage: stage4_select.sh WORKDIR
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
cd "$W" && zip -qr /kaggle/working/s4sel.zip s4sel
