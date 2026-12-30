#!/usr/bin/env bash
# Tests, final answers for the 24 public queries, then latency of the submitted and the new system, one after the other on
# the same GPU with nothing else running. usage: stage4_final.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; O="$W/s4final"; mkdir -p "$O"; export CUDA_VISIBLE_DEVICES=0
save() { (cd "$W" && zip -qr /kaggle/working/s4final.zip s4final); }
git rev-parse HEAD | tee "$O/commit.txt"
[ -d "$W/frozen" ] || { git worktree prune; git worktree add -q -f "$W/frozen" a82dc2ce6f4523e5f9dbc9181cbfd739f393380b; }
python -m pytest -q tests 2>&1 | tail -3 | tee "$O/tests.txt"
python main.py search --index "$W/index" --queries queries.json --out "$O/answers.json" --sheet "$O/contact_sheet.jpg" 2> "$O/err.txt" | tee "$O/search.txt" | tail -5
python experiments/evaluate.py "$O/answers.json"
python -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['stats']))" "$W/index/meta.json"
save
B="python experiments/bench.py $W/index queries.json"
$B "$O/bench_submitted.json" --repo "$W/frozen" 2> "$O/berr0.txt"; save
$B "$O/bench_new.json" 2> "$O/berr1.txt"
save
