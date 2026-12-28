#!/usr/bin/env bash
# Run verifier variants in parallel, one per GPU.
# usage: compare.sh INDEX QUERIES OUTDIR VARIANTS_GPU0 [VARIANTS_GPU1]
set -uo pipefail
mkdir -p "$3"; cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES=0 python experiments/verify_ablation.py "$1" "$2" "$3" $4 > "$3/gpu0.txt" 2>&1 &
[ -n "${5:-}" ] && CUDA_VISIBLE_DEVICES=1 python experiments/verify_ablation.py "$1" "$2" "$3" $5 > "$3/gpu1.txt" 2>&1 &
wait
grep -hE "hit@1|MISS|Error" "$3"/gpu*.txt
(cd "$3/.." && zip -qr "/kaggle/working/$(basename "$3").zip" "$(basename "$3")")
