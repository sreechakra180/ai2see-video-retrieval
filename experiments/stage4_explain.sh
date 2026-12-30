#!/usr/bin/env bash
# Scores behind the public queries whose result changed, plus the two wrong moments. usage: stage4_explain.sh WORKDIR
cd "$(dirname "$0")/.."; mkdir -p "$1/s4exp"
python experiments/explain.py "$1/index" queries.json "$1/s4exp/explain.json" Q04 Q07 Q12 Q22 Q24 2> "$1/s4exp/err.txt" | tee "$1/s4exp/explain.txt"
cd "$1" && zip -qr /kaggle/working/s4exp.zip s4exp
