#!/usr/bin/env bash
# Regenerate the strict and held-out score files on a fresh machine and check them. usage: stage3_rerun.sh WORKDIR
cd "$(dirname "$0")/.."; W="$1"; mkdir -p "$W/s3"
cp results/stage3/2B-ctx1_calibration.json "$W/s3/"
bash experiments/confirm_top3.sh "$W" > "$W/top3_print.txt" 2>&1
bash experiments/heldout.sh "$W" | grep " rule "
