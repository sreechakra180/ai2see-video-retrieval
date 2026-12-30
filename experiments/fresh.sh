#!/usr/bin/env bash
# From an empty Kaggle machine to a finished step, so the notebook cell stays one line:
#   !curl -sL https://raw.githubusercontent.com/sreechakra180/ai2see-video-retrieval/main/experiments/fresh.sh | bash -s stage4_baseline.sh
R=/kaggle/temp/repo; W=/kaggle/temp; mkdir -p "$W"
[ -d "$R/.git" ] || git clone -q https://github.com/sreechakra180/ai2see-video-retrieval "$R"
cd "$R" && git pull -q && git rev-parse HEAD
[ -f "$W/pip.ok" ] || { pip install -q -r requirements.txt 2>&1 | tail -2; touch "$W/pip.ok"; }
[ -f "$W/index/meta.json" ] || bash experiments/setup.sh "$W"
[ -z "$1" ] || bash "experiments/$1" "$W" "${@:2}"
