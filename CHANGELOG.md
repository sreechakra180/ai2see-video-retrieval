# Changelog

## Stage 1: find the moment
- SigLIP2 index of full frames and 2x3 tiles at 2 fps; saved to disk, queried separately.
- Before/after clauses are parsed out of the caption and applied as a time window.
- Compared CLIP B/32, CLIP L/14-336, SigLIP2 base and SigLIP2 so400m.

## Stage 2: small objects and interactions
- Added a second pass: Qwen3-VL-2B checks 12 shortlisted frames, each with its neighbours.
- Index now stores 1280 px frames instead of 640 px, because search must not open the videos.
- `score` is now the second pass's yes-probability when a GPU is present.
- New options `--verify auto|on|off` and `--candidates N`. Commands and output format are unchanged.
- Added tests, evaluation labels and `experiments/setup.sh` to rebuild a machine from scratch.
- To reproduce Stage 1: `git checkout a53ceb7`, or `--verify off` for the same ranking.

## Stage 3: no matching evidence
- Requests without evidence return `{"id": ..., "status": "NOT_FOUND"}`. The FOUND format is unchanged.
- Added a strict single-frame question on the best three moments, and the option `--strict-below LOGODDS|off`.
- Added calibration and held-out requests, an evaluator and two rejection tests.
- To reproduce the Stage 2 answers: `git checkout 481393f`.

## Stage 4: event order and repeated search
- The second pass scans 800 px images instead of 1280 px. The strict question still sees full size.
- New option `--scan-side PIXELS`, default 800; `--scan-side 0` gives the Stage 3 answers and speed.
- Added labels for Q21-Q24, 24 event-order requests, a latency benchmark and `experiments/explain.py`.
- Tried and removed: two new versions of the before/after windows, and screening candidates on one small image.
- The two commands and the output format are unchanged. To reproduce Stage 3: `git checkout a82dc2c`.
