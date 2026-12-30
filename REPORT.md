# Stage 4 report: event order and repeated search

**Bottleneck:** the second pass. Each query shows about 20 clips to Qwen3-VL-2B, and image tokens dominate the cost.
**Improvement:** scan on 800 px images instead of 1280 px. The strict question that decides FOUND or NOT_FOUND still sees full size.
**Result:** 2.4x faster per query. Errors are equal on 76 requests used to choose and check it, and one higher on the 24 public queries.

## Measurements

One Tesla T4 on Kaggle, the same index, the same 24 queries, run one after the other by `experiments/bench.py`.

| | Baseline (Stage 3, `a82dc2c`) | Final |
|---|---|---|
| Indexed frames, 7 crops each | 480 | same index |
| Index build time | 214.5 s, plus 4.9 s model load | same |
| Index size on disk | 94.7 MB | same |
| Cold start, median of 3 | 63.1 s | 35.8 s |
| **Warm query, median** | **21.4 s** | **8.8 s** |
| **Warm query, p95** | **22.9 s** | **9.3 s** |
| Median of each pass | 21.4 / 21.3 / 21.3 s | 8.9 / 8.8 / 8.8 s |
| Peak GPU memory (PyTorch) | 7.6 GB | 7.6 GB |

Cold start is a new `main.py search` process with one query; it includes that command's own warm-up query, so the query is computed twice.
Weights were already on disk. Warm means one warm-up query, then three full passes with every query timed on its own (72 timings).
Text encoding, frame loading and both verifier questions are inside the timing, and the GPU is synchronised before each clock reading.
Nothing is cached between queries except the loaded models and the index in memory. All three passes gave identical answers.

## How the setting was chosen

The rules were committed before each result was read (`results/stage4/plan.md`). An error is a wrong moment, a lost match or a false match.

| Candidate | Errors, 40 requests to choose | s/query* | Errors, 36 requests to check |
|---|---|---|---|
| Baseline, 1280 px | 7 | 19.9 | 8 |
| Screening: one small image each, full check of the best 8 | 7 | 16.0 | |
| 1088 px | 7 | 15.3 | |
| 960 px | 7 | 10.6 | |
| **800 px** | **7** | **7.9** | **8** |
| 640 px | 8 | 5.8 | |

*Two processes shared the machine here, so these only rank the candidates. The rule was: the fastest with no more errors than the
baseline, then at most one more error on the check set. Calibration and held-out requests only say whether an event exists, so for 52 of the 76
only FOUND or NOT_FOUND is tested, not the time.

**Trade-off in evidence quality, 24 public queries:**

| | Right moment | Wrong moment | Match lost | Absent rejected |
|---|---|---|---|---|
| Baseline | 17 | Q12, Q22 | Q04 | 4 of 4 |
| Final | 16 | Q12, Q22 | Q07, Q24 | 4 of 4 |

The setting was not re-chosen after seeing this. `--scan-side 0` restores the baseline.

## Event order: tried, not improved

Before/after clauses become a time window around the anchor event. Two new parsers with better window edges were compared with the submitted one.
On 12 development requests the right moment stayed in the shortlist for 6 of 9 with the submitted code and 4 of 9 with either new one; final
answers had 6, 7 and 6 errors. The submitted version stays. **Event order remains the weakest part:** the final
system fails 13 of the 24 self-written order requests (the baseline 12), although Q05 and Q23 are right.

## Two failures

Scores are log-odds of "yes", from `experiments/explain.py` (`results/stage4/explain.txt`).

**1. Q07, small red hydrant: lost by the speed-up.** The hydrant stands at the edge of V2 for almost the whole minute, and the baseline
found it at V2 @ 11.5 s. At full size the scan gives that frame +1.67; at 800 px the same frame gets -5.66 and the best of all 18 scanned frames -4.19,
so the strict question is never asked. The right frames were still proposed; the model no longer sees the object. Q24 fails the same way:
the small walker at V3 @ 55.5 s falls from +2.36 to -0.05, pedestrians in the parking lot (V2) take the top places, and the
strict question rightly rejects them. *Next step, not tested:* scan the tile that matched best in the first pass, not the whole frame.

**2. Q22, bus in front of the orange lift: wrong moment in both versions.** The answer is V2 @ 16.5 s. The bus reaches the lift at 17.75 s and
stays there until 22.0 s, so the answer is 1.25 s early. The before-the-cyclist part worked. The scan ranks 16.5 s first (+1.97) and the right 18.0 s fourth
(+0.94): bus and lift are both in view, and "in front of" is judged loosely. The strict question passes 16.5 s by only +0.02 and the search
returns the first pass. The third moment, 21.5 s, is right and scores +0.13, but taking the best strict score is no fix: in the baseline it
would choose 15.5 s, also wrong. The margins are too small to separate these frames.

## AI log

Code was written with Claude Code; the full log is in `AGENT_LOG.md`.
- **Rejected:** a sub-agent's 117-line parser for event order. It read well and passed its own tests, but the measurement above showed fewer
  reachable moments, so it was removed.
- **Changed:** the first speed-up idea, screening, was expected to reach 15-17 s but measured 16.0 s with a risk of dropping the best frame.
  Shrinking the images but keeping every candidate was twice as fast.

## Limits

All requests use the same four clips, and labels were read off the footage by the agent. A difference of one or two requests is noise.
Without a GPU there is no second pass and nothing is rejected. Clips on Kaggle were rebuilt from the public originals, so encoding differs slightly.
