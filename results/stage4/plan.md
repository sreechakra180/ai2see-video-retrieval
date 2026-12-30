# Stage 4 plan, written before any Stage 4 result was read

Baseline: the submitted Stage 3 system (a82dc2c), unchanged, on all 24 public queries.
Labels for Q21-Q24 and 24 event-order requests (D01-D12, H01-H12) were made from the footage first (9b676f8).

**1. Before/after windows (accuracy).** Three versions: submitted, simple parser (`experiments/query_simple.py`), full parser
(`vidsearch/query.py` at this commit). Measured by `experiments/order_table.py`: can a labelled frame still reach the
12-frame shortlist? Choose on D; a tie goes to the simpler code. Then confirm on H.
Caveat: the simple parser was written after reading the wording of D and H, but before any scores, so H is not a clean
test of the grammar. The hidden collection is.

**2. Screening (speed, the one measured improvement).** Bottleneck: about 18 full clips per query in the second pass.
Screen the shortlist on one small image each and fully check only the best K. Resolution (448, 640, 896) and K (3 to 8)
are chosen on the 28 calibration requests by `experiments/screen_table.py`: most best-frames kept, then lowest time.
The 24 held-out requests are looked at once, for confirmation.
It ships only if, over held-out + H (48 requests), it gives at most one more error than the same system without it.

**3. Latency.** `experiments/bench.py` for both systems: same T4, same index, same 24 queries and frame resolution, one
warm-up, three timed passes, GPU synchronised, nothing cached between queries.

## Addendum, after the sweep and before any end-to-end run

- **Windows:** the submitted version reached 6 of 9 labelled moments on D, both new parsers 4 of 9. The submitted one stays.
- **Screening:** the setting chosen on calibration (640 px, K = 8) would save about 2.5 s of 20.0 s and drops the full check's best
  frame in 2 of 14 requests. That is little gain for the risk, so a second candidate is added: keep all 12 frames but run
  the scan on smaller images (`--scan-side`), because the profile shows that image tokens dominate. The strict question keeps full size.
- **Choice:** baseline, screening and scan sides 1088, 960, 800 and 640 run end to end on calibration + D (40 requests).
  The fastest one with no more errors than the baseline is chosen. An error is a wrong moment, a lost match or a false match.
- **Guard:** the choice then runs once on held-out + H. That is 36 requests, not 48 as written above. It ships only with at most
  one more error than the baseline there. If it fails, the baseline ships and the result is reported.
- Calibration and held-out only say whether the event exists, so moments are checked on D, H and the public queries only.

## Chosen on calibration + D, before the guard run

Errors of 40: baseline 7, screening 7, 1088 px 7, 960 px 7, **800 px 7**, 640 px 8. 800 px is the fastest with no more errors than the
baseline, so it goes to the guard set.

## Guard result (held-out + H, 36 requests, run once)

Baseline 8 errors, 800 px 8 errors. The limit was 9, so 800 px ships.
