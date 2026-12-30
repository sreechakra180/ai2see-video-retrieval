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
