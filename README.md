# AI2SEE video retrieval

Search a small archive of silent videos with plain-English queries. Each video is
indexed once; a separate process answers queries from the saved index.

## Run it

    pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

Add `--sheet sheet.jpg` to `search` for a contact sheet. The first run downloads
public weights from Hugging Face. A GPU is used if present; otherwise a smaller
encoder is chosen automatically (`--model` and `--device` override both).

## How it works

1. **Sampling.** Frames are taken at 2 fps, timestamped from the container's own
   presentation times relative to the first frame. A person or vehicle crossing the view is
   visible for several seconds, so 2 fps gives many looks at each event with a
   worst-case error of 0.25 s, for 1/15 of the cost of every frame.
2. **Embedding.** Every sampled frame is embedded as a whole and as a 2x3 grid of
   overlapping tiles with SigLIP2. Whole frames capture the scene, tiles keep small
   people and objects from vanishing when 1080p is shrunk to 384 px. Images are
   squashed, not centre-cropped, so the frame edges stay searchable.
3. **Index.** `embeddings.npy` (float16), `meta.json` and 1280 px frames.
   Search never opens the videos.
4. **Query.** Command words ("Find", "Show") are dropped. A before/after clause is
   removed from the caption and becomes a time window around the event it names.
5. **First pass.** `0.5 * cosine(text, full frame) + 0.5 * best tile cosine` ranks
   every frame and shortlists 12, at least 1 s apart.
6. **Second pass.** Qwen3-VL-2B looks at each shortlisted frame together with the frame
   before and after it and answers "does this show ...?" with yes or no. The log-odds of
   yes picks the answer; neighbours of the best three are checked too. Images are shrunk to
   800 px for this scan (see Stage 4). The output `score` is that probability. It is the model's own confidence and is not calibrated.
7. **Decision.** The best three moments get a stricter question on a single full-size frame. The first that passes is
   returned; if none does, the answer is `NOT_FOUND` (see Stage 3).

Without a GPU the second pass is off and the first-pass score is returned
(`--verify on|off` overrides this).

## Stage 1 results

| Query | Answer | Checked by eye |
|---|---|---|
| Q01 waiting area | V1 @ 46.0 s | yes: rows of benches |
| Q02 white bus | V2 @ 17.5 s | yes: whole bus in foreground |
| Q03 bicycle | V2 @ 32.5 s | yes: cyclist crossing between parked cars |
| Q04 pink/red bench | V1 @ 25.0 s | yes: seated person, bench by the back window |
| Q05 pedestrian after bus and bicycle | V2 @ 55.0 s | yes: walking left, both gone |

![contact sheet](results/stage1/contact_sheet.jpg)

| Measurement | Value |
|---|---|
| Model | `google/siglip2-so400m-patch14-384`, revision `e8e487298228002f3d8a82e0cd5c8ea9c567f57f`, fp16 |
| Device | one Tesla T4 (Kaggle) |
| Frames processed | 240 (2 clips x 60 s x 2 fps), 7 crops each |
| Indexing time | 101.8 s, plus 5.9 s model load |
| Index size | 17.1 MB (3.8 MB without thumbnails) |
| Warm query latency | 8.4 ms per query, batch of 5 |
| CPU fallback (`siglip2-base-patch16-256`, 4 vCPU) | 615 s indexing, 88 ms per query, all five answers in the right time span |

### Encoder comparison

Same frames, tiles and fusion; top-1 checked by eye against the footage. This is five
queries on two clips, so it can expose failures but cannot rank close models.

| Encoder | Indexing | Q01-Q04 | Q05, raw text |
|---|---|---|---|
| CLIP ViT-B/32 | 22.2 s | plausible | wrong: 19.5 s (bus) |
| CLIP ViT-L/14-336 | 55.8 s | plausible | wrong: 32.5 s (bicycle) |
| SigLIP2 base-256 | 21.3 s | plausible | wrong: 20.5 s (bus) |
| SigLIP2 so400m-384 | 103.6 s | plausible | wrong: 34.0 s (bicycle) |

"Plausible" means the right clip and scene from the timeline sheet; only the final
model's frames were inspected individually. On this evidence the large model is not
proven better. It is kept for its higher input resolution, which should matter for
small objects, at about 5x the indexing cost. Full log: `results/stage1/ablation.log`.

### The weak result: Q05

"... walking left across the foreground **after the bus and bicycle are gone**" returned
the bus or the bicycle for all four encoders.

*Explanation:* the embedding has no notion of "after ... gone"; naming the objects
pulls the match towards them. *Test:* keep the index and model fixed and change only the text.

| Q05 text | Top frame |
|---|---|
| Raw query | V2 @ 34.0 s, the cyclist (wrong) |
| Clause removed | V2 @ 55.0 s, the pedestrian (right) |
| Clause as time window | V2 @ 55.0 s, the pedestrian (right) |

Removing the clause is what fixed it here. The time window agrees but was not needed
on this example, so its value is still unproven. Reproduce with
`python experiments/q05_probe.py index queries.json`.

### Known limits at Stage 1

- Every query returns `FOUND`, even if nothing matches.
- Direction ("left") is not modelled; a single frame carries little of it.
- Q04 has the lowest score (0.11): the bench is small and partly hidden.

## Stage 2: small objects and interactions

The Stage 1 commit was run unchanged on all four clips and 13 queries before any edit
(`results/stage2/baseline/`). Two answers were wrong or doubtful: Q13 and Q12.

### The miss: Q13, "a person in a blue shirt getting up from the chair"

The baseline returned V4 @ 15.5 s. The footage shows the person seated until 8.5 s,
rising from 9.0 to 9.5 s and standing after 10 s. So it found the right person in the wrong state.

![Q13 footage](results/stage2/q13_footage.jpg)

*Explanation:* the score compares one still image with a caption. The person, shirt, chair
and table are there for the whole clip, so nothing in the score depends on the verb.
The right moment was in the shortlist, at rank 6: a ranking failure, not a recall failure.

*Prediction, committed before the change was built* (`results/stage2/prediction.md`): a
yes/no check that sees neighbouring frames moves Q13 into 7.5-12.5 s; the same check on
a single frame helps less; static objects stay in the right clip; queries become slow.

### Result

Hit@1 against time spans read off the footage by eye (`experiments/labels.json`, used only
for evaluation). First pass, index and candidates are the same in every row.

| Second pass | Hit@1 | Q13 | s/query | Peak GPU memory |
|---|---|---|---|---|
| none (baseline ranking) | 11/13 | 15.5 s, wrong | 0.006 | not measured |
| Qwen3-VL-4B, single frame | 11/13 | 13.5 s, wrong | 19.9 | 13.4 GB |
| Qwen3-VL-4B, 3 frames | 12/13 | 9.0 s, right | 35.9 | 12.3 GB |
| **Qwen3-VL-2B, 3 frames** | 12/13 | 9.5 s, right | 19.6 | 7.2 GB |

All four predictions held. The same 4B model fails Q13 on one frame and gets it with three, so
the gain comes from seeing motion, not from a larger model. The 2B model matched the 4B with
about half the time and memory, so it is the default. Thirteen queries cannot separate the
two models in general. Timings are from two processes sharing a 4-vCPU machine.

Same candidate frames, first-pass order (top) and second-pass order (bottom):

![Q13 before and after](results/stage2/before_after_Q13.jpg)

**Still wrong: Q12, "reaching toward the drinks".** The answer is V3 @ 53.5 s. In the footage
the person's hand is on the table from 42.5 to 50.5 s; at 53.5 s an arm is stretched out past
the table without touching it (`results/stage2/q12_footage.jpg`). It looks like reaching, and every
variant preferred it. The jacket also looks light blue only from about 52 s and nearly black
before that, so the colour word pulls the same way. Counted as a miss.

### Regressions and cost

Q01-Q05 all stay correct. The exact times moved (Q01 46.0 to 35.5 s, Q04 25.0 to 54.5 s) because
many frames satisfy those queries; each new frame was checked on the
[contact sheet](results/stage2/contact_sheet.jpg). No query that was right became wrong.

| | Stage 1 | Stage 2 |
|---|---|---|
| Indexing, 4 clips, 480 frames | 200.6 s | 219.4 s |
| Index size | 32.4 MB | 94.7 MB |
| Model load for search | 6.2 s | 12.2 s |
| Warm query | 6.4 ms | 20.5 s |
| Peak GPU memory for the verifier | none | 7.2 GB |

The query cost is the weak point: about 18 clips per query at roughly 1 s each. A profile
(`results/stage2/profile.txt`) puts 36% of that in the vision tower, 55% in the language model
and 10% in image loading, so fewer tokens would help and faster loading would not.

### Tests

`python -m pytest -q tests` needs no weights or footage. The main test rebuilds the
Q13 failure in miniature: a seated-then-standing clip whose first pass prefers a late standing
frame. It asserts that the first pass alone gets it wrong and the second pass lands on the change.

## Stage 3: knowing when nothing matches

*Finished on 30 Dec 2026, after the first 24-hour window had closed (the laptop driving the work lost power on
29 Dec). It is submitted in the new 24-hour window that AI2SEE granted.*

The Stage 2 system always answers, so all four absent requests (Q14, Q16, Q18, Q20) came back as FOUND.
Its answers were saved first in `results/stage3/baseline/`.

**Rule.** A request returns `NOT_FOUND` when either check fails:
1. The best frame of the second pass has log-odds below 0, meaning "no" is likelier than "yes".
2. None of the best three moments (at least 1 s apart) passes a stricter question on the single frame:
   compare the description word by word; any different colour, object, action or place makes it wrong.

The first moment that passes is returned. With `--verify off`, or without a GPU, nothing is rejected: first-pass
similarity cannot separate present from absent (AUC 0.58).

**How it was selected.** The agent wrote 28 calibration requests about the same clips (`experiments/calibration.json`,
14 present, 14 absent, many of them one-word swaps). Results there, at a cut of 0:

| Check, 2B model | AUC | Errors of 28 |
|---|---|---|
| Second-pass score | 0.949 | 4 false matches (green boom lift, white chairs, white coat, person asleep) |
| Strict question, one frame | 0.985 | 1 genuine lost (P08) |
| Strict question, zoomed crop | 0.969 | 3 genuine lost |
| Strict question, three frames | | 5 false matches |
| Strict question, one frame, 4B model | 0.969 | 3 |

The 4B model was not better, so the 2B stays.

**Separate check.** The strict question rejects Q04, a genuine match (log-odds -0.25, -0.22, -0.91). A looser cut
of -0.4 would save it, but that number comes from looking at Q04. So 24 more requests, the three rules and the
way to choose were committed first (`results/stage3/heldout_plan.md`, commit 06218e3), then run once:

| Rule | Calibration (28) | Held-out (24) | Assessment (20) |
|---|---|---|---|
| A: second-pass score only | 4 false | 5 false | 0 |
| **B: A + strict, cut 0 (shipped)** | 1 lost | 1 lost, 1 false | 1 lost (Q04) |
| C: A + strict, cut -0.4 | 1 lost | 3 false | 0 |

B had the fewest held-out errors, so B ships although A and C look better on the 20 assessment queries.
Differences of one or two requests are small; all three sets use the same four clips.
Repeating all scoring on a fresh machine gave the same decisions (`results/stage3/rules.txt`, from the `top3_*.json` scores).
`--strict-below -0.4` gives rule C and `--strict-below off` gives rule A.

**Effect on the 20 queries:**

| | Baseline | Rule B |
|---|---|---|
| False matches rejected (of 4) | 0 | 4 |
| Genuine matches lost (of 16) | 0 | 1 (Q04) |
| Right moment (of 16) | 15 | 14 |
| Wrong moment | 1 (Q12) | 1 (Q12) |

Only six answers changed: the five rejections, and Q07, which moved from 2.0 to 11.5 s and still shows the hydrant.
Measured with `main.py search` on one T4 ([answers](results/stage3/answers.json),
[contact sheet](results/stage3/contact_sheet.jpg)): 22.2 s per query against 20.3 s for the baseline; indexing 213.5 s, 94.7 MB.

**Known failures.** Q04: the bench is pink and small in the frame, and "pink or red" may read as a mismatch (not tested).
P52, a white SUV beside an orange boom lift, is lost in the same way. N59, "two people in white clothes", is
accepted although the pair wears dark clothes. The strict question sees one frame, so an action that needs motion could be
rejected wrongly; Q13 passes, but that is one example.

## Stage 4: event order and repeated search

The two-page report is [REPORT.md](REPORT.md). In short, on one T4 with the same index and the same 24 queries:

| | Stage 3 | Stage 4 |
|---|---|---|
| Warm query, median / p95 | 21.4 / 22.9 s | 8.8 / 9.3 s |
| Cold start | 63.1 s | 35.8 s |
| Errors on 76 self-written requests | 15 | 15 |
| Public queries: right moment, of 20 with a match | 17 | 16 |
| Public queries: absent requests rejected | 4 of 4 | 4 of 4 |

The change is one setting, `--scan-side 800`: the second pass scans smaller images, the strict question keeps full size.
It recovers Q04 and loses Q07 and Q24. Attempts to improve before/after requests did not help and were removed.
Files: [answers](results/stage4/answers.json), [contact sheet](results/stage4/contact_sheet.jpg),
[baseline timing](results/stage4/bench_submitted.json), [final timing](results/stage4/bench_new.json), [plan](results/stage4/plan.md).

## Notebook

`notebooks/kaggle_runs.ipynb` is the raw Kaggle notebook of Stages 1-3 with its outputs, failed runs included. Stage 4 ran through
`experiments/stage4_*.sh`; their outputs are in `results/stage4/`.

## Data and credits

Clips are MEVA excerpts (CC BY 4.0), see `CREDIT.txt`. Development ran on a Kaggle GPU.
To keep the supplied MP4s local, `experiments/fetch_clips.sh` rebuilt the same minutes
from the public originals at the offsets in `CREDIT.txt`. Encoding differs from the
supplied files, so scores may shift slightly; the timestamps use the same start.

Models: SigLIP2 (Google, Apache 2.0), Qwen3-VL (Alibaba, Apache 2.0) and CLIP (OpenAI, MIT) via
Hugging Face Transformers.
