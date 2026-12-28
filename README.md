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
3. **Index.** `embeddings.npy` (float16), `meta.json` and 640 px thumbnails.
   Search never opens the videos.
4. **Query.** Command words ("Find", "Show") are dropped. A before/after clause is
   removed from the caption and becomes a time window around the event it names.
5. **Score.** `0.5 * cosine(text, full frame) + 0.5 * best tile cosine`. It ranks
   frames within a query. It is not a probability and is not comparable across queries.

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

### Known limits

- Every query returns `FOUND`, even if nothing matches.
- Direction ("left") is not modelled; a single frame carries little of it.
- Q04 has the lowest score (0.11): the bench is small and partly hidden.

## Data and credits

Clips are MEVA excerpts (CC BY 4.0), see `CREDIT.txt`. Development ran on a Kaggle GPU.
To keep the supplied MP4s local, `experiments/fetch_clips.sh` rebuilt the same minutes
from the public originals at the offsets in `CREDIT.txt`. Encoding differs from the
supplied files, so scores may shift slightly; the timestamps use the same start.

Models: SigLIP2 (Google, Apache 2.0) and CLIP (OpenAI, MIT) via Hugging Face Transformers.
