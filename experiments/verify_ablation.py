"""Compare the first pass with verifier variants on one saved index.

usage: python experiments/verify_ablation.py INDEX QUERIES OUTDIR [variant ...]
variant = model:context, e.g. Qwen/Qwen3-VL-4B-Instruct:1
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch import sheet  # noqa: E402
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

index, qfile, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
queries = json.loads(Path(qfile).read_text())
labels = json.loads((Path(__file__).parent / "labels.json").read_text())
out.mkdir(parents=True, exist_ok=True)
se = Searcher(index)


def hit(qid, v, t):
    return any(v == a and lo <= t <= hi for a, lo, hi in labels.get(qid, []))


def show(name, qid, ranked, secs):
    top = [(se.vid[i], se.t[i], s) for i, s in ranked[:5]]
    ok = hit(qid, top[0][0], top[0][1])
    print(f"{name:14s} {qid} {'OK  ' if ok else 'MISS'} {secs:5.1f}s " +
          "  ".join(f"{v}@{t:.1f}({s:+.2f})" for v, t, s in top), flush=True)
    return ok


ranks = se.rank([q["text"] for q in queries])
n = sum(show("first-pass", q["id"], [(i, o[i]) for i in se.shortlist(o, 5)], 0) for q, (_, o) in zip(queries, ranks))
print(f"first-pass hit@1 {n}/{len(queries)}")
for q, (_, o) in zip(queries, ranks):
    cand = se.shortlist(o, 24)
    pos = [r for r, i in enumerate(cand, 1) if hit(q["id"], se.vid[i], se.t[i])]
    print(f"recall {q['id']}: first acceptable candidate at rank {pos[0] if pos else 'none in 24'}")

for spec in sys.argv[4:]:
    model, ctx = spec.rsplit(":", 1)
    se.verifier, se.context = Verifier(model), int(ctx)
    torch.cuda.reset_peak_memory_stats()
    name, n, total, answers = f"{model.split('-VL-')[1][:2]}-ctx{ctx}", 0, 0.0, []
    for q, (_, o) in zip(queries, ranks):
        t = time.perf_counter()
        odds = se.verify(parse(q["text"]).caption, o)
        dt = time.perf_counter() - t
        total += dt
        ranked = sorted(odds.items(), key=lambda kv: (-kv[1], -o[kv[0]]))
        n += show(name, q["id"], ranked, dt)
        f = se.meta["frames"][ranked[0][0]]
        answers.append({"id": q["id"], "status": "FOUND", "video_id": f["video_id"], "time_s": f["time_s"], "score": round(ranked[0][1], 2)})
    print(f"{name} hit@1 {n}/{len(queries)}, {total / len(queries):.2f} s/query, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    sheet.answers_sheet(index, se.meta, queries, answers, out / f"{name}.jpg")
    se.verifier = None
    gc.collect()
    torch.cuda.empty_cache()
