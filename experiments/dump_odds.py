"""Save the verifier's log-odds for every checked frame, so rules can be compared offline.

usage: python experiments/dump_odds.py INDEX OUTDIR MODEL:CONTEXT QUERIES [QUERIES ...]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

index, out, spec = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
model, ctx = spec.rsplit(":", 1)
se = Searcher(index, verifier=Verifier(model), context=int(ctx))
out.mkdir(parents=True, exist_ok=True)
for path in sys.argv[4:]:
    queries, log = json.loads(Path(path).read_text(encoding="utf-8")), {}
    name = f"{model.split('-VL-')[1][:2]}-ctx{ctx}_{Path(path).stem}.json"
    for q, (raw, order) in zip(queries, se.rank([q["text"] for q in queries])):
        t = time.perf_counter()
        odds = se.verify(parse(q["text"]).caption, order)
        log[q["id"]] = {"text": q["text"], "seconds": round(time.perf_counter() - t, 2), "best_similarity": round(float(order.max()), 4),
                        "frames": [[se.vid[i], float(se.t[i]), round(float(order[i]), 4), round(o, 3)]
                                   for i, o in sorted(odds.items(), key=lambda kv: -kv[1])]}
        (out / name).write_text(json.dumps(log, indent=0), encoding="utf-8")
        print(q["id"], log[q["id"]]["frames"][0], flush=True)
