"""Latency of repeated search, as asked for in Stage 4.

usage: python experiments/bench.py INDEX QUERIES OUT.json [--repo CHECKOUT] [--passes 3] [--searcher JSON] [--verifier JSON]

Cold start: wall time of a fresh `main.py search` process answering one query (imports, weights, index, answer).
Warm: one warm-up query, then every query timed on its own, PASSES times, in one process. The GPU is synchronised
before each clock reading. Nothing is cached between queries except the loaded models and the memory of the index.
--repo runs the same measurement on another checkout, for example the frozen previous version.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("queries")
ap.add_argument("out")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--cold", type=int, default=3, help="cold-start repeats; the first may also read weights from disk")
ap.add_argument("--searcher", default="{}", help="extra Searcher arguments as JSON")
ap.add_argument("--verifier", default="{}", help="extra Verifier arguments as JSON")
a = ap.parse_args()
a.index, a.queries, a.out = (str(Path(p).resolve()) for p in (a.index, a.queries, a.out))
queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))

cold = []
with tempfile.TemporaryDirectory() as tmp:
    one = Path(tmp) / "one.json"
    one.write_text(json.dumps(queries[:1]), encoding="utf-8")
    for _ in range(a.cold):
        t = time.perf_counter()
        subprocess.run([sys.executable, "main.py", "search", "--index", a.index, "--queries", str(one),
                        "--out", str(Path(tmp) / "out.json")], cwd=a.repo, check=True, capture_output=True)
        cold.append(round(time.perf_counter() - t, 2))

sys.path.insert(0, a.repo)
import torch  # noqa: E402

from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


se = Searcher(a.index, "cuda", verifier=Verifier(device="cuda", **json.loads(a.verifier)), **json.loads(a.searcher))
clips = {"n": 0}
score = se.verifier.score


def counted(text, c, *args, **kw):
    clips["n"] += len(c)
    return score(text, c, *args, **kw)


se.verifier.score = counted
se.search(queries[:1])
torch.cuda.reset_peak_memory_stats()
rows, answers = [], []
for p in range(a.passes):
    got = []
    for q in queries:
        clips["n"] = 0
        t = now()
        got += se.search([q])
        rows.append({"pass": p, "id": q["id"], "s": round(now() - t, 4), "clips": clips["n"]})
    answers.append(got)
s = np.array([r["s"] for r in rows])
report = {
    "repo": subprocess.run(["git", "rev-parse", "HEAD"], cwd=a.repo, capture_output=True, text=True).stdout.strip(),
    "gpu": torch.cuda.get_device_name(0), "queries": len(queries), "passes": a.passes,
    "searcher": json.loads(a.searcher), "verifier": json.loads(a.verifier),
    "index": {k: se.meta["stats"][k] for k in se.meta["stats"]}, "cold_start_s": cold,
    "warm_median_s": round(float(np.median(s)), 3), "warm_p95_s": round(float(np.percentile(s, 95)), 3),
    "warm_mean_s": round(float(s.mean()), 3), "warm_max_s": round(float(s.max()), 3),
    "median_per_pass_s": [round(float(np.median(p)), 3) for p in s.reshape(a.passes, -1)],
    "clips_per_query": round(float(np.mean([r["clips"] for r in rows])), 2),
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    "same_answers_every_pass": all(x == answers[0] for x in answers), "answers": answers[0], "rows": rows,
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "answers")}, indent=1))
