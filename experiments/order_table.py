"""How well does each version of the before/after window keep the right frames? First-pass encoder only.

usage: python experiments/order_table.py INDEX OUT.json QUERIES [QUERIES ...] [--repo CHECKOUT] [--parser FILE.py]
Per request with labels: share of the labelled frames the window allows, and whether one reaches the 12-frame shortlist.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("out")
ap.add_argument("queries", nargs="+")
ap.add_argument("--repo", default=str(here.parent))
ap.add_argument("--parser")
a = ap.parse_args()
queries = [q for p in a.queries for q in json.loads(Path(p).read_text(encoding="utf-8"))]
labels = json.loads((here / "labels.json").read_text(encoding="utf-8"))
labels |= {q["id"]: q["spans"] for q in json.loads((here / "temporal.json").read_text(encoding="utf-8"))}
sys.path.insert(0, a.repo)
from vidsearch import searcher  # noqa: E402

if a.parser:
    spec = importlib.util.spec_from_file_location("other_parser", a.parser)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["other_parser"] = mod
    spec.loader.exec_module(mod)
    searcher.parse, searcher.Query = mod.parse, mod.Query
se = searcher.Searcher(a.index)
rows = []
for q, (_, order) in zip(queries, se.rank([q["text"] for q in queries])):
    p, spans = searcher.parse(q["text"]), labels[q["id"]]
    good = np.zeros(len(se.t), bool)
    for v, lo, hi in spans:
        good |= (se.vid == v) & (se.t >= lo) & (se.t <= hi)
    picked = se.shortlist(order, 12)
    rows.append({"id": q["id"], "caption": p.caption, "relation": p.relation, "edge": getattr(p, "edge", ""), "anchors": p.anchors,
                 "allowed": round(float(np.isfinite(order[good]).mean()), 2) if good.any() else None,
                 "reachable": bool(good[picked].any()) if good.any() else None, "right_in_12": int(good[picked].sum())})
Path(a.out).write_text(json.dumps(rows, indent=0), encoding="utf-8")
for r in rows:
    if r["relation"] or r["id"][0] in "DH":
        print(f"{r['id']} {r['relation'] or '-':6s} {r['edge'] or '-':5s} allowed {r['allowed']} in12 {r['right_in_12']:2d}  {r['caption'][:50]} | {r['anchors']}")
for name in "QDH":
    s = [r for r in rows if r["id"][0] == name and r["allowed"] is not None]
    if s:
        print(f"set {name}: label reachable {sum(r['reachable'] for r in s)} of {len(s)}, mean share of label allowed {np.mean([r['allowed'] for r in s]):.2f}")
