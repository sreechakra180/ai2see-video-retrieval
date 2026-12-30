"""Print the time window each before/after request gets, to compare with the footage. First-pass encoder only.

usage: python experiments/order_probe.py INDEX QUERIES [QUERIES ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402


def spans(times, step):
    """'3.0-5.5, 9.0-9.0' for a sorted list of frame times."""
    runs = []
    for t in times:
        if runs and t - runs[-1][1] <= step * 1.5:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return ", ".join(f"{a:.1f}-{b:.1f}" for a, b in runs) or "none"


def main(index, paths):
    se = Searcher(index)
    step = 1 / se.meta["fps"]
    for q in [q for path in paths for q in json.loads(Path(path).read_text(encoding="utf-8"))]:
        p = parse(q["text"])
        if not p.relation:
            continue
        print(f"{q['id']} {q['text']}\n   caption: {p.caption}\n   {p.relation} the {p.edge} of {p.anchors}")
        scores = se.frame_scores(p.anchors)
        ok, strength = se._window(p.relation, p.edge, scores)
        for v in np.unique(se.vid):
            idx = np.flatnonzero(se.vid == v)
            print(f"   {v}  allowed {spans(se.t[idx][ok[idx]], step)}  (anchor strength {strength[idx[0]]:.3f})")
            for name, s in zip(p.anchors, scores[:, idx]):
                active, best, peak = se._active(p.relation, p.edge, s, se.t[idx])
                print(f"       '{name}' active {spans(active, step)}  (peak {peak:.3f} at {best:.1f} s, median {np.median(s):.3f})")
        if not ok.any():
            print("   no frame allowed anywhere: the constraint is ignored")
        (_, order), = se.rank([q["text"]])
        print("   top 5: " + ", ".join(f"{se.vid[i]}@{se.t[i]:.1f} ({order[i]:.3f})" for i in np.argsort(-order)[:5]
                                       if np.isfinite(order[i])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
