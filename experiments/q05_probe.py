"""Why does the after-clause query fail? Remove the clause, then constrain it.

usage: python experiments/q05_probe.py INDEX QUERIES
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402

se = Searcher(sys.argv[1])


def top(order, k=5):
    return [f"{se.vid[i]}@{se.t[i]:.1f}" for i in np.argsort(-order)[:k]]


for q in json.loads(Path(sys.argv[2]).read_text()):
    p = parse(q["text"])
    se.temporal = False
    raw = top(se.rank([q["text"]])[0][1])
    cap = top(se.rank([p.caption])[0][1])
    se.temporal = True
    print(f"{q['id']} parsed={p}\n   raw text   {raw}\n   caption    {cap}\n   constrained {top(se.rank([q['text']])[0][1])}")
