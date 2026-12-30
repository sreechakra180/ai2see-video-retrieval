"""Save what the screening step and the full check say about the same shortlisted frames, to compare K and sizes offline.

usage: python experiments/screen_sweep.py INDEX OUTDIR QUERIES [QUERIES ...] [--sides 448 640 896] [--shard I/N]

Written after every query; a second run with the same arguments continues. Read the output with screen_table.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("outdir", type=Path)
ap.add_argument("queries", nargs="+", type=Path)
ap.add_argument("--sides", type=int, nargs="+", default=[448, 640, 896])
ap.add_argument("--shard", default="0/1", help="I/N: every N-th query, starting at I")
a = ap.parse_args()
shard, shards = map(int, a.shard.split("/"))


def timed(f, *args, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    result = f(*args, **kw)
    torch.cuda.synchronize()
    return result, round(time.perf_counter() - t, 4)


se = Searcher(a.index, verifier=Verifier())  # screening off: this is the baseline search
a.outdir.mkdir(parents=True, exist_ok=True)
warm = False
for path in a.queries:
    out = a.outdir / f"screen_{path.stem}_{shard}of{shards}.json"
    log = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    queries = json.loads(path.read_text(encoding="utf-8"))[shard::shards]
    for q, (_, order) in zip(queries, se.rank([q["text"] for q in queries]) if queries else []):
        if q["id"] in log and set(map(str, a.sides)) <= set(log[q["id"]]["screen"]):
            continue
        cap, picked = parse(q["text"]).caption, se.shortlist(order, se.candidates)
        small = [[se.dir / se.meta["frames"][i]["file"]] for i in picked]
        if not warm:  # lazy initialisation must not count for the first query
            for side in a.sides:
                se.verifier.score(cap, small, max_side=side)
            se.verify(cap, order)
            warm = True
        screen, secs = {}, {}
        for side in a.sides:
            screen[side], secs[side] = timed(se.verifier.score, cap, small, max_side=side)
        odds, verify_s = timed(se.verify, cap, order)  # full check of the same frames, plus neighbours of the best three
        _, decide_s = timed(se.decide, cap, odds, order)
        log[q["id"]] = {"text": q["text"], "clips": len(odds),
                        "frames": [[se.vid[i], float(se.t[i]), round(float(order[i]), 4), round(odds[i], 3)]
                                   for i in picked],
                        "screen": {side: [round(o, 3) for o in s] for side, s in screen.items()},
                        "seconds": {"screen": secs, "verify": verify_s, "decide": decide_s}}
        part = out.with_suffix(".part")  # replaced in one step, so an interrupted run leaves a readable file
        part.write_text(json.dumps(log), encoding="utf-8")
        part.replace(out)
        print(q["id"], log[q["id"]]["seconds"], flush=True)
