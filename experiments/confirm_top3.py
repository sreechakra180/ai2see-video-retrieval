"""Strict check on the three best distinct moments, one frame against three. usage: confirm_top3.py INDEX OUT.json DUMP.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

se = Searcher(sys.argv[1], verifier=Verifier())
where = {(a, float(b)): i for i, (a, b) in enumerate(zip(se.vid, se.t))}
out = {}
for qid, d in json.loads(Path(sys.argv[3]).read_text()).items():
    top = []
    for v, t, _, odds in d["frames"]:
        if len(top) < 3 and all(v != a or abs(t - b) >= 1 for a, b, _ in top):
            top.append((v, t, odds))
    paths = [[se.dir / se.meta["frames"][j]["file"] for j in se.clip(where[v, t])] for v, t, _ in top]
    cap = parse(d["text"]).caption
    one, seq = se.verifier.score(cap, [[p[1]] for p in paths], strict=True), se.verifier.score(cap, paths, strict=True)
    out[qid] = {"text": d["text"], "moments": [[v, t, o, round(a, 2), round(b, 2)] for (v, t, o), a, b in zip(top, one, seq)]}
    print(qid, out[qid]["moments"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=0))
