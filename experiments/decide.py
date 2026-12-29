"""Apply rules A, B, C (results/stage3/heldout_plan.md) to confirm_top3.py output. usage: decide.py FILE.json ..."""
import json
import sys
from pathlib import Path

labels = json.loads((Path(__file__).parent / "labels.json").read_text(encoding="utf-8"))
groups = {}
for path in sys.argv[1:]:
    for qid, d in json.loads(Path(path).read_text()).items():
        present = bool(labels[qid]) if qid[0] == "Q" else qid[0] == "P"
        name = "assessment 20" if qid[0] == "Q" else "held-out 24" if int(qid[1:]) > 50 else "calibration 28"
        scan, strict = d["moments"][0][2], max(m[3] for m in d["moments"])
        groups.setdefault(name, {})[qid] = (present, scan, strict)
        if name == "held-out 24":
            print(qid, d["moments"], d["text"])
for name, g in groups.items():
    for rule, cut in (("A", None), ("B", 0.0), ("C", -0.4)):
        ok = {q: s >= 0 and (cut is None or t >= cut) for q, (_, s, t) in g.items()}
        lost = [q for q in g if g[q][0] and not ok[q]]
        false = [q for q in g if not g[q][0] and ok[q]]
        print(f"{name} rule {rule}: {len(lost) + len(false)} errors of {len(g)}; genuine lost {lost}; false matches {false}")
