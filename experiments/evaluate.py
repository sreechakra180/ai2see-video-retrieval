"""Score answers.json files against labels.json and temporal.json. usage: python experiments/evaluate.py ANSWERS.json [ANSWERS.json ...]"""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
labels = json.loads((here / "labels.json").read_text(encoding="utf-8"))
labels |= {q["id"]: q["spans"] for q in json.loads((here / "temporal.json").read_text(encoding="utf-8"))}
# P.. and N.. (calibration.json, heldout.json) only say whether the event is present, not when
ANYWHERE = [[f"V{k}", 0, 60] for k in range(1, 5)]
for path in sys.argv[1:]:
    n = {"right moment": 0, "wrong moment": 0, "genuine match lost": 0, "false match": 0, "correctly rejected": 0}
    detail = []
    for a in json.loads(Path(path).read_text(encoding="utf-8")):
        spans, found = labels.get(a["id"], ANYWHERE if a["id"][0] == "P" else []), a["status"] == "FOUND"
        if spans:
            hit = found and any(a["video_id"] == v and lo <= a["time_s"] <= hi for v, lo, hi in spans)
            k = "right moment" if hit else "wrong moment" if found else "genuine match lost"
        else:
            k = "false match" if found else "correctly rejected"
        n[k] += 1
        if k in ("wrong moment", "genuine match lost", "false match"):
            detail.append(f"{a['id']} {k}" + (f" ({a['video_id']} @ {a['time_s']})" if found else ""))
    print(f"{path}\n  " + ", ".join(f"{k}: {v}" for k, v in n.items()) + "\n  " + "; ".join(detail))
