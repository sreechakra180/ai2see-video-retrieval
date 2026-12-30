"""Why a query is accepted, lost or wrong: every scanned frame and the strict question, at both image sizes.

usage: python experiments/explain.py INDEX QUERIES OUT.json Q04 Q07 ...
Runs the shipped search itself and only records the scores it asks for.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

index, queries, out, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
se = Searcher(index, "cuda", verifier=Verifier(device="cuda"))
score, log, report = se.verifier.score, [], []


def recorded(text, clips, strict=False, **kw):
    odds = score(text, clips, strict=strict, **kw)
    log.extend((strict, clip[len(clip) // 2].name, round(o, 2)) for clip, o in zip(clips, odds))
    return odds


se.verifier.score = recorded
for q in json.loads(Path(queries).read_text(encoding="utf-8")):
    for se.scan_side in (0, 800) if q["id"] in ids else ():
        log.clear()
        answer = se.search([q])[0]
        scan = sorted(((name, o) for strict, name, o in log if not strict), key=lambda x: -x[1])
        report.append({"id": q["id"], "scan_side": se.scan_side, "answer": answer, "scan": scan,
                       "strict": [(name, o) for strict, name, o in log if strict]})
        print(q["id"], se.scan_side, answer.get("time_s", "NOT_FOUND"), "| scan", scan[:6], "| strict", report[-1]["strict"])
Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
