"""Same candidate frames, first-pass order (top row) against verifier order (bottom row).

usage: python experiments/before_after.py INDEX QUERIES OUTDIR ID [ID ...]
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import Verifier  # noqa: E402

W, H, N = 400, 225, 6
index, out = Path(sys.argv[1]), Path(sys.argv[3])
queries = {q["id"]: q["text"] for q in json.loads(Path(sys.argv[2]).read_text())}
se = Searcher(index, verifier=Verifier())
out.mkdir(parents=True, exist_ok=True)
log = {}
for qid in sys.argv[4:]:
    order = se.rank([queries[qid]])[0][1]
    odds = se.verify(parse(queries[qid]).caption, order)
    before = se.shortlist(order, se.candidates)
    after = sorted(odds, key=lambda i: (-odds[i], -order[i]))
    log[qid] = [{"frame": f"{se.vid[i]}@{se.t[i]:.1f}", "similarity": round(float(order[i]), 4),
                 "log_odds": round(odds[i], 2)} for i in after]
    page = Image.new("RGB", (W * N, 24 + 2 * (H + 22)), "white")
    d = ImageDraw.Draw(page)
    d.text((6, 6), f"{qid}  {queries[qid]}", fill="black")
    for r, (name, ids) in enumerate((("before", before), ("after", after))):
        for c, i in enumerate(ids[:N]):
            y = 24 + r * (H + 22)
            page.paste(Image.open(se.dir / se.meta["frames"][i]["file"]).resize((W, H)), (c * W, y + 20))
            d.text((c * W + 6, y + 4), f"{name} #{c + 1}  {se.vid[i]} {se.t[i]:.1f}s  sim {order[i]:.3f}  odds {odds[i]:+.1f}", fill="black")
    page.save(out / f"before_after_{qid}.jpg", quality=85)
(out / "before_after.json").write_text(json.dumps(log, indent=1))
