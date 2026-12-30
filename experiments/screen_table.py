"""What does screening lose and save, per image size and K? No model is loaded.

usage: python experiments/screen_table.py DUMP.json [more dumps from screen_sweep.py ...]
  best kept   the frame the full check ranks first survives (queries whose event is present)
  top 3 kept  its best three all survive, so neighbours and the strict question start from the same frames
  label kept  the best frame inside an acceptable span survives (queries with spans and such a frame in the shortlist)
  any label   at least one frame inside an acceptable span survives
  s/query     measured baseline, minus the full clips saved, plus the measured screening time
In brackets: the same without the rule that the first pass's best frame is always kept.
"""
import json
import sys
from pathlib import Path

COLUMNS = ("best kept", "top 3 kept", "label kept", "any label")


def survivors(odds, k, keep_first=True):
    """Shortlist positions left after screening; the same rule as Searcher.screened."""
    first = [0] if keep_first and len(odds) > k else []
    rest = [r for r in range(len(odds)) if r not in first]
    return set(first + sorted(rest, key=lambda r: -odds[r])[:k - len(first)])


def row(group, labels, side, k):
    """({column: [kept with the rule, kept without, out of]}, mean seconds per query)"""
    n, secs = {c: [0, 0, 0] for c in COLUMNS}, 0
    for qid, d in group.items():
        spans, frames, s = labels.get(qid, []), d["frames"], d["seconds"]
        full = [f[3] for f in frames]
        ranked = sorted(range(len(full)), key=lambda r: -full[r])
        good = [r for r in ranked if any(frames[r][0] == v and lo <= frames[r][1] <= hi for v, lo, hi in spans)]
        want = {"label kept": [good[:1]], "any label": [[r] for r in good]} if good else {}
        if spans or qid[0] == "P":
            want.update({"best kept": [ranked[:1]], "top 3 kept": [ranked[:3]]})
        for c, options in want.items():  # an option is kept when all its frames survive
            for j, keep in enumerate((True, False)):
                n[c][j] += any(set(o) <= survivors(d["screen"][side], k, keep) for o in options)
            n[c][2] += 1
        saved = max(len(full) - k, 0) * s["verify"] / d["clips"]
        secs += s["verify"] + s["decide"] - saved + (s["screen"][side] if len(full) > k else 0)
    return n, secs / len(group)


def main(paths):
    labels = json.loads((Path(__file__).parent / "labels.json").read_text(encoding="utf-8"))
    groups = {"calibration": {}, "held-out": {}, "assessment": {}}
    for path in paths:
        for qid, d in json.loads(Path(path).read_text(encoding="utf-8")).items():
            if qid[0] == "Q" and qid not in labels:
                print(f"{qid} skipped: no label")
                continue
            groups["assessment" if qid[0] == "Q" else "held-out" if int(qid[1:]) > 50 else "calibration"][qid] = d
    choice = None
    for name, g in groups.items():
        if not g:
            continue
        base = sum(d["seconds"]["verify"] + d["seconds"]["decide"] for d in g.values()) / len(g)
        print(f"\n== {name}: {len(g)} queries, without screening {base:.1f} s/query")
        print(f"{'side':>5} {'K':>2}" + "".join(f"{c:>15}" for c in (*COLUMNS, "s/query")))
        table = {(side, k): row(g, labels, side, k) for side in next(iter(g.values()))["screen"] for k in range(3, 9)}
        if name == "calibration":  # chosen here only: fewest best frames lost, then fastest
            choice = max(table, key=lambda c: (table[c][0]["best kept"][0], -table[c][1]))
        for (side, k), (n, secs) in table.items():
            cells = " ".join(f"{f'{a}/{t} ({b})' if t else '-':>14}" for a, b, t in n.values())
            print(f"{side:>5} {k:>2} {cells} {secs:14.1f}" + ("  <- chosen on calibration" if (side, k) == choice else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
