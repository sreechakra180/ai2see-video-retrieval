"""Compare rejection rules on saved log-odds. No model is loaded.

usage: python experiments/rules.py CALIBRATION_DUMP.json [more dumps ...]
P* ids are present in the footage, N* ids are absent.
"""
import json
import sys
from pathlib import Path


def best(frames):
    return frames[0][3]


def support(frames):
    """Second-best frame that is next to the best one: a real event lasts more than one sample."""
    v, t = frames[0][:2]
    return max([f[3] for f in frames[1:] if f[0] == v and abs(f[1] - t) <= 1.0], default=-99)


RULES = {"best frame": best, "best + neighbour (mean)": lambda f: (best(f) + support(f)) / 2}


def sweep(pos, neg):
    """Threshold with the fewest errors; ties go to the middle of the widest gap."""
    cuts = sorted(set(pos + neg))
    mids = [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
    errs = {m: sum(p < m for p in pos) + sum(n >= m for n in neg) for m in mids}
    low = min(errs.values())
    gap = {(a + b) / 2: b - a for a, b in zip(cuts, cuts[1:])}
    return max((m for m in mids if errs[m] == low), key=gap.get), low


for path in sys.argv[1:]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"\n== {Path(path).stem}  mean {sum(q['seconds'] for q in d.values()) / len(d):.1f} s/query")
    for name, rule in {**RULES, "first-pass similarity": None}.items():
        s = {k: (q["best_similarity"] if rule is None else rule(q["frames"])) for k, q in d.items()}
        pos, neg = [v for k, v in s.items() if k[0] == "P"], [v for k, v in s.items() if k[0] == "N"]
        auc = sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        cut, err = sweep(pos, neg)
        zero = sum(p < 0 for p in pos) + sum(n >= 0 for n in neg)
        print(f"{name:26s} AUC {auc:.3f}  best cut {cut:+.2f} -> {err} errors   cut 0 -> {zero if rule else '-'} errors   "
              f"lowest present {min(pos):+.2f}  highest absent {max(neg):+.2f}")
    for k, q in d.items():
        f = q["frames"][0]
        print(f"  {k} {f[3]:+6.2f}  {f[0]}@{f[1]:<5} {q['text']}")
