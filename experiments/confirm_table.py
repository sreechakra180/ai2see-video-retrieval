"""Summarise confirm.py output. usage: python experiments/confirm_table.py FILE.json [FILE.json ...]"""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf-8"))
    print("==", path)
    for k in [k for k in next(iter(d.values())) if k != "text"]:
        pos, neg = [q[k] for i, q in d.items() if i[0] == "P"], [q[k] for i, q in d.items() if i[0] == "N"]
        auc = sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        cuts = sorted(pos + neg)
        errs, cut = min((sum(p < c for p in pos) + sum(n >= c for n in neg), c) for c in [(a + b) / 2 for a, b in zip(cuts, cuts[1:])])
        wrong = [f"{i}{q[k]:+.1f}" for i, q in d.items() if (q[k] >= 0) != (i[0] == "P")]
        print(f"{k:14s} AUC {auc:.3f} best {errs}@{cut:+.2f}  errors at 0: {len(wrong)} {' '.join(wrong)}")
