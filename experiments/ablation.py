"""Compare encoders / tiling on the same clips; writes a sheet per config.

usage: python experiments/ablation.py VIDEOS QUERIES OUTDIR
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch import sheet  # noqa: E402
from vidsearch.indexer import build  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402

videos, queries, outdir = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
MODELS = ["openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14-336",
          "google/siglip2-base-patch16-256", "google/siglip2-so400m-patch14-384"]
rows = []
for m in MODELS:
    tag = m.split("/")[1]
    idx = f"/tmp/index_{tag}"
    meta = build(videos, idx, model=m)
    se = Searcher(idx)
    for name, gw in (("full", 1.0), ("full+tiles", 0.5), ("tiles", 0.0)):
        se.gw = gw
        ans = se.search(queries)
        sc = [order for _, order in se.rank([q["text"] for q in queries])]
        for a, s in zip(ans, sc):
            top = [f"{meta['frames'][i]['video_id']}@{meta['frames'][i]['time_s']:.1f}" for i in np.argsort(-s)[:4]]
            rows.append((tag, name, a["id"], top))
            print(f"{tag:28s} {name:11s} {a['id']} {top}", flush=True)
        if gw == 0.5:
            sheet.answers_sheet(idx, meta, queries, ans, outdir / f"{tag}.jpg")
    print(tag, meta["stats"], flush=True)
    del se
    gc.collect()
    torch.cuda.empty_cache()
