"""On-disk index: meta.json + embeddings.npy (float16) + frame thumbnails."""
import json
from pathlib import Path

import numpy as np


def save(out, meta, emb):
    out = Path(out)
    np.save(out / "embeddings.npy", emb.astype(np.float16))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def load(index):
    index = Path(index)
    if not (index / "meta.json").exists():
        raise SystemExit(f"no index at {index}; run `python main.py index` first")
    return json.loads((index / "meta.json").read_text()), np.load(index / "embeddings.npy").astype(np.float32)


def dir_size_mb(path):
    return round(sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e6, 2)
