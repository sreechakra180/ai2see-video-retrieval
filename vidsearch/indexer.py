"""Index every video once: sample, embed full frame + tiles, save to disk."""
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import store
from .encoder import Encoder, default_model, pick_device
from .video import crop_boxes, list_videos, sample_frames


def build(videos, out, fps=2.0, grid=(2, 3), model=None, device="auto", thumb=1280, chunk=8, encoder=None):
    device = pick_device(device)
    out = Path(out)
    paths = list_videos(videos)
    if (out / "frames").exists():
        shutil.rmtree(out / "frames")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    enc = encoder or Encoder(model or default_model(device), device)
    load_s = time.perf_counter() - t

    frames, embs, vids = [], [], []
    t = time.perf_counter()
    for p in paths:
        n0, buf = len(frames), []

        def flush():
            if buf:
                h, w = buf[0].shape[:2]
                embs.append(enc.encode_frame_crops(buf, crop_boxes(w, h, *grid)))
                buf.clear()

        try:
            for ts, img in sample_frames(p, fps):
                name = f"{p.stem}_{int(round(ts * 1000)):08d}.jpg"
                s = min(1.0, thumb / max(img.shape[:2]))
                small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / "frames" / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames.append({"video_id": p.stem, "time_s": ts, "file": name})
                buf.append(img)
                if len(buf) == chunk:
                    flush()
            flush()
        except Exception as e:  # one unreadable file must not lose the archive
            flush()
            print(f"WARNING: {p.name}: {e}", file=sys.stderr)
        vids.append({"video_id": p.stem, "frames": len(frames) - n0})
        print(f"{p.name}: {len(frames) - n0} frames", flush=True)
    if not frames:
        raise SystemExit("no frames could be read")
    index_s = time.perf_counter() - t
    meta = {"model": enc.model_id, "revision": enc.revision, "device": enc.device, "fps": fps,
            "grid": list(grid), "videos": vids, "frames": frames,
            "stats": {"frames_processed": len(frames), "crops_per_frame": int(embs[0].shape[1]),
                      "model_load_s": round(load_s, 2), "indexing_s": round(index_s, 2)}}
    store.save(out, meta, np.concatenate(embs))
    meta["stats"]["index_size_mb"] = store.dir_size_mb(out)
    store.save(out, meta, np.concatenate(embs))
    return meta
