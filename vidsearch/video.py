"""Video discovery, timestamp-faithful frame sampling and cropping."""
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def list_videos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"video folder not found: {folder}")
    vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not vids:
        raise SystemExit(f"no videos in {folder}")
    return vids


def sample_frames(path, fps):
    """Yield (time_s, bgr_frame) at about `fps`, timestamps from the container.

    Every frame is grab()bed (cheap) but only sampled frames are retrieved
    (colour conversion). The presentation timestamp is used when it is sane,
    otherwise frame_number / fps, so variable-frame-rate files stay correct.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, next_t, n, prev_t, t0 = 1.0 / fps, 0.0, 0, -1.0, None
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t0 is None:
                t0 = t
            t -= t0
            if t <= prev_t:
                t = n / native
            prev_t = t
            n += 1
            if t + 0.5 / native >= next_t:
                ok, frame = cap.retrieve()
                if ok:
                    yield round(t, 3), frame
                while next_t <= t + 0.5 / native:
                    next_t += step
    finally:
        cap.release()


def crop_boxes(w, h, rows, cols, overlap=0.25):
    """Full frame first, then an overlapping rows x cols grid (x0, y0, x1, y1)."""
    boxes = [(0, 0, w, h)]
    if rows * cols <= 1:
        return boxes
    tw, th = min(w, w / cols * (1 + overlap)), min(h, h / rows * (1 + overlap))
    for r in range(rows):
        for c in range(cols):
            x = c * (w - tw) / max(cols - 1, 1)
            y = r * (h - th) / max(rows - 1, 1)
            boxes.append((int(x), int(y), int(x + tw), int(y + th)))
    return boxes
