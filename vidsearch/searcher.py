"""Query a saved index. Never touches the videos."""
import numpy as np

from . import store
from .encoder import Encoder


class Searcher:
    def __init__(self, index, device="auto", global_weight=0.5, encoder=None):
        self.meta, self.emb = store.load(index)
        self.gw = global_weight
        self.enc = encoder or Encoder(self.meta["model"], device)

    def frame_scores(self, texts):
        """(n_queries, n_frames): weighted full-frame cosine + best-tile cosine."""
        sims = np.einsum("qd,fcd->qfc", self.enc.encode_text(texts), self.emb)
        full = sims[:, :, 0]
        if sims.shape[2] == 1:
            return full
        return self.gw * full + (1 - self.gw) * sims[:, :, 1:].max(axis=2)

    def search(self, queries):
        if not queries:
            return []
        scores = self.frame_scores([str(q.get("text", "")) for q in queries])
        out = []
        for q, s in zip(queries, scores):
            f = self.meta["frames"][int(s.argmax())]
            out.append({"id": q["id"], "status": "FOUND", "video_id": f["video_id"],
                        "time_s": f["time_s"], "score": round(float(s.max()), 4)})
        return out
