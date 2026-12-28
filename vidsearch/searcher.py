"""Query a saved index. Never touches the videos."""
import numpy as np

from . import store
from .encoder import Encoder
from .query import Query, parse


class Searcher:
    def __init__(self, index, device="auto", global_weight=0.5, encoder=None, temporal=True):
        self.meta, self.emb = store.load(index)
        self.gw, self.temporal = global_weight, temporal
        self.enc = encoder or Encoder(self.meta["model"], device)
        self.vid = np.array([f["video_id"] for f in self.meta["frames"]])
        self.t = np.array([f["time_s"] for f in self.meta["frames"]])

    def frame_scores(self, texts):
        """(n_texts, n_frames): weighted full-frame cosine + best-tile cosine."""
        sims = np.einsum("qd,fcd->qfc", self.enc.encode_text(texts), self.emb)
        full = sims[:, :, 0]
        if sims.shape[2] == 1:
            return full
        return self.gw * full + (1 - self.gw) * sims[:, :, 1:].max(axis=2)

    def _window(self, relation, anchor_scores):
        """Per-frame (allowed, anchor strength) for a before/after constraint.

        An anchor is "active" in a video while its score is in the upper half of
        that video's median-to-peak range. `after` keeps frames later than the
        last active frame of every anchor, `before` those earlier than the first.
        """
        ok, strength = np.zeros(len(self.t), bool), np.zeros(len(self.t))
        for v in np.unique(self.vid):
            idx = np.flatnonzero(self.vid == v)
            t, edges, peaks = self.t[idx], [], []
            for s in anchor_scores[:, idx]:
                active = t[s >= (np.median(s) + s.max()) / 2]
                peak = t[s.argmax()]
                edge = active.max() if relation == "after" else active.min()
                # an anchor active up to the clip boundary leaves no window: use its peak
                if (relation == "after" and edge >= t.max()) or (relation == "before" and edge <= t.min()):
                    edge = peak
                edges.append(edge)
                peaks.append(s.max())
            ok[idx] = t > max(edges) if relation == "after" else t < min(edges)
            strength[idx] = np.mean(peaks)
        return ok, strength

    def rank(self, queries):
        """Return (scores, eligible) per query over all indexed frames."""
        parsed = [parse(q) if self.temporal else Query(q) for q in queries]
        texts = [t for p in parsed for t in [p.caption] + p.anchors]
        scores, k, out = self.frame_scores(texts), 0, []
        for p in parsed:
            s = scores[k]
            if p.relation:
                ok, strength = self._window(p.relation, scores[k + 1:k + 1 + len(p.anchors)])
                if ok.any():
                    # prefer the video that also contains the anchor event
                    out.append((s, np.where(ok, s + strength, -np.inf)))
                    k += 1 + len(p.anchors)
                    continue
            out.append((s, s))
            k += 1 + len(p.anchors)
        return out

    def search(self, queries):
        if not queries:
            return []
        out = []
        for q, (raw, order) in zip(queries, self.rank([str(q.get("text", "")) for q in queries])):
            i = int(order.argmax())
            f = self.meta["frames"][i]
            out.append({"id": q["id"], "status": "FOUND", "video_id": f["video_id"],
                        "time_s": f["time_s"], "score": round(float(raw[i]), 4)})
        return out
