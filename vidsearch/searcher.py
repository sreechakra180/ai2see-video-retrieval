"""Query a saved index. Never touches the videos.

Pass 1 ranks every frame by embedding similarity. Pass 2 (optional) lets a
vision-language model check the best candidates, seen with neighbouring frames.
A last, stricter question on the best three moments decides FOUND or NOT_FOUND.
"""
from pathlib import Path

import numpy as np

from . import store
from .encoder import Encoder
from .query import Query, parse


class Searcher:
    def __init__(self, index, device="auto", global_weight=0.5, encoder=None, temporal=True,
                 verifier=None, candidates=12, context=1, reject_below=0.0, strict_below=0.0,
                 screen=None, screen_side=640):
        self.meta, self.emb = store.load(index)
        self.dir = Path(index) / "frames"
        self.verifier, self.candidates, self.context = verifier, candidates, context
        # How many shortlisted frames get the full check after a quick look at small images; None or 0 checks them all.
        self.screen, self.screen_side = screen, screen_side
        # Log-odds cuts for NOT_FOUND. 0 means "no" is as likely as "yes"; strict_below=None skips the strict question.
        self.reject_below, self.strict_below = reject_below, strict_below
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

    def _active(self, relation, edge, s, t):
        """Times at which an anchor with scores `s` counts as visible within one video."""
        s = np.median([np.r_[s[0], s[:-1]], s, np.r_[s[1:], s[-1]]], axis=0)  # ignore one-frame spikes
        # Active = nearer to the peak than to the usual level. That level is the median, unless the clause is about
        # arriving ("after ... start") or about still being there ("before ... end"): then the anchor may be visible
        # most of the time and the median is already high. Either choice, when wrong, makes the window wider.
        low = np.percentile(s, 50 if (relation == "after") == (edge == "end") else 10)
        return t[s >= (low + s.max()) / 2], t[s.argmax()], s.max()

    def _window(self, relation, edge, anchor_scores):
        """Per-frame (allowed, anchor strength) for a before/after constraint.

        `after` keeps the frames later than the edge of every anchor and `before`
        those earlier. The edge is the first ("start") or last ("end") active frame.
        """
        ok, strength = np.zeros(len(self.t), bool), np.zeros(len(self.t))
        for v in np.unique(self.vid):
            idx = np.flatnonzero(self.vid == v)
            t, edges, peaks = self.t[idx], [], []
            for s in anchor_scores[:, idx]:
                active, best, peak = self._active(relation, edge, s, t)
                at = active.min() if edge == "start" else active.max()
                # an anchor active up to the clip boundary leaves no window: use its peak
                if (relation == "after" and at >= t.max()) or (relation == "before" and at <= t.min()):
                    at = best
                edges.append(at)
                peaks.append(peak)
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
                ok, strength = self._window(p.relation, p.edge, scores[k + 1:k + 1 + len(p.anchors)])
                if ok.any():
                    # prefer the video that also contains the anchor event
                    out.append((s, np.where(ok, s + strength, -np.inf)))
                    k += 1 + len(p.anchors)
                    continue
            out.append((s, s))
            k += 1 + len(p.anchors)
        return out

    def shortlist(self, order, k, gap=1.0):
        """Best k eligible frames, at least `gap` seconds apart within a video."""
        picked = []
        for i in np.argsort(-order):
            if len(picked) == k or not np.isfinite(order[i]):
                break
            if all(self.vid[i] != self.vid[j] or abs(self.t[i] - self.t[j]) >= gap - 1e-3 for j in picked):
                picked.append(int(i))
        return picked

    def clip(self, i):
        """Frame i with `context` neighbours each side, never crossing videos."""
        idx = [min(max(j, 0), len(self.t) - 1) for j in range(i - self.context, i + self.context + 1)]
        return [j if self.vid[j] == self.vid[i] else i for j in idx]

    def screened(self, caption, picked):
        """The `screen` shortlisted frames worth a full check, judged by one small image each.

        The first pass's best frame always stays: a detail lost by shrinking must not silently remove it.
        """
        if not self.screen or len(picked) <= self.screen:
            return picked
        rest = picked[1:]
        odds = dict(zip(rest, self.verifier.score(
            caption, [[self.dir / self.meta["frames"][i]["file"]] for i in rest], max_side=self.screen_side)))
        return picked[:1] + sorted(rest, key=odds.get, reverse=True)[:self.screen - 1]

    def verify(self, caption, order):
        """{frame: log-odds} for the shortlist plus neighbours of its best three."""
        def run(frames):
            return dict(zip(frames, self.verifier.score(
                caption, [[self.dir / self.meta["frames"][j]["file"] for j in self.clip(i)] for i in frames],
                gap=1 / self.meta["fps"])))

        seen = run(self.screened(caption, self.shortlist(order, self.candidates)))
        near = {j for i in sorted(seen, key=seen.get)[-3:] for j in (i - 1, i + 1)
                if 0 <= j < len(self.t) and self.vid[j] == self.vid[i] and np.isfinite(order[j]) and j not in seen}
        seen.update(run(sorted(near)))
        return seen

    def decide(self, caption, odds, order):
        """Frame to answer with, or None when no candidate holds up."""
        ranked = sorted((j for j in odds if odds[j] >= self.reject_below), key=lambda j: (odds[j], order[j]), reverse=True)
        if not ranked or self.strict_below is None:
            return ranked[0] if ranked else None
        moments = []
        for j in ranked:  # best three moments, at least 1 s apart
            if len(moments) < 3 and all(self.vid[j] != self.vid[m] or abs(self.t[j] - self.t[m]) >= 1 for m in moments):
                moments.append(j)
        strict = self.verifier.score(caption, [[self.dir / self.meta["frames"][j]["file"]] for j in moments], strict=True)
        return next((j for j, s in zip(moments, strict) if s >= self.strict_below), None)

    def search(self, queries):
        if not queries:
            return []
        out = []
        for q, (raw, order) in zip(queries, self.rank([str(q.get("text", "")) for q in queries])):
            i, score = int(order.argmax()), None
            if self.verifier:
                caption = parse(str(q.get("text", ""))).caption
                odds = self.verify(caption, order)
                i = self.decide(caption, odds, order)
                if i is None:
                    out.append({"id": q["id"], "status": "NOT_FOUND"})
                    continue
                score = 1 / (1 + np.exp(-odds[i]))
            f = self.meta["frames"][i]
            out.append({"id": q["id"], "status": "FOUND", "video_id": f["video_id"], "time_s": f["time_s"],
                        "score": round(float(raw[i] if score is None else score), 4)})
        return out
