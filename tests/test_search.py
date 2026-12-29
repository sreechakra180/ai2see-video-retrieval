"""Fast tests with a synthetic index: no model downloads, no footage."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch import store  # noqa: E402
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402


class FakeEncoder:
    def encode_text(self, texts):
        return np.tile(np.array([[1.0, 0.0]], np.float32), (len(texts), 1))


class FakeVerifier:
    """Says yes only when the clip spans the seated -> standing change."""

    strict_yes = range(99)  # frame numbers that pass the strict single-frame question

    def score(self, text, clips, gap=0.5, strict=False):
        if strict:
            return [1.0 if int(c[0].stem.split("_")[-1]) in self.strict_yes else -1.0 for c in clips]
        self.clips = [[p.name for p in c] for c in clips]
        return [5.0 if any("sit" in n for n in c) and any("stand" in n for n in c) else -5.0 for c in self.clips]


def make_index(tmp_path):
    # V1: seated until 2.5 s, standing afterwards. The first pass slightly prefers a late frame.
    frames = [{"video_id": "V1", "time_s": i / 2, "file": f"V1_{'sit' if i < 6 else 'stand'}_{i}.jpg"} for i in range(20)]
    frames += [{"video_id": "V2", "time_s": i / 2, "file": f"V2_empty_{i}.jpg"} for i in range(4)]
    s = np.array([0.5 + 0.001 * i for i in range(20)] + [0.1] * 4, np.float32)
    emb = np.stack([s, np.sqrt(1 - s ** 2)], -1)[:, None, :]
    store.save(tmp_path, {"model": "fake", "fps": 2.0, "frames": frames}, emb)
    return tmp_path


Q = [{"id": "x", "text": "Find a person getting up from the chair."}]


def test_action_is_found_although_the_first_pass_prefers_a_later_frame(tmp_path):
    """Regression for Q13: right person and scene, wrong moment."""
    idx = make_index(tmp_path)
    assert Searcher(idx, encoder=FakeEncoder()).search(Q)[0]["time_s"] == 9.5  # the original failure
    ans = Searcher(idx, encoder=FakeEncoder(), verifier=FakeVerifier()).search(Q)[0]
    assert ans["video_id"] == "V1" and 2.5 <= ans["time_s"] <= 3.0


def test_absent_event_is_rejected_and_the_format_is_exact(tmp_path):
    """No clip shows the change once the seated frames are gone from the archive."""
    idx = make_index(tmp_path)
    se = Searcher(idx, encoder=FakeEncoder(), verifier=FakeVerifier())
    se.clip = lambda i: [i]  # a single frame can never show the change
    assert se.search(Q) == [{"id": "x", "status": "NOT_FOUND"}]
    assert Searcher(idx, encoder=FakeEncoder()).search(Q)[0]["status"] == "FOUND"  # no verifier, no rejection


def test_strict_question_can_reject_or_move_to_the_next_best_moment(tmp_path):
    """Near-miss handling: frames pass the first question but a detail is wrong."""
    idx, v = make_index(tmp_path), FakeVerifier()
    se, v.strict_yes = Searcher(idx, encoder=FakeEncoder(), verifier=v), ()
    order = np.arange(len(se.t), dtype=float)
    odds = {4: 6.0, 5: 5.5, 10: 5.0, 15: 4.0, 18: 3.0, 19: -2.0}
    assert se.decide("x", odds, order) is None
    v.strict_yes = (10, 18)
    assert se.decide("x", odds, order) == 10  # frame 5 is within 1 s of 4, so 4, 10 and 15 are the three moments
    v.strict_yes = (18, 19)
    assert se.decide("x", odds, order) is None  # fourth moment and rejected frames are never used
    se.strict_below = None
    assert se.decide("x", odds, order) == 4


def test_context_never_crosses_into_another_video(tmp_path):
    se = Searcher(make_index(tmp_path), encoder=FakeEncoder(), context=1)
    assert se.clip(19) == [18, 19, 19] and se.clip(20) == [20, 20, 21] and se.clip(0) == [0, 0, 1]


def test_time_clause_is_removed_from_the_caption():
    """Regression for Q05: objects in the after-clause must not attract the match."""
    p = parse("Show a pedestrian walking left across the foreground after the bus and bicycle are gone.")
    assert p.relation == "after" and p.anchors == ["the bus", "bicycle"] and "bus" not in p.caption
