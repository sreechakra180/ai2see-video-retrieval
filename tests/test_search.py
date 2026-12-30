"""Fast tests with a synthetic index: no model downloads, no footage."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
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


class ScreeningVerifier(FakeVerifier):
    """Also takes small single images: likes frames near the change. Logs (images per clip, max_side) of every call."""

    def __init__(self):
        self.calls = []

    def score(self, text, clips, gap=0.5, strict=False, **kw):
        self.calls.append(([len(c) for c in clips], kw))
        if "max_side" in kw:
            return [-abs(int(c[0].stem.split("_")[-1]) - 5.5) for c in clips]
        return super().score(text, clips, gap, strict)


def test_screening_saves_full_clips_and_keeps_the_answer(tmp_path):
    idx, n, answers = make_index(tmp_path), {}, {}
    for k in (None, 4):
        v = ScreeningVerifier()
        answers[k] = Searcher(idx, encoder=FakeEncoder(), verifier=v, screen=k, screen_side=300).search(Q)
        n[k] = sum(len(sizes) for sizes, kw in v.calls if 3 in sizes)
        assert [kw for _, kw in v.calls if kw] == ([{"max_side": 300}] if k else [])
        assert v.calls[0][0] == ([1] * 11 if k else [3] * 12)  # the first pass's best needs no screening
    assert n[None] - n[4] >= 6 and answers[4] == answers[None]


def test_screen_off_makes_the_same_calls_as_before(tmp_path):
    """FakeVerifier takes no max_side, so any use of the new argument would raise."""
    idx, calls = make_index(tmp_path), []
    for kw in ({}, {"screen": None}, {"screen": 0}):
        v = ScreeningVerifier()
        se = Searcher(idx, encoder=FakeEncoder(), verifier=v, **kw)
        calls.append((se.search(Q), v.calls))
        assert Searcher(idx, encoder=FakeEncoder(), verifier=FakeVerifier(), **kw).search(Q) == calls[0][0]
    assert calls[0] == calls[1] == calls[2]


def test_scan_side_shrinks_the_scan_but_not_the_strict_question(tmp_path):
    class Logging(FakeVerifier):
        def score(self, text, clips, gap=0.5, strict=False, max_side=None):
            seen.add((strict, max_side))
            return super().score(text, clips, gap, strict)

    idx, seen, answers = make_index(tmp_path), set(), {}
    for side, want in ((None, {(False, None), (True, None)}), (300, {(False, 300), (True, None)})):
        seen.clear()
        answers[side] = Searcher(idx, encoder=FakeEncoder(), verifier=Logging(), scan_side=side).search(Q)
        assert seen == want
    assert answers[300] == answers[None]


def test_screening_keeps_the_first_pass_best_and_skips_short_lists(tmp_path):
    v = ScreeningVerifier()
    se = Searcher(make_index(tmp_path), encoder=FakeEncoder(), verifier=v, screen=3)
    assert se.screened("x", [19, 17, 15, 9, 7, 5]) == [19, 5, 7]  # 19 is the worst for the screen, but kept
    v.calls.clear()
    for few in ([], [19], [19, 17, 15]):
        assert se.screened("x", few) == few
    assert not v.calls


def test_small_images_get_larger_batches_and_the_default_batches_stay(tmp_path):
    import torch
    from PIL import Image
    from vidsearch.verifier import Verifier, load_clip
    f = tmp_path / "f.jpg"
    Image.new("RGB", (1280, 720)).save(f)
    assert [im.size for im in load_clip([f] * 3)] == [(640, 360), (1280, 720), (640, 360)]
    assert [im.size for im in load_clip([f], 640)] == [(640, 360)] and load_clip([f], 4000)[0].size == (1280, 720)

    v, batches = object.__new__(Verifier), []

    def proc(text, images, **_):
        batches.append(len(images))
        enc = {"n": len(images)}
        return SimpleNamespace(to=lambda device: enc)

    proc.apply_chat_template = lambda msg, **_: ""
    v.proc, v.device, v.batch, v.max_pixels, v.yes, v.no = proc, "cpu", 4, 1280 * 736, [0], [1]
    v.model = lambda n, logits_to_keep: SimpleNamespace(logits=torch.zeros(n, 1, 2))
    for clips, side, want in (([[f]] * 9, None, [4, 4, 1]), ([[f] * 3] * 3, None, [1, 1, 1]), ([[f]] * 12, 448, [12]),
                              ([[f]] * 12, 640, [9, 3]), ([[f]] * 12, 896, [4, 4, 4]), ([[f]] * 60, 8, [57, 3])):
        batches.clear()
        assert len(v.score("x", clips, max_side=side)) == len(clips) and batches == want


def test_screen_table_applies_the_same_rule_as_the_searcher(tmp_path):
    from screen_table import survivors
    v = ScreeningVerifier()
    se, picked = Searcher(make_index(tmp_path), encoder=FakeEncoder(), verifier=v), [19, 17, 15, 9, 7, 5, 3]
    odds = [-abs(i - 5.5) for i in picked]
    for se.screen in range(1, 9):
        assert {picked[r] for r in survivors(odds, se.screen)} == set(se.screened("x", picked))


def test_screen_table_reads_dumps_and_keeps_the_sets_apart(tmp_path):
    """The best frame is third in the screen at side 448 but first at 640; absent queries do not count."""
    d = {"text": "x",
         "frames": [["V1", 0.0, 0.5, -1.0], ["V1", 2.0, 0.4, 3.0], ["V1", 4.0, 0.3, 1.0], ["V1", 6.0, 0.2, 2.0]],
         "screen": {"448": [0, 1, 3, 2], "640": [0, 3, 1, 2]}, "clips": 10,
         "seconds": {"screen": {"448": 1.0, "640": 2.0}, "verify": 10.0, "decide": 1.0}}
    (tmp_path / "a.json").write_text(json.dumps({"P01": d, "N01": d}))
    (tmp_path / "b.json").write_text(json.dumps({"P51": d, "Q02": d, "Q99": d}))
    cmd = [sys.executable, str(ROOT / "experiments/screen_table.py"), str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    out = " ".join(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split())
    assert "448 3 0/1 (1) 0/1 (1) - - 11.0" in out  # 11 s, minus one full clip, plus 1 s of screening
    assert "640 3 1/1 (1) 0/1 (1) - - 12.0" in out  # brackets: without always keeping the first frame
    assert "calibration" in out and "held-out" in out and "assessment" in out and "Q99 skipped" in out
