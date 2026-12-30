"""Requests that depend on the order of events: the parser, then the time window on synthetic score curves."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vidsearch.query import parse  # noqa: E402

SPLIT = [  # request, caption, relation, edge, anchors
    # something begins and then lasts: the window opens or closes at its start
    ("Show the waiter pouring wine after the guests have arrived.", "the waiter pouring wine", "after", "start", ["the guests"]),
    ("Find a dog sleeping after a girl in pink has arrived there", "a dog sleeping", "after", "start", ["a girl in pink"]),
    ("Find the cat on the sofa after the vet enters the kitchen", "the cat on the sofa", "after", "start", ["the vet in the kitchen"]),
    ("Show a singer bowing after a man appears behind the curtain", "a singer bowing", "after", "start", ["a man behind the curtain"]),
    ("Show the nurse writing after the patient has sat down.", "the nurse writing", "after", "start", ["the patient has sat down"]),
    ("After entering the garage, show the mechanic lifting a tyre.", "the mechanic lifting a tyre", "after", "start",
     ["in the garage"]),
    ("Find a woman reading after the light has been switched on", "a woman reading", "after", "start",
     ["the light has been switched on"]),
    ("Find a boy clapping once the music starts", "a boy clapping", "after", "start", ["the music starts"]),
    ("Show the empty stage before the band appears.", "the empty stage", "before", "start", ["the band"]),
    ("Find a van by the gate, before the guard walks in", "a van by the gate", "before", "start", ["the guard"]),
    ("Show a man waiting on the platform until the train arrives", "a man waiting on the platform", "before", "start", ["the train"]),
    # something ends: its last sighting counts
    ("Find a man sweeping the street after the truck has left.", "a man sweeping the street", "after", "end", ["the truck"]),
    ("Show the pool after the swimmers and lifeguard are gone", "the pool", "after", "end", ["the swimmers", "lifeguard"]),
    ("As soon as the crane drives away, show a worker waving", "a worker waving", "after", "end", ["the crane"]),
    ("Show a child waving before the ferry leaves.", "a child waving", "before", "end", ["the ferry"]),
    ("Find the referee talking before the match ends", "the referee talking", "before", "end", ["the match ends"]),
    # a passing action: after its end, before its start
    ("After picking up a red cup, show the woman drinking.", "the woman drinking", "after", "end", ["picking up a red cup"]),
    ("Show a goat on the road after the farmer closes his umbrella and waves", "a goat on the road", "after", "start",
     ["the farmer closes his umbrella and waves"]),
    ("Find a clown smiling after the boy throws a ball", "a clown smiling", "after", "end", ["the boy throws a ball"]),
    ("Find a chef tasting soup before he chops the onions", "a chef tasting soup", "before", "start", ["he chops the onions"]),
    ("Show the diver on the board before jumping into the water", "the diver on the board", "before", "start",
     ["jumping into the water"]),
    ("Find a runner stretching shortly before the race", "a runner stretching", "before", "start", ["the race"]),
    ("Show people running a few seconds after the explosion", "people running", "after", "end", ["the explosion"]),
    ("Show the bus before the driver turns left", "the bus", "before", "start", ["the driver turns left"]),
    ("Find a girl laughing before the man raises his left hand", "a girl laughing", "before", "start", ["the man raises his left hand"]),
    ("Show a nurse before the bus passes by", "a nurse", "before", "start", ["the bus"]),
    # the first "after" belongs to the verb, the second word is the order clause
    ("Show a man looking after a child before the taxi arrives", "a man looking after a child", "before", "start", ["the taxi"]),
    # only the first of two clauses is applied
    ("Find a tent after the rider sits down and before the horse leaves", "a tent", "after", "start", ["the rider sits down"]),
    # commas inside the clause: the command word marks where the request starts
    ("After the van, the truck and the car are gone, show an empty yard", "an empty yard", "after", "end",
     ["the van", "truck", "car"]),
    # "it" cannot be located, so the clause is dropped and no window is made
    ("Show the balloon before it disappears", "the balloon", "", "", []),
]

WHOLE = [  # not about order, or not safely readable as such: the request stays in one piece
    "the person before the counter",
    "a woman kneeling before a closed gate",
    "a man standing before the parked cars",
    "a priest before a table covered with candles",
    "two dancers before a row of flags",
    "a girl standing before a pile of leaves",
    "a guard before the door on the left",
    "a man looking after a child",
    "a nurse looking after a child who is crying",
    "a dog running after a ball",
    "a wall of before and after photos",
    "before and after photos of a house, side by side",
    "a girl before and after the haircut",
    "runners crossing the line one after another",
    "a man who waves after a few seconds",
    "a street after dark",
    "a boy who jumps once on the mat",
    "the moment before the glass breaks",
    "a woman singing while the crowd claps",
    "a man falling as the ladder slips",
    "a door opening, then a cat walking out",
    "a cyclist followed by a van",
    "a child when the balloon pops",
]


@pytest.mark.parametrize("text, caption, relation, edge, anchors", SPLIT)
def test_order_clause_is_split_off(text, caption, relation, edge, anchors):
    p = parse(text)
    assert (p.caption, p.relation, p.edge, p.anchors) == (caption, relation, edge, anchors)


@pytest.mark.parametrize("text", WHOLE)
def test_other_requests_stay_whole(text):
    p = parse("Find " + text if text[0] != "b" else text)
    assert (p.caption, p.relation, p.edge, p.anchors) == (text, "", "", [])


def test_earlier_queries_parse_as_before():
    """Q01-Q20 were answered and scored with the first parser, which only cut the clause of Q05."""
    for q in json.loads((ROOT / "queries.json").read_text(encoding="utf-8"))[:20]:
        p = parse(q["text"])
        if q["id"] == "Q05":
            assert (p.caption, p.relation, p.edge) == ("a pedestrian walking left across the foreground", "after", "end")
            assert p.anchors == ["the bus", "bicycle"]
        else:
            assert (p.caption, p.relation, p.anchors) == (q["text"].split(" ", 1)[1].rstrip("."), "", [])


# --- windows -----------------------------------------------------------------------------------------------------

def searcher(*lengths):
    """A Searcher without index or encoder: only frame times, 2 fps, one video per length."""
    from vidsearch.searcher import Searcher
    se = Searcher.__new__(Searcher)
    se.temporal = True
    se.vid = np.concatenate([[f"V{k}"] * n for k, n in enumerate(lengths, 1)])
    se.t = np.concatenate([np.arange(n) / 2 for n in lengths])
    return se


def curve(n, *spans, low=0.1, high=0.3):
    """Similarity of an anchor over n frames: high inside the spans [first, last], slightly uneven everywhere."""
    s = low + 0.01 * np.sin(np.arange(n) * 1.7)
    for a, b in spans:
        s[a:b + 1] += high - low
    return s


def allowed(se, relation, edge, *curves):
    ok, _ = se._window(relation, edge, np.array(curves))
    return np.flatnonzero(ok).tolist()


def test_arrival_opens_when_the_state_starts():
    se = searcher(40)
    assert allowed(se, "after", "start", curve(40, (10, 39))) == list(range(11, 40))  # stays until the end
    assert allowed(se, "after", "start", curve(40, (10, 20))) == list(range(11, 40))
    assert allowed(se, "before", "start", curve(40, (10, 20))) == list(range(10))


def test_departure_counts_from_the_last_sighting():
    se = searcher(40)
    assert allowed(se, "after", "end", curve(40, (5, 14))) == list(range(15, 40))
    assert allowed(se, "before", "end", curve(40, (0, 29))) == list(range(29))
    assert allowed(se, "after", "end", curve(40, (2, 6)), curve(40, (12, 16))) == list(range(17, 40))  # both are gone


def test_passing_action_opens_after_it():
    assert allowed(searcher(40), "after", "end", curve(40, (18, 22))) == list(range(23, 40))


def test_one_noisy_frame_does_not_move_the_window():
    s = curve(40, (5, 10))
    s[30] = 0.28
    assert allowed(searcher(40), "after", "end", s) == list(range(11, 40))


def test_anchor_at_the_clip_boundary():
    se, s = searcher(40), curve(40, (30, 39))
    s[33:36] += 0.03  # active up to the last frame: fall back to the clearest sighting
    ok = allowed(se, "after", "end", s)
    assert ok[0] in (34, 35, 36) and ok[-1] == 39
    assert allowed(se, "after", "end", curve(40, (0, 4))) == list(range(5, 40))
    assert allowed(se, "before", "start", curve(40, (35, 39))) == list(range(35))


def test_rank_prefers_the_video_that_contains_the_event():
    """V2 matches the caption slightly better, but the arrival only happens in V1."""
    se = searcher(20, 20)
    scores = {"a dog sleeping": np.r_[curve(20, (2, 18)), curve(20, (2, 18)) + 0.02],
              "the vet": np.r_[curve(20, (10, 19)), curve(20)]}
    se.frame_scores = lambda texts: np.array([scores[t] for t in texts])
    (raw, order), = se.rank(["Show a dog sleeping after the vet has arrived"])
    assert se.vid[order.argmax()] == "V1" and order.argmax() > 10
    assert np.isinf(order[:10]).all() and raw is not order
