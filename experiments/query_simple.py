"""Turn a request into a caption plus an optional before/after constraint.

Dual encoders ignore words such as "after ... is gone" and are instead pulled
towards the objects named in that clause, so the clause is removed from the
caption and applied as a time window. Only grammar is used, no dataset words.
"""
import re
from dataclasses import dataclass, field

_VERB = re.compile(r"^\s*(?:please\s+)?(?:find|show|locate|get|give|retrieve|identify|spot|search for|look for|"
                   r"when does|when do|when is|where is)\s+(?:me\s+)?(?:the (?:moment|time|frame|point)\s+(?:when|where)\s+)?", re.I)
_REL = r"(?P<rel>after|before|once|until|as soon as)\s+"
_TAIL = re.compile(r"^(?P<main>.+?)[,;]?\s+(?:(?:right|just|shortly|immediately|soon)\s+)?" + _REL + r"(?P<anchor>.+)$", re.I)
_HEAD = re.compile(r"^\s*" + _REL + r"(?P<anchor>.+?),\s*(?P<main>.+)$", re.I)
_AUX = r"\s+(?:(?:is|are|was|were|has|have|had)\s+)?(?:both\s+)?(?:already\s+|just\s+)?"
# Leaving and arriving are cut from the anchor: the encoder can only see whether the subject is there.
_LEAVE = re.compile(_AUX + r"(?:gone|left|leaves?|disappear(?:s|ed)?|depart(?:s|ed)?|out of (?:sight|view)|pass(?:es|ed)?|"
                    r"(?:goes|went|walks|walked|drives|drove|rides|rode|ridden|driven) (?:away|off|out))\b.*$", re.I)
_ARRIVE = re.compile(_AUX + r"(?:arrive[sd]?|appear(?:s|ed)?|show(?:s|ed) up|returns|returned|comes? (?:in|back))\b"
                     r"(?:\s+(?:there|here|again))?", re.I)
# States that begin and then last
_LASTS = re.compile(r"\b(?:enter(?:s|ed)|reach(?:es|ed)|join(?:s|ed)|gets|got(?:ten)?|sits|sat|stands|stood|starts|started|begins|"
                    r"began|begun|stops|stopped|opens|opened|closes|closed|turns|turned)\b", re.I)


@dataclass
class Query:
    caption: str
    relation: str = ""              # "", "after" or "before"
    anchors: list = field(default_factory=list)
    edge: str = ""                  # count from the "start" or the "end" of the anchor event


def _clean(t):
    return _VERB.sub("", t).strip(" .?!") or t.strip()


def parse(text):
    m = _HEAD.match(text) or _TAIL.match(text.strip())
    if not m:
        return Query(_clean(text))
    main, words, anchor = _clean(m["main"]), m["rel"].lower(), m["anchor"].strip(" .?!")
    relation = "before" if words in ("before", "until") else "after"
    # "a person before the gate" is a place, "looking after a child" and "before and after photos" are no events
    place = relation == "before" and len(anchor.split()) < 3 or re.search(r"\blook\w*$", main, re.I) or re.match(r"and\b", anchor, re.I)
    if len(main.split()) < 2 or place:
        return Query(_clean(text))
    if _LEAVE.search(anchor):
        edge = "end"
    elif _ARRIVE.search(anchor) or _LASTS.search(anchor):
        edge = "start"  # it may last to the end of the video, so waiting for the last sighting would leave nothing
    else:
        edge = "end" if relation == "after" else "start"
    anchor = _ARRIVE.sub("", _LEAVE.sub("", anchor)).strip()
    if not anchor or re.fullmatch(r"he|she|it|they", anchor, re.I):
        return Query(main)  # nothing to look for
    # "the bus and bicycle" names two events; "walks in and sits" does not
    parts = [p.strip() for p in re.split(r"\s+and\s+(?:the\s+|a\s+)?", anchor)]
    return Query(main, relation, parts if all(len(p.split()) <= 3 for p in parts) else [anchor], edge)
