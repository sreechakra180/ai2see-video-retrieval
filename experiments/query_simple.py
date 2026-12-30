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
_TAIL = re.compile(r"^(?P<main>.+?)(?P<time>[,;])?\s+(?:(?:right|just|(?:shortly|immediately|soon|(?:a few )?(?:seconds|moments))"
                   r"(?P<soon>))\s+)?" + _REL + r"(?P<anchor>.+)$", re.I)
_HEAD = re.compile(r"^\s*" + _REL + r"(?P<anchor>.+?),\s*(?P<main>(?:please\s+)?(?:find|show|locate)\b.+)$", re.I)
_HEAD_ANY = re.compile(r"^\s*" + _REL + r"(?P<anchor>.+?),\s*(?P<main>.+)$", re.I)

# Leaving and arriving are cut from the anchor: the encoder can only see whether the subject is there.
_HAS = r"\s+(?:is|are|was|were|has|have|had)\s+(?:both\s+)?(?:already\s+|just\s+)?"
_AWAY = r"(?:away|off|out)\b"
_LEAVE = re.compile(rf"(?:{_HAS}(?:gone|left|passed|out of (?:sight|view)|(?:driven|ridden|walked) {_AWAY})|(?<!\bof)(?<!\bthe)\s+leaves?|"
                    rf"\s+(?:disappear|depart)(?:s|ed)?|\s+(?:goes|went|walks|walked|drives|drove|rides|rode) {_AWAY})\b.*$", re.I)
_ARRIVE = re.compile(rf"(?:{_HAS}|\s+)(?:arrive[sd]?|appear(?:s|ed)?|show(?:s|ed) up|returns|returned|comes? (?:in|back))\b"
                     r"(?:\s+(?:there|here|again))?", re.I)
# States that begin and then last
_LASTS = re.compile(r"\b(?:enter(?:s|ed|ing)|reach(?:es|ed|ing)|join(?:s|ed)|gets|got|sits|sat|stands|stood|starts|started|begins|began|"
                    r"stops|stopped|opens|opened|closes|closed|turns|turned|been)\b", re.I)
# "before the gate" is a place, "before he opens the gate" an event: look for a verb. In doubt the words stay in the caption,
# because a wrong window hides the right frames for good.
_EVENT = re.compile(r"^(?:he|she|it|they)\b|^\w{3,}ing\b|\b(?:is|are|was|were|has|have|had)\b|"
                    r"\w(?:s|ed)\s+(?:the|an?|his|her|its|their|up|down|by|in|out|off|away|back)\b", re.I)
_NO_EVENT = re.compile(r"^(?:and|or|another|the other|dark|on|in|at|more|again|(?:a few|\d+) \w+$)\b", re.I)
_CHASE = re.compile(r"\b(?:look|run|chas|nam)\w*$", re.I)  # "looking after a child", "running after a ball"


@dataclass
class Query:
    caption: str
    relation: str = ""              # "", "after" or "before"
    anchors: list = field(default_factory=list)
    edge: str = ""                  # count from the "start" or the "end" of the anchor event


def _clean(t):
    return _VERB.sub("", t).strip(" .?!") or t.strip()


def _is_event(m):
    anchor, groups = m["anchor"].strip(" .?!"), m.groupdict()
    if _NO_EVENT.search(anchor) or _CHASE.search(m["main"]) or len(_clean(m["main"]).split()) < 2:
        return False
    if m["rel"].lower() != "before" or groups.get("time") or groups.get("soon") is not None or "time" not in groups:
        return True  # only "before" can mean a place, and not after a comma, after "shortly" or at the start of the request
    return any(r.search(anchor) for r in (_EVENT, _LEAVE, _ARRIVE, _LASTS))


def parse(text):
    m = _HEAD.match(text) or _HEAD_ANY.match(text) or _TAIL.match(text.strip())
    if not m or not _is_event(m):
        return Query(_clean(text))
    main, anchor = _clean(m["main"]), m["anchor"].strip(" .?!")
    relation = "before" if m["rel"].lower() in ("before", "until") else "after"
    if _LEAVE.search(anchor):
        edge = "end"
    elif _ARRIVE.search(anchor) or _LASTS.search(anchor):
        edge = "start"  # it may last to the end of the video, so waiting for the last sighting would leave nothing
    else:
        edge = "end" if relation == "after" else "start"
    anchor = _ARRIVE.sub("", _LEAVE.sub("", anchor)).strip()
    if re.fullmatch(r"(?:he|she|it|they)?", anchor, re.I):
        return Query(main)  # nothing to look for
    # "the bus and bicycle" names two events; "walks in and sits" does not
    parts = [p.strip() for p in re.split(r"\s+and\s+(?:the\s+|a\s+)?", anchor)]
    return Query(main, relation, parts if all(len(p.split()) <= 3 for p in parts) else [anchor], edge)
