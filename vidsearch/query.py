"""Turn a request into a caption plus an optional before/after constraint.

Dual encoders ignore words such as "after ... is gone" and are instead pulled
towards the objects named in that clause, so the clause is removed from the
caption and applied as a time window. Only grammar is used, no dataset words.
"""
import re
from dataclasses import dataclass, field

_VERB = re.compile(r"^\s*(?:please\s+)?(?:find|show|locate|get|give|retrieve|identify|spot|search for|look for|"
                   r"when does|when do|when is|where is)\s+(?:me\s+)?(?:the (?:moment|time|frame|point)\s+(?:when|where)\s+)?", re.I)
_TAIL = re.compile(r"^(?P<main>.+?)[,;]?\s+(?:(?:right|just|shortly|immediately|soon)\s+)?"
                   r"(?P<rel>after|before|once)\s+(?P<anchor>.+)$", re.I)
_HEAD = re.compile(r"^\s*(?P<rel>after|before|once)\s+(?P<anchor>.+?),\s*(?P<main>.+)$", re.I)
_STATE = re.compile(r"\s+(?:is|are|was|were|has|have|had)?\s*(?:both\s+)?(?:already\s+)?"
                    r"(?:gone|left|leaves?|disappeared|disappears?|departed|departs?|passed|passes)\b.*$", re.I)


@dataclass
class Query:
    caption: str
    relation: str = ""              # "", "after" or "before"
    anchors: list = field(default_factory=list)


def _clean(t):
    return _VERB.sub("", t).strip(" .?!") or t.strip()


def parse(text):
    m = _HEAD.match(text) or _TAIL.match(text.strip())
    if not m:
        return Query(_clean(text))
    main, anchor = _clean(m["main"]), _STATE.sub("", m["anchor"].strip(" .?!")).strip()
    if len(main.split()) < 2 or not anchor:
        return Query(_clean(text))
    rel = "before" if m["rel"].lower() == "before" else "after"
    # "the bus and bicycle" names two events; "walks in and sits" does not
    parts = [p.strip() for p in re.split(r"\s+and\s+(?:the\s+|a\s+)?", anchor)]
    parts = parts if all(len(p.split()) <= 3 for p in parts) else [anchor]
    return Query(main, rel, parts)
