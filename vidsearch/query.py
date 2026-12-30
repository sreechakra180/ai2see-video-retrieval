"""Turn a request into a caption plus an optional before/after constraint.

Dual encoders ignore words such as "after ... is gone" and are instead pulled
towards the objects named in that clause, so the clause is removed from the
caption and applied as a time window. Only grammar is used, no dataset words.

A clause that cannot safely be read as an event stays in the caption: a wrong
window hides the right frames for good, a longer caption only ranks them lower.
"while", "as", "when" and "then" stay there too, since the verifier can see them.
"""
import re
from dataclasses import dataclass, field

_VERB = re.compile(r"^\s*(?:please\s+)?(?:find|show|locate|get|give|retrieve|identify|spot|search for|look for|"
                   r"when does|when do|when is|where is)\s+(?:me\s+)?(?:the (?:moment|time|frame|point)\s+(?:when|where)\s+)?", re.I)

# Where a clause may start. "shortly before" and a comma can only be about time; "just before the gate" can be a place.
_REL = r"(?P<rel>after|before|once|until|as soon as)\s+"
_TAIL = re.compile(r"(?P<cue>[,;])?(?:\s+(?:right|just|(?P<soon>shortly|immediately|soon|"
                   r"(?:(?:a few|some|two|three|\d+)\s+)?(?:seconds|moments|minutes))))?\s+" + _REL, re.I)
_HEADS = [re.compile(r"^\s*" + _REL + r"(?P<anchor>.+?),\s*(?P<main>" + cmd + r".+)$", re.I)
          for cmd in (r"(?:please\s+)?(?:find|show|locate|identify|retrieve)\b", "")]
_SECOND = re.compile(r",?\s+(?:and|but)\s+(?:before|after|until)\s", re.I)  # only the first of two clauses is used

_DET = r"(?:the|an?|this|that|these|those|his|her|its|their|some|all|both|two|three|every|each|someone|somebody|everyone)"
_AUX = r"(?:is|are|was|were|has|have|had)"
_WORD = r"(?!(?:of|in|on|at|with|by|from|to|near|and|or|two|three|\w+ing|\w{3,}ed)\b)[\w'-]+"

# Kinds of event. Leaving and arriving are cut from the anchor text, because what the encoder can see is only
# whether the subject is there; "enters the kitchen" becomes "in the kitchen".
_LEAVE = re.compile(rf"\s+(?:{_AUX}\s+)?(?:both\s+)?(?:already\s+)?(?:gone|left|leaves?|disappear(?:s|ed)?|depart(?:s|ed)?|"
                    r"exit(?:s|ed)|vanish(?:es|ed)|no longer|out of (?:sight|view|frame)|"
                    r"(?:go(?:es)?|went|walks?|walked|drives?|drove|rides?|rode|runs?|ran|moves?|moved) (?:away|off|out))\b.*$", re.I)
_PASS = re.compile(rf"\s+(?:{_AUX}\s+)?(?:already\s+)?pass(?:es|ed)?(?:\s+(?:by|through)\b.*)?$", re.I)
_ARRIVE = re.compile(rf"(?:^|\s+)(?:{_AUX}\s+)?(?:already\s+|just\s+)?(?:"
                     r"(?P<into>enter(?:s|ed|ing)?|(?:walk|step|com|came|go|went|gett?|got)(?:e?s|ed|e|ing)?(?: back)? into)|"
                     r"(?:walk|step)(?:s|ed|ing)? in|arriv(?:es?|ed|ing)|appear(?:s|ed|ing)?(?! to\b)|show(?:s|ed) up|"
                     r"emerg(?:es?|ed|ing)|(?:comes?|came|coming|return(?:s|ed|ing)?)(?: back| in)?)(?=\s|$)", re.I)
_BEGIN = re.compile(r"\b(?:sits?|sat|stands?|stood|starts?|started|begins?|began|stops?|stopped|parks|parked|opens?|opened|"
                    r"closes?|closed|turns?|turned|been|(?:is|are|was|were)(?! \w+ing\b))\b", re.I)
_END = re.compile(r"\b(?:finish(?:es|ed)?|ends|ended|is done|are done|(?:is|are|was|were) over|stop(?:s|ped)? \w+ing)\b", re.I)

# "the leaves", "his left hand" and "turns left" are not departures
_NOT_LEAVE = re.compile(rf"(?:^|\b(?:{_DET}|of|to|on|at|(?:turn|walk|mov|look|go|head|driv|runn?|step)(?:e?s|ed|e|ing)?))$", re.I)
# A finite verb or a leading "-ing" shows that the words name an event and not a place
_CLAUSE = re.compile(rf"\b(?:{_AUX}|sat|sits?|stood|fell|starts?|started|begins?|began|ended)\b|"
                     r"^(?:he|she|it|they)\s+\w|^(?!morning|evening|building)\w{3,}ing\b|"
                     rf"^(?:someone|somebody|everyone|{_DET}\s+{_WORD})(?:\s+{_WORD}){{0,2}}\s+\w*[^\Wsui]s\b(?!\s+(?:of|with|and)\b)|"
                     r"\w(?:s|ed)\s+(?:the|an?|his|her|its|their|up|down|out|off|away|back)\b", re.I)
_NO_EVENT = re.compile(r"^(?:and|or|(?:one )?another|the other)\b|^(?:\S+\s+){0,2}(?:seconds?|minutes?|moments?|hours?|while)$", re.I)
_CHASE = re.compile(r"\b(?:look(?:s|ed|ing)?|run(?:s|ning)?|ran|chas(?:es?|ed|ing)|go(?:es|ing)?|named|tak(?:es?|ing))$", re.I)
_NO_CAPTION = re.compile(r"^(?:\S+|the (?:\w+ )?(?:moment|scene|time|frame|point|part|clip|second)|.*\s(?:and|or))$", re.I)


@dataclass
class Query:
    caption: str
    relation: str = ""              # "", "after" or "before"
    anchors: list = field(default_factory=list)
    edge: str = ""                  # count from the "start" or the "end" of the anchor event


def _clean(t):
    return _VERB.sub("", t).strip(" .?!") or t.strip()


def _leaves(anchor):
    m = _LEAVE.search(anchor)
    return m if m and not _NOT_LEAVE.search(anchor[:m.start()]) else None


def _is_clause(anchor):
    # a verb after "who" only describes the noun, one after "before" belongs to the next clause
    anchor = re.split(r"\s+(?:who|that|which|after|before|until)\s", anchor)[0]
    return bool(_leaves(anchor) or _ARRIVE.search(anchor) or _CLAUSE.search(anchor))


def _split(text):
    """(main, relation word, anchor) of the first before/after clause, or None."""
    for head in _HEADS:
        m = head.match(text)
        if m and not _NO_EVENT.match(m["anchor"]):
            return m["main"], m["rel"].lower(), m["anchor"]
    for m in _TAIL.finditer(text):
        main, rel, anchor = text[:m.start()], m["rel"].lower(), text[m.end():].strip(" .?!")
        if _NO_EVENT.match(anchor) or _NO_CAPTION.match(_clean(main)):
            continue
        # a bare noun is an event after "after" ("after the race") but often a place after "before" ("before the gate")
        noun = re.match(_DET + r"\b", anchor, re.I) and (m["cue"] or m["soon"] or rel == "after" and not _CHASE.search(main))
        if noun or _is_clause(anchor):
            return main, rel, anchor
    return None


def parse(text):
    found = _split(text.strip())
    if not found:
        return Query(_clean(text))
    main, rel, anchor = _clean(found[0]), found[1], _SECOND.split(found[2].strip(" .?!"))[0]
    relation = "before" if rel in ("before", "until") else "after"
    left, arrives = _leaves(anchor), _ARRIVE.search(anchor)
    if left or _END.search(anchor):
        edge = "end"
    else:  # what begins may last to the end of the video, so waiting for its last sighting would leave nothing
        edge = "start" if rel != "after" or arrives or _BEGIN.search(anchor) else "end"
    if left:
        anchor = anchor[:left.start()]
    elif arrives:
        anchor = _ARRIVE.sub(" in" if arrives["into"] else "", anchor, count=1)
    # "there" points back to a place in the caption and means nothing on its own
    anchor = re.sub(r"(?:\s+(?:there|here|again|already))+$", "", _PASS.sub("", anchor), flags=re.I).strip()
    if not anchor or re.fullmatch(r"he|she|it|they", anchor, re.I):
        return Query(main)  # nothing to look for
    # "the bus and bicycle" names two events; "walks in and sits" does not
    parts = [p.strip() for p in re.split(r"(?:\s*,)?\s+and\s+(?:the\s+|a\s+)?|\s*,\s*(?:the\s+|a\s+)?", anchor)]
    parts = parts if all(0 < len(p.split()) <= 3 for p in parts) and not _is_clause(anchor) else [anchor]
    return Query(main, relation, parts, edge)
