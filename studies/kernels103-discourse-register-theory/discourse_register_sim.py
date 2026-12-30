"""A bounded, byte-at-a-time reference transducer for a controlled language.

Standard library only. Run as a filter on ASCII stdin. Offsets, episode IDs,
labels, word lists and the evaluation generator are outside this interface.
"""

import json
import re
import sys
from typing import NamedTuple

WINDOW = 160
SLOTS = 32
RELATIONS = ("mentor", "friend", "partner", "advisor")
WRITE, RETRACT, REJECT, ABSTAIN = "WRITE", "RETRACT", "REJECT", "ABSTAIN"
ZERO, ONE, DEAD = -3, -2, -1
REAL, SUPPOSE, QUOTE, BLOCK = range(4)
Edge = tuple[str, str, str]
Query = tuple[str, tuple[str, ...]]


class Result(NamedTuple):
    action: str
    edge: Edge | None = None
    effect: str = "NONE"
    old: str = ""
    query: Query | None = None
    answer: str = ""


class Ledger:
    """Stable physical addresses. Refuse overflow, never recycle a live slot."""

    __slots__ = ("rows",)

    def __init__(self):
        self.rows = [None] * SLOTS

    def index(self, key):
        for i, edge in enumerate(self.rows):
            if edge is not None and edge[:2] == key:
                return i
        return None

    def bits(self, edge):
        i = self.index(edge[:2])
        return int(i is not None), int(i is not None and self.rows[i] == edge)

    def get(self, key):
        i = self.index(key)
        return "" if i is None else self.rows[i][2]

    def read(self, query):
        src, relations = query
        for rel in relations:
            src = self.get((src, rel))
            if not src:
                break
        return src

    def apply(self, action, edge):
        """Return the public decision and the address whose old binding died."""
        if action not in (WRITE, RETRACT):
            return Result(action, edge), None
        if not edge or not valid(edge):
            return Result(action, edge, "INVALID"), None
        i = self.index(edge[:2])
        old = "" if i is None else self.rows[i][2]
        if action == RETRACT:
            if i is None:
                return Result(action, edge, "MISSING"), None
            if old != edge[2]:
                return Result(action, edge, "STALE", old), None
            self.rows[i] = None
            return Result(action, edge, "DELETED", old), i
        if i is None:
            if None not in self.rows:
                return Result(action, edge, "FULL"), None
            i = self.rows.index(None)
        self.rows[i] = edge
        effect = "UPDATED" if old else "INSERTED"
        return Result(action, edge, effect, old), i if old and old != edge[2] else None


class Register:
    """Two optional slot addresses and finite control. No write timestamps."""

    __slots__ = ("focus", "frame", "ordinal", "topic")

    def __init__(self):
        self.ordinal = ZERO
        self.clear_focus()
        self.frame = REAL

    def clear_focus(self):
        self.focus = None
        self.topic = False

    def block(self):
        self.clear_focus()
        self.ordinal = DEAD
        self.frame = BLOCK
        return Result(ABSTAIN)

    def invalidate(self, i):
        if i is not None:
            if self.ordinal == i:
                self.ordinal = DEAD
            if self.focus == i:
                self.clear_focus()

    def mention(self, i):
        # i can be null if a recognised assertion failed admission.
        if self.ordinal == ZERO:
            self.ordinal = ONE
        elif self.ordinal == ONE:
            self.ordinal = DEAD if i is None else i

    def code(self):
        """Dense encoding independent of text length, valid at clause boundaries."""
        width = 2 * SLOTS + 3
        if self.frame == BLOCK:
            return (SLOTS + 3) * width
        if self.frame == REAL:
            k = 0 if self.focus is None else 1 + 2 * self.focus + int(self.topic)
        else:
            k = 2 * SLOTS + self.frame
        return (self.ordinal + 3) * width + k


# A small grammar, deliberately exposed. Entity IDs are verbatim bounded spans.
NAME = r"(?!(?:She|He|They|It|That|This|Her|Him|Someone)\b)[A-Z][a-z]{0,15}"
N = rf"({NAME})"
R = "(" + "|".join(RELATIONS) + ")"
FACTS = (
    (rf"Under the charter, {N} retains {N} in the capacity of {R}", (1, 3, 2), False),
    (rf"On the roll of appointments, {N} occupies the post of {R} to {N}", (3, 2, 1), False),
    (rf"Alongside {N} the minutes list {N} in the {R} column", (1, 3, 2), False),
    (rf"{N} is {N}'s {R}", (2, 3, 1), True),
    (rf"{N} fills the {R} post attached to {N}", (3, 2, 1), False),
)
FACTS = tuple((re.compile(p), order, topic) for p, order, topic in FACTS)
UPDATE = re.compile(rf"{N} takes over the post of the second mentor mentioned earlier")
RESIGN = "The second mentor mentioned earlier has stepped down"
OPEN = "Suppose for a moment that"
BACK = "Back to reality"
# The benchmark's padding consists of truncated repetitions, sometimes ending
# in 's' in place of a space. Only exact padding strings are transparent.
ROOTS = ("Distant bells ring across the plain ", "Clouds drift over quiet hills ")


def neutral(line):
    return line == "Silence" or any(
        line == (root * 8)[: len(line)].rstrip().ljust(len(line), "s") for root in ROOTS
    )


def valid(edge):
    s, r, o = edge
    return bool(re.fullmatch(NAME, s) and r in RELATIONS and re.fullmatch(NAME, o))


def fact(line):
    for pattern, order, topic in FACTS:
        m = pattern.fullmatch(line)
        if m:
            return m.group(*order), topic
    return None, False


def ordinal_edit(line):
    if line == RESIGN:
        return RETRACT, ""
    m = UPDATE.fullmatch(line)
    return (WRITE, m[1]) if m else None


class Reader:
    """Only step(byte) is needed by a caller. Outputs occur at punctuation."""

    __slots__ = ("buf", "d", "g", "overflow", "use_discourse")

    def __init__(self, use_discourse=True):
        self.g = Ledger()
        self.d = Register()
        self.use_discourse = use_discourse
        self.buf = bytearray()
        self.overflow = False

    def step(self, byte):
        if byte not in b".!?\n":
            if len(self.buf) < WINDOW - 1 and byte < 128:
                self.buf.append(byte)
            else:
                self.overflow = True
            return None
        line = self.buf.decode("ascii").strip()
        self.buf.clear()
        if self.overflow:
            self.overflow = False
            return self.d.block()
        if not line:
            return None
        return self.close(line, byte == 63)

    def commit(self, action, edge, *, count=False, topic=False):
        out, killed = self.g.apply(action, edge)
        self.d.invalidate(killed)
        self.d.clear_focus()
        if action == WRITE:
            i = self.g.index(edge[:2]) if out.effect in ("INSERTED", "UPDATED") else None
            if count and edge[1] == "mentor":
                self.d.mention(i)
            if i is not None:
                self.d.focus = i
                self.d.topic = topic
        return out

    def resolve(self, edit):
        i = self.d.ordinal
        if not self.use_discourse or i < 0 or self.g.rows[i] is None:
            self.d.clear_focus()
            return Result(ABSTAIN)
        old = self.g.rows[i]
        action, replacement = edit
        edge = old if action == RETRACT else (*old[:2], replacement)
        return self.commit(action, edge)

    def close(self, line, question):
        d = self.d
        if d.frame == REAL and not question and line == "Reset discourse":
            self.d = Register()
            return Result(ABSTAIN)
        if d.frame == BLOCK:
            return Result(ABSTAIN)
        if question:
            if d.frame != REAL:
                return Result(ABSTAIN)
            m = re.fullmatch(rf"(?:Who is the|Whom do the minutes identify as the) (.+) of {N}", line)
            if m:
                rels = tuple(reversed(m[1].split(" of the ")))
                if 1 <= len(rels) <= 4 and all(r in RELATIONS for r in rels):
                    q = (m[2], rels)
                    return Result(ABSTAIN, query=q, answer=self.g.read(q))
            return Result(ABSTAIN)
        if line == OPEN or line.startswith(OPEN + " ") or line == "Begin quotation":
            if d.frame != REAL:
                return d.block()
            d.frame = QUOTE if line == "Begin quotation" else SUPPOSE
            d.clear_focus()
            return Result(ABSTAIN)
        if line == BACK or line.startswith(BACK + ":") or line == "End quotation":
            if d.frame != (QUOTE if line == "End quotation" else SUPPOSE):
                return d.block()
            d.frame = REAL
            line = line.partition(":")[2].strip()
            if not line:
                return Result(ABSTAIN)
            if line.startswith((OPEN, "Begin quotation", BACK, "End quotation")):
                return d.block()
        if d.frame != REAL:
            return Result(ABSTAIN)
        if neutral(line):
            return Result(ABSTAIN)
        edit = ordinal_edit(line)
        if edit:
            return self.resolve(edit)
        focus = self.g.rows[d.focus] if self.use_discourse and d.focus is not None else None
        if line in ("Actually, scratch that", "That was only a rumor"):
            return self.commit(RETRACT, focus) if focus else Result(ABSTAIN)
        m = re.fullmatch(rf"Actually, make that {N}", line)
        if m and focus:
            return self.commit(WRITE, (*focus[:2], m[1]), topic=d.topic)
        m = re.fullmatch(rf"She later became {N}'s {R}", line)
        if m and focus and d.topic:
            return self.commit(WRITE, (m[1], m[2], focus[2]), topic=True)
        # The topical role is licensed by a single explicit subject. Two
        # different consecutive foci suppress the reduced pronoun form.
        correction = line.startswith("Actually, ")
        edge, topic = fact(line.removeprefix("Actually, "))
        if edge:
            sole = topic and (not focus or focus[2] == edge[2] or correction)
            return self.commit(WRITE, edge, count=not correction, topic=sole)
        d.clear_focus()
        m = re.fullmatch(rf"{N} no longer serves as {R} for {N}", line)
        if m:
            return self.commit(RETRACT, m.group(3, 2, 1))
        m = re.fullmatch(r"The appointment whereby (.+) has been rescinded", line)
        if m:
            old, _ = fact(m[1])
            if old:
                return self.commit(RETRACT, old)
        m = re.fullmatch(rf"{N} is not {N}'s {R}", line)
        if m:
            return Result(REJECT, m.group(2, 3, 1))
        m = re.fullmatch(
            r'(?:It is untrue that |Consider the conjecture that )(.+)|The witness merely recited "(.+)"',
            line,
        )
        if m:
            candidate, _ = fact(m[1] or m[2])
            if candidate:
                return Result(REJECT, candidate)
        # Unknown material might hide a mention. Do not shift rank two.
        if d.ordinal in (ZERO, ONE) and not re.fullmatch(
            rf"One of those clients has {N} as mentor", line
        ):
            d.ordinal = DEAD
        return Result(ABSTAIN)


def stream(reader, source):
    """Lazy. Never ask the source for the next byte before yielding a result."""
    for byte in source:
        out = reader.step(byte)
        if out is not None:
            yield out


if __name__ == "__main__":
    data = (b[0] for b in iter(lambda: sys.stdin.buffer.read(1), b""))
    for result in stream(Reader(), data):
        print(json.dumps(result._asdict(), sort_keys=True))
