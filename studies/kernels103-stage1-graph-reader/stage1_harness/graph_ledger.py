"""Single-valued keys. A retraction removes a key as in #102, even if o differs."""
from dataclasses import dataclass
from typing import NamedTuple

SLOTS = 32
OPS = ("WRITE", "REJECT", "RETRACT", "ABSTAIN")
Edge = tuple[str, int, str]


class Event(NamedTuple):
    op: str
    s: str = ""
    r: int = -1
    o: str = ""
    confidence: int = 0

    @property
    def triple(self):
        return self.s, self.r, self.o

    def valid(self):
        return all(w.isascii() and w.isalpha() and len(w) <= 16 for w in (self.s, self.o)) and self.r in range(3)


class Read(NamedTuple):
    answer: str
    first_broken: int  # one-based, or zero if complete


@dataclass(frozen=True)
class Change:
    effect: str
    old: str = ""
    evicted: Edge | None = None


class Ledger:
    def __init__(self):
        # Insertion order is the recency order. No growing clock or history.
        self.rows = {}

    def snapshot(self):
        return tuple((s, r, v[0]) for (s, r), v in self.rows.items())

    def get(self, s, r):
        return self.rows.get((s, r), ("", 0))[0]

    def apply(self, e):
        if e.op not in OPS or type(e.confidence) is not int or not 0 <= e.confidence < 2**32:
            raise ValueError("event")
        if e.op in ("REJECT", "ABSTAIN"):
            return Change(e.op)
        if not e.valid():
            return Change("INVALID")
        k = e.s, e.r
        old = self.get(*k)
        if e.op == "RETRACT":
            if not old:
                return Change("MISSING")
            del self.rows[k]
            return Change("DELETED", old)
        victim = None
        if old:
            del self.rows[k]
        elif len(self.rows) == SLOTS:
            low = min(self.rows, key=lambda key: self.rows[key][1])
            if e.confidence < self.rows[low][1]:
                return Change("LOW")
            victim = (*low, self.rows.pop(low)[0])
        self.rows[k] = e.o, e.confidence
        return Change("UPDATED" if old else "INSERTED", old, victim)

    def read(self, s, relations, expected=None):
        """Diagnose the first wrong value even if the wrong path rejoins later."""
        if not 1 <= len(relations) <= 4 or any(r not in range(3) for r in relations):
            raise ValueError("path")
        if expected is not None and len(expected) != len(relations):
            raise ValueError("path labels")
        first = 0
        for j, r in enumerate(relations, 1):
            value = self.get(s, r)
            if not value:
                return Read("", first or j)
            if expected is not None and expected[j-1] != (s, r, value):
                first = first or j
            s = value
        return Read(s, first)
