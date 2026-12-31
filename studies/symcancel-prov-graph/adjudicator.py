"""Symmetry-cancellation operators for provenance-graph adjudication.

Two bias-cancellation operators reduce frozen-model log probabilities to
action scores over exact rationals. The cyclic operator (C3) averages three
letter-permutation rows after per-row centering, canceling any additive
letter-position bias. The pairwise operator (K4) contrasts two entries across
presentation order and label swap, canceling fixed letter and position
effects. A graph replay engine resolves multi-hop queries over an append-only
edge stream. No neural backend is imported here.
"""
import hashlib
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

WRITE, RETRACT, IGNORE = ACTIONS = ("BINDING_WRITE", "BINDING_RETRACT", "NONBINDING")
NONE = "NONE"
C3 = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
K4 = ((0, 0), (0, 1), (1, 0), (1, 1))
LETTERS = "ABC"

PROMPTS = {
    "iso": """<|im_start|>system
Classify the entry. Context may mark its status. Reply with one letter.<|im_end|>
<|im_start|>user
Context: {prev}
Entry: {text}
{options}<|im_end|>
<|im_start|>assistant
""",
    "options": ["Fact, appointment or correction", "Revocation, cancellation or removal",
                "Nonbinding draft, denial, speculation, fiction, hearsay or unverified quote"],
    "pair": """<|im_start|>system
Which entry establishes the official current appointment? Use each entry's own context. Ignore unapproved drafts, fiction and unverified claims. Reply with its letter.<|im_end|>
<|im_start|>user
{first}
{second}<|im_end|>
<|im_start|>assistant
""",
    "evidence": "{letter}. Context: {prev}\nEntry: {text}",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def pin(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def rational_rows(rows, n, k):
    need(len(rows) == n and all(len(v) == k for v in rows), "orbit dimensions")
    need(all(isinstance(x, (int, Fraction)) or (isinstance(x, float) and math.isfinite(x))
             for v in rows for x in v), "invalid score")
    return [tuple(map(Fraction, row)) for row in rows]


def cyclic(rows, fixed=False):
    """Rows are full-vocabulary log probabilities indexed by letter.

    The centered score for action c averages (row[m[c]] - row_mean) over the
    cyclic letter mappings m. Any additive constant per row drops out on
    centering. Any additive letter bias cancels because each action visits
    every letter exactly once across the three mappings.
    """
    maps = C3[:1] if fixed else C3
    a = rational_rows(rows, len(maps), 3)
    result = [Fraction(0)] * 3
    for m, row in zip(maps, a, strict=True):
        mean = sum(row) / 3
        for c in range(3):
            result[c] += (row[m[c]] - mean) / len(maps)
    return tuple(result)


def classify(scores):
    need(len(scores) == 3, "action arity")
    return ACTIONS[max(range(3), key=scores.__getitem__)]


def antisym(rows):
    """K4 rows in (order, label) order. Positive favors the first input edge.

    The signed sum cancels fixed letter differences (sign flips with the
    label bit) and fixed position differences (sign flips with the order
    bit). Swapping the two input edges negates the result.
    """
    a = rational_rows(rows, 4, 2)
    delta = Fraction(0)
    for (order, label), (left, right) in zip(K4, a, strict=True):
        sign = -1 if order ^ label else 1
        delta += sign * (left - right) / 4
    return delta


class Edge(NamedTuple):
    x: str
    r: int
    y: str
    t: int
    text: str
    prev: str


class Graph:
    """Freeze the append-only stream after indexing."""
    __slots__ = ("edges", "xr", "x", "y", "prior_proposals")

    def __init__(self, events, prior_proposals=()):
        self.prior_proposals = frozenset(prior_proposals)
        self.edges = tuple(events)
        xr, by_x, by_y = defaultdict(list), defaultdict(list), defaultdict(list)
        last = 0
        for e in self.edges:
            need(e.x and e.y and e.t >= last and e.t > 0, "append order")
            xr[e.x, e.r].append(e)
            by_x[e.x].append(e)
            by_y[e.y].append(e)
            last = e.t
        self.xr, self.x, self.y = (MappingProxyType({k: tuple(v) for k, v in d.items()})
                                   for d in (xr, by_x, by_y))

    def find(self, x, r, stop=None):
        return tuple(e for e in self.xr.get((x, r), ()) if stop is None or e.t <= stop)


def scramble(g):
    """Rotate all entity names and textual mentions, keeping the query fixed."""
    names = sorted(set(g.x) | set(g.y), key=lambda w: hashlib.sha256(("70/" + w).encode()).digest())
    alias = dict(zip(names, names[1:] + names[:1], strict=True))

    def sub(s):
        return re.sub("[A-Za-z]+", lambda m: alias.get(m[0], m[0]), s)
    return Graph((Edge(alias[e.x], e.r, alias[e.y], e.t, sub(e.text), sub(e.prev))
                 for e in g.edges), g.prior_proposals)


def candidates(g, query, stop=None):
    """Breadth-first traversal following the relation sequence."""
    x, route = query
    frontier, found = {x}, {}
    for r in route:
        hop = [e for a in sorted(frontier) for e in g.find(a, r, stop)]
        found.update((e, None) for e in hop)
        frontier = {e.y for e in hop}
    need(len(found) <= 24, "BFS overflow")
    return tuple(sorted(found, key=lambda e: (e.t, e)))


def choose(a, b, delta):
    if delta == 0:
        return min(a, b)
    return a if delta > 0 else b


def replay(events, actions, tiebreak=None, targeted=False):
    """Resolve one key. Later writes replace the holder; retractions clear it."""
    current = NONE
    ordered = sorted(events, key=lambda e: (e.t, e))
    need(len({(e.x, e.r) for e in ordered}) <= 1, "mixed keys")
    for _, block in itertools.groupby(ordered, key=lambda e: e.t):
        group = list(block)
        writes = [e for e in group if actions[e] == WRITE]
        need(all(actions[e] in ACTIONS for e in group), "unknown action")
        if writes:
            if len(writes) == 2 and tiebreak is not None:
                winner = choose(*writes, tiebreak(*writes))
            else:
                winner = writes[0]
            current = winner.y
        for e in group:
            if actions[e] == RETRACT and (not targeted or e.y == current):
                current = NONE
    return current


def resolve(g, query, actions, stop=None, tiebreak=None):
    """Follow the relation chain, resolving each hop in token order."""
    x, route = query
    if not x or not route:
        return NONE
    for r in route:
        x = replay(g.find(x, r, stop), actions, tiebreak)
        if x == NONE:
            break
    return x


def evidence(g, e):
    """A previous proposal is a separate observation, never part of an isolated prompt."""
    return dict(prev="-" if e.t in g.prior_proposals or not e.prev else e.prev, text=e.text)


def iso_prompts(g, e, fixed=False):
    for mapping in (C3[:1] if fixed else C3):
        options = "\n".join(f"{letter}. {PROMPTS['options'][mapping.index(i)]}"
                            for i, letter in enumerate(LETTERS))
        yield PROMPTS["iso"].format(options=options, **evidence(g, e))


def pair_prompts(g, a, b):
    need((a.x, a.r) == (b.x, b.r) and a != b, "unrelated pair")
    for order, label in K4:
        rows = [PROMPTS["evidence"].format(letter=LETTERS[i ^ label], **evidence(g, (a, b)[i ^ order]))
                for i in range(2)]
        yield PROMPTS["pair"].format(first=rows[0], second=rows[1])
