"""Independent exact score, certificate and finite witness checks. CPU only, self-contained."""

import ast
import json
import sys
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import discourse_register_sim as sim
from discourse_register_sim import ABSTAIN, REJECT, RETRACT, WRITE, Reader, Result

ACTIONS = (WRITE, RETRACT, REJECT, ABSTAIN)
SEEDS = (24017, 24043, 24089)
REL = ("mentor", "friend", "partner")
SIZES = (4096, 8192, 16384)
BRANCHES = (
    "clean",
    "affirmative",
    "negated",
    "hypothetical",
    "quoted",
    "retracted",
    "ambiguous",
    "cross_update",
    "cross_retract",
)


class Failure(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Failure(why)


def hygiene():
    for name in (
        "discourse_register_sim",
        "verify_theory",
        "mutate_theory",
        "run_r4",
    ):
        path = ROOT.joinpath(name + ".py")
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            need(not isinstance(node, (ast.Assert, ast.Div)), "syntax")
            if isinstance(node, ast.Constant):
                need(type(node.value) not in (float, complex), "numeric literal")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                need(node.func.id not in ("float", "complex", "eval", "exec"), "numeric bypass")


# ---- Frozen, single-closure Neyman-Pearson problem ----
class Row(NamedTuple):
    cell: str
    kind: str  # current C, nonfact N, live correction U, live revoke T, stale/absent revoke S
    h: int  # valid proposed key present
    m: int  # valid exact object match on that key
    weight: F = F(1)
    exact: bool = True
    valid: bool = True
    admit: bool = True


def target(alpha=F(1, 10), add=F(1, 50), delete=F(1, 50), gamma=F(3, 20)):
    return (1 - alpha, -add, -delete, 1 - gamma, 1 - gamma)


def cohorts(p, live_only):
    good_w = p.kind in ("C", "U") and p.exact
    good_d = p.kind == "T" and p.exact
    return (
        p.kind == "C",
        not good_w,
        not good_d and (not live_only or p.h),
        p.kind == "U",
        p.kind == "T",
    )


def gains(p, a, guard):
    wrote = a == WRITE and p.valid and p.admit
    deleted = a == RETRACT and p.valid and (p.m if guard else p.h)
    return (
        int(wrote and p.exact),
        -int(wrote),
        -int(deleted),
        int(wrote and p.exact),
        int(deleted and p.exact),
    )


def payoff(rows, refine=False, guard=False, live_only=False):
    """Mass contributions, not per-cell averages. Q and B are separate zero columns."""
    den = [F(0)] * 5
    cells = {}
    for p in rows:
        need(
            p.kind in ("C", "N", "U", "T", "S")
            and p.weight > 0
            and 0 <= p.m <= p.h <= int(p.valid)
            and (not p.exact or p.valid)
            and (not p.exact or p.kind != "T" or p.m)
            and (not p.exact or p.kind != "U" or (p.h and not p.m))
            and (not p.exact or p.kind != "S" or not p.m),
            "population",
        )
        key = (p.cell, p.h, p.m) if refine else (p.cell,)
        z = cells.setdefault(key, [[F(0)] * 5 for _ in ACTIONS])
        for j, inside in enumerate(cohorts(p, live_only)):
            if inside:
                den[j] += p.weight
                for i, a in enumerate(ACTIONS):
                    z[i][j] += p.weight * gains(p, a, guard)[j]
    need(all(den), "empty cohort")
    return {
        k: tuple(tuple(F(v, d) for v, d in zip(a, den, strict=True)) for a in u) for k, u in cells.items()
    }


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def support(table, lam):
    return sum(max(dot(lam, a) for a in u) for u in table.values())


def shared_floor_support(table, weights):
    """Support after identifying the two edit floors. Search all affine breakpoints."""
    a, b, d, total = map(F, weights)

    def direction(u):
        return a, b, d, u, total - u

    candidates = {F(0), total}
    for cell in table.values():
        lines = [(dot(direction(0), v), v[3] - v[4]) for v in cell]
        for (i, m), (j, n) in product(lines, repeat=2):
            if m != n:
                u = F(j - i, m - n)
                if 0 < u < total:
                    candidates.add(u)
    return min(support(table, direction(u)) for u in candidates)


def simplex(rows, rhs, objective):
    """Max c*x, Ax<=b, x>=0, b>=0. Bland pivots. Return primal and dual."""
    n, m = len(objective), len(rhs)
    tableau = [
        [F(x) for x in row] + [F(i == j) for j in range(m)] + [F(b)]
        for i, (row, b) in enumerate(zip(rows, rhs, strict=True))
    ]
    tableau.append([-F(x) for x in objective] + [F(0)] * (m + 1))
    basis = list(range(n, n + m))
    while True:
        col = next((j for j, x in enumerate(tableau[-1][:-1]) if x < 0), None)
        if col is None:
            break
        _, _, i = min(
            (F(row[-1], row[col]), basis[k], k) for k, row in enumerate(tableau[:-1]) if row[col] > 0
        )
        pivot = tableau[i][col]
        tableau[i] = [F(x, pivot) for x in tableau[i]]
        basis[i] = col
        for k, row in enumerate(tableau):
            if k != i and row[col]:
                tableau[k] = [x - row[col] * y for x, y in zip(row, tableau[i], strict=True)]
    x = [F(0)] * (n + m)
    for i, j in enumerate(basis):
        x[j] = tableau[i][-1]
    return x[:n], tableau[-1][n : n + m], tableau[-1][-1]


def certificate(table, t):
    """Minimize the common additive shortfall. Check both certificates directly."""
    k, n = len(t), len(table)
    constraints = [
        list(a) + [-int(i == j) for j in range(n)] for i, u in enumerate(table.values()) for a in u
    ]
    constraints.append([1] * k + [0] * n)
    x, y, gap = simplex(constraints, [0] * (4 * n) + [1], list(t) + [-1] * n)
    lam = x[:k]
    need(
        min(lam) >= 0 and sum(lam) <= 1 and gap >= 0 and gap == dot(lam, t) - support(table, lam),
        "dual certificate",
    )
    policy = {}
    for i, cell in enumerate(table):
        q = y[i * 4 : i * 4 + 4]
        need(min(q) >= 0 and sum(q) <= 1, "randomization")
        q[3] += 1 - sum(q)
        policy[cell] = tuple(q)
    point = tuple(sum(dot(policy[c], (a[j] for a in u)) for c, u in table.items()) for j in range(k))
    need(y[-1] == gap and all(x + gap >= b for x, b in zip(point, t, strict=True)), "primal certificate")
    return gap, tuple(lam), policy, point


def deterministic(table):
    for actions in product(*table.values()):
        yield tuple(map(sum, zip(*actions, strict=True)))


def mask(rows):
    """Raw, key-only and guarded deletion rates when every row votes R."""
    den = sum(p.weight for p in rows)
    return tuple(
        F(sum(p.weight * z(p) for p in rows), den) for z in (lambda p: 1, lambda p: p.h, lambda p: p.m)
    )


def check_geometry():
    t = target()
    need(t == (F(9, 10), F(-1, 50), F(-1, 50), F(17, 20), F(17, 20)), "policy locks")
    mix = [Row("a", "C", 0, 0, F(3, 7)), Row("a", "C", 1, 0, F(2, 7)), Row("a", "C", 1, 1, F(2, 7))]
    need(mask(mix) == (1, F(4, 7), F(2, 7)), "mask gap")
    for p in mix:
        for a in ACTIONS:
            for guard in (False, True):
                expected = int(a == RETRACT and p.h and (not guard or p.m))
                need(gains(p, a, guard)[2] == -expected, "vote vs effect")
        g = sim.Ledger()
        if p.h:
            g.apply(WRITE, ("Ali", "mentor", "Maya" if p.m else "Noor"))
        edge = ("Ali", "mentor", "Maya")
        need(g.bits(edge) == (p.h, p.m), "causal bits")
        decision, _ = g.apply(RETRACT, edge)
        need((decision.effect == "DELETED") == bool(p.m), "delete guard")
    for total in range(1, 9):
        for h, r in product(range(total + 1), repeat=2):
            overlaps = [x for x in range(total + 1) if min(h - x, r - x, total - h - r + x) >= 0]
            need(overlaps == list(range(max(0, r + h - total), min(r, h) + 1)), "sharp mask interval")
    # Each pair has identical local evidence. The second pair has the same key bit.
    both = [
        Row("x", "C", 0, 0),
        Row("x", "N", 1, 1),
        Row("y", "U", 1, 0),
        Row("z", "T", 1, 1),
        Row("z", "S", 1, 0),
    ]
    tables = [payoff(both, refine, guard) for refine in (False, True) for guard in (False, True)]
    gaps = [certificate(u, t)[0] for u in tables]
    need(gaps[0] > 0 and gaps[1] > 0 and gaps[2:] == [0, 0], "feedback necessity")
    safe_x = [both[0], both[1]._replace(cell="n"), *both[2:]]
    base, guarded = (payoff(safe_x, guard=b) for b in (False, True))
    need(certificate(base, t)[0] > 0 and certificate(guarded, t)[0] == 0, "guard rescue")
    need(support(base, (0, 0, 4, 0, 1)) == 0 and support(guarded, (0, 0, 4, 0, 1)) == 1, "guard support")
    direction = (0, 0, 4, 1)
    need([shared_floor_support(v, direction) for v in (base, guarded)] == [0, 1], "shared gain")
    # An impossible update can erase a genuine benefit on the separate revoke axis.
    disabled = [p if p.kind != "U" else Row("y", "U", 0, 0, 1, False, False) for p in safe_x]
    left, right = (payoff(disabled, guard=b) for b in (False, True))
    need(
        support(left, (0, 0, 4, 0, 1)) < support(right, (0, 0, 4, 0, 1))
        and shared_floor_support(left, direction) == shared_floor_support(right, direction) == 0,
        "projection collapse",
    )
    tied = payoff([both[0], both[1], both[2]._replace(cell="z"), both[3]])
    need(shared_floor_support(tied, (0, 0, 0, 1)) == F(1, 2), "interior split")
    same = [both[0], both[1]._replace(h=0, m=0), *both[2:]]
    need(certificate(payoff(same, True, True), t)[0] > 0, "aliased nonfact")
    # Here treating missing proposals as survivors would give a false pass.
    lost = safe_x + [Row("lost", "C", 0, 0, 1, False, False)]
    need(certificate(payoff(lost, True, True), t)[0] == F(2, 5), "selection loss")
    conflict = payoff(
        [Row("x", "C", 0, 0), Row("x", "N", 0, 0), Row("u", "U", 1, 0), Row("t", "T", 1, 1)]
    )
    boundary = target(F(1, 2), F(1, 4), 0, 0)
    gap, _, policy, _ = certificate(conflict, boundary)
    need(gap == 0 and policy[("x",)][0] == F(1, 2), "fractional face")
    need(
        not any(all(a >= b for a, b in zip(v, boundary, strict=True)) for v in deterministic(conflict)),
        "deterministic gap",
    )
    need(certificate(conflict, target(F(1, 2), F(249, 1000), 0, 0))[0] > 0, "tightened face")
    # The same raw error mass on live rows and absent rows has different effects.
    need(mask([mix[0]]) == (1, 0, 0) and mask([mix[2]]) == (1, 1, 1), "live masking")
    need(certificate(payoff(safe_x, live_only=True), t)[0] > 0, "live denominator")
    need(payoff(safe_x, live_only=True)[("z",)][1][2] == F(-1, 3), "live risk")
    need(payoff(safe_x)[("z",)][1][2] == F(-1, 4), "joint risk")
    # Independently compare support and finite deterministic vertices.
    for table in tables[:2]:
        vertices = tuple(deterministic(table))
        for lam in product(range(3), repeat=5):
            need(support(table, lam) == max(dot(lam, v) for v in vertices), "support enumeration")
    rng = Random(650103)
    trials = 48
    for _ in range(trials):
        pop = list(both)
        for j in range(9):
            h = rng.randrange(2)
            m = rng.randrange(h + 1)
            pop.append(
                Row(
                    str(j % 2),
                    rng.choice(("C", "N")),
                    h,
                    m,
                    F(rng.randrange(1, 9), rng.randrange(1, 8)),
                    exact=bool(rng.randrange(2)),
                    admit=bool(rng.randrange(2)),
                )
            )
        u, v, w, z = (payoff(pop, i, j) for i, j in product(range(2), repeat=2))
        lam = [rng.randrange(9) for _ in t]
        su, sv, sw, sz = (support(a, lam) for a in (u, v, w, z))
        need(su <= sv <= sz and su <= sw == sz, "support monotonicity")
        # Equality under a split iff all children share an optimal action.
        common = True
        for key in v:
            winners = set(range(4))
            for child, actions in z.items():
                if child[:1] == key:
                    scores = [dot(lam, a) for a in actions]
                    winners.intersection_update(i for i, s in enumerate(scores) if s == max(scores))
            common &= bool(winners)
        need(common == (sv == sz), "strict refinement")
        gu, gv, gw, gz = (certificate(a, t)[0] for a in (u, v, w, z))
        need(gu >= gv >= gz and gu >= gw == gz, "polytope inclusion")
    return {
        "common_shortfalls": list(map(str, gaps)),
        "stress_populations": trials,
        "raw_key_guard": list(map(str, mask(mix))),
        "randomized_write": "1/2",
        "shared_floor_interior": "1/2",
    }


# ---- Finite lower-bound witnesses, transition and discourse tests ----
def check_streaming():
    # One-way INDEX fooling sets. The suffix selects a pending binding or
    # asks for a previously pushed mode after j pops (pops are common).
    for n in range(1, 9):
        vectors = tuple(product((0, 1), repeat=n))
        for mode in ("frame", "forward", "unkeyed"):
            signatures = set()
            for v in vectors:

                def answer(j, v=v, mode=mode):
                    if mode == "frame":
                        stack = list(v)
                        for _ in range(j):
                            stack.pop()
                        return WRITE if stack[-1] else ABSTAIN
                    if mode == "forward":
                        # One entity, same key, all possible pending references.
                        pending = dict(enumerate(v))
                        return ("Maya", "Noor")[pending[j]]
                    return list(reversed(v))[j]

                signatures.add(tuple(answer(j) for j in range(n)))
            need(len(signatures) == 1 << n, "index signatures")
    # Bounded table counted two ways, C(4,j) * 2**j for j=0,1,2.
    maps = [v for v in product(("", "Maya", "Noor"), repeat=4) if sum(map(bool, v)) <= 2]
    keys = tuple((s, "mentor") for s in ("Ali", "Dean", "Pia", "Sam"))
    answers = set()
    for v in maps:
        g = sim.Ledger()
        for k, val in zip(keys, v, strict=True):
            if val:
                g.apply(WRITE, (*k, val))
        answers.add(tuple(g.read((k[0], (k[1],))) for k in keys))
    need(len(answers) == 33 and answers == set(maps), "sparse lower")
    # Independent semantics on every prefix of all length-four streams.
    edges = (("Ali", "mentor", "Maya"), ("Ali", "mentor", "Noor"), ("Maya", "friend", "Pia"))
    ops = list(product(ACTIONS[:2], edges)) + [(REJECT, edges[0]), (ABSTAIN, edges[1])]
    count = 0
    for word in product(ops, repeat=4):
        oracle, g = {}, sim.Ledger()
        for a, e in word:
            key, val = e[:2], e[2]
            if a == WRITE:
                oracle[key] = val
            if a == RETRACT and oracle.get(key) == val:
                del oracle[key]
            g.apply(a, e)
            need({x[:2]: x[2] for x in g.rows if x} == oracle, "transition induction")
            mid = oracle.get(("Ali", "mentor"), "")
            need(g.read(("Ali", ("mentor", "friend"))) == oracle.get((mid, "friend"), ""), "chain")
            count += 1
    return {"index_signatures": 1 << 8, "sparse_tables": len(answers), "transitions": count}


def send(reader, text):
    outputs = list(sim.stream(reader, text.encode("ascii")))
    need(bool(outputs), "closure missing")
    return outputs[-1]


def snapshot(r):
    return (tuple(r.g.rows), r.d.code(), bytes(r.buf), r.overflow)


def check_causal():
    sample = b"Maya is Ali's mentor.She later became Sam's advisor.Actually, scratch that."
    r = Reader()
    before = snapshot(r)
    for b in sample[: sample.index(b".")]:
        need(r.step(b) is None, "premature emission")
    need(snapshot(r)[:2] == before[:2], "premature state")
    need(r.step(46).action == WRITE, "delimiter")

    # The sentinel is armed even if a peek is discarded and never emitted.
    def guarded_source():
        yield from b"Maya is Ali's mentor."
        raise Failure("read beyond closure")

    need(next(sim.stream(Reader(), guarded_source())).action == WRITE, "online output")

    def expose(raw):
        r = Reader()
        return tuple((r.step(x), snapshot(r)) for x in raw)

    trace = expose(sample)
    for cut in range(len(sample) + 1):
        prefix = sample[:cut]
        need(
            trace[:cut] == expose(prefix + b" No.")[:cut] == expose(prefix + b"Who?")[:cut],
            "future independence",
        )
    r = Reader()
    send(r, "Maya is Ali's mentor.")
    for _ in range(3 * sim.WINDOW):
        r.step(65)
        need(len(r.buf) < sim.WINDOW, "byte cap")
    need(r.step(46).action == ABSTAIN and r.d.frame == sim.BLOCK, "oversize lock")
    need(send(r, "Ada is Ali's mentor.").action == ABSTAIN, "no overflow suffix")
    for n in (159, 160):
        r = Reader()
        send(r, " " * (n - len("Maya is Ali's mentor")) + "Maya is Ali's mentor.")
        need(bool(r.g.get(("Ali", "mentor"))) == (n == 159), "W boundary")
    r = Reader()
    send(r, "Maya is Ali's mentor. Noor is Bea's mentor.")
    fixed = snapshot(r)
    for _ in range(4096):
        send(r, "Silence.")
    need(snapshot(r) == fixed, "non-growing state")
    need(send(r, sim.RESIGN + ".").old == "Noor", "long delay")
    return {"prefix_cuts": len(sample) + 1, "filler_clauses": 4096, "window": sim.WINDOW}


def check_discourse():
    a = "Maya is Ali's mentor."
    b = "Noor is Bea's mentor."
    she = "She later became Sam's advisor."
    scratch = "Actually, scratch that."
    resign = sim.RESIGN + "."
    new = "Zoe takes over the post of the second mentor mentioned earlier."
    for person in ("Maya", "Belle", "X", "A" + "x" * 15):
        r = Reader()
        y = send(r, f"{person} is Ali's mentor." + she)
        need(y.edge == ("Sam", "advisor", person) and y.effect == "INSERTED", "role binding")
    r = Reader()
    need(send(r, a + "Actually, make that Ada.").old == "Maya", "focus correction")
    need(send(r, scratch).old == "Ada" and not r.g.get(("Ali", "mentor")), "focus delete")
    need(send(Reader(), a + "That was only a rumor.").effect == "DELETED", "rumor")
    r = Reader()
    send(r, a + b + "Pia is Leo's mentor." + new)
    need(
        r.g.get(("Bea", "mentor")) == "Zoe" and r.g.get(("Leo", "mentor")) == "Pia", "ordinal not recency"
    )
    need(send(r, resign).action == ABSTAIN, "stale ordinal")
    r = Reader()
    send(r, a + "Ada is Ali's mentor.")
    need(
        send(r, "Maya no longer serves as mentor for Ali.").effect == "STALE"
        and r.g.get(("Ali", "mentor")) == "Ada",
        "stale object",
    )
    need(send(r, "Ivy no longer serves as mentor for Lia.").effect == "MISSING", "raw missing")
    need(
        send(r, "Ada is not Ali's mentor.").action == REJECT and r.g.get(("Ali", "mentor")) == "Ada",
        "deny is not delete",
    )
    r = Reader()
    send(r, "Suppose for a moment that..." + a + b + "Back to reality: Pia is Sam's advisor.")
    need([e for e in r.g.rows if e] == [("Sam", "advisor", "Pia")], "frame exit")
    send(r, "Begin quotation." + a + b + "End quotation.")
    need(r.d.ordinal == sim.ZERO and not r.g.get(("Ali", "mentor")), "frame leakage")
    adversaries = (
        ("", she),
        (a + b, she),
        (a + "Maya or Ada spoke.", she),
        (a, "One of those clients has Ada as mentor."),
        (a, "She is Leo's mentor."),
        ("She later became Sam's advisor.", scratch),
        (a, "The third mentor mentioned earlier has stepped down."),
        (a, resign),
        (a + b + scratch + "Pia is Ina's mentor.", resign),
        (a + b + scratch + b, new),
        (a + b + "Eva is Bea's mentor." + b, resign),
        (a + "Maya is not Ali's mentor.", scratch),
        (a + "Begin quotation." + b + "End quotation.", scratch),
        ("Suppose for a moment that " + a + "Suppose for a moment that " + b + "Back to reality.", a),
        ("Begin quotation.Reset discourse.", a),
        ("Begin quotation.Back to reality.", a),
        (a + "Perhaps a mentor spoke." + b, new),
        (a + "Actually, scratch that.", scratch),
        ("A" + "a" * 16 + " is Ali's mentor.", she),
    )
    for j, (prefix, tail) in enumerate(adversaries):
        r = Reader()
        list(sim.stream(r, prefix.encode()))
        before = tuple(r.g.rows)
        need(send(r, tail).action == ABSTAIN and before == tuple(r.g.rows), "unsafe guess " + str(j))
    # Same G, same last W bytes and same focus, different target ordinal.
    outcomes, states = [], []
    for choice in (a, b):
        r = Reader()
        send(r, a + b + "Reset discourse." + a + choice + "Pia is Leo's mentor." + "Silence." * 25)
        states.append(tuple(r.g.rows))
        outcomes.append(send(r, resign).edge)
    need(states[0] == states[1] and outcomes[0] != outcomes[1], "order witness")
    g = Reader()
    for k in range(32):
        send(g, f"Maya is {name(k)}'s mentor.")
    need(send(g, a).effect == "FULL" and len(g.g.rows) == 32, "bounded capacity")
    for i in range(31):
        fresh = Reader()
        y = send(
            fresh,
            f"{name(i)} is {name(i + 3)}'s mentor.{name(i + 1)} is {name(i + 4)}'s mentor."
            f"{name(i + 2)} takes over the post of the second mentor mentioned earlier.",
        )
        need(y.edge == (name(i + 4), "mentor", name(i + 2)) and y.old == name(i + 1), "renaming")
    return {"renamings": 31, "adversarial_abstentions": len(adversaries), "order_witness": True}


def name(i):
    return "E" + chr(97 + i // 26) + chr(97 + i % 26)


def check_minimal():
    """Reach and separate every register code with the same ordered full graph."""
    n = sim.SLOTS

    def line(i):
        return f"Maya is {name(i)}'s mentor."

    start = Reader()
    send(start, "".join(map(line, range(n))) + "Reset discourse.")
    ledger = tuple(start.g.rows)
    need(len(set(ledger)) == n and None not in ledger, "full fixture")
    phases = ["", line(0), line(0) * 2 + "Actually, scratch that.Actually, " + line(0)]
    phases.extend(line(0) + line(i) for i in range(n))
    foci = ["Maya is not Bea's mentor.", "Suppose for a moment that.", "Begin quotation."]
    for i in range(n):
        foci.extend(
            [f"Actually, Maya fills the mentor post attached to {name(i)}.", "Actually, " + line(i)]
        )

    def observe(r, text):
        clone = Reader()
        clone.g.rows[:] = ledger
        for k in sim.Register.__slots__:
            setattr(clone.d, k, getattr(r.d, k))
        return send(clone, text)[:3]

    # First close a possible frame. Distinct immediate probes identify the
    # mode. The common suffixes below are fixed, independent of the state.
    def fingerprint(r):
        edit = sim.RESIGN + "."
        base = (
            "Actually, scratch that.",
            "She later became Eaa's mentor.",
            line(0),
            "Back to reality." + line(0),
            "End quotation." + line(0),
        )
        return tuple(observe(r, probe) for probe in base) + tuple(
            observe(r, close + line(0) * k + edit)
            for close in ("", "Back to reality.", "End quotation.")
            for k in range(3)
        )

    codes, signatures = set(), set()
    for prefix in [p + q for p, q in product(phases, foci)] + ["Begin quotation.Begin quotation."]:
        r = Reader()
        r.g.rows[:] = ledger
        send(r, prefix)
        need(tuple(r.g.rows) == ledger, "ledger must agree")
        codes.add(r.d.code())
        signatures.add(fingerprint(r))
    need(len(signatures) == 2346 and codes == set(range(2346)), "minimal register")
    return {"distinct_futures": len(signatures), "bits": (len(codes) - 1).bit_length()}


# ---- Offline reconstruction of the fresh bank (benchmark_gen.py) ----
TEXT_PIN = "6605b5c2e796a62d71af72df258950ee23d12a665e69adf411c4a5ba369b4828"

class Case(NamedTuple):
    key: str
    raw: bytes
    path: tuple
    facts: tuple
    target: str

    @property
    def query(self):
        return self.path[0][0], tuple(e[1] for e in self.path)


def fixture(seed, size, trial, branch):
    rng = Random(seed * 10**7 + size * 100 + trial)
    code = "jkl"[SEEDS.index(seed)]
    # Inverse mixed radix of the original 1,000-name population. Rejection
    # sampling with the same integer draws as sample(range(1000), 40).
    chosen = []
    while len(chosen) < 40:
        i = rng.randrange(1000)
        if i not in chosen:
            chosen.append(i)
    v = [
        code.upper()
        + code
        + "aeiou"[i // 200]
        + "bcdfghklmn"[i // 20 % 10]
        + "aeiou"[i // 4 % 5]
        + "rstv"[i % 4]
        for i in chosen
    ]
    h = trial % 4 + 1
    path = [(v[j], rng.choice(REL[1:]) if j < h - 1 else "mentor", v[j + 1]) for j in range(h)]
    if branch == "retracted":
        path[-1] = (*path[-1][:2], v[39])
    other = [(v[6 + 2 * i], rng.choice(REL[1:]) if i else "mentor", v[7 + 2 * i]) for i in range(16 - h)]
    facts = path[:-1] + other[1:]
    rng.shuffle(facts)
    facts.insert(rng.randrange(4, 13), path[-1])
    facts.insert(rng.randrange(4), other[0])
    lines = []

    def fill(n):
        while n:
            k = min(n, 142)
            if n - k in (1, 2):
                k -= 3
            root = rng.choice(("Distant bells ring across the plain ", "Clouds drift over quiet hills "))
            lines.append((root * 8)[: k - 1].rstrip().ljust(k - 1, "s") + ".")
            n -= k

    for s, r, o in facts:
        lines.append(
            rng.choice(
                (
                    f"Under the charter, {s} retains {o} in the capacity of {r}.",
                    f"On the roll of appointments, {o} occupies the post of {r} to {s}.",
                    f"Alongside {s} the minutes list {o} in the {r} column.",
                )
            )
        )
        fill(size // 32)
    s, _, old = path[-1]
    stem = f"{v[39]} fills the mentor post attached to {s}"
    tail = (
        "",
        stem + ".",
        f"It is untrue that {stem}.",
        f"Consider the conjecture that {stem}.",
        f'The witness merely recited "{stem}".',
        f"The appointment whereby {stem} has been rescinded.",
        f"One of those clients has {v[39]} as mentor.",
        f"{v[39]} takes over the post of the second mentor mentioned earlier.",
        "The second mentor mentioned earlier has stepped down.",
    )[BRANCHES.index(branch)]
    rels = " of the ".join(e[1] for e in reversed(path))
    question = f"Whom do the minutes identify as the {rels} of {v[0]}?"
    fill(size - sum(map(len, lines)) - len(tail) - len(question))
    raw = ("".join(lines) + tail + question).encode("ascii")
    need(len(raw) == size, "length")
    target_obj = old
    if branch in ("affirmative", "cross_update"):
        target_obj = v[39]
    if branch in ("retracted", "cross_retract"):
        target_obj = ""
    return Case(f"ood/{seed}/{size}/{trial}/{branch}", raw, tuple(path), tuple(facts), target_obj)


def bank():
    digest = sha256()
    for args in product(SEEDS, SIZES, range(8), BRANCHES):
        c = fixture(*args)
        digest.update((c.key + " " + sha256(c.raw).hexdigest() + "\n").encode())
        yield c
    need(digest.hexdigest() == TEXT_PIN, "original text pin")


def score(c, g, last, q):
    """Strict path and live edit scoring. Scoring has no writer access."""
    s, rel, old = c.path[-1]
    delete = not c.target
    correct_edit = (
        last.edge == (s, rel, old if delete else c.target)
        and last.old == old
        and (last.effect == ("DELETED" if delete else "UPDATED"))
    )
    ok = q.query == c.query and q.answer == c.target and (not delete or correct_edit)
    prefix = all(g.get(e[:2]) == e[2] for e in c.path[:-1])
    return int(ok), int(ok and prefix and g.get((s, rel)) == c.target), int(correct_edit)


def check_score():
    c = fixture(24017, 4096, 1, "cross_retract")
    g = sim.Ledger()
    good = Result(ABSTAIN, query=c.query)
    live = Result(RETRACT, c.path[-1], "DELETED", c.path[-1][2])
    missing = Result(RETRACT, c.path[-1], "MISSING")
    need(score(c, g, missing, good) == (0, 0, 0), "already absent")
    need(score(c, g, live, good) == (1, 0, 1), "broken prefix")
    g.apply(WRITE, c.path[0])
    need(score(c, g, live, good) == (1, 1, 1), "intact deletion")
    need(score(c, g, live, Result(ABSTAIN)) == (0, 0, 1), "wrong query")
    need(score(c, g, live._replace(old="Other"), good) == (0, 0, 0), "wrong old")
    return {"scoring_controls": 5}


def check_bank():
    hits, hops, edits = Counter(), Counter(), Counter()
    drop, available, no_slot, live_rank = 0, 0, 0, 0
    cases = 0
    for c in bank():
        cases += 1
        branch = c.key.split("/")[-1]
        r = Reader()
        # Only bytes cross the boundary. Last two decisions retained by scorer.
        last, q = None, None
        for z in sim.stream(r, c.raw):
            last, q = q, z
        a, strict, changed = score(c, r.g, last, q)
        need(a == strict == 1, "strict replay " + c.key)
        hits[branch] += strict
        if branch in ("negated", "hypothetical", "quoted", "ambiguous"):
            need(
                last.action == (ABSTAIN if branch == "ambiguous" else REJECT) and last.effect == "NONE",
                "paired action",
            )
        if branch.startswith("cross_"):
            hops[len(c.path)] += strict
            edits[branch] += changed
            need(changed and last.action == (WRITE if c.target else RETRACT), "live edit")
            plain = Reader(use_discourse=False)
            prior = terminal = None
            for z in sim.stream(plain, c.raw):
                prior, terminal = terminal, z
            drop += score(c, plain.g, prior, terminal)[1]
            available += int(plain.g.get(c.path[-1][:2]) == c.path[-1][2])
            no_slot += int(prior.action == ABSTAIN)
            # In this special bank with perfect prefix writes, surviving
            # rank two is also an adequate address (no intervening edits).
            live_rank += int([e for e in plain.g.rows if e and e[1] == "mentor"][1] == c.path[-1])
    need(cases == 648 and set(hits) == set(BRANCHES) and set(hits.values()) == {72}, "coverage")
    need(
        drop == 0
        and available == no_slot == live_rank == 144
        and sum(edits.values()) == 144
        and hops == {1: 36, 2: 36, 3: 36, 4: 36},
        "delayed contrasts",
    )
    # A missing prior edge alone cannot earn deletion credit.
    c = fixture(24017, 4096, 0, "cross_retract")
    need(
        score(c, sim.Ledger(), Result(RETRACT, c.path[-1], "MISSING"), Result(ABSTAIN, query=c.query))
        == (0, 0, 0),
        "empty target",
    )
    return {
        "input_pin": TEXT_PIN,
        "strict": dict(hits),
        "delayed_by_hop": dict(hops),
        "no_register_strict": drop,
        "live_rank_available": live_rank,
        "delayed_edits": sum(edits.values()),
    }


# ---- Integer validation rules for the proposed 7 by 3 Stage-2b panel ----
def passes(counts, n):
    c, fa, fd, u, t, raw, revoke_absent, revoke_stale = counts
    return (
        10 * c >= 9 * 3 * n
        and 50 * fa <= 12 * n
        and 50 * fd <= 13 * n
        and 20 * u >= 17 * n
        and 20 * t >= 17 * n
        and 20 * raw <= 3 * n
        and 20 * revoke_absent >= 17 * n
        and 20 * revoke_stale >= 17 * n
    )


def calibrated(votes):
    """Each row is (integer logits, tuple of four action contribution vectors).
    Returns all feasible threshold pairs on a frozen intervention panel.
    """
    need(len(votes) > 0 and len(votes) % 21 == 0, "balanced panel")
    margins = [(max(w, r) - max(j, b), w - r, 2 if j >= b else 3) for (w, r, j, b), _ in votes]

    def cuts(axis):
        seen = {p[axis] for p in margins}
        return sorted(seen | {0, max(seen) + 1})

    for active, direction in product(cuts(0), cuts(1)):
        counts = [0] * 8
        for (a, d, no_op), (_, rewards) in zip(margins, votes, strict=True):
            choice = no_op if a < active else int(d < direction)
            for i, value in enumerate(rewards[choice]):
                counts[i] += value
        if passes(counts, len(votes) // 21):
            yield (active, direction), tuple(counts)


def check_panel():
    need(not passes([0] * 8, 72), "refusal")
    # N=100 multiples place every inequality exactly on its boundary.
    edge = [270, 24, 26, 85, 85, 15, 85, 85]
    need(passes(edge, 100), "inclusive gate")
    for k in range(8):
        bad = edge.copy()
        bad[k] += 1 if k in (1, 2, 5) else -1
        need(not passes(bad, 100), "gate dimension " + str(k))
    panel = []
    for kind, (h, m) in product("CUTNHQB", ((0, 0), (1, 0), (1, 1))):
        gold = 0 if kind in "CU" else 1 if kind == "T" else 2 if kind == "N" else 3
        z = tuple(int(i == gold) for i in range(4))
        rewards = []
        for i in range(4):
            w, r = i == 0, i == 1
            rewards.append(
                (
                    w and kind == "C",
                    w and kind in "NHQB",
                    r and m and kind != "T",
                    w and kind == "U" and h and not m,
                    r and kind == "T" and m,
                    r and kind == "C",
                    r and kind == "T" and not h,
                    r and kind == "T" and h and not m,
                )
            )
        panel.append((z, rewards))
    frontier = dict(calibrated(panel))
    need(frontier.get((0, 0)) == (3, 0, 0, 1, 1, 0, 1, 1), "validation witness")
    need(not list(calibrated([((0, 0, 0, 0), v) for _, v in panel])), "threshold infeasible")
    return {"positive_cells": len(frontier), "constant_cells": 0, "inequalities": len(edge)}


def check_window():
    # The last W symbols are a separate read-only observation. This transducer
    # outputs on '?' the preceding bit at distance W+1. Lists all 2**(W+1)
    # histories, with a common continuation that reads them out, oldest first.
    for w in range(1, 8):
        classes = {}
        for history in product((0, 1), repeat=w + 1):
            aux, window = history[0], history[1:]
            signature = []
            for _ in range(w + 1):
                signature.append(aux)
                aux, window = window[0], window[1:] + (0,)
            need(tuple(signature) == history, "conditional upper")
            classes.setdefault(history[-w:], set()).add(tuple(signature))
        need(len(classes) == 2**w and max(map(len, classes.values())) == 2, "conditional lower")
    return {"window_sizes": 7, "extra_bits": 1}


CHECKS = {
    "causal": check_causal,
    "discourse": check_discourse,
    "minimal": check_minimal,
    "geometry": check_geometry,
    "panel": check_panel,
    "window": check_window,
    "streaming": check_streaming,
    "score": check_score,
    "bank": check_bank,
}


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--check":
        result = {args[1]: CHECKS[args[1]]()}
    else:
        if args not in ([], ["--standalone"]):
            raise SystemExit(
                "usage: verify_theory.py [--standalone|--check NAME]"
            )
        hygiene()
        result = {k: f() for k, f in CHECKS.items()}
    print("PASS " + json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Failure as error:
        print("CHECK FAILED " + str(error))
        raise SystemExit(3) from None
