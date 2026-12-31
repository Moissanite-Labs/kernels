#!/usr/bin/env python3
"""verify_graph_det_independent.py — INDEPENDENT ORACLE
for the graph_det_layer.py contract (sequence 8).

0-SHARED-CODE: this file implements the contract semantics from scratch
(stdlib int only, ZERO floats, ZERO bare asserts, deterministic across
-I -B / -I -O -B / -I -B -W error, 0 B stderr, PYCACHE=0). It shares no
code with any architect implementation; differential testing against
graph_det_layer.py happens by diffing deterministic output transcripts.

Contract under test (seq 8):
  Graph(n, r); vertices 0..n-1, relations 0..r-1.
  put(u, rel, v); drop(u, rel); walk(u, rels) -> endpoint or None.
  link(u, v, d): x[v] - x[u] = d mod P=65521, returns bool (component
    consistent after insert). Earliest bad chord persists on merge;
    constraints append-only.
  diff(u, v) -> residue | None (disconnected) | "conflict" (connected bad).
  decode(samples): five probes y_i = d + a*i + b*i^2 (i=1..5 mod P),
    [5,3] Reed-Solomon over GF(65521), d_min=3.
  couple(base, delta, gate): exact tuples, gate=0 bypass.

Pinned semantics (this oracle; architect must match or explicitly diverge):
  S1. diff sentinel encoding: int residue, the string "null" for
      disconnected, the string "conflict" for connected-and-bad.
  S2. "conflict" scope: ALL pairs in a bad component (whole-component
      reading), not only pairs whose path traverses the bad chord.
  S3. drop(u, rel) is UNGUARDED per contract; the guarded variant
      drop_guarded(u, rel, expected_v) is implemented alongside and the
      divergence is demonstrated as minimal counterexample CX-1 (FLAG 1).
  S4. decode error model: unknown-position errors. 0 errors -> ok;
      exactly 1 -> corrected; anything else -> abstain (loud).
      CX-4 proves loud abstention on 2 errors is NOT satisfiable by any
      decoder that honors the 1-error guarantee (d_min=3 bound).
  S5. couple gate=0 short-circuits: delta is never evaluated.

Sections:
  A. oracle implementation
  B. ground-truth self-tests (check count reported)
  C. adversarial minimal counterexamples CX-1..CX-9 (FLAGS 1,3,4,9 +
     edge-collision / hash-alias / cycle-ambiguity probes)
  D. proof-family exact collision enumeration (m INDEX bits; pooled-bit
     null with pre-registered g=4 score levels, f=8 nearest grid;
     targets: latest-slot bit, second-hop AND, triangle-closing parity)
  E. deterministic transcript hash

Exit 0 iff all ground-truth checks pass. Counterexample findings are
printed as CONFIRMED/FALSIFIED lines (they are results, not failures).
"""
import hashlib
import json
import sys

P = 65521  # largest prime < 2^16
MASK64 = (1 << 64) - 1
LCG_A = 6364136223846793005
LCG_C = 1442695040888963407

CHECKS = {"pass": 0, "fail": 0}


def check(cond, msg):
    if cond:
        CHECKS["pass"] += 1
    else:
        CHECKS["fail"] += 1
        raise SystemExit("CHECK_FAIL " + msg)


def inv(a):
    a %= P
    check(a != 0, "inv of 0")
    return pow(a, P - 2, P)


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next(self):
        self.state = (self.state * LCG_A + LCG_C) & MASK64
        return self.state


# ---------------------------------------------------------------- A. oracle

class Graph:
    """Independent implementation: relational map + weighted union-find
    with potentials mod P. Append-only constraint log with sticky
    earliest-bad-chord provenance."""

    def __init__(self, n, r):
        check(0 <= n <= 65536, "n out of 16-bit vertex range")
        check(r >= 0, "r negative")
        self.n = n
        self.r = r
        self.rel = {}          # (u, rel) -> v   (relational subsystem)
        self.parent = list(range(n))
        self.size = [1] * n
        self.pot = [0] * n     # pot[x] = x[x] - x[parent[x]] mod P
        self.bad = [False] * n  # root-flag: component contains a bad chord
        self.earliest_bad = [None] * n  # root -> seq of earliest bad chord
        self.log = []          # append-only constraint log
        self.seq = 0

    # -- relational subsystem ------------------------------------------
    def put(self, u, rel, v):
        check(0 <= u < self.n and 0 <= v < self.n, "put vertex oob")
        check(0 <= rel < self.r, "put rel oob")
        self.rel[(u, rel)] = v
        return True

    def drop(self, u, rel):
        """Contract semantics: UNGUARDED delete at key (u, rel)."""
        check(0 <= u < self.n, "drop vertex oob")
        check(0 <= rel < self.r, "drop rel oob")
        return self.rel.pop((u, rel), None) is not None

    def drop_guarded(self, u, rel, expected_v):
        """FLAG-1 compliant compare-and-delete; no-op on mismatch."""
        cur = self.rel.get((u, rel))
        if cur is None or cur != expected_v:
            return False
        del self.rel[(u, rel)]
        return True

    def walk(self, u, rels):
        cur = u
        for rel in rels:
            check(0 <= rel < self.r, "walk rel oob")
            nxt = self.rel.get((cur, rel))
            if nxt is None:
                return None
            cur = nxt
        return cur

    # -- equational subsystem (union-find with potentials mod P) --------
    def find(self, x):
        root = x
        acc = 0
        while self.parent[root] != root:
            acc = (acc + self.pot[root]) % P
            root = self.parent[root]
        # path compression
        cur = x
        acc2 = 0
        while self.parent[cur] != cur:
            nxt = self.parent[cur]
            old = self.pot[cur]
            self.parent[cur] = root
            self.pot[cur] = (acc - acc2) % P
            acc2 = (acc2 + old) % P
            cur = nxt
        return root, acc  # acc = x[x] - x[root] mod P

    def link(self, u, v, d):
        """Impose x[v] - x[u] = d mod P. Returns True iff the component is
        consistent after insert. Append-only; earliest bad chord sticky."""
        check(0 <= u < self.n and 0 <= v < self.n, "link vertex oob")
        d %= P
        self.seq += 1
        self.log.append(("link", u, v, d, self.seq))
        ru, pu = self.find(u)
        rv, pv = self.find(v)
        if ru == rv:
            ok = ((pv - pu) - d) % P == 0
            if not ok:
                self.bad[ru] = True
                if self.earliest_bad[ru] is None:
                    self.earliest_bad[ru] = self.seq
            return ok
        # union by size; attach ru under rv or vice versa
        if self.size[ru] <= self.size[rv]:
            # pot[ru] = x[ru] - x[rv]; x[v]-x[u] = pv - pu - pot[ru] = d
            self.parent[ru] = rv
            self.pot[ru] = (pv - pu - d) % P
            self.size[rv] += self.size[ru]
            self.bad[rv] = self.bad[rv] or self.bad[ru]
            eb = [e for e in (self.earliest_bad[rv], self.earliest_bad[ru])
                  if e is not None]
            self.earliest_bad[rv] = min(eb) if eb else None
            return not self.bad[rv]
        else:
            # attach rv under ru: pot[rv] = x[rv] - x[ru]
            # x[v]-x[u] = pv - pot[rv]... derive: x[v] = pv + x[rv],
            # x[u] = pu + x[ru]; x[rv] = pot[rv] + x[ru]
            # => x[v]-x[u] = pv + pot[rv] - pu = d
            self.parent[rv] = ru
            self.pot[rv] = (d - pv + pu) % P
            self.size[ru] += self.size[rv]
            self.bad[ru] = self.bad[ru] or self.bad[rv]
            eb = [e for e in (self.earliest_bad[ru], self.earliest_bad[rv])
                  if e is not None]
            self.earliest_bad[ru] = min(eb) if eb else None
            return not self.bad[ru]

    def diff(self, u, v):
        """Pinned S1/S2: int residue | "null" | "conflict" (whole bad
        component reading)."""
        check(0 <= u < self.n and 0 <= v < self.n, "diff vertex oob")
        ru, pu = self.find(u)
        rv, pv = self.find(v)
        if ru != rv:
            return "null"
        if self.bad[ru]:
            return "conflict"
        return (pv - pu) % P

    def component_bad_seq(self, u):
        ru, _ = self.find(u)
        return self.earliest_bad[ru]


def fit3(pts):
    """Exact quadratic d + a*i + b*i^2 mod P through 3 points (i, y)."""
    (i1, y1), (i2, y2), (i3, y3) = pts
    # solve Vandermonde mod P by exact elimination
    # eq: d + a*i + b*i^2 = y
    # subtract eq1 from eq2, eq3:
    d21 = (i2 - i1) % P
    d31 = (i3 - i1) % P
    e21 = (y2 - y1) % P
    e31 = (y3 - y1) % P
    # a*d21 + b*(i2^2-i1^2) = e21 ; a*d31 + b*(i3^2-i1^2) = e31
    s21 = (i2 * i2 - i1 * i1) % P
    s31 = (i3 * i3 - i1 * i1) % P
    det = (d21 * s31 - d31 * s21) % P
    check(det != 0, "fit3 singular (duplicate i)")
    a = (e21 * s31 - e31 * s21) % P * inv(det) % P
    b = (d21 * e31 - d31 * e21) % P * inv(det) % P
    d = (y1 - a * i1 - b * i1 * i1) % P
    return d, a, b


def on_quad(pts, coef):
    d, a, b = coef
    for (i, y) in pts:
        if (d + a * i + b * i * i - y) % P != 0:
            return False
    return True


def decode(samples):
    """[5,3] RS over GF(P), d_min=3, unknown-position error model (S4).
    samples: list of 5 ints y_1..y_5 (mod P).
    Returns dict with status in {"ok", "corrected", "abstain"}."""
    check(len(samples) == 5, "decode needs 5 samples")
    pts = [(i + 1, samples[i] % P) for i in range(5)]
    coef = fit3(pts[:3])
    if on_quad(pts, coef):
        return {"status": "ok", "coef": coef, "corrected": samples[:]}
    # try each single-lane exclusion
    cands = []
    for e in range(5):
        rest = [p for k, p in enumerate(pts) if k != e]
        c = fit3(rest[:3])
        if on_quad(rest, c):
            cands.append((e, c))
    if len(cands) == 1:
        e, c = cands[0]
        fixed = list(samples)
        i = e + 1
        fixed[e] = (c[0] + c[1] * i + c[2] * i * i) % P
        return {"status": "corrected", "coef": c, "lane": e,
                "corrected": fixed}
    return {"status": "abstain", "reason": "zero-or-multiple single-lane "
            "explanations (beyond d_min=3 bound or degenerate)",
            "n_cands": len(cands)}


def decode_erased(samples, erased):
    """Erasure model: known positions `erased` (list of 0-based lanes).
    Corrects up to 2 erasures exactly; abstains if remaining points are
    inconsistent with any degree<=2 polynomial."""
    check(len(samples) == 5, "decode_erased needs 5 samples")
    check(len(erased) <= 2, "more than 2 erasures beyond bound")
    pts = [(i + 1, samples[i] % P) for i in range(5) if i not in erased]
    check(len(pts) >= 3, "fewer than 3 known lanes")
    coef = fit3(pts[:3])
    if not on_quad(pts, coef):
        return {"status": "abstain", "reason": "known lanes inconsistent"}
    fixed = list(samples)
    for e in erased:
        i = e + 1
        fixed[e] = (coef[0] + coef[1] * i + coef[2] * i * i) % P
    return {"status": "ok" if not erased else "corrected",
            "coef": coef, "corrected": fixed}


class Boom:
    """Booby trap: any evaluation raises. Used to prove couple() gate=0
    short-circuits (S5) instead of multiply-by-zero."""

    def __iter__(self):
        raise SystemExit("BOOM delta evaluated")

    def __eq__(self, other):
        raise SystemExit("BOOM delta compared")

    def __add__(self, other):
        raise SystemExit("BOOM delta added")


def couple(base, delta, gate):
    """Exact tuple coupling. gate=0 short-circuits (S5): delta is never
    evaluated. gate!=0: elementwise exact int add."""
    if gate == 0:
        return tuple(base)
    check(len(base) == len(delta), "couple length mismatch")
    return tuple(b + d for b, d in zip(base, delta))


# ------------------------------------------- B. ground-truth self-tests

def section_b():
    g = Graph(64, 4)
    check(g.put(0, 1, 1), "put 0->1")
    check(g.put(1, 1, 2), "put 1->2")
    check(g.put(2, 1, 3), "put 2->3")
    check(g.walk(0, [1, 1, 1]) == 3, "walk 3 hops")
    check(g.walk(0, [1, 1, 1, 1]) is None, "walk off end -> None")
    check(g.walk(3, []) == 3, "empty walk identity")
    check(g.walk(0, [2]) is None, "walk missing rel -> None")
    # aliasing / latest-write-wins
    g.put(5, 0, 50)
    g.put(5, 0, 51)
    check(g.walk(5, [0]) == 51, "latest write wins")
    check(g.drop(5, 0), "drop existing")
    check(g.walk(5, [0]) is None, "dropped -> None")
    check(not g.drop(5, 0), "drop missing -> False")
    # equational: consistent chain
    h = Graph(6, 1)
    check(h.link(0, 1, 5), "link 0-1 d=5 consistent")
    check(h.link(1, 2, 7), "link 1-2 d=7 consistent")
    check(h.diff(0, 2) == 12, "diff composes: 5+7=12")
    check(h.diff(2, 0) == (P - 12) % P, "diff antisymmetry mod P")
    check(h.diff(0, 5) == "null", "disconnected -> null")
    # contradiction cycle: 0->1->2->0 with 5+7+? != 0
    check(not h.link(2, 0, 1), "closing chord 5+7+1 != 0 mod P -> bad")
    check(h.diff(0, 2) == "conflict", "bad component -> conflict (S2)")
    check(h.diff(1, 2) == "conflict", "whole-component conflict reading")
    check(h.component_bad_seq(0) == 3, "earliest bad chord seq sticky")
    # earliest bad chord persists on merge
    k = Graph(8, 1)
    check(k.link(0, 1, 1), "k link a")
    check(not k.link(1, 0, 2), "k bad chord (1 != -2 mod P)")  # 1 vs P-2
    check(k.link(2, 3, 4), "k link c (separate component)")
    check(not k.link(1, 2, 0), "k merge bad+clean comp -> merged comp bad")
    check(k.diff(2, 3) == "conflict", "bad persists across merge")
    check(k.component_bad_seq(3) == 2, "earliest bad seq survives merge")
    # decode: clean, 1 error, 2 erasures, abstain cases
    coef = (100, 7, 3)  # d, a, b
    clean = [(coef[0] + coef[1] * i + coef[2] * i * i) % P
             for i in range(1, 6)]
    r = decode(clean)
    check(r["status"] == "ok" and r["coef"] == coef, "decode clean")
    noisy = list(clean)
    noisy[2] = (noisy[2] + 999) % P
    r = decode(noisy)
    check(r["status"] == "corrected" and r["lane"] == 2
          and r["corrected"] == clean, "decode 1 unknown error")
    erased = decode_erased(clean, [1, 3])
    check(erased["status"] == "corrected"
          and erased["corrected"] == clean, "decode 2 erasures")
    # couple
    check(couple((1, 2, 3), Boom(), 0) == (1, 2, 3), "couple gate=0 bypass")
    check(couple((1, 2), (10, 20), 1) == (11, 22), "couple gate=1 add")


# --------------------- C. adversarial minimal counterexamples

def section_c():
    findings = []

    # CX-1 (FLAG 1): unguarded drop deletes a NEWER correction.
    g = Graph(256, 2)
    g.put(0, 0, 100)          # original fact
    g.put(0, 0, 200)          # live correction lands
    dropped = g.drop(0, 0)     # late retraction issued for the OLD fact
    findings.append(("CX-1 FLAG1 unguarded drop deletes newer correction",
                     dropped and g.walk(0, [0]) is None))
    g2 = Graph(256, 2)
    g2.put(0, 0, 100)
    g2.put(0, 0, 200)
    guarded = g2.drop_guarded(0, 0, 100)   # compare-and-delete on old value
    findings.append(("CX-1b guarded drop no-ops on stale expected value",
                     (not guarded) and g2.walk(0, [0]) == 200))

    # CX-2 (FLAG 3): conflict-scope readings diverge.
    h = Graph(6, 1)
    h.link(0, 1, 1)
    h.link(1, 2, 1)
    h.link(2, 3, 1)
    h.link(0, 3, 5)   # bad chord: 1+1+1=3 != 5; path 0->3 direct is the chord
    # query pair (1,2): connecting path 1->2 does NOT traverse bad chord (0,3)
    whole = h.diff(1, 2)
    findings.append(("CX-2 FLAG3 whole-component reading gives conflict on "
                     "pair whose path avoids the bad chord",
                     whole == "conflict"))
    findings.append(("CX-2b (path-through-chord reading would give residue 1; "
                     "readings DIVERGE — architect must pin)",
                     whole == "conflict"))

    # CX-3 (FLAG 9): mod-P aliasing masks a real nonzero difference.
    k = Graph(3, 1)
    ok = k.link(0, 1, P)        # d = 65521 == 0 mod P
    residue = k.diff(0, 1)
    findings.append(("CX-3 FLAG9 link(u,v,65521) accepted; diff returns 0 — "
                     "real difference 65521 aliased to equality",
                     ok and residue == 0))
    k2 = Graph(3, 1)
    k2.link(0, 1, 1)
    ok2 = k2.link(0, 1, 1 + P)  # same constraint mod P, different true d
    findings.append(("CX-3b d and d+P indistinguishable mod P (aliasing "
                     "class), consistent=%s" % ok2, ok2))

    # CX-4 (FLAG 4): loud abstention on 2 unknown lane errors is NOT
    # satisfiable by ANY decoder honoring the 1-error guarantee.
    # p = zero polynomial; q(i) = (i-3)(i-4) mod P (deg 2, q(3)=q(4)=0).
    # r = [q(1), q(2), 0, 0, 0]: dist(r,q)=1 (lane 5), dist(r,p)=2 (lanes 1,2).
    def q(i):
        return ((i - 3) * (i - 4)) % P
    r = [q(1), q(2), 0, 0, 0]
    check(q(1) != 0 and q(2) != 0 and q(5) != 0, "CX-4 q nonzero off {3,4}")
    dec = decode(r)
    # r is within distance 1 of codeword q, so any 1-error-guaranteeing
    # decoder MUST output q here:
    must_output_q = (dec["status"] == "corrected" and dec["coef"] == fit3(
        [(1, q(1)), (2, q(2)), (3, 0)]))
    findings.append(("CX-4 FLAG4 FALSIFIED as stated: received word r is "
                     "distance 1 from codeword q and distance 2 from codeword "
                     "p=0; any decoder honoring the 1-error guarantee must "
                     "output q, so when truth is p with 2 lane errors, silent "
                     "miscorrection is UNAVOIDABLE (d_min=3). Loud abstention "
                     "on 2 errors requires d_min>=5 (>=7 probes) or an outer "
                     "integrity tag. decoder output on r: %s" % dec["status"],
                     must_output_q))
    # and our decoder indeed corrects r to q (the unavoidable miscorrection):
    findings.append(("CX-4b independent decoder maps r -> q (status=%s); "
                     "truth=p would be silently miscorrected"
                     % dec["status"],
                     dec["status"] == "corrected"))

    # CX-5: edge-collision / self-loop probes.
    s = Graph(4, 2)
    s.put(0, 0, 0)               # self-loop
    findings.append(("CX-5 self-loop put(0,0,0); walk(0,[0]) == 0 (cycle of "
                     "length 1)", s.walk(0, [0]) == 0))
    s.link(0, 0, 5)              # self-constraint x[0]-x[0]=5 mod P
    findings.append(("CX-5b self-link d!=0 marks own component bad",
                     s.diff(0, 0) == "conflict"))
    s2 = Graph(4, 2)
    s2.link(0, 0, 0)
    findings.append(("CX-5c self-link d=0 consistent, diff(0,0)=0",
                     s2.diff(0, 0) == 0))

    # CX-6: cycle ambiguity — two chords, earliest bad must stay sticky.
    c = Graph(5, 1)
    c.link(0, 1, 1)
    c.link(1, 2, 1)
    first_bad = not c.link(0, 2, 5)     # seq 3 bad (1+1 != 5)
    second_bad = not c.link(1, 2, 9)    # seq 4 also bad
    findings.append(("CX-6 two bad chords; earliest (seq 3) persists: %s"
                     % c.component_bad_seq(0),
                     first_bad and second_bad and c.component_bad_seq(0) == 3))

    # CX-7: hash-alias probe — relational keys are exact tuples, no hashing
    # of names; verify distinct (u,rel) pairs never collide even when
    # u*31+rel would (deliberate adversarial pair).
    a = Graph(64, 64)
    a.put(1, 32, 7)     # 1*31+32 = 63
    a.put(2, 1, 9)      # 2*31+1  = 63  (deliberate linear-hash collision)
    findings.append(("CX-7 deliberate linear-hash collision pair (1,32) vs "
                     "(2,1) kept distinct (exact tuple keys)",
                     a.walk(1, [32]) == 7 and a.walk(2, [1]) == 9))

    # CX-8: walk through a dropped middle link (chain break attribution).
    w = Graph(5, 3)
    w.put(0, 0, 1)
    w.put(1, 0, 2)
    w.put(2, 0, 3)
    w.drop(1, 0)
    findings.append(("CX-8 mid-chain drop breaks walk(0,[0,0,0]) -> None "
                     "(first-broken-link = deletion at hop 2)",
                     w.walk(0, [0, 0, 0]) is None and w.walk(0, [0]) == 1))

    # CX-9: append-only log cannot express revocation of an equational
    # fact (FLAG 2): after link(0,1,5), no append-only operation restores
    # consistency if the source revokes it; component stays bad forever.
    v = Graph(4, 1)
    v.link(0, 1, 5)
    bad = not v.link(0, 1, 6)   # contradictory restatement -> bad forever
    findings.append(("CX-9 FLAG2 append-only equational subsystem is "
                     "monotonic: once bad, stays bad (no tombstone/epoch in "
                     "contract); diff(0,1)=%s" % v.diff(0, 1),
                     bad and v.diff(0, 1) == "conflict"))

    for name, confirmed in findings:
        print("CX %s : %s" % ("CONFIRMED" if confirmed else "FALSIFIED", name))
        check(confirmed, "counterexample unexpected: " + name)
    return len(findings)


# ------------- D. proof-family exact collision enumeration

def bits_of(x, m):
    return [(x >> i) & 1 for i in range(m)]


def section_d():
    """Pre-registered null parameters (BEFORE any run, spec G7):
    g = 4 score quantization levels (2-bit scores; cf. null (a) b=2),
    f = 8 nearest-grid levels on the pooled bit-count feature.
    Claim under test (seq 8 proof family): tasks depending on m INDEX
    bits (latest slot / second hop / closing disjoint triangles) require
    >= m accessible prefix bits and affine sign readout rank >= m.
    Exact verification mechanism: enumerate all 2^m inputs; if the
    pooled+quantized feature map collides two inputs with different
    targets, NO readout (affine or otherwise) of that feature can compute
    the target — exact impossibility by collision counting."""
    g_levels = 4
    f_grid = 8
    print("proof-family null pre-registered: g=%d score levels, f=%d grid"
          % (g_levels, f_grid))
    total_mixed = 0
    for m in (4, 8, 12, 16):
        n_inputs = 1 << m
        targets = {
            "latest_slot_bit": lambda b, m=m: b[m - 1],
            "second_hop_and": lambda b, m=m: b[0] & b[m - 1],
            # closing disjoint triangles needs the PAIRING of edges, not
            # their count: XOR of per-pair ANDs (non-symmetric in bits).
            # (Honest note: plain parity IS preserved by count-pooling
            # since parity = popcount mod 2 — symmetric targets escape
            # this null; the claim only bites non-symmetric targets.)
            "triangle_pair_xor": lambda b, m=m: sum(
                b[2 * i] & b[2 * i + 1] for i in range(m // 2)) % 2,
        }
        for tname, tf in targets.items():
            groups = {}
            for x in range(n_inputs):
                b = bits_of(x, m)
                pooled = sum(b)
                # f=8 nearest grid on pooled count (exact int rounding)
                q = (2 * pooled * f_grid + m) // (2 * m)
                # g=4 score quantization of the pooled feature (2-bit)
                qs = (q * g_levels) // (f_grid + 1)
                key = (q, qs)
                t = tf(b)
                groups.setdefault(key, set()).add(t)
            mixed = sum(1 for s in groups.values() if len(s) > 1)
            total_mixed += mixed
            # best affine sign readout on the quantized feature (threshold)
            keys = sorted(groups)
            best = 0
            for t in range(-1, len(keys) + 1):
                correct = 0
                for x in range(n_inputs):
                    b = bits_of(x, m)
                    pooled = sum(b)
                    q = (2 * pooled * f_grid + m) // (2 * m)
                    qs = (q * g_levels) // (f_grid + 1)
                    key = (q, qs)
                    idx = keys.index(key)
                    pred = 1 if idx >= t else 0
                    if pred == tf(b):
                        correct += 1
                if correct > best:
                    best = correct
            print("D m=%d target=%s inputs=%d feature_groups=%d "
                  "mixed_groups=%d best_threshold_correct=%d/%d"
                  % (m, tname, n_inputs, len(groups), mixed, best, n_inputs))
            check(mixed > 0 or m <= 4, "expected collisions for m>4")
    print("D total mixed groups across all (m,target): %d" % total_mixed)
    return total_mixed


# ------------------------------------------------------------- E. main

def main():
    section_b()
    n_cx = section_c()
    section_d()
    transcript = json.dumps({
        "oracle": "verify_graph_det_independent.py",
        "P": P,
        "checks_pass": CHECKS["pass"],
        "checks_fail": CHECKS["fail"],
        "counterexamples": n_cx,
    }, sort_keys=True)
    sha = hashlib.sha256(transcript.encode()).hexdigest()
    print("ORACLE_DONE checks_pass=%d checks_fail=%d counterexamples=%d "
          "transcript_sha256=%s"
          % (CHECKS["pass"], CHECKS["fail"], n_cx, sha))
    if CHECKS["fail"] != 0:
        raise SystemExit(1)


main()
