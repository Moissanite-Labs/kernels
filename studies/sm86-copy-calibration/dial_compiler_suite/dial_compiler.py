#!/usr/bin/env python3
"""Step 1: certifying copy-schedule compiler, barrier placer and issue-time linearizer (pure Python, exact integers).

Machine: N tiles are copied through B one-tile buffers. A read issued at t delivers at t+a. A write issued at t frees its buffer
at t+b. Ports are pipelined: a port count limits how many transfers may be ISSUED in one cycle. Reads and writes use separate
ports, or one shared pool. This is a model; no hardware is timed here.

  dial_compiler.py plan --tiles 16 --buffers 4 --read-lat 4 --write-lat 1 --read-ports 1 --write-ports 1 [--ir] [--cert FILE]
  dial_compiler.py check FILE        verify a certificate file (exit 1 if it is rejected)
  dial_compiler.py selftest
"""
import argparse, json, math, os, sys
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite_common import FREE, LCG, Checks, SpecError, cdiv, need, refuses

READ, WRITE = 0, 1


# ---------------------------------------------------------------------- machine and closed forms
@dataclass(frozen=True)
class Machine:
    n: int
    buffers: int
    read_lat: int = 1
    write_lat: int = 1
    read_ports: int = FREE
    write_ports: int = FREE
    shared_ports: int = FREE

    def __post_init__(self):
        for k, v in self.__dict__.items():
            need(isinstance(v, int) and not isinstance(v, bool) and v >= 1, f"{k} must be an int >= 1, got {v!r}")

    @property
    def hold(self):
        return self.read_lat + self.write_lat

    @property
    def shared(self):
        return self.shared_ports < FREE


def earliest_read(i, B, hold, P):
    """X_i, the earliest start of read i on separate ports, in O(1). Equals max_j [j*hold + floor((i-jB)/P)]."""
    return i // P if B >= P * hold else hold * (i // B) + i % B // P


def t_retimed(n, B, a, b, P):
    """Optimal makespan with P separate read ports and P separate write ports."""
    return earliest_read(n - 1, B, a + b, P) + a + b


def t_simple(n, B, a, b):
    """Simple order (read i, write i), free ports."""
    return max(n * a + b, cdiv(n, B) * (a + b) + (n - 1) % B * a)


def t_batched(n, B, a, b):
    """Batches of B reads then B writes, free ports."""
    return cdiv(n, B) * (a + b)


def saturating_buffers(a, b, P):
    """Separate ports: B = P(a+b) reaches the port ceiling. One fewer is slower on long runs."""
    return P * (a + b)


def saturating_buffers_shared(a, b, P):
    """One pool of P ports for both directions: half the separate-port count, plus one buffer in the 2-adic exception."""
    v2 = lambda x: (x & -x).bit_length()
    h = a + b
    return cdiv(P * h, 2) + (P % 2 == 1 and h % 2 == 0 and v2(a) != v2(b))


def batch_cap(P, L):
    """Largest useful batch with latency L: P*L, not P."""
    return P * L


def doubling_rule(n, B, a, b):
    """Free ports. True: doubling B in simple order strictly beats batching at B. Sufficient, not necessary."""
    return n > B and Fr(2 * B) <= 1 + Fr(b, a)


def double_or_reorder(n, B, a, b):
    """The exact decision for free ports, from the closed forms."""
    d, r = t_simple(n, 2 * B, a, b), t_batched(n, B, a, b)
    return "DOUBLE" if d < r else "REORDER" if r < d else "TIE"


def lower_bound(m):
    """(bound, witness). Any schedule on m needs at least `bound` cycles; the witness lets a checker recompute it in O(1)."""
    out = []
    for side in ("read_ports", "write_ports"):
        P = min(getattr(m, side), m.shared_ports)
        j = 0 if m.buffers >= P * m.hold else (m.n - 1) // m.buffers
        out.append((bound_value(m, w := {"kind": "chain", "side": side, "j": j}), w))
    w = {"kind": "pool"}
    out.append((bound_value(m, w), w))
    return max(out, key=lambda z: z[0])


def bound_value(m, w):
    """chain: read i=N-1 is preceded by j buffer reuses (hold each) and floor((i-jB)/P) port steps.  pool: 2N issues, last is a write."""
    if w["kind"] == "chain":
        need(w["side"] in ("read_ports", "write_ports"), "unknown port side")
        rest = m.n - 1 - w["j"] * m.buffers
        need(w["j"] >= 0 and rest >= 0, "chain leaves the schedule")
        return w["j"] * m.hold + rest // min(getattr(m, w["side"]), m.shared_ports) + m.hold
    need(w["kind"] == "pool", "unknown bound kind")
    return cdiv(2 * m.n, m.shared_ports) - 1 + m.write_lat


# ---------------------------------------------------------------------- simulators
def grouped_order(n, U):
    """Unroll by U and jam: U=1 is the simple order, U=B the fully batched one."""
    return tuple((i, d) for g in range(0, n, U) for d in (READ, WRITE) for i in range(g, min(n, g + U)))


def _fits(used, t, d, m):
    c = (m.read_ports, m.write_ports)[d]
    return used.get((t, d), 0) < c and used.get((t, READ), 0) + used.get((t, WRITE), 0) < m.shared_ports


def run_in_order(m, order, read_lats=None):
    """Issue strictly in program order, each transfer as early as possible. Returns (cycles, reads, writes)."""
    free, r, w, used, head, end = [0] * m.buffers, {}, {}, {}, 0, 0
    for i, d in order:
        t = max(head, free[i % m.buffers] if d == READ else r[i] + (read_lats[i] if read_lats else m.read_lat))
        while not _fits(used, t, d, m):
            t += 1
        used[t, d] = used.get((t, d), 0) + 1
        head = t
        if d == READ:
            r[i] = t
        else:
            w[i] = t
            free[i % m.buffers] = t + m.write_lat
            end = max(end, t + m.write_lat)
    return end, tuple(r[i] for i in range(m.n)), tuple(w[i] for i in range(m.n))


def run_split_queues(m):
    """Independent read and write queues, each in tile order; a write goes out as soon as its data is there."""
    r, w, t = [], [], 0
    while len(w) < m.n:
        x = y = 0
        while len(w) < len(r) and y < m.write_ports and x + y < m.shared_ports and r[len(w)] + m.read_lat <= t:
            w.append(t); y += 1
        while len(r) < m.n and x < m.read_ports and x + y < m.shared_ports \
                and (len(r) < m.buffers or (len(r) - m.buffers < len(w) and w[len(r) - m.buffers] + m.write_lat <= t)):
            r.append(t); x += 1
        t += 1
    return w[-1] + m.write_lat, tuple(r), tuple(w)


def linearize(r, w):
    """Sort a legal schedule by issue time, writes first on ties. The result is an in-order program that is at least as fast:
    in-order issue starts each transfer as early as it can, so by induction none starts later than in (r, w)."""
    ev = [(t, 0, i, WRITE) for i, t in enumerate(w)] + [(t, 1, i, READ) for i, t in enumerate(r)]
    return tuple((i, d) for _, _, i, d in sorted(ev))


def violations(m, r, w):
    """Constraint check of a finished schedule. Empty means legal in this model."""
    if len(r) != m.n or len(w) != m.n:
        return ["LENGTH"]
    v = [f"NEGATIVE {i}" for i in range(m.n) if r[i] < 0]
    v += [f"DATA {i}" for i in range(m.n) if w[i] < r[i] + m.read_lat]
    v += [f"BUFFER {i}->{i + m.buffers}" for i in range(m.n - m.buffers) if r[i + m.buffers] < w[i] + m.write_lat]
    R, W = Counter(r), Counter(w)
    v += [f"PORT @{t}" for t in sorted(set(R) | set(W)) if R[t] > m.read_ports or W[t] > m.write_ports or R[t] + W[t] > m.shared_ports]
    return v


def hold_cycles(m, r, w):
    """H: total cycles that tiles sit in a buffer after arriving and before their write is issued."""
    return sum(y - x - m.read_lat for x, y in zip(r, w))


# ---------------------------------------------------------------------- shared-port planning
def turnaround_capacity(II, dist, P):
    """Most tiles per II-cycle period when each tile uses a P-wide pool twice, `dist` cycles apart: g*floor(P*(II/g)/2), g = gcd."""
    g = math.gcd(II, dist)
    return g * (P * (II // g) // 2)


def turnaround_slots(II, dist, P, burst):
    """Reads per slot x[s] with x[s] + x[s-dist] <= P and sum = turnaround_capacity. burst: all-or-none slots, needs II/g even."""
    g = math.gcd(II, dist)
    k, x = II // g, [0] * II
    for c in range(g):
        for i in range(k):
            hi = i % 2 == 0 and not (k % 2 and i == k - 1)
            x[(c + i * dist) % II] = (P if hi else 0) if burst else P // 2 + (P % 2 and hi)
    return x


def half_duplex_schedule(n, a, b, P):
    """Closed-form schedule for a shared pool: full rate P/2 tiles per cycle with saturating_buffers_shared(a, b, P) buffers.
    P//2 lanes read and write every cycle. For odd P one more port alternates g reads with g writes, g = 2^v2(a+d). Its writes come
    a+d cycles after its reads, an odd multiple of g, so they always land in the gaps. d is 0 or 1. O(n)."""
    d = int(a % 2 == 0 and (a & -a) != (b & -b))
    g, r, w, t = (a + d) & -(a + d), [], [], 0
    while len(r) < n:
        k = P // 2
        r += [t] * k
        w += [t + a] * k
        if P % 2 and t // g % 2 == 0:
            r.append(t)
            w.append(t + a + d)
        t += 1
    return r[:n], sorted(w[:n])


def turnaround_orders(m, extra=3):
    """Periodic candidates for a shared pool: period II, B' tiles per period, every write `a+d` cycles after its read."""
    a, h, P = m.read_lat, m.hold, m.shared_ports
    for b2 in range(1, min(m.buffers, m.n) + 1):
        lo = max(h, cdiv(2 * b2, P))
        for II in range(lo, lo + extra):
            for d in range(II - h + 1):
                if turnaround_capacity(II, a + d, P) < b2:
                    continue
                for burst in (False, True)[:2 - II // math.gcd(II, a + d) % 2]:
                    x = turnaround_slots(II, a + d, P, burst)
                    for rot in range(II):
                        s = [t for t in range(II) for _ in range(x[(t + rot) % II])][:b2]
                        r = [i // b2 * II + s[i % b2] - s[0] for i in range(m.n)]
                        yield linearize(r, [t + a + d for t in r])


def exhaustive_shared(m, max_states):
    """Breadth-first search over ALL schedules of a shared-pool machine. Returns (r, w) of a fastest one, or None over budget.
    State: reads issued, read pipeline, tiles ready, writes issued, write pipeline, free buffers. Tiles are interchangeable."""
    P, a, b = m.shared_ports, m.read_lat, m.write_lat
    level = {(0, (0,) * (a - 1), 0, 0, (0,) * (b - 1), min(m.buffers, m.n)): None}
    levels, seen = [level], set(level)
    while True:
        nxt = {}
        for s in level:
            r, rp, rdy, w, wp, fr = s
            for x in range(min(P, m.read_ports, m.n - r, fr) + 1):
                for y in range(min(P - x, m.write_ports, rdy) + 1):
                    if w + y == m.n:
                        return _trace(levels, s, y)
                    rq, wq = (x,) + rp, (y,) + wp
                    z = (r + x, rq[:-1], rdy - y + rq[-1], w + y, wq[:-1], fr - x + wq[-1])
                    if z not in seen:
                        seen.add(z)
                        nxt[z] = s
        if len(seen) > max_states:
            return None
        levels.append(nxt)
        level = nxt


def _trace(levels, s, last):
    R, W = [], [len(levels) - 1] * last
    for t in range(len(levels) - 1, 0, -1):
        p = levels[t][s]
        R += [t - 1] * (s[0] - p[0])
        W += [t - 1] * (s[3] - p[3])
        s = p
    return tuple(sorted(R)), tuple(sorted(W))


# ---------------------------------------------------------------------- planner
@dataclass(frozen=True)
class Plan:
    machine: Machine
    action: str          # KEEP_ORDER | BATCH | RETIME | TURNAROUND | EXHAUSTIVE
    order: tuple         # (tile, dir) issue order for plain in-order hardware
    cycles: int
    bound: int           # no schedule on this machine is faster
    witness: dict        # how to recompute the bound
    proof: str           # BOUND (cycles == bound) | SEARCH (exhaustive search found nothing faster) | NONE
    hold: int
    limit: str           # PORT | BUFFER

    @property
    def optimal(self):
        return self.proof != "NONE"


def synthesize(m, effort="full", max_states=2_000_000):
    """Evaluate candidates, keep the fastest, then the lowest hold, then the simplest. No threshold rule is trusted.
    effort: portfolio (simple, batched, retimed) < periodic (adds shared-port turnaround) < full (adds exhaustive search).
    Each tier runs only if the one before it missed the lower bound."""
    need(effort in ("portfolio", "periodic", "full"), "unknown effort")
    lb, wit = lower_bound(m)
    best = None

    def offer(rank, act, order):
        nonlocal best
        T, r, w = run_in_order(m, order)
        key = (T, hold_cycles(m, r, w), rank)
        if best is None or key < best[0]:
            best = (key, act, order)

    offer(0, "KEEP_ORDER", grouped_order(m.n, 1))
    for U in range(2, min(m.buffers, m.n) + 1):
        offer(U, "BATCH", grouped_order(m.n, U))
    offer(m.buffers + 1, "RETIME", linearize(*run_split_queues(m)[1:]))
    if best[0][0] > lb and effort != "portfolio" and m.shared:
        if m.buffers >= saturating_buffers_shared(m.read_lat, m.write_lat, m.shared_ports):
            offer(m.buffers + 2, "TURNAROUND", linearize(*half_duplex_schedule(m.n, m.read_lat, m.write_lat, m.shared_ports)))
    if best[0][0] > lb and effort != "portfolio" and m.shared:
        for k, order in enumerate(turnaround_orders(m)):
            offer(m.buffers + 3 + k, "TURNAROUND", order)
    proof = "BOUND" if best[0][0] == lb else "NONE"
    if proof == "NONE" and effort == "full" and m.shared:
        s = exhaustive_shared(m, max_states)
        if s is not None:
            offer(1 << 40, "EXHAUSTIVE", linearize(*s))
            proof = "BOUND" if best[0][0] == lb else "SEARCH"
    P = min(m.read_ports, m.write_ports, m.shared_ports)
    port = max(cdiv(m.n, P) - 1 + m.hold, cdiv(2 * m.n, m.shared_ports) - 1 + m.write_lat)
    return Plan(m, best[1], best[2], best[0][0], lb, wit, proof, best[0][1], "PORT" if port == lb else "BUFFER")


# ---------------------------------------------------------------------- loop-closed plans (separate ports)
@dataclass(frozen=True)
class LoopPlan:
    """An optimal separate-port plan in O(P(a+b)) space for any N. Kernel ops are (tile offset, dir); each repeat adds B to tiles."""
    machine: Machine     # buffers clamped to P(a+b): more are never used
    ii: int              # cycles per kernel repeat
    prologue: tuple
    kernel: tuple
    repeats: int
    epilogue: tuple
    cycles: int

    def unroll(self):
        B = self.machine.buffers
        return self.prologue + tuple((i + k * B, d) for k in range(self.repeats) for i, d in self.kernel) + self.epilogue

    @property
    def descriptors(self):
        return len(self.prologue) + len(self.kernel) + len(self.epilogue)


def loop_plan(m):
    """Close the optimal schedule into prologue, kernel and epilogue without building it. r[i+B] = r[i] + hold exactly."""
    need(not m.shared, "loop_plan covers separate read and write ports")
    P = min(m.read_ports, m.write_ports, m.n)
    m = replace(m, buffers=min(m.buffers, P * m.hold))
    n, B, h, a = m.n, m.buffers, m.hold, m.read_lat

    def window(k):
        """Issue order inside cycles [k*h, (k+1)*h): reads of group k, writes of groups k-1 and k."""
        ev = []
        for g in (k - 1, k):
            for i in range(max(0, g * B), min(n, (g + 1) * B)):
                r = earliest_read(i, B, h, P)
                ev += [(t, o, i, d) for t, o, d in ((r + a, 0, WRITE), (r, 1, READ)) if t // h == k]
        return [(i, d) for _, _, i, d in sorted(ev)]

    full = n // B                                            # groups 0..full-1 are complete
    reps = max(0, full - 1)                                  # windows 1..full-1 are shifted copies of window 1
    tail = tuple(op for k in range(reps + 1, cdiv(n, B) + 1) for op in window(k))
    return LoopPlan(m, h, tuple(window(0)), tuple(window(1)) if reps else (), reps, tail, t_retimed(n, B, a, m.write_lat, P))


# ---------------------------------------------------------------------- barriers
def min_barriers(deps):
    """Fewest barriers so that each dependency (u, v), u < v in program order, has one at a gap in [u, v-1]. Exact."""
    out = []
    for u, v in sorted(deps, key=lambda z: z[1]):
        need(u < v, "a dependency must point forward in program order")
        if not out or out[-1] < u:
            out.append(v - 1)
    return out


def min_barriers_cyclic(n, arcs):
    """Loop version: arcs (start, length) on n gaps in a ring. Cut at each gap of the shortest arc, then greedy. Exact, no LP."""
    for s, l in arcs:
        need(0 <= s < n and 1 <= l <= n, "arc outside the ring")
    if not arcs:
        return 0
    s0, l0 = min(arcs, key=lambda z: z[1])
    best = n
    for p in ((s0 + i) % n for i in range(l0)):
        best = min(best, 1 + len(min_barriers([((s - p) % n, (s - p) % n + l) for s, l in arcs if (p - s) % n >= l])))
    return best


def dependencies(m, order):
    pos = {z: k for k, z in enumerate(order)}
    return [(pos[i, READ], pos[i, WRITE]) for i in range(m.n)] + \
           [(pos[i, WRITE], pos[i + m.buffers, READ]) for i in range(m.n - m.buffers)]


def run_fenced(m, order):
    """The same order on hardware whose only sync is a full fence (wait for every earlier transfer). Returns (cycles, fences)."""
    cuts = min_barriers(dependencies(m, order))
    fence, used, head, done = set(cuts), {}, 0, 0
    for k, (i, d) in enumerate(order):
        t = head
        while not _fits(used, t, d, m):
            t += 1
        used[t, d] = used.get((t, d), 0) + 1
        done = max(done, t + (m.read_lat, m.write_lat)[d])
        head = done if k in fence else t
    return done, len(cuts)


# ---------------------------------------------------------------------- IR
def emit_ir(m, order):
    """In-order copy IR: (op, tile, buffer, (counter, value)). An op waits until `counter` transfers of that kind have retired.
    Two monotone counters are enough because each direction runs in tile order. counter None: no wait needed."""
    out = []
    for i, d in order:
        if d == READ:
            out.append(("COPY_IN", i, i % m.buffers, ("OUT", i - m.buffers + 1) if i >= m.buffers else None))
        else:
            out.append(("COPY_OUT", i, i % m.buffers, ("IN", i + 1)))
    return out


def run_ir(m, ir):
    """Cycle-stepped execution of the IR: single in-order issue pointer, two retirement counters, real buffer contents."""
    t = pc = 0
    retired, flight, held = {"IN": 0, "OUT": 0}, [], [None] * m.buffers
    while pc < len(ir) or flight:
        for u, kind, tile, buf in [f for f in flight if f[0] == t]:
            need(held[buf] == tile, f"tile {tile} was overwritten in buffer {buf}")
            retired[kind] += 1
            if kind == "OUT":
                held[buf] = None
        flight = [f for f in flight if f[0] > t]
        x = y = 0
        while pc < len(ir):
            op, tile, buf, wait = ir[pc]
            rd = op == "COPY_IN"
            if (wait and retired[wait[0]] < wait[1]) or x + y >= m.shared_ports or (x >= m.read_ports if rd else y >= m.write_ports):
                break
            if rd:
                need(held[buf] is None, f"buffer {buf} is busy")
                held[buf] = tile
            x += rd
            y += not rd
            flight.append((t + (m.read_lat if rd else m.write_lat), "IN" if rd else "OUT", tile, buf))
            pc += 1
        need(flight or pc == len(ir), "deadlock")
        t += 1
    return t - 1


def format_ir(m, order):
    lines = ["dial-ir 1  " + " ".join(f"{k}={'free' if v == FREE else v}" for k, v in asdict(m).items())]
    return "\n".join(lines + [f"{op:<8} tile={i} buf={b}" + (f" wait={w[0]}>={w[1]}" if w else "") for op, i, b, w in emit_ir(m, order)])


# ---------------------------------------------------------------------- certificates
def certificate(plan):
    T, r, w = run_in_order(plan.machine, plan.order)
    return {"format": "dial-cert-1", "machine": asdict(plan.machine), "action": plan.action, "cycles": T, "reads": list(r),
            "writes": list(w), "bound": plan.bound, "witness": plan.witness, "proof": plan.proof}


def check_certificate(c):
    """Trusted core: uses violations() and bound_value() only. Returns OPTIMAL (proved here) or LEGAL (not proved here).
    A SEARCH certificate reads LEGAL, because checking that claim means repeating the search. Raises SpecError if it is wrong."""
    try:
        need(c["format"] == "dial-cert-1", "unknown format")
        m, r, w = Machine(**c["machine"]), c["reads"], c["writes"]
        need(all(type(x) is int for x in r + w), "times must be integers")
        bad = violations(m, r, w)
        need(not bad, f"illegal schedule: {bad[:3]}")
        need(c["cycles"] == max(w) + m.write_lat, "cycle count is wrong")
        need(c["bound"] == bound_value(m, c["witness"]) and c["bound"] <= c["cycles"], "bound is wrong")
        need(c["proof"] in ("BOUND", "SEARCH", "NONE") and (c["proof"] != "BOUND" or c["bound"] == c["cycles"]), "proof claim is wrong")
    except (KeyError, TypeError, AttributeError) as e:
        raise SpecError(f"malformed certificate: {e!r}") from None
    return "OPTIMAL" if c["bound"] == c["cycles"] else "LEGAL"


# ---------------------------------------------------------------------- self-test
def regression_machines():
    ports = [((1, 1), (2, 2), (4, 4), (2, 1), (1, 2), (FREE, FREE)), ((FREE, FREE, 1), (FREE, FREE, 2), (FREE, FREE, 4))]
    return [[Machine(n, B, a, b, *p) for n in (1, 2, 3, 5, 8, 12, 16) for B in range(1, 9) for a in (1, 2, 4, 8) for b in (1, 2, 4)
             for p in ps] for ps in ports]


def selftest():
    ck = Checks("STEP 1 dial_compiler: exact model checks, no hardware timed")
    grid = [(n, B, a, b) for n in range(1, 17) for B in range(1, 9) for a in range(1, 6) for b in range(1, 9)]
    ck("C1 closed forms for simple and batched orders equal the simulator (free ports)",
       all(run_in_order(Machine(n, B, a, b), grouped_order(n, 1))[0] == t_simple(n, B, a, b) and
           run_in_order(Machine(n, B, a, b), grouped_order(n, B))[0] == t_batched(n, B, a, b) for n, B, a, b in grid), f"{len(grid)} machines")
    cf = [(i, B, h, P) for i in range(90) for B in range(1, 14) for h in range(2, 12) for P in range(1, 8)]
    ck("C2 O(1) law: X_i = i//P if B >= P*h else h*(i//B) + (i%B)//P equals the full maximum over j",
       all(earliest_read(i, B, h, P) == max(j * h + (i - j * B) // P for j in range(i // B + 1)) for i, B, h, P in cf), f"{len(cf)} cases")
    strict = [g for g in grid if doubling_rule(*g)]
    below = [g for g in grid if g[1] >= 2 and g[0] > 1 and Fr(g[1]) < 1 + Fr(g[3], g[2])]
    lose = [g for g in below if double_or_reorder(*g) == "REORDER"]
    ck("C3 doubling-vs-reordering rule: N > B and 2B <= B_c implies DOUBLE; plain B < B_c does not",
       all(double_or_reorder(*g) == "DOUBLE" for g in strict) and len(strict) == 652 and (len(lose), len(below)) == (199, 810),
       f"rule {len(strict)}/{len(strict)}; plain B < B_c is wrong on {len(lose)}/{len(below)}")
    sat = [(L, b, P) for L in range(1, 7) for b in (1, 2) for P in (1, 2, 3)]
    ck("C4 port ceiling: B = P(a+b) reaches floor((N-1)/P)+a+b, one buffer fewer does not",
       all(t_retimed(4000, saturating_buffers(L, b, P), L, b, P) == 3999 // P + L + b < t_retimed(4000, P * (L + b) - 1, L, b, P) for L, b, P in sat),
       f"N=16 a=4 b=1 P=1: B=4/5/6 -> {[t_retimed(16, B, 4, 1, 1) for B in (4, 5, 6)]}")
    cap = lambda P, L, U: run_in_order(Machine(64, U, L, L, shared_ports=P), grouped_order(64, U))[0]
    ck("C5 batch cap P*L: that batch meets the pool bound, half of it is slower, double adds nothing",
       all(cap(P, L, batch_cap(P, L)) == cap(P, L, 2 * P * L) == cdiv(128, P) + L - 1 < cap(P, L, P * L // 2) for P, L in ((1, 8), (2, 4), (2, 8), (4, 4))),
       f"P=1 L=8 N=64, batch 1/2/4/8/16 -> {[cap(1, 8, U) for U in (1, 2, 4, 8, 16)]}")

    sep, sha = regression_machines()
    lin = 0
    for m in sep + sha:
        T, r, w = run_split_queues(m)
        lin += not violations(m, r, w) and run_in_order(m, linearize(r, w))[0] <= T
    ck("C6 LINEARIZATION: a split-queue schedule sorted by issue time is as fast on in-order issue", lin == 6048, f"{lin}/{len(sep + sha)} machines")
    base = [synthesize(m, "portfolio") for m in sep]
    ck("C7 separate ports: every plan is proved optimal by its bound", sum(p.proof == "BOUND" for p in base) == 4032, f"{sum(p.optimal for p in base)}/{len(sep)}")
    s0, s1, s2 = ([synthesize(m, e) for m in sha] for e in ("portfolio", "periodic", "full"))
    n0, n1, n2 = (sum(p.optimal for p in s) for s in (s0, s1, s2))
    ck("C8 shared ports, blueprint portfolio only", n0 == 1849, f"{n0}/{len(sha)} proved by bound")
    better = [(p, q) for p, q in zip(s0, s2) if q.cycles < p.cycles]
    worst = max(better, key=lambda z: Fr(z[0].cycles, z[1].cycles))
    ck("C9 NEW shared ports, all tiers: the blueprint's 167 open cases are settled", (n1, n2, len(better)) == (1916, 2016, 126),
       f"turnaround plans raise bound proofs to {n1}, search settles the rest ({sum(p.proof == 'SEARCH' for p in s2)} rest on search alone): {n2}/{len(sha)}; {len(better)} old plans were NOT optimal, worst "
       f"{worst[0].cycles} -> {worst[1].cycles} cycles (N,B,a,b,P)={(worst[0].machine.n, worst[0].machine.buffers, worst[0].machine.read_lat, worst[0].machine.write_lat, worst[0].machine.shared_ports)}")
    ck("C10 ... and turnaround plans alone are optimal on most of them", sum(p.cycles == q.cycles for p, q in zip(s1, s2)) == 1993,
       f"{sum(p.cycles == q.cycles for p, q in zip(s1, s2))}/{len(sha)}; largest remaining loss {max(p.cycles - q.cycles for p, q in zip(s1, s2))} cycles")

    hd = [(a, b, P) for a in range(1, 13) for b in range(1, 9) for P in range(1, 5)]
    ok = True
    for a, b, P in hd:
        m = Machine(200, saturating_buffers_shared(a, b, P), a, b, shared_ports=P)
        r, w = half_duplex_schedule(200, a, b, P)
        g = (a + 1) & -(a + 1) | a & -a
        ok &= not violations(m, r, w) and max(w) + b <= cdiv(400, P) + a + b + 2 * g
    ck("C19 NEW closed-form shared-port schedule: legal with ceil(P(a+b)/2) buffers (+1 in the 2-adic exception), at full rate up to a fixed start-up", ok, f"{len(hd)} machines")
    plans = base + s2
    ck("C11 IR executor (two retirement counters, real buffer contents) runs every plan in exactly the planned cycles",
       all(run_ir(p.machine, emit_ir(p.machine, p.order)) == p.cycles for p in plans), f"{len(plans)} programs")
    v = Counter(check_certificate(json.loads(json.dumps(certificate(p)))) for p in plans)
    ck("C12 certificates survive JSON and the independent checker proves every BOUND plan", v == {"OPTIMAL": 6048 - 87, "LEGAL": 87}, dict(sorted(v.items())))
    g, caught = LCG(11), 0
    for k in range(3000):
        c = json.loads(json.dumps(certificate(plans[g(len(plans))])))
        kind, i = k % 4, g(len(c["reads"]))
        if kind == 0:
            c["reads"][i] = c["writes"][i] - c["machine"]["read_lat"] + 1
        elif kind == 1:
            c["cycles"] -= 1
        elif kind == 2:
            c["bound"] += 1
        else:
            c["writes"].pop()
        caught += refuses(check_certificate, c)
    ck("C13 tampered certificates are refused", caught == 3000, f"{caught}/3000")

    loops = [Machine(n, B, a, b, P, P) for n in (1, 2, 5, 16, 33, 64) for B in range(1, 13) for a in (1, 2, 4, 7) for b in (1, 3) for P in (1, 2, 3)]
    good = 0
    for m in loops:
        q = loop_plan(m)
        T, r, w = run_in_order(q.machine, q.unroll())
        good += sorted(q.unroll()) == sorted(grouped_order(m.n, 1)) and T == q.cycles == lower_bound(m)[0] and not violations(q.machine, r, w)
    big = loop_plan(Machine(1 << 20, 8, 4, 1, 1, 1))
    ck("C14 loop-closed plans unroll to optimal programs", good == len(loops), f"{good}/{len(loops)}; N=2^20 a=4 b=1 P=1: {big.descriptors} descriptors for {2 << 20} transfers")

    deps_ok = all(len(min_barriers(dependencies(Machine(n, B), grouped_order(n, U)))) + 1 == run_in_order(Machine(n, B), grouped_order(n, U))[0]
                  for n in range(1, 13) for B in range(1, 7) for U in {1, B})
    ck("C15 fewest barriers + 1 = cycles at unit latency", deps_ok)
    g, bad = LCG(5), 0
    for _ in range(1500):
        n = 3 + g(5)
        arcs = [(g(n), 1 + g(n)) for _ in range(1 + g(6))]
        hit = lambda S: all(any(S >> (s + i) % n & 1 for i in range(l)) for s, l in arcs)
        bad += min_barriers_cyclic(n, arcs) != min(S.bit_count() for S in range(1 << n) if hit(S))
    ck("C16 cyclic barrier placement equals brute force", bad == 0, "1500 random rings")
    m = Machine(16, 4, 4, 1, 1, 1)
    p = synthesize(m)
    orders = {"simple": grouped_order(16, 1), "batched": grouped_order(16, 4), "retimed": p.order}
    tab = {k: (run_in_order(m, o)[0],) + run_fenced(m, o) for k, o in orders.items()}
    ck("C17 BOUNDARY: 65 -> 23 needs per-transfer completion counters. With full fences only, the gain is smaller",
       p.cycles == 23 and tab["simple"][0] == 65 and tab["batched"][0] == 29 and min(x[1] for x in tab.values()) > 29,
       "(cycles with counters, cycles with fences, fences) " + str(tab))
    ck("C18 guards", refuses(Machine, 0, 1) and refuses(Machine, 4, 2, True) and refuses(Machine, 4, 2, 1.5) and refuses(min_barriers, [(3, 3)]) and
       refuses(loop_plan, Machine(4, 2, shared_ports=1)) and refuses(synthesize, m, "max") and refuses(check_certificate, {}))
    return ck.done()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    for f, req in (("tiles", True), ("buffers", True), ("read-lat", False), ("write-lat", False), ("read-ports", False), ("write-ports", False), ("shared-ports", False)):
        pl.add_argument("--" + f, type=int, required=req, default=None if req else 1 if "lat" in f else FREE)
    pl.add_argument("--effort", default="full", choices=("portfolio", "periodic", "full"))
    pl.add_argument("--ir", action="store_true")
    pl.add_argument("--cert", metavar="FILE")
    sub.add_parser("check").add_argument("file")
    sub.add_parser("selftest")
    z = ap.parse_args(argv)
    if z.cmd == "selftest":
        return selftest()
    try:
        if z.cmd == "check":
            with open(z.file, encoding="utf8") as f:
                print(check_certificate(json.load(f)))
            return 0
        m = Machine(z.tiles, z.buffers, z.read_lat, z.write_lat, z.read_ports, z.write_ports, z.shared_ports)
        p = synthesize(m, z.effort)
    except (SpecError, OSError, json.JSONDecodeError) as e:
        print("REJECTED:", e, file=sys.stderr)
        return 1
    print(f"{p.action} cycles={p.cycles} bound={p.bound} proof={p.proof} hold={p.hold} limit={p.limit}")
    if z.ir:
        print(format_ir(m, p.order))
    if z.cert:
        with open(z.cert, "w", encoding="utf8") as f:
            json.dump(certificate(p), f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
