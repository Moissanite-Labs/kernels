"""Exact weak combinatory reductions, packed arena and finite checks.

A term is a one-character string or a pair (function, argument).
A path is a tuple of binary child indices.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import prod
from struct import Struct


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


OPS = "BICWK"
LINEAR = "BIC"
ARITY = dict(B=3, I=1, C=3, W=2, K=2)
SLOTS = dict(B=(0, 1, 2), I=(0,), C=(0, 2, 1), W=(0, 1, 1), K=(0,))


def app(head, *args):
    for arg in args:
        head = (head, arg)
    return head


def walk(t, path=()):
    yield path, t
    if isinstance(t, tuple):
        for side in (0, 1):
            yield from walk(t[side], path + (side,))


def replace(t, path, u):
    if not path:
        return u
    if path[0]:
        return t[0], replace(t[1], path[1:], u)
    return replace(t[0], path[1:], u), t[1]


def leaves(t):
    return tuple(v for _, v in walk(t) if isinstance(v, str))


def data(t):
    return tuple(v for v in leaves(t) if v not in OPS)


def local(t, basis):
    args = []
    while isinstance(t, tuple):
        t, v = t
        args.append(v)
    if t not in basis or len(args) != ARITY[t]:
        return None
    a = tuple(reversed(args))
    if t == "B":
        u = (a[0], (a[1], a[2]))
    elif t == "C":
        u = ((a[0], a[2]), a[1])
    elif t == "I" or t == "K":
        u = a[0]
    else:
        u = ((a[0], a[1]), a[1])
    return t, a, u


def moves(t, basis=OPS):
    for path, node in walk(t):
        rule = local(node, basis)
        if rule is not None:
            op, args, result = rule
            yield path, op, args, replace(t, path, result)


def defect(order, n):
    """Deleted, excess, inversions after keeping first occurrences."""
    first = tuple(dict.fromkeys(order))
    return (n - len(first), len(order) - len(first),
            sum(x > y for i, x in enumerate(first) for y in first[i + 1:]))


def balance(t, path, op, args, u):
    # Distinct port names expose routing even for equal arguments.
    ports = tuple("abc"[:len(args)])
    rhs = local(app(op, *ports), OPS)[2]
    order = tuple(ports.index(x) for x in leaves(rhs))
    check(order == SLOTS[op], "slot provenance")
    event = defect(order, len(args))
    check(event == tuple(int(op == j) for j in "KWC"), "event axes")
    erased, extra = Counter(), Counter()
    for i, a in enumerate(args):
        delta = order.count(i) - 1
        for _ in range(-delta):
            erased.update(leaves(a))
        for _ in range(delta):
            extra.update(leaves(a))
    old, new = Counter(leaves(t)), Counter(leaves(u))
    check(old + extra == new + erased + Counter([op]), "leaf balance")
    check(Counter(data(t)) + Counter({v: n for v, n in extra.items() if v not in OPS})
          == Counter(data(u)) + Counter({v: n for v, n in erased.items() if v not in OPS}),
          "data multiset")
    n, m = sum(old.values()), sum(new.values())
    check(m - n == sum(extra.values()) - sum(erased.values()) - 1, "size")
    check(sum(1 for _ in walk(u)) == 2 * m - 1, "full binary tree")
    if op in LINEAR:
        check(n - m == 1 and old[op] - new[op] == 1, "linear descent")
    if op in "BI":
        check(data(t) == data(u), "planar word")
    if op == "W":
        check(m <= 2 * n - 3, "copy bound")
    if op == "K":
        check(m <= n - 2, "affine bound")
    node, start = t, 0
    for side in path:
        if side:
            start += len(leaves(node[0]))
        node = node[side]
    before = leaves(t)
    middle = tuple(x for i in order for x in leaves(args[i]))
    check(leaves(u) == before[:start] + middle + before[start + len(leaves(node)):],
          "context word")
    return event


# The controller uses 1-based addresses. A sleeping node is inaccessible.
CELL = Struct(">5I")
HEADER = Struct(">3I")
MAX = (1 << 32) - 1
APP, DATA, TOKEN, STASH, SLEEP = 1, 2, 3, 4, 16
CODE = {op: i for i, op in enumerate(OPS, 5)}
DECODE = {v: k for k, v in CODE.items()}


def words(v, n):
    return (type(v) is tuple and len(v) == n
            and all(type(x) is int and 0 <= x <= MAX for x in v))


class Arena:
    """Trusted controller over canonical trees. Only offer() accepts proposals."""

    def __init__(self, t, capacity=MAX):
        check(type(capacity) is int and 1 <= capacity <= MAX, "capacity")
        self.capacity = capacity
        self.cells = [None]
        self.top = 0
        self.root = self._build(t)

    def _build(self, t):
        start = len(self.cells)
        pending = [(0, 0, t)]
        while pending:
            parent, side, node = pending.pop()
            i = len(self.cells)
            check(i <= self.capacity, "arena full")
            if isinstance(node, tuple):
                self.cells.append(CELL.pack(APP, 0, 0, 0, 0))
                pending.extend([(i, 1, node[1]), (i, 0, node[0])])
            else:
                check(type(node) is str and len(node) == 1, "atom")
                self.cells.append(CELL.pack(TOKEN if node in OPS else DATA,
                                            ord(node), 0, 0, 0))
            if parent:
                self._link((parent, side), i)
        return start

    def _get(self, i):
        return CELL.unpack(self.cells[i])

    def _put(self, i, tag, a, b=0, c=0, d=0):
        self.cells[i] = CELL.pack(tag, a, b, c, d)

    def snapshot(self):
        return HEADER.pack(len(self.cells) - 1, self.root, self.top) + b"".join(self.cells[1:])

    def tree(self, i=None):
        """Inspection or copy construction, outside the linear hot path."""
        todo = [(self.root if i is None else i, False)]
        values = []
        while todo:
            j, visited = todo.pop()
            tag, a, b, _, _ = self._get(j)
            if visited:
                right = values.pop()
                values.append((values.pop(), right))
            elif tag == APP:
                todo.extend([(j, True), (b, False), (a, False)])
            else:
                check(tag in (DATA, TOKEN), "inactive read")
                values.append(chr(a))
        return values[0]

    def _at(self, port):
        parent, side = port
        return self._get(parent)[1 + side] if parent else self.root

    def _link(self, port, child):
        p, side = port
        if p:
            _, a, b, _, _ = self._get(p)
            self._put(p, APP, a if side else child, child if side else b)
        else:
            self.root = child

    def port(self, path):
        port = (0, 0)
        for side in path:
            parent = self._at(port)
            check(self._get(parent)[0] == APP and side in (0, 1), "bad path")
            port = (parent, side)
        return port

    def _inspect(self, port, basis):
        if not words(port, 2):
            return None
        p, side = port
        if p >= len(self.cells) or side > 1 or (not p and side):
            return None
        if p and self._get(p)[0] != APP:
            return None
        h, spine, args = self._at(port), [], []
        while True:
            tag, a, b, _, _ = self._get(h)
            if tag != APP:
                break
            if len(args) == 3:
                return None
            spine.append(h)
            args.append(b)
            h = a
        if tag != TOKEN or chr(a) not in basis or len(args) != ARITY[chr(a)]:
            return None
        return chr(a), h, tuple(reversed(spine)), tuple(reversed(args))

    def _sleep(self, x, change):
        todo = [x]
        while todo:
            i = todo.pop()
            tag, a, b, _, _ = self._get(i)
            if tag in (APP, APP + SLEEP):
                todo.extend((a, b))
            self._put(i, tag + change, a, b)

    def _commit(self, port, info):
        op, h, spine, args = info
        p, r = spine[0], spine[-1]
        frame, aux = p, h
        if op == "I":
            self._link(port, args[0])
        elif op in "BC":
            f, g, x = args
            q = spine[1]
            if op == "B":
                self._put(r, APP, f, q)
                self._put(q, APP, g, x)
            else:
                self._put(r, APP, q, g)
                self._put(q, APP, f, x)
        elif op == "K":
            f, x = args
            frame, aux = r, p
            self._sleep(x, SLEEP)
            self._put(p, STASH, h, x)
            self._link(port, f)
        else:
            f, x = args
            frame, aux = h, len(self.cells) - 1
            try:
                fresh = self._build(self.tree(x))
            except ValueError:
                del self.cells[aux + 1:]
                raise
            self._put(p, APP, f, x)
            self._put(r, APP, p, fresh)
        self._put(frame, CODE[op], aux, *port, self.top)
        self.top = frame

    def step(self, port, basis=OPS):
        info = self._inspect(port, basis)
        check(info is not None, "invalid instruction")
        self._commit(port, info)
        return info[0]

    def undo(self):
        check(self.top != 0, "empty history")
        frame = self.top
        tag, aux, parent, side, prev = self._get(frame)
        op, port = DECODE[tag], (parent, side)
        out = self._at(port)
        if op == "I":
            self._put(frame, APP, aux, out)
            self._link(port, frame)
        elif op in "BC":
            _, a, b, _, _ = self._get(out)
            if op == "B":
                f, q = a, b
                _, g, x, _, _ = self._get(q)
            else:
                q, g = a, b
                _, f, x, _, _ = self._get(q)
            self._put(frame, APP, aux, f)
            self._put(q, APP, frame, g)
            self._put(out, APP, q, x)
        elif op == "K":
            _, h, x, _, _ = self._get(aux)
            self._sleep(x, -SLEEP)
            self._put(aux, APP, h, out)
            self._put(frame, APP, aux, x)
            self._link(port, frame)
        else:
            p = self._get(out)[1]
            _, f, x, _, _ = self._get(p)
            self._put(frame, TOKEN, ord("W"))
            self._put(p, APP, frame, f)
            self._put(out, APP, p, x)
            del self.cells[aux + 1:]
        self.top = prev
        return port, op

    def _expected(self, port, info):
        op, _, spine, args = info
        r = spine[-1]
        if op in "IK":
            patch = (args[0], 0, 0, 0, 0)
        elif op == "W":
            patch = (r, spine[0], len(self.cells), *args)
        else:
            q = spine[1]
            f, g, x = args
            patch = (r, f, q, g, x) if op == "B" else (r, q, g, f, x)
        return (CODE[op], *port, *patch)

    def offer(self, port, rule, packet, basis=LINEAR):
        """Trusted site and rule, untrusted eight-word patch. Atomic on rejection."""
        if not words(packet, 8):
            return False
        info = self._inspect(port, basis)
        if info is None or rule != info[0] or packet != self._expected(port, info):
            return False
        try:
            self._commit(port, info)
        except ValueError:
            if rule != "W":
                raise
            return False  # Clone capacity failed and its tentative suffix was removed.
        return True


@lru_cache(maxsize=None)
def trees(alphabet, n):
    if n == 1:
        return tuple(alphabet)
    return tuple((x, y) for k in range(1, n)
                 for x in trees(alphabet, k) for y in trees(alphabet, n - k))


def active_tree(g, term):
    """Expensive check on the visible tree, separate from the gate."""
    check(g.tree() == term, "tree correspondence")
    seen, pending = set(), [g.root]
    while pending:
        i = pending.pop()
        check(i not in seen and 1 <= i < len(g.cells), "alias or invalid child")
        seen.add(i)
        tag, a, b, _, _ = g._get(i)
        if tag == APP:
            pending.extend([a, b])
    check(len(seen) == 2 * len(leaves(term)) - 1, "active size")
    check(all(i in seen or g._get(i)[0] not in (APP, DATA)
              for i in range(1, len(g.cells))), "stray active application or datum")


def trace(g, t, basis, depth, images=None):
    """Branch over every legal site, roll back and independently replay."""
    count, axes = 0, set()
    before = g.snapshot()
    choices = list(moves(t, basis))
    actual = {p for p, _ in walk(t) if g._inspect(g.port(p), basis) is not None}
    check(actual == {m[0] for m in choices}, "redex reflection")
    for path, op, args, u in choices:
        event = balance(t, path, op, args, u)
        axes.update(i for i, v in enumerate(event) if v)
        port = g.port(path)
        good = g._expected(port, g._inspect(port, basis))
        for j in range(8):
            bad = good[:j] + (good[j] ^ 1,) + good[j + 1:]
            check(not g.offer(port, op, bad, basis) and g.snapshot() == before, "gate mutation")
        if op not in LINEAR:
            check(not g.offer(port, op, good) and g.snapshot() == before, "default policy")
        check(g.offer(port, op, good, basis), "false veto")
        if op in LINEAR:
            check(len(g.snapshot()) == len(before), "linear allocation")
        active_tree(g, u)
        check(g._get(g.top)[0] == CODE[op], "packed opcode")
        after = g.snapshot()
        if images is not None:
            check(after not in images, "image collision")
            images.add(after)
        count += 1
        if depth > 1:
            deeper, more = trace(g, u, basis, depth - 1, images)
            count += deeper
            axes.update(more)
        check(g.undo() == (port, op) and g.snapshot() == before, "inverse on image")
        check(g.step(port, basis) == op and g.snapshot() == after, "redo")
        check(g.undo() == (port, op) and g.snapshot() == before, "second inverse")
    return count, axes


WITNESS = {
    "000": (app("I", "x"), "I", "x"),
    "001": (app("C", "f", "x", "y"), "C", app("f", "y", "x")),
    "010": (app("W", "f", "x"), "W", app("f", "x", "x")),
    "011": (app("W", "C", "x", "y"), "WC", app("x", "y", "x")),
    "100": (app("K", "x", "y"), "K", "x"),
    "101": (app("C", "K", "x", "y"), "CK", "y"),
    "110": (app("W", "K", "x"), "WK", "x"),
    "111": (app("W", ("C", "K"), "x"), "WCK", "x"),
}


def corners():
    term_count = edge_count = 0
    for key, (w, steps, final) in WITNESS.items():
        flags = {i for i, bit in enumerate(key) if bit == "1"}
        basis = "BI" + "".join(v for i, v in enumerate("KWC") if i in flags)
        actions, node, witnessed = [], w, Counter()
        for wanted in steps:
            m = next(m for m in moves(node, basis) if m[1] == wanted)
            actions.append(m[0])
            witnessed.update({i: n for i, n in enumerate(balance(node, *m)) if n})
            node = m[-1]
        check(witnessed == Counter(flags) and node == final, "corner witness")
        check(len(actions) == max(1, len(flags)), "shortest trace")
        check(len(leaves(w)) == (4 if 2 in flags else 3 if flags else 2), "minimum leaves")
        g = Arena(w)
        run_paths(g, w, actions)
        observed, images, terms = set(), set(), 0
        for n in range(1, 5):
            for t in trees(basis + "ab", n):
                terms += 1
                count, events = trace(Arena(t), t, basis, 1, images)
                edge_count += count
                observed.update(events)
                if n <= 3:
                    check(2 not in events and all(len(leaves(m[-1])) <= n
                                                 for m in moves(t, basis)), "small closure")
                if n < 3:
                    check(not events, "small event")
        a = len(basis) + 2
        check(terms == a + a**2 + 2*a**3 + 5*a**4, "enumeration")
        check(observed == flags, "corner signature")
        term_count += terms
        print("cube", key, "trees", terms, "edges", len(images), "minimal", steps)
    check(len(WITNESS) == 8, "cube cardinality")
    print("all corners with multiplicity", term_count, "trees", edge_count, "edges")


def run_paths(g, t, paths):
    history = []
    for path in paths:
        m = next(m for m in moves(t) if m[0] == path)
        _, op, _, next_term = m
        balance(t, *m)
        port = g.port(path)
        history.append((g.snapshot(), port, op))
        check(g.step(port) == op, "schedule")
        active_tree(g, next_term)
        t = next_term
    for snapshot, port, op in reversed(history):
        check(g.undo() == (port, op) and g.snapshot() == snapshot, "schedule rollback")
    return t


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise ValueError("expected rejection")


def schedules():
    check(CELL.size * 8 == 160 and HEADER.size == 12, "packing")
    edge = (MAX, 0, MAX, 0, MAX)
    check(CELL.unpack(CELL.pack(*edge)) == edge, "unsigned boundary")
    sample = Arena(app("B", "a", "b", "c"))
    sample.step((0, 0))
    expected = (7, 1, 3, 1, 5, 2, 0, 0, 1, 6, 7, 0, 0, 5, 4, 0, 0, 0,
                3, 66, 0, 0, 0, 2, 97, 0, 0, 0, 2, 98, 0, 0, 0, 2, 99, 0, 0, 0)
    check(sample.snapshot() == b"".join(i.to_bytes(4, "big") for i in expected),
          "wire fixture")
    seeds = [
        app("W", "f", ("I", ("I", "a"))),
        app("K", ("I", "b"), app("B", "a", "b", ("I", "c"))),
        ("I", app("C", ("I", "a"), "b", ("I", "c"))),
        app("B", ("I", "a"), ("I", "b"), ("I", "c")),
        app("W", "K", app("W", "I", ("I", "x"))),
        app("W", "f", app("K", app("K", "I", "x"), "y")),
        app("W", "W", "W"),
        app("C", app("B", "I", "I"), ("I", "a"), app("K", "b", "c")),
    ]
    total = sum(trace(Arena(t), t, OPS, 4, set())[0] for t in seeds)
    trap = seeds[5]
    result = run_paths(Arena(trap), trap, [(), (0, 1, 0, 1), (1,)])
    check(data(trap) == tuple("fxy") and data(result) == tuple("fyx"),
          "exchange-free endpoint trap")
    loop = seeds[6]
    check(run_paths(Arena(loop), loop, [()] * 16) == loop, "loop")
    t = app("W", "f", ("I", "x"))
    g = Arena(t, 2 * len(leaves(t)) - 1 + 2)
    old = g.snapshot()
    packet = g._expected((0, 0), g._inspect((0, 0), OPS))
    check(not g.offer((0, 0), "W", packet, OPS) and g.snapshot() == old, "capacity veto")
    rejects(lambda: g.step((0, 0)))
    rejects(g.undo)
    check(g.snapshot() == old, "partial allocation rollback")
    t = app("K", "a", ("z", ("I", "x")))
    g = Arena(t)
    site = g.port((1, 1))
    packet = g._expected(site, g._inspect(site, LINEAR))
    g.step((0, 0))
    old = g.snapshot()
    check(not g.offer(site, "I", packet) and g.snapshot() == old, "detached port")
    g.undo()
    check(g.offer(site, "I", packet), "reactivated port")
    print("mixed depth<=4 edges", total, "cycle steps", 16, "record bits", CELL.size * 8)


def bounds():
    linear, growing = "x", "x"
    for n in range(1, 11):
        linear = ("I", linear)
        growing = app("W", "f", growing)
        check(run_paths(Arena(linear), linear, [()] * n) == "x", "linear tightness")
        result = run_paths(Arena(growing), growing, [(1,) * k for k in reversed(range(n))])
        check(len(leaves(growing)) == 2 * n + 1, "input size")
        check(len(leaves(result)) == 2 ** (n + 1) - 1 and data(result).count("x") == 2**n,
              "exponential size")
        check(not list(moves(result)), "normal output")
    print("tight linear steps", n, "W input/output leaves", len(leaves(growing)), len(leaves(result)))


def fiber_cost(pairs, mass=None):
    """Rank/unrank and symbolic entropy H = log2(ratio) / total."""
    fibers = defaultdict(list)
    for src, dst in pairs:
        fibers[dst].append(src)
    if mass is None:
        mass = {x: 1 for xs in fibers.values() for x in xs}
    code, ratio, total, width = {}, Fraction(1), 0, 0
    for y, xs in fibers.items():
        n = len(xs)
        b = (n - 1).bit_length()
        check(n <= 1 << b and (not b or 1 << (b - 1) < n), "tight capacity")
        width = max(width, b)
        d = sum(mass[x] for x in xs)
        total += d
        for j, x in enumerate(xs):
            check(x not in code and 0 < mass[x] and type(mass[x]) is int, "source or prior")
            code[x] = (y, j)
            ratio *= Fraction(d, mass[x]) ** mass[x]
    check(all(fibers[y][j] == x for x, (y, j) in code.items()), "rank inverse")
    return width, max(map(len, fibers.values())), ratio, total


def fibers():
    samples = ("a", "b", "c", ("a", "b"), ("I", "c"))
    for op in OPS:
        pairs = []
        for args in product(samples, repeat=ARITY[op]):
            t = app(op, *args)
            pairs.append((t, local(t, OPS)[2]))
        b, n, ratio, total = fiber_cost(pairs)
        expected = len(samples) if op == "K" else 1
        check((b, n, ratio) == ((expected - 1).bit_length(), expected, expected**total),
              "known root fiber")
    # The same deterministic algorithm selects different ports at different inputs.
    xs = [("I", ("a", "b")), (("I", "a"), "b"), ("a", ("I", "b"))]
    collisions = [(t, next(moves(t))[3]) for t in xs]
    check(fiber_cost(collisions)[:2] == (2, 3), "forgotten site")
    check(fiber_cost(collisions, dict(zip(xs, (2, 1, 1)))) == (2, 3, 64, 4), "entropy")
    # Forgetting just the opcode can also merge predecessors at the same site.
    c = app("C", "a", "b", "c")
    i = ("I", local(c, OPS)[2])
    check(fiber_cost((x, local(x, OPS)[2]) for x in (c, i))[:2] == (1, 2), "opcode")
    # Three nested erasures of a ternary symbol.
    states = {"z"}
    for _ in range(3):
        states = {app("K", x, y) for x in states for y in "abc"}
    orig = states
    online = 0
    for _ in range(3):
        pairs = [(x, local(x, OPS)[2]) for x in states]
        b, n, _, _ = fiber_cost(pairs)
        check((b, n) == (2, 3), "ternary erasure")
        online += b
        states = {y for _, y in pairs}
    check(states == {"z"}, "constant composite")
    joint, n, _, _ = fiber_cost((x, "z") for x in orig)
    check((online, joint, n) == (6, 5, 27), "joint width")
    check(fiber_cost([(app("K", x, "c"), x) for x in samples])[:2] == (0, 1),
          "known garbage")
    print("fibers known BCIW 1, free K 5, hidden I site 3, entropy 3/2 bits")
    print("ternary K^3 separate/joint bits", online, joint)


def attention():
    t = app("B", "a", "b", "c")
    port, g = (0, 0), Arena(t)
    before = g.snapshot()
    # The typed outputs reference the same three inputs in both arms.
    # Independent uniform categorical attention, all outcomes enumerated.
    rates = [Fraction(0) for _ in range(3)]
    joint = accepted = Fraction(0)
    counts = Counter()
    strict = strict_joint = Fraction(0)
    for x, y, z in product(range(3), repeat=3):
        patch = (5, 0, 0, 1, x + 5, 2, y + 5, z + 5)
        bad = tuple(int(v > 0) for v in defect((x, y, z), 3))
        counts[bad] += 1
        mass = Fraction(1, 27)
        for j, v in enumerate(bad):
            rates[j] += v * mass
        if all(bad):
            joint += mass
        if x > y or y > z:
            strict += mass
            if bad[0] and bad[1]:
                strict_joint += mass
        ok = g.offer(port, "B", patch)
        check(ok == (not any(bad)), "matched gate")
        if ok:
            check(g.tree() == ("a", ("b", "c")), "wrong accepted output")
            g.undo()
            accepted += mass
        check(g.snapshot() == before, "rejected or uncomputed")
    check(rates == [Fraction(7, 9), Fraction(7, 9), Fraction(14, 27)]
          and joint == Fraction(1, 3) and accepted == Fraction(1, 27), "attention masses")
    check(counts[1, 1, 1] == 9 and defect((2, 0, 0), 3) == (1, 1, 1), "joint defect")
    good = (5, 0, 0, 1, 5, 2, 6, 7)
    # A wrong shape can preserve the word a b c.
    bad_shape = (5, 0, 0, 1, 2, 7, 5, 6)
    for bad in [bad_shape, good[:-1], good + (0,), None, list(good),
                *[good[:-1] + (i,) for i in (-1, True, MAX + 1, MAX, 0, 1)]]:
        check(not g.offer(port, "B", bad) and g.snapshot() == before, "invalid packet")
    for site in [(0, 1), (MAX, 0), (0, 2), (4, 0), (None, 0)]:
        check(not g.offer(site, "B", good) and g.snapshot() == before, "invalid site")
    check(not g.offer(port, "C", good) and g.snapshot() == before, "unpinned rule")
    check((strict, strict_joint) == (Fraction(17, 27), Fraction(4, 9)), "all pairs")
    print("ungated strict P", strict, "strict joint", strict_joint)
    print("ungated E,D,P", *(str(x) for x in rates), "joint", joint, "accepted", accepted)


def abstract(v, t):
    """Linear bracket abstraction and the paths implementing substitution."""
    check(data(t).count(v) == 1, "linear binder")
    if t == v:
        return "I", [()]
    left, right = t
    if v in data(right):
        h, schedule = abstract(v, right)
        return app("B", left, h), [()] + [(1,) + p for p in schedule]
    h, schedule = abstract(v, left)
    return app("C", h, right), [()] + [(0,) + p for p in schedule]


def hop(table, tape, label, proposal):
    """Pinned label, trusted current vertex, separate vertex workspace."""
    if type(proposal) is not int or proposal != table[tape[-1]][label]:
        return False
    tape.append(proposal)
    return True


def compiled():
    tested = 0
    for n in range(1, 5):
        for t in trees("abx", n):
            if data(t).count("x") != 1:
                continue
            f, plan = abstract("x", t)
            for u in ("z", ("I", "x")):
                src = f, u
                path = next(p for p, v in walk(t) if v == "x")
                expected = replace(t, path, u)
                g = Arena(src)
                initial = g.snapshot()
                for p in plan:
                    site = g.port(p)
                    info = g._inspect(site, LINEAR)
                    packet = g._expected(site, info)
                    check(g.offer(site, info[0], packet), "compiled gate")
                check(g.tree() == expected, "substitution")
                for _ in plan:
                    g.undo()
                check(g.snapshot() == initial, "binder rollback")
                tested += 1
    # A deterministic (many-to-one) graph lookup on a separate vertex tape.
    adjacency = ((1, 2), (2, 0), (2, 1))
    walks = 0
    for start in range(3):
        for path in product(range(2), repeat=4):
            tape = [start]
            for label in path:
                expected = adjacency[tape[-1]][label]
                before = tuple(tape)
                for proposed in range(3):
                    ok = hop(adjacency, tape, label, proposed)
                    check(ok == (proposed == expected), "hop decision")
                    if ok:
                        check(tape.pop() == expected, "hop inverse")
                    check(tuple(tape) == before, "veto or undo")
                check(hop(adjacency, tape, label, expected), "valid hop")
            for label in reversed(path):
                dst = tape.pop()
                check(dst == adjacency[tape[-1]][label], "reverse path")
            check(tape == [start], "restored start")
            walks += 1
    print("compiled substitutions", tested, "four-hop walks", walks)


if __name__ == "__main__":
    corners()
    schedules()
    bounds()
    fibers()
    attention()
    compiled()
    print("PASS exact finite checks | NO_FORCED_LINK")
