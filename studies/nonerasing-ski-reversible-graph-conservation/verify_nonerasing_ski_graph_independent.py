"""Independent finite audit. No file inputs, imported project code, or random tests.

The reference syntax is a postfix tape with '.' for a binary application.
A redex is a half-open interval, including a separately parsed argument list.
Graph execution below works on addresses and never invokes the tape reducer.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product


def require(truth, message, *witness):
    if not truth:
        raise RuntimeError(message, *witness)


def rejects(action, *args):
    try:
        action(*args)
    except ValueError:
        return
    raise RuntimeError("expected rejection", args)


# Entries give the number of input slots and a postfix substitution stencil.
RULES = {"B": (3, "012.."), "C": (3, "02.1."), "I": (1, "0"),
         "W": (2, "01.1."), "K": (2, "0")}
ALL = "BIKWC"


def chain(first, *rest):
    return first + "".join(part + "." for part in rest)


def redexes(tape, basis=ALL):
    """Find every site, including children of a redex and oversaturated prefixes."""
    stack = []
    for i, token in enumerate(tape):
        if token != ".":
            stack.append((i, ()))
            continue
        if len(stack) < 2:
            raise ValueError("postfix underflow")
        boundary, _ = stack.pop()
        lo, parts = stack.pop()
        parts += (tape[boundary:i],)
        stack.append((lo, parts))
        op = tape[lo]
        if op in basis and len(parts) == RULES[op][0]:
            yield lo, i + 1, op, parts
    if len(stack) != 1:
        raise ValueError("postfix tail")


def contract(tape, site):
    lo, hi, op, args = site
    body = "".join("." if ch == "." else args[int(ch)] for ch in RULES[op][1])
    return tape[:lo] + body + tape[hi:]


def event(n, order):
    counts = [order.count(i) for i in range(n)]
    return (counts.count(0), sum(max(0, x - 1) for x in counts),
            sum(x > y for i, x in enumerate(order) for y in order[i + 1:]))


def signature(op):
    arity, pattern = RULES[op]
    return event(arity, tuple(int(c) for c in pattern if c != "."))


def variables(tape):
    return "".join(c for c in tape if c.islower())


def step_laws(tape, site, after, bits):
    lo, hi, op, args = site
    require(tape[lo:hi] == chain(op, *args), "interval", site)
    before = Counter(variables(tape))
    final = Counter(variables(after))
    require(bits[0] or before <= final, "unexpected loss", tape, after)
    require(bits[1] or final <= before, "unexpected duplication", tape, after)
    if not any(bits):
        require(variables(tape) == variables(after), "BI word", tape)
    expected = before.copy()
    delta = -2
    if op == "K":
        expected.subtract(variables(args[1]))
        delta -= 1 + len(args[1])
    if op == "W":
        expected.update(variables(args[1]))
        delta += 1 + len(args[1])
    require(expected == final and len(after) == len(tape) + delta, "exact balance", site)
    require(all(a <= b for a, b in zip(signature(op), bits)), "disabled event", site)
    if len(tape) <= 5:
        require(len(after) <= len(tape), "small closure", tape, after)


def minimal_examples():
    # Order of bits is K W C. Each value gives one trace realizing their union.
    return (("Ix.", "I", "x"), ("Cf.x.y.", "C", "fy.x."),
            ("Wf.x.", "W", "fx.x."), ("CW.x.y.", "CW", "yx.x."),
            ("Kx.y.", "K", "x"), ("CK.x.y.", "CK", "y"),
            ("WK.x.", "WK", "x"), ("CW.x.K.", "CWK", "x"))


def terms_by_size(alphabet):
    levels = [(), tuple(alphabet)]
    yield levels[1]
    for n in range(2, 5):
        levels.append(tuple(a + b + "." for k in range(1, n)
                            for a in levels[k] for b in levels[n - k]))
        yield levels[n]


def adversarial_terms():
    # W duplicates an ordered block. K can delete different letters in the copies.
    t = chain("K", chain("K", "I", "x"), "y")
    start = chain("W", "f", t)
    split = chain("f", t, t)
    a = chain("K", "I", "y")
    mid = chain("f", a, t)
    end = chain("f", a, "KI.x.")
    for before, after in ((start, split), (split, mid), (mid, end)):
        require(after in {contract(before, s) for s in redexes(before, "BIKW")},
                "missing contextual step", before, after)
    require((variables(start), variables(end)) == ("fxy", "fyx"), "endpoint inversion")
    block = "Wf.xy.."
    require(variables(contract(block, next(redexes(block)))) == "fxyxy", "copy order")
    omega = "WW.W."
    looping = "Kx." + omega + "."
    require(contract(omega, next(redexes(omega))) == omega, "W loop")
    require({contract(looping, s) for s in redexes(looping)} == {"x", looping},
            "strategy dependence")
    # Contract innermost first. Each pair of f applications has two identical children.
    for n in range(13):
        tape = "Wf." * n + "x" + "." * n
        require(len(tape) == 4 * n + 1, "seed size")
        for _ in range(n):
            tape = contract(tape, next(redexes(tape)))
        require(next(redexes(tape), None) is None and tape.count("x") == 1 << n
                and len(tape) == 4 * (1 << n) - 3, "unfolded growth", n)
    # A length bound attained by all-I spines.
    for n in range(33):
        tape = "I" * n + "x" + "." * n
        for _ in range(n):
            tape = contract(tape, next(redexes(tape)))
        require(tape == "x", "I bound", n)


def width(m):
    if type(m) is not int or m < 1:
        raise ValueError("positive cardinality required")
    return (m - 1).bit_length()


def rollback_table(observations):
    """Explicit worst-case rank code. Input keys include all hidden choices."""
    groups = defaultdict(list)
    for original, visible in observations.items():
        groups[visible].append(original)
    peak = max(map(len, groups.values()))
    w = width(peak)
    require(peak <= 1 << w and (w == 0 or 1 << (w - 1) < peak), "pigeonhole", peak)
    decode = {}
    for visible, entries in groups.items():
        for rank, key in enumerate(entries):
            require(rank < 1 << width(len(entries)) <= 1 << w, "rank overflow")
            decode[visible, rank] = key
    require(len(decode) == len(observations)
            and all(observations[k] == y for (y, _), k in decode.items()), "rank inverse")
    return peak, w


def fiber_audit():
    rejects(width, 0)
    require(width((1 << 160) + 1) == 161, "wide integer")
    # Deterministic policy. Every source has exactly one enabled redex.
    colliding = ("Ixy..", "Ix.y.", "xIy..")
    erased_sites = {t: contract(t, next(redexes(t))) for t in colliding}
    require(set(erased_sites.values()) == {"xy."} and rollback_table(erased_sites) == (3, 2),
            "lost I location")
    hidden_op = ("Ixyz...", "Bx.y.z.")
    require(rollback_table({t: contract(t, next(redexes(t))) for t in hidden_op}) == (2, 1),
            "lost opcode")
    for count in (1, 2, 3, 4, 5, 8, 9, 17, 257):
        family = [chain("K", "x", chain("y", *("z" * n))) for n in range(count)]
        seen = {t: contract(t, next(redexes(t))) for t in family}
        require(rollback_table(seen) == (count, width(count)), "K rank", count)
        require(rollback_table({t: (y, t[3:-1]) for t, y in seen.items()}) == (1, 0),
                "K retained")
    # Two independent ternary discards. Fixed two-bit fields cost four in total.
    sources = [chain("K", chain("K", "x", a), b) for a in "abc" for b in "abc"]
    first = {t: contract(t, next(redexes(t))) for t in sources}
    second = {u: contract(u, next(redexes(u))) for u in first.values()}
    require(rollback_table(first) == rollback_table(second) == (3, 2)
            and rollback_table({t: second[u] for t, u in first.items()}) == (9, 4),
            "independent K fields")
    # Restricted inputs make the two local maxima incompatible.
    ab = {0: "u", 1: "u", 2: "v", 3: "w"}
    bc = {"u": 5, "v": 6, "w": 6}
    require(rollback_table(ab) == rollback_table(bc)
            == rollback_table({a: bc[b] for a, b in ab.items()}) == (2, 1), "nonadditivity")
    maps = 0
    for n in range(1, 5):
        for image in product(range(n), repeat=n):
            peak, bits = rollback_table(dict(enumerate(image)))
            require(peak == max(image.count(i) for i in range(n))
                    and (bits == 0) == (len(set(image)) == n), "finite maps")
            maps += 1
    return maps


def exercise(tape, choices, *, flipped=False, expected=None):
    """Run a schedule, serialize, then undo and replay without any saved input."""
    machine = Arena(tape, flipped)
    history = []
    used = ""
    for index in choices:
        current, ports = machine.view()
        require(current == tape, "trace before", tape)
        site = list(redexes(tape))[index]
        port, op = ports[site[1] - 1], site[2]
        history.append((machine.dump(), port, op))
        tape = contract(tape, site)
        machine.advance(port, op)
        require(machine.view()[0] == tape, "trace after", tape)
        used += op
    if expected is not None:
        require((used, tape) == expected, "trace oracle", used, tape, expected)
    last = machine.dump()
    restored = Arena.load(last)
    for snapshot, _, _ in reversed(history):
        restored.back()
        require(restored.dump() == snapshot, "stack mismatch")
    rejects(restored.back)
    for _, port, op in history:
        restored.advance(port, op)
    require(restored.dump() == last, "replay mismatch")
    return last


def cube():
    require({signature(c) for c in ALL} ==
            {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}, "event table")
    for bits, example in zip(product((0, 1), repeat=3), minimal_examples()):
        key = "".join(map(str, bits))
        basis = "BI" + "".join(c for c, b in zip("KWC", bits) if b)
        start, route, end = example
        need = 4 if bits[2] else 3 if any(bits) else 2
        require(len(start) == 2 * need - 1 and set(route) <= set(basis)
                and tuple(int(c in route) for c in "KWC") == bits, "witness", key)
        exercise(start, [-1] * len(route), expected=(route, end))
        one_step = {}
        union = [0, 0, 0]
        visited = steps = 0
        for size, level in enumerate(terms_by_size(basis + "xy"), 1):
            require(len(set(level)) == len(level) == (1, 1, 2, 5)[size - 1]
                    * (len(basis) + 2) ** size, "enumeration", size)
            for tape in level:
                visited += 1
                sites = list(redexes(tape, basis))
                if not sites:
                    continue
                one_step[tape] = contract(tape, sites[0])
                machine = Arena(tape, visited % 2 == 0)
                source = machine.dump()
                word, ports = machine.view()
                require(word == tape, "arena parse")
                for site in sites:
                    steps += 1
                    _, hi, op, _ = site
                    port = ports[hi - 1]
                    result = contract(tape, site)
                    step_laws(tape, site, result, bits)
                    for j, delta in enumerate(signature(op)):
                        union[j] += delta
                        if delta:
                            require(size >= (3, 3, 4)[j], "primitive minimality", site)
                    machine.advance(port, op)
                    actual, _ = machine.view()
                    require(result == actual, "bad rewrite", tape, site, actual)
                    target = machine.dump()
                    if op != "W":
                        require(len(source) == len(target), "arena growth", op)
                    else:
                        require(len(target) - len(source) == 20 * len(site[3][-1]),
                                "clone length")
                    # Reverse in a fresh arena. There is no hidden path or object identity.
                    machine = Arena.load(target)
                    machine.back()
                    require(source == machine.dump(), "failed rollback", site)
                    machine.advance(port, op)
                    require(target == machine.dump(), "failed image identity", site)
                    machine.back()
        require(tuple(int(n > 0) for n in union) == bits, "cube", bits, union)
        peak, w = rollback_table(one_step)
        print(f"KWC={key} terms={visited} steps={steps} reducible={len(one_step)} "
              f"peak={peak} bits={w}")


def arena_schedules():
    for mirror in (False, True):
        for seed, choices, ops, target in (
                ("Wf.Ix..", (-1, 0, 0), "WII", "fx.x."),
                ("WK.Ix..", (-1, -1, -1), "WKI", "x"),
                ("BI.I.Ix..", (-1,) * 4, "BIII", "x"),
                ("CI.Iy..x.", (-1, 0, 0), "CII", "xy."),
                ("KIz..Bf.g.x..", (-1, 0), "KI", "z"),
                ("WCK..x.", (-1,) * 3, "WCK", "x"),
                ("WC.x.y.", (-1,) * 2, "WC", "xy.x."),
                ("WW.W.", (0,) * 32, "W" * 32, "WW.W.")):
            exercise(seed, choices, flipped=mirror, expected=(ops, target))
        # All prefix lengths are realizable veto points, including the empty trace.
        stages = [exercise("WK.Ix..", [-1] * depth, flipped=mirror) for depth in range(4)]
        require(len(set(stages)) == 4, "prefix collision")
    # Same pure target, but the popped records distinguish different I sites.
    family = {s: exercise(s, [0]) for s in ("Ixy..", "Ix.y.", "xIy..")}
    require(rollback_table(family) == (1, 0), "retained observations")
    # The same source enables distinct actions with identical projected results.
    pair = {i: exercise("IIx..", [i], expected=("I", "Ix.")) for i in (0, 1)}
    require(rollback_table(pair) == (1, 0), "hidden schedule")
    # A complete 5 by 5 grid of nested primitive interactions in the last slot.
    # Compare only these two explicit schedules, without assuming normalization.
    inners = (("Iu.", "u"), ("Bu.v.w.", "uvw.."), ("Cu.v.w.", "uw.v."),
              ("Ku.v.", "u"), ("Wu.vw..", "uvw..vw.."))
    for inner, value in inners:
        for prefix, copies, goal in (
                ("I", 1, value), ("Bf.g.", 1, chain("f", chain("g", value))),
                ("Cf.g.", 1, chain("f", value, "g")), ("Kf.", 0, "f"),
                ("Wf.", 2, chain("f", value, value))):
            tape = prefix + inner + "."
            exercise(tape, [0, -1], expected=(inner[0] + prefix[0], goal))
            exercise(tape, [-1] + [0] * copies,
                     expected=(prefix[0] + inner[0] * copies, goal))


def gate_audit():
    # Each output position independently reads one of three known argument roots.
    # Replay all draws, with the exact same tentative wiring on the two paths.
    mass = Counter()
    extra_crossings = set()
    port = (0, 0)
    for draw in product(range(3), repeat=3):
        m = Arena("Ba.b.c.")
        old = m.dump()
        blocks = m.slots(port, "B")
        requested = tuple(blocks[j] for j in draw)
        accepted = m.submit(port, "B", "right", requested)
        vector = event(3, draw)
        # Compare first appearances by their least positions, independently
        # of the all-pairs inversion count used by the tape oracle.
        first_crossing = any(i in draw and j in draw and draw.index(i) > draw.index(j)
                             for i, j in ((0, 1), (0, 2), (1, 2)))
        if first_crossing != bool(vector[2]):
            extra_crossings.add(draw)
        require(accepted == (not (vector[0] or vector[1] or first_crossing)),
                "first-appearance gate", draw)
        require(accepted == (draw == (0, 1, 2)) == (not any(vector)), "gate", draw)
        if accepted:
            require(m.view()[0] == "abc..", "gate committed")
            m.back()
        require(m.dump() == old, "gate atomicity")
        weight = Fraction(1, 27)
        for axis, value in zip("EDP", vector):
            if value:
                mass[axis] += weight
        if any(vector):
            mass["any"] += weight
        if all(vector):
            mass["all"] += weight
        if first_crossing:
            mass["first"] += weight
            if vector[0] and vector[1]:
                mass["joint_first"] += weight
    require(mass == {"E": Fraction(7, 9), "D": Fraction(7, 9), "P": Fraction(17, 27),
                     "any": Fraction(26, 27), "all": Fraction(4, 9),
                     "first": Fraction(14, 27), "joint_first": Fraction(1, 3)},
            "veto mass", mass)
    require(extra_crossings == {(0, 1, 0), (0, 2, 0), (1, 2, 1)}, "metric delta")
    for tape, op, shape, perm in (("Ix.", "I", "leaf", (0,)),
                                  ("Ba.b.c.", "B", "right", (0, 1, 2)),
                                  ("Ca.b.c.", "C", "left", (0, 2, 1))):
        m = Arena(tape)
        old = m.dump()
        blocks = m.slots(port, op)
        for draw in product(range(len(blocks)), repeat=len(blocks)):
            requested = tuple(blocks[j] for j in draw)
            ok = m.submit(port, op, shape, requested)
            require(ok == (draw == perm), "wrong rule order", draw, op)
            if ok:
                m.back()
            require(m.dump() == old, "rollback of proposal")
        right = tuple(blocks[j] for j in perm)
        for trial in ((port, op, "wrong", right), (port, "K", shape, right),
                      (port, op, shape, ()), (port, op, shape, right + (0,)),
                      ((0, 1), op, shape, right), ((0, False), op, shape, right),
                      ((WORD, 0), op, shape, right), (port, op, shape, (True,) * len(right))):
            require(not m.submit(*trial) and m.dump() == old, "malformed proposal", trial)
    # Bracket error preserves the entire word, including every slot multiplicity.
    m = Arena("Ba.b.c.")
    blocks = m.slots(port, "B")
    require(variables("ab.c.") == variables("abc..") and
            not m.submit(port, "B", "left", blocks), "shape forgery")
    # Equal-looking data are still different addresses.
    m = Arena("Ba.a.a.")
    a, b, c = m.slots(port, "B")
    require(len({a, b, c}) == 3 and not m.submit(port, "B", "right", (a, c, b)),
            "identity forgery")
    return (f"E={mass['E']} D={mass['D']} first_P={mass['first']} "
            f"first_joint={mass['joint_first']} pair_P={mass['P']} "
            f"pair_joint={mass['all']} any={mass['any']}")


# Cells are stored as raw bytes. There is no object reference from a record to
# its predecessor state. Address 0 is reserved for the root port and empty stack.
WORD = 1 << 32
FRAME = {op: i for i, op in enumerate("BICWK", 5)}
L, R = 0, 1


def uint(x):
    return type(x) is int and 0 <= x < WORD


def encode(*fields):
    if not all(map(uint, fields)):
        raise ValueError("not an unsigned word")
    acc = 0
    for x in fields:
        acc = (acc << 32) | x
    return acc.to_bytes(4 * len(fields), "big")


def decode(raw):
    return tuple(int.from_bytes(raw[i:i + 4], "big") for i in range(0, len(raw), 4))


def cell(tag, a, b=0, c=0, d=0):
    return encode(tag, a, b, c, d)


def atom(c):
    return cell(3 if c in ALL else 2, ord(c))


class Arena:
    """Valid trees and their forward images. Undo is defined on these images."""

    def __init__(self, tape, flipped=False):
        # Use postfix offsets as temporary keys and assign physical addresses
        # separately. The second initial layout reverses every address.
        stack, children = [], {}
        for i, token in enumerate(tape):
            if token == ".":
                b, a = stack.pop(), stack.pop()
                children[i] = a, b
            stack.append(i)
        if len(stack) != 1:
            raise ValueError("not a tree")
        order = []
        while stack:
            i = stack.pop()
            order.append(i)
            if i in children:
                stack.extend(reversed(children[i]))
        if flipped:
            order.reverse()
        addr = {k: j for j, k in enumerate(order, 1)}
        self.mem = [b""]
        for k in order:
            if k in children:
                a, b = children[k]
                self.mem.append(cell(1, addr[a], addr[b]))
            else:
                self.mem.append(atom(tape[k]))
        self.root = addr[len(tape) - 1]
        self.top = 0

    def dump(self):
        return encode(len(self.mem) - 1, self.root, self.top) + b"".join(self.mem)

    @classmethod
    def load(cls, raw):
        if len(raw) < 12:
            raise ValueError("missing header")
        n, root, top = decode(raw[:12])
        if len(raw) != 12 + 20 * n or not 1 <= root <= n or top > n:
            raise ValueError("bad header")
        result = cls.__new__(cls)
        result.root, result.top = root, top
        result.mem = [b""] + [raw[i:i + 20] for i in range(12, len(raw), 20)]
        return result

    def read(self, i):
        if not uint(i) or not 0 < i < len(self.mem):
            raise ValueError("bad address")
        return decode(self.mem[i])

    def pair(self, i):
        kind, a, b, _, _ = self.read(i)
        if kind != 1:
            raise ValueError("expected live application")
        return a, b

    def follow(self, port):
        parent, side = port
        if not uint(parent) or not uint(side):
            raise ValueError("bad port")
        if not parent and side == 0:
            return self.root
        if side not in (L, R):
            raise ValueError("bad side")
        return self.pair(parent)[side - L]

    def relink(self, port, target):
        parent, side = port
        if not parent:
            self.root = target
        else:
            a, b = self.pair(parent)
            self.mem[parent] = cell(1, target, b) if side == L else cell(1, a, target)

    def walk(self, addr, offset=0):
        todo = [addr]
        while todo:
            i = todo.pop()
            tag, a, b, _, _ = self.read(i)
            if tag == 1 + offset:
                todo.extend((b, a))
            elif tag not in (2 + offset, 3 + offset):
                raise ValueError("bad subtree")
            yield i

    def view(self):
        """Test oracle only. Check ownership and reconstruct the whole active term."""
        letters, ports, used = [], [], set()

        def mark(i):
            require(i not in used, "shared address", i)
            used.add(i)

        todo = [(self.root, (0, 0), False)]
        while todo:
            addr, port, closing = todo.pop()
            if not closing:
                mark(addr)
                tag, a, b, _, _ = self.read(addr)
                if tag == 1:
                    todo.extend(((addr, port, True), (b, (addr, R), False),
                                 (a, (addr, L), False)))
                    continue
                require(tag in (2, 3) and self.mem[addr] == atom(chr(a)), "bad leaf")
            letters.append("." if closing else chr(a))
            ports.append(port)
        index = self.top
        while index:
            mark(index)
            tag, aux, _, _, index = self.read(index)
            require(tag in FRAME.values(), "bad stack")
            if tag in (5, 6, 7):
                mark(aux)
                require(self.mem[aux] == atom("BIC"[tag - 5]), "missing token")
            elif tag == 9:
                mark(aux)
                stash, h, dormant, _, _ = self.read(aux)
                mark(h)
                require(stash == 4 and self.mem[h] == atom("K"), "bad stash")
                for i in self.walk(dormant, 16):
                    mark(i)
            else:
                require(0 < aux < len(self.mem) - 1, "bad clone base")
        require(len(used) == len(self.mem) - 1, "unaccounted cell")
        return "".join(letters), ports

    def inspect(self, port, op):
        if type(op) is not str or len(op) != 1 or op not in ALL:
            raise ValueError("bad opcode")
        r = self.follow(port)
        prev, x = self.pair(r)
        if op == "I":
            h, p, q, args = prev, r, 0, (x,)
        elif op in "KW":
            p, q = prev, 0
            h, f = self.pair(p)
            args = (f, x)
        else:
            q = prev
            p, g = self.pair(q)
            h, f = self.pair(p)
            args = (f, g, x)
        if self.read(h) != (3, ord(op), 0, 0, 0):
            raise ValueError("wrong rule at site")
        return r, q, p, h, args

    def slots(self, port, op):
        return self.inspect(port, op)[-1]

    def advance(self, port, op, capacity=WORD - 1):
        r, q, p, h, args = self.inspect(port, op)
        if not uint(capacity) or capacity < len(self.mem) - 1:
            raise ValueError("capacity")
        x = args[-1]
        frame, aux = p, h
        if op == "I":
            self.relink(port, x)
        elif op == "B":
            f, g, _ = args
            self.mem[r], self.mem[q] = cell(1, f, q), cell(1, g, x)
        elif op == "C":
            f, g, _ = args
            self.mem[r], self.mem[q] = cell(1, q, g), cell(1, f, x)
        elif op == "K":
            frame, aux = r, p
            for i in self.walk(x):
                tag, *fields = self.read(i)
                self.mem[i] = cell(tag + 16, *fields)
            self.mem[p] = cell(4, h, x)
            self.relink(port, args[0])
        else:
            frame, aux = h, len(self.mem) - 1
            fresh = {i: j for j, i in enumerate(self.walk(x), len(self.mem))}
            if aux + len(fresh) > capacity:
                raise ValueError("clone overflow")
            for i in fresh:
                tag, a, b, _, _ = self.read(i)
                self.mem.append(cell(1, fresh[a], fresh[b]) if tag == 1 else self.mem[i])
            self.mem[p], self.mem[r] = cell(1, args[0], x), cell(1, p, fresh[x])
        self.mem[frame] = cell(FRAME[op], aux, *port, self.top)
        self.top = frame

    def back(self):
        if not self.top:
            raise ValueError("empty stack")
        frame = self.top
        tag, aux, parent, side, prev = self.read(frame)
        port = parent, side
        now = self.follow(port)
        if tag == 6:
            self.mem[frame] = cell(1, aux, now)
            self.relink(port, frame)
        elif tag in (5, 7):
            if tag == 5:
                f, q = self.pair(now)
                g, x = self.pair(q)
            else:
                q, g = self.pair(now)
                f, x = self.pair(q)
            self.mem[frame] = cell(1, aux, f)
            self.mem[q] = cell(1, frame, g)
            self.mem[now] = cell(1, q, x)
        elif tag == 9:
            _, h, x, _, _ = self.read(aux)
            for i in self.walk(x, 16):
                k, *data = self.read(i)
                self.mem[i] = cell(k - 16, *data)
            self.mem[aux] = cell(1, h, now)
            self.mem[frame] = cell(1, aux, x)
            self.relink(port, frame)
        elif tag == 8:
            p, _ = self.pair(now)
            f, x = self.pair(p)
            self.mem[frame] = atom("W")
            self.mem[p] = cell(1, frame, f)
            self.mem[now] = cell(1, p, x)
            del self.mem[aux + 1:]
        else:
            raise ValueError("not an image record")
        self.top = prev


    def admit(self, port, op, offer):
        """Trusted port & op. The only untrusted input is eight unsigned words."""
        if type(offer) is not tuple or len(offer) != 8 or not all(map(uint, offer)):
            return False
        if op not in ("B", "I", "C"):
            return False
        try:
            r, q, _, _, args = self.inspect(port, op)
        except ValueError:
            return False
        if op == "I":
            wires = (args[0], 0, 0, 0, 0)
        else:
            f, g, x = args
            wires = (r, f, q, g, x) if op == "B" else (r, q, g, f, x)
        if offer != (FRAME[op], *port, *wires):
            return False
        self.advance(port, op)
        return True

    def submit(self, port, op, shape, targets):
        """Construct an untrusted offer from output bracketing and readout addresses."""
        try:
            r, q, _, _, _ = self.inspect(port, op)
        except ValueError:
            return False
        if shape == "leaf" and len(targets) == 1:
            body = (targets[0], 0, 0, 0, 0)
        elif shape in ("left", "right") and len(targets) == 3:
            i, j, k = targets
            body = (r, q, k, i, j) if shape == "left" else (r, i, q, j, k)
        else:
            return False
        return self.admit(port, op, (FRAME[op], *port, *body))


def wire_audit():
    require(cell(WORD - 1, WORD - 1, WORD - 1, WORD - 1, WORD - 1) == b"\xff" * 20
            and encode(1, 258) == b"\0\0\0\1\0\0\1\2", "record codec")
    for bad in (-1, WORD, True, Fraction(1, 1)):
        rejects(cell, 1, bad)
    for op, source, tail in (("I", "Ix.", (3, 0, 0, 0, 0)),
                             ("B", "Ba.b.c.", (1, 5, 2, 6, 7)),
                             ("C", "Ca.b.c.", (1, 2, 6, 5, 7))):
        m = Arena(source)
        raw = m.dump()
        valid = (FRAME[op], 0, 0, *tail)
        for i in range(256):
            changed = list(valid)
            changed[i // 32] ^= 1 << (i % 32)
            require(not m.admit((0, 0), op, tuple(changed)) and m.dump() == raw,
                    "wire bit survived", op, i)
        for invalid in (valid[:-1], valid + (0,), list(valid), (True,) + valid[1:],
                        (valid[0], False) + valid[2:], (WORD,) + valid[1:]):
            require(not m.admit((0, 0), op, invalid) and m.dump() == raw, "bad bus")
        require(m.admit((0, 0), op, valid), "valid offer rejected")
        m.back()
        require(m.dump() == raw, "valid offer round trip")
    m = Arena("Wf.xy..")
    raw = m.dump()
    rejects(Arena.load, raw[:-1])
    rejects(m.advance, (0, 0), "W", 9)
    require(m.dump() == raw, "overflow side effect")
    m.advance((0, 0), "W", 10)
    require(m.view()[0] == "fxy..xy..", "exact capacity")
    m.back()
    require(m.dump() == raw, "capacity rollback")
    # A stale internal parent in a discarded branch cannot pass the local gate.
    m = Arena(chain("K", "z", chain("f", "Ix.")))
    old = m.dump()
    port = m.view()[1][-3]
    valid = (FRAME["I"], *port, *m.slots(port, "I"), 0, 0, 0, 0)
    m.advance((0, 0), "K")
    dormant = m.dump()
    require(not m.admit(port, "I", valid) and m.dump() == dormant, "stale site")
    m.back()
    require(m.dump() == old and m.admit(port, "I", valid), "awake site")
    m.back()
    require(m.dump() == old, "dormancy round trip")


def main():
    adversarial_terms()
    maps = fiber_audit()
    arena_schedules()
    wire_audit()
    probabilities = gate_audit()
    cube()
    print(f"maps={maps} record_bits=160 wire_flips_rejected=768")
    print("unguarded", probabilities)
    print("Independent checks PASS | NO_FORCED_LINK")


if __name__ == "__main__":
    main()
