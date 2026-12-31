"""Evaluation-only generators and reference semantics. Never imported by graph."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from graph import (MAGIC, EDGE, SET, COPY, A, B, REACH, DISTANCE, CYCLE, PARITY,
                     ORDER, CARRY, BINDING, NODES, DIGITS, BANKS, MISSING,
                     GraphSidecar, is_query, decimal_sum)

KINDS = ('reach', 'distance', 'cycle', 'parity', 'order', 'carry', 'binding')
OPS = (REACH, DISTANCE, CYCLE, PARITY, ORDER, CARRY, BINDING)


@dataclass(frozen=True)
class Case:
    tokens: bytes
    label: int
    kind: str


def _require(cond, message):
    if not cond:
        raise ValueError(message)


def _oracle(program, query):
    """Reference over generator tuples, before serialization. No sidecar calls."""
    op, typ, x, y = query
    if op in (REACH, DISTANCE, CYCLE, PARITY):
        # Bellman-Ford relaxation from strict one-edge starts for a cycle.
        edges = [(a, b) for cmd, bank, a, b in program if cmd == EDGE and bank == typ]
        dist = [MISSING]*NODES
        if op == CYCLE:
            for a, b in edges:
                if a == x:
                    dist[b] = 1
        else:
            dist[x] = 0
        for _ in range(NODES):
            old = dist.copy()
            for a, b in edges:
                dist[b] = min(dist[b], old[a]+1)
            if old == dist:
                break
        if op == DISTANCE:
            return dist[y]
        if op == PARITY:
            return dist[y] % 2 if dist[y] != MISSING else MISSING
        return int(dist[y] < MISSING)
    if op == CARRY:
        # Numeric evaluation by replacement at powers of ten, independent of column logic.
        seen, total = set(), 0
        for cmd, bank, a, b in reversed(program):
            if bank == typ and cmd in (A, B) and (cmd, a) not in seen:
                total += b*10**a
                seen.add((cmd, a))
        return total//10**x % 10
    # Trace the queried key backward through copies, or find the later write first.
    for cmd, bank, a, b in reversed(program):
        if bank == typ and cmd in (SET, COPY):
            if op == ORDER and a in (x, y):
                return int(a == y and x != y)
            if op == BINDING and a == x:
                if cmd == SET:
                    return b
                x = b
    raise ValueError('unbound reference')


def _targets(rng, op):
    """Five pairs give equal frequency to each answer in the designated support."""
    if op == DISTANCE:
        d = rng.sample(range(2, 7), 5)*2
    elif op == BINDING:
        d = rng.sample(range(10), 10)
    elif op == CARRY:
        phase = rng.randrange(2)
        d = [(v+k+phase) % 10 for v in rng.sample(range(0, 10, 2), 5) for k in (0, 1)]
    else:
        d = [1, 0]*5
    return list(zip(d[::2], d[1::2], strict=True))


def _graph(rng, op, bank, goals, nodes):
    source, decoy, end, dead, c, d = nodes[:6]
    if op == CYCLE:
        end = source
    pool = iter(nodes[6:])
    # Even negative examples have cycles in this same relation.
    rest = [(EDGE, bank, c, d), (EDGE, bank, d, c)]
    starts = []
    for label in goals:
        dst, depth = end, rng.randint(2, 6)
        if op == DISTANCE:
            depth = label
        elif op == PARITY:
            depth = rng.choice((2, 4, 6))+label
        elif label == 0:
            dst = dead
        path = [next(pool) for _ in range(depth-1)]+[dst]
        starts.append(path[0])
        rest.extend((EDGE, bank, i, j) for i, j in zip(path, path[1:]))
    if op in (DISTANCE, PARITY):
        # A competing, strictly longer path of length eight.
        path = [source]+[next(pool) for _ in range(7)]+[end]
        rest.extend((EDGE, bank, i, j) for i, j in zip(path, path[1:]))
    rng.shuffle(rest)
    variants = [[(EDGE, bank, source, a), (EDGE, bank, decoy, b)]
                for a, b in (starts, starts[::-1])]
    return variants, rest, (op, bank, source, end)


def _program(rng, op, bank, goals):
    nodes = rng.sample(range(NODES), NODES)
    if op in (REACH, DISTANCE, CYCLE, PARITY):
        return _graph(rng, op, bank, goals, nodes)
    a, b, c, d, e = nodes[:5]
    if op == ORDER:
        writes = [(SET, bank, i, rng.randrange(10)) for i in (a, b)]
        return [writes, writes[::-1]], [], (op, bank, a, b)
    if op == BINDING:
        variants = [[(SET, bank, a, x), (SET, bank, b, y)] for x, y in (goals, goals[::-1])]
        # Save a value, overwrite the original, then propagate the saved snapshot.
        rest = [(COPY, bank, c, a), (SET, bank, a, rng.randrange(10)),
                (COPY, bank, d, c), (SET, bank, c, rng.randrange(10)), (COPY, bank, e, d)]
        return variants, rest, (op, bank, e, 0)
    # Twin choices cross the units carry threshold. All intermediate columns sum to 9.
    pos, pivot = rng.randrange(8, DIGITS), rng.randrange(1, 10)
    low, high = rng.randrange(10-pivot), rng.randrange(10-pivot, 10)
    other = (bank + rng.randrange(1, BANKS)) % BANKS
    variants = [[(A, bank, 0, x), (A, other, 0, y)] for x, y in ((low, high), (high, low))]
    rest = [(B, bank, 0, pivot)]
    for k in range(1, DIGITS):
        left = rng.randrange(10)
        right = 9-left if k < pos else (goals[0]-left) % 10 if k == pos else rng.randrange(10)
        rest.extend(((A, bank, k, left), (B, bank, k, right)))
    rng.shuffle(rest)
    return variants, rest, (op, bank, pos, 0)


def _filler(rng, key):
    # Same schema throughout. Other banks can conflict with the queried bank.
    bank = (key+rng.randrange(1, BANKS)) % BANKS
    op = rng.choice((EDGE, SET, A, B))
    i = rng.randrange(NODES if op in (EDGE, SET) else DIGITS)
    return (op, bank, i, rng.randrange(NODES if op == EDGE else 10))


def _pair(rng, length, kind, op, goals):
    bank = rng.randrange(BANKS)
    twins, common, query = _program(rng, op, bank, goals)
    size = length//4-2
    early = length//16-1
    i, j = sorted(rng.sample(range(early), 2))
    program = [_filler(rng, bank) for _ in range(size)]
    positions = sorted(rng.sample(range(early, size), len(common)))
    for idx, record in zip(positions, common, strict=True):
        program[idx] = record
    pair = []
    for edits, expected in zip(twins, goals, strict=True):
        program[i], program[j] = edits
        label = _oracle(program, query)
        _require(label == expected, 'wrong oracle or generator target')
        tokens = MAGIC+bytes(v for record in (*program, query) for v in record)
        pair.append(Case(tokens, label, kind))
    rng.shuffle(pair)
    return pair


def cases(seed: int, length: int, pairs: int = 1) -> list[Case]:
    """Return 14*pairs examples, adjacent twins. Use distinct seeds for held-out data."""
    if length < 128 or length % 4 or pairs < 1:
        raise ValueError('need length >=128 divisible by 4, and positive pairs')
    rng = Random((seed << 20) ^ length)
    blocks = []
    for kind, op in zip(KINDS, OPS, strict=True):
        for first in range(0, pairs, 5):
            blocks.extend(_pair(rng, length, kind, op, goals)
                          for goals in _targets(rng, op)[:pairs-first])
    rng.shuffle(blocks)
    return [case for block in blocks for case in block]


def _differential(engine, rng):
    """Unconditioned random programs include loops, unreachability and overwrites."""
    count = 0
    for _ in range(16):
        program = [(SET, 0, i, rng.randrange(256)) for i in range(NODES)]
        for _ in range(210):
            op = rng.choice((EDGE, EDGE, EDGE, SET, COPY, A, B))
            if op in (A, B):
                i, j = rng.randrange(DIGITS), rng.randrange(10)
            else:
                i = rng.randrange(NODES)
                j = rng.randrange(256 if op == SET else NODES)
            program.append((op, 0, i, j))
        prefix = MAGIC+bytes(v for record in program for v in record)
        for op in OPS:
            for idx in range(13):
                i, j = rng.randrange(NODES), rng.randrange(NODES)
                if op == CYCLE:
                    j = i
                elif op == CARRY:
                    i, j = idx, 0
                elif op == BINDING:
                    j = 0
                query = (op, 0, i, j)
                _require(engine.answer(prefix+bytes(query)) == _oracle(program, query),
                         'unconditioned differential mismatch')
                count += 1
    return count


def verify():
    """Cross-check exactness, counterfactuals, independent arithmetic, and fail-closed parsing."""
    engine, digest = GraphSidecar(), sha256()
    results = {}
    for length in (256, 1024, 2048, 4096):
        examples = cases(407003, length, 5)
        hist = {k: {} for k in KINDS}
        swapped = 0
        for a, b in zip(examples[::2], examples[1::2], strict=True):
            _require(a.kind == b.kind and a.label != b.label, 'bad counterfactual')
            _require(a.tokens[length//4:] == b.tokens[length//4:] and
                     sorted(a.tokens) == sorted(b.tokens), 'suffix or histogram leak')
            for case, twin in ((a, b), (b, a)):
                _require(len(case.tokens) == length and is_query(case.tokens), 'wrong frame')
                observed = engine.answer(case.tokens)
                _require(observed == case.label, 'oracle mismatch')
                swapped += int(observed == twin.label)
                digest.update(case.tokens+bytes([case.label]))
                row = hist[case.kind]
                row[str(case.label)] = row.get(str(case.label), 0)+1
        for kind, row in hist.items():
            support = range(2, 7) if kind == 'distance' else (
                range(10) if kind in ('carry', 'binding') else range(2))
            _require(row == {str(v): 10//len(support) for v in support}, 'unbalanced task')
        _require(swapped == 0, 'crossed-label failure')
        results[str(length)] = dict(examples=len(examples), correct=len(examples),
                                    crossed_correct=swapped, equal_suffix=3*length//4,
                                    label_histograms=hist)
    rng = Random(44004)
    for k in range(256):
        left = [9]*DIGITS if k == 0 else [rng.randrange(10) for _ in range(DIGITS)]
        right = [1]+[0]*(DIGITS-1) if k == 0 else [rng.randrange(10) for _ in range(DIGITS)]
        def number(seq):
            return sum(v*10**i for i, v in enumerate(seq))
        _require(number(decimal_sum(left, right)) == number(left)+number(right), 'carry')
    record = bytes((EDGE, 0, 0, 1))
    term = bytes((REACH, 0, 0, 1))
    valid = MAGIC+record+term
    invalid = (valid+b'?', valid+term, valid+record, valid[4:], valid[:-4],
               MAGIC+bytes((SET, 4, 0, 1))+term, MAGIC+bytes((BINDING, 0, 0, 0)),
               MAGIC+bytes((A, 0, 0, 10))+term, MAGIC+bytes((COPY, 0, 0, 1))+term,
               MAGIC+bytes((CYCLE, 0, 0, 1)), MAGIC+bytes((CARRY, 0, 13, 0)))
    for bad in invalid:
        try:
            engine.answer(bad)
        except ValueError:
            continue
        raise ValueError('malformed program accepted')
    _require(engine.answer(valid) == 1 and engine.answer(MAGIC+term) == 0 and
             engine.answer(valid) == 1, 'cross-example state')
    return dict(grid=results, corpus_sha256=digest.hexdigest(), complete_additions=256,
                differential_queries=_differential(engine, rng),
                malformed_rejected=len(invalid), state_isolation=True)
