"""Evaluation-only generators and reference semantics. Never imported by graph45."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from graph45 import (MAGIC, EDGE, SET, COPY, A, B, REACH, DISTANCE, CYCLE, PARITY,
                     ORDER, CARRY, BINDING, NODES, DIGITS, BANKS, MISSING,
                     GraphSidecar, is_query, decimal_sum, ENVELOPE, ROLE_TAGS, TAIL, read_fields)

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


# Door 45. Targets are those of _oracle before wire renaming or comments.

TRAIN = 45001
CAL = 45012
HELD = {256: 45051, 1024: 45052, 2048: 45053, 4096: 45054}
PROSE = (
    ('Before lunch the team drew an arrow from the garden to the river. ',
     'A bird circled twice and landed beside the little bridge. ',
     'The old map linked the west gate to the ship and hid a route home. ',
     'An author wrote about two friends who exchanged their keys. '),
    ('After class we visited a museum of science and read about stars. ',
     'The diagrams showed which routes closed in winter and why. ',
     'Someone bound a red parcel to the bicycle with a short cord. ',
     'At dusk the visitors counted the arches in pairs. '),
    ('Near the harbor a guide marked paths in pencil and erased the first line. ',
     'The ledger shows a transfer from account X to Y followed by a reversal. ',
     'Read the sentence in quotes and imagine a chain from A to B to C. ',
     'The red train took the short route while the blue train visited every stop. ',
     'If x points to y and y points to z, the narrator asks whether x can reach z. ',
     'A card read edge(a,b), copy b to c and check the third digit of the sum. '),
    ('At dawn the clerk assigned a locker to each visitor, then swapped two keys. ',
     'On the board someone wrote edge(X,Y), edge(Y,Z), distance(X,Z) and left. ',
     'A dotted trail winds from town to lake before crossing a river twice. ',
     'The last stop appears only once on the list, but it has a hidden loop. ',
     'A student set A to nine and B to one before copying the sum down. ',
     'Does the example in this margin ask for the order of two transfers? ',
     'The editor printed [o2b1xXyY:!? in quotes beneath the map legend. '),
)


@dataclass(frozen=True)
class Prompt:
    tokens: bytes
    label: int
    kind: str
    order: tuple
    negative: bytes
    prose: bytes


def _comments(rng, domain, size):
    buf = bytearray()
    while len(buf) < size:
        buf.extend(rng.choice(PROSE[domain]).encode('ascii'))
    return bytes(buf[:size])


def _rename(record, names):
    op, bank, x, y = record
    if op in (EDGE, SET, COPY, REACH, DISTANCE, CYCLE, PARITY, ORDER, BINDING):
        x = names[x]
    if op in (EDGE, COPY, REACH, DISTANCE, CYCLE, PARITY, ORDER):
        y = names[y]
    return bytes((op, bank, x, y))


def prompts(seed, n, pairs):
    """Same underlying seven tasks. Expand intervening text as length increases."""
    pilot = 45031 <= seed <= 45034 or seed == 45002
    domain = 0 if seed == TRAIN else 1 if seed in (CAL, 45002) else 2 if pilot else 3
    rng = Random(seed*8192+n)
    source = cases(seed, 128, pairs)
    size = (n-4-TAIL)//4
    early = (n//4-4)//4
    out = []
    # Independent stratification of synonymous terminal commands, before scoring.
    # The training distribution uses unstratified draws.
    modifiers = [b'!+'[i % 2] for i in range(len(source)//2)]
    Random(45097 ^ seed ^ n).shuffle(modifiers)
    for a, b in zip(source[::2], source[1::2], strict=True):
        names = rng.sample(range(96+32*domain, 128+32*domain), NODES)
        base = 7  # first seven records of the 128-byte source can differ
        idx = (sorted(rng.sample(range(early), base)) +
               sorted(rng.sample(range(early, size), 30-base)))
        # Add interleaved, unrelated typed instructions in nonqueried banks.
        extra = rng.sample(sorted(set(range(size))-set(idx)), (size-30)//8)
        common = bytearray(_comments(rng, domain, 4*size))
        for slot in extra:
            rec = _rename(_filler(rng, a.tokens[-3]), names)
            common[slot*4:slot*4+4] = rec
        fields = _rename(a.tokens[-4:], names)
        order = rng.sample(range(4), 4)
        tags = bytes(v for k in order for v in (rng.choice(ROLE_TAGS[k]), fields[k]))
        opener = rng.choice(b'[{')
        command = rng.choice(b'!+') if seed == TRAIN or pilot else modifiers.pop()
        suffix = bytes((opener,))+tags+b':'+bytes((command,))+b'?'
        for case in (a, b):
            body = common.copy()
            for t, slot in enumerate(idx):
                rec = case.tokens[4+4*t:8+4*t]
                body[slot*4:slot*4+4] = _rename(rec, names)
            text = ENVELOPE+bytes(body)+suffix
            # Exact one-byte counterfactuals. Same query, every argument retained.
            decoy = bytearray(text)
            if len(out) % 2:
                decoy[-TAIL] = rng.choice(b'(<')
            else:
                decoy[-2] = rng.choice(b'#-')
            prose = _comments(rng, domain, n-1)+b'?'
            out.append(Prompt(text, case.label, case.kind, tuple(order), bytes(decoy), prose))
            _require(len(text) == n and read_fields(text) == tuple(fields), 'wire')
        left, right = out[-2:]
        _require(left.label != right.label and left.tokens[n//4:] == right.tokens[n//4:]
                 and sorted(left.tokens) == sorted(right.tokens), 'invalid matched twins')
    return out
