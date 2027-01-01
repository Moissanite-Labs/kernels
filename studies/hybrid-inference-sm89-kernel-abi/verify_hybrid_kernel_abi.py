"""Standalone CPU oracle. No device modules or ambient import path required."""

import ast
import importlib.util
import sys
from fractions import Fraction as F
from pathlib import Path

sys.dont_write_bytecode = True
local = Path(__file__).resolve().with_name("hybrid_inference_kernels.py")
spec = importlib.util.spec_from_file_location("hybrid_local", local)
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def test_source():
    for source in (Path(__file__).read_bytes(), local.read_bytes(), k.TRITON_SOURCE):
        for node in ast.walk(ast.parse(source)):
            require(not isinstance(node, ast.Assert), "optimization-sensitive assertion")
            if isinstance(node, ast.Constant):
                require(not isinstance(node.value, (float, complex)), "inexact constant")
    require(not {"torch", "cupy", "pynvml", "triton"} & sys.modules.keys(),
            "CPU verifier loaded a device package")
    require(len(k.COLUMNS) == 640 and set(k.COLUMNS) == set(range(640)), "column bijection")
    for i in range(640):
        syn = sum(((row[i//64] >> (i % 64)) & 1) << b
                  for b, row in enumerate(k.LANE_MASKS))
        require(k.LOC[syn] == i and syn == k.COLUMNS[i], "device table")
    require(all(v == 640 for v in k.LOC[640:]), "unused column table")


def test_ecc():
    digits = (1055,) + (1056,)*61 + (64,)
    clean = k.boundary_packet(digits)
    rank = 1056 * 1057**61 * 65 - 1
    word = rank << 10 | _wire_code(rank)
    word |= (word.bit_count() & 1) << 639
    require(word.to_bytes(80, "little") == clean and sum(digits) % 65521 == 14,
            "wrapping wire record")
    require(k.boundary_digits(clean) == (digits, 0), "clean code rejected")
    limbs = list(k.LANES.unpack(clean))
    singles = doubles = 0
    for i in range(640):
        limbs[i//64] ^= 1 << (i % 64)
        one = k.LANES.pack(*limbs)
        require(k.repair(one) == (clean, 1) and k.boundary_digits(one) == (digits, 1),
                "single not restored")
        singles += 1
        for j in range(i):
            limbs[j//64] ^= 1 << (j % 64)
            two = k.LANES.pack(*limbs)
            require(k.repair(two) == (two, 2), "double released")
            limbs[j//64] ^= 1 << (j % 64)
            doubles += 1
        limbs[i//64] ^= 1 << (i % 64)
    require((singles, doubles) == (640, 204480) and k.LANES.pack(*limbs) == clean,
            "pair enumeration")
    triple = (3 | 1 << 10).to_bytes(80, "little")
    unused = (640 | 1 << 639).to_bytes(80, "little")
    require(k.repair(unused) == (unused, 2), "unused syndrome")
    require(k.boundary_digits(triple) == ((0,)*62+(1,), 1) and
            k.repair(triple)[0] == k.encode_rank(1), "three-bit alias witness")
    for bad in (triple, k.encode_rank(1), unused):
        before = bad + k.START[80:]
        require(k.wire_tick(before, next(k.ports()), 15) == (before, k.REJECT),
                "unauthorized future digit")
    for bad in (clean[:-1], clean + bytes(1)):
        require(k.repair(bad) == (bad, 2), "wrong frame width")
    print("PASS SEC-DED 640/640 singles corrected, 204480/204480 doubles rejected, alias witnessed")


def test_guard():
    count = 0
    for row in k.guard_vectors():
        kind, a, b, c, d, den, f, u = row
        actual = k.guard(row)
        count += 1
        if (kind not in (0, 1) or not 1 <= den <= 4096 or
                not 0 <= f <= 32 or not 1 <= u <= 32 or
                any(abs(v) > 2*den for v in row[1:5])):
            require(actual == (0,)*4, "invalid guard input")
            continue
        x, y, z, w = (F(t, den) for t in (a, b, c, d))
        if kind:
            p, q = 1-x*x, 1-w*w
            # Expand the actual 3x3 defect by its first row.
            s00 = p-y*y-z*z
            det3 = s00*q*q - y*y*w*w*q - z*z*w*w*q
            delta = 1 - x*x - w*w - y*y - z*z + x*x*w*w
            strict = s00 > 0 and s00*q > y*y*w*w and det3 > 0
        else:
            p, q = 1-x*x-z*z, 1-y*y-w*w
            delta = 1-x*x-y*y-z*z-w*w+(x*w-y*z)**2
            strict = p > 0 and delta > 0
        expected = (p*den**2, q*den**2, 4*delta*den**4, int(strict and 4*delta > F(f, u)))
        require(actual == expected and all(abs(v) < 1 << 63 for v in actual),
                "integer guard vs rational minors")
    require([k.guard((0, a, 0, 48, 60, 100, 0, 1))[-1] for a in (79, 80, 81)]
            == [1, 0, 0], "strict expansion edge")
    require(not k.arrow_ok(1023, 32, 32, 512) and k.arrow_ok(1023, 32, 0, 512)
            and k.arrow_ok(1023, 0, 32, 512), "coupled guard")
    require((48*1023)**2 + 2*(48*32+512)**2 > (48**2+2)*1024**2, "joint gain")
    p, q, num, yes = k.guard((0, 1, 0, 0, 1, 2, 1, 1))
    require(yes and num == 36 and num//4 < 2**4 < num, "omitted factor mutation")
    p, q, num, yes = k.guard((0, 4, 3, 0, 3, 5, 0, 1))
    require(p > 0 and q > 0 and not yes and num < 0 < 4*(p*q+12**2),
            "wrong off-diagonal sign mutation")
    require(k.guard((0, 2, 0, 0, 2, 1, 0, 1)) == (-3, -3, 36, 0), "determinant only")
    require(not k.guard((0, True, 0, 0, 0, 1, 0, 1))[-1], "boolean coefficient")
    for t, coeff, scaled in ((3, (19,-9,0,30,32), -732), (4, (62,-43,0,118,128), 554384)):
        z = F(99, 100)**(2*t)
        nominal = (1-z**18)*(1-z*z) - (F(4, 3)*(z**5-z))**2
        stored = k.guard((0, *coeff, 0, 1))
        require(stored[2] == 4*scaled and (nominal > 0) != bool(stored[3]), "dwell rounding")
    print(f"PASS guard {count} exact reports, strict edge 4/5, factor/sign and coupled vetoes")


def test_expansion():
    passed = rejected = 0
    for w, state, plan in k.tile_vectors():
        result, veto = k.tile_step(state, plan)
        t, live, width, pad = k.HEADER.unpack_from(state)
        expected, op, _, _ = k.HEADER.unpack_from(plan)
        if veto:
            require(result is state and (expected != t or op), "undetected tile mutation")
            rejected += 1
            continue
        passed += 1
        require(k.HEADER.unpack_from(result) == (t+1, live | op, w, 0), "epoch swap")
        for i in range(w):
            x, z, _, _ = k.CELL.unpack_from(state, 16+16*i)
            a, out, s, d, drive, *rest = k.PLAN.unpack_from(plan, 16+32*i)
            def nearest(v):
                return (1 if v >= 0 else -1)*int(abs(v)+F(1, 2))
            require(a == 768 and out == 0 and not any(rest), "isolation")
            require(k.CELL.unpack_from(result, 16+16*i) ==
                    (nearest(F(3*x, 4))+drive, nearest(F(s*x+d*z, 1024)), s, d),
                    "expanded cell oracle")
    require((passed, rejected) == (768, 216), "tile vector counts")
    for w in k.TILE_WIDTHS:
        for birth in (0, 5, 17):
            frozen = active = k.tile_start(w)
            seen = False
            for t in range(24):
                frozen, v0 = k.tile_step(frozen, k.tile_plan(w, t, 100))
                active, v1 = k.tile_step(active, k.tile_plan(w, t, birth))
                require(v0 == v1 == 0, "expansion vetoed valid step")
                for i in range(16, len(active), 16):
                    require(frozen[i:i+4] == active[i:i+4], "old trace shock")
                    seen |= any(active[i+4:i+8])
                require(t >= birth or frozen == active, "early birth")
            require(seen, "silent new channel")
    # Nonzero reverse connection is refused even on a zero-valued birth tick.
    state, _ = k.tile_step(k.tile_start(1), k.tile_plan(1, 0, 0))
    x, z, _, _ = k.CELL.unpack_from(state, 16)
    plan = bytearray(k.tile_plan(1, 1, 0))
    plan[20:24] = (128).to_bytes(4, "little")
    require(k.tile_step(state, bytes(plan)) == (state, 1) and
            k.grid_round(768*x+128*z) != k.grid_round(768*x), "reverse leakage control")
    require(k.tile_step(state, bytes(plan[:-1])) == (state, 1), "tile length")
    print(f"PASS expansion {passed} steps, {rejected} atomic vetoes, 8 widths, old trace identical")


def _wire_code(rank):
    """Independent encoder. Enumerate data columns instead of parity masks."""
    checks = 0
    for col in range(3, 640):
        if col.bit_count() > 1:
            if rank & 1:
                checks ^= col
            rank >>= 1
    require(rank == 0, "rank overflow")
    return checks


def _wire_oracle(x, y, answer, mask, j):
    from fractions import Fraction as F

    a, b, n = (F(v, 1024) for v in x)
    h = int(bool(mask & 4) and a >= -b)
    pair = ((y[0] + answer) % 65521, y[1])
    if h:
        pair = pair[::-1]
    s = 1 if pair[0] % 2 else -1
    z = 1 if sum(pair) % 2 else -1
    feedback = F(s, 1024) - F(257, 1024)*a
    require(abs(feedback) <= F(129, 512), "feedback cap")
    raw = (F(5, 4)*a + feedback, b/2 + F(z, 4) + (s*a/64 if mask & 2 else 0),
           n/2 + (a/64 if mask & 8 and j >= 21 else 0))

    def nearest(t):
        return (1 if t >= 0 else -1) * int(1024*abs(t) + F(1, 2))

    return tuple(map(nearest, raw)), pair, h


def _check_inverse(before, after, port, h, mask):
    """Reconstruct the logical graph bytes with the retained port and swap."""
    j = after[91] - 1
    entry = int.from_bytes(port[4:8], "little")
    tile = int.from_bytes(port[8:], "little")
    digits, corrected = k.boundary_digits(after[:80], mask)
    count = (tile & (tile >> 1)).bit_count() + (entry & tile)
    require(not corrected and digits[j] == count, "unclean commit or missing crossing edge")
    y = [int.from_bytes(after[i:i+2], "little") for i in (86, 88)]
    if h:
        y.reverse()
    if mask & 4:
        y[0] = k._translate(k.TAPE, y[0], digits, j, -1)
    else:
        y[0] = (y[0] - sum(digits)) % 65521
    old = digits[:j] + (digits[j] - count,) + digits[j+1:]
    regs = b"".join(v.to_bytes(2, "little") for v in y)
    require(k.boundary_packet(old, mask) + regs + bytes((entry, j)) == before[:80] + before[86:92],
            "logical graph inverse")


def test_wire():
    require(k.WIDTHS == (1056,)*62 + (64,) and k.START == bytes(80) +
            bytes((128, 0, 0, 255)) + bytes(12), "wire constants")
    require(k.REJECT == (1).to_bytes(4, "little") + bytes([255])*12, "abort format")
    require(k.TAPE == b"".join((65535 - 13*i).to_bytes(2, "little") for i in range(63)) +
            bytes(2), "loan geometry")
    for m in range(-2048, 2049):
        q = k.grid_round(m)
        error = abs(q*1024 - m)
        require(error <= 512 and (error < 512 or abs(q*1024) > abs(m)), "half ties away")

    # Mixed stream edges are one precisely at stamps 6, 11, 16, ...
    mixed = tuple(k.ports())
    frames = [k.START]*16
    rank = cursor = previous = swaps = 0
    for j, port in enumerate(mixed):
        cursor += k.WIDTHS[j]
        total = (cursor - 1) // 5
        rank += (total - previous) * (65*1057**(61-j) if j < 62 else 1)
        previous = total
        word = (rank << 10) | _wire_code(rank)
        word |= (word.bit_count() % 2) << 639
        last = int(cursor % 5 in (0, 1, 3))
        for mask, before in enumerate(frames):
            x = tuple(int.from_bytes(before[i:i+2], "little", signed=True) for i in (80, 82, 84))
            y = tuple(int.from_bytes(before[i:i+2], "little") for i in (86, 88))
            nxt, pair, h = _wire_oracle(x, y, total, mask, j)
            state = (word if mask & 1 else rank).to_bytes(80, "little")
            state += b"".join(v.to_bytes(2, "little", signed=True) for v in nxt)
            state += b"".join(v.to_bytes(2, "little") for v in pair)
            state += bytes((last, j+1)) + bytes(4)
            report = ((total << 32) | (h << 64)).to_bytes(16, "little")
            expected = state, report
            require(k.wire_tick(before, port, mask) == expected, "wire state or report")
            _check_inverse(before, state, port, h, mask)
            if mask & 1:
                fault = int.from_bytes(before, "little") ^ (1 << ((17*j + 5) % 640))
                single = fault.to_bytes(96, "little")
                double = (fault ^ (1 << 639)).to_bytes(96, "little")
                require(k.wire_tick(single, port, mask) ==
                        (state, report[:12] + (1).to_bytes(4, "little")), "online correction")
                require(k.wire_tick(double, port, mask) == (double, k.REJECT), "online double")
            if mask == 15:
                swaps += h
                require(k.wire_tick(before, port, mask, direct=1) ==
                        k.wire_tick(before, port, mask, k._ALT_TAPE) == expected, "matched route")
                for b, p, t in ((before[:-1], port, k.TAPE), (before, port[:-1], k.TAPE),
                                (before, port, k.TAPE[:-1])):
                    require(k.wire_tick(b, p, mask, t) == (b, k.REJECT), "geometry veto")
            frames[mask] = state
        for mask in range(8):
            a, b = frames[mask], frames[mask+8]
            require(a[:84]+a[86:] == b[:84]+b[86:], "growth changed projected state")
    require(cursor == 65536 and swaps == 42 and any(frames[15][84:86]), "active growth and route")
    require(frames[15][80:84] not in (frames[11][80:84], frames[13][80:84]), "factor effects")

    frame = k.START
    for j, port in enumerate(k.ports(ones=True)):
        after, report = k.wire_tick(frame, port, 15)
        prefix = (sum(k.WIDTHS[:j+1]) - 1) % 65521
        require(k.REPORT.unpack(report)[:2] == (0, prefix), "wrapped prefix")
        digits = (1055,) + k.WIDTHS[1:j+1] + (0,)*(62-j)
        first, second = [], []
        for y, trace in ((0, first), (9, second)):
            translated = k._translate(k._ALT_TAPE, y, digits, j, trace=trace)
            require(translated == (prefix + y) % 65521 and
                    k._translate(k._ALT_TAPE, translated, digits, j, -1) == y, "loan inverse")
        require(first == second and len(first) == 374, "answer entered scratch")
        frame = after
    require(prefix == 14, "inclusive endpoint")
    for vector in k._wire_vetoes():
        require(k.wire_tick(*vector) == (vector[0], k.REJECT), "malformed publication")
    print("PASS wire 1008 ticks and inverses, 504 corrections, 504 doubles, 42 swaps, wrap 14")


def check_graph(k, require):
    """Independent LE slices, mixed event trace and whole-arena rollback oracle."""
    from struct import Struct

    quad = Struct("<4I")
    command = quad.pack
    fail = command(1, *([0xffffffff] * 3))
    require(k.GRAPH_BYTES == 2621456, "graph extent")
    mask = (1 << 160) - 1
    for v in (0, mask, int.from_bytes(bytes(range(20)), "little"),
              *(1 << bit for bit in range(160)),
              *(mask ^ (1 << bit) for bit in range(160))):
        fields = tuple((v >> shift) & 0xffffffff for shift in range(0, 160, 32))
        record = v.to_bytes(20, "little")
        require(k.pack_undo(*fields) == record and k.unpack_undo(record) == fields,
                "160-bit independent field slices")
    for fn, args in ((k.pack_undo, (0, 0, -1, 0, 0)), (k.pack_undo, (0, 0, 0, 0, 1 << 32)),
                     (k.unpack_undo, (bytes(19),)), (k.unpack_undo, (bytes(21),)),
                     (k.graph_offsets, (0,)), (k.graph_offsets, (65537,))):
        try:
            fn(*args)
        except ValueError:
            continue
        raise ArithmeticError("malformed graph operand accepted")

    arena = bytearray(k.GRAPH_BYTES)
    bits = bytearray(8192)
    for i in range(1, 65537):
        if i % 5 in (0, 1, 3):
            bits[(i - 1) // 8] |= 1 << ((i - 1) % 8)
    bits = bytes(bits)

    def edge(i):
        return int(i > 1 and i % 5 == 1)

    def refuse(request, source=bits):
        snapshot = bytes(arena)
        require(k.graph_tx(arena, source, request) == fail and arena == snapshot,
                "graph veto must not modify any arena byte")

    for bad in (bytes(15), command(3, 0, 1, 0), command(0, 0, 0, 0),
                command(0, 0, 1057, 0), command(1, 0, 1, 0), command(2, 0, 1, 0),
                command(0, 0xffffffff, 2, 0)):
        refuse(bad)
    refuse(command(0, 0, 1, 0), bits[:-1])
    widths = (1056,) * 62 + (64,)
    clock = 0
    for j, width in enumerate(widths):
        end = clock + width
        append = command(0, clock, width, 0)
        if j == 21:
            birth = bytes(arena)
            refuse(command(0, clock, width, 1))
            # Dirty final slot must veto before even the first write.
            row, log, ring = k.graph_offsets(end)
            for ptr in (row + 15, log + 19, ring):
                arena[ptr] = 1
                refuse(append)
                arena[ptr] = 0
            require(k.graph_tx(arena, bits, append) == command(0, end, end, edge(end)),
                    "birth staging")
            require(k.graph_tx(arena, bits, command(1, end, width, 0))
                    == command(0, clock, end, edge(end)) and arena == birth,
                    "birth rollback and retry")
        require(k.graph_tx(arena, bits, append) == command(0, end, end, edge(end)),
                "ordered graph commit")
        clock = end
    require(clock == 65536 and quad.unpack_from(arena) == (clock, 0, 0, 0),
            "full graph clock")
    refuse(command(0, clock, 1, 0))
    refuse(command(2, clock, 0, 0))
    refuse(command(2, clock, 65537, 0))
    refuse(command(1, clock - 1, 1, 0))
    snapshot = bytes(arena)
    for i in range(1, 65537):
        d = 65536 - i
        if d:
            level = d.bit_length() - 1
            offset = d - (1 << level)
            slot = sum(1 << r for r in range(level)) + offset
        else:
            slot = 65535
        row, log, ring = 16 + 16 * slot, 1048592 + 20 * (i - 1), 2359312 + 4 * (i % 65536)
        require(k.graph_offsets(i) == (row, log, ring), "flattened shell and ring mapping")
        fields = (i, i - 1, i, (1 << 31) + edge(i), i - 1)
        expected = b"".join(v.to_bytes(4, "little") for v in fields)
        require(arena[row:row + 16] == expected[:16] and arena[log:log + 20] == expected
                and k.unpack_undo(expected) == fields and k.pack_undo(*fields) == expected
                and int.from_bytes(arena[ring:ring + 4], "little") == 2 * i + edge(i),
                "stamped row, ring and inverse witness")
        require(k.graph_tx(arena, bits, command(2, clock, i, 0))
                == command(0, clock, i, edge(i)), "causal point lookup")
    require(arena == snapshot, "lookup modified graph state")

    row, log, ring = k.graph_offsets(clock)
    rollback = command(1, clock, 64, 0)
    for bit in range(160):
        arena[log + bit // 8] ^= 1 << (bit % 8)
        refuse(rollback)
        arena[log + bit // 8] ^= 1 << (bit % 8)
    # A consistent alternative edge across all replicas still contradicts authority.
    for offsets in ((row + 12, log + 12, ring), (row, log, log + 16), (4, 9, 15)):
        for address in offsets:
            arena[address] ^= 1
        refuse(rollback)
        refuse(command(2, clock, clock, 0))
        for address in offsets:
            arena[address] ^= 1
    require(arena == snapshot, "fault injection cleanup")
    for width in reversed(widths):
        require(k.graph_tx(arena, bits, command(1, clock, width, 0))
                == command(0, clock - width, clock, edge(clock)), "suffix rollback")
        clock -= width
    require(clock == 0 and arena == bytes(k.GRAPH_BYTES), "full inverse")
    expected_status = (0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0) + (1,)*160
    for (image, source, request), status in zip(k.graph_cases(), expected_status, strict=True):
        saved = bytes(image)
        result = k.graph_tx(image, source, request)
        require(quad.unpack(result)[0] == status and (not status or
                (result == fail and image == saved)), "dispatch graph fixture")
    print("PASS graph 65536 stamps and inverses, 160 undo bit vetoes, birth rollback, coordinated faults")

def test_limbs():
    """Emulate the warp residue scans and carry ballots with integer lanes."""
    from itertools import product

    mask = (1 << 32) - 1

    def carry(g, p):
        return ((p + (g << 1)) ^ p) & mask

    # Every eight-lane generate/propagate/kill pattern, then long carry chains.
    for states in product((0, 1, 2), repeat=8):
        g = p = serial = 0
        for i, state in enumerate(states):
            g |= (state == 1) << i
            p |= (state == 2) << i
            if state == 1 or (state == 2 and (serial >> i) & 1):
                serial |= 1 << (i + 1)
        require(carry(g, p) == serial, "carry ballot vs serial")
    for top in range(1, 32):
        chain = (2 << top) - 2
        require(carry(1, chain - (1 << top)) == chain, "long carry propagation")

    def divide(words, radix):
        residue = [x % radix for x in words]
        weight = (1 << 32) % radix
        for k in (1, 2, 4, 8, 16):
            residue = [(v + (residue[i+k]*weight if i+k < 20 else 0)) % radix
                       for i, v in enumerate(residue)]
            weight = weight*weight % radix
        inv = 1072725985 if radix == 1057 else 3237744577
        quotient = [((x - r)*inv) & mask for x, r in zip(words, residue)]
        return quotient, residue[0]

    def multiply(words, radix, digit):
        raw = [x*radix for x in words]
        raw[0] += digit
        partial = [(x + (raw[i-1] >> 32 if i else 0)) & mask for i, x in enumerate(raw)]
        g = sum((s < (raw[i] & mask)) << i for i, s in enumerate(partial))
        p = sum((s == mask) << i for i, s in enumerate(partial))
        bits = carry(g, p)
        return [(s + ((bits >> i) & 1)) & mask for i, s in enumerate(partial)]

    def lanes(value):
        return [(value >> (32*i)) & mask for i in range(32)]

    radices = (1057,)*62 + (65,)
    limit = 1057**62 * 65
    ranks = [0, 1, limit-1, limit, (1 << 629)-1, (1 << 640)-1]
    ranks += [(1 << shift) + delta for shift in range(32, 640, 32) for delta in (-1, 0, 1)]
    ranks += [i*limit // 31 for i in range(1, 31)]
    for rank in ranks:
        q, words, digits = rank, lanes(rank), []
        for radix in reversed(radices):
            words, digit = divide(words, radix)
            q, expected = divmod(q, radix)
            require(words == lanes(q) and digit == expected, "warp residue scan")
            digits.append(digit)
        require(bool(q) == (rank >= limit), "rank residual veto")
        for radix, digit in zip(radices, reversed(digits)):
            words = multiply(words, radix, digit)
            q = q*radix + digit
            require(words == lanes(q), "warp rank accumulation")
        require(q == rank, "warp rank round trip")
    print(f"PASS warp ranks={len(ranks)} radix steps={len(ranks)*len(radices)} each way"
          " carry patterns=6561 + 31 chains")


def test_joint():
    from hashlib import sha256

    # Pinned from the independent input wire_tick. Its API lacks the direct selector.
    h, count = sha256(), 0
    for vector in k.wire_vectors():
        if vector[-1] > 1:
            continue
        h.update(b"".join(k.wire_tick(*vector)))
        count += 1
    require(count == 2224 and h.hexdigest() ==
            "d4d54c869afa75edb8072cdd92e395ab3cdb78202e6eb397af7b955356292f8a",
            "input reference transcript")
    for w in k.TILE_WIDTHS:
        bank = k.TileBank(w)
        expected = k.tile_start(w)
        for epoch in range(8):
            req = k.tile_plan(w, epoch, 3)
            bad = bytearray(req)
            bad[-28] = 1
            require(not bank.commit(bytes(bad)) and bank.snapshot() == expected, "bank veto")
            expected, veto = k.tile_step(expected, req)
            require(not veto and bank.commit(req) and not bank.commit(req)
                    and expected == bank.snapshot(), "swap and stale retry")
    source = b"".join(p[8:8+w//8] for p, w in zip(k.ports(), k.WIDTHS, strict=True))
    stream = k.HybridStream(source)
    state = k.START
    for j, port in enumerate(k.ports()):
        if j == 21:
            saved = stream.snapshot()
            for err in (3, 1027, (1 << 639) | 1027, 1 << 640):
                damaged = (int.from_bytes(state, "little") ^ err).to_bytes(96, "little")
                require(stream.advance(damaged) == k.REJECT and stream.snapshot() == saved,
                        "fault escaped trusted image")
            # A late shell rejection discards a successful private boundary step.
            row = k.graph_offsets(22*1056)[0]
            stream._arena[row] = 1
            fault = stream.snapshot()
            require(stream.advance() == k.REJECT and stream.snapshot() == fault, "split commit")
            stream._arena[row] = 0
            require(saved == stream.snapshot(), "restored coupled loan")
        received = bytes([state[0] ^ 1]) + state[1:]
        state, msg = k.wire_tick(received, port, 15)
        require(msg != k.REJECT and stream.advance(received) == msg and stream._state == state,
                "coupled single recovery")
    require(stream.advance() == k.REJECT and stream.snapshot()[1][:4] == bytes((0, 0, 1, 0)),
            "frame exhaustion")
    for length in (4096, 65535, 65536, 65537, 262144):
        schedule = tuple(k.schedule(length))
        require(sum(n for _, _, n in schedule) == length and
                sum(flag for flag, _, _ in schedule) == (length+65535)//65536,
                "work accounting")
        require(k.expected_trace(schedule, 15, 0) == k.expected_trace(schedule, 15, 1),
                "benchmark matched route")
    print("PASS reference transcript 2224 images, coupled veto/retry, staged swaps, segment budgets")


def main():
    test_source()
    test_ecc()
    test_limbs()
    test_guard()
    test_wire()
    check_graph(k, require)
    test_expansion()
    test_joint()
    counts = k.verify_dispatch(k.PackedCPU(), lambda: None)
    require(counts == dict(ecc=205124, guards_per_backend=4835, wire=2225, tiles=984,
                           graph=174, coupled=63, discrepancies=0), "dispatch coverage")
    print("PASS packed CPU replay 205124 ECC, 2225 wire, 984 tile, 174 graph vectors")
    print("PASS exact CPU ABI | NO_FORCED_LINK")


if __name__ == "__main__":
    main()
