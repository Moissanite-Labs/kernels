"""Exact packed inference transactions. Device dependencies load only after the host guard."""

import argparse
import os
import runpy
import sys
from itertools import product
from pathlib import Path
from struct import Struct

LANES = Struct("<10Q")
COLUMNS = tuple(1 << i for i in range(10)) + tuple(
    x for x in range(1, 640) if x & (x-1)
) + (0,)
LOC = tuple(COLUMNS.index(x) for x in range(640)) + (640,) * 384
MASKS = tuple(sum(1 << i for i, c in enumerate(COLUMNS) if c >> b & 1)
              for b in range(10))
LANE_MASKS = tuple(LANES.unpack(m.to_bytes(80, "little")) for m in MASKS)


def syndrome(word):
    return sum(((word & m).bit_count() & 1) << j for j, m in enumerate(MASKS))


def encode_rank(rank):
    """Physical systematic code only. The path layer handles feasibility."""
    if type(rank) is not int or not 0 <= rank < 1 << 629:
        raise ValueError("rank width")
    word = rank << 10
    word |= syndrome(word)
    word |= (word.bit_count() & 1) << 639
    return word.to_bytes(80, "little")


def repair(packet):
    """Return private image, flag. 2 leaves input unpublished and unchanged."""
    if type(packet) is not bytes or len(packet) != 80:
        return packet, 2
    word = int.from_bytes(packet, "little")
    syn = syndrome(word)
    if word.bit_count() & 1:
        if LOC[syn] >= 640:
            return packet, 2
        return (word ^ (1 << LOC[syn])).to_bytes(80, "little"), 1
    return packet, 2 if syn else 0


def ecc_vectors():
    word = int.from_bytes(encode_rank((1056 * 1057**61 * 65) - 1), "little")
    yield word.to_bytes(80, "little")
    for i in range(640):
        one = word ^ (1 << i)
        yield one.to_bytes(80, "little")
        for j in range(i):
            yield (one ^ (1 << j)).to_bytes(80, "little")
    # Outside the two-error service. Includes an odd unused column and an alias.
    for fault in (512 | 128 | (1 << 639), 3 | (1 << 10), 3 | (1 << 10) | (1 << 639)):
        yield fault.to_bytes(80, "little")


GUARD_IN = Struct("<8i")
GUARD_OUT = Struct("<4q")


def guard(row):
    """Return P,Q,4*det numerator and decision. Last two inputs set a strict B floor."""
    if len(row) != 8 or any(type(t) is not int for t in row):
        return (0,) * 4
    kind, a, b, c, d, den, floor, divisor = row
    if (kind not in (0, 1) or not 1 <= den <= 4096 or
            not 0 <= floor <= 32 or not 1 <= divisor <= 32 or
            max(abs(a), abs(b), abs(c), abs(d)) > 2*den):
        return (0,) * 4
    r = den*den
    p, q = r-a*a, r-d*d
    if kind:
        delta = p*q - r*(b*b+c*c)
    else:
        p -= c*c
        q -= b*b
        delta = p*q - (a*b+c*d)**2
    num = 4*delta
    return p, q, num, int(p > 0 and q > 0 and num*divisor > floor*r*r)


def arrow_ok(a, c, e, d):
    return bool(guard((1, a, c, e, d, 1024, 0, 1))[-1])


def guard_vectors():
    for kind in (0, 1):
        for m in product((-2048, -1024, -512, 0, 512, 1024, 2048), repeat=4):
            yield (kind, *m, 1024, 0, 1)
    for a in (79, 80, 81):
        yield (0, a, 0, 48, 60, 100, 0, 1)
    for d in (0, 1, 2):
        yield (0, 1, 0, 0, 1, 2, d, 1)
    for c in (-32, -16, 16, 32):
        yield (1, 1023, c, -c, 512, 1024, 0, 1)
    yield (0, 4, 3, 0, 3, 5, 0, 1)
    yield (0, 2, 0, 0, 2, 1, 0, 1)
    yield (0, 19, -9, 0, 30, 32, 0, 1)
    yield (0, 62, -43, 0, 118, 128, 0, 1)
    for row in ((0, 8192, -8192, 8192, 8192, 4096, 32, 32),
                (1, 8192, 8192, 8192, -8192, 4096, 32, 32),
                (0, 1, 2, 3, 4, 4096, 0, 1)):
        yield row
    for i in range(8):
        for bad in (-(1 << 31), (1 << 31)-1):
            row = [0, 0, 0, 0, 0, 1024, 0, 1]
            row[i] = bad
            yield tuple(row)


# A second expansion profile supports heterogeneous banks of scalar triangles.
HEADER = Struct("<4i")
CELL = Struct("<4i")
PLAN = Struct("<8i")
TILE_WIDTHS = (1, 7, 31, 32, 33, 64, 127, 256)


def tile_start(width):
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("unsupported width")
    return HEADER.pack(0, 0, width, 0) + b"".join(
        CELL.pack((193*i+512) % 2049-1024, 0, 0, 512) for i in range(width))


def tile_plan(width, epoch, birth):
    op = int(birth == epoch)
    return HEADER.pack(epoch, op, width, 0) + b"".join(
        PLAN.pack(768, 0, (192 if i % 2 else -192) if epoch >= birth else 0,
                  512, (epoch*73 + i*59) % 513-256, 0, 0, 0) for i in range(width))


def grid_round(v):
    return (-1 if v < 0 else 1)*((abs(v)+512)//1024)


def tile_step(before, request):
    """Stage the entire tile. Return original bytes and veto on any failed check."""
    reject = before, 1
    if not all(type(b) is bytes and len(b) >= 16 for b in (before, request)):
        return reject
    t, live, w, pad = HEADER.unpack_from(before)
    expected, birth, width, reserved = HEADER.unpack_from(request)
    if (not 1 <= w <= 256 or len(before) != 16+16*w or len(request) != 16+32*w
            or not 0 <= t < (1 << 31)-1 or t != expected or width != w or pad or reserved
            or live not in (0, 1) or birth not in (0, 1) or live*birth):
        return reject
    result = bytearray(HEADER.pack(t+1, live | birth, w, 0))
    for i in range(w):
        x, n, old_s, old_d = CELL.unpack_from(before, 16+i*16)
        a, out, s, d, drive, *padding = PLAN.unpack_from(request, 16+i*32)
        if (a != 768 or out or any(padding) or abs(drive) > 256
                or max(abs(x), abs(n)) > 1024 or abs(s)+abs(d) > 1024
                or (not live and (n, old_s, old_d) != (0, 0, 512))
                or (not birth and (s, d) != (old_s, old_d))
                or not guard((0, a, out, s, d, 1024, 0, 1))[3]):
            return reject
        result.extend(CELL.pack(grid_round(a*x)+drive, grid_round(s*x+d*n), s, d))
    return bytes(result), 0


def tile_vectors():
    for width in TILE_WIDTHS:
        for birth in (0, 5, 17, 100):
            state = tile_start(width)
            for t in range(24):
                req = tile_plan(width, t, birth)
                yield width, state, req
                if t == birth:
                    for field, value in ((0, 767), (1, 1), (2, 768), (3, 1024),
                                         (4, 257), (5, -1), (2, -(1 << 31))):
                        bad = bytearray(req)
                        Struct("<i").pack_into(bad, len(bad)-32+4*field, value)
                        yield width, state, bytes(bad)
                    yield width, state, tile_plan(width, t+1, birth)
                state, veto = tile_step(state, req)
                if veto:
                    raise ArithmeticError("good expansion vetoed")
                if t == birth:
                    yield width, state, tile_plan(width, t+1, t+1)



# Coupled boundary transaction. All storage is immutable until publication.

WIDTHS = (1056,) * 62 + (64,)
_MOD = 65521
_META, _PORT, _LOAN = Struct("<hhhHHBBI"), Struct("<II"), Struct("<64H")
REPORT = Struct("<IIII")
REJECT = REPORT.pack(1, 0xffffffff, 0xffffffff, 0xffffffff)
START = bytes(80) + _META.pack(128, -256, 0, 0, 0, 0, 0, 0)
TAPE = _LOAN.pack(*(65535 - 13*i for i in range(63)), 0)
_ALT_TAPE = _LOAN.pack(*range(65521, 65536), *(1999*i % 65536 for i in range(48)), 0)


def _prefix_exits(digits):
    """Bit k denotes a possible final bit k, starting with sentinel zero."""
    exits = 1
    for width, count in zip(WIDTHS, digits):
        if type(count) is not int or not 0 <= count <= width:
            return 0
        if count == width:
            exits &= 2
        elif count == width - 1:
            exits = (exits >> 1) | ((exits & 1) << 1)
        else:
            exits = 3
        if not exits:
            return 0
    return exits


def boundary_packet(digits, mask=15):
    if (type(mask) is not int or not 0 <= mask < 16 or
            len(digits) != 63 or not _prefix_exits(digits)):
        raise ValueError("unreachable path or unsupported mask")
    rank = 0
    for width, count in zip(WIDTHS, digits):
        rank = rank * (width + 1) + count
    return encode_rank(rank) if mask & 1 else rank.to_bytes(80, "little")


def boundary_digits(packet, mask=15):
    """Physical repair precedes checks on the logical count vector."""
    if (type(mask) is not int or not 0 <= mask < 16 or
            type(packet) is not bytes or len(packet) != 80):
        return None
    corrected = 0
    if mask & 1:
        packet, corrected = repair(packet)
        if corrected == 2:
            return None
        q = (int.from_bytes(packet, "little") >> 10) & ((1 << 629) - 1)
    else:
        q = int.from_bytes(packet, "little")
    digits = [0]*63
    for i in range(62, -1, -1):
        q, digits[i] = divmod(q, WIDTHS[i] + 1)
    if q or not _prefix_exits(digits):
        return None
    return tuple(digits), corrected


def _translate(tape, y, digits, j, sign=1, trace=None):
    """Return the translated answer, or None on failed restoration."""
    words = _LOAN.unpack(tape)[:63]
    r = [w % _MOD for w in words]
    overflow = sum((w // _MOD) << i for i, w in enumerate(words))

    def add(i, delta):
        r[i] = (r[i] + delta) % _MOD
        if trace is not None:
            trace.append((i, r[i]))

    for shifted in (False, True):
        if shifted:
            for i, count in enumerate(digits):
                add(i, sign * count)
        for i in range(1, 63):
            add(i, r[i - 1])
        y = (y + (r[j] if shifted else -r[j])) % _MOD
        for i in range(62, 0, -1):
            add(i, -r[i - 1])
        if shifted:
            for i, count in enumerate(digits):
                add(i, -sign * count)
    if any(v + _MOD*((overflow >> i) & 1) != words[i] for i, v in enumerate(r)):
        return None
    return y


def _in_box(a, b, n):
    return abs(a) <= 1024 and abs(b) <= 768 and abs(n) <= 256



def wire_tick(before, port, mask, tape=TAPE, direct=0):
    """Return the published state and report. direct=1 preserves the route."""
    reject = before, REJECT
    if (type(mask) is not int or not 0 <= mask < 16 or
            type(direct) is not int or direct not in (0, 1) or
            any(type(v) is not bytes or len(v) != size
                for v, size in ((before, 96), (port, 144), (tape, 128)))):
        return reject
    a, b, n, y0, y1, prev, j, pad = _META.unpack_from(before, 80)
    tile = int.from_bytes(port[8:], "little")  # includes reserved high word
    if (pad or any(tape[126:]) or j >= 63 or prev > 1 or
            _PORT.unpack_from(port) != (j+1, prev) or tile >> WIDTHS[j] or
            not _in_box(a, b, n) or (n and (j <= 21 or not mask & 8)) or
            max(y0, y1) >= _MOD):
        return reject
    result = boundary_digits(before[:80], mask)
    if result is None:
        return reject
    old, corrected = result
    if any(old[j:]) or not (_prefix_exits(old[:j]) & (1 << prev)):
        return reject

    h = int(bool(mask & 4) and a+b >= 0)
    count = (tile & ((tile << 1) | prev)).bit_count()
    last = tile >> (WIDTHS[j] - 1)
    digits = old[:j] + (count,) + old[j+1:]
    packet = boundary_packet(digits, mask)
    if boundary_digits(packet, mask) != (digits, 0):
        return reject
    y = (_translate(tape, y0, digits, j) if mask & 4 and not direct
         else (y0 + sum(digits)) % _MOD)
    if y is None:
        return reject
    prefix = (y - y0) % _MOD
    if h:
        y, y1 = y1, y
    s, z = 2*(y & 1)-1, 2*((y ^ y1) & 1)-1
    c = 16*s if mask & 2 else 0
    e = 16 if mask & 8 and j >= 21 else 0
    if not arrow_ok(1023, c, e, 512) or abs(-257*a + 1024*s) > 258*1024:
        return reject
    raw = (1023*a + 1024*s, c*a + 512*b + 262144*z, e*a + 512*n)
    x = tuple(map(grid_round, raw))
    if not _in_box(*x) or sum(t*t for t in x) > 2*1024**2:
        return reject
    return packet + _META.pack(*x, y, y1, last, j+1, 0), REPORT.pack(0, prefix, h, corrected)


def ports(ones=False):
    """63 authorized tiles, earliest event first in each low bit."""
    cursor = carry = 0
    for order, width in enumerate(WIDTHS, 1):
        tile = ((1 << width) - 1 if ones else
                sum(1 << i for i in range(width) if (cursor+i+1) % 5 in (0, 1, 3)))
        yield _PORT.pack(order, carry) + tile.to_bytes(136, "little")
        carry = tile >> (width - 1)
        cursor += width


def _wire_vetoes():
    """Examples with valid geometry and invalid contents."""
    first = next(ports())
    for offset, value in ((80, 1025), (82, -769), (84, 1), (86, 65521), (88, 65535),
                          (90, 2), (91, 63), (92, 1)):
        bad = START[:offset] + (value & 65535).to_bytes(2, "little") + START[offset+2:]
        yield bad, first, 15, TAPE, 0
    yield START, first, 16, TAPE, 0
    yield START, first, 15, TAPE, 2
    yield START, first, 15, TAPE[:-1] + b"\x01", 0
    for idx in (0, 4, 140):
        yield START, first[:idx] + bytes([first[idx] ^ 1]) + first[idx+1:], 15, TAPE, 0
    yield START[:90] + b"\x01" + bytes(5), first[:4] + b"\x01" + first[5:], 15, TAPE, 0
    for rank in (1, 1057**62 * 65, 1056 * 1057**61 * 65):
        yield encode_rank(rank) + START[80:], first, 15, TAPE, 0
    yield (1 << 629).to_bytes(80, "little") + START[80:], first, 0, TAPE, 0
    end = START[:91] + bytes([62]) + bytes(4)
    yield end, _PORT.pack(63, 0) + (1 << 64).to_bytes(136, "little"), 15, TAPE, 0


def wire_vectors():
    """Fixed-geometry transaction inputs shared by both backends."""
    mixed = tuple(ports())
    for mask in range(16):
        frame = START
        for j, port in enumerate(mixed):
            yield frame, port, mask, TAPE, 0
            if mask & 1:
                bank = int.from_bytes(frame[:80], "little") ^ (1 << ((17*j + 5) % 640))
                for word in (bank, bank ^ (1 << 639)):
                    yield word.to_bytes(80, "little") + frame[80:], port, mask, TAPE, 0
            if mask == 15:
                yield frame, port, mask, TAPE, 1
                yield frame, port, mask, _ALT_TAPE, 0
            frame, _ = wire_tick(frame, port, mask)
    frame = START
    for port in ports(ones=True):
        yield frame, port, 15, TAPE, 0
        frame, _ = wire_tick(frame, port, 15)
    yield from _wire_vetoes()

# Optional stamped graph profile. Authorization bits live outside the arena.

GRAPH_SLOTS = 1 << 16
GRAPH_BYTES = 16 + 40 * GRAPH_SLOTS
GRAPH_ROWS = 16
GRAPH_LOG = GRAPH_ROWS + 16 * GRAPH_SLOTS
GRAPH_RING = GRAPH_LOG + 20 * GRAPH_SLOTS
_GRAPH_WORD = Struct("<I")
_GRAPH_QUAD = Struct("<4I")
_GRAPH_ENTRY = Struct("<5I")
_GRAPH_FAIL = _GRAPH_QUAD.pack(1, *([0xffffffff] * 3))


def pack_undo(stamp, source, target, opcode, prior_clock):
    """Total on five u32s. Semantic checks are separate from serialization."""
    fields = stamp, source, target, opcode, prior_clock
    if any(type(x) is not int or not 0 <= x < 1 << 32 for x in fields):
        raise ValueError("undo fields must be u32")
    return _GRAPH_ENTRY.pack(*fields)


def unpack_undo(data):
    if type(data) is not bytes or len(data) != 20:
        raise ValueError("expected one 160-bit record")
    return _GRAPH_ENTRY.unpack(data)


def graph_offsets(i):
    """Flatten shells by increasing distance, with the head in the last slot."""
    if type(i) is not int or not 1 <= i <= GRAPH_SLOTS:
        raise ValueError("invalid edge stamp")
    return (GRAPH_ROWS + 16 * ((65535 - i) & 65535), GRAPH_LOG + 20 * (i - 1),
            GRAPH_RING + 4 * (i & 65535))


def _graph_edge(bits, i):
    if i == 1:
        return 0
    a, b = i - 2, i - 1
    return (bits[a >> 3] >> (a & 7)) & (bits[b >> 3] >> (b & 7)) & 1


def graph_tx(arena, bits, request):
    """One tile append, suffix rollback or causal point query under one owner.

    Use frozen bits and a trusted request (op, expected clock, width or query
    stamp, veto). Validate the whole touched set before writing any payload.
    """
    if (type(arena) is not bytearray or len(arena) != GRAPH_BYTES
            or type(bits) is not bytes or len(bits) != 8192
            or type(request) is not bytes or len(request) != 16):
        return _GRAPH_FAIL
    op, clock, arg, veto = _GRAPH_QUAD.unpack(request)
    if (clock > GRAPH_SLOTS or op > 2 or veto or not arg
            or _GRAPH_QUAD.unpack_from(arena) != (clock, 0, 0, 0)):
        return _GRAPH_FAIL
    if op == 2:
        if arg > clock:
            return _GRAPH_FAIL
        lo = hi = arg
        after = clock
    else:
        if arg > 1056:
            return _GRAPH_FAIL
        after = clock + (arg if op == 0 else -arg)
        if not 0 <= after <= GRAPH_SLOTS:
            return _GRAPH_FAIL
        lo, hi = min(clock, after) + 1, max(clock, after)

    staged = []
    for i in range(lo, hi + 1):
        row, log, ring = graph_offsets(i)
        edge = _graph_edge(bits, i)
        undo = pack_undo(i, i - 1, i, (1 << 31) | edge, i - 1)
        tag = _GRAPH_WORD.pack(2 * i + edge)
        full = undo[:16], undo, tag
        empty = bytes(16), bytes(20), bytes(4)
        if (arena[row:row + 16], arena[log:log + 20], arena[ring:ring + 4]) != (
                empty if op == 0 else full):
            return _GRAPH_FAIL
        if op != 2:
            staged.append((row, log, ring, full if op == 0 else empty))
    report = _GRAPH_QUAD.pack(0, after, hi, _graph_edge(bits, hi))
    if op != 2:
        for row, log, ring, payload in staged:
            arena[row:row + 16], arena[log:log + 20], arena[ring:ring + 4] = payload
        _GRAPH_WORD.pack_into(arena, 0, after)
    return report


GRAPH_CUDA = r"""
__device__ __forceinline__ unsigned graph_edge(const unsigned* bits, unsigned i) {
    if (i == 1u) return 0;
    unsigned a = i - 2, b = i - 1;
    return (bits[a >> 5] >> (a & 31)) & (bits[b >> 5] >> (b & 31)) & 1u;
}

// Single owner. No consumer until kernel completion. All offsets in u32s.
extern "C" __global__ void graph_tx(unsigned* arena, const unsigned* bits,
        const unsigned* request, unsigned* report, unsigned n) {
    unsigned stream = blockIdx.x, lane = threadIdx.x;
    if (stream >= n) return;
    arena += 655364ull * stream;
    bits += 2048ull * stream;
    request += 4ull * stream;
    report += 4ull * stream;
    unsigned op = request[0], clock = request[1], arg = request[2];
    bool valid = op <= 2 && clock <= 65536 && arg && !request[3] &&
                 arena[0] == clock && !(arena[1] | arena[2] | arena[3]);
    unsigned lo = arg, hi = arg, after = clock;
    if (op == 2) {
        valid &= arg <= clock;
    } else {
        valid &= arg <= 1056 && (op == 0 ? arg <= 65536u - clock : arg <= clock);
        after = op == 0 ? clock + arg : clock - arg;
        lo = (op == 0 ? clock : after) + 1;
        hi = op == 0 ? after : clock;
    }
    // Validate geometry before touching any slot.
    if (__all_sync(0xffffffffu, valid)) {
        for (unsigned i = lo + lane; i <= hi; i += 32) {
            const unsigned* row = arena + 4 + 4 * ((65535u - i) & 65535u);
            const unsigned* undo = arena + 262148 + 5 * (i - 1);
            unsigned tag = arena[589828 + (i & 65535u)];
            if (op == 0) {
                valid &= !(row[0] | row[1] | row[2] | row[3] |
                           undo[0] | undo[1] | undo[2] | undo[3] | undo[4] | tag);
            } else {
                unsigned edge = graph_edge(bits, i);
                valid &= tag == 2 * i + edge && row[0] == i && row[1] == i - 1
                      && row[2] == i && row[3] == (0x80000000u | edge)
                      && undo[0] == i && undo[1] == i - 1 && undo[2] == i
                      && undo[3] == (0x80000000u | edge) && undo[4] == i - 1;
            }
        }
    }
    if (!__all_sync(0xffffffffu, valid)) {
        if (!lane) {
            report[0] = 1;
            report[1] = report[2] = report[3] = 0xffffffffu;
        }
        return;
    }
    if (op != 2) {
        for (unsigned i = lo + lane; i <= hi; i += 32) {
            unsigned* row = arena + 4 + 4 * ((65535u - i) & 65535u);
            unsigned* undo = arena + 262148 + 5 * (i - 1);
            unsigned edge = graph_edge(bits, i);
            unsigned keep = 0u - (unsigned)(op == 0);
            row[0] = undo[0] = i & keep;
            row[1] = undo[1] = undo[4] = (i - 1) & keep;
            row[2] = undo[2] = i & keep;
            row[3] = undo[3] = (0x80000000u | edge) & keep;
            arena[589828 + (i & 65535u)] = (2 * i + edge) & keep;
        }
        __syncwarp(0xffffffffu);
        if (!lane) arena[0] = after;
    }
    if (!lane) {
        report[0] = 0;
        report[1] = after;
        report[2] = hi;
        report[3] = graph_edge(bits, hi);
    }
}
"""


def graph_cases():
    """Independent byte images for dispatch parity, including last-slot damage."""
    source = bytes([0xff]) * 8192
    command = _GRAPH_QUAD.pack
    arena = bytearray(GRAPH_BYTES)
    append = command(0, 0, 1056, 0)
    yield arena.copy(), source, append
    yield arena.copy(), source, command(0, 0, 1057, 0)
    yield arena.copy(), source, command(0, 0, 1056, 1)
    graph_tx(arena, source, append)
    undo = command(1, 1056, 1056, 0)
    for q in (undo, command(2, 1056, 1, 0), command(2, 1056, 33, 0),
              command(2, 1056, 1057, 0), command(1, 1055, 1, 0)):
        yield arena.copy(), source, q
    row, log, ring = graph_offsets(1056)
    arena[log + 19] ^= 128
    yield arena.copy(), source, undo
    arena[log + 19] ^= 128
    for p in (row + 12, log + 12, ring):
        arena[p] ^= 1
    yield arena.copy(), source, undo
    yield arena.copy(), source, command(2, 1056, 1056, 0)
    # Full horizon exercises the head shell and ring slot zero.
    source = bytes(range(256)) * 32
    arena = bytearray(GRAPH_BYTES)
    for j in range(62):
        graph_tx(arena, source, command(0, j * 1056, 1056, 0))
    last = command(0, 65472, 64, 0)
    yield arena.copy(), source, last
    graph_tx(arena, source, last)
    yield arena.copy(), source, command(2, 65536, 65536, 0)
    rollback = command(1, 65536, 64, 0)
    yield arena.copy(), source, rollback
    # Flip each bit at the last touched stamp. All earlier writes must be absent.
    log = graph_offsets(65536)[1]
    for bit in range(160):
        fault = arena.copy()
        fault[log+bit//8] ^= 1 << (bit % 8)
        yield fault, source, rollback

TICK_CUDA = r"""

// Boundary transaction. One whole warp per independent stream.
__device__ __forceinline__ unsigned tx_u16(const unsigned char *p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}
__device__ __forceinline__ int tx_i16(const unsigned char *p) {
    return int(tx_u16(p) ^ 32768u) - 32768;
}
__device__ __forceinline__ unsigned tx_u32(const unsigned char *p) {
    return tx_u16(p) | (tx_u16(p + 2) << 16);
}
__device__ __forceinline__ void tx_store16(unsigned char *p, unsigned v) {
    p[0] = v;
    p[1] = v >> 8;
}
__device__ __forceinline__ void tx_store32(unsigned char *p, unsigned v) {
    tx_store16(p, v);
    tx_store16(p + 2, v >> 16);
}
__device__ __forceinline__ void tx_veto(unsigned *report) {
    if (threadIdx.x == 0) {
        report[0] = 1u;
        report[1] = report[2] = report[3] = ~0u;
    }
}

// One limb per lane, least significant first. Plain ranks use 629 low bits.
__device__ __forceinline__ unsigned tx_rank_limb(
        unsigned long long packet, unsigned lane, bool ecc) {
    unsigned long long pair = __shfl_sync(~0u, packet, lane >> 1);
    unsigned limb = unsigned(pair >> ((lane & 1u) * 32));
    if (ecc) {
        unsigned next = __shfl_down_sync(~0u, limb, 1);
        limb = (limb >> 10) | (next << 22);
        if (lane == 19) limb &= 0x1fffffu;  // remove overall parity
    }
    return lane < 20 ? limb : 0u;
}

// Each stage doubles the length of the high suffix whose residue is known.
// For suffix i, q_i * R + rem_i = limb_i (mod 2^32). R is odd.
template<unsigned R>
__device__ __forceinline__ unsigned tx_divide(unsigned &limb, unsigned lane) {
    unsigned rem = limb % R;
    unsigned weight = unsigned((1ull << 32) % R);
    #pragma unroll
    for (unsigned k = 1; k <= 16; k <<= 1) {
        unsigned high = __shfl_down_sync(~0u, rem, k);
        rem = (rem + (lane + k < 20 ? high * weight : 0u)) % R;
        weight = (weight * weight) % R;
    }
    const unsigned inv = R == 1057 ? 1072725985u : 3237744577u;
    limb = (limb - rem) * inv;
    return rem;  // lane zero has the remainder of the entire integer
}

template<bool compare>
__device__ __forceinline__ bool tx_unpack(
        unsigned limb, unsigned *digits, unsigned lane) {
    bool bad = false;
    #pragma unroll 1
    for (int i = 62; i >= 0; --i) {
        unsigned rem = i == 62 ? tx_divide<65>(limb, lane)
                               : tx_divide<1057>(limb, lane);
        if (lane == 0) {
            if (compare) bad |= digits[i] != rem;
            else digits[i] = rem;
        }
    }
    return __any_sync(~0u, bad || limb != 0);
}

__device__ __forceinline__ unsigned tx_pack(const unsigned *digits, unsigned lane) {
    unsigned limb = 0;
    #pragma unroll 1
    for (int i = 0; i < 63; ++i) {
        unsigned long long t = (unsigned long long)limb * (i == 62 ? 65u : 1057u);
        if (lane == 0) t += digits[i];
        unsigned lo = unsigned(t);
        unsigned prev = __shfl_up_sync(~0u, unsigned(t >> 32), 1);
        unsigned partial = lo + (lane ? prev : 0u);
        // A carry generated in lane i enters i+1, propagating through runs
        // of all-ones partial sums. Generate and propagate masks are disjoint.
        unsigned g = __ballot_sync(~0u, partial < lo);
        unsigned p = __ballot_sync(~0u, partial == ~0u);
        unsigned carry_in = ((p + (g << 1)) ^ p) >> lane;
        limb = partial + (carry_in & 1u);
    }
    return limb;
}

__device__ __forceinline__ unsigned tx_exits(unsigned entry, unsigned w, unsigned v) {
    if (!entry || v > w) return 0;
    if (v <= w - 2) return 3;
    if (v == w) return entry & 2u;
    return ((entry & 1u) << 1) | (entry >> 1);
}
__device__ __forceinline__ unsigned tx_add(unsigned a, unsigned b) {
    unsigned v = a + b;
    return v < 65521u ? v : v - 65521u;
}
__device__ __forceinline__ unsigned tx_sub(unsigned a, unsigned b) {
    return a >= b ? a - b : a + 65521u - b;
}

// Preserve the ordered 374 residue writes. The answer never enters the loan.
__device__ __forceinline__ unsigned tx_read(
        volatile unsigned *r, const unsigned *digits, unsigned target, unsigned y) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            #pragma unroll 1
            for (int i = 0; i < 63; ++i) r[i] = tx_add(r[i], digits[i]);
        }
        #pragma unroll 1
        for (int i = 1; i < 63; ++i) r[i] = tx_add(r[i], r[i - 1]);
        y = pass ? tx_add(y, r[target]) : tx_sub(y, r[target]);
        #pragma unroll 1
        for (int i = 62; i > 0; --i) r[i] = tx_sub(r[i], r[i - 1]);
        if (pass) {
            #pragma unroll 1
            for (int i = 0; i < 63; ++i) r[i] = tx_sub(r[i], digits[i]);
        }
    }
    return y;
}
__device__ __forceinline__ int tx_round(int v) {
    return v < 0 ? -((-v + 512) >> 10) : (v + 512) >> 10;
}
__device__ __forceinline__ bool tx_box(int a, int b, int c) {
    return a >= -1024 && a <= 1024 && b >= -768 && b <= 768 && c >= -256 && c <= 256;
}

extern "C" __global__ void tick(
        const unsigned char *before, const unsigned char *port, const unsigned char *tape,
        unsigned char *candidate, unsigned *report, unsigned mask, unsigned direct, unsigned n) {
    __shared__ unsigned digits[63];
    __shared__ volatile unsigned loan[64];
    const unsigned lane = threadIdx.x;
    const unsigned long long id = blockIdx.x;
    if (id >= n) return;
    before += 96 * id;
    port += 144 * id;
    tape += 128 * id;
    candidate += 96 * id;
    report += 4 * id;
    const bool ecc = (mask & 1u) != 0;
    const unsigned prev = before[90], j = before[91];
    const int a = tx_i16(before + 80), b = tx_i16(before + 82), v = tx_i16(before + 84);
    const unsigned y0 = tx_u16(before + 86), y1 = tx_u16(before + 88);
    if (mask > 15 || direct > 1 || j >= 63 || prev > 1 ||
            tx_u32(port) != j + 1 || tx_u32(port + 4) != prev ||
            tx_u32(before + 92) || tx_u32(port + 140) || tx_u16(tape + 126) ||
            !tx_box(a, b, v) || ((j <= 21 || !(mask & 8u)) && v != 0) ||
            y0 >= 65521u || y1 >= 65521u) return tx_veto(report);

    unsigned long long packet = 0;
    if (lane < 10) {
        const unsigned char *p = before + 8 * lane;
        packet = tx_u32(p) | ((unsigned long long)tx_u32(p + 4) << 32);
    }
    unsigned corrected = 0;
    if (ecc) {
        packet = correct_lane(packet, corrected);
        unsigned fresh = check_lane(packet);
        if (corrected > 1 || fresh) return tx_veto(report);
    }
    unsigned limb = tx_rank_limb(packet, lane, ecc);
    if (__any_sync(~0u, lane == 19 && (limb >> 21))) return tx_veto(report);
    if (tx_unpack<false>(limb, digits, lane)) return tx_veto(report);
    __syncwarp();

    // 32 ordinary port words plus the extra word following lane 31.
    unsigned w = tx_u32(port + 8 + 4 * lane);
    unsigned extra = tx_u32(port + 136);
    if (__any_sync(~0u, j == 62 && ((lane >= 2 && w) || extra))) return tx_veto(report);
    unsigned carry = __shfl_up_sync(~0u, w, 1) >> 31;
    unsigned count = __popc(w & ((w << 1) | (lane ? carry : prev)));
    if (lane == 31) count += __popc(extra & ((extra << 1) | (w >> 31)));
    unsigned second = __shfl_sync(~0u, w, 1);
    unsigned last = (j == 62 ? second : extra) >> 31;
    #pragma unroll
    for (int k = 16; k; k >>= 1) count += __shfl_xor_sync(~0u, count, k);

    bool bad = false;
    unsigned prefix = 0;
    if (lane == 0) {
        unsigned possible = 1;
        #pragma unroll 1
        for (unsigned i = 0; i < 63; ++i) {
            if (i < j) {
                possible = tx_exits(possible, 1056, digits[i]);
                prefix = tx_add(prefix, digits[i]);
            } else bad |= digits[i] != 0;
        }
        bad |= !(possible & (1u << prev));
        bad |= !(tx_exits(1u << prev, j == 62 ? 64 : 1056, count) & (1u << last));
        digits[j] = count;
        prefix = tx_add(prefix, count);
    }
    if (__any_sync(~0u, bad)) return tx_veto(report);
    __syncwarp();

    // Build a fresh rank, synthesize the check bits, then independently
    // decompose the outgoing packet and compare every intended digit.
    limb = tx_pack(digits, lane);
    if (__any_sync(~0u, (lane > 19 && limb) || (lane == 19 && (limb >> 21))))
        return tx_veto(report);
    if (ecc) {
        unsigned lower = __shfl_up_sync(~0u, limb, 1);
        limb = (limb << 10) | (lane ? lower >> 22 : 0u);
    }
    unsigned low = __shfl_sync(~0u, limb, 2 * (lane & 15u));
    unsigned high = __shfl_sync(~0u, limb, 2 * (lane & 15u) + 1);
    packet = lane < 10 ? low | ((unsigned long long)high << 32) : 0ull;
    if (ecc) {
        unsigned parity = check_lane(packet);
        unsigned checks = parity & 1023u;
        if (lane == 0) packet |= checks;
        if (lane == 9)
            packet |= (unsigned long long)(((parity >> 10) ^ __popc(checks)) & 1u) << 63;
        if (check_lane(packet)) return tx_veto(report);
    }
    unsigned trial = tx_rank_limb(packet, lane, ecc);
    if (tx_unpack<true>(trial, digits, lane)) return tx_veto(report);

    unsigned y = tx_add(y0, prefix);
    if ((mask & 4u) && !direct) {
        unsigned t0 = tx_u16(tape + 2 * lane), t1 = tx_u16(tape + 64 + 2 * lane);
        unsigned o0 = t0 >= 65521u, o1 = t1 >= 65521u;
        loan[lane] = t0 - 65521u * o0;
        loan[lane + 32] = t1 - 65521u * o1;
        __syncwarp();
        if (lane == 0) {
            y = tx_read(loan, digits, j, y0);
            bad |= tx_sub(y, y0) != prefix;
        }
        __syncwarp();
        bad |= loan[lane] + 65521u * o0 != t0 || loan[lane + 32] + 65521u * o1 != t1;
    }

    unsigned h = (mask & 4u) && a + b >= 0;
    unsigned swap_bits = (y ^ y1) & (0u - h);
    unsigned u = y ^ swap_bits, t = y1 ^ swap_bits;
    int na = 0, nb = 0, nv = 0;
    if (lane == 0) {
        int s = 2 * int(u & 1u) - 1, z = 2 * int((u ^ t) & 1u) - 1;
        int c = (mask & 2u) ? 16 * s : 0;
        int e = ((mask & 8u) && j >= 21) ? 16 : 0;
        int feedback = -257 * a + 1024 * s;
        bad |= !arrow_ok(1023, c, e, 512);
        bad |= feedback < -258 * 1024 || feedback > 258 * 1024;
        na = tx_round(1023 * a + 1024 * s);
        nb = tx_round(c * a + 512 * b + 256 * 1024 * z);
        nv = tx_round(e * a + 512 * v);
        bad |= !tx_box(na, nb, nv);
        bad |= 1ll * na * na + 1ll * nb * nb + 1ll * nv * nv > 2ll * 1024 * 1024;
    }
    if (__any_sync(~0u, bad)) return tx_veto(report);

    // No candidate store precedes the last vote. Publish after kernel completion.
    if (lane < 10) {
        tx_store32(candidate + 8 * lane, unsigned(packet));
        tx_store32(candidate + 8 * lane + 4, unsigned(packet >> 32));
    }
    if (lane == 0) {
        tx_store16(candidate + 80, na);
        tx_store16(candidate + 82, nb);
        tx_store16(candidate + 84, nv);
        tx_store16(candidate + 86, u);
        tx_store16(candidate + 88, t);
        candidate[90] = last;
        candidate[91] = j + 1;
        tx_store32(candidate + 92, 0u);
        report[0] = 0u;
        report[1] = tx_sub(y, y0);
        report[2] = h;
        report[3] = corrected;
    }
}
"""

_BASE = r"""
__device__ __constant__ unsigned long long ecc_masks[100] = { @MASKS@ };
__device__ __constant__ unsigned short ecc_location[1024] = { @LOCATION@ };

// All 32 lanes participate. Lanes 10..31 supply zero and index a safe entry.
__device__ __forceinline__ unsigned check_lane(unsigned long long w) {
    unsigned lane = threadIdx.x;
    unsigned i = lane & (0u - (unsigned)(lane < 10));
    unsigned s = (__popcll(w) & 1u) << 10;
    #pragma unroll
    for (int b = 0; b < 10; ++b)
        s |= (__popcll(w & ecc_masks[10 * b + i]) & 1u) << b;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        s ^= __shfl_xor_sync(0xffffffffu, s, offset);
    return s;
}

__device__ __forceinline__ unsigned long long correct_lane(
        unsigned long long w, unsigned &status) {
    unsigned t = check_lane(w);
    unsigned syn = t & 1023u, odd = t >> 10;
    unsigned position = ecc_location[syn];
    unsigned fix = odd & (unsigned)(position < 640);
    unsigned reject = (unsigned)(t != 0) & (fix ^ 1u);
    status = fix | (reject << 1);
    unsigned hit = fix & (unsigned)((position >> 6) == threadIdx.x);
    return w ^ ((unsigned long long)hit << (position & 63u));
}

extern "C" __global__ void ecc(const unsigned long long *src,
        unsigned long long *dst, unsigned *flags, unsigned n) {
    unsigned id = blockIdx.x, lane = threadIdx.x;
    if (id >= n) return;
    unsigned long long i = 10ull * id + lane;
    unsigned long long w = lane < 10 ? src[i] : 0ull;
    unsigned status;
    w = correct_lane(w, status);
    if (lane < 10 && status < 2) dst[i] = w;
    if (!lane) flags[id] = status;
}

// Shared fixed-point test. Invalid operands always clear the entire report.
__device__ __forceinline__ bool guard_eval(int kind,
        long long a, long long b, long long c, long long d,
        long long den, long long floor_num, long long divisor,
        long long &p, long long &q, long long &num) {
    p = q = num = 0;
    long long lim = 2 * den;
    if ((unsigned)kind > 1 || den < 1 || den > 4096 ||
            floor_num < 0 || floor_num > 32 || divisor < 1 || divisor > 32 ||
            a < -lim || a > lim || b < -lim || b > lim ||
            c < -lim || c > lim || d < -lim || d > lim) return false;
    long long r = den * den;
    p = r - a * a;
    q = r - d * d;
    if (kind) {
        num = 4 * (p * q - r * (b * b + c * c));
    } else {
        p -= c * c;
        q -= b * b;
        long long h = a * b + c * d;
        num = 4 * (p * q - h * h);
    }
    return p > 0 && q > 0 && num * divisor > floor_num * r * r;
}

__device__ __forceinline__ bool arrow_ok(int a, int c, int e, int d) {
    long long p, q, num;
    return guard_eval(1, a, c, e, d, 1024, 0, 1, p, q, num);
}

extern "C" __global__ void guard_rows(const int *v, long long *out, unsigned n) {
    unsigned long long i = blockIdx.x * 32ull + threadIdx.x;
    if (i >= n) return;
    v += i * 8;
    out += i * 4;
    long long p, q, num;
    bool pass = guard_eval(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], p, q, num);
    out[0] = p;
    out[1] = q;
    out[2] = num;
    out[3] = pass;
}
""".replace("@MASKS@", ",".join(f"0x{value:016x}ull" for row in LANE_MASKS for value in row)
            ).replace("@LOCATION@", ",".join(map(str, LOC)))


TRITON_SOURCE = r"""
import triton
import triton.language as tl


@triton.jit
def guard_triton(v, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    base = v + i * 8
    kind = tl.load(base, active, other=0)
    a = tl.load(base + 1, active, other=0).to(tl.int64)
    b = tl.load(base + 2, active, other=0).to(tl.int64)
    c = tl.load(base + 3, active, other=0).to(tl.int64)
    d = tl.load(base + 4, active, other=0).to(tl.int64)
    den = tl.load(base + 5, active, other=0).to(tl.int64)
    floor_num = tl.load(base + 6, active, other=0).to(tl.int64)
    divisor = tl.load(base + 7, active, other=0).to(tl.int64)
    lim = den * 2
    valid = ((kind >= 0) & (kind <= 1) & (den >= 1) & (den <= 4096)
             & (floor_num >= 0) & (floor_num <= 32) & (divisor >= 1) & (divisor <= 32)
             & (a >= -lim) & (a <= lim) & (b >= -lim) & (b <= lim)
             & (c >= -lim) & (c <= lim) & (d >= -lim) & (d <= lim))
    # Mask before multiplication. Both arms of tl.where may be evaluated.
    a = tl.where(valid, a, 0)
    b = tl.where(valid, b, 0)
    c = tl.where(valid, c, 0)
    d = tl.where(valid, d, 0)
    den = tl.where(valid, den, 0)
    floor_num = tl.where(valid, floor_num, 0)
    divisor = tl.where(valid, divisor, 0)
    r = den * den
    p = r - a * a - tl.where(kind == 0, c * c, 0)
    q = r - d * d - tl.where(kind == 0, b * b, 0)
    h = a * b + c * d
    cost = tl.where(kind == 0, h * h, r * (b * b + c * c))
    num = (p * q - cost) * 4
    accept = valid & (p > 0) & (q > 0) & (num * divisor > floor_num * r * r)
    dest = out + i * 4
    tl.store(dest, p, active)
    tl.store(dest + 1, q, active)
    tl.store(dest + 2, num, active)
    tl.store(dest + 3, accept.to(tl.int64), active)
"""


TILE_CUDA = r"""
__device__ __forceinline__ int grid_q(int v) {
    return v<0 ? -((-v+512)/1024) : (v+512)/1024;
}
extern "C" __global__ void expand_tile(const int *src, const int *req, int *dst,
        unsigned *status, unsigned w, unsigned n) {
    unsigned batch=blockIdx.x, lane=threadIdx.x;
    if (batch>=n) return;
    if (w<1 || w>256) { if (!lane) status[batch]=1; return; }
    src+=(4+4*w)*batch; req+=(4+8*w)*batch; dst+=(4+4*w)*batch;
    int t=src[0], live=src[1], birth=req[1];
    bool ok=t>=0 && t<2147483647 && t==req[0] && src[2]==(int)w &&
        req[2]==(int)w && !src[3] && !req[3] && (live==0 || live==1) &&
        (birth==0 || birth==1) && !(live && birth);
    for(unsigned i=lane; i<w; i+=32) {
        const int *x=src+4+4*i, *p=req+4+8*i;
        long long s=p[2], d=p[3];
        ok=ok && p[0]==768 && !p[1] && !p[5] && !p[6] && !p[7] &&
            p[4]>=-256 && p[4]<=256 && x[0]>=-1024 && x[0]<=1024 &&
            x[1]>=-1024 && x[1]<=1024 && (s<0?-s:s)+(d<0?-d:d)<=1024 &&
            (live || (!x[1] && !x[2] && x[3]==512)) &&
            (birth || (s==x[2] && d==x[3])) && arrow_ok(768,(int)s,0,(int)d);
    }
    bool pass=__all_sync(0xffffffffu,ok);
    if (pass) {
        for(unsigned i=lane; i<w; i+=32) {
            const int *x=src+4+4*i, *p=req+4+8*i;
            int *y=dst+4+4*i;
            y[0]=grid_q(768*x[0])+p[4]; y[1]=grid_q(p[2]*x[0]+p[3]*x[1]);
            y[2]=p[2]; y[3]=p[3];
        }
        if (!lane) { dst[0]=t+1; dst[1]=live|birth; dst[2]=w; dst[3]=0; }
    }
    if (!lane) status[batch]=!pass;
}
"""
CUDA_SOURCE = _BASE + TICK_CUDA + GRAPH_CUDA + TILE_CUDA


def _check(ok, message):
    if not ok:
        raise RuntimeError(message)


def _geometry(name, scalars):
    """Row sizes in bytes, in kernel argument order."""
    if name == "tick" and len(scalars) == 2:
        return (96, 144, 128, 96, 16)
    if name == "expand_tile" and len(scalars) == 1:
        w, = scalars
        _check(1 <= w <= 256, "unsupported tile width")
        return (16+16*w, 16+32*w, 16+16*w, 4)
    if not scalars:
        return {"graph_tx": (GRAPH_BYTES, 8192, 16, 16),
                "ecc": (80, 80, 4), "guard_rows": (32, 32),
                "guard_triton": (32, 32)}[name]
    raise ValueError("invalid launch signature")


def _guard_environment():
    active = any(key.endswith("_RESOURCE_GUARD_ACTIVE") and val == "1"
                 for key, val in os.environ.items())
    return active and any(key.endswith("_RESOURCE_GUARD_LOCK") and val
                          for key, val in os.environ.items())


class Device:
    """PyTorch owns every byte. CuPy supplies NVRTC and zero-copy pointer views."""

    def __init__(self, source_dir):
        _check(os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() and _guard_environment(),
               "device disabled or host guard missing")
        import importlib.util
        import torch
        _check(torch.cuda.is_available(), "PyTorch reports no CUDA device")
        _check(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8, 9)
               and "4060" in torch.cuda.get_device_name(0), "require one visible SM_89 RTX 4060")
        _check(sys.byteorder == "little", "require little-endian host")
        torch.cuda.set_device(0)
        self.torch = torch
        self.stream = torch.cuda.current_stream(0)
        import cupy as cp
        cp.cuda.Device(0).use()
        self.cp = cp
        self.foreign = (cp.cuda.ExternalStream(self.stream.cuda_stream, device_id=0)
                        if self.stream.cuda_stream else cp.cuda.Stream.null)
        self.module = cp.RawModule(code=CUDA_SOURCE, backend="nvrtc", options=("--std=c++17",))
        self.raw = {name: self.module.get_function(name) for name in
                    ("tick", "graph_tx", "ecc", "guard_rows", "expand_tile")}
        # Triton's JIT needs real source lines for inspection and cache keys.
        path = Path(source_dir) / "integer_guard.py"
        path.write_text(TRITON_SOURCE, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_integer_guard", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.triton = mod.guard_triton

    def put(self, payload):
        t = self.torch
        return t.frombuffer(bytearray(payload), dtype=t.uint8).to("cuda:0")

    def blank(self, size):
        return self.torch.full((size,), 165, device="cuda:0", dtype=self.torch.uint8)

    @staticmethod
    def get(tensor):
        return tensor.cpu().numpy().tobytes()

    def bind(self, name, n, buffers, *scalars):
        """Return a reusable, stream-bound zero-copy PyTorch launch."""
        t, cp = self.torch, self.cp
        _check(type(n) is int and 1 <= n <= 1 << 20 and all(
            type(x) is int and 0 <= x < 1 << 32 for x in scalars), "launch range")
        spans = []
        for buf, step in zip(buffers, _geometry(name, scalars), strict=True):
            _check(buf.device == t.device("cuda:0") and buf.is_contiguous()
                   and buf.dtype == t.uint8 and buf.numel() == step*n
                   and buf.data_ptr() % 16 == 0, "bad buffer geometry")
            start = buf.data_ptr()
            end = start+buf.numel()
            _check(all(end <= a or b <= start for a, b in spans), "overlapping buffers")
            spans.append((start, end))
        blocks = (n+31)//32 if name.startswith("guard_") else n
        if name == "guard_triton":
            v, out = buffers[0].view(t.int32), buffers[1].view(t.int64)

            def call():
                _check(t.cuda.current_stream(0) == self.stream, "stream changed")
                return self.triton[(blocks,)](v, out, n, BLOCK=32, num_warps=1)
            return call

        def as_view(buf):
            mem = cp.cuda.UnownedMemory(buf.data_ptr(), buf.numel(), buf, device_id=0)
            return cp.ndarray((buf.numel(),), dtype=cp.uint8,
                              memptr=cp.cuda.MemoryPointer(mem, 0))

        args = tuple(as_view(b) for b in buffers) + tuple(cp.uint32(s) for s in (*scalars, n))
        fn = self.raw[name]

        def launch():
            _check(t.cuda.current_stream(0) == self.stream, "stream changed")
            with self.foreign:
                fn((blocks,), (32,), args)
        return launch

    def stage(self, name, n, inputs, *scalars):
        """Synchronously check a batch against a sentinel-filled private output."""
        sizes = _geometry(name, scalars)
        buffers = [self.put(v) for v in inputs]
        buffers.extend(self.blank(z*n) for z in sizes[len(inputs):])
        self.bind(name, n, buffers, *scalars)()
        images = [self.get(b) for b in buffers]
        for i, original in enumerate(inputs):
            if name != "graph_tx" or i:
                _match(name + " read-only input", images[i], original)
        return images[0 if name == "graph_tx" else len(inputs):]


def _match(label, actual, expected):
    if actual != expected:
        index = next((i for i, (x, y) in enumerate(zip(actual, expected)) if x != y),
                     min(len(actual), len(expected)))
        raise ArithmeticError(f"{label} mismatch at byte {index}")


class PackedCPU:
    """Exercise the same packed argument lists, row strides and publication protocol."""

    stage = Device.stage
    put = staticmethod(bytearray)
    get = staticmethod(bytes)

    @staticmethod
    def blank(size):
        return bytearray([165])*size

    def bind(self, name, n, buffers, *scalars):
        sizes = _geometry(name, scalars)
        _check(n > 0 and len(set(map(id, buffers))) == len(sizes) and
               all(type(b) is bytearray and len(b) == n*s
                   for b, s in zip(buffers, sizes, strict=True)), "CPU buffer geometry")
        def run():
            for i in range(n):
                def read(j):
                    return bytes(buffers[j][i*sizes[j]:(i+1)*sizes[j]])

                def write(j, data):
                    _check(len(data) == sizes[j], "ABI size changed")
                    buffers[j][i*sizes[j]:(i+1)*sizes[j]] = data

                if name == "ecc":
                    word, status = repair(read(0))
                    if status < 2:
                        write(1, word)
                    write(2, status.to_bytes(4, "little"))
                elif name.startswith("guard_"):
                    write(1, GUARD_OUT.pack(*guard(GUARD_IN.unpack(read(0)))))
                elif name == "tick":
                    b, msg = wire_tick(read(0), read(1), scalars[0], read(2), scalars[1])
                    if msg != REJECT:
                        write(3, b)
                    write(4, msg)
                elif name == "expand_tile":
                    b, veto = tile_step(read(0), read(1))
                    if not veto:
                        write(2, b)
                    write(3, veto.to_bytes(4, "little"))
                elif name == "graph_tx":
                    image = buffers[0] if n == 1 else bytearray(read(0))
                    msg = graph_tx(image, read(1), read(2))
                    if n > 1 and msg != REJECT:
                        write(0, image)
                    write(3, msg)
                else:
                    raise ValueError(name)
        return run


class TileBank:
    """Publish one complete expansion image by an owner-locked reference swap."""

    def __init__(self, width, device=None):
        import threading
        self._width = width
        self._active = tile_start(width)
        self._device = device
        self._lock = threading.Lock()

    def snapshot(self):
        with self._lock:
            return self._active

    def commit(self, request):
        with self._lock:
            if type(request) is not bytes or len(request) != 16+32*self._width:
                return False
            if self._device:
                staged, flag = self._device.stage("expand_tile", 1, (self._active, request),
                                                  self._width)
                if flag != bytes(4):
                    return False
            else:
                staged, veto = tile_step(self._active, request)
                if veto:
                    return False
            self._active = staged
            return True


class HybridStream:
    """Exclusive owner of a trusted input frame and a coupled shell + boundary.

    The trusted state shadow is outside the substitution channel. A consumer
    may obtain a snapshot only after both steps have succeeded.
    """

    def __init__(self, bits, device=None):
        import threading
        if type(bits) is not bytes or len(bits) != 8192:
            raise ValueError("expected 65536 trusted input bits")
        self._bits, self._device = bits, device
        self._state = START
        self._lock = threading.Lock()
        self._arena = (bytearray(GRAPH_BYTES) if device is None else device.put(bytes(GRAPH_BYTES)))
        self._authority = None if device is None else device.put(bits)
        self._failed = False

    def snapshot(self):
        with self._lock:
            _check(not self._failed, "quarantined stream")
            data = self._device.get(self._arena) if self._device else bytes(self._arena)
            return self._state, data

    def advance(self, observed=None):
        with self._lock:
            _check(not self._failed, "quarantined stream")
            prior = self._state
            j = prior[91]
            if j >= 63:
                return REJECT
            frame = prior if observed is None else observed
            if (type(frame) is not bytes or len(frame) != 96 or frame[80:] != prior[80:] or
                    (int.from_bytes(frame[:80], "little") ^
                     int.from_bytes(prior[:80], "little")).bit_count() > 1):
                return REJECT
            offset, width = j*1056, WIDTHS[j]
            payload = self._bits[offset//8:(offset+width)//8]
            port = _PORT.pack(j+1, prior[90]) + payload.ljust(136, b"\0")
            request = REPORT.pack(0, offset, width, 0)
            device = self._device
            # An asynchronous runtime failure may leave the arena indeterminate.
            # Quarantine on any exception, including interrupted publication.
            self._failed = True
            if device:
                candidate, msg = device.stage("tick", 1, (frame, port, TAPE), 15, 0)
            else:
                candidate, msg = wire_tick(frame, port, 15)
            if msg == REJECT:
                self._failed = False
                return REJECT
            _check(msg[:4] == bytes(4), "unexpected wire status")
            if device:
                out = device.blank(16)
                device.bind("graph_tx", 1, (self._arena, self._authority,
                                            device.put(request), out))()
                status = device.get(out)
            else:
                status = graph_tx(self._arena, self._bits, request)
            if status == REJECT:
                self._failed = False
                return REJECT
            end = offset+width
            _match("commit", status, REPORT.pack(0, end, end, _graph_edge(self._bits, end)))
            self._state = candidate
            self._failed = False
            return msg


def _chunks(it, limit):
    from itertools import islice
    it = iter(it)
    while batch := list(islice(it, limit)):
        yield batch


def verify_dispatch(dev, watchdog):
    """Compare every output byte, untouched candidate, status and read-only argument."""
    from collections import defaultdict
    sentinel = bytes([165])
    u32 = Struct("<I")
    count = 0
    for batch in _chunks(ecc_vectors(), 8192):
        dst, flags = dev.stage("ecc", len(batch), (b"".join(batch),))
        expected = [repair(v) for v in batch]
        _match("ecc", dst, b"".join(w if s != 2 else sentinel*80 for w, s in expected))
        _match("ecc flags", flags, b"".join(u32.pack(s) for _, s in expected))
        count += len(batch)
        watchdog()
    rows = list(guard_vectors())
    source = b"".join(GUARD_IN.pack(*v) for v in rows)
    expected = b"".join(GUARD_OUT.pack(*guard(v)) for v in rows)
    for name in ("guard_rows", "guard_triton"):
        (out,) = dev.stage(name, len(rows), (source,))
        _match(name, out, expected)
    groups = defaultdict(list)
    for b, p, m, tape, d in wire_vectors():
        groups[m, d].append((b, p, tape))
    for (mask, direct), batch in groups.items():
        inputs = tuple(b"".join(col) for col in zip(*batch))
        outputs = dev.stage("tick", len(batch), inputs, mask, direct)
        pairs = [wire_tick(b, p, mask, t, direct) for b, p, t in batch]
        _match("tick", outputs[0], b"".join(s if r != REJECT else sentinel*96 for s, r in pairs))
        _match("report", outputs[1], b"".join(r for s, r in pairs))
    tiles = defaultdict(list)
    for width, state, plan in tile_vectors():
        tiles[width].append((state, plan))
    for width, batch in tiles.items():
        args = tuple(b"".join(col) for col in zip(*batch))
        dst, flags = dev.stage("expand_tile", len(batch), args, width)
        pairs = [tile_step(*p) for p in batch]
        _match("expansion", dst, b"".join(s if not v else sentinel*len(s) for s, v in pairs))
        _match("expansion veto", flags, b"".join(u32.pack(v) for s, v in pairs))
    for w in TILE_WIDTHS:
        live, oracle = TileBank(w, dev), TileBank(w)
        for epoch in range(8):
            plan = tile_plan(w, epoch, 3)
            _check(live.commit(plan) and oracle.commit(plan), "staging failed")
            _check(not live.commit(plan) and live.snapshot() == oracle.snapshot(), "stale plan")
    graph_count = 0
    for image, bits, req in graph_cases():
        graph_count += 1
        got, read_bits, read_req, msg = dev.stage("graph_tx", 1, (image, bits, req))
        expected = graph_tx(image, bits, req)
        _match("graph report", msg, expected)
        _match("graph image", got, image)
        watchdog()
    bits = b"".join(port[8:8+w//8] for port, w in zip(ports(), WIDTHS, strict=True))
    cpu, gpu = HybridStream(bits), HybridStream(bits, dev)
    for j in range(63):
        before = cpu._state
        if j == 21:
            for err in (3, 1027, (1 << 639) | 1027):
                damaged = (int.from_bytes(before, "little") ^ err).to_bytes(96, "little")
                _check(gpu.advance(damaged) == cpu.advance(damaged) == REJECT
                       and gpu.snapshot() == cpu.snapshot(), "coupled growth veto")
        observed = bytes([before[0] ^ 1]) + before[1:]
        _check(gpu.advance(observed) == cpu.advance(observed) != REJECT and
               gpu._state == cpu._state, "coupled state")
    _check(cpu.snapshot() == gpu.snapshot(), "coupled full shell")
    watchdog()
    return dict(ecc=count, guards_per_backend=len(rows), wire=sum(map(len, groups.values())),
                tiles=sum(map(len, tiles.values())), graph=graph_count, coupled=63, discrepancies=0)


class Monitor:
    """NVML device-wide samples. Abandon a run on telemetry loss or a resource veto."""

    def __init__(self, nv):
        self.nv = nv
        _check(nv.nvmlDeviceGetCount() == 1, "require one physical GPU for NVML attribution")
        self.handle = nv.nvmlDeviceGetHandleByIndex(0)
        self.driver = str(nv.nvmlSystemGetDriverVersion())

    def sample(self):
        from time import monotonic_ns
        nv, h = self.nv, self.handle
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        _check(mem.free >= 1 << 30 and temp < 85, "VRAM reserve or temperature veto")
        _check(all(proc.pid == os.getpid() for proc in nv.nvmlDeviceGetComputeRunningProcesses(h)),
               "competing CUDA process")
        return dict(time_ns=monotonic_ns(), power_mW=nv.nvmlDeviceGetPowerUsage(h),
                    gpu_C=temp, used_B=mem.used, free_B=mem.free,
                    sm_MHz=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    mem_MHz=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                    busy_pct=nv.nvmlDeviceGetUtilizationRates(h).gpu)


ARMS = ((15, 0), (15, 1), (7, 0), (13, 0), (14, 0), (11, 0))


def schedule(length):
    """Yield independent segment starts, full port bytes and logical event count."""
    if type(length) is not int or not 4096 <= length <= 262144:
        raise ValueError("invalid horizon")
    sequence = tuple(ports())
    while length:
        for j, (width, port) in enumerate(zip(WIDTHS, sequence, strict=True)):
            taken = min(length, width)
            if taken < width:
                value = int.from_bytes(port[8:], "little") & ((1 << taken)-1)
                port = port[:8] + value.to_bytes(136, "little")
            yield j == 0, port, taken
            length -= taken
            if not length:
                return


def expected_trace(steps, mask, direct):
    trace = []
    for first, port, _ in steps:
        if first:
            state = START
        state, msg = wire_tick(state, port, mask, TAPE, direct)
        _check(msg != REJECT, "CPU reference trace vetoed")
        trace.append((state, msg))
    return trace


def _elapsed_ns(begin, end):
    # Device event API returns milliseconds. Never used for a correctness claim.
    a, b = begin.elapsed_time(end).as_integer_ratio()
    ns = (a*1000000+b//2)//b
    _check(ns > 0, "zero event interval")
    return ns


def _summary(times, work):
    ordered = sorted(times)
    median = ordered[(len(times)-1)//2]
    return dict(samples_ns=times, p50_ns=median, p95_ns=ordered[(95*len(times)-1)//100],
                units_per_s=work*1000000000//median)


def benchmark(dev, mon, batch, length, warmups, repeats):
    """Private trace replay. No consumer sees a suffix before every byte passes."""
    from time import perf_counter_ns
    t = dev.torch
    t.cuda.reset_peak_memory_stats()
    steps = list(schedule(length))
    n = len(steps)
    images = (START*batch, TAPE*batch, b"".join(port*batch for _, port, _ in steps))
    host = [t.frombuffer(bytearray(buf), dtype=t.uint8) for buf in images]
    seed, loan, packets = [dev.blank(len(buf)) for buf in images]
    states, reports = dev.blank(n*batch*96), dev.blank(n*batch*16)
    expected, launches = {}, {}
    for arm in ARMS:
        trace = expected_trace(steps, *arm)
        expected[arm] = tuple(b"".join(buf*batch for buf in col) for col in zip(*trace))
        calls = []
        prev = seed
        for j, (first, _, _) in enumerate(steps):
            def row(buf, size):
                return buf[j*batch*size:(j+1)*batch*size]
            dst = row(states, 96)
            calls.append(dev.bind("tick", batch, (seed if first else prev, row(packets, 144),
                                                   loan, dst, row(reports, 16)), *arm))
            prev = dst
        launches[arm] = calls
    _check(expected[15, 1] == expected[15, 0], "matched direct route mismatch")
    begin, end = (t.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {arm: ([], [], []) for arm in ARMS}
    for iteration in range(warmups+repeats):
        shift = iteration % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            sample0 = mon.sample()
            states.fill_(165)
            reports.fill_(165)
            dev.stream.synchronize()
            start = perf_counter_ns()
            for dst, src in zip((seed, loan, packets), host, strict=True):
                dst.copy_(src)
            begin.record(dev.stream)
            for call in launches[arm]:
                call()
            end.record(dev.stream)
            end.synchronize()
            _match("timed state", dev.get(states), expected[arm][0])
            _match("timed report", dev.get(reports), expected[arm][1])
            for buf, original in zip((seed, loan, packets), images, strict=True):
                _match("timed read-only", dev.get(buf), original)
            elapsed = perf_counter_ns()-start
            sample1 = mon.sample()
            if iteration >= warmups:
                gpu, host_ns, samples_nv = samples[arm]
                gpu.append(_elapsed_ns(begin, end))
                host_ns.append(elapsed)
                samples_nv.append((sample0, sample1))
    for (mask, direct), (device_ns, host_ns, readings) in samples.items():
        yield dict(profile="boundary", mask=mask, direct=direct, batch=batch,
                   events_per_row=length, launches=n, warmups=warmups, unit="logical events",
                   padded_events_per_row=sum(WIDTHS[port[0]-1] for _, port, _ in steps),
                   allocated_peak_B=t.cuda.max_memory_allocated(),
                   reserved_peak_B=t.cuda.max_memory_reserved(), nvml=readings,
                   device=_summary(device_ns, length*batch), end_to_end=_summary(host_ns, length*batch))


def primitive_benchmark(dev, mon, batch, warmups, repeats):
    """Preallocated operator timings with exact device checks outside each interval."""
    t = dev.torch
    start, stop = (t.cuda.Event(enable_timing=True) for _ in range(2))

    def run(profile, calls, audit, outputs):
        times, readings = [], []
        for j in range(warmups+repeats):
            a = mon.sample()
            t.cuda.reset_peak_memory_stats()
            for tensor in outputs:
                tensor.fill_(165)
            start.record(dev.stream)
            for call in calls:
                call()
            stop.record(dev.stream)
            stop.synchronize()
            audit()
            b = mon.sample()
            if j >= warmups:
                times.append(_elapsed_ns(start, stop))
                readings.append((a, b))
        return dict(profile=profile, batch=batch, warmups=warmups, unit="stream operations",
                    device=_summary(times, batch), nvml=readings,
                    allocated_peak_B=t.cuda.max_memory_allocated(),
                    reserved_peak_B=t.cuda.max_memory_reserved())

    t.cuda.reset_peak_memory_stats()
    clean = next(ecc_vectors())
    for status, error in enumerate((0, 1, 3)):
        src = bytes([clean[0] ^ error]) + clean[1:]
        data, dst, flags = dev.put(src*batch), dev.blank(80*batch), dev.blank(4*batch)
        expected, flag = repair(src)
        _check(status == flag, "ECC microbenchmark fixture")
        want = (expected if flag < 2 else bytes([165])*80)*batch
        call = dev.bind("ecc", batch, (data, dst, flags))

        def audit_ecc():
            _match("ECC", dev.get(dst), want)
            _match("ECC status", dev.get(flags), Struct("<I").pack(flag)*batch)
        yield run(f"ecc_{flag}", [call], audit_ecc, (dst, flags))

    vector = (1, 1023, -16, 16, 512, 1024, 0, 1)
    v = dev.put(GUARD_IN.pack(*vector)*batch)
    expected = GUARD_OUT.pack(*guard(vector))*batch
    for name in ("guard_rows", "guard_triton"):
        out = dev.blank(32*batch)
        call = dev.bind(name, batch, (v, out))
        yield run(name, [call], lambda: _match(name, dev.get(out), expected), (out,))

    for birth in (0, 1):
        state, plan = tile_start(64), tile_plan(64, 0, birth)
        after, veto = tile_step(state, plan)
        result, flags = dev.blank(len(state)*batch), dev.blank(4*batch)
        call = dev.bind("expand_tile", batch, (dev.put(state*batch), dev.put(plan*batch),
                                               result, flags), 64)

        def audit_tile():
            _match("expanded", dev.get(result), after*batch)
            _match("tile flag", dev.get(flags), Struct("<I").pack(veto)*batch)
        yield run("birth" if not birth else "dormant", [call], audit_tile, (result, flags))

    empty, bits = bytes(GRAPH_BYTES), bytes([255])*8192
    arena, authority = dev.put(empty*batch), dev.put(bits*batch)
    ref = bytearray(empty)
    calls, checks = [], []
    for req in (REPORT.pack(0, 0, 1056, 0), REPORT.pack(2, 1056, 513, 0),
                REPORT.pack(1, 1056, 1056, 0)):
        msg = dev.blank(16*batch)
        checks.append((msg, graph_tx(ref, bits, req)*batch))
        calls.append(dev.bind("graph_tx", batch, (arena, authority, dev.put(req*batch), msg)))

    def audit_graph():
        for msg, expected in checks:
            _match("shell report", dev.get(msg), expected)
        _match("shell restore", dev.get(arena), empty*batch)
    yield run("append_lookup_rollback", calls, audit_graph, [msg for msg, _ in checks])


def cpu_verify():
    runpy.run_path(str(Path(__file__).with_name("verify_hybrid_kernel_abi.py")), run_name="__main__")


def gpu_bench(args):
    import json
    import tempfile

    def emit(**row):
        print(json.dumps(row, sort_keys=True), flush=True)

    _check(os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() not in ("", "-1"),
           "CUDA visibility disabled. Refusing any device probe.")
    if not args.under_guard:
        script = Path(__file__).resolve()
        guard_path = (Path(args.guard).resolve() if args.guard else
                      next((p/"scripts"/"host_resource_guard.py" for p in script.parents
                            if (p/"scripts"/"host_resource_guard.py").is_file()), None))
        _check(guard_path and guard_path.is_file(), "supply --guard PATH to host_resource_guard.py")
        os.execv(sys.executable, [sys.executable, "-I", "-B", str(guard_path),
                 "--require-gpu-idle", "--timeout-seconds", "3600", "--exec", "--",
                 sys.executable, "-B", str(script), *sys.argv[1:], "--under-guard"])
    _check(_guard_environment(), "host guard missing")
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        cpu_verify()
    import torch
    _check(torch.cuda.is_available(), "PyTorch reports no CUDA device")
    import pynvml as nv
    nv.nvmlInit()
    try:
        monitor = Monitor(nv)
        initial = monitor.sample()
        with tempfile.TemporaryDirectory() as directory:
            device = Device(directory)
            import triton
            emit(phase="environment", gpu=device.torch.cuda.get_device_name(0),
                 vram_B=device.torch.cuda.get_device_properties(0).total_memory,
                 driver=monitor.driver, torch=device.torch.__version__,
                 cuda=device.torch.version.cuda, cupy=device.cp.__version__,
                 triton=triton.__version__, nvml=initial,
                 functions={n: f.attributes for n, f in device.raw.items()})
            emit(phase="parity", **verify_dispatch(device, monitor.sample))
            for b in args.batches:
                for row in primitive_benchmark(device, monitor, b, args.warmups, args.repeats):
                    emit(**row)
                for length in args.lengths:
                    for row in benchmark(device, monitor, b, length, args.warmups, args.repeats):
                        emit(**row)
            device.stream.synchronize()
            emit(phase="complete", nvml=monitor.sample())
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu-verify", "gpu-bench"), default="cpu-verify")
    parser.add_argument("--guard", help="explicit path to host_resource_guard.py")
    parser.add_argument("--under-guard", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 65536, 262144])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.mode == "cpu-verify":
        cpu_verify()
        return
    if (not all(1 <= b <= 64 for b in args.batches) or
            not all(4096 <= n <= 262144 for n in args.lengths)
            or args.warmups < 1 or args.repeats < 1):
        parser.error("require batch 1..64, length 4096..262144 and positive run counts")
    gpu_bench(args)


if __name__ == "__main__":
    main()
