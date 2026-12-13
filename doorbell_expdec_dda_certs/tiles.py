"""Word addresses, stage ownership and modulo head dispatch."""

from collections import Counter


def _word(stride, rows, stage, row, col, lane, fault=None):
    """One column transaction over a group of 32 rows, with optional row padding."""
    plane = stage % 2
    span = rows * stride
    offset = (row + lane) * stride
    block, mask = divmod(col, 32)
    bank = lane ^ mask
    if fault == "plain":
        return plane * span + offset + col
    if fault == "drop low bit":
        bank = (lane & 30) ^ mask
    if fault == "rotate mask":
        bank = lane ^ ((mask << 1 | mask >> 4) & 31)
    if fault == "add instead of xor":
        bank = (lane + mask) % 32
    if fault == "plane zero":
        plane = 0
    if fault == "short plane":
        span -= 1
    if fault == "wrap block":
        block = 0
    if fault == "wrap row":
        offset = lane * stride
    if fault == "omit padding":
        offset = (row + lane) * (stride // 32 * 32)
    skew = offset
    if fault == "omit skew":
        skew = 0
    if fault == "reverse skew":
        skew = -offset
    word = plane * span + offset + block * 32 + (bank - skew) % 32
    return word + int(fault == "overrun" and lane == 31)


def _warp_ok(words, stride, rows, stage, row, col):
    """Decode the inverse map. A bank permutation alone can fetch the wrong data."""
    if (len(words) != 32 or not 32 <= stride <= 1024 or not 32 <= rows <= 1024
            or stage < 0 or rows % 32 or row % 32 or not 0 <= row < rows
            or not 0 <= col < stride // 32 * 32):
        return False
    span = rows * stride
    banks = set()
    for lane, word in enumerate(words):
        plane, local = divmod(word, span)
        physical_row, x = divmod(local, stride)
        bank = word % 32
        decoded = x // 32 * 32 + (bank ^ lane)
        if (plane, physical_row, decoded) != (stage % 2, row + lane, col):
            return False
        banks.add(bank)
    return len(banks) == 32


def _warp(args, fault=None):
    return tuple(_word(*args, lane, fault) for lane in range(32))


def _conflict(stride, fault):
    words = _warp((stride, 32, 0, 0, 0), fault)
    return max(Counter(w % 32 for w in set(words)).values())


# A publication can finish on either side of the previous consumer's drain.
def _pipeline():
    yield "start", 0
    yield "publish", 0
    for s in range(32):
        yield "acquire", s
        yield "start", s + 1
        if s % 2 == 0:
            yield "publish", s + 1
        yield "drain", s
        if s % 2:
            yield "publish", s + 1
    yield "acquire", 32
    yield "drain", 32


def _stages_ok(replace=None, replacement=None):
    slots = [("start", 0), ("start", 1)]
    follow = {"start": "publish", "publish": "acquire", "acquire": "drain"}
    for op, stage in _pipeline():
        p = stage % 2
        if (op, stage) == replace:
            op, stage, p = replacement
        if slots[p] != (op, stage):
            return False
        slots[p] = ("start", stage + 2) if op == "drain" else (follow[op], stage)
    return slots == [("start", 34), ("start", 33)]


def _head(hk, hv, vh, qh):
    return hk > 0 and hv % hk == 0 and 0 <= vh < hv and qh == vh % hk


def _dispatch_ok(hk, hv, fault=None):
    if hk <= 0 or hv <= 0 or hv % hk or (fault == "short divisor" and hk == 1):
        return False
    seen = set()
    for vh in range(hv):
        group, query = divmod(vh, hk)
        if fault == "contiguous":
            query = vh // (hv // hk)
        if fault == "bit mask":
            query = vh & (hk - 1)
        if fault == "rounded group":
            group = (vh + hk // 2) // hk
        if fault == "broadcast first group":
            group = 0
        if fault == "forget wrap":
            query = vh
        if fault == "rotate by group":
            query = (query + group) % hk
        if fault == "short divisor":
            query = vh % (hk - 1)
        if not _head(hk, hv, vh, query) or group * hk + query != vh:
            return False
        seen.add((group, query))
    loads = Counter(q for _, q in seen)
    return len(seen) == hv and all(loads[q] == hv // hk for q in range(hk))


def report():
    warps = digest = controls = killed = 0
    for rows in (32, 64):
        for stride in (32, 36, 40, 64, 68, 72):
            for stage in range(2):
                for row in range(0, rows, 32):
                    for col in range(stride // 32 * 32):
                        args = stride, rows, stage, row, col
                        words = _warp(args)
                        if not _warp_ok(words, *args):
                            raise ValueError(args)
                        warps += 1
                        for w in words:
                            digest = (digest * 257 + w) % (1 << 32)
    conflicts = (_conflict(36, "plain"), _conflict(40, "plain"), _conflict(36, "drop low bit"))
    if conflicts != (4, 8, 2) or not _stages_ok():
        raise ValueError("bank or pipeline witness")
    for invalid in ((36, 32, 0, 0, 32), (40, 31, 1, 0, 1), (64, 32, 1, 32, 0)):
        if _warp_ok(_warp(invalid), *invalid):
            raise ValueError("padding or partial warp accepted")
    dispatches = lanes = 0
    for hk in range(1, 33):
        for ratio in range(1, 9):
            hv = hk * ratio
            if not _dispatch_ok(hk, hv):
                raise ValueError((hk, hv))
            dispatches += 1
            lanes += hv
    if any((_head(0, 32, 0, 0), _head(16, 31, 0, 0), _head(16, 32, 32, 0))):
        raise ValueError("invalid dispatch accepted")
    rejected = [i for i in range(32) if not _head(16, 32, i, i // 2)]
    if rejected != list(range(1, 31)):
        raise ValueError("wrong contiguous lanes rejected")

    def pair(name, clean, mutant):
        nonlocal controls, killed
        if not clean or mutant:
            raise ValueError(name)
        controls += 1
        killed += 1

    layouts = ("plain", "drop low bit", "rotate mask", "add instead of xor",
               "plane zero", "short plane", "wrap block", "wrap row",
               "omit padding", "omit skew", "reverse skew", "overrun")
    for name in layouts:
        args = (64, 64, 0, 32, 32) if name == "overrun" else (68, 64, 1, 32, 45)
        bad = _warp(args, name)
        if name == "overrun" and bad[-1] != 4096:
            raise ValueError("expected first word of plane one")
        pair(name, _warp_ok(_warp(args), *args), _warp_ok(bad, *args))

    events = {
        "same plane": (("start", 1), ("start", 1, 0)),
        "stale publication": (("publish", 2), ("publish", 0, 0)),
        "early read": (("publish", 3), ("acquire", 3, 1)),
        "reuse before drain": (("drain", 1), ("start", 3, 1)),
        "skip acquire": (("acquire", 3), ("drain", 3, 1)),
        "epoch wrap": (("start", 4), ("start", 0, 0)),
        "double drain": (("start", 5), ("drain", 3, 1)),
    }
    for name, change in events.items():
        pair(name, _stages_ok(), _stages_ok(*change))
    heads = ("contiguous", "bit mask", "rounded group", "broadcast first group",
             "forget wrap", "rotate by group", "short divisor")
    for name in heads:
        hk = 15 if name == "bit mask" else 16
        pair(name, _dispatch_ok(hk, 2 * hk), _dispatch_ok(hk, 2 * hk, name))
    return dict(controls=controls, dispatches=dispatches, head_lanes=lanes, killed=killed,
                mispaired=len(rejected), mutants=len(layouts) + len(events) + len(heads),
                plain36=conflicts[0], plain40=conflicts[1], stages=33, typo=conflicts[2],
                warps=warps, word_digest=digest)
