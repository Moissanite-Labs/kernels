"""Standalone 32-slot ledger transition engine for the scope-polarity study.

The ledger maps (subject, relation) keys to object values. Each key occupies
one of 32 slots. This module is pure Python and has no dependencies outside
the standard library. It replays the same transitions the study applied to
every clause proposal:

- WRITE inserts a new key or updates the value of an existing key.
- RETRACT deletes the key matching the subject and relation, regardless of
  the proposed object.
- REJECT and ABSTAIN leave every entry unchanged.
- A read (a proposal with no object) returns the chained query answer.

When all 32 slots are full, a write evicts the entry with the lowest
priority and then the oldest insertion clock, unless the incoming priority
is lower, in which case the write is refused. Entries record the value, the
priority, the insertion clock and the slot index.

Packed form: 640 bytes. Eight-byte little-endian subject codes occupy bytes
0 to 255 by slot, with the relation index plus one in the top byte. Object
codes occupy bytes 256 to 511 by slot, with the age rank in the top byte.
Priorities occupy bytes 512 to 639 as little-endian float32 by slot.
"""

import struct

SLOTS = 32


def pack(text):
    """Pack an ASCII name into an unsigned 64-bit little-endian integer."""
    return int.from_bytes(text.encode(), "little")


def decode(code):
    """Inverse of pack, stripping trailing zero bytes."""
    return code.to_bytes(8, "little").rstrip(b"\0").decode("ascii")


def chain(code):
    """Decode a packed relation chain into a list of relation indices."""
    out = []
    while code:
        out.append((code & 3) - 1)
        code >>= 2
    return out


def bits(word):
    """Reinterpret an unsigned 32-bit word as a float32."""
    return struct.unpack("<f", struct.pack("<I", word))[0]


def event(row):
    """Decode one packed tape row into (subject, relations, object, priority, gate)."""
    a, code, b, priority, gate = row
    return decode(a), chain(code), decode(b), bits(priority), gate


class Ledger:
    """A 32-slot key-value ledger with priority and age eviction."""

    def __init__(self, policy="GATE"):
        self.policy = policy
        self.entries = {}
        self.clock = 0

    def query(self, x, rs):
        """Follow a relation chain from subject x and return the final object."""
        for r in rs:
            if (x, r) not in self.entries:
                return ""
            x = self.entries[x, r][0]
        return x

    def step(self, x, rs, y, s, gate):
        """Apply one proposal and return (code, answer).

        Codes: -1 write refused on priority, -2 read, -3 empty subject,
        -4 no-op (REJECT or ABSTAIN), -5 retract of an absent key,
        -6-slot retract of a live key, otherwise the slot of a committed write.
        """
        self.clock += 1
        if not x:
            return -3, ""
        if not y:
            return -2, self.query(x, rs)
        key = x, rs[0]
        old = self.entries.get(key)
        if self.policy == "GATE":
            if gate == 1:
                return -4, ""
            if gate == 2:
                if not old:
                    return -5, ""
                del self.entries[key]
                return -6 - old[-1], ""
        if old:
            slot = old[-1]
        elif len(self.entries) < SLOTS:
            used = {z[-1] for z in self.entries.values()}
            slot = min(set(range(SLOTS)) - used)
        else:
            victim = min(self.entries, key=lambda k: self.entries[k][1:3])
            _, v, t, slot = self.entries[victim]
            if self.policy != "FIFO" and s < v:
                return -1, ""
            del self.entries[victim]
        when = old[2] if old and self.policy == "FIFO" else self.clock
        self.entries[key] = (y, s if self.policy != "FIFO" else 0.0, when, slot)
        return slot, ""

    def packed(self):
        """Return the 640-byte packed image of the current entries."""
        buf = bytearray(640)
        ordered = sorted(self.entries.items(), key=lambda z: z[1][2])
        for rank, ((x, r), (y, s, _, i)) in enumerate(ordered):
            struct.pack_into("<Q", buf, i * 8, pack(x) | ((r + 1) << 56))
            struct.pack_into("<Q", buf, 256 + i * 8, pack(y) | (rank << 56))
            struct.pack_into("<f", buf, 512 + i * 4, s)
        return bytes(buf)
