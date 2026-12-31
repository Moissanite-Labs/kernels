"""Byte-preserving Mealy machine. Only a consumed delimiter emits a word."""
import itertools
import json
import re
import time
import tracemalloc
from typing import NamedTuple

MAX_WORD = 16
MAX_POSITION = (1 << 64) - 1
MODES = ("byte", "pool", "typed")
WINDOW = 160


class Proposal(NamedTuple):
    span_id: int
    entity_cand: str
    rel_cand: str
    offset_range: tuple[int, int]


class Scanner:
    __slots__ = ("mode", "buf", "offset", "overflow")

    def __init__(self, mode="typed"):
        if mode not in MODES:
            raise ValueError("encoding")
        self.mode = mode
        self.offset = 0
        self.buf = bytearray()
        self.overflow = False

    def step(self, b):
        if self.offset >= MAX_POSITION or not 0 <= b < 256:
            raise ValueError("byte or position")
        i = self.offset
        self.offset += 1
        if self.mode == "byte":
            return None
        if 65 <= b <= 90 or 97 <= b <= 122:
            if len(self.buf) < MAX_WORD:
                self.buf.append(b)
            else:
                self.overflow = True
            return None
        out = None
        if self.buf and not self.overflow:
            w = self.buf.decode("ascii")
            name = w[0].isupper()
            out = Proposal(i, w if name or self.mode == "pool" else "",
                           "" if name or self.mode == "pool" else w, (i-len(w), i))
        self.buf.clear()
        self.overflow = False
        return out


def stream(data, mode="typed"):
    scanner = Scanner(mode)
    for b in data:
        yield b, scanner.step(b)


def clauses(data):
    """Input framing comes only from observed punctuation. No EOF flush."""
    start = 0
    for m in re.finditer(rb"[.!?\n]", data):
        part = data[start:m.end()].strip(b" \t\n")
        start = m.end()
        if part:
            if len(part) > WINDOW:
                raise ValueError("oversize clause")
            yield part
    if data[start:].strip():
        raise ValueError("unfinished clause")


def inputs(text, mode):
    """Copy positions are punctuation-delimited word ends for every arm.
    Only pool/typed augment the encoder, at emission time, never retroactively.
    """
    if mode == "byte":
        return [(m.group().decode("ascii"), m.start(), m.end(), 0)
                for m in re.finditer(rb"[A-Za-z]+", text) if len(m.group()) <= MAX_WORD]
    return [(p.entity_cand or p.rel_cand, *p.offset_range,
             1 if mode == "pool" else 2 if p.entity_cand else 3)
            for _, p in stream(text, mode) if p is not None]


def prefix_causality_test():
    # Serialise all per-step outputs including silence, at every possible cut.
    for mode in MODES:
        for raw in (b"Maya is not Ali's mentor.", b"A"*18 + b" B.", bytes(range(256))):
            src = list(stream(raw, mode))
            for cut in range(len(raw)+1):
                want = json.dumps(src[:cut], separators=(",", ":")).encode()
                for tail in (b"", b"xyz!", b" Q?", b"\xffZ."):
                    got = list(itertools.islice(stream(raw[:cut]+tail, mode), cut))
                    if json.dumps(got, separators=(",", ":")).encode() != want:
                        raise ValueError("suffix changed prefix")
    return True


def profile(data, mode):
    if not data:
        raise ValueError("empty")
    t = time.perf_counter_ns()
    extra = sum(p is not None for _, p in stream(data, mode))
    elapsed = time.perf_counter_ns() - t
    tracemalloc.start()
    try:
        for _ in stream(data, mode):
            pass
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return dict(mode=mode, tokens=len(data), extra_proposals=extra, parser_ns=elapsed,
                parser_us_per_tok=str(elapsed // len(data) // 1000) + "." +
                str(elapsed // len(data) % 1000).zfill(3), peak_bytes=peak)
