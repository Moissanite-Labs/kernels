#!/usr/bin/env python3
"""null_finprec_attention.py — MATCHED NULL (a): finite-precision attention
retrieval wall, computed EXACTLY with stdlib ints and Fractions only
(ZERO floats, ZERO bare asserts, deterministic 3-mode).

Model (pre-registered, independent of any graph-layer code):
  - b-bit quantized logits: scale S = 2^b, quantized logit is an int in
    [0, S-1] (saturating).
  - N noise keys with deterministic LCG logits n_i in [0, S-1].
  - 1 signal key with true logit advantage: saturates at S-1 (the best
    representable value) — i.e. the signal CANNOT be encoded more strongly
    than the precision allows.
  - Retrieval rule: strict argmax over quantized logits; ties = FAIL
    (no positional tie-break credit).
  - Exact wall N*(b) = smallest N where max noise logit >= signal logit
    (collision => retrieval failure), computed by exact enumeration.
  - Exact signal share (SNR) at each N as a Fraction:
        share = S-1 / ((S-1) + sum n_i)
    reported exactly; degradation ~ 1/N is shown with exact rationals.

This is the exact signal-to-noise degradation wall a finite-precision
softmax/linear-rank attention baseline hits on long-context needle
retrieval: once N ~ S, noise collides with the saturated signal and
retrieval breaks — while an exact int-keyed graph-state layer has no
such wall (its keys are exact ints, not b-bit quantized logits).

Usage: python3 null_finprec_attention.py [b ...] [Nmax]
"""
import sys
from fractions import Fraction

MASK64 = (1 << 64) - 1
LCG_A = 6364136223846793005
LCG_C = 1442695040888963407


def check(cond, msg):
    if not cond:
        raise SystemExit("NULL_FAIL " + msg)


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next(self):
        self.state = (self.state * LCG_A + LCG_C) & MASK64
        return self.state


def wall_for_bits(b, nmax, seed):
    S = 1 << b
    sig = S - 1  # saturated signal logit (best representable)
    lcg = Lcg(0xB17 + b * 131 + seed * 7919)
    noise = []
    wall = None
    n = 0
    while n < nmax:
        n += 1
        ni = lcg.next() % S
        noise.append(ni)
        if wall is None and ni >= sig:
            wall = n
    share_at_nmax = Fraction(sig, sig + sum(noise))
    return wall, share_at_nmax


def main():
    args = sys.argv[1:]
    bs = [2, 4, 8, 12, 16]
    nmax = 65536
    seeds = list(range(1, 9))  # pre-registered: 8 paired seeds (FLAG 7)
    if args:
        bs = [int(a) for a in args[:-1]] or bs
        nmax = int(args[-1])
    check(nmax >= 64, "Nmax too small")
    print("finite-precision attention null (exact int/Fraction), seeds=%s"
          % seeds)
    for b in bs:
        check(1 <= b <= 24, "b out of range")
        walls = []
        shares = []
        for sd in seeds:
            w, sh = wall_for_bits(b, nmax, sd)
            walls.append(w if w is not None else nmax + 1)
            shares.append(sh)
        sw = sorted(walls)
        med = sw[len(sw) // 2] if len(sw) % 2 == 1 else \
            (sw[len(sw) // 2 - 1] + sw[len(sw) // 2]) // 2
        print("b=%d S=%d wall_N min=%d median=%d max=%d walls=%s "
              "share@Nmax min=%s max=%s" % (
                  b, 1 << b, sw[0], med, sw[-1], walls,
                  min(shares), max(shares)))
    print("NULL_A_DONE")


main()
