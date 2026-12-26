#!/usr/bin/env python3
"""Step 5: SRAM bank-stride linter. Predicts bank conflicts for (banks, stride, bank map), finds traps, and synthesizes a fix.

One access per cycle; each access keeps its bank busy for `busy` cycles; a conflict stalls the whole stream (no reordering).
Maps: low_bits (address mod M, any M), xor_fold (three g-bit fields, M = 2^g), poly:<int> (address mod p(x) over GF(2)).

  bank_stride_lint.py lint --banks 32 --map xor_fold --strides 1,31,33        exit 1 if a stride is a trap
  bank_stride_lint.py pad --banks 32 --pitch 1024 --dirs 1:0,0:1              smallest pitch padding; dir u:v has stride u+v*pitch
  bank_stride_lint.py synth --banks 32 --strides 1,32,33                      best map for strides that cannot change
  bank_stride_lint.py selftest
"""
import argparse, math, os, sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite_common import Checks, SpecError, need, refuses

N_ACCESS = 1024


# ---------------------------------------------------------------------- bank maps
def log2_exact(M):
    need(M >= 2 and M & (M - 1) == 0, "this map needs a power-of-two bank count")
    return M.bit_length() - 1


def poly_mod(x, p):
    """x(t) mod p(t) over GF(2)."""
    while x.bit_length() >= p.bit_length():
        x ^= p << (x.bit_length() - p.bit_length())
    return x


def irreducible(p):
    return p.bit_length() > 1 and all(poly_mod(p, q) for q in range(2, 1 << (p.bit_length() + 1) // 2))


def order_of_x(p):
    """Least k >= 1 with x^k = 1 mod p, for p with a constant term."""
    k, v = 1, poly_mod(2, p)
    while v != 1:
        v, k = poly_mod(v << 1, p), k + 1
    return k


def bank_map(name, M):
    """Returns f(address) -> bank."""
    if name == "low_bits":
        need(M >= 1, "bank count must be >= 1")
        return lambda x: x % M
    g = log2_exact(M)
    if name == "xor_fold":
        return lambda x: (x ^ x >> g ^ x >> 2 * g) % M
    need(name.startswith("poly:"), f"unknown bank map {name}")
    try:
        p = int(name[5:], 0)
    except ValueError:
        raise SpecError(f"bad polynomial in {name}") from None
    need(p.bit_length() == g + 1 and p & 1, f"polynomial must have degree {g} and a constant term")
    return lambda x: poly_mod(x, p)


# ---------------------------------------------------------------------- conflict rates
def measure(f, stride, busy, n=N_ACCESS, base=0):
    """Exact simulation: stall cycles over n accesses."""
    free, t = {}, 0
    for k in range(n):
        b = f(base + stride * k)
        t = max(t, free.get(b, 0))
        free[b] = t + busy
        t += 1
    return t - n


def modular_stalls(M, stride, busy, n=N_ACCESS):
    """Closed form for low_bits. The stream visits V = M/gcd(M, stride) banks round-robin, so banks act as buffers with hold `busy`:
    the last start is the compiler's X law with B=V, P=1. Stall free iff V >= busy (or n <= V)."""
    V = M // math.gcd(M, stride)
    return 0 if V >= busy else busy * ((n - 1) // V) + (n - 1) % V - (n - 1)


def rank(rows):
    basis = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    return len(basis)


def window_rank(f, e, w):
    """TWIN-TRAP RANK. For a GF(2)-linear map f and strides 2^e(2^w + 1) and 2^e(2^w - 1): the first 2^w accesses of the former, and
    accesses 1..2^w of the latter, hit exactly 2^rank banks. (k(2^w+1) = k<<w | k has no carries; k(2^w-1) = (k-1)<<w | ~(k-1).)"""
    return rank([f(1 << e + i) ^ f(1 << e + w + i) for i in range(w)])


# ---------------------------------------------------------------------- lint and synthesis
def lint(M, name, strides, busy, trap=Fr(1)):
    """[(stride, stalls per access, verdict)]. TRAP at `trap` stalls per access or more (default 1: at most half the peak rate)."""
    need(strides and all(s != 0 for s in strides) and busy >= 1, "need non-zero strides and busy >= 1")
    f, out = bank_map(name, M), []
    for s in strides:
        r = Fr(measure(f, abs(s), busy), N_ACCESS)
        out.append((s, r, "TRAP" if r >= trap else "minor" if r else "ok"))
    return out


def pad_pitch(M, pitch, dirs, busy, max_pad=None):
    """Smallest padding that makes every declared direction stall free on low_bits, else the one with the least worst rate.
    Only pitch mod M matters, so M candidates are a complete search. Returns (new pitch, worst steady stalls/access, stall_free)."""
    need(pitch >= 1 and dirs, "need a pitch and directions")
    best = None
    for d in range(M if max_pad is None else min(M, max_pad + 1)):
        strides = [abs(u + v * (pitch + d)) for u, v in dirs]
        if 0 in strides:
            continue
        worst = max(max(Fr(0), Fr(busy * math.gcd(M, s), M) - 1) for s in strides)
        if best is None or worst < best[1]:
            best = (pitch + d, worst, worst == 0)
    need(best is not None, "every candidate pitch gives a zero stride")
    return best


def candidate_maps(M):
    if M < 2 or M & (M - 1):
        return ["low_bits"]
    g = M.bit_length() - 1
    return ["low_bits", "xor_fold"] + [f"poly:{p}" for p in range(M + 1, 2 * M, 2) if irreducible(p) and order_of_x(p) == M - 1 and g > 1]


def synth_map(M, strides, busy):
    """Best map for fixed strides: least worst-case, then least mean, then simplest. Measured, not assumed."""
    score = []
    for k, name in enumerate(candidate_maps(M)):
        v = [r for _, r, _ in lint(M, name, strides, busy)]
        score.append((max(v), sum(v) / len(v), k, name))
    return min(score), score


# ---------------------------------------------------------------------- self-test
def selftest():
    ck = Checks("STEP 5 bank_stride_lint: exact simulation and closed forms, no SRAM timed")
    M = 32
    res = {s: r for s, r, _ in lint(M, "xor_fold", [31, 33, 62, 66], M)}
    ck("B1 xor_fold traps found at strides 31, 33, 62, 66", all(r > 15 for r in res.values()), {s: round(float(r), 2) for s, r in res.items()})
    cases = [(m, s, t) for m in range(1, 41) for s in range(1, 42) for t in (1, 2, 5, 16, 32)]
    ck("B2 modular law equals simulation for ANY bank count, stride and busy time",
       all(modular_stalls(m, s, t, 257) == measure(bank_map("low_bits", m), s, t, 257, base=s % 7) for m, s, t in cases), f"{len(cases)} cases")
    maps = [(g, f"poly:{p}") for g in (2, 3, 4, 5, 6) for p in range((1 << g) + 1, 2 << g, 2)] + [(g, "xor_fold") for g in (2, 3, 4, 5, 6)]
    tried = good = 0
    for g, name in maps:
        f = bank_map(name, 1 << g)
        for e in range(4):
            for w in range(1, 9):
                k = 1 << window_rank(f, e, w)
                up = len({f((i << e) * ((1 << w) + 1)) for i in range(1 << w)})
                dn = len({f((i << e) * ((1 << w) - 1)) for i in range(1, (1 << w) + 1)})
                tried += 1
                good += up == dn == k
    ck("B3 TWIN-TRAP THEOREM: strides 2^e(2^w+1) and 2^e(2^w-1) hit exactly 2^rank banks per 2^w accesses", good == tried, f"{good}/{tried} (map, e, w)")
    f = bank_map("xor_fold", M)
    ck("B4 ... so xor_fold sends 32 accesses at stride 33 or 31 to ONE bank", window_rank(f, 0, 5) == 0 and {f(33 * k) for k in range(32)} == {0} and {f(31 * k) for k in range(1, 33)} == {31})
    prim = {g: [p for p in range((1 << g) + 1, 2 << g, 2) if irreducible(p) and order_of_x(p) == (1 << g) - 1] for g in range(2, 8)}
    full = all(window_rank(bank_map(f"poly:{p}", 1 << g), e, w) == min(g, w) for g, ps in prim.items() for p in ps for e in range(3) for w in range(1, 2 * g + 3) if w % ((1 << g) - 1))
    ck("B5 primitive polynomials have full rank for EVERY 2^e(2^w +- 1) unless (M-1) divides w; x^g+1 fails whenever g divides w",
       full and all(window_rank(bank_map(f"poly:{(1 << g) + 1}", 1 << g), 0, w) < min(g, w) for g in range(2, 8) for w in (g, 2 * g)),
       f"{sum(map(len, prim.values()))} primitive polynomials, M = 4..128")
    ck("B6 power-of-two strides: every aligned M-access window hits all M banks, for any polynomial with a constant term",
       all(len({f(b + (k << s)) for k in range(1 << g)}) == 1 << g for g, name in maps if name != "xor_fold" for f in [bank_map(name, 1 << g)] for s in range(6) for b in (0, 5 << s + g, 1 << s + g)))
    S = list(range(1, 257))
    tab = {}
    for name in candidate_maps(M):
        v = [r for _, r, _ in lint(M, name, S, M)]
        tab[name] = (max(v), sum(v) / len(v), S[v.index(max(v))])
    old = [float(max(r for _, r, _ in lint(M, nm, [31, 33, 62, 66], M))) for nm in ("xor_fold", "poly:61")]
    ck("B7 LIMIT: no map here is safe on all strides 1..256; a primitive polynomial lowers the worst case but not the mean",
       all(x[0] > 9 for x in tab.values()) and min(tab.values())[0] < tab["xor_fold"][0] and all(x[1] > tab["low_bits"][1] for k, x in tab.items() if k != "low_bits"),
       "worst/mean/at: " + ", ".join(f"{k} {float(a):.2f}/{float(b):.2f}/{c}" for k, (a, b, c) in tab.items()) + f"; old traps {old[0]:.2f} -> {old[1]:.2f} with poly:61")
    import itertools
    pig = all(any(b[x] == b[x + 1 + d] for d in range(m) for x in range(m - d)) for m in (2, 3, 4) for b in itertools.product(range(m), repeat=m + 1))
    ck("B8 OBSTRUCTION: every map of M+1 addresses to M banks collides at some stride d <= M (pigeonhole)", pig, "checked over all maps for M = 2, 3, 4")
    odd = [pad_pitch(M, p, [(1, 0), (0, 1)], M) for p in range(1, 2049)]
    ck("B9 FIX: padding a pitch to the next odd value makes rows and columns stall free, at most 1 element per row",
       all(free and q - p == (p + 1) % 2 for p, (q, _, free) in zip(range(1, 2049), odd)), f"pitch 1024 -> {odd[1023][0]}; column walk {float(Fr(modular_stalls(M, 1024, M), N_ACCESS)):.2f} -> 0 stalls/access")
    diag = [(1, 0), (0, 1), (1, 1), (-1, 1)]
    a, b, c = pad_pitch(M, 1024, diag, M), pad_pitch(M, 1024, diag, 8), pad_pitch(37, 1024, diag, 32)
    ck("B10 LIMIT: rows + columns + both diagonals cannot all be stall free on 2^g banks with busy = M (p-1, p, p+1 are not all odd)", (a[1], a[2], b[2], c[2]) == (1, False, True, True),
       f"32 banks busy 32: best pitch {a[0]}, {a[1]} stall/access; busy 8: {b[0]} is stall free; 37 banks busy 32: {c[0]} is stall free")
    pick = {str(s): synth_map(M, s, M)[0][3] for s in ([1, 3, 33], [1 << i for i in range(9)], [1, 32, 33])}
    mix = synth_map(M, [1, 32, 33], M)
    light = synth_map(M, [1, 32, 33], 8)
    ck("B11 synthesis measures the declared strides. {1,32,33} defeats both old maps; a polynomial helps, and is only enough when banks are not saturated",
       pick["[1, 3, 33]"] == "low_bits" and mix[0][3].startswith("poly:") and 1 < mix[0][0] < 2 and light[0][3].startswith("poly:") and light[0][0] < Fr(1, 4),
       f"{pick}; worst stalls/access (low_bits, xor_fold, best): busy 32 {[round(float(x), 2) for x in (mix[1][0][0], mix[1][1][0], mix[0][0])]}, busy 8 {[round(float(x), 2) for x in (light[1][0][0], light[1][1][0], light[0][0])]}")
    ck("B12 guards", refuses(bank_map, "xor_fold", 31) and refuses(bank_map, "poly:64", 32) and refuses(bank_map, "poly:zz", 32) and refuses(bank_map, "nope", 32) and refuses(lint, 32, "low_bits", [0], 32))
    return ck.done()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ints = lambda s: [int(x) for x in s.split(",")]
    for name in ("lint", "pad", "synth"):
        q = sub.add_parser(name)
        q.add_argument("--banks", type=int, required=True)
        q.add_argument("--busy", type=int, help="cycles a bank stays busy (default: the bank count, the hardest case)")
        if name == "pad":
            q.add_argument("--pitch", type=int, required=True)
            q.add_argument("--dirs", default="1:0,0:1", type=lambda s: [tuple(int(y) for y in x.split(":")) for x in s.split(",")])
        else:
            q.add_argument("--strides", type=ints, required=True)
    sub.choices["lint"].add_argument("--map", default="low_bits")
    sub.add_parser("selftest")
    z = ap.parse_args(argv)
    if z.cmd == "selftest":
        return selftest()
    busy = z.busy or z.banks
    try:
        if z.cmd == "lint":
            rows = lint(z.banks, z.map, z.strides, busy)
            for s, r, v in rows:
                print(f"{v:<5} stride {s}: {float(r):.3f} stalls/access")
            return int(any(v == "TRAP" for _, _, v in rows))
        if z.cmd == "pad":
            need(all(len(d) == 2 for d in z.dirs), "a direction is u:v")
            p, worst, free = pad_pitch(z.banks, z.pitch, z.dirs, busy)
            print(f"pitch {z.pitch} -> {p}: " + ("stall free" if free else f"no stall-free pitch exists; worst {float(worst):.2f} stalls/access"))
        else:
            for w, mean, _, name in sorted(synth_map(z.banks, z.strides, busy)[1]):
                print(f"{name:<9} worst {float(w):.3f} mean {float(mean):.3f} stalls/access")
    except SpecError as e:
        print("REJECTED:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
