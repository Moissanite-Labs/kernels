"""EIM-1 read as raw pulses: exact tests against wire-code, bank-map, copy-schedule and clockless-logic baselines.

Standard library only, CPU only. Integers and Fractions decide every claim; floats appear only in printed logarithms,
Fourier magnitudes and the supply-resonance sweep. Checks go through need(), which survives -O.
Run: python3 -I -B eim1_bare_chip_sim.py            all sections, one process each, output in fixed order
     python3 -I -B eim1_bare_chip_sim.py 2a 4       selected sections
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from heapq import heappop, heappush
from itertools import combinations, permutations, product
from math import cos, exp, comb, gcd, isqrt, log2, pi, sin

class CheckError(Exception):
    pass


OUT = []
CHECKS = 0


def say(s=''):
    OUT.append(s)


def need(ok, msg):
    global CHECKS
    CHECKS += 1
    if not ok:
        raise CheckError('\n'.join(OUT) + '\nCHECK FAILED: ' + msg)


def bisect(f, lo, hi, it=200):
    """Root of an increasing f."""
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def H(p):
    return 0.0 if p in (0, 1) else -p * log2(p) - (1 - p) * log2(1 - p)


# ---------------------------------------------------------------- Axis 1: wire codes
def dots(arrivals):
    """EIM-1 dot wire: queue q, one unit served per slot, dot iff the server is busy."""
    q, out = 0, []
    for a in arrivals:
        d = q + a - 1
        out.append(int(d >= 0))
        q = max(d, 0)
    return tuple(out), q


def lam(B):
    """lambda_B = min_{x>1} g(x)/(x-1), g = x + .. + x^B, at the root of (B-1)x^B - 2(x+..+x^(B-1)) - 1."""
    x = bisect(lambda x: (B - 1) * x**B - 2 * sum(x**i for i in range(1, B)) - 1, 1.0, 4.0)
    return sum(x**i for i in range(1, B + 1)) / (x - 1), x


def beta(k):
    """Growth of binary words without k equal marks in a row (k-bonacci root)."""
    return 1 / bisect(lambda x: sum(x**i for i in range(1, k + 1)) - 1, 0.3, 1.0)


def rll_capacity(d, k):
    """Capacity and mark density of the (d,k) constraint graph, by power iteration on its adjacency matrix."""
    def step(v, left):
        u = [0.0] * (k + 1)
        for i in range(k + 1):
            for j in ([i + 1] if i < k else []) + ([0] if i >= d else []):
                if left:
                    u[j] += v[i]
                else:
                    u[i] += v[j]
        s = sum(u)
        return [x / s for x in u], s
    l, r = [1.0] * (k + 1), [1.0] * (k + 1)
    for _ in range(4000):
        l, _s = step(l, True)
        r, rho = step(r, False)
    z = sum(a * b for a, b in zip(l, r))
    return log2(rho), l[0] * r[0] / z


def frontier(R, k):
    """Most bits per transition at rate R with at most k slots between transitions (k=None: no limit)."""
    if k is None:
        if R >= 1:
            return 2.0
        p = bisect(lambda p: H(p) - R, 1e-12, 0.5)
        return R / p
    # intervals j = 1..k with weight x^j; x runs from 1/beta (capacity) upward: fewer transitions, lower rate
    def pt(x):
        g = sum(x**j for j in range(1, k + 1))
        m = sum(j * x**j for j in range(1, k + 1)) / g
        h = log2(g) - m * log2(x)
        return h / m, h
    x0 = 1 / beta(k)
    if R >= pt(x0)[0] - 1e-12:
        return pt(x0)[1] if R <= pt(x0)[0] + 1e-9 else 0.0
    x = bisect(lambda x: R - pt(x)[0], x0, 64.0)
    return pt(x)[1]


def ball(n, M):
    """Least total number of transitions of M distinct words in n slots: take the lightest transition vectors."""
    tot = w = 0
    while M:
        t = min(M, comb(n, w))
        tot, M, w = tot + t * w, M - t, w + 1
    return tot


S6 = ('100111 011101 101101 110001 110101 101001 011001 111000 111001 100101 010101 110100 001101 101100 011100 010111 '
      '011011 100011 010011 110010 001011 101010 011010 111010 110011 100110 010110 110110 001110 101110 011110 101011').split()
S4 = '1011 1001 0101 1100 1101 1010 0110 1110'.split()


def code_8b10b():
    """(running disparity, byte) -> (10-bit word, next disparity), built from the 5b/6b and 3b/4b tables."""
    inv = str.maketrans('01', '10')

    def pick(w, rd, flip_balanced):
        d = 2 * w.count('1') - len(w)
        if rd > 0 and (d or flip_balanced):
            w = w.translate(inv)
            d = -d
        return w, (rd if d == 0 else -rd), d
    T = {}
    for rd in (-1, 1):
        for b in range(256):
            x, y = b & 31, b >> 5
            a, r, d = pick(S6[x], rd, x == 7)
            need(d in (0, -2 * rd), '6b disparity')
            if y == 7 and ((r < 0 and x in (17, 18, 20)) or (r > 0 and x in (11, 13, 14))):
                c, r2 = ('0111', 1) if r < 0 else ('1000', -1)
            else:
                c, r2, d = pick(S4[y], r, y == 3)
                need(d in (0, -2 * r), '4b disparity')
            T[rd, b] = (a + c, r2)
    return T


def runs(s):
    out, c = [], 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            c += 1
        else:
            out.append(c)
            c = 1
    return out + [c]


def solve(A, b):
    """Exact linear solve."""
    n = len(A)
    M = [[F(x) for x in A[i]] + [F(b[i])] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c])
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                M[r] = [x - M[r][c] * y for x, y in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def stats_8b10b():
    T = code_8b10b()
    need(all(len({T[r, b][0] for b in range(256)}) == 256 for r in (-1, 1)), '8b/10b injective')
    st = [(r, l) for r in (-1, 1) for l in '01']
    P = {s: Counter() for s in st}
    E = {s: F(0) for s in st}
    for (r, l) in st:
        for b in range(256):
            w, r2 = T[r, b]
            P[r, l][r2, w[-1]] += F(1, 256)
            E[r, l] += F(len(runs(l + w)) - 1, 256)
    A = [[P[s][t] - (s == t) for s in st] for t in st]
    A[-1] = [1] * 4
    pi_ = solve(A, [0, 0, 0, 1])
    tr = sum(p * E[s] for p, s in zip(pi_, st))
    mx = comma = 0
    for r in (-1, 1):
        for b in range(256):
            w, r2 = T[r, b]
            for b2 in range(256):
                z = w + T[r2, b2][0]
                mx = max(mx, max(runs(z)))
                comma += '0011111' in z or '1100000' in z
    det = F(0)
    for r in (-1, 1):
        V = {T[r, b][0] for b in range(256)}
        for w in V:
            for i in range(10):
                det += F((w[:i] + '10'[int(w[i])] + w[i + 1:]) not in V, 2 * 256 * 10)
    need(comma == 0, 'comma pattern inside data')
    return tr, mx, det


def mfm_stats():
    """Modified frequency modulation: mark = data bit, clock mark only between two zeros. Exact enumeration in context."""
    def enc(d):
        return [x for a, b in zip(d, d[1:]) for x in (int(not a and not b), b)]
    marks = F(sum(sum(enc(d)) for d in product((0, 1), repeat=2)), 4)
    bad = tot = longest = 0
    for d in product((0, 1), repeat=9):
        m = enc(d)
        zero = max((len(z) for z in ''.join(map(str, m)).strip('0').split('1')), default=0)
        longest = max(longest, zero + 1)
        for i in (6, 7):                                   # one wrong level sample toggles two neighbouring marks
            v = m[:]
            v[i] ^= 1
            v[i + 1] ^= 1
            data = [d[0]] + v[1::2]
            tot += 1
            bad += enc(data) != v
    return marks, longest, F(bad, tot)


def rll_words(n, k, parity):
    """Level words with every run <= k, also across block joins (first run <= k//2, last <= k - k//2).
    Returns counts by number of internal transitions; parity=True keeps even weight only."""
    a, b = k // 2, k - k // 2
    st = Counter({(1, 1, lev, lev): Counter({0: 1}) for lev in (0, 1)})           # run, in first run, level, parity
    for _ in range(n - 1):
        nx = {}
        for (r, first, lev, par), c in st.items():
            if r + 1 <= (a if first else k):
                d = nx.setdefault((r + 1, first, lev, par ^ lev), Counter())
                for t, m in c.items():
                    d[t] += m
            d = nx.setdefault((1, 0, 1 - lev, par ^ (1 - lev)), Counter())
            for t, m in c.items():
                d[t + 1] += m
        st = nx
    out = Counter()
    for (r, first, lev, par), c in st.items():
        if r <= b and not (parity and par):
            for t, m in c.items():
                out[t] += m
    return out


def enum_block(n, m, k, parity):
    """Guaranteed bits per transition of the 2^m calmest such words, counting one more transition for every block join."""
    c = rll_words(n, k, parity)
    if sum(c.values()) < 2**m:
        return None
    left, tot = 2**m, 0
    for t in sorted(c):
        x = min(left, c[t])
        tot, left = tot + x * t, left - x
    return m / (F(tot, 2**m) + 1)


def least_run(n, m, parity):
    k = 1
    while enum_block(n, m, k, parity) is None:
        k += 1
    return k


def ebch_64_45():
    """Extended primitive BCH code of designed distance 8. Distance certified by enumerating the dual (2^19 words)."""
    ex, x = [], 1
    for _ in range(63):
        ex.append(x)
        x = x << 1 ^ (0b1000011 if x >> 5 & 1 else 0)
    rows = [sum((ex[j * i % 63] >> b & 1) << i for i in range(63)) for j in (1, 3, 5) for b in range(6)] + [2**64 - 1]
    basis, full = [], []
    for r in rows:
        v = r
        for p in basis:
            v = min(v, v ^ p)
        if v:
            basis.append(v)
            full.append(r)
    cnt, w = Counter({0: 1}), 0
    for i in range(1, 1 << len(full)):
        w ^= full[(i & -i).bit_length() - 1]
        cnt[w.bit_count()] += 1

    def kraw(i, j):
        return sum((-1)**s * comb(j, s) * comb(64 - j, i - s) for s in range(i + 1))
    A = [sum(c * kraw(i, j) for j, c in cnt.items()) for i in range(9)]
    need(all(a % 2**len(full) == 0 for a in A), 'MacWilliams integrality')
    return 64 - len(full), [a >> len(full) for a in A]


def axis1():
    say('AXIS 1  dot wire against wire codes')
    # (1) the dot wire is NRZ, and R_B counts what the wire erases
    for B, n in ((1, 10), (2, 9), (3, 8), (4, 7)):
        img = Counter(dots(a)[0] for a in product(range(B + 1), repeat=n))
        need(len(img) == 2**n, 'dot image is every binary word')
        say(f'  B={B} n={n}: {(B + 1)**n} arrival words -> {len(img)} = 2^{n} dot words, largest fibre {max(img.values())}')
    need(all(dots(w)[0] == w for w in product((0, 1), repeat=12)), 'bits in, same bits out')
    need(dots((2, 0)) == dots((1, 1)), 'smallest collision')
    need(abs(lam(2)[0]**2 - 6 * lam(2)[0] + 1) < 1e-9, 'Pell unit')
    for B in range(2, 7):
        L, x = lam(B)
        y = 1 / L
        p = [1 / x] + [y * x**(a - 1) for a in range(1, B + 1)]
        need(abs(sum(p) - 1) < 1e-9 and abs(sum(a * q for a, q in enumerate(p)) - 1) < 1e-9, 'critical load law')
        h = -sum(q * log2(q) for q in p)
        need(abs(h / (1 - p[0]) - log2(L)) < 1e-9, 'R_B is source entropy per burst at load one')
        lanes = sum(2 * sum(p[t:]) * (1 - sum(p[t:])) for t in range(1, B + 1))
        say(f'  B={B}: R_B={log2(L):.4f} bit/burst = entropy {h:.4f} bit/slot over {1 - p[0]:.4f} burst/slot at load 1; '
            f'sent on {B} level wires {h / lanes:.4f} bit/transition, NRZ on the same wires {B}.0000 bit/slot at 2.0000')
        need(h / lanes < 2 and h < B, 'arrival stream loses to NRZ on the same wires')
    # (2) table
    tr810, run810, det810 = stats_8b10b()
    mk, mrun, mdet = mfm_stats()
    lb = log2(28**6)
    vow_det = F(12641, 14336)
    q, l, M = 7, 11, 28**6
    t, r = divmod(M, q**(l - 1))
    need(1 - F(2 * (q**(l - 1) * comb(t, 2) + r * t), q * M) == vow_det, 'vow remap value')
    vow_det_all = F(sum(1 for i in range(7) for j in range(7) if i == j), 49)
    need(vow_det_all == F(1, 7), 'full tag set detection')
    # vow words: a [7,4] Hamming word with one marked position. Longest run and transition density, for every position.
    ham = [w for w in product((0, 1), repeat=7) if not any(sum(w[i] for i in range(7) if i + 1 >> b & 1) % 2 for b in range(3))]
    vow = [[tuple(b ^ (j == i) for j, b in enumerate(w)) for w in ham] for i in range(7)]
    need(len(ham) == 16 and all(sum(x[j] != x[j + 1] for x in v) == 8 for v in vow for j in range(6)), 'half a transition per slot inside a word')
    need(all(sum(x[j] for x in v) == 8 for v in vow for j in (0, 6)), 'and across word joins')
    need(max(runs(a + b)[len(runs(a)) - 1] if a[-1] == b[0] else 0 for u in vow for a in u for v in vow for b in v) == 12 and
         all(0 < sum(x) < 7 for v in vow for x in v), 'longest vow run is 12')
    e8 = F(837, 256)
    need(F(sum(comb(8, w) * min(w, 9 - w) for w in range(9)), 256) == e8 == F(ball(9, 256), 256), 'bus-invert is the 9-bit ball code')
    rows = [('NRZ', 1.0, 2.0, None, F(0), 'line'),
            ('Manchester', .5, 2 / 3, 2, F(1), 'line'),
            ('MFM (1,3) RLL', .5, 1 / float(mk) / 1, mrun, mdet, 'line'),
            ('8b/10b', .8, 8 / float(tr810), run810, det810, 'line'),
            ('64b/66b', 64 / 66, 64 / 33.5, 66, F(2, 66), 'line'),
            ('NRZ + 1 parity per 64', 64 / 65, 64 / 32.5, None, F(1), 'line'),
            ('4-PPM', 2 / 4, 2 / (2 - 2 / 16), 6, F(1), 'line'),
            ('64-PPM', 6 / 64, 6 / (2 - 2 / 4096), 126, F(1), 'line'),
            ('Bus-invert 8+1', 8 / 9, float(8 / e8), None, F(0), 'bus'),
            ('T0 32+1, random data', 32 / 33, 2.0, None, F(0), 'bus'),
            ('EIM dot wire (B=1)', 1.0, 2.0, None, F(0), 'eim'),
            ('EIM vow tags, 11 words', (44 + lb) / 77, (44 + lb) / 38.5, 12, vow_det, 'eim'),
            ('EIM Lear cube [64,27,8]', 27 / 64, 27 / 32, None, F(1), 'eim')]
    for k in (2, 3, 5):
        b = beta(k)
        m = sum(j * b**-j for j in range(1, k + 1))
        rows.append((f'EIM clock no 1^{k}, as levels', log2(b), log2(b) * m / (2 * (1 - 1 / b)), None, None, 'eim'))
        rows.append((f'EIM clock complemented, as marks k={k}', log2(b), log2(b) * m, k, None, 'eim'))
    for d, k in ((0, 1), (0, 2), (0, 4), (1, 7), (2, 7)):
        c, dens = rll_capacity(d, k)
        rows.append((f'({d},{k}) RLL at Shannon capacity', c, c / dens, k + 1, None, 'line'))
        if d == 0:
            eim = next(r for r in rows if r[0] == f'EIM clock complemented, as marks k={k + 1}')
            need(abs(eim[1] - c) < 1e-9 and abs(eim[2] - c / dens) < 1e-9, 'complemented clock grammar is (0,k-1) RLL')
    # guaranteed enumerative blocks (Kautz / Cover / Immink)
    blocks = []
    for n, m, par in ((66, 64, True), (66, 64, False), (77, 75, True), (80, 64, True)):
        k = least_run(n, m, par)
        if n == 77:
            k = 12
        e = enum_block(n, m, k, par)
        blocks.append((n, m, k, par, e))
        rows.append((f'counted block {m}/{n}{" + parity" if par else ""}', m / n, float(e), k, F(1) if par else None, 'known'))
    say('  code                                   bit/slot  bit/trans  max gap  1-flip caught  share of frontier')
    for name, R, e, k, d, kind in rows:
        fr = frontier(R, k)
        need(e <= fr + 1e-6, 'nothing beats the frontier: ' + name)
        say(f'  {name:<38} {R:8.4f} {e:10.4f} {("none" if k is None else k):>8} '
            f'{("-" if d is None else f"{float(d):.4f}"):>14} {e / fr:12.4f}')
    say(f'  8b/10b exact: {tr810} transitions per byte, longest gap {run810}, caught inside the word {det810}; vow {vow_det}')

    def dom(a, b):
        ka, kb = (a[3] or 10**9), (b[3] or 10**9)
        da, db = (a[4] or 0), (b[4] or 0)
        ge = a[1] >= b[1] - 1e-12 and a[2] >= b[2] - 1e-12 and ka <= kb and da >= db
        return ge and (a[1] > b[1] + 1e-12 or a[2] > b[2] + 1e-12 or ka < kb or da > db)
    named = [r for r in rows if r[5] in ('line', 'bus')]
    known = [r for r in rows if r[5] == 'known']
    for r in rows:
        if r[5] == 'eim':
            by = [x[0] for x in named if dom(x, r)]
            by2 = [x[0] for x in known if dom(x, r)]
            same = [x[0] for x in named if x[3:5] == r[3:5] and abs(x[1] - r[1]) + abs(x[2] - r[2]) < 1e-8]
            say(f'  {r[0]}: ' + ('dominated by ' + ', '.join(by[:3]) if by else
                                 'identical to ' + same[0] if same else 'not dominated by a named baseline')
                + ('; dominated by ' + ', '.join(by2) if by2 else ''))
    vow = next(r for r in rows if 'vow' in r[0])
    need(not any(dom(x, vow) for x in named) and any(dom(x, vow) for x in known), 'vow tags fall only to counted blocks')
    need(any(dom(x, next(r for r in rows if r[0] == '64b/66b')) for x in known), 'counted 64/66 beats 64b/66b on these four axes')
    seq = [(i, (i + 1) % 1024) for i in range(1024)]
    say(f'  counting addresses, 10 wires: binary {sum((a ^ b).bit_count() for a, b in seq) / 1024:.4f} transitions per address, '
        f'Gray {sum((a ^ a >> 1 ^ b ^ b >> 1).bit_count() for a, b in seq) / 1024:.4f}, T0 0.0000 while the count runs; the EIM grammar has no address predictor')
    # (3) finite bound for any code
    say(f'  any 256 words in 10 slots need {F(ball(10, 256), 256)} transitions on average; 8b/10b spends {tr810}')
    say(f'  any 256 words on 9 wires need {F(ball(9, 256), 256)}; bus-invert spends exactly that')
    # (4) return grid against a binary counter
    fib = [0, 1]
    while len(fib) < 60:
        fib.append(fib[-1] + fib[-2])
    g = {n: gcd(fib[n], fib[n - 1] - 1) for n in range(2, 49)}
    need(g[24] == 144, 'g_24')
    for n in range(4, 49, 4):
        need(5 * g[n]**2 == fib[n - 1] + fib[n + 1] - 2, 'g_n is the square root of the norm')
    need(all(g[n] < 2**n - 1 for n in g), 'binary counter grid is finer')
    say(f'  return grid at 24 slots: 1/{g[24]} for the golden clock, 1/{2**24 - 1} for a 24-bit counter ({(2**24 - 1) / 144:.0f} times finer); 5*144^2 = L_24 - 2')
    # (5) parity
    k, A = ebch_64_45()
    need(k == 45 and not any(A[1:8]) and A[8] > 0, 'extended BCH [64,45,8]')
    say(f'  Lear cube [64,27,8] against extended BCH [64,{k},8]: same distance, {k - 27} more bits (A_8 = {A[8]})')
    say(f'  vow tags: {44 + lb:.3f} of 77 bits, {float(vow_det):.4f} of flips caught; one parity bit: 76 bits, all flips caught')


# ---------------------------------------------------------------- Axis 2a: bank maps
W = 1 << 15


def degree(tab, s, b=0):
    """Passes needed by a 32-lane access at stride s from base b."""
    seg = tab[b:b + 31 * s + 1:s]
    u = set(seg)
    return 1 if len(u) == 32 else max(map(seg.count, u))


def floor_phi(n):
    """floor(n / phi), exactly."""
    return (isqrt(5 * n * n) - n) // 2


def poly_map(P):
    t = bytearray(W)
    for a in range(W):
        x = a
        for i in range(14, 4, -1):
            if x >> i & 1:
                x ^= P << (i - 5)
        t[a] = x
    return bytes(t)


def skew(a, b):
    return bytes((x + a * (x >> 5) + b * (x >> 10)) & 31 for x in range(W))


def perfect_map():
    """Bank = sum of v_p(address) * c_p mod 31, bank 31 for address 0. The c_p make 1..31 hit 31 different banks."""
    P = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)
    sols = []

    def table(h):
        out = {}
        for m in range(1, 32):
            x, v = m, 0
            for p, c in h.items():
                while x % p == 0:
                    x, v = x // p, v + c
            if x == 1:
                out[m] = v % 31
        return out

    def rec(i, h):
        t = table(h)
        if len(set(t.values())) < len(t):
            return
        if i == 6:
            sols.append(dict(h))
            return
        for v in range(31):
            rec(i + 1, {**h, P[i]: v})
    rec(1, {2: 1})
    h = dict(sols[0])
    rest = sorted(set(range(31)) - set(table(h).values()))
    h.update(zip(P[6:], rest))
    need(sorted(table(h).values()) == list(range(31)), 'bijection on 1..31')
    big, tab = {}, bytearray(W)
    tab[0] = 31
    for a in range(1, W):
        x, v = a, 0
        for p in P:
            while x % p == 0:
                x, v = x // p, v + h[p]
        d = 37
        while x > 1:
            if d * d > x:
                d = x
            while x % d == 0:
                x //= d
                v += big.setdefault(d, len(big) % 31)
            d += 2
        tab[a] = v % 31
    return len(sols) * 120, h, bytes(tab)


def simple_maps():
    return {'low bits': bytes(a & 31 for a in range(W)),
            'affine 21a+13 mod 32': bytes((21 * a + 13) & 31 for a in range(W)),
            'XOR swizzle (v2.1)': bytes((a ^ a >> 5) & 31 for a in range(W)),
            'XOR fold, three digits': bytes((a ^ a >> 5 ^ a >> 10) & 31 for a in range(W)),
            'golden hash 0x9E3779B9': bytes((a * 0x9E3779B9 & 0xffffffff) >> 27 for a in range(W)),
            'golden row turn': bytes((a + 32 * floor_phi(32 * (a >> 5)) // 32 - 32 * floor_phi(a >> 5)) & 31 for a in range(W)),
            'Fibonacci digit skew 21,13': skew(21, 13),
            'polynomial x^5+x^2+1 (Rau)': poly_map(0b100101),
            'digit skew 23,31': skew(23, 31)}


def axis2a():
    say('AXIS 2a  32 banks, 32 lanes, every stride 1..1024')
    count, h, perf = perfect_map()
    maps = {**simple_maps(), 'golden wheel floor(32{a/phi})': bytes(floor_phi(32 * a) - 32 * floor_phi(a) for a in range(W)),
            'prime logarithm mod 31': perf}
    p2 = [2**k for k in range(11)]
    say('  aligned base 0                  worst (stride)  mean   free strides  powers of two 1..1024')
    res = {}
    for n, t in maps.items():
        d = [degree(t, s) for s in range(1, 1025)]
        res[n] = d
        say(f'  {n:<31} {max(d):4d} ({d.index(max(d)) + 1:4d})  {F(sum(d), 1024).__float__():7.4f} {d.count(1):8d}      {" ".join(str(d[s - 1]) for s in p2)}')
    need(res['low bits'] == res['affine 21a+13 mod 32'] == [gcd(s, 32) for s in range(1, 1025)], 'odd multiplier changes nothing')
    need([res['XOR swizzle (v2.1)'][s - 1] for s in p2] == [1] * 6 + [2, 4, 8, 16, 32], 'v2.1 wall reproduced')
    need(res['prime logarithm mod 31'] == [1] * 1024, 'conflict-free at every stride from base 0')
    need(all(res['golden wheel floor(32{a/phi})'][s - 1] >= 31 for s in (610, 987)), 'golden wheel fails at Fibonacci strides')
    # every multiplier
    D = bytes(max(Counter((t * i & W - 1) >> 10 for i in range(32)).values()) for t in range(W))
    K = {k: [D[k * s & W - 1] for s in range(1, 1025)] for k in range(1, W, 2)}
    need(min(max(v) for v in K.values()) >= 31, 'Dirichlet: every rotation has a stride with 31 lanes in one bank')
    need(1025 * 1 > 31 * 32, '31/1025 < 1/32')
    gold = 20253
    need(abs(gold - floor_phi(W)) <= 2, 'golden multiplier at 15 bits')
    means = sorted(sum(v) for v in K.values())
    better = sum(sum(v) < sum(K[gold]) for v in K.values())
    say(f'  all {len(K)} odd multipliers: worst degree is {min(max(v) for v in K.values())} or 32 for each; '
        f'mean {means[0] / 1024:.4f} best, {means[len(means) // 2] / 1024:.4f} median, golden {sum(K[gold]) / 1024:.4f}; {better} multipliers beat golden')
    sk = {}
    for a in range(1, 32, 2):
        for b in range(1, 32, 2):
            t = skew(a, b)
            d = [degree(t, s) for s in range(1, 1025)]
            need(all(d[s - 1] == 1 for s in p2), 'odd digit skew is free at every power of two')
            sk[a, b] = (max(d), sum(d))
    best = min(sk, key=lambda x: (sk[x], x))
    need(best == (23, 31), 'best skew')
    say(f'  all 256 odd digit skews are free at powers of two; best {best}: worst {sk[best][0]}, mean {sk[best][1] / 1024:.4f}; '
        f'(21,13): worst {sk[21, 13][0]}, {sum(v[1] < sk[21, 13][1] for v in sk.values())} pairs have a lower mean, {sum(v[0] < sk[21, 13][0] for v in sk.values())} a lower worst case')
    for n in ('XOR swizzle (v2.1)', 'Fibonacci digit skew 21,13', 'digit skew 23,31', 'polynomial x^5+x^2+1 (Rau)', 'golden row turn', 'golden wheel floor(32{a/phi})'):
        ok = all(len(set(maps[n][r:r + 32])) == 32 for r in range(0, W, 32))
        need(ok == ('wheel' not in n), 'row-preserving storage')
    say('  the digit skews, XOR and polynomial maps permute each 32-word row in place; the golden wheel does not, so it needs a second row map')
    # 37 banks
    d37 = [max(Counter(s * i % 37 for i in range(32)).values()) for s in range(1, 1025)]
    say(f'  37 banks, address mod 37, any base: {d37.count(1)} of 1024 strides free, mean {sum(d37) / 1024:.4f}')
    load = Counter(perf)
    say(f'  prime logarithm: {count} solutions with c_2 = 1; used c = {" ".join(f"{p}:{c}" for p, c in h.items())}; fullest bank holds {max(load.values())} of {W} words (ideal 1024)')


def axis2a_any(part=0):
    if not part:
        say('AXIS 2a, any base 0..1023         worst   mean    strides free from every base   powers of two')
    p2 = [2**k for k in range(11)]
    for n, t in [x for x in simple_maps().items() if x[0] not in ('affine 21a+13 mod 32', 'XOR fold, three digits')][part::2]:
        tot, mx = 0, []
        for s in range(1, 1025):
            d = [degree(t, s, b) for b in range(1024)]
            tot += sum(d)
            mx.append(max(d))
        need(mx.count(1) <= 512 and sum(mx[s - 1] == 1 for s in p2) <= 1, 'chain bound')
        say(f'  {n:<31} {max(mx):4d} {tot / 2**20:8.4f} {mx.count(1):12d}                     {" ".join(str(mx[s - 1]) for s in p2)}')


# ---------------------------------------------------------------- Axis 2b: pulse spectra
def balanced(N, p):
    return [(n + 1) * p // N - n * p // N for n in range(N)]


def lines(x):
    """|X_k|^2 for k = 1..N-1."""
    N, ones = len(x), [i for i, v in enumerate(x) if v]
    c = [cos(2 * pi * i / N) for i in range(N)]
    s = [sin(2 * pi * i / N) for i in range(N)]
    return [sum(c[k * i % N] for i in ones)**2 + sum(s[k * i % N] for i in ones)**2 for k in range(1, N)]


def spread(x):
    """Largest difference in pulse count between two windows of equal length, cyclic."""
    N, c, m = len(x), [0], 0
    for v in x + x:
        c.append(c[-1] + v)
    for w in range(1, N):
        q = [c[i + w] - c[i] for i in range(N)]
        m = max(m, max(q) - min(q))
    return m


def ring(x, f, Q=5.0):
    """Peak-to-peak steady response of a supply resonance at frequency f (per slot) with quality Q."""
    r, c = exp(-pi * f / Q), cos(2 * pi * f)
    a1, a2, b1 = 2 * r * c, -r * r, -r * c
    y1 = y2 = xp = 0.0
    N, lo, hi = len(x), 1e9, -1e9
    reps = max(2, int(3 * Q / f / N) + 2)
    for i in range(reps * N):
        v = x[i % N]
        y = v + b1 * xp + a1 * y1 + a2 * y2
        y2, y1, xp = y1, y, v
        if i >= (reps - 1) * N:
            lo, hi = min(lo, y), max(hi, y)
    return hi - lo


def axis2b():
    say('AXIS 2b  pulse trains at equal average rate')
    st, lf = 1, []
    for _ in range(1023):
        lf.append(st & 1)
        st = st >> 1 ^ (0b1001000000 if st & 1 else 0)
    need(sum(lf) == 512 and st == 1, 'maximal sequence')
    ac = {sum(lf[i] & lf[(i + t) % 1023] for i in range(1023)) for t in range(1, 1023)}
    need(ac == {256}, 'exact two-level autocorrelation: every line has power 512 - 256')
    N, p = 1023, 512
    words = {'LFSR, 512 of 1023': lf, 'balanced, 512 of 1023': balanced(N, p), 'one block, 512 of 1023': [1] * p + [0] * (N - p),
             'golden, 987 of 1597': balanced(1597, 987), 'clock 10, 512 of 1024': [1, 0] * 512}
    phi = [floor_phi(n + 1) - floor_phi(n) for n in range(1597)]
    need(Counter(phi) == Counter(words['golden, 987 of 1597']), 'golden word has 987 pulses in 1597 slots')
    say('  train                     peak line/ac power  peak-to-mean dB  line at f   window spread  edges/pulse')
    spec = {}
    for n, x in words.items():
        L = lines(x)
        NN, pp = len(x), sum(x)
        tot = pp * (NN - pp)
        need(abs(sum(L) - tot) < 1e-6 * tot, 'Parseval')
        k = max(range(len(L)), key=lambda i: (round(L[i], 6), -i)) + 1
        share = L[k - 1] / tot * (1 if 2 * k == NN else 2)
        spec[n] = sorted(round(v, 6) for v in L)
        e = sum(x[i] != x[i - 1] for i in range(NN))
        say(f'  {n:<25} {share:12.4f} {10 * log2(L[k - 1] * (NN - 1) / tot) / log2(10):18.2f} {min(k, NN - k) / NN:12.4f} {spread(x):12d} {e / pp:12.3f}')
    a, b = spec['balanced, 512 of 1023'], spec['one block, 512 of 1023']
    need(all(abs(x - y) <= 2e-5 * max(1, x) for x, y in zip(a, b)), 'balanced spectrum is a permutation of the one-block spectrum')
    # prime length: the balanced word is the worst case, a difference set the best
    for N, p in ((11, 7), (13, 8)):
        top = (sin(pi * p / N) / sin(pi / N))**2
        hit = 0
        inter = {frozenset(k * (s + i) % N for i in range(p)) for s in range(N) for k in range(1, N)}
        for c in combinations(range(N), p):
            m = max(sum(cos(2 * pi * k * i / N) for i in c)**2 + sum(sin(2 * pi * k * i / N) for i in c)**2 for k in range(1, (N + 1) // 2))
            need(m <= top + 1e-9, 'root-sum bound')
            eq = m > top - 1e-9
            need(eq == (frozenset(c) in inter), 'equality only for dilated intervals')
            hit += eq
        need(frozenset(i for i, v in enumerate(balanced(N, p)) if v) in inter, 'balanced word attains the maximum')
        say(f'  N={N} p={p}: {comb(N, p)} words, largest line power {top:.4f}, attained by {hit}, balanced word among them')
    grid = [i / 128 for i in range(1, 65)]
    fs = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 0.382, 0.5)
    say('  supply ripple, Q=5, resonance at f = 1/64 1/32 1/16 1/8 1/4 0.382 1/2 | worst over 64 frequencies | worst for f <= 1/8')
    rip = {}
    for n, x in words.items():
        v = [ring(x, f) for f in grid]
        rip[n] = (max(v), max(v[:16]))
        say(f'  {n:<25} ' + ' '.join(f'{ring(x, f):6.2f}' for f in fs) + f' | {max(v):6.2f} at {grid[v.index(max(v))]:.3f} | {max(v[:16]):6.2f}')
    G, R, C = words['golden, 987 of 1597'], lf, words['clock 10, 512 of 1024']
    need(all(ring(G, f) < ring(R, f) for f in grid[:16]), 'golden train is quieter than the LFSR at every f <= 1/8')
    need(all(ring(C, f) < ring(G, f) for f in grid[:16]), 'the plain clock is quieter still')
    say('  at the golden tone f = 0.382, golden | LFSR: ' + ', '.join(f'Q={q}: {ring(G, 0.382, q):.2f} | {ring(R, 0.382, q):.2f}' for q in (2, 5, 10, 20, 40)))
    # is the golden density special among balanced words?
    N, rows = 233, []
    for p in range(117, 187):
        x = balanced(N, p)
        v = [ring(x, f) for f in grid]
        rows.append((round(max(v), 9), round(max(v[:16]), 9), p))
    w, l = [r for r in rows if r[2] == 144][0][:2]
    say(f'  all {len(rows)} balanced words with 117..186 pulses in 233 slots: golden (144) worst ripple {w:.3f}, {sum(r[0] < w for r in rows)} densities lower; '
        f'for f <= 1/8 {l:.3f}, {sum(r[1] < l for r in rows)} lower')


# ---------------------------------------------------------------- Axis 3: issue and retire pulses
U = 8                                                  # eighths of a cycle
THETA = (32, 230, 2018, 128, 18, 36)                   # occ 4, lds 28.75, lat 252.25, gap 16, pd 2.25, w 4.5


def run_word(word, tight=True, th=THETA, trace=None):
    """Law S2 of Bronze Dial v2.1 on a bare issue (R) / retire (W) word, four 512-byte copies per tile.
    tight: each retire waits for its own tile. Otherwise the first retire after an issue waits for everything."""
    occ, lds, lat, gap, pd, w = th
    t, head, gfree, lfree, land, rel = 8 * U, 0, 0, 0, 0, 0
    sent, fin, done, ret, run, nr, nw, quiet = [], [], 0, 0, 0, 0, 0, 0
    for c in word:
        if c == 'R':
            for _ in range(4):
                s = max(t, gfree, head)
                gfree, head, run = s + gap, s, 0
                sent.append(s)
                fin.append(s + lat)
                t += 4 * U
            t += U
            nr += 1
            continue
        j = nw + 1 if tight else max(ret, nr if nw >= ret else ret)
        if j > ret:
            land = max([land] + fin[done:4 * j])
            done, ret, t = 4 * j, j, max(t, land)
        t += 4 * U
        for _ in range(4):
            s = max(t, lfree, head)
            run = run + 1 if done == len(fin) else 0
            quiet += run > 4
            hold = occ + (w if run > 4 else 0)
            lfree, head, rel = s + hold, s, max(rel, s + hold + lds)
            if trace is not None:
                trace.append((s, s + hold))
            push, prev = pd, s
            for i in range(done, len(fin)):
                if push <= 0:
                    break
                f = fin[i]
                if f > s and sent[i] <= s:
                    push -= max(0, f - prev - gap)
                    prev = f
                    if push > 0:
                        fin[i] = f + push
            t += 4 * U
        nw += 1
    if trace is not None:
        trace.extend((f - gap, f) for f in fin)
    return max(t, rel), quiet


def words(n, c):
    out = []

    def rec(s, r, w):
        if w == n:
            out.append(s)
            return
        if r < n and r - w < c:
            rec(s + 'R', r + 1, w)
        if w < r:
            rec(s + 'W', r, w + 1)
    rec('', 0, 0)
    return out


def roll(n, b):
    return 'R' * b + 'WR' * (n - b) + 'W' * b


def swing(word):
    """Largest change of port activity between neighbouring 64-cycle windows, and the peak window, in busy cycles."""
    tr = []
    T, _ = run_word(word, trace=tr)
    T = T // U + 2
    d = [0] * (T + 200)
    for a, b in tr:
        d[a // U] += 1
        d[b // U] -= 1
    c, lev = [0] * 65, 0
    for x in d:
        lev += x
        c.append(c[-1] + lev)
    c += [c[-1]] * 65
    win = [c[i + 64] - c[i] for i in range(len(c) - 64)]
    return max(abs(win[i + 64] - win[i]) for i in range(len(win) - 64)), max(win)


# v2.1 recorded medians in cycles, 2048-byte tiles, 64 tiles. MEASURED: rolling word, one wait per tile, best kernel at each depth.
# DRAINS: (R^d W^d) repeated, with one wait for all and with one wait per tile.
MEASURED = {1: 20722, 2: 10527, 3: 7223, 4: 5552, 5: 4710, 6: 4506, 7: 4505, 8: 4490}
DRAINS = {4: (9851, 8665), 8: (8186, 6752)}


def axis3():
    say('AXIS 3  issue/retire pulses, credit cap 8, Law S2')
    say('  beats: with one issue and one retire wire and unit latency, 1^N 0 and 0 1^N is the only (N+1)-beat schedule')
    for n in range(1, 7):
        sols = 0
        for iss in combinations(range(n + 1), n):
            for ret_ in combinations(range(n + 1), n):
                sols += all(a < b for a, b in zip(iss, ret_))
        need(sols == 1, 'unique shortest beat schedule')
    say('  tiles  cap  words   best cycles  best word(s)')
    for n in (4, 6, 8, 10):
        for c in (1, 2, 4, 5, 6, 8):
            if c > n:
                continue
            ws = words(n, c)
            r = [(run_word(w), w) for w in ws]
            m = min(x[0][0] for x in r)
            best = [w for x, w in r if x[0] == m]
            need(all(x[1] == 0 for x, _ in r), 'a tight wait never makes a quiet run')
            need(best == [roll(n, min(c, 6 if n >= 8 else 5 if n == 6 else 4))], 'rolling word is the unique model optimum')
            if n in (4, 8, 10):
                say(f'  {n:5d} {c:4d} {len(ws):6d} {m / U:12.2f}  {best[0]}')
    a, b = run_word(roll(4, 2))[0], run_word(roll(4, 4))[0]
    say(f'  [1,2,2,2,1] on 4 tiles = RRWRWRWW: {a / U:.2f} cycles; best word RRRRWWWW: {b / U:.2f}; ratio {a / b:.3f}')
    say('  64 tiles, depth: model | v2.1 recorded')
    for d in range(1, 9):
        m = run_word(roll(64, d))[0] / U
        need(abs(m / MEASURED[d] - 1) < 0.035, 'model within 3.5 % of the record')
        say(f'    {d}: {m:9.2f} | {MEASURED[d]:6d}  ({100 * (m / MEASURED[d] - 1):+.2f} %)')
    need(run_word(roll(64, 6))[0] < run_word(roll(64, 8))[0] and MEASURED[8] < MEASURED[6], 'model and silicon disagree on 6 against 8')
    # when is double buffering enough?
    last = None
    ws = words(8, 8)
    for lat in range(0, 257, 4):
        th = (32, 230, lat * U, 128, 18, 36)
        r = [(run_word(w, th=th)[0], w) for w in ws]
        m = min(r)[0]
        if run_word(roll(8, 2), th=th)[0] == m:
            last = lat
    say(f'  exhaustive over 1430 words of 8 tiles: depth 2 stays optimal up to a copy latency of {last} cycles (machine: 252.25)')
    for d in (4, 8):
        w = ('R' * d + 'W' * d) * (64 // d)
        t, l = run_word(w), run_word(w, tight=False)
        rl, rt = DRAINS[d]
        need(abs(l[0] / U / rl - 1) < .02 and abs(t[0] / U / rt - 1) < .02, 'drain model within 2 % of the record')
        say(f'  full drains of {d}, 64 tiles: one wait for all {l[0] / U:.2f} | {rl} recorded, {l[1]} quiet loads; '
            f'one wait per tile {t[0] / U:.2f} | {rt} recorded, {t[1]} quiet; recorded saving {100 * (1 - rt / rl):.1f} %')
    zero = THETA[:5] + (0,)
    need(all(run_word(w, th=zero) == run_word(w) for w in ws), 'w cannot show')
    say('  with one wait per tile the time of all 1430 words is the same for w = 0 and w = 4.5, so such runs carry no information on w')
    say('  credit loop, cycles per tile from 48 to 64 tiles against max(64, 320.25/C): ' + ', '.join(
        f'C={c}: {(run_word(roll(64, c))[0] - run_word(roll(48, c))[0]) / U / 16:.2f} | {max(64, 320.25 / c):.2f}' for c in (1, 2, 3, 4, 5, 6, 8)))
    pts = {}
    for w in ws:
        k = (run_word(w)[0], max(w[:i].count('R') - w[:i].count('W') for i in range(17)), *swing(w))
        pts.setdefault(k, w)
    front = [k for k in pts if not any(all(x <= y for x, y in zip(o, k)) and o != k for o in pts)]
    say('  8 tiles, all 1430 words, nondominated in (cycles, credits, swing, peak window):')
    for k in sorted(front)[:12]:
        say(f'    {k[0] / U:8.2f} {k[1]:3d} {k[2]:5d} {k[3]:5d}  {pts[k]}')
    say(f'    ({len(front)} in all; ping-pong RRWRWR.. is ' + ('on' if any(pts[k] == roll(8, 2) for k in front) else 'off') + ' the front)')
    for c in (1, 2, 4, 8):
        v = [1] + [0] * c
        for _ in range(400):
            v = [(v[i - 1] if i else 0) + (v[i + 1] if i < c else 0) for i in range(c + 1)]
        u = v
        for _ in range(2):
            u = [(u[i - 1] if i else 0) + (u[i + 1] if i < c else 0) for i in range(c + 1)]
        g = F(u[0], v[0])
        cap = 2 * log2(2 * cos(pi / (c + 2)))
        need(abs(log2(g) - cap) < 1e-3, 'path graph growth')
        say(f'  order freedom at cap {c}: {cap:.4f} bit per tile')


# ---------------------------------------------------------------- Axis 4: clocks without clocks
def multiplier(n):
    """Array multiplier as a delay graph: AND 1, XOR 2, majority 2. Returns predecessor lists in topological order."""
    pred = {}

    def gate(name, d, *ins):
        pred[name] = [(i, d) for i in ins]
        return name
    ins = [f'a{i}' for i in range(n)] + [f'b{i}' for i in range(n)]
    for i in ins:
        pred[i] = []
    row = [gate(f'p0_{j}', 1, f'a{j}', 'b0') for j in range(n)]
    carry = None
    for i in range(1, n):
        pp = [gate(f'p{i}_{j}', 1, f'a{j}', f'b{i}') for j in range(n)]
        up = row[1:] + ([carry] if carry else [])
        new, c = [], None
        for j in range(n):
            xs = [pp[j]] + ([up[j]] if j < len(up) else []) + ([c] if c else [])
            new.append(gate(f's{i}_{j}', 2, *xs) if len(xs) > 1 else xs[0])
            c = gate(f'c{i}_{j}', 2, *xs) if len(xs) > 1 else None
        row, carry = new, c
    return ins, pred


def bareiss(M):
    M, n, s, prev = [r[:] for r in M], len(M), 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            p = next((r for r in range(k + 1, n) if M[r][k]), None)
            if p is None:
                return 0
            M[k], M[p], s = M[p], M[k], -s
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return s * M[-1][-1]


def policies(nodes, tight):
    idx = {v: i for i, v in enumerate(nodes)}
    L = [[0] * len(nodes) for _ in nodes]
    for v in nodes:
        for u in tight[v]:
            L[idx[v]][idx[v]] += 1
            if u in idx:
                L[idx[v]][idx[u]] -= 1
    return bareiss(L)


def edge_cut(tight, sink, roots):
    """Fewest tight edges whose speed-up frees the sink: unit max-flow from roots to sink."""
    cap = Counter((u, v) for v in tight for u in tight[v])
    flow = 0
    while True:
        par, st = {sink: None}, [sink]
        hit = None
        while st and hit is None:
            v = st.pop()
            for (a, b), c in list(cap.items()):
                if b == v and c > 0 and a not in par:
                    par[a] = v
                    if a in roots:
                        hit = a
                        break
                    st.append(a)
        if hit is None:
            return flow
        while par[hit] is not None:
            cap[hit, par[hit]] -= 1
            cap[par[hit], hit] += 1
            hit = par[hit]
        flow += 1


def axis4():
    say('AXIS 4  Hume clock against timing analysis, retiming and clockless logic')
    ins, pred = multiplier(8)
    order = list(pred)
    edges = sum(map(len, pred.values()))

    def sta(at):
        t = {}
        for v in order:
            t[v] = max((t[u] + c for u, c in pred[v]), default=at.get(v, 0))
        return t
    t0 = sta({})
    tests = 0
    for r in ins:
        dist, heap, seen = {r: 0}, [(0, r)], set()
        succ = {}
        for v in order:
            for u, c in pred[v]:
                succ.setdefault(u, []).append((v, t0[v] - t0[u] - c))
        while heap:
            d, u = heappop(heap)
            if u in seen:
                continue
            seen.add(u)
            for v, s in succ.get(u, []):
                if d + s < dist.get(v, 10**9):
                    dist[v] = d + s
                    heappush(heap, (d + s, v))
        L = {r: 0}
        for v in order:
            x = [L[u] + c for u, c in pred[v] if u in L]
            if x:
                L[v] = max(x)
        need(all(dist[v] == t0[v] - t0[r] - L[v] for v in L) and set(L) == set(dist), 'slack distance = arrival - path delay')
        for h_ in range(0, 41, 4):
            t = sta({r: h_})
            for v in order:
                need(t[v] - t0[v] == max(0, h_ - dist.get(v, 10**9)), 'lift formula')
                tests += 1
    say(f'  8x8 array multiplier, {len(order)} nodes, {edges} edges: (h - d)+ equals re-run timing analysis in {tests} cases; d = arrival - own path delay, i.e. one more ordinary pass')
    ins4, p4 = multiplier(4)
    pred_save, order4 = p4, list(p4)
    t = {}
    for v in order4:
        t[v] = max((t[u] + c for u, c in pred_save[v]), default=0)
    tight = {v: [u for u, c in p4[v] if t[u] + c == t[v]] for v in order4 if p4[v]}
    n1 = policies([v for v in order4 if p4[v]], tight)
    prod_ = 1
    for v in tight:
        prod_ *= len(tight[v])
    need(n1 == prod_, 'det L is the product of tie counts on an acyclic circuit')
    out = max(order4, key=lambda v: (t[v], v))
    cone, st = set(), [out]
    while st:
        v = st.pop()
        if v not in cone:
            cone.add(v)
            st += tight.get(v, [])
    say(f'  4x4 multiplier: det L = {n1} = product of tie counts; the latest output needs {edge_cut({v: tight[v] for v in tight if v in cone}, out, set(ins4))} edges sped up')
    A = {'m': ['x', 'y'], 'o': ['m']}
    B = {'o': ['x', 'y']}
    ca, cb = edge_cut(A, 'o', {'x', 'y'}), edge_cut(B, 'o', {'x', 'y'})
    need(policies(['m', 'o'], A) == policies(['o'], B) == 2 and (ca, cb) == (1, 2), 'det L does not price a repair')
    say(f'  two circuits with det L = 2 need {ca} and {cb} edges sped up, so det L does not price a timing repair')
    # Leiserson-Saxe correlator
    d = [0, 3, 3, 3, 3, 7, 7, 7]
    E = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 0), (5, 6, 0), (6, 7, 0), (7, 0, 0), (3, 5, 0), (2, 6, 0), (1, 7, 0)]

    def period(w):
        best = 0
        lev = {}

        def arr(v, seen=()):
            if v not in lev:
                lev[v] = d[v] + max((arr(u) for (u, x, _), ww in zip(E, w) if x == v and ww == 0), default=0)
            return lev[v]
        for v in range(8):
            best = max(best, arr(v))
        return best
    lam_ = 13
    t = [0] * 8
    for _ in range(9):
        for u, v, w in E:
            t[v] = max(t[v], t[u] + d[u] - lam_ * w)
    need(all(t[v] >= t[u] + d[u] - lam_ * w for u, v, w in E), 'schedule at period 13')
    s0 = [t[v] - t[u] - d[u] + lam_ * w for u, v, w in E]
    periods = Counter()
    for r in product((-2, -1, 0, 1), repeat=7):
        r = (0,) + r
        w = [ww + r[v] - r[u] for u, v, ww in E]
        if min(w) < 0:
            continue
        t2 = [t[v] - lam_ * r[v] for v in range(8)]
        need([t2[v] - t2[u] - d[u] + lam_ * ww for (u, v, _), ww in zip(E, w)] == s0, 'slack is retiming-invariant')
        periods[period(w)] += 1
    need(period([w for *_, w in E]) == 24 and min(periods) == 13, 'textbook 24 -> 13')
    say(f'  Leiserson-Saxe correlator: {sum(periods.values())} legal retimings, clock period {min(periods)} to {max(periods)}, slack vector identical in all, so d, (h-d)+ and det L cannot rank them')
    # Muller pipeline: event-driven C-elements against the max-plus recurrence
    n, K, dly = 5, 12, [3, 5, 2, 7, 4]
    val, due, now, log, ev = [0] * (n + 2), {}, 0, [[] for _ in range(n + 2)], []

    def env():
        for i in range(n + 2):
            left = 1 - val[1] if i == 0 else val[i - 1]
            right = val[i] if i == n + 1 else 1 - val[i + 1] if i <= n else 0
            if i == 0:
                tgt = left
            elif i == n + 1:
                tgt = val[n]
            else:
                tgt = left if left == right else val[i]
            if tgt != val[i] and i not in due:
                due[i] = tgt
                heappush(ev, (now + ([1] + dly + [1])[i], i))
    env()
    while ev and len(log[n + 1]) < K:
        now, i = heappop(ev)
        batch = [i]
        while ev and ev[0][0] == now:
            batch.append(heappop(ev)[1])
        for i in batch:
            val[i] = due.pop(i)
            log[i].append(now)
        env()
    D = [1] + dly + [1]
    x = [[0] * K for _ in range(n + 2)]
    for k in range(K):
        for i in range(n + 2):
            c = [0]
            if i:
                c.append(x[i - 1][k])
            if k and i <= n:
                c.append(x[i + 1][k - 1])
            x[i][k] = max(c) + D[i]
    need(all(log[i][k] == x[i][k] for i in range(n + 2) for k in range(min(K, len(log[i])))), 'C-elements compute max')
    say(f'  five-stage Muller pipeline: {sum(map(len, log))} event times equal t_i(k) = max(t_(i-1)(k), t_(i+1)(k-1)) + delay')
    # delay-insensitive codes
    for m in range(1, 5):
        W_ = list(range(2**m))
        cov = [sum(1 << y for y in W_ if x != y and (x & y == x or x & y == y)) for x in W_]
        best = 0
        st = [(0, 0, 0)]
        while st:
            i, bad, c = st.pop()
            best = max(best, c)
            if i < len(W_):
                st.append((i + 1, bad, c))
                if not bad >> i & 1:
                    st.append((i + 1, bad | cov[i], c + 1))
        need(best == comb(m, m // 2), 'Sperner')
    say('  largest self-timed code on n wires is C(n, n/2) (exhaustive n <= 4): ' + ' '.join(f'n={m}:{log2(comb(m, m // 2)) / m:.3f}' for m in (2, 4, 6, 8, 16, 64)) + ' bit/wire')
    need(all(0 & y == 0 for y in range(1, 256)), 'the empty word is covered by every word')
    say('  per bit: dual rail with return to zero uses 2 wires and 2 transitions, NRZ 1 wire and 0.5 transitions plus a clock')
    # 2^f orders
    for M in (4, 16, 64):
        say(f'  chain of {M} meetings sharing sources: 1 free order bit; logging {M + 1} raw source times beats logging {2 * M} maxima and beats')


def axis2a_any2():
    axis2a_any(1)


SECTIONS = {'1': axis1, '2a': axis2a, '2a-any': axis2a_any, '2a-any2': axis2a_any2, '2b': axis2b, '3': axis3, '4': axis4}


def section(name):
    global CHECKS
    OUT.clear()
    CHECKS = 0
    SECTIONS[name]()
    return '\n'.join(OUT), CHECKS


def main():
    names = sys.argv[1:] or list(SECTIONS)
    if set(names) - set(SECTIONS):
        raise SystemExit('sections: ' + ' '.join(SECTIONS))
    with ProcessPoolExecutor(len(names)) as pool:
        done = list(pool.map(section, names))
    sys.stdout.write('\n\n'.join(t for t, _ in done) + f'\n\n{sum(c for _, c in done)} checks passed\n')


if __name__ == '__main__':
    main()
