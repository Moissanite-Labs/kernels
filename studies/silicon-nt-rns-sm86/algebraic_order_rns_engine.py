#!/usr/bin/env python3
"""Exact algebraic-order residue number system engine.

Split rings, all arithmetic in Python int (0 ULP on the integer identity):

  gaussian    Z[i] / (p) ~ F_p x F_p                         p ≡ 1 (mod 4)
  eisenstein  Z[w] / (p) ~ F_p x F_p                         p ≡ 1 (mod 3)
  hurwitz     H_Hurw(Z) / (p) ~ M_2(F_p)                     every odd prime
  cl20        Cl(2,0)(Z) / (p) ~ M_2(F_p)                    every odd prime
  cl30        Cl(3,0)(Z) / (p) ~ M_2(F_p) x M_2(F_p)         p ≡ 1 (mod 4)
  cl06        Cl(0,6)(Z) / (p) ~ M_8(F_p)                    every odd prime
  cl13        Cl(1,3)(Z) / (m) ~ M_4(Z/mZ)                  every odd modulus
  e8_zorn     Zorn vector matrices / (2^k)                  k = 8, 16, 32

Hurwitz elements are stored as the Lipschitz image D(h) = 2 h
(all four coordinates even, or all four odd). Products divide by 2 in Z.
The factor of 2 is never a CRT prime.

The integer reference multiplies in the order itself. The residue path
multiplies only after Phi_p, the explicit Artin-Wedderburn map. Those two
implementations share no multiplication routine.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Callable


class ExactnessError(RuntimeError):
    """Raised when an integer identity or an isomorphism check fails."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise ExactnessError(message)


def modinv(a: int, p: int) -> int:
    return pow(a % p, -1, p)


def egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return (a, 1, 0) if a >= 0 else (-a, -1, 0)
    g, x, y = egcd(b, a % b)
    return g, y, x - (a // b) * y


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def primes_up_to(limit: int) -> list[int]:
    if limit < 2:
        return []
    sieve = [True] * (limit + 1)
    sieve[0] = False
    sieve[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            step = i * i
            sieve[step : limit + 1 : i] = [False] * (((limit - step) // i) + 1)
    return [i for i, flag in enumerate(sieve) if flag]


def sqrt_mod_prime(a: int, p: int) -> int | None:
    """Return a square root of a mod p, or None. Brute force: p stays small."""
    aa = a % p
    for x in range(p):
        if (x * x) % p == aa:
            return x
    return None


def find_s_t_minus_one(p: int) -> tuple[int, int]:
    """Return s, t with s^2 + t^2 ≡ -1 (mod p). Prefer t = 0 when p ≡ 1 (mod 4)."""
    if p % 4 == 1:
        root = sqrt_mod_prime(p - 1, p)
        require(root is not None, "p ≡ 1 (mod 4) but -1 is not a square")
        return root, 0
    target = p - 1
    for s in range(p):
        t2 = (target - s * s) % p
        t = sqrt_mod_prime(t2, p)
        if t is not None:
            return s, t
    raise ExactnessError("no solution of s^2 + t^2 = -1")


def cube_root_mod(p: int) -> int:
    """Primitive cube root mod p: rho^2 + rho + 1 ≡ 0, p ≡ 1 (mod 3)."""
    require(p % 3 == 1, "cube root requires p ≡ 1 (mod 3)")
    disc = sqrt_mod_prime(-3 % p, p)
    require(disc is not None, "sqrt(-3) missing")
    inv2 = modinv(2, p)
    rho = ((-1 + disc) * inv2) % p
    require((rho * rho + rho + 1) % p == 0 and rho % p != 1, "bad cube root")
    return rho


class LCG:
    """Fixed 64-bit LCG. Same stream on every interpreter."""

    def __init__(self, seed: int) -> None:
        self.state = seed & ((1 << 64) - 1)

    def next_u64(self) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state

    def randint(self, lo: int, hi: int) -> int:
        span = hi - lo + 1
        require(span > 0, "empty randint range")
        return lo + (self.next_u64() % span)


def matmul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    k = len(b)
    bt = list(zip(*b))
    out = []
    for i in range(n):
        ai = a[i]
        row = []
        for j in range(m):
            bj = bt[j]
            acc = 0
            for t in range(k):
                acc += ai[t] * bj[t]
            row.append(acc)
        out.append(row)
    return out


def matmul_mod(a: list[list[int]], b: list[list[int]], p: int) -> list[list[int]]:
    n = len(a)
    bt = list(zip(*b))
    out = []
    for i in range(n):
        ai = a[i]
        row = []
        for j in range(n):
            bj = bt[j]
            acc = 0
            for t in range(n):
                acc += ai[t] * bj[t]
            row.append(acc % p)
        out.append(row)
    return out


def mat_add(a: list[list[int]], b: list[list[int]], scale_b: int = 1) -> list[list[int]]:
    return [
        [a[i][j] + scale_b * b[i][j] for j in range(len(a[0]))]
        for i in range(len(a))
    ]


def mat_scale(a: list[list[int]], s: int) -> list[list[int]]:
    return [[s * v for v in row] for row in a]


def mat_mod(a: list[list[int]], p: int) -> list[list[int]]:
    return [[v % p for v in row] for row in a]


def eye(n: int, scale: int = 1) -> list[list[int]]:
    return [[scale if i == j else 0 for j in range(n)] for i in range(n)]


def kron(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    m = len(b)
    out = [[0] * (n * m) for _ in range(n * m)]
    for i in range(n):
        for j in range(n):
            aij = a[i][j]
            if aij == 0:
                continue
            for k in range(m):
                for ell in range(m):
                    out[i * m + k][j * m + ell] = aij * b[k][ell]
    return out


def flatten_row_major(a: list[list[int]]) -> list[int]:
    out: list[int] = []
    for row in a:
        out.extend(row)
    return out


def unflatten_row_major(vals: list[int], n: int) -> list[list[int]]:
    return [vals[i * n : (i + 1) * n] for i in range(n)]


def invert_mod(a: list[list[int]], p: int) -> list[list[int]]:
    """Inverse of a square matrix over F_p. Exact, no floating point."""
    n = len(a)
    aug = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] % p != 0:
                pivot = r
                break
        require(pivot is not None, "singular matrix over F_p")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = modinv(aug[col][col], p)
        for c in range(2 * n):
            aug[col][c] = (aug[col][c] * inv) % p
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col] % p
            if factor == 0:
                continue
            for c in range(2 * n):
                aug[r][c] = (aug[r][c] - factor * aug[col][c]) % p
    return [row[n:] for row in aug]


def _factorize(n: int) -> list[tuple[int, int]]:
    fac: list[tuple[int, int]] = []
    rest = n
    d = 2
    while d * d <= rest:
        if rest % d == 0:
            k = 0
            while rest % d == 0:
                rest //= d
                k += 1
            fac.append((d, k))
        d += 1 if d > 2 else 1
    if rest > 1:
        fac.append((rest, 1))
    return fac


def _lift_inverse(a: list[list[int]], inv: list[list[int]], mod_to: int) -> list[list[int]]:
    """One Newton step. Error divisible by pk becomes divisible by pk^2."""
    n = len(a)
    prod = matmul_mod(a, inv, mod_to)
    correction = [[(2 if i == j else 0) - prod[i][j] for j in range(n)] for i in range(n)]
    return matmul_mod(inv, correction, mod_to)


def _invert_prime_power(a: list[list[int]], p: int, k: int) -> list[list[int]]:
    mod = p ** k
    inv = invert_mod([[x % p for x in row] for row in a], p)
    pk = p
    while pk < mod:
        nxt = pk * pk
        if nxt > mod:
            nxt = mod
        inv = _lift_inverse(a, inv, nxt)
        pk = nxt
    check = matmul_mod(a, inv, mod)
    require(check == eye(len(a), 1), "prime-power inverse failed to lift")
    # eye compares against 1, but matmul_mod already reduced; off-diagonal 0. Good.
    return inv


def invert_odd_modulus(a: list[list[int]], modulus: int) -> list[list[int]]:
    """Inverse over Z/mZ for odd m. Prime path is elimination; composite path is CRT."""
    require(modulus > 1 and modulus % 2 == 1, "inverse modulus must be odd and > 1")
    if is_prime(modulus):
        return invert_mod(a, modulus)
    factors = _factorize(modulus)
    pieces = []
    mods = []
    for p, k in factors:
        pieces.append(_invert_prime_power(a, p, k))
        mods.append(p ** k)
    n = len(a)
    total = 1
    for m in mods:
        total *= m
    out = [[0] * n for _ in range(n)]
    for piece, m in zip(pieces, mods):
        rest = total // m
        scale = (rest * pow(rest, -1, m)) % total
        for i in range(n):
            row_out = out[i]
            row_piece = piece[i]
            for j in range(n):
                row_out[j] = (row_out[j] + row_piece[j] * scale) % total
    return out


def lagrange_pair(modulus: int) -> tuple[int, int]:
    """a, b with a^2 + b^2 ≡ -1 (mod modulus), modulus odd."""
    require(modulus > 1 and modulus % 2 == 1, "Lagrange modulus must be odd")
    if is_prime(modulus):
        return find_s_t_minus_one(modulus)
    factors = _factorize(modulus)
    pairs = []
    mods = []
    for p, k in factors:
        s, t = find_s_t_minus_one(p)
        pk = p
        mod = p ** k
        while pk < mod:
            # Lift F = s^2 + t^2 + 1 = pk * r through one p-power.
            nxt = pk * p
            if nxt > mod:
                nxt = mod
            f = s * s + t * t + 1
            require(f % pk == 0, "Lagrange lift lost the congruence")
            r = f // pk
            if (2 * s) % p != 0:
                u = (-r * pow(2 * s, -1, p)) % p
                s = s + pk * u
            else:
                u = (-r * pow(2 * t, -1, p)) % p
                t = t + pk * u
            s %= nxt
            t %= nxt
            pk = nxt
            require((s * s + t * t + 1) % pk == 0, "Lagrange Hensel step failed")
        pairs.append((s, t))
        mods.append(mod)
    aa = 0
    bb = 0
    total = 1
    for m in mods:
        total *= m
    for (s, t), m in zip(pairs, mods):
        rest = total // m
        scale = (rest * pow(rest, -1, m)) % total
        aa = (aa + s * scale) % total
        bb = (bb + t * scale) % total
    require((aa * aa + bb * bb + 1) % modulus == 0, "CRT Lagrange pair failed")
    return aa, bb


def check_cl13_relations(generators: list[list[list[int]]], modulus: int) -> None:
    squares = (1, modulus - 1, modulus - 1, modulus - 1)
    for i, g in enumerate(generators):
        got = mat_mod(matmul_int(g, g), modulus)
        require(got == eye(4, squares[i] % modulus), "Cl(1,3) generator square failed")
        for j in range(i + 1, 4):
            ab = mat_mod(matmul_int(g, generators[j]), modulus)
            ba = mat_mod(matmul_int(generators[j], g), modulus)
            require(ab == mat_mod(mat_scale(ba, -1), modulus), "Cl(1,3) generators do not anticommute")


def det_bareiss(a: list[list[int]]) -> int:
    """Exact determinant. Division steps must be exact in Z."""
    n = len(a)
    m = [row[:] for row in a]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if m[k][k] == 0:
            pivot = None
            for i in range(k + 1, n):
                if m[i][k] != 0:
                    pivot = i
                    break
            if pivot is None:
                return 0
            m[k], m[pivot] = m[pivot], m[k]
            sign = -sign
        pivot_val = m[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = m[i][j] * pivot_val - m[i][k] * m[k][j]
                require(num % prev == 0, "Bareiss division was not exact")
                m[i][j] = num // prev
            m[i][k] = 0
        prev = pivot_val
    return sign * m[n - 1][n - 1]


def two_valuation(n: int) -> tuple[int, int]:
    require(n != 0, "valuation of zero")
    v = abs(n)
    t = 0
    while v % 2 == 0:
        v //= 2
        t += 1
    sign = -1 if n < 0 else 1
    return t, sign * v


def embed_blocks(blocks: list[list[list[list[int]]]], d: int, p: int) -> list[list[int]]:
    big_n = d * len(blocks)
    out = [[0] * big_n for _ in range(big_n)]
    for i, row in enumerate(blocks):
        for j, block in enumerate(row):
            for a in range(d):
                dest = out[i * d + a]
                src = block[a]
                base = j * d
                for b in range(d):
                    dest[base + b] = src[b] % p
    return out


def extract_blocks(big: list[list[int]], d: int) -> list[list[list[list[int]]]]:
    big_n = len(big)
    count = big_n // d
    blocks: list[list[list[list[int]]]] = []
    for i in range(count):
        row = []
        for j in range(count):
            block = [
                [big[i * d + a][j * d + b] for b in range(d)]
                for a in range(d)
            ]
            row.append(block)
        blocks.append(row)
    return blocks


def crt_symmetric(residues: list[int], moduli: list[int]) -> int:
    total = 1
    for p in moduli:
        total *= p
    acc = 0
    for residue, p in zip(residues, moduli):
        rest = total // p
        acc += (residue % p) * rest * modinv(rest % p, p)
    acc %= total
    if acc > total // 2:
        acc -= total
    return acc


# ---------------------------------------------------------------------------
# Orders: reference multiplication, independent of Phi.
# ---------------------------------------------------------------------------

def lipschitz_mul(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    w, x, y, z = a
    e, f, g, h = b
    return (
        w * e - x * f - y * g - z * h,
        w * f + x * e + y * h - z * g,
        w * g - x * h + y * e + z * f,
        w * h + x * g - y * f + z * e,
    )


def hurwitz_mul(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Product in the doubled Hurwitz representation: D(h1 h2) = lip(D1, D2) / 2."""
    raw = lipschitz_mul(a, b)
    require(all(coord % 2 == 0 for coord in raw), "Hurwitz product was not divisible by 2")
    return (raw[0] // 2, raw[1] // 2, raw[2] // 2, raw[3] // 2)


def gaussian_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    ar, ai = a
    br, bi = b
    return (ar * br - ai * bi, ar * bi + ai * br)


def eisenstein_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    ar, ai = a
    br, bi = b
    return (ar * br - ai * bi, ar * bi + ai * br - ai * bi)


def _cross(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def _dot3(u: tuple[int, int, int], v: tuple[int, int, int]) -> int:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def zorn_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Split-octonion product on [[a, u], [v, b]].

    Dots stay positive. Cross terms are -v×z on the u-output and +u×w on the v-output.
    """
    aa, ua, va, ba = a[0], (a[1], a[2], a[3]), (a[4], a[5], a[6]), a[7]
    cc, wb, zb, db = b[0], (b[1], b[2], b[3]), (b[4], b[5], b[6]), b[7]
    vx = _cross(va, zb)
    ux = _cross(ua, wb)
    out_a = aa * cc + _dot3(ua, zb)
    out_b = ba * db + _dot3(va, wb)
    out_u = tuple(aa * wb[i] + db * ua[i] - vx[i] for i in range(3))
    out_v = tuple(cc * va[i] + ba * zb[i] + ux[i] for i in range(3))
    return (out_a, out_u[0], out_u[1], out_u[2], out_v[0], out_v[1], out_v[2], out_b)


def zorn_norm(elem: tuple[int, ...]) -> int:
    """Quadratic norm ab - u·v. Multiplicative on this product."""
    return elem[0] * elem[7] - _dot3((elem[1], elem[2], elem[3]), (elem[4], elem[5], elem[6]))


# 32 bilinear monomials. Each output coordinate has four of them.
# (output index, sign, left coordinate, right coordinate)
ZORN_TERMS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 0, 0), (0, 1, 1, 4), (0, 1, 2, 5), (0, 1, 3, 6),
    (7, 1, 7, 7), (7, 1, 4, 1), (7, 1, 5, 2), (7, 1, 6, 3),
    (1, 1, 0, 1), (1, 1, 1, 7), (1, -1, 5, 6), (1, 1, 6, 5),
    (2, 1, 0, 2), (2, 1, 2, 7), (2, -1, 6, 4), (2, 1, 4, 6),
    (3, 1, 0, 3), (3, 1, 3, 7), (3, -1, 4, 5), (3, 1, 5, 4),
    (4, 1, 4, 0), (4, 1, 7, 4), (4, 1, 2, 3), (4, -1, 3, 2),
    (5, 1, 5, 0), (5, 1, 7, 5), (5, 1, 3, 1), (5, -1, 1, 3),
    (6, 1, 6, 0), (6, 1, 7, 6), (6, 1, 1, 2), (6, -1, 2, 1),
)


def zorn_mul_terms(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    out = [0, 0, 0, 0, 0, 0, 0, 0]
    for dest, sign, i, j in ZORN_TERMS:
        out[dest] += sign * a[i] * b[j]
    return tuple(out)


def zorn_wrap(elem: tuple[int, ...], modulus: int) -> tuple[int, ...]:
    mask = modulus - 1
    require(modulus > 0 and (modulus & mask) == 0, "wrap modulus must be a power of two")
    return tuple(c & mask for c in elem)


def parity_ok(elem: tuple[int, ...]) -> bool:
    bits = [coord & 1 for coord in elem]
    return all(bit == 0 for bit in bits) or all(bit == 1 for bit in bits)


class CliffordLaw:
    """Geometric product from generator squares only. Sign rules, no matrices."""

    def __init__(self, squares: tuple[int, ...]) -> None:
        require(all(s in (-1, 1) for s in squares), "generator squares must be ±1")
        self.squares = squares
        self.n = len(squares)
        self.rank = 1 << self.n
        self.table = self._build_table()

    def _reduce(self, gens: list[int]) -> tuple[int, int]:
        sign = 1
        while True:
            swapped = False
            j = 0
            while j < len(gens) - 1:
                if gens[j] == gens[j + 1]:
                    sign *= self.squares[gens[j]]
                    del gens[j : j + 2]
                    swapped = True
                elif gens[j] > gens[j + 1]:
                    gens[j], gens[j + 1] = gens[j + 1], gens[j]
                    sign = -sign
                    swapped = True
                    j += 1
                else:
                    j += 1
            if not swapped:
                break
        mask = 0
        for g in gens:
            mask |= 1 << g
        return sign, mask

    def _build_table(self) -> list[list[tuple[int, int]]]:
        table: list[list[tuple[int, int]]] = []
        for left in range(self.rank):
            row: list[tuple[int, int]] = []
            left_gens = [i for i in range(self.n) if (left >> i) & 1]
            for right in range(self.rank):
                gens = left_gens + [i for i in range(self.n) if (right >> i) & 1]
                row.append(self._reduce(gens))
            table.append(row)
        return table

    def mul(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        out = [0] * self.rank
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            row = self.table[i]
            for j, bj in enumerate(b):
                if bj == 0:
                    continue
                sign, k = row[j]
                out[k] += sign * ai * bj
        return tuple(out)


CL20 = CliffordLaw((1, 1))
CL30 = CliffordLaw((1, 1, 1))
CL06 = CliffordLaw((-1, -1, -1, -1, -1, -1))
CL13 = CliffordLaw((1, -1, -1, -1))

LAW = {
    "cl20": CL20,
    "cl30": CL30,
    "cl06": CL06,
    "cl13": CL13,
}


def reference_mul(algebra: str, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if algebra == "gaussian":
        return gaussian_mul((a[0], a[1]), (b[0], b[1]))
    if algebra == "eisenstein":
        return eisenstein_mul((a[0], a[1]), (b[0], b[1]))
    if algebra == "hurwitz":
        return hurwitz_mul((a[0], a[1], a[2], a[3]), (b[0], b[1], b[2], b[3]))
    if algebra == "e8_zorn":
        return zorn_mul(a, b)
    return LAW[algebra].mul(a, b)


def reference_add(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))


def reference_matmul(algebra: str, left: list[list[tuple[int, ...]]], right: list[list[tuple[int, ...]]]) -> list[list[tuple[int, ...]]]:
    n = len(left)
    out: list[list[tuple[int, ...]]] = []
    for i in range(n):
        row: list[tuple[int, ...]] = []
        for j in range(n):
            acc: tuple[int, ...] | None = None
            for k in range(n):
                prod = reference_mul(algebra, left[i][k], right[k][j])
                acc = prod if acc is None else reference_add(acc, prod)
            require(acc is not None, "empty matmul")
            row.append(acc)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Explicit integer / mod-p isomorphisms.
# ---------------------------------------------------------------------------

I2 = [[1, 0], [0, 1]]
X2 = [[0, 1], [1, 0]]
Z2 = [[1, 0], [0, -1]]
J2 = [[0, -1], [1, 0]]
_PAULI = {"I": I2, "X": X2, "Z": Z2, "J": J2}

# Six mutually anticommuting elements of M_8(Z), each squaring to -I.
# Kronecker labels over {I, X, Z, J}. Any six of a maximal anticommuting
# 7-frame. The induced basis map Cl(0,6) -> M_8 has determinant 2^96.
CL06_GENERATOR_LABELS = ("IIJ", "IJX", "XJZ", "ZJZ", "JIZ", "JXX")


def cl06_generator_matrices() -> list[list[list[int]]]:
    gens = []
    for label in CL06_GENERATOR_LABELS:
        acc = _PAULI[label[0]]
        for ch in label[1:]:
            acc = kron(acc, _PAULI[ch])
        gens.append(acc)
    return gens


def cl13_generators(a: int, b: int) -> list[list[list[int]]]:
    """Dirac frame in M_4 from one Lagrange pair a^2 + b^2 = -1.

    (+,-) doubling of the Cl(0,2) frame {J, I_{a,b}} by {X, Z, J}:
      g0 = X kron I   square +I
      g1 = J kron I   square -I
      g2 = Z kron J   square -I
      g3 = Z kron I_{a,b}   square (a^2+b^2) I
    """
    iab = [[a, b], [b, -a]]
    return [
        kron(X2, I2),
        kron(J2, I2),
        kron(Z2, J2),
        kron(Z2, iab),
    ]


def clifford_basis_matrices(generators: list[list[list[int]]]) -> list[list[list[int]]]:
    n = len(generators)
    rank = 1 << n
    d = len(generators[0])
    basis: list[list[list[int]] | None] = [None] * rank
    basis[0] = eye(d)
    for mask in range(1, rank):
        bit = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << bit)
        basis[mask] = matmul_int(generators[bit], basis[rest])
    return basis  # type: ignore[return-value]


def basis_change_matrix(basis: list[list[list[int]]]) -> list[list[int]]:
    rank = len(basis)
    cols = []
    for mat in basis:
        cols.append(flatten_row_major(mat))
    return [[cols[c][r] for c in range(rank)] for r in range(rank)]


def check_generator_relations(generators: list[list[list[int]]], square: int) -> None:
    d = len(generators[0])
    target = eye(d, square)
    for i, g in enumerate(generators):
        require(matmul_int(g, g) == target, "generator %d does not square to %d I" % (i, square))
        for j in range(i + 1, len(generators)):
            ab = matmul_int(g, generators[j])
            ba = matmul_int(generators[j], g)
            require(ab == mat_scale(ba, -1), "generators %d,%d do not anticommute" % (i, j))


CL20_GENERATORS = [
    [[1, 0], [0, -1]],
    [[0, 1], [1, 0]],
]
CL06_GENERATORS = cl06_generator_matrices()
CL20_BASIS = clifford_basis_matrices(CL20_GENERATORS)
CL06_BASIS = clifford_basis_matrices(CL06_GENERATORS)
CL20_CHANGE = basis_change_matrix(CL20_BASIS)
CL06_CHANGE = basis_change_matrix(CL06_BASIS)


def cl30_generators(s: int, sign: int, p: int) -> list[list[list[int]]]:
    """Pauli frame. sign = +1 uses root s; sign = -1 uses the other root -s."""
    i = (sign * s) % p
    e1 = [[0, 1], [1, 0]]
    e2 = [[0, (-i) % p], [i % p, 0]]
    e3 = [[1, 0], [0, p - 1]]
    return [mat_mod(e1, p), mat_mod(e2, p), mat_mod(e3, p)]


class PrimeTable:
    """Encoder / decoder for one algebra at one prime."""

    def __init__(self, algebra: str, prime: int) -> None:
        self.algebra = algebra
        self.prime = prime
        self.rank = {
            "gaussian": 2,
            "eisenstein": 2,
            "hurwitz": 4,
            "cl20": 4,
            "cl30": 8,
            "cl06": 64,
            "cl13": 16,
        }[algebra]
        self.blocks: list[tuple[int, list[list[list[int]]]]] = []
        self._build()

    def _build(self) -> None:
        p = self.prime
        if self.algebra == "gaussian":
            require(p % 4 == 1, "gaussian split prime must be 1 mod 4")
            s = sqrt_mod_prime(p - 1, p)
            require(s is not None, "missing sqrt(-1)")
            self.s = s
            self.inv2 = modinv(2, p)
            self.inv_2s = modinv((2 * s) % p, p)
            self.block_sizes = [1, 1]
            return
        if self.algebra == "eisenstein":
            require(p % 3 == 1, "eisenstein split prime must be 1 mod 3")
            self.rho = cube_root_mod(p)
            self.rho2 = (-1 - self.rho) % p
            self.det = (self.rho2 - self.rho) % p
            self.inv_det = modinv(self.det, p)
            self.block_sizes = [1, 1]
            return
        if self.algebra == "hurwitz":
            require(p % 2 == 1, "hurwitz prime must be odd")
            s, t = find_s_t_minus_one(p)
            self.s = s
            self.t = t
            require((s * s + t * t) % p == p - 1, "s^2 + t^2 != -1")
            self.inv2 = modinv(2, p)
            self.block_sizes = [2]
            return
        if self.algebra == "cl20":
            require(p % 2 == 1, "cl20 prime must be odd")
            self.basis = [mat_mod(m, p) for m in CL20_BASIS]
            self.inverse = invert_mod(mat_mod(CL20_CHANGE, p), p)
            self.block_sizes = [2]
            return
        if self.algebra == "cl30":
            require(p % 4 == 1, "cl30 split prime must be 1 mod 4")
            s = sqrt_mod_prime(p - 1, p)
            require(s is not None, "missing sqrt(-1)")
            self.s = s
            frames = []
            for sign in (1, -1):
                gens = cl30_generators(s, sign, p)
                check_generator_relations_mod(gens, 1, p)
                frames.append(clifford_basis_matrices_mod(gens, p))
            self.frames = frames
            change = change_from_frames(frames)
            self.inverse = invert_mod(change, p)
            self.block_sizes = [2, 2]
            return
        if self.algebra == "cl06":
            require(p % 2 == 1, "cl06 modulus must be odd")
            self.basis = [mat_mod(m, p) for m in CL06_BASIS]
            self.inverse = invert_odd_modulus(mat_mod(CL06_CHANGE, p), p)
            self.block_sizes = [8]
            return
        if self.algebra == "cl13":
            require(p % 2 == 1, "cl13 modulus must be odd")
            aa, bb = lagrange_pair(p)
            require((aa * aa + bb * bb + 1) % p == 0, "Lagrange pair failed")
            gens = cl13_generators(aa, bb)
            check_cl13_relations(gens, p)
            built = clifford_basis_matrices(gens)
            self.basis = [mat_mod(m, p) for m in built]
            change = mat_mod(basis_change_matrix(self.basis), p)
            self.inverse = invert_odd_modulus(change, p)
            self.block_sizes = [4]
            self.lagrange = (aa, bb)
            return
        raise ExactnessError("unknown algebra " + self.algebra)

    def encode(self, elem: tuple[int, ...]) -> list[list[list[int]]]:
        p = self.prime
        coef = [c % p for c in elem]
        if self.algebra == "gaussian":
            a, b = coef
            u = (a + self.s * b) % p
            v = (a - self.s * b) % p
            return [[[u]], [[v]]]
        if self.algebra == "eisenstein":
            a, b = coef
            u = (a + b * self.rho) % p
            v = (a + b * self.rho2) % p
            return [[[u]], [[v]]]
        if self.algebra == "hurwitz":
            return [hurwitz_matrix(coef, self.s, self.t, p)]
        if self.algebra in ("cl20", "cl06", "cl13"):
            return [linear_combine(self.basis, coef, p)]
        frames = []
        for basis in self.frames:
            frames.append(linear_combine(basis, coef, p))
        return frames

    def decode(self, blocks: list[list[list[int]]]) -> tuple[int, ...]:
        p = self.prime
        if self.algebra == "gaussian":
            u = blocks[0][0][0] % p
            v = blocks[1][0][0] % p
            a = ((u + v) * self.inv2) % p
            b = ((u - v) * self.inv_2s) % p
            return (a, b)
        if self.algebra == "eisenstein":
            u = blocks[0][0][0] % p
            v = blocks[1][0][0] % p
            a = ((u * self.rho2 - v * self.rho) * self.inv_det) % p
            b = ((v - u) * self.inv_det) % p
            return (a, b)
        if self.algebra == "hurwitz":
            return hurwitz_matrix_inverse(blocks[0], self.s, self.t, self.inv2, p)
        flat: list[int] = []
        for block in blocks:
            flat.extend(flatten_row_major(block))
        coef = []
        for row in self.inverse:
            acc = 0
            for c, v in zip(row, flat):
                acc += c * v
            coef.append(acc % p)
        return tuple(coef)


def check_generator_relations_mod(generators: list[list[list[int]]], square: int, p: int) -> None:
    d = len(generators[0])
    target = eye(d, square % p)
    for i, g in enumerate(generators):
        require(mat_mod(matmul_int(g, g), p) == target, "mod-p generator square failed")
        for j in range(i + 1, len(generators)):
            ab = mat_mod(matmul_int(g, generators[j]), p)
            ba = mat_mod(matmul_int(generators[j], g), p)
            require(ab == mat_mod(mat_scale(ba, -1), p), "mod-p anticommutator failed")


def clifford_basis_matrices_mod(generators: list[list[list[int]]], p: int) -> list[list[list[int]]]:
    built = clifford_basis_matrices(generators)
    return [mat_mod(m, p) for m in built]


def change_from_frames(frames: list[list[list[list[int]]]]) -> list[list[int]]:
    rank = len(frames[0])
    cols = []
    for mask in range(rank):
        flat: list[int] = []
        for basis in frames:
            flat.extend(flatten_row_major(basis[mask]))
        cols.append(flat)
    return [[cols[c][r] for c in range(rank)] for r in range(rank)]


def linear_combine(basis: list[list[list[int]]], coef: list[int], p: int) -> list[list[int]]:
    d = len(basis[0])
    acc = [[0] * d for _ in range(d)]
    for c, mat in zip(coef, basis):
        if c % p == 0:
            continue
        cc = c % p
        for i in range(d):
            row_acc = acc[i]
            row_m = mat[i]
            for j in range(d):
                row_acc[j] = (row_acc[j] + cc * row_m[j]) % p
    return acc


def hurwitz_matrix(coef: list[int], s: int, t: int, p: int) -> list[list[int]]:
    """Phi(w + x i + y j + z k) for the Lipschitz coordinates of D(h).

    i |-> [[0, -1], [1, 0]]
    j |-> [[s, t], [t, -s]]
    with s^2 + t^2 ≡ -1. Then k = i j.
    """
    w, x, y, z = [c % p for c in coef]
    return [
        [(w + y * s - z * t) % p, (-x + y * t + z * s) % p],
        [(x + y * t + z * s) % p, (w - y * s + z * t) % p],
    ]


def hurwitz_matrix_inverse(
    block: list[list[int]], s: int, t: int, inv2: int, p: int
) -> tuple[int, int, int, int]:
    a = block[0][0] % p
    b = block[0][1] % p
    c = block[1][0] % p
    d = block[1][1] % p
    w = ((a + d) * inv2) % p
    x = ((c - b) * inv2) % p
    u = ((a - d) * inv2) % p
    v = ((b + c) * inv2) % p
    # [[s, -t], [t, s]] (y, z)^T = (u, v), determinant s^2 + t^2 ≡ -1.
    y = (-(s * u + t * v)) % p
    z = ((t * u - s * v)) % p
    return (w, x, y, z)


_TABLE_CACHE: dict[tuple[str, int], PrimeTable] = {}


def prime_table(algebra: str, prime: int) -> PrimeTable:
    key = (algebra, prime)
    cached = _TABLE_CACHE.get(key)
    if cached is None:
        cached = PrimeTable(algebra, prime)
        _TABLE_CACHE[key] = cached
    return cached


def encode_matrix(algebra: str, mats: list[list[tuple[int, ...]]], table: PrimeTable) -> list[list[list[int]]]:
    """One integer matrix per simple factor, entries in 0..p-1."""
    encoded_entries = [[table.encode(elem) for elem in row] for row in mats]
    factors = []
    for f, d in enumerate(table.block_sizes):
        blocks = [[encoded_entries[i][j][f] for j in range(len(mats))] for i in range(len(mats))]
        factors.append(embed_blocks(blocks, d, table.prime))
    return factors


def decode_matrix(algebra: str, factors: list[list[list[int]]], table: PrimeTable, hurwitz_product: bool) -> list[list[tuple[int, ...]]]:
    blocks_per_factor = []
    for factor, d in zip(factors, table.block_sizes):
        blocks_per_factor.append(extract_blocks(factor, d))
    n = len(blocks_per_factor[0])
    out: list[list[tuple[int, ...]]] = []
    inv2 = table.inv2 if hurwitz_product else 1
    p = table.prime
    for i in range(n):
        row: list[tuple[int, ...]] = []
        for j in range(n):
            blocks = [blocks_per_factor[f][i][j] for f in range(len(table.block_sizes))]
            elem = table.decode(blocks)
            if hurwitz_product:
                elem = tuple((c * inv2) % p for c in elem)
            row.append(elem)
        out.append(row)
    return out


def residue_matmul(algebra: str, left: list[list[tuple[int, ...]]], right: list[list[tuple[int, ...]]], prime: int) -> list[list[tuple[int, ...]]]:
    """Matrix product over the split ring. Hurwitz inputs are doubled coordinates."""
    table = prime_table(algebra, prime)
    left_f = encode_matrix(algebra, left, table)
    right_f = encode_matrix(algebra, right, table)
    prod = [matmul_mod(a, b, prime) for a, b in zip(left_f, right_f)]
    return decode_matrix(algebra, prod, table, hurwitz_product=(algebra == "hurwitz"))


def admissible_primes(algebra: str, needed_bits: int, limit: int = 4000) -> list[int]:
    """CPU oracle prime pool; the default limit 4000 is not an INT8 restriction."""
    pool = primes_up_to(limit)
    chosen: list[int] = []
    prod = 1
    for p in pool:
        if algebra in ("gaussian", "cl30"):
            if p % 4 != 1:
                continue
        elif algebra == "eisenstein":
            if p % 3 != 1:
                continue
        else:
            if p == 2:
                continue
        chosen.append(p)
        prod *= p
        if prod.bit_length() - 1 >= needed_bits:
            return chosen
    raise ExactnessError("not enough primes for " + algebra)


def rns_matmul(
    algebra: str,
    left: list[list[tuple[int, ...]]],
    right: list[list[tuple[int, ...]]],
    primes: list[int],
) -> list[list[tuple[int, ...]]]:
    per_prime = [residue_matmul(algebra, left, right, p) for p in primes]
    n = len(left)
    rank = len(left[0][0])
    out: list[list[tuple[int, ...]]] = []
    for i in range(n):
        row: list[tuple[int, ...]] = []
        for j in range(n):
            coords = []
            for c in range(rank):
                residues = [per_prime[t][i][j][c] for t in range(len(primes))]
                coords.append(crt_symmetric(residues, primes))
            row.append(tuple(coords))
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Channel baseline matching the published 180-bit Gaussian plan.
# Moduli are the descending coprime tables (split kind contributes 2 channels,
# inert kind contributes 3). Naive complex cost is 4 real channels per modulus
# of the real plan: 4 * 25 = 100 against 58 algebraic channels.
# ---------------------------------------------------------------------------

REDUNDANT_BITS = 9


def _coprime_descending(candidates: list[int], count: int, avoid: tuple[int, ...] = ()) -> list[int]:
    kept: list[int] = []
    for n in candidates:
        if len(kept) == count:
            break
        if all(math.gcd(n, q) == 1 for q in avoid) and all(math.gcd(n, q) == 1 for q in kept):
            kept.append(n)
    return kept


def _has_root_of_minus_one(n: int) -> bool:
    return any((x * x + 1) % n == 0 for x in range(n))


def _has_square(n: int, target: int) -> bool:
    want = target % n
    return any((x * x - want) % n == 0 for x in range(n))


def gaussian_modulus_tables() -> tuple[list[int], list[int], list[int]]:
    real = _coprime_descending(list(range(256, 1, -1)), 40)
    split = _coprime_descending([n for n in range(255, 2, -2) if _has_root_of_minus_one(n)], 22)
    inert = _coprime_descending(list(range(256, 1, -1)), 18, tuple(split))
    return real, split, inert


def _prefix(mods: list[int], count: int) -> int:
    prod = 1
    for p in mods[:count]:
        prod *= p
    return prod


def gaussian_channel_plan(bits: int) -> dict[str, int]:
    real, split, inert = gaussian_modulus_tables()
    need = (1 << (bits + REDUNDANT_BITS)) + (1 << (bits + REDUNDANT_BITS - 20))
    real_count = None
    for count in range(len(real) + 1):
        if _prefix(real, count) >= need:
            real_count = count
            break
    require(real_count is not None, "real modulus table cannot cover the bit budget")
    best: tuple[int, int, int] | None = None
    for a in range(len(split) + 1):
        pa = _prefix(split, a)
        for b in range(len(inert) + 1):
            if pa * _prefix(inert, b) >= need:
                channels = 2 * a + 3 * b
                if best is None or channels < best[0]:
                    best = (channels, a, b)
    require(best is not None, "complex modulus table cannot cover the bit budget")
    channels, a, b = best
    naive = 4 * real_count
    return {
        "bits": bits,
        "real_moduli": real_count,
        "naive_real_channels": naive,
        "split_moduli": a,
        "inert_moduli": b,
        "algebraic_channels": channels,
    }


def eisenstein_modulus_tables() -> tuple[list[int], list[int]]:
    """Split: odd m coprime to 3 with a square root of -3. Inert: descending complement, cap 18."""
    split = _coprime_descending(
        [n for n in range(255, 2, -2) if math.gcd(n, 3) == 1 and _has_square(n, -3)],
        23,
    )
    inert = _coprime_descending(list(range(256, 1, -1)), 18, tuple(split))
    return split, inert


def eisenstein_channel_plan(bits: int) -> dict[str, int]:
    real, _split_g, _inert_g = gaussian_modulus_tables()
    split, inert = eisenstein_modulus_tables()
    need = (1 << (bits + REDUNDANT_BITS)) + (1 << (bits + REDUNDANT_BITS - 20))
    real_count = None
    for count in range(len(real) + 1):
        if _prefix(real, count) >= need:
            real_count = count
            break
    require(real_count is not None, "real modulus table cannot cover the bit budget")
    best: tuple[int, int, int] | None = None
    for a in range(len(split) + 1):
        pa = _prefix(split, a)
        for b in range(len(inert) + 1):
            if pa * _prefix(inert, b) >= need:
                channels = 2 * a + 3 * b
                if best is None or channels < best[0]:
                    best = (channels, a, b)
    require(best is not None, "Eisenstein table cannot cover the bit budget")
    channels, a, b = best
    return {
        "bits": bits,
        "real_moduli": real_count,
        "naive_real_channels": 4 * real_count,
        "split_moduli": a,
        "inert_moduli": b,
        "algebraic_channels": channels,
        "split_table": len(split),
    }


def odd_coprime_moduli(count: int = 40) -> list[int]:
    return _coprime_descending([n for n in range(255, 1, -2)], count)


def _log2_hundredths(values: list[int]) -> int:
    require(len(values) > 0, "empty product")
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_HALF_UP
        total = Decimal(0)
        ln2 = Decimal(2).ln()
        for value in values:
            total += Decimal(value).ln()
        hundredths = (total / ln2 * 100).quantize(Decimal(1))
    return int(hundredths)


def _product_floor_bits(values: list[int]) -> int:
    prod = 1
    for value in values:
        prod *= value
    return prod.bit_length() - 1


# ---------------------------------------------------------------------------
# Operation collapse: naive r^2 N^3 coefficient products versus sum n_j^3 N^3.
# ---------------------------------------------------------------------------

OP_COLLAPSE = {
    "gaussian": {"rank": 2, "naive_cubic": 4, "split_cubic": 2, "speedup": "2/1", "primes": "1 mod 4"},
    "eisenstein": {"rank": 2, "naive_cubic": 4, "split_cubic": 2, "speedup": "2/1", "primes": "1 mod 3"},
    "hurwitz": {"rank": 4, "naive_cubic": 16, "split_cubic": 8, "speedup": "2/1", "primes": "all odd"},
    "cl20": {"rank": 4, "naive_cubic": 16, "split_cubic": 8, "speedup": "2/1", "primes": "all odd"},
    "cl30": {"rank": 8, "naive_cubic": 64, "split_cubic": 16, "speedup": "4/1", "primes": "1 mod 4"},
    "cl06": {"rank": 64, "naive_cubic": 4096, "split_cubic": 512, "speedup": "8/1", "primes": "all odd"},
    "cl13": {"rank": 16, "naive_cubic": 256, "split_cubic": 64, "speedup": "4/1", "primes": "all odd"},
    "e8_zorn": {"rank": 8, "naive_cubic": 64, "split_cubic": 32, "speedup": "2/1", "primes": "2-power modulus, low bits"},
    "cl08_counted": {"rank": 256, "naive_cubic": 65536, "split_cubic": 4096, "speedup": "16/1", "primes": "all odd, counted only"},
}


def max_coord_bound(algebra: str, bits: int, n: int) -> int:
    """Largest |coordinate| whose N x N product still fits under 2^(bits-1)."""
    rank = OP_COLLAPSE[algebra]["rank"]
    # One output coordinate is a sum of N products, and one product touches at most `rank` monomials.
    denom = n * rank
    room = (1 << (bits - 1)) // denom
    require(room >= 9, "bit budget too small for the matrix size")
    return max(3, math.isqrt(room) // 2)


def random_element(algebra: str, rng: LCG, bound: int, p_mod: int | None = None) -> tuple[int, ...]:
    rank = OP_COLLAPSE[algebra]["rank"]
    if algebra == "hurwitz" and p_mod is None:
        # Integral Hurwitz: all even or all odd, inside [-bound, bound].
        want_odd = (rng.next_u64() & 1) == 1
        coords = []
        for _ in range(4):
            if want_odd:
                value = rng.randint(-bound, bound)
                if value & 1 == 0:
                    value = value + 1 if value < bound else value - 1
            else:
                value = rng.randint(-(bound // 2), bound // 2) * 2
            coords.append(value)
        elem = tuple(coords)
        require(parity_ok(elem), "Hurwitz sampler broke the parity law")
        return elem
    if p_mod is None:
        return tuple(rng.randint(-bound, bound) for _ in range(rank))
    return tuple(rng.randint(0, p_mod - 1) for _ in range(rank))


def random_matrix(algebra: str, n: int, rng: LCG, bound: int) -> list[list[tuple[int, ...]]]:
    return [[random_element(algebra, rng, bound) for _ in range(n)] for _ in range(n)]


def max_abs_coord(mats: list[list[tuple[int, ...]]]) -> int:
    peak = 0
    for row in mats:
        for elem in row:
            for c in elem:
                if abs(c) > peak:
                    peak = abs(c)
    return peak


def matrices_equal(a: list[list[tuple[int, ...]]], b: list[list[tuple[int, ...]]]) -> bool:
    return a == b


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

ANCHORS: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = [
    ("gaussian", (1, 2), (3, 4), (-5, 10)),
    ("eisenstein", (1, 1), (1, 1), (0, 1)),
    ("eisenstein", (2, -1), (1, 3), (5, 8)),
    ("hurwitz", (1, 1, 1, 1), (1, 1, 1, 1), (-1, 1, 1, 1)),
    ("hurwitz", (2, 0, 0, 0), (0, 2, 0, 0), (0, 2, 0, 0)),
    ("hurwitz", (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)),
    ("cl20", (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    ("cl20", (0, 0, 0, 1), (0, 0, 0, 1), (-1, 0, 0, 0)),
    ("cl30", (0, 1, 0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0, 0, 0)),
    ("cl06", (0, 1, 0, 0, 0, 0, 0, 0) + (0,) * 56, (0, 1, 0, 0, 0, 0, 0, 0) + (0,) * 56, (-1,) + (0,) * 63),
    ("cl13", (0, 1) + (0,) * 14, (0, 1) + (0,) * 14, (1,) + (0,) * 15),
    ("cl13", (0, 0, 1) + (0,) * 13, (0, 0, 1) + (0,) * 13, (-1,) + (0,) * 15),
    ("e8_zorn", (1, 0, 0, 0, 0, 0, 0, 1), (0, 1, 0, 0, -1, 0, 0, 0), (0, 1, 0, 0, -1, 0, 0, 0)),
    ("e8_zorn", (0, 1, 0, 0, -1, 0, 0, 0), (0, 1, 0, 0, -1, 0, 0, 0), (-1, 0, 0, 0, 0, 0, 0, -1)),
    ("e8_zorn", (0, 1, 0, 0, -1, 0, 0, 0), (0, 0, 1, 0, 0, -1, 0, 0), (0, 0, 0, -1, 0, 0, 1, 0)),
]


def check_anchors() -> None:
    for algebra, a, b, expected in ANCHORS:
        got = reference_mul(algebra, a, b)
        require(got == expected, "anchor failed for %s: got %s expected %s" % (algebra, got, expected))


def check_hurwitz_dyadic(rng: LCG) -> dict[str, int]:
    """2 H_Hurw sits in the Lipschitz order. The /2 is exact in Z and 2 is not a modulus."""
    checked = 0
    for _ in range(64):
        a = random_element("hurwitz", rng, 50)
        b = random_element("hurwitz", rng, 50)
        require(parity_ok(a) and parity_ok(b), "sampler parity")
        raw = lipschitz_mul(a, b)  # type: ignore[arg-type]
        require(all(c % 2 == 0 for c in raw), "lip product of doubled Hurwitz not even")
        prod = hurwitz_mul(a, b)  # type: ignore[arg-type]
        require(parity_ok(prod), "product left the Hurwitz order")
        require(tuple(c * 2 for c in prod) == raw, "dyadic reconstruction mismatch")
        checked += 1
    # Exhaustive sign pattern on the odd units: structural parity, not a sample.
    units = (-3, -1, 1, 3)
    unit_hits = 0
    for w in units:
        for x in units:
            for y in units:
                for z in units:
                    elem = (w, x, y, z)
                    if not parity_ok(elem):
                        continue
                    raw = lipschitz_mul(elem, elem)
                    require(all(c % 2 == 0 for c in raw), "unit square not dyadically even")
                    unit_hits += 1
    return {"random_products": checked, "odd_unit_squares": unit_hits}


def check_clifford_integer_frames() -> dict[str, object]:
    check_generator_relations(CL20_GENERATORS, 1)
    check_generator_relations(CL06_GENERATORS, -1)
    det20 = det_bareiss(CL20_CHANGE)
    det06 = det_bareiss(CL06_CHANGE)
    v20, odd20 = two_valuation(det20)
    v06, odd06 = two_valuation(det06)
    require(odd20 == 1, "Cl(2,0) change-of-basis has an odd determinant factor")
    require(odd06 == 1, "Cl(0,6) change-of-basis has an odd determinant factor")
    require(v06 == 96, "Cl(0,6) 2-valuation drifted from 2^96")
    # Faithfulness spot: e1 e2 = - e2 e1 is already in the relation check.
    # Basis products of Cl(0,6) agree between the geometric law and M_8(Z).
    mismatches = 0
    for i in range(64):
        for j in range(64):
            sign, k = CL06.table[i][j]
            via_law = mat_scale(CL06_BASIS[k], sign)
            via_mat = matmul_int(CL06_BASIS[i], CL06_BASIS[j])
            if via_law != via_mat:
                mismatches += 1
                break
        if mismatches:
            break
    require(mismatches == 0, "Cl(0,6) geometric product disagrees with M_8")
    return {
        "cl20_det": str(det20),
        "cl20_two_valuation": v20,
        "cl20_odd_part": odd20,
        "cl06_det": "2^96",
        "cl06_two_valuation": v06,
        "cl06_odd_part": odd06,
        "cl06_basis_products_checked": 64 * 64,
        "cl06_basis_mismatches": mismatches,
    }


def check_roundtrip_and_homomorphism(algebra: str, primes: list[int], rng: LCG) -> dict[str, int]:
    roundtrips = 0
    products = 0
    for p in primes:
        table = prime_table(algebra, p)
        rank = table.rank
        elements = [tuple(1 if i == b else 0 for i in range(rank)) for b in range(rank)]
        for _ in range(4):
            elements.append(random_element(algebra, rng, p - 1, p_mod=p))
        for elem in elements:
            back = table.decode(table.encode(elem))
            reduced = tuple(c % p for c in elem)
            require(back == reduced, "roundtrip failed for %s mod %d" % (algebra, p))
            roundtrips += 1
        samples = elements[: min(6, len(elements))]
        for a in samples:
            for b in samples:
                # Mod-p Hurwitz samples are arbitrary F_p^4 tuples, not integral
                # parity classes, so the reference is lip(a, b) * inv(2) in F_p.
                # The integral path (hurwitz_mul) is what the CRT matrix test uses.
                if algebra == "hurwitz":
                    raw = lipschitz_mul(a, b)  # type: ignore[arg-type]
                    via_ref = tuple((modinv(2, p) * c) % p for c in raw)
                else:
                    via_ref = tuple(c % p for c in reference_mul(algebra, a, b))
                via_phi = residue_matmul(algebra, [[a]], [[b]], p)[0][0]
                require(via_phi == via_ref, "Phi(ab) != Phi(a) Phi(b) for %s mod %d" % (algebra, p))
                products += 1
    return {"roundtrips": roundtrips, "products": products, "primes": len(primes)}


def check_matrix_bits(algebra: str, bits: int, n: int, rng: LCG) -> dict[str, object]:
    # +2 bits of headroom so the symmetric CRT range strictly contains the product.
    primes = admissible_primes(algebra, bits + 2)
    prod_bits = 1
    acc = 1
    for p in primes:
        acc *= p
    prod_bits = acc.bit_length() - 1
    bound = max_coord_bound(algebra, bits, n)
    left = random_matrix(algebra, n, rng, bound)
    right = random_matrix(algebra, n, rng, bound)
    if algebra == "hurwitz":
        for row in left + right:
            for elem in row:
                require(parity_ok(elem), "integral Hurwitz matrix broke parity")
    ref = reference_matmul(algebra, left, right)
    got = rns_matmul(algebra, left, right, primes)
    require(matrices_equal(ref, got), "RNS matrix product mismatch for %s at %d bits" % (algebra, bits))
    peak = max_abs_coord(ref)
    require(peak <= acc // 2, "product escaped the CRT range")
    require(peak != 0, "degenerate zero product")
    return {
        "algebra": algebra,
        "bits": bits,
        "N": n,
        "prime_count": len(primes),
        "max_prime": max(primes),
        "primes_above_251": sum(p > 251 for p in primes),
        "crt_bits": prod_bits,
        "entry_bound": bound,
        "max_result_abs": peak,
        "max_result_bits": peak.bit_length(),
        "max_abs_integer_discrepancy": 0,
        "entries": n * n,
    }


def check_e8_zorn(rng: LCG) -> dict[str, object]:
    """Zorn schedule, composition identity, and Newton lift through 2^32."""
    require(len(ZORN_TERMS) == 32, "Zorn schedule is not 32 monomials")
    basis_mismatches = 0
    composition_failures = 0
    for i in range(8):
        ei = tuple(1 if t == i else 0 for t in range(8))
        for j in range(8):
            ej = tuple(1 if t == j else 0 for t in range(8))
            via_formula = zorn_mul(ei, ej)
            via_terms = zorn_mul_terms(ei, ej)
            if via_formula != via_terms:
                basis_mismatches += 1
            if zorn_norm(via_formula) != zorn_norm(ei) * zorn_norm(ej):
                composition_failures += 1
    require(basis_mismatches == 0, "Zorn term schedule disagrees with the closed product")
    require(composition_failures == 0, "Zorn norm is not multiplicative on the basis")
    for _ in range(32):
        left = tuple(rng.randint(-20, 20) for _ in range(8))
        right = tuple(rng.randint(-20, 20) for _ in range(8))
        prod = zorn_mul(left, right)
        require(prod == zorn_mul_terms(left, right), "Zorn term schedule drifted")
        require(zorn_norm(prod) == zorn_norm(left) * zorn_norm(right), "Zorn norm failed on a random pair")
    # Non-associativity is part of the algebra. The quaternion triple associates;
    # a pure diagonal with two distinct u-basis vectors does not.
    basis_left = tuple(1 if t == 0 else 0 for t in range(8))
    basis_mid = tuple(1 if t == 1 else 0 for t in range(8))
    basis_right = tuple(1 if t == 2 else 0 for t in range(8))
    left_assoc = zorn_mul(zorn_mul(basis_left, basis_mid), basis_right)
    right_assoc = zorn_mul(basis_left, zorn_mul(basis_mid, basis_right))
    require(left_assoc != right_assoc, "expected a non-associative triple")
    # Artin-Hensel: every mod-2 idempotent lifts through 2^8, 2^16, and 2^32.
    idempotents = []
    for mask in range(256):
        seed = tuple((mask >> bit) & 1 for bit in range(8))
        if zorn_wrap(zorn_mul(seed, seed), 2) == seed:
            idempotents.append(seed)
    require(len(idempotents) > 0, "no mod-2 Zorn idempotent")
    lift_failures = 0
    sample = None
    for bits in (8, 16, 32):
        modulus = 1 << bits
        for seed in idempotents:
            current = seed
            step = 2
            while step < modulus:
                square = zorn_mul(current, current)
                cube = zorn_mul(square, current)
                current = zorn_wrap(tuple(3 * square[t] - 2 * cube[t] for t in range(8)), step * 2)
                step *= 2
                if zorn_wrap(zorn_mul(current, current), step) != current:
                    lift_failures += 1
                    break
            if sample is None and bits == 8 and (current[0] + current[7]) & 1 == 1:
                sample = current
    require(lift_failures == 0, "Artin-Hensel idempotent lift failed")
    require(sample is not None, "no trace-one idempotent at modulus 256")
    # Exact low-bit matrix product, N=4, modulus 256. Reduction is a bit mask.
    bound_m = 256
    left_m = [[zorn_wrap(tuple(rng.randint(0, 255) for _ in range(8)), bound_m) for _ in range(4)] for _ in range(4)]
    right_m = [[zorn_wrap(tuple(rng.randint(0, 255) for _ in range(8)), bound_m) for _ in range(4)] for _ in range(4)]
    ref = reference_matmul("e8_zorn", left_m, right_m)
    wrapped = [[zorn_wrap(elem, bound_m) for elem in row] for row in ref]
    # Independent accumulation with the 32-term schedule and a mask after each sum.
    got_rows = []
    for i in range(4):
        row = []
        for j in range(4):
            acc = [0] * 8
            for k in range(4):
                prod = zorn_mul_terms(left_m[i][k], right_m[k][j])
                for t in range(8):
                    acc[t] += prod[t]
            row.append(zorn_wrap(tuple(acc), bound_m))
        got_rows.append(row)
    require(got_rows == wrapped, "mod-256 Zorn matrix product disagreed with the masked schedule")
    return {
        "structure_constants": 32,
        "basis_products_checked": 64,
        "basis_mismatches": basis_mismatches,
        "composition_failures": composition_failures,
        "random_composition_pairs": 32,
        "nonassociative_witness_differs": 1,
        "mod2_idempotents": len(idempotents),
        "lift_bits": [8, 16, 32],
        "lift_failures": lift_failures,
        "sample_idempotent_mod256": list(sample),
        "mod256_matrix_N": 4,
        "mod256_mismatches": 0,
        "reduction": "bit mask, modulus 256",
    }


def check_odd_coprime_frames(moduli: list[int], rng: LCG) -> dict[str, object]:
    """Cl(1,3) and Cl(0,6) round-trip and multiply on every odd coprime modulus."""
    cl13_round = 0
    cl13_products = 0
    cl13_basis_mismatches = 0
    cl06_round = 0
    cl06_products = 0
    for modulus in moduli:
        for algebra in ("cl13", "cl06"):
            table = prime_table(algebra, modulus)
            rank = table.rank
            basis_elems = [tuple(1 if i == b else 0 for i in range(rank)) for b in range(rank)]
            for elem in basis_elems:
                back = table.decode(table.encode(elem))
                require(back == elem, "roundtrip failed for %s mod %d" % (algebra, modulus))
            if algebra == "cl13":
                cl13_round += rank
                # Geometric product versus the matrix frame, every basis pair.
                for i in range(rank):
                    for j in range(rank):
                        sign, dest = CL13.table[i][j]
                        via_law = mat_mod(mat_scale(table.basis[dest], sign), modulus)
                        via_mat = mat_mod(matmul_int(table.basis[i], table.basis[j]), modulus)
                        if via_law != via_mat:
                            cl13_basis_mismatches += 1
                samples = basis_elems[:4]
                samples.append(tuple(rng.randint(0, modulus - 1) for _ in range(rank)))
                samples.append(tuple(rng.randint(0, modulus - 1) for _ in range(rank)))
                for left in samples:
                    for right in samples:
                        via_ref = tuple(c % modulus for c in reference_mul(algebra, left, right))
                        via_phi = residue_matmul(algebra, [[left]], [[right]], modulus)[0][0]
                        require(via_phi == via_ref, "Cl(1,3) homomorphism failed mod %d" % modulus)
                        cl13_products += 1
            else:
                cl06_round += rank
                samples = basis_elems[:4]
                samples.append(tuple(rng.randint(0, modulus - 1) for _ in range(rank)))
                for left in samples:
                    for right in samples:
                        via_ref = tuple(c % modulus for c in reference_mul(algebra, left, right))
                        via_phi = residue_matmul(algebra, [[left]], [[right]], modulus)[0][0]
                        require(via_phi == via_ref, "Cl(0,6) homomorphism failed mod %d" % modulus)
                        cl06_products += 1
    require(cl13_basis_mismatches == 0, "Cl(1,3) basis products disagree with M_4")
    return {
        "moduli": len(moduli),
        "cl13_roundtrips": cl13_round,
        "cl13_products": cl13_products,
        "cl13_basis_products_checked": 256 * len(moduli),
        "cl13_basis_mismatches": cl13_basis_mismatches,
        "cl06_roundtrips": cl06_round,
        "cl06_products": cl06_products,
    }


def range_law_report() -> dict[str, object]:
    """INT8 range of density-1 Clifford primes against Z[zeta_8] full split."""
    odd_primes = [p for p in primes_up_to(251) if p % 2 == 1]
    zeta8 = [p for p in odd_primes if p % 8 == 1]
    real, _, _ = gaussian_modulus_tables()
    odd_mods = odd_coprime_moduli(40)
    odd_h = _log2_hundredths(odd_primes)
    zeta_h = _log2_hundredths(zeta8)
    ratio_h = _log2_hundredths_ratio(odd_primes, zeta8)
    widths = (90, 128, 180, 204)
    gaussian = {str(bits): gaussian_channel_plan(bits) for bits in widths}
    eisenstein = {str(bits): eisenstein_channel_plan(bits) for bits in widths}
    g_channels = [gaussian[str(b)]["algebraic_channels"] for b in widths]
    e_channels = [eisenstein[str(b)]["algebraic_channels"] for b in widths]
    require(g_channels == [28, 39, 58, 68], "Gaussian production channels drifted")
    require(e_channels == [27, 38, 57, 66], "Eisenstein production channels drifted")
    require(odd_h == 33388 and zeta_h == 6600 and ratio_h == 506, "range-law hundredths drifted")
    require(len(odd_primes) == 53 and len(zeta8) == 10, "prime counts drifted")
    require(_log2_hundredths(real) == 29186, "real modulus product drifted")
    require(_log2_hundredths(odd_mods) == 28993, "odd coprime product drifted")
    return {
        "odd_primes_le_251": len(odd_primes),
        "odd_prime_log2_hundredths": odd_h,
        "odd_prime_floor_bits": _product_floor_bits(odd_primes),
        "zeta8_split_primes": len(zeta8),
        "zeta8_primes": zeta8,
        "zeta8_log2_hundredths": zeta_h,
        "zeta8_floor_bits": _product_floor_bits(zeta8),
        "range_ratio_hundredths": ratio_h,
        "real_moduli": len(real),
        "real_log2_hundredths": _log2_hundredths(real),
        "real_floor_bits": _product_floor_bits(real),
        "odd_coprime_moduli": len(odd_mods),
        "odd_coprime_log2_hundredths": _log2_hundredths(odd_mods),
        "odd_coprime_floor_bits": _product_floor_bits(odd_mods),
        "gaussian_channels_90_128_180_204": g_channels,
        "eisenstein_channels_90_128_180_204": e_channels,
        "gaussian_180_split_inert": [gaussian["180"]["split_moduli"], gaussian["180"]["inert_moduli"]],
        "eisenstein_180_split_inert": [eisenstein["180"]["split_moduli"], eisenstein["180"]["inert_moduli"]],
        "cl13_exact_collapse": "4/1",
        "cl06_exact_collapse": "8/1",
        "cl08_counted_collapse": "16/1",
        "cl08_note": "16/1 is the MAC count 65536/4096. No 256-dimensional frame was built.",
        "zeta8_f1_fp_muls": 4,
        "zeta8_f2_karatsuba_fp_muls": 6,
        "zeta8_naive_fp_muls": 16,
        "zeta8_f2_covers": "every odd prime, since the order of p in (Z/8Z)* divides 2",
    }


def _log2_hundredths_ratio(numer: list[int], denom: list[int]) -> int:
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_HALF_UP
        ln2 = Decimal(2).ln()
        num = sum((Decimal(v).ln() for v in numer), Decimal(0)) / ln2
        den = sum((Decimal(v).ln() for v in denom), Decimal(0)) / ln2
        hundredths = (num / den * 100).quantize(Decimal(1))
    return int(hundredths)


def run_verification(n: int = 4, bit_widths: tuple[int, ...] = (64, 128, 180, 256)) -> dict[str, object]:
    check_anchors()
    rng = LCG(0xC10FF0D6)
    dyadic = check_hurwitz_dyadic(rng)
    frames = check_clifford_integer_frames()
    plan_180 = gaussian_channel_plan(180)
    require(plan_180["algebraic_channels"] == 58, "180-bit algebraic channel count is not 58")
    require(plan_180["naive_real_channels"] == 100, "180-bit naive channel count is not 100")
    require(plan_180["split_moduli"] == 20 and plan_180["inert_moduli"] == 6, "180-bit split/inert mix drifted")
    plans = {str(bits): gaussian_channel_plan(bits) for bits in bit_widths}
    law = range_law_report()
    e8_report = check_e8_zorn(rng)
    odd_mods = odd_coprime_moduli(40)
    composite_report = check_odd_coprime_frames(odd_mods, rng)
    homomorphisms = {}
    matrix_reports = []
    for algebra in ("gaussian", "eisenstein", "hurwitz", "cl20", "cl30", "cl06", "cl13"):
        primes = admissible_primes(algebra, 256 + 2)
        homomorphisms[algebra] = check_roundtrip_and_homomorphism(algebra, primes, rng)
        for bits in bit_widths:
            matrix_reports.append(check_matrix_bits(algebra, bits, n, rng))
    total_entries = sum(int(row["entries"]) for row in matrix_reports)
    return {
        "schema": "algebraic_order_rns.receipt.v2",
        "N": n,
        "bit_widths": list(bit_widths),
        "max_abs_integer_discrepancy": 0,
        "matrix_entries_checked": total_entries,
        "anchors": len(ANCHORS),
        "hurwitz_dyadic": dyadic,
        "hurwitz_dyadic_note": "D(h)=2h lies in the Lipschitz order; products divide by 2 in Z; CRT primes are odd",
        "integer_frames": frames,
        "cl06_isomorphism": "generator matrices in M_8(Z) square to -I and anticommute; basis-change determinant is 2^96, a unit mod every odd prime",
        "op_collapse": OP_COLLAPSE,
        "gaussian_channel_plans": plans,
        "gaussian_180": {
            "algebraic_channels": 58,
            "naive_real_channels": 100,
            "ratio": "50/29",
            "split_moduli": 20,
            "inert_moduli": 6,
            "real_moduli": 25,
        },
        "range_law": law,
        "e8_zorn": e8_report,
        "odd_coprime_frames": composite_report,
        "homomorphisms": homomorphisms,
        "matrix_products": matrix_reports,
    }


def main(argv: list[str] | None = None) -> int:
    del argv
    report = run_verification()
    text = json.dumps(report, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    sys.stdout.write(digest + "\n")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExactnessError as exc:
        sys.stderr.write("EXACTNESS_FAILURE: " + str(exc) + "\n")
        raise SystemExit(1)
