#!/usr/bin/env python3
"""Coxeter E8 octonions to Zorn(F_p): explicit split and INT8 RNS engine.

Odd primes p <= 251 all split. The change-of-basis Phi_p is the 8x8 matrix
built from a norm -1 quaternion (s, t, 0, 0), s^2 + t^2 = -1. Direct Zorn
arithmetic uses 32 real N x N GEMMs against the naive 64. The Coxeter order
stays a nondegenerate alternative composition algebra at p = 2; the Gravesian
order does not.

No bare asserts. Integer arithmetic is the reference oracle.
"""

from __future__ import annotations

import hashlib
import sys
from fractions import Fraction


def require(cond: bool, msg: str) -> None:
    if not cond:
        sys.stdout.write("FAIL " + msg + "\n")
        raise SystemExit(1)


def sieve(limit: int) -> list[int]:
    if limit < 2:
        return []
    mark = bytearray(b"\x01") * (limit + 1)
    mark[0] = 0
    mark[1] = 0
    p = 2
    while p * p <= limit:
        if mark[p]:
            step = p
            start = p * p
            mark[start: limit + 1: step] = b"\x00" * (((limit - start) // step) + 1)
        p += 1
    return [i for i in range(limit + 1) if mark[i]]


def qmul(q: tuple[int, int, int, int], r: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a, b, c, d = q
    e, f, g, h = r
    return (
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    )


def qconj(q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (q[0], -q[1], -q[2], -q[3])


def omul(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    q = (x[0], x[1], x[2], x[3])
    r = (x[4], x[5], x[6], x[7])
    s = (y[0], y[1], y[2], y[3])
    t = (y[4], y[5], y[6], y[7])
    left = qmul(q, s)
    left_sub = qmul(qconj(t), r)
    right_a = qmul(t, q)
    right_b = qmul(r, qconj(s))
    return (
        left[0] - left_sub[0],
        left[1] - left_sub[1],
        left[2] - left_sub[2],
        left[3] - left_sub[3],
        right_a[0] + right_b[0],
        right_a[1] + right_b[1],
        right_a[2] + right_b[2],
        right_a[3] + right_b[3],
    )


def oadd(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x[i] + y[i] for i in range(8))


def osub(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x[i] - y[i] for i in range(8))


def osc(k: int, x: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(k * x[i] for i in range(8))


def onorm(x: tuple[int, ...]) -> int:
    return sum(c * c for c in x)


def basis(i: int) -> tuple[int, ...]:
    return tuple(1 if k == i else 0 for k in range(8))


def dot3(u: tuple[int, int, int], v: tuple[int, int, int]) -> int:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


Zorn = tuple  # (a, b, u, v)


def zorn_mul(z: tuple, w: tuple) -> tuple:
    a, b, u, v = z
    c, d, uu, vv = w
    cv = cross(v, vv)
    cu = cross(u, uu)
    return (
        a * c + dot3(u, vv),
        dot3(v, uu) + b * d,
        (a * uu[0] + d * u[0] - cv[0], a * uu[1] + d * u[1] - cv[1], a * uu[2] + d * u[2] - cv[2]),
        (c * v[0] + b * vv[0] + cu[0], c * v[1] + b * vv[1] + cu[1], c * v[2] + b * vv[2] + cu[2]),
    )


def zorn_norm(z: tuple) -> int:
    a, b, u, v = z
    return a * b - dot3(u, v)


def mod_oct(x: tuple[int, ...], p: int) -> tuple[int, ...]:
    return tuple(c % p for c in x)


def find_st(p: int) -> tuple[int, int]:
    target = (p - 1) % p
    s = 0
    while s < p:
        t = 0
        ss = (s * s) % p
        while t < p:
            if (ss + t * t) % p == target:
                return s, t
            t += 1
        s += 1
    require(False, "no norm -1 quaternion at p=%d" % p)
    return 0, 0


def phi_apply(x: tuple[int, ...], s: int, t: int, p: int) -> tuple:
    x0, x1, x2, x3, x4, x5, x6, x7 = (c % p for c in x)
    a = (x0 + s * x4 - t * x5) % p
    b = (x0 - s * x4 + t * x5) % p
    u1 = (x2 - s * x6 + t * x7) % p
    u2 = (x1 - t * x4 - s * x5) % p
    u3 = (x3 - t * x6 - s * x7) % p
    v1 = (-x2 - s * x6 + t * x7) % p
    v2 = (-x1 - t * x4 - s * x5) % p
    v3 = (-x3 - t * x6 - s * x7) % p
    return (a, b, (u1, u2, u3), (v1, v2, v3))


def phi_inverse(z: tuple, s: int, t: int, p: int) -> tuple[int, ...]:
    a, b, u, v = z
    u1, u2, u3 = u
    v1, v2, v3 = v
    inv2 = pow(2, p - 2, p)
    x0 = ((a + b) * inv2) % p
    x1 = ((u2 - v2) * inv2) % p
    x2 = ((u1 - v1) * inv2) % p
    x3 = ((u3 - v3) * inv2) % p
    big_a = ((a - b) * inv2) % p
    big_b = ((-(u2 + v2)) * inv2) % p
    x4 = (-s * big_a - t * big_b) % p
    x5 = (t * big_a - s * big_b) % p
    big_c = ((-(u1 + v1)) * inv2) % p
    big_d = ((-(u3 + v3)) * inv2) % p
    x6 = (-s * big_c - t * big_d) % p
    x7 = (t * big_c - s * big_d) % p
    return (x0, x1, x2, x3, x4, x5, x6, x7)


def phi_matrix(s: int, t: int, p: int) -> list[list[int]]:
    rows = [[0] * 8 for _ in range(8)]
    i = 0
    while i < 8:
        e = basis(i)
        a, b, u, v = phi_apply(e, s, t, p)
        coords = (a, b, u[0], u[1], u[2], v[0], v[1], v[2])
        r = 0
        while r < 8:
            rows[r][i] = coords[r]
            r += 1
        i += 1
    return rows


def det_mod(matrix: list[list[int]], p: int) -> int:
    n = len(matrix)
    a = [row[:] for row in matrix]
    det = 1
    col = 0
    while col < n:
        piv = col
        while piv < n and a[piv][col] % p == 0:
            piv += 1
        if piv == n:
            return 0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            det = (-det) % p
        det = (det * a[col][col]) % p
        inv = pow(a[col][col], p - 2, p)
        row = col + 1
        while row < n:
            factor = (a[row][col] * inv) % p
            if factor:
                k = col
                while k < n:
                    a[row][k] = (a[row][k] - factor * a[col][k]) % p
                    k += 1
            row += 1
        col += 1
    return det % p


def zorn_mod(z: tuple, w: tuple, p: int) -> tuple:
    raw = zorn_mul(z, w)
    a, b, u, v = raw
    return (
        a % p,
        b % p,
        (u[0] % p, u[1] % p, u[2] % p),
        (v[0] % p, v[1] % p, v[2] % p),
    )


def mat_fmt(matrix: list[list[int]]) -> str:
    return ";".join(",".join(str(c) for c in row) for row in matrix)


def log2_round(n: int, places: int) -> str:
    scale = 10 ** (places + 1)
    floored = (n ** scale).bit_length() - 1
    digit = floored % 10
    base = floored // 10
    if digit >= 5:
        base += 1
    text = str(base).zfill(places + 1)
    return text[:-places] + "." + text[-places:]


def fano_lines() -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    i = 1
    while i < 8:
        j = i + 1
        while j < 8:
            prod = omul(basis(i), basis(j))
            nz = [k for k in range(8) if prod[k] != 0]
            if len(nz) == 1 and nz[0] not in (0, i, j) and abs(prod[nz[0]]) == 1:
                trip = tuple(sorted((i, j, nz[0])))
                if trip not in found:
                    found.append(trip)
            j += 1
        i += 1
    return found


def kirmse_blocks(lines: list[tuple[int, int, int]]) -> list[frozenset[int]]:
    return [frozenset((0,) + trip) for trip in lines]


def swap_block(block: frozenset[int], i: int, j: int) -> frozenset[int]:
    s = set(block)
    has_i = i in s
    has_j = j in s
    if has_i and not has_j:
        s.remove(i)
        s.add(j)
    elif has_j and not has_i:
        s.remove(j)
        s.add(i)
    return frozenset(s)


def code_from_blocks(blocks: list[frozenset[int]]) -> set[frozenset[int]]:
    full = frozenset(range(8))
    code = {frozenset(), full}
    for block in blocks:
        code.add(frozenset(block))
        code.add(full - frozenset(block))
    return code


def odd_support(v: tuple[int, ...]) -> frozenset[int]:
    return frozenset(i for i, c in enumerate(v) if c & 1)


def units_for(code: set[frozenset[int]]) -> list[tuple[int, ...]]:
    units: list[tuple[int, ...]] = []
    i = 0
    while i < 8:
        v = [0] * 8
        v[i] = 2
        units.append(tuple(v))
        v2 = [0] * 8
        v2[i] = -2
        units.append(tuple(v2))
        i += 1
    for word in code:
        if len(word) != 4:
            continue
        idxs = sorted(word)
        mask = 0
        while mask < 16:
            v = [0] * 8
            bit = 0
            while bit < 4:
                v[idxs[bit]] = 1 if (mask >> bit) & 1 else -1
                bit += 1
            units.append(tuple(v))
            mask += 1
    return units


def closure_bad(code: set[frozenset[int]], units: list[tuple[int, ...]]) -> int:
    bad = 0
    for left in units:
        for right in units:
            prod = omul(left, right)
            if any(c & 1 for c in prod):
                bad += 1
                continue
            halved = tuple(c // 2 for c in prod)
            if odd_support(halved) not in code:
                bad += 1
    return bad


def systematic_basis(code: set[frozenset[int]]) -> list[list[int]]:
    words = []
    for word in code:
        words.append(tuple(1 if i in word else 0 for i in range(8)))
    info = None
    cols_try = 0
    while cols_try < 70 and info is None:
        # combinations in lexicographic order without itertools dependency on order surprises
        cols_try += 1
    # explicit combinations of 4 coordinates
    a = 0
    while a < 8 and info is None:
        b = a + 1
        while b < 8 and info is None:
            c = b + 1
            while c < 8 and info is None:
                d = c + 1
                while d < 8 and info is None:
                    cols = (a, b, c, d)
                    images = {tuple(w[i] for i in cols) for w in words}
                    if len(images) == 16:
                        info = cols
                    d += 1
                c += 1
            b += 1
        a += 1
    require(info is not None, "no information set")
    gens = []
    slot = 0
    while slot < 4:
        target = tuple(1 if j == slot else 0 for j in range(4))
        found = None
        for w in words:
            if tuple(w[i] for i in info) == target:
                found = w
                break
        require(found is not None, "systematic generator missing")
        gens.append(list(found))
        slot += 1
    parity = [i for i in range(8) if i not in info]
    for j in parity:
        v = [0] * 8
        v[j] = 2
        gens.append(v)
    return gens


def bareiss_det(matrix: list[list[int]]) -> int:
    n = len(matrix)
    a = [row[:] for row in matrix]
    sign = 1
    prev = 1
    k = 0
    while k < n - 1:
        if a[k][k] == 0:
            piv = k + 1
            while piv < n and a[piv][k] == 0:
                piv += 1
            if piv == n:
                return 0
            a[k], a[piv] = a[piv], a[k]
            sign = -sign
        i = k + 1
        while i < n:
            j = k + 1
            while j < n:
                num = a[k][k] * a[i][j] - a[i][k] * a[k][j]
                require(num % prev == 0, "bareiss divisibility")
                a[i][j] = num // prev
                j += 1
            a[i][k] = 0
            i += 1
        prev = a[k][k]
        k += 1
    return sign * a[-1][-1]


def solve_basis(basis_rows: list[list[int]], target: list[int]) -> list[int]:
    aug = [[Fraction(basis_rows[c][r]) for c in range(8)] + [Fraction(target[r])] for r in range(8)]
    col = 0
    while col < 8:
        piv = col
        while piv < 8 and aug[piv][col] == 0:
            piv += 1
        require(piv < 8, "singular coxeter basis")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        row = 0
        while row < 8:
            if row != col and aug[row][col] != 0:
                factor = aug[row][col] / pv
                k = col
                while k < 9:
                    aug[row][k] -= factor * aug[col][k]
                    k += 1
            row += 1
        k = col
        while k < 9:
            aug[col][k] /= pv
            k += 1
        col += 1
    sol = [aug[i][8] for i in range(8)]
    require(all(s.denominator == 1 for s in sol), "non-integral structure constant")
    return [int(s) for s in sol]


def structure_constants(basis_rows: list[list[int]]) -> list[list[list[int]]]:
    table: list[list[list[int]]] = []
    i = 0
    while i < 8:
        row: list[list[int]] = []
        j = 0
        while j < 8:
            prod = omul(tuple(basis_rows[i]), tuple(basis_rows[j]))
            require(all(c % 2 == 0 for c in prod), "coxeter product not even")
            halved = [c // 2 for c in prod]
            row.append(solve_basis(basis_rows, halved))
            j += 1
        table.append(row)
        i += 1
    return table


def mul_f2(table: list[list[list[int]]], x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * 8
    i = 0
    while i < 8:
        if x[i] & 1:
            j = 0
            while j < 8:
                if y[j] & 1:
                    k = 0
                    coeffs = table[i][j]
                    while k < 8:
                        out[k] ^= coeffs[k] & 1
                        k += 1
                j += 1
        i += 1
    return tuple(out)


def add_f2(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((x[i] ^ y[i]) & 1 for i in range(8))


def rank_f2(rows: list[tuple[int, ...]]) -> int:
    a = [list(r) for r in rows]
    used = 0
    col = 0
    while col < 8:
        piv = None
        r = 0
        while r < len(a):
            if ((used >> r) & 1) == 0 and a[r][col]:
                piv = r
                break
            r += 1
        if piv is not None:
            used |= 1 << piv
            r = 0
            while r < len(a):
                if r != piv and a[r][col]:
                    c = 0
                    while c < 8:
                        a[r][c] ^= a[piv][c]
                        c += 1
                r += 1
        col += 1
    return used.bit_count()


def ideal_dim_f2(seed: tuple[int, ...], mul) -> int:
    span: list[tuple[int, ...]] = []

    def add(v: tuple[int, ...]) -> bool:
        rows = span + [v]
        a = [list(r) for r in rows]
        used = 0
        col = 0
        while col < 8:
            piv = None
            r = 0
            while r < len(a):
                if ((used >> r) & 1) == 0 and a[r][col]:
                    piv = r
                    break
                r += 1
            if piv is not None:
                used |= 1 << piv
                r = 0
                while r < len(a):
                    if r != piv and a[r][col]:
                        c = 0
                        while c < 8:
                            a[r][c] ^= a[piv][c]
                            c += 1
                    r += 1
            col += 1
        if used.bit_count() > len(span):
            span.clear()
            r = 0
            while r < len(a):
                if (used >> r) & 1:
                    span.append(tuple(a[r][c] & 1 for c in range(8)))
                r += 1
            return True
        return False

    add(seed)
    changed = True
    while changed:
        changed = False
        current = list(span)
        for vec in current:
            i = 0
            while i < 8:
                e = tuple(1 if t == i else 0 for t in range(8))
                if add(mul(e, vec)) or add(mul(vec, e)):
                    changed = True
                i += 1
    return len(span)


def algebra_counts(mul) -> dict[str, int]:
    noncomm = 0
    i = 0
    while i < 8:
        j = i + 1
        ei = tuple(1 if k == i else 0 for k in range(8))
        while j < 8:
            ej = tuple(1 if k == j else 0 for k in range(8))
            if mul(ei, ej) != mul(ej, ei):
                noncomm += 1
            j += 1
        i += 1
    nil = 0
    idem = 0
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        xx = mul(x, x)
        if mask and xx == (0, 0, 0, 0, 0, 0, 0, 0):
            nil += 1
        if xx == x:
            idem += 1
        mask += 1
    nongen = 0
    min_ideal = 8
    mask = 1
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        dim = ideal_dim_f2(x, mul)
        if dim < min_ideal:
            min_ideal = dim
        if dim != 8:
            nongen += 1
        mask += 1
    return {"noncomm_pairs": noncomm, "nil_square": nil, "idempotents": idem, "nongenerating": nongen, "min_ideal": min_ideal}


def norm_mod2_coxeter(basis_rows: list[list[int]], n: tuple[int, ...]) -> int:
    coords = [0] * 8
    k = 0
    while k < 8:
        if n[k] & 1:
            i = 0
            while i < 8:
                coords[i] += basis_rows[k][i]
                i += 1
        k += 1
    total = 0
    for c in coords:
        total += c * c
    require(total % 4 == 0, "coxeter norm not integral")
    return (total // 4) & 1


def polar_rank(norm_fn) -> int:
    e = [tuple(1 if k == i else 0 for k in range(8)) for i in range(8)]
    matrix = [[0] * 8 for _ in range(8)]
    i = 0
    while i < 8:
        j = 0
        while j < 8:
            s = tuple((e[i][k] ^ e[j][k]) & 1 for k in range(8))
            matrix[i][j] = (norm_fn(s) ^ norm_fn(e[i]) ^ norm_fn(e[j])) & 1
            j += 1
        i += 1
    a = [row[:] for row in matrix]
    rank = 0
    col = 0
    while col < 8:
        piv = None
        r = rank
        while r < 8:
            if a[r][col]:
                piv = r
                break
            r += 1
        if piv is not None:
            a[rank], a[piv] = a[piv], a[rank]
            r = 0
            while r < 8:
                if r != rank and a[r][col]:
                    c = 0
                    while c < 8:
                        a[r][c] ^= a[rank][c]
                        c += 1
                r += 1
            rank += 1
        col += 1
    return rank


def express_f2(vec: tuple[int, ...], bas: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    cols = len(bas)
    a = [[bas[c][r] for c in range(cols)] + [vec[r]] for r in range(8)]
    where = [-1] * cols
    row = 0
    col = 0
    while col < cols and row < 8:
        piv = row
        while piv < 8 and a[piv][col] == 0:
            piv += 1
        if piv == 8:
            col += 1
            continue
        a[row], a[piv] = a[piv], a[row]
        r = 0
        while r < 8:
            if r != row and a[r][col]:
                k = col
                while k <= cols:
                    a[r][k] ^= a[row][k]
                    k += 1
            r += 1
        where[col] = row
        row += 1
        col += 1
    r = 0
    while r < 8:
        if all(a[r][c] == 0 for c in range(cols)) and a[r][cols]:
            return None
        r += 1
    coords = []
    c = 0
    while c < cols:
        coords.append(a[where[c]][cols] if where[c] >= 0 else 0)
        c += 1
    return tuple(coords)


def span_basis_f2(vecs: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    a = [list(v) for v in vecs]
    used = 0
    out: list[tuple[int, ...]] = []
    col = 0
    while col < 8:
        piv = None
        r = 0
        while r < len(a):
            if ((used >> r) & 1) == 0 and a[r][col]:
                piv = r
                break
            r += 1
        if piv is not None:
            used |= 1 << piv
            out.append(tuple(a[piv][c] & 1 for c in range(8)))
            r = 0
            while r < len(a):
                if r != piv and a[r][col]:
                    c = 0
                    while c < 8:
                        a[r][c] ^= a[piv][c]
                        c += 1
                r += 1
        col += 1
    return out


def gl3_f2() -> list[tuple[tuple[int, int, int], ...]]:
    mats = []
    n = 0
    while n < 512:
        rows = []
        bit = n
        r = 0
        while r < 3:
            rows.append(((bit & 1), (bit >> 1) & 1, (bit >> 2) & 1))
            bit >>= 3
            r += 1
        # determinant over F2 via enumeration of permutation parity is small
        det = 0
        # compute as rank
        if rank_rows3(rows) == 3:
            mats.append((rows[0], rows[1], rows[2]))
        n += 1
    return mats


def rank_rows3(rows: list[tuple[int, int, int]]) -> int:
    a = [list(r) for r in rows]
    rank = 0
    col = 0
    while col < 3:
        piv = None
        r = rank
        while r < 3:
            if a[r][col]:
                piv = r
                break
            r += 1
        if piv is not None:
            a[rank], a[piv] = a[piv], a[rank]
            r = 0
            while r < 3:
                if r != rank and a[r][col]:
                    c = 0
                    while c < 3:
                        a[r][c] ^= a[rank][c]
                        c += 1
                r += 1
            rank += 1
        col += 1
    return rank


def matvec3(m: tuple, v: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple((m[r][0] & v[0]) ^ (m[r][1] & v[1]) ^ (m[r][2] & v[2]) for r in range(3))  # type: ignore[return-value]


def inv3(m: tuple) -> tuple:
    # adjugate over F2 equals inverse for GL(3) because det=1 automatically? det may be 1 only.
    # solve m x = e_i
    cols = []
    i = 0
    while i < 3:
        target = tuple(1 if k == i else 0 for k in range(3))
        a = [[m[r][c] for c in range(3)] + [target[r]] for r in range(3)]
        col = 0
        while col < 3:
            piv = col
            while piv < 3 and a[piv][col] == 0:
                piv += 1
            a[col], a[piv] = a[piv], a[col]
            r = 0
            while r < 3:
                if r != col and a[r][col]:
                    k = col
                    while k < 4:
                        a[r][k] ^= a[col][k]
                        k += 1
                r += 1
            col += 1
        cols.append((a[0][3], a[1][3], a[2][3]))
        i += 1
    # cols are columns of inverse
    return tuple(tuple(cols[c][r] for c in range(3)) for r in range(3))


def transpose3(m: tuple) -> tuple:
    return tuple(tuple(m[r][c] for r in range(3)) for c in range(3))


def apply3(m: tuple, vecs: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    out = []
    r = 0
    while r < 3:
        acc = (0, 0, 0, 0, 0, 0, 0, 0)
        c = 0
        while c < 3:
            if m[r][c]:
                acc = add_f2(acc, vecs[c])
            c += 1
        out.append(acc)
        r += 1
    return out


def cross_idx(i: int, j: int) -> int | None:
    # char-2 cross: e0×e1=e2, e1×e2=e0, e2×e0=e1, and it is symmetric
    if i == j:
        return None
    return ({0, 1, 2} - {i, j}).pop()


def build_f2_isomorphism(table: list[list[list[int]]]) -> list[list[int]]:
    mul = lambda x, y: mul_f2(table, x, y)
    one_coeffs = solve_basis(
        [
            [1, 0, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 1, 0],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 2, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 2, 0, 0],
            [0, 0, 0, 0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0, 0, 0, 2],
        ],
        [2, 0, 0, 0, 0, 0, 0, 0],
    )
    # one is recomputed from the passed table's ambient basis by the caller via closure.
    # Here we rediscover the unit as the unique idempotent that acts as a two-sided identity.
    one = None
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        if mul(x, x) == x:
            ok = True
            i = 0
            while i < 8 and ok:
                e = tuple(1 if k == i else 0 for k in range(8))
                if mul(x, e) != e or mul(e, x) != e:
                    ok = False
                i += 1
            if ok:
                one = x
                break
        mask += 1
    require(one is not None, "mod-2 unit missing")
    _ = one_coeffs
    f = None
    mask = 0
    while mask < 256 and f is None:
        x = tuple((mask >> i) & 1 for i in range(8))
        if x != one and x != (0,) * 8 and mul(x, x) == x:
            g = add_f2(one, x)
            if mul(g, g) == g and mul(x, g) == (0,) * 8 and mul(g, x) == (0,) * 8:
                buckets = {"10": [], "01": []}
                i = 0
                while i < 8:
                    e = tuple(1 if k == i else 0 for k in range(8))
                    fx = mul(x, e)
                    xf = mul(e, x)
                    x11 = mul(fx, x)
                    buckets["10"].append(add_f2(fx, x11))
                    buckets["01"].append(add_f2(xf, x11))
                    i += 1
                if len(span_basis_f2(buckets["10"])) == 3 and len(span_basis_f2(buckets["01"])) == 3:
                    f = x
                    u_raw = span_basis_f2(buckets["10"])
                    v_raw = span_basis_f2(buckets["01"])
                    g_found = g
        mask += 1
    require(f is not None, "no Peirce idempotent over F2")
    # dualise v against u so u_i * v_j = delta_ij f
    pairing = []
    i = 0
    while i < 3:
        row = []
        j = 0
        while j < 3:
            prod = mul(u_raw[i], v_raw[j])
            coef = express_f2(prod, [f])
            require(coef is not None, "u*v left the idempotent line")
            row.append(coef[0])
            j += 1
        pairing.append(row)
        i += 1
    pinv = inv3(tuple(tuple(row) for row in pairing))
    v_dual = apply3(transpose3(pinv), v_raw)
    i = 0
    while i < 3:
        j = 0
        while j < 3:
            prod = mul(u_raw[i], v_dual[j])
            expect = f if i == j else (0,) * 8
            require(prod == expect, "dual pairing failed")
            j += 1
        i += 1
    mats = gl3_f2()
    chosen = None
    for gmat in mats:
        ginv = inv3(gmat)
        u_new = apply3(gmat, u_raw)
        v_new = apply3(transpose3(ginv), v_dual)
        ok = True
        i = 0
        while i < 3 and ok:
            j = 0
            while j < 3 and ok:
                prod_uu = mul(u_new[i], u_new[j])
                prod_vv = mul(v_new[i], v_new[j])
                target = cross_idx(i, j)
                if target is None:
                    if prod_uu != (0,) * 8 or prod_vv != (0,) * 8:
                        ok = False
                else:
                    if prod_uu != v_new[target] or prod_vv != u_new[target]:
                        ok = False
                # also the other pairing v*u
                prod_vu = mul(v_new[i], u_new[j])
                if prod_vu != (g_found if i == j else (0,) * 8):
                    ok = False
                j += 1
            i += 1
        if ok:
            chosen = (u_new, v_new, g_found)
            break
    require(chosen is not None, "no F2 Zorn frame")
    u_new, v_new, g_found = chosen
    # columns: images of Zorn basis (a,b,u1,u2,u3,v1,v2,v3) as Coxeter coordinates
    # The isomorphism Psi: Zorn -> Coxeter sends basis to these vectors.
    # We publish Phi_2: Coxeter -> Zorn, the inverse matrix.
    images = [f, g_found, u_new[0], u_new[1], u_new[2], v_new[0], v_new[1], v_new[2]]
    # matrix M with columns = images, maps Zorn coords to Coxeter coords
    forward = [[images[c][r] for c in range(8)] for r in range(8)]
    backward = inv_f2(forward)
    # verify on Zorn basis products
    def zorn_f2(z, w):
        a, b, u, v = z[0], z[1], z[2:5], z[5:8]
        c, d, uu, vv = w[0], w[1], w[2:5], w[5:8]

        def dot(p, q):
            return (p[0] & q[0]) ^ (p[1] & q[1]) ^ (p[2] & q[2])

        def crs(p, q):
            return (
                (p[1] & q[2]) ^ (p[2] & q[1]),
                (p[2] & q[0]) ^ (p[0] & q[2]),
                (p[0] & q[1]) ^ (p[1] & q[0]),
            )

        cu = crs(u, uu)
        cv = crs(v, vv)
        uo = tuple((a & uu[i]) ^ (d & u[i]) ^ cv[i] for i in range(3))
        vo = tuple((c & v[i]) ^ (b & vv[i]) ^ cu[i] for i in range(3))
        return ((a & c) ^ dot(u, vv), (dot(v, uu) ^ (b & d))) + uo + vo

    i = 0
    while i < 8:
        j = 0
        while j < 8:
            ei = tuple(1 if k == i else 0 for k in range(8))
            ej = tuple(1 if k == j else 0 for k in range(8))
            left_c = apply_mat(forward, zorn_f2(ei, ej))
            right_c = mul(apply_mat(forward, ei), apply_mat(forward, ej))
            require(left_c == right_c, "F2 Zorn frame product mismatch")
            j += 1
        i += 1
    return backward


def apply_mat(m: list[list[int]], v: tuple[int, ...]) -> tuple[int, ...]:
    out = []
    r = 0
    while r < 8:
        acc = 0
        c = 0
        while c < 8:
            acc ^= m[r][c] & v[c]
            c += 1
        out.append(acc)
        r += 1
    return tuple(out)


def inv_f2(m: list[list[int]]) -> list[list[int]]:
    a = [m[r][:] + [1 if r == c else 0 for c in range(8)] for r in range(8)]
    col = 0
    while col < 8:
        piv = col
        while piv < 8 and a[piv][col] == 0:
            piv += 1
        require(piv < 8, "singular F2 map")
        a[col], a[piv] = a[piv], a[col]
        r = 0
        while r < 8:
            if r != col and a[r][col]:
                k = col
                while k < 16:
                    a[r][k] ^= a[col][k]
                    k += 1
            r += 1
        col += 1
    return [row[8:] for row in a]


def mat_mul_mod(a: list[list[int]], b: list[list[int]], p: int) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    kdim = len(b)
    out = [[0] * m for _ in range(n)]
    i = 0
    while i < n:
        t = 0
        while t < kdim:
            xt = a[i][t] % p
            if xt:
                j = 0
                while j < m:
                    out[i][j] = (out[i][j] + xt * (b[t][j] % p)) % p
                    j += 1
            t += 1
        i += 1
    return out


def mat_add_mod(a: list[list[int]], b: list[list[int]], p: int, sign: int = 1) -> list[list[int]]:
    n = len(a)
    m = len(a[0])
    return [[(a[i][j] + sign * b[i][j]) % p for j in range(m)] for i in range(n)]


def zero_mat(rows: int, cols: int) -> list[list[int]]:
    return [[0] * cols for _ in range(rows)]


def zorn_gemm_schedule(
    left: list[list[list[int]]],
    right: list[list[list[int]]],
    p: int,
    counter: list[int],
) -> list[list[list[int]]]:
    """32 modular GEMMs. left/right[component][row][col], component order a,b,u1,u2,u3,v1,v2,v3."""

    def gemm(x: list[list[int]], y: list[list[int]]) -> list[list[int]]:
        counter[0] += 1
        return mat_mul_mod(x, y, p)

    a1, b1, u11, u12, u13, v11, v12, v13 = left
    a2, b2, u21, u22, u23, v21, v22, v23 = right
    a_out = mat_add_mod(gemm(a1, a2), gemm(u11, v21), p)
    a_out = mat_add_mod(a_out, gemm(u12, v22), p)
    a_out = mat_add_mod(a_out, gemm(u13, v23), p)
    b_out = mat_add_mod(gemm(v11, u21), gemm(b1, b2), p)
    b_out = mat_add_mod(b_out, gemm(v12, u22), p)
    b_out = mat_add_mod(b_out, gemm(v13, u23), p)
    # v1 × v2
    cv0 = mat_add_mod(gemm(v12, v23), gemm(v13, v22), p, -1)
    cv1 = mat_add_mod(gemm(v13, v21), gemm(v11, v23), p, -1)
    cv2 = mat_add_mod(gemm(v11, v22), gemm(v12, v21), p, -1)
    # u1 × u2
    cu0 = mat_add_mod(gemm(u12, u23), gemm(u13, u22), p, -1)
    cu1 = mat_add_mod(gemm(u13, u21), gemm(u11, u23), p, -1)
    cu2 = mat_add_mod(gemm(u11, u22), gemm(u12, u21), p, -1)
    uo0 = mat_add_mod(mat_add_mod(gemm(a1, u21), gemm(u11, b2), p), cv0, p, -1)
    uo1 = mat_add_mod(mat_add_mod(gemm(a1, u22), gemm(u12, b2), p), cv1, p, -1)
    uo2 = mat_add_mod(mat_add_mod(gemm(a1, u23), gemm(u13, b2), p), cv2, p, -1)
    vo0 = mat_add_mod(mat_add_mod(gemm(v11, a2), gemm(b1, v21), p), cu0, p)
    vo1 = mat_add_mod(mat_add_mod(gemm(v12, a2), gemm(b1, v22), p), cu1, p)
    vo2 = mat_add_mod(mat_add_mod(gemm(v13, a2), gemm(b1, v23), p), cu2, p)
    return [a_out, b_out, uo0, uo1, uo2, vo0, vo1, vo2]


def hcat(blocks: list[list[list[int]]]) -> list[list[int]]:
    n = len(blocks[0])
    out = []
    i = 0
    while i < n:
        row: list[int] = []
        b = 0
        while b < len(blocks):
            row.extend(blocks[b][i])
            b += 1
        out.append(row)
        i += 1
    return out


def vcat(blocks: list[list[list[int]]]) -> list[list[int]]:
    out: list[list[int]] = []
    b = 0
    while b < len(blocks):
        r = 0
        while r < len(blocks[b]):
            out.append(blocks[b][r][:])
            r += 1
        b += 1
    return out


def neg_mod(matrix: list[list[int]], p: int) -> list[list[int]]:
    return [[(-c) % p for c in row] for row in matrix]


def zorn_fused8(
    left: list[list[list[int]]],
    right: list[list[list[int]]],
    p: int,
    counter: list[int],
) -> list[list[list[int]]]:
    """Eight GEMMs of inner width 4K. Arithmetic multiply-adds stay 32 MKN."""

    def fuse(lefts: list[list[list[int]]], rights: list[list[list[int]]]) -> list[list[int]]:
        counter[0] += 1
        return mat_mul_mod(hcat(lefts), vcat(rights), p)

    a1, b1, u11, u12, u13, v11, v12, v13 = left
    a2, b2, u21, u22, u23, v21, v22, v23 = right
    a_out = fuse([a1, u11, u12, u13], [a2, v21, v22, v23])
    b_out = fuse([v11, v12, v13, b1], [u21, u22, u23, b2])
    uo0 = fuse([a1, u11, v12, v13], [u21, b2, neg_mod(v23, p), v22])
    uo1 = fuse([a1, u12, v13, v11], [u22, b2, neg_mod(v21, p), v23])
    uo2 = fuse([a1, u13, v11, v12], [u23, b2, neg_mod(v22, p), v21])
    vo0 = fuse([v11, b1, u12, u13], [a2, v21, u23, neg_mod(u22, p)])
    vo1 = fuse([v12, b1, u13, u11], [a2, v22, u21, neg_mod(u23, p)])
    vo2 = fuse([v13, b1, u11, u12], [a2, v23, u22, neg_mod(u21, p)])
    return [a_out, b_out, uo0, uo1, uo2, vo0, vo1, vo2]


def components_from_oct(entries: list[list[tuple[int, ...]]], s: int, t: int, p: int) -> list[list[list[int]]]:
    n = len(entries)
    m = len(entries[0])
    comps = [zero_mat(n, m) for _ in range(8)]
    i = 0
    while i < n:
        j = 0
        while j < m:
            a, b, u, v = phi_apply(entries[i][j], s, t, p)
            vals = (a, b, u[0], u[1], u[2], v[0], v[1], v[2])
            c = 0
            while c < 8:
                comps[c][i][j] = vals[c]
                c += 1
            j += 1
        i += 1
    return comps


def oct_from_components(comps: list[list[list[int]]], s: int, t: int, p: int) -> list[list[tuple[int, ...]]]:
    n = len(comps[0])
    m = len(comps[0][0])
    out: list[list[tuple[int, ...]]] = []
    i = 0
    while i < n:
        row: list[tuple[int, ...]] = []
        j = 0
        while j < m:
            z = (
                comps[0][i][j],
                comps[1][i][j],
                (comps[2][i][j], comps[3][i][j], comps[4][i][j]),
                (comps[5][i][j], comps[6][i][j], comps[7][i][j]),
            )
            row.append(phi_inverse(z, s, t, p))
            j += 1
        out.append(row)
        i += 1
    return out


def omat_mul(a: list[list[tuple[int, ...]]], b: list[list[tuple[int, ...]]]) -> list[list[tuple[int, ...]]]:
    n = len(a)
    kdim = len(b)
    m = len(b[0])
    out: list[list[tuple[int, ...]]] = []
    i = 0
    while i < n:
        row = []
        j = 0
        while j < m:
            acc = [0] * 8
            t = 0
            while t < kdim:
                prod = omul(a[i][t], b[t][j])
                c = 0
                while c < 8:
                    acc[c] += prod[c]
                    c += 1
                t += 1
            row.append(tuple(acc))
            j += 1
        out.append(row)
        i += 1
    return out


def crt_signed(residues: list[int], primes: list[int]) -> int:
    modulus = 1
    for p in primes:
        modulus *= p
    acc = 0
    i = 0
    while i < len(primes):
        p = primes[i]
        rest = modulus // p
        acc += residues[i] * rest * pow(rest, -1, p)
        i += 1
    acc %= modulus
    if acc * 2 > modulus:
        acc -= modulus
    return acc


def largest_channel(primes: list[int], bits: int) -> list[int]:
    chosen: list[int] = []
    modulus = 1
    i = len(primes) - 1
    while i >= 0 and modulus.bit_length() - 1 < bits:
        chosen.append(primes[i])
        modulus *= primes[i]
        i -= 1
    require(modulus.bit_length() - 1 >= bits, "not enough prime bits")
    return list(reversed(chosen))


def lcg_next(state: int) -> tuple[int, int]:
    state = (1103515245 * state + 12345) & 0x7FFFFFFF
    return state, state


def random_oct_matrix(n: int, kdim: int, bound: int, state: int) -> tuple[list[list[tuple[int, ...]]], int]:
    rows: list[list[tuple[int, ...]]] = []
    i = 0
    while i < n:
        row = []
        j = 0
        while j < kdim:
            coords = []
            c = 0
            while c < 8:
                state, raw = lcg_next(state)
                coords.append((raw % (2 * bound + 1)) - bound)
                c += 1
            row.append(tuple(coords))
            j += 1
        rows.append(row)
        i += 1
    return rows, state


def mat_mod_tuple(mat: list[list[tuple[int, ...]]], p: int) -> list[list[tuple[int, ...]]]:
    return [[mod_oct(entry, p) for entry in row] for row in mat]


def entries_match_mod(oracle: list[list[tuple[int, ...]]], got: list[list[tuple[int, ...]]], p: int) -> bool:
    i = 0
    while i < len(oracle):
        j = 0
        while j < len(oracle[0]):
            if mod_oct(oracle[i][j], p) != got[i][j]:
                return False
            j += 1
        i += 1
    return True


def reconstruct_matrix(
    residues: list[list[list[tuple[int, ...]]]],
    primes: list[int],
) -> list[list[tuple[int, ...]]]:
    n = len(residues[0])
    m = len(residues[0][0])
    out: list[list[tuple[int, ...]]] = []
    i = 0
    while i < n:
        row = []
        j = 0
        while j < m:
            coords = []
            c = 0
            while c < 8:
                vals = [residues[t][i][j][c] for t in range(len(primes))]
                coords.append(crt_signed(vals, primes))
                c += 1
            row.append(tuple(coords))
            j += 1
        out.append(row)
        i += 1
    return out


def right_matrix(vec: tuple[int, ...]) -> list[list[int]]:
    cols = []
    j = 0
    while j < 8:
        cols.append(omul(basis(j), vec))
        j += 1
    return [[cols[c][r] for c in range(8)] for r in range(8)]


def left_matrix(vec: tuple[int, ...]) -> list[list[int]]:
    cols = []
    j = 0
    while j < 8:
        cols.append(omul(vec, basis(j)))
        j += 1
    return [[cols[c][r] for c in range(8)] for r in range(8)]


def mat_mul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    return [[sum(a[i][t] * b[t][j] for t in range(n)) for j in range(n)] for i in range(n)]


def mat_add_int(a: list[list[int]], b: list[list[int]], sign: int = 1) -> list[list[int]]:
    n = len(a)
    return [[a[i][j] + sign * b[i][j] for j in range(n)] for i in range(n)]


def check_composition_and_moufang(lines: list[str]) -> None:
    rights = [right_matrix(basis(i)) for i in range(8)]
    i = 0
    while i < 8:
        gram = mat_mul_int(transpose(rights[i]), rights[i])
        require(gram == ident(8), "right-mult norm on basis")
        j = i + 1
        while j < 8:
            cross_term = mat_add_int(
                mat_mul_int(transpose(rights[i]), rights[j]),
                mat_mul_int(transpose(rights[j]), rights[i]),
            )
            require(cross_term == zero_square(8), "right-mult polar form")
            j += 1
        i += 1
    points = [basis(i) for i in range(8)]
    i = 0
    while i < 8:
        j = i + 1
        while j < 8:
            points.append(oadd(basis(i), basis(j)))
            j += 1
        i += 1
    y_index = 0
    while y_index < 8:
        y = basis(y_index)
        z_index = 0
        while z_index < 8:
            z = basis(z_index)
            for x in points:
                require(omul(x, omul(x, y)) == omul(omul(x, x), y), "left alternative")
                require(omul(omul(y, x), x) == omul(y, omul(x, x)), "right alternative")
                require(omul(omul(x, y), x) == omul(x, omul(y, x)), "flexible")
                left_m = omul(omul(omul(x, y), x), z)
                right_m = omul(x, omul(y, omul(x, z)))
                require(left_m == right_m, "left Moufang")
                left_r = omul(z, omul(omul(x, y), x))
                right_r = omul(omul(omul(z, x), y), x)
                require(left_r == right_r, "right Moufang")
                mid_l = omul(omul(x, y), omul(z, x))
                mid_r = omul(x, omul(omul(y, z), x))
                require(mid_l == mid_r, "middle Moufang")
            z_index += 1
        y_index += 1
    e1, e2, e4 = basis(1), basis(2), basis(4)
    assoc_l = omul(omul(e1, e2), e4)
    assoc_r = omul(e1, omul(e2, e4))
    require(assoc_l != assoc_r, "non-associativity witness")
    lines.append("moufang=left+right+middle alternative=left+right flexible=1 norm=polarised_exact")
    lines.append(
        "nonassoc_witness=(e1*e2)*e4=%s e1*(e2*e4)=%s"
        % (",".join(str(c) for c in assoc_l), ",".join(str(c) for c in assoc_r))
    )


def transpose(m: list[list[int]]) -> list[list[int]]:
    n = len(m)
    return [[m[r][c] for r in range(n)] for c in range(n)]


def ident(n: int) -> list[list[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def zero_square(n: int) -> list[list[int]]:
    return [[0] * n for _ in range(n)]


def mod_matrix(m: list[list[int]], p: int) -> list[list[int]]:
    return [[c % p for c in row] for row in m]


def row_reduce_rank(vectors: list[list[int]], p: int, width: int) -> int:
    a = [row[:] for row in vectors]
    rank = 0
    col = 0
    while col < width and rank < len(a):
        piv = None
        r = rank
        while r < len(a):
            if a[r][col] % p:
                piv = r
                break
            r += 1
        if piv is None:
            col += 1
            continue
        a[rank], a[piv] = a[piv], a[rank]
        inv = pow(a[rank][col], p - 2, p)
        c = col
        while c < width:
            a[rank][c] = (a[rank][c] * inv) % p
            c += 1
        r = 0
        while r < len(a):
            if r != rank and a[r][col] % p:
                factor = a[r][col] % p
                c = col
                while c < width:
                    a[r][c] = (a[r][c] - factor * a[rank][c]) % p
                    c += 1
            r += 1
        rank += 1
        col += 1
    return rank


def nullity_commutant(ops: list[list[list[int]]], p: int) -> int:
    # 7x7 matrices commuting with every op. 49 unknowns.
    eqs: list[list[int]] = []
    for op in ops:
        r = 0
        while r < 7:
            c = 0
            while c < 7:
                row = [0] * 49
                k = 0
                while k < 7:
                    # (XA)[r][c] = sum_k X[r][k] A[k][c]
                    row[r * 7 + k] = (row[r * 7 + k] + op[k][c]) % p
                    # (AX)[r][c] = sum_k A[r][k] X[k][c]
                    row[k * 7 + c] = (row[k * 7 + c] - op[r][k]) % p
                    k += 1
                eqs.append(row)
                c += 1
            r += 1
    rank = row_reduce_rank(eqs, p, 49)
    return 49 - rank


def satisfies_leibniz(op: list[list[int]], p: int) -> bool:
    a = 0
    while a < 8:
        b = 0
        while b < 8:
            prod = omul(basis(a), basis(b))
            left = tuple(sum(op[r][c] * prod[c] for c in range(8)) % p for r in range(8))
            image_a = tuple(op[r][a] % p for r in range(8))
            image_b = tuple(op[r][b] % p for r in range(8))
            right = tuple((omul(image_a, basis(b))[k] + omul(basis(a), image_b)[k]) % p for k in range(8))
            if left != right:
                return False
            b += 1
        a += 1
    return True


def schafer_operators(p: int) -> list[list[list[int]]]:
    """D_{e_i,e_j} = [L_i,L_j] + [L_i,R_j] + [R_i,R_j] on imaginary pairs i < j."""
    ops = []
    i = 1
    while i < 8:
        j = i + 1
        while j < 8:
            la = mod_matrix(left_matrix(basis(i)), p)
            lb = mod_matrix(left_matrix(basis(j)), p)
            ra = mod_matrix(right_matrix(basis(i)), p)
            rb = mod_matrix(right_matrix(basis(j)), p)
            term1 = mat_add_mod(mat_mul_mod(la, lb, p), mat_mul_mod(lb, la, p), p, -1)
            term2 = mat_add_mod(mat_mul_mod(la, rb, p), mat_mul_mod(rb, la, p), p, -1)
            term3 = mat_add_mod(mat_mul_mod(ra, rb, p), mat_mul_mod(rb, ra, p), p, -1)
            ops.append(mat_add_mod(mat_add_mod(term1, term2, p), term3, p))
            j += 1
        i += 1
    return ops


def derivation_nullspace(p: int) -> list[list[list[int]]]:
    """Basis of all 8x8 matrices over F_p obeying the Leibniz rule on the basis."""
    lefts = [mod_matrix(left_matrix(basis(a)), p) for a in range(8)]
    rights = [mod_matrix(right_matrix(basis(b)), p) for b in range(8)]
    products = [[omul(basis(a), basis(b)) for b in range(8)] for a in range(8)]
    eqs: list[list[int]] = []
    a = 0
    while a < 8:
        b = 0
        while b < 8:
            prod = products[a][b]
            right_b = rights[b]
            left_a = lefts[a]
            r = 0
            while r < 8:
                row = [0] * 64
                k = 0
                while k < 8:
                    coef = prod[k] % p
                    if coef:
                        row[r * 8 + k] = (-coef) % p
                    k += 1
                s = 0
                while s < 8:
                    if right_b[r][s]:
                        row[s * 8 + a] = (row[s * 8 + a] + right_b[r][s]) % p
                    if left_a[r][s]:
                        row[s * 8 + b] = (row[s * 8 + b] + left_a[r][s]) % p
                    s += 1
                eqs.append(row)
                r += 1
            b += 1
        a += 1
    matrix = [row[:] for row in eqs]
    nrows = len(matrix)
    pivot_row_of_col = [-1] * 64
    rank = 0
    col = 0
    while col < 64 and rank < nrows:
        piv = None
        r = rank
        while r < nrows:
            if matrix[r][col] % p:
                piv = r
                break
            r += 1
        if piv is None:
            col += 1
            continue
        matrix[rank], matrix[piv] = matrix[piv], matrix[rank]
        inv = pow(matrix[rank][col], p - 2, p)
        c = col
        while c < 64:
            matrix[rank][c] = (matrix[rank][c] * inv) % p
            c += 1
        r = 0
        while r < nrows:
            if r != rank and matrix[r][col] % p:
                factor = matrix[r][col]
                c = col
                while c < 64:
                    matrix[r][c] = (matrix[r][c] - factor * matrix[rank][c]) % p
                    c += 1
            r += 1
        pivot_row_of_col[col] = rank
        rank += 1
        col += 1
    basis_ops = []
    free = 0
    while free < 64:
        if pivot_row_of_col[free] < 0:
            vec = [0] * 64
            vec[free] = 1
            col = 0
            while col < 64:
                row = pivot_row_of_col[col]
                if row >= 0:
                    vec[col] = (-matrix[row][free]) % p
                col += 1
            basis_ops.append([[vec[r * 8 + c] for c in range(8)] for r in range(8)])
        free += 1
    return basis_ops


def derivation_report(primes: list[int], lines: list[str]) -> None:
    schafer_fail = 0
    full_fail = 0
    skew_fail = 0
    schafer_at_3 = None
    schafer_off_3 = []
    commutants = []
    for p in primes:
        ops = schafer_operators(p)
        for op in ops:
            if not satisfies_leibniz(op, p):
                schafer_fail += 1
        flat = [[op[r][c] for r in range(8) for c in range(8)] for op in ops]
        span = row_reduce_rank(flat, p, 64)
        if p == 3:
            schafer_at_3 = span
        else:
            schafer_off_3.append(span)
        basis_ops = derivation_nullspace(p)
        if len(basis_ops) != 14:
            full_fail += 1
        blocks = []
        for op in basis_ops:
            if not satisfies_leibniz(op, p):
                full_fail += 1
            r = 0
            while r < 8:
                c = 0
                while c < 8:
                    if (op[r][c] + op[c][r]) % p:
                        skew_fail += 1
                    c += 1
                r += 1
            if any(op[r][0] % p for r in range(8)):
                skew_fail += 1
            blocks.append([[op[r][c] for c in range(1, 8)] for r in range(1, 8)])
        commutants.append(nullity_commutant(blocks, p))
    require(schafer_fail == 0, "schafer operators are not derivations")
    require(full_fail == 0, "full derivation dimension")
    require(skew_fail == 0, "derivations not skew")
    require(schafer_at_3 == 7, "char-3 Schafer span")
    require(len(schafer_off_3) == 52 and all(dim == 14 for dim in schafer_off_3), "Schafer span off 3")
    require(all(dim == 1 for dim in commutants), "imaginary commutant")
    lines.append("g2_full_derivation_dim=14 primes=53/53 skew=1 kills_unit=1")
    lines.append("g2_schafer_span_dim_p_ne_3=14 primes=52")
    lines.append("g2_schafer_span_dim_p3=7 proper_subspace_of_full_derivation_algebra")
    lines.append("g2_imaginary_commutant=1 primes=53/53")
    lines.append("g2_gauge=End_of_imaginary_7_is_scalars does_not_reduce_cross_gemms")


def artin_hensel_identity() -> bool:
    """Degree at most 6, so seven roots force the polynomial to be identically zero."""
    e = 0
    while e < 7:
        fval = 3 * e * e - 2 * e * e * e
        left = fval * fval - fval
        delta = e * e - e
        right = delta * delta * (4 * delta - 3)
        if left != right:
            return False
        e += 1
    return True


def hnf_basis() -> list[list[int]]:
    return [
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 1, 0, 1, 0],
        [0, 0, 1, 1, -1, -1, 0, 0],
        [0, 0, 0, 2, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, -1],
        [0, 0, 0, 0, 0, 2, 0, 0],
        [0, 0, 0, 0, 0, 0, 2, 0],
        [0, 0, 0, 0, 0, 0, 0, 2],
    ]


def published_mod256_frame() -> list[tuple[int, ...]]:
    return [
        (1, 164, 165, 119, 92, 210, 0, 46),
        (1, 90, 91, 136, 166, 45, 0, 211),
        (0, 147, 84, 92, 183, 156, 91, 174),
        (0, 191, 55, 22, 230, 13, 0, 78),
        (0, 1, 1, 235, 244, 189, 45, 188),
        (0, 22, 209, 24, 141, 45, 49, 189),
        (0, 21, 213, 22, 177, 16, 63, 241),
        (0, 89, 78, 89, 68, 177, 100, 79),
    ]


def coeff_mul(table: list[list[list[int]]], x: tuple[int, ...], y: tuple[int, ...], mod: int | None = None) -> tuple[int, ...]:
    out = [0] * 8
    i = 0
    while i < 8:
        if x[i]:
            j = 0
            while j < 8:
                if y[j]:
                    coef = x[i] * y[j]
                    k = 0
                    while k < 8:
                        out[k] += coef * table[i][j][k]
                        k += 1
                j += 1
        i += 1
    if mod is None:
        return tuple(out)
    return tuple(c % mod for c in out)


def coeff_combine(x: tuple[int, ...], y: tuple[int, ...], sx: int, sy: int, mod: int | None = None) -> tuple[int, ...]:
    out = tuple(sx * x[i] + sy * y[i] for i in range(8))
    if mod is None:
        return out
    return tuple(c % mod for c in out)


def doubled_from(rows: list[list[int]], coeff: tuple[int, ...]) -> list[int]:
    acc = [0] * 8
    k = 0
    while k < 8:
        if coeff[k]:
            i = 0
            while i < 8:
                acc[i] += coeff[k] * rows[k][i]
                i += 1
        k += 1
    return acc


def octonion_trace(rows: list[list[int]], coeff: tuple[int, ...]) -> int:
    return doubled_from(rows, coeff)[0]


def octonion_norm(rows: list[list[int]], coeff: tuple[int, ...]) -> int:
    coords = doubled_from(rows, coeff)
    total = 0
    i = 0
    while i < 8:
        total += coords[i] * coords[i]
        i += 1
    require(total % 4 == 0, "norm not divisible by 4")
    return total // 4


def gram_half(rows: list[list[int]]) -> list[list[int]]:
    gram = []
    i = 0
    while i < 8:
        row = []
        j = 0
        while j < 8:
            dot = 0
            k = 0
            while k < 8:
                dot += rows[i][k] * rows[j][k]
                k += 1
            require(dot % 2 == 0, "gram parity")
            row.append(dot // 2)
            j += 1
        gram.append(row)
        i += 1
    return gram


def hensel_lift(table: list[list[list[int]]], seed: tuple[int, ...], bits: int) -> tuple[int, ...]:
    element = list(seed)
    current = 1
    while current < bits:
        modulus_now = 1 << current
        square = coeff_mul(table, tuple(element), tuple(element))
        i = 0
        while i < 8:
            require((square[i] - element[i]) % modulus_now == 0, "hensel valuation")
            i += 1
        cube = coeff_mul(table, square, tuple(element))
        nxt = min(bits, current * 2)
        modulus = 1 << nxt
        element = [(3 * square[i] - 2 * cube[i]) % modulus for i in range(8)]
        current = nxt
    return tuple(element)


def rank_mod2(vectors: list[tuple[int, ...]]) -> int:
    return row_reduce_rank([[c & 1 for c in row] for row in vectors], 2, 8)


def peirce_frame(
    table: list[list[list[int]]],
    one: tuple[int, ...],
    idem: tuple[int, ...],
    mod: int,
) -> list[tuple[int, ...]]:
    complement = coeff_combine(one, idem, 1, -1, mod)
    require(coeff_mul(table, idem, idem, mod) == idem, "lifted idempotent")
    require(coeff_mul(table, complement, complement, mod) == complement, "lifted complement")
    require(coeff_mul(table, idem, complement, mod) == (0,) * 8, "peirce orthogonality")
    require(coeff_mul(table, complement, idem, mod) == (0,) * 8, "peirce orthogonality")
    gens = []
    i = 0
    while i < 8:
        basis_vec = tuple(1 if k == i else 0 for k in range(8))
        gens.append(coeff_mul(table, idem, coeff_mul(table, basis_vec, complement, mod), mod))
        i += 1
    picked: list[tuple[int, ...]] = []
    g = 0
    while g < len(gens) and len(picked) < 3:
        if rank_mod2(picked + [gens[g]]) > len(picked):
            picked.append(gens[g])
        g += 1
    require(len(picked) == 3, "peirce rank")
    u1, u2, u3 = picked
    prod = coeff_mul(table, coeff_mul(table, u1, u2, mod), u3, mod)
    pivot = 0
    while pivot < 8 and complement[pivot] % 2 == 0:
        pivot += 1
    require(pivot < 8, "complement even")
    lam = (prod[pivot] * pow(int(complement[pivot]), -1, mod)) % mod
    i = 0
    while i < 8:
        require((lam * complement[i] - prod[i]) % mod == 0, "lambda f")
        i += 1
    u3 = coeff_combine(u3, u3, pow(lam, -1, mod), 0, mod)
    v1 = coeff_mul(table, u2, u3, mod)
    v2 = coeff_mul(table, u3, u1, mod)
    v3 = coeff_mul(table, u1, u2, mod)
    return [idem, complement, u1, u2, u3, v1, v2, v3]


def zorn_basis_element(index: int) -> tuple:
    a = 1 if index == 0 else 0
    b = 1 if index == 1 else 0
    u = tuple(1 if index == 2 + k else 0 for k in range(3))
    v = tuple(1 if index == 5 + k else 0 for k in range(3))
    return (a, b, u, v)


def frame_product_failures(table: list[list[list[int]]], frame: list[tuple[int, ...]], mod: int) -> int:
    failures = 0
    i = 0
    while i < 8:
        j = 0
        while j < 8:
            left = coeff_mul(table, frame[i], frame[j], mod)
            a, b, u, v = zorn_mul(zorn_basis_element(i), zorn_basis_element(j))
            acc = []
            k = 0
            while k < 8:
                value = a * frame[0][k] + b * frame[1][k]
                t = 0
                while t < 3:
                    value += u[t] * frame[2 + t][k] + v[t] * frame[5 + t][k]
                    t += 1
                acc.append(value % mod)
                k += 1
            if tuple(acc) != left:
                failures += 1
            j += 1
        i += 1
    return failures


def two_adic_report(code: set[frozenset[int]], our_rows: list[list[int]], lines: list[str]) -> None:
    rows = hnf_basis()
    i = 0
    while i < 8:
        require(odd_support(tuple(rows[i])) in code, "hnf outside coxeter lattice")
        i += 1
    require(abs(bareiss_det(rows)) == 16, "hnf determinant")
    gram = gram_half(rows)
    require(bareiss_det(gram) == 1, "even unimodular determinant")
    require(all(gram[i][i] == 2 for i in range(8)), "even diagonal")
    claimed = [[4 * gram[i][j] for j in range(8)] for i in range(8)]
    require(bareiss_det(claimed) == 65536, "2 B B^T determinant")
    i = 0
    while i < 8:
        solve_basis(rows, our_rows[i])
        solve_basis(our_rows, rows[i])
        i += 1
    table = structure_constants(rows)
    require(artin_hensel_identity(), "artin polynomial")
    one = tuple(solve_basis(rows, [2, 0, 0, 0, 0, 0, 0, 0]))
    require(coeff_mul(table, one, one) == one, "unit")
    require(octonion_trace(rows, one) == 2 and octonion_norm(rows, one) == 1, "unit trace norm")
    seed = None
    mask = 0
    while mask < 256 and seed is None:
        candidate = tuple((mask >> i) & 1 for i in range(8))
        if coeff_mul(table, candidate, candidate, 2) == candidate:
            if (octonion_trace(rows, candidate) & 1) == 1 and (octonion_norm(rows, candidate) & 1) == 0:
                if candidate != tuple(0 for _ in range(8)):
                    seed = candidate
        mask += 1
    require(seed is not None, "mod-2 idempotent")
    lifted = hensel_lift(table, seed, 32)
    failures = []
    bit = 8
    while bit <= 32:
        mod = 1 << bit
        element = tuple(c % mod for c in lifted)
        require(coeff_mul(table, element, element, mod) == element, "idempotent at 2^k")
        require(octonion_trace(rows, element) % mod == 1, "trace at 2^k")
        require(octonion_norm(rows, element) % mod == 0, "norm at 2^k")
        frame = peirce_frame(table, one, element, mod)
        require(rank_mod2(frame) == 8, "frame mod 2")
        failures.append(frame_product_failures(table, frame, mod))
        bit *= 2
    require(failures == [0, 0, 0], "peirce products")
    witness = published_mod256_frame()
    witness_fail = frame_product_failures(table, list(witness), 256)
    require(witness_fail == 0 and rank_mod2(list(witness)) == 8, "published mod-256 witness")
    zeros = 0
    mask = 0
    while mask < 256:
        candidate = tuple((mask >> i) & 1 for i in range(8))
        if octonion_norm(rows, candidate) % 2 == 0:
            zeros += 1
        mask += 1
    require(zeros == 136, "arf count")
    lines.append("coxeter_hnf_det=16 same_lattice=1")
    lines.append("coxeter_gram=half_B_BT det=1 diag=2 even_unimodular=1")
    lines.append("coxeter_gram_2BBT_det=65536")
    lines.append("artin_hensel_identity=1 valuation_doubles=1")
    lines.append("hensel_moduli=256,65536,4294967296 trace=1 norm=0 idempotent=1")
    lines.append("peirce_product_failures=0,0,0")
    lines.append("published_mod256_witness_failures=0 phi_rank_mod2=8")
    lines.append("mod2_norm0=136 of_256 arf=0")


def e8_matrix(basis_rows: list[list[int]], coeffs: list[list[list[int]]]) -> list[list[tuple[int, ...]]]:
    rows = []
    for row_c in coeffs:
        row = []
        for coef in row_c:
            acc = [0] * 8
            k = 0
            while k < 8:
                i = 0
                while i < 8:
                    acc[i] += coef[k] * basis_rows[k][i]
                    i += 1
                k += 1
            row.append(tuple(acc))
        rows.append(row)
    return rows


def doubled_product(a: list[list[tuple[int, ...]]], b: list[list[tuple[int, ...]]]) -> list[list[tuple[int, ...]]]:
    n = len(a)
    kdim = len(b)
    m = len(b[0])
    out = []
    i = 0
    while i < n:
        row = []
        j = 0
        while j < m:
            acc = [0] * 8
            t = 0
            while t < kdim:
                prod = omul(a[i][t], b[t][j])
                require(all(c % 2 == 0 for c in prod), "E8 matmul not even")
                c = 0
                while c < 8:
                    acc[c] += prod[c] // 2
                    c += 1
                t += 1
            row.append(tuple(acc))
            j += 1
        out.append(row)
        i += 1
    return out


def main() -> None:
    lines: list[str] = []
    primes = sieve(251)
    odd = [p for p in primes if p != 2]
    require(len(odd) == 53, "odd prime count")
    pool = 1
    for p in odd:
        pool *= p
    lines.append("odd_primes=53 le=251")
    lines.append("pool_bit_length=%d" % pool.bit_length())
    lines.append("pool_log2=%s" % log2_round(pool, 2))
    lines.append("inert_odd_primes=0 split=53/53")

    # Phi on every odd prime
    st_pairs = []
    det_fail = 0
    homo_fail = 0
    inv_fail = 0
    norm_fail = 0
    p3_mat = ""
    p5_mat = ""
    for p in odd:
        s, t = find_st(p)
        st_pairs.append((p, s, t))
        matrix = phi_matrix(s, t, p)
        if det_mod(matrix, p) == 0:
            det_fail += 1
        if p == 3:
            p3_mat = mat_fmt(matrix)
        if p == 5:
            p5_mat = mat_fmt(matrix)
        i = 0
        while i < 8:
            j = 0
            ei = basis(i)
            while j < 8:
                ej = basis(j)
                prod = omul(ei, ej)
                left = phi_apply(prod, s, t, p)
                right = zorn_mod(phi_apply(ei, s, t, p), phi_apply(ej, s, t, p), p)
                if left != right:
                    homo_fail += 1
                j += 1
            back = phi_inverse(phi_apply(ei, s, t, p), s, t, p)
            if back != ei:
                inv_fail += 1
            i += 1
        n = 0
        state = p * 17 + 3
        while n < 8:
            state, raw = lcg_next(state)
            x = tuple((raw >> (4 * c)) % p for c in range(8))
            y_state, raw2 = lcg_next(state)
            state = y_state
            y = tuple((raw2 >> (3 * c)) % p for c in range(8))
            prod = omul(x, y)
            if phi_apply(prod, s, t, p) != zorn_mod(phi_apply(x, s, t, p), phi_apply(y, s, t, p), p):
                homo_fail += 1
            if phi_inverse(phi_apply(x, s, t, p), s, t, p) != mod_oct(x, p):
                inv_fail += 1
            if zorn_norm(phi_apply(x, s, t, p)) % p != onorm(x) % p:
                norm_fail += 1
            n += 1
    require(det_fail == 0 and homo_fail == 0 and inv_fail == 0 and norm_fail == 0, "phi parity")
    lines.append("phi_basis_and_random_failures=0 det_failures=0 inverse_failures=0 norm_failures=0")
    lines.append("phi_formula=rows a,b,u1,u2,u3,v1,v2,v3 columns 1,e1,e2,e3,e4,e5,e6,e7")
    lines.append("phi_row_a=1,0,0,0,s,-t,0,0")
    lines.append("phi_row_b=1,0,0,0,-s,t,0,0")
    lines.append("phi_row_u1=0,0,1,0,0,0,-s,t")
    lines.append("phi_row_u2=0,1,0,0,-t,-s,0,0")
    lines.append("phi_row_u3=0,0,0,1,0,0,-t,-s")
    lines.append("phi_row_v1=0,0,-1,0,0,0,-s,t")
    lines.append("phi_row_v2=0,-1,0,0,-t,-s,0,0")
    lines.append("phi_row_v3=0,0,0,-1,0,0,-t,-s")
    lines.append("phi_condition=s^2+t^2=-1")
    lines.append("phi_p3=" + p3_mat)
    lines.append("phi_p5=" + p5_mat)
    lines.append("st_pairs=" + ";".join("%d:%d,%d" % (p, s, t) for p, s, t in st_pairs))

    # p=2 singular attempt of the same formula
    s2, t2 = 1, 0
    require((s2 * s2 + t2 * t2) % 2 == 1, "p=2 norm witness")
    # The odd-prime formula needs inv(2) and is rebuilt directly in F_2, not by reducing a mod-3 matrix.
    m2 = [[0] * 8 for _ in range(8)]
    i = 0
    while i < 8:
        e = basis(i)
        x0, x1, x2, x3, x4, x5, x6, x7 = e
        s, t = 1, 0
        coords = [
            (x0 + s * x4 - t * x5) & 1,
            (x0 - s * x4 + t * x5) & 1,
            (x2 - s * x6 + t * x7) & 1,
            (x1 - t * x4 - s * x5) & 1,
            (x3 - t * x6 - s * x7) & 1,
            (-x2 - s * x6 + t * x7) & 1,
            (-x1 - t * x4 - s * x5) & 1,
            (-x3 - t * x6 - s * x7) & 1,
        ]
        r = 0
        while r < 8:
            m2[r][i] = coords[r]
            r += 1
        i += 1
    rank2 = row_reduce_rank(m2, 2, 8)
    lines.append("phi_mod2_rank=%d singular=%s" % (rank2, "yes" if rank2 < 8 else "no"))

    lines_fano = fano_lines()
    require(len(lines_fano) == 7, "fano count")
    base_blocks = kirmse_blocks(lines_fano)
    k_code = code_from_blocks(base_blocks)
    k_units = units_for(k_code)
    k_bad = closure_bad(k_code, k_units)
    lines.append("kirmse_units=%d kirmse_bad_products=%d" % (len(k_units), k_bad))
    require(k_bad > 0, "kirmse should fail closure")
    order_bads = []
    cox_code = None
    cox_units = None
    for k in range(1, 8):
        blocks = [swap_block(b, 0, k) for b in base_blocks]
        code = code_from_blocks(blocks)
        units = units_for(code)
        bad = closure_bad(code, units)
        order_bads.append(bad)
        norms_ok = all(sum(c * c for c in u) == 4 for u in units)
        require(len(units) == 240 and norms_ok, "unit shell")
        if k == 1:
            cox_code = code
            cox_units = units
    require(all(b == 0 for b in order_bads), "coxeter closure")
    require(cox_code is not None and cox_units is not None, "coxeter code")
    lines.append("coxeter_orders=7 closure_bad=0,0,0,0,0,0,0 units=240 norm=1")
    lines.append("index_Ostd=16 because_code_order=16")
    lines.append("scaling=2*O_E8 subset O_std subset O_E8")

    basis_rows = systematic_basis(cox_code)
    require(abs(bareiss_det(basis_rows)) == 16, "coxeter discriminant of doubled lattice")
    lines.append("doubled_lattice_det=%d" % bareiss_det(basis_rows))
    table = structure_constants(basis_rows)
    max_sc = max(abs(table[i][j][k]) for i in range(8) for j in range(8) for k in range(8))
    lines.append("structure_constant_max_abs=%d" % max_sc)

    def mul_c(x, y):
        return mul_f2(table, x, y)

    cox_counts = algebra_counts(mul_c)

    def mul_g(x, y):
        return tuple(c & 1 for c in omul(x, y))

    grav_counts = algebra_counts(mul_g)

    def mul_z(x, y):
        a, b = x[0], x[1]
        u = x[2:5]
        v = x[5:8]
        c, d = y[0], y[1]
        uu = y[2:5]
        vv = y[5:8]

        def dot(p, q):
            return (p[0] & q[0]) ^ (p[1] & q[1]) ^ (p[2] & q[2])

        def crs(p, q):
            return (
                (p[1] & q[2]) ^ (p[2] & q[1]),
                (p[2] & q[0]) ^ (p[0] & q[2]),
                (p[0] & q[1]) ^ (p[1] & q[0]),
            )

        cu = crs(u, uu)
        cv = crs(v, vv)
        uo = tuple((a & uu[i]) ^ (d & u[i]) ^ cv[i] for i in range(3))
        vo = tuple((c & v[i]) ^ (b & vv[i]) ^ cu[i] for i in range(3))
        return ((a & c) ^ dot(u, vv), dot(v, uu) ^ (b & d)) + uo + vo

    zorn_counts = algebra_counts(mul_z)
    lines.append(
        "mod2_coxeter noncomm=%d nil=%d idem=%d nongen=%d min_ideal=%d"
        % (
            cox_counts["noncomm_pairs"],
            cox_counts["nil_square"],
            cox_counts["idempotents"],
            cox_counts["nongenerating"],
            cox_counts["min_ideal"],
        )
    )
    lines.append(
        "mod2_graves noncomm=%d nil=%d idem=%d nongen=%d min_ideal=%d"
        % (
            grav_counts["noncomm_pairs"],
            grav_counts["nil_square"],
            grav_counts["idempotents"],
            grav_counts["nongenerating"],
            grav_counts["min_ideal"],
        )
    )
    lines.append(
        "mod2_zorn noncomm=%d nil=%d idem=%d nongen=%d min_ideal=%d"
        % (
            zorn_counts["noncomm_pairs"],
            zorn_counts["nil_square"],
            zorn_counts["idempotents"],
            zorn_counts["nongenerating"],
            zorn_counts["min_ideal"],
        )
    )

    # norm multiplicativity and polar rank
    nf = 0
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        nx = norm_mod2_coxeter(basis_rows, x)
        other = 0
        while other < 256:
            y = tuple((other >> i) & 1 for i in range(8))
            z = mul_c(x, y)
            if norm_mod2_coxeter(basis_rows, z) != (nx & norm_mod2_coxeter(basis_rows, y)):
                nf += 1
            other += 1
        mask += 1
    require(nf == 0, "coxeter mod2 norm")
    cox_polar = polar_rank(lambda v: norm_mod2_coxeter(basis_rows, v))

    def ngrav(v: tuple[int, ...]) -> int:
        return sum(v) & 1

    gf = 0
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        other = 0
        while other < 256:
            y = tuple((other >> i) & 1 for i in range(8))
            if ngrav(mul_g(x, y)) != (ngrav(x) & ngrav(y)):
                gf += 1
            other += 1
        mask += 1
    grav_polar = polar_rank(ngrav)
    lines.append("mod2_coxeter_norm_failures=%d polar_rank=%d" % (nf, cox_polar))
    lines.append("mod2_graves_norm_failures=%d polar_rank=%d" % (gf, grav_polar))
    # left alternative on all of F2^8 x F2^8 is heavy but 256*256 is fine
    alt_fail = 0
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        xx = mul_c(x, x)
        other = 0
        while other < 256:
            y = tuple((other >> i) & 1 for i in range(8))
            if mul_c(x, mul_c(x, y)) != mul_c(xx, y):
                alt_fail += 1
            other += 1
        mask += 1
    require(alt_fail == 0, "coxeter mod2 alternative")
    lines.append("mod2_coxeter_left_alternative_failures=%d" % alt_fail)

    phi2 = build_f2_isomorphism(table)
    # full check: Phi(x*y) = Zorn(Phi x, Phi y) for every pair in F2^8
    # Phi is backward: Coxeter coords -> Zorn coords
    iso_fail = 0
    mask = 0
    while mask < 256:
        x = tuple((mask >> i) & 1 for i in range(8))
        other = 0
        while other < 256:
            y = tuple((other >> i) & 1 for i in range(8))
            left = apply_mat(phi2, mul_c(x, y))
            # zorn product of images; reuse mul_z which expects Zorn packing
            right = mul_z(apply_mat(phi2, x), apply_mat(phi2, y))
            if left != right:
                iso_fail += 1
            other += 1
        mask += 1
    require(iso_fail == 0, "explicit F2 isomorphism")
    phi2_rank = row_reduce_rank(phi2, 2, 8)
    require(phi2_rank == 8, "phi2 rank")
    lines.append("mod2_explicit_iso_failures=%d phi2_rank=%d" % (iso_fail, phi2_rank))
    lines.append("phi2=" + mat_fmt(phi2))
    lines.append(
        "p2_verdict=coxeter_split_simple_nondegenerate_alternative graves_commutative_polar_degenerate_not_semisimple"
    )

    check_composition_and_moufang(lines)

    # GEMM schedule self-check against oracle, all odd primes, N=2 random mod p
    sched_fail = 0
    count_bad = 0
    for p, s, t in st_pairs:
        state = 1000 + p
        a_mat, state = random_oct_matrix(2, 2, p, state)
        b_mat, state = random_oct_matrix(2, 2, p, state)
        oracle = omat_mul(a_mat, b_mat)
        counter = [0]
        got = oct_from_components(
            zorn_gemm_schedule(components_from_oct(a_mat, s, t, p), components_from_oct(b_mat, s, t, p), p, counter),
            s,
            t,
            p,
        )
        if counter[0] != 32:
            count_bad += 1
        if not entries_match_mod(oracle, got, p):
            sched_fail += 1
        fused_counter = [0]
        fused = oct_from_components(
            zorn_fused8(components_from_oct(a_mat, s, t, p), components_from_oct(b_mat, s, t, p), p, fused_counter),
            s,
            t,
            p,
        )
        if fused_counter[0] != 8 or not entries_match_mod(oracle, fused, p):
            sched_fail += 1
    require(sched_fail == 0 and count_bad == 0, "schedule parity")
    lines.append("zorn_gemm_per_nxn=32 naive_gemm=64 collapse=2.0 schedule_failures=0")
    lines.append("gemm_breakdown=scalar_2+dot_6+scalar_vector_12+cross_12")
    lines.append("cross_product_monomial_gemms=6 each=u_cross_and_v_cross")
    lines.append("cross_rank_claim=upper_6 no_certified_length_5_formula arithmetic_stays_32")
    lines.append("fused_kernels=8 inner_width=4K arithmetic_mkn=32")
    safe_s8 = (2**31 - 1) // (4 * 127 * 127)
    safe_s8_mod256 = (2**31 - 1) // (4 * 128 * 128)
    require(safe_s8_mod256 == 32767 and 4 * (safe_s8_mod256 + 1) * 128**2 > 2**31 - 1, "mod-256 signed bound")
    safe_u8 = (2**32 - 1) // (4 * 255 * 255)
    lines.append("kmax_s8_abs127_fused4k=%d" % safe_s8)
    lines.append("kmax_s8_abs128_mod256_fused4k=%d" % safe_s8_mod256)
    lines.append("kmax_u8_fused4k=%d" % safe_u8)
    lines.append("kmax_34359_times_4_times_127_squared=%d int32_max=%d" % (34359 * 4 * 127 * 127, 2**31 - 1))
    lines.append("strassen_2x2=not_applicable scalar_block_is_not_a_dense_2x2_product")

    # CRT widths
    widths = (64, 128, 180, 256)
    crt_fail = 0
    channel_desc = []
    for bits in widths:
        channel = largest_channel(odd, bits)
        modulus = 1
        for p in channel:
            modulus *= p
        # bound so 8 * N * M^2 < modulus/2 with N=2
        # 16 * M^2 < modulus/2 => M^2 < modulus/32
        m_bits = max(1, (modulus.bit_length() - 6) // 2)
        bound = 1 << min(m_bits, 40) if bits <= 128 else 1 << min(m_bits, 80)
        # keep the test inside the modulus even if we cap bound
        state = 50_000 + bits
        a_mat, state = random_oct_matrix(2, 2, bound, state)
        b_mat, state = random_oct_matrix(2, 2, bound, state)
        oracle = omat_mul(a_mat, b_mat)
        # safety: oracle must fit
        limit = modulus // 2
        fits = True
        for row in oracle:
            for entry in row:
                if any(abs(c) >= limit for c in entry):
                    fits = False
        require(fits, "crt bound at %d" % bits)
        residues = []
        for p in channel:
            s, t = find_st(p)
            counter = [0]
            got = oct_from_components(
                zorn_gemm_schedule(
                    components_from_oct(a_mat, s, t, p),
                    components_from_oct(b_mat, s, t, p),
                    p,
                    counter,
                ),
                s,
                t,
                p,
            )
            require(counter[0] == 32, "crt schedule count")
            residues.append(got)
        rebuilt = reconstruct_matrix(residues, channel)
        if rebuilt != oracle:
            crt_fail += 1
        channel_desc.append("%d:%d:%s" % (bits, len(channel), log2_round(modulus, 2)))
    require(crt_fail == 0, "crt mismatch")
    lines.append("crt_channels=" + ";".join(channel_desc))
    lines.append("crt_matrix_failures=0 N=2 widths=64,128,180,256")

    # Coxeter matrix product, small lattice coeffs, reconstructed on the 180-bit channel
    channel = largest_channel(odd, 180)
    coeff_a = [
        [[1, 0, 0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0, 0, 0]],
        [[0, 0, 1, 0, 0, 1, 0, 0], [1, 1, 0, 0, 0, 0, 1, 0]],
    ]
    coeff_b = [
        [[0, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 0, 0, 0]],
        [[0, 1, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 1]],
    ]
    a_doubled = e8_matrix(basis_rows, coeff_a)
    b_doubled = e8_matrix(basis_rows, coeff_b)
    oracle_d = doubled_product(a_doubled, b_doubled)
    residues = []
    for p in channel:
        s, t = find_st(p)
        inv2 = pow(2, p - 2, p)

        def to_oct(mat: list[list[tuple[int, ...]]]) -> list[list[tuple[int, ...]]]:
            return [[tuple((c * inv2) % p for c in entry) for entry in row] for row in mat]

        counter = [0]
        got = oct_from_components(
            zorn_gemm_schedule(
                components_from_oct(to_oct(a_doubled), s, t, p),
                components_from_oct(to_oct(b_doubled), s, t, p),
                p,
                counter,
            ),
            s,
            t,
            p,
        )
        doubled_mod = [[tuple((2 * c) % p for c in entry) for entry in row] for row in got]
        residues.append(doubled_mod)
    rebuilt = reconstruct_matrix(residues, channel)
    require(rebuilt == oracle_d, "E8 crt")
    lines.append("coxeter_matrix_crt_failures=0 N=2 channel_bits=180")

    two_adic_report(cox_code, basis_rows, lines)
    derivation_report(odd, lines)
    lines.append("left_right_layer=32_N2_scalar_mults_when_one_side_is_a_vector")
    lines.append("gpu=unavailable torch_absent benchmark=not_run")
    lines.append("bare_asserts=0")

    body = "\n".join(lines) + "\n"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    sys.stdout.write(body)
    sys.stdout.write("sha256=" + digest + "\n")


if __name__ == "__main__":
    main()
