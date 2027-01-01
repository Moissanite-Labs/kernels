#!/usr/bin/env python3
"""Exact CPU Clifford and split-octonion arithmetic reference.

Zero third-party dependencies. Integer arithmetic is the reference oracle.
Matrix images use entries in {0, +1, -1}. Power-of-two reduction is a bitmask.

Cl(0,6) packs into 8 by 8 integer matrices. The Frobenius gram matrix of the
monomial basis is 8 times the identity, so the basis-change determinant is
8^32 = 2^96. That is a unit modulo every odd prime, and unpack divides by 8.

Cl(3,1) packs into 4 by 4 integer matrices. The gram matrix is 4 times the
identity, so the determinant is 4^8 = 2^16. No square root of -1 is used.
Unpack divides by 4. Both maps are ring homomorphisms over Z.

Zorn elements are 8-tuples (a, u1, u2, u3, v1, v2, v3, b), the vector matrix
[[a, u], [v, b]]. The norm is N = a*b - u·v.
"""

from __future__ import annotations


class ExactError(RuntimeError):
    """Contract failure in an exact identity or an input shape."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise ExactError(message)


def gcd(a: int, b: int) -> int:
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x, y = egcd(b, a % b)
    return g, y, x - (a // b) * y


# ---------------------------------------------------------------------------
# Pauli generators and Clifford monomials.
# ---------------------------------------------------------------------------

I2 = ((1, 0), (0, 1))
X2 = ((0, 1), (1, 0))
Z2 = ((1, 0), (0, -1))
J2 = ((0, -1), (1, 0))
_PAULI = {"I": I2, "X": X2, "Z": Z2, "J": J2}

# Six anticommuting elements of M_8(Z), each squaring to -I.
CL06_LABELS = ("IIJ", "IJX", "XJZ", "ZJZ", "JIZ", "JXX")
# Three squares +I and one square -I, pairwise anticommuting, entries in {0, ±1}.
CL31_LABELS = ("IX", "IZ", "JJ", "XJ")
CL31_SQUARES = (1, 1, 1, -1)


def kron(a, b):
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


def matmul(a, b):
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik == 0:
                continue
            bk = b[k]
            row = out[i]
            for j in range(n):
                row[j] += aik * bk[j]
    return out


def mat_add(a, b):
    n = len(a)
    return [[a[i][j] + b[i][j] for j in range(n)] for i in range(n)]


def mat_scale(a, s: int):
    n = len(a)
    return [[s * a[i][j] for j in range(n)] for i in range(n)]


def eye(n: int, scale: int = 1):
    return [[scale if i == j else 0 for j in range(n)] for i in range(n)]


def label_matrix(label: str):
    acc = _PAULI[label[0]]
    for ch in label[1:]:
        acc = kron(acc, _PAULI[ch])
    return acc


def monomial_basis(generators):
    """basis[mask] = product of generators in increasing index order."""
    n = len(generators)
    rank = 1 << n
    dim = len(generators[0])
    basis = [None] * rank
    basis[0] = eye(dim)
    for mask in range(1, rank):
        bit = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << bit)
        basis[mask] = matmul(generators[bit], basis[rest])
    return basis


def frobenius(a, b) -> int:
    total = 0
    n = len(a)
    for i in range(n):
        for j in range(n):
            total += a[i][j] * b[i][j]
    return total


def gram_scale(basis) -> tuple[int, int]:
    """Return (common self-dot, off-diagonal nonzero count)."""
    norms = set()
    off = 0
    rank = len(basis)
    for i in range(rank):
        for j in range(i, rank):
            dot = frobenius(basis[i], basis[j])
            if i == j:
                norms.add(dot)
            elif dot != 0:
                off += 1
    require(len(norms) == 1 and off == 0, "monomial basis is not Frobenius-orthogonal")
    return norms.pop(), off


class CliffordLaw:
    """Geometric product from generator squares. The basis order matches monomial_basis."""

    def __init__(self, squares: tuple[int, ...]) -> None:
        self.squares = squares
        self.n = len(squares)
        self.rank = 1 << self.n
        self.table = self._build_table()

    def _reduce(self, gens: list[int]) -> tuple[int, int]:
        sign = 1
        changed = True
        while changed:
            changed = False
            j = 0
            while j < len(gens) - 1:
                if gens[j] == gens[j + 1]:
                    sign *= self.squares[gens[j]]
                    del gens[j : j + 2]
                    changed = True
                elif gens[j] > gens[j + 1]:
                    gens[j], gens[j + 1] = gens[j + 1], gens[j]
                    sign = -sign
                    changed = True
                    j += 1
                else:
                    j += 1
        mask = 0
        for g in gens:
            mask |= 1 << g
        return sign, mask

    def _build_table(self):
        table = []
        for left in range(self.rank):
            row = []
            left_gens = [i for i in range(self.n) if (left >> i) & 1]
            for right in range(self.rank):
                gens = left_gens + [i for i in range(self.n) if (right >> i) & 1]
                row.append(self._reduce(gens))
            table.append(tuple(row))
        return tuple(table)

    def mul(self, a, b):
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


def pack(coefs, basis):
    dim = len(basis[0])
    out = [[0] * dim for _ in range(dim)]
    for k, coef in enumerate(coefs):
        if coef == 0:
            continue
        mat = basis[k]
        for i in range(dim):
            row_m = mat[i]
            row_o = out[i]
            for j in range(dim):
                vij = row_m[j]
                if vij:
                    row_o[j] += coef * vij
    return out


def unpack(matrix, basis, scale: int):
    coefs = []
    for mat in basis:
        dot = frobenius(matrix, mat)
        if dot % scale != 0:
            raise ExactError("matrix is outside the Clifford image lattice")
        coefs.append(dot // scale)
    return tuple(coefs)


def unpack_mod(matrix, basis, scale: int, prime: int):
    inv = pow(scale, prime - 2, prime)
    coefs = []
    for mat in basis:
        dot = frobenius(matrix, mat) % prime
        coefs.append((dot * inv) % prime)
    return tuple(coefs)


def mod_matrix(matrix, prime: int):
    return [[entry % prime for entry in row] for row in matrix]


def generator_relations(generators, squares) -> int:
    """Return the number of failed square or anticommutator checks over Z."""
    bad = 0
    dim = len(generators[0])
    for i, gen in enumerate(generators):
        if matmul(gen, gen) != eye(dim, squares[i]):
            bad += 1
        for j in range(i + 1, len(generators)):
            ab = matmul(gen, generators[j])
            ba = matmul(generators[j], gen)
            if ab != mat_scale(ba, -1):
                bad += 1
    return bad


CL06_GENERATORS = [label_matrix(label) for label in CL06_LABELS]
CL31_GENERATORS = [label_matrix(label) for label in CL31_LABELS]
CL06_BASIS = monomial_basis(CL06_GENERATORS)
CL31_BASIS = monomial_basis(CL31_GENERATORS)
CL06_GRAM, CL06_GRAM_OFF = gram_scale(CL06_BASIS)
CL31_GRAM, CL31_GRAM_OFF = gram_scale(CL31_BASIS)
CL06_LAW = CliffordLaw((-1, -1, -1, -1, -1, -1))
CL31_LAW = CliffordLaw(CL31_SQUARES)

# |det| = gram_scale ^ (rank / 2), because det(C^T C) = gram_scale ^ rank.
CL06_DET_TWO = (CL06_GRAM.bit_length() - 1) * (len(CL06_BASIS) // 2)
CL31_DET_TWO = (CL31_GRAM.bit_length() - 1) * (len(CL31_BASIS) // 2)


def cl06_mul(a, b):
    return CL06_LAW.mul(a, b)


def cl31_mul(a, b):
    return CL31_LAW.mul(a, b)


def cl06_pack(coefs):
    require(len(coefs) == 64, "Cl(0,6) rank is 64")
    return pack(coefs, CL06_BASIS)


def cl31_pack(coefs):
    require(len(coefs) == 16, "Cl(3,1) rank is 16")
    return pack(coefs, CL31_BASIS)


def cl06_unpack(matrix):
    return unpack(matrix, CL06_BASIS, CL06_GRAM)


def cl31_unpack(matrix):
    return unpack(matrix, CL31_BASIS, CL31_GRAM)


def cl06_mul_matrix(a, b):
    return cl06_unpack(matmul(cl06_pack(a), cl06_pack(b)))


def cl31_mul_matrix(a, b):
    return cl31_unpack(matmul(cl31_pack(a), cl31_pack(b)))


def basis_product_discrepancies(law: CliffordLaw, basis, scale: int) -> int:
    bad = 0
    rank = law.rank
    for i in range(rank):
        row = law.table[i]
        left = basis[i]
        for j in range(rank):
            sign, k = row[j]
            got = matmul(left, basis[j])
            expect = mat_scale(basis[k], sign)
            if got != expect:
                bad += 1
            else:
                dot = frobenius(got, basis[k])
                if dot != sign * scale:
                    bad += 1
    return bad


def round_trip_basis(basis, scale: int) -> int:
    bad = 0
    for i, mat in enumerate(basis):
        coefs = unpack(mat, basis, scale)
        for j, coef in enumerate(coefs):
            want = 1 if j == i else 0
            if coef != want:
                bad += 1
    return bad


# ---------------------------------------------------------------------------
# Zorn split octonions.
# ---------------------------------------------------------------------------

def dot3(u, v) -> int:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def zorn_mul(x, y):
    """Split-octonion product. All structure constants are in {0, +1, -1}."""
    a = x[0]
    u = (x[1], x[2], x[3])
    v = (x[4], x[5], x[6])
    b = x[7]
    c = y[0]
    w = (y[1], y[2], y[3])
    z = (y[4], y[5], y[6])
    d = y[7]
    vx = cross(v, z)
    ux = cross(u, w)
    out_u = (
        a * w[0] + d * u[0] - vx[0],
        a * w[1] + d * u[1] - vx[1],
        a * w[2] + d * u[2] - vx[2],
    )
    out_v = (
        c * v[0] + b * z[0] + ux[0],
        c * v[1] + b * z[1] + ux[1],
        c * v[2] + b * z[2] + ux[2],
    )
    return (
        a * c + dot3(u, z),
        out_u[0],
        out_u[1],
        out_u[2],
        out_v[0],
        out_v[1],
        out_v[2],
        b * d + dot3(v, w),
    )


def _dot4(left, right) -> int:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]


def zorn_eight_dots(x, y):
    """One Zorn product as eight dots of length 4.

    The eight dots use 32 multiplies. A batch of K products stretches each
    dot to length 4K. Reduction modulo 256 is still a bitmask on the sum.
    """
    a, u1, u2, u3, v1, v2, v3, b = x
    c, w1, w2, w3, z1, z2, z3, d = y
    return (
        _dot4((a, u1, u2, u3), (c, z1, z2, z3)),
        _dot4((a, u1, v2, v3), (w1, d, -z3, z2)),
        _dot4((a, u2, v3, v1), (w2, d, -z1, z3)),
        _dot4((a, u3, v1, v2), (w3, d, -z2, z1)),
        _dot4((v1, b, u2, u3), (c, z1, w3, -w2)),
        _dot4((v2, b, u3, u1), (c, z2, w1, -w3)),
        _dot4((v3, b, u1, u2), (c, z3, w2, -w1)),
        _dot4((v1, v2, v3, b), (w1, w2, w3, d)),
    )


def zorn_eight_dot_basis_mismatches() -> int:
    bad = 0
    for i in range(8):
        for j in range(8):
            left = zorn_basis(i)
            right = zorn_basis(j)
            if zorn_eight_dots(left, right) != zorn_mul(left, right):
                bad += 1
    return bad


def zorn_add(x, y):
    return tuple(x[i] + y[i] for i in range(8))


def zorn_sub(x, y):
    return tuple(x[i] - y[i] for i in range(8))


def zorn_scale(k: int, x):
    return tuple(k * x[i] for i in range(8))


def zorn_norm(x) -> int:
    return x[0] * x[7] - (x[1] * x[4] + x[2] * x[5] + x[3] * x[6])


def zorn_basis(i: int):
    return tuple(1 if k == i else 0 for k in range(8))


def _build_cayley():
    rows = []
    for i in range(8):
        left = zorn_basis(i)
        row = []
        for j in range(8):
            row.append(zorn_mul(left, zorn_basis(j)))
        rows.append(tuple(row))
    return tuple(rows)


ZORN_CAYLEY = _build_cayley()


def zorn_structure_terms() -> int:
    total = 0
    for i in range(8):
        for j in range(8):
            total += sum(1 for coef in ZORN_CAYLEY[i][j] if coef)
    return total


def zorn_mul_cayley(x, y):
    """Naive 8 by 8 structure-constant multiply."""
    out = [0] * 8
    for i in range(8):
        xi = x[i]
        if xi == 0:
            continue
        row = ZORN_CAYLEY[i]
        for j in range(8):
            yj = y[j]
            if yj == 0:
                continue
            coef = xi * yj
            prod = row[j]
            for k in range(8):
                pk = prod[k]
                if pk:
                    out[k] += coef * pk
    return tuple(out)


def zorn_cayley_basis_discrepancies() -> int:
    bad = 0
    for i in range(8):
        for j in range(8):
            if ZORN_CAYLEY[i][j] != zorn_mul_cayley(zorn_basis(i), zorn_basis(j)):
                bad += 1
            if ZORN_CAYLEY[i][j] != zorn_mul(zorn_basis(i), zorn_basis(j)):
                bad += 1
    return bad


def reduce_coord(value: int, modulus: int) -> int:
    """Power-of-two moduli use a bitmask. Other moduli use remainder."""
    if modulus > 0 and (modulus & (modulus - 1)) == 0:
        return value & (modulus - 1)
    return value % modulus


def zorn_wrap(x, modulus: int):
    return tuple(reduce_coord(c, modulus) for c in x)


def zorn_mul_mod(x, y, modulus: int):
    return zorn_wrap(zorn_mul(x, y), modulus)


ZORN_ONE = (1, 0, 0, 0, 0, 0, 0, 1)
ZORN_E1 = (1, 0, 0, 0, 0, 0, 0, 0)
ZORN_E2 = (0, 0, 0, 0, 0, 0, 0, 1)


def pow2_mask_matches_remainder(samples: int = 64) -> int:
    """(-1) & 0xFF equals (-1) % 256. Count mismatches on an LCG sample."""
    state = 1
    bad = 0
    for _ in range(samples):
        state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
        value = state - (1 << 63)
        if (value & 0xFF) != (value % 256):
            bad += 1
        if (value & 0xFFFF) != (value % 65536):
            bad += 1
    return bad


# ---------------------------------------------------------------------------
# Polynomial identities for the Zorn product (proofs over Z).
# ---------------------------------------------------------------------------

def _poly_add(p, q):
    out = dict(p)
    for key, val in q.items():
        acc = out.get(key, 0) + val
        if acc:
            out[key] = acc
        else:
            out.pop(key, None)
    return out


def _poly_sub(p, q):
    return _poly_add(p, {key: -val for key, val in q.items()})


def _poly_scale(n: int, p):
    if n == 0 or not p:
        return {}
    return {key: n * val for key, val in p.items()}


def _poly_mul(p, q):
    out = {}
    for k1, v1 in p.items():
        for k2, v2 in q.items():
            key = tuple(k1[i] + k2[i] for i in range(len(k1)))
            acc = out.get(key, 0) + v1 * v2
            if acc:
                out[key] = acc
            else:
                out.pop(key, None)
    return out


def _const(nvars: int, n: int):
    if n == 0:
        return {}
    return {tuple(0 for _ in range(nvars)): n}


def _var(nvars: int, index: int):
    key = [0] * nvars
    key[index] = 1
    return {tuple(key): 1}


def _dot_poly(u, v):
    acc = {}
    for i in range(3):
        acc = _poly_add(acc, _poly_mul(u[i], v[i]))
    return acc


def _cross_poly(u, v):
    return (
        _poly_sub(_poly_mul(u[1], v[2]), _poly_mul(u[2], v[1])),
        _poly_sub(_poly_mul(u[2], v[0]), _poly_mul(u[0], v[2])),
        _poly_sub(_poly_mul(u[0], v[1]), _poly_mul(u[1], v[0])),
    )


def _zorn_mul_poly(x, y):
    a, u, v, b = x[0], x[1:4], x[4:7], x[7]
    c, w, z, d = y[0], y[1:4], y[4:7], y[7]
    vx = _cross_poly(v, z)
    ux = _cross_poly(u, w)
    out_a = _poly_add(_poly_mul(a, c), _dot_poly(u, z))
    out_b = _poly_add(_poly_mul(b, d), _dot_poly(v, w))
    out_u = tuple(
        _poly_sub(_poly_add(_poly_mul(a, w[i]), _poly_mul(d, u[i])), vx[i]) for i in range(3)
    )
    out_v = tuple(
        _poly_add(_poly_add(_poly_mul(c, v[i]), _poly_mul(b, z[i])), ux[i]) for i in range(3)
    )
    return (out_a, out_u[0], out_u[1], out_u[2], out_v[0], out_v[1], out_v[2], out_b)


def _norm_poly(x):
    return _poly_sub(_poly_mul(x[0], x[7]), _dot_poly(x[1:4], x[4:7]))


def _zero_poly(components) -> int:
    return sum(len(comp) for comp in components)


def prove_zorn_norm_identity() -> int:
    """N(xy) - N(x)N(y) as a polynomial in 16 coordinates. Returns nonzero term count."""
    x = [_var(16, i) for i in range(8)]
    y = [_var(16, 8 + i) for i in range(8)]
    prod = _zorn_mul_poly(x, y)
    diff = _poly_sub(_norm_poly(prod), _poly_mul(_norm_poly(x), _norm_poly(y)))
    return len(diff)


def prove_zorn_alternative() -> tuple[int, int]:
    """Return nonzero term counts of x(xy)-(x^2)y and (yx)x - y(x^2)."""
    x = [_var(16, i) for i in range(8)]
    y = [_var(16, 8 + i) for i in range(8)]
    xx = _zorn_mul_poly(x, x)
    xy = _zorn_mul_poly(x, y)
    yx = _zorn_mul_poly(y, x)
    left = _zero_poly(
        _poly_sub_oct(_zorn_mul_poly(x, xy), _zorn_mul_poly(xx, y))
    )
    right = _zero_poly(
        _poly_sub_oct(_zorn_mul_poly(yx, x), _zorn_mul_poly(y, xx))
    )
    return left, right


def _poly_sub_oct(x, y):
    return tuple(_poly_sub(x[i], y[i]) for i in range(8))


def associator(x, y, z):
    return zorn_sub(zorn_mul(zorn_mul(x, y), z), zorn_mul(x, zorn_mul(y, z)))


def associator_witness():
    """A concrete nonzero associator on basis elements. Split octonions are not associative."""
    x, y, z = zorn_basis(1), zorn_basis(2), zorn_basis(4)
    gap = associator(x, y, z)
    return gap


# ---------------------------------------------------------------------------
# Artin-Hensel lift. Powers of one element associate, so the scalar polynomial
# applies inside the algebra.
# ---------------------------------------------------------------------------

def _poly1_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def _poly1_sub(p, q):
    n = max(len(p), len(q))
    out = [0] * n
    for i in range(n):
        aval = p[i] if i < len(p) else 0
        bval = q[i] if i < len(q) else 0
        out[i] = aval - bval
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def hensel_polynomial_terms() -> int:
    """Nonzero coefficients of f(f) - f - (e^2-e)^2 (4e^2 - 4e - 3), f = 3e^2 - 2e^3."""
    # Coefficients of 1, e, e^2, ...
    e2 = [0, 0, 1]
    e3 = [0, 0, 0, 1]
    f = _poly1_sub(_poly1_mul([3], e2), _poly1_mul([2], e3))
    diff_e = _poly1_sub(e2, [0, 1])
    bracket = _poly1_sub(_poly1_sub(_poly1_mul([4], e2), _poly1_mul([4], [0, 1])), [3])
    right = _poly1_mul(_poly1_mul(diff_e, diff_e), bracket)
    left = _poly1_sub(_poly1_mul(f, f), f)
    gap = _poly1_sub(left, right)
    return sum(1 for coef in gap if coef)


def hensel_lift(elem):
    square = zorn_mul(elem, elem)
    cube = zorn_mul(square, elem)
    return zorn_sub(zorn_scale(3, square), zorn_scale(2, cube))


def two_valuation_coords(elem) -> int:
    """Min 2-valuation of the eight coordinates. -1 if the element is 0."""
    if all(c == 0 for c in elem):
        return -1
    best = None
    for coord in elem:
        if coord == 0:
            continue
        val = 0
        rest = abs(coord)
        while rest % 2 == 0:
            rest //= 2
            val += 1
        if best is None or val < best:
            best = val
    return 0 if best is None else best


def hensel_octonion_gap(elem):
    """f(e)^2 - f(e) minus (e^2-e)^2 (4e^2 - 4e - 3), with f(e) = 3e^2 - 2e^3.

    Powers of a single Zorn element associate, so this is the scalar identity
    evaluated inside the algebra.
    """
    square = zorn_mul(elem, elem)
    lifted = hensel_lift(elem)
    left = zorn_sub(zorn_mul(lifted, lifted), lifted)
    defect = zorn_sub(square, elem)
    bracket = zorn_sub(
        zorn_sub(zorn_scale(4, square), zorn_scale(4, elem)),
        zorn_scale(3, ZORN_ONE),
    )
    right = zorn_mul(zorn_mul(defect, defect), bracket)
    return zorn_sub(left, right)


def hensel_valuation_demo():
    """Lift (3, 2, 0, 0, 4, 0, 0, 2). Defect valuations are 1, 2, 4, 8.

    The fourth lift is idempotent modulo 256.
    """
    elem = (3, 2, 0, 0, 4, 0, 0, 2)
    valuations = []
    gap_coords = []
    for _ in range(4):
        gap_coords.append(sum(abs(coord) for coord in hensel_octonion_gap(elem)))
        defect = zorn_sub(zorn_mul(elem, elem), elem)
        valuations.append(two_valuation_coords(defect))
        elem = hensel_lift(elem)
    wrapped = zorn_wrap(elem, 256)
    squared = zorn_wrap(zorn_mul(elem, elem), 256)
    return {
        "valuations": tuple(valuations),
        "gap_coords": tuple(gap_coords),
        "mod256_match": wrapped == squared,
        "mod256_elem": wrapped,
    }


# ---------------------------------------------------------------------------
# Mod-2 ideal census. Every nonzero element generates the unit ideal.
# ---------------------------------------------------------------------------

def _encode_f2(elem) -> int:
    bits = 0
    for i, coord in enumerate(elem):
        if coord & 1:
            bits |= 1 << i
    return bits


def _decode_f2(bits: int):
    return tuple((bits >> i) & 1 for i in range(8))


def mod2_ideal_census() -> dict:
    table = [[0] * 256 for _ in range(256)]
    for left in range(256):
        row = table[left]
        for right in range(256):
            row[right] = _encode_f2(zorn_mul(_decode_f2(left), _decode_f2(right)))
    units = [1 << i for i in range(8)]
    proper = 0
    smallest = 8
    for seed in range(1, 256):
        pivots = {}

        def insert(value: int) -> bool:
            for bit in range(8):
                if (value >> bit) & 1 and bit in pivots:
                    value ^= pivots[bit]
            if value == 0:
                return False
            pivot = (value & -value).bit_length() - 1
            for bit in list(pivots):
                if (pivots[bit] >> pivot) & 1:
                    pivots[bit] ^= value
            pivots[pivot] = value
            return True

        insert(seed)
        growing = True
        while growing:
            growing = False
            current = list(pivots.values())
            for vec in current:
                for unit in units:
                    if insert(table[unit][vec]) or insert(table[vec][unit]):
                        growing = True
        dim = len(pivots)
        if dim < smallest:
            smallest = dim
        if dim != 8:
            proper += 1
    return {"elements": 256, "proper_ideals": proper, "min_nonzero_ideal_dim": smallest}


# ---------------------------------------------------------------------------
# G2 action. SL(3) fixes the diagonal entries. Shears come from nilpotent
# derivations with D^3 = 0 and an integral exponential. The order-2 map and
# the coordinate 3-cycle are extra integral points of the same group.
# ---------------------------------------------------------------------------

def det3(matrix) -> int:
    a, b, c = matrix
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def cofactor(matrix):
    """Cofactor matrix C with A^{-1} = C^T / det and (A^{-1})^T = C / det."""
    m = matrix

    def minor(r, c):
        rows = []
        for i in range(3):
            if i == r:
                continue
            row = []
            for j in range(3):
                if j == c:
                    continue
                row.append(m[i][j])
            rows.append(row)
        return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]

    out = []
    for i in range(3):
        row = []
        for j in range(3):
            sign = 1 if ((i + j) & 1) == 0 else -1
            row.append(sign * minor(i, j))
        out.append(tuple(row))
    return tuple(out)


def matvec3(matrix, vec):
    return tuple(
        matrix[i][0] * vec[0] + matrix[i][1] * vec[1] + matrix[i][2] * vec[2] for i in range(3)
    )


def g2_sl3(matrix, elem):
    require(det3(matrix) == 1, "SL(3) action requires determinant 1")
    cof = cofactor(matrix)
    u = matvec3(matrix, (elem[1], elem[2], elem[3]))
    v = matvec3(cof, (elem[4], elem[5], elem[6]))
    return (elem[0], u[0], u[1], u[2], v[0], v[1], v[2], elem[7])


def g2_shear_u(t, elem):
    """exp(D_t) for the derivation that tilts the u-leg. Linear in the octonion."""
    a = elem[0]
    u = (elem[1], elem[2], elem[3])
    v = (elem[4], elem[5], elem[6])
    b = elem[7]
    du = dot3(u, t)
    ct = cross(t, v)
    return (
        a - du,
        u[0] + ct[0],
        u[1] + ct[1],
        u[2] + ct[2],
        v[0] + (a - b) * t[0] - du * t[0],
        v[1] + (a - b) * t[1] - du * t[1],
        v[2] + (a - b) * t[2] - du * t[2],
        b + du,
    )


def g2_shear_v(t, elem):
    """exp(E_t) for the opposite nilpotent derivation."""
    a = elem[0]
    u = (elem[1], elem[2], elem[3])
    v = (elem[4], elem[5], elem[6])
    b = elem[7]
    dv = dot3(v, t)
    ct = cross(t, u)
    return (
        a - dv,
        u[0] + (a - b) * t[0] - dv * t[0],
        u[1] + (a - b) * t[1] - dv * t[1],
        u[2] + (a - b) * t[2] - dv * t[2],
        v[0] + ct[0],
        v[1] + ct[1],
        v[2] + ct[2],
        b + dv,
    )


def g2_involution(elem):
    """Order-2 automorphism (a, u, v, b) -> (b, -v, -u, a). Fixes the unit."""
    return (
        elem[7],
        -elem[4],
        -elem[5],
        -elem[6],
        -elem[1],
        -elem[2],
        -elem[3],
        elem[0],
    )


def g2_sl3_cycle(elem, power: int = 1):
    """Order-3 element of SL(3) inside G2. power is taken mod 3.

    Sends (u1, u2, u3) to (u3, u1, u2) and applies the same cycle to
    (v1, v2, v3). The scalars a and b stay fixed, so the eight coordinates
    split as 1 + 1 + 3 + 3*. This is an inner element of SL(3) inside G2.

    Spin(8) outer triality is a different map. It cycles the vector
    representation with the two half-spin representations. This function
    does not implement that outer map.
    """
    step = power % 3
    u = [elem[1], elem[2], elem[3]]
    v = [elem[4], elem[5], elem[6]]
    for _ in range(step):
        u = [u[2], u[0], u[1]]
        v = [v[2], v[0], v[1]]
    return (elem[0], u[0], u[1], u[2], v[0], v[1], v[2], elem[7])


SL3_CYCLE_MATRIX = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
TRANSVECTION_12 = ((1, 1, 0), (0, 1, 0), (0, 0, 1))
UNIPOTENT_SL3 = ((1, 1, 1), (0, 1, 1), (0, 0, 1))


def g2_route(elem, steps):
    """Apply a word in the integral G2 generators."""
    current = elem
    for step in steps:
        op = step[0]
        if op == "sl3":
            current = g2_sl3(step[1], current)
        elif op == "shear_u":
            current = g2_shear_u(step[1], current)
        elif op == "shear_v":
            current = g2_shear_v(step[1], current)
        elif op == "involution":
            current = g2_involution(current)
        elif op == "sl3_cycle":
            power = step[1] if len(step) > 1 else 1
            current = g2_sl3_cycle(current, power)
        else:
            raise ExactError("unknown G2 router op")
    return current


def s7_left(unit, payload):
    """Left multiplication by a split-octonion unit (legacy function name). The real norm-one locus has signature (4,4), not S^7."""
    return zorn_mul(unit, payload)


def discrete_router(payload, unit, word):
    """Route a payload by a normed left translation and then a G2 word.

    This composes left multiplication with a selected split-octonion automorphism. Norm multiplies by N(unit); no sphere or coset action is asserted.
    """
    return g2_route(s7_left(unit, payload), word)


def _numeric_oct_to_poly3(elem):
    return tuple(_const(3, elem[i]) for i in range(8))


def _t_vars():
    return (_var(3, 0), _var(3, 1), _var(3, 2))


def _shear_u_poly(elem):
    a, u1, u2, u3, v1, v2, v3, b = _numeric_oct_to_poly3(elem)
    t = _t_vars()
    u = (u1, u2, u3)
    v = (v1, v2, v3)
    du = _dot_poly(u, t)
    ct = _cross_poly(t, v)
    amb = _poly_sub(a, b)
    return (
        _poly_sub(a, du),
        _poly_add(u[0], ct[0]),
        _poly_add(u[1], ct[1]),
        _poly_add(u[2], ct[2]),
        _poly_add(v[0], _poly_sub(_poly_mul(amb, t[0]), _poly_mul(du, t[0]))),
        _poly_add(v[1], _poly_sub(_poly_mul(amb, t[1]), _poly_mul(du, t[1]))),
        _poly_add(v[2], _poly_sub(_poly_mul(amb, t[2]), _poly_mul(du, t[2]))),
        _poly_add(b, du),
    )


def _shear_v_poly(elem):
    a, u1, u2, u3, v1, v2, v3, b = _numeric_oct_to_poly3(elem)
    t = _t_vars()
    u = (u1, u2, u3)
    v = (v1, v2, v3)
    dv = _dot_poly(v, t)
    ct = _cross_poly(t, u)
    amb = _poly_sub(a, b)
    return (
        _poly_sub(a, dv),
        _poly_add(u[0], _poly_sub(_poly_mul(amb, t[0]), _poly_mul(dv, t[0]))),
        _poly_add(u[1], _poly_sub(_poly_mul(amb, t[1]), _poly_mul(dv, t[1]))),
        _poly_add(u[2], _poly_sub(_poly_mul(amb, t[2]), _poly_mul(dv, t[2]))),
        _poly_add(v[0], ct[0]),
        _poly_add(v[1], ct[1]),
        _poly_add(v[2], ct[2]),
        _poly_add(b, dv),
    )


def prove_g2_shears() -> int:
    """Nonzero coefficient count of the shear automorphism and norm identities.

    For fixed t the shear is linear, so basis products prove the product law.
    The dependence on t has degree at most 4. Carrying t as a polynomial proves
    the identity for every integer vector t.
    """
    bad = 0
    vectors = [zorn_basis(i) for i in range(8)]
    for i in range(8):
        for j in range(i + 1, 8):
            vectors.append(zorn_add(zorn_basis(i), zorn_basis(j)))
    for i in range(8):
        left_i = zorn_basis(i)
        for j in range(8):
            product = zorn_mul(left_i, zorn_basis(j))
            for shear in (_shear_u_poly, _shear_v_poly):
                gap = _poly_sub_oct(
                    shear(product),
                    _zorn_mul_poly(shear(left_i), shear(zorn_basis(j))),
                )
                bad += _zero_poly(gap)
    for vec in vectors:
        base = _const(3, zorn_norm(vec))
        for shear in (_shear_u_poly, _shear_v_poly):
            gap = _poly_sub(_norm_poly(shear(vec)), base)
            bad += len(gap)
    return bad


def prove_g2_linear(transform) -> int:
    """Basis-product failures of a linear map, plus norm failures on pair sums."""
    bad = 0
    images = [transform(zorn_basis(i)) for i in range(8)]
    for i in range(8):
        for j in range(8):
            left = transform(zorn_mul(zorn_basis(i), zorn_basis(j)))
            right = zorn_mul(images[i], images[j])
            if left != right:
                bad += 1
    for i in range(8):
        if zorn_norm(images[i]) != zorn_norm(zorn_basis(i)):
            bad += 1
        for j in range(i + 1, 8):
            summed = zorn_add(zorn_basis(i), zorn_basis(j))
            if zorn_norm(transform(summed)) != zorn_norm(summed):
                bad += 1
    if transform(ZORN_ONE) != ZORN_ONE:
        bad += 1
    return bad


def _sym9(index: int):
    return _var(9, index)


def prove_sl3_structure() -> int:
    """Nonzero terms of the integral cross and dot identities that make SL(3) act.

    (A u) × (A w) = C (u × w) and (A u) · (C v) = det(A) (u · v), with C the
    cofactor matrix. For det 1 this is the Zorn automorphism law.
    """
    entries = [_sym9(i) for i in range(9)]
    matrix = (
        (entries[0], entries[1], entries[2]),
        (entries[3], entries[4], entries[5]),
        (entries[6], entries[7], entries[8]),
    )

    def minor_poly(r, c):
        rows = []
        for i in range(3):
            if i == r:
                continue
            row = []
            for j in range(3):
                if j == c:
                    continue
                row.append(matrix[i][j])
            rows.append(row)
        return _poly_sub(_poly_mul(rows[0][0], rows[1][1]), _poly_mul(rows[0][1], rows[1][0]))

    cof = []
    for i in range(3):
        row = []
        for j in range(3):
            sign = 1 if ((i + j) & 1) == 0 else -1
            row.append(_poly_scale(sign, minor_poly(i, j)))
        cof.append(tuple(row))
    det = _poly_add(
        _poly_add(
            _poly_mul(matrix[0][0], minor_poly(0, 0)),
            _poly_scale(-1, _poly_mul(matrix[0][1], minor_poly(0, 1))),
        ),
        _poly_mul(matrix[0][2], minor_poly(0, 2)),
    )
    # minor_poly(0,1) already has no sign; det expansion uses cofactors.
    # Recompute det from cofactors to avoid a sign slip: det = row0 · cof row0.
    det = {}
    for j in range(3):
        det = _poly_add(det, _poly_mul(matrix[0][j], cof[0][j]))

    bad = 0
    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for u in basis:
        for w in basis:
            au = tuple(
                _poly_add(
                    _poly_add(_poly_scale(u[0], matrix[i][0]), _poly_scale(u[1], matrix[i][1])),
                    _poly_scale(u[2], matrix[i][2]),
                )
                for i in range(3)
            )
            aw = tuple(
                _poly_add(
                    _poly_add(_poly_scale(w[0], matrix[i][0]), _poly_scale(w[1], matrix[i][1])),
                    _poly_scale(w[2], matrix[i][2]),
                )
                for i in range(3)
            )
            left = _cross_poly(au, aw)
            uw = cross(u, w)
            right = tuple(
                _poly_add(
                    _poly_add(_poly_scale(uw[0], cof[i][0]), _poly_scale(uw[1], cof[i][1])),
                    _poly_scale(uw[2], cof[i][2]),
                )
                for i in range(3)
            )
            bad += _zero_poly(_poly_sub_vec3(left, right))
        for v in basis:
            au = tuple(
                _poly_add(
                    _poly_add(_poly_scale(u[0], matrix[i][0]), _poly_scale(u[1], matrix[i][1])),
                    _poly_scale(u[2], matrix[i][2]),
                )
                for i in range(3)
            )
            cv = tuple(
                _poly_add(
                    _poly_add(_poly_scale(v[0], cof[i][0]), _poly_scale(v[1], cof[i][1])),
                    _poly_scale(v[2], cof[i][2]),
                )
                for i in range(3)
            )
            left_dot = _dot_poly(au, cv)
            right_dot = _poly_scale(dot3(u, v), det)
            gap = _poly_sub(left_dot, right_dot)
            bad += len(gap)
    return bad


def _poly_sub_vec3(a, b):
    return tuple(_poly_sub(a[i], b[i]) for i in range(3))


def g2_route_basis_failures() -> int:
    word = (
        ("shear_u", (1, 0, 0)),
        ("sl3_cycle", 1),
        ("involution",),
        ("shear_v", (0, -1, 2)),
        ("sl3", TRANSVECTION_12),
        ("sl3", UNIPOTENT_SL3),
    )
    return prove_g2_linear(lambda elem: g2_route(elem, word))


# ---------------------------------------------------------------------------
# Buckmaster real moduli: 40 pairwise coprime integers from 256 downward.
# ---------------------------------------------------------------------------

def coprime_descending(candidates, count: int) -> list[int]:
    kept = []
    for value in candidates:
        if len(kept) == count:
            break
        if all(gcd(value, prev) == 1 for prev in kept):
            kept.append(value)
    return kept


REAL_MODULI = tuple(coprime_descending(range(256, 1, -1), 40))


def real_moduli_product() -> int:
    acc = 1
    for modulus in REAL_MODULI:
        acc *= modulus
    return acc


def log2_floor_decimal(n: int, places: int) -> str:
    """floor(log2(n) * 10^places), formatted with a decimal point. Pure integer."""
    require(n > 0 and places >= 0, "log2 expects a positive integer")
    k = n.bit_length() - 1
    bits = places * 4 + 32
    if k >= bits:
        mantissa = n >> (k - bits)
    else:
        mantissa = n << (bits - k)
    frac = 0
    for _ in range(bits):
        mantissa *= mantissa
        if mantissa >= (1 << (2 * bits + 1)):
            frac = (frac << 1) | 1
            mantissa >>= bits + 1
        else:
            frac <<= 1
            mantissa >>= bits
    scale = 10 ** places
    quotient = (k * scale * (1 << bits) + frac * scale) // (1 << bits)
    if places == 0:
        return str(quotient)
    text = str(quotient).zfill(places + 1)
    return text[:-places] + "." + text[-places:]


# ---------------------------------------------------------------------------
# Dual conservation and L2 footprint.
# ---------------------------------------------------------------------------

INT32_LIMIT = 2 ** 31
L2_4_MIB = 4 * 1024 * 1024
L2_24_MIB = 24 * 1024 * 1024
M8_TILE_BYTES = 64
ZORN_BYTES = 8
ZORN_8LANE_BYTES = 64
W8A8_M8_BYTES = 3 * M8_TILE_BYTES
W8A8_ZORN_BYTES = 3 * ZORN_BYTES
W8A8_ZORN_8LANE_BYTES = 3 * ZORN_8LANE_BYTES
NAIVE_CL06_FMA = 64 * 64
M8_FMA = 8 * 8 * 8
NAIVE_OCT_FMA = 8 * 8


def odd_primes_upto(limit: int) -> list[int]:
    if limit < 3:
        return []
    mark = bytearray(b"\x01") * (limit + 1)
    mark[0] = 0
    mark[1] = 0
    p = 2
    while p * p <= limit:
        if mark[p]:
            start = p * p
            mark[start : limit + 1 : p] = b"\x00" * (((limit - start) // p) + 1)
        p += 1
    return [i for i in range(3, limit + 1, 2) if mark[i]]


ODD_PRIMES_251 = tuple(odd_primes_upto(251))


def k_max(prime: int, rank_factor: int, signed: bool) -> int:
    """Largest K with residue^2 * rank_factor * K < 2^31."""
    require(prime >= 2 and rank_factor >= 1, "bad K bound inputs")
    radius = (prime // 2) if signed else (prime - 1)
    require(radius > 0, "radius vanished")
    denom = radius * radius * rank_factor
    return (INT32_LIMIT - 1) // denom


def k_max_abs(radius: int, inner_width: int = 4) -> int:
    """Largest K with inner_width * radius^2 * K < 2^31.

    Each Zorn coordinate is a dot of length 4, so a batch of K products has
    inner width 4K. Radius 125 is the signed center of every odd prime up to
    251. Radius 127 is symmetric [-127,127]; full signed int8 has radius 128. Radius 255 is a uint8 coordinate
    accumulated in signed int32 before the 0xFF mask.
    """
    require(radius >= 1 and inner_width >= 1, "bad absolute K bound")
    return (INT32_LIMIT - 1) // (inner_width * radius * radius)


def bound_is_tight(prime: int, rank_factor: int, signed: bool) -> bool:
    radius = (prime // 2) if signed else (prime - 1)
    unit = radius * radius * rank_factor
    k = (INT32_LIMIT - 1) // unit
    return unit * k < INT32_LIMIT and unit * (k + 1) >= INT32_LIMIT


def signed_headroom_square(prime: int) -> int:
    """(p-1)^2 / (floor(p/2))^2. Equals 4 for every odd prime."""
    return ((prime - 1) ** 2) // ((prime // 2) ** 2)


def conservation_cross_ok(prime: int, rank_factor: int) -> bool:
    """r * (2^31-1) / ((p-1)^2 * r) equals (2^31-1) / (p-1)^2 as rationals."""
    unit = (prime - 1) ** 2
    budget = INT32_LIMIT - 1
    return rank_factor * budget * unit == budget * (unit * rank_factor)


def dual_conservation_profile() -> dict:
    zorn_terms = zorn_structure_terms()
    profile = {
        "l2_4_mib_bytes": L2_4_MIB,
        "l2_24_mib_bytes": L2_24_MIB,
        "m8_tile_bytes": M8_TILE_BYTES,
        "zorn_element_bytes": ZORN_BYTES,
        "zorn_8lane_bytes": ZORN_8LANE_BYTES,
        "w8a8_m8_bytes": W8A8_M8_BYTES,
        "w8a8_zorn_bytes": W8A8_ZORN_BYTES,
        "w8a8_zorn_8lane_bytes": W8A8_ZORN_8LANE_BYTES,
        "m8_tiles_4_mib": L2_4_MIB // M8_TILE_BYTES,
        "m8_tiles_24_mib": L2_24_MIB // M8_TILE_BYTES,
        "m8_w8a8_4_mib": L2_4_MIB // W8A8_M8_BYTES,
        "m8_w8a8_24_mib": L2_24_MIB // W8A8_M8_BYTES,
        "zorn_elements_4_mib": L2_4_MIB // ZORN_BYTES,
        "zorn_elements_24_mib": L2_24_MIB // ZORN_BYTES,
        "zorn_8lane_tiles_4_mib": L2_4_MIB // ZORN_8LANE_BYTES,
        "zorn_8lane_tiles_24_mib": L2_24_MIB // ZORN_8LANE_BYTES,
        "naive_cl06_fma": NAIVE_CL06_FMA,
        "m8_fma": M8_FMA,
        "cl06_fma_ratio": NAIVE_CL06_FMA // M8_FMA,
        "naive_oct_fma": NAIVE_OCT_FMA,
        "zorn_fma": zorn_terms,
        "zorn_fma_ratio_num": NAIVE_OCT_FMA // gcd(NAIVE_OCT_FMA, zorn_terms),
        "zorn_fma_ratio_den": zorn_terms // gcd(NAIVE_OCT_FMA, zorn_terms),
        "ai_m8_num": M8_FMA // gcd(M8_FMA, W8A8_M8_BYTES),
        "ai_m8_den": W8A8_M8_BYTES // gcd(M8_FMA, W8A8_M8_BYTES),
        "ai_naive_cl_num": NAIVE_CL06_FMA // gcd(NAIVE_CL06_FMA, W8A8_M8_BYTES),
        "ai_naive_cl_den": W8A8_M8_BYTES // gcd(NAIVE_CL06_FMA, W8A8_M8_BYTES),
        "ai_zorn_num": zorn_terms // gcd(zorn_terms, W8A8_ZORN_BYTES),
        "ai_zorn_den": W8A8_ZORN_BYTES // gcd(zorn_terms, W8A8_ZORN_BYTES),
        "ai_naive_oct_num": NAIVE_OCT_FMA // gcd(NAIVE_OCT_FMA, W8A8_ZORN_BYTES),
        "ai_naive_oct_den": W8A8_ZORN_BYTES // gcd(NAIVE_OCT_FMA, W8A8_ZORN_BYTES),
        "byte_ratio_cl_num": 1,
        "byte_ratio_cl_den": 1,
        "kmax_p241_r8_unsigned": k_max(241, 8, False),
        "kmax_p241_r8_signed": k_max(241, 8, True),
        "kmax_p251_r8_unsigned": k_max(251, 8, False),
        "kmax_p251_r8_signed": k_max(251, 8, True),
        "kmax_p251_r1_unsigned": k_max(251, 1, False),
        "headroom_p241": signed_headroom_square(241),
        "headroom_p251": signed_headroom_square(251),
    }
    return profile


def signed_center(value: int, prime: int) -> int:
    residue = value % prime
    half = prime // 2
    if residue > half:
        residue -= prime
    return residue


def center_tuple(elem, prime: int):
    return tuple(signed_center(c, prime) for c in elem)


def rns_m8_product(left, right, prime: int):
    """One Cl(0,6) product modulo an odd prime, via an 8 by 8 matrix multiply."""
    require(isinstance(prime, int) and prime > 2 and prime % 2 == 1, "M8 RNS modulus must be an odd prime")
    d = 3
    while d * d <= prime:
        require(prime % d != 0, "M8 RNS modulus must be an odd prime")
        d += 2
    packed_l = mod_matrix(cl06_pack(left), prime)
    packed_r = mod_matrix(cl06_pack(right), prime)
    # Center the matrix entries so the int8 tile matches the signed accumulator.
    centered_l = [[signed_center(v, prime) for v in row] for row in packed_l]
    centered_r = [[signed_center(v, prime) for v in row] for row in packed_r]
    product = matmul(centered_l, centered_r)
    reduced = mod_matrix(product, prime)
    coefs = unpack_mod(reduced, CL06_BASIS, CL06_GRAM, prime)
    return center_tuple(coefs, prime)


def rns_m8_batch(pairs, prime: int):
    return [rns_m8_product(left, right, prime) for left, right in pairs]


def rns_zorn_batch(pairs, modulus: int):
    return [zorn_mul_mod(left, right, modulus) for left, right in pairs]


def lcg_stream(seed: int, count: int, modulus: int):
    state = seed & ((1 << 64) - 1)
    out = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
        out.append(state % modulus)
    return out


def lcg_octonion(seed: int, modulus: int):
    coords = lcg_stream(seed, 8, modulus)
    return tuple(coords), (seed * 6364136223846793005 + 1) & ((1 << 64) - 1)


def sample_algebra_mismatches(rank: int, prime: int, samples: int, mul, mul_matrix) -> int:
    bad = 0
    state = 17 + prime
    for _ in range(samples):
        left_coords = []
        for _i in range(rank):
            state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
            left_coords.append(signed_center(state % prime, prime))
        right_coords = []
        for _i in range(rank):
            state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
            right_coords.append(signed_center(state % prime, prime))
        left = tuple(left_coords)
        right = tuple(right_coords)
        ref = center_tuple(mul(left, right), prime)
        got = center_tuple(mul_matrix(left, right), prime)
        if ref != got:
            bad += 1
    return bad
