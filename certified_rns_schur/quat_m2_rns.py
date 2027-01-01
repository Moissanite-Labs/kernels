"""Exact quaternion RNS GEMM: H(Z)/(p) ~= M_2(F_p) for every odd prime.

Reduces every entry into [0, p) before packing signed int32 inputs into the
optional C kernel, preventing silent 32-bit wrap on large CRT-admissible inputs.
Falls back seamlessly to exact Python integer arithmetic when gcc is absent.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import operator
import shutil
import subprocess
import tempfile
from pathlib import Path

_KERNEL_C = r"""
#include <stdint.h>
#include <stdlib.h>

static int32_t modp(int64_t z, int p) {
    int64_t r = z % (int64_t)p;
    if (r < 0) r += p;
    return (int32_t)r;
}

int quat_mod_gemm(const int32_t *A, const int32_t *B, int32_t *C,
                  int M, int K, int N, int p, int x, int y) {
    int32_t *Ar, *Br, *Cr;
    int i, j, k;
    if (p <= 2 || (p & 1) == 0 || M < 0 || K < 0 || N < 0) return 1;
    Ar = (int32_t *)malloc(sizeof(int32_t) * (size_t)(2 * M) * (size_t)(2 * K));
    Br = (int32_t *)malloc(sizeof(int32_t) * (size_t)(2 * K) * (size_t)(2 * N));
    Cr = (int32_t *)malloc(sizeof(int32_t) * (size_t)(2 * M) * (size_t)(2 * N));
    if (!Ar || !Br || !Cr) {
        free(Ar); free(Br); free(Cr);
        return 2;
    }
    for (i = 0; i < M; i++) {
        for (k = 0; k < K; k++) {
            int64_t q0 = A[(0 * M + i) * K + k];
            int64_t q1 = A[(1 * M + i) * K + k];
            int64_t q2 = A[(2 * M + i) * K + k];
            int64_t q3 = A[(3 * M + i) * K + k];
            Ar[(2 * i) * (2 * K) + (2 * k)] = modp(q0 + q1 * x + q3 * y, p);
            Ar[(2 * i) * (2 * K) + (2 * k + 1)] = modp(q1 * y - q2 - q3 * x, p);
            Ar[(2 * i + 1) * (2 * K) + (2 * k)] = modp(q1 * y + q2 - q3 * x, p);
            Ar[(2 * i + 1) * (2 * K) + (2 * k + 1)] = modp(q0 - q1 * x - q3 * y, p);
        }
    }
    for (k = 0; k < K; k++) {
        for (j = 0; j < N; j++) {
            int64_t q0 = B[(0 * K + k) * N + j];
            int64_t q1 = B[(1 * K + k) * N + j];
            int64_t q2 = B[(2 * K + k) * N + j];
            int64_t q3 = B[(3 * K + k) * N + j];
            Br[(2 * k) * (2 * N) + (2 * j)] = modp(q0 + q1 * x + q3 * y, p);
            Br[(2 * k) * (2 * N) + (2 * j + 1)] = modp(q1 * y - q2 - q3 * x, p);
            Br[(2 * k + 1) * (2 * N) + (2 * j)] = modp(q1 * y + q2 - q3 * x, p);
            Br[(2 * k + 1) * (2 * N) + (2 * j + 1)] = modp(q0 - q1 * x - q3 * y, p);
        }
    }
    for (i = 0; i < 2 * M; i++) {
        for (j = 0; j < 2 * N; j++) {
            int64_t s = 0;
            for (k = 0; k < 2 * K; k++) {
                s += (int64_t)Ar[i * (2 * K) + k] * (int64_t)Br[k * (2 * N) + j];
            }
            Cr[i * (2 * N) + j] = modp(s, p);
        }
    }
    {
        int64_t inv2 = 1;
        int64_t base = 2 % p;
        int exp = p - 2;
        while (exp) {
            if (exp & 1) inv2 = (inv2 * base) % p;
            base = (base * base) % p;
            exp >>= 1;
        }
        for (i = 0; i < M; i++) {
            for (j = 0; j < N; j++) {
                int64_t a00 = Cr[(2 * i) * (2 * N) + (2 * j)];
                int64_t a01 = Cr[(2 * i) * (2 * N) + (2 * j + 1)];
                int64_t a10 = Cr[(2 * i + 1) * (2 * N) + (2 * j)];
                int64_t a11 = Cr[(2 * i + 1) * (2 * N) + (2 * j + 1)];
                int64_t q0 = modp((a00 + a11) * inv2, p);
                int64_t q2 = modp((a10 - a01) * inv2, p);
                int64_t s = modp((a00 - a11) * inv2, p);
                int64_t t = modp((a01 + a10) * inv2, p);
                int64_t q1 = modp(-((int64_t)x) * s - (int64_t)y * t, p);
                int64_t q3 = modp(-((int64_t)y) * s + (int64_t)x * t, p);
                C[(0 * M + i) * N + j] = (int32_t)q0;
                C[(1 * M + i) * N + j] = (int32_t)q1;
                C[(2 * M + i) * N + j] = (int32_t)q2;
                C[(3 * M + i) * N + j] = (int32_t)q3;
            }
        }
    }
    free(Ar); free(Br); free(Cr);
    return 0;
}
"""

_LIB_DIR: tempfile.TemporaryDirectory[str] | None = None
_LIB: ctypes.CDLL | None = None

Quat = tuple[int, int, int, int]
QuatMat = list[list[Quat]]


def _odd_primes_through(limit: int) -> tuple[int, ...]:
    return tuple(
        n for n in range(3, limit + 1, 2) if all(n % d != 0 for d in range(3, math.isqrt(n) + 1, 2))
    )


ODD_PRIMES_251 = _odd_primes_through(251)


def _prime(p: int) -> int:
    p = operator.index(p)
    if not 3 <= p <= (1 << 31) - 1 or p % 2 == 0:
        raise ValueError("modulus must be an odd prime in signed int32 range")
    if any(p % d == 0 for d in range(3, math.isqrt(p) + 1, 2)):
        raise ValueError("modulus must be prime")
    return p


def _witness(p: int, x: int, y: int) -> tuple[int, int, int]:
    p = _prime(p)
    x, y = operator.index(x) % p, operator.index(y) % p
    if (x*x + y*y + 1) % p:
        raise ValueError("invalid Lagrange witness")
    return p, x, y


def _matrix_shape(mat: QuatMat) -> tuple[int, int]:
    m = len(mat)
    k = len(mat[0]) if m else 0
    if not m or not k or any(len(row) != k for row in mat):
        raise ValueError("matrix must be nonempty and rectangular")
    for row in mat:
        for q in row:
            if len(q) != 4:
                raise ValueError("quaternion must have four components")
            for c in q:
                operator.index(c)
    return m, k


def lagrange_witness(p: int) -> tuple[int, int]:
    """Return (x, y) in [0, p) with x^2 + y^2 ≡ -1 (mod p)."""
    p = _prime(p)
    for x in range(p):
        rem = (-1 - x * x) % p
        for y in range(p):
            if (y * y) % p == rem:
                return x, y
    raise RuntimeError(f"no Lagrange witness mod {p}")


def hamilton(a: Quat, b: Quat) -> Quat:
    a0, a1, a2, a3 = map(operator.index, a)
    b0, b1, b2, b3 = map(operator.index, b)
    return (
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def phi_entries(q: Quat, p: int, x: int, y: int) -> Quat:
    q0, q1, q2, q3 = (operator.index(c) % p for c in q)
    return (
        (q0 + q1 * x + q3 * y) % p,
        (q1 * y - q2 - q3 * x) % p,
        (q1 * y + q2 - q3 * x) % p,
        (q0 - q1 * x - q3 * y) % p,
    )


def phi_inverse(entries: Quat, p: int, x: int, y: int) -> Quat:
    a00, a01, a10, a11 = (operator.index(e) % p for e in entries)
    inv2 = pow(2, -1, p)
    q0 = ((a00 + a11) * inv2) % p
    q2 = ((a10 - a01) * inv2) % p
    s = ((a00 - a11) * inv2) % p
    t = ((a01 + a10) * inv2) % p
    q1 = (-x * s - y * t) % p
    q3 = (-y * s + x * t) % p
    return (q0, q1, q2, q3)


def quat_gemm_int(left: QuatMat, right: QuatMat) -> QuatMat:
    m, k = _matrix_shape(left)
    k2, n = _matrix_shape(right)
    if k != k2:
        raise ValueError("inner dimensions differ")
    out: QuatMat = []
    for i in range(m):
        row: list[Quat] = []
        for j in range(n):
            a0 = a1 = a2 = a3 = 0
            for t in range(k):
                p0, p1, p2, p3 = hamilton(left[i][t], right[t][j])
                a0 += p0
                a1 += p1
                a2 += p2
                a3 += p3
            row.append((a0, a1, a2, a3))
        out.append(row)
    return out


def crt_product_ok(moduli: tuple[int, ...] | list[int], k: int, entry_max: int) -> bool:
    prod = 1
    for p in moduli:
        prod *= p
    return prod >= 8 * k * entry_max * entry_max + 1


def _crt_center(residues: list[int], moduli: tuple[int, ...] | list[int]) -> int:
    prod = 1
    for p in moduli:
        prod *= p
    acc = 0
    for r, p in zip(residues, moduli):
        cof = prod // p
        acc += (int(r) % p) * cof * pow(cof % p, -1, p)
    acc %= prod
    if acc > prod // 2:
        acc -= prod
    return acc


def _load_c_kernel() -> ctypes.CDLL | None:
    global _LIB, _LIB_DIR
    if _LIB is not None:
        return _LIB
    if shutil.which("gcc") is None:
        return None
    _LIB_DIR = tempfile.TemporaryDirectory(prefix="quat_m2_rns_")
    atexit.register(_LIB_DIR.cleanup)
    work = Path(_LIB_DIR.name)
    src = work / "quat_m2_kernel.c"
    so = work / "quat_m2_kernel.so"
    src.write_text(_KERNEL_C, encoding="utf-8")
    subprocess.check_call(
        ["gcc", "-O2", "-fPIC", "-shared", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o", str(so), str(src)]
    )
    lib = ctypes.CDLL(str(so))
    lib.quat_mod_gemm.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.quat_mod_gemm.restype = ctypes.c_int
    _LIB = lib
    return lib


def _reduce_to_c_int32(values: list[int], p: int) -> ctypes.Array[ctypes.c_int32]:
    """Reduce every integer into [0, p) before packing into signed int32."""
    modulus = operator.index(p)
    if modulus <= 1:
        raise ValueError("modulus must exceed 1")
    reduced = [operator.index(v) % modulus for v in values]
    if any(v >= (1 << 31) for v in reduced):
        raise ValueError("reduced residue does not fit in signed int32")
    return (ctypes.c_int32 * len(reduced))(*reduced)


def _flatten(mat: QuatMat) -> tuple[list[int], int, int]:
    m, k = _matrix_shape(mat)
    comps = [0] * (4 * m * k)
    for i in range(m):
        for t in range(k):
            for c in range(4):
                comps[(c * m + i) * k + t] = operator.index(mat[i][t][c])
    return comps, m, k


def quat_mod_gemm(left: QuatMat, right: QuatMat, p: int, x: int, y: int) -> QuatMat:
    """Compute left @ right (mod p) via the M_2(F_p) embedding."""
    p, x, y = _witness(p, x, y)
    a_flat, m, k = _flatten(left)
    b_flat, k2, n = _flatten(right)
    if k2 != k:
        raise ValueError("inner dimensions differ")
    # All C indexing products and unreduced dot accumulators must fit.
    if max(4*m*k, 4*k*n, 4*m*n) > (1 << 31) - 1:
        raise ValueError("matrix dimensions exceed C indexing range")
    if 2*k*(p-1)**2 > (1 << 63) - 1:
        raise ValueError("modulus and inner dimension exceed int64 accumulator range")
    lib = _load_c_kernel()
    if lib is not None:
        out_buf = (ctypes.c_int32 * (4 * m * n))()
        rc = lib.quat_mod_gemm(
            _reduce_to_c_int32(a_flat, p),
            _reduce_to_c_int32(b_flat, p),
            out_buf,
            m,
            k,
            n,
            int(p),
            int(x),
            int(y),
        )
        if rc != 0:
            raise RuntimeError(f"quat_mod_gemm failed rc={rc}")
        return [
            [tuple(int(out_buf[(c * m + i) * n + j]) for c in range(4)) for j in range(n)]
            for i in range(m)
        ]
    # Pure-Python exact fallback when gcc is unavailable.
    ap = [[phi_entries(left[i][t], p, x, y) for t in range(k)] for i in range(m)]
    bp = [[phi_entries(right[t][j], p, x, y) for j in range(n)] for t in range(k)]
    out: QuatMat = []
    for i in range(m):
        row: list[Quat] = []
        for j in range(n):
            c00 = c01 = c10 = c11 = 0
            for t in range(k):
                a00, a01, a10, a11 = ap[i][t]
                b00, b01, b10, b11 = bp[t][j]
                c00 += a00 * b00 + a01 * b10
                c01 += a00 * b01 + a01 * b11
                c10 += a10 * b00 + a11 * b10
                c11 += a10 * b01 + a11 * b11
            row.append(phi_inverse((c00, c01, c10, c11), p, x, y))
        out.append(row)
    return out


def quat_gemm_rns(left: QuatMat, right: QuatMat, primes: tuple[int, ...] | list[int] = ODD_PRIMES_251) -> QuatMat:
    """Exact integer quaternion matrix product reconstructed via CRT."""
    m, k = _matrix_shape(left)
    k2, n = _matrix_shape(right)
    if k != k2:
        raise ValueError("inner dimensions differ")
    entry_max = max((abs(operator.index(c)) for row in left + right for q in row for c in q), default=0)
    primes = tuple(_prime(p) for p in primes)
    if not primes or len(set(primes)) != len(primes):
        raise ValueError("primes must be nonempty and distinct")
    if not crt_product_ok(primes, k, entry_max):
        raise ValueError("modulus product does not cover 8*K*M^2+1")
    residues: list[list[list[list[int]]]] = [[[[ ] for _ in range(4)] for _ in range(n)] for _ in range(m)]
    for p in primes:
        x, y = lagrange_witness(p)
        got = quat_mod_gemm(left, right, p, x, y)
        for i in range(m):
            for j in range(n):
                for c in range(4):
                    residues[i][j][c].append(got[i][j][c])
    return [
        [tuple(_crt_center(residues[i][j][c], primes) for c in range(4)) for j in range(n)]
        for i in range(m)
    ]
