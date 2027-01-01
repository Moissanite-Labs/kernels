"""Exact Ozaki slicing schedules, FP64 inertia witnesses, and DD round budgets.

Pure standard library. Uses Python integers for exact checks and IEEE-754
binary64 (Python float) only to reproduce double-precision rounding failures.
"""

from __future__ import annotations

import math
import operator

BINARY64_EXACT_INT_MAX = (1 << 53) - 1
JOIN_ORDER_MAX = 152642
TREE_ORDER_MAX = 70568
DEFAULT_DELTA_DENOM = 10**21


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _split_signed_slices(mat: list[list[int]], beta: int, slices: int) -> list[list[list[float]]]:
    _check(beta >= 1 and slices >= 1, "beta and slices must be positive")
    mask = (1 << beta) - 1
    out: list[list[list[float]]] = []
    for s in range(slices):
        shift = s * beta
        plane: list[list[float]] = []
        for row in mat:
            new_row: list[float] = []
            for val in row:
                v = operator.index(val)
                digit = (abs(v) >> shift) & mask
                if v < 0:
                    digit = -digit
                new_row.append(float(digit))
            plane.append(new_row)
        out.append(plane)
    return out


def _fp64_matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m = len(a)
    k = len(a[0]) if m else 0
    n = len(b[0]) if b else 0
    out: list[list[float]] = []
    for i in range(m):
        row: list[float] = []
        ai = a[i]
        for j in range(n):
            acc = 0.0
            for t in range(k):
                acc += ai[t] * b[t][j]
            row.append(acc)
        out.append(row)
    return out


def _transpose(mat: list[list[float]]) -> list[list[float]]:
    if not mat:
        return []
    m, n = len(mat), len(mat[0])
    return [[mat[i][j] for i in range(m)] for j in range(n)]


def _max_abs_int(mat: list[list[int]]) -> int:
    return max((abs(operator.index(v)) for row in mat for v in row), default=0)


def _shape(mat: list[list[int]]) -> tuple[int, int]:
    m = len(mat)
    k = len(mat[0]) if m else 0
    _check(m > 0 and k > 0 and all(len(row) == k for row in mat),
           "matrix must be nonempty and rectangular")
    return m, k


def _validate_magnitude(mat: list[list[int]], beta: int, slices: int) -> None:
    cap = (1 << (beta * slices)) - 1
    _check(_max_abs_int(mat) <= cap, f"matrix entry exceeds {beta * slices}-bit slice capacity")


def ozaki_schedule_report(n: int, target_bits: int = 102) -> dict[str, int | bool]:
    """Compare sum-paired, concat-fused, and symmetric Gram Ozaki schedules."""
    _check(n >= 1 and target_bits >= 1, "n and target_bits must be positive")
    ceil_log2_n = (n - 1).bit_length()
    beta = (53 - ceil_log2_n) // 2
    _check(beta >= 1, "inner dimension too large for exact binary64 slice")
    single_term = ((1 << beta) - 1) ** 2
    paired_term = ((1 << (beta + 1)) - 2) ** 2
    one_slice_max = n * single_term
    concat_max = 2 * n * single_term
    sum_pair_max = n * paired_term
    slices = (target_bits + beta - 1) // beta
    beta16_slices = (target_bits + 15) // 16
    return {
        "n": n,
        "target_bits": target_bits,
        "ceil_log2_n": ceil_log2_n,
        "beta": beta,
        "slices": slices,
        "one_slice_max": one_slice_max,
        "one_slice_fits_fp64": one_slice_max <= BINARY64_EXACT_INT_MAX,
        "concat_max": concat_max,
        "concat_fits_fp64": concat_max <= BINARY64_EXACT_INT_MAX,
        "sum_pair_max": sum_pair_max,
        "sum_pair_fits_fp64": sum_pair_max <= BINARY64_EXACT_INT_MAX,
        "sum_pair_overflow": sum_pair_max - BINARY64_EXACT_INT_MAX,
        "sum_pair_max_safe_n": BINARY64_EXACT_INT_MAX // paired_term,
        "unfused_width_k_calls": slices * slices,
        "concat_launches": slices * (slices + 1) // 2,
        "concat_width_k_flops": slices * slices,
        "symmetric_gram_width_k_calls": slices * (slices + 1) // 2,
        "beta16_slices": beta16_slices,
        "beta16_sum_pair_calls": beta16_slices * (beta16_slices + 1) // 2,
        "beta16_sum_pair_fits_fp64": n * ((1 << 17) - 2) ** 2 <= BINARY64_EXACT_INT_MAX,
    }


def symmetric_gram_ozaki(
    mat: list[list[int]], target_bits: int = 102, beta: int | None = None
) -> tuple[list[list[int]], int]:
    """Exact Gram matrix mat @ mat.T using s(s+1)/2 width-K binary64 products.

    Symmetrizes each off-diagonal slice pair in the exact integer accumulator.
    """
    m, k = _shape(mat)
    target_bits = operator.index(target_bits)
    _check(target_bits > 0, "target_bits must be positive")
    if beta is None:
        beta = (53 - (k - 1).bit_length()) // 2
    beta = operator.index(beta)
    _check(beta >= 1, "beta must be positive")
    _check(
        k * ((1 << beta) - 1) ** 2 <= BINARY64_EXACT_INT_MAX,
        "single-slice Gram dot exceeds exact binary64 integer range",
    )
    slices = (target_bits + beta - 1) // beta
    _validate_magnitude(mat, beta, slices)
    planes = _split_signed_slices(mat, beta, slices)
    planes_t = [_transpose(p) for p in planes]
    acc = [[0] * m for _ in range(m)]
    calls = 0
    for i in range(slices):
        diag = _fp64_matmul(planes[i], planes_t[i])
        calls += 1
        scale = 1 << (2 * i * beta)
        for r in range(m):
            for c in range(m):
                acc[r][c] += int(diag[r][c]) * scale
        for j in range(i + 1, slices):
            prod = _fp64_matmul(planes[i], planes_t[j])
            calls += 1
            scale = 1 << ((i + j) * beta)
            for r in range(m):
                for c in range(m):
                    acc[r][c] += (int(prod[r][c]) + int(prod[c][r])) * scale
    return acc, calls


def concat_general_ozaki(
    left: list[list[int]],
    right: list[list[int]],
    target_bits: int = 102,
    beta: int | None = None,
) -> tuple[list[list[int]], int, int]:
    """Exact general left @ right via s(s+1)/2 concat launches (= s^2 width-K FLOPs).

    Returns (result, launches, width_k_flops).
    """
    m, k = _shape(left)
    k2, n = _shape(right)
    _check(k2 == k, "incompatible matrix shapes")
    target_bits = operator.index(target_bits)
    _check(target_bits > 0, "target_bits must be positive")
    if beta is None:
        beta = (53 - (2 * k - 1).bit_length()) // 2
    beta = operator.index(beta)
    _check(beta >= 1, "beta must be positive")
    _check(
        2 * k * ((1 << beta) - 1) ** 2 <= BINARY64_EXACT_INT_MAX,
        "concat-fused slice dot exceeds exact binary64 integer range",
    )
    slices = (target_bits + beta - 1) // beta
    _validate_magnitude(left, beta, slices)
    _validate_magnitude(right, beta, slices)
    ls = _split_signed_slices(left, beta, slices)
    rs = _split_signed_slices(right, beta, slices)
    acc = [[0] * n for _ in range(m)]
    launches = 0
    width_k_flops = 0
    for i in range(slices):
        diag = _fp64_matmul(ls[i], rs[i])
        launches += 1
        width_k_flops += 1
        scale = 1 << (2 * i * beta)
        for r in range(m):
            for c in range(n):
                acc[r][c] += int(diag[r][c]) * scale
        for j in range(i + 1, slices):
            merged_l = [ls[i][r] + ls[j][r] for r in range(m)]
            merged_r = rs[j] + rs[i]
            cross = _fp64_matmul(merged_l, merged_r)
            launches += 1
            width_k_flops += 2
            scale = 1 << ((i + j) * beta)
            for r in range(m):
                for c in range(n):
                    acc[r][c] += int(cross[r][c]) * scale
    return acc, launches, width_k_flops


def sum_paired_ozaki(
    left: list[list[int]],
    right: list[list[int]],
    target_bits: int = 102,
    beta: int = 16,
) -> tuple[list[list[int]], int]:
    """Exact general left @ right via sum-paired slices with hard overflow guard.

    Rejects any (K, beta) where K * (2^{beta+1} - 2)^2 exceeds 2^{53} - 1.
    """
    m, k = _shape(left)
    k2, n = _shape(right)
    _check(k2 == k, "incompatible matrix shapes")
    target_bits = operator.index(target_bits)
    _check(target_bits > 0, "target_bits must be positive")
    beta = operator.index(beta)
    _check(beta >= 1, "beta must be positive")
    bound = k * ((1 << (beta + 1)) - 2) ** 2
    _check(
        bound <= BINARY64_EXACT_INT_MAX,
        f"sum-paired bound {bound} exceeds 2^53-1 for K={k}, beta={beta}",
    )
    slices = (target_bits + beta - 1) // beta
    _validate_magnitude(left, beta, slices)
    _validate_magnitude(right, beta, slices)
    ls = _split_signed_slices(left, beta, slices)
    rs = _split_signed_slices(right, beta, slices)
    diag_blocks = [_fp64_matmul(ls[i], rs[i]) for i in range(slices)]
    calls = slices
    acc = [[0] * n for _ in range(m)]
    for i in range(slices):
        scale = 1 << (2 * i * beta)
        for r in range(m):
            for c in range(n):
                acc[r][c] += int(diag_blocks[i][r][c]) * scale
    for i in range(slices):
        for j in range(i + 1, slices):
            sl = [[ls[i][r][t] + ls[j][r][t] for t in range(k)] for r in range(m)]
            sr = [[rs[i][t][c] + rs[j][t][c] for c in range(n)] for t in range(k)]
            paired = _fp64_matmul(sl, sr)
            calls += 1
            scale = 1 << ((i + j) * beta)
            for r in range(m):
                for c in range(n):
                    cross = int(paired[r][c]) - int(diag_blocks[i][r][c]) - int(diag_blocks[j][r][c])
                    acc[r][c] += cross * scale
    return acc, calls


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return s, err


def split_word(a: float) -> tuple[float, float]:
    factor = float((1 << 27) + 1)
    c = factor * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a: float, b: float) -> tuple[float, float]:
    product = a * b
    ahi, alo = split_word(a)
    bhi, blo = split_word(b)
    err = ((ahi * bhi - product) + ahi * blo + alo * bhi) + alo * blo
    return product, err


def dd_dot(xs: list[float], ys: list[float]) -> tuple[float, float]:
    hi = 0.0
    lo = 0.0
    for a, b in zip(xs, ys):
        ph, pl = two_prod(a, b)
        sh, sl = two_sum(hi, ph)
        lo = (sl + lo) + pl
        hi, lo = two_sum(sh, lo)
    return hi, lo


def fp64_dot(xs: list[float], ys: list[float]) -> float:
    acc = 0.0
    for a, b in zip(xs, ys):
        acc += a * b
    return acc


def inertia_sign_flip_witnesses() -> dict[str, dict[str, int | float | bool]]:
    """Return exact binary64 dot products where FP64 flips the pivot sign."""
    large = float(1 << 27)
    # Exact sum = -2, binary64 sum = +1 (missed negative pivot).
    dx = [large, large, 1.0, 1.0, 1.0, large, large, 1.0]
    dy = [large, large, -1.0, -1.0, -1.0, -large, -large, 1.0]
    d_exact = sum(int(a) * int(b) for a, b in zip(dx, dy))
    d_fp64 = fp64_dot(dx, dy)
    d_hi, d_lo = dd_dot(dx, dy)

    # Exact sum = +2, binary64 sum = -1 (spurious negative pivot).
    sx = [large, large, 1.0, large, large, 1.0]
    sy = [large, large, 3.0, -large, -large, -1.0]
    s_exact = sum(int(a) * int(b) for a, b in zip(sx, sy))
    s_fp64 = fp64_dot(sx, sy)
    s_hi, s_lo = dd_dot(sx, sy)

    return {
        "missed_negative": {
            "exact": d_exact,
            "fp64": d_fp64,
            "dd": d_hi + d_lo,
            "sign_flipped": d_exact < 0 < d_fp64,
            "dd_exact": (d_hi + d_lo) == d_exact,
        },
        "spurious_negative": {
            "exact": s_exact,
            "fp64": s_fp64,
            "dd": s_hi + s_lo,
            "sign_flipped": s_fp64 < 0 < s_exact,
            "dd_exact": (s_hi + s_lo) == s_exact,
        },
    }


def surplus_round_crossing(
    n: int = JOIN_ORDER_MAX,
    complex_front: bool = False,
    delta_denom: int = DEFAULT_DELTA_DENOM,
) -> dict[str, int | bool]:
    """Largest round count under the supplied (not derived here) budget model: 2^{-104}*rounds*10*(cx+1)*n*(1+2^{-30}) < 1/delta_denom."""
    n = operator.index(n)
    delta_denom = operator.index(delta_denom)
    _check(n > 0 and delta_denom > 0, "n and delta_denom must be positive")
    cx = 1 if complex_front else 0
    rhs = 1 << (104 + 30)

    def ok(rounds: int, fp64: bool) -> bool:
        unit = (1 << (104 - 53)) if fp64 else 1
        lhs = rounds * 10 * (cx + 1) * n * ((1 << 30) + 1) * unit * delta_denom
        return lhs < rhs

    # Largest nonnegative integer satisfying the strict inequality, without a search cap.
    coefficient = 10 * (cx + 1) * n * ((1 << 30) + 1) * delta_denom
    lo = (rhs - 1) // coefficient
    return {
        "n": n,
        "complex": complex_front,
        "fp64_passes_round_1": ok(1, True),
        "dd_max_passing_rounds": lo,
        "dd_first_failing_rounds": lo + 1,
    }
