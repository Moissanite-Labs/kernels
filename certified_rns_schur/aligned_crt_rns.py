"""Exponent-aligned CRT-180 RNS dots, Kulisch bounds, and dropped-bit intervals.

Pure integer standard library implementation.
"""

from __future__ import annotations

import math
import operator

DIGIT_BITS = 38
REDUNDANT_BITS = 9
K_BLOCK_MAX = 131056
TILE_K = 128
MAX_MODULI = 48


def _coprime_descending(candidates: list[int], count: int, avoid: tuple[int, ...] = ()) -> tuple[int, ...]:
    kept: list[int] = []
    for n in candidates:
        if len(kept) == count:
            break
        if all(math.gcd(n, q) == 1 for q in avoid) and all(math.gcd(n, q) == 1 for q in kept):
            kept.append(n)
    return tuple(kept)


def _has_root_of_minus_one(n: int) -> bool:
    return any((x * x + 1) % n == 0 for x in range(n))


REAL_MODULI = _coprime_descending(list(range(256, 1, -1)), 40)
SPLIT_MODULI = _coprime_descending(
    [n for n in range(255, 2, -2) if _has_root_of_minus_one(n)], 22
)
INERT_MODULI = _coprime_descending(list(range(256, 1, -1)), 18, avoid=SPLIT_MODULI)


def _prefix_product(moduli: tuple[int, ...], count: int) -> int:
    prod = 1
    for modulus in moduli[:count]:
        prod *= modulus
    return prod


def choose_moduli(bits: int, complex_: bool = False) -> list[tuple[int, int]]:
    """Select (modulus, kind) plan covering P >= 2^{bits+9} + 2^{bits-11}.

    kind=0 real, kind=1 Gaussian-split (2 channels), kind=2 inert (3 channels).
    """
    bits = operator.index(bits)
    if bits < 1:
        raise ValueError("bits must be positive")
    need = (1 << (bits + REDUNDANT_BITS)) + (1 << max(0, bits + REDUNDANT_BITS - 20))
    if not complex_:
        for count in range(len(REAL_MODULI) + 1):
            if _prefix_product(REAL_MODULI, count) >= need:
                return [(p, 0) for p in REAL_MODULI[:count]]
        raise ValueError(f"real moduli pool cannot cover bits={bits}")
    best: tuple[int, int, int] | None = None
    for a in range(len(SPLIT_MODULI) + 1):
        prod_a = _prefix_product(SPLIT_MODULI, a)
        for b in range(len(INERT_MODULI) + 1):
            if prod_a * _prefix_product(INERT_MODULI, b) >= need:
                cand = (2 * a + 3 * b, a, b)
                if best is None or cand < best:
                    best = cand
                break
    if best is None:
        raise ValueError(f"complex moduli pool cannot cover bits={bits}")
    _, a, b = best
    return [(p, 1) for p in SPLIT_MODULI[:a]] + [(p, 2) for p in INERT_MODULI[:b]]


def plan_summary(bits: int, complex_: bool = False) -> dict[str, int | bool]:
    moduli = choose_moduli(bits, complex_)
    prod = 1
    for p, _kind in moduli:
        prod *= p
    channels = sum(kind + 1 for _p, kind in moduli)
    return {
        "bits": bits,
        "complex": complex_,
        "n_mod": len(moduli),
        "n_chan": channels,
        "product_floor_log2": prod.bit_length() - 1,
        "split_count": sum(1 for _p, k in moduli if k == 1),
        "inert_count": sum(1 for _p, k in moduli if k == 2),
    }


def _validate_moduli(moduli: list[int]) -> list[int]:
    moduli = [operator.index(p) for p in moduli]
    if not moduli:
        raise ValueError("moduli must be nonempty")
    prod = 1
    for p in moduli:
        if p <= 1 or math.gcd(prod, p) != 1:
            raise ValueError("moduli must exceed 1 and be pairwise coprime")
        prod *= p
    return moduli


def crt_signed(residues: list[int], moduli: list[int]) -> tuple[int, int]:
    """Balanced Chinese Remainder reconstruction in (-P/2, P/2]."""
    if len(residues) != len(moduli) or not moduli:
        raise ValueError("residues and moduli must have equal nonzero length")
    moduli = _validate_moduli(moduli)
    modulus = 1
    for p in moduli:
        modulus *= p
    total = 0
    for r, p in zip(residues, moduli):
        cofactor = modulus // p
        total += (operator.index(r) % p) * cofactor * pow(cofactor % p, -1, p)
    value = total % modulus
    if value > modulus // 2:
        value -= modulus
    return value, modulus


def rns_dot(xs: list[int], ys: list[int], moduli: list[int]) -> tuple[int, int]:
    """Exact signed integer dot product with mandatory Cauchy norm gate.

    Refuses the call if ||x||_2 * ||y||_2 >= P / 2 so CRT can never wrap silently.
    """
    if len(xs) != len(ys):
        raise ValueError("vector lengths differ")
    xs = [operator.index(a) for a in xs]
    ys = [operator.index(b) for b in ys]
    moduli = _validate_moduli(moduli)
    prod = math.prod(moduli)
    nx_sq = sum(operator.index(a) * operator.index(a) for a in xs)
    ny_sq = sum(operator.index(b) * operator.index(b) for b in ys)
    # Exact integer check for 2 * sqrt(nx_sq * ny_sq) < prod.
    if 4 * nx_sq * ny_sq >= prod * prod:
        raise ValueError("Cauchy bound is outside (-P/2, P/2)")
    residues: list[int] = []
    for p in moduli:
        acc = 0
        for a, b in zip(xs, ys):
            acc = (acc + (operator.index(a) % p) * (operator.index(b) % p)) % p
        residues.append(acc)
    return crt_signed(residues, moduli)


def kulisch_vs_aligned_bounds(j_max: int = 1 << 24) -> dict[str, int | bool]:
    """Compare aligned 2^{131} dot bound against unaligned binary64 Kulisch floor."""
    sig = (1 << 53) - 1
    aligned_abs = j_max * sig * sig
    one_unaligned = sig * sig * (1 << (971 + 971 + 2148))
    kulisch_sum_max = j_max * one_unaligned
    place_span = 1942 - (-2148)
    return {
        "aligned_two_abs_bits": (2 * aligned_abs).bit_length(),
        "aligned_fits_2_131": 2 * aligned_abs < (1 << 131),
        "rns62_holds_aligned": (1 << 62) > 2 * aligned_abs,
        "rns84_holds_aligned": (1 << 84) > 2 * aligned_abs,
        "unaligned_place_span": place_span,
        "kulisch_product_bits": one_unaligned.bit_length(),
        "kulisch_sum_bits": kulisch_sum_max.bit_length(),
        "kulisch_signed_modulus_bits": (2 * kulisch_sum_max).bit_length(),
        "kulisch_fits_2_4221": (2 * kulisch_sum_max + 1) <= (1 << 4221),
    }


def dropped_bit_interval(values: list[int], grain: int) -> dict[str, int | bool]:
    """Exact center and interval radius for rounding fine-grid ints to multiples of grain."""
    grain = operator.index(grain)
    if grain < 1:
        raise ValueError("grain must be positive")
    quotients = [operator.index(v) // grain for v in values]
    true_sum = sum(operator.index(v) for v in values)
    center = grain * sum(quotients)
    radius = len(values) * (grain - 1)
    return {
        "center": center,
        "true_sum": true_sum,
        "radius": radius,
        "enclosure_holds": abs(true_sum - center) <= radius,
    }


def int32_tile_guard(factor_max: int = 128) -> dict[str, int | bool]:
    """Verify the launched unreduced int8 x int8 -> int32 inner length fits signed int32."""
    signed_max = (1 << 31) - 1
    launched = (K_BLOCK_MAX // TILE_K) * TILE_K
    sq = factor_max * factor_max
    return {
        "launched_step": launched,
        "k_block_max": K_BLOCK_MAX,
        "launched_product": launched * sq,
        "launched_fits_int32": launched * sq <= signed_max,
        "k_block_max_fits_int32": K_BLOCK_MAX * sq <= signed_max,
        "overflow_step": (1 << 17),
        "overflow_step_fits_int32": (1 << 17) * sq <= signed_max,
    }
