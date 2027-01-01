#!/usr/bin/env python3
"""Independent exact Python verifier for 1-cycle nonlinear rol_k SRAM swizzle
optimality.

Constraints enforced:
  - Pure Python stdlib only (`int`, `math`, `itertools`, `json`).
  - Zero floats, zero bare `assert` statements (explicit `require()` helper).
  - Byte-identical stdout across `-I -B`, `-I -O -B`, and `-I -B -W error`.

Independently certifies:
  1. Pillar A (Euler-Knut Vik Even-2m Nonlinear Impossibility):
     Exhaustive permutation checks at n = 2, 4, 6 (0 3-axis transversals) +
     exact Gauss sum identity sum_{i<2m} i == m (mod 2m) for m = 1..200.
  2. Pillar B (Affine-2^k Wall & Linear gcd(n, 6) = 1 Criterion):
     Exact linear 4-axis existence iff gcd(n, 6) = 1 across n = 2..64;
     exhaustive odd-slope census over all 2^(2k-2) pairs for k = 2..6 (n = 4..64)
     proving max(diag, anti) >= 4 always, with exact winner counts.
  3. Pillar C (Universal 1-Cycle Nonlinear rol_k (1,1,2,2) Breakthrough & n=32 Pareto):
     Exhaustive 4-axis check of (c + rol_k(r, 1)) mod 2^k == (1, 1, 2, 2) for all
     k = 2..8 (n = 4..256), bijection + inverse verification, and exhaustive 6-pattern
     (row, col, diag, anti, 8x4, 4x8) audit on n = 32 proving strict Pareto dominance
     of (c + rol_5(r, 2)) & 31 over both GPU XOR (c ^ r) and affine (c + 3r) & 31.
"""
from __future__ import annotations

from itertools import permutations
import json
import math
import sys


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def rol_k(r: int, s: int, k: int) -> int:
    mask = (1 << k) - 1
    r &= mask
    s %= k
    return ((r << s) | (r >> (k - s))) & mask


def ror_k(x: int, s: int, k: int) -> int:
    return rol_k(x, k - (s % k), k)


def max_fiber(vals: list[int]) -> int:
    counts: dict[int, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.values())


def swizzle_4axis(n: int, fn) -> tuple[int, int, int, int]:
    mr = max(max_fiber([fn(r, c) % n for c in range(n)]) for r in range(n))
    mc = max(max_fiber([fn(r, c) % n for r in range(n)]) for c in range(n))
    md = max(max_fiber([fn(r, (r - d) % n) % n for r in range(n)]) for d in range(n))
    ma = max(max_fiber([fn(r, (s - r) % n) % n for r in range(n)]) for s in range(n))
    return (mr, mc, md, ma)


def swizzle_2d_tile(n: int, fn, th: int, tw: int) -> int:
    worst = 0
    for r0 in range(n):
        for c0 in range(n):
            vals = [fn((r0 + dr) % n, (c0 + dc) % n) % n for dr in range(th) for dc in range(tw)]
            m = max_fiber(vals)
            if m > worst:
                worst = m
    return worst


def verify_pillar_a_euler_nonlinear() -> dict[str, object]:
    for m in range(1, 201):
        n = 2 * m
        s = sum(range(n))
        require(2 * s == n * (n - 1), f"Gauss sum fail at n={n}")
        require(s % n == m and m != 0, f"Euler parity obstruction fail at n={n}")

    exhaust = {}
    for n in (2, 4, 6):
        diag_hits = 0
        anti_hits = 0
        for p in permutations(range(n)):
            if len({(r - p[r]) % n for r in range(n)}) == n:
                diag_hits += 1
            if len({(r + p[r]) % n for r in range(n)}) == n:
                anti_hits += 1
        require(diag_hits == 0 and anti_hits == 0, f"even transversal found at n={n}")
        exhaust[str(n)] = {"diag_transversals": diag_hits, "anti_transversals": anti_hits}

    return {
        "gauss_even_parity_checked_m": "1..200",
        "exhaustive_even_transversals": exhaust,
    }


def verify_pillar_b_affine_wall() -> dict[str, object]:
    # Linear 4-axis iff gcd(n, 6) == 1 across n = 2..64
    for n in range(2, 65):
        exists = any(
            math.gcd(a, n) == 1
            and math.gcd(b, n) == 1
            and math.gcd(a - b, n) == 1
            and math.gcd(a + b, n) == 1
            for a in range(n)
            for b in range(n)
        )
        require(exists == (math.gcd(n, 6) == 1), f"gcd(n,6)=1 mismatch at n={n}")

    # Exhaustive power-of-2 affine ceiling k = 2..6 (n = 4..64)
    pow2_stats = {}
    for k in range(2, 7):
        n = 1 << k
        min_worst = n
        winners = 0
        for a in range(1, n, 2):
            for b in range(1, n, 2):
                require(((a + b) % 4 == 0) or ((a - b) % 4 == 0), "consecutive even div-4 failed")
                d_c = math.gcd(a + b, n)
                a_c = math.gcd(a - b, n)
                w = d_c if d_c >= a_c else a_c
                require(w >= 4, f"affine beat 4 at n={n} ({a},{b})")
                if w < min_worst:
                    min_worst = w
                    winners = 1
                elif w == min_worst:
                    winners += 1
        expected = (n * n) // 4 if n == 4 else (n * n) // 8
        require(min_worst == 4 and winners == expected, f"affine ceiling mismatch at n={n}")
        pow2_stats[str(n)] = {"min_worst_diag": min_worst, "optimal_odd_pairs": winners}

    return {
        "linear_4axis_iff_gcd_n_6_range": "2..64",
        "power_of_2_affine_ceiling": pow2_stats,
    }


def verify_pillar_c_rolk_breakthrough() -> dict[str, object]:
    # Universal rol_k(r, 1) bijection + exact (1, 1, 2, 2) for k = 2..8 (n = 4..256)
    rol1_pow2 = {}
    for k in range(2, 9):
        n = 1 << k
        for r in range(n):
            y = rol_k(r, 1, k)
            require(0 <= y < n and ror_k(y, 1, k) == r, f"rol1 inverse fail k={k}, r={r}")
        ax = swizzle_4axis(n, lambda r, c, kk=k: (c + rol_k(r, 1, kk)) & ((1 << kk) - 1))
        require(ax == (1, 1, 2, 2), f"rol1 4-axis != (1,1,2,2) at n={n}: got {ax}")
        rol1_pow2[str(n)] = list(ax)

    # Full 6-pattern exact audit on n = 32 (NVIDIA SM_86 warp width)
    maps = {
        "none_c": lambda r, c: c,
        "xor_c_xor_r": lambda r, c: c ^ r,
        "affine_c_plus_3r": lambda r, c: (c + 3 * r) & 31,
        "rol1_c_plus_rol5_1": lambda r, c: (c + rol_k(r, 1, 5)) & 31,
        "rol2_c_plus_rol5_2": lambda r, c: (c + rol_k(r, 2, 5)) & 31,
        "rol3_c_plus_rol5_3": lambda r, c: (c + rol_k(r, 3, 5)) & 31,
    }
    expected_32 = {
        "none_c": (1, 32, 1, 1, 8, 4),
        "xor_c_xor_r": (1, 1, 32, 32, 4, 4),
        "affine_c_plus_3r": (1, 1, 4, 2, 2, 3),
        "rol1_c_plus_rol5_1": (1, 1, 2, 2, 3, 4),
        "rol2_c_plus_rol5_2": (1, 1, 2, 2, 2, 3),
        "rol3_c_plus_rol5_3": (1, 1, 2, 2, 3, 2),
    }
    sram32 = {}
    for name, fn in maps.items():
        ax = swizzle_4axis(32, fn)
        t8x4 = swizzle_2d_tile(32, fn, 8, 4)
        t4x8 = swizzle_2d_tile(32, fn, 4, 8)
        got = ax + (t8x4, t4x8)
        require(got == expected_32[name], f"n=32 profile mismatch for {name}: {got} vs {expected_32[name]}")
        sram32[name] = {
            "row": got[0],
            "col": got[1],
            "diag": got[2],
            "anti": got[3],
            "tile_8x4": got[4],
            "tile_4x8": got[5],
        }

    # Explicit strict Pareto dominance checks for rol2 vs XOR and vs affine_c_plus_3r
    r2 = expected_32["rol2_c_plus_rol5_2"]
    rx = expected_32["xor_c_xor_r"]
    ra = expected_32["affine_c_plus_3r"]
    require(all(a <= b for a, b in zip(r2, rx)) and any(a < b for a, b in zip(r2, rx)), "rol2 fails Pareto vs XOR")
    require(all(a <= b for a, b in zip(r2, ra)) and any(a < b for a, b in zip(r2, ra)), "rol2 fails Pareto vs affine")

    # Aligned 8x4 conflict freedom (1-way!) for rol2 (all r0 in {0,8,16,24}, all c0 in 0..31)
    # and aligned 4x8 conflict freedom (1-way!) for rol3 (all r0 = 4*q, all c0 in 0..31)
    for q in range(4):
        for c0 in range(32):
            vals = [maps["rol2_c_plus_rol5_2"]((8 * q + dr) % 32, (c0 + dc) % 32) % 32 for dr in range(8) for dc in range(4)]
            require(max_fiber(vals) == 1, f"rol2 aligned 8x4 failed at q={q}, c0={c0}")
    for q in range(8):
        for c0 in range(32):
            vals = [maps["rol3_c_plus_rol5_3"]((4 * q + dr) % 32, (c0 + dc) % 32) % 32 for dr in range(4) for dc in range(8)]
            require(max_fiber(vals) == 1, f"rol3 aligned 4x8 failed at q={q}, c0={c0}")

    return {
        "rol1_exact_1122_powers_of_2": rol1_pow2,
        "sram32_6pattern_profiles": sram32,
        "rol2_strictly_dominates_xor": True,
        "rol2_strictly_dominates_affine_c_plus_3r": True,
        "rol2_aligned_8x4_1way_all_blocks": True,
        "rol3_aligned_4x8_1way_all_blocks": True,
    }


def main() -> int:
    summary = {
        "status": "PASS",
        "pillar_A_euler_even_impossibility": verify_pillar_a_euler_nonlinear(),
        "pillar_B_affine_pow2_wall": verify_pillar_b_affine_wall(),
        "pillar_C_rolk_nonlinear_breakthrough": verify_pillar_c_rolk_breakthrough(),
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
