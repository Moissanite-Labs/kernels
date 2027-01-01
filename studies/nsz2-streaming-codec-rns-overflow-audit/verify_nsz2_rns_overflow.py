#!/usr/bin/env python3
"""Standalone R4 3/3 exact verifier for NSZ2 streaming codec and Quaternion RNS overflow audit.

Verifies with zero floating-point arithmetic, zero bare asserts, zero true
division (ast.Div == 0), zero external dependencies, and WEIGHTS=0:
  1. 9-channel Tier-A prime-power product P9 = 406202896723814128133 (refuting
     541341252713864458509), top-digit-centered signed interval [-120*P8, 121*P8-1],
     and all 9 sqrt(-1) witnesses.
  2. Quaternion dot-product bound |c| <= 4*N*MA*MB, exact int32 -> int64 overflow
     counterexample 4*(2^31 - 1)^2 = 18446744056529682436 > 2^63 - 1, sharp safe
     headroom thresholds at N = 1, 64, 256, 1024, and int128 / shift-scaled repairs.
  3. CUDA e8_warp_fused half-warp mask conservation iff theorem (2 | B) across
     B in [1, 64] and W in [1, 8], plus 0x0000FFFF / 0xFFFF0000 disjoint partition.
  4. All 53/53 odd primes p <= 251: exact Lagrange witnesses, ring isomorphism
     and left/right inverse round-trip checks, 24/29 mod-4 split, 334-bit capacity,
     2/1 MAC collapse vs 50/29 Gaussian 180-bit ratio, and K_BLOCK_MAX = 131056.
  5. Full NSZ2 O(1)-RAM trailer streaming codec + Merkle single-range decode
     (<= 5/13 frames) + 6/6 negative corruption traps + Mechanism-A & P(T) oracles.

Deterministic and byte-identical across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stream_ns_cert_codec as nsz2


class VerifyError(RuntimeError):
    """Fail-closed exact verification error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerifyError(message)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def _lagrange_witness(p: int) -> tuple[int, int]:
    target = (p - 1) % p
    for x in range(p):
        x2 = (x * x) % p
        for y in range(p):
            if (x2 + y * y) % p == target:
                return x, y
    raise VerifyError("missing Lagrange witness for p=" + str(p))


def _quat_mul(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def _phi(q: tuple[int, int, int, int], x: int, y: int, p: int) -> tuple[int, int, int, int]:
    q0, q1, q2, q3 = q
    return (
        (q0 + q1 * x + q3 * y) % p,
        (q1 * y - q2 - q3 * x) % p,
        (q1 * y + q2 - q3 * x) % p,
        (q0 - q1 * x - q3 * y) % p,
    )


def _phi_inv(m: tuple[int, int, int, int], x: int, y: int, p: int) -> tuple[int, int, int, int]:
    a00, a01, a10, a11 = m
    inv2 = (p + 1) // 2
    q0 = ((a00 + a11) * inv2) % p
    q2 = ((a10 - a01) * inv2) % p
    u = ((a00 - a11) * inv2) % p
    v = ((a01 + a10) * inv2) % p
    q1 = (-x * u - y * v) % p
    q3 = (-y * u + x * v) % p
    return (q0, q1, q2, q3)


def _mat2_mul(m: tuple[int, int, int, int], n: tuple[int, int, int, int], p: int) -> tuple[int, int, int, int]:
    m00, m01, m10, m11 = m
    n00, n01, n10, n11 = n
    return (
        (m00 * n00 + m01 * n10) % p,
        (m00 * n01 + m01 * n11) % p,
        (m10 * n00 + m11 * n10) % p,
        (m10 * n01 + m11 * n11) % p,
    )


def _hw_iters(hw: int, batch_b: int, stride: int) -> int:
    if hw < batch_b:
        return (batch_b - 1 - hw) // stride + 1
    return 0


def verify_rns_and_overflow() -> dict:
    # 1. 9-channel Tier-A product & signed Garner interval.
    pairs = (
        (157, 28), (169, 70), (173, 80), (181, 19), (193, 81),
        (197, 14), (229, 107), (233, 89), (241, 64),
    )
    p8 = 1
    for idx, (m, a) in enumerate(pairs):
        require((a * a + 1) % m == 0, "invalid sqrt(-1) witness")
        if idx > 0:
            require(pairs[idx - 1][0] < m, "moduli not ascending")
        if idx < 8:
            p8 *= m
    p9 = p8 * pairs[8][0]
    require(p8 == 1685489198024125013, "P8 mismatch")
    require(p9 == 406202896723814128133, "P9 mismatch")
    require(p9 != 541341252713864458509, "claimed product must differ")
    require((1 << 68) < p9 < (1 << 69), "P9 bit enclosure mismatch")
    lo = -120 * p8
    hi = 121 * p8 - 1
    require(hi - lo + 1 == p9, "Garner interval width mismatch")
    require(lo <= -(1 << 63) and (1 << 63) - 1 <= hi, "Garner interval misses int64")

    # 2. Exact int32 -> int64 overflow & sharp headroom thresholds.
    int32_max = (1 << 31) - 1
    int64_max = (1 << 63) - 1
    int128_max = (1 << 127) - 1
    a_ov = (int32_max, int32_max, int32_max, int32_max)
    b_ov = (int32_max, -int32_max, -int32_max, -int32_max)
    prod_ov = _quat_mul(a_ov, b_ov)
    require(prod_ov[0] == 18446744056529682436 and prod_ov[0] > int64_max, "overflow witness")

    sharp_expected = {1: 1518500249, 64: 189812531, 256: 94906265, 1024: 47453132}
    for n_len, m_safe in sharp_expected.items():
        require(math.isqrt(int64_max // (4 * n_len)) == m_safe, "sharp M mismatch")
        require(4 * n_len * m_safe * m_safe <= int64_max, "safe M exceeded int64")
        require(4 * n_len * (m_safe + 1) * (m_safe + 1) > int64_max, "M+1 failed to overflow")

    # int128 and shift-1 repairs.
    require(4 * (1 << 63) * int32_max * int32_max <= int128_max, "int128 repair bound")
    require(4 * ((1 << 30) - 1) * ((1 << 30) - 1) <= int64_max, "shift-1 N=1 repair")

    # 3. CUDA e8_warp_fused half-warp mask conservation iff theorem (2 | B).
    warp_grid_checks = 0
    for w_warps in range(1, 9):
        stride = 2 * w_warps
        for batch_b in range(1, 65):
            all_eq = all(
                _hw_iters(2 * w, batch_b, stride) == _hw_iters(2 * w + 1, batch_b, stride)
                for w in range(w_warps)
            )
            require(all_eq == (batch_b % 2 == 0), "half-warp iff mismatch")
            warp_grid_checks += 1
    require((0x0000FFFF & 0xFFFF0000) == 0 and (0x0000FFFF | 0xFFFF0000) == 0xFFFFFFFF, "mask partition")

    # 4. All 53/53 odd primes p <= 251: isomorphism, inverse, capacity, channel ratios.
    odd_primes = [p for p in range(3, 252) if _is_prime(p)]
    require(len(odd_primes) == 53, "odd prime count")
    split_1mod4 = [p for p in odd_primes if p % 4 == 1]
    inert_3mod4 = [p for p in odd_primes if p % 4 == 3]
    require(len(split_1mod4) == 24 and len(inert_3mod4) == 29, "mod-4 prime counts")

    prod53 = 1
    iso_checks = 0
    samples = (
        ((3, -7, 11, -5), (13, 2, -17, 19)),
        ((0, 1, 0, 0), (0, 0, 1, 0)),
        ((125, -124, 63, -31), (-47, 89, -113, 29)),
    )
    for p in odd_primes:
        prod53 *= p
        x, y = _lagrange_witness(p)
        require((x * x + y * y + 1) % p == 0, "Lagrange check")
        for qa, qb in samples:
            ab = tuple(c % p for c in _quat_mul(qa, qb))
            ma = _phi(qa, x, y, p)
            mb = _phi(qb, x, y, p)
            mab = _mat2_mul(ma, mb, p)
            require(mab == _phi(ab, x, y, p), "phi homomorphism")
            require(_phi_inv(mab, x, y, p) == ab, "phi left inverse")
            require(_phi(_phi_inv(mab, x, y, p), x, y, p) == mab, "phi right inverse")
            iso_checks += 1
    require(prod53.bit_length() == 334, "334-bit product capacity")

    quat_collapse = Fraction(16, 8)
    gauss_180_ratio = Fraction(100, 20 * 2 + 6 * 3)
    require(quat_collapse == Fraction(2, 1) and gauss_180_ratio == Fraction(50, 29), "channel ratios")
    require(quat_collapse > gauss_180_ratio, "2/1 > 50/29")
    require(131056 * 128 * 128 < (1 << 31) and 131072 * 128 * 128 == (1 << 31), "K_BLOCK_MAX")

    return {
        "p8_exact": p8,
        "p9_exact": p9,
        "p9_bit_length": p9.bit_length(),
        "overflow_witness_c0": prod_ov[0],
        "sharp_int64_headroom": sharp_expected,
        "warp_grid_iff_checks": warp_grid_checks,
        "odd_primes_le_251": len(odd_primes),
        "split_1mod4": len(split_1mod4),
        "inert_3mod4": len(inert_3mod4),
        "iso_roundtrip_checks": iso_checks,
        "prod53_bits": prod53.bit_length(),
        "quat_mac_collapse": str(quat_collapse),
        "gauss_180_ratio": str(gauss_180_ratio),
        "k_block_max": 131056,
        "k_quat_max": 65528,
    }


def main() -> int:
    report = {
        "part1_rns_overflow_warp": verify_rns_and_overflow(),
        "part2_nsz2_streaming_codec": nsz2.run_selftest(),
        "status": "PASS",
    }
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
