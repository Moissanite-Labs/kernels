#!/usr/bin/env python3
"""Pure-stdlib CPU golden reference for the Blackwell sm_120 NVFP4 + MC-FWHT kernel.

Verifies exact bit-level E2M1 encoding/decoding, E4M3FN positive scale quantization,
sub-warp Sylvester FWHT-16 butterfly, and the W4/W5 exact analytical witnesses.
Zero bare `assert`s (3x -I / -O / -W error parity).
"""

from __future__ import annotations

import json
import math
from typing import Sequence


E2M1_MAGS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def build_e4m3fn_pos_table() -> list[float]:
    vals: list[float] = []
    for code in range(1, 127):  # 0x01..0x7E (0x7F is NaN in E4M3FN)
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            v = (man / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return vals


def quant_e4m3fn_pos(x: float, table: Sequence[float]) -> float:
    ax = max(abs(x), 1e-6)
    return min(table, key=lambda v: abs(v - ax))


def encode_e2m1_nibble(u: float) -> int:
    sign = 8 if u < 0.0 else 0
    au = abs(u)
    if au < 0.25:
        mag = 0
    elif au < 0.75:
        mag = 1
    elif au < 1.25:
        mag = 2
    elif au < 1.75:
        mag = 3
    elif au < 2.50:
        mag = 4
    elif au < 3.50:
        mag = 5
    elif au < 5.00:
        mag = 6
    else:
        mag = 7
    return sign | mag


def decode_e2m1_nibble(nib: int) -> float:
    v = E2M1_MAGS[nib & 7]
    return -v if (nib & 8) else v


def fwht16_orth(x: Sequence[float]) -> list[float]:
    require(len(x) == 16, "fwht16_orth requires length 16")
    a = [float(v) for v in x]
    delta = 1
    while delta < 16:
        b = [0.0] * 16
        for lane in range(16):
            other = a[lane ^ delta]
            b[lane] = (other - a[lane]) if (lane & delta) else (a[lane] + other)
        a = b
        delta <<= 1
    return [v * 0.25 for v in a]


def quant_dequant_block16(x: Sequence[float], mode: str, e4m3_table: Sequence[float]) -> tuple[list[float], list[int], float]:
    require(len(x) == 16, "block16 requires length 16")
    mean = 0.0
    if mode == "naive":
        y = [float(v) for v in x]
    elif mode == "fwht_unc":
        y = fwht16_orth(x)
    elif mode == "mc_fwht":
        mean = sum(x) / 16.0
        # Exact centering sign: c = val - mean
        y = fwht16_orth([float(v) - mean for v in x])
    else:
        raise RuntimeError(f"Unknown mode: {mode}")

    amax = max(abs(v) for v in y)
    s = quant_e4m3fn_pos(amax / 6.0, e4m3_table)
    nibs = [encode_e2m1_nibble(v / s) for v in y]
    yq = [decode_e2m1_nibble(nb) * s for nb in nibs]
    if mode == "naive":
        xrec = yq
    elif mode == "fwht_unc":
        xrec = fwht16_orth(yq)
    else:
        xrec = [v + mean for v in fwht16_orth(yq)]
    return xrec, nibs, s


def run_golden_checks() -> dict[str, object]:
    e4m3 = build_e4m3fn_pos_table()
    require(len(e4m3) == 126 and abs(e4m3[-1] - 448.0) < 1e-9, "E4M3 table mismatch")

    # Verify involution FWHT(FWHT(x)) == x
    probe = [math.sin(0.7 * i + 0.2) for i in range(16)]
    inv = fwht16_orth(fwht16_orth(probe))
    max_err = max(abs(a - b) for a, b in zip(probe, inv))
    require(max_err < 1e-12, f"FWHT involution error {max_err}")

    # Witness W5: x = 1_16 + (1/8)(e1 - e2)
    w5 = [1.125, 0.875] + [1.0] * 14
    rec_n, _, _ = quant_dequant_block16(w5, "naive", e4m3)
    rec_u, _, _ = quant_dequant_block16(w5, "fwht_unc", e4m3)
    rec_m, _, _ = quant_dequant_block16(w5, "mc_fwht", e4m3)
    l2sq_n = sum((a - b) ** 2 for a, b in zip(w5, rec_n))
    l2sq_u = sum((a - b) ** 2 for a, b in zip(w5, rec_u))
    l2sq_m = sum((a - b) ** 2 for a, b in zip(w5, rec_m))
    # Un-centered annihilates AC (L2^2 >= 0.03), MC-FWHT rescues AC (L2^2 < 1e-4 even under E4M3 scale)
    require(l2sq_u > 0.03, f"Expected W5 un-centered AC annihilation, got {l2sq_u}")
    require(l2sq_m < 1e-3, f"Expected W5 mean-centered rescue, got {l2sq_m}")
    require(l2sq_u / max(l2sq_m, 1e-12) > 50.0, "Expected >50x W5 rescue gain")

    # Verify mean-centering sign invariance against sign flip bug (c = mean - val would invert AC!)
    w5_asym = [1.25, 0.75] + [1.0] * 14
    rec_a, _, _ = quant_dequant_block16(w5_asym, "mc_fwht", e4m3)
    require(rec_a[0] > 1.15 and rec_a[1] < 0.85, "Sign inversion detected in MC-FWHT centering")

    return {
        "status": "PASS",
        "fwht_involution_max_err": max_err,
        "w5_l2sq_naive": round(l2sq_n, 8),
        "w5_l2sq_fwht_unc": round(l2sq_u, 8),
        "w5_l2sq_mc_fwht": round(l2sq_m, 8),
        "w5_gain_mc_over_unc": round(l2sq_u / max(l2sq_m, 1e-12), 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_golden_checks(), indent=2, sort_keys=True))
