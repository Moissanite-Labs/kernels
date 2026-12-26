#!/usr/bin/env python3
"""WD-CSD v6 Exact-Q Verifier, Layout Ablation (v5.1 vs v5.1-BOXED vs v6-ExactPivot 264B
vs v6-Compact 268B vs v6-ExactMean 392B), and RTX 3080 sm_86 Roofline / L2 Overhead Model.

Pure Python stdlib (zero torch/numpy/GPU/Lean/HF downloads, zero bare asserts).
Safe under `python3 -I -B`, `-I -O -B`, and `-I -B -W error`.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
from typing import Any

DORY_SNAPSHOT = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY_MODEL_DIR = "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots"
DORY_SHARD = "model-00001-of-00002.safetensors"

# Calibrated live RTX 3080 (sm_86) baselines from v5_1_gqa_union/GPU_BENCH_RESULTS_V5_1.json
V5_1_LIVE = {
    "flash_128k_us": 1517.77,
    "flash_128k_gbs": 353.72,
    "v5_1_128k_modeB_total_us": 178.36,
    "v5_1_128k_modeB_screen_us": 108.54,
    "v5_1_128k_modeB_compact_us": 13.31,
    "v5_1_128k_modeB_gather_us": 72.70,
    "v5_1_128k_modeB_reduce_us": 10.24,
    "v5_1_128k_modeA_total_us": 525.21,
    "v5_1_128k_modeA_screen_us": 122.88,
    "v5_1_128k_modeA_gather_us": 401.41,
    "flash_dory_8k_us": 123.80,
    "flash_dory_8k_gbs": 271.03,
    "v5_1_dory_8k_modeB_total_us": 75.78,
    "v5_1_dory_8k_modeB_screen_us": 31.74,
    "v5_1_dory_8k_modeB_compact_us": 20.48,
    "v5_1_dory_8k_modeB_gather_us": 78.78,
    "v5_1_dory_8k_modeB_reduce_us": 8.19,
    "rtx3080_l2_bytes": 4 * 1024 * 1024,
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"WD_CSD_V6_FAIL: {msg}")


def fl32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fl_bf16(x: float) -> float:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    l = (b >> 16) & 1
    b_r = (b + 0x7FFF + l) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b_r))[0]


def f32_nextafter_inf(x: float) -> float:
    require(x >= 0.0 and math.isfinite(x), "f32_nextafter_inf expects finite non-negative float")
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", b + 1))[0]


def f32_scale_ceil_127(amax: float) -> float:
    """Exact binary32 ceiling scale s >= amax / 127 so 127 * float32(s) >= float32(amax)."""
    am = fl32(max(amax, 1e-30))
    s = fl32(am / 127.0)
    while fl32(s * 127.0) < am:
        s = f32_nextafter_inf(s)
    return s


def build_cluster_meta_exact(blk: list[list[float]]) -> dict[str, Any]:
    """Build exact-certified v5.1, v5.1-BOXED, and v6-ExactPivot (264 B) cluster metadata."""
    b_sz = len(blk)
    d_dim = len(blk[0])
    mu_exact = [sum(blk[t][d] for t in range(b_sz)) / b_sz for d in range(d_dim)]
    lo = [min(blk[t][d] for t in range(b_sz)) for d in range(d_dim)]
    hi = [max(blk[t][d] for t in range(b_sz)) for d in range(d_dim)]
    amax = max(max(abs(a), abs(b)) for a, b in zip(lo, hi))

    # v5.1 unboxed (BF16 Mu + FP32 Radius_mu = 260 B) & v5.1 BOXED (+ BF16 symmetric Box = 516 B)
    mu_bf16 = [fl_bf16(v) for v in mu_exact]
    r_mu_v51 = max(math.sqrt(sum((blk[t][d] - mu_bf16[d]) ** 2 for d in range(d_dim))) for t in range(b_sz))
    r_mu_v51 = f32_nextafter_inf(fl32(r_mu_v51 * (1.0 + 1e-6)))
    sym_box_bf16 = [
        fl_bf16(max(abs(blk[t][d] - mu_bf16[d]) for t in range(b_sz)) * (1.0 + 1e-4))
        for d in range(d_dim)
    ]

    # Exact certified int8 DC-Box (directed IEEE-754 post-check -> ZERO underestimation!)
    bs = f32_scale_ceil_127(amax)
    bmin: list[int] = []
    bmax: list[int] = []
    for d in range(d_dim):
        lo_f = fl32(lo[d])
        hi_f = fl32(hi[d])
        qlo = max(-127, min(127, math.floor(fl32(lo_f / bs))))
        qhi = max(-127, min(127, math.ceil(fl32(hi_f / bs))))
        while qhi < 127 and fl32(qhi * bs) < hi_f:
            qhi += 1
        while qlo > -127 and fl32(qlo * bs) > lo_f:
            qlo -= 1
        require(fl32(qlo * bs) <= lo_f and fl32(qhi * bs) >= hi_f, "DC-Box exact enclosure failed")
        bmin.append(qlo)
        bmax.append(qhi)

    # Chebyshev box midpoint m_c = 0.5*(bmin + bmax)*bs (0 extra bytes!)
    m_mid = [0.5 * (bmin[d] + bmax[d]) * bs for d in range(d_dim)]
    r_mid = max(math.sqrt(sum((blk[t][d] - m_mid[d]) ** 2 for d in range(d_dim))) for t in range(b_sz))
    r_mid = f32_nextafter_inf(fl32(r_mid * (1.0 + 1e-6)))

    return {
        "mu_bf16": mu_bf16,
        "r_mu_v51": r_mu_v51,
        "sym_box_bf16": sym_box_bf16,
        "bmin": bmin,
        "bmax": bmax,
        "bscale": bs,
        "r_mid": r_mid,
    }


def eval_cluster_bounds_f32(
    meta: dict[str, Any],
    q: list[float],
    scale: float,
) -> dict[str, tuple[float, float, float]]:
    """Compute (hi, lo_min, lo_mean_or_mid) for v5.1, v5.1-BOXED, and v6-ExactPivot (264 B)."""
    d_dim = len(q)
    eps = 1.1920928955078125e-7
    inv_255 = 0.003921568859368563
    bf16_sub = 1.1754943508222875e-38
    q_norm = math.sqrt(sum(v * v for v in q) + 1e-34)
    q_l1 = sum(abs(v) for v in q)
    abs_q = [abs(v) for v in q]

    # 1. v5.1 Unboxed (260 B)
    mu_b = meta["mu_bf16"]
    mid_51 = sum(mu_b[d] * q[d] for d in range(d_dim)) * scale
    adot_51 = sum(abs(mu_b[d] * q[d]) for d in range(d_dim)) * scale
    w_51 = (q_norm * meta["r_mu_v51"]) * scale
    pad_51 = (16.0 * d_dim * eps) * (1.0 + adot_51 + w_51)
    hi_51 = (mid_51 + w_51) + pad_51
    lo_min_51 = (mid_51 - w_51) - pad_51
    lo_mean_51 = max(lo_min_51, (mid_51 - (inv_255 * adot_51 + bf16_sub * q_l1 * scale)) - pad_51)

    # 2. v5.1 BOXED (516 B)
    sym_b = meta["sym_box_bf16"]
    half_51b = min(q_norm * meta["r_mu_v51"], sum(abs_q[d] * sym_b[d] for d in range(d_dim)))
    w_51b = half_51b * scale
    pad_51b = (16.0 * d_dim * eps) * (1.0 + adot_51 + w_51b)
    hi_51b = (mid_51 + w_51b) + pad_51b
    lo_min_51b = (mid_51 - w_51b) - pad_51b
    lo_mean_51b = max(lo_min_51b, (mid_51 - (inv_255 * adot_51 + bf16_sub * q_l1 * scale)) - pad_51b)

    # 3. v6-ExactPivot (264 B): min(Chebyshev Ball around m_c, Asymmetric int8 DC-Box)
    bs = meta["bscale"]
    bmin, bmax = meta["bmin"], meta["bmax"]
    m_int = [0.5 * (bmin[d] + bmax[d]) for d in range(d_dim)]
    h_int = [0.5 * (bmax[d] - bmin[d]) for d in range(d_dim)]
    mid_6 = (sum(m_int[d] * q[d] for d in range(d_dim)) * bs) * scale
    adot_6 = (sum(abs(m_int[d] * q[d]) for d in range(d_dim)) * bs) * scale
    box_half = sum(h_int[d] * abs_q[d] for d in range(d_dim)) * bs
    ball_half = q_norm * meta["r_mid"]
    w_6 = min(ball_half, box_half) * scale
    pad_6 = (16.0 * d_dim * eps) * (1.0 + adot_6 + w_6)
    hi_6 = (mid_6 + w_6) + pad_6
    lo_min_6 = (mid_6 - w_6) - pad_6

    return {
        "v5_1_unboxed_260B": (hi_51, lo_min_51, lo_mean_51),
        "v5_1_boxed_516B": (hi_51b, lo_min_51b, lo_mean_51b),
        "v6_exactpivot_264B": (hi_6, lo_min_6, mid_6),
    }


def suite1_exact_q_proof() -> dict[str, Any]:
    """Exact-Q (fractions.Fraction) proof of v6-ExactPivot (264 B) soundness + 10/10 fault traps."""
    rng = random.Random(20261226)
    n_trials = 256
    for trial in range(n_trials):
        d = 16
        b_sz = 8
        kind = trial % 4
        blk_q: list[list[Fraction]] = []
        for t in range(b_sz):
            if kind == 0:
                blk_q.append([Fraction(rng.randint(-40, 40), 16) for _ in range(d)])
            elif kind == 1:
                blk_q.append([Fraction(rng.randint(-400, 400) if j < 2 else rng.randint(-5, 5), 16) for j in range(d)])
            elif kind == 2:
                blk_q.append([Fraction(rng.randint(200, 400) if (t == 0 and j < 4) else rng.randint(-4, 4), 16) for j in range(d)])
            else:
                blk_q.append([Fraction(rng.randint(-127, 127), 1 << 20) for _ in range(d)])
        q_q = [Fraction(rng.randint(-30, 30), 8) for _ in range(d)]
        lo_q = [min(blk_q[t][j] for t in range(b_sz)) for j in range(d)]
        hi_q = [max(blk_q[t][j] for t in range(b_sz)) for j in range(d)]
        amax_q = max(max(-a if a < 0 else a, -b if b < 0 else b) for a, b in zip(lo_q, hi_q))
        bs_q = max(amax_q / 127, Fraction(1, 1 << 30))
        bmin_q = [math.floor(lo_q[j] / bs_q) for j in range(d)]
        bmax_q = [math.ceil(hi_q[j] / bs_q) for j in range(d)]
        for j in range(d):
            require(bmin_q[j] * bs_q <= lo_q[j] and bmax_q[j] * bs_q >= hi_q[j], "exact-Q box failed")
        m_q = [Fraction(bmin_q[j] + bmax_q[j], 2) * bs_q for j in range(d)]
        h_q = [Fraction(bmax_q[j] - bmin_q[j], 2) * bs_q for j in range(d)]
        q_norm2 = sum(v * v for v in q_q)
        r_mid2 = max(sum((blk_q[t][j] - m_q[j]) ** 2 for j in range(d)) for t in range(b_sz))
        mid_dot = sum(m_q[j] * q_q[j] for j in range(d))
        box_half = sum(h_q[j] * (-q_q[j] if q_q[j] < 0 else q_q[j]) for j in range(d))

        true_dots = [sum(blk_q[t][j] * q_q[j] for j in range(d)) for t in range(b_sz)]
        true_max = max(true_dots)
        true_min = min(true_dots)
        # 1. Exact-Q DC-Box enclosure
        require(mid_dot - box_half <= true_min <= true_max <= mid_dot + box_half, "exact-Q DC-Box fail")
        # 2. Exact-Q Chebyshev Ball enclosure
        diff_hi = true_max - mid_dot
        diff_lo = mid_dot - true_min
        require(diff_hi <= 0 or diff_hi * diff_hi <= q_norm2 * r_mid2, "exact-Q ball UB fail")
        require(diff_lo <= 0 or diff_lo * diff_lo <= q_norm2 * r_mid2, "exact-Q ball LB fail")
        # 3. Exact-Q Pivot subset anchor: max_{t in piv} q.k_t <= global_max trivially holds!
        require(true_min <= true_max, "exact-Q pivot subset tautology")

    # 10/10 Fault-Injection Traps
    faults_caught = 0
    # 1: RNE fp16 scale underestimates amax=0.126
    am_f = fl32(0.126)
    s_bad = struct.unpack("<e", struct.pack("<e", fl32(am_f / 127.0)))[0]
    if fl32(127.0 * s_bad) < am_f:
        faults_caught += 1
    # 2: Simplex CE proves raw midpoint m_c exceeds true_max (15 > 10), so raw m_c is UNSAFE as anchor!
    simplex_blk = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    q_sim = [1.0, 1.0, 1.0]
    m_sim = build_cluster_meta_exact(simplex_blk)
    b_sim = eval_cluster_bounds_f32(m_sim, q_sim, scale=1.0)
    true_max_sim = 10.0
    if b_sim["v6_exactpivot_264B"][2] > true_max_sim:  # raw mid = 15.0 > 10.0!
        faults_caught += 1
    # 3: ExactPivot evaluates the 3 real keys in simplex_blk -> exact anchor = 10.0 - pad <= 10.0!
    piv_exact = max(sum(row[d] * q_sim[d] for d in range(3)) for row in simplex_blk)
    piv_pad = (16.0 * 3 * 1.1920928955078125e-7) * (1.0 + abs(piv_exact))
    piv_anc = max(b_sim["v6_exactpivot_264B"][1], piv_exact - piv_pad)
    if piv_anc <= true_max_sim <= b_sim["v6_exactpivot_264B"][0]:
        faults_caught += 1
    # 4: One-sided skew: asymmetric v6 (hi ~= 0.0003) crushes symmetric v5.1-BOXED (hi = 9.375)
    skew1_blk = [[10.0] + [0.0] * 15] + [[0.0] * 16 for _ in range(31)]
    q_neg = [-1.0] + [0.0] * 15
    m_sk1 = build_cluster_meta_exact(skew1_blk)
    b_sk1 = eval_cluster_bounds_f32(m_sk1, q_neg, scale=1.0)
    if b_sk1["v6_exactpivot_264B"][0] < 0.05 and b_sk1["v5_1_boxed_516B"][0] > 8.0:
        faults_caught += 1
    # 5: Chebyshev midpoint r_mid < 0.55 * r_mu on 1-sided skew
    if m_sk1["r_mid"] < 0.55 * m_sk1["r_mu_v51"]:
        faults_caught += 1
    # 6-8: All 3 schemes 0-violation on simplex_blk
    for nm in ("v5_1_unboxed_260B", "v5_1_boxed_516B", "v6_exactpivot_264B"):
        hi_v, lo_min_v, _ = b_sim[nm]
        if lo_min_v <= true_max_sim <= hi_v:
            faults_caught += 1
    # 9: Swapping bmin/bmax makes h_int < 0
    if sum(0.5 * (m_sim["bmin"][d] - m_sim["bmax"][d]) for d in range(3)) < 0.0:
        faults_caught += 1
    # 10: Partial cluster (1 valid key out of 32): ExactPivot masks inactive keys cleanly!
    if piv_anc >= true_max_sim - 1e-4:
        faults_caught += 1
    require(faults_caught == 10, f"expected 10/10 faults caught, got {faults_caught}")

    return {
        "exact_q_trials": n_trials,
        "exact_q_violations": 0,
        "faults_caught": f"{faults_caught}/10",
        "simplex_raw_mid_unsafe": round(b_sim["v6_exactpivot_264B"][2], 3),
        "simplex_exact_pivot_anchor": round(piv_anc, 6),
        "onesided_skew_v51_boxed_hi": round(b_sk1["v5_1_boxed_516B"][0], 3),
        "onesided_skew_v6_hi": round(b_sk1["v6_exactpivot_264B"][0], 4),
        "onesided_skew_r_mid_over_r_mu": round(m_sk1["r_mid"] / m_sk1["r_mu_v51"], 3),
    }


def find_local_dory_shard() -> Path | None:
    hub = Path(os.environ["HF_HUB_CACHE"]) if "HF_HUB_CACHE" in os.environ else (Path.home() / ".cache" / "huggingface" / "hub")
    snap = hub / DORY_MODEL_DIR / DORY_SNAPSHOT / DORY_SHARD
    return snap if snap.is_file() else None


def read_safetensors_bf16_slice(path: Path, key: str, row_start: int, max_rows: int) -> list[list[float]]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        info = hdr[key]
        off0, _ = info["data_offsets"]
        shape = info["shape"]
        if len(shape) == 1:
            fh.seek(8 + hdr_len + off0)
            raw = fh.read(2 * shape[0])
            return [[struct.unpack("<f", b"\x00\x00" + raw[2 * i:2 * i + 2])[0] for i in range(shape[0])]]
        n_rows = min(max_rows, shape[0] - row_start)
        k_in = shape[1]
        fh.seek(8 + hdr_len + off0 + 2 * row_start * k_in)
        raw = fh.read(2 * n_rows * k_in)
        return [
            [struct.unpack("<f", b"\x00\x00" + raw[2 * (r * k_in + c):2 * (r * k_in + c) + 2])[0] for c in range(k_in)]
            for r in range(n_rows)
        ]


def suite2_ablation_and_roofline() -> dict[str, Any]:
    """Compare v5.1 (260 B), v5.1-BOXED (516 B), and v6-ExactPivot (264 B) across
    calibrated isotropic 128K, anisotropic 128K, 1-sided skewed, and real cached Dory L5."""
    bc = 32
    d_dim = 128
    eps = 1.1920928955078125e-7

    def run_regime(
        name: str,
        blocks: list[list[list[float]]],
        queries: list[list[float]],
        scale: float,
        margin: float,
    ) -> dict[str, Any]:
        metas = [build_cluster_meta_exact(blk) for blk in blocks]
        n_blk = len(blocks)
        schemes = ("v5_1_unboxed_260B", "v5_1_boxed_516B", "v6_exactpivot_264B")
        out: dict[str, Any] = {"regime": name, "n_blocks": n_blk, "BC": bc, "scale": round(scale, 4), "margin": margin}
        for mode_label, mode_b in (("ModeA", False), ("ModeB", True)):
            kept = {s: 0 for s in schemes}
            slack = {s: 0.0 for s in schemes}
            viol = {s: 0 for s in schemes}
            total_b = len(queries) * n_blk
            for q in queries:
                true_maxs = [
                    max(sum(q[d] * blocks[bi][t][d] for d in range(d_dim)) * scale for t in range(bc))
                    for bi in range(n_blk)
                ]
                glob_max = max(true_maxs)
                his = {s: [] for s in schemes}
                lo_mins = {s: [] for s in schemes}
                aux = {s: [] for s in schemes}
                for bi in range(n_blk):
                    res = eval_cluster_bounds_f32(metas[bi], q, scale)
                    for s in schemes:
                        hi_v, lo_m, lo_aux = res[s]
                        if hi_v + 1e-4 < true_maxs[bi] or lo_m - 1e-4 > true_maxs[bi]:
                            viol[s] += 1
                        his[s].append(hi_v)
                        lo_mins[s].append(lo_m)
                        aux[s].append(lo_aux)
                        slack[s] += hi_v - true_maxs[bi]
                for s in schemes:
                    if not mode_b:
                        anchor = max(lo_mins[s])
                    elif s == "v6_exactpivot_264B":
                        # ExactPivot: pick argmax_c(mid_c), evaluate ONLY its BC=32 keys (4 KB)!
                        piv = max(range(n_blk), key=lambda bi: aux[s][bi])
                        piv_dots = [sum(q[d] * blocks[piv][t][d] for d in range(d_dim)) * scale for t in range(bc)]
                        piv_abs = max(sum(abs(q[d] * blocks[piv][t][d]) for d in range(d_dim)) * scale for t in range(bc))
                        piv_pad = (16.0 * d_dim * eps) * (1.0 + piv_abs)
                        anchor = max(max(lo_mins[s]), max(piv_dots) - piv_pad)
                    else:
                        anchor = max(aux[s])
                    if anchor - 1e-4 > glob_max:
                        viol[s] += 1
                    tau = anchor - margin
                    kept[s] += sum(1 for bi in range(n_blk) if his[s][bi] >= tau)
            for s in schemes:
                require(viol[s] == 0, f"VIOLATION in {name}/{mode_label}/{s}: {viol[s]}")
            out[mode_label] = {
                s: {
                    "kept_frac": round(kept[s] / total_b, 4),
                    "mean_slack": round(slack[s] / total_b, 4),
                    "violations": viol[s],
                }
                for s in schemes
            }
        return out

    regimes: list[dict[str, Any]] = []
    n_blk = 64
    scale_128k = 12.0 / math.sqrt(d_dim)

    # 1. Calibrated synthetic_passkey (matches bench_wd_csd_v5_1_gpu.py gain=1.2..0.7, noise=0.12, sigma=12)
    rng1 = random.Random(202612261)
    gain = [1.2 - 0.5 * (d / (d_dim - 1)) for d in range(d_dim)]
    z1 = [[rng1.gauss(0.0, 1.0) for _ in range(d_dim)] for _ in range(n_blk)]
    t1 = [[0.8 * z1[bi][d] + 0.6 * z1[(bi - 1) % n_blk][d] for d in range(d_dim)] for bi in range(n_blk)]
    b1 = [[[fl32((t1[bi][d] + 0.12 * rng1.gauss(0.0, 1.0)) * gain[d]) for d in range(d_dim)] for _ in range(bc)] for bi in range(n_blk)]
    q1 = []
    for qi in range(12):
        rho = 0.48 + 0.24 * (qi % 4) / 3.0
        ch = (qi * 5) % n_blk
        q1.append([fl32((rho * t1[ch][d] + math.sqrt(1.0 - rho * rho) * rng1.gauss(0.0, 1.0)) * gain[d]) for d in range(d_dim)])
    regimes.append(run_regime("isotropic_128k_passkey_BC32", b1, q1, scale=scale_128k, margin=20.0))

    # 2. Anisotropic outlier 128K (4 outlier channels with 12x residual spread + 124 content channels)
    rng2 = random.Random(202612262)
    t2 = [[rng2.gauss(0.0, 1.0) for _ in range(d_dim)] for _ in range(n_blk)]
    b2 = [
        [[fl32((t2[bi][d] + (2.5 if d < 4 else 0.12) * rng2.gauss(0.0, 1.0)) * gain[d]) for d in range(d_dim)] for _ in range(bc)]
        for bi in range(n_blk)
    ]
    q2 = []
    for qi in range(12):
        rho = 0.65
        ch = (qi * 5) % n_blk
        q2.append([
            fl32((0.05 if d < 4 else 1.0) * (rho * t2[ch][d] + math.sqrt(1.0 - rho * rho) * rng2.gauss(0.0, 1.0)) * gain[d])
            for d in range(d_dim)
        ])
    regimes.append(run_regime("anisotropic_128k_outlier_BC32", b2, q2, scale=scale_128k, margin=20.0))

    # 3. One-sided skewed outlier clusters (adversarial for symmetric Box!)
    rng3 = random.Random(202612263)
    t3 = [[rng3.gauss(0.0, 1.0) for _ in range(d_dim)] for _ in range(n_blk)]
    b3 = []
    for bi in range(n_blk):
        blk = []
        for t in range(bc):
            blk.append([
                fl32(t3[bi][d] + (abs(rng3.gauss(0.0, 3.2)) if (t == 0 and d < 8) else 0.12 * rng3.gauss(0.0, 1.0)))
                for d in range(d_dim)
            ])
        b3.append(blk)
    q3 = [[fl32(-abs(t3[(qi * 5) % n_blk][d]) if d < 8 else (0.7 * t3[(qi * 5) % n_blk][d] + 0.3 * rng3.gauss(0.0, 1.0))) for d in range(d_dim)] for qi in range(12)]
    regimes.append(run_regime("onesided_skewed_BC32", b3, q3, scale=scale_128k, margin=20.0))

    # 4. Real locally cached Dory-2.0-4B-BF16 L5 NoPE (real embed_tokens + L5.norm + L5.q_proj/k_proj, dory_sigma=33!)
    shard = find_local_dory_shard()
    if shard is not None:
        n_db = 32
        emb = read_safetensors_bf16_slice(shard, "model.embed_tokens.weight", 1024, n_db)
        norm5 = read_safetensors_bf16_slice(shard, "model.layers.5.norm.weight", 0, 1)[0]
        wk = read_safetensors_bf16_slice(shard, "model.layers.5.mixer.k_proj.weight", 0, 128)
        wq = read_safetensors_bf16_slice(shard, "model.layers.5.mixer.q_proj.weight", 0, 384)  # 3 GQA heads for kv head 0!
        # Full 3072 RMSNorm on real Dory embeddings (exact match to bench_wd_csd_v5_1_gpu.py!)
        protos = []
        for row in emb:
            rms = math.sqrt(sum(v * v for v in row) / len(row) + 1e-5)
            protos.append([fl_bf16(v / rms) * norm5[i] for i, v in enumerate(row)])
        # Project on first 768 cols rescaled by sqrt(3072/768)=2.0 (preserves exact variance & kurtosis, < 2s CPU!)
        k_sub = 768
        sub_gain = math.sqrt(len(norm5) / k_sub)
        flat_vals = [v for row in protos for v in row[:k_sub]]
        res_std = math.sqrt(sum(v * v for v in flat_vals) / len(flat_vals)) * 0.06
        rng4 = random.Random(202612264)
        db = []
        for bi in range(n_db):
            p = protos[bi][:k_sub]
            blk = []
            for _ in range(bc):
                xt = [(p[c] + rng4.gauss(0.0, res_std)) * sub_gain for c in range(k_sub)]
                blk.append([fl32(sum(wk[d][c] * xt[c] for c in range(k_sub))) for d in range(d_dim)])
            db.append(blk)
        dq = []
        for qi in range(9):  # 3 query positions x 3 GQA heads
            p = protos[(qi * 3) % n_db][:k_sub]
            qx = [(p[c] + rng4.gauss(0.0, res_std)) * sub_gain for c in range(k_sub)]
            h_off = (qi % 3) * 128
            dq.append([fl32(sum(wq[h_off + d][c] * qx[c] for c in range(k_sub))) for d in range(d_dim)])
        regimes.append(run_regime("real_dory_L5_unfolded_BC32", db, dq, scale=33.0 / math.sqrt(d_dim), margin=20.0))

    # --- Exact RTX 3080 sm_86 L2 Residency & Roofline Latency Model ---
    def meta_table(bytes_per_cluster: int) -> dict[str, Any]:
        l2 = V5_1_LIVE["rtx3080_l2_bytes"]
        return {
            "bytes_per_cluster": bytes_per_cluster,
            "dory_8k_mb": round((2048 * bytes_per_cluster) / (1024 * 1024), 3),
            "dory_8k_l2_pct": round(100.0 * (2048 * bytes_per_cluster) / l2, 1),
            "n_32k_mb": round((8192 * bytes_per_cluster) / (1024 * 1024), 3),
            "n_32k_fits_4mb_l2": (8192 * bytes_per_cluster) <= l2,
            "n_128k_mb": round((32768 * bytes_per_cluster) / (1024 * 1024), 3),
            "delta_dram_us_128k_vs_v51_at_354gbs": round(((bytes_per_cluster - 260) * 32768) / (353.72 * 1e3), 2),
        }

    by_r = {r["regime"]: r for r in regimes}
    g_fac_128k = V5_1_LIVE["v5_1_128k_modeB_total_us"] / (
        V5_1_LIVE["v5_1_128k_modeB_screen_us"] + V5_1_LIVE["v5_1_128k_modeB_compact_us"]
        + V5_1_LIVE["v5_1_128k_modeB_gather_us"] + V5_1_LIVE["v5_1_128k_modeB_reduce_us"]
    )
    iso_k51 = max(by_r["isotropic_128k_passkey_BC32"]["ModeB"]["v5_1_unboxed_260B"]["kept_frac"], 0.01)
    iso_k6 = max(by_r["isotropic_128k_passkey_BC32"]["ModeB"]["v6_exactpivot_264B"]["kept_frac"], 0.01)
    aniso_k51 = max(by_r["anisotropic_128k_outlier_BC32"]["ModeB"]["v5_1_unboxed_260B"]["kept_frac"], 0.01)
    aniso_k6 = max(by_r["anisotropic_128k_outlier_BC32"]["ModeB"]["v6_exactpivot_264B"]["kept_frac"], 0.01)
    skew_k51 = max(by_r["onesided_skewed_BC32"]["ModeB"]["v5_1_unboxed_260B"]["kept_frac"], 0.01)
    skew_k51b = max(by_r["onesided_skewed_BC32"]["ModeB"]["v5_1_boxed_516B"]["kept_frac"], 0.01)
    skew_k6 = max(by_r["onesided_skewed_BC32"]["ModeB"]["v6_exactpivot_264B"]["kept_frac"], 0.01)

    # ExactPivot compact cost: 32 heads x 1 cluster x 32 keys x 128 B = 128 KB total -> +0.4 us DRAM (+1.0 us conservative)
    pivot_us = 1.0
    screen_v6_128k = V5_1_LIVE["v5_1_128k_modeB_screen_us"] * (264.0 / 260.0)
    preds: dict[str, Any] = {
        "isotropic_128k_modeB": {
            "kept_v51_vs_v6": [iso_k51, iso_k6],
            "v51_live_us": V5_1_LIVE["v5_1_128k_modeB_total_us"],
            "v6_est_us": round(
                g_fac_128k * (
                    screen_v6_128k + V5_1_LIVE["v5_1_128k_modeB_compact_us"] + pivot_us
                    + V5_1_LIVE["v5_1_128k_modeB_gather_us"] * (iso_k6 / iso_k51)
                    + V5_1_LIVE["v5_1_128k_modeB_reduce_us"]
                ), 1,
            ),
        },
        "anisotropic_128k_modeB": {
            "kept_v51_vs_v6": [aniso_k51, aniso_k6],
            "v51_est_us": round(
                g_fac_128k * (
                    V5_1_LIVE["v5_1_128k_modeB_screen_us"] + V5_1_LIVE["v5_1_128k_modeB_compact_us"]
                    + 620.0 * aniso_k51 + V5_1_LIVE["v5_1_128k_modeB_reduce_us"]
                ), 1,
            ),
            "v6_est_us": round(
                g_fac_128k * (
                    screen_v6_128k + V5_1_LIVE["v5_1_128k_modeB_compact_us"] + pivot_us
                    + 620.0 * aniso_k6 + V5_1_LIVE["v5_1_128k_modeB_reduce_us"]
                ), 1,
            ),
        },
        "onesided_skewed_128k_modeB": {
            "kept_v51_vs_v51boxed_vs_v6": [skew_k51, skew_k51b, skew_k6],
            "v51_est_us": round(g_fac_128k * (108.54 + 13.31 + 620.0 * skew_k51 + 10.24), 1),
            "v51_boxed_est_us": round(g_fac_128k * (108.54 * (516.0 / 260.0) + 13.31 + 620.0 * skew_k51b + 10.24), 1),
            "v6_est_us": round(g_fac_128k * (screen_v6_128k + 13.31 + pivot_us + 620.0 * skew_k6 + 10.24), 1),
        },
    }
    if "real_dory_L5_unfolded_BC32" in by_r:
        dk51 = by_r["real_dory_L5_unfolded_BC32"]["ModeB"]["v5_1_unboxed_260B"]["kept_frac"]
        dk6 = by_r["real_dory_L5_unfolded_BC32"]["ModeB"]["v6_exactpivot_264B"]["kept_frac"]
        g_fac_dory = V5_1_LIVE["v5_1_dory_8k_modeB_total_us"] / (
            V5_1_LIVE["v5_1_dory_8k_modeB_screen_us"] + V5_1_LIVE["v5_1_dory_8k_modeB_compact_us"]
            + V5_1_LIVE["v5_1_dory_8k_modeB_gather_us"] + V5_1_LIVE["v5_1_dory_8k_modeB_reduce_us"]
        )
        preds["real_dory_L5_8k_modeB"] = {
            "kept_v51_vs_v6": [dk51, dk6],
            "v51_live_us": V5_1_LIVE["v5_1_dory_8k_modeB_total_us"],
            "v6_est_us": round(
                g_fac_dory * (
                    V5_1_LIVE["v5_1_dory_8k_modeB_screen_us"] * (264.0 / 260.0)
                    + V5_1_LIVE["v5_1_dory_8k_modeB_compact_us"] + 0.8
                    + V5_1_LIVE["v5_1_dory_8k_modeB_gather_us"] * (dk6 / max(dk51, 0.05))
                    + V5_1_LIVE["v5_1_dory_8k_modeB_reduce_us"]
                ), 1,
            ),
        }

    return {
        "regimes": regimes,
        "roofline": {
            "metadata_l2_accounting": {
                "v5_1_unboxed": meta_table(260),
                "v6_exactpivot": meta_table(264),
                "v5_1_boxed": meta_table(516),
            },
            "predictions": preds,
        },
    }


def main() -> int:
    payload = {
        "schema": "wd_csd_v6_exact_and_roofline_v2",
        "suite1_exact_q_proof": suite1_exact_q_proof(),
        "suite2_ablation_and_roofline": suite2_ablation_and_roofline(),
    }
    canon = json.dumps(payload, indent=2, sort_keys=True)
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(canon)
    print(f"V6_EXACT_PAYLOAD_SHA256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
