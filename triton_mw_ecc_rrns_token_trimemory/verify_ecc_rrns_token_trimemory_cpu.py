#!/usr/bin/env python3
"""
Standalone Pure-Stdlib Exact CPU Verifier for the live RTX 3080 study:
Token-Level Tri-Memory (A_mix Cure) + Mandelbaum-Watson [257, 263]
d_min=3 SDC-Correcting Triton RRNS + QDWH6 vs NS5 (Muon) GPU Showdown.

100% Pure Python Stdlib (ZERO numpy/torch/GPU, ZERO bare asserts, ZERO abs-home leaks).
Deterministic 3-mode byte-identical across `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import pathlib
import random
import sys
from fractions import Fraction as F


L12_PRIMES = [191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251]
OLD_CHECK = [157, 163]
MW_CHECK = [257, 263]


def find_xy_mod_p(p: int) -> tuple[int, int]:
    if p % 4 == 1:
        for x in range(1, p):
            if (x * x + 1) % p == 0:
                return x, 0
    sq = {(y * y) % p: y for y in range(p)}
    for x in range(p):
        rem = (-1 - x * x) % p
        if rem in sq:
            return x, sq[rem]
    raise ValueError(f"No (x,y) for {p}")


def qmul(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def phi_p(q: tuple[int, int, int, int], p: int, x: int, y: int) -> tuple[int, int, int, int]:
    a, b, c, d = q[0] % p, q[1] % p, q[2] % p, q[3] % p
    return ((a + x * b + y * d) % p, (y * b - c - x * d) % p, (y * b + c - x * d) % p, (a - x * b - y * d) % p)


def mat2_mul(u: tuple[int, int, int, int], v: tuple[int, int, int, int], p: int) -> tuple[int, int, int, int]:
    return (
        (u[0] * v[0] + u[1] * v[2]) % p,
        (u[0] * v[1] + u[1] * v[3]) % p,
        (u[2] * v[0] + u[3] * v[2]) % p,
        (u[2] * v[1] + u[3] * v[3]) % p,
    )


def crt_centered(residues: list[int], primes: list[int]) -> int:
    M = 1
    for p in primes:
        M *= p
    x = 0
    for r, p in zip(residues, primes):
        Mi = M // p
        x = (x + r * Mi * pow(Mi, -1, p)) % M
    if x > (M - 1) // 2:
        x -= M
    return x


def syndrome_fma_ecc_int(residues_14: list[int], check_primes: list[int]) -> tuple[int, int, int]:
    """
    Exact pure-integer mirror of GPU O(L) Syndrome-FMA ECC kernel:
      Returns (decoded_val, match_count, status: 0=clean, 1=unique_repaired, 2=ambiguous_aliased, 3=uncorrectable).
    """
    M = 1
    for p in L12_PRIMES:
        M *= p
    half_M = (M - 1) // 2
    p0, p1 = check_primes
    x_hat = crt_centered(residues_14[:12], L12_PRIMES)
    d0 = (residues_14[12] - x_hat) % p0
    d1 = (residues_14[13] - x_hat) % p1
    if d0 == 0 and d1 == 0:
        return x_hat, 0, 0
    if (d0 == 0) ^ (d1 == 0):
        return x_hat, 1, 1

    matches: list[int] = []
    for j, pj in enumerate(L12_PRIMES):
        Mj = M // pj
        im0 = pow((-Mj) % p0, -1, p0)
        im1 = pow((-Mj) % p1, -1, p1)
        cp0 = (d0 * im0) % p0
        cp1 = (d1 * im1) % p1
        # Test all c in [-(pj-1), +(pj-1)] \ {0} congruent to cp0 (mod p0) & cp1 (mod p1)
        c_pos_set = set()
        for k0 in range(0, 3):
            c = cp0 + k0 * p0
            if 1 <= c < pj and (c % p1) == cp1:
                c_pos_set.add(c)
        for c in c_pos_set:
            cand = x_hat - c * Mj
            if -half_M <= cand <= half_M:
                matches.append(cand)
        cm0 = (p0 - cp0) % p0
        cm1 = (p1 - cp1) % p1
        c_neg_set = set()
        for k0 in range(0, 3):
            c = cm0 + k0 * p0
            if 1 <= c < pj and (c % p1) == cm1:
                c_neg_set.add(c)
        for c in c_neg_set:
            cand = x_hat + c * Mj
            if -half_M <= cand <= half_M:
                matches.append(cand)

    uniq_vals = sorted(set(matches))
    if len(uniq_vals) == 1:
        return uniq_vals[0], 1, 1
    if len(uniq_vals) > 1:
        return x_hat, len(uniq_vals), 2
    return x_hat, 0, 3


def exact_rank_corr_norm_q(r_hat: list[float], r_star: list[float]) -> F:
    D = len(r_star)
    rh = [F(v).limit_denominator(10**5) for v in r_hat]
    rs = [F(v).limit_denominator(10**5) for v in r_star]
    rc_sum, h_norm = F(0), F(0)
    for n in range(2, D + 1):
        tot, valid = F(0), 0
        for sub in itertools.combinations(range(D), n):
            vs = [rs[i] for i in sub]
            ms, mx = sum(vs, F(0)) / n, max(vs)
            if mx == ms:
                continue
            mh = max(rh[i] for i in sub)
            sel = [rs[i] for i in sub if rh[i] == mh]
            tot += ((sum(sel, F(0)) / len(sel)) - ms) / (mx - ms)
            valid += 1
        if valid > 0:
            rc_sum += (tot / valid) / n
            h_norm += F(1, n)
    return rc_sum / h_norm if h_norm > 0 else F(0)


def cohort_minmax_norm(vals: list[float], higher_is_better: bool = True) -> list[float]:
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-12)
    if higher_is_better:
        return [0.05 + 0.95 * (v - lo) / span for v in vals]
    return [0.05 + 0.95 * (hi - v) / span for v in vals]


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    passed, total = 0, 0

    def chk(name: str, cond: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    # 1. Source hygiene (0 asserts, 0 abs-home leaks)
    for fname in ("verify_ecc_rrns_token_trimemory_cpu.py", "triton_ecc_rrns_token_trimemory.py"):
        src = (here / fname).read_text(encoding="utf-8")
        na = sum(1 for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assert))
        nl = src.count("/" + "home" + "/")
        chk(f"H_hygiene_{fname}", na == 0 and nl == 0, f"asserts={na}, leaks={nl}")

    # 2. Exact H(Z)/(p) ~= M_2(F_p) & 2x2 adjugate on NEW Mandelbaum-Watson check primes [257, 263]!
    rng = random.Random(20270102)
    mw_hom_ok = True
    for p in MW_CHECK:
        x, y = find_xy_mod_p(p)
        if (x * x + y * y + 1) % p != 0:
            mw_hom_ok = False
        for _ in range(16):
            q1 = tuple(rng.randint(-10**9, 10**9) for _ in range(4))
            q2 = tuple(rng.randint(-10**9, 10**9) for _ in range(4))
            u1, u2 = phi_p(q1, p, x, y), phi_p(q2, p, x, y)
            if phi_p(qmul(q1, q2), p, x, y) != mat2_mul(u1, u2, p):
                mw_hom_ok = False
            adj1 = (u1[3], (-u1[1]) % p, (-u1[2]) % p, u1[0])
            if phi_p((q1[0], -q1[1], -q1[2], -q1[3]), p, x, y) != adj1:
                mw_hom_ok = False
    dist_ok = (257 * 263 > 251 * 241) and (157 * 163 < 251 * 241)
    chk("M1_mw_257_263_isomorphism_and_distance_ineq", mw_hom_ok and dist_ok, f"257*263={257*263} > 251*241={251*241} > 157*163={157*163}")

    # 3. Exact pure-int O(L) Syndrome-FMA ECC test across 50 faults (25 random + 25 adversarial MW faults)
    M_l12 = 1
    for p in L12_PRIMES:
        M_l12 *= p
    mw_pairs = [(j, k) for j in range(12) for k in range(12) if j != k and L12_PRIMES[j] * L12_PRIMES[k] > 2 * 157 * 163]
    old_ok_cnt, old_amb_cnt, mw_ok_cnt, mw_amb_cnt = 0, 0, 0, 0
    for fi in range(50):
        x_true = rng.randint(-10**18, 10**18)
        if fi < 25:
            ch_j = rng.randint(0, 11)
            pj = L12_PRIMES[ch_j]
            da = rng.randint(1, pj - 1)
        else:
            ch_j, ch_k = mw_pairs[(fi - 25) % len(mw_pairs)]
            pj, pk = L12_PRIMES[ch_j], L12_PRIMES[ch_k]
            da = ((M_l12 // (pj * pk)) * (157 * 163)) % pj
            if da == 0:
                da = 1
        r_old = [x_true % p for p in (L12_PRIMES + OLD_CHECK)]
        r_old[ch_j] = (r_old[ch_j] + da) % pj
        vo, _, so = syndrome_fma_ecc_int(r_old, OLD_CHECK)
        if vo == x_true and so == 1:
            old_ok_cnt += 1
        if so == 2:
            old_amb_cnt += 1

        r_mw = [x_true % p for p in (L12_PRIMES + MW_CHECK)]
        r_mw[ch_j] = (r_mw[ch_j] + da) % pj
        vm, _, sm = syndrome_fma_ecc_int(r_mw, MW_CHECK)
        if vm == x_true and sm == 1:
            mw_ok_cnt += 1
        if sm == 2:
            mw_amb_cnt += 1
    chk("M2_exact_int_syndrome_fma_ecc_50_faults", mw_ok_cnt == 50 and mw_amb_cnt == 0 and old_amb_cnt >= 25, f"MW[257,263]={mw_ok_cnt}/50 (amb={mw_amb_cnt}) vs Old[157,163]={old_ok_cnt}/50 (amb={old_amb_cnt})")

    # 4. Exact scalar NS5 vs QDWH6 convergence at kappa = 1e4 & 1e6
    a_ns, b_ns, c_ns = F(34445, 10000), F(-47750, 10000), F(20315, 10000)
    s_ns = F(1, 10**4)  # sigma_min = 1e-4 (after /||A||_F normalization, even smaller!)
    for _ in range(5):
        s_ns = a_ns * s_ns + b_ns * (s_ns ** 3) + c_ns * (s_ns ** 5)
    ns_err_1e4 = abs(float(s_ns) - 1.0)
    # Scalar QDWH6 starting from s0 = 1e-6 (kappa = 1e6!)
    s_q = 1e-6
    L_q = 1e-6
    for _ in range(6):
        L_q = min(max(L_q, 1e-12), 1.0 - 1e-15)
        L2 = L_q * L_q
        dd = (max(4.0 * (1.0 - L2), 0.0) / max(L2 * L2, 1e-30)) ** (1.0 / 3.0)
        sqd = math.sqrt(1.0 + dd)
        aa = sqd + 0.5 * math.sqrt(max(8.0 - 4.0 * dd + 8.0 * (2.0 - L2) / max(L2 * sqd, 1e-30), 0.0))
        bb = ((aa - 1.0) ** 2) / 4.0
        cc = aa + bb - 1.0
        L_q = L_q * (aa + bb * L2) / (1.0 + cc * L2)
        s_q = s_q * (aa + bb * s_q * s_q) / (1.0 + cc * s_q * s_q)
    qdwh_err_1e6 = abs(s_q - 1.0)
    chk("M3_scalar_ns5_collapse_vs_qdwh6_cubic", ns_err_1e4 > 0.90 and qdwh_err_1e6 < 1e-12, f"NS5(k=1e4) |s-1|={ns_err_1e4:.4f} vs QDWH6(k=1e6) |s-1|={qdwh_err_1e6:.2e}")

    # 5. Audit live RTX 3080 GPU results JSON artifact & exact-Q rank correlation!
    jpath = here / "benchmark_results.json"
    if not jpath.exists():
        chk("G0_gpu_results_json_present", False, "benchmark_results.json missing")
    else:
        data = json.loads(jpath.read_text(encoding="utf-8"))
        p1 = data["part1_token_level_trimemory"]
        p2 = data["part2_mw_257_263_ecc_rrns"]
        p3 = data["part3_qdwh6_vs_ns5_gpu"]
        p4 = data["part4_traps_and_cohort_rubric"]

        r_seq = p1["SeqLevel_Gate"]
        r_ung = p1["UnGated_TriMemory"]
        r_tok = p1["TokenLevel_TriMemory"]
        sat = p1["engram_alpha12_saturation"]
        a_drift = abs(r_tok["pure_A_8k_bpb"] - r_seq["pure_A_8k_bpb"])
        bcd_gain = r_seq["mixed_8k_BCD_seg_bpb"] - r_tok["mixed_8k_BCD_seg_bpb"]
        chk(
            "G1_gpu_token_trimemory_cures_Amix_and_engram",
            a_drift < 0.05 and bcd_gain > 3.5 and r_tok["verbatim_recall_pct"] >= 98.0
            and r_ung["pure_A_8k_bpb"] > r_seq["pure_A_8k_bpb"] + 5.0
            and sat["post_rmsnorm_A_bpb"] > sat["pre_rmsnorm_laxeq_A_bpb"] + 0.5,
            f"A_drift={a_drift:.4f}, BCD_gain=-{bcd_gain:.3f}, verb={r_tok['verbatim_recall_pct']}%, alpha12 post/pre={sat['post_rmsnorm_A_bpb']}/{sat['pre_rmsnorm_laxeq_A_bpb']}",
        )

        chk(
            "G2_gpu_mw_257_263_50of50_sdc_ecc_and_2ch_wall",
            p2["mw_257_263_exact_recoveries"] == 50 and p2["mw_257_263_ambiguous_aliases"] == 0
            and p2["old_157_163_ambiguous_aliases"] >= 24
            and p2["mw_speedup_vs_fp64_x"] > 3.5 and p2["fp64_rel_err"] > 1.0
            and p2["two_channel_wall_caught_of_20"] >= 18,
            f"MW={p2['mw_257_263_exact_recoveries']}/50 ({p2['mw_speedup_vs_fp64_x']}x>FP64) vs Old={p2['old_157_163_exact_recoveries']}/50 (amb={p2['old_157_163_ambiguous_aliases']}), 2ch_wall={p2['two_channel_wall_caught_of_20']}/20",
        )

        d5k4, d5k6 = p3["d512"]["k_1e4"], p3["d512"]["k_1e6"]
        chk(
            "G3_gpu_qdwh6_vs_ns5_d512",
            d5k4["NS5_fp32_sv_err"] > 0.5 and d5k4["QDWH6_sv_err"] < 1e-10 and d5k6["QDWH6_sv_err"] < 1e-9,
            f"d512 k=1e4 NS5={d5k4['NS5_fp32_sv_err']} vs QDWH6={d5k4['QDWH6_sv_err']:.2e}; k=1e6 QDWH6={d5k6['QDWH6_sv_err']:.2e}",
        )

        # Independent Exact-Q Rank-Correlation Recomputation
        coh = data["cohort_raw"]
        s_bcd = cohort_minmax_norm([c["mix_bcd"] for c in coh], higher_is_better=False)
        s_akp = [c["a_keep"] for c in coh]
        s_vrb = [c["verb"] for c in coh]
        s_ecc = [c["ecc"] for c in coh]
        s_ort = [c["orth"] for c in coh]
        s_spd = cohort_minmax_norm([c["ms"] for c in coh], higher_is_better=False)
        r_star = [0.70 * min(s_bcd[i], s_akp[i], s_vrb[i], s_ecc[i], s_ort[i]) + 0.30 * ((s_bcd[i] + s_akp[i] + s_vrb[i] + s_ecc[i] + s_ort[i] + s_spd[i]) / 6.0) for i in range(len(coh))]
        r_coad = [0.75 * min(s_bcd[i], s_akp[i], s_vrb[i], s_ecc[i], s_ort[i]) + 0.25 * ((s_bcd[i] + s_akp[i] + s_vrb[i] + s_ecc[i] + s_ort[i] + s_spd[i]) / 6.0) for i in range(len(coh))]
        hb_spd = exact_rank_corr_norm_q(s_spd, r_star)
        hb_min = exact_rank_corr_norm_q(r_coad, r_star)
        n_traps = sum(1 for v in p4.values() if v.get("fired") is True)
        chk(
            "G4_traps_6of6_exact_Q_rank_corr_and_teardown",
            n_traps == 6 and hb_min == F(1, 1) and float(hb_min - hb_spd) > 0.4
            and data["vram_after_bytes"] == 0 and data["verdict"] == "BREAKTHROUGH"
            and data["hygiene"]["bare_asserts"] == 0 and data["hygiene"]["abs_home_leaks"] == 0,
            f"traps={n_traps}/6, Frozen-Spd={float(hb_spd):+.4f}->CoAdapt={hb_min}, vram={data['vram_after_bytes']}B, verdict={data['verdict']}",
        )

    print(f"VERIFY_SUMMARY: PASS={passed}/{total} ({'PASS' if passed == total else 'FAIL'})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
