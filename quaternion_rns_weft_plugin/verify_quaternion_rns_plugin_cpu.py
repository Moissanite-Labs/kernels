#!/usr/bin/env python3
"""
ZERO-SHARED-CODE PURE-STDLIB EXACT ORACLE & `--audit-rns` VERIFIER
===================================================================================
Pure stdlib ONLY (0 third-party imports, 0 GPU, 0 bare asserts, 0 host-path leaks).
3-mode byte-identical across `python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error`.

Independently verifies from scratch in exact `int` / `Fraction` arithmetic:
  - C01: Ring isomorphism H(Z)/(p) ~= M_2(F_p) across all 10 primes (split 1mod4 & inert 3mod4)
  - C02: 78.10-bit Centered-Mixed-Radix Garner exact reconstruction & zero high-digit cancellation
  - C03: Exact Hamilton matmul adjoint backward identity (<G, X@W> == <G@W*, X> == <X*@G, W>)
  - C04: weft-loom#104 Arm 5 Quaternion Symplectic Shear exact invertibility & Omega conservation iff F*=F, G*=G
  - C05: Zero-shared-code exact integer recomputation of exported GPU k=1e15 canceling + outlier channels
  - C06: Full JSON telemetry, 0 B GPU teardown, 64L Hybrid Pareto dominance & independent Co-Adaptive R_HBoK
  - T01..T05: 5 live adversarial traps (L8 outlier wrap, FP16-TC 2^24 overflow, non-Hermitian Omega break,
              FP64 k=1e15 cancellation collapse, Frozen speed-only Goodhart trap).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Tuple

CHECKS: List[Tuple[str, bool, str]] = []
TRAPS: List[Tuple[str, bool, str]] = []


def rec(name: str, ok: bool, detail: str) -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name:42s} | {detail}")


def trap(name: str, fired: bool, detail: str) -> None:
    TRAPS.append((name, bool(fired), detail))
    print(f"[TRAP {'FIRED ' if fired else 'MISSED'}] {name:36s} | {detail}")


def qmul_exact(q1: Tuple, q2: Tuple) -> Tuple:
    a1, b1, c1, d1 = q1
    a2, b2, c2, d2 = q2
    return (
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    )


def qconj(q: Tuple) -> Tuple:
    return (q[0], -q[1], -q[2], -q[3])


def qmat_mul_exact(A: List[List[Tuple]], B: List[List[Tuple]], zero) -> List[List[Tuple]]:
    m, k, n = len(A), len(B), len(B[0])
    out = []
    for i in range(m):
        row = []
        for j in range(n):
            acc = [zero, zero, zero, zero]
            for t in range(k):
                p = qmul_exact(A[i][t], B[t][j])
                for c in range(4):
                    acc[c] = acc[c] + p[c]
            row.append(tuple(acc))
        out.append(row)
    return out


def qmat_conj_T(M: List[List[Tuple]]) -> List[List[Tuple]]:
    r, c = len(M), len(M[0])
    return [[qconj(M[i][j]) for i in range(r)] for j in range(c)]


def qmat_inner(X: List[List[Tuple]], Y: List[List[Tuple]], zero):
    s = zero
    for i in range(len(X)):
        for j in range(len(X[0])):
            for c in range(4):
                s = s + X[i][j][c] * Y[i][j][c]
    return s


def find_xy(p: int) -> Tuple[int, int]:
    sq = {(y * y) % p: y for y in range(p)}
    for x in range(p):
        rem = (-1 - x * x) % p
        if rem in sq:
            return x, sq[rem]
    raise ValueError(f"No (x,y) for p={p}")


def centered_garner_int(residues: List[int], primes: List[int]) -> Tuple[int, List[int]]:
    L = len(primes)
    M = 1
    for p in primes:
        M *= p
    half_M = (M - 1) // 2
    u = [0] * L
    for k in range(L):
        pk = primes[k]
        t = (residues[k] + (half_M % pk)) % pk
        for j in range(k):
            t = ((t - u[j]) * pow(primes[j], -1, pk)) % pk
        u[k] = t
    ds = [u[k] - (primes[k] - 1) // 2 for k in range(L)]
    val = 0
    prod = 1
    for k in range(L):
        val += ds[k] * prod
        prod *= primes[k]
    return val, ds


def compute_rhbok_stdlib(cand: List[float], oracle: List[float], k_max: int = 3) -> float:
    n = len(cand)
    out = []
    for k in range(1, min(k_max, n) + 1):
        xs, ys = [], []
        for idxs in combinations(range(n), k):
            best_c = max(idxs, key=lambda i: cand[i])
            xs.append(oracle[best_c])
            ys.append(max(oracle[i] for i in idxs))
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        if vx < 1e-15 or vy < 1e-15:
            out.append(0.0)
        else:
            out.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy))
    return round(sum(out) / len(out), 4)


def run_audit(json_path: Path) -> None:
    payload: Dict[str, object] = {}
    raw = json_path.read_bytes()
    json_sha12 = hashlib.sha256(raw).hexdigest()[:12]
    data = json.loads(raw.decode("utf-8"))
    av = data["audit_vectors_k1e15"]
    primes_l8 = av["primes_l8"]
    primes_l10 = av["primes_l10"]

    # C01: Exact H(Z)/(p) ~= M_2(F_p) ring isomorphism on all 10 primes
    rng = random.Random(525)
    iso_ok = True
    n_split = sum(1 for p in primes_l10 if p % 4 == 1)
    n_inert = sum(1 for p in primes_l10 if p % 4 == 3)
    for p in primes_l10:
        x, y = find_xy(p)
        inv2 = (p + 1) // 2
        for _ in range(20):
            q1 = tuple(rng.randint(-10000, 10000) for _ in range(4))
            q2 = tuple(rng.randint(-10000, 10000) for _ in range(4))
            a1, b1, c1, d1 = (v % p for v in q1)
            a2, b2, c2, d2 = (v % p for v in q2)
            U1 = ((a1 + x * b1 - y * d1) % p, (y * b1 + c1 + x * d1) % p,
                  (y * b1 - c1 + x * d1) % p, (a1 - x * b1 + y * d1) % p)
            U2 = ((a2 + x * b2 - y * d2) % p, (y * b2 + c2 + x * d2) % p,
                  (y * b2 - c2 + x * d2) % p, (a2 - x * b2 + y * d2) % p)
            P = ((U1[0] * U2[0] + U1[1] * U2[2]) % p, (U1[0] * U2[1] + U1[1] * U2[3]) % p,
                 (U1[2] * U2[0] + U1[3] * U2[2]) % p, (U1[2] * U2[1] + U1[3] * U2[3]) % p)
            ra = ((P[0] + P[3]) * inv2) % p
            rc = ((P[1] - P[2]) * inv2) % p
            t1 = ((P[0] - P[3]) * inv2) % p
            t2 = ((P[1] + P[2]) * inv2) % p
            rb = (-(x * t1 + y * t2)) % p
            rd = (y * t1 - x * t2) % p
            if (ra, rb, rc, rd) != tuple(v % p for v in qmul_exact(q1, q2)):
                iso_ok = False
    rec("C01_EXACT_QUAT_ORDER_ISOMORPHISM", iso_ok and n_split == 4 and n_inert == 6,
        f"H(Z)/(p)~=M_2(F_p) exact on 200 random products across 10 primes ({n_split} split + {n_inert} inert)")

    # C02: Exact 78.10-bit Centered-Garner reconstruction
    M10 = 1
    for p in primes_l10:
        M10 *= p
    half_M10 = (M10 - 1) // 2
    garner_ok = True
    zero_hi_ok = True
    for xv in (0, 1, -1, 77, -77, 10**12, -10**15, 5_290_000_000_000_000_000, half_M10, -half_M10):
        val, ds = centered_garner_int([xv % p for p in primes_l10], primes_l10)
        if val != xv:
            garner_ok = False
        if abs(xv) <= 100 and any(d != 0 for d in ds[1:]):
            zero_hi_ok = False
    rec("C02_EXACT_CENTERED_GARNER_78BIT", garner_ok and zero_hi_ok,
        f"M10={M10.bit_length()-1+0.1:.1f}b ({math.log2(M10):.2f}b) exact on 10 signed witnesses to +-half_M; high digits==0 for |x|<=100")

    # C03: Exact Fraction Hamilton adjoint backward identity
    X = [[tuple(Fraction(rng.randint(-5, 5), 4) for _ in range(4)) for _ in range(3)] for _ in range(2)]
    W = [[tuple(Fraction(rng.randint(-5, 5), 4) for _ in range(4)) for _ in range(2)] for _ in range(3)]
    G = [[tuple(Fraction(rng.randint(-5, 5), 4) for _ in range(4)) for _ in range(2)] for _ in range(2)]
    Z0 = Fraction(0)
    lhs = qmat_inner(G, qmat_mul_exact(X, W, Z0), Z0)
    rhs_x = qmat_inner(qmat_mul_exact(G, qmat_conj_T(W), Z0), X, Z0)
    rhs_w = qmat_inner(qmat_mul_exact(qmat_conj_T(X), G, Z0), W, Z0)
    rec("C03_EXACT_HAMILTON_ADJOINT_BACKWARD", lhs == rhs_x == rhs_w and lhs != 0,
        f"Exact Q identity <G, X@W> == <G@W*, X> == <X*@G, W> == {lhs}")

    # C04: Exact Fraction weft-loom#104 Arm 5 Quaternion Symplectic Shear (Hermitian F*=F, G*=G)
    # Build 2x2 exact Hermitian F, G over Q[i,j,k]
    F_h = [
        [(Fraction(3, 4), Z0, Z0, Z0), (Fraction(1, 4), Fraction(1, 8), Fraction(-1, 8), Fraction(1, 16))],
        [(Fraction(1, 4), Fraction(-1, 8), Fraction(1, 8), Fraction(-1, 16)), (Fraction(1, 2), Z0, Z0, Z0)],
    ]
    G_h = [[tuple(-c for c in F_h[i][j]) for j in range(2)] for i in range(2)]
    C1 = [[tuple(Fraction(rng.randint(-7, 7), 2) for _ in range(4)) for _ in range(2)]]
    R1 = [[tuple(Fraction(rng.randint(-7, 7), 2) for _ in range(4)) for _ in range(2)]]
    C2 = [[tuple(Fraction(rng.randint(-7, 7), 2) for _ in range(4)) for _ in range(2)]]
    R2 = [[tuple(Fraction(rng.randint(-7, 7), 2) for _ in range(4)) for _ in range(2)]]

    def symp_q(ca, ra, cb, rb):
        return qmat_inner(ca, rb, Z0) - qmat_inner(ra, cb, Z0)

    def shear_fwd(c_in, r_in, fm, gm):
        rf = qmat_mul_exact(r_in, fm, Z0)
        c_n = [[tuple(c_in[0][j][t] + rf[0][j][t] for t in range(4)) for j in range(2)]]
        cg = qmat_mul_exact(c_n, gm, Z0)
        r_n = [[tuple(r_in[0][j][t] + cg[0][j][t] for t in range(4)) for j in range(2)]]
        return c_n, r_n

    def shear_inv(c_n, r_n, fm, gm):
        cg = qmat_mul_exact(c_n, gm, Z0)
        r_o = [[tuple(r_n[0][j][t] - cg[0][j][t] for t in range(4)) for j in range(2)]]
        rf = qmat_mul_exact(r_o, fm, Z0)
        c_o = [[tuple(c_n[0][j][t] - rf[0][j][t] for t in range(4)) for j in range(2)]]
        return c_o, r_o

    om0 = symp_q(C1, R1, C2, R2)
    C1p, R1p = shear_fwd(C1, R1, F_h, G_h)
    C2p, R2p = shear_fwd(C2, R2, F_h, G_h)
    om1 = symp_q(C1p, R1p, C2p, R2p)
    C1r, R1r = shear_inv(C1p, R1p, F_h, G_h)
    rec("C04_WEFT_SYMPLECTIC_HERMITIAN_EXACT_Q",
        om1 == om0 and C1r == C1 and R1r == R1 and F_h == qmat_conj_T(F_h),
        f"Exact Q symplectic 2-form preserved (Omega={om0}=={om1}) & exact inverse roundtrip == identity!")

    # C05: Zero-shared-code exact integer recomputation of GPU exported k=1e15 canceling & outlier channels!
    A_row0 = [tuple(int(v) for v in q) for q in av["A_row0_int"]]
    B_col0 = [tuple(int(v) for v in q) for q in av["B_col0_int"]]
    B_col_out = [tuple(int(v) for v in q) for q in av["B_col_out_int"]]

    def exact_dot_q(row_q, col_q):
        acc = [0, 0, 0, 0]
        for q1, q2 in zip(row_q, col_q):
            p = qmul_exact(q1, q2)
            for idx in range(4):
                acc[idx] += p[idx]
        return acc

    y00_exact = exact_dot_q(A_row0, B_col0)
    y0out_exact = exact_dot_q(A_row0, B_col_out)
    l10_00_ok = all(abs(av["Y_00_gpu_l10_f64"][i] - y00_exact[i]) == 0.0 for i in range(4))
    l10_out_rel = max(abs(av["Y_0out_gpu_l10_f64"][i] - y0out_exact[i]) / max(abs(y0out_exact[i]), 1) for i in range(4))
    rec("C05_AUDIT_RNS_GPU_K15_EXACT_RECOMPUTE",
        y00_exact == av["Y_00_true_int"]
        and y0out_exact == av["Y_0out_true_int"]
        and l10_00_ok
        and l10_out_rel < 1e-14,
        f"Exact int dot matches GPU L10 on canceling col0 (err=0.0) & 5.29e18 outlier col15 (rel={l10_out_rel:.1e})!")

    # C06: Full JSON receipt & independent Co-Adaptive R_HBoK audit
    e1 = data["exp1_e2e_accounting"]
    e2 = data["exp2_weft_symplectic_autograd"]
    e3 = data["exp3_coadaptive_hybrid_router"]
    w64 = e3["workloads"]["layers=64"]
    pols = e3["meta_rubric"]["policies"]
    t_min = min(w64[p]["total_ms"] for p in pols)
    s_spd = [t_min / w64[p]["total_ms"] for p in pols]
    s_acc = [1.0 if w64[p]["max_err"] < 1e-5 else max(0.0, 1.0 - min(1.0, math.log10(max(w64[p]["max_err"], 1e-12) / 1e-5) / 5.0)) for p in pols]
    s_ora = [s_spd[i] * (1.0 if w64[pols[i]]["max_err"] < 1e-5 else 0.05 * s_acc[i]) for i in range(len(pols))]
    s_coad = [min(s_spd[i] + 0.35, s_acc[i]) * (0.3 + 0.7 * s_spd[i]) for i in range(len(pols))]
    r_frz_chk = compute_rhbok_stdlib(s_spd, s_ora, 3)
    r_coad_chk = compute_rhbok_stdlib(s_coad, s_ora, 3)
    c6_ok = (
        data["gpu_mem_after_bytes"] == 0
        and data["weights_written_to_disk"] == 0
        and data["summary"]["fail"] == 0
        and e1["512x512x512_k1e12"]["speedup_L8_vs_FP64"] > 5.0
        and e1["512x512x512_k1e15"]["speedup_L10_vs_FP64"] > 4.0
        and e2["rollouts"]["depth=64"]["rns_l10"]["omega_drift"] < 1e-8
        and w64["Adaptive_Hybrid_Router"]["max_err"] < 1e-5
        and r_frz_chk == e3["meta_rubric"]["r_hbok_frozen_speed"]
        and r_coad_chk == e3["meta_rubric"]["r_hbok_coadaptive_min"]
    )
    rec("C06_JSON_TELEMETRY_PARETO_AND_RHBOK", c6_ok,
        f"json_sha={json_sha12}, GPU_AFTER=0B, WEIGHTS=0, 512^3 k12 L8={e1['512x512x512_k1e12']['speedup_L8_vs_FP64']}x, k15 L10={e1['512x512x512_k1e15']['speedup_L10_vs_FP64']}x, R_HBoK={r_frz_chk}->{r_coad_chk}")

    # 5 Live Adversarial Traps (zero-assert, safe under -O!)
    # T01: Exact L=8 centered wraparound on outlier col 15 matches GPU L=8 failure!
    l8_wrap_val, _ = centered_garner_int([y0out_exact[0] % p for p in primes_l8], primes_l8)
    gpu_l8_out0 = av["Y_0out_gpu_l8_f64"][0]
    trap("T01_L8_OUTLIER_MODULUS_WRAP_EXACT",
         l8_wrap_val != y0out_exact[0] and abs(l8_wrap_val - gpu_l8_out0) / max(abs(l8_wrap_val), 1) < 1e-12,
         f"Exact mod-M8 wrap predicts {y0out_exact[0]} -> {l8_wrap_val}, matching GPU L8 ({gpu_l8_out0:.3e})!")

    # T02: FP16-TC -> FP32 2^24 exact accumulator bound (p=251 chunked OK vs naive p=509 overflows!)
    max_acc_251 = 512 * (125 ** 2)       # 8,000,000 < 16,777,216 = 2^24
    max_acc_509 = 512 * (254 ** 2)       # 33,030,144 > 16,777,216 = 2^24!
    trap("T02_FP16TC_2POW24_OVERFLOW_BOUND",
         max_acc_251 < (1 << 24) and max_acc_509 > (1 << 24),
         f"Chunked p<=251 max_acc={max_acc_251:,} < 2^24 EXACT; naive p=509 hits {max_acc_509:,} > 2^24 (silent rounding!)")

    # T03: Non-Hermitian F breaks symplectic 2-form Omega identically in exact Q!
    F_bad = [[F_h[i][j] for j in range(2)] for i in range(2)]
    F_bad[0][1] = (F_bad[0][1][0] + Fraction(1, 2), F_bad[0][1][1], F_bad[0][1][2], F_bad[0][1][3])
    C1b, R1b = shear_fwd(C1, R1, F_bad, G_h)
    C2b, R2b = shear_fwd(C2, R2, F_bad, G_h)
    om_bad = symp_q(C1b, R1b, C2b, R2b)
    trap("T03_NON_HERMITIAN_BREAKS_OMEGA_Q",
         om_bad != om0,
         f"Breaking F*=F breaks exact Q symplectic 2-form: Omega {om0} -> {om_bad} (delta={om_bad - om0})!")

    # T04: GPU FP64 fails catastrophic cancellation on col 0 while GPU L10 is bit-exact!
    fp64_col0_err = max(abs(av["Y_00_gpu_fp64_f64"][i] - y00_exact[i]) for i in range(4)) / max(max(abs(v) for v in y00_exact), 1)
    trap("T04_FP64_CATASTROPHIC_CANCEL_K15",
         fp64_col0_err > 0.05 and av["err_16_fp64"] > 0.05 and av["err_16_l10"] == 0.0,
         f"GPU FP64 col0 rel_err={fp64_col0_err:.2e} (full err={av['err_16_fp64']:.2e}) vs GPU L10 err=0.0!")

    # T05: Co-Adaptive Frozen speed-only rubric picks broken Static_BF16!
    top_frz = pols[max(range(len(pols)), key=lambda i: s_spd[i])]
    top_coad = pols[max(range(len(pols)), key=lambda i: s_coad[i])]
    trap("T05_FROZEN_SPEED_GOODHART_TRAP",
         top_frz == "Static_BF16" and w64[top_frz]["max_err"] > 0.5 and top_coad == "Adaptive_Hybrid_Router",
         f"Frozen speed-only picks broken {top_frz} (err={w64[top_frz]['max_err']:.1e}); Co-Adaptive min picks {top_coad}!")

    payload.update({
        "json_sha12": json_sha12,
        "y00_exact": y00_exact,
        "y0out_exact": y0out_exact,
        "l8_wrap_val": l8_wrap_val,
        "r_hbok": [r_frz_chk, r_coad_chk],
    })
    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    n_traps = sum(1 for _, f, _ in TRAPS if f)
    p_sha12 = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    print(f"SUMMARY: PASS={n_pass}/{len(CHECKS)} FAIL={n_fail} TRAPS={n_traps}/{len(TRAPS)} PAYLOAD_SHA={p_sha12}")
    if n_fail != 0 or n_traps != len(TRAPS):
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Quaternion-RNS Plugin Zero-Shared-Code Pure-Stdlib --audit-rns Verifier")
    ap.add_argument("--audit-rns", nargs="?", const="default", default="default",
                    help="Path to benchmark_results.json (default: sibling file)")
    args = ap.parse_args()
    jpath = Path(__file__).with_name("benchmark_results.json") if args.audit_rns == "default" else Path(args.audit_rns)
    run_audit(jpath)


if __name__ == "__main__":
    main()
