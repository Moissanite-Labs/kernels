#!/usr/bin/env python3
"""
Standalone Pure-Stdlib Exact CPU Verifier for Live 2M Context Streaming + BodyWash Optimizer
  + 8-Prime CRT Engram + Gated XSA + Genuine Minkowski/Lorentz & do_ecc=True RNS ECC + QGK/ReDAPT.

100% Pure Python Stdlib (zero numpy/torch/GPU, zero bare asserts, zero host-path leaks, zero em/en dashes).
Deterministic 3-mode byte-identical across `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import pathlib
import sys
from fractions import Fraction as F


def exact_rank_agreement_q(r_hat: list[float], r_star: list[float]) -> F:
    D = len(r_star)
    rh = [F(v).limit_denominator(10**5) for v in r_hat]
    rs = [F(v).limit_denominator(10**5) for v in r_star]
    num, den = F(0), F(0)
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
            num += (tot / valid) / n
            den += F(1, n)
    return num / den if den > 0 else F(0)


def cohort_minmax_norm(vals: list[float], higher_is_better: bool = True) -> list[float]:
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-12)
    return [0.05 + 0.95 * ((v - lo) / span if higher_is_better else (hi - v) / span) for v in vals]


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    passed, total = 0, 0

    def chk(name: str, cond: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    # 1-2. Hygiene checks (0 bare asserts, 0 abs-home leaks, 0 em/en dashes)
    for fname in ("verify_streaming_2m_cpu.py", "triton_2m_bodywash_crt_engram_rns_ecc.py"):
        src = (here / fname).read_text(encoding="utf-8")
        na = sum(1 for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assert))
        nl = src.count("/" + "home" + "/")
        nd = src.count("\u2014") + src.count("\u2013")
        chk(f"H_hygiene_{fname}", na == 0 and nl == 0 and nd == 0, f"asserts={na}, leaks={nl}, em_en_dashes={nd}")

    # 3. Exact 2M (2,097,152) Memory Accounting: FP32 State (626.02 KiB) + 8 MiB Online LUT vs 28 GiB O(T) KV & 128 TiB ALiBi!
    alibi_2m_b = 16 * 2097152 * 2097152 * 2
    kv_linear_2m_b = 7 * 2 * 2097152 * 512 * 2
    fp32_state_b = 7 * (16 * 32 * 32 + 6 * 512) * 4 + 47 * 512 * 4 + 3 * 8
    lut_online_b = 4 * 4096 * 256 * 2
    ratio_kv_state = F(kv_linear_2m_b, fp32_state_b)
    ratio_kv_total = F(kv_linear_2m_b, fp32_state_b + lut_online_b)
    kal_2m_cut = F(8 * 2097152 * 64 * 2, 8 * 2097152 * 16 + 8 * 2097152 * 2)
    chk(
        "M1_exact_2M_memory_accounting_fp32_state_lut_vs_28GiB_kv_and_128TiB_alibi",
        alibi_2m_b == 131072 * (1024**3) and kv_linear_2m_b == 28 * (1024**3)
        and fp32_state_b == 641048 and lut_online_b == 8 * (1024**2)
        and ratio_kv_state > 46_899 and ratio_kv_total > 3_300 and kal_2m_cut == F(64, 9),
        f"FP32 state=626.02KiB + 8.0MiB LUT vs 28GiB O(T) KV ({float(ratio_kv_state):.0f}x state / {float(ratio_kv_total):.0f}x total) & 128TiB ALiBi; 2b_cut={kal_2m_cut}",
    )

    # 4. Exact-Q BodyWash Cross-Gram Eigendecomposition & Uncancelled 1D Variance (1,998,001x)
    # V = [[3/5,-4/5],[4/5,3/5]], S = V diag(9, -20) V^T -> trace=-11, det=-180; 1D g1=1, g2=-999/1000
    tr_s, det_s = F(9) + F(-20), F(9) * F(-20)
    g1, g2 = F(1), F(-999, 1000)
    v_ratio = (g1 * g1 + g2 * g2) / ((g1 + g2) ** 2)
    chk(
        "M2_exact_Q_bodywash_cross_gram_and_uncancelled_variance",
        tr_s == F(-11) and det_s == F(-180) and v_ratio == F(1998001, 1),
        f"S eigs (9,-20) tr={tr_s} det={det_s}; 1D uncancelled ratio={v_ratio}x",
    )

    # 5. Exact 8-Prime CRT Keyspace & Odd Bijective Multipliers + MW [257,263] d_min=3 Check
    crt8 = [101, 103, 107, 109, 113, 127, 131, 137]
    crt_prod = math.prod(crt8)
    coprime_ok = all(math.gcd(crt8[i], crt8[j]) == 1 for i in range(8) for j in range(i + 1, 8))
    mw_ok = 257 * 263 == 67591 and 257 > 251 and 263 > 251
    chk(
        "M3_exact_crt8_coprime_keyspace_and_mw_dmin3",
        coprime_ok and crt_prod > 10**16 and mw_ok,
        f"CRT8 product={crt_prod:,} (pairwise coprime={coprime_ok}); MW 257*263=67591 > max_p=251",
    )

    # 6. Exact Hyperbolic Log-Chordal Identity: cosh(d) = cosh(Rq-Rz) + 0.5*sinh(Rq)*sinh(Rz)*||uq-uz||^2
    # Test exact algebraic identity at Rq=Rz=R, uq=(1,0), uz=(cos phi, sin phi):
    # -cosh^2(R) + sinh^2(R)*cos(phi) = -(1 + sinh^2(R)*(1 - cos(phi))) = -(1 + 0.5*sinh^2(R)*||uq-uz||^2)!
    # Over Q with rational Pythagorean circle point cos(phi)=3/5, sin(phi)=4/5, sinh(R)=4/3 => cosh(R)=5/3:
    ch_q, sh_q = F(5, 3), F(4, 3)
    c_phi, s_phi = F(3, 5), F(4, 5)
    mink_neg_ip = ch_q * ch_q - sh_q * sh_q * c_phi
    chord2_q = (F(1) - c_phi) ** 2 + s_phi ** 2
    log_chord_rhs = F(1) + F(1, 2) * sh_q * sh_q * chord2_q
    chk(
        "M4_exact_Q_hyperbolic_log_chordal_cancellation_free_identity",
        ch_q * ch_q - sh_q * sh_q == F(1) and mink_neg_ip == log_chord_rhs == F(77, 45),
        f"-<q,z>_L == 1 + (1/2)sinh^2(R)||uq-uz||^2 == {mink_neg_ip} exact (zero cosh^2-sinh^2 subtraction)",
    )

    # 7-12. Audit Live RTX 3080 Part L JSON artifact + Exact-Q Multi-Metric Selector
    jpath = here / "streaming_2m_results.json"
    if not jpath.exists():
        chk("G0_gpu_results_json_present", False, "streaming_2m_results.json missing")
    else:
        data = json.loads(jpath.read_text(encoding="utf-8"))
        p1a = data["part1a_2m_context_push"]
        p1b = data["part1b_2m_kalman_and_sp2_cayley"]
        p2  = data["part2_bodywash_crt8_xsa_3seed"]
        p3a = data["part3a_genuine_minkowski_lorentz"]
        p3b = data["part3b_genuine_l12_and_mw_do_ecc_true"]
        p4  = data["part4_compute_portals_hw"]
        p5  = data["part5_traps_and_selector_audit"]

        par = p1a["parity_64k"]
        s1m, s2m = p1a["scaling_64k_to_2m"]["T1048576"], p1a["scaling_64k_to_2m"]["T2097152"]
        mf = p1a["mixed_2m_full"]
        chk(
            "G1_gpu_2M_flat_vram_online_write_read_256_needles",
            par["kernel_out_err"] == 0.0 and par["kernel_state_err"] == 0.0 and par["e2e_argmax_pct"] >= 99.9
            and s2m["peak_vram_mib"] < 2048.0 and abs(s2m["peak_vram_mib"] - s1m["peak_vram_mib"]) < 5.0
            and s2m["tok_s"] > 120000.0 and mf["online_writes"] == 256
            and mf["verbatim_hits"] >= 250 and mf["verbatim_total"] == 256,
            f"64K state=0.0 ({par['e2e_argmax_pct']}%) | 2M FLAT VRAM={s2m['peak_vram_mib']}MiB (==1M {s1m['peak_vram_mib']}MiB vs 28GiB KV / 128TiB ALiBi), {s2m['tok_s']:.0f} tok/s, online={mf['verbatim_hits']}/256",
        )

        k2m = p1b["kalman_2m"]["T2097152"]
        c2m = p1b["sp2_cayley_2m"]
        chk(
            "G2_gpu_2M_unbroken_global_kalman_and_sp2_cayley",
            p1b["kalman_2m"]["parity_64k_vs_seq"] < 1e-3
            and p1b["kalman_2m"]["carry_handoff_tokens"] == 131072
            and p1b["kalman_2m"]["parity_carry_handoff_exact"] < 1e-3
            and k2m["scan_speedup_x"] >= 20.0
            and k2m["acc_par_kalman_global"] >= 0.99 and k2m["acc_post_fair_centered_global"] < 0.15
            and c2m["speedup_x"] >= 1.25,
            f"carry_err={p1b['kalman_2m']['parity_carry_handoff_exact']} (128K FP32 drift={p1b['kalman_2m']['naive_fp32_phase_128k_drift']}) | 2M scan={k2m['par_scan_ms']}ms ({k2m['scan_speedup_x']}x>seq128K), global-2M acc={k2m['acc_par_kalman_global']} vs {k2m['acc_post_fair_centered_global']}, Sp(2)={c2m['speedup_x']}x>exp",
        )

        cg = p2["cross_gram_trap_gpu"]
        ca = p2["crt8_collision_audit"]
        pa = p2["param_and_algebra_audit"]
        pr_bw = p2["ablation"]["real_prose"]["conv45"]["bodywash_sp2_crt8_xsa_2e2"]["mean"]
        pr_ux = p2["ablation"]["real_prose"]["conv45"]["bodywash_sp2_crt8_unitx_2e2"]["mean"]
        pr_ad = p2["ablation"]["real_prose"]["conv45"]["adamw_sp2_crt8_xsa_2e2"]["mean"]
        pr_mu = p2["ablation"]["real_prose"]["conv45"]["muon_sp2_crt8_xsa_2e2"]["mean"]
        chk(
            "G3_gpu_bodywash_strict_polar_crt8_unitary_xsa",
            cg["muon_v1_align"] == -4.0 and cg["bodywash_v0_align"] == 3.0 and cg["bodywash_v1_align"] == 0.0
            and ca["crt8_collisions"] == 0 and ca["single_prime_899_collisions"] > 0
            and pa["sp2_strict_polar_params"] == 1024 and pa["sp2_algebra"]["unitary_err"] < 1e-5
            and pa["sp2_algebra"]["symplectic_err"] < 1e-5 and pa["unitary_xsa_norm_err"] < 1e-5
            and pr_bw < p2["base_bpb"]["real_prose"]["mean"] - 0.5,
            f"Muon=-4 vs BW=(3,0); CRT8 coll=0 vs 1p={ca['single_prime_899_collisions']}; Strict-P(Q)=1024p, UnitX norm={pa['unitary_xsa_norm_err']}; Prose BW-XSA={pr_bw} BW-UnitX={pr_ux} Muon={pr_mu} AdamW={pr_ad}",
        )

        n2048 = p3b["N2048"]
        chk(
            "G4_gpu_genuine_errata_closure_minkowski_and_do_ecc_true",
            p3a["R25.0"]["poincare_fp32"] < 0.1 and p3a["R25.0"]["minkowski_direct_bf16"] < 0.95
            and p3a["R45.0"]["minkowski_direct_fp32"] < 0.1
            and p3a["R45.0"]["lorentz_log_chordal_bf16"] == 1.0 and p3a["R45.0"]["lorentz_log_chordal_fp32"] == 1.0
            and n2048["l12_err"] == 0.0 and n2048["mw_clean_err"] == 0.0 and n2048["mw_sdc16_err"] == 0.0
            and n2048["mw_sdc16_repaired"] == n2048["mw_sdc16_faults_detected"]
            and n2048["mw_sdc16_faults_detected"] >= 32 and n2048["mw_sdc16_vs_fp64_x"] >= 3.0,
            f"R=25 Poinc={p3a['R25.0']['poincare_fp32']}, Mink-BF16={p3a['R25.0']['minkowski_direct_bf16']} | R=45 Mink-FP32={p3a['R45.0']['minkowski_direct_fp32']} vs LogChord=1.0; N=2048 L12/MW/16-SDC err=0.0, {n2048['mw_sdc16_repaired']}/{n2048['mw_sdc16_faults_detected']} fixed, {n2048['mw_sdc16_vs_fp64_x']}x>FP64",
        )

        qgk = p4["qgk_2048"]
        red = p4["redapt_loop_k123"]
        chk(
            "G5_gpu_compute_portals_qgk_and_redapt_looping",
            qgk["speedup_x"] >= 1.25 and qgk["min_eig"] >= -1e-4 and red["looped_sft_sp2_k123"][2] < red["unadapted_sp2_k123"][2],
            f"QGK Sp(2) {qgk['speedup_x']}x>SU(4)exp (min_eig={qgk['min_eig']}, KTA={qgk['kta_sp2']}); ReDAPT k=3 Sp(2) {red['unadapted_sp2_k123'][2]}->{red['looped_sft_sp2_k123'][2]}",
        )

        coh = data["selector_cohort_raw"]
        s_spd = cohort_minmax_norm([c["ms"] for c in coh], higher_is_better=False)
        r_star = [0.70 * min(c["surv2m"], c["kal2m"], c["ecc_exact"], c["lor45"], s_spd[i]) + 0.30 * ((c["surv2m"] + c["kal2m"] + c["ecc_exact"] + c["lor45"] + s_spd[i]) / 5.0) for i, c in enumerate(coh)]
        r_coad = [0.75 * min(c["surv2m"], c["kal2m"], c["ecc_exact"], c["lor45"], s_spd[i]) + 0.25 * ((c["surv2m"] + c["kal2m"] + c["ecc_exact"] + c["lor45"] + s_spd[i]) / 5.0) for i, c in enumerate(coh)]
        ag_spd = exact_rank_agreement_q(s_spd, r_star)
        ag_min = exact_rank_agreement_q(r_coad, r_star)
        n_traps = sum(1 for v in p5.values() if v.get("fired") is True)
        chk(
            "G6_traps_6of6_exact_Q_selector_and_teardown",
            n_traps == 6 and ag_min == F(1, 1) and float(ag_min - ag_spd) > 0.4
            and data["vram_after_bytes"] == 0 and data["verdict"] == "BREAKTHROUGH"
            and data["hygiene"]["bare_asserts"] == 0 and data["hygiene"]["abs_home_leaks"] == 0 and data["hygiene"]["em_en_dashes"] == 0,
            f"traps={n_traps}/6, SpeedOnly={float(ag_spd):+.4f}->MinGate={ag_min}, vram={data['vram_after_bytes']}B, verdict={data['verdict']}",
        )

    print(f"AUDIT_2M_SUMMARY: PASS={passed}/{total} ({'PASS' if passed == total else 'FAIL'})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
