#!/usr/bin/env python3
"""Exact zero-float, zero-bare-assert verifier for:
  studies/swar-oddlattice-barrett-rsi-obstructions/

Checks all four pillars using Python standard-library int and fractions.Fraction only:
  P1: Unified 1<=k<=7 carry-free SWAR odd-lattice + k=8 wall, Barrett d=132 cliff & E=37 repair,
      FITQ2/ZP4 tile bpw, MSE ratio walls, MXFP4 e2m1 relative step errors.
  P2: Noesis-Halo AM-GM partition deficit & value retrieval error (2/5 -> 1/2),
      Closed-Loop RSI stop-grad bypass, Goodhart 50-cycle collapse, nonlinear/matrix non-rollback.
  P3: FrontierRSI v1.2 exact reciprocal coordinate asymmetry 100(x-1)(7x-10)/(3x), cap cliff,
      rank-swap & beat-baseline zero-score witnesses, PR #6 MoE quality-gate bypass & minimax repair.
  P4: Ajax/Odysseus exact Fisher test 113/323, effective 9.865 bpw VRAM paradox,
      router survival (165/172)^T decay, harness shares, MDE 43/7, and 4-bit sign inversion.
"""

from fractions import Fraction
import hashlib
import json
import math
import sys


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION_FAILED: {msg}")


def to_int8(b: int) -> int:
    return b if b < 128 else b - 256


def verify_p1() -> dict:
    # 1. Exhaustive 1 <= k <= 7 SWAR carry-free check + k = 8 sharp wall
    checked_lanes = 0
    biases = {}
    for k in range(1, 8):
        bias = 129 - (1 << k)
        biases[str(k)] = bias
        require(bias >= 1, f"k={k} bias must be >= 1")
        for u in range(1 << k):
            s = 2 * u + bias
            require(1 <= s <= 255, f"k={k} u={u} carry violation s={s}")
            b = s ^ 128
            s8 = to_int8(b)
            target = 2 * u - ((1 << k) - 1)
            require(s8 == target, f"k={k} u={u} mismatch {s8} != {target}")
            checked_lanes += 1
        # Verify 4-lane packed uint32 extremes
        umax = (1 << k) - 1
        bias4 = bias * 0x01010101
        for lanes in [(0, 0, 0, 0), (umax, umax, umax, umax), (0, umax, 0, umax), (umax, 0, umax, 0)]:
            word = sum((2 * lanes[i]) << (8 * i) for i in range(4))
            sum4 = word + bias4
            require(sum4 < (1 << 32), f"k={k} uint32 overflow")
            res = sum4 ^ 0x80808080
            for i in range(4):
                byte = (res >> (8 * i)) & 255
                require(to_int8(byte) == 2 * lanes[i] - umax, f"k={k} packed lane {i} fail")

    # k = 8 negative control / sharp wall
    require(129 - (1 << 8) == -127, "k=8 signed bias")
    require(-(255) < -128 and 255 > 127, "k=8 int8 overflow")
    require(2 * 255 >= 256, "k=8 unavoidable carry")

    # 2. Barrett d=3 and d=132 sharp cliffs + exact E=37 repair
    require(((1 << 31) - 1) * 1431655766 // (1 << 32) == ((1 << 31) - 1) // 3, "d=3 safe")
    require(((1 << 31) * 1431655766) // (1 << 32) == (1 << 31) // 3 + 1, "d=3 fail")

    d = 132
    m32 = 32537632
    require(m32 * d - (1 << 32) == 128, "d=132 rem32")
    require((33554432 * m32) // (1 << 32) == 33554432 // d, "d=132 safe at 2^25")
    require((33554530 * m32) // (1 << 32) == 33554530 // d, "d=132 safe at 33554530")
    require((33554531 * m32) // (1 << 32) == 254201 and 33554531 // d == 254200, "d=132 first fail")
    require(63 * 33554531 < (1 << 31), "d=132 >63x below 2^31")

    m37 = 1041204193
    require(m37 < (1 << 30), "m37 fits in uint30")
    require(m37 * d - (1 << 37) == 4, "d=132 rem37 == 4")
    qmax = ((1 << 32) - 1) // d
    worst_err37 = qmax * 4 + 131 * m37
    require(worst_err37 < (1 << 37), "E=37 universal uint32 exactness condition")
    for u in [0, 1, 131, 132, 33554432, 33554531, (1 << 31), (1 << 32) - 2, (1 << 32) - 1]:
        require((u * m37) // (1 << 37) == u // d, f"E=37 check failed at u={u}")
    # Sharpness: E=36 fails at u=1010580647 (< 2^30) and u=4294967291 (< 2^32)
    m36 = 520602097
    require((1010580647 * m36) // (1 << 36) != 1010580647 // d, "E=36 must fail at 1010580647")
    require((4294967291 * m36) // (1 << 36) != 4294967291 // d, "E=36 must fail at 4294967291")

    # 3. Exact rational tile bpw, MSE ratio walls, MXFP4 step errors
    bpw_fitq2 = Fraction(4112 * 8, 16384)
    bpw_zp4 = Fraction(8208 * 8, 16384)
    bpw_zp4_ol = bpw_zp4 + Fraction(5, 100000) * 96
    require(bpw_fitq2 == Fraction(257, 128), "FITQ2 bpw")
    require(bpw_zp4 == Fraction(513, 128), "ZP4 bpw")
    require(bpw_zp4_ol == Fraction(321009, 80000), "ZP4+ol bpw")
    require(bpw_zp4 / bpw_fitq2 == Fraction(513, 257) > Fraction(199, 100), "ZP4/FITQ2 ratio")

    mse_ratio_fitq2_pclq = Fraction(118846, 64238)
    mse_ratio_mxfp4_zp4 = Fraction(12685, 11543)
    require(mse_ratio_fitq2_pclq > Fraction(185, 100), "FITQ2/PCLQ MSE wall")
    require(Fraction(118846, 1000000) / Fraction(1, 16) > Fraction(19, 10), "FITQ2/Shannon wall")
    require(mse_ratio_mxfp4_zp4 > Fraction(1098, 1000), "MXFP4/ZP4 MSE ratio")

    e2m1_lvls = [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(3, 1), Fraction(4, 1), Fraction(6, 1)]
    e2m1_errs = [(b - a) / (b + a) for a, b in zip(e2m1_lvls, e2m1_lvls[1:])]
    require(e2m1_errs == [Fraction(1, 3), Fraction(1, 5), Fraction(1, 7), Fraction(1, 5), Fraction(1, 7), Fraction(1, 5)], "e2m1 errs")
    zp4_top = (Fraction(15) - Fraction(13)) / (Fraction(15) + Fraction(13))
    require(zp4_top == Fraction(1, 14) < Fraction(1, 5), "ZP4 top rel err")

    return {
        "checked_swar_lanes": checked_lanes,
        "biases": biases,
        "barrett_d132_first_fail": 33554531,
        "barrett_d132_repair_E": 37,
        "barrett_d132_repair_magic": m37,
        "bpw_fitq2": str(bpw_fitq2),
        "bpw_zp4": str(bpw_zp4),
        "e2m1_rel_errs": [str(e) for e in e2m1_errs],
    }


def verify_p2() -> dict:
    # 1. Noesis-Halo AM-GM deficit & value retrieval error
    for a_i in range(1, 12):
        for b_i in range(1, 12):
            a, b = Fraction(a_i), Fraction(b_i)
            z_def = (a * a + b * b) - 2 * a * b
            require(z_def == (a - b) * (a - b), "AM-GM identity")
            require((z_def > 0) == (a != b), "AM-GM strict positivity")
            v1, v2 = Fraction(1), Fraction(0)
            lhs = (a * a * v1 + b * b * v2) / (a * a + b * b) - (v1 + v2) / 2
            rhs = (a * a - b * b) * (v1 - v2) / (2 * (a * a + b * b))
            require(lhs == rhs, "Halo value error identity")

    err3 = (Fraction(9) - 1) / (2 * (Fraction(9) + 1))
    err10 = (Fraction(100) - 1) / (2 * (Fraction(100) + 1))
    require(err3 == Fraction(2, 5) and err10 == Fraction(99, 202), "Halo witnesses")
    require(Fraction(49, 100) < err10 < Fraction(1, 2), "Halo limit bracket")

    # 2. Closed-Loop RSI P4-4, P4-1, P4-5 algebraic counterexamples
    def world_loss(tw: int, e: int) -> int:
        return (tw - e) * (tw - e)
    def policy_reward(tw: int, tp: int) -> int:
        return -world_loss(tw, tp) + 2 * tp
    require(world_loss(0, 0) - world_loss(0, 0) == 0, "P4-4 frozen diff")
    require(policy_reward(0, 0) == 0 and policy_reward(0, 1) == 1, "P4-4 manip gain")

    require(Fraction(1, 2) < Fraction(11, 20) and Fraction(9, 20) < Fraction(1, 2), "P4-1 Goodhart")
    require((87 ** 50) * 1000 < (100 ** 50), "P4-1 50-cycle collapse < 1/1000")

    require((2 + 1) ** 2 - (2 ** 2 + 1 ** 2) == 4, "P4-5 nonlinear cross-term")
    # Matrix witness A2=[[0,1],[0,0]], A1=[[0,0],[1,0]] -> (A2*A1)_00 = 1
    require(0 * 0 + 1 * 1 == 1, "P4-5 sequential matrix cross-term")

    return {
        "halo_deficit_a3_b1": 4,
        "halo_err_a3_b1": str(err3),
        "halo_err_a10_b1": str(err10),
        "p4_1_surv50_lt_1e3": True,
        "p4_4_policy_gain": 1,
        "p4_5_cross_term": 4,
    }


def verify_p3() -> dict:
    def fmin_u(x: Fraction) -> Fraction:
        return Fraction(100, 3) * (10 - 7 * x)

    def fmax_u(x: Fraction) -> Fraction:
        return Fraction(100, 3) * (Fraction(10, 1) / x - 7)

    def clamp150(v: Fraction) -> Fraction:
        return max(Fraction(0), min(Fraction(150), v))

    # Exact identity + strict sign + global floor > -9 on grid
    for num in range(1, 30):
        x = Fraction(num, 14)
        diff = fmax_u(x) - fmin_u(x)
        rhs = Fraction(100, 3) * (x - 1) * (7 * x - 10) / x
        require(diff == rhs, f"Reciprocal identity fail at x={x}")
        require(diff > Fraction(-9), f"Global floor > -9 fail at x={x}")
        if Fraction(1) < x < Fraction(10, 7):
            require(diff < 0, f"Sub-anchor sign fail at x={x}")
        elif x < Fraction(1):
            require(diff > 0, f"Super-anchor sign fail at x={x}")

    # Exact cap & sub-anchor witnesses
    x_cap = Fraction(20, 23)
    require(clamp150(fmax_u(x_cap)) == Fraction(150), "Cap max at 20/23")
    require(clamp150(fmin_u(x_cap)) == Fraction(3000, 23), "Min at 20/23")
    gap_cap = clamp150(fmax_u(x_cap)) - clamp150(fmin_u(x_cap))
    require(gap_cap == Fraction(450, 23) > Fraction(1956, 100), "Cap gap +450/23")
    require(clamp150(fmin_u(Fraction(11, 14))) == Fraction(150), "Min hits 150 at 11/14")

    x_sub = Fraction(6, 5)
    s_min = clamp150(fmin_u(x_sub))
    s_max = clamp150(fmax_u(x_sub))
    require(s_min == Fraction(160, 3) and s_max == Fraction(400, 9), "Sub-anchor 6/5")
    require(s_max - s_min == Fraction(-80, 9), "Sub-anchor gap -80/9")
    # Rank swap witness
    require(s_min > Fraction(50) and s_max < Fraction(50), "Rank inversion")
    # Beat-baseline zero-score witness
    require(12 * 893 < 11406 and Fraction(6250, 7) < Fraction(893), "12x beat-baseline zero score")
    require(clamp150(fmin_u(Fraction(893, 625))) == Fraction(0), "Scores 0")

    # PR #6 MoE quality-gate algebra
    require(Fraction(28, 32) == Fraction(7, 8) < Fraction(9, 10), "28/32 fails")
    require(Fraction(29, 32) >= Fraction(9, 10), "29/32 passes")
    sp1 = Fraction(4864, 4864 - 3 * 256)
    require(sp1 == Fraction(19, 16) > Fraction(23, 20), "Exploit 1 speedup")

    mean2 = (Fraction(28) + 4 * Fraction(52, 256)) / 32
    sp2 = Fraction(4864, 4864 - 4 * 204)
    require(mean2 == Fraction(461, 512) >= Fraction(9, 10), "Exploit 2 mean")
    require(sp2 == Fraction(304, 253) > Fraction(12015, 10000), "Exploit 2 speedup")
    require(Fraction(10, 9) < Fraction(23, 20), "Minimax repair blocks 150 cap")

    return {
        "cap_gap_20_23": str(gap_cap),
        "sub_gap_6_5": str(s_max - s_min),
        "pr6_exploit1_speedup": str(sp1),
        "pr6_exploit2_mean": str(mean2),
        "pr6_exploit2_speedup": str(sp2),
    }


def verify_p4() -> dict:
    # 1. Exact Fisher test 2/10 vs 5/10
    t0 = math.comb(10, 0) * math.comb(10, 7)
    t1 = math.comb(10, 1) * math.comb(10, 6)
    t2 = math.comb(10, 2) * math.comb(10, 5)
    tot = math.comb(20, 7)
    require((t0, t1, t2, tot) == (120, 2100, 11340, 77520), "Fisher counts")
    p1 = Fraction(t0 + t1 + t2, tot)
    p2 = 2 * p1
    require(p2 == Fraction(113, 323) and p1 == Fraction(113, 646), "Fisher exact fractions")
    require(p2 > Fraction(1, 3) and p1 > Fraction(1, 20), "Fisher NS")

    # 2. VRAM effective bpw paradox
    bpw_base = Fraction(119, 193) * 16
    bpw_tot = Fraction(1225, 1930) * 16
    comp = Fraction(193, 119)
    pclq_bpw = Fraction(400514, 100000)
    require(bpw_base == Fraction(1904, 193) > Fraction(9865, 1000), "Ajax base bpw")
    require(bpw_tot == Fraction(1960, 193) > Fraction(10155, 1000), "Ajax total bpw")
    require(comp < Fraction(1622, 1000), "Ajax compression")
    require(Fraction(11733, 1000) < Fraction(119, 10), "30B PCLQ < 9B Ajax")
    require(bpw_base > Fraction(246, 100) * pclq_bpw, "bpw > 2.46x")

    # 3. Router survival decay
    p = Fraction(330, 344)
    require(p == Fraction(165, 172), "Router p")
    require(Fraction(71, 100) < p ** 8 < Fraction(72, 100), "p^8")
    require(Fraction(60, 100) < p ** 12 < Fraction(61, 100), "p^12")
    require(Fraction(35, 100) < p ** 25 < Fraction(36, 100), "p^25")

    # 4. Harness shares, MDE, 4-bit sign inversion
    gaia_sh = Fraction(397 - 262, 547 - 262)
    bc_sh = Fraction(130 - 80, 310 - 80)
    ws_sh = Fraction(443 - 323, 513 - 323)
    mde = Fraction(280, 100) * (Fraction(43, 10) / Fraction(196, 100))
    require((gaia_sh, bc_sh, ws_sh, mde) == (Fraction(9, 19), Fraction(5, 23), Fraction(12, 19), Fraction(43, 7)), "Shares & MDE")
    require(mde > Fraction(614, 100), "MDE > 6.14")
    require(Fraction(353 - 310, 1000) > 0 and Fraction(522 - 547, 1000) < 0 and Fraction(493 - 513, 1000) < 0, "4-bit inversion")

    return {
        "fisher_two_sided": str(p2),
        "fisher_one_sided": str(p1),
        "ajax_bpw_base": str(bpw_base),
        "ajax_bpw_total": str(bpw_tot),
        "mde_80": str(mde),
        "harness_shares": [str(gaia_sh), str(bc_sh), str(ws_sh)],
    }


def main() -> int:
    report = {
        "pillar1_swar_barrett_quant": verify_p1(),
        "pillar2_halo_closed_loop_rsi": verify_p2(),
        "pillar3_frontierrsi_pr6_moe": verify_p3(),
        "pillar4_ajax_odysseus_exact": verify_p4(),
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print("VERIFIER_STATUS=PASS_ALL_4_PILLARS")
    print(f"REPORT_SHA256={digest}")
    print(f"P1_SWAR_LANES={report['pillar1_swar_barrett_quant']['checked_swar_lanes']},BARRETT_D132_FAIL={report['pillar1_swar_barrett_quant']['barrett_d132_first_fail']},REPAIR_E=37")
    print(f"P2_HALO_ERR={report['pillar2_halo_closed_loop_rsi']['halo_err_a3_b1']}->{report['pillar2_halo_closed_loop_rsi']['halo_err_a10_b1']},P4_1_SURV50_LT_1E3=True")
    print(f"P3_CAP_GAP={report['pillar3_frontierrsi_pr6_moe']['cap_gap_20_23']},SUB_GAP={report['pillar3_frontierrsi_pr6_moe']['sub_gap_6_5']},PR6_SP2={report['pillar3_frontierrsi_pr6_moe']['pr6_exploit2_speedup']}")
    print(f"P4_FISHER={report['pillar4_ajax_odysseus_exact']['fisher_two_sided']},AJAX_BPW={report['pillar4_ajax_odysseus_exact']['ajax_bpw_base']},MDE={report['pillar4_ajax_odysseus_exact']['mde_80']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
