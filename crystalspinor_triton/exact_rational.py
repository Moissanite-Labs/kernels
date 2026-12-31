"""Independent exact rational checks for geometry, rounding and benchmark arithmetic."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

Q = Fraction


def q(num: int, den: int = 1) -> Q:
    return Fraction(num, den)


def fmt_q(x: Q) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def dot_q(u: list[Q], v: list[Q]) -> Q:
    return sum((a * b for a, b in zip(u, v)), q(0))


def round_half_even_int(val: Q) -> int:
    n = val.numerator
    d = val.denominator
    quot, rem = divmod(n, d)
    twice_rem = 2 * rem
    if twice_rem > d or (twice_rem == d and (quot & 1)):
        quot += 1
    return quot


def round_fp32_pos(val: Q) -> Q:
    """Exact IEEE-754 binary32 round-half-to-even for normal positive rational val."""
    if val <= 0:
        raise ValueError("Expected positive rational")
    p2 = q(1)
    while p2 * q(2) <= val:
        p2 *= q(2)
    while p2 > val:
        p2 /= q(2)
    # 23 explicit mantissa bits => ulp = 2^(e - 23) = p2 / 2^23
    ulp = p2 / q(1 << 23)
    scaled = val / ulp
    return Fraction(round_half_even_int(scaled), 1) * ulp


class Oracle:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, ok: bool, witness: dict[str, Any]) -> None:
        if not ok:
            raise RuntimeError(f"CHECK FAILED: {name} witness={witness}")
        self.checks.append({"name": name, "passed": True, "witness": witness})


def verify_all(ora: Oracle) -> None:
    # 1. SpinorWY PolarMap + GeneralField meridian-vs-phase Jacobian orthogonality & gain self-damping
    # Exact Pythagorean unit spin s = (4/5, 0, 3/5), axial field H = B e_3 (B = 1), r = 3/5, alpha*h = 1, gamma*h = 2
    x0, z0 = q(4, 5), q(3, 5)
    r = q(3, 5)
    alpha_h, gamma_h = q(1), q(2)
    D = q(1) + r * r + (q(1) - r * r) * z0
    # PolarMap output for arbitrary precession angle phi: take phi = 0 (no_precession) vs exact Pythagorean rot (3/5, 4/5) (spinor_wy)
    z_out = ((q(1) - r * r) + (q(1) + r * r) * z0) / D
    rho_scale = (q(2) * r) / D
    # For gamma = 0 (phi = 0): s'_0 = (rho_scale * x0, 0, z_out)
    s_g0 = [rho_scale * x0, q(0), z_out]
    # For gamma != 0 with (cos phi, sin phi) = (3/5, 4/5): s'_1 = (rho_scale * x0 * cos, rho_scale * x0 * sin, z_out)
    c_p, s_p = q(3, 5), q(4, 5)
    s_g1 = [rho_scale * x0 * c_p, rho_scale * x0 * s_p, z_out]
    # Cap pairwise contraction threshold z_crit = -(1 - r)/(1 + r)
    z_crit = -(q(1) - r) / (q(1) + r)
    # Exact d/dB of PolarMap output at phi = 0 (meridian plane) vs azimuthal phase derivative:
    # dr/dB = -alpha_h * r, d(z_out)/dB = 4 * alpha_h * r^2 * (1 - z0^2) / D^2
    # d(rho_scale * x0)/dB = -2 * alpha_h * r * x0 * ((1 - r^2) + (1 + r^2)*z0) / D^2 = -(z_out / rho_out) * dz'/dB
    dz_dB = (q(4) * alpha_h * r * r * (q(1) - z0 * z0)) / (D * D)
    drho_dB = -(q(2) * alpha_h * r * x0 * ((q(1) - r * r) + (q(1) + r * r) * z0)) / (D * D)
    # Rotated into frame (c_p, s_p): meridian derivative along (c_p, s_p, 0) & e_3; azimuthal along (-s_p, c_p, 0)
    v_mer = [drho_dB * c_p, drho_dB * s_p, dz_dB]
    az_mag = rho_scale * x0 * gamma_h
    v_az = [-az_mag * s_p, az_mag * c_p, q(0)]
    v_tot = [v_mer[i] + v_az[i] for i in range(3)]
    # Self-damping coupling bug when state_gain = 4 multiplies ||field|| inside y = dt * alpha * ||field||:
    # r_4 = r^4 = 81/625; transport factor sigma_4 = 2*r_4 / D(r_4, z0) drops > 4x relative to sigma_1
    r4 = r**4
    D4 = q(1) + r4 * r4 + (q(1) - r4 * r4) * z0
    sigma_1 = rho_scale
    sigma_4 = (q(2) * r4) / D4
    ora.check(
        "spinorwy_meridian_vs_phase_orthogonality_and_self_damping",
        dot_q(s_g0, s_g0) == q(1)
        and dot_q(s_g1, s_g1) == q(1)
        and s_g0[2] == s_g1[2]
        and z_crit == q(-1, 4)
        and z0 > z_crit
        and sigma_1 < q(1)
        and dot_q(v_mer, s_g1) == q(0)
        and dot_q(v_az, s_g1) == q(0)
        and dot_q(v_mer, v_az) == q(0)
        and dot_q(v_tot, v_tot) == dot_q(v_mer, v_mer) + dot_q(v_az, v_az)
        and dot_q(v_tot, v_tot) > dot_q(v_mer, v_mer)
        and sigma_1 / sigma_4 == q(1569061, 367875)
        and sigma_1 / sigma_4 > q(4),
        {
            "z_out_identical": fmt_q(z_out),
            "z_crit": fmt_q(z_crit),
            "sigma_transport": fmt_q(sigma_1),
            "meridian_sq": fmt_q(dot_q(v_mer, v_mer)),
            "azimuthal_sq": fmt_q(dot_q(v_az, v_az)),
            "total_sq": fmt_q(dot_q(v_tot, v_tot)),
            "gain4_self_damping_ratio": fmt_q(sigma_1 / sigma_4),
        },
    )

    # 2. Exact Bit-Format Theorem: +1.0 pole OOR, error_feedback 1.5 LSB match, Q2.14/R=1-2^-14 cure, FP32 reciprocal bug
    q115_hi = q(32767, 32768)
    pole_oor_lsb = (q(1) - q115_hi) * 32768
    # Error feedback residual |r_t| <= 2^-16 => peak raw + r_t = 1 + 2^-16 = 65537/65536 (~1.00001526), exact 3/2 LSB!
    fb_peak = q(1) + q(1, 65536)
    fb_oor_lsb = (fb_peak - q115_hi) * 32768
    # Cure A: symmetric-radius Q1.15 at R = 1 - 2^-14 (Hopf-invariant) => R + 2^-16 < 32767/32768 (0 OOR!)
    r_sym = q(1) - q(1, 16384)
    r_sym_fb_peak = r_sym + q(1, 65536)
    # Cure B: signed Q2.14 [-2, 2 - 2^-14] strictly covers [-1 - 2^-16, 1 + 2^-16]
    q214_hi = q(32767, 16384)
    spinor = [q(1, 2), q(-3, 4), q(1, 4), q(1, 2)]

    def hopf(spin):
        a, b, c, d = spin
        norm_sq = dot_q(spin, spin)
        return [q(2) * (a * c + b * d) / norm_sq,
                q(2) * (a * d - b * c) / norm_sq,
                (a * a + b * b - c * c - d * d) / norm_sq]

    # Each numerator and the denominator are homogeneous of degree two.
    hopf_invariant = hopf(spinor) == hopf([r_sym * x for x in spinor])
    # Exact proof of FP32 reciprocal bug (pre-patch 112/86.1B OOR -> post-patch 0/50.3M OOR):
    # First float32 strictly above 32767/32768 (in [1/2, 1), ulp = 2^-24): x1 = 32767/32768 + 2^-24
    x1 = q115_hi + q(1, 1 << 24)
    recip_f32 = round_fp32_pos(q(32768, 32767))
    prod_exact = x1 * recip_f32
    prod_f32 = round_fp32_pos(prod_exact)
    # Pre-patch: prod_f32 rounds DOWN to exact 1 => scale = 1 => x1 > 1 - 1/32768 SATURATES!
    # Post-patch: direct endpoint check (x1 > 1 - 1/32768) is True => scale doubles to 2 => x1 <= 2 - 2/32768 (0 OOR!)
    ora.check(
        "fixed_point_bounds_and_fp32_reciprocal_pole",
        pole_oor_lsb == q(1)
        and fb_peak == q(65537, 65536)
        and fb_oor_lsb == q(3, 2)
        and r_sym_fb_peak < q115_hi
        and -fb_peak >= -q(2)
        and fb_peak < q214_hi
        and hopf_invariant
        and recip_f32 == q(32769, 32768)
        and x1 > q115_hi
        and prod_exact < q(1) + q(1, 1 << 24)
        and prod_f32 == q(1)
        and x1 <= q(2) - q(2, 32768),
        {
            "pole_oor_lsb": fmt_q(pole_oor_lsb),
            "feedback_peak": fmt_q(fb_peak),
            "feedback_oor_lsb": fmt_q(fb_oor_lsb),
            "sym_radius_fb_headroom": fmt_q(q115_hi - r_sym_fb_peak),
            "recip_fp32": fmt_q(recip_f32),
            "x1_times_recip_fp32": fmt_q(prod_f32),
        },
    )

    # 3. Ewald Distractor-Erasure Law & recall Gradient Starvation
    # Isotropic unit keys in R^32: E[phi phi^T] = (1/32) I => signal survival after L distractors is (1 - beta/32)^L
    # Init bias=-1 -> beta ~ 1/4 => survival at L=960 (T=1024) is (127/128)^960 < 1/1800
    # Sparse init bias=-4 -> beta ~ 1/64 => survival at L=960 is (2047/2048)^960 > 62/100 (>62% preserved!)
    surv_init = q(127, 128) ** 960
    surv_sparse = q(2047, 2048) ** 960
    # Target density starvation: bytes has 32*256 = 8192 targets/update vs recall has 32 scalar targets/update (256x ratio)
    t1_targets = 32 * 256
    t2_targets = 32
    t2_total_labels = 150 * t2_targets
    t1_total_labels = 150 * t1_targets
    ora.check(
        "ewald_distractor_erasure_and_label_density",
        surv_init < q(1, 1800)
        and surv_sparse > q(62, 100)
        and q(t1_targets, t2_targets) == q(256)
        and t2_total_labels == 4800
        and t1_total_labels == 1228800,
        {
            "surv_beta_1_4_L960_lt": "1/1800",
            "surv_beta_1_64_L960_gt": "62/100",
            "byte_to_recall_target_ratio": 256,
            "recall_labels_in_150_updates": t2_total_labels,
        },
    )

    # 4. reasoning Balanced Random Chance (7/20 = 35%) & n=32 Evaluation Quantum vs Hard-Kill Cutoffs
    t3_chance = q(1, 2) * q(1, 2) + q(1, 2) * q(1, 5)
    n32_quantum = q(1, 32)
    prec_kill = q(2, 100)
    stab_kill = q(3, 100)
    n256_quantum = q(1, 256)
    ora.check(
        "reasoning_chance_and_eval_quantum",
        t3_chance == q(7, 20)
        and n32_quantum > prec_kill
        and n32_quantum > stab_kill
        and n256_quantum < q(5, 1000),
        {
            "t3_balanced_chance": fmt_q(t3_chance),
            "n32_quantum": fmt_q(n32_quantum),
            "exceeds_prec_2pct_and_stab_3pct": True,
            "n256_quantum_lt_0p5pct": fmt_q(n256_quantum),
        },
    )

    # 5. fused benchmark Throughput, Energy, Q4.11 Headroom & 4x OOD Win Verification
    speedup = q(21124888, 265088)
    l1_vs_l3_tps = q(208526, 174251)
    energy_saved = q(45491 - 37654, 45491)
    q411_peak_ratio = q(3495342, 8000000)
    l1_4x_win_bpb = q(3603042 - 3522330, 1000000)
    l5_4x_win_bpb = q(3603042 - 3471050, 1000000)
    # Live R_stick: nearest 10233935/4776254119 vs truncate 8217951/4773865034 vs feedback 9356738/4776334972
    rs_near = q(10233935, 4776254119)
    rs_trunc = q(8217951, 4773865034)
    rs_fb = q(9356738, 4776334972)
    ora.check(
        "throughput_energy_q411_and_live_rstick",
        speedup > q(7969, 100)
        and l1_vs_l3_tps > q(119, 100)
        and energy_saved > q(17, 100)
        and q411_peak_ratio < q(44, 100)
        and l1_4x_win_bpb == q(80712, 1000000)
        and l5_4x_win_bpb == q(131992, 1000000)
        and rs_trunc < rs_fb < rs_near,
        {
            "speedup_over_unfused_baseline_gt": "79.69x",
            "l1_vs_l3_tps_gt": "1.19x",
            "energy_savings_gt": "17%",
            "q411_peak_frac_lt": "44%",
            "l1_4x_win_bpb": fmt_q(l1_4x_win_bpb),
            "l5_4x_win_bpb": fmt_q(l5_4x_win_bpb),
            "rstick_order_trunc_lt_fb_lt_near": True,
        },
    )

    # 6. Exit-Control Isometry Property (SO(3) Cayley exit_head kappa_2 == 1 identically, det == +1)
    # Exact rational 3x3 skew matrix A = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]] (||w||^2 = 3):
    # Q = I + 2*(A^2 - A)/(1 + ||w||^2) = I + (1/2)*(A^2 - A)
    A = [[q(0), q(-1), q(1)], [q(1), q(0), q(-1)], [q(-1), q(1), q(0)]]

    def mm(X: list[list[Q]], Y: list[list[Q]]) -> list[list[Q]]:
        return [[sum((X[i][k] * Y[k][j] for k in range(3)), q(0)) for j in range(3)] for i in range(3)]

    def mt(X: list[list[Q]]) -> list[list[Q]]:
        return [[X[j][i] for j in range(3)] for i in range(3)]

    A2 = mm(A, A)
    I3 = [[q(1 if i == j else 0) for j in range(3)] for i in range(3)]
    Q_exit = [[I3[i][j] + q(1, 2) * (A2[i][j] - A[i][j]) for j in range(3)] for i in range(3)]
    QtQ = mm(mt(Q_exit), Q_exit)
    det_Q = (
        Q_exit[0][0] * (Q_exit[1][1] * Q_exit[2][2] - Q_exit[1][2] * Q_exit[2][1])
        - Q_exit[0][1] * (Q_exit[1][0] * Q_exit[2][2] - Q_exit[1][2] * Q_exit[2][0])
        + Q_exit[0][2] * (Q_exit[1][0] * Q_exit[2][1] - Q_exit[1][1] * Q_exit[2][0])
    )
    # Iterating exact SO(3) exit inside K=4 loops remains an exact isometry (Q^4 in SO(3), kappa == 1)
    Q4 = mm(mm(Q_exit, Q_exit), mm(Q_exit, Q_exit))
    Q4tQ4 = mm(mt(Q4), Q4)
    ora.check(
        "exit_control_so3_isometry_in_loop_exact",
        QtQ == I3 and det_Q == q(1) and Q4tQ4 == I3,
        {
            "det_Q_exit": fmt_q(det_Q),
            "Q_exit_orthogonal": True,
            "Q_exit_pow4_orthogonal": True,
        },
    )
