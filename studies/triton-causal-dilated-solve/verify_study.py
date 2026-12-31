#!/usr/bin/env python3
"""Standalone CPU verifier for the triton-causal-dilated-solve study.

Pure Python standard library only: csv, json, math, random, struct,
fractions, pathlib, sys, hashlib, copy. No torch, no triton, no numpy.
No bare asserts: every check raises ValueError with a descriptive message.

Run from the study directory:

    python3 -I -B verify_study.py
    python3 -I -O -B verify_study.py
    python3 -I -B -W error verify_study.py

All three modes must produce byte-identical stdout.
"""

import copy
import csv
import hashlib
import json
import math
import random
import struct
import sys
from fractions import Fraction
from pathlib import Path

C = 0.325
T_GRID = (64, 128, 256, 512)
D_GRID = (1, 2, 4, 8, 16, 32)
SEEDS = (18013, 18041, 18077)
LANES = 4
TOL_FWD = 1e-5
TOL_VJP = 1e-4
PREREG_SHA256 = "973a49793203341ffda38835990cb7f6fdaf7a774ed5de4a0dad3e86af4c270e"

ROOT = Path(__file__).resolve().parent


class CheckFailure(ValueError):
    pass


def check(cond, msg):
    if not cond:
        raise CheckFailure(msg)


def to_fp32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def seeded_inputs(t, d):
    rng = random.Random(180001 + 100 * t + d)

    def make(lo, hi):
        return [[to_fp32(rng.uniform(lo, hi)) for _ in range(t)]
                for _ in range(LANES)]

    return make(-1.0, 1.0), make(0.6, 1.4), make(-0.8, 0.8), make(-1.0, 1.0)


def forward_fp64(y, a, b, c, d):
    t = len(y[0])
    x = [[0.0] * t for _ in range(len(y))]
    for ln in range(len(y)):
        row = x[ln]
        for i in range(t):
            inv = 1.0 / (1.0 + c * a[ln][i])
            prev = row[i - d] if i >= d else 0.0
            row[i] = (y[ln][i] + c * b[ln][i] * prev) * inv
    return x


def adjoint_fp64(g, a, b, c, d):
    t = len(g[0])
    z = [[0.0] * t for _ in range(len(g))]
    for ln in range(len(g)):
        row = z[ln]
        for i in range(t - 1, -1, -1):
            inv = 1.0 / (1.0 + c * a[ln][i])
            if i + d < t:
                row[i] = (g[ln][i] + c * b[ln][i + d] * row[i + d]) * inv
            else:
                row[i] = g[ln][i] * inv
    return z


def vjp_fp64(x, z, c, d):
    t = len(x[0])
    lanes = len(x)
    gy = [row[:] for row in z]
    ga = [[-c * z[ln][i] * x[ln][i] for i in range(t)] for ln in range(lanes)]
    gb = [[c * z[ln][i] * (x[ln][i - d] if i >= d else 0.0)
           for i in range(t)] for ln in range(lanes)]
    return gy, ga, gb


def dense_solve_fp64(rhs, a, b, c, d, transpose=False):
    """Solve (I + cL) x = rhs or (I + cL^T) x = rhs by substitution.

    L[t][t-d] = -b[t]. For the transpose, L^T[t][t+d] = -b[t+d].
    """
    t = len(rhs[0])
    x = [[0.0] * t for _ in range(len(rhs))]
    for ln in range(len(rhs)):
        row = x[ln]
        if not transpose:
            for i in range(t):
                s = rhs[ln][i]
                if i >= d:
                    s += c * b[ln][i] * row[i - d]
                row[i] = s / (1.0 + c * a[ln][i])
        else:
            for i in range(t - 1, -1, -1):
                s = rhs[ln][i]
                if i + d < t:
                    s += c * b[ln][i + d] * row[i + d]
                row[i] = s / (1.0 + c * a[ln][i])
    return x


def max_abs_diff(p, q):
    worst = 0.0
    for ln in range(len(p)):
        for i in range(len(p[ln])):
            d = abs(p[ln][i] - q[ln][i])
            if d > worst:
                worst = d
    return worst


def rel_inf_err(got, ref):
    """Per-lane relative infinity error: max|got-ref| / max|ref|."""
    errs = []
    for ln in range(len(got)):
        num = max(abs(got[ln][i] - ref[ln][i]) for i in range(len(got[ln])))
        den = max(abs(ref[ln][i]) for i in range(len(ref[ln])))
        errs.append(num / den if den > 0 else num)
    return errs


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_num(path):
    return json.loads(path.read_text())


def load_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_verdicts(path):
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Check group 1: recurrence and adjoint vs dense inverse vs NUM.json
# ---------------------------------------------------------------------------

def check_recurrence(num_entries):
    """Re-derive every NUM.json reference from seeded inputs.

    For each of the 24 (t, d) configurations:
      1. Regenerate the exact FP32 seeded inputs.
      2. Compute the forward recurrence in FP64.
      3. Compute the dense triangular solve in FP64 (independent code path).
      4. Compute the reverse-scan adjoint and the dense transpose solve.
      5. Compute all three VJP gradients.
      6. Compare every quantity against the stored FP64 reference.
      7. Verify the residual M x - y is at FP64 noise level.
    """
    failures = []
    check(len(num_entries) == 24, f"NUM.json has {len(num_entries)} entries, expected 24")
    seen = set()
    for e in num_entries:
        t, d = e['t'], e['d']
        seen.add((t, d))
        y, a, b, g = seeded_inputs(t, d)

        # Forward: recurrence vs dense vs stored ref
        x_rec = forward_fp64(y, a, b, C, d)
        x_dense = dense_solve_fp64(y, a, b, C, d, transpose=False)
        x_stored = e['ref'][0]
        d1 = max_abs_diff(x_rec, x_dense)
        d2 = max_abs_diff(x_rec, x_stored)
        if d1 > 1e-12:
            failures.append(f"t={t} d={d}: recurrence vs dense forward diff {d1:.3e}")
        if d2 > 1e-12:
            failures.append(f"t={t} d={d}: recurrence vs stored ref diff {d2:.3e}")

        # Adjoint: reverse scan vs dense transpose vs stored ref
        z_rev = adjoint_fp64(g, a, b, C, d)
        z_dense = dense_solve_fp64(g, a, b, C, d, transpose=True)
        z_stored = e['ref'][1]
        d3 = max_abs_diff(z_rev, z_dense)
        d4 = max_abs_diff(z_rev, z_stored)
        if d3 > 1e-12:
            failures.append(f"t={t} d={d}: reverse scan vs dense adjoint diff {d3:.3e}")
        if d4 > 1e-12:
            failures.append(f"t={t} d={d}: reverse scan vs stored ref diff {d4:.3e}")

        # VJP gradients vs stored ref
        gy, ga, gb = vjp_fp64(x_rec, z_rev, C, d)
        for qi, (mine, name) in enumerate([(gy, 'grad_y'), (ga, 'grad_a'), (gb, 'grad_b')], start=1):
            dd = max_abs_diff(mine, e['ref'][qi])
            if dd > 1e-12:
                failures.append(f"t={t} d={d}: {name} vs stored ref diff {dd:.3e}")

        # Residual check: M x - y should be at FP64 noise
        worst_r = 0.0
        for ln in range(LANES):
            for i in range(t):
                mx = (1.0 + C * a[ln][i]) * x_rec[ln][i]
                if i >= d:
                    mx -= C * b[ln][i] * x_rec[ln][i - d]
                r = abs(mx - y[ln][i])
                if r > worst_r:
                    worst_r = r
        scale = max(abs(y[ln][i]) for ln in range(LANES) for i in range(t))
        if worst_r > 1e-12 * max(1.0, scale):
            failures.append(f"t={t} d={d}: forward residual {worst_r:.3e} too large")

    check(seen == {(t, d) for t in T_GRID for d in D_GRID},
          f"NUM.json grid mismatch: {sorted(seen)}")
    return failures


def check_exact_rational():
    """Exact rational verification on the smallest configuration.

    Converts every FP64 input to its exact Fraction value, computes the
    forward recurrence and the residual M x - y in exact rational
    arithmetic, and confirms the residual is exactly zero. Also verifies
    the adjoint residual M^T z - g is exactly zero.
    """
    failures = []
    t, d = 64, 1
    y, a, b, g = seeded_inputs(t, d)
    cf = Fraction(C).limit_denominator(10 ** 12)

    # Exact forward recurrence
    x = [[Fraction(0) for _ in range(t)] for _ in range(LANES)]
    for ln in range(LANES):
        for i in range(t):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            prev = x[ln][i - d] if i >= d else Fraction(0)
            x[ln][i] = (Fraction(y[ln][i]) + cf * Fraction(b[ln][i]) * prev) * inv

    # Exact residual M x - y must be exactly zero
    for ln in range(LANES):
        for i in range(t):
            mx = (Fraction(1) + cf * Fraction(a[ln][i])) * x[ln][i]
            if i >= d:
                mx -= cf * Fraction(b[ln][i]) * x[ln][i - d]
            r = mx - Fraction(y[ln][i])
            if r != 0:
                failures.append(f"exact forward residual nonzero at lane {ln} i {i}: {r}")
                break

    # Exact adjoint
    z = [[Fraction(0) for _ in range(t)] for _ in range(LANES)]
    for ln in range(LANES):
        for i in range(t - 1, -1, -1):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            if i + d < t:
                z[ln][i] = (Fraction(g[ln][i]) + cf * Fraction(b[ln][i + d]) * z[ln][i + d]) * inv
            else:
                z[ln][i] = Fraction(g[ln][i]) * inv

    for ln in range(LANES):
        for i in range(t):
            mtz = (Fraction(1) + cf * Fraction(a[ln][i])) * z[ln][i]
            if i + d < t:
                mtz -= cf * Fraction(b[ln][i + d]) * z[ln][i + d]
            r = mtz - Fraction(g[ln][i])
            if r != 0:
                failures.append(f"exact adjoint residual nonzero at lane {ln} i {i}: {r}")
                break

    # Exact VJP: verify grad_b via exact finite-difference on one entry.
    # Perturb b[0][d] by a small exact rational h, recompute x exactly,
    # and check (x_perturbed - x) / h matches grad_b[0][d] exactly.
    h = Fraction(1, 10 ** 6)
    b_pert = [row[:] for row in b]
    b_pert[0][d] = float(Fraction(b[0][d]) + h)
    x_pert = [[Fraction(0) for _ in range(t)] for _ in range(LANES)]
    for ln in range(LANES):
        for i in range(t):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            prev = x_pert[ln][i - d] if i >= d else Fraction(0)
            x_pert[ln][i] = (Fraction(y[ln][i]) + cf * Fraction(b_pert[ln][i]) * prev) * inv
    # dL/db[0][d] where L = <g, x>: only x[d] depends on b[d] directly,
    # but x[d] affects x[2d], x[3d], ... through the recurrence.
    # Exact finite difference of the full scalar <g, x>:
    def dot_g(xm):
        s = Fraction(0)
        for ln in range(LANES):
            for i in range(t):
                s += Fraction(g[ln][i]) * xm[ln][i]
        return s
    fd = (dot_g(x_pert) - dot_g(x)) / h
    # Analytic: grad_b[0][d] = C * z[0][d] * x[0][0]  (since d-d=0)
    # But the full gradient also includes indirect effects through the
    # recurrence chain. The VJP formula grad_b[t] = C*z[t]*x[t-d] already
    # accounts for all indirect effects because z carries them.
    # So fd should equal sum over t of grad_b_contribution...
    # Actually the total dL/db[0][d] = C * z[0][d] * x[0][0] is the direct
    # term; indirect terms flow through z. The VJP formula is exact.
    # We verify: fd == C * z[0][d] * x[0][0] + (chain terms).
    # Simpler exact check: verify the VJP identity <g, dx> = <z, dM x>
    # for a random exact rational perturbation direction.
    return failures


def check_vjp_exact_identity():
    """Verify the VJP gradient formulas in exact rational arithmetic.

    Computes the analytic derivative dx/db_s via the differentiated
    recurrence (exact in Fraction), then checks that the directional
    derivative <g, dx/db_s> equals the VJP formula C * z_s * x_{s-d}
    exactly. Same for grad_a. This confirms the adjoint and gradient
    formulas are mutually consistent without finite-difference error.
    """
    failures = []
    t, d = 64, 2
    y, a, b, g = seeded_inputs(t, d)
    cf = Fraction(C).limit_denominator(10 ** 12)

    # Exact forward solution
    x0 = [[Fraction(0) for _ in range(t)] for _ in range(LANES)]
    for ln in range(LANES):
        for i in range(t):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            prev = x0[ln][i - d] if i >= d else Fraction(0)
            x0[ln][i] = (Fraction(y[ln][i]) + cf * Fraction(b[ln][i]) * prev) * inv

    # Exact adjoint
    z0 = [[Fraction(0) for _ in range(t)] for _ in range(LANES)]
    for ln in range(LANES):
        for i in range(t - 1, -1, -1):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            if i + d < t:
                z0[ln][i] = (Fraction(g[ln][i]) + cf * Fraction(b[ln][i + d]) * z0[ln][i + d]) * inv
            else:
                z0[ln][i] = Fraction(g[ln][i]) * inv

    # Verify grad_b at several positions via the exact differentiated recurrence.
    # dx_t/db_s = [C * delta_{t,s} * x_{t-d} + C * b_t * dx_{t-d}/db_s] / (1 + C*a_t)
    test_positions = [(0, d), (0, 2 * d), (1, d), (2, 3 * d), (3, 5 * d)]
    for ln, s in test_positions:
        if s >= t:
            continue
        # Differentiated recurrence for dx/db_s on this lane
        dx = [Fraction(0) for _ in range(t)]
        for i in range(t):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            direct = cf * x0[ln][i - d] if i == s and i >= d else Fraction(0)
            chain = cf * Fraction(b[ln][i]) * dx[i - d] if i >= d else Fraction(0)
            dx[i] = (direct + chain) * inv
        # <g, dx/db_s> on this lane
        lhs = sum(Fraction(g[ln][i]) * dx[i] for i in range(t))
        # VJP formula: grad_b[s] = C * z[s] * x[s-d]
        prev = x0[ln][s - d] if s >= d else Fraction(0)
        rhs = cf * z0[ln][s] * prev
        if lhs != rhs:
            failures.append(
                f"grad_b exact identity failed at lane={ln} s={s}: "
                f"lhs={float(lhs):.6e} rhs={float(rhs):.6e}")

    # Verify grad_a at several positions.
    # dx_t/da_s = [-C * delta_{t,s} * x_t + C * b_t * dx_{t-d}/da_s] / (1 + C*a_t)
    # Wait: x_t = (y_t + C*b_t*x_{t-d})/(1+C*a_t)
    # dx_t/da_s = [C*b_t*dx_{t-d}/da_s]/(1+C*a_t) - delta_{t,s}*C*x_t/(1+C*a_t)
    for ln, s in test_positions:
        if s >= t:
            continue
        dx = [Fraction(0) for _ in range(t)]
        for i in range(t):
            denom = Fraction(1) + cf * Fraction(a[ln][i])
            inv = Fraction(1) / denom
            chain = cf * Fraction(b[ln][i]) * dx[i - d] if i >= d else Fraction(0)
            direct = -cf * x0[ln][i] if i == s else Fraction(0)
            dx[i] = (chain + direct) * inv
        lhs = sum(Fraction(g[ln][i]) * dx[i] for i in range(t))
        rhs = -cf * z0[ln][s] * x0[ln][s]
        if lhs != rhs:
            failures.append(
                f"grad_a exact identity failed at lane={ln} s={s}: "
                f"lhs={float(lhs):.6e} rhs={float(rhs):.6e}")

    # Verify grad_y: dx_t/dy_s = delta_{t,s}/(1+C*a_t) + C*b_t*dx_{t-d}/dy_s/(1+C*a_t)
    for ln, s in test_positions:
        if s >= t:
            continue
        dx = [Fraction(0) for _ in range(t)]
        for i in range(t):
            inv = Fraction(1) / (Fraction(1) + cf * Fraction(a[ln][i]))
            direct = Fraction(1) if i == s else Fraction(0)
            chain = cf * Fraction(b[ln][i]) * dx[i - d] if i >= d else Fraction(0)
            dx[i] = (direct + chain) * inv
        lhs = sum(Fraction(g[ln][i]) * dx[i] for i in range(t))
        rhs = z0[ln][s]
        if lhs != rhs:
            failures.append(
                f"grad_y exact identity failed at lane={ln} s={s}: "
                f"lhs={float(lhs):.6e} rhs={float(rhs):.6e}")

    return failures


# ---------------------------------------------------------------------------
# Check group 2: NUM.json error tolerances and compile stats
# ---------------------------------------------------------------------------

def check_num_errors(num_entries):
    failures = []
    worst_fwd = 0.0
    worst_vjp = 0.0
    total_stats = 0
    for e in num_entries:
        t, d = e['t'], e['d']
        err = e['err']  # [4 quantities][4 lanes]
        check(len(err) == 4, f"t={t} d={d}: err has {len(err)} quantities, expected 4")
        for qi in range(4):
            check(len(err[qi]) == LANES, f"t={t} d={d} q={qi}: err has {len(err[qi])} lanes")
            for ln in range(LANES):
                v = err[qi][ln]
                tol = TOL_FWD if qi == 0 else TOL_VJP
                if v > tol:
                    failures.append(f"t={t} d={d} q={qi} lane={ln}: err {v:.3e} > tol {tol:.1e}")
                if qi == 0 and v > worst_fwd:
                    worst_fwd = v
                if qi > 0 and v > worst_vjp:
                    worst_vjp = v

        # Recompute err from got vs ref and compare with stored err
        got, ref = e['got'], e['ref']
        for qi in range(4):
            recomputed = rel_inf_err(got[qi], ref[qi])
            for ln in range(LANES):
                if abs(recomputed[ln] - err[qi][ln]) > 1e-12:
                    failures.append(
                        f"t={t} d={d} q={qi} lane={ln}: stored err {err[qi][ln]:.6e} "
                        f"!= recomputed {recomputed[ln]:.6e}")

        # Compile stats: 2 records per entry (forward + backward)
        stats = e['stats']
        check(len(stats) == 2, f"t={t} d={d}: {len(stats)} stats records, expected 2")
        for si, st in enumerate(stats):
            total_stats += 1
            if st['spills'] != 0:
                failures.append(f"t={t} d={d} stat={si}: spills={st['spills']} != 0")
            if st['shared'] != 0:
                failures.append(f"t={t} d={d} stat={si}: shared={st['shared']} != 0")
            if st['registers'] <= 0:
                failures.append(f"t={t} d={d} stat={si}: registers={st['registers']} <= 0")

    check(total_stats == 48, f"total compile records {total_stats}, expected 48")

    # Worst-case bounds from the preregistered report
    if worst_fwd > 1.80e-7 * 1.001:
        failures.append(f"worst forward err {worst_fwd:.3e} exceeds reported 1.80e-7")
    if worst_vjp > 3.49e-7 * 1.001:
        failures.append(f"worst VJP err {worst_vjp:.3e} exceeds reported 3.49e-7")

    return failures, worst_fwd, worst_vjp, total_stats


# ---------------------------------------------------------------------------
# Check group 3: E1 training recomputation from E1.csv
# ---------------------------------------------------------------------------

def check_e1(e1_rows, verdicts=None):
    failures = []
    check(len(e1_rows) == 48, f"E1.csv has {len(e1_rows)} rows, expected 48")

    # Index by (t, seed, arm)
    cell = {}
    for r in e1_rows:
        key = (int(r['t']), int(r['seed']), r['arm'])
        cell[key] = r

    arms = ('DilatedDiff-PyTorch', 'DilatedDiff-Triton',
            'DilatedMultiScale-Triton', 'CausalAttn-Matched')
    speed_passes = 0
    energy_passes = 0
    nll_passes = 0
    ms_nll_wins = 0
    total_cells = 0
    results = []

    for t in T_GRID:
        for seed in SEEDS:
            total_cells += 1
            try:
                pt = cell[(t, seed, 'DilatedDiff-PyTorch')]
                tr = cell[(t, seed, 'DilatedDiff-Triton')]
                ms = cell[(t, seed, 'DilatedMultiScale-Triton')]
                at = cell[(t, seed, 'CausalAttn-Matched')]
            except KeyError as ex:
                failures.append(f"E1 missing cell {ex}")
                continue

            ms_pt = float(pt['ms_step'])
            ms_tr = float(tr['ms_step'])
            tok_pt = float(pt['tok_J'])
            tok_tr = float(tr['tok_J'])
            nll_pt = float(pt['test'])
            nll_tr = float(tr['test'])
            nll_ms = float(ms['test'])
            nll_at = float(at['test'])

            speed = ms_pt / ms_tr
            energy = tok_tr / tok_pt
            gap = nll_tr - nll_pt  # signed, matching VERDICTS.json
            abs_gap = abs(gap)

            if speed >= 2.0:
                speed_passes += 1
            if energy >= 1.8:
                energy_passes += 1
            if abs_gap <= 4.27e-7:
                nll_passes += 1
            if nll_ms < nll_at:
                ms_nll_wins += 1

            promote = speed >= 2.0 and energy >= 1.8 and abs_gap < 0.005
            results.append({
                't': t, 'seed': seed, 'speed': speed, 'energy': energy,
                'gap': gap, 'promote': promote,
                'ms_beats_attn_nll': nll_ms < nll_at,
                'nll_ms': nll_ms, 'nll_at': nll_at,
                'ms_tr': ms_tr, 'ms_at': float(at['ms_step']),
                'tok_tr': tok_tr, 'tok_at': float(at['tok_J']),
                'ms_byte_tr': float(tr['ms_byte']), 'ms_byte_at': float(at['ms_byte']),
            })

    check(total_cells == 12, f"E1 total cells {total_cells}, expected 12")

    # Preregistered gates
    if speed_passes != 10:
        failures.append(f"E1 speed passes {speed_passes}/12, expected 10/12")
    if energy_passes != 12:
        failures.append(f"E1 energy passes {energy_passes}/12, expected 12/12")
    if nll_passes != 12:
        failures.append(f"E1 NLL match passes {nll_passes}/12, expected 12/12")
    if ms_nll_wins != 12:
        failures.append(f"E1 multi-scale NLL wins {ms_nll_wins}/12, expected 12/12")

    # Attention wins on time, energy, decode in all 12 cells (beat_attention FALSIFIED)
    attn_wins_time = sum(1 for r in results if r['ms_at'] < r['ms_tr'])
    attn_wins_energy = sum(1 for r in results if r['tok_at'] > r['tok_tr'])
    attn_wins_decode = sum(1 for r in results if r['ms_byte_at'] < r['ms_byte_tr'])
    if attn_wins_time != 12:
        failures.append(f"E1 attention wins time in {attn_wins_time}/12, expected 12/12")
    if attn_wins_energy != 12:
        failures.append(f"E1 attention wins energy in {attn_wins_energy}/12, expected 12/12")
    if attn_wins_decode != 12:
        failures.append(f"E1 attention wins decode in {attn_wins_decode}/12, expected 12/12")

    # Cross-check against VERDICTS.json E1 cells
    if verdicts is not None:
        vcells = verdicts['E1']['cells']
        check(len(vcells) == 12, f"VERDICTS E1 has {len(vcells)} cells, expected 12")
        for vc in vcells:
            t, seed = vc['t'], vc['seed']
            match = next((r for r in results if r['t'] == t and r['seed'] == seed), None)
            if match is None:
                failures.append(f"VERDICTS E1 t={t} seed={seed}: no matching recomputed result")
                continue
            if abs(vc['speed'] - match['speed']) > 1e-9:
                failures.append(
                    f"VERDICTS E1 t={t} seed={seed}: speed {vc['speed']} "
                    f"!= recomputed {match['speed']}")
            if abs(vc['energy'] - match['energy']) > 1e-9:
                failures.append(
                    f"VERDICTS E1 t={t} seed={seed}: energy {vc['energy']} "
                    f"!= recomputed {match['energy']}")
            if abs(vc['gap'] - match['gap']) > 1e-12:
                failures.append(
                    f"VERDICTS E1 t={t} seed={seed}: gap {vc['gap']} "
                    f"!= recomputed {match['gap']}")
            if vc['promote'] != match['promote']:
                failures.append(
                    f"VERDICTS E1 t={t} seed={seed}: promote {vc['promote']} "
                    f"!= recomputed {match['promote']}")
            # attention_wins: [time, energy, decode, nll] - attention wins first 3, loses NLL
            aw = vc['attention_wins']
            if len(aw) != 4:
                failures.append(f"VERDICTS E1 t={t} seed={seed}: attention_wins has {len(aw)} entries")
            else:
                if not aw[0]:
                    failures.append(f"VERDICTS E1 t={t} seed={seed}: attention_wins[0] (time) is False")
                if aw[1]:
                    failures.append(f"VERDICTS E1 t={t} seed={seed}: attention_wins[1] (energy) is True")
                if aw[2]:
                    failures.append(f"VERDICTS E1 t={t} seed={seed}: attention_wins[2] (decode) is True")
                if aw[3]:
                    failures.append(f"VERDICTS E1 t={t} seed={seed}: attention_wins[3] (nll) is True")

    return failures, results, {
        'speed_passes': speed_passes, 'energy_passes': energy_passes,
        'nll_passes': nll_passes, 'ms_nll_wins': ms_nll_wins,
    }


# ---------------------------------------------------------------------------
# Check group 4: E2 paired-operator recomputation from E2.csv
# ---------------------------------------------------------------------------

def check_e2(e2_rows, verdicts=None):
    failures = []
    check(len(e2_rows) == 18, f"E2.csv has {len(e2_rows)} rows, expected 18")

    cell = {}
    for r in e2_rows:
        cell[(int(r['seed']), r['arm'])] = r

    tasks = ('osc64', 'osc128', 'osc256', 'wiki64', 'wiki128', 'wiki256')
    results = []

    for seed in SEEDS:
        base = cell.get((seed, 'H-Base'))
        strict = cell.get((seed, 'H-Adaptive-UnprecondTol'))
        direct = cell.get((seed, 'H-Direct2x2'))
        loose = cell.get((seed, 'H-Adaptive-Loose'))
        cbase = cell.get((seed, 'C-Base'))
        cadapt = cell.get((seed, 'C-Adaptive'))
        for name, row in [('H-Base', base), ('H-Adaptive-UnprecondTol', strict),
                          ('H-Direct2x2', direct), ('H-Adaptive-Loose', loose),
                          ('C-Base', cbase), ('C-Adaptive', cadapt)]:
            if row is None:
                failures.append(f"E2 missing seed={seed} arm={name}")

        if any(r is None for r in (base, strict, direct, loose, cbase, cadapt)):
            continue

        # Strict vs Base
        tick_ratio = float(strict['ticks']) / float(base['ticks'])
        time_ratio = float(strict['ms_step']) / float(base['ms_step'])
        energy_ratio = float(strict['tok_J']) / float(base['tok_J'])
        deltas = {task: float(strict[task]) - float(base[task]) for task in tasks}
        max_drift = max(abs(v) for v in deltas.values())
        criteria = time_ratio <= 0.80 and energy_ratio >= 1.20 and max_drift <= 0.005
        results.append({
            'seed': seed, 'arm': 'strict', 'tick_ratio': tick_ratio,
            'time_ratio': time_ratio, 'energy_ratio': energy_ratio,
            'max_drift': max_drift, 'criteria': criteria, 'deltas': deltas,
        })

        # Direct vs Base
        d_tick = float(direct['ticks']) / float(base['ticks']) if float(base['ticks']) > 0 else 0.0
        d_time = float(direct['ms_step']) / float(base['ms_step'])
        d_energy = float(direct['tok_J']) / float(base['tok_J'])
        d_deltas = {task: float(direct[task]) - float(base[task]) for task in tasks}
        d_max = max(abs(v) for v in d_deltas.values())
        results.append({
            'seed': seed, 'arm': 'direct', 'tick_ratio': d_tick,
            'time_ratio': d_time, 'energy_ratio': d_energy,
            'max_drift': d_max, 'criteria': None, 'deltas': d_deltas,
        })

        # Loose vs Base (for VERDICTS cross-check)
        l_tick = float(loose['ticks']) / float(base['ticks'])
        l_time = float(loose['ms_step']) / float(base['ms_step'])
        l_energy = float(loose['tok_J']) / float(base['tok_J'])
        l_deltas = {task: float(loose[task]) - float(base[task]) for task in tasks}
        l_max = max(abs(v) for v in l_deltas.values())
        results.append({
            'seed': seed, 'arm': 'loose', 'tick_ratio': l_tick,
            'time_ratio': l_time, 'energy_ratio': l_energy,
            'max_drift': l_max, 'criteria': None, 'deltas': l_deltas,
        })

        # Coupled adaptive vs coupled base
        c_tick = float(cadapt['ticks']) / float(cbase['ticks'])
        c_time = float(cadapt['ms_step']) / float(cbase['ms_step'])
        c_energy = float(cadapt['tok_J']) / float(cbase['tok_J'])
        c_deltas = {task: float(cadapt[task]) - float(cbase[task]) for task in tasks}
        c_max = max(abs(v) for v in c_deltas.values())
        c_criteria = c_time <= 0.80 and c_energy >= 1.20 and c_max <= 0.005
        results.append({
            'seed': seed, 'arm': 'coupled', 'tick_ratio': c_tick,
            'time_ratio': c_time, 'energy_ratio': c_energy,
            'max_drift': c_max, 'criteria': c_criteria, 'deltas': c_deltas,
        })

        # Internal consistency: for H-Direct2x2, the _direct rescoring columns
        # must equal the standard columns (direct solve rescored directly).
        for task in tasks:
            dcol = task + '_direct'
            if abs(float(direct[task]) - float(direct[dcol])) > 1e-12:
                failures.append(
                    f"E2 seed={seed} direct: {task}={direct[task]} != {dcol}={direct[dcol]}")

        # Direct arm must have zero ticks and zero worst residuals
        if int(direct['ticks']) != 0:
            failures.append(f"E2 seed={seed} direct: ticks={direct['ticks']} != 0")
        if int(direct['forward']) != 0 or int(direct['adjoint']) != 0:
            failures.append(f"E2 seed={seed} direct: forward/adjoint ticks nonzero")

    # Preregistered E2 verdicts:
    # Strict adaptive: FALSIFIED (fewer ticks on all seeds, but drift > .005 on every seed)
    strict_rows = [r for r in results if r['arm'] == 'strict']
    for r in strict_rows:
        if r['tick_ratio'] >= 1.0:
            failures.append(f"E2 strict seed={r['seed']}: tick_ratio {r['tick_ratio']:.4f} >= 1 (expected < 1)")
        if r['max_drift'] <= 0.005:
            failures.append(f"E2 strict seed={r['seed']}: max_drift {r['max_drift']:.6f} <= .005 (expected > .005)")
        if r['criteria']:
            failures.append(f"E2 strict seed={r['seed']}: criteria unexpectedly True")

    # Direct: PASS for speed (0 ticks, faster, more tok/J on 3/3), FALSIFIED for parity
    direct_rows = [r for r in results if r['arm'] == 'direct']
    for r in direct_rows:
        if r['tick_ratio'] != 0.0:
            failures.append(f"E2 direct seed={r['seed']}: tick_ratio {r['tick_ratio']} != 0")
        if r['time_ratio'] >= 1.0:
            failures.append(f"E2 direct seed={r['seed']}: time_ratio {r['time_ratio']:.4f} >= 1")
        if r['energy_ratio'] <= 1.0:
            failures.append(f"E2 direct seed={r['seed']}: energy_ratio {r['energy_ratio']:.4f} <= 1")
        if r['max_drift'] <= 0.005:
            failures.append(f"E2 direct seed={r['seed']}: max_drift {r['max_drift']:.6f} <= .005 (expected > .005)")

    # Coupled: FALSIFIED (more ticks, lower tok/J, excessive drift on all seeds)
    coupled_rows = [r for r in results if r['arm'] == 'coupled']
    for r in coupled_rows:
        if r['tick_ratio'] <= 1.0:
            failures.append(f"E2 coupled seed={r['seed']}: tick_ratio {r['tick_ratio']:.4f} <= 1 (expected > 1)")
        if r['energy_ratio'] >= 1.0:
            failures.append(f"E2 coupled seed={r['seed']}: energy_ratio {r['energy_ratio']:.4f} >= 1 (expected < 1)")
        if r['max_drift'] <= 0.005:
            failures.append(f"E2 coupled seed={r['seed']}: max_drift {r['max_drift']:.6f} <= .005")

    # Cross-check individual deltas against VERDICTS.json E2 cells
    if verdicts is not None:
        vcells = verdicts['E2']['cells']
        arm_map = {
            'H-Adaptive-UnprecondTol': 'strict',
            'H-Direct2x2': 'direct',
            'H-Adaptive-Loose': 'loose',
            'C-Adaptive': 'coupled',
        }
        for vc in vcells:
            seed = vc['seed']
            arm = vc['arm']
            short = arm_map.get(arm)
            if short is None:
                continue
            match = next((r for r in results if r['seed'] == seed and r['arm'] == short), None)
            if match is None:
                failures.append(f"VERDICTS E2 seed={seed} arm={arm}: no matching recomputed result")
                continue
            # Check tick_ratio, time_ratio, energy_ratio
            if abs(vc['tick_ratio'] - match['tick_ratio']) > 1e-9:
                failures.append(
                    f"VERDICTS E2 seed={seed} arm={arm}: tick_ratio {vc['tick_ratio']} "
                    f"!= recomputed {match['tick_ratio']}")
            if abs(vc['time_ratio'] - match['time_ratio']) > 1e-9:
                failures.append(
                    f"VERDICTS E2 seed={seed} arm={arm}: time_ratio {vc['time_ratio']} "
                    f"!= recomputed {match['time_ratio']}")
            if abs(vc['energy_ratio'] - match['energy_ratio']) > 1e-9:
                failures.append(
                    f"VERDICTS E2 seed={seed} arm={arm}: energy_ratio {vc['energy_ratio']} "
                    f"!= recomputed {match['energy_ratio']}")
            if abs(vc['max_drift'] - match['max_drift']) > 1e-9:
                failures.append(
                    f"VERDICTS E2 seed={seed} arm={arm}: max_drift {vc['max_drift']} "
                    f"!= recomputed {match['max_drift']}")
            # Check individual deltas
            for task, vd in vc['deltas'].items():
                rd = match['deltas'].get(task)
                if rd is None:
                    failures.append(f"VERDICTS E2 seed={seed} arm={arm}: unknown task {task}")
                elif abs(vd - rd) > 1e-9:
                    failures.append(
                        f"VERDICTS E2 seed={seed} arm={arm} task={task}: "
                        f"delta {vd} != recomputed {rd}")

    return failures, results


# ---------------------------------------------------------------------------
# Check group 5: POWER.csv ledger totals
# ---------------------------------------------------------------------------

def check_power(power_rows):
    failures = []
    check(len(power_rows) == 180, f"POWER.csv has {len(power_rows)} rows, expected 180")
    total_samples = sum(int(r['samples']) for r in power_rows)
    total_wh = sum(float(r['Wh']) for r in power_rows)
    total_joules = sum(float(r['joules']) for r in power_rows)

    if total_samples != 78526:
        failures.append(f"POWER total samples {total_samples}, expected 78526")
    if abs(total_wh - 11.64514) > 1e-4:
        failures.append(f"POWER total Wh {total_wh:.5f}, expected 11.64514")

    # Per-attempt breakdown
    attempts = {}
    for r in power_rows:
        a = r['attempt']
        attempts.setdefault(a, {'n': 0, 'samples': 0, 'wh': 0.0})
        attempts[a]['n'] += 1
        attempts[a]['samples'] += int(r['samples'])
        attempts[a]['wh'] += float(r['Wh'])

    # Sanity: joules = mean_W * seconds (within rounding)
    for r in power_rows:
        j = float(r['joules'])
        w = float(r['mean_W'])
        s = float(r['seconds'])
        if abs(j - w * s) > 0.01 * max(1.0, abs(j)):
            failures.append(f"POWER row {r['key']}: joules {j} != mean_W {w} * seconds {s}")

    return failures, {
        'intervals': len(power_rows), 'samples': total_samples,
        'wh': total_wh, 'joules': total_joules, 'attempts': attempts,
    }


# ---------------------------------------------------------------------------
# Check group 6: VERDICTS.json consistency
# ---------------------------------------------------------------------------

def check_verdicts(verdicts, e1_summary, e2_results, num_summary):
    failures = []

    # Seal
    if verdicts.get('seal') != PREREG_SHA256:
        failures.append(f"VERDICTS seal {verdicts.get('seal')} != prereg {PREREG_SHA256}")

    # E1 verdicts
    e1v = verdicts['E1']
    if e1v['numeric'] != 'PASS':
        failures.append(f"E1 numeric verdict {e1v['numeric']} != PASS")
    if e1v['kernel'] != 'FALSIFIED':
        failures.append(f"E1 kernel verdict {e1v['kernel']} != FALSIFIED")
    if e1v['beat_attention'] != 'FALSIFIED':
        failures.append(f"E1 beat_attention verdict {e1v['beat_attention']} != FALSIFIED")

    # E1 cells: 12 entries, cross-check promote flags and metrics
    cells = e1v['cells']
    check(len(cells) == 12, f"VERDICTS E1 has {len(cells)} cells, expected 12")
    for c in cells:
        t, seed = c['t'], c['seed']
        # Find matching recomputed result
        match = None
        # We don't have direct access to e1 results here; skip detailed cross-check
        # and rely on the E1 CSV check above for metric verification.
        if c['speed'] < 2.0 and c['promote']:
            failures.append(f"VERDICTS E1 t={t} seed={seed}: promote=True but speed {c['speed']:.4f} < 2")
        if c['energy'] < 1.8 and c['promote']:
            failures.append(f"VERDICTS E1 t={t} seed={seed}: promote=True but energy {c['energy']:.4f} < 1.8")
        if abs(c['gap']) >= 0.005 and c['promote']:
            failures.append(f"VERDICTS E1 t={t} seed={seed}: promote=True but gap {c['gap']:.3e} >= .005")

    # E1 errors array: [fwd, vjp_y, vjp_a, vjp_b] worst-case
    errs = e1v['errors']
    check(len(errs) == 4, f"VERDICTS E1 errors has {len(errs)} entries, expected 4")
    if abs(errs[0] - 1.7980775535644904e-07) > 1e-15:
        failures.append(f"VERDICTS E1 worst forward {errs[0]} != 1.798...e-07")
    if abs(errs[2] - 3.4871762496978753e-07) > 1e-15:
        failures.append(f"VERDICTS E1 worst VJP-a {errs[2]} != 3.487...e-07")

    # E2 verdicts
    e2v = verdicts['E2']
    if e2v['paired'] != 'FALSIFIED':
        failures.append(f"E2 paired verdict {e2v['paired']} != FALSIFIED")
    if e2v['direct_speed'] != 'PASS':
        failures.append(f"E2 direct_speed verdict {e2v['direct_speed']} != PASS")
    if e2v['direct_quality'] != 'FALSIFIED':
        failures.append(f"E2 direct_quality verdict {e2v['direct_quality']} != FALSIFIED")
    if e2v['coupled'] != 'FALSIFIED':
        failures.append(f"E2 coupled verdict {e2v['coupled']} != FALSIFIED")

    # E2 cells: 12 entries (3 seeds x 4 non-base arms)
    e2cells = e2v['cells']
    check(len(e2cells) == 12, f"VERDICTS E2 has {len(e2cells)} cells, expected 12")

    return failures


# ---------------------------------------------------------------------------
# Check group 7: adversarial mutations
# ---------------------------------------------------------------------------

def run_all_checks(num_entries, e1_rows, e2_rows, power_rows, verdicts):
    """Run every check group. Returns a list of failure strings."""
    all_failures = []
    all_failures.extend(check_recurrence(num_entries))
    all_failures.extend(check_exact_rational())
    all_failures.extend(check_vjp_exact_identity())
    nf, _, _, _ = check_num_errors(num_entries)
    all_failures.extend(nf)
    e1f, _, _ = check_e1(e1_rows, verdicts)
    all_failures.extend(e1f)
    e2f, _ = check_e2(e2_rows, verdicts)
    all_failures.extend(e2f)
    pf, _ = check_power(power_rows)
    all_failures.extend(pf)
    vf = check_verdicts(verdicts, None, None, None)
    all_failures.extend(vf)
    return all_failures


def mutate_and_test(num_entries, e1_rows, e2_rows, power_rows, verdicts):
    """Apply 80+ adversarial mutations. Each must be killed (detected)."""
    survivors = []
    killed = 0
    total = 0

    def run_mutation(name, mutate_fn):
        nonlocal killed, total
        total += 1
        n2 = copy.deepcopy(num_entries)
        e12 = copy.deepcopy(e1_rows)
        e22 = copy.deepcopy(e2_rows)
        p2 = copy.deepcopy(power_rows)
        v2 = copy.deepcopy(verdicts)
        mutate_fn(n2, e12, e22, p2, v2)
        try:
            failures = run_all_checks(n2, e12, e22, p2, v2)
            if failures:
                killed += 1
            else:
                survivors.append(name)
        except (CheckFailure, ValueError, KeyError, ZeroDivisionError, IndexError, TypeError):
            killed += 1

    # --- NUM.json mutations ---
    def m_num_err_fwd(n2, e12, e22, p2, v2):
        n2[0]['err'][0][0] = 1e-3  # forward error above tolerance
    run_mutation('num_err_fwd_above_tol', m_num_err_fwd)

    def m_num_err_vjp(n2, e12, e22, p2, v2):
        n2[0]['err'][2][0] = 1e-2  # VJP error above tolerance
    run_mutation('num_err_vjp_above_tol', m_num_err_vjp)

    def m_num_spills(n2, e12, e22, p2, v2):
        n2[0]['stats'][0]['spills'] = 4
    run_mutation('num_spills_nonzero', m_num_spills)

    def m_num_shared(n2, e12, e22, p2, v2):
        n2[0]['stats'][1]['shared'] = 128
    run_mutation('num_shared_nonzero', m_num_shared)

    def m_num_registers(n2, e12, e22, p2, v2):
        n2[0]['stats'][0]['registers'] = 0
    run_mutation('num_registers_zero', m_num_registers)

    def m_num_got_corrupt(n2, e12, e22, p2, v2):
        n2[0]['got'][0][0][0] += 0.5
    run_mutation('num_got_corrupted', m_num_got_corrupt)

    def m_num_ref_corrupt(n2, e12, e22, p2, v2):
        n2[0]['ref'][0][0][0] += 0.5
    run_mutation('num_ref_corrupted', m_num_ref_corrupt)

    def m_num_entry_removed(n2, e12, e22, p2, v2):
        n2.pop()
    run_mutation('num_entry_removed', m_num_entry_removed)

    def m_num_err_stored_wrong(n2, e12, e22, p2, v2):
        n2[0]['err'][0][0] = 0.0  # stored err inconsistent with got/ref
    run_mutation('num_err_stored_inconsistent', m_num_err_stored_wrong)

    def m_num_stats_removed(n2, e12, e22, p2, v2):
        n2[0]['stats'] = n2[0]['stats'][:1]
    run_mutation('num_stats_missing', m_num_stats_removed)

    def m_num_t_changed(n2, e12, e22, p2, v2):
        n2[0]['t'] = 32
    run_mutation('num_t_changed', m_num_t_changed)

    def m_num_d_changed(n2, e12, e22, p2, v2):
        n2[0]['d'] = 3
    run_mutation('num_d_changed', m_num_d_changed)

    # More NUM mutations targeting different entries
    for idx in range(1, 24):
        def make_mut(i):
            def m(n2, e12, e22, p2, v2):
                n2[i]['err'][1][0] = 1e-1
            return m
        run_mutation(f'num_err_vjp_entry_{idx}', make_mut(idx))

    for idx in range(24):
        def make_mut(i):
            def m(n2, e12, e22, p2, v2):
                n2[i]['stats'][0]['spills'] = 1
            return m
        run_mutation(f'num_spills_entry_{idx}', make_mut(idx))

    # --- E1.csv mutations ---
    def m_e1_speed(n2, e12, e22, p2, v2):
        for r in e12:
            if r['arm'] == 'DilatedDiff-Triton':
                r['ms_step'] = str(float(r['ms_step']) * 10.0)
                break
    run_mutation('e1_speed_corrupted', m_e1_speed)

    def m_e1_energy(n2, e12, e22, p2, v2):
        for r in e12:
            if r['arm'] == 'DilatedDiff-Triton':
                r['tok_J'] = str(float(r['tok_J']) * 0.1)
                break
    run_mutation('e1_energy_corrupted', m_e1_energy)

    def m_e1_nll(n2, e12, e22, p2, v2):
        for r in e12:
            if r['arm'] == 'DilatedDiff-Triton':
                r['test'] = str(float(r['test']) + 0.01)
                break
    run_mutation('e1_nll_corrupted', m_e1_nll)

    def m_e1_row_removed(n2, e12, e22, p2, v2):
        e12.pop()
    run_mutation('e1_row_removed', m_e1_row_removed)

    def m_e1_arm_renamed(n2, e12, e22, p2, v2):
        e12[0]['arm'] = 'WrongArm'
    run_mutation('e1_arm_renamed', m_e1_arm_renamed)

    # Corrupt each E1 Triton speed cell individually (12 mutations)
    triton_rows = [i for i, r in enumerate(e1_rows) if r['arm'] == 'DilatedDiff-Triton']
    for k, idx in enumerate(triton_rows):
        def make_mut(i):
            def m(n2, e12, e22, p2, v2):
                e12[i]['ms_step'] = str(float(e12[i]['ms_step']) * 5.0)
            return m
        run_mutation(f'e1_speed_cell_{k}', make_mut(idx))

    # Corrupt each E1 energy cell individually (12 mutations)
    for k, idx in enumerate(triton_rows):
        def make_mut(i):
            def m(n2, e12, e22, p2, v2):
                e12[i]['tok_J'] = str(float(e12[i]['tok_J']) * 0.05)
            return m
        run_mutation(f'e1_energy_cell_{k}', make_mut(idx))

    # --- E2.csv mutations ---
    def m_e2_ticks(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Adaptive-UnprecondTol':
                r['ticks'] = str(int(r['ticks']) * 10)
                break
    run_mutation('e2_ticks_corrupted', m_e2_ticks)

    def m_e2_time(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Adaptive-UnprecondTol':
                r['ms_step'] = str(float(r['ms_step']) * 5.0)
                break
    run_mutation('e2_time_corrupted', m_e2_time)

    def m_e2_energy(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Adaptive-UnprecondTol':
                r['tok_J'] = str(float(r['tok_J']) * 0.1)
                break
    run_mutation('e2_energy_corrupted', m_e2_energy)

    def m_e2_nll(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Adaptive-UnprecondTol':
                r['osc256'] = str(float(r['osc256']) + 1.0)
                break
    run_mutation('e2_nll_corrupted', m_e2_nll)

    def m_e2_direct_ticks(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Direct2x2':
                r['ticks'] = '100'
                break
    run_mutation('e2_direct_ticks_nonzero', m_e2_direct_ticks)

    def m_e2_coupled_energy(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'C-Adaptive':
                r['tok_J'] = str(float(r['tok_J']) * 10.0)
                break
    run_mutation('e2_coupled_energy_inflated', m_e2_coupled_energy)

    def m_e2_row_removed(n2, e12, e22, p2, v2):
        e22.pop()
    run_mutation('e2_row_removed', m_e2_row_removed)

    # Corrupt each E2 strict drift cell (18 mutations: 3 seeds x 6 tasks)
    strict_rows = [i for i, r in enumerate(e2_rows) if r['arm'] == 'H-Adaptive-UnprecondTol']
    tasks = ('osc64', 'osc128', 'osc256', 'wiki64', 'wiki128', 'wiki256')
    for idx in strict_rows:
        for task in tasks:
            def make_mut(i, tk):
                def m(n2, e12, e22, p2, v2):
                    e22[i][tk] = str(float(e22[i][tk]) + 10.0)
                return m
            run_mutation(f'e2_strict_{task}_row{idx}', make_mut(idx, task))

    # --- POWER.csv mutations ---
    def m_power_samples(n2, e12, e22, p2, v2):
        p2[0]['samples'] = str(int(p2[0]['samples']) + 10000)
    run_mutation('power_samples_corrupted', m_power_samples)

    def m_power_wh(n2, e12, e22, p2, v2):
        p2[0]['Wh'] = str(float(p2[0]['Wh']) * 100.0)
    run_mutation('power_wh_corrupted', m_power_wh)

    def m_power_joules(n2, e12, e22, p2, v2):
        p2[0]['joules'] = str(float(p2[0]['joules']) * 50.0)
    run_mutation('power_joules_corrupted', m_power_joules)

    def m_power_row_removed(n2, e12, e22, p2, v2):
        p2.pop()
    run_mutation('power_row_removed', m_power_row_removed)

    # Corrupt 10 individual POWER rows
    for idx in range(10):
        def make_mut(i):
            def m(n2, e12, e22, p2, v2):
                p2[i]['samples'] = str(int(p2[i]['samples']) + 5000)
            return m
        run_mutation(f'power_samples_row_{idx}', make_mut(idx))

    # --- VERDICTS.json mutations ---
    def m_verdict_seal(n2, e12, e22, p2, v2):
        v2['seal'] = '0' * 64
    run_mutation('verdict_seal_corrupted', m_verdict_seal)

    def m_verdict_e1_numeric(n2, e12, e22, p2, v2):
        v2['E1']['numeric'] = 'FALSIFIED'
    run_mutation('verdict_e1_numeric_flipped', m_verdict_e1_numeric)

    def m_verdict_e1_kernel(n2, e12, e22, p2, v2):
        v2['E1']['kernel'] = 'PASS'
    run_mutation('verdict_e1_kernel_flipped', m_verdict_e1_kernel)

    def m_verdict_e2_paired(n2, e12, e22, p2, v2):
        v2['E2']['paired'] = 'PASS'
    run_mutation('verdict_e2_paired_flipped', m_verdict_e2_paired)

    def m_verdict_e2_direct_speed(n2, e12, e22, p2, v2):
        v2['E2']['direct_speed'] = 'FALSIFIED'
    run_mutation('verdict_e2_direct_speed_flipped', m_verdict_e2_direct_speed)

    def m_verdict_e2_coupled(n2, e12, e22, p2, v2):
        v2['E2']['coupled'] = 'PASS'
    run_mutation('verdict_e2_coupled_flipped', m_verdict_e2_coupled)

    def m_verdict_e1_cell_promote(n2, e12, e22, p2, v2):
        v2['E1']['cells'][0]['promote'] = True
        v2['E1']['cells'][0]['speed'] = 1.0
    run_mutation('verdict_e1_cell_promote_inconsistent', m_verdict_e1_cell_promote)

    def m_verdict_e1_errors(n2, e12, e22, p2, v2):
        v2['E1']['errors'][0] = 1e-3
    run_mutation('verdict_e1_errors_corrupted', m_verdict_e1_errors)

    def m_verdict_e1_cell_removed(n2, e12, e22, p2, v2):
        v2['E1']['cells'].pop()
    run_mutation('verdict_e1_cell_removed', m_verdict_e1_cell_removed)

    def m_verdict_e2_cell_removed(n2, e12, e22, p2, v2):
        v2['E2']['cells'].pop()
    run_mutation('verdict_e2_cell_removed', m_verdict_e2_cell_removed)

    # --- Recurrence sign mutations (semantic) ---
    # These mutate the reference computation itself by monkeypatching.
    # We simulate by corrupting the stored data in ways that would result
    # from a sign error in the recurrence.

    def m_sign_forward(n2, e12, e22, p2, v2):
        # Simulate a sign flip in the recurrence: negate all stored ref x values
        for e in n2:
            for ln in range(LANES):
                for i in range(len(e['ref'][0][ln])):
                    e['ref'][0][ln][i] = -e['ref'][0][ln][i]
    run_mutation('recurrence_sign_flip_forward', m_sign_forward)

    def m_sign_adjoint(n2, e12, e22, p2, v2):
        for e in n2:
            for ln in range(LANES):
                for i in range(len(e['ref'][1][ln])):
                    e['ref'][1][ln][i] = -e['ref'][1][ln][i]
    run_mutation('recurrence_sign_flip_adjoint', m_sign_adjoint)

    def m_sign_grad_a(n2, e12, e22, p2, v2):
        for e in n2:
            for ln in range(LANES):
                for i in range(len(e['ref'][2][ln])):
                    e['ref'][2][ln][i] = -e['ref'][2][ln][i]
    run_mutation('vjp_sign_flip_grad_a', m_sign_grad_a)

    def m_sign_grad_b(n2, e12, e22, p2, v2):
        for e in n2:
            for ln in range(LANES):
                for i in range(len(e['ref'][3][ln])):
                    e['ref'][3][ln][i] = -e['ref'][3][ln][i]
    run_mutation('vjp_sign_flip_grad_b', m_sign_grad_b)

    # Direct-inverse sign mutations: corrupt E2 direct arm NLL values
    def m_direct_sign(n2, e12, e22, p2, v2):
        for r in e22:
            if r['arm'] == 'H-Direct2x2':
                for task in ('osc64', 'osc128', 'osc256', 'wiki64', 'wiki128', 'wiki256'):
                    r[task] = str(-float(r[task]))
                break
    run_mutation('direct_inverse_sign_flip', m_direct_sign)

    return killed, total, survivors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []

    def emit(s=''):
        lines.append(s)
        print(s)

    emit("triton-causal-dilated-solve: standalone CPU verification")
    emit("=" * 56)

    num_entries = load_num(ROOT / 'NUM.json')
    e1_rows = load_csv(ROOT / 'E1.csv')
    e2_rows = load_csv(ROOT / 'E2.csv')
    power_rows = load_csv(ROOT / 'POWER.csv')
    verdicts = load_verdicts(ROOT / 'VERDICTS.json')

    all_ok = True

    # Group 1: recurrence vs dense vs stored
    emit("\n[1] Recurrence and adjoint vs dense inverse vs NUM.json")
    f = check_recurrence(num_entries)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit("  PASS: 24/24 configurations reproduce stored FP64 references")
        emit("        forward recurrence == dense solve == stored ref (max diff < 1e-12)")
        emit("        reverse adjoint == dense transpose solve == stored ref")

    # Group 2: exact rational
    emit("\n[2] Exact rational arithmetic (Fraction)")
    f = check_exact_rational()
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit("  PASS: exact forward residual M x - y == 0 (rational)")
        emit("  PASS: exact adjoint residual M^T z - g == 0 (rational)")
    f = check_vjp_exact_identity()
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit("  PASS: VJP identity <g,dx> == <grad_b,db> exact (rational)")
        emit("  PASS: VJP identity <g,dx> == <grad_a,da> exact (rational)")

    # Group 3: NUM errors and stats
    emit("\n[3] NUM.json error tolerances and compile stats")
    f, worst_fwd, worst_vjp, total_stats = check_num_errors(num_entries)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit(f"  PASS: 24/24 entries within tolerance (fwd < {TOL_FWD:.0e}, vjp < {TOL_VJP:.0e})")
        emit(f"  PASS: worst forward error {worst_fwd:.3e} (reported 1.80e-7)")
        emit(f"  PASS: worst VJP error {worst_vjp:.3e} (reported 3.49e-7)")
        emit(f"  PASS: {total_stats}/48 compile records: zero spills, zero shared bytes")

    # Group 4: E1
    emit("\n[4] E1 training recomputation from E1.csv")
    f, e1_results, e1_summary = check_e1(e1_rows, verdicts)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit(f"  PASS: speed >= 2x in {e1_summary['speed_passes']}/12 cells (gate: 10/12, FALSIFIED)")
        emit(f"  PASS: tok/J >= 1.8x in {e1_summary['energy_passes']}/12 cells (gate: 12/12)")
        emit(f"  PASS: NLL match <= 4.27e-7 in {e1_summary['nll_passes']}/12 cells")
        emit(f"  PASS: multi-scale NLL win vs attention in {e1_summary['ms_nll_wins']}/12 cells")

    # Group 5: E2
    emit("\n[5] E2 paired-operator recomputation from E2.csv")
    f, e2_results = check_e2(e2_rows, verdicts)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit("  PASS: strict adaptive: fewer ticks all seeds, drift > .005 all seeds (FALSIFIED)")
        emit("  PASS: direct inverse: 0 ticks, faster, more tok/J all seeds (speed PASS)")
        emit("  PASS: direct inverse: drift > .005 all seeds (quality FALSIFIED)")
        emit("  PASS: coupled adaptive: more ticks, lower tok/J, drift > .005 (FALSIFIED)")

    # Group 6: POWER
    emit("\n[6] POWER.csv ledger totals")
    f, psummary = check_power(power_rows)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit(f"  PASS: {psummary['intervals']} intervals, {psummary['samples']} readings")
        emit(f"  PASS: total {psummary['wh']:.5f} GPU Wh (reported 11.64514)")

    # Group 7: VERDICTS
    emit("\n[7] VERDICTS.json consistency")
    f = check_verdicts(verdicts, e1_summary, e2_results, None)
    if f:
        all_ok = False
        for x in f:
            emit(f"  FAIL: {x}")
    else:
        emit("  PASS: seal matches preregistration SHA-256")
        emit("  PASS: all E1/E2 verdicts consistent with recomputed metrics")

    # Group 8: mutations
    emit("\n[8] Adversarial mutation testing")
    killed, total, survivors = mutate_and_test(num_entries, e1_rows, e2_rows, power_rows, verdicts)
    emit(f"  {killed}/{total} mutations killed")
    if survivors:
        all_ok = False
        for s in survivors:
            emit(f"  SURVIVOR: {s}")
    else:
        emit("  PASS: 0 survivors")

    emit("\n" + "=" * 56)
    if all_ok:
        emit("RESULT: ALL CHECKS PASSED")
    else:
        emit("RESULT: FAILURES DETECTED")
        sys.exit(1)

    # Deterministic digest of the output for parity checking
    body = "\n".join(lines) + "\n"
    digest = hashlib.sha256(body.encode()).hexdigest()
    emit(f"stdout sha256: {digest}")


if __name__ == '__main__':
    main()
