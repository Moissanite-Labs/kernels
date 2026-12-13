#!/usr/bin/env python3
"""Exact stdlib verifier for the Lagged-Epoch Ring-Buffer Doorbell & 0-ULP Argmax Guard.

Zero external dependencies (stdlib int, fractions.Fraction, hashlib, json, struct).
Zero bare assert statements. Deterministic output across -I -B, -I -O -B, -I -B -W error.
"""

from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

SCHEMA_VERSION = "ring_doorbell_gumbel_guard.v1"
UINT64_MAX = (1 << 64) - 1
TRACE_STEPS = 1024


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_add(a: float, b: float) -> float:
    return _f32(_f32(a) + _f32(b))


def _f64_add(a: float, b: float) -> float:
    return float(a) + float(b)


def _next_lcg(state: int) -> int:
    return (state * 6364136223846793005 + 1442695040888963407) & UINT64_MAX


def _step_doorbell_schedule(
    head: int, c: int, lag_max: int, step: int, rng: int
) -> tuple[int, int, int]:
    """Deterministic producer/consumer step keeping 0 <= head - c <= lag_max."""
    next_head = head + 1
    rng = _next_lcg(rng)
    # Exercise minimum lag (0), full saturation (lag_max), and bursty catch-up.
    period = 2 * (lag_max + 2)
    mode = step % period
    if mode < lag_max + 2:
        # Hold consumer so lag climbs all the way to lag_max.
        next_c = c
    elif mode == period - 1:
        # Full catch-up to next_head (zero lag).
        next_c = next_head
    else:
        span = next_head - c
        adv = int(rng % (span + 1)) if span > 0 else 0
        next_c = c + adv
    # Enforce hard lag ceiling: next_head - next_c <= lag_max.
    if next_head - next_c > lag_max:
        next_c = next_head - lag_max
    return next_head, next_c, rng


def simulate_ring_trace(
    R: int, lag_max: int, steps: int, base_epoch: int, schedule_seed: int
) -> dict[str, int]:
    """Simulate a deterministic doorbell trace and audit every active slot."""
    _require(isinstance(R, int) and R >= 1, "R must be positive integer")
    _require(isinstance(lag_max, int) and lag_max >= 0, "lag_max must be nonnegative")
    _require(isinstance(steps, int) and steps >= 1, "steps must be positive")
    _require(isinstance(base_epoch, int) and base_epoch >= 0, "base_epoch must be nonnegative")

    head = base_epoch
    c = base_epoch
    rng = schedule_seed & UINT64_MAX
    collisions = 0
    slot_checks = 0
    bijection_checks = 0
    first_collision_step = -1
    first_head = -1
    first_c = -1
    first_next_slot = -1
    first_collided_slot = -1

    for step in range(steps):
        _require(c <= head, "consumer overtook producer")
        _require(head - c <= lag_max, "consumer lag exceeded lag_max")
        _require(head < UINT64_MAX, "64-bit epoch wrap violation")

        next_epoch = head + 1
        next_slot = next_epoch % R

        # Check every active consumer slot k in [c, head] against next_slot.
        seen_slots: set[int] = {next_slot}
        step_collided = False
        for k in range(c, head + 1):
            slot_checks += 1
            k_slot = k % R
            if k_slot == next_slot:
                collisions += 1
                if first_collision_step < 0:
                    first_collision_step = step
                    first_head = head
                    first_c = c
                    first_next_slot = next_slot
                    first_collided_slot = k_slot
                step_collided = True
            seen_slots.add(k_slot)

        if R >= lag_max + 2:
            expected_distinct = (head + 1) - c + 1
            _require(not step_collided, "unexpected collision on R >= lag_max + 2")
            _require(
                len(seen_slots) == expected_distinct,
                "active window slots not pairwise distinct",
            )

        # Verify epoch-to-slot bijection on [c, c + R) periodically.
        if step % 64 == 0:
            bijection_checks += 1
            window_slots = {(c + offset) % R for offset in range(R)}
            _require(len(window_slots) == R, "window slot bijection failed")

        next_head, next_c, rng = _step_doorbell_schedule(head, c, lag_max, step, rng)
        _require(next_head == head + 1, "producer epoch not strictly monotonic")
        _require(next_c >= c, "consumer epoch regressed")
        _require(next_c <= next_head, "consumer exceeded next_head")
        head = next_head
        c = next_c

    return {
        "collisions": collisions,
        "slot_checks": slot_checks,
        "bijection_checks": bijection_checks,
        "final_head": head,
        "final_c": c,
        "first_collision_step": first_collision_step,
        "first_head": first_head,
        "first_c": first_c,
        "first_next_slot": first_next_slot,
        "first_collided_slot": first_collided_slot,
    }


def run_exhaustive_ring_iff(max_lag: int, max_R: int, max_base_c: int) -> tuple[int, int]:
    """Exhaustively check iff: safe(R, lag_max) == (R >= lag_max + 2)."""
    _require(max_lag >= 0 and max_R >= 1 and max_base_c >= 0, "invalid exhaustive bounds")
    pairs_checked = 0
    iff_matches = 0
    for lag_max in range(max_lag + 1):
        for R in range(1, max_R + 1):
            pairs_checked += 1
            all_safe = True
            for c in range(max_base_c + 1):
                for lag in range(lag_max + 1):
                    head = c + lag
                    next_slot = (head + 1) % R
                    for k in range(c, head + 1):
                        if k % R == next_slot:
                            all_safe = False
                            break
                    if not all_safe:
                        break
                if not all_safe:
                    break
            if all_safe == (R >= lag_max + 2):
                iff_matches += 1
    return pairs_checked, iff_matches


def _cleared_le(a_num: int, a_den: int, b_num: int, b_den: int) -> bool:
    _require(a_den > 0 and b_den > 0, "denominator must be positive")
    return a_num * b_den <= b_num * a_den


def _cleared_lt(a_num: int, a_den: int, b_num: int, b_den: int) -> bool:
    _require(a_den > 0 and b_den > 0, "denominator must be positive")
    return a_num * b_den < b_num * a_den


def _rat_add(a_num: int, a_den: int, b_num: int, b_den: int) -> tuple[int, int]:
    _require(a_den > 0 and b_den > 0, "denominator must be positive")
    num = a_num * b_den + b_num * a_den
    den = a_den * b_den
    g = math.gcd(abs(num), den)
    return num // g, den // g


def _rat_sub(a_num: int, a_den: int, b_num: int, b_den: int) -> tuple[int, int]:
    return _rat_add(a_num, a_den, -b_num, b_den)


def evaluate_gumbel_case(case: dict[str, Any]) -> dict[str, Any]:
    """Independently evaluate an exact-interval Gumbel-Max case with Fraction + cleared int."""
    K = case["K"]
    cands = case["candidates"]
    _require(isinstance(K, int) and K >= 2, "K must be >= 2")
    _require(isinstance(cands, list) and len(cands) == K, "candidate count mismatch")

    eps_num = case["eps_num"]
    eps_den = case["eps_den"]
    _require(isinstance(eps_num, int) and isinstance(eps_den, int), "eps must be int")
    _require(eps_den > 0 and eps_num >= 0, "eps must be nonnegative rational")
    eps_frac = Fraction(eps_num, eps_den)

    lo_pairs: list[tuple[int, int]] = []
    hi_pairs: list[tuple[int, int]] = []
    lo_fracs: list[Fraction] = []
    hi_fracs: list[Fraction] = []

    for c in cands:
        ll_n, ll_d = c["logit_lo_num"], c["logit_lo_den"]
        lh_n, lh_d = c["logit_hi_num"], c["logit_hi_den"]
        gl_n, gl_d = c["gumbel_lo_num"], c["gumbel_lo_den"]
        gh_n, gh_d = c["gumbel_hi_num"], c["gumbel_hi_den"]
        for d in (ll_d, lh_d, gl_d, gh_d):
            _require(isinstance(d, int) and d > 0, "candidate denominator must be positive")
        _require(_cleared_le(ll_n, ll_d, lh_n, lh_d), "inverted logit bracket")
        _require(_cleared_le(gl_n, gl_d, gh_n, gh_d), "inverted gumbel bracket")

        lo_n, lo_d = _rat_add(ll_n, ll_d, gl_n, gl_d)
        hi_n, hi_d = _rat_add(lh_n, lh_d, gh_n, gh_d)
        _require(_cleared_le(lo_n, lo_d, hi_n, hi_d), "inverted total bracket")

        f_lo = Fraction(ll_n, ll_d) + Fraction(gl_n, gl_d)
        f_hi = Fraction(lh_n, lh_d) + Fraction(gh_n, gh_d)
        _require(f_lo.numerator == lo_n and f_lo.denominator == lo_d, "Fraction/int lo mismatch")
        _require(f_hi.numerator == hi_n and f_hi.denominator == hi_d, "Fraction/int hi mismatch")

        lo_pairs.append((lo_n, lo_d))
        hi_pairs.append((hi_n, hi_d))
        lo_fracs.append(f_lo)
        hi_fracs.append(f_hi)

    # Identify unique candidate w where L_w > U_j for all j != w.
    winners: list[int] = []
    for i in range(K):
        clears_all = True
        for j in range(K):
            if j == i:
                continue
            int_ok = _cleared_lt(hi_pairs[j][0], hi_pairs[j][1], lo_pairs[i][0], lo_pairs[i][1])
            frac_ok = hi_fracs[j] < lo_fracs[i]
            _require(int_ok == frac_ok, "cleared-int vs Fraction ordering mismatch")
            if not int_ok:
                clears_all = False
                break
        if clears_all:
            winners.append(i)

    _require(len(winners) <= 1, "multiple strict interval winners impossible")

    if len(winners) == 1:
        w = winners[0]
        # Compute exact minimum margin min_{j != w} (L_w - U_j).
        min_margin_n: int | None = None
        min_margin_d: int | None = None
        min_margin_f: Fraction | None = None
        for j in range(K):
            if j == w:
                continue
            mn, md = _rat_sub(lo_pairs[w][0], lo_pairs[w][1], hi_pairs[j][0], hi_pairs[j][1])
            mf = lo_fracs[w] - hi_fracs[j]
            _require(mf.numerator == mn and mf.denominator == md, "margin Fraction mismatch")
            _require(mn > 0, "certified winner must have strictly positive margin")
            if min_margin_n is None or _cleared_lt(mn, md, min_margin_n, min_margin_d):
                min_margin_n, min_margin_d, min_margin_f = mn, md, mf

        _require(min_margin_n is not None and min_margin_d is not None, "missing margin")
        _require(min_margin_f is not None, "missing fraction margin")

        # Verify 4 extremal/adversarial realizations inside [L_i, U_i] all choose w.
        realizations: list[list[Fraction]] = [
            [lo_fracs[i] if i == w else hi_fracs[i] for i in range(K)],
            [hi_fracs[i] if i == w else lo_fracs[i] for i in range(K)],
            [(lo_fracs[i] + hi_fracs[i]) / 2 for i in range(K)],
            [lo_fracs[i] if (i % 2 == 0) else hi_fracs[i] for i in range(K)],
        ]
        for r in realizations:
            best = max(range(K), key=lambda idx: r[idx])
            _require(best == w, "certified realization flipped argmax")
            for j in range(K):
                if j != w:
                    _require(r[j] < r[w], "certified realization tied or lost")

        # Check perturbation margin preservation: min_margin > 2 * eps.
        two_eps_n, two_eps_d = _rat_add(eps_num, eps_den, eps_num, eps_den)
        pert_ok = _cleared_lt(two_eps_n, two_eps_d, min_margin_n, min_margin_d)
        _require(pert_ok == (min_margin_f > 2 * eps_frac), "perturbation check mismatch")

        return {
            "certified": True,
            "winner": w,
            "min_margin_num": min_margin_n,
            "min_margin_den": min_margin_d,
            "perturbation_safe": pert_ok,
            "flip_witness_found": False,
        }

    # Uncertified case: verify at least one overlapping rival pair admits a winner flip.
    # Take candidate i0 maximizing hi_i; check a rival j != i0 with hi_j >= lo_i0.
    best_hi = max(range(K), key=lambda idx: hi_fracs[idx])
    flip_found = False
    for j in range(K):
        if j == best_hi:
            continue
        if lo_fracs[best_hi] <= hi_fracs[j] and lo_fracs[j] <= hi_fracs[best_hi]:
            # Realization 1: best_hi at hi, all others at lo -> best_hi wins (or ties >=).
            r1 = [hi_fracs[i] if i == best_hi else lo_fracs[i] for i in range(K)]
            # Realization 2: j at hi, best_hi at lo, others at lo -> j beats or ties best_hi.
            r2 = [hi_fracs[i] if i == j else lo_fracs[i] for i in range(K)]
            if r1[best_hi] >= r1[j] and r2[j] >= r2[best_hi]:
                flip_found = True
                break
    _require(flip_found, "uncertified case did not exhibit overlap witness")

    return {
        "certified": False,
        "winner": -1,
        "min_margin_num": 0,
        "min_margin_den": 1,
        "perturbation_safe": False,
        "flip_witness_found": True,
    }


def evaluate_rounding_cliff_controls(ctrl: dict[str, Any]) -> dict[str, Any]:
    """Isolated IEEE-754 binary32/binary64 negative-control rounding-cliff witness.

    Float comparisons occur strictly inside this negative-control evaluator and are
    never serialized into exact integer/rational arithmetic.
    """
    out: dict[str, Any] = {}
    for prec in ("binary32", "binary64"):
        spec = ctrl[prec]
        mant_bits = spec["mantissa_bits"]
        _require(
            (prec == "binary32" and mant_bits == 23)
            or (prec == "binary64" and mant_bits == 52),
            "invalid IEEE-754 mantissa bit width",
        )
        ulp = Fraction(1, 1 << mant_bits)
        half_ulp = Fraction(1, 1 << (mant_bits + 1))
        quarter_ulp = Fraction(1, 1 << (mant_bits + 2))

        # Exact dyadic terms:
        # Cand 0: 1 + 0.5 ULP + 0.5 ULP = 1 + 1.0 ULP
        # Cand 1: (1 + 1.0 ULP) - 0.25 ULP - 0.25 ULP = 1 + 0.5 ULP
        c0_exact = Fraction(1, 1) + half_ulp + half_ulp
        c1_exact = (Fraction(1, 1) + ulp) - quarter_ulp - quarter_ulp
        exact_margin = c0_exact - c1_exact
        _require(exact_margin == half_ulp, "near-tie exact margin must be 0.5 ULP")

        # Verify exact interval guard REJECTS near-tie under +/- 1 ULP rounding bracket.
        c0_lo = c0_exact - ulp
        c1_hi = c1_exact + ulp
        near_tie_certified = c1_hi < c0_lo
        _require(not near_tie_certified, "exact guard must reject 0.5-ULP near-tie")

        # Volatile IEEE-754 evaluation (strictly isolated negative control).
        add_fn = _f32_add if prec == "binary32" else _f64_add
        cast_fn = _f32 if prec == "binary32" else float
        one = cast_fn(1.0)
        u_f = cast_fn(float(ulp))
        hu_f = cast_fn(float(half_ulp))
        qu_f = cast_fn(float(quarter_ulp))
        one_plus_u = add_fn(one, u_f)

        # Unfused / left-to-right: (a + b) + c
        c0_ltr = add_fn(add_fn(one, hu_f), hu_f)
        c1_ltr = add_fn(add_fn(one_plus_u, -qu_f), -qu_f)
        ltr_winner = 0 if c0_ltr > c1_ltr else (1 if c1_ltr > c0_ltr else -1)

        # Fused / right-to-left: a + (b + c)
        c0_rtl = add_fn(one, add_fn(hu_f, hu_f))
        c1_rtl = add_fn(one_plus_u, add_fn(-qu_f, -qu_f))
        rtl_winner = 0 if c0_rtl > c1_rtl else (1 if c1_rtl > c0_rtl else -1)

        _require(ltr_winner == 1 and rtl_winner == 0, f"{prec} rounding cliff did not flip")

        # Certified control: boost Candidate 0 by certified_shift_ulps (= 4 ULP > 2 * 1 ULP).
        shift_ulps = spec["certified_shift_ulps"]
        _require(isinstance(shift_ulps, int) and shift_ulps >= 4, "shift_ulps must be >= 4")
        c0_cert_exact = c0_exact + shift_ulps * ulp
        cert_certified = (c1_exact + ulp) < (c0_cert_exact - ulp)
        _require(cert_certified, "exact guard must accept 4-ULP shifted margin")

        boost_f = cast_fn(float(shift_ulps * ulp))
        c0_cert_base = add_fn(one, boost_f)
        c0_cert_ltr = add_fn(add_fn(c0_cert_base, hu_f), hu_f)
        c0_cert_rtl = add_fn(c0_cert_base, add_fn(hu_f, hu_f))
        cert_ltr_winner = 0 if c0_cert_ltr > c1_ltr else 1
        cert_rtl_winner = 0 if c0_cert_rtl > c1_rtl else 1
        _require(cert_ltr_winner == 0 and cert_rtl_winner == 0, "certified float control flipped")

        out[prec] = {
            "exact_winner": 0,
            "near_tie_ltr_winner": ltr_winner,
            "near_tie_rtl_winner": rtl_winner,
            "near_tie_flipped": ltr_winner != rtl_winner,
            "near_tie_guard_certified": near_tie_certified,
            "certified_ltr_winner": cert_ltr_winner,
            "certified_rtl_winner": cert_rtl_winner,
            "certified_guard_certified": cert_certified,
        }
    return out


def canonical_payload_bytes(cert: dict[str, Any]) -> bytes:
    body = {k: v for k, v in cert.items() if k != "payload_sha256"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_payload_sha256(cert: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_payload_bytes(cert)).hexdigest()


def build_canonical_certificate() -> dict[str, Any]:
    """Construct the deterministic canonical certificate from exact operators."""
    valid_specs = [
        (2, 0, TRACE_STEPS, 0, 1001),
        (3, 1, TRACE_STEPS, 17, 2003),
        (4, 2, TRACE_STEPS, 4096, 3007),
        (6, 4, TRACE_STEPS, 1000003, 4013),
        (10, 8, TRACE_STEPS, (1 << 63) - 5000, 5021),
        (18, 16, TRACE_STEPS, UINT64_MAX - 100000, 6037),
    ]
    ring_valid_configs = []
    for R, lag_max, steps, base_epoch, seed in valid_specs:
        res = simulate_ring_trace(R, lag_max, steps, base_epoch, seed)
        _require(res["collisions"] == 0, "valid ring config had collision")
        ring_valid_configs.append(
            {
                "R": R,
                "lag_max": lag_max,
                "steps": steps,
                "base_epoch": base_epoch,
                "schedule_seed": seed,
                "expected_collisions": res["collisions"],
                "expected_slot_checks": res["slot_checks"],
                "expected_bijection_checks": res["bijection_checks"],
                "expected_final_head": res["final_head"],
                "expected_final_c": res["final_c"],
            }
        )

    sharpness_specs = [
        (1, 0, TRACE_STEPS, 0, 7001),
        (2, 1, TRACE_STEPS, 5, 7013),
        (3, 2, TRACE_STEPS, 99, 7027),
        (5, 4, TRACE_STEPS, 1024, 7043),
        (9, 8, TRACE_STEPS, 50000, 7057),
        (17, 16, TRACE_STEPS, UINT64_MAX - 50000, 7079),
    ]
    ring_sharpness_configs = []
    for R, lag_max, steps, base_epoch, seed in sharpness_specs:
        _require(R == lag_max + 1, "sharpness config must satisfy R == lag_max + 1")
        res = simulate_ring_trace(R, lag_max, steps, base_epoch, seed)
        _require(res["collisions"] > 0 and res["first_collision_step"] >= 0, "missing collision")
        ring_sharpness_configs.append(
            {
                "R": R,
                "lag_max": lag_max,
                "steps": steps,
                "base_epoch": base_epoch,
                "schedule_seed": seed,
                "expected_collisions": res["collisions"],
                "expected_first_collision_step": res["first_collision_step"],
                "expected_first_head": res["first_head"],
                "expected_first_c": res["first_c"],
                "expected_first_next_slot": res["first_next_slot"],
                "expected_first_collided_slot": res["first_collided_slot"],
            }
        )

    ex_max_lag, ex_max_R, ex_max_c = 8, 12, 16
    pairs_checked, iff_matches = run_exhaustive_ring_iff(ex_max_lag, ex_max_R, ex_max_c)
    _require(pairs_checked == iff_matches, "exhaustive iff check failed")

    # Build 24 exact signed rational Gumbel-Max cases (16 certified + 8 near-tie uncertified).
    gumbel_cases: list[dict[str, Any]] = []
    k_cycle = [4, 8, 16, 32]
    den_cycle = [3, 5, 7, 8, 11, 13, 16, 17, 19, 23, 29, 31]

    for case_id in range(24):
        K = k_cycle[case_id % len(k_cycle)]
        is_certified_target = case_id < 16
        winner_idx = (case_id * 5 + 1) % K
        rival_idx = (winner_idx + 1) % K
        candidates = []

        for i in range(K):
            ld = den_cycle[(case_id + i) % len(den_cycle)]
            gd = den_cycle[(case_id * 3 + i + 2) % len(den_cycle)]
            # Mix negative and positive signed rational logits and Gumbel noises.
            base_val = -24 + ((case_id * 7 + i * 11) % 35)
            if i == winner_idx:
                logit_lo_n = (base_val + 18) * ld + 1
                logit_hi_n = logit_lo_n + 2
                gumbel_lo_n = (-5 + (case_id % 9)) * gd + 1
                gumbel_hi_n = gumbel_lo_n + 1
            elif (not is_certified_target) and i == rival_idx:
                # Force exact overlapping brackets with winner_idx!
                w_ld = den_cycle[(case_id + winner_idx) % len(den_cycle)]
                w_gd = den_cycle[(case_id * 3 + winner_idx + 2) % len(den_cycle)]
                w_base = -24 + ((case_id * 7 + winner_idx * 11) % 35)
                w_ll_n = (w_base + 18) * w_ld + 1
                w_gl_n = (-5 + (case_id % 9)) * w_gd + 1
                # Rival uses same denominators as winner with overlapping width [lo-1, hi+2]
                ld = w_ld
                gd = w_gd
                logit_lo_n = w_ll_n - 1
                logit_hi_n = w_ll_n + 3
                gumbel_lo_n = w_gl_n
                gumbel_hi_n = w_gl_n + 2
            else:
                # Strictly separated loser below winner_idx.
                w_base = -24 + ((case_id * 7 + winner_idx * 11) % 35)
                gap = 3 + ((i + case_id) % 7)
                logit_lo_n = (w_base + 18 - gap) * ld - 2
                logit_hi_n = logit_lo_n + 1
                gumbel_lo_n = (-5 + (case_id % 9) - 1) * gd - 1
                gumbel_hi_n = gumbel_lo_n + 1

            candidates.append(
                {
                    "logit_lo_num": logit_lo_n,
                    "logit_lo_den": ld,
                    "logit_hi_num": logit_hi_n,
                    "logit_hi_den": ld,
                    "gumbel_lo_num": gumbel_lo_n,
                    "gumbel_lo_den": gd,
                    "gumbel_hi_num": gumbel_hi_n,
                    "gumbel_hi_den": gd,
                }
            )

        raw_case = {
            "case_id": case_id,
            "K": K,
            "eps_num": 1,
            "eps_den": 1000,
            "candidates": candidates,
        }
        ev = evaluate_gumbel_case(raw_case)
        _require(ev["certified"] == is_certified_target, f"case {case_id} target mismatch")
        if is_certified_target:
            _require(ev["winner"] == winner_idx, f"case {case_id} winner mismatch")
        raw_case["expected_certified"] = ev["certified"]
        raw_case["expected_winner"] = ev["winner"]
        raw_case["expected_min_margin_num"] = ev["min_margin_num"]
        raw_case["expected_min_margin_den"] = ev["min_margin_den"]
        raw_case["expected_perturbation_safe"] = ev["perturbation_safe"]
        gumbel_cases.append(raw_case)

    rounding_ctrl_spec = {
        "binary32": {"mantissa_bits": 23, "certified_shift_ulps": 4},
        "binary64": {"mantissa_bits": 52, "certified_shift_ulps": 4},
    }
    rc_ev = evaluate_rounding_cliff_controls(rounding_ctrl_spec)
    for prec in ("binary32", "binary64"):
        rounding_ctrl_spec[prec].update(
            {
                "expected_exact_winner": rc_ev[prec]["exact_winner"],
                "expected_near_tie_ltr_winner": rc_ev[prec]["near_tie_ltr_winner"],
                "expected_near_tie_rtl_winner": rc_ev[prec]["near_tie_rtl_winner"],
                "expected_near_tie_flipped": rc_ev[prec]["near_tie_flipped"],
                "expected_near_tie_guard_certified": rc_ev[prec]["near_tie_guard_certified"],
                "expected_certified_ltr_winner": rc_ev[prec]["certified_ltr_winner"],
                "expected_certified_rtl_winner": rc_ev[prec]["certified_rtl_winner"],
                "expected_certified_guard_certified": rc_ev[prec]["certified_guard_certified"],
            }
        )

    cert: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ring_valid_configs": ring_valid_configs,
        "ring_sharpness_configs": ring_sharpness_configs,
        "ring_exhaustive_bounds": {
            "max_lag": ex_max_lag,
            "max_R": ex_max_R,
            "max_base_c": ex_max_c,
            "expected_pairs_checked": pairs_checked,
            "expected_iff_matches": iff_matches,
        },
        "gumbel_cases": gumbel_cases,
        "rounding_cliff_controls": rounding_ctrl_spec,
        "mutant_suite_spec": {
            "num_classes": 8,
            "mutants_per_class": 9,
            "total_mutants": 72,
        },
    }
    cert["payload_sha256"] = compute_payload_sha256(cert)
    return cert


def verify_certificate(cert: dict[str, Any], check_digest: bool = True) -> dict[str, Any]:
    """Strictly verify a full certificate from parsed inputs; raise RuntimeError on any tamper."""
    _require(isinstance(cert, dict), "certificate must be a JSON object")
    _require(cert.get("schema_version") == SCHEMA_VERSION, "schema_version mismatch")

    if check_digest:
        expected_sha = cert.get("payload_sha256")
        _require(isinstance(expected_sha, str) and len(expected_sha) == 64, "invalid payload_sha256")
        actual_sha = compute_payload_sha256(cert)
        _require(actual_sha == expected_sha, "payload_sha256 mismatch")

    # 1. Valid ring configs
    valid_cfgs = cert.get("ring_valid_configs")
    _require(isinstance(valid_cfgs, list) and len(valid_cfgs) >= 6, "missing ring_valid_configs")
    total_valid_steps = 0
    total_slot_checks = 0
    total_bijection_checks = 0
    for cfg in valid_cfgs:
        R = cfg["R"]
        lag_max = cfg["lag_max"]
        steps = cfg["steps"]
        base_epoch = cfg["base_epoch"]
        seed = cfg["schedule_seed"]
        _require(R >= lag_max + 2, "valid ring config violates R >= lag_max + 2")
        _require(steps >= TRACE_STEPS, "valid ring config has fewer than 1024 steps")
        _require(base_epoch >= 0 and base_epoch + steps <= UINT64_MAX, "epoch out of 64-bit bounds")
        res = simulate_ring_trace(R, lag_max, steps, base_epoch, seed)
        _require(res["collisions"] == 0, "valid ring config had nonzero collisions")
        _require(cfg["expected_collisions"] == 0, "expected_collisions must be 0")
        _require(res["slot_checks"] == cfg["expected_slot_checks"], "slot_checks mismatch")
        _require(
            res["bijection_checks"] == cfg["expected_bijection_checks"],
            "bijection_checks mismatch",
        )
        _require(res["final_head"] == cfg["expected_final_head"], "final_head mismatch")
        _require(res["final_c"] == cfg["expected_final_c"], "final_c mismatch")
        total_valid_steps += steps
        total_slot_checks += res["slot_checks"]
        total_bijection_checks += res["bijection_checks"]

    # 2. Sharpness boundary configs
    sharp_cfgs = cert.get("ring_sharpness_configs")
    _require(isinstance(sharp_cfgs, list) and len(sharp_cfgs) >= 6, "missing ring_sharpness_configs")
    sharpness_witnesses = 0
    for cfg in sharp_cfgs:
        R = cfg["R"]
        lag_max = cfg["lag_max"]
        steps = cfg["steps"]
        base_epoch = cfg["base_epoch"]
        seed = cfg["schedule_seed"]
        _require(R == lag_max + 1, "sharpness config must have R == lag_max + 1")
        _require(steps >= TRACE_STEPS, "sharpness config has fewer than 1024 steps")
        res = simulate_ring_trace(R, lag_max, steps, base_epoch, seed)
        _require(res["collisions"] > 0, "sharpness config did not collide")
        _require(res["collisions"] == cfg["expected_collisions"], "sharpness collision count mismatch")
        _require(
            res["first_collision_step"] == cfg["expected_first_collision_step"],
            "first_collision_step mismatch",
        )
        _require(res["first_head"] == cfg["expected_first_head"], "first_head mismatch")
        _require(res["first_c"] == cfg["expected_first_c"], "first_c mismatch")
        _require(
            res["first_next_slot"] == cfg["expected_first_next_slot"],
            "first_next_slot mismatch",
        )
        _require(
            res["first_collided_slot"] == cfg["expected_first_collided_slot"],
            "first_collided_slot mismatch",
        )
        _require(
            res["first_next_slot"] == res["first_collided_slot"],
            "sharpness witness slots do not collide",
        )
        _require(
            res["first_head"] - res["first_c"] == lag_max,
            "sharpness collision did not occur at lag_max",
        )
        sharpness_witnesses += 1

    # 3. Exhaustive iff check
    ex = cert.get("ring_exhaustive_bounds")
    _require(isinstance(ex, dict), "missing ring_exhaustive_bounds")
    pairs_checked, iff_matches = run_exhaustive_ring_iff(
        ex["max_lag"], ex["max_R"], ex["max_base_c"]
    )
    _require(pairs_checked == ex["expected_pairs_checked"], "exhaustive pairs_checked mismatch")
    _require(iff_matches == ex["expected_iff_matches"], "exhaustive iff_matches mismatch")
    _require(pairs_checked == iff_matches, "exhaustive iff theorem violated")

    # 4. Exact-interval Gumbel-Max cases
    gcases = cert.get("gumbel_cases")
    _require(isinstance(gcases, list) and len(gcases) >= 24, "missing gumbel_cases")
    certified_count = 0
    uncertified_count = 0
    pert_safe_count = 0
    for idx, case in enumerate(gcases):
        _require(case.get("case_id") == idx, "case_id sequence mismatch")
        ev = evaluate_gumbel_case(case)
        _require(ev["certified"] == case["expected_certified"], "certified flag mismatch")
        _require(ev["winner"] == case["expected_winner"], "winner mismatch")
        _require(ev["min_margin_num"] == case["expected_min_margin_num"], "min_margin_num mismatch")
        _require(ev["min_margin_den"] == case["expected_min_margin_den"], "min_margin_den mismatch")
        _require(
            ev["perturbation_safe"] == case["expected_perturbation_safe"],
            "perturbation_safe mismatch",
        )
        if ev["certified"]:
            certified_count += 1
            if ev["perturbation_safe"]:
                pert_safe_count += 1
        else:
            uncertified_count += 1

    # 5. Rounding-cliff negative controls
    rc_spec = cert.get("rounding_cliff_controls")
    _require(isinstance(rc_spec, dict), "missing rounding_cliff_controls")
    rc_ev = evaluate_rounding_cliff_controls(rc_spec)
    for prec in ("binary32", "binary64"):
        s = rc_spec[prec]
        e = rc_ev[prec]
        _require(s["expected_exact_winner"] == e["exact_winner"], f"{prec} exact winner mismatch")
        _require(
            s["expected_near_tie_ltr_winner"] == e["near_tie_ltr_winner"],
            f"{prec} ltr winner mismatch",
        )
        _require(
            s["expected_near_tie_rtl_winner"] == e["near_tie_rtl_winner"],
            f"{prec} rtl winner mismatch",
        )
        _require(
            s["expected_near_tie_flipped"] == e["near_tie_flipped"] and e["near_tie_flipped"],
            f"{prec} flip flag mismatch",
        )
        _require(
            s["expected_near_tie_guard_certified"] == e["near_tie_guard_certified"]
            and not e["near_tie_guard_certified"],
            f"{prec} near-tie guard mismatch",
        )
        _require(
            s["expected_certified_ltr_winner"] == e["certified_ltr_winner"],
            f"{prec} cert ltr mismatch",
        )
        _require(
            s["expected_certified_rtl_winner"] == e["certified_rtl_winner"],
            f"{prec} cert rtl mismatch",
        )
        _require(
            s["expected_certified_guard_certified"] == e["certified_guard_certified"]
            and e["certified_guard_certified"],
            f"{prec} cert guard mismatch",
        )

    mspec = cert.get("mutant_suite_spec")
    _require(
        isinstance(mspec, dict)
        and mspec.get("num_classes") == 8
        and mspec.get("mutants_per_class") == 9
        and mspec.get("total_mutants") == 72,
        "mutant_suite_spec mismatch",
    )

    return {
        "valid_configs": len(valid_cfgs),
        "total_valid_steps": total_valid_steps,
        "total_slot_checks": total_slot_checks,
        "total_bijection_checks": total_bijection_checks,
        "sharpness_witnesses": sharpness_witnesses,
        "exhaustive_pairs": pairs_checked,
        "gumbel_total": len(gcases),
        "gumbel_certified": certified_count,
        "gumbel_uncertified": uncertified_count,
        "gumbel_perturbation_safe": pert_safe_count,
        "payload_sha256": cert["payload_sha256"],
    }


def _rehash(m: dict[str, Any]) -> dict[str, Any]:
    m["payload_sha256"] = compute_payload_sha256(m)
    return m


def run_mutant_suite(base_cert: dict[str, Any]) -> tuple[int, int, int]:
    """Run 72 forged/mutated certificates across 8 distinct tamper classes (0 false accepts)."""
    classes: list[tuple[str, list[tuple[str, dict[str, Any], bool]]]] = []

    # Class 1: ring_capacity_underflow (9 mutants)
    c1: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(6):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["R"] = m["ring_valid_configs"][i]["lag_max"] + 1
        c1.append((f"c1_valid_R_eq_lag_plus_1_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["R"] = 1 if i == 0 else (0 if i == 1 else -2)
        c1.append((f"c1_valid_R_degenerate_{i}", _rehash(m), True))
    classes.append(("ring_capacity_underflow", c1))

    # Class 2: ring_lag_boundary_tamper (9 mutants)
    c2: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(6):
        m = copy.deepcopy(base_cert)
        m["ring_sharpness_configs"][i]["R"] = m["ring_sharpness_configs"][i]["lag_max"] + 2
        c2.append((f"c2_sharp_R_oversized_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["lag_max"] = m["ring_valid_configs"][i]["R"]
        c2.append((f"c2_valid_lag_ge_R_{i}", _rehash(m), True))
    classes.append(("ring_lag_boundary_tamper", c2))

    # Class 3: ring_slot_and_trace_forge (9 mutants)
    c3: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["expected_slot_checks"] += 1
        c3.append((f"c3_slot_checks_forge_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["expected_bijection_checks"] -= 1
        c3.append((f"c3_bijection_forge_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_sharpness_configs"][i]["expected_first_next_slot"] ^= 1
        c3.append((f"c3_sharp_slot_forge_{i}", _rehash(m), True))
    classes.append(("ring_slot_and_trace_forge", c3))

    # Class 4: ring_epoch_wrap_regression (9 mutants)
    c4: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["base_epoch"] = UINT64_MAX - 10
        c4.append((f"c4_u64_wrap_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["expected_final_head"] -= 1
        c4.append((f"c4_final_head_regress_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["ring_valid_configs"][i]["steps"] = 512
        c4.append((f"c4_short_trace_{i}", _rehash(m), True))
    classes.append(("ring_epoch_wrap_regression", c4))

    # Class 5: gumbel_wrong_winner (9 mutants)
    c5: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(9):
        m = copy.deepcopy(base_cert)
        gc = m["gumbel_cases"][i]
        gc["expected_winner"] = (gc["expected_winner"] + 1) % gc["K"]
        c5.append((f"c5_wrong_winner_{i}", _rehash(m), True))
    classes.append(("gumbel_wrong_winner", c5))

    # Class 6: gumbel_margin_and_bracket_forgery (9 mutants)
    c6: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(6):
        m = copy.deepcopy(base_cert)
        gc = m["gumbel_cases"][16 + i]  # uncertified near-tie
        gc["expected_certified"] = True
        gc["expected_winner"] = 0
        c6.append((f"c6_forge_cert_on_neartie_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        cand = m["gumbel_cases"][i]["candidates"][0]
        cand["logit_lo_num"] = cand["logit_hi_num"] + 5  # invert bracket
        c6.append((f"c6_inverted_bracket_{i}", _rehash(m), True))
    classes.append(("gumbel_margin_and_bracket_forgery", c6))

    # Class 7: gumbel_denominator_and_margin_tamper (9 mutants)
    c7: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["gumbel_cases"][i]["candidates"][0]["logit_lo_den"] = 0
        c7.append((f"c7_zero_den_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["gumbel_cases"][i]["candidates"][0]["gumbel_hi_den"] = -7
        c7.append((f"c7_neg_den_{i}", _rehash(m), True))
    for i in range(3):
        m = copy.deepcopy(base_cert)
        m["gumbel_cases"][i]["expected_min_margin_num"] += 1
        c7.append((f"c7_margin_num_forge_{i}", _rehash(m), True))
    classes.append(("gumbel_denominator_and_margin_tamper", c7))

    # Class 8: certificate_integrity_and_control_tamper (9 mutants)
    c8: list[tuple[str, dict[str, Any], bool]] = []
    for i in range(3):
        m = copy.deepcopy(base_cert)
        old = m["payload_sha256"]
        flip_char = "0" if old[i] != "0" else "1"
        m["payload_sha256"] = old[:i] + flip_char + old[i + 1 :]
        c8.append((f"c8_bad_sha256_{i}", m, True))
    for i, prec in enumerate(("binary32", "binary64")):
        m = copy.deepcopy(base_cert)
        m["rounding_cliff_controls"][prec]["expected_near_tie_flipped"] = False
        c8.append((f"c8_flip_flag_{i}", _rehash(m), True))
    for i, prec in enumerate(("binary32", "binary64")):
        m = copy.deepcopy(base_cert)
        m["rounding_cliff_controls"][prec]["expected_near_tie_guard_certified"] = True
        c8.append((f"c8_guard_accept_neartie_{i}", _rehash(m), True))
    m_schema = copy.deepcopy(base_cert)
    m_schema["schema_version"] = "forged.v0"
    c8.append(("c8_bad_schema", _rehash(m_schema), True))
    m_ex = copy.deepcopy(base_cert)
    m_ex["ring_exhaustive_bounds"]["expected_iff_matches"] -= 1
    c8.append(("c8_bad_exhaustive_iff", _rehash(m_ex), True))
    classes.append(("certificate_integrity_and_control_tamper", c8))

    killed = 0
    total = 0
    for cls_name, mutants in classes:
        _require(len(mutants) == 9, f"class {cls_name} expected 9 mutants")
        for m_name, m_cert, check_dig in mutants:
            total += 1
            accepted = False
            try:
                verify_certificate(m_cert, check_digest=check_dig)
                accepted = True
            except (RuntimeError, KeyError, TypeError, ValueError):
                killed += 1
            if accepted:
                raise RuntimeError(f"MUTANT SURVIVED (false accept): {cls_name}/{m_name}")

    _require(total == 72 and killed == 72, "mutant suite incomplete")
    return len(classes), killed, total


def format_report(summary: dict[str, Any], num_classes: int, killed: int, total: int) -> str:
    lines = [
        f"SCHEMA={SCHEMA_VERSION}",
        f"PAYLOAD_SHA256={summary['payload_sha256']}",
        f"RING_VALID_CONFIGS={summary['valid_configs']}",
        f"RING_VALID_STEPS={summary['total_valid_steps']}",
        f"RING_SLOT_CHECKS={summary['total_slot_checks']}",
        f"RING_BIJECTION_CHECKS={summary['total_bijection_checks']}",
        "RING_VALID_COLLISIONS=0",
        f"RING_SHARPNESS_WITNESSES={summary['sharpness_witnesses']}/{summary['sharpness_witnesses']}",
        f"RING_EXHAUSTIVE_IFF={summary['exhaustive_pairs']}/{summary['exhaustive_pairs']}",
        f"GUMBEL_CASES_TOTAL={summary['gumbel_total']}",
        f"GUMBEL_CERTIFIED={summary['gumbel_certified']}",
        f"GUMBEL_UNCERTIFIED={summary['gumbel_uncertified']}",
        f"GUMBEL_PERTURBATION_SAFE={summary['gumbel_perturbation_safe']}/{summary['gumbel_certified']}",
        "ROUNDING_CLIFF_F32=FLIP(LTR=1,RTL=0,EXACT=0,GUARD_NEARTIE=0,GUARD_CERT=1)",
        "ROUNDING_CLIFF_F64=FLIP(LTR=1,RTL=0,EXACT=0,GUARD_NEARTIE=0,GUARD_CERT=1)",
        f"MUTANT_CLASSES={num_classes}",
        f"MUTANTS_KILLED={killed}/{total}",
        "VERDICT=PASS",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact stdlib verifier for Lagged-Epoch Ring-Buffer Doorbell & 0-ULP Argmax Guard"
    )
    parser.add_argument(
        "--cert",
        type=Path,
        default=Path(__file__).resolve().parent / "certificate.json",
        help="Path to certificate.json",
    )
    parser.add_argument(
        "--write-cert",
        action="store_true",
        help="Generate and write canonical certificate.json before verifying",
    )
    args = parser.parse_args(argv)

    if args.write_cert:
        cert = build_canonical_certificate()
        args.cert.write_text(
            json.dumps(cert, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    else:
        _require(args.cert.is_file(), f"certificate file not found: {args.cert}")
        cert = json.loads(args.cert.read_text(encoding="utf-8"))
        # Verify canonical generation matches disk certificate bit-for-bit.
        expected = build_canonical_certificate()
        _require(
            cert["payload_sha256"] == expected["payload_sha256"],
            "on-disk certificate SHA-256 differs from canonical build",
        )

    summary = verify_certificate(cert, check_digest=True)
    num_classes, killed, total = run_mutant_suite(cert)
    sys.stdout.write(format_report(summary, num_classes, killed, total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
