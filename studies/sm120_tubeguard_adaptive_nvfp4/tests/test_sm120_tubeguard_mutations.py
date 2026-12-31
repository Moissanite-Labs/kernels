#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict non-vacuous mutation & tamper-refusal test suite (16 mutations) for
the Blackwell sm_120a TubeGuard Top-2 & Adaptive 1-Bit Crest-Gated NVFP4 study.

Zero third-party dependencies, zero bare `assert` statements, full 3-mode
Python parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import shutil
import sys
import tempfile
from typing import Callable, List, Sequence, Tuple

_STUDY_ROOT = pathlib.Path(__file__).resolve().parent.parent
_VERIFY_DIR = _STUDY_ROOT / "verify"
if str(_VERIFY_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFY_DIR))

import verify_sm120_tubeguard as v  # noqa: E402


class MutationFailure(RuntimeError):
    """Raised when a baseline invariant fails or a mutant escapes detection."""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise MutationFailure(msg)


def _expect_fail(fn: Callable[[], None], label: str) -> None:
    try:
        fn()
    except (MutationFailure, v.VerificationError):
        return
    raise MutationFailure(f"Mutant escaped detection (VACUOUS): {label}")


# ============================================================================
# Study 1 Oracles & Mutants (M01 - M07)
# ============================================================================
def _run_study1_contract(
    is_better_fn: Callable[[float, int, float, int], bool],
    finalize_override: Callable[[int, int, float, float, float, float], dict] | None = None,
) -> None:
    def eval_row(row: Sequence[float], rho: float, tau: float) -> dict:
        i1, i2 = -1, -1
        v1, v2 = float("-inf"), float("-inf")
        for idx, raw in enumerate(row):
            x = v.f32(raw)
            if is_better_fn(x, idx, v1, i1):
                v2, i2 = v1, i1
                v1, i1 = x, idx
            elif is_better_fn(x, idx, v2, i2):
                v2, i2 = x, idx
        if finalize_override is not None:
            return finalize_override(i1, i2, v1, v2, rho, tau)
        return v.tg_finalize_pair(i1, i2, v1, v2, rho, tau)

    # 1. Equal-value deterministic lowest-index tie break
    r_tie = eval_row([1.0, 4.0, 4.0, 4.0, 2.0], 0.05, 1.0)
    _check(r_tie["idx1"] == 1 and r_tie["idx2"] == 2, f"Tie-break mismatch: {r_tie}")
    _check(r_tie["delta_margin"] == 0.0 and r_tie["flag_escalate"] == 1, f"Tie escalation wrong: {r_tie}")

    # 2. Signed zero (-0.0 vs +0.0) tie break and margin
    r_z = eval_row([-1.0, -0.0, +0.0, -2.0], 0.05, 1.0)
    _check(r_z["idx1"] == 1 and r_z["idx2"] == 2, f"Signed-zero tie break wrong: {r_z}")
    _check(r_z["delta_margin"] == 0.0 and r_z["flag_escalate"] == 1, f"Signed-zero margin wrong: {r_z}")

    # 3. NaN propagation & mandatory fail-closed escalation
    r_nan = eval_row([2.0, 5.0, float("nan"), 3.0], 0.05, 1.0)
    _check(r_nan["idx1"] == 2 and math.isnan(r_nan["z1"]), f"NaN not promoted to z1: {r_nan}")
    _check(r_nan["flag_escalate"] == 1, f"NaN failed to escalate: {r_nan}")

    # 4. Safe margin (no escalation) vs tight margin (escalate)
    r_safe = eval_row([1.0, 5.5, 4.0, -2.0], 0.25, 2.0)
    _check(r_safe["idx1"] == 1 and r_safe["idx2"] == 2, f"Safe row indices wrong: {r_safe}")
    _check(abs(r_safe["delta_margin"] - 1.5) < 1e-6, f"delta_margin wrong: {r_safe}")
    _check(abs(r_safe["tube_ratio"] - 6.0) < 1e-6, f"tube_ratio wrong: {r_safe}")
    _check(r_safe["flag_escalate"] == 0, f"Safe row spuriously escalated: {r_safe}")

    r_tight = eval_row([1.0, 4.02, 4.0, -2.0], 0.05, 1.0)
    _check(abs(r_tight["tube_ratio"] - 0.4) < 1e-4 and r_tight["flag_escalate"] == 1,
           f"Tight margin failed to escalate: {r_tight}")

    # 5. Non-positive rho_quant must fail closed (flag_escalate == 1)
    r_bad_rho = eval_row([1.0, 5.5, 4.0], 0.0, 1.0)
    _check(r_bad_rho["flag_escalate"] == 1, f"rho_quant==0 failed open: {r_bad_rho}")


def _m01_tiebreak_inverted() -> None:
    def mutant(va: float, ia: int, vb: float, ib: int) -> bool:
        if ia < 0:
            return False
        if ib < 0:
            return True
        na, nb = math.isnan(va), math.isnan(vb)
        if na or nb:
            return (ia < ib) if (na and nb) else na
        if va != vb:
            return va > vb
        return ia > ib  # MUTANT: highest index wins instead of lowest

    _run_study1_contract(mutant)


def _m02_nan_suppressed() -> None:
    def mutant(va: float, ia: int, vb: float, ib: int) -> bool:
        if ia < 0:
            return False
        if ib < 0:
            return True
        if math.isnan(va):
            return False  # MUTANT: drop NaN instead of propagating it
        if va != vb:
            return va > vb
        return ia < ib

    _run_study1_contract(mutant)


def _m03_signed_zero_corrupted() -> None:
    def mutant(va: float, ia: int, vb: float, ib: int) -> bool:
        if ia < 0:
            return False
        if ib < 0:
            return True
        na, nb = math.isnan(va), math.isnan(vb)
        if na or nb:
            return (ia < ib) if (na and nb) else na
        if va == 0.0 and vb == 0.0:
            # MUTANT: treat +0.0 as strictly greater than -0.0
            sa = math.copysign(1.0, va)
            sb = math.copysign(1.0, vb)
            if sa != sb:
                return sa > sb
        if va != vb:
            return va > vb
        return ia < ib

    _run_study1_contract(mutant)


def _m04_delta_margin_reversed() -> None:
    def mut_fin(i1: int, i2: int, z1: float, z2: float, rq: float, te: float) -> dict:
        dm = v.f32(z2 - z1)  # MUTANT: reversed sign
        tr = v.f32(dm / rq) if rq != 0.0 else float("nan")
        esc = (not math.isfinite(tr)) or (not (rq > 0.0)) or (tr < te)
        return {"idx1": i1, "idx2": i2, "z1": z1, "z2": z2, "delta_margin": dm, "tube_ratio": tr, "flag_escalate": int(esc)}

    _run_study1_contract(v.tg_is_better, mut_fin)


def _m05_tube_ratio_multiplied() -> None:
    def mut_fin(i1: int, i2: int, z1: float, z2: float, rq: float, te: float) -> dict:
        dm = v.f32(z1 - z2)
        tr = v.f32(dm * rq)  # MUTANT: multiply instead of divide by rho_quant
        esc = (not math.isfinite(tr)) or (not (rq > 0.0)) or (tr < te)
        return {"idx1": i1, "idx2": i2, "z1": z1, "z2": z2, "delta_margin": dm, "tube_ratio": tr, "flag_escalate": int(esc)}

    _run_study1_contract(v.tg_is_better, mut_fin)


def _m06_escalation_polarity_flipped() -> None:
    def mut_fin(i1: int, i2: int, z1: float, z2: float, rq: float, te: float) -> dict:
        dm = v.f32(z1 - z2)
        tr = v.f32(dm / rq) if rq != 0.0 else float("nan")
        esc = (not math.isfinite(tr)) or (not (rq > 0.0)) or (tr > te)  # MUTANT: inverted polarity
        return {"idx1": i1, "idx2": i2, "z1": z1, "z2": z2, "delta_margin": dm, "tube_ratio": tr, "flag_escalate": int(esc)}

    _run_study1_contract(v.tg_is_better, mut_fin)


def _m07_rho_zero_fail_open() -> None:
    def mut_fin(i1: int, i2: int, z1: float, z2: float, rq: float, te: float) -> dict:
        dm = v.f32(z1 - z2)
        tr = v.f32(dm / rq) if rq != 0.0 else 999.0  # MUTANT: fail-open on rho<=0
        esc = (not math.isfinite(z1)) or (not math.isfinite(z2)) or (tr < te)
        return {"idx1": i1, "idx2": i2, "z1": z1, "z2": z2, "delta_margin": dm, "tube_ratio": tr, "flag_escalate": int(esc)}

    _run_study1_contract(v.tg_is_better, mut_fin)


# ============================================================================
# Study 2 Oracles & Mutants (M08 - M12)
# ============================================================================
_BLOCK_SINK = [12.0] + [0.0] * 15  # Pure 1-sparse zero-DC attention sink
_BLOCK_DC_CLIFF = [10.0 + (0.25 if i % 2 == 0 else -0.25) for i in range(16)]  # Strong DC shift
_BLOCK_DC_SPIKE = [20.0] + [12.0] * 15  # High crest AND large DC shift (dc_ratio >> 0.25 -> must MC-FWHT!)


def _run_study2_contract(
    gate_fn: Callable[[Sequence[float]], int],
    pack_fn: Callable[[Sequence[int]], int],
    decode_bypass_override: Callable[[int], int] | None = None,
    e2m1_fn: Callable[[float], int] = v.sw_float_to_e2m1_nibble,
) -> None:
    # 1. Pure 1-sparse zero-DC spike must bypass (bypass==1)
    _check(gate_fn(_BLOCK_SINK) == 1, "1-sparse attention sink failed to trigger bypass=1")
    # 2. DC cliff must NOT bypass (bypass==0)
    _check(gate_fn(_BLOCK_DC_CLIFF) == 0, "DC-cliff block spuriously bypassed")
    # 3. High-DC + 1-spike block (dc_ratio > 0.25) must NOT bypass (needs mean-centring!)
    _check(gate_fn(_BLOCK_DC_SPIKE) == 0, "DC-dominated spike block spuriously bypassed (DC guard broken)")

    # 4. Metadata bit packing round-trip across non-symmetric 8-block warp pattern
    pattern = [1, 0, 1, 1, 0, 0, 1, 0]
    packed_byte = pack_fn(pattern)
    for b_idx, exp_bit in enumerate(pattern):
        got_bit = v.unpack_warp_bypass_bit(packed_byte, b_idx)
        _check(got_bit == exp_bit, f"Metadata bit mismatch at block {b_idx}: got {got_bit}, exp {exp_bit}")

    # 5. Quantize + decode round-trip fidelity (wrong bypass bit corrupts reconstruction)
    res = v.adaptive_quant_dequant_block(_BLOCK_SINK, global_scale=1.0)
    s_val = v.sw_ue4m3_to_float(res["scale_code"])
    dec_bypass = decode_bypass_override(res["bypass"]) if decode_bypass_override else res["bypass"]
    rec_work: List[float] = []
    for byte_val in res["packed_q"]:
        rec_work.append(v.f32(v.sw_e2m1_nibble_to_float(byte_val & 0xF) * s_val))
        rec_work.append(v.f32(v.sw_e2m1_nibble_to_float((byte_val >> 4) & 0xF) * s_val))
    rec = rec_work if dec_bypass == 1 else [v.f32(x + res["mu_stored"]) for x in v.fwht16_orth_f32(rec_work)]
    max_err = max(abs(a - b) for a, b in zip(_BLOCK_SINK, rec))
    _check(max_err < 1e-5, f"Exact 1-sparse spike reconstruction corrupted: max_err={max_err}")

    # 6. E2M1 IEEE ties-to-even midpoint verification
    midpoints = [
        (0.25, 0),    # tie between 0.0 (even,0) and 0.5 (odd,1) -> 0
        (0.75, 2),    # tie between 0.5 (odd,1) and 1.0 (even,2) -> 2
        (1.25, 2),    # tie between 1.0 (even,2) and 1.5 (odd,3) -> 2
        (1.75, 4),    # tie between 1.5 (odd,3) and 2.0 (even,4) -> 4
        (2.50, 4),    # tie between 2.0 (even,4) and 3.0 (odd,5) -> 4
        (3.50, 6),    # tie between 3.0 (odd,5) and 4.0 (even,6) -> 6
        (5.00, 6),    # tie between 4.0 (even,6) and 6.0 (odd,7) -> 6
        (-5.00, 14),  # negative sign bit 8 | 6
    ]
    for x, exp_nib in midpoints:
        got = e2m1_fn(x)
        _check(got == exp_nib, f"E2M1 midpoint {x} encoded as {got}, expected {exp_nib}")


def _m08_crest_threshold_inverted() -> None:
    def mut_gate(block: Sequence[float]) -> int:
        xf = [v.f32(x) for x in block]
        mu = v.f32(sum(xf) * 0.0625)
        c = [v.f32(x - mu) for x in xf]
        c_ss = v.f32(sum(v.f32(x * x) for x in c))
        c_amax = max(abs(x) for x in c)
        # MUTANT: inverted crest inequality (< instead of >)
        return 1 if (v.f32(2.0 * v.f32(c_amax * c_amax)) < c_ss and v.f32(48.0 * v.f32(mu * mu)) < c_ss) else 0

    _run_study2_contract(mut_gate, v.pack_warp_bypass_byte)


def _m09_dc_guard_removed() -> None:
    def mut_gate(block: Sequence[float]) -> int:
        xf = [v.f32(x) for x in block]
        mu = v.f32(sum(xf) * 0.0625)
        c = [v.f32(x - mu) for x in xf]
        c_ss = v.f32(sum(v.f32(x * x) for x in c))
        c_amax = max(abs(x) for x in c)
        # MUTANT: drop 48 * mu^2 < c_ss DC-ratio guard
        return 1 if (v.f32(2.0 * v.f32(c_amax * c_amax)) > c_ss) else 0

    _run_study2_contract(mut_gate, v.pack_warp_bypass_byte)


def _m10_bypass_bit_flipped_on_decode() -> None:
    _run_study2_contract(
        lambda b: v.adaptive_crest_gate(b)[0],
        v.pack_warp_bypass_byte,
        decode_bypass_override=lambda bit: bit ^ 1,  # MUTANT: flip bypass bit
    )


def _m11_metadata_packing_reversed() -> None:
    def mut_pack(bits8: Sequence[int]) -> int:
        out = 0
        for b_idx, bit in enumerate(bits8):
            if bit & 1:
                out |= 1 << (7 - b_idx)  # MUTANT: reversed bit order
        return out

    _run_study2_contract(lambda b: v.adaptive_crest_gate(b)[0], mut_pack)


def _m12_e2m1_midpoint_round_up() -> None:
    def mut_e2m1(x: float) -> int:
        xf = v.f32(x)
        sign = 8 if math.copysign(1.0, xf) < 0.0 else 0
        ax = abs(xf)
        if ax < 0.25:  # MUTANT: round-half-up instead of round-to-nearest-even
            mag = 0
        elif ax < 0.75:
            mag = 1
        elif ax < 1.25:
            mag = 2
        elif ax < 1.75:
            mag = 3
        elif ax < 2.5:
            mag = 4
        elif ax < 3.5:
            mag = 5
        elif ax < 5.0:
            mag = 6
        else:
            mag = 7
        return sign | mag

    _run_study2_contract(lambda b: v.adaptive_crest_gate(b)[0], v.pack_warp_bypass_byte, e2m1_fn=mut_e2m1)


# ============================================================================
# Receipt Integrity & Tamper-Refusal Mutants (M13 - M16)
# ============================================================================
def _copy_receipts(dst: pathlib.Path) -> pathlib.Path:
    src = _STUDY_ROOT / "receipts"
    target = dst / "receipts"
    shutil.copytree(src, target)
    return target


def _rehash_receipts(rdir: pathlib.Path) -> None:
    import hashlib

    entries = []
    for p in sorted(rdir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(rdir).as_posix()
            entries.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (rdir / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")


def _m13_sha256sums_tamper() -> None:
    with tempfile.TemporaryDirectory() as td:
        rdir = _copy_receipts(pathlib.Path(td))
        p = rdir / "arch_selected.txt"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        v.verify_receipts(rdir)


def _m14_ncu_spill_injected() -> None:
    with tempfile.TemporaryDirectory() as td:
        rdir = _copy_receipts(pathlib.Path(td))
        # Inject 1 local spill sector into both ncu_summary.json and raw CSV, then rehash
        ns_path = rdir / "ncu_summary.json"
        ns = json.loads(ns_path.read_text(encoding="utf-8"))
        ns["adaptive_raw"][3]["metrics"]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"] = 1.0
        ns_path.write_text(json.dumps(ns, indent=2) + "\n", encoding="utf-8")
        csv_path = rdir / "ncu_adaptive_raw.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        col_i = rows[0].index("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")
        rows[2 + 3][col_i] = "1"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)
        _rehash_receipts(rdir)
        v.verify_receipts(rdir)


def _m15_bit_exact_mismatch_injected() -> None:
    with tempfile.TemporaryDirectory() as td:
        rdir = _copy_receipts(pathlib.Path(td))
        p = rdir / "tubeguard_verify.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["total_mismatches"] = 1
        d["verify_by_dtype"][0]["fused_mismatches"] = 1
        p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        _rehash_receipts(rdir)
        v.verify_receipts(rdir)


def _m16_nvml_energy_and_disclaimer_tampered() -> None:
    with tempfile.TemporaryDirectory() as td:
        rdir = _copy_receipts(pathlib.Path(td))
        p = rdir / "energy_summary.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["energy_disclaimer"] = ""
        d["tubeguard_energy"][0]["energy_uj_per_tok"] = 9999.0
        p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        _rehash_receipts(rdir)
        v.verify_receipts(rdir)


def main() -> int:
    # Baseline contracts must PASS cleanly before testing mutation kills
    _run_study1_contract(v.tg_is_better)
    _run_study2_contract(lambda b: v.adaptive_crest_gate(b)[0], v.pack_warp_bypass_byte)
    v.verify_receipts(_STUDY_ROOT / "receipts")

    mutants: List[Tuple[str, Callable[[], None]]] = [
        ("M01_tiebreak_index_polarity_flip", _m01_tiebreak_inverted),
        ("M02_nan_propagation_suppressed", _m02_nan_suppressed),
        ("M03_signed_zero_tie_corrupted", _m03_signed_zero_corrupted),
        ("M04_delta_margin_sign_reversed", _m04_delta_margin_reversed),
        ("M05_tube_ratio_divisor_multiplied", _m05_tube_ratio_multiplied),
        ("M06_escalation_polarity_inverted", _m06_escalation_polarity_flipped),
        ("M07_rho_zero_fail_open", _m07_rho_zero_fail_open),
        ("M08_crest_threshold_inverted", _m08_crest_threshold_inverted),
        ("M09_dc_ratio_guard_removed", _m09_dc_guard_removed),
        ("M10_bypass_bit_flipped_on_decode", _m10_bypass_bit_flipped_on_decode),
        ("M11_metadata_bit_packing_reversed", _m11_metadata_packing_reversed),
        ("M12_e2m1_midpoint_ties_to_even_broken", _m12_e2m1_midpoint_round_up),
        ("M13_sha256sums_tamper_refused", _m13_sha256sums_tamper),
        ("M14_ncu_nonzero_spill_refused", _m14_ncu_spill_injected),
        ("M15_bit_exact_mismatch_refused", _m15_bit_exact_mismatch_injected),
        ("M16_nvml_energy_disclaimer_tamper_refused", _m16_nvml_energy_and_disclaimer_tampered),
    ]
    for name, fn in mutants:
        _expect_fail(fn, name)

    print(f"SM120_TUBEGUARD_MUTATIONS_PASS=1 killed={len(mutants)}/{len(mutants)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
