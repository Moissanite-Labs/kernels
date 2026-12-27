#!/usr/bin/env python3
"""
Offline pure-stdlib verifier for Apple7 Metal Ternary Bit-Slip + 5-Trits/Byte + FWHT-512 Study.
Zero bare asserts, zero external dependencies, 3-mode Python -I parity safe.
Performs:
  1. Independent exact integer/rational proofs:
       - Exhaustive 256-byte base-3 5-trits/byte codec bijection (0..242) + 13 illegal codes (243..255).
       - Exact Fraction(143, 80) == 1.7875 bits/w and Fraction(35, 16) == 2.1875 bits/w superblock rates.
       - Exhaustive 65,536-pattern IEEE-754 binary16 bit-slip mask (0xC000 -> {+0,-0,+2,-2}*0.5, 0 NaN/Inf).
       - Exact binary16 dyadic gain LUT {635/1024, 1761/2048, 1147/1024, 379/256} hex & FP32 decimal drift.
  2. Full validation of ALL 5 data artifacts (204 CSV rows + JSON certs): strict finiteness/bounds,
     exact formula recomputation across every row, P6 lock & frequency range [1285, 1350] MHz,
     cold-DRAM ring >= 85 MiB, IOReport windows >= 50 ms, physical GPU watts, strict Tick-2 SMC
     PHPC > 0 & PMVR > 0 rail sums, per-regime 128-prompt error/RMSE bounds, and 28/28 poison checks.
  3. Full byte-exact canonical README.md reconstruction from verified data artifacts (catches any
     prose tampering, header swap, added claim, number drift, or formatting corruption).
  4. SHA256SUMS manifest integrity, zero unmanifested files or __pycache__, zero Mach-O/Fat64/ELF
     binaries, zero host paths, zero CRLF/bare-CR, zero bare asserts, and 32-probe --fault-test.
"""
import ast
import csv
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fail(msg: str) -> None:
    sys.stderr.write(f"FAIL: {msg}\n")
    raise SystemExit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def finite_num(raw, ctx: str, allow_zero: bool = False, allow_neg: bool = False) -> float:
    if isinstance(raw, bool):
        fail(f"Boolean where numeric expected in {ctx}: {raw!r}")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        fail(f"Non-numeric field in {ctx}: {raw!r}")
    check(math.isfinite(v), f"Non-finite field in {ctx}: {raw!r}")
    if not allow_neg:
        if allow_zero:
            check(v >= 0.0, f"Negative field in {ctx}: {v}")
        else:
            check(v > 0.0, f"Non-positive field in {ctx}: {v}")
    return v


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


GAIN_SPECS = (
    (0, Fraction(635, 1024), 0x38F6, Fraction(62, 100)),
    (1, Fraction(1761, 2048), 0x3AE1, Fraction(86, 100)),
    (2, Fraction(1147, 1024), 0x3C7B, Fraction(112, 100)),
    (3, Fraction(379, 256), 0x3DEC, Fraction(148, 100)),
)

FWHT_REGIMES = (
    "decode_K2560",
    "decode_K4096",
    "decode_K10240",
    "batch_256blk",
    "batch_4096blk",
    "compute_64it",
)
FWHT_VARIANTS = {
    "tgem_radix2_raw": 2048,
    "tgem_radix2_pad": 2112,
    "tgem_radix8": 2048,
    "reg_zero_tgem": 0,
}

GEMV_SHAPES = (
    ("2560x2560", 2560, 2560),
    ("4096x2560", 4096, 2560),
    ("10240x2560", 10240, 2560),
    ("2560x10240", 2560, 10240),
)
GEMV_ARMS = (
    ("dense_fp16", 16.0),
    ("unpacked_2b_bitslip", 2.1875),
    ("packed_5t_branch", 1.7875),
    ("packed_5t_bitslip_unchecked", 1.7875),
    ("packed_5t_bitslip", 1.7875),
    ("fwht512_plus_5t_bitslip", 1.7875),
)

PROMPT_REGIMES = ("normal", "sparse_90pct", "hdr_outlier_1e3", "small_subnormal")


def render_canonical_readme(
    certs: dict,
    fw_map: dict,
    gm_map: dict,
    pr_rows: list,
    reg_stats: dict,
    shannon_eff: float,
) -> str:
    sh_names = [s[0] for s in GEMV_SHAPES]
    all_mhz = [float(r["ior_gpuph_mhz"]) for r in fw_map.values()] + [
        float(r["ior_gpuph_mhz"]) for r in gm_map.values()
    ]
    min_mhz, max_mhz = min(all_mhz), max(all_mhz)
    mhz_str = f"{min_mhz:.1f} MHz" if abs(max_mhz - min_mhz) < 0.05 else f"{min_mhz:.1f}–{max_mhz:.1f} MHz"
    ring_mibs = [float(r["ring_total_mib"]) for r in gm_map.values()]
    ior_wins = [float(r["ior_window_ms"]) for r in gm_map.values()]

    fwc = certs["fwht512_d512_cert"]
    fw_reg_e = float(fwc["reg_max_abs_err_vs_fp64"])
    fw_diff = float(fwc["reg_vs_tgem_max_abs_diff"])
    fw_orth = float(fwc["orthogonality_roundtrip_max_err"])

    reg_vs_r2 = [float(fw_map[(rg, "reg_zero_tgem")]["speedup_vs_tgem_raw"]) for rg in FWHT_REGIMES]
    r8_vs_r2 = [float(fw_map[(rg, "tgem_radix8")]["speedup_vs_tgem_raw"]) for rg in FWHT_REGIMES]
    r8_vs_reg = [
        float(fw_map[(rg, "reg_zero_tgem")]["med_gpu_us"]) / float(fw_map[(rg, "tgem_radix8")]["med_gpu_us"])
        for rg in FWHT_REGIMES
    ]

    f16_gbps = [float(gm_map[(s, "dense_fp16")]["eff_dram_gbps"]) for s in sh_names]
    f16_us = [float(gm_map[(s, "dense_fp16")]["med_gpu_us"]) for s in sh_names]
    f16_gpu_w = [float(gm_map[(s, "dense_fp16")]["ior_gpu_avg_w"]) for s in sh_names]
    f16_pmvr_w = [float(gm_map[(s, "dense_fp16")]["smc_pmvr_w"]) for s in sh_names]

    br_sp = [float(gm_map[(s, "packed_5t_branch")]["speedup_vs_fp16"]) for s in sh_names]
    sl_sp = [float(gm_map[(s, "packed_5t_bitslip")]["speedup_vs_fp16"]) for s in sh_names]
    sl_us = [float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"]) for s in sh_names]
    sl_gpu_w = [float(gm_map[(s, "packed_5t_bitslip")]["ior_gpu_avg_w"]) for s in sh_names]
    sl_pmvr_w = [float(gm_map[(s, "packed_5t_bitslip")]["smc_pmvr_w"]) for s in sh_names]
    slu_sp = [float(gm_map[(s, "packed_5t_bitslip_unchecked")]["speedup_vs_fp16"]) for s in sh_names]
    slu_us = [float(gm_map[(s, "packed_5t_bitslip_unchecked")]["med_gpu_us"]) for s in sh_names]
    slu_gbps = [float(gm_map[(s, "packed_5t_bitslip_unchecked")]["eff_dram_gbps"]) for s in sh_names]
    fw_sp = [float(gm_map[(s, "fwht512_plus_5t_bitslip")]["speedup_vs_fp16"]) for s in sh_names]
    u2_sp = [float(gm_map[(s, "unpacked_2b_bitslip")]["speedup_vs_fp16"]) for s in sh_names]
    u2_gbps = [float(gm_map[(s, "unpacked_2b_bitslip")]["eff_dram_gbps"]) for s in sh_names]

    sl_vs_br = [
        float(gm_map[(s, "packed_5t_branch")]["med_gpu_us"]) / float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"])
        for s in sh_names
    ]
    u2_vs_sl = [
        float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"]) / float(gm_map[(s, "unpacked_2b_bitslip")]["med_gpu_us"])
        for s in sh_names
    ]
    u2_vs_slu = [
        float(gm_map[(s, "packed_5t_bitslip_unchecked")]["med_gpu_us"]) / float(gm_map[(s, "unpacked_2b_bitslip")]["med_gpu_us"])
        for s in sh_names
    ]
    poison_share_pct = [
        100.0
        * (
            float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"])
            - float(gm_map[(s, "packed_5t_bitslip_unchecked")]["med_gpu_us"])
        )
        / (
            float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"])
            - float(gm_map[(s, "unpacked_2b_bitslip")]["med_gpu_us"])
        )
        for s in sh_names
    ]
    dcs_cuts = [float(gm_map[(s, "packed_5t_bitslip")]["dcs_rd_ratio_vs_fp16"]) for s in sh_names]
    sl_ior_cut = [
        float(gm_map[(s, "dense_fp16")]["ior_gpu_mj_per_call"])
        / float(gm_map[(s, "packed_5t_bitslip")]["ior_gpu_mj_per_call"])
        for s in sh_names
    ]
    sl_rail_cut = [
        float(gm_map[(s, "dense_fp16")]["smc_rail_sum_mj_per_call"])
        / float(gm_map[(s, "packed_5t_bitslip")]["smc_rail_sum_mj_per_call"])
        for s in sh_names
    ]
    u2_ior_cut = [
        float(gm_map[(s, "dense_fp16")]["ior_gpu_mj_per_call"])
        / float(gm_map[(s, "unpacked_2b_bitslip")]["ior_gpu_mj_per_call"])
        for s in sh_names
    ]
    u2_rail_cut = [
        float(gm_map[(s, "dense_fp16")]["smc_rail_sum_mj_per_call"])
        / float(gm_map[(s, "unpacked_2b_bitslip")]["smc_rail_sum_mj_per_call"])
        for s in sh_names
    ]
    fw_ovh = [
        float(gm_map[(s, "fwht512_plus_5t_bitslip")]["med_gpu_us"])
        - float(gm_map[(s, "packed_5t_bitslip")]["med_gpu_us"])
        for s in sh_names
    ]

    all_lut_rels = [float(r["lut_f16_vs_f32_rel_rmse"]) for r in pr_rows]
    max_p5t_rel = max(rs["p5t_rel"] for rs in reg_stats.values())
    lut_noise_ratio = int((min(all_lut_rels) / max_p5t_rel) // 50) * 50
    bpw_diff_pct = float((Fraction(35, 16) - Fraction(143, 80)) / Fraction(143, 80)) * 100.0

    # Table 0 lines
    t0_rows = []
    for code, frac_f16, hex_u16, frac_f32 in GAIN_SPECS:
        delta = float(frac_f16 - frac_f32)
        rel_pct = float((frac_f16 - frac_f32) / frac_f32) * 100.0
        t0_rows.append(
            f"| {code} | `{frac_f16.numerator}/{frac_f16.denominator}` | `0x{hex_u16:04X}` "
            f"| {float(frac_f16):.11f} | {float(frac_f32):.2f} | {delta:+.11f} | {rel_pct:+.4f}% |"
        )

    # Table 1 lines
    t1_rows = []
    for rg in FWHT_REGIMES:
        r2 = fw_map[(rg, "tgem_radix2_raw")]
        r2p = fw_map[(rg, "tgem_radix2_pad")]
        r8 = fw_map[(rg, "tgem_radix8")]
        rr = fw_map[(rg, "reg_zero_tgem")]
        t1_rows.append(
            f"| `{rg}` | {int(r2['n_blocks'])} | {int(r2['iters'])} "
            f"| {float(r2['med_gpu_us']):.2f} | {float(r2p['med_gpu_us']):.2f} "
            f"| {float(r8['med_gpu_us']):.2f} | {float(rr['med_gpu_us']):.2f} "
            f"| {float(rr['speedup_vs_tgem_raw']):.2f}x | {float(r8['speedup_vs_tgem_raw']):.2f}x "
            f"| {float(r8['eff_gbps']):.1f} | {float(rr['max_err_vs_fp64']):.2e} |"
        )

    # Table 2 lines
    t2_rows = []
    for sh, _, _ in GEMV_SHAPES:
        for arm, _ in GEMV_ARMS:
            r = gm_map[(sh, arm)]
            t2_rows.append(
                f"| `{sh}` | `{arm}` | {float(r['bpw']):.4f} | {float(r['med_gpu_us']):.2f} "
                f"| {float(r['speedup_vs_fp16']):.2f}x | {float(r['eff_dram_gbps']):.1f} "
                f"| {float(r['ior_dcs_rd_mib_per_call']):.2f} | {float(r['dcs_rd_ratio_vs_fp16']):.2f}x "
                f"| {float(r['ior_gpu_mj_per_call']):.3f} | {float(r['smc_rail_sum_mj_per_call']):.3f} |"
            )

    # Table 3 lines
    t3_rows = []
    for rg in PROMPT_REGIMES:
        rs = reg_stats[rg]
        t3_rows.append(
            f"| `{rg}` | {rs['cnt']} | {rs['p5t_rel']:.2e} | {rs['u2b_abs']:.2e} "
            f"| {rs['fw_abs']:.2e} | {rs['lut_abs']:.2e} | {rs['lut_rel']:.2e} | {rs['top1']}/{rs['cnt']} |"
        )

    r_k2560_r8 = fw_map[("decode_K2560", "tgem_radix8")]
    r_k2560_rg = fw_map[("decode_K2560", "reg_zero_tgem")]
    r_k2560_r2 = fw_map[("decode_K2560", "tgem_radix2_raw")]
    r_64it_r8 = fw_map[("compute_64it", "tgem_radix8")]
    r_64it_rg = fw_map[("compute_64it", "reg_zero_tgem")]
    r_64it_r2 = fw_map[("compute_64it", "tgem_radix2_raw")]
    dcs_10k_f16 = float(gm_map[("10240x2560", "dense_fp16")]["ior_dcs_rd_mib_per_call"])
    dcs_10k_5t = float(gm_map[("10240x2560", "packed_5t_bitslip")]["ior_dcs_rd_mib_per_call"])

    lines = [
        "# Apple7 Metal Ternary Bit-Slip, 5-Trits/Byte Packing, and Zero-TGEM FWHT-512",
        "",
        (
            "This clean-room study builds and benchmarks packed ternary matrix-vector multiply (GEMV) kernels "
            "and 512-point Fast Walsh-Hadamard Transforms (`FWHT-512 + D_512`) on an Apple M1 Max GPU "
            "(32-core Apple7, 32,768 B max threadgroup memory or TGEM per threadgroup)."
        ),
        "",
        (
            "It tests 5-trits/byte base-3 weight packing (`143/80 = 1.7875 bits/w`), hybrid 1 KiB lookup table "
            "plus IEEE-754 binary16 bit-slip decoding (`mask 0xC000C000`), and binary16 versus FP32 gain tables "
            "across four Apache-2.0 shapes (`2560x2560`, `4096x2560`, `10240x2560`, `2560x10240`) from Moissanite-Labs/kernels#52."
        ),
        "",
        "## Summary of Live Hardware Findings",
        "",
        (
            f"All 48 timed rows across `fwht512_apple7_bench.csv` (24 rows) and `ternary_gemv_shapes_apple7.csv` "
            f"(24 rows) ran with the GPU frequency classifier locked in `P6` (`{mhz_str}`, "
            f"`>= 85%` active duty, `>= 90%` P6 active residency)."
        ),
        "",
        (
            f"Every cold-DRAM GEMV arm streams from an `{min(ring_mibs):.2f}–{max(ring_mibs):.2f} MiB` ring buffer "
            f"(above M1 Max's 48 MiB System Level Cache) over `{min(ior_wins):.2f}–{max(ior_wins):.2f} ms` `IOReport` "
            f"windows with strict Tick-2 `AppleSMC` reads (`PHPC > 0` and `PMVR > 0` on 24/24 rows)."
        ),
        "",
        (
            f"- **FWHT-512 register-only vs radix-2 TGEM:** Zero-TGEM `FWHT-512 + D_512` (`0 B` TGEM, 16 floats/lane) "
            f"matches radix-2 TGEM bit-for-bit (`{fw_diff:.3e}` diff, `{fw_reg_e:.2e}` max error vs FP64, "
            f"`{fw_orth:.2e}` round-trip error) and beats 10-barrier radix-2 TGEM by "
            f"`{min(reg_vs_r2):.2f}x–{max(reg_vs_r2):.2f}x` across all 6 regimes."
        ),
        (
            f"- **FWHT-512 radix-8 TGEM beats register shuffles:** A 2-barrier radix-8 TGEM kernel (`2,048 B`, "
            f"`H_8 x H_8 x H_8`) beats zero-TGEM registers on all 6 regimes (`{min(r8_vs_reg):.2f}x–{max(r8_vs_reg):.2f}x`: "
            f"`{float(r_k2560_r8['med_gpu_us']):.2f}` vs `{float(r_k2560_rg['med_gpu_us']):.2f} us` at `K=2560`; "
            f"`{float(r_64it_r8['med_gpu_us']):.2f}` vs `{float(r_64it_rg['med_gpu_us']):.2f} us` over 64 iters, "
            f"`{min(r8_vs_r2):.2f}x–{max(r8_vs_r2):.2f}x` over radix-2). Zero-TGEM registers win only when TGEM must stay free."
        ),
        (
            f"- **Cold-DRAM ternary GEMV and physical `DCS RD`:** Dense FP16 (`16.0 bpw`) saturates LPDDR5 at "
            f"`{min(f16_gbps):.1f}–{max(f16_gbps):.1f} GB/s` (`{min(f16_us):.2f}–{max(f16_us):.2f} us`). "
            f"Packed 5-trits/byte (`1.7875 bpw`) cuts physical `IOReport` `DCS RD` DRAM reads by "
            f"`{min(dcs_cuts):.2f}x–{max(dcs_cuts):.2f}x` (`{dcs_10k_f16:.2f} -> {dcs_10k_5t:.2f} MiB` on `10240x2560`)."
        ),
        (
            f"- **Bit-slip vs base-3 division and fused FWHT:** Integer base-3 division (`packed_5t_branch`) runs "
            f"`{min(br_sp):.2f}x–{max(br_sp):.2f}x` vs FP16. Hybrid 1 KiB LUT plus `0xC000C000` bit-slip "
            f"(`packed_5t_bitslip`) beats branch by `{min(sl_vs_br):.2f}x–{max(sl_vs_br):.2f}x` and FP16 by "
            f"`{min(sl_sp):.2f}x–{max(sl_sp):.2f}x` (`{min(sl_us):.2f}–{max(sl_us):.2f} us`), cutting `PHPC + PMVR` "
            f"rail-sum energy by `{min(sl_rail_cut):.2f}x–{max(sl_rail_cut):.2f}x`. Fused `FWHT-512` adds "
            f"`{min(fw_ovh):.2f}–{max(fw_ovh):.2f} us` (`{min(fw_sp):.2f}x–{max(fw_sp):.2f}x` vs FP16)."
        ),
        (
            f"- **Unpacked 2-bit bit-slip vs checked 5-trits/byte:** Unpacked 2-bit (`2.1875 bpw`, `+{bpw_diff_pct:.1f}%` "
            f"weight bytes, no illegal codes) hits `{min(u2_gbps):.1f}–{max(u2_gbps):.1f} GB/s` "
            f"(`{min(u2_sp):.2f}x–{max(u2_sp):.2f}x` vs FP16, `{min(u2_vs_sl):.2f}x–{max(u2_vs_sl):.2f}x` vs checked "
            f"`packed_5t_bitslip`), cutting `IOReport` GPU energy by `{min(u2_ior_cut):.2f}x–{max(u2_ior_cut):.2f}x` "
            f"and `PHPC + PMVR` rail-sum energy by `{min(u2_rail_cut):.2f}x–{max(u2_rail_cut):.2f}x`."
        ),
        (
            f"- **Poison-check cost and decode ALU ceiling:** Removing runtime illegal-byte checks in a matched "
            f"`packed_5t_bitslip_unchecked` arm reaches `{min(slu_us):.2f}–{max(slu_us):.2f} us` "
            f"(`{min(slu_gbps):.1f}–{max(slu_gbps):.1f} GB/s`, `{min(slu_sp):.2f}x–{max(slu_sp):.2f}x` vs FP16), "
            f"narrowing the 2-bit gap to `{min(u2_vs_slu):.2f}x–{max(u2_vs_slu):.2f}x`. Fail-closed poison tracking "
            f"causes `{min(poison_share_pct):.1f}%–{max(poison_share_pct):.1f}%` of the checked 5t-vs-2b gap; "
            f"all ternary arms remain decode-ALU bound below dense FP16's `{max(f16_gbps):.1f} GB/s` DRAM rate."
        ),
        (
            f"- **128-prompt live parity gate and LUT drift:** Across 128 live prompts (`2560x2560`, 32 each of normal, "
            f"90%-sparse, `+-1000` outliers, and `1e-5` / subnormal), `packed_5t_bitslip` hits `128/128` Top-1 match "
            f"against FP64 (`max rel RMSE = {max_p5t_rel:.2e}`), `unpacked_2b_bitslip` (`128/128`), and "
            f"`fwht512_plus_5t_bitslip` (`128/128`) with zero NaNs."
        ),
        (
            f"- **Binary16 vs FP32 gain LUT and fail-closed poison:** Binary16 gains "
            f"`{{635/1024, 1761/2048, 1147/1024, 379/256}}` vs FP32 `{{0.62, 0.86, 1.12, 1.48}}` yield "
            f"`{min(all_lut_rels):.2e}–{max(all_lut_rels):.2e}` rel RMSE across all 128 prompts (over "
            f"`{lut_noise_ratio:,}x` above worst-case FP32 noise, `{reg_stats['hdr_outlier_1e3']['lut_abs']:.3f}` max "
            f"abs diff on `+-1000` outliers). All 26 illegal-byte injections (`243..255` x 2 kernels) fail closed to "
            f"`NaN` (`poison_count = 1`), while clean `242` passes with zero poison."
        ),
        "",
        "## Exact Integer and Rational Certificates",
        "",
        "Both the C++ harness and pure-Python verifier prove all unit identities independently and save exact certificates in `data/ternary_bitslip_exact_certs.json`.",
        "",
        (
            f"- **Base-3 5-trits/byte codec (`3^5 = 243`):** Codes `0..242` form an exact bijection with "
            f"`{{-1, 0, +1}}^5` (`{shannon_eff:.4f}%` Shannon efficiency, `0` CPU and `0` GPU decode errors). "
            f"Codes `243..255` (`13` illegal states) set poison bit 0 in the 1 KiB lookup table and fail closed."
        ),
        (
            "- **Superblock rate (`143/80 = 1.7875 bits/w`):** One 640-weight superblock packs 128 trit bytes "
            "(`128 B`, 128-byte coalesced across 32 SIMD lanes) plus 5 groups of 128 weights "
            "(`5 x (1 B log-scale + 2 B 8x2-bit gains) = 15 B`), totaling `143 B / 640 w = 143/80 = 1.7875 bits/w`."
        ),
        (
            "- **IEEE-754 binary16 bit-slip (`0xC000C000`):** Masking any 32-bit word with `0xC000C000` forces both "
            "16-bit exponents into `{0, 16}` and clears both mantissas, giving `{+0.0, +2.0, -0.0, -2.0}`. "
            "Scaling by `0.5` yields exact `{+0.0, +1.0, -0.0, -1.0}` (`0x0000`, `0x3C00`, `0x8000`, `0xBC00`). "
            "Exhaustive CPU and GPU checks across all `65,536` 16-bit words emit `0` NaN, `0` Inf, `0` mismatches, and `[16384]*4`."
        ),
        "",
        "### Binary16 Dyadic Gain LUT vs FP32 Decimal Constants",
        "",
        "| Code | Exact Rational | Binary16 Hex | Binary16 Decimal | FP32 Decimal | Delta (F16 - F32) | Rel. Drift (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t0_rows,
        "",
        "## Experiment 1: FWHT-512 Radix-2 TGEM, Radix-8 TGEM, and Zero-TGEM Registers",
        "",
        (
            f"Full 24-row dataset: `data/fwht512_apple7_bench.csv` (`24/24` P6 locked). Every variant applies `D_512` "
            f"and normalized Sylvester `H_512` (`rsqrt(512)`). Effective `R8 GB/s` counts logical read plus write "
            f"bytes across on-chip caches and registers (exceeding M1 Max's 400 GB/s DRAM bus on resident workloads "
            f"like `batch_4096blk` and `compute_64it`; `r2_raw` is `{float(r_k2560_r2['med_gpu_us']):.2f} us` at `K=2560` "
            f"and `{float(r_64it_r2['med_gpu_us']):.2f} us` at 64 iters)."
        ),
        "",
        "| Regime | Blocks | Iters | `r2_raw` (us) | `r2_pad` (us) | `radix8` (us) | `reg_0B` (us) | Reg/R2 | R8/R2 | R8 GB/s | Max Err |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t1_rows,
        "",
        "## Experiment 2: Cold-DRAM Ring-Buffered Ternary GEMV",
        "",
        (
            f"Full 24-row dataset: `data/ternary_gemv_shapes_apple7.csv`. All six arms share symmetric "
            f"4-row-per-SIMDgroup activation reuse (`64` threads/TG, `8` rows/TG) and FP32 accumulation. "
            f"`IOReport` GPU energy measures isolated GPU power over `{min(ior_wins):.2f}–{max(ior_wins):.2f} ms` bursts. "
            f"`SMC Rail` (`smc_rail_sum_*`) is the `PHPC + PMVR` package plus memory VRM rail-sum estimate from a "
            f"separate Tick-2 burst (system-total `PSTR` was not measured)."
        ),
        "",
        (
            f"Compared with `dense_fp16` (`{min(f16_gpu_w):.1f}–{max(f16_gpu_w):.1f} W` GPU, "
            f"`{min(f16_pmvr_w):.1f}–{max(f16_pmvr_w):.1f} W` `PMVR` at `{min(f16_gbps):.1f}–{max(f16_gbps):.1f} GB/s`), "
            f"`packed_5t_bitslip` raises GPU watts (`{min(sl_gpu_w):.1f}–{max(sl_gpu_w):.1f} W`) while dropping `PMVR` "
            f"(`{min(sl_pmvr_w):.1f}–{max(sl_pmvr_w):.1f} W`). This keeps `IOReport` GPU energy near parity "
            f"(`{min(sl_ior_cut):.2f}x–{max(sl_ior_cut):.2f}x`) while cutting `PHPC + PMVR` rail-sum energy by "
            f"`{min(sl_rail_cut):.2f}x–{max(sl_rail_cut):.2f}x`."
        ),
        "",
        "| Shape | Arm | BPW | Median (us) | Speedup | Eff BW (GB/s) | DCS RD (MiB) | DCS Cut | IOR GPU (mJ) | SMC Rail (mJ) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t2_rows,
        "",
        "## Experiment 3: 128-Prompt Parity Gate and Poison Matrix",
        "",
        "Full datasets: `data/ternary_128prompt_parity.csv` (128 prompts on `2560x2560`) and `data/ternary_poison_tests.csv` (28 tests covering clean boundary `242` and all 13 illegal codes `243..255` across both packed kernels).",
        "",
        "| Prompt Regime | Prompts | 5t vs FP64 Max Rel | 5t vs 2b Max Abs | FWHT vs FP64 Max Abs | F16 vs F32 LUT Max Abs | F16 vs F32 LUT Max Rel | Top-1 Match |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t3_rows,
        "",
        "## Build and Verification",
        "",
        (
            "All compiled binaries and mode markers live outside this folder in `../bin/`. Switching between "
            "telemetry mode (`HAVE_M1MAX_SENSE=1`, linking `IOKit` + `CoreFoundation` and loading `IOReport` via `dlopen`) "
            "and standalone Metal mode (`SENSE_DIR=/nonexistent`, `HAVE_M1MAX_SENSE=0`) triggers an automatic rebuild "
            "without `make clean`."
        ),
        "",
        (
            "Live `selftest` verifies all 4 FWHT kernels, all 5 GEMV arms (`nans=0`), 26/26 dual-kernel illegal-byte "
            "poison catches, and live `IOReport`/`AppleSMC` reads when built in telemetry mode. Standalone Metal mode "
            "still requires macOS on Apple Silicon."
        ),
        "",
        "```bash",
        "# 1. Offline verification (pure Python 3 stdlib, SHA256SUMS, 3-mode -I parity, 32-probe --fault-test)",
        "./r4.sh",
        "",
        "# 2. Build and run live Metal selftest without telemetry helper (requires macOS Apple Silicon)",
        "make SENSE_DIR=/nonexistent selftest",
        "",
        "# 3. Build and run live Metal selftest with auto-detected telemetry helper",
        "make selftest",
        "```",
        "",
    ]
    return "\n".join(lines)


def verify_dir(root: Path, write_readme: bool = False) -> dict:
    data = root / "data"

    # 1. Exact pure-Python integer & rational proofs
    seen_tuples = set()
    for b in range(243):
        rem = b
        trits = []
        for _ in range(5):
            trits.append((rem % 3) - 1)
            rem //= 3
        t_tup = tuple(trits)
        check(t_tup not in seen_tuples, f"Duplicate base-3 decode at byte {b}")
        seen_tuples.add(t_tup)
        re_b = sum((trits[i] + 1) * (3 ** i) for i in range(5))
        check(re_b == b, f"Base-3 roundtrip failed at byte {b}")
    check(len(seen_tuples) == 243, "Expected 243 bijective 5-trit tuples")

    bpw_5t = Fraction(143 * 8, 640)
    bpw_2b = Fraction(35, 16)
    check(bpw_5t == Fraction(143, 80) and float(bpw_5t) == 1.7875, "Superblock 5t rate != 143/80")
    check(bpw_2b == Fraction(35, 16) and float(bpw_2b) == 2.1875, "Superblock 2b rate != 35/16")
    shannon_eff = (5.0 * math.log2(3.0) / 8.0) * 100.0

    # Exhaustive 65,536-pattern IEEE-754 binary16 bit-slip verification
    bs_hist = [0, 0, 0, 0]
    exp_out_hex = (0x0000, 0x3C00, 0x8000, 0xBC00)
    exp_out_val = (0.0, 1.0, -0.0, -1.0)
    for u in range(65536):
        masked = u & 0xC000
        h_val = struct.unpack("<e", struct.pack("<H", masked))[0]
        check(math.isfinite(h_val), f"Non-finite bit-slip at u={u:#x}")
        scaled = h_val * 0.5
        out_u16 = struct.unpack("<H", struct.pack("<e", scaled))[0]
        t = (u >> 14) & 3
        check(out_u16 == exp_out_hex[t] and scaled == exp_out_val[t], f"Bit-slip mismatch at u={u:#x}")
        bs_hist[t] += 1
    check(bs_hist == [16384, 16384, 16384, 16384], f"Unexpected bit-slip histogram: {bs_hist}")

    # Exact binary16 dyadic gain LUT verification
    for code, frac_f16, hex_u16, frac_f32 in GAIN_SPECS:
        packed = struct.unpack("<H", struct.pack("<e", float(frac_f16)))[0]
        check(packed == hex_u16, f"Gain code {code} hex mismatch: {packed:#x} vs {hex_u16:#x}")
        unpacked = struct.unpack("<e", struct.pack("<H", hex_u16))[0]
        check(Fraction(unpacked) == frac_f16, f"Gain code {code} exact dyadic mismatch")
        check(
            struct.unpack("<H", struct.pack("<e", float(frac_f32)))[0] == hex_u16,
            f"Gain code {code} nearest binary16 mismatch",
        )

    # 2. Verify JSON exact certificates
    cert_path = data / "ternary_bitslip_exact_certs.json"
    check(cert_path.exists(), f"Missing {cert_path}")
    certs = json.loads(cert_path.read_text(encoding="utf-8"))
    exp_cert_keys = {
        "schema",
        "device",
        "max_threadgroup_memory_bytes",
        "base3_5trits_per_byte",
        "superblock_143_80",
        "bitslip_binary16",
        "gain_lut_f16_vs_f32",
        "fwht512_d512_cert",
        "selftest_poison_243_255_caught_bitslip",
        "selftest_poison_243_255_caught_branch",
    }
    check(set(certs.keys()) == exp_cert_keys, f"Unexpected cert JSON keys: {set(certs.keys()) ^ exp_cert_keys}")
    check(certs["schema"] == "apple7_metal_ternary_bitslip_fwht512_certs_v1", "Unexpected cert schema")
    check(certs["device"] == "Apple M1 Max", f"Unexpected cert device: {certs['device']!r}")
    check(certs["max_threadgroup_memory_bytes"] == 32768, "Unexpected TGEM ceiling")

    bc = certs["base3_5trits_per_byte"]
    check(
        bc["legal_codes"] == 243
        and bc["illegal_codes"] == 13
        and bc["illegal_range"] == [243, 255]
        and bc["cpu_codec_errors"] == 0
        and bc["gpu_codec_errors"] == 0
        and bc["illegal_bytes_flagged"] == 13,
        "Base-3 cert mismatch",
    )
    check(abs(finite_num(bc["shannon_efficiency_pct"], "shannon_eff") - shannon_eff) <= 1e-5, "Shannon eff mismatch")

    sb = certs["superblock_143_80"]
    check(
        sb["weights_per_superblock"] == 640
        and sb["trit_bytes"] == 128
        and sb["groups_per_superblock"] == 5
        and sb["log_scale_bytes"] == 5
        and sb["gain_2b_bytes"] == 10
        and sb["total_bytes"] == 143
        and sb["bits_per_weight_num"] == 143
        and sb["bits_per_weight_den"] == 80
        and sb["bits_per_weight"] == 1.7875,
        "Superblock cert mismatch",
    )

    bs = certs["bitslip_binary16"]
    check(
        bs["mask_u32_hex"] == "0xC000C000"
        and bs["u16_patterns_checked"] == 65536
        and bs["cpu_nan_or_inf"] == 0
        and bs["gpu_nan_or_inf"] == 0
        and bs["cpu_mismatches"] == 0
        and bs["gpu_mismatches"] == 0
        and bs["hist_pos0_pos1_neg0_neg1"] == [16384, 16384, 16384, 16384]
        and bs["u32_half2_zero_nan_inf_proven"] is True,
        "Bit-slip cert mismatch",
    )

    gl = certs["gain_lut_f16_vs_f32"]
    check(len(gl) == 4, "Expected 4 gain LUT entries in cert JSON")
    for idx, (code, frac_f16, hex_u16, frac_f32) in enumerate(GAIN_SPECS):
        g = gl[idx]
        check(
            g["code"] == code
            and g["num"] == frac_f16.numerator
            and g["den"] == frac_f16.denominator
            and g["hex"] == f"0x{hex_u16:04X}",
            f"Gain JSON entry {idx} mismatch",
        )
        check(abs(finite_num(g["f16_val"], f"gain {idx} f16") - float(frac_f16)) <= 1e-11, f"Gain {idx} f16_val mismatch")
        f32_val = finite_num(g["f32_dec"], f"gain {idx} f32_dec")
        check(abs(f32_val - float(frac_f32)) <= 1e-12, f"Gain {idx} f32_dec mismatch: {f32_val}")
        delta = float(frac_f16 - frac_f32)
        rel_pct = float((frac_f16 - frac_f32) / frac_f32) * 100.0
        check(abs(finite_num(g["delta"], f"gain {idx} delta", allow_neg=True) - delta) <= 1e-10, f"Gain {idx} delta mismatch")
        check(abs(finite_num(g["rel_pct"], f"gain {idx} rel", allow_neg=True) - rel_pct) <= 1e-5, f"Gain {idx} rel_pct mismatch")

    fwc = certs["fwht512_d512_cert"]
    check(fwc["blocks_checked"] == 16, "Unexpected FWHT cert blocks")
    fw_reg_e = finite_num(fwc["reg_max_abs_err_vs_fp64"], "fwht reg_err")
    fw_tg0_e = finite_num(fwc["tgem_raw_max_abs_err_vs_fp64"], "fwht tg0_err")
    fw_tg1_e = finite_num(fwc["tgem_pad_max_abs_err_vs_fp64"], "fwht tg1_err")
    fw_tgr8_e = finite_num(fwc["tgem_radix8_max_abs_err_vs_fp64"], "fwht tgr8_err")
    fw_diff = finite_num(fwc["reg_vs_tgem_max_abs_diff"], "fwht diff", allow_zero=True)
    fw_orth = finite_num(fwc["orthogonality_roundtrip_max_err"], "fwht ortho")
    check(
        fw_reg_e < 1e-5
        and fw_tg0_e < 1e-5
        and fw_tg1_e < 1e-5
        and fw_tgr8_e < 1e-5
        and fw_diff == 0.0
        and fw_orth < 1e-5,
        "FWHT cert tolerances exceeded",
    )
    check(
        certs["selftest_poison_243_255_caught_bitslip"] == 13
        and certs["selftest_poison_243_255_caught_branch"] == 13,
        "Expected 13/13 selftest poison caught on both kernels",
    )

    # 3. Verify Experiment 1: FWHT-512 CSV (24 rows)
    with (data / "fwht512_apple7_bench.csv").open("r", newline="", encoding="utf-8") as fp:
        fw_rows = list(csv.DictReader(fp))
    check(len(fw_rows) == 24, f"Expected 24 FWHT rows, got {len(fw_rows)}")
    fw_map = {}
    for r in fw_rows:
        reg, var = r["regime"], r["variant"]
        check(reg in FWHT_REGIMES and var in FWHT_VARIANTS, f"Unexpected FWHT row {reg}/{var}")
        key = (reg, var)
        check(key not in fw_map, f"Duplicate FWHT row {key}")
        nb, ne, it = int(r["n_blocks"]), int(r["n_elems"]), int(r["iters"])
        check(ne == nb * 512, f"n_elems != n_blocks*512 on {key}")
        check(int(r["tgem_alloc_bytes"]) == FWHT_VARIANTS[var], f"tgem_alloc_bytes mismatch on {key}")
        med = finite_num(r["med_gpu_us"], f"fwht {key} med")
        mn = finite_num(r["min_gpu_us"], f"fwht {key} min")
        check(med >= mn, f"fwht med < min on {key}")
        ns_bi = finite_num(r["ns_per_block_iter"], f"fwht {key} ns_bi")
        gbps = finite_num(r["eff_gbps"], f"fwht {key} gbps")
        finite_num(r["speedup_vs_tgem_raw"], f"fwht {key} speedup")
        err = finite_num(r["max_err_vs_fp64"], f"fwht {key} err")
        check(err < 1e-4, f"fwht err too large on {key}: {err}")
        mhz = finite_num(r["ior_gpuph_mhz"], f"fwht {key} mhz")
        duty = finite_num(r["ior_gpuph_duty"], f"fwht {key} duty")
        check(
            int(r["ior_gpuph_p6_locked"]) == 1 and 1285.0 <= mhz <= 1350.0 and 0.85 <= duty <= 1.0001,
            f"FWHT P6/freq/duty invalid on {key}: mhz={mhz} duty={duty}",
        )
        exp_ns_bi = (med * 1e3) / (nb * it)
        check(abs(ns_bi - exp_ns_bi) <= max(0.01, 0.002 * exp_ns_bi), f"FWHT ns_per_block_iter mismatch on {key}")
        exp_gbps = (2.0 * nb * 512.0 * 4.0 * it) / (med * 1e-6) / 1e9
        check(abs(gbps - exp_gbps) <= max(0.05, 0.002 * exp_gbps), f"FWHT eff_gbps mismatch on {key}")
        fw_map[key] = r
    for reg in FWHT_REGIMES:
        raw_us = float(fw_map[(reg, "tgem_radix2_raw")]["med_gpu_us"])
        for var in FWHT_VARIANTS:
            cur_us = float(fw_map[(reg, var)]["med_gpu_us"])
            exp_sp = raw_us / cur_us
            check(
                abs(float(fw_map[(reg, var)]["speedup_vs_tgem_raw"]) - exp_sp) <= 2e-3,
                f"FWHT speedup mismatch on {(reg, var)}",
            )
        reg_us = float(fw_map[(reg, "reg_zero_tgem")]["med_gpu_us"])
        r8_us = float(fw_map[(reg, "tgem_radix8")]["med_gpu_us"])
        check(reg_us < raw_us, f"Expected reg_zero_tgem faster than tgem_radix2_raw on {reg}")
        check(r8_us < reg_us, f"Expected tgem_radix8 faster than reg_zero_tgem on {reg}")

    # 4. Verify Experiment 2: Cold-DRAM GEMV CSV (24 rows)
    with (data / "ternary_gemv_shapes_apple7.csv").open("r", newline="", encoding="utf-8") as fp:
        gm_rows = list(csv.DictReader(fp))
    check(len(gm_rows) == 24, f"Expected 24 GEMV rows, got {len(gm_rows)}")
    gm_map = {}
    exp_shapes = {s: (m, k) for s, m, k in GEMV_SHAPES}
    exp_arms = dict(GEMV_ARMS)
    min_ior_win = 1e9
    shape_lut_ref: dict[str, tuple[float, float]] = {}
    for r in gm_rows:
        sh, arm = r["shape"], r["arm"]
        check(sh in exp_shapes and arm in exp_arms, f"Unexpected GEMV row {sh}/{arm}")
        key = (sh, arm)
        check(key not in gm_map, f"Duplicate GEMV row {key}")
        M, K = int(r["M"]), int(r["K"])
        check((M, K) == exp_shapes[sh], f"M,K mismatch on {key}")
        bpw = finite_num(r["bpw"], f"gemv {key} bpw")
        check(abs(bpw - exp_arms[arm]) <= 1e-6, f"bpw mismatch on {key}")
        rslots = int(r["ring_slots"])
        ring_mib = finite_num(r["ring_total_mib"], f"gemv {key} ring_mib")
        log_mib = finite_num(r["logical_wt_mib"], f"gemv {key} log_mib")
        exp_log_bytes = (M * K * bpw) / 8.0
        exp_log_mib = exp_log_bytes / (1024.0 * 1024.0)
        check(abs(log_mib - exp_log_mib) <= 2e-4, f"logical_wt_mib mismatch on {key}")
        check(
            abs(ring_mib - exp_log_mib * rslots) <= 0.02 and ring_mib >= 85.0,
            f"Cold-DRAM ring invalid on {key}: {ring_mib} MiB",
        )
        cpc, mcbs = int(r["calls_per_cb"]), int(r["meas_cbs"])
        check(cpc >= 10 and mcbs >= 24, f"Unexpected cpc/mcbs on {key}")
        med = finite_num(r["med_gpu_us"], f"gemv {key} med")
        mn = finite_num(r["min_gpu_us"], f"gemv {key} min")
        check(med >= mn, f"gemv med < min on {key}")
        finite_num(r["speedup_vs_fp16"], f"gemv {key} speedup")
        gbps = finite_num(r["eff_dram_gbps"], f"gemv {key} gbps")
        exp_gbps = (exp_log_bytes / (med * 1e-6)) / 1e9
        check(abs(gbps - exp_gbps) <= max(0.05, 0.002 * exp_gbps), f"gemv eff_dram_gbps mismatch on {key}")
        dcs = finite_num(r["ior_dcs_rd_mib_per_call"], f"gemv {key} dcs")
        check(dcs >= exp_log_mib * 0.90, f"DCS RD too low (SLC cached?) on {key}: {dcs} vs {exp_log_mib}")
        finite_num(r["dcs_rd_ratio_vs_fp16"], f"gemv {key} dcs_ratio")
        win = finite_num(r["ior_window_ms"], f"gemv {key} win")
        min_ior_win = min(min_ior_win, win)
        check(win >= 50.0, f"IOReport window < 50 ms on {key}: {win}")
        gpu_w = finite_num(r["ior_gpu_avg_w"], f"gemv {key} gpu_w")
        check(5.0 <= gpu_w <= 65.0, f"Unphysical GPU watts on {key}: {gpu_w}")
        gpu_mj = finite_num(r["ior_gpu_mj_per_call"], f"gemv {key} gpu_mj")
        exp_gpu_mj = (gpu_w * win) / float(cpc * mcbs)
        check(abs(gpu_mj - exp_gpu_mj) <= max(0.01, 0.01 * exp_gpu_mj), f"gemv IOR mJ mismatch on {key}")
        mhz = finite_num(r["ior_gpuph_mhz"], f"gemv {key} mhz")
        duty = finite_num(r["ior_gpuph_duty"], f"gemv {key} duty")
        check(
            int(r["ior_gpuph_p6_locked"]) == 1 and 1285.0 <= mhz <= 1350.0 and 0.85 <= duty <= 1.0001,
            f"GEMV P6/freq/duty invalid on {key}: mhz={mhz} duty={duty}",
        )
        phpc = finite_num(r["smc_phpc_w"], f"gemv {key} phpc")
        pmvr = finite_num(r["smc_pmvr_w"], f"gemv {key} pmvr")
        rsum = finite_num(r["smc_rail_sum_w"], f"gemv {key} rail_sum_w")
        rsum_mj = finite_num(r["smc_rail_sum_mj_per_call"], f"gemv {key} rail_sum_mj")
        check(int(r["smc_valid"]) == 1, f"Expected smc_valid=1 on {key}")
        check(abs((phpc + pmvr) - rsum) <= 0.01, f"SMC PHPC+PMVR mismatch on {key}")
        check(abs(rsum * med * 1e-3 - rsum_mj) <= max(0.002, 0.002 * rsum_mj), f"SMC mJ mismatch on {key}")
        err = finite_num(r["max_abs_err_vs_fp64"], f"gemv {key} err")
        check(err < 5e-5, f"GEMV FP64 error too high on {key}: {err}")
        l_rmse = finite_num(r["lut_f16_vs_f32_rmse"], f"gemv {key} lut_rmse")
        l_max = finite_num(r["lut_f16_vs_f32_max_abs"], f"gemv {key} lut_max")
        check(1e-4 < l_rmse < 1e-2 and l_rmse <= l_max < 5e-2, f"GEMV LUT divergence out of bounds on {key}")
        if sh not in shape_lut_ref:
            shape_lut_ref[sh] = (l_rmse, l_max)
        else:
            check(shape_lut_ref[sh] == (l_rmse, l_max), f"GEMV LUT divergence inconsistent across arms on {key}")
        gm_map[key] = r
    for sh, _, _ in GEMV_SHAPES:
        f16_us = float(gm_map[(sh, "dense_fp16")]["med_gpu_us"])
        f16_dcs = float(gm_map[(sh, "dense_fp16")]["ior_dcs_rd_mib_per_call"])
        for arm, _ in GEMV_ARMS:
            r = gm_map[(sh, arm)]
            check(
                abs(float(r["speedup_vs_fp16"]) - f16_us / float(r["med_gpu_us"])) <= 2e-3,
                f"GEMV speedup mismatch on {(sh, arm)}",
            )
            check(
                abs(float(r["dcs_rd_ratio_vs_fp16"]) - f16_dcs / float(r["ior_dcs_rd_mib_per_call"])) <= 2e-3,
                f"GEMV DCS ratio mismatch on {(sh, arm)}",
            )
        u2_us = float(gm_map[(sh, "unpacked_2b_bitslip")]["med_gpu_us"])
        slu_us = float(gm_map[(sh, "packed_5t_bitslip_unchecked")]["med_gpu_us"])
        sl_us = float(gm_map[(sh, "packed_5t_bitslip")]["med_gpu_us"])
        br_us = float(gm_map[(sh, "packed_5t_branch")]["med_gpu_us"])
        check(u2_us < slu_us < sl_us < f16_us < br_us, f"Unexpected GEMV ordering on {sh}")
        check(float(gm_map[(sh, "packed_5t_bitslip")]["dcs_rd_ratio_vs_fp16"]) >= 8.0, f"Expected >=8x DCS cut on {sh}")

    # 5. Verify Experiment 3A: 128-Prompt Live Parity Gate CSV (128 rows)
    with (data / "ternary_128prompt_parity.csv").open("r", newline="", encoding="utf-8") as fp:
        pr_rows = list(csv.DictReader(fp))
    check(len(pr_rows) == 128, f"Expected 128 parity prompt rows, got {len(pr_rows)}")
    # Tight physical per-regime upper bounds on FP32 accumulation error & binary16-vs-FP32 LUT divergence
    regime_caps = {
        "normal": (1e-4, 5e-2),
        "sparse_90pct": (1e-4, 5e-2),
        "hdr_outlier_1e3": (5e-3, 2.0),
        "small_subnormal": (1e-9, 5e-7),
    }
    reg_stats = {
        rg: {"p5t_rel": 0.0, "u2b_abs": 0.0, "fw_abs": 0.0, "lut_abs": 0.0, "lut_rel": 0.0, "cnt": 0, "top1": 0}
        for rg in PROMPT_REGIMES
    }
    for idx, r in enumerate(pr_rows):
        check(int(r["prompt_id"]) == idx, f"Non-sequential prompt_id at {idx}")
        rg = r["regime"]
        check(rg == PROMPT_REGIMES[idx // 32], f"Unexpected regime at prompt {idx}: {rg}")
        fp32_cap, lut_cap = regime_caps[rg]
        p5_abs = finite_num(r["p5t_vs_fp64_max_abs"], f"p{idx} p5_abs")
        p5_rmse = finite_num(r["p5t_vs_fp64_rmse"], f"p{idx} p5_rmse")
        p5_rel = finite_num(r["p5t_vs_fp64_rel_rmse"], f"p{idx} p5_rel")
        u2_abs = finite_num(r["p5t_vs_u2b_max_abs"], f"p{idx} u2_abs")
        fw_abs = finite_num(r["fwht_vs_fp64_max_abs"], f"p{idx} fw_abs")
        lu_abs = finite_num(r["lut_f16_vs_f32_max_abs"], f"p{idx} lu_abs")
        lu_rmse = finite_num(r["lut_f16_vs_f32_rmse"], f"p{idx} lu_rmse")
        lu_rel = finite_num(r["lut_f16_vs_f32_rel_rmse"], f"p{idx} lu_rel")
        check(int(r["nan_count"]) == 0 and int(r["poison_count"]) == 0, f"NaN/poison on prompt {idx}")
        check(
            int(r["p5t_vs_fp64_top1"]) == 1
            and int(r["p5t_vs_u2b_top1"]) == 1
            and int(r["fwht_vs_fp64_top1"]) == 1
            and int(r["lut_f16_vs_f32_top1"]) == 1,
            f"Top-1 mismatch on prompt {idx}",
        )
        check(p5_rmse <= p5_abs <= fp32_cap, f"p5t FP64 error out of bounds on prompt {idx}: {p5_rmse}/{p5_abs}")
        check(p5_rel < 1e-6, f"p5t rel RMSE out of bounds on prompt {idx}: {p5_rel}")
        check(u2_abs <= fp32_cap and fw_abs <= fp32_cap, f"2b/FWHT error out of bounds on prompt {idx}")
        check(lu_rmse <= lu_abs <= lut_cap, f"LUT abs/rmse out of bounds on prompt {idx}: {lu_rmse}/{lu_abs}")
        check(1e-4 < lu_rel < 1e-3, f"LUT rel RMSE out of bounds on prompt {idx}: {lu_rel}")
        rs = reg_stats[rg]
        rs["cnt"] += 1
        rs["top1"] += 1
        rs["p5t_rel"] = max(rs["p5t_rel"], p5_rel)
        rs["u2b_abs"] = max(rs["u2b_abs"], u2_abs)
        rs["fw_abs"] = max(rs["fw_abs"], fw_abs)
        rs["lut_abs"] = max(rs["lut_abs"], lu_abs)
        rs["lut_rel"] = max(rs["lut_rel"], lu_rel)

    # 6. Verify Experiment 3B: 28 Poison Tests CSV
    with (data / "ternary_poison_tests.csv").open("r", newline="", encoding="utf-8") as fp:
        po_rows = list(csv.DictReader(fp))
    check(len(po_rows) == 28, f"Expected 28 poison test rows, got {len(po_rows)}")
    seen_po = set()
    for idx, r in enumerate(po_rows):
        check(int(r["test_id"]) == idx, f"Non-sequential poison test_id at {idx}")
        ka, bc_i = r["kernel_arm"], int(r["byte_code"])
        check(ka in ("packed_5t_bitslip", "packed_5t_branch") and 242 <= bc_i <= 255, f"Bad poison row {idx}")
        check((ka, bc_i) not in seen_po, f"Duplicate poison test {(ka, bc_i)}")
        seen_po.add((ka, bc_i))
        inj_row = int(r["injected_row"])
        inj_off = int(r["injected_byte_off"])
        check(
            0 <= inj_row < 2560
            and 0 <= inj_off < 512
            and inj_row == 17 + (bc_i - 242) * 13
            and inj_off == (bc_i * 37) % 512,
            f"Bad poison injection coords on {idx}: row={inj_row} off={inj_off}",
        )
        is_leg = int(r["is_legal"])
        check(is_leg == (1 if bc_i == 242 else 0), f"Bad is_legal on {idx}")
        check(int(r["poison_count"]) == (0 if is_leg else 1), f"Bad poison_count on {idx}")
        check(int(r["target_row_is_nan"]) == (0 if is_leg else 1), f"Bad target_row_is_nan on {idx}")
        check(int(r["clean_rows_finite"]) == 2559 and r["status"] == "PASS", f"Bad clean_rows/status on {idx}")

    # 7. Canonical Byte-Exact README.md Verification (catches ANY prose/table/header/whitespace edit!)
    canonical_readme = render_canonical_readme(certs, fw_map, gm_map, pr_rows, reg_stats, shannon_eff)
    readme = root / "README.md"
    if write_readme:
        readme.write_text(canonical_readme, encoding="utf-8")
        return {"status": "WROTE_README", "bytes": len(canonical_readme)}

    check(readme.exists(), "Missing README.md")
    rtxt = readme.read_text(encoding="utf-8")
    if rtxt != canonical_readme:
        a_lines = rtxt.splitlines()
        b_lines = canonical_readme.splitlines()
        for li in range(max(len(a_lines), len(b_lines))):
            la = a_lines[li] if li < len(a_lines) else "<EOF>"
            lb = b_lines[li] if li < len(b_lines) else "<EOF>"
            if la != lb:
                fail(f"README canonical mismatch at line {li + 1}:\n  got: {la!r}\n  exp: {lb!r}")
        fail("README canonical trailing-newline mismatch")

    # 8. SHA256SUMS manifest & zero unmanifested files (including zero __pycache__!)
    sums_path = root / "SHA256SUMS"
    check(sums_path.exists(), "Missing SHA256SUMS")
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    check(len(lines) == 10, f"Expected 10 SHA256SUMS entries, got {len(lines)}")
    manifest_rels = set()
    for ln in lines:
        parts = ln.split()
        check(len(parts) == 2, f"Malformed SHA256SUMS line: {ln}")
        digest, rel = parts
        target = root / rel
        check(target.exists(), f"Missing file in SHA256SUMS: {rel}")
        check(sha256_file(target) == digest, f"SHA256 mismatch for {rel}")
        manifest_rels.add(rel)

    all_paths = list(root.rglob("*"))
    for p in all_paths:
        check("__pycache__" not in p.parts and p.suffix.lower() != ".pyc", f"Forbidden cache artifact: {p.relative_to(root)}")
    actual_rels = {str(p.relative_to(root)).replace("\\", "/") for p in all_paths if p.is_file() and p.name != "SHA256SUMS"}
    check(actual_rels == manifest_rels, f"Unmanifested/extra files in study dir: {actual_rels ^ manifest_rels}")

    # 9. Repo hygiene: zero binaries (incl. Fat64 Mach-O), weight files, host paths, CRLF/CR, bare asserts, or non-Apache refs
    bad_mac = "/" + "Users"
    bad_lin = "/" + "home"
    bad_vendor = "P" + "uli"
    bin_magics = (
        b"\x7fELF",
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
        b"\xca\xfe\xba\xbf",
        b"\xbf\xba\xfe\xca",
    )
    bad_exts = {".pt", ".bin", ".safetensors", ".ckpt", ".onnx", ".mlmodel", ".so", ".dylib"}
    for p in all_paths:
        if p.is_file():
            check(p.suffix.lower() not in bad_exts, f"Forbidden binary/weight extension: {p.name}")
            raw = p.read_bytes()
            check(not raw.startswith(bin_magics), f"Binary executable detected in {p.relative_to(root)}")
            check(b"\r" not in raw, f"CR/CRLF detected in {p.relative_to(root)}")
            txt = raw.decode("utf-8", errors="ignore")
            check(
                re.search(rf"(?:{bad_mac}|{bad_lin})/[A-Za-z0-9_.-]+", txt) is None,
                f"Host path leak in {p.relative_to(root)}",
            )
            check(bad_vendor.lower() not in txt.lower(), f"Forbidden license-restricted reference in {p.relative_to(root)}")
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=str(p))
                for node in ast.walk(tree):
                    check(not isinstance(node, ast.Assert), f"Bare assert AST node in {p.relative_to(root)}")

    return {
        "status": "PASS",
        "base3_bijective_legal_illegal": [243, 13],
        "bitslip_u16_verified_0nan": 65536,
        "superblock_bpw": "143/80 (1.7875)",
        "fwht512_rows_p6_locked": f"{len(fw_rows)}/24",
        "gemv_rows_p6_smc_locked": f"{len(gm_rows)}/24",
        "min_gemv_ior_window_ms": round(min_ior_win, 2),
        "parity_prompts_passed": "128/128",
        "poison_matrix_passed": "28/28",
        "readme_canonical_sha256": hashlib.sha256(canonical_readme.encode("utf-8")).hexdigest()[:16],
    }


def run_fault_test() -> int:
    def reseal(d: Path) -> None:
        files = sorted(
            str(p.relative_to(d)).replace("\\", "/")
            for p in d.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts
        )
        out = [f"{sha256_file(d / rel)}  {rel}\n" for rel in files]
        (d / "SHA256SUMS").write_text("".join(out), encoding="utf-8")

    def mut_csv(path: Path, row_idx: int, col: str, val: str) -> None:
        with path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            flds = list(rows[0].keys())
        rows[row_idx][col] = val
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def mut_json(path: Path, fn) -> None:
        obj = json.loads(path.read_text(encoding="utf-8"))
        fn(obj)
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    def mut_readme(d: Path, old: str, new: str, count: int = 1) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        check(old in txt, f"Fault-test setup substring missing in README: {old!r}")
        p.write_text(txt.replace(old, new, count), encoding="utf-8")

    # Baseline clean proof before mutating
    base_tmp = Path(tempfile.mkdtemp(prefix="tbitslip_ft_base_"))
    try:
        base_dst = base_tmp / "study"
        shutil.copytree(ROOT, base_dst)
        rb = subprocess.run(
            [sys.executable, "-I", "-B", str(base_dst / "verify_metal_ternary_bitslip_fwht512.py")],
            capture_output=True, text=True, check=False,
        )
        check(rb.returncode == 0, f"Fault-test baseline failed before mutation: {rb.stderr.strip()}")
    finally:
        shutil.rmtree(base_tmp, ignore_errors=True)

    probes = [
        ("json_f32_dec_nan", "Non-finite field", lambda d: mut_json(d / "data/ternary_bitslip_exact_certs.json", lambda o: o["gain_lut_f16_vs_f32"][0].__setitem__("f32_dec", float("nan")))),
        ("json_f32_dec_wrong", "f32_dec mismatch", lambda d: mut_json(d / "data/ternary_bitslip_exact_certs.json", lambda o: o["gain_lut_f16_vs_f32"][0].__setitem__("f32_dec", 9.99))),
        ("json_device_tamper", "Unexpected cert device", lambda d: mut_json(d / "data/ternary_bitslip_exact_certs.json", lambda o: o.__setitem__("device", "Fake GPU"))),
        ("fwht_nan_med", "Non-finite field", lambda d: mut_csv(d / "data/fwht512_apple7_bench.csv", 1, "med_gpu_us", "nan")),
        ("fwht_low_duty", "FWHT P6/freq/duty invalid", lambda d: mut_csv(d / "data/fwht512_apple7_bench.csv", 1, "ior_gpuph_duty", "0.5000")),
        ("fwht_mhz_9999", "FWHT P6/freq/duty invalid", lambda d: mut_csv(d / "data/fwht512_apple7_bench.csv", 1, "ior_gpuph_mhz", "9999.0")),
        ("gemv_p6_zero", "GEMV P6/freq/duty invalid", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "ior_gpuph_p6_locked", "0")),
        ("gemv_mhz_9999", "GEMV P6/freq/duty invalid", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "ior_gpuph_mhz", "9999.0")),
        ("gemv_win_lt50", "IOReport window < 50 ms", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "ior_window_ms", "42.00")),
        ("gemv_smc_pmvr_zero", "Non-positive field", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "smc_pmvr_w", "0.000")),
        ("gemv_gbps_tamper", "eff_dram_gbps mismatch", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "eff_dram_gbps", "999.99")),
        ("gemv_ring_lt85", "Cold-DRAM ring invalid", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "ring_total_mib", "24.00")),
        ("gemv_lut_rmse_1e9", "GEMV LUT divergence out of bounds", lambda d: mut_csv(d / "data/ternary_gemv_shapes_apple7.csv", 4, "lut_f16_vs_f32_rmse", "1.0000e+09")),
        ("parity_nan_prompt99", "NaN/poison on prompt 99", lambda d: mut_csv(d / "data/ternary_128prompt_parity.csv", 99, "nan_count", "1")),
        ("parity_top1_prompt64", "Top-1 mismatch on prompt 64", lambda d: mut_csv(d / "data/ternary_128prompt_parity.csv", 64, "p5t_vs_fp64_top1", "0")),
        ("parity_p5_abs_1e9", "p5t FP64 error out of bounds", lambda d: mut_csv(d / "data/ternary_128prompt_parity.csv", 10, "p5t_vs_fp64_max_abs", "1.0000e+09")),
        ("parity_p5_rmse_1e9", "p5t FP64 error out of bounds", lambda d: mut_csv(d / "data/ternary_128prompt_parity.csv", 10, "p5t_vs_fp64_rmse", "1.0000e+09")),
        ("parity_lut_rmse_1e9", "LUT abs/rmse out of bounds", lambda d: mut_csv(d / "data/ternary_128prompt_parity.csv", 10, "lut_f16_vs_f32_rmse", "1.0000e+09")),
        ("poison_missed_250", "Bad poison_count on 8", lambda d: mut_csv(d / "data/ternary_poison_tests.csv", 8, "poison_count", "0")),
        ("poison_row_999999", "Bad poison injection coords", lambda d: mut_csv(d / "data/ternary_poison_tests.csv", 8, "injected_row", "999999")),
        ("poison_off_neg5", "Bad poison injection coords", lambda d: mut_csv(d / "data/ternary_poison_tests.csv", 8, "injected_byte_off", "-5")),
        ("readme_bpw_diff_tamper", "README canonical mismatch", lambda d: mut_readme(d, "+22.4%", "+92.4%")),
        ("readme_128_tamper", "README canonical mismatch", lambda d: mut_readme(d, "128/128", "64/128")),
        ("readme_143b_tamper", "README canonical mismatch", lambda d: mut_readme(d, "143 B", "123 B")),
        ("readme_48mib_tamper", "README canonical mismatch", lambda d: mut_readme(d, "48 MiB", "8 MiB")),
        ("readme_swapped_headers", "README canonical mismatch", lambda d: mut_readme(d, "| IOR GPU (mJ) | SMC Rail (mJ) |", "| SMC Rail (mJ) | IOR GPU (mJ) |")),
        ("readme_added_fake_claim", "README canonical mismatch", lambda d: (d / "README.md").write_text((d / "README.md").read_text(encoding="utf-8") + "\n99.9x faster everywhere.\n", encoding="utf-8")),
        ("readme_extra_table_row", "README canonical mismatch", lambda d: mut_readme(d, "| `compute_64it` |", "| `fake_regime` | 1 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00x | 1.00x | 1.0 | 1.00e-07 |\n| `compute_64it` |")),
        ("manifested_macho_64", "Binary executable detected", lambda d: (d / "r4.sh").write_bytes(b"\xcf\xfa\xed\xfehello\n")),
        ("manifested_macho_fat64", "Binary executable detected", lambda d: (d / "r4.sh").write_bytes(b"\xca\xfe\xba\xbfhello\n")),
        ("pycache_binary", "Forbidden cache artifact", lambda d: ((d / "__pycache__").mkdir(), (d / "__pycache__/evil.bin").write_bytes(b"\xcf\xfa\xed\xfe"))),
        ("host_path_no_trailing_slash", "Host path leak", lambda d: (d / "Makefile").write_text((d / "Makefile").read_text(encoding="utf-8") + "\n# /" + "home/alice\n", encoding="utf-8")),
    ]

    caught = 0
    for name, expected_err, mut_fn in probes:
        tmp = Path(tempfile.mkdtemp(prefix="tbitslip_ft_"))
        try:
            dst = tmp / "study"
            shutil.copytree(ROOT, dst)
            mut_fn(dst)
            reseal(dst)
            r = subprocess.run(
                [sys.executable, "-I", "-B", str(dst / "verify_metal_ternary_bitslip_fwht512.py")],
                capture_output=True, text=True, check=False,
            )
            if r.returncode != 0 and expected_err in r.stderr:
                caught += 1
            else:
                fail(
                    f"Fault probe '{name}' failed unexpectedly "
                    f"(rc={r.returncode}, expected={expected_err!r}, stderr={r.stderr.strip()!r})"
                )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"FAULT-TEST PASS: {caught}/{len(probes)} semantic corruptions caught (baseline verified clean).")
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--fault-test":
        return run_fault_test()
    if len(sys.argv) == 2 and sys.argv[1] == "--write-readme":
        res = verify_dir(ROOT, write_readme=True)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if len(sys.argv) != 1:
        fail(f"Unexpected arguments: {sys.argv[1:]}")
    summary = verify_dir(ROOT)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
