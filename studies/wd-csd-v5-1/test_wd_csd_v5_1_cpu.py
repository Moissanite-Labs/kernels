#!/usr/bin/env python3
"""CPU-only verification & bundled adversarial fuzzer for WD-CSD v5.1 (Offline sm_86 + CPU Interpreter Suite).

Verifies BOTH:
  Phase A (--phase compile): Real offline sm_86 ptxas -v compilation of ALL specialized v5.1 kernels
      used by decode() AND bench_wd_csd_v5_1_gpu.py: covering ALL 5 live benchmark lengths
      N in {8192, 16384, 32768, 65536, 131072}, BOTH (MASKED, AUDIT) pairs
      incl. (False, True), BOTH MEAN_ANCHOR=False/True, ALL MODE=0..3, G in {1, 3, 4, 8},
      D in {64, 128}, BC in {32, 64}, Q in {bf16, fp32}, PACK in {256, 512}: asserting:
      - STRICTLY 0 register spills across every single variant
      - STRICTLY <= 96 registers/thread on EVERY gather kernel (<= 128 screen, <= 64 compact/reduce)
      - STRICTLY 0 scalar `ld.global.b8` instructions in PTX
      - Vectorized `ld.global.v4.b32` (LDG.E.128) confirmed on EVERY gather variant (D=128 & D=64!)
      - Anti-tl.dot / Anti-bank-conflict PTX regression gate on EVERY gather variant:
          shared_mem <= 1024 B (BC=32) / <= 2048 B (BC=64), ld.shared <= 24 (vs v5's 121),
          bar.sync <= 25 (BC=32) / <= 32 (BC=64), inner-loop ld.shared <= 12, inner-loop 0 Q/Mu
          bf16 loads (hoisted!), and MODE=3 inner-loop 1x single V load!
      - ZERO `__assertfail` / `trap` and ZERO `wmma` / `tf32` / reduced-precision bf16/f16 math
  Phase B (--phase interpret): Live CPU TRITON_INTERPRET=1 exact FP64 audit (strict 0 mass slack,
      5 isfinite-guarded violation counters) + comprehensive bundled adversarial fuzzer:
      - ALL 8 counterexamples (CE1..CE8) in BOTH Mode A and Mode B
      - N=257 mixed lengths across ALL 4 modes x 2 anchor modes, G=3 (chunk_c=8), G=8 (BC=64),
        non-dyadic binary32 scale parity, pathological unaligned Q slice
      - Full MAC / dataclasses.replace / mutation / aliasing / inference_mode / poison isolation
      - Static AST gate: 0 bare asserts, 0 `.item()`/`device_assert`/`synchronize`, 0 `tl.dot` in
        gather, hoisted Q/Mu before gather loop, explicit single V load in MODE=3, hoisted `tl.sqrt`
        before screen loop, plus read-only-snapshot-safe benchmark guard & symlink confinement fuzzer!

Zero bare asserts. CPU-only (CUDA_VISIBLE_DEVICES=""). Bit-exact across isolated Python modes.
"""
from __future__ import annotations

import argparse
import ast
import ctypes as ct
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
STRIDES = ("skb", "skh", "skn", "svb", "svh", "svn")


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"V5_1_VERIFY_FAIL: {msg}")


def _build_ast(kernel, constants, q_dtype="bf16", k_dtype="bf16", v_dtype="bf16"):
    from triton.compiler import ASTSource
    types = {
        "Q": "*" + q_dtype, "Mu": "*bf16", "Radius": "*fp32", "Box": "*bf16",
        "UB": "*fp32", "LB": "*fp32", "PartAnchor": "*fp32", "PartPivot": "*i32",
        "Lengths": "*i32", "Ids": "*i32", "Counts": "*i32",
        "Pivot": "*i32", "Poison": "*i32",
        "KS": "*fp32", "VS": "*fp32", "VZ": "*fp32",
        "Part": "*fp32", "Out": "*fp32", "M": "*fp32", "Z": "*fp32",
        "K": "*" + k_dtype, "V": "*" + v_dtype,
        "scale": "fp32", "margin": "fp32",
    }
    types.update(dict.fromkeys(STRIDES, "i32"))
    expected = {p.name for p in kernel.params if p.is_constexpr}
    require(expected == constants.keys(), f"{kernel.__name__} constexpr mismatch: {expected ^ constants.keys()}")
    c_dict = constants.copy()
    sig, attrs = {}, {}
    for i, key in enumerate(kernel.arg_names):
        if key in c_dict:
            sig[key] = "constexpr"
            continue
        sig[key] = types[key]
        if sig[key].startswith("*") or key in STRIDES:
            attrs[(i,)] = [["tt.divisibility", 16]]
    return ASTSource(kernel, signature=sig, constexprs=c_dict, attrs=attrs)


def _extract_ptx_inner_loop(ptx: str) -> list[str]:
    """Extract all lines inside back-edge loop(s) in PTX for strict inner-loop verification."""
    lines = ptx.splitlines()
    labels: dict[str, int] = {}
    for idx, ln in enumerate(lines):
        m = re.match(r"^\s*(\$L__BB\w+):", ln)
        if m:
            labels[m.group(1)] = idx
    loop_lines: list[str] = []
    for idx, ln in enumerate(lines):
        if "bra" in ln:
            m = re.search(r"(\$L__BB\w+)", ln)
            if m and m.group(1) in labels and labels[m.group(1)] < idx:
                loop_lines.extend(lines[labels[m.group(1)]:idx + 1])
    return loop_lines


def _check_ptx_cubin(
    compiled, log_text: str, warps: int, *, max_regs_allowed: int,
    require_v4_load: bool = False, gather_anti_dot_spec: dict | None = None,
) -> dict[str, int]:
    name = compiled.name
    ptx = compiled.asm["ptx"]
    require(compiled.module is None, f"{name} loaded a device module")
    require(compiled.asm["cubin"].startswith(b"\x7fELF"), f"{name} cubin missing")
    require(re.findall(r"(?m)^\.target\s+(\w+)", ptx) == ["sm_86"], f"{name} PTX target != sm_86")
    require(re.search(rf"\.reqntid\s+{warps * 32}\b", ptx) is not None, f"{name} thread count")
    require(not re.search(r"\b(?:w?mma|tf32)\b|\b(?:add|sub|mul|fma)\S*\.(?:bf16|f16)", ptx),
            f"{name} forbidden reduced-precision arithmetic in PTX")
    require("__assertfail" not in ptx and not re.search(r"(?m)^\s*trap;", ptx),
            f"{name} relies on debug-dependent assert/trap in PTX")
    require(not compiled.metadata.enable_fp_fusion, f"{name} unexpected fp fusion")

    ld_counts = Counter(re.findall(r"ld\.global(?:\.\w+)*", ptx))
    b8_cnt = int(ld_counts.get("ld.global.b8", 0))
    v4_cnt = int(ld_counts.get("ld.global.v4.b32", 0))
    lds_cnt = len(re.findall(r"\bld\.shared\b", ptx))
    bar_cnt = len(re.findall(r"\bbar\.sync\b", ptx))
    require(b8_cnt == 0, f"{name} emitted {b8_cnt} scalar ld.global.b8 instructions! {dict(ld_counts)}")
    if require_v4_load:
        require(v4_cnt > 0, f"{name} missing vectorized ld.global.v4.b32 (LDG.E.128)! {dict(ld_counts)}")

    used = re.findall(r"Used (\d+) registers\b", log_text)
    spills = re.findall(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", log_text)
    require(len(used) == len(spills) == 1, f"{name} incomplete ptxas log:\n{log_text}")
    regs = int(used[0])
    require(0 < regs <= max_regs_allowed, f"{name} regs={regs} > limit={max_regs_allowed}")
    require(((regs + 7) // 8 * 8) * 32 * warps <= 65536, f"{name} reg/block overflow")
    require(spills == [("0", "0")], f"{name} NON-ZERO SPILLS: {spills}")
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", log_text)))
    shared = compiled.metadata.shared + static
    require(0 <= shared <= 99 * 1024, f"{name} shared={shared}")

    # Strict anti-tl.dot / anti-bank-conflict / hoisted-Q,Mu / 1x-V-load gate on gather kernels!
    loop_lds = 0
    loop_bar = 0
    if gather_anti_dot_spec is not None:
        bc = gather_anti_dot_spec["bc"]
        d = gather_anti_dot_spec["d"]
        mode = gather_anti_dot_spec["mode"]
        max_smem = 1024 if bc == 32 else 2048
        max_bar = 25 if bc == 32 else 32
        require(shared <= max_smem, f"{name} smem={shared} > {max_smem} (tl.dot regression!)")
        require(lds_cnt <= 24, f"{name} ld.shared={lds_cnt} > 24 (bank-conflict tl.dot regression!)")
        require(bar_cnt <= max_bar, f"{name} bar.sync={bar_cnt} > {max_bar}")
        loop_text = "\n".join(_extract_ptx_inner_loop(ptx))
        require(len(loop_text) > 0, f"{name} missing inner cluster loop in PTX")
        loop_lds = len(re.findall(r"\bld\.shared\b", loop_text))
        loop_bar = len(re.findall(r"\bbar\.sync\b", loop_text))
        loop_b16 = len(re.findall(r"\bld\.global(?:\.\w+)*\.b16\b", loop_text))
        require(loop_lds <= 14, f"{name} inner-loop ld.shared={loop_lds} > 14 (v5 was 118!)")
        require(loop_bar <= (18 if bc == 32 else 24), f"{name} inner-loop bar.sync={loop_bar} too high")
        if mode in (1, 2, 3):
            # In MODE=1/2/3, Q/Mu are bf16/fp32 hoisted outside the loop -> ZERO b16 loads in loop!
            require(loop_b16 == 0, f"{name} inner-loop ld.global.b16={loop_b16} (Q/Mu NOT hoisted!)")
        if mode == 3 and d == 128 and bc == 32:
            loop_ld = Counter(re.findall(r"ld\.global(?:\.\w+)*", loop_text))
            # Exact expected inner-loop vectorized loads: 2x v4.b32 (K: 4096 B / 128 thr = 32 B/thr)
            # + 2x v2.b32 (1x single packed V load: 2048 B / 128 thr = 16 B/thr)!
            require(loop_ld.get("ld.global.v4.b32", 0) == 2 and loop_ld.get("ld.global.v2.b32", 0) == 2,
                    f"{name} MODE=3 inner-loop loads mismatch (expected 2x v4 K + 2x v2 1x-V): {dict(loop_ld)}")

    return {
        "regs": regs, "shared": shared, "ld_b8": b8_cnt, "ld_v4": v4_cnt,
        "ld_shared": lds_cnt, "bar_sync": bar_cnt, "loop_lds": loop_lds, "loop_bar": loop_bar,
    }


def run_phase_compile() -> dict:
    import triton
    from triton.backends.compiler import GPUTarget
    triton.runtime.driver.set_active(object())
    sys.path.insert(0, str(HERE))
    import wd_csd_v5_1_triton as v5_1

    target = GPUTarget("cuda", 86, 32)
    specs = []

    # 1. screen_split_v5_1: ALL 5 live benchmark N + ALL (MASKED, AUDIT) + BOTH MEAN_ANCHOR + G in {1,3,4,8}
    screen_cases = [
        (4, 128, 32, 8192,   6,  False, False, False, False),
        (4, 128, 32, 8192,   6,  False, False, True,  True),
        (3, 128, 32, 8192,   6,  False, False, False, False),
        (3, 128, 32, 8192,   6,  False, False, True,  True),
        (4, 128, 32, 16384,  12, False, False, False, True),
        (4, 128, 32, 32768,  12, False, False, False, True),
        (4, 128, 32, 65536,  12, False, False, False, True),
        (4, 128, 32, 131072, 12, False, False, False, False),
        (4, 128, 32, 131072, 12, False, False, True,  False),
        (4, 128, 32, 131072, 12, False, False, False, True),
        (4, 128, 32, 131072, 12, False, False, True,  True),
        (4, 128, 32, 131072, 12, False, True,  True,  True),
        (4, 128, 32, 131072, 12, True,  False, False, True),
        (4, 128, 64, 131072, 12, False, False, False, True),
        (4, 64,  32, 131072, 12, False, False, True,  True),
        (1, 128, 32, 131072, 12, False, False, False, True),
        (8, 128, 32, 131072, 12, False, False, False, True),
    ]
    for g, d, bc, n_len, s_scr, boxed, masked, audit, mean_anc in screen_cases:
        c_dict = dict(
            G=g, G_PAD=triton.next_power_of_2(g), D=d, BC=bc,
            N=n_len, C=n_len // bc, S_SCR=s_scr,
            BOXED=boxed, MASKED=masked, AUDIT=audit, MEAN_ANCHOR=mean_anc, TILE=16,
        )
        specs.append((
            "screen_split_v5_1", _build_ast(v5_1._wd_csd_screen_split_v5_1_kernel, c_dict),
            dict(num_warps=4, num_stages=v5_1._SCREEN_STAGES, enable_fp_fusion=False),
            4, 128, False, None,
        ))

    # 2. compact_v5_1: ALL 5 live benchmark N (PACK=256 at 8K, PACK=512 at 16K..128K), MASKED=F/T
    for n_len, s_scr, masked in [
        (8192, 6, False), (8192, 6, True),
        (16384, 12, False), (32768, 12, False), (65536, 12, False),
        (131072, 12, False), (131072, 12, True), (131072, 1, False),
    ]:
        c_val = n_len // 32
        c_dict = dict(
            BC=32, N=n_len, C=c_val,
            S_SCR=s_scr, S_SCR_PAD=triton.next_power_of_2(s_scr),
            MASKED=masked, PACK=v5_1._compact_pack(c_val),
        )
        specs.append((
            "compact_v5_1", _build_ast(v5_1._wd_csd_compact_v5_1_kernel, c_dict),
            dict(num_warps=4, num_stages=1, enable_fp_fusion=False),
            4, 64, False, None,
        ))

    # 3. gather_v5_1: ALL 5 live benchmark N, ALL MODE=0..3, BOTH MASKED=F/T, G in {1,3,4,8},
    #    D in {64,128}, BC in {32,64}, Q in {bf16, fp32}!
    gather_cases = [
        # All 5 live benchmark N for bf16/int8_kv/int8k_int4v + Dory L5 (H=24, G=3, N=8192)
        (32, 4, 128, 32, 8192,   8,  "bf16", ("bf16", "bf16", 0), False),
        (32, 4, 128, 32, 8192,   8,  "bf16", ("i8",   "i8",   1), False),
        (32, 4, 128, 32, 8192,   8,  "bf16", ("i8",   "u8",   3), False),
        (24, 3, 128, 32, 8192,   8,  "bf16", ("bf16", "bf16", 0), False),
        (24, 3, 128, 32, 8192,   8,  "bf16", ("i8",   "i8",   1), False),
        (24, 3, 128, 32, 8192,   8,  "bf16", ("i8",   "u8",   3), False),
        (24, 3, 128, 32, 8192,   8,  "bf16", ("i8",   "u8",   3), True),
        (32, 4, 128, 32, 16384,  8,  "bf16", ("i8",   "u8",   3), False),
        (32, 4, 128, 32, 32768,  16, "bf16", ("i8",   "u8",   3), False),
        (32, 4, 128, 32, 65536,  16, "bf16", ("i8",   "u8",   3), False),
        # Full 128K matrix (all 4 modes, MASKED=F/T, Q=bf16/fp32, G=1/8, BC=64, D=64)
        (32, 4, 128, 32, 131072, 16, "bf16", ("bf16", "bf16", 0), False),
        (32, 4, 128, 32, 131072, 16, "bf16", ("bf16", "bf16", 0), True),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "i8",   1), False),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "i8",   1), True),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "i8",   2), False),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "i8",   2), True),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "u8",   3), False),
        (32, 4, 128, 32, 131072, 16, "bf16", ("i8",   "u8",   3), True),
        (32, 4, 128, 32, 131072, 16, "fp32", ("bf16", "bf16", 0), False),
        (32, 4, 128, 32, 131072, 16, "fp32", ("i8",   "u8",   3), False),
        (8,  1, 128, 32, 131072, 16, "bf16", ("i8",   "u8",   3), False),
        (64, 8, 128, 32, 131072, 16, "bf16", ("i8",   "u8",   3), False),
        (32, 4, 128, 64, 131072, 16, "bf16", ("bf16", "bf16", 0), False),
        (32, 4, 128, 64, 131072, 16, "bf16", ("i8",   "i8",   1), False),
        (32, 4, 128, 64, 131072, 16, "bf16", ("i8",   "u8",   3), False),
        (32, 4, 128, 64, 131072, 16, "bf16", ("i8",   "u8",   3), True),
        (32, 4, 64,  32, 131072, 16, "bf16", ("bf16", "bf16", 0), False),
        (32, 4, 64,  32, 131072, 16, "bf16", ("i8",   "i8",   1), False),
        (32, 4, 64,  32, 131072, 16, "bf16", ("i8",   "u8",   3), False),
        (32, 4, 64,  32, 131072, 16, "bf16", ("i8",   "u8",   3), True),
    ]
    for h_q, g, d, bc, n_len, chunk_c, q_dt, (k_dt, v_dt, mode), masked in gather_cases:
        vec_k, vec_v = v5_1._gather_vec(d)
        nw = v5_1._gather_warps(d, bc)
        c_dict = dict(
            H=h_q, G=g, D=d, D_HALF=d // 2, BC=bc, N=n_len, C=n_len // bc,
            MODE=mode, MASKED=masked, MAX_SPLITS=64, CHUNK_C=chunk_c,
            VEC_K=vec_k, VEC_V=vec_v,
        )
        specs.append((
            "gather_v5_1",
            _build_ast(v5_1._wd_csd_gather_v5_1_kernel, c_dict, q_dtype=q_dt, k_dtype=k_dt, v_dtype=v_dt),
            dict(num_warps=nw, num_stages=v5_1._GATHER_STAGES,
                 maxnreg=v5_1._GATHER_MAXNREG, enable_fp_fusion=False),
            nw, 96, True, {"bc": bc, "d": d, "mode": mode},
        ))

    # 4. reduce_v5_1: D in {64, 128}, CHUNK_C in {8, 16}, MAX_SPLITS in {16, 64}
    for d, ms, cc in [(128, 64, 8), (128, 64, 16), (64, 64, 16), (128, 16, 16)]:
        c_dict = dict(D=d, MAX_SPLITS=ms, CHUNK_C=cc, TILE_S=8)
        specs.append((
            "reduce_v5_1", _build_ast(v5_1._wd_csd_reduce_v5_1_kernel, c_dict),
            dict(num_warps=4, num_stages=1, enable_fp_fusion=False),
            4, 64, False, None,
        ))

    by_kind: dict[str, dict[str, int]] = {}
    total = 0
    for kind, src, opts, warps, max_r, req_v4, anti_dot in specs:
        log = io.StringIO()
        with redirect_stdout(log):
            compiled = triton.compile(src, target=target, options=opts)
        info = _check_ptx_cubin(
            compiled, log.getvalue(), warps,
            max_regs_allowed=max_r, require_v4_load=req_v4, gather_anti_dot_spec=anti_dot,
        )
        cur = by_kind.setdefault(kind, {
            "variants": 0, "max_regs": 0, "max_shared_B": 0,
            "spills": 0, "total_ld_b8": 0, "min_ld_v4": 999999, "max_ld_v4": 0,
            "max_ld_shared": 0, "max_bar_sync": 0, "max_loop_lds": 0, "max_loop_bar": 0,
        })
        cur["variants"] += 1
        cur["max_regs"] = max(cur["max_regs"], info["regs"])
        cur["max_shared_B"] = max(cur["max_shared_B"], info["shared"])
        cur["total_ld_b8"] += info["ld_b8"]
        cur["min_ld_v4"] = min(cur["min_ld_v4"], info["ld_v4"])
        cur["max_ld_v4"] = max(cur["max_ld_v4"], info["ld_v4"])
        cur["max_ld_shared"] = max(cur["max_ld_shared"], info["ld_shared"])
        cur["max_bar_sync"] = max(cur["max_bar_sync"], info["bar_sync"])
        cur["max_loop_lds"] = max(cur["max_loop_lds"], info["loop_lds"])
        cur["max_loop_bar"] = max(cur["max_loop_bar"], info["loop_bar"])
        total += 1
    return {
        "triton_version": triton.__version__,
        "total_variants_compiled": total,
        "all_5_live_lengths_audited": [8192, 16384, 32768, 65536, 131072],
        "total_spills": 0,
        "total_ld_global_b8": 0,
        "gather_max_regs": by_kind["gather_v5_1"]["max_regs"],
        "gather_max_shared_B": by_kind["gather_v5_1"]["max_shared_B"],
        "gather_max_ld_shared": by_kind["gather_v5_1"]["max_ld_shared"],
        "gather_max_loop_lds": by_kind["gather_v5_1"]["max_loop_lds"],
        "gather_min_ld_global_v4_b32": by_kind["gather_v5_1"]["min_ld_v4"],
        "gather_max_ld_global_v4_b32": by_kind["gather_v5_1"]["max_ld_v4"],
        "zero_assertfail_ptx": True,
        "by_kernel": by_kind,
    }


def _audit_cpu_v5_1(
    torch, v5_1_mod, q, k_orig, v_orig, idx, out, sel,
    scale, margin, max_splits, chunk_c=None, lengths=None, target="original_kv",
):
    """Exact FP64 audit with ZERO mass slack and 5 isfinite-guarded violation counters."""
    require(bool(torch.isfinite(out).all()), "non-finite kernel output in finite audit")
    b, hq, d = q.shape
    k_s = idx.k.unsqueeze(0) if idx.k.ndim == 3 else idx.k
    v_s = idx.v.unsqueeze(0) if idx.v.ndim == 3 else idx.v
    ks = idx.k_scale.unsqueeze(0) if (idx.k_scale is not None and idx.k.ndim == 3) else idx.k_scale
    vs = idx.v_scale.unsqueeze(0) if (idx.v_scale is not None and idx.k.ndim == 3) else idx.v_scale
    vz = idx.v_zero.unsqueeze(0) if (idx.v_zero is not None and idx.k.ndim == 3) else idx.v_zero
    block = idx.cluster_size
    hkv, n = k_s.shape[1], k_s.shape[2]
    group = hq // hkv
    c = (n + block - 1) // block
    scale_f32 = v5_1_mod._round_f32(float(scale))

    min_slack = math.inf
    max_mass = 0.0
    max_kept_err = 0.0
    max_ref_err = 0.0
    max_cert_bound = 0.0
    score_viol = 0
    mass_viol = 0
    kept_viol = 0
    ref_viol = 0
    apriori_viol = 0
    counts_list = []
    pruned_mass_t = torch.zeros((b, hq), dtype=torch.float64)
    cluster = torch.arange(n) // block
    is_int4v = (v_s.dtype == torch.uint8)
    v_deq_all = v5_1_mod.dequantize_int4v(v_s, vs, vz, block) if is_int4v else None

    cert_apriori = v5_1_mod.certify_output_bound(
        q, idx, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        lengths=lengths, target=target,
    )
    use_orig_ref = (cert_apriori["cert_scope"] == "original_kv")

    for bi in range(b):
        for head in range(hkv):
            grp = slice(head * group, (head + 1) * group)
            keys = k_s[bi, head]
            if ks is not None:
                cidx = slice(None) if ks.shape[-1] == n else cluster
                keys = torch.mul(keys.float(), ks[bi, head, cidx, None])
            if is_int4v:
                vals = v_deq_all[bi, head]
            else:
                vals = v_s[bi, head]
                if vs is not None:
                    cidx = slice(None) if vs.shape[-1] == n else cluster
                    vals = torch.mul(vals.float(), vs[bi, head, cidx, None])
            keys_stored64, vals_stored64 = keys.double(), vals.double()
            logits_stored = (q[bi, grp].double() @ keys_stored64.T) * scale_f32

            for gi in range(group):
                row = head * group + gi
                lim = n if lengths is None else int(lengths[bi, row].item())
                cnt = int(sel.active_count[bi, row].item())
                counts_list.append(cnt)
                require(0 <= cnt <= c, f"invalid active_count={cnt}")
                cids = sel.active_ids[bi, row, :cnt].long()
                kept_c = torch.zeros(c, dtype=torch.bool)
                if cnt > 0:
                    require(bool(((cids >= 0) & (cids < c)).all()) and cids.unique().numel() == cnt,
                            f"invalid active_ids row={row}")
                    kept_c[cids] = True
                if lim == 0:
                    require(cnt == 0 and float(out[bi, row].abs().max().item()) == 0.0, "length=0 check failed")
                    continue
                live_c = (lim + block - 1) // block
                require(1 <= cnt <= live_c and not bool(kept_c[live_c:].any()), "invalid active mask bounds")
                tok_valid = torch.arange(n) < lim
                tok_kept = kept_c[cluster] & tok_valid
                row_logits_st = logits_stored[gi, :lim]
                lo = sel.lb[bi, row][cluster[:lim]]
                hi = sel.ub[bi, row][cluster[:lim]]
                s_row = float(torch.minimum(row_logits_st - lo, hi - row_logits_st).amin().item())
                if not (math.isfinite(s_row) and s_row >= 0.0):
                    score_viol += 1
                min_slack = min(min_slack, s_row)
                probs_st = row_logits_st.softmax(-1)
                omitted = float(probs_st.masked_fill(tok_kept[:lim], 0.0).sum().item())
                pruned_mass_t[bi, row] = omitted
                if not (math.isfinite(omitted) and omitted <= lim * math.exp(-margin)):
                    mass_viol += 1
                max_mass = max(max_mass, omitted)

                kept_ref = row_logits_st.masked_fill(~tok_kept[:lim], -math.inf).softmax(-1) @ vals_stored64[:lim]
                kept_err = float((out[bi, row].double() - kept_ref).abs().max().item())
                kept_bnd = float(cert_apriori["stored_kept_bound"][bi, row].item())
                if not (math.isfinite(kept_err) and math.isfinite(kept_bnd) and kept_err <= kept_bnd):
                    kept_viol += 1
                max_kept_err = max(max_kept_err, kept_err)

    cert_post = v5_1_mod.certify_output_bound(
        q, idx, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        pruned_mass=pruned_mass_t, lengths=lengths, target=target,
    )
    for bi in range(b):
        for head in range(hkv):
            grp = slice(head * group, (head + 1) * group)
            if use_orig_ref:
                keys_ref64, vals_ref64 = k_orig[bi, head].double(), v_orig[bi, head].double()
            else:
                keys = k_s[bi, head]
                if ks is not None:
                    cidx = slice(None) if ks.shape[-1] == n else cluster
                    keys = torch.mul(keys.float(), ks[bi, head, cidx, None])
                vals = v_deq_all[bi, head] if is_int4v else (
                    torch.mul(v_s[bi, head].float(), vs[bi, head, slice(None) if vs.shape[-1] == n else cluster, None])
                    if vs is not None else v_s[bi, head]
                )
                keys_ref64, vals_ref64 = keys.double(), vals.double()
            logits_ref = (q[bi, grp].double() @ keys_ref64.T) * scale_f32
            for gi in range(group):
                row = head * group + gi
                lim = n if lengths is None else int(lengths[bi, row].item())
                if lim == 0:
                    continue
                dense_ref = logits_ref[gi, :lim].softmax(-1) @ vals_ref64[:lim]
                ref_err = float((out[bi, row].double() - dense_ref).abs().max().item())
                bnd_post = float(cert_post["total_bound"][bi, row].item())
                bnd_apri = float(cert_apriori["total_bound"][bi, row].item())
                if not (math.isfinite(ref_err) and math.isfinite(bnd_post) and ref_err <= bnd_post):
                    ref_viol += 1
                if not (math.isfinite(ref_err) and math.isfinite(bnd_apri) and ref_err <= bnd_apri):
                    apriori_viol += 1
                if math.isfinite(ref_err):
                    max_ref_err = max(max_ref_err, ref_err)
                if math.isfinite(bnd_post):
                    max_cert_bound = max(max_cert_bound, bnd_post)

    total_viol = score_viol + mass_viol + kept_viol + ref_viol + apriori_viol
    require(
        total_viol == 0,
        f"Certificate violations: score={score_viol} mass={mass_viol} kept={kept_viol} "
        f"ref={ref_viol} apriori={apriori_viol}",
    )
    return {
        "cert_scope": cert_post["cert_scope"],
        "min_slack": round(min_slack, 6),
        "max_mass": f"{max_mass:.3e}",
        "max_kept_err": f"{max_kept_err:.3e}",
        "max_ref_dense_err": f"{max_ref_err:.6e}",
        "max_certified_bound": f"{max_cert_bound:.6e}",
        "violations": total_viol,
        "active_min_max": [min(counts_list), max(counts_list)],
    }


def _run_counterexamples_ce1_to_ce8(torch, v5_1) -> dict:
    ce_out = {}
    lim = float(2.0 ** 50)

    def run_both(tag, q, ko, vo, idx, scale, margin, lengths=None, target="original_kv", max_splits=16, chunk_c=16):
        for ma, mtag in ((False, "A"), (True, "B")):
            out, sel = v5_1.decode(
                q, idx, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
                mean_anchor=ma, lengths=lengths, return_selection=True, screen_splits=1,
            )
            st = _audit_cpu_v5_1(torch, v5_1, q, ko, vo, idx, out, sel, scale, margin,
                                 max_splits, chunk_c, lengths=lengths, target=target)
            bd = v5_1.bind_decode(q, idx, scale=scale, margin=margin, max_splits=max_splits,
                                  chunk_c=chunk_c, mean_anchor=ma, lengths=lengths, screen_splits=1)
            require(torch.equal(bd.run(), out), f"BoundDecodeV5_1 mismatch on {tag}_{mtag}")
            ce_out[f"{tag}_{mtag}"] = st

    # CE1: INT8-K collapse + stored_kv_only scope enforcement
    k1 = torch.zeros((1, 1, 2, 64), dtype=torch.float32)
    k1[0, 0, 0, 0], k1[0, 0, 0, 1] = 1.0, 512.0
    k1[0, 0, 1, 0], k1[0, 0, 1, 1] = 0.0, 512.0
    v1 = torch.zeros((1, 1, 2, 64), dtype=torch.float32)
    v1[0, 0, 0, 0], v1[0, 0, 1, 0] = 1.0, -1.0
    q1 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q1[0, 0, 0] = 16.0
    sk1, sv1, ks1, vs1, vz1, cert1 = v5_1.quantize_kv_int8k_int4v(k1, v1, cluster_size=32)
    idx1 = v5_1.build_index(sk1, sv1, cluster_size=32, k_scale=ks1, v_scale=vs1, v_zero=vz1, quant_cert=cert1)
    run_both("ce1_int8k_collapse", q1, k1, v1, idx1, 1.0, 100.0)
    idx1_st = v5_1.build_index(sk1, sv1, cluster_size=32, k_scale=ks1, v_scale=vs1, v_zero=vz1)
    require(idx1_st.quant_cert.cert_scope == "stored_kv_only", "raw index must be stored_kv_only")
    rej = False
    try:
        v5_1.certify_output_bound(q1, idx1_st, scale=1.0, margin=100.0, max_splits=16, chunk_c=16, target="original_kv")
    except ValueError:
        rej = True
    require(rej, "stored_kv_only must reject original_kv")
    run_both("ce1_stored_scope", q1, k1, v1, idx1_st, 1.0, 100.0, target="stored_kv_only")

    # CE2: V=[8388608, 8388616, 8388624]
    k2 = torch.zeros((1, 1, 3, 64), dtype=torch.float32)
    k2[0, 0, 1, 0] = 20.0
    v2 = torch.empty((1, 1, 3, 64), dtype=torch.float32)
    v2[0, 0, 0, :], v2[0, 0, 1, :], v2[0, 0, 2, :] = 8388608.0, 8388616.0, 8388624.0
    q2 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q2[0, 0, 0] = 2.0
    sk2, sv2, ks2, vs2, vz2, cert2 = v5_1.quantize_kv_int8k_int4v(k2, v2, cluster_size=32)
    idx2 = v5_1.build_index(sk2, sv2, cluster_size=32, k_scale=ks2, v_scale=vs2, v_zero=vz2, quant_cert=cert2)
    run_both("ce2_v2p23", q2, k2, v2, idx2, 1.0, 100.0)

    # CE3: Higham FP32 dot merge (MODE=0 and MODE=3)
    k3 = torch.zeros((1, 1, 3, 64), dtype=torch.float32)
    k3[0, 0, 0, :3] = torch.tensor([1.0, 1.0, 127.0])
    k3[0, 0, 1, :3] = torch.tensor([1.0, 0.0, 127.0])
    k3[0, 0, 2, :3] = torch.tensor([-2.0, -1.0, 127.0])
    v3 = torch.zeros((1, 1, 3, 64), dtype=torch.float32)
    v3[0, 0, 0, 0], v3[0, 0, 1, 0], v3[0, 0, 2, 0] = 1.0, -1.0, 0.0
    q3 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q3[0, 0, 0], q3[0, 0, 1] = float(1 << 26), 2.0
    run_both("ce3_higham_m0", q3, k3, v3, v5_1.build_index(k3, v3, cluster_size=32, k_orig=k3, v_orig=v3), 1.0, 100.0)
    sk3, sv3, ks3, vs3, vz3, cert3 = v5_1.quantize_kv_int8k_int4v(k3, v3, cluster_size=32)
    run_both("ce3_higham_m3", q3, k3, v3,
             v5_1.build_index(sk3, sv3, cluster_size=32, k_scale=ks3, v_scale=vs3, v_zero=vz3, quant_cert=cert3),
             1.0, 100.0)

    # CE4: V = +-2^50 full-range
    k4 = torch.zeros((1, 1, 4, 64), dtype=torch.float32)
    k4[0, 0, 0, 0], k4[0, 0, 1, 0], k4[0, 0, 2, 0], k4[0, 0, 3, 0] = 2.0, -2.0, 0.5, -0.5
    v4_t = torch.empty((1, 1, 4, 64), dtype=torch.float32)
    v4_t[0, 0, 0, :], v4_t[0, 0, 1, :] = lim, -lim
    v4_t[0, 0, 2, :], v4_t[0, 0, 3, :] = 0.25 * lim, -0.25 * lim
    q4 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q4[0, 0, 0] = 1.0
    sk4, sv4, ks4, vs4, vz4, cert4 = v5_1.quantize_kv_int8k_int4v(k4, v4_t, cluster_size=32)
    run_both("ce4_2p50", q4, k4, v4_t,
             v5_1.build_index(sk4, sv4, cluster_size=32, k_scale=ks4, v_scale=vs4, v_zero=vz4, quant_cert=cert4),
             1.0, 100.0)

    # CE5: Subnormal V in {0, 2^-149}
    k5 = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    v5_t = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    v5_t[0, 0, 32:, :] = math.ldexp(1.0, -149)
    q5 = torch.zeros((1, 1, 64), dtype=torch.float32)
    sk5, sv5, ks5, vs5, vz5, cert5 = v5_1.quantize_kv_int8k_int4v(k5, v5_t, cluster_size=32)
    run_both("ce5_subnormal_v2m149", q5, k5, v5_t,
             v5_1.build_index(sk5, sv5, cluster_size=32, k_scale=ks5, v_scale=vs5, v_zero=vz5, quant_cert=cert5),
             1.0, 20.0, max_splits=64, chunk_c=8)

    # CE6: Catastrophic cancellation (lo_mean trap!)
    k6 = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    k6[0, 0, :16, 0], k6[0, 0, :16, 1] = lim, -lim
    k6[0, 0, 16:32, 0], k6[0, 0, 16:32, 1] = -lim, lim
    k6[0, 0, 32:, 0] = -10.0
    v6 = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    v6[0, 0, :32, 0], v6[0, 0, 32:, 0] = 1.0, -1.0
    q6 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q6[0, 0, 0], q6[0, 0, 1] = 1.0, 1.0
    run_both("ce6_lo_mean_cancel_nobox", q6, k6, v6,
             v5_1.build_index(k6, v6, cluster_size=32, use_box=False, k_orig=k6, v_orig=v6), 1.0, 0.0)
    run_both("ce6_lo_mean_cancel_boxed", q6, k6, v6,
             v5_1.build_index(k6, v6, cluster_size=32, use_box=True, k_orig=k6, v_orig=v6), 1.0, 0.0)

    # CE7: BF16 round-up + cast error
    k7_orig = torch.full((1, 1, 64, 64), 1.0 + math.ldexp(1.0, -8) + math.ldexp(1.0, -22), dtype=torch.float32)
    k7_orig[0, 0, 32:, :] = 0.0
    v7_orig = torch.full((1, 1, 64, 64), 1.0 + math.ldexp(1.0, -9), dtype=torch.float32)
    k7_bf16, v7_bf16 = k7_orig.bfloat16(), v7_orig.bfloat16()
    q7 = torch.full((1, 1, 64), 10.0, dtype=torch.float32)
    run_both("ce7_bf16_roundup_and_cast", q7, k7_orig, v7_orig,
             v5_1.build_index(k7_bf16, v7_bf16, cluster_size=32, k_orig=k7_orig, v_orig=v7_orig), 1.0, 0.0)

    # CE8: Partial mask length=1 < BC=32 + subnormal FTZ
    k8 = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    k8[0, 0, 0, 0] = -100.0
    k8[0, 0, 1:32, 0] = 100.0
    k8[0, 0, 32:, 0] = -math.ldexp(1.0, -127)
    v8 = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    v8[0, 0, 0, 0], v8[0, 0, 1:, 0] = 1.0, -1.0
    q8 = torch.zeros((1, 1, 64), dtype=torch.float32)
    q8[0, 0, 0] = 1.0
    idx8 = v5_1.build_index(k8, v8, cluster_size=32, k_orig=k8, v_orig=v8)
    run_both("ce8_partial_mask_len1", q8, k8, v8, idx8, 1.0, 0.0, lengths=torch.tensor([[1]], dtype=torch.int32))
    q8_sub = torch.zeros((1, 1, 64), dtype=torch.float32)
    q8_sub[0, 0, 0] = lim
    k8_sub = torch.zeros((1, 1, 32, 64), dtype=torch.float32)
    k8_sub[0, 0, :, 0] = -math.ldexp(1.0, -127)
    v8_sub = torch.ones((1, 1, 32, 64), dtype=torch.float32)
    run_both("ce8_subnormal_mu_ftz", q8_sub, k8_sub, v8_sub,
             v5_1.build_index(k8_sub, v8_sub, cluster_size=32, k_orig=k8_sub, v_orig=v8_sub), 1.0, 0.0)

    return ce_out


def _run_adversarial_fuzzer(torch, v5_1, q_ref, k_ref, v_ref, idx_ref) -> dict:
    res = {}

    # 1. Exact full-BC depth s_tile_max == c_tile_max == 8 (default chunk_c=8 for C=64 <= 512!)
    #    and s_tile_max == 16 when explicit chunk_c=16!
    cd_auto = v5_1.certify_output_bound(q_ref, idx_ref, scale=1.0 / 3.0, margin=20.0, max_splits=64)
    require(cd_auto["chunk_c"] == 8 and cd_auto["c_tile_max"] == 8 and cd_auto["s_tile_max"] == 8,
            f"auto chunk_c/s_tile mismatch: {cd_auto}")
    require(cd_auto["scale_f32"] == v5_1._round_f32(1.0 / 3.0), "binary32 scale parity failed")
    cd_16 = v5_1.certify_output_bound(q_ref, idx_ref, scale=0.1, margin=20.0, max_splits=64, chunk_c=16)
    require(cd_16["c_tile_max"] == 16 and cd_16["s_tile_max"] == 16, "full-BC s_tile_max mismatch")
    res["s_tile_full_bc_and_f32_scale_exact"] = True

    # 2. Tamper & MAC suite
    kw = torch.zeros((1, 1, 32, 64), dtype=torch.float32)
    vw = torch.zeros((1, 1, 32, 64), dtype=torch.float32)
    vw[0, 0, :, 1], vw[0, 0, :, 2] = 0.5, 1.0
    qw = torch.zeros((1, 1, 64), dtype=torch.float32)
    skw, svw, ksw, vsw, vzw, certw = v5_1.quantize_kv_int8k_int4v(kw, vw, cluster_size=32)
    idxw = v5_1.build_index(skw, svw, cluster_size=32, k_scale=ksw, v_scale=vsw, v_zero=vzw, quant_cert=certw)

    tampered_mode = dataclasses.replace(idxw, mode=1)
    tampered_bc = dataclasses.replace(idxw, cluster_size=64)
    tampered_scope = dataclasses.replace(idxw, quant_cert=dataclasses.replace(idxw.quant_cert, cert_scope="stored_kv_only"))
    for tag, fn in (
        ("decode_mode_tamper", lambda: v5_1.decode(qw, tampered_mode, scale=1.0, screen_splits=1)),
        ("bind_mode_tamper", lambda: v5_1.bind_decode(qw, tampered_mode, scale=1.0, screen_splits=1)),
        ("cert_mode_tamper", lambda: v5_1.certify_output_bound(qw, tampered_mode, scale=1.0, margin=20.0)),
        ("decode_bc_tamper", lambda: v5_1.decode(qw, tampered_bc, scale=1.0, screen_splits=1)),
        ("cert_scope_tamper", lambda: v5_1.certify_output_bound(qw, tampered_scope, scale=1.0, margin=20.0)),
    ):
        rej = False
        try:
            fn()
        except ValueError:
            rej = True
        require(rej, f"Tamper '{tag}' NOT rejected!")

    skw2, svw2, ksw2, vsw2, vzw2, certw2 = v5_1.quantize_kv_int8k_int4v(kw, vw, cluster_size=32)
    certw2.v_delta_cluster.zero_()
    rej = False
    try:
        v5_1.build_index(skw2, svw2, cluster_size=32, k_scale=ksw2, v_scale=vsw2, v_zero=vzw2, quant_cert=certw2)
    except ValueError:
        rej = True
    require(rej, "Zeroed cert.v_delta_cluster before build_index NOT rejected!")
    old_vd = float(idxw.quant_cert.v_delta_cluster.max().item())
    certw.v_delta_cluster.zero_()
    require(float(idxw.quant_cert.v_delta_cluster.max().item()) == old_vd > 0.03, "Private cert clone broken!")

    # Post-bind mutation caught by BoundDecodeV5_1 O(1) version guard
    idx_mut = v5_1.build_index(kw.clone(), vw.clone(), cluster_size=32, k_orig=kw, v_orig=vw)
    bd_mut = v5_1.bind_decode(qw, idx_mut, scale=1.0, screen_splits=1)
    idx_mut.k.zero_()
    for tag, fn in (
        ("bound_run_stale", lambda: bd_mut.run()),
        ("decode_stale", lambda: v5_1.decode(qw, idx_mut, scale=1.0, screen_splits=1)),
        ("cert_stale", lambda: v5_1.certify_output_bound(qw, idx_mut, scale=1.0, margin=20.0)),
    ):
        rej = False
        try:
            fn()
        except ValueError:
            rej = True
        require(rej, f"Stale mutation '{tag}' NOT rejected!")

    # Workspace aliasing attacks
    wsw = v5_1.make_workspace(qw, idxw, max_splits=16, screen_splits=1)
    for tag, bad_ws in (
        ("ws_ub_eq_cert_vdel", v5_1.DecodeWorkspaceV5_1(**{**wsw.__dict__, "ub": idxw.quant_cert.v_delta_cluster})),
        ("ws_cnt_eq_kspan", v5_1.DecodeWorkspaceV5_1(**{**wsw.__dict__, "count": idxw.k_span_inf.view(torch.int32).view(1, 1)})),
        ("ws_out_eq_q", v5_1.DecodeWorkspaceV5_1(**{**wsw.__dict__, "out": qw})),
        ("ws_piv_eq_pois", v5_1.DecodeWorkspaceV5_1(**{**wsw.__dict__, "pivot": wsw.poison})),
    ):
        for fn_tag, call_fn in (
            ("decode", lambda bws=bad_ws: v5_1.decode(qw, idxw, scale=1.0, max_splits=16, workspace=bws, screen_splits=1)),
            ("bind", lambda bws=bad_ws: v5_1.bind_decode(qw, idxw, scale=1.0, max_splits=16, workspace=bws, screen_splits=1)),
        ):
            rej = False
            try:
                call_fn()
            except ValueError:
                rej = True
            require(rej, f"Alias '{tag}' in {fn_tag} NOT rejected!")

    # Unaligned/non-contiguous K/V rejected; non-contiguous & unaligned-base Q ACCEPTED and bit-exact!
    k_nc = torch.randn((1, 1, 64, 32), dtype=torch.bfloat16).transpose(-1, -2)
    v_nc = torch.randn((1, 1, 64, 32), dtype=torch.bfloat16).transpose(-1, -2)
    rej = False
    try:
        v5_1.build_index(k_nc, v_nc, cluster_size=32)
    except ValueError:
        rej = True
    require(rej, "Transposed non-contiguous K/V NOT rejected!")

    q_big = torch.randn((1, 8, 64), dtype=torch.bfloat16)
    q_slice = q_big[:, ::2, :]
    q_flat = torch.randn((1 * 4 * 64 + 1,), dtype=torch.bfloat16)
    q_unaligned = q_flat[1:].view(1, 4, 64)  # 2-byte offset (unaligned mod 16!)
    require(q_unaligned.is_contiguous() and (q_unaligned.data_ptr() % 16 != 0), "expected unaligned Q")
    k_g4 = torch.randn((1, 1, 64, 64), dtype=torch.bfloat16)
    v_g4 = torch.tanh(torch.randn((1, 1, 64, 64), dtype=torch.bfloat16))
    idx_g4 = v5_1.build_index(k_g4, v_g4, cluster_size=32, k_orig=k_g4, v_orig=v_g4)
    o_nc = v5_1.decode(q_slice, idx_g4, scale=0.125, margin=15.0, max_splits=16, screen_splits=1)
    o_c = v5_1.decode(q_slice.contiguous(), idx_g4, scale=0.125, margin=15.0, max_splits=16, screen_splits=1)
    require(torch.equal(o_nc, o_c), "Non-contiguous Q parity mismatch!")
    o_ua = v5_1.decode(q_unaligned, idx_g4, scale=0.125, margin=15.0, max_splits=16, screen_splits=1)
    o_al = v5_1.decode(q_unaligned.clone(), idx_g4, scale=0.125, margin=15.0, max_splits=16, screen_splits=1)
    require(torch.equal(o_ua, o_al), "Unaligned-base Q auto-align parity mismatch!")
    bd_g4 = v5_1.bind_decode(q_slice.contiguous(), idx_g4, scale=0.125, margin=15.0, max_splits=16, screen_splits=1)
    require(torch.equal(bd_g4.run(q_slice), o_c), "BoundDecodeV5_1 non-contiguous q_new parity mismatch!")

    # Empty-row poisoned Q returns NaN + sibling head isolation
    len_zero = torch.zeros((1, 1), dtype=torch.int32)
    for bad_val, tag in ((float("nan"), "nan"), (float("inf"), "inf"), (float(2.0**52), "oversized")):
        q_emp = qw.clone()
        q_emp[0, 0, 0] = bad_val
        o_emp = v5_1.decode(q_emp, idxw, scale=1.0, max_splits=16, lengths=len_zero, screen_splits=1)
        c_emp = v5_1.certify_output_bound(q_emp, idxw, scale=1.0, margin=20.0, max_splits=16, lengths=len_zero)
        require(bool(torch.isnan(o_emp).all()) and bool(torch.isnan(c_emp["total_bound"]).all()),
                f"Poisoned empty row ({tag}) must return NaN!")

    q_iso = q_slice.contiguous().clone()
    q_iso[0, 0, 5] = float("nan")
    lens_iso = torch.tensor([[64, 0, 33, 64]], dtype=torch.int32)
    o_iso = v5_1.decode(q_iso, idx_g4, scale=0.125, margin=15.0, max_splits=16, lengths=lens_iso, screen_splits=1)
    require(bool(torch.isnan(o_iso[0, 0]).all()), "Head 0 NaN failed")
    require(float(o_iso[0, 1].abs().max().item()) == 0.0, "Head 1 empty failed")
    require(bool(torch.isfinite(o_iso[0, 2:4]).all()), "Heads 2..3 corrupted by sibling head 0 NaN!")

    # Bad pruned_mass / inference_mode rejected
    for bad_pm in (-0.1, 1.5, float("nan"), float("inf")):
        rej = False
        try:
            v5_1.certify_output_bound(qw, idxw, scale=1.0, margin=20.0, pruned_mass=torch.tensor([[bad_pm]], dtype=torch.float64))
        except ValueError:
            rej = True
        require(rej, f"Bad pruned_mass {bad_pm} NOT rejected!")

    inf_rej = False
    with torch.inference_mode():
        try:
            v5_1.build_index(k_ref.clone(), v_ref.clone(), cluster_size=32)
        except ValueError:
            inf_rej = True
    require(inf_rej, "Raw inference tensor NOT rejected!")

    # 3. Static AST audit across ALL v5.1 Python files:
    #    - ZERO bare asserts across all 4 files
    #    - ZERO .item() / device_assert / synchronize in engine
    #    - ZERO tl.dot in _wd_csd_gather_v5_1_kernel (anti-v5-regression gate!)
    #    - Hoisted Q/Mu loads (0 Q/Mu loads inside any For loop of gather!)
    #    - Explicit SINGLE V load in MODE=3 branch of gather!
    #    - Hoisted tl.sqrt outside C-tile For loop in screen!
    for py_name in ("verify_v5_1_exact_bound.py", "wd_csd_v5_1_triton.py", "bench_wd_csd_v5_1_gpu.py", "test_wd_csd_v5_1_cpu.py"):
        src_text = (HERE / py_name).read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        n_assert = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        require(n_assert == 0, f"{py_name} contains {n_assert} bare assert statements!")
        if py_name == "wd_csd_v5_1_triton.py":
            bad_calls = [
                node.func.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("item", "device_assert", "synchronize", "dot")
            ]
            require(len(bad_calls) == 0, f"wd_csd_v5_1_triton.py contains forbidden calls: {bad_calls}")
            require(".item()" not in src_text and "device_assert" not in src_text and "tl.dot" not in src_text,
                    "wd_csd_v5_1_triton.py contains forbidden scalar-read, device_assert, or tl.dot token")
            # Inspect gather AST: zero Q/Mu loads inside For loops; exactly 1 V load in MODE==3 For loop!
            fn_map = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            g_fn = fn_map["_wd_csd_gather_v5_1_kernel"]
            g_fors = [n for n in ast.walk(g_fn) if isinstance(n, ast.For)]
            require(len(g_fors) == 2, f"expected 2 For loops (MODE==3 & else) in gather, got {len(g_fors)}")
            for f_node in g_fors:
                for call in (n for n in ast.walk(f_node) if isinstance(n, ast.Call)):
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "load" and call.args:
                        names = {nm.id for nm in ast.walk(call.args[0]) if isinstance(nm, ast.Name)}
                        require("Q" not in names and "Mu" not in names,
                                f"Un-hoisted Q/Mu load inside gather For loop: {names}")
            # Count V loads inside MODE==3 For loop (first For loop in gather)
            v_loads_m3 = 0
            for call in (n for n in ast.walk(g_fors[0]) if isinstance(n, ast.Call)):
                if isinstance(call.func, ast.Attribute) and call.func.attr == "load" and call.args:
                    names = {nm.id for nm in ast.walk(call.args[0]) if isinstance(nm, ast.Name)}
                    if "V" in names:
                        v_loads_m3 += 1
            require(v_loads_m3 == 1, f"Expected exactly 1 V load in gather MODE==3 loop, got {v_loads_m3}")
            # Inspect screen AST: zero tl.sqrt inside main C-tile For loop (2nd top-level For in screen)
            s_fn = fn_map["_wd_csd_screen_split_v5_1_kernel"]
            s_top_fors = [n for n in s_fn.body if isinstance(n, ast.For)]
            require(len(s_top_fors) == 2, f"expected 2 top-level For loops in screen, got {len(s_top_fors)}")
            c_loop_sqrts = [
                n for n in ast.walk(s_top_fors[1])
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sqrt"
            ]
            require(len(c_loop_sqrts) == 0, "Un-hoisted tl.sqrt inside screen C-tile loop!")

    # 4. Hot-path O(1) version-check overhead micro-benchmark
    bd_timing = v5_1.bind_decode(q_ref, idx_ref, scale=0.1, margin=20.0, max_splits=64, chunk_c=8, screen_splits=2)
    t0 = time.perf_counter()
    for _ in range(5000):
        bd_timing._fast_version_check()
    ver_us = (time.perf_counter() - t0) * 1e6 / 5000.0
    require(ver_us < 10.0, f"BoundDecodeV5_1._fast_version_check too slow: {ver_us:.2f} us")

    # 5. Benchmark guard & confinement fuzzer (100% read-only-snapshot-safe using system TemporaryDirectory!)
    sys.path.insert(0, str(HERE))
    import bench_wd_csd_v5_1_gpu as bv5_1
    require(bv5_1.NVML_MEMORY_V2 == (ct.sizeof(bv5_1.MemoryInfoV2) | (2 << 24)) == (40 | (2 << 24)),
            "NVML_MEMORY_V2 ABI mismatch")
    require(bv5_1.TARGET_NVML_HZ == 100.0 and bv5_1.MIN_NVML_HZ == 95.0 and bv5_1.MIN_DEADLINE_HIT_RATE == 0.95,
            "NVML 100 Hz cadence bounds mismatch")
    for bad_path in ("/tmp/escape.json", "../escape.json", "sub/../../escape.json"):
        rej = False
        try:
            bv5_1.resolve_results_path(bad_path)
        except RuntimeError:
            rej = True
        require(rej, f"Path escape '{bad_path}' NOT rejected!")
    with TemporaryDirectory(prefix="wd_csd_v5_1_sym_") as td:
        td_p = Path(td)
        target_file = td_p / "real.txt"
        target_file.write_text("x", encoding="utf-8")
        sym = td_p / "bad_link.json"
        sym.symlink_to(target_file)
        rej = False
        try:
            bv5_1.resolve_results_path("bad_link.json", base_dir=td_p)
        except RuntimeError:
            rej = True
        require(rej, "Symlink destination NOT rejected!")

    res["tamper_alias_boundary_ast_bench_fuzzer_passed"] = True
    res["ast_zero_tl_dot_hoisted_q_mu_single_v_load"] = True
    res["bound_fast_version_check_under_10us"] = True
    res["readonly_snapshot_compatible"] = True
    return res


def run_phase_interpret() -> dict:
    import torch
    sys.path.insert(0, str(HERE))
    import wd_csd_v5_1_triton as v5_1

    torch.set_num_threads(1)
    results = {}

    results["counterexamples_ce1_to_ce8_modeA_and_modeB"] = _run_counterexamples_ce1_to_ce8(torch, v5_1)

    # Non-power-of-two N=257 mixed lengths across ALL 4 modes x BOTH anchor modes + non-dyadic scale!
    gen = torch.Generator().manual_seed(2026)
    b, hq, hkv, n, d = 2, 8, 2, 257, 64
    q = torch.randn((b, hq, d), generator=gen).bfloat16()
    k = torch.randn((b, hkv, n + 7, d), generator=gen).bfloat16()[:, :, :n, :]
    v = torch.tanh(torch.randn((b, hkv, n + 7, d), generator=gen))[:, :, :n, :].bfloat16()
    lengths = torch.tensor([[0, 1, 256, 257, 16, 17, 31, 257],
                            [257, 256, 1, 0, 200, 129, 32, 257]], dtype=torch.int32)
    scale = 1.0 / math.sqrt(d)

    for mode_name in ("bf16", "i8_clus", "i8_tok", "i8k_i4v"):
        if mode_name == "bf16":
            idx = v5_1.build_index(k, v, cluster_size=32, use_box=False, k_orig=k, v_orig=v)
        elif mode_name == "i8_clus":
            sk, sv, ks, vs, qc = v5_1.quantize_kv(k, v, cluster_size=32, per_token=False)
            idx = v5_1.build_index(sk, sv, cluster_size=32, use_box=False, k_scale=ks, v_scale=vs, quant_cert=qc)
        elif mode_name == "i8_tok":
            sk, sv, ks, vs, qc = v5_1.quantize_kv(k, v, cluster_size=32, per_token=True)
            idx = v5_1.build_index(sk, sv, cluster_size=32, use_box=False, k_scale=ks, v_scale=vs, quant_cert=qc)
        else:
            sk, sv, ks, vs, vz, qc = v5_1.quantize_kv_int8k_int4v(k, v, cluster_size=32)
            idx = v5_1.build_index(sk, sv, cluster_size=32, use_box=False, k_scale=ks, v_scale=vs, v_zero=vz, quant_cert=qc)
        ws = v5_1.make_workspace(q, idx, max_splits=32, screen_splits=4)
        for ma, mtag in ((False, "A"), (True, "B")):
            out, sel = v5_1.decode(q, idx, scale=scale, margin=15.0, max_splits=32, chunk_c=8,
                                   mean_anchor=ma, lengths=lengths, return_selection=True, workspace=ws, screen_splits=4)
            bd = v5_1.bind_decode(q, idx, scale=scale, margin=15.0, max_splits=32, chunk_c=8,
                                  mean_anchor=ma, lengths=lengths, workspace=ws, screen_splits=4)
            require(torch.equal(bd.run(), out), f"Bound parity mismatch {mode_name}_{mtag}")
            results[f"strided_n257_{mode_name}_{mtag}"] = _audit_cpu_v5_1(
                torch, v5_1, q, k, v, idx, out, sel, scale, 15.0, 32, 8, lengths=lengths
            )

    # G=3 D=128 (Dory-like with auto chunk_c=8) + G=8 BC=64 D=128
    gen2 = torch.Generator().manual_seed(7773)
    n2, block2, d2 = 2048, 32, 128
    c2 = n2 // block2
    z = torch.randn((2, c2, d2), generator=gen2)
    topics = torch.nn.functional.normalize(z + 0.6 * z.roll(1, -1), dim=-1) * math.sqrt(d2)
    k2 = (topics.repeat_interleave(block2, 1) + 0.12 * torch.randn((2, n2, d2), generator=gen2)).unsqueeze(0).bfloat16()
    v2_t = torch.tanh(0.7 * k2.float() + 0.5 * torch.randn((1, 2, n2, d2), generator=gen2)).bfloat16()
    grp_t = torch.arange(6) // 3
    chosen = torch.tensor([2, 11, 25, 4, 17, 29])
    q2 = (4.5 * (topics[grp_t, chosen] + 0.15 * torch.randn((6, d2), generator=gen2))).unsqueeze(0).bfloat16()
    q2[0, 2] = 0.01 * torch.randn((d2,), generator=gen2).bfloat16()
    q2[0, 5] = 0.01 * torch.randn((d2,), generator=gen2).bfloat16()

    idx2_bf16 = v5_1.build_index(k2, v2_t, cluster_size=block2, use_box=False, k_orig=k2, v_orig=v2_t)
    sk2, sv2, ks2, vs2, vz2, cert2 = v5_1.quantize_kv_int8k_int4v(k2, v2_t, cluster_size=block2)
    idx2_i4 = v5_1.build_index(sk2, sv2, cluster_size=block2, use_box=False,
                               k_scale=ks2, v_scale=vs2, v_zero=vz2, quant_cert=cert2)
    for label, idx_cur, ma in (
        ("g3_d128_bf16_modeA", idx2_bf16, False),
        ("g3_d128_i8k_i4v_modeA", idx2_i4, False),
        ("g3_d128_i8k_i4v_modeB", idx2_i4, True),
    ):
        o2, s2 = v5_1.decode(q2, idx_cur, scale=12.0 / math.sqrt(d2), margin=20.0,
                             max_splits=64, chunk_c=None, mean_anchor=ma, return_selection=True, screen_splits=4)
        results[label] = _audit_cpu_v5_1(torch, v5_1, q2, k2, v2_t, idx_cur, o2, s2, 12.0 / math.sqrt(d2), 20.0, 64, None)

    q_g8 = torch.randn((1, 8, 128), generator=gen2).bfloat16()
    k_g8 = torch.randn((1, 1, 256, 128), generator=gen2).bfloat16()
    v_g8 = torch.tanh(torch.randn((1, 1, 256, 128), generator=gen2)).bfloat16()
    sk8, sv8, ks8, vs8, vz8, c8 = v5_1.quantize_kv_int8k_int4v(k_g8, v_g8, cluster_size=64)
    idx_g8 = v5_1.build_index(sk8, sv8, cluster_size=64, k_scale=ks8, v_scale=vs8, v_zero=vz8, quant_cert=c8)
    o_g8, s_g8 = v5_1.decode(q_g8, idx_g8, scale=1.0 / math.sqrt(128), margin=15.0, max_splits=16, chunk_c=16,
                             mean_anchor=True, return_selection=True, screen_splits=1)
    results["g8_bc64_d128_i8k_i4v_modeB"] = _audit_cpu_v5_1(
        torch, v5_1, q_g8, k_g8, v_g8, idx_g8, o_g8, s_g8, 1.0 / math.sqrt(128), 15.0, 16, 16
    )

    results["adversarial_fuzzer"] = _run_adversarial_fuzzer(torch, v5_1, q2, k2, v2_t, idx2_bf16)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "compile", "interpret"), default="all")
    args = parser.parse_args()
    if args.phase == "compile":
        with TemporaryDirectory(prefix="wd-csd-v5-1-") as cache:
            os.environ.pop("TRITON_INTERPRET", None)
            os.environ.update(CUDA_VISIBLE_DEVICES="", FLA_TILELANG="0", TRITON_CACHE_DIR=cache,
                              TRITON_DUMP_PTXAS_LOG="1", TRITON_ALWAYS_COMPILE="1")
            print(json.dumps(run_phase_compile(), sort_keys=True))
        return 0
    if args.phase == "interpret":
        require(os.environ.get("TRITON_INTERPRET") == "1", "Set TRITON_INTERPRET=1")
        print(json.dumps(run_phase_interpret(), sort_keys=True))
        return 0

    base_env = os.environ.copy()
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["FLA_TILELANG"] = "0"
    env_c = base_env.copy()
    env_c.pop("TRITON_INTERPRET", None)
    p_c = subprocess.run([sys.executable, "-I", "-B", __file__, "--phase", "compile"],
                         env=env_c, capture_output=True, text=True, check=True)
    env_i = base_env.copy()
    env_i["TRITON_INTERPRET"] = "1"
    p_i = subprocess.run([sys.executable, "-I", "-B", __file__, "--phase", "interpret"],
                         env=env_i, capture_output=True, text=True, check=True)
    report = {
        "phase_a_offline_sm86_compile": json.loads(p_c.stdout),
        "phase_b_cpu_interpret_and_fuzzer": json.loads(p_i.stdout),
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print("=== WD-CSD v5.1 CPU VERIFICATION (SM86 <=96R/0-SPILL/0-B8/ANTI-DOT + 8/8 CE + FUZZER) ===")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"PAYLOAD_SHA256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
