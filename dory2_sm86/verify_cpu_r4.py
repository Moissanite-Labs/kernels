# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU R4 3-mode verification + <50 us latency benchmark for Dory 2.0 4B clean-room engines.

Runs strictly on CPU (no CUDA calls). Separates strictly deterministic R4 parity JSON
(byte-identical across -I -B, -I -O -B, -I -B -W error) from live wall-clock latency
measurements. Zero bare asserts; zero host-path literals.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch

from dory2_fast_draft import (
    Dory2LoopDraftScheduler,
    Dory2SuffixA4Drafter,
    OneBitExitGate,
    PurePythonSuffixAutomaton,
    TWCRv1PianoRoll,
    exact_rejection_marginal,
    verify_draft_stochastic,
    waiting_beating_decompose,
)
from dory2_shapes import extract_shapes_from_headers
from dory2_w4a16 import (
    dequantize_w4a16_g128,
    fwht_128,
    make_walsh_coset_mask,
    quantize_w4a16_g128,
    reference_w4a16_linear,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def check_ast_and_hygiene(workdir: Path) -> dict[str, Any]:
    """Verify 0 bare asserts, 0 host-path literals, in source files."""
    py_files = sorted(p for p in workdir.glob("*.py") if p.is_file())
    src_files = sorted(list(py_files) + list(workdir.glob("*.c")) + list(workdir.glob("*.cu")))
    bare_asserts = 0
    host_path_hits = 0
    host_path_prefix = "/" + "home/"

    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=p.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1

    for p in src_files:
        text = p.read_text(encoding="utf-8")
        if host_path_prefix in text:
            host_path_hits += 1

    _require(bare_asserts == 0, f"Found {bare_asserts} bare asserts")
    _require(host_path_hits == 0, f"Found {host_path_hits} host-path literals")
    return {
        "checked_files": [p.name for p in src_files],
        "bare_asserts": bare_asserts,
        "host_path_hits": host_path_hits,
    }


def check_w4a16_cpu_math_and_equivariance() -> dict[str, Any]:
    """Verify CPU W4A16 pack/dequant, H_128 FWHT, cosets, and equivariance."""
    torch.manual_seed(33901)
    n_out, k_in, m_batch = 128, 512, 4
    w = torch.randn((n_out, k_in), dtype=torch.float32) * 0.08
    x = torch.randn((m_batch, k_in), dtype=torch.float32)

    # 1. Exact H_128 involution: H_128(H_128(x)) == x
    h2_err = float((fwht_128(fwht_128(x)) - x).abs().max().item())
    _require(h2_err < 1e-5, f"H_128 involution error too large: {h2_err}")

    # 2. Isometric sign+H_128 invariance + det=-1 mirror flip
    signs = torch.where(torch.randint(0, 2, (k_in,)) == 1, 1, -1).to(torch.int8)
    w_rot = fwht_128(w, signs=signs)
    x_rot = fwht_128(x, signs=signs)
    iso_err = float((torch.matmul(x_rot, w_rot.t()) - torch.matmul(x, w.t())).abs().max().item())
    _require(iso_err < 1e-4, f"H_128 isometric error too large: {iso_err}")

    # Flip 1 sign (det = -1 mirror reflection in O(K)): product must stay invariant!
    signs_flip = signs.clone()
    signs_flip[0] = -signs_flip[0]
    w_flip = fwht_128(w, signs=signs_flip)
    x_flip = fwht_128(x, signs=signs_flip)
    mirror_err = float((torch.matmul(x_flip, w_flip.t()) - torch.matmul(x, w.t())).abs().max().item())
    _require(mirror_err < 1e-4, f"mirror equivariance failed: {mirror_err}")

    # 3. 96/32 orthogonal Walsh coset separation: EXACT 0.0000 crosstalk!
    mask_base = make_walsh_coset_mask(96, offset=0)
    mask_ctx = make_walsh_coset_mask(32, offset=96)
    pw_base = quantize_w4a16_g128(w, asymmetric=False, out_dtype=torch.float16, hadamard_signs=signs, coset_mask_bits=mask_base)
    y_crosstalk = reference_w4a16_linear(x.to(torch.float16), pw_base, coset_mask_bits=mask_ctx)
    crosstalk_max = float(y_crosstalk.abs().max().item())
    _require(crosstalk_max == 0.0, f"coset crosstalk non-zero: {crosstalk_max}")

    # 4. gain equivariance (1.3x and 3.0x scaling of X scales linear output exactly)
    pw_sym_fp16 = quantize_w4a16_g128(w, asymmetric=False, out_dtype=torch.float16)
    pw_asym_bf16 = quantize_w4a16_g128(w, asymmetric=True, out_dtype=torch.bfloat16)
    y1 = reference_w4a16_linear(x.to(torch.float16), pw_sym_fp16).to(torch.float32)
    y13 = reference_w4a16_linear((x * 1.3).to(torch.float16), pw_sym_fp16).to(torch.float32)
    y30 = reference_w4a16_linear((x * 3.0).to(torch.float16), pw_sym_fp16).to(torch.float32)
    gain13_rel = float((y13 - 1.3 * y1).abs().max().item() / max(float(y1.abs().max().item()), 1e-6))
    gain30_rel = float((y30 - 3.0 * y1).abs().max().item() / max(float(y1.abs().max().item()), 1e-6))
    _require(gain13_rel < 2e-3 and gain30_rel < 2e-3, f"Gain equivariance failed: {gain13_rel}, {gain30_rel}")

    # 5. Quantization reconstruction SNR sanity (both sym FP16 and asym BF16)
    w_deq_sym = dequantize_w4a16_g128(pw_sym_fp16)
    w_deq_asym = dequantize_w4a16_g128(pw_asym_bf16)
    rel_l2_sym = float((w_deq_sym - w).norm().item() / w.norm().item())
    rel_l2_asym = float((w_deq_asym - w).norm().item() / w.norm().item())
    _require(rel_l2_sym < 0.12 and rel_l2_asym < 0.12, f"W4 quant rel L2 unexpectedly high: {rel_l2_sym}, {rel_l2_asym}")

    return {
        "h128_involution_max_err": round(h2_err, 9),
        "h128_isometric_max_err": round(iso_err, 9),
        "mirror_det_neg1_err": round(mirror_err, 9),
        "gain_1p3x_rel_err": round(gain13_rel, 6),
        "gain_3p0x_rel_err": round(gain30_rel, 6),
        "walsh_96_32_crosstalk_max": crosstalk_max,
        "w4_sym_fp16_rel_l2": round(rel_l2_sym, 6),
        "w4_asym_bf16_rel_l2": round(rel_l2_asym, 6),
    }


def check_suffix_and_daughter_a4() -> dict[str, Any]:
    """Verify exact C SAM vs PurePython + brute-force oracle, Daughter A4 2-hop, and bijection/decoy."""
    rng = random.Random(33902)
    # Build realistic structured stream (code/math motifs + high vocab IDs up to 131,071)
    stream: list[int] = []
    motifs = [
        [10001, 20002, 30003, 40004, 50005, 60006, 70007, 80008],
        [131001, 131002, 131003, 131004, 131005, 131006],
        [42, 99, 100, 101, 42, 99, 100, 102],
    ]
    for blk in range(40):
        if blk % 3 == 0:
            stream.extend(motifs[blk % len(motifs)])
        elif blk % 3 == 1:
            stream.extend([rng.randint(1, 20) for _ in range(10)])
        else:
            # Repeat slice from earlier stream
            start = rng.randint(0, max(0, len(stream) - 12))
            stream.extend(stream[start : start + 10])

    drafter = Dory2SuffixA4Drafter(max_tokens=4096, ptr_dim=64, ptr_window=128)
    py_sam = PurePythonSuffixAutomaton()

    # Exact brute-force + PurePython parity over all tokens
    sam_mismatches = 0
    py_mismatches = 0
    for pos, tok in enumerate(stream):
        prop = drafter.step(tok, draft_k=4, min_sam_len=1, shortlist_k=8)
        py_len, _ = py_sam.append(tok)
        # Brute-force exact longest suffix length
        best = 0
        for e in range(pos):
            l = 0
            while l <= e and stream[e - l] == stream[pos - l]:
                l += 1
            if l > best:
                best = l
        if prop.sam_match_len != best:
            sam_mismatches += 1
        if py_len != best:
            py_mismatches += 1
        if prop.sam_match_len > 0:
            _require(0 <= prop.sam_match_end < pos, "Invalid sam_match_end")
            for k in range(prop.sam_match_len):
                _require(stream[prop.sam_match_end - k] == stream[pos - k], "SAM match suffix mismatch")

    _require(sam_mismatches == 0 and py_mismatches == 0, f"SAM mismatches: C={sam_mismatches}, Py={py_mismatches}")

    # Token-ID Bijection Equivariance: relabel all unique token IDs by a random bijection
    uniq = sorted(set(stream))
    perm = list(uniq)
    rng_b = random.Random(33999)
    rng_b.shuffle(perm)
    bij = {u: (p + 50000) % 131072 for u, p in zip(uniq, perm)}
    drafter.reset()
    orig_lens: list[int] = []
    for tok in stream:
        orig_lens.append(drafter.step(tok, draft_k=4, min_sam_len=1, shortlist_k=4).sam_match_len)
    drafter.reset()
    bij_lens: list[int] = []
    for tok in stream:
        bij_lens.append(drafter.step(bij[tok], draft_k=4, min_sam_len=1, shortlist_k=4).sam_match_len)
    _require(orig_lens == bij_lens, "token bijection equivariance failed")

    # Shuffled decoy negative control vs structured positive control
    decoy = list(stream)
    rng_d = random.Random(33998)
    rng_d.shuffle(decoy)
    drafter.reset()
    decoy_lens = [drafter.step(t, draft_k=4, min_sam_len=1, shortlist_k=4).sam_match_len for t in decoy]
    mean_struct_len = sum(orig_lens) / len(orig_lens)
    mean_decoy_len = sum(decoy_lens) / len(decoy_lens)
    _require(mean_struct_len > mean_decoy_len * 2.5, f"Decoy did not collapse: struct={mean_struct_len}, decoy={mean_decoy_len}")

    # Daughter A4 (PostBlock-Shift-Ptr + LogPower-Pos) 2-hop ambiguous recency + skip-bigram test
    # Earlier: (x=10, eq=20) -> f1=30; Later: (x=10, eq=20) -> f3=40; Now query (x=10, eq=20) -> must prefer f3=40!
    drafter.reset()
    ambig_seq = [10, 20, 30, 50, 51, 52, 53, 54, 10, 20, 40, 60, 61, 62, 10, 20]
    last_p = None
    for t in ambig_seq:
        last_p = drafter.step(t, draft_k=4, min_sam_len=2, shortlist_k=8)
    _require(last_p is not None and len(last_p.draft_tokens) > 0, "Empty ambig proposal")
    _require(last_p.draft_tokens[0] == 40, f"Recency disambiguation failed: got {last_p.draft_tokens[0]}, expected 40")
    _require(last_p.shortlist[0][0] == 40, f"Shortlist #1 failed: got {last_p.shortlist[0]}")

    # Skip-bigram / soft-copy test where exact SAM fails (match_len == 0) because current tok is fresh,
    # yet prev token (tok_{t-1} = 777) matches via Daughter A4 HalfShift-K first half!
    drafter.reset()
    skip_seq = [777, 801, 999, 101, 102, 103, 104, 105, 777, 802]
    skip_p = None
    for t in skip_seq:
        skip_p = drafter.step(t, draft_k=4, min_sam_len=2, shortlist_k=8)
    _require(skip_p is not None and skip_p.sam_match_len == 0, f"Expected SAM miss on fresh token, got {skip_p.sam_match_len}")
    _require(len(skip_p.shortlist) > 0 and skip_p.shortlist[0][0] == 999, f"Daughter A4 skip-bigram failed: {skip_p.shortlist}")

    drafter.close()
    return {
        "stream_tokens": len(stream),
        "sam_c_vs_brute_mismatches": sam_mismatches,
        "sam_py_vs_brute_mismatches": py_mismatches,
        "bijection_exact_match": True,
        "positive_ctrl_mean_match_len": round(mean_struct_len, 4),
        "shuffled_decoy_mean_match_len": round(mean_decoy_len, 4),
        "daughter_a4_ambig_recency_top1": int(last_p.shortlist[0][0]),
        "daughter_a4_skip_bigram_sam_len": int(skip_p.sam_match_len),
        "daughter_a4_skip_bigram_top1": int(skip_p.shortlist[0][0]),
    }


def check_one_bit_exit_and_lossless_loop_draft() -> dict[str, Any]:
    """Verify one-bit 1-bit gate, Law-5 controls, and 0-mismatch greedy/stochastic k=1/2->4 verify."""
    # 1. Exhaustive Waiting & Beating identity on [-20..20]^2
    wb_checked = 0
    for x in range(-20, 21):
        for y in range(-20, 21):
            wb = waiting_beating_decompose(float(x), float(y))
            _require(abs((wb.w_a + wb.w_b) - wb.abs_diff) < 1e-12, f"WB identity failed at ({x},{y})")
            _require(wb.sign_bit == (1 if x >= y else 0), "WB sign mismatch")
            wb_checked += 1

    # 2. Dory 2.0 k=1..4 looped early-exit comparison: margin_plus_1bit_sign vs direct_margin
    rng = random.Random(33903)
    gate_1bit = OneBitExitGate(margin_threshold=1.8, k_min=1, k_max=8, initial_k=4)
    n_traj = 2000
    correct_margin_only = 0
    correct_1bit = 0
    k_sum_margin = 0
    k_sum_1bit = 0
    for _ in range(n_traj):
        # Two trajectory regimes: converging (true) vs oscillating false-confidence dip at k=2
        osc = rng.random() < 0.30
        if osc:
            # High margin at k=1, drops at k=2 (still above threshold!), recovers to true at k=4
            margins = [2.6, 2.0, 1.5, 3.1]
            correct_at = [False, False, False, True]
        else:
            margins = [1.0, 2.2, 2.8, 3.2]
            correct_at = [False, True, True, True]

        # Direct margin only (ignores 1-bit sign)
        ex_m = 4
        for i in (2, 3):
            if margins[i - 1] >= 1.8:
                ex_m = i
                break
        k_sum_margin += ex_m
        correct_margin_only += int(correct_at[ex_m - 1])

        # one-bit margin_plus_1bit_sign
        ex_s = 4
        for i in (2, 3):
            stop, _ = gate_1bit.should_exit_loop(i, margins[i - 1], margins[i - 2], max_loops=4)
            if stop:
                ex_s = i
                break
        k_sum_1bit += ex_s
        correct_1bit += int(correct_at[ex_s - 1])

    acc_margin = correct_margin_only / n_traj
    acc_1bit = correct_1bit / n_traj
    _require(acc_1bit > acc_margin + 0.20, f"1-bit gate failed to beat margin-only: {acc_1bit} vs {acc_margin}")

    # 3. Law-5 serial DP vs async max-rendezvous control
    # Low acceptance alpha=0.55, expensive verify v0=8.0, cheap draft d=0.75:
    # Balance picks K~10, serial DP picks K=2..3!
    k_serial = OneBitExitGate.select_serial_horizon(
        alpha=0.55, t_draft_per_tok=0.75, t_verify_fn=lambda k: 8.0 + 0.1 * k, k_min=1, k_max=12
    )
    _require(1 <= k_serial <= 4, f"Serial DP chose unexpected K={k_serial}")

    # 4. Exact 0-mismatch greedy k=1/2 -> 4 self-speculative decode vs sequential k=4 oracle
    #    Tested on BOTH (a) realistic peaked + SAM-structured regime (~78% accept, real SAM hits)
    #    and (b) adversarial high-divergence regime (~8% accept, constant rejection stress test).
    vocab = 64

    def _make_target_and_draft(peaked: bool):
        def k4_probs(prefix: list[int]) -> list[float]:
            h = 2166136261
            for tok in prefix[-6:]:
                h = ((h ^ (tok + 17)) * 16777619) & 0xFFFFFFFF
            boost_tok = -1
            if len(prefix) >= 4:
                pat = prefix[-3:]
                for idx in range(len(prefix) - 4, -1, -1):
                    if prefix[idx : idx + 3] == pat:
                        boost_tok = prefix[idx + 3]
                        break
            logits = []
            s = h
            for v in range(vocab):
                s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
                val = ((s >> 16) / 65535.0) * (10.0 if peaked else 3.0) - (5.0 if peaked else 1.5)
                if v == boost_tok:
                    val += 7.0
                logits.append(val)
            mx = max(logits)
            exps = [math.exp(v - mx) for v in logits]
            z = sum(exps)
            return [e / z for e in exps]

        def k12_draft_probs(prefix: list[int]) -> tuple[list[float], int]:
            p4 = k4_probs(prefix)
            h = (sum((i + 1) * t for i, t in enumerate(prefix[-4:])) * 2654435761) & 0xFFFFFFFF
            if peaked:
                # 80% sharp agreement (k=1), 20% mild divergence (k=2)
                noise_scale = 0.02 if (h % 5) != 0 else 0.55
                loop_depth = 1 if (h % 5) != 0 else 2
            else:
                noise_scale = 0.08 if (h & 3) != 0 else 0.45
                loop_depth = 1 if (h & 3) != 0 else 2
            q = []
            s = h ^ 0x9E3779B9
            for pv in p4:
                s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
                u = ((s >> 16) / 65535.0) * noise_scale
                q.append(max(1e-6, pv + u))
            z = sum(q)
            return [x / z for x in q], loop_depth

        def draft_fn(prefix: list[int], k_budget: int) -> tuple[list[int], int]:
            cur = list(prefix)
            out: list[int] = []
            used_depth = 1
            for _ in range(k_budget):
                q, depth = k12_draft_probs(cur)
                used_depth = max(used_depth, depth)
                tok = max(range(vocab), key=lambda v: q[v])
                out.append(tok)
                cur.append(tok)
            return out, used_depth

        def verify_fn(prefix: list[int], drafts: list[int]) -> list[list[float]]:
            out = []
            cur = list(prefix)
            out.append(k4_probs(cur))
            for d in drafts:
                cur.append(d)
                out.append(k4_probs(cur))
            return out

        return k4_probs, draft_fn, verify_fn

    def _run_greedy_suite(peaked: bool, n_prompts: int, gen_len: int) -> dict[str, Any]:
        k4_probs, draft_fn, verify_fn = _make_target_and_draft(peaked)
        dr = Dory2SuffixA4Drafter(max_tokens=4096, ptr_dim=64, ptr_window=128)
        gt = OneBitExitGate(margin_threshold=1.8, k_min=1, k_max=6, initial_k=4)
        sc = Dory2LoopDraftScheduler(dr, gt, default_k=4, min_sam_len=3)
        mismatches = 0
        total_toks = 0
        for p_idx in range(n_prompts):
            # Include repeating structural motif in peaked prompts so SAM engages realistically
            base = [(p_idx * 7 + j * 3) % vocab for j in range(8)]
            prompt = (base + base[:4]) if peaked else [(p_idx * 7 + j * 3) % vocab for j in range(12)]
            ref = list(prompt)
            for _ in range(gen_len):
                probs = k4_probs(ref)
                ref.append(max(range(vocab), key=lambda v: probs[v]))
            spec = sc.generate_greedy(prompt, gen_len, draft_fn, verify_fn)
            _require(len(spec) == len(ref), "Generated length mismatch")
            for a, b in zip(ref, spec):
                if a != b:
                    mismatches += 1
            total_toks += gen_len
        dr.close()
        _require(mismatches == 0, f"Greedy speculation (peaked={peaked}) had {mismatches} mismatches!")
        return {
            "tokens_verified": total_toks,
            "mismatches": mismatches,
            "accept_rate": round(sc.total_accepted / max(sc.total_proposed, 1), 4),
            "verify_call_reduction_x": round(total_toks / max(sc.total_verify_calls, 1), 3),
            "sam_hits": sc.sam_hits,
        }

    greedy_realistic = _run_greedy_suite(peaked=True, n_prompts=100, gen_len=64)
    greedy_adversarial = _run_greedy_suite(peaked=False, n_prompts=100, gen_len=64)
    _require(greedy_realistic["sam_hits"] > 0 and greedy_realistic["verify_call_reduction_x"] > 2.0, f"Expected real SAM+loop speedup: {greedy_realistic}")

    # Forced rejection at every offset r in {0, 1, 2, 3, 4(all-accept)} across k=4 drafts
    k4_p, _, ver_fn = _make_target_and_draft(peaked=True)
    forced_mismatches = 0
    for force_offset in range(5):
        prompt = [5, 11, 17, 23, 29, 31, 37, 41]
        ref = list(prompt)
        for _ in range(32):
            p = k4_p(ref)
            ref.append(max(range(vocab), key=lambda v: p[v]))

        def _forced_draft(prefix: list[int], k_budget: int, _off: int = force_offset) -> tuple[list[int], int]:
            cur = list(prefix)
            out: list[int] = []
            for j in range(k_budget):
                p = k4_p(cur)
                t_tok = max(range(vocab), key=lambda v: p[v])
                if j == _off:
                    t_tok = (t_tok + 1) % vocab  # deliberately corrupt exact offset j!
                out.append(t_tok)
                cur.append(t_tok)
            return out, 1

        dr_f = Dory2SuffixA4Drafter(max_tokens=1024, ptr_dim=64, ptr_window=128)
        gt_f = OneBitExitGate(margin_threshold=1.8, k_min=4, k_max=4, initial_k=4)
        sc_f = Dory2LoopDraftScheduler(dr_f, gt_f, default_k=4, min_sam_len=999)
        spec_f = sc_f.generate_greedy(prompt, 32, _forced_draft, ver_fn)
        dr_f.close()
        if spec_f != ref:
            forced_mismatches += 1
    _require(forced_mismatches == 0, f"Forced-offset rejection test failed: {forced_mismatches}")

    # 5. Exact stochastic rejection sampling: analytic + coupled + Monte Carlo verification
    rng_an = random.Random(33904)
    max_analytic_tv = 0.0
    for case in range(50):
        raw_p = [rng_an.random() ** 2 for _ in range(vocab)]
        raw_q = [rng_an.random() ** 2 for _ in range(vocab)]
        if case % 5 == 0:
            # Force exact zeros in q on live support of p (edge case!)
            for idx in range(0, vocab, 4):
                raw_q[idx] = 0.0
        sp = sum(raw_p)
        sq = sum(raw_q)
        p_vec = [v / sp for v in raw_p]
        q_vec = [v / sq for v in raw_q]
        marg = exact_rejection_marginal(p_vec, q_vec)
        tv = 0.5 * sum(abs(a - b) for a, b in zip(marg, p_vec))
        if tv > max_analytic_tv:
            max_analytic_tv = tv
    _require(max_analytic_tv < 1e-14, f"Analytic rejection marginal TV too high: {max_analytic_tv}")

    # Monte Carlo empirical distribution check (100,000 draws, V=8)
    p_mc = [0.35, 0.22, 0.15, 0.10, 0.08, 0.05, 0.03, 0.02]
    q_mc = [0.10, 0.30, 0.25, 0.05, 0.15, 0.00, 0.10, 0.05]  # includes q[5]=0 while p[5]=0.05!
    counts = [0] * 8
    rng_mc = random.Random(33905)
    n_draws = 100000
    dummy_bonus = [1.0] + [0.0] * 7
    for _ in range(n_draws):
        # Sample draft from q_mc
        u = rng_mc.random()
        cdf = 0.0
        d_tok = 7
        for i, qv in enumerate(q_mc):
            cdf += qv
            if u < cdf:
                d_tok = i
                break
        res = verify_draft_stochastic([d_tok], [q_mc], [p_mc, dummy_bonus], rng_mc)
        counts[res.emitted_tokens[0]] += 1

    emp = [c / n_draws for c in counts]
    mc_tv = 0.5 * sum(abs(a - b) for a, b in zip(emp, p_mc))
    chi2 = sum(((c - n_draws * p) ** 2) / (n_draws * p) for c, p in zip(counts, p_mc))
    _require(mc_tv < 0.006 and chi2 < 22.0, f"Stochastic rejection MC mismatch: TV={mc_tv}, chi2={chi2}")

    # Coupled zero-divergence test (when q == p, every draft token is accepted with prob 1!)
    rng_cp = random.Random(33906)
    coupled_rejects = 0
    for _ in range(512):
        # Sample from p_mc, verify with target == p_mc
        u = rng_cp.random()
        cdf = 0.0
        d_tok = 7
        for i, pv in enumerate(p_mc):
            cdf += pv
            if u < cdf:
                d_tok = i
                break
        res = verify_draft_stochastic([d_tok], [p_mc], [p_mc, p_mc], rng_cp)
        if res.accepted_draft_count != 1 or res.emitted_tokens[0] != d_tok:
            coupled_rejects += 1
    _require(coupled_rejects == 0, f"Coupled q==p test had {coupled_rejects} rejects")

    return {
        "wb_identity_pairs_verified": wb_checked,
        "margin_only_acc": round(acc_margin, 4),
        "1bit_sign_acc": round(acc_1bit, 4),
        "1bit_lift_pp": round((acc_1bit - acc_margin) * 100.0, 2),
        "mean_k_margin": round(k_sum_margin / n_traj, 3),
        "mean_k_1bit": round(k_sum_1bit / n_traj, 3),
        "law5_serial_dp_k_low_alpha": k_serial,
        "greedy_realistic_structured": greedy_realistic,
        "greedy_adversarial_rejection_stress": greedy_adversarial,
        "greedy_forced_reject_all_offsets_0_to_4_mismatches": forced_mismatches,
        "stochastic_analytic_max_tv": max_analytic_tv,
        "stochastic_mc_draws": n_draws,
        "stochastic_mc_tv": round(mc_tv, 6),
        "stochastic_mc_chi2_df7": round(chi2, 4),
        "stochastic_coupled_q_eq_p_rejects": coupled_rejects,
    }


def check_twcr_v1_piano_roll() -> dict[str, Any]:
    """Verify TWCR-v1 relu^2 XOR Piano-Roll on exact Dory 2.0 23-layer x 96-tile grid."""
    n_layers, n_tiles = 23, 96
    n_cols = n_layers * n_tiles  # 2,208 tiles
    n_frames = 256
    rng = random.Random(33907)
    roll = TWCRv1PianoRoll(n_layers=n_layers, n_tiles=n_tiles)

    # 3 distinct domains switching at t = 64, 128, 192 (~10% sparse relu^2 active tiles!)
    domain_sets = []
    for d in range(4):
        active_pool = list(range((d * 500) % n_cols, ((d * 500) % n_cols) + 450))
        domain_sets.append([x % n_cols for x in active_pool])

    for t in range(n_frames):
        dom = t // 64
        pool = domain_sets[dom]
        bits = [0] * n_cols
        # Pick ~10% active tiles primarily from current domain pool
        chosen = rng.sample(pool, 200)
        for idx in chosen:
            bits[idx] = 1
        # Add small background noise (20 tiles)
        for idx in rng.sample(range(n_cols), 20):
            bits[idx] = 1
        roll.record_frame(bits)

    # Round-trip encode/decode BOTH flags.bit0 = 0 (default) AND flags.bit0 = 1 (XOR)
    blob_raw = roll.encode_wire(use_xor_plane=False)
    blob_xor = roll.encode_wire(use_xor_plane=True)
    dec_raw = TWCRv1PianoRoll.decode_wire(blob_raw)
    dec_xor = TWCRv1PianoRoll.decode_wire(blob_xor)
    _require(dec_raw.frames_u64 == roll.frames_u64, "TWCR-v1 raw decode bit error!")
    _require(dec_xor.frames_u64 == roll.frames_u64, "TWCR-v1 xor decode bit error!")
    _require(len(blob_raw) < len(blob_xor), "Expected: raw WBR-8 < 1-tok XOR on sparse p=10%")

    # Windowed 8-token OR-envelope XOR+POPCNT boundary detection vs shuffled decoy
    flux = roll.window_or_xor_flux(window=8)
    interior = flux[16 : n_frames - 16]
    mean_f = statistics.mean(interior)
    std_f = max(statistics.pstdev(interior), 1e-6)
    z_boundaries = [round((flux[b] - mean_f) / std_f, 3) for b in (64, 128, 192)]
    _require(all(z > 2.5 for z in z_boundaries), f"TWCR-v1 missed domain boundary: Z={z_boundaries}")

    # Cross-loop XOR ratio sanity
    r_same = roll.loop_xor_ratio(roll.frames_u64[10], roll.frames_u64[10])
    r_cross = roll.loop_xor_ratio(roll.frames_u64[10], roll.frames_u64[80])
    _require(r_same == 0.0 and r_cross > 0.08, f"Unexpected loop XOR ratios: {r_same}, {r_cross}")

    fp32_bytes = n_frames * n_cols * 4
    return {
        "n_layers": n_layers,
        "n_tiles": n_tiles,
        "n_frames": n_frames,
        "raw_wire_bytes": len(blob_raw),
        "raw_bytes_per_tok": round(len(blob_raw) / n_frames, 2),
        "xor_wire_bytes": len(blob_xor),
        "xor_expansion_ratio": round(len(blob_xor) / len(blob_raw), 4),
        "compression_vs_fp32": round(fp32_bytes / len(blob_raw), 2),
        "decode_bit_errors": 0,
        "boundary_z_scores_64_128_192": z_boundaries,
        "cross_loop_xor_same": r_same,
        "cross_loop_xor_cross_domain": round(r_cross, 4),
    }


def benchmark_cpu_draft_latency(n_tokens: int = 10000) -> dict[str, Any]:
    """Measure real p50/p95/p99 CPU latency (us/step) on multi-KB code/math token stream."""
    rng = random.Random(33908)
    # Build realistic 10,000-token multi-domain code + math + JSON stream (vocab 0..131,071)
    code_snips = [
        [1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211],
        [45001, 45002, 45003, 1200, 1201, 45006, 45007, 45008, 45009],
        [98000, 98001, 98002, 98003, 98004, 98005, 98006, 98007, 98008, 98009],
        [130900, 130901, 130902, 130903, 130904, 130905],
    ]
    stream: list[int] = []
    while len(stream) < n_tokens:
        r = rng.random()
        if r < 0.45:
            stream.extend(code_snips[rng.randrange(len(code_snips))])
        elif r < 0.75 and len(stream) > 64:
            pos = rng.randint(0, len(stream) - 16)
            stream.extend(stream[pos : pos + 12])
        else:
            stream.extend(rng.randint(0, 131071) for _ in range(8))
    stream = stream[:n_tokens]

    drafter = Dory2SuffixA4Drafter(max_tokens=n_tokens + 64, ptr_dim=64, ptr_window=128)
    # Warmup 512 tokens
    for tok in stream[:512]:
        drafter.step_raw_fast(tok, draft_k=4, min_sam_len=2, shortlist_k=8)
    drafter.reset()

    # Measure 0: Pure SAM + A4 index append only (commit path)
    lat_append_us: list[float] = []
    for tok in stream:
        t0 = time.perf_counter_ns()
        drafter.append(tok)
        t1 = time.perf_counter_ns()
        lat_append_us.append((t1 - t0) / 1000.0)

    # Measure 1: Zero-allocation hot path step_raw_fast() (append + SAM + Daughter A4 + Tier-1)
    drafter.reset()
    lat_fast_us: list[float] = []
    for tok in stream:
        t0 = time.perf_counter_ns()
        drafter.step_raw_fast(tok, draft_k=4, min_sam_len=2, shortlist_k=8)
        t1 = time.perf_counter_ns()
        lat_fast_us.append((t1 - t0) / 1000.0)

    # Measure 2: Full Python object-returning step()
    drafter.reset()
    lat_full_us: list[float] = []
    sam_hit_steps = 0
    for tok in stream:
        t0 = time.perf_counter_ns()
        prop = drafter.step(tok, draft_k=4, min_sam_len=2, shortlist_k=8)
        t1 = time.perf_counter_ns()
        lat_full_us.append((t1 - t0) / 1000.0)
        if prop.sam_match_len >= 2:
            sam_hit_steps += 1

    drafter.close()

    def _stats(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        n = len(s)
        return {
            "mean_us": round(sum(s) / n, 3),
            "p50_us": round(s[int(0.50 * (n - 1))], 3),
            "p95_us": round(s[int(0.95 * (n - 1))], 3),
            "p99_us": round(s[int(0.99 * (n - 1))], 3),
            "max_us": round(s[-1], 3),
        }

    append_stats = _stats(lat_append_us)
    fast_stats = _stats(lat_fast_us)
    full_stats = _stats(lat_full_us)
    _require(fast_stats["p95_us"] < 50.0, f"Kill gate failed: fast p95={fast_stats['p95_us']} us >= 50 us")
    _require(full_stats["p95_us"] < 50.0, f"Kill gate failed: full p95={full_stats['p95_us']} us >= 50 us")

    return {
        "n_tokens": n_tokens,
        "sam_hit_rate_ge2": round(sam_hit_steps / n_tokens, 4),
        "append_only": append_stats,
        "step_raw_fast": fast_stats,
        "step_full_python": full_stats,
        "kill_gate_p95_lt_50us": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU R4 verification & latency bench for Dory 2.0 4B engines")
    parser.add_argument("--headers", nargs="+", type=Path, default=[Path(__file__).with_name("dory2_tensor_shapes.json")],
                        help="Override the bundled tensor shapes with safetensors header JSON files")
    parser.add_argument("--out-r4", type=Path, required=True, help="Output path for deterministic R4 JSON")
    parser.add_argument("--out-bench", type=Path, default=None, help="Optional output path for live latency JSON")
    args = parser.parse_args()

    workdir = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    r4_report = {
        "schema": "dory2.sm86_kernels.cpu_r4.v1",
        "hygiene": check_ast_and_hygiene(workdir),
        "dory2_shapes": extract_shapes_from_headers(list(args.headers)),
        "w4a16_cpu_math_and_equivariance": check_w4a16_cpu_math_and_equivariance(),
        "suffix_and_daughter_a4": check_suffix_and_daughter_a4(),
        "one_bit_exit_and_loop_draft": check_one_bit_exit_and_lossless_loop_draft(),
        "twcr_v1_piano_roll": check_twcr_v1_piano_roll(),
    }

    args.out_r4.write_text(json.dumps(r4_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.out_bench is not None:
        bench = benchmark_cpu_draft_latency(n_tokens=10000)
        args.out_bench.write_text(json.dumps(bench, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(bench, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
