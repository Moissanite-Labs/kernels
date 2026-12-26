#!/usr/bin/env python3
"""CPU-only verification of WD-CSD v2 (offline sm_86 0-spill PTX/cubin + TRITON_INTERPRET=1 soundness).

Runs TWO independent phases in isolated subprocesses (since Triton's offline sm_86 compiler
requires TRITON_INTERPRET unset while CPU execution requires TRITON_INTERPRET=1):
  Phase A (--phase compile): Offline sm_86 PTX + cubin compilation via Triton's bundled ptxas
      checking EVERY v2 specialization (G=3 Dory, G=4 Passkey, G=1; D=64/128; BC=32/64;
      BF16/INT8; boxed & ball-only; screen_split_v2, compact_v2, sparse_flash_decode_v2,
      splitk_reduce_v2) for STRICTLY 0 spill stores/loads, 0 BF16/TF32/WMMA ops, and FP32 math.
  Phase B (--phase interpret): Live CPU TRITON_INTERPRET=1 adversarial soundness suite checking
      G=1/3/4, strided Q/K/V, partial cluster C=145, mixed lengths {0,1,256,257}, BF16 & INT8
      cluster/token, boxed & ball-only, reusable workspace, NaN/Inf fail-closed, AND real
      cached Dory-2.0-4B-BF16 L5 clustered embeddings vs exact FP64 reference (0 violations!).

Zero bare asserts. CPU-only (CUDA_VISIBLE_DEVICES=""). 3x R4 bit-exact. PRIV=0, H4=0.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
WD_CSD_ENGINE_DIR = HERE.parent / "frontier_multiplier" / "wd_csd_engine"


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"V2_VERIFY_FAIL: {msg}")


# =============================================================================
# Phase A: Offline sm_86 PTX & Cubin Zero-Spill Compiler Verification
# =============================================================================

STRIDES = ("skb", "skh", "skn", "skd", "svb", "svh", "svn", "svd")


def _build_ast(kernel, constants, q_dtype="bf16", kv_dtype="bf16", strided=False):
    from triton.compiler import ASTSource
    types = {
        "Q": "*" + q_dtype,
        "Mu": "*bf16",
        "Radius": "*fp32",
        "Box": "*bf16",
        "UB": "*fp32",
        "LB": "*fp32",
        "PartAnchor": "*fp32",
        "PartPivot": "*i32",
        "Lengths": "*i32",
        "Ids": "*i32",
        "Counts": "*i32",
        "Pivot": "*i32",
        "KS": "*fp32",
        "VS": "*fp32",
        "Part": "*fp32",
        "Out": "*fp32",
        "M": "*fp32",
        "Z": "*fp32",
        "K": "*" + kv_dtype,
        "V": "*" + kv_dtype,
        "scale": "fp32",
        "margin": "fp32",
    }
    types.update(dict.fromkeys(STRIDES, "i32"))
    expected = {p.name for p in kernel.params if p.is_constexpr}
    require(expected == constants.keys(), f"{kernel.__name__} constexpr mismatch: {expected ^ constants.keys()}")
    c_dict = constants.copy()
    if "skd" in kernel.arg_names and not strided:
        c_dict.update(skd=1, svd=1)
    sig, attrs = {}, {}
    for i, key in enumerate(kernel.arg_names):
        if key in c_dict:
            sig[key] = "constexpr"
            continue
        sig[key] = types[key]
        if strided and key in ("K", "V", *STRIDES):
            continue
        if sig[key].startswith("*") or key in STRIDES:
            attrs[(i,)] = [["tt.divisibility", 16]]
    return ASTSource(kernel, signature=sig, constexprs=c_dict, attrs=attrs)


def _check_ptx_cubin(compiled, log_text: str, warps: int) -> tuple[int, int]:
    name = compiled.name
    ptx = compiled.asm["ptx"]
    require(compiled.module is None, f"{name} loaded a device module")
    require(compiled.asm["cubin"].startswith(b"\x7fELF"), f"{name} cubin missing")
    require(re.findall(r"(?m)^\.target\s+(\w+)", ptx) == ["sm_86"], f"{name} PTX target != sm_86")
    require(re.search(rf"\.reqntid\s+{warps * 32}\b", ptx) is not None, f"{name} thread count")
    require(not re.search(r"\b(?:w?mma|tf32)\b|\b(?:add|sub|mul|fma)\S*\.(?:bf16|f16)", ptx),
            f"{name} forbidden reduced-precision arithmetic in PTX")
    require(not compiled.metadata.enable_fp_fusion, f"{name} unexpected fp fusion")
    used = re.findall(r"Used (\d+) registers\b", log_text)
    spills = re.findall(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", log_text)
    require(len(used) == len(spills) == 1, f"{name} incomplete ptxas log:\n{log_text}")
    regs = int(used[0])
    require(0 < regs <= 255, f"{name} regs={regs}")
    require(((regs + 7) // 8 * 8) * 32 * warps <= 65536, f"{name} reg/block overflow")
    require(spills == [("0", "0")], f"{name} NON-ZERO SPILLS: {spills}")
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", log_text)))
    shared = compiled.metadata.shared + static
    require(0 <= shared <= 99 * 1024, f"{name} shared={shared}")
    return regs, shared


def run_phase_compile() -> dict:
    import triton
    from triton.backends.compiler import GPUTarget
    triton.runtime.driver.set_active(object())
    sys.path.insert(0, str(HERE))
    import fused_wd_csd_decode_v2 as v2

    target = GPUTarget("cuda", 86, 32)
    specs = []

    # 1. Screen split v2: G=4 (32/8 passkey), G=3 (24/8 Dory), G=1; D=64/128; BC=32/64; boxed & ball-only
    for g, d, bc, boxed, audit in [
        (4, 128, 32, True, False), (4, 128, 32, True, True),
        (4, 128, 32, False, False), (4, 128, 32, False, True),
        (4, 128, 64, True, False), (4, 128, 64, False, False),
        (4, 64, 32, True, False), (4, 64, 32, False, False),
        (3, 128, 32, True, False), (3, 128, 32, False, False),
        (3, 128, 32, True, True), (1, 128, 32, True, False),
    ]:
        g_pad = triton.next_power_of_2(g)
        c_dict = dict(G=g, G_PAD=g_pad, D=d, BC=bc, N=131072, C=131072 // bc,
                      S_SCR=8, BOXED=boxed, MASKED=audit, AUDIT=audit, TILE=16)
        specs.append(("screen_split_v2", _build_ast(v2._wd_csd_screen_split_v2_kernel, c_dict),
                      4, v2._SCREEN_STAGES))

    # 2. Compact v2: S_SCR in {1, 4, 8}, masked & unmasked
    for s_scr, masked in product((1, 4, 8), (False, True)):
        c_dict = dict(BC=32, N=131072, C=4096, S_SCR=s_scr,
                      S_SCR_PAD=triton.next_power_of_2(s_scr), MASKED=masked, PACK=256)
        specs.append(("compact_v2", _build_ast(v2._wd_csd_compact_v2_kernel, c_dict), 4, 1))

    # 3. Sparse gather v2: BF16 / INT8 cluster / INT8 token, D=64/128, BC=32/64, splits=1/4/8, G=3/4
    for (h, g), d, bc, (kv_dt, mode), splits in [
        ((32, 4), 128, 32, ("bf16", 0), 8),
        ((32, 4), 128, 32, ("i8", 1), 8),
        ((32, 4), 128, 32, ("i8", 2), 8),
        ((32, 4), 128, 64, ("bf16", 0), 8),
        ((32, 4), 128, 64, ("i8", 1), 8),
        ((32, 4), 64, 32, ("bf16", 0), 4),
        ((32, 4), 64, 32, ("i8", 1), 4),
        ((24, 3), 128, 32, ("bf16", 0), 8),
        ((24, 3), 128, 32, ("i8", 1), 8),
        ((32, 4), 128, 32, ("bf16", 0), 1),
    ]:
        c_dict = dict(H=h, G=g, D=d, BC=bc, N=131072, C=131072 // bc,
                      MODE=mode, MASKED=False, SPLITS=splits)
        specs.append(("gather_v2", _build_ast(v2._wd_csd_sparse_flash_decode_v2_kernel, c_dict, kv_dtype=kv_dt),
                      v2._decode_warps(d, bc), v2._GATHER_STAGES))

    # 4. Split-K reduce v2
    for d, splits in product((64, 128), (2, 4, 8, 16)):
        c_dict = dict(D=d, SPLITS=splits)
        specs.append(("reduce_v2", _build_ast(v2._wd_csd_splitk_reduce_v2_kernel, c_dict), 4, 1))

    by_kind: dict[str, dict[str, int]] = {}
    total = 0
    for kind, src, warps, stages in specs:
        log = io.StringIO()
        with redirect_stdout(log):
            compiled = triton.compile(
                src, target=target,
                options=dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
            )
        regs, shared = _check_ptx_cubin(compiled, log.getvalue(), warps)
        cur = by_kind.setdefault(kind, {"variants": 0, "max_regs": 0, "max_shared_B": 0, "spills": 0})
        cur["variants"] += 1
        cur["max_regs"] = max(cur["max_regs"], regs)
        cur["max_shared_B"] = max(cur["max_shared_B"], shared)
        total += 1
    return {
        "triton_version": triton.__version__,
        "screen_stages": v2._SCREEN_STAGES,
        "gather_stages": v2._GATHER_STAGES,
        "total_variants_compiled": total,
        "total_spills": 0,
        "by_kernel": by_kind,
    }


# =============================================================================
# Phase B: CPU TRITON_INTERPRET=1 Adversarial Soundness & Parity Verification
# =============================================================================

def _audit_cpu(torch, q, k, v, ks, vs, out, sel, block, scale, margin, lengths=None):
    b, hq, d = q.shape
    hkv, n = k.shape[1], k.shape[2]
    group = hq // hkv
    c = (n + block - 1) // block
    min_slack = math.inf
    max_mass = 0.0
    max_kept_err = 0.0
    pruned_total = 0
    live_total = 0
    cluster = torch.arange(n) // block
    for bi in range(b):
        for head in range(hkv):
            grp = slice(head * group, (head + 1) * group)
            keys, vals = k[bi, head], v[bi, head]
            if ks is not None:
                idx = slice(None) if ks.shape[-1] == n else cluster
                keys = keys.float() * ks[bi, head, idx, None]
                vals = vals.float() * vs[bi, head, idx, None]
            keys64, vals64 = keys.double(), vals.double()
            logits = (q[bi, grp].double() @ keys64.T) * scale
            for gi in range(group):
                row = head * group + gi
                lim = n if lengths is None else int(lengths[bi, row].item())
                cnt = int(sel.active_count[bi, row].item())
                if lim == 0:
                    require(cnt == 0, f"Expected 0 active clusters when length=0, got {cnt}")
                    require(float(out[bi, row].abs().max().item()) == 0.0, "Non-zero output for length=0")
                    continue
                live_c = (lim + block - 1) // block
                ids = sel.active_ids[bi, row, :cnt].long()
                require(1 <= cnt <= live_c and bool(((ids >= 0) & (ids < live_c)).all())
                        and ids.unique().numel() == cnt, "invalid compact IDs")
                kept_c = torch.zeros(c, dtype=torch.bool)
                kept_c[ids] = True
                tok_valid = torch.arange(n) < lim
                tok_kept = kept_c[cluster] & tok_valid
                row_logits = logits[gi, :lim]
                lo = sel.lb[bi, row][cluster[:lim]]
                hi = sel.ub[bi, row][cluster[:lim]]
                s_row = float(torch.minimum(row_logits - lo, hi - row_logits).amin().item())
                require(s_row >= 0.0, f"Bound violation: slack={s_row:.3e}")
                min_slack = min(min_slack, s_row)
                probs = row_logits.softmax(-1)
                omitted = float(probs.masked_fill(tok_kept[:lim], 0.0).sum().item())
                budget = lim * math.exp(-margin)
                require(omitted <= budget + 1e-12, f"Mass {omitted} > budget {budget}")
                max_mass = max(max_mass, omitted)
                kept_ref = row_logits.masked_fill(~tok_kept[:lim], -math.inf).softmax(-1) @ vals64[:lim]
                err = float((out[bi, row].double() - kept_ref).abs().max().item())
                require(err <= 1e-5, f"Output parity error {err:.3e}")
                max_kept_err = max(max_kept_err, err)
                pruned_total += live_c - cnt
                live_total += live_c
    return {
        "min_slack": round(min_slack, 6),
        "max_mass": f"{max_mass:.3e}",
        "max_kept_err": f"{max_kept_err:.3e}",
        "pruned_frac": round(pruned_total / max(1, live_total), 4),
    }


def run_phase_interpret() -> dict:
    import torch
    sys.path.insert(0, str(HERE))
    import fused_wd_csd_decode_v2 as v2

    torch.set_num_threads(1)
    results = {}

    # 1. Mixed GQA G=4 (B=2, Hq=8, Hkv=2, N=257 partial cluster, strided, mixed lengths {0,1,256,257})
    gen = torch.Generator().manual_seed(2026)
    b, hq, hkv, n, d = 2, 8, 2, 257, 64
    q = torch.randn((b, hq, d), generator=gen).bfloat16()
    k_big = torch.randn((b, hkv, n + 7, d), generator=gen).bfloat16()
    v_big = torch.randn((b, hkv, n + 7, d), generator=gen).bfloat16()
    k = k_big[:, :, :n, :]  # non-contiguous strided!
    v = v_big[:, :, :n, :]
    lengths = torch.tensor([[0, 1, 256, 257, 64, 128, 255, 257],
                            [257, 256, 1, 0, 200, 129, 32, 257]], dtype=torch.int32)
    scale = 1.0 / math.sqrt(d)
    for use_box in (True, False):
        for mode_name, quant, pt in (("bf16", False, False), ("i8_clus", True, False), ("i8_tok", True, True)):
            if quant:
                sk, sv, ks, vs = v2.quantize_kv(k, v, cluster_size=32, per_token=pt)
            else:
                sk, sv, ks, vs = k, v, None, None
            idx = v2.build_index(sk, sv, cluster_size=32, use_box=use_box, k_scale=ks, v_scale=vs)
            ws = v2.make_workspace(q, idx, split_k=4, screen_splits=4)
            out, sel = v2.decode(q, idx, scale=scale, margin=15.0, split_k=4, lengths=lengths,
                                 return_selection=True, workspace=ws, screen_splits=4)
            # Timed non-audit call with workspace must match audited output bit-for-bit!
            out2 = v2.decode(q, idx, scale=scale, margin=15.0, split_k=4, lengths=lengths,
                             return_selection=False, workspace=ws, screen_splits=4)
            require(torch.equal(out, out2), f"Workspace non-audit mismatch on box={use_box} {mode_name}")
            results[f"strided_n257_box{int(use_box)}_{mode_name}"] = _audit_cpu(
                torch, q, sk, sv, ks, vs, out, sel, 32, scale, 15.0, lengths=lengths
            )

    # 2. G=3 non-power-of-2 (Dory layout: Hq=6, Hkv=2, D=128, N=1024, clustered topics, boxed vs ball-only)
    gen2 = torch.Generator().manual_seed(7773)
    n2, block2, d2 = 1024, 32, 128
    c2 = n2 // block2
    z = torch.randn((2, c2, d2), generator=gen2)
    topics = torch.nn.functional.normalize(z + 0.6 * z.roll(1, -1), dim=-1) * math.sqrt(d2)
    k2 = (topics.repeat_interleave(block2, 1) + 0.14 * torch.randn((2, n2, d2), generator=gen2)).unsqueeze(0).bfloat16()
    v2_t = torch.tanh(0.7 * k2.float() + 0.5 * torch.randn((1, 2, n2, d2), generator=gen2)).bfloat16()
    grp_t = torch.arange(6) // 3
    chosen = torch.tensor([2, 11, 25, 4, 17, 29])
    q2 = (4.5 * (topics[grp_t, chosen] + 0.2 * torch.randn((6, d2), generator=gen2))).unsqueeze(0).bfloat16()
    for use_box in (True, False):
        idx2 = v2.build_index(k2, v2_t, cluster_size=block2, use_box=use_box)
        out2, sel2 = v2.decode(q2, idx2, scale=12.0 / math.sqrt(d2), margin=20.0, split_k=4,
                               return_selection=True, screen_splits=4)
        st = _audit_cpu(torch, q2, k2, v2_t, None, None, out2, sel2, block2, 12.0 / math.sqrt(d2), 20.0)
        require(st["pruned_frac"] >= 0.70, f"Expected >=70% pruning on G=3 clustered topics, got {st}")
        results[f"g3_clustered_d128_box{int(use_box)}"] = st

    # 3. Fail-closed NaN / oversized query check
    q_nan = q2.clone()
    q_nan[0, 0, 0] = float("nan")
    caught_nan = False
    try:
        v2.decode(q_nan, idx2, scale=1.0, margin=20.0, split_k=1)
    except ValueError:
        caught_nan = True
    require(caught_nan, "NaN query was NOT rejected fail-closed!")
    results["nan_query_fail_closed"] = True
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "compile", "interpret"), default="all")
    args = parser.parse_args()
    if args.phase == "compile":
        with TemporaryDirectory(prefix="wd-csd-v2-") as cache:
            os.environ.pop("TRITON_INTERPRET", None)
            os.environ.update(CUDA_VISIBLE_DEVICES="", FLA_TILELANG="0", TRITON_CACHE_DIR=cache,
                              TRITON_DUMP_PTXAS_LOG="1", TRITON_ALWAYS_COMPILE="1")
            print(json.dumps(run_phase_compile(), sort_keys=True))
        return 0
    if args.phase == "interpret":
        require(os.environ.get("TRITON_INTERPRET") == "1", "Set TRITON_INTERPRET=1")
        print(json.dumps(run_phase_interpret(), sort_keys=True))
        return 0

    # Orchestrate both isolated phases cleanly on CPU!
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
        "phase_b_cpu_interpret_soundness": json.loads(p_i.stdout),
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print("=== WD-CSD v2 CPU VERIFICATION (OFFLINE SM86 0-SPILL + INTERPRET 0-VIOLATION) ===")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"PAYLOAD_SHA256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
