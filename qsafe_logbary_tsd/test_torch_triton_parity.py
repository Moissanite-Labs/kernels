"""Lightweight PyTorch CPU + optional CUDA Triton parity suite (<128 MiB RAM).

Verifies:
1. Bit-exact parity between pure-Python round_bf16_bits and torch.bfloat16 across edge cases.
2. Zero-ULP permutation & split invariance of qsafe_int64_row_reduce_torch and
   qsafe_logprob_tsd_torch (r_t == 1.0, ESS == 1.0000) on CPU and (when enabled) CUDA Triton.
3. Exact 0-bpw k_bias gauge-shift cure (<1e-6 vs exact, curing 5376/8023 naive corruption and
   eliminating BF16 constant-anchor error) on CPU PyTorch and CUDA Triton.
4. Fail-closed RoPELinearBranchObstructionError enforcement on tensor paths.
5. Clean GPU teardown (torch.cuda.memory_allocated() == 0).

Zero bare asserts. Pass --cuda to run micro-tensor CUDA Triton tests (only when GPU is idle).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402

from qsafe_logbary_tsd.detreduce_tsd import (  # noqa: E402
    max_ulp_diff_fp32,
    round_bf16_bits,
)
from qsafe_logbary_tsd.log_barycenter_kbias import (  # noqa: E402
    RoPELinearBranchObstructionError,
    qsafe_hybrid_ark_kbias_attention,
)
from qsafe_logbary_tsd.triton_kernels import (  # noqa: E402
    has_triton_cuda,
    qsafe_int64_row_reduce_torch,
    qsafe_log_barycenter_kbias_merge_torch,
    qsafe_logprob_tsd_torch,
    qsafe_segmented_reduce_torch,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"TORCH_TRITON_PARITY_FAIL: {msg}")


def _verify_bf16_bit_parity_cpu() -> dict[str, object]:
    """Verify pure-Python round_bf16_bits matches torch.bfloat16 bit-for-bit."""
    test_vals = [
        0.0,
        1.0,
        -1.0,
        1.0 + 1.0 / 256.0,
        129.0 / 128.0 + 1.0 / 256.0,
        1.0 / 3.0,
        2.0 / 3.0,
        math.ldexp(1.0, -133),
        math.ldexp(1.0, -134),
        math.ldexp(1.5, -133),
        3.141592653589793,
        -256.5,
        1024.0,
    ]
    # Add all 128 unit-binade values plus midpoints
    for i in range(128):
        v = (128 + i) / 128.0
        test_vals.append(v)
        test_vals.append(v + 1.0 / 256.0)

    t = torch.tensor(test_vals, dtype=torch.float32).to(torch.bfloat16)
    torch_bits = t.view(torch.uint16).tolist()
    for v, tb in zip(test_vals, torch_bits):
        # Round from fp32 value to match torch float32->bfloat16 conversion
        v32 = float(torch.tensor(v, dtype=torch.float32).item())
        pb = round_bf16_bits(v32)
        _check(pb == int(tb), f"bf16 bit mismatch for {v32}: py=0x{pb:04x} vs torch=0x{int(tb):04x}")
    return {"pass": True, "values_checked": len(test_vals)}


def _run_device_suite(device: torch.device, use_triton: bool) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(20261208)

    # 1. Zero-ULP DetReduce-TSD row reduction across splits & column permutations
    x_cpu = torch.randn((16, 256), generator=gen, dtype=torch.float32) * 3.0
    x = x_cpu.to(device)
    ref_sum = qsafe_int64_row_reduce_torch(x, n_splits=1, use_triton=use_triton)
    max_split_diff = 0.0
    for sp in (2, 4, 8):
        cur = qsafe_int64_row_reduce_torch(x, n_splits=sp, use_triton=use_triton)
        diff = float((ref_sum - cur).abs().max().item())
        if diff > max_split_diff:
            max_split_diff = diff
    _check(max_split_diff == 0.0, f"split diff != 0 on {device}: {max_split_diff}")

    perm_idx = torch.randperm(256, generator=gen).to(device)
    x_perm = x[:, perm_idx].contiguous()
    perm_sum = qsafe_int64_row_reduce_torch(x_perm, n_splits=4, use_triton=use_triton)
    perm_diff = float((ref_sum - perm_sum).abs().max().item())
    _check(perm_diff == 0.0, f"perm diff != 0 on {device}: {perm_diff}")

    # Segmented reduction invariance
    seg_vals = torch.randn((120,), generator=gen, dtype=torch.float32).to(device)
    seg_ref = qsafe_segmented_reduce_torch(seg_vals, [48, 32, 40], n_splits=1, use_triton=use_triton)
    seg_alt = qsafe_segmented_reduce_torch(seg_vals, [48, 32, 40], n_splits=4, use_triton=use_triton)
    _check(bool(torch.equal(seg_ref, seg_alt)), f"segmented reduce mismatch on {device}")

    # 2. MOPD/GRPO r_t == 1 log-prob parity across vocab permutation + splits
    logits_cpu = torch.randn((16, 128), generator=gen, dtype=torch.float32) * 2.0
    tids_cpu = torch.randint(0, 128, (16,), generator=gen, dtype=torch.int64)
    vperm_cpu = torch.randperm(128, generator=gen)
    inv_vperm = torch.empty_like(vperm_cpu)
    inv_vperm[vperm_cpu] = torch.arange(128, dtype=torch.int64)

    lp_inf = qsafe_logprob_tsd_torch(
        logits_cpu.to(device), tids_cpu.to(device), n_splits=1, use_triton=use_triton
    )
    lp_trn = qsafe_logprob_tsd_torch(
        logits_cpu[:, vperm_cpu].contiguous().to(device),
        inv_vperm[tids_cpu].to(device),
        n_splits=4,
        use_triton=use_triton,
    )
    ulp_lp = max_ulp_diff_fp32(lp_inf.cpu().tolist(), lp_trn.cpu().tolist())
    _check(ulp_lp == 0, f"logprob TSD ULP diff != 0 on {device}: {ulp_lp}")

    # 3. Exact 5376/8023 witness & BF16 gauge-shift cure on tensor/Triton kernel
    # Construct the exact KeyBiasGauge witness tensors
    w_exp = torch.tensor([1.0 / 3.0, 3.0 / 5.0, 1.0 / 2.0], dtype=torch.float64)
    v_exp = torch.tensor([3.0, -1.0, 2.0], dtype=torch.float64)
    z_exp_tilde = float(w_exp.sum().item())
    o_exp_tilde_val = float(((w_exp * v_exp).sum() / w_exp.sum()).item())
    z_lin_val = 7.0 / 3.0
    o_lin_val = -2.0
    c_bias = 2.5
    o_true_exact = (z_lin_val * o_lin_val + c_bias * z_exp_tilde * o_exp_tilde_val) / (
        z_lin_val + c_bias * z_exp_tilde
    )

    # Batch of 4 rows with query=[1, 0, ...], k_bias=[ln(2.5), 0, ...], scale=1.0
    n_rows, d_k, d_v = 4, 32, 16
    q_t = torch.zeros((n_rows, d_k), dtype=torch.float32, device=device)
    q_t[:, 0] = 1.0
    kb_t = torch.zeros((d_k,), dtype=torch.float32, device=device)
    kb_t[0] = math.log(c_bias)
    ol_t = torch.full((n_rows, d_v), o_lin_val, dtype=torch.float32, device=device)
    ll_t = torch.full((n_rows,), math.log(z_lin_val), dtype=torch.float32, device=device)
    oe_t = torch.full((n_rows, d_v), o_exp_tilde_val, dtype=torch.float32, device=device)
    le_t = torch.full((n_rows,), math.log(z_exp_tilde), dtype=torch.float32, device=device)

    out_fixed, _, _ = qsafe_log_barycenter_kbias_merge_torch(
        ol_t, ll_t, oe_t, le_t, q_t, kb_t, scale=1.0, apply_kbias_gauge=True, use_triton=use_triton
    )
    out_naive, _, _ = qsafe_log_barycenter_kbias_merge_torch(
        ol_t, ll_t, oe_t, le_t, q_t, kb_t, scale=1.0, apply_kbias_gauge=False, use_triton=use_triton
    )
    fixed_err = float((out_fixed.to(torch.float64) - o_true_exact).abs().max().item())
    naive_diff = float((out_fixed - out_naive).to(torch.float64).mean().item())
    _check(fixed_err < 1e-6, f"gauge-fixed witness error too high on {device}: {fixed_err}")
    _check(abs(naive_diff - (5376.0 / 8023.0)) < 1e-6, f"5376/8023 witness mismatch on {device}")

    # BF16 constant-anchor exactness (0 error on identical values across branches)
    ol_bf16 = torch.full((n_rows, d_v), 1.5, dtype=torch.bfloat16, device=device)
    oe_bf16 = torch.full((n_rows, d_v), 1.5, dtype=torch.bfloat16, device=device)
    out_bf16, _, _ = qsafe_log_barycenter_kbias_merge_torch(
        ol_bf16, ll_t, oe_bf16, le_t, q_t, kb_t, scale=1.0, apply_kbias_gauge=True, use_triton=use_triton
    )
    bf16_const_err = float((out_bf16.to(torch.float32) - 1.5).abs().max().item())
    _check(bf16_const_err == 0.0, f"BF16 constant-anchor error != 0 on {device}: {bf16_const_err}")

    # Cross-check against pure-Python reference on random multi-channel instance
    q_py = [float(v) for v in torch.randn((d_k,), generator=gen).tolist()]
    kb_py = [float(v) for v in (torch.randn((d_k,), generator=gen) * 2.5).tolist()]
    ol_py = [float(v) for v in torch.randn((d_v,), generator=gen).tolist()]
    oe_py = [float(v) for v in torch.randn((d_v,), generator=gen).tolist()]
    ref_py = qsafe_hybrid_ark_kbias_attention(
        q_py,
        [[0.0] * d_k],
        [oe_py],
        kb_py,
        ol_py,
        0.35,
        scale=1.0 / math.sqrt(float(d_k)),
        apply_kbias_gauge=True,
        dtype="fp32",
    )
    out_dev, _, _ = qsafe_log_barycenter_kbias_merge_torch(
        torch.tensor([ol_py], dtype=torch.float32, device=device),
        torch.tensor([0.35], dtype=torch.float32, device=device),
        torch.tensor([oe_py], dtype=torch.float32, device=device),
        torch.tensor([0.0], dtype=torch.float32, device=device),
        torch.tensor([q_py], dtype=torch.float32, device=device),
        torch.tensor(kb_py, dtype=torch.float32, device=device),
        scale=1.0 / math.sqrt(float(d_k)),
        apply_kbias_gauge=True,
        use_triton=use_triton,
    )
    py_vs_dev_ulp = max_ulp_diff_fp32(ref_py["output"], out_dev[0].cpu().tolist())  # type: ignore[arg-type]
    _check(py_vs_dev_ulp <= 1, f"pure-Python vs {device} ULP diff too large: {py_vs_dev_ulp}")

    # 4. Law-4 RoPE obstruction guard enforcement
    rope_blocked = False
    try:
        qsafe_log_barycenter_kbias_merge_torch(
            ol_t, ll_t, oe_t, le_t, q_t, kb_t, linear_branch_uses_rope=True, use_triton=use_triton
        )
    except RoPELinearBranchObstructionError:
        rope_blocked = True
    _check(rope_blocked, f"static RoPE guard failed on {device}")

    neg_dot_blocked = False
    try:
        qsafe_log_barycenter_kbias_merge_torch(
            ol_t,
            ll_t,
            oe_t,
            le_t,
            q_t,
            kb_t,
            linear_dot_products=torch.tensor([0.5, -394.0 / 125.0], device=device),
            use_triton=use_triton,
        )
    except RoPELinearBranchObstructionError:
        neg_dot_blocked = True
    _check(neg_dot_blocked, f"dynamic negative linear dot guard failed on {device}")

    # Optional micro-latency readout on CUDA Triton
    avg_us = None
    if device.type == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = qsafe_log_barycenter_kbias_merge_torch(
                ol_t, ll_t, oe_t, le_t, q_t, kb_t, scale=1.0, apply_kbias_gauge=True, use_triton=use_triton
            )
        torch.cuda.synchronize()
        avg_us = round((time.perf_counter() - t0) * 1e6 / 20.0, 2)

    return {
        "pass": True,
        "device": str(device),
        "use_triton": use_triton,
        "row_reduce_split_max_diff": max_split_diff,
        "row_reduce_perm_max_diff": perm_diff,
        "logprob_tsd_ulp_diff": ulp_lp,
        "witness_5376_8023_fixed_err": round(fixed_err, 10),
        "witness_5376_8023_naive_diff": round(naive_diff, 10),
        "bf16_const_anchor_err": bf16_const_err,
        "py_vs_dev_max_ulp": py_vs_dev_ulp,
        "rope_guards_blocked": rope_blocked and neg_dot_blocked,
        "avg_merge_us": avg_us,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="PyTorch CPU + optional CUDA Triton parity suite.")
    parser.add_argument("--cuda", action="store_true", help="Also run micro-tensor CUDA Triton checks.")
    args = parser.parse_args()

    results: dict[str, object] = {
        "bf16_bit_parity": _verify_bf16_bit_parity_cpu(),
        "cpu_torch": _run_device_suite(torch.device("cpu"), use_triton=False),
    }

    if args.cuda:
        _check(has_triton_cuda(), "--cuda requested but CUDA/Triton is unavailable")
        cap = torch.cuda.get_device_capability(0)
        name = torch.cuda.get_device_name(0)
        cuda_res = _run_device_suite(torch.device("cuda"), use_triton=True)
        cuda_res["gpu_name"] = name
        cuda_res["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
        results["cuda_triton"] = cuda_res
        gc.collect()
        torch.cuda.empty_cache()
        alloc_after = int(torch.cuda.memory_allocated(0))
        _check(alloc_after == 0, f"GPU memory not cleanly released: {alloc_after} bytes")
        results["cuda_memory_allocated_after_teardown"] = alloc_after

    report = {
        "schema": "qsafe_logbary_tsd_torch_triton_parity.v1",
        "overall_pass": True,
        "results": results,
    }
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
