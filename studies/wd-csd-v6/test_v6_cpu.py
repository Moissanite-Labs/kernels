"""Run the production kernels and host binding on CPU, including under -O."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys

if os.environ.get("TRITON_INTERPRET") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Run via check.sh with Triton interpretation and CUDA hidden")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd_csd_v6_triton as wd


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def rejects(fn, reason):
    try:
        fn()
    except ValueError as exc:
        check(reason in str(exc), str(exc))
        return
    raise RuntimeError(f"accepted invalid input ({reason})")


def check_binding():
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 2, 64)
    idx = wd.build_v6_index(k, k)
    rejects(lambda: wd.build_v6_index(k[:, :, :0], k[:, :, :0]), "positive")
    for field in ("k", "v", "ks", "vs", "vz", "bminmax", "bscale", "r_mid"):
        t = getattr(idx, field)
        for view in (t.transpose(-2, -1), t.view(torch.uint8), t.view(-1)):
            check(t.data_ptr() == view.data_ptr() and t._version == view._version, "view setup")
            rejects(lambda: wd._verify_index(replace(idx, **{field: view})), "MAC")
    # Same size and stride, different interpretation.
    rejects(lambda: wd._verify_index(replace(idx, k=idx.k.view(torch.int16))), "MAC")
    for bad in (torch.tensor([1]), torch.tensor([1, 1]), torch.tensor([[1, -1]]),
                torch.tensor([[1, 65]]), torch.tensor([[1, 2**32 + 9]]),
                torch.ones(1, 2), torch.ones(1, 2, device="meta", dtype=torch.int32), [[1, 1]]):
        rejects(lambda: wd.bind_v6_decode(q, idx, lengths=bad), "lengths")
    for dtype in (torch.int32, torch.int64):
        lengths = torch.tensor([[0, 64]], dtype=dtype)
        bound = wd.bind_v6_decode(q, idx, lengths=lengths, max_splits=2)
        lengths.fill_(-1)
        out = bound.run()
        check(bound.ws.counts.tolist() == [0, 2], "snapshot or zero-length row")
        check((out[0, 0] == 0).all() and (out[0, 1] == 1).all(), "boundary lengths")


def check_overflow():
    # Invalid arithmetic is deliberate in these interpreter fixtures only.
    with np.errstate(over="ignore", invalid="ignore"):
        for key, query, scale in ((-1., 1., 1e37), (-1e25, 1e15, None), (1., 1., 1e37)):
            q = torch.full((1, 1, 64), query)
            for n in (32, 64):
                k = torch.zeros(1, 1, n, 64)
                v = torch.ones_like(k)
                k[:, :, :32] = key
                v[:, :, 32:] = 5
                idx = wd.build_v6_index(k, v)
                for exact in (False, True):
                    out, info = wd.decode_v6(q, idx, scale=scale, exact_pivot=exact, max_splits=2)
                    check(not torch.isfinite(info["ub"][0, 0]), "overflow fixture")
                    check(info["poison"].item() == 1 and info["counts"].item() == -1
                          and torch.isnan(out).all(), "live nonfinite bound escaped")
        # Inactive overflow and a healthy sibling head must not poison the row.
        k[:, :, :32], k[:, :, 32:] = 0, -1
        q = torch.ones(1, 3, 64)
        q[:, 2] = 0
        out, info = wd.decode_v6(q, wd.build_v6_index(k, v), scale=1e37,
                                 lengths=torch.tensor([[32, 64, 64]]), max_splits=2)
        check(info["poison"].tolist() == [0, 1, 0], "mask or head isolation")
        check((out[0, 0] == 1).all() and (out[0, 2] == 3).all(), "healthy rows")


def check_late_overflow():
    # Leave the anchors finite and inject a bad bound in the second pack.
    # IDs already written for the first pack must never reach the gather.
    k = torch.zeros(1, 1, 513 * 16, 64)
    idx = wd.build_v6_index(k, torch.ones_like(k), block=16)
    bound = wd.bind_v6_decode(torch.ones(1, 1, 64), idx, max_splits=2)
    bound._launch_screen()
    check(torch.isfinite(bound.ws.part_anc).all(), "finite anchor fixture")
    bound.ws.ub[0, 512] = float("nan")
    bound._launch_compact()
    bound._launch_gather()
    bound._launch_reduce()
    check(bound.ws.poison.item() == 1 and bound.ws.counts.item() == -1
          and torch.isnan(bound.out_view).all(), "late nonfinite UB escaped")


def check_finite():
    digest = hashlib.sha256()
    k = torch.zeros(1, 1, 35, 64)
    v = torch.ones_like(k)
    v[:, :, 32:] = 3
    for mode in ("bf16", "int8_cluster", "int8_token", "int8k_int4v"):
        idx = wd.build_v6_index(k, v, mode=mode)
        for exact in (False, True):
            out, info = wd.decode_v6(torch.ones(1, 1, 64), idx, exact_pivot=exact, max_splits=2)
            check(info["counts"].item() == 2 and info["poison"].item() == 0, mode)
            check((out.double() - 41 / 35).abs().max() < 1e-6, "partial cluster mean")
            digest.update(out.numpy().tobytes())
    return digest.hexdigest()


def check_core_math_mutants():
    """D6: Non-degenerate asymmetric cases killing the 6 core-math mutants.

    Uses distinct keys, queries, and values so that sign flips on bound
    width/midpoint/half-width, gather scale, softmax weight, and the INT4
    high nibble each produce a measurably different output. Property-based
    assertions catch each mutant without relying on FP64 references (the
    kernel uses quantized values internally).
    """
    digest = hashlib.sha256()

    # Case A: asymmetric clusters with opposite-sign midpoints.
    # Kills: bound width sign, midpoint sign, half-width sign mutants.
    # Cluster 0 has large positive keys, cluster 1 has large negative keys.
    # A query of all-ones strongly matches cluster 0. If midpoint or
    # half-width signs are flipped, cluster selection or bound ordering
    # breaks, changing the output.
    k_a = torch.full((1, 1, 64, 64), 0.01)
    k_a[:, :, :32] = 4.0    # cluster 0: large positive
    k_a[:, :, 32:] = -4.0   # cluster 1: large negative
    v_a = torch.zeros(1, 1, 64, 64)
    v_a[:, :, :32] = 1.0    # cluster 0 values = 1
    v_a[:, :, 32:] = 5.0    # cluster 1 values = 5
    q_a = torch.ones(1, 1, 64)
    idx_a = wd.build_v6_index(k_a, v_a, mode="bf16")
    # With margin=1e30, both clusters are gathered. Query . cluster-0 keys
    # = 64*4 = 256, query . cluster-1 keys = 64*(-4) = -256. Softmax
    # overwhelmingly favors cluster 0, so output ~ 1.0 (cluster-0 values).
    out_a, info_a = wd.decode_v6(q_a, idx_a, scale=1.0, margin=1e30, max_splits=2)
    check(info_a["poison"].item() == 0, "asym poison")
    check(info_a["counts"].item() == 2, "asym counts")
    mean_a = out_a[0, 0].mean().item()
    check(mean_a < 2.0, f"asym midpoint: expected cluster-0 dominance, got mean={mean_a}")
    digest.update(out_a.numpy().tobytes())

    # Same input with margin=0: only the best cluster survives pruning.
    out_a0, info_a0 = wd.decode_v6(q_a, idx_a, scale=1.0, margin=0.0, max_splits=2)
    check(info_a0["poison"].item() == 0, "asym margin=0 poison")
    digest.update(out_a0.numpy().tobytes())

    # Case B: non-unit scale kills gather-scale mutants.
    # With scale=2.0 vs scale=1.0, attention scores double, changing softmax.
    # Use deterministic inputs (no torch.randn) for 3-mode reproducibility.
    k_b = torch.zeros(1, 1, 64, 64)
    for n in range(64):
        k_b[0, 0, n, 0] = float((n % 7) - 3)  # deterministic pseudo-random keys
        k_b[0, 0, n, 1] = float((n % 5) - 2)
    v_b = torch.zeros(1, 1, 64, 64)
    for n in range(64):
        v_b[0, 0, n, :] = float(n % 11)  # deterministic values
    q_b = torch.zeros(1, 1, 64)
    q_b[0, 0, 0] = 1.0
    q_b[0, 0, 1] = 0.5
    idx_b = wd.build_v6_index(k_b, v_b, mode="bf16")
    out_s1, _ = wd.decode_v6(q_b, idx_b, scale=1.0, margin=1e30, max_splits=2)
    out_s2, _ = wd.decode_v6(q_b, idx_b, scale=2.0, margin=1e30, max_splits=2)
    out_shalf, _ = wd.decode_v6(q_b, idx_b, scale=0.5, margin=1e30, max_splits=2)
    check(not torch.allclose(out_s1, out_s2), "scale=1 vs scale=2 must differ")
    check(not torch.allclose(out_s1, out_shalf), "scale=1 vs scale=0.5 must differ")
    digest.update(out_s1.numpy().tobytes())
    digest.update(out_s2.numpy().tobytes())
    digest.update(out_shalf.numpy().tobytes())

    # Case C: softmax weight mutant (exp(sc-sm) vs exp(sm-sc)).
    # Token 0 has score +10, token 1 has score -10, rest are 0.
    # Correct softmax: token 0 dominates (weight ~1). Inverted softmax
    # (exp(sm-sc)): token 1 dominates. Values are arange(64) so the
    # outputs are vastly different.
    k_c = torch.zeros(1, 1, 64, 64)
    k_c[0, 0, 0, 0] = 10.0
    k_c[0, 0, 1, 0] = -10.0
    v_c = torch.arange(64, dtype=torch.float32).view(1, 1, 64, 1).expand(1, 1, 64, 64).contiguous()
    q_c = torch.zeros(1, 1, 64)
    q_c[0, 0, 0] = 1.0
    idx_c = wd.build_v6_index(k_c, v_c, mode="bf16")
    out_c, info_c = wd.decode_v6(q_c, idx_c, scale=1.0, margin=1e30, max_splits=2)
    check(info_c["poison"].item() == 0, "softmax poison")
    # Correct: output ~ v[0] = 0 (token 0 has value 0, weight ~1).
    # Inverted: output ~ v[1] = 1 (token 1 has value 1, weight ~1).
    # Actually v_c[0,0,n,:] = n for all d, so output[d] = sum_n w[n] * n.
    # Correct softmax: w[0]~1, output ~ 0. Inverted: w[1]~1, output ~ 1.
    mean_c = out_c[0, 0].mean().item()
    check(mean_c < 0.5, f"softmax weight: expected token-0 dominance, got mean={mean_c}")
    digest.update(out_c.numpy().tobytes())

    # Case D: INT4 high-nibble mutant.
    # In int8k_int4v mode, v is packed as (low_nibble | high_nibble << 4).
    # Low nibble = first D/2 elements, high nibble = second D/2 elements.
    # If the high-nibble extraction is wrong (e.g., uses low nibble for both),
    # the second half of the output dimensions would be wrong.
    # Use v where first half and second half have very different values.
    k_d = torch.zeros(1, 1, 64, 64)
    k_d[0, 0, :, 0] = 1.0  # uniform keys, all tokens equally scored
    v_d = torch.zeros(1, 1, 64, 64)
    v_d[:, :, :, :32] = 1.0   # first half of D = 1
    v_d[:, :, :, 32:] = 7.0   # second half of D = 7
    q_d = torch.ones(1, 1, 64)
    q_d[0, 0, 0] = 1.0
    idx_d = wd.build_v6_index(k_d, v_d, mode="int8k_int4v")
    out_d, info_d = wd.decode_v6(q_d, idx_d, scale=1.0, margin=1e30, max_splits=2)
    check(info_d["poison"].item() == 0, "int4 poison")
    check(torch.isfinite(out_d).all().item(), "int4 finite")
    # First 32 dims should be ~1, last 32 dims should be ~7.
    # If high nibble is wrong, last 32 dims would also be ~1.
    first_half = out_d[0, 0, :32].mean().item()
    second_half = out_d[0, 0, 32:].mean().item()
    check(second_half > first_half + 3.0,
          f"int4 nibble: expected second half >> first half, got {first_half} vs {second_half}")
    digest.update(out_d.numpy().tobytes())

    # Case E: gather scale + softmax interaction with distinct per-token scores.
    # Each token has a different key value, producing distinct scores.
    k_e = torch.zeros(1, 1, 64, 64)
    for n in range(64):
        k_e[0, 0, n, 0] = float(n - 32)  # scores from -32 to +31
    v_e = torch.ones(1, 1, 64, 64)
    for n in range(64):
        v_e[0, 0, n, :] = float(n)  # value = token index
    q_e = torch.zeros(1, 1, 64)
    q_e[0, 0, 0] = 1.0
    idx_e = wd.build_v6_index(k_e, v_e, mode="bf16")
    out_e, info_e = wd.decode_v6(q_e, idx_e, scale=1.0, margin=1e30, max_splits=2)
    check(info_e["poison"].item() == 0, "distinct scores poison")
    # Softmax over scores [-32, -31, ..., 31] strongly favors high-index tokens.
    # Output should be weighted toward high token indices (large values).
    mean_e = out_e[0, 0].mean().item()
    check(mean_e > 40.0, f"distinct scores: expected high-index dominance, got mean={mean_e}")
    digest.update(out_e.numpy().tobytes())

    return digest.hexdigest()


def check_workspace_dtype_aliasing_guards():
    """D5: Verify dtype, contiguity, device, and aliasing guards in bind_v6_decode."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)
    ws = wd.make_v6_workspace(q, idx, max_splits=2)

    # Wrong dtype: uint8 ids must be rejected.
    bad_ws = replace(ws, ids=torch.empty((ws.rows, ws.c), dtype=torch.uint8))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ids dtype")

    # Wrong dtype: int8 counts must be rejected.
    bad_ws = replace(ws, counts=torch.empty((ws.rows,), dtype=torch.int8))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "counts dtype")

    # Wrong dtype: uint8 counts must be rejected.
    bad_ws = replace(ws, counts=torch.empty((ws.rows,), dtype=torch.uint8))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "counts dtype")

    # Wrong dtype: int32 out must be rejected.
    bad_ws = replace(ws, out=torch.empty((ws.rows, ws.d), dtype=torch.int32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "out dtype")

    # Wrong dtype: float64 ub must be rejected.
    bad_ws = replace(ws, ub=torch.empty((ws.rows, ws.c), dtype=torch.float64))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ub dtype")

    # Non-contiguous (strided) ids must be rejected.
    big = torch.empty((ws.rows * 2, ws.c * 2), dtype=torch.int32)
    bad_ws = replace(ws, ids=big[::2, ::2])
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ids must be contiguous")

    # Non-contiguous (strided) out must be rejected.
    big_out = torch.empty((ws.rows, ws.d * 2), dtype=torch.float32)
    bad_ws = replace(ws, out=big_out[:, ::2])
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "out must be contiguous")

    # Aliased m_buf/z_buf must be rejected.
    shared = torch.empty((ws.rows, ws.max_splits), dtype=torch.float32)
    bad_ws = replace(ws, m_buf=shared, z_buf=shared)
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "m_buf and z_buf must not alias")

    # Aliased counts/poison must be rejected.
    shared_cp = torch.empty((ws.rows,), dtype=torch.int32)
    bad_ws = replace(ws, counts=shared_cp, poison=shared_cp)
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "counts and poison must not alias")

    # Valid workspace must still pass.
    wd.bind_v6_decode(q, idx, max_splits=2, workspace=ws)


def check_scale_margin_guards():
    """D6: Verify scale and margin guards in BoundV6Decode.__init__ actually fire."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)
    for bad_scale in (0.0, -1.0, float("inf"), float("nan"), float("-inf"), 1e40):
        rejects(lambda: wd.bind_v6_decode(q, idx, scale=bad_scale), "scale")
    for bad_margin in (-1.0, float("inf"), float("nan"), float("-inf"), 1e40):
        rejects(lambda: wd.bind_v6_decode(q, idx, margin=bad_margin), "margin")
    # Valid extremes must pass.
    wd.bind_v6_decode(q, idx, scale=1e-30, margin=0.0)
    wd.bind_v6_decode(q, idx, scale=1e30, margin=1e30)


def check_index_mutation_detection():
    """D6: Verify _version/data_ptr mutation and MAC forgery are caught by run()."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)

    # Mutate an index tensor in-place after building: _version bump must be caught.
    bound = wd.bind_v6_decode(q, idx, max_splits=2)
    idx.k.fill_(2.0)  # in-place mutation bumps _version
    rejects(lambda: bound.run(), "MAC")

    # Forge an index with a replaced tensor (different data_ptr): must be caught.
    idx2 = wd.build_v6_index(k, k)
    forged = replace(idx2, k=torch.ones_like(idx2.k))
    rejects(lambda: wd.bind_v6_decode(q, forged), "MAC")

    # Forge the MAC field directly: must be caught.
    idx3 = wd.build_v6_index(k, k)
    bad_mac = replace(idx3, _mac=b"\x00" * 32)
    rejects(lambda: wd.bind_v6_decode(q, bad_mac), "MAC")

    # Break the seal: must be caught.
    idx4 = wd.build_v6_index(k, k)
    bad_seal = replace(idx4, _seal=object())
    rejects(lambda: wd.bind_v6_decode(q, bad_seal), "unsealed")


def check_workspace_truncation():
    """D5: Verify truncated workspace tensors are rejected at bind time."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)
    ws = wd.make_v6_workspace(q, idx, max_splits=2)

    # Truncate ids: must be rejected.
    bad_ws = replace(ws, ids=torch.empty((ws.rows, ws.c - 1), dtype=torch.int32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ids")

    # Truncate ub: must be rejected.
    bad_ws = replace(ws, ub=torch.empty((ws.rows, ws.c - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ub")

    # Truncate part: must be rejected.
    bad_ws = replace(ws, part=torch.empty((ws.rows, ws.max_splits, ws.d - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "part")

    # Truncate counts: must be rejected.
    bad_ws = replace(ws, counts=torch.empty((ws.rows - 1,), dtype=torch.int32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "counts")

    # Truncate part_anc: must be rejected.
    bad_ws = replace(ws, part_anc=torch.empty((ws.rows, ws.s_scr - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "part_anc")

    # Wrong max_splits in workspace vs bind call: must be rejected.
    ws_bad_splits = wd.make_v6_workspace(q, idx, max_splits=4)
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=ws_bad_splits), "workspace")

    # Valid workspace must pass.
    wd.bind_v6_decode(q, idx, max_splits=2, workspace=ws)


if __name__ == "__main__":
    check_binding()
    check_overflow()
    check_late_overflow()
    finite_digest = check_finite()
    core_digest = check_core_math_mutants()
    check_scale_margin_guards()
    check_index_mutation_detection()
    check_workspace_truncation()
    check_workspace_dtype_aliasing_guards()
    combined = hashlib.sha256((finite_digest + core_digest).encode()).hexdigest()
    print("V6_CPU binding=pass overflow=pass finite=8/8 core_math=pass guards=pass mutation=pass workspace=pass dtype_aliasing=pass output_sha256=" + combined)
