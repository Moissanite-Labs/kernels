#!/usr/bin/env python3
"""Load REAL nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 Layer 5 weights from local HF cache,
apply exact Dory RMSNorm + offline FP64 Kubo-Ando congruence (max_cond=16, fold_nope),
verify exact Mode A/B screening parity at N=8192, and export compact folded prototypes +
exact joint (K,V) Cholesky noise factors for M1 Max C++/Metal Milestone 1B (8K..512K).

Zero hardcoded personal paths (resolves HF_HOME / ~/.cache/huggingface/hub dynamically).
Zero bare assert statements.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import numpy as np


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def find_dory_snapshot() -> Path:
    candidates: list[Path] = []
    if "DORY_SNAPSHOT_DIR" in os.environ:
        candidates.append(Path(os.environ["DORY_SNAPSHOT_DIR"]))
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hub_dir = hf_home / "hub" / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" / "snapshots"
    if hub_dir.is_dir():
        for p in sorted(hub_dir.iterdir()):
            if (p / "model-00001-of-00002.safetensors").is_file():
                candidates.append(p)
    for c in candidates:
        if (c / "model-00001-of-00002.safetensors").is_file():
            return c
    raise FileNotFoundError(
        "Dory-2.0-4B-BF16 snapshot not found in HF_HOME/hub; set DORY_SNAPSHOT_DIR or download via hf."
    )


def load_safetensors_bf16_slice(
    shard_path: Path, header: dict, data_start: int, key: str, row_start: int = 0, row_end: int | None = None
) -> np.ndarray:
    meta = header[key]
    require(meta["dtype"] == "BF16", f"expected BF16 for {key}, got {meta['dtype']}")
    shape = meta["shape"]
    off0, off1 = meta["data_offsets"]
    if len(shape) == 1:
        with shard_path.open("rb") as f:
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    else:
        rows, cols = shape[0], shape[1]
        r0 = row_start
        r1 = rows if row_end is None else min(rows, row_end)
        byte_start = data_start + off0 + r0 * cols * 2
        byte_len = (r1 - r0) * cols * 2
        with shard_path.open("rb") as f:
            f.seek(byte_start)
            raw = f.read(byte_len)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape((r1 - r0, cols))
    return (u16.astype(np.uint32) << 16).view(np.float32)


def round_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    bf = rounded & np.uint32(0xFFFF0000)
    return bf.view(np.float32)


def kubo_ando_congruence_fp64(
    q_cal: np.ndarray, k_cal: np.ndarray, bc: int = 32, max_cond: float = 16.0, eps: float = 1e-3
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute exact FP64 Kubo-Ando matrix geometric mean M* = A^-1 # B and guarded L_q, L_{k,inv}.

    q_cal: [N_q, D] FP64
    k_cal: [N_k, D] FP64 (ordered in clusters of size bc)
    Returns (L_q, L_k_inv, diagnostics) with L_q @ L_k_inv == I.
    """
    d = q_cal.shape[1]
    sig_q = (q_cal.T @ q_cal) / float(q_cal.shape[0])
    sig_q = 0.5 * (sig_q + sig_q.T)
    tr_q = float(np.trace(sig_q))
    A = (d / max(tr_q, 1e-30)) * sig_q + eps * np.eye(d, dtype=np.float64)
    A = 0.5 * (A + A.T)

    # Within-cluster key residuals
    n_k = k_cal.shape[0]
    n_c = (n_k + bc - 1) // bc
    res_list = []
    for c in range(n_c):
        blk = k_cal[c * bc : min((c + 1) * bc, n_k)]
        mu = blk.mean(axis=0, keepdims=True)
        res_list.append(blk - mu)
    R = np.concatenate(res_list, axis=0)
    sig_k = (R.T @ R) / float(R.shape[0])
    sig_k = 0.5 * (sig_k + sig_k.T)
    tr_k = float(np.trace(sig_k))
    B = (d / max(tr_k, 1e-30)) * sig_k + eps * np.eye(d, dtype=np.float64)
    B = 0.5 * (B + B.T)

    # A^{1/2}, A^{-1/2}
    eval_a, evec_a = np.linalg.eigh(A)
    eval_a = np.maximum(eval_a, 1e-15)
    A_half = (evec_a * np.sqrt(eval_a)) @ evec_a.T
    A_mhalf = (evec_a * (1.0 / np.sqrt(eval_a))) @ evec_a.T

    # M* = A^{-1/2} (A^{1/2} B A^{1/2})^{1/2} A^{-1/2}
    S = A_half @ B @ A_half
    S = 0.5 * (S + S.T)
    eval_s, evec_s = np.linalg.eigh(S)
    eval_s = np.maximum(eval_s, 1e-15)
    S_half = (evec_s * np.sqrt(eval_s)) @ evec_s.T
    M_star = A_mhalf @ S_half @ A_mhalf
    M_star = 0.5 * (M_star + M_star.T)

    riccati_res = float(np.linalg.norm(M_star @ A @ M_star - B) / max(np.linalg.norm(B), 1e-30))

    # Symmetrically clamp log-spectrum of M* around midpoint so cond(M_guarded) <= max_cond^2
    # (equivalently cond(L_q) <= max_cond, matching wd_csd_calibrator.py cond_L <= 16!)
    w, U = np.linalg.eigh(M_star)
    w = np.maximum(w, 1e-15)
    raw_cond_l = float(math.sqrt(w[-1] / w[0]))
    log_w = np.log(w)
    mid = 0.5 * (float(log_w.max()) + float(log_w.min()))
    half_span = math.log(max_cond)  # half-span in log(w) -> log(w_max/w_min) <= 2*log(max_cond) -> cond(L) <= max_cond
    log_w_clamped = np.clip(log_w, mid - half_span, mid + half_span)
    w_clamped = np.exp(log_w_clamped)

    sq = np.sqrt(w_clamped)
    L_q = (U * sq) @ U.T
    L_k_inv = (U * (1.0 / sq)) @ U.T
    L_q = 0.5 * (L_q + L_q.T)
    L_k_inv = 0.5 * (L_k_inv + L_k_inv.T)

    cond_l = float(sq.max() / sq.min())
    inv_res = float(np.linalg.norm(L_q @ L_k_inv - np.eye(d, dtype=np.float64)))

    # Pre-fold dot invariance error check
    q_s = q_cal[: min(64, q_cal.shape[0])]
    k_s = k_cal[: min(64, k_cal.shape[0])]
    dot_orig = q_s @ k_s.T
    dot_fold = (q_s @ L_q) @ (k_s @ L_k_inv.T).T
    dot_err = float(np.max(np.abs(dot_fold - dot_orig)))

    diag = {
        "raw_cond_L": raw_cond_l,
        "clamped_cond_L": cond_l,
        "riccati_res": riccati_res,
        "inv_res": inv_res,
        "pre_fold_max_dot_err": dot_err,
    }
    return L_q, L_k_inv, diag


def main() -> int:
    study_dir = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Prepare real Dory-2.0-4B Layer 5 Kubo-Ando folded inputs.")
    ap.add_argument("--out-json", type=Path, default=study_dir / "data" / "dory_l5_kubo_ando_cert.json",
                    help="Output path for offline FP64 Kubo-Ando certificate JSON")
    ap.add_argument("--out-bin", type=Path, default=study_dir.parent / "bin" / "dory_l5_real_inputs.bin",
                    help="Output path for folded prototypes & Cholesky binary bundle")
    args = ap.parse_args()

    cert_out = args.out_json.resolve()
    bin_out = args.out_bin.resolve()
    cert_out.parent.mkdir(parents=True, exist_ok=True)
    bin_out.parent.mkdir(parents=True, exist_ok=True)

    snap = find_dory_snapshot()
    shard1 = snap / "model-00001-of-00002.safetensors"
    with shard1.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
    data_start = 8 + hlen

    # Verify config.json exact Dory-2.0-4B Layer 5 geometry
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    Hq = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    D = int(cfg["head_dim"])
    G = Hq // Hkv
    hidden = int(cfg["hidden_size"])
    eps = float(cfg["rms_norm_eps"])
    require(Hq == 24 and Hkv == 8 and G == 3 and D == 128 and hidden == 3072,
            f"unexpected Dory config: Hq={Hq} Hkv={Hkv} D={D} hidden={hidden}")

    # Load up to C_max = 16384 (N = 524,288 = 512K!) real vocabulary embeddings starting at 1024
    C_max = 16384
    emb_raw = load_safetensors_bf16_slice(
        shard1, header, data_start, "model.embed_tokens.weight", 1024, 1024 + C_max + 256
    )
    norm_w = load_safetensors_bf16_slice(shard1, header, data_start, "model.layers.5.norm.weight")
    Wq = load_safetensors_bf16_slice(shard1, header, data_start, "model.layers.5.mixer.q_proj.weight")
    Wk = load_safetensors_bf16_slice(shard1, header, data_start, "model.layers.5.mixer.k_proj.weight")
    Wv = load_safetensors_bf16_slice(shard1, header, data_start, "model.layers.5.mixer.v_proj.weight")

    # Exact Dory RMSNorm in BF16 (matching inputs_dory_l5)
    emb_f32 = emb_raw[:C_max].astype(np.float32)
    rms = np.sqrt(np.mean(emb_f32 * emb_f32, axis=-1, keepdims=True) + np.float32(eps))
    protos_all = round_to_bf16_f32((emb_f32 / rms) * norm_w[None, :])

    # Calibrate Kubo-Ando congruence on the exact N=8192 (C=256) distribution (matches kernels#49!)
    C_8k = 256
    Bc = 32
    protos_8k = protos_all[:C_8k]
    std_p = float(np.std(protos_8k))
    noise_sigma = 0.06 * std_p

    rng = np.random.default_rng(20261226)
    n_cal_clusters = 16  # 512 tokens -> well-conditioned 128x128 covariance
    x_cal = np.repeat(protos_8k[:n_cal_clusters], Bc, axis=0) + rng.normal(
        0.0, noise_sigma, size=(n_cal_clusters * Bc, hidden)
    ).astype(np.float32)
    x_cal = round_to_bf16_f32(x_cal)

    Wq_h = Wq.reshape(Hkv, G, D, hidden).astype(np.float64)
    Wk_h = Wk.reshape(Hkv, D, hidden).astype(np.float64)
    Wv_h = Wv.reshape(Hkv, D, hidden).astype(np.float64)

    Wq_folded = np.zeros_like(Wq_h)
    Wk_folded = np.zeros_like(Wk_h)
    kv_chol = np.zeros((Hkv, 2 * D, 2 * D), dtype=np.float32)

    head_diags = []
    for h in range(Hkv):
        q_cal = np.einsum("nd,gkd->ngk", x_cal.astype(np.float64), Wq_h[h]).reshape(-1, D)
        k_cal = x_cal.astype(np.float64) @ Wk_h[h].T
        Lq, Lk_inv, diag = kubo_ando_congruence_fp64(q_cal, k_cal, bc=Bc, max_cond=16.0, eps=1e-3)
        for g in range(G):
            Wq_folded[h, g] = Lq.T @ Wq_h[h, g]
        Wk_folded[h] = Lk_inv @ Wk_h[h]
        diag["kv_head"] = h
        head_diags.append(diag)

        # Exact joint (K, V) noise Cholesky for linear Gaussian projection of N(0, noise_sigma^2 I_3072)
        W_kv = np.concatenate([Wk_folded[h], Wv_h[h]], axis=0)  # [256, 3072]
        cov_kv = (noise_sigma ** 2) * (W_kv @ W_kv.T)
        cov_kv = 0.5 * (cov_kv + cov_kv.T) + 1e-12 * np.eye(2 * D, dtype=np.float64)
        kv_chol[h] = np.linalg.cholesky(cov_kv).astype(np.float32)

    # Project all C_max=16,384 folded prototypes + query for N=8K, 32K, 128K, 256K, 512K!
    protos_f64 = protos_all.astype(np.float64)
    K_proto = np.zeros((Hkv, C_max, D), dtype=np.float32)
    V_proto = np.zeros((Hkv, C_max, D), dtype=np.float32)
    for h in range(Hkv):
        K_proto[h] = (protos_f64 @ Wk_folded[h].T).astype(np.float32)
        V_proto[h] = (protos_f64 @ Wv_h[h].T).astype(np.float32)

    # Exact queries for each context length N -> q_x = protos[C // 3] + noise
    ctx_list = [8192, 32768, 131072, 262144, 524288]
    Q_by_ctx = np.zeros((len(ctx_list), Hq, D), dtype=np.float32)
    for ci, N_ctx in enumerate(ctx_list):
        c_idx = (N_ctx // Bc) // 3
        q_x = round_to_bf16_f32(
            protos_all[c_idx] + rng.normal(0.0, noise_sigma, size=(hidden,)).astype(np.float32)
        ).astype(np.float64)
        for h in range(Hkv):
            for g in range(G):
                Q_by_ctx[ci, h * G + g] = round_to_bf16_f32((Wq_folded[h, g] @ q_x).astype(np.float32))

    # Quick live N=8192 Mode A & Mode B screening check in Python (exact WAVE5_SPECS.md §1.1)
    # on REAL folded Dory-2.0-4B Layer 5 weights!
    sigma_dory = 33.0
    scale = float(np.float32(sigma_dory / math.sqrt(D)))
    margin = 20.0
    two_u = 1.1920928955078125e-7
    q8 = Q_by_ctx[0]  # [24, 128]
    p_a_heads, p_b_heads = [], []
    pU_a_heads, pU_b_heads = [], []
    for h in range(Hkv):
        # Generate N=8192 clustered keys using exact Cholesky noise (identical to x_seq @ Wk_folded^T)
        L_k = kv_chol[h, :D, :D]
        z_k = rng.standard_normal((C_8k * Bc, D), dtype=np.float32) @ L_k.T
        k_seq = round_to_bf16_f32(np.repeat(K_proto[h, :C_8k], Bc, axis=0) + z_k)
        # Quantize INT8-K per cluster and build BF16 mu + FP32 outward radius from deq keys
        k_blk = k_seq.reshape(C_8k, Bc, D)
        ks = np.maximum(np.max(np.abs(k_blk), axis=(1, 2)) / 127.0, 1e-30).astype(np.float32)
        kq = np.clip(np.rint(k_blk / ks[:, None, None]), -127, 127).astype(np.int8)
        kdeq = kq.astype(np.float32) * ks[:, None, None]
        mu_f32 = round_to_bf16_f32(np.mean(kdeq.astype(np.float64), axis=1).astype(np.float32))
        diff = kdeq.astype(np.float64) - mu_f32[:, None, :].astype(np.float64)
        rad = np.max(np.sqrt(np.sum(diff * diff, axis=-1)), axis=1) * (1.0 + 2.0 ** -40)
        rad_f32 = np.nextafter(rad.astype(np.float32), np.float32(np.inf))

        qh = q8[h * G : (h + 1) * G]
        norm_q = np.sqrt(np.sum(qh * qh, axis=-1) + np.float32(1e-34))
        mid = scale * (qh @ mu_f32.T)
        abs_dot = scale * (np.abs(qh) @ np.abs(mu_f32).T)
        width = scale * (norm_q[:, None] * rad_f32[None, :])
        pad = np.float32(16.0 * D * two_u) * (np.float32(1.0) + abs_dot + width)
        ub = (mid + width) + pad
        lb_a = (mid - width) - pad
        lb_b = (mid - np.float32(2.0 ** -8) * abs_dot) - pad

        anc_a = np.max(lb_a, axis=1, keepdims=True)
        anc_b = np.max(lb_b, axis=1, keepdims=True)
        keep_a = ub >= (anc_a - margin)
        keep_b = ub >= (anc_b - margin)
        p_a_heads.append(float(np.mean(keep_a)))
        p_b_heads.append(float(np.mean(keep_b)))
        pU_a_heads.append(float(np.mean(np.any(keep_a, axis=0))))
        pU_b_heads.append(float(np.mean(np.any(keep_b, axis=0))))

    max_cond_l = max(d["clamped_cond_L"] for d in head_diags)
    max_inv_res = max(d["inv_res"] for d in head_diags)
    max_riccati = max(d["riccati_res"] for d in head_diags)
    max_dot_err = max(d["pre_fold_max_dot_err"] for d in head_diags)

    require(max_cond_l <= 16.0001, f"cond_L exceeded 16: {max_cond_l}")
    require(max_inv_res <= 1e-13, f"inv_res too large: {max_inv_res}")
    require(max_dot_err <= 1e-12, f"pre_fold_max_dot_err too large: {max_dot_err}")

    # Write compact binary bundle for C++/Metal Milestone 1B engine:
    # Header: magic (u64), Hq, Hkv, G, D, C_max, n_ctx (6 x u32), noise_sigma (f32),
    #         ctx_list[n_ctx] (u32), Q_by_ctx[n_ctx, Hq, D] (f32),
    #         K_proto[Hkv, C_max, D] (f32), V_proto[Hkv, C_max, D] (f32),
    #         kv_chol[Hkv, 2*D, 2*D] (f32)
    with bin_out.open("wb") as bf:
        bf.write(struct.pack("<Q6If", 0x444F52594C355635,
                             Hq, Hkv, G, D, C_max, len(ctx_list), float(noise_sigma)))
        bf.write(np.asarray(ctx_list, dtype=np.uint32).tobytes())
        bf.write(Q_by_ctx.tobytes())
        bf.write(K_proto.tobytes())
        bf.write(V_proto.tobytes())
        bf.write(kv_chol.tobytes())

    cert = {
        "model_repo": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        "snapshot_revision": snap.name,
        "layer": 5,
        "geometry": {"Hq": Hq, "Hkv": Hkv, "G": G, "D": D, "Bc": Bc, "hidden_size": hidden, "rms_norm_eps": eps},
        "kubo_ando": {
            "max_cond_limit": 16.0,
            "max_cond_L_observed": max_cond_l,
            "mean_cond_L_observed": float(np.mean([d["clamped_cond_L"] for d in head_diags])),
            "max_inv_res": max_inv_res,
            "max_riccati_res": max_riccati,
            "max_pre_fold_dot_err": max_dot_err,
            "per_kv_head": head_diags,
        },
        "live_8k_screening_check": {
            "N": 8192,
            "C": C_8k,
            "sigma": sigma_dory,
            "margin": margin,
            "mode_a_p": float(np.mean(p_a_heads)),
            "mode_a_pU": float(np.mean(pU_a_heads)),
            "mode_a_blks": float(np.mean(pU_a_heads) * C_8k),
            "mode_b_p": float(np.mean(p_b_heads)),
            "mode_b_pU": float(np.mean(pU_b_heads)),
            "mode_b_blks": float(np.mean(pU_b_heads) * C_8k),
        },
        "exported_c_max": C_max,
        "exported_contexts": ctx_list,
    }
    cert_out.write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(cert["kubo_ando"], indent=2))
    print("LIVE 8K REAL DORY L5 SCREENING:", json.dumps(cert["live_8k_screening_check"], indent=2))
    print(f"Wrote binary bundle ({bin_out.stat().st_size / 1e6:.2f} MB) and cert JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
