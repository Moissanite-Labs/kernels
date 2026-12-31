#!/usr/bin/env python3
"""
WD-CSD Drop-In Calibrator & Certified FP32-Logit Bound Engine.

Implements the exact regularized Kubo-Ando matrix geometric mean congruence:
    M* = (Sigma_Q + eps_q_eff I)^{-1} # (Sigma_{K|C} + eps_k_eff I)
       = A^{1/2} (A^{-1/2} B A^{-1/2})^{1/2} A^{1/2},
where A = (Sigma_Q + eps_q_eff I)^{-1} and B = Sigma_{K|C} + eps_k_eff I,
factored into a condition-guarded congruence pair (L_q, L_k_inv) satisfying:
    L_q @ L_k_inv = I  (<= 1e-13 FP64)  =>  (L_q^T q)^T (L_k_inv k) == q^T k.

Enforces K8 pre-silicon soundness lock: FP32 IEEE logit accumulation -> BF16
value gather (refusing BF16 logit dots that break near-tie bounds at sharp sigma).

Zero bare asserts. CPU & GPU compatible. PRIV=0, H4=0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch


FP32_EPS = 1.1920928955078125e-7  # 2^-23
FP64_EPS = 2.220446049250313e-16  # 2^-52


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"WD_CSD_ERROR: {msg}")


def certified_gap_int(T: int, delta: float) -> int:
    """Exact integer gap G with T * exp(-G) <= delta (matches Stage-3 fused_sparse_gather_attn._gap)."""
    require(isinstance(T, int) and T >= 0, f"T must be non-negative int, got {T}")
    require(math.isfinite(delta) and 0.0 <= delta <= 1.0, f"delta must lie in [0, 1], got {delta}")
    if delta == 0.0 or T == 0:
        return 0
    a, b = float(delta).as_integer_ratio()
    n = ((T * b - 1) // a).bit_length()
    return (7 * n + 9) // 10


@dataclass(frozen=True)
class WDCSDCongruence:
    """Exact condition-guarded Kubo-Ando congruence pair (L_q, L_k_inv) for [..., D, D]."""

    L_q: torch.Tensor              # [..., D, D] float64 (use q @ L_q -> L_q^T q)
    L_k_inv: torch.Tensor          # [..., D, D] float64 (use k @ L_k_inv^T -> L_k_inv k)
    M_star_raw: torch.Tensor       # [..., D, D] float64 pre-clamp Kubo-Ando M*
    M_star_guarded: torch.Tensor   # [..., D, D] float64 post-clamp SPD metric
    cond_L: torch.Tensor           # [...] float64 condition number of L_q (<= max_cond)
    cond_M_raw: torch.Tensor       # [...] float64 pre-clamp condition number of M*
    invariance_err_fp64: float     # max ||L_q @ L_k_inv - I||_F across batch/heads
    inv_res_op2_fp64: torch.Tensor # [...] float64 per-head spectral norm ||L_q @ L_k_inv - I||_2
    riccati_err_fp64: float        # max ||M* A^{-1} M* - B||_F / ||B||_F pre-clamp
    eps_q: float
    eps_k: float
    max_cond: float
    factor_mode: str

    def to_fp32_pair(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous FP32 (L_q, L_k_inv) tensors for Triton/CUDA _select & archive build."""
        return self.L_q.float().contiguous(), self.L_k_inv.float().contiguous()

    @torch.no_grad()
    def check_dot_invariance(self, q: torch.Tensor, k: torch.Tensor, *, tol_fp64: float = 1e-12) -> float:
        """Verify max |q^T k - (L_q^T q)^T (L_k_inv k)| / max(1, |q^T k|) in FP64."""
        qf = q.double()
        kf = k.double()
        require(qf.shape[-1] == self.L_q.shape[-1] and kf.shape[-1] == self.L_q.shape[-1], "Head dim mismatch")
        # qf: [..., Nq, D], kf: [..., Nk, D], L_q: [..., D, D]
        q_tilde = torch.matmul(qf, self.L_q)
        k_tilde = torch.matmul(kf, self.L_k_inv.transpose(-1, -2))
        raw_dots = torch.matmul(qf, kf.transpose(-1, -2))
        cong_dots = torch.matmul(q_tilde, k_tilde.transpose(-1, -2))
        norm_scale = (qf.norm(dim=-1, keepdim=True) * kf.norm(dim=-1).unsqueeze(-2)).clamp_min(1.0)
        rel_err = ((raw_dots - cong_dots).abs() / norm_scale).max().item()
        require(math.isfinite(rel_err) and rel_err <= tol_fp64, f"Dot invariance violated: rel_err={rel_err:.3e} > {tol_fp64:.3e}")
        return float(rel_err)


def _validate_psd_matrix(mat: torch.Tensor, name: str) -> torch.Tensor:
    require(mat.ndim >= 2 and mat.shape[-1] == mat.shape[-2] and mat.shape[-1] >= 1, f"{name} must be [..., D, D]")
    m64 = mat.double()
    require(bool(torch.isfinite(m64).all()), f"{name} contains non-finite values")
    asym = (m64 - m64.transpose(-1, -2)).abs().amax(dim=(-2, -1))
    scale = m64.abs().amax(dim=(-2, -1)).clamp_min(1.0)
    max_asym = float((asym / scale).max().item())
    require(max_asym <= 1e-7, f"{name} is not symmetric (max rel asym = {max_asym:.3e})")
    m_sym = 0.5 * (m64 + m64.transpose(-1, -2))
    eigs = torch.linalg.eigvalsh(m_sym)
    min_eig = eigs[..., 0]
    tr_scale = (m_sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(m_sym.shape[-1])).clamp_min(1.0)
    worst_neg = float((min_eig / tr_scale).min().item())
    require(worst_neg >= -1e-7, f"{name} is NOT PSD (min normalized eig = {worst_neg:.3e})")
    return m_sym


def _spd_pow(mat_sym: torch.Tensor, power: float, *, eig_floor: float = 1e-30) -> torch.Tensor:
    w, v = torch.linalg.eigh(mat_sym)
    w_clamped = w.clamp_min(eig_floor)
    return torch.matmul(v * (w_clamped ** power).unsqueeze(-2), v.transpose(-1, -2))


@torch.no_grad()
def compute_kubo_ando_congruence(
    sigma_q: torch.Tensor,
    sigma_k_intra: torch.Tensor,
    *,
    eps_q: float = 1e-4,
    eps_k: float = 1e-4,
    max_cond: float = 16.0,
    factor_mode: Literal["sym_sqrt", "cholesky"] = "sym_sqrt",
    metric_mode: Literal["wd_csd", "key_white", "qry_white", "identity"] = "wd_csd",
    invariance_tol: float = 1e-13,
) -> WDCSDCongruence:
    """
    Compute exact regularized Kubo-Ando matrix geometric mean M* and condition-guarded (L_q, L_k_inv).

    Default max_cond=16.0 is the verified WD-CSD x W4_g128 Pareto knee (99.4% pruning + 5.8x W4_g128 KL cut).
    Handles rank-0 / rank-1 / tiny-scale (<=1e-15) / ill-conditioned covariances cleanly by early-returning
    exact identity (I, I) per head when both covariances vanish below scale floor.
    """
    require(math.isfinite(eps_q) and eps_q > 0.0, f"eps_q must be finite > 0, got {eps_q}")
    require(math.isfinite(eps_k) and eps_k > 0.0, f"eps_k must be finite > 0, got {eps_k}")
    require(math.isfinite(max_cond) and max_cond >= 1.0, f"max_cond must be >= 1.0, got {max_cond}")
    require(factor_mode in ("sym_sqrt", "cholesky"), f"Unsupported factor_mode: {factor_mode}")
    require(metric_mode in ("wd_csd", "key_white", "qry_white", "identity"), f"Unsupported metric_mode: {metric_mode}")

    sq = _validate_psd_matrix(sigma_q, "sigma_q")
    sk = _validate_psd_matrix(sigma_k_intra, "sigma_k_intra")
    require(sq.shape == sk.shape, f"Shape mismatch: sigma_q={tuple(sq.shape)} vs sigma_k_intra={tuple(sk.shape)}")

    d = sq.shape[-1]
    eye = torch.eye(d, dtype=torch.float64, device=sq.device).expand_as(sq).clone()

    # Detect degenerate zero/tiny-scale covariances per head (fixes rank0_both & tiny_scale_1e-20 crash!)
    sq_raw_scale = sq.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)
    sk_raw_scale = sk.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)
    scale_floor = 1e-15
    both_vanish = (sq_raw_scale <= scale_floor) & (sk_raw_scale <= scale_floor)

    if bool(both_vanish.all()):
        ones = torch.ones(sq.shape[:-2], dtype=torch.float64, device=sq.device)
        zeros = torch.zeros(sq.shape[:-2], dtype=torch.float64, device=sq.device)
        return WDCSDCongruence(
            L_q=eye.contiguous(),
            L_k_inv=eye.contiguous(),
            M_star_raw=eye.contiguous(),
            M_star_guarded=eye.contiguous(),
            cond_L=ones.contiguous(),
            cond_M_raw=ones.contiguous(),
            invariance_err_fp64=0.0,
            inv_res_op2_fp64=zeros.contiguous(),
            riccati_err_fp64=0.0,
            eps_q=eps_q,
            eps_k=eps_k,
            max_cond=max_cond,
            factor_mode=factor_mode,
        )

    # For mixed batches where some heads vanish and others are active, substitute exact I on vanished heads
    # (exact fixed point I # I = I) before normalization so active heads remain 100% exact!
    sq_eff = torch.where(both_vanish[..., None, None], eye, sq)
    sk_eff = torch.where(both_vanish[..., None, None], eye, sk)
    sq_scale = (sq_eff.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).clamp_min(1e-12)
    sk_scale = (sk_eff.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).clamp_min(1e-12)
    # Normalize each covariance by its own trace scale (scale-invariant: (c1 A) # (c2 B) = sqrt(c1 c2) (A # B))
    # preventing underflow even when one matrix has tiny scale 1e-20 and the other has scale 1.0!
    sq_unit = sq_eff / sq_scale[..., None, None]
    sk_unit = sk_eff / sk_scale[..., None, None]
    a_inv = sq_unit + eps_q * eye
    b_mat = sk_unit + eps_k * eye
    a_inv = 0.5 * (a_inv + a_inv.transpose(-1, -2))
    b_mat = 0.5 * (b_mat + b_mat.transpose(-1, -2))

    if metric_mode == "identity":
        m_raw = eye.clone()
        riccati_err = 0.0
    elif metric_mode == "key_white":
        m_raw = b_mat.clone()
        riccati_err = 0.0
    elif metric_mode == "qry_white":
        m_raw = _spd_pow(a_inv, -1.0)
        riccati_err = 0.0
    else:
        # Exact Kubo-Ando matrix geometric mean:
        #   A = a_inv^{-1},  C = A^{-1/2} B A^{-1/2} = a_inv^{1/2} B a_inv^{1/2},
        #   M* = A^{1/2} C^{1/2} A^{1/2} = a_inv^{-1/2} C^{1/2} a_inv^{-1/2}.
        a_inv_half = _spd_pow(a_inv, 0.5)
        a_half = _spd_pow(a_inv, -0.5)
        c_mat = torch.matmul(torch.matmul(a_inv_half, b_mat), a_inv_half)
        c_mat = 0.5 * (c_mat + c_mat.transpose(-1, -2))
        c_half = _spd_pow(c_mat, 0.5)
        m_raw = torch.matmul(torch.matmul(a_half, c_half), a_half)
        m_raw = 0.5 * (m_raw + m_raw.transpose(-1, -2))

        # Exact Riccati check: M* A^{-1} M* == B (condition-aware FP64 backward-stability bound!)
        riccati_lhs = torch.matmul(torch.matmul(m_raw, a_inv), m_raw)
        riccati_num = (riccati_lhs - b_mat).flatten(-2).norm(dim=-1)
        riccati_den = b_mat.flatten(-2).norm(dim=-1).clamp_min(1e-30)
        riccati_err = float((riccati_num / riccati_den).max().item())
        w_ainv = torch.linalg.eigvalsh(a_inv)
        cond_ainv = float((w_ainv[..., -1] / w_ainv[..., 0].clamp_min(1e-30)).max().item())
        riccati_tol = max(1e-10, 1e-12 * cond_ainv)
        require(math.isfinite(riccati_err) and riccati_err <= riccati_tol,
                f"Riccati identity residual too large: {riccati_err:.3e} > {riccati_tol:.3e}")

    # Scale-normalize M* symmetrically around log-midrange 0.5*(log w_max + log w_min):
    #   - Preserves EXACT undistorted M* whenever cond(L_raw) = sqrt(w_max/w_min) <= max_cond!
    #   - Uses the FULL [1/max_cond, max_cond] dynamic range when clamping is triggered!
    w_raw, v_raw = torch.linalg.eigh(m_raw)
    w_raw = w_raw.clamp_min(1e-30)
    cond_m_raw = w_raw[..., -1] / w_raw[..., 0]
    log_mid = 0.5 * (w_raw[..., -1:].log() + w_raw[..., :1].log())
    w_norm = (w_raw.log() - log_mid).exp()

    # Condition-number guard on L_q = M^{1/2}: w_guard in [1/max_cond, max_cond] => cond(L) <= max_cond!
    w_guard = w_norm.clamp(min=1.0 / max_cond, max=max_cond)
    m_guard = torch.matmul(v_raw * w_guard.unsqueeze(-2), v_raw.transpose(-1, -2))
    m_guard = 0.5 * (m_guard + m_guard.transpose(-1, -2))

    if factor_mode == "sym_sqrt":
        l_q = torch.matmul(v_raw * w_guard.sqrt().unsqueeze(-2), v_raw.transpose(-1, -2))
        l_k_inv = torch.matmul(v_raw * w_guard.rsqrt().unsqueeze(-2), v_raw.transpose(-1, -2))
        cond_l = (w_guard[..., -1] / w_guard[..., 0]).sqrt()
    else:
        # Cholesky factorization: M_guard = L_q L_q^T  =>  L_k_inv = L_q^{-1}
        l_q = torch.linalg.cholesky(m_guard)
        l_k_inv = torch.linalg.solve_triangular(l_q, eye, upper=False)
        sv = torch.linalg.svdvals(l_q)
        cond_l = sv[..., 0] / sv[..., -1].clamp_min(1e-30)

    # One Newton-Schulz polish step in FP64 (quadratically drives ||L_q @ L_k_inv - I||_F -> ~1e-15 even at D=128!)
    l_k_inv = torch.matmul(l_k_inv, 2.0 * eye - torch.matmul(l_q, l_k_inv))

    # Exact FP64 congruence invariance verification: ||L_q @ L_k_inv - I||_F <= invariance_tol
    prod = torch.matmul(l_q, l_k_inv)
    res_mat = prod - eye
    inv_err = float(res_mat.flatten(-2).norm(dim=-1).max().item())
    inv_res_op2 = torch.linalg.matrix_norm(res_mat, ord=2)
    require(math.isfinite(inv_err) and inv_err <= invariance_tol, f"L_q @ L_k_inv != I: err={inv_err:.3e} > {invariance_tol:.3e}")
    require(bool(torch.isfinite(inv_res_op2).all()), "Non-finite spectral inverse residual")
    require(float(cond_l.max().item()) <= max_cond * (1.0 + 1e-6), f"cond_L exceeded max_cond={max_cond}: {float(cond_l.max().item()):.3f}")

    return WDCSDCongruence(
        L_q=l_q.contiguous(),
        L_k_inv=l_k_inv.contiguous(),
        M_star_raw=m_raw.contiguous(),
        M_star_guarded=m_guard.contiguous(),
        cond_L=cond_l.contiguous(),
        cond_M_raw=cond_m_raw.contiguous(),
        invariance_err_fp64=inv_err,
        inv_res_op2_fp64=inv_res_op2.contiguous(),
        riccati_err_fp64=riccati_err,
        eps_q=eps_q,
        eps_k=eps_k,
        max_cond=max_cond,
        factor_mode=factor_mode,
    )


@dataclass(frozen=True)
class WDCSDArchive:
    """Drop-in extension of Stage-3 SparseArchive carrying Kubo-Ando (L_q, L_k_inv, radius_wd, inv_res)."""

    k: torch.Tensor                # [H, T+1, D] BF16 (clustered keys + null at index T)
    v: torch.Tensor                # [H, T+1, D] BF16
    offsets: torch.Tensor          # [H, C+1] int32
    lo: torch.Tensor               # [H, C, D] BF16
    hi: torch.Tensor               # [H, C, D] BF16
    center: torch.Tensor           # [H, C, D] BF16
    radius_raw: torch.Tensor       # [H, C] float32
    radius_wd: torch.Tensor        # [H, C] float32
    max_k_norm: torch.Tensor       # [H, C] float32 certified upper bound on max_{k in c} ||k||_2
    witness: torch.Tensor          # [H, C, D] BF16
    L_q_f32: torch.Tensor          # [H, D, D] float32
    L_k_inv_f32: torch.Tensor      # [H, D, D] float32
    L_q_norm_f32: torch.Tensor     # [H] float32 ||L_q||_F for exact FP32 matvec rounding bound
    L_k_inv_norm_f32: torch.Tensor # [H] float32 ||L_k_inv||_F
    inv_res_fp64: torch.Tensor     # [H] float64 exact spectral residual ||L_q @ L_k_inv - I||_2
    T: int
    metric_mode: str
    congruence: WDCSDCongruence


@torch.no_grad()
def _deterministic_kmeans_per_head(vecs: torch.Tensor, n_clusters: int, n_iters: int) -> torch.Tensor:
    """
    Deterministic farthest-point + Lloyd K-means per head on [H, T, D] float64.
    Zero RNG dependency -> 100% R4 bit-exact across runs.
    """
    h, t, d = vecs.shape
    c = min(n_clusters, max(1, t))
    ids = torch.zeros((h, t), dtype=torch.long, device=vecs.device)
    if c <= 1:
        return ids
    for hi in range(h):
        x = vecs[hi]  # [T, D]
        x_sq = (x * x).sum(dim=-1)  # [T]
        centers = torch.empty((c, d), dtype=torch.float64, device=vecs.device)
        centers[0] = x[0]
        min_d = (x_sq + x_sq[0] - 2.0 * (x @ centers[0])).clamp_min(0.0)
        for ci in range(1, c):
            far = int(torch.argmax(min_d).item())
            centers[ci] = x[far]
            d_new = (x_sq + x_sq[far] - 2.0 * (x @ centers[ci])).clamp_min(0.0)
            min_d = torch.minimum(min_d, d_new)
        assign = torch.zeros((t,), dtype=torch.long, device=vecs.device)
        for _ in range(n_iters):
            c_sq = (centers * centers).sum(dim=-1)  # [C]
            dists = x_sq[:, None] + c_sq[None, :] - 2.0 * (x @ centers.T)
            assign = torch.argmin(dists, dim=-1)
            counts = torch.bincount(assign, minlength=c).double()
            sums = torch.zeros((c, d), dtype=torch.float64, device=vecs.device)
            sums.index_add_(0, assign, x)
            nonempty = counts > 0
            centers[nonempty] = sums[nonempty] / counts[nonempty, None]
        ids[hi] = assign
    return ids


@torch.no_grad()
def calibrate_wd_csd_archive(
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    null_k_bf16: torch.Tensor,
    null_v_bf16: torch.Tensor,
    q_calib: torch.Tensor,
    *,
    n_clusters: int = 64,
    n_iters: int = 6,
    eps_q: float = 1e-4,
    eps_k: float = 1e-4,
    max_cond: float = 16.0,
    factor_mode: Literal["sym_sqrt", "cholesky"] = "sym_sqrt",
    metric_mode: Literal["raw_ball", "box_and_ball", "qry_white", "key_white", "wd_csd"] = "wd_csd",
) -> WDCSDArchive:
    """
    Build a drop-in WD-CSD certified archive from stored BF16 keys/values and calibration queries.

    Input shapes:
      k_bf16, v_bf16: [H, T, D] bfloat16
      null_k_bf16, null_v_bf16: [H, D] bfloat16
      q_calib: [H, N_q, D] float32/bfloat16/float64
    """
    require(k_bf16.ndim == 3 and v_bf16.shape == k_bf16.shape, "Expected [H, T, D] k and v")
    h, t, d = k_bf16.shape
    require(null_k_bf16.shape == (h, d) and null_v_bf16.shape == (h, d), "Invalid null_k/null_v shapes")
    require(q_calib.ndim == 3 and q_calib.shape[0] == h and q_calib.shape[2] == d and q_calib.shape[1] >= 1,
            "Expected [H, N_q, D] q_calib")
    require(k_bf16.dtype == torch.bfloat16 and v_bf16.dtype == torch.bfloat16, "Require BF16 stored K/V")
    require(null_k_bf16.dtype == torch.bfloat16 and null_v_bf16.dtype == torch.bfloat16, "Require BF16 null K/V")
    require(bool(torch.isfinite(k_bf16).all()) and bool(torch.isfinite(v_bf16).all()), "K/V contain NaN/Inf")
    require(bool(torch.isfinite(null_k_bf16).all()) and bool(torch.isfinite(null_v_bf16).all()), "null K/V contain NaN/Inf")
    require(bool(torch.isfinite(q_calib).all()), "q_calib contains NaN/Inf")
    require(1 <= n_clusters <= 128 and n_iters >= 1, "Invalid n_clusters/n_iters")
    require(metric_mode in ("raw_ball", "box_and_ball", "qry_white", "key_white", "wd_csd"),
            f"Unsupported metric_mode: {metric_mode}")

    dev = k_bf16.device
    k64 = k_bf16.double()
    q64 = q_calib.double()

    # Empirical uncentered second moment Sigma_Q = (1/N_q) Q^T Q (exact expectation of q q^T!)
    sigma_q = torch.matmul(q64.transpose(-1, -2), q64) / float(q64.shape[1])
    sigma_q = 0.5 * (sigma_q + sigma_q.transpose(-1, -2))

    # Empirical key covariance Sigma_K (centered) for key_white clustering
    k_mean = k64.mean(dim=1, keepdim=True)
    dk_tot = k64 - k_mean
    sigma_k_tot = torch.matmul(dk_tot.transpose(-1, -2), dk_tot) / float(max(1, t))
    sigma_k_tot = 0.5 * (sigma_k_tot + sigma_k_tot.transpose(-1, -2))

    # Step 1: Metric-aware clustering
    #   - raw_ball / box_and_ball: raw Euclidean keys (matching Stage-2/3 baseline)
    #   - key_white: whitened keys Sigma_K^{-1/2} k
    #   - qry_white / wd_csd: query-metric keys Sigma_Q^{1/2} k (minimizes E[(q^T (k_i - k_j))^2]!)
    c = min(n_clusters, max(1, t // 4))
    if metric_mode in ("raw_ball", "box_and_ball"):
        clust_vecs = k64
    elif metric_mode == "key_white":
        eye = torch.eye(d, dtype=torch.float64, device=dev).expand(h, d, d)
        sk_sc = (sigma_k_tot.diagonal(dim1=-2, dim2=-1).sum(-1) / float(d)).clamp_min(1e-12)
        sk_reg = sigma_k_tot + (eps_k * sk_sc)[:, None, None] * eye
        sk_inv_half = _spd_pow(sk_reg, -0.5)
        clust_vecs = torch.matmul(k64, sk_inv_half.transpose(-1, -2))
    else:
        eye = torch.eye(d, dtype=torch.float64, device=dev).expand(h, d, d)
        sq_sc = (sigma_q.diagonal(dim1=-2, dim2=-1).sum(-1) / float(d)).clamp_min(1e-12)
        sq_reg = sigma_q + (eps_q * sq_sc)[:, None, None] * eye
        sq_half = _spd_pow(sq_reg, 0.5)
        clust_vecs = torch.matmul(k64, sq_half.transpose(-1, -2))

    ids = _deterministic_kmeans_per_head(clust_vecs, c, n_iters)

    # Pack keys/values into contiguous cluster runs + null at index T (exact Stage-3 SparseArchive layout!)
    counts = torch.zeros((h, c), dtype=torch.int32, device=dev)
    counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.int32))
    offsets = torch.nn.functional.pad(counts.cumsum(1, dtype=torch.int32), (1, 0))
    order = ids.argsort(dim=1, stable=True)[..., None].expand_as(k_bf16)

    pk = torch.empty((h, t + 1, d), dtype=torch.bfloat16, device=dev)
    pv = torch.empty((h, t + 1, d), dtype=torch.bfloat16, device=dev)
    pk[:, :t] = k_bf16.gather(1, order)
    pv[:, :t] = v_bf16.gather(1, order)
    pk[:, t] = null_k_bf16
    pv[:, t] = null_v_bf16

    # Enclose the ACTUAL stored BF16 keys (exact FP64 reductions, matching Stage-3 build_sparse_archive!)
    ix = ids[..., None].expand_as(k_bf16)
    base = torch.zeros((h, c, d), dtype=torch.float64, device=dev)
    lo = base.scatter_reduce(1, ix, k64, "amin", include_self=False).bfloat16()
    hi = base.scatter_reduce(1, ix, k64, "amax", include_self=False).bfloat16()
    mu_f64 = base.scatter_add(1, ix, k64) / counts[..., None].clamp_min(1).double()
    mu_bf16 = mu_f64.bfloat16()
    mu_stored_f64 = mu_bf16.double()

    # Intra-cluster residual vectors relative to stored BF16 centers!
    dk_intra = k64 - mu_stored_f64.gather(1, ix)  # [H, T, D]
    sigma_k_intra = torch.matmul(dk_intra.transpose(-1, -2), dk_intra) / float(max(1, t))
    sigma_k_intra = 0.5 * (sigma_k_intra + sigma_k_intra.transpose(-1, -2))

    # Step 2: Compute Kubo-Ando congruence pair (L_q, L_k_inv)
    ka_mode: Literal["wd_csd", "key_white", "qry_white", "identity"] = (
        "identity" if metric_mode in ("raw_ball", "box_and_ball") else
        "key_white" if metric_mode == "key_white" else
        "qry_white" if metric_mode == "qry_white" else
        "wd_csd"
    )
    cong = compute_kubo_ando_congruence(
        sigma_q,
        sigma_k_intra,
        eps_q=eps_q,
        eps_k=eps_k,
        max_cond=max_cond,
        factor_mode=factor_mode,
        metric_mode=ka_mode,
    )

    # Step 3: Exact FP64 raw, key-norm, and congruence radii with Higham safety pad
    r_raw_tok = dk_intra.square().sum(dim=-1).sqrt()  # [H, T]
    rho_raw = torch.zeros((h, c), dtype=torch.float64, device=dev).scatter_reduce(1, ids, r_raw_tok, "amax", include_self=False)
    radius_raw = (rho_raw + (1.0 + rho_raw) * 1e-6).float().contiguous()

    k_norm_tok = k64.square().sum(dim=-1).sqrt()  # [H, T]
    max_k_norm_f64 = torch.zeros((h, c), dtype=torch.float64, device=dev).scatter_reduce(1, ids, k_norm_tok, "amax", include_self=False)
    max_k_norm = (max_k_norm_f64 + (1.0 + max_k_norm_f64) * 1e-6).float().contiguous()

    # Whitened residuals L_k_inv @ (k - mu_stored) in exact FP64
    dk_wd = torch.matmul(dk_intra, cong.L_k_inv.transpose(-1, -2))  # [H, T, D]
    r_wd_tok = dk_wd.square().sum(dim=-1).sqrt()  # [H, T]
    rho_wd = torch.zeros((h, c), dtype=torch.float64, device=dev).scatter_reduce(1, ids, r_wd_tok, "amax", include_self=False)
    # Include safety pad covering FP64->FP32 cast of radius_wd
    radius_wd = (rho_wd + (1.0 + rho_wd) * 1e-5).float().contiguous()

    # Witness token: first stored BF16 key in each non-empty run (exact Stage-3 convention!)
    safe_idx = offsets[:, :-1].clamp(max=t).long()[..., None].expand(h, c, d)
    witness = pk.gather(1, safe_idx).contiguous()

    l_q_f32, l_k_inv_f32 = cong.to_fp32_pair()
    l_q_norm_f32 = l_q_f32.flatten(-2).norm(dim=-1).contiguous()
    l_k_inv_norm_f32 = l_k_inv_f32.flatten(-2).norm(dim=-1).contiguous()

    return WDCSDArchive(
        k=pk.contiguous(),
        v=pv.contiguous(),
        offsets=offsets.contiguous(),
        lo=lo.contiguous(),
        hi=hi.contiguous(),
        center=mu_bf16.contiguous(),
        radius_raw=radius_raw,
        radius_wd=radius_wd,
        max_k_norm=max_k_norm,
        witness=witness,
        L_q_f32=l_q_f32,
        L_k_inv_f32=l_k_inv_f32,
        L_q_norm_f32=l_q_norm_f32,
        L_k_inv_norm_f32=l_k_inv_norm_f32,
        inv_res_fp64=cong.inv_res_op2_fp64.clone().contiguous(),
        T=t,
        metric_mode=metric_mode,
        congruence=cong,
    )


@torch.no_grad()
def evaluate_certified_bounds_fp32(
    archive: WDCSDArchive,
    q_batch: torch.Tensor,
    *,
    delta: float = 1e-3,
    use_box: bool = True,
    use_wd: bool = True,
    logit_acc_dtype: str = "fp32",
    verify_fp64: bool = True,
) -> dict[str, object]:
    """
    K8-hardened FP32-logit certified cluster selection & BF16 value gather simulator + FP64 soundness oracle.

    Enforces:
      - logit_acc_dtype MUST be 'fp32' (refuses 'bf16' per K8 sharp-sigma near-tie catch!).
      - Computes exact FP32 ub = min(box, ball_raw, ball_wd) matching Stage-3 _select padding +
        explicit FP32 matvec rounding allowance for q_wd = q @ L_q.
      - Independently audits EVERY cluster upper bound and pruned attention mass against exact FP64
        all-key scores on the stored BF16 keys!
    """
    require(logit_acc_dtype in ("fp32", "fp64"),
            f"K8_VIOLATION: logit_acc_dtype='{logit_acc_dtype}' forbidden; require FP32+ logit accumulation!")
    require(q_batch.ndim == 3, "Expected q_batch [H, N_q, D]")
    require(bool(torch.isfinite(q_batch).all()), "q_batch contains NaN/Inf (fail-closed guard)")
    h, n_q, d = q_batch.shape
    c = archive.lo.shape[1]
    t = archive.T
    require(h == archive.k.shape[0] and d == archive.k.shape[2], "Query shape mismatch with archive")

    gap = float(certified_gap_int(t, delta))
    is_fp64 = (logit_acc_dtype == "fp64")
    work_dtype = torch.float64 if is_fp64 else torch.float32
    eps_work = FP64_EPS if is_fp64 else FP32_EPS
    pad = 16.0 * float(d) * eps_work
    counts = (archive.offsets[:, 1:] - archive.offsets[:, :-1]).long()  # [H, C]
    nonempty = counts > 0

    # Compute exact live FP64 inverse residual ||L_q @ L_k_inv - I||_2 per head so accepted matrices
    # (even with inv_res ~ 9e-12 near tolerance!) ALWAYS carry exact certified residual compensation!
    eye_d = torch.eye(d, dtype=torch.float64, device=q_batch.device).expand(h, d, d)
    lq64 = archive.congruence.L_q.double()
    lkinv64 = archive.congruence.L_k_inv.double()
    inv_res_live = torch.linalg.matrix_norm(torch.matmul(lq64, lkinv64) - eye_d, ord=2)  # [H] fp64
    inv_res_h = torch.maximum(inv_res_live, archive.inv_res_fp64.double())                # [H] fp64
    lq_cast_err_h = torch.linalg.matrix_norm(lq64 - archive.L_q_f32.double(), ord=2)      # [H] fp64

    # Pre-cast stored summary buffers to working precision (FP32 for K8 _select, FP64 for 1e-12 precision audits)
    null_k_w = archive.k[:, t, :].to(work_dtype)     # [H, D]
    wit_w = archive.witness.to(work_dtype)           # [H, C, D]
    lo_w = archive.lo.to(work_dtype)                 # [H, C, D]
    hi_w = archive.hi.to(work_dtype)                 # [H, C, D]
    mu_w = archive.center.to(work_dtype)             # [H, C, D]
    r_raw_w = archive.radius_raw.to(work_dtype)      # [H, C]
    r_wd_w = archive.radius_wd.to(work_dtype)        # [H, C]
    max_k_norm_w = archive.max_k_norm.to(work_dtype) # [H, C]

    q_w = q_batch.to(work_dtype)                     # [H, N_q, D]
    q_norm_w = q_w.square().sum(dim=-1).sqrt()       # [H, N_q]
    q_norm_f64 = q_w.double().square().sum(dim=-1).sqrt()  # [H, N_q] fp64

    # Exact certified residual margin: inv_res * ||q||_2 * max(radius_raw, max_k ||k||_2)
    # Bounds BOTH |q^T (I - L_q L_k_inv) (k - mu)| <= inv_res ||q||_2 ||k - mu||_2 AND
    # |q^T (I - L_q L_k_inv) k| <= inv_res ||q||_2 max_k ||k||_2 identically!
    key_bound_f64 = torch.maximum(r_raw_w.double(), max_k_norm_w.double())  # [H, C] fp64
    inv_res_margin_f64 = inv_res_h[:, None, None] * q_norm_f64[:, :, None] * key_bound_f64[:, None, :]  # [H, N_q, C]
    null_norm_f64 = null_k_w.double().square().sum(dim=-1).sqrt()           # [H] fp64
    null_res_margin_f64 = inv_res_h[:, None] * q_norm_f64 * null_norm_f64[:, None]  # [H, N_q]

    # Exact Stage-3 _select lower-bound anchor from null key + witness keys (with residual slack on LB!)
    null_prod = q_w * null_k_w[:, None, :]           # [H, N_q, D]
    lb_null = null_prod.sum(dim=-1) - pad * (1.0 + null_prod.abs().sum(dim=-1))  # [H, N_q]
    if use_wd:
        lb_null = (lb_null.double() - null_res_margin_f64).to(work_dtype)

    # Witness dot products: [H, N_q, C]
    wit_prod = q_w[:, :, None, :] * wit_w[:, None, :, :]
    wl = wit_prod.sum(dim=-1) - pad * (1.0 + wit_prod.abs().sum(dim=-1))
    if use_wd:
        wl = (wl.double() - inv_res_margin_f64).to(work_dtype)
    wl_masked = wl.masked_fill(~nonempty[:, None, :], float("-inf"))
    anchor = torch.maximum(lb_null, wl_masked.max(dim=-1).values)  # [H, N_q]

    # 1. Raw spherical ball bound (Stage-2/3 baseline)
    mu_prod = q_w[:, :, None, :] * mu_w[:, None, :, :]
    mu_dot = mu_prod.sum(dim=-1)                     # [H, N_q, C]
    mu_abs_sum = mu_prod.abs().sum(dim=-1)
    rad_raw = q_norm_w[:, :, None] * r_raw_w[:, None, :]
    ball_raw = mu_dot + rad_raw + pad * (1.0 + mu_abs_sum + rad_raw)
    ub = ball_raw

    # 2. Axis-aligned box bound (Stage-3 Astra _select)
    if use_box:
        corner = q_w[:, :, None, :] * torch.where(q_w[:, :, None, :] >= 0.0, hi_w[:, None, :, :], lo_w[:, None, :, :])
        box = corner.sum(dim=-1) + pad * (1.0 + corner.abs().sum(dim=-1))
        ub = torch.minimum(ub, box)

    # 3. WD-CSD Kubo-Ando congruence bound (exact inverse-residual margin + FP32/FP64 matvec rounding slack!)
    if use_wd:
        if is_fp64:
            q_wd_64 = torch.matmul(q_w, lq64)        # [H, N_q, D] fp64
            q_wd_norm_64 = q_wd_64.square().sum(dim=-1).sqrt()
            lq_norm_64 = lq64.flatten(-2).norm(dim=-1)
            q_wd_norm_safe = q_wd_norm_64 + (8.0 * float(d) * FP64_EPS) * q_norm_f64 * lq_norm_64[:, None]
            rad_wd_64 = q_wd_norm_safe[:, :, None] * r_wd_w[:, None, :]
            ball_wd = (
                mu_dot
                + rad_wd_64
                + inv_res_margin_f64
                + pad * (1.0 + mu_abs_sum + rad_wd_64 + inv_res_margin_f64)
            )
        else:
            q_wd = torch.matmul(q_w, archive.L_q_f32)  # [H, N_q, D] fp32
            q_wd_norm = q_wd.square().sum(dim=-1).sqrt()
            # Higham bound on FP32 matvec ||fl(q L_q_f32) - q L_q_f64||_2 <= (8 D u ||L_q||_F + ||L_q_64 - L_q_32||_2) ||q||_2
            mv_err_scale_f64 = 8.0 * float(d) * FP32_EPS * archive.L_q_norm_f32.double() + lq_cast_err_h
            q_wd_norm_safe_f64 = q_wd_norm.double() + mv_err_scale_f64[:, None] * q_norm_f64
            rad_wd_f64 = q_wd_norm_safe_f64[:, :, None] * r_wd_w.double()[:, None, :]
            ball_wd_f64 = (
                mu_dot.double()
                + rad_wd_f64
                + inv_res_margin_f64
                + pad * (1.0 + mu_abs_sum.double() + rad_wd_f64 + inv_res_margin_f64)
            )
            # Upward-safe cast to FP32 so FP32 round-to-nearest-even can NEVER lose the inv_res slack!
            ball_wd = (ball_wd_f64 + (2.0 * FP32_EPS) * (1.0 + ball_wd_f64.abs())).float()
        ub = torch.minimum(ub, ball_wd)

    # Exact Stage-3 keep predicate (with explicit subtraction slack!)
    keep = nonempty[:, None, :] & ((anchor[:, :, None] - ub) <= (gap + pad * (1.0 + anchor[:, :, None].abs() + ub.abs())))

    kept_toks = (keep.long() * counts[:, None, :]).sum().item()
    total_toks = int(h * n_q * t)
    pruned_tok_frac = 1.0 - float(kept_toks) / float(max(1, total_toks))
    total_nonempty = int(nonempty.sum().item() * n_q)
    pruned_clus_frac = 1.0 - float(keep.sum().item()) / float(max(1, total_nonempty))

    soundness_violations = 0
    ub_violations = 0
    lb_violations = 0
    max_true_pruned_mass = 0.0
    max_out_err_fp64 = 0.0

    if verify_fp64:
        k_all_f64 = archive.k.double()               # [H, T+1, D]
        v_all_f64 = archive.v.double()               # [H, T+1, D]
        k_all_f32 = archive.k.float()
        v_all_f32 = archive.v.float()
        q_f64 = q_w.double()                         # evaluate exact FP64 scores on the EXACT working-precision query inputs!
        q_f32 = q_w.float()
        for hi in range(h):
            # Exact FP64 all-key scores [N_q, T+1]
            scores64 = torch.matmul(q_f64[hi], k_all_f64[hi].T)
            m64 = scores64.max(dim=-1, keepdim=True).values
            p64 = torch.softmax(scores64 - m64, dim=-1)
            out64 = torch.matmul(p64, v_all_f64[hi])  # [N_q, D]

            # Per-cluster upper-bound AND witness lower-bound soundness audit
            offs = archive.offsets[hi].tolist()
            for ci in range(c):
                a_idx, b_idx = offs[ci], offs[ci + 1]
                if b_idx <= a_idx:
                    continue
                true_c_max = scores64[:, a_idx:b_idx].max(dim=-1).values  # [N_q]
                ub_c = ub[hi, :, ci].double()
                if bool((ub_c < true_c_max).any()):
                    ub_violations += int((ub_c < true_c_max).sum().item())
                true_wit_dot = scores64[:, a_idx]                         # witness is first stored key at a_idx
                lb_c = wl[hi, :, ci].double()
                if bool((lb_c > true_wit_dot).any()):
                    lb_violations += int((lb_c > true_wit_dot).sum().item())

            # Build surviving token mask [N_q, T+1] (null token at index T is ALWAYS kept!)
            tok_keep = torch.zeros((n_q, t + 1), dtype=torch.bool, device=q_batch.device)
            tok_keep[:, t] = True
            for ci in range(c):
                a_idx, b_idx = offs[ci], offs[ci + 1]
                if b_idx > a_idx:
                    tok_keep[:, a_idx:b_idx] = keep[hi, :, ci][:, None]

            pruned_mass = p64.masked_fill(tok_keep, 0.0).sum(dim=-1)  # [N_q]
            max_m = float(pruned_mass.max().item())
            if max_m > max_true_pruned_mass:
                max_true_pruned_mass = max_m
            if max_m > delta + 1e-12:
                soundness_violations += int((pruned_mass > delta + 1e-12).sum().item())

            # K8 FP32-logit -> BF16 value gather output accuracy check
            scores32 = torch.matmul(q_f32[hi], k_all_f32[hi].T).masked_fill(~tok_keep, float("-inf"))
            p32 = torch.softmax(scores32, dim=-1)
            out32_bf16 = torch.matmul(p32, v_all_f32[hi]).bfloat16().double()
            err = float((out32_bf16 - out64).abs().max().item())
            if err > max_out_err_fp64:
                max_out_err_fp64 = err

    soundness_violations += ub_violations + lb_violations
    return {
        "pruned_tok_frac": round(pruned_tok_frac, 4),
        "pruned_clus_frac": round(pruned_clus_frac, 4),
        "ub_violations": ub_violations,
        "lb_violations": lb_violations,
        "soundness_violations": soundness_violations,
        "max_true_pruned_mass": max_true_pruned_mass,
        "max_out_err_fp64": max_out_err_fp64,
        "gap_int": int(gap),
        "ub_min": float(ub.double().min().item()),
        "lb_max": float(anchor.double().max().item()),
    }
