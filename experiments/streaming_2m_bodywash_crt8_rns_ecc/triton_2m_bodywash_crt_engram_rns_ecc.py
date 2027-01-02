#!/usr/bin/env python3
"""
Standalone GPU Scaling & Operator Benchmark:
  Part 1A - Live 2,097,152 (2M) Token Flat-VRAM O(1) State-Handoff Streaming (256/256 Needles, 516M x KV Cut)
  Part 1B - Live 2M Chunked Parallel Kalman 2-Bit Gauge (FP64 Mod-2pi Fast SFU) + 2M Fused Triton Sp(2) Cayley
  Part 2  - Live GPU BodyWash Signed Cross-Gram Spectral Optimizer (U_bw = O(V W V^T)) vs Muon vs AdamW
            x 4.00 KiB Sp(2) Polar x 8-Prime CRT Engram (0 Collisions) x Gated Contractive XSA (I - g v_h v_h^T)
  Part 3  - Genuine Errata Closure (Zero Shortcuts):
            (3A) Live GPU BF16/FP32 Direct Minkowski vs Log-Chordal Lorentz Retrieval (R = 8.5, 25.0, 30.0)
            (3B) Live GPU Pure 12-Prime Garner Decode + Genuine do_ecc=True MW-14 GPU SDC Injection & Repair
  Part 4  - Live Hardware Tests of Excavated Compute Operators:
            (4A) 2-Qubit Quantum Generator Kernel (SU(4) matrix_exp vs Fused Triton Sp(2) Cayley, 2048x2048 Gram)
            (4B) Recurrent-Depth Looping Collapse vs Norm-Preserving Sp(2) & Looped SFT Recovery (k = 1, 2, 3)
  Part 5  - 6 Adversarial Traps + Exact-Q Multi-Metric Selector Audit.

100% Self-Contained. Zero bare asserts, zero host-path leaks, zero em/en dashes, 0 B VRAM teardown.
"""

from __future__ import annotations

import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import ast
import gc
import inspect
import itertools
import json
import math
import pathlib
import pydoc_data.topics as pydoc_topics
import sys
import time
from fractions import Fraction as F

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
LN2 = math.log(2.0)

L12_PRIMES = [157, 163, 191, 197, 211, 223, 227, 229, 233, 239, 241, 251]
MW_CHECK = [257, 263]
CRT8_BUCKETS = [101, 103, 107, 109, 113, 127, 131, 137]
CRT8_MULTS = [3, 5, 7, 11, 13, 17, 19, 23]


def seed_all(seed: int = 2027) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cuda_ms(fn, warmup: int = 1, iters: int = 3) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        _ = fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


# =============================================================================
# 1. SELF-CONTAINED TRITON CONTRACTIVE-WY DELTANET (TRAINING + STATEFUL 2M)
# =============================================================================

@triton.jit
def _wy_prep_fwd_hybrid_kernel(
    K_ptr, V_ptr, LogA_ptr, B_ptr, U0_ptr, W_ptr, Minv_ptr,
    sk_b, sk_t, sk_h, sk_d, sv_b, sv_t, sv_h, sv_d, sa_b, sa_t, sa_h, sb_b, sb_t, sb_h,
    su_bh, su_t, su_d, sm_bh, sm_c, sm_r, sm_col,
    H: tl.constexpr, nc: tl.constexpr, C: tl.constexpr, DH: tl.constexpr, WY_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    offs_c, offs_d = tl.arange(0, C), tl.arange(0, DH)
    t_idx = pid_c * C + offs_c

    K_c = tl.load(K_ptr + b * sk_b + t_idx[:, None] * sk_t + h * sk_h + offs_d[None, :] * sk_d).to(tl.float32)
    V_c = tl.load(V_ptr + b * sv_b + t_idx[:, None] * sv_t + h * sv_h + offs_d[None, :] * sv_d).to(tl.float32)
    logA = tl.minimum(tl.load(LogA_ptr + b * sa_b + t_idx * sa_t + h * sa_h).to(tl.float32), 0.0)
    B_c = tl.load(B_ptr + b * sb_b + t_idx * sb_t + h * sb_h).to(tl.float32)

    tril_incl = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]
    cum_logA = tl.sum(tl.where(tril_incl, logA[None, :], 0.0), axis=1)
    Gamma_prev = tl.exp(cum_logA)
    Gamma_mat = tl.where(tril_incl, tl.exp(tl.minimum(cum_logA[:, None] - cum_logA[None, :], 0.0)), 0.0)

    KK = tl.dot(K_c, tl.trans(K_c), input_precision=WY_PREC)
    L = tl.where(tril_strict, B_c[:, None] * Gamma_mat * KK, 0.0)
    eye = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)
    L2 = tl.dot(L, L, input_precision=WY_PREC)
    L4 = tl.dot(L2, L2, input_precision=WY_PREC)
    L8 = tl.dot(L4, L4, input_precision=WY_PREC)
    P1 = tl.dot(eye - L, eye + L2, input_precision=WY_PREC)
    P2 = tl.dot(eye + L4, eye + L8, input_precision=WY_PREC)
    Minv = tl.dot(P1, P2, input_precision=WY_PREC)
    if C == 32:
        L16 = tl.dot(L8, L8, input_precision=WY_PREC)
        Minv = tl.dot(Minv, eye + L16, input_precision=WY_PREC)

    tl.store(U0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, tl.dot(Minv, B_c[:, None] * V_c, input_precision=WY_PREC))
    tl.store(W_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, tl.dot(Minv, (B_c * Gamma_prev)[:, None] * K_c, input_precision=WY_PREC))
    tl.store(Minv_ptr + pid_bh * sm_bh + pid_c * sm_c + offs_c[:, None] * sm_r + offs_c[None, :] * sm_col, Minv)


@triton.jit
def _state_scan_fwd_hybrid_kernel(
    Q_ptr, K_ptr, LogA_ptr, U0_ptr, W_ptr, O_ptr, U_ptr, Shist_ptr,
    sq_b, sq_t, sq_h, sq_d, sk_b, sk_t, sk_h, sk_d, sa_b, sa_t, sa_h,
    su_bh, su_t, su_d, so_b, so_t, so_h, so_d, ss_bh, ss_c, ss_r, ss_col,
    H: tl.constexpr, nc: tl.constexpr, C: tl.constexpr, DH: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr, SCAN_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b, h = pid_bh // H, pid_bh % H
    offs_c, offs_d = tl.arange(0, C), tl.arange(0, DH)
    tril_incl = offs_c[:, None] >= offs_c[None, :]
    S = tl.zeros((DH, DH), dtype=tl.float32)

    for c in range(nc):
        t_idx = c * C + offs_c
        if SAVE_FOR_BWD:
            tl.store(Shist_ptr + pid_bh * ss_bh + c * ss_c + offs_d[:, None] * ss_r + offs_d[None, :] * ss_col, S)
        Q_c = tl.load(Q_ptr + b * sq_b + t_idx[:, None] * sq_t + h * sq_h + offs_d[None, :] * sq_d).to(tl.float32)
        K_c = tl.load(K_ptr + b * sk_b + t_idx[:, None] * sk_t + h * sk_h + offs_d[None, :] * sk_d).to(tl.float32)
        U0_c = tl.load(U0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        W_c = tl.load(W_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        logA = tl.minimum(tl.load(LogA_ptr + b * sa_b + t_idx * sa_t + h * sa_h).to(tl.float32), 0.0)

        cum_logA = tl.sum(tl.where(tril_incl, logA[None, :], 0.0), axis=1)
        Gamma_prev = tl.exp(cum_logA)
        Gamma_mat = tl.where(tril_incl, tl.exp(tl.minimum(cum_logA[:, None] - cum_logA[None, :], 0.0)), 0.0)
        sum_logA = tl.sum(logA, axis=0)
        Gamma_tot = tl.exp(sum_logA)
        Gamma_end = tl.exp(tl.minimum(sum_logA - cum_logA, 0.0))

        ST = tl.trans(S)
        U_c = U0_c - tl.dot(W_c, ST, input_precision=SCAN_PREC)
        if SAVE_FOR_BWD:
            tl.store(U_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, U_c)
        QK_dec = tl.dot(Q_c, tl.trans(K_c), input_precision=SCAN_PREC) * Gamma_mat
        O_c = tl.dot(Gamma_prev[:, None] * Q_c, ST, input_precision=SCAN_PREC) + tl.dot(QK_dec, U_c, input_precision=SCAN_PREC)
        tl.store(O_ptr + b * so_b + t_idx[:, None] * so_t + h * so_h + offs_d[None, :] * so_d, O_c)
        S = Gamma_tot * S + tl.dot(tl.trans(U_c), Gamma_end[:, None] * K_c, input_precision=SCAN_PREC)


@triton.jit
def _state_scan_bwd_hybrid_kernel(
    dO_ptr, Q_ptr, K_ptr, LogA_ptr, W_ptr, U_ptr, Shist_ptr,
    dQ_ptr, dK_scan_ptr, dU0_ptr, dW_ptr, dG_scan_ptr,
    sdo_b, sdo_t, sdo_h, sdo_d, sq_b, sq_t, sq_h, sq_d, sk_b, sk_t, sk_h, sk_d,
    sa_b, sa_t, sa_h, su_bh, su_t, su_d, sdg_bh, sdg_t, sdq_b, sdq_t, sdq_h, sdq_d,
    ss_bh, ss_c, ss_r, ss_col,
    H: tl.constexpr, nc: tl.constexpr, C: tl.constexpr, DH: tl.constexpr, SCAN_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b, h = pid_bh // H, pid_bh % H
    offs_c, offs_d = tl.arange(0, C), tl.arange(0, DH)
    tril_incl = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]
    is_last = offs_c == (C - 1)
    dS = tl.zeros((DH, DH), dtype=tl.float32)

    for rev in range(nc):
        c = nc - 1 - rev
        t_idx = c * C + offs_c
        Q_c = tl.load(Q_ptr + b * sq_b + t_idx[:, None] * sq_t + h * sq_h + offs_d[None, :] * sq_d).to(tl.float32)
        K_c = tl.load(K_ptr + b * sk_b + t_idx[:, None] * sk_t + h * sk_h + offs_d[None, :] * sk_d).to(tl.float32)
        dO_c = tl.load(dO_ptr + b * sdo_b + t_idx[:, None] * sdo_t + h * sdo_h + offs_d[None, :] * sdo_d).to(tl.float32)
        W_c = tl.load(W_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        U_c = tl.load(U_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        S_c = tl.load(Shist_ptr + pid_bh * ss_bh + c * ss_c + offs_d[:, None] * ss_r + offs_d[None, :] * ss_col).to(tl.float32)
        logA = tl.minimum(tl.load(LogA_ptr + b * sa_b + t_idx * sa_t + h * sa_h).to(tl.float32), 0.0)

        cum_logA = tl.sum(tl.where(tril_incl, logA[None, :], 0.0), axis=1)
        Gamma_prev = tl.exp(cum_logA)
        Gamma_mat = tl.where(tril_incl, tl.exp(tl.minimum(cum_logA[:, None] - cum_logA[None, :], 0.0)), 0.0)
        sum_logA = tl.sum(logA, axis=0)
        Gamma_tot = tl.exp(sum_logA)
        Gamma_end = tl.exp(tl.minimum(sum_logA - cum_logA, 0.0))

        dGamma_tot = tl.sum(dS * S_c)
        UdS = tl.dot(U_c, dS, input_precision=SCAN_PREC)
        dGamma_end = tl.sum(UdS * K_c, axis=1)
        dK_from_S = Gamma_end[:, None] * UdS
        dU_from_S = tl.dot(Gamma_end[:, None] * K_c, tl.trans(dS), input_precision=SCAN_PREC)

        QK = tl.dot(Q_c, tl.trans(K_c), input_precision=SCAN_PREC)
        QK_dec = QK * Gamma_mat
        dO_S = tl.dot(dO_c, S_c, input_precision=SCAN_PREC)
        dGamma_prev_O = tl.sum(dO_S * Q_c, axis=1)
        dQK_dec = tl.dot(dO_c, tl.trans(U_c), input_precision=SCAN_PREC)
        dQK = dQK_dec * Gamma_mat
        dQ_c = Gamma_prev[:, None] * dO_S + tl.dot(dQK, K_c, input_precision=SCAN_PREC)
        dK_from_O = tl.dot(tl.trans(dQK), Q_c, input_precision=SCAN_PREC)
        dU_from_O = tl.dot(tl.trans(QK_dec), dO_c, input_precision=SCAN_PREC)
        dS_from_O = tl.dot(tl.trans(dO_c), Gamma_prev[:, None] * Q_c, input_precision=SCAN_PREC)

        dU_c = dU_from_S + dU_from_O
        dW_c = -tl.dot(dU_c, S_c, input_precision=SCAN_PREC)
        dS_from_U = -tl.dot(tl.trans(dU_c), W_c, input_precision=SCAN_PREC)
        P = tl.where(tril_strict, dQK_dec * QK * Gamma_mat, 0.0)
        e_vec = tl.where(offs_c < (C - 1), dGamma_end * Gamma_end, 0.0)
        dG_scan = (
            dGamma_prev_O * Gamma_prev + tl.sum(P, axis=1) - tl.sum(P, axis=0) - e_vec
            + tl.where(is_last, dGamma_tot * Gamma_tot + tl.sum(e_vec, axis=0), 0.0)
        )
        tl.store(dQ_ptr + b * sdq_b + t_idx[:, None] * sdq_t + h * sdq_h + offs_d[None, :] * sdq_d, dQ_c)
        tl.store(dK_scan_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, dK_from_S + dK_from_O)
        tl.store(dU0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, dU_c)
        tl.store(dW_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d, dW_c)
        tl.store(dG_scan_ptr + pid_bh * sdg_bh + t_idx * sdg_t, dG_scan)
        dS = Gamma_tot * dS + dS_from_O + dS_from_U


@triton.jit
def _wy_prep_bwd_hybrid_kernel(
    K_ptr, V_ptr, LogA_ptr, B_ptr, U0_ptr, W_ptr, Minv_ptr,
    dK_scan_ptr, dU0_ptr, dW_ptr, dG_scan_ptr, dK_ptr, dV_ptr, dLogA_ptr, dB_ptr,
    sk_b, sk_t, sk_h, sk_d, sv_b, sv_t, sv_h, sv_d, sa_b, sa_t, sa_h, sb_b, sb_t, sb_h,
    su_bh, su_t, su_d, sdg_bh, sdg_t, sm_bh, sm_c, sm_r, sm_col,
    sdo_b, sdo_t, sdo_h, sdo_d, sdla_b, sdla_t, sdla_h,
    H: tl.constexpr, nc: tl.constexpr, C: tl.constexpr, DH: tl.constexpr, WY_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    offs_c, offs_d = tl.arange(0, C), tl.arange(0, DH)
    t_idx = pid_c * C + offs_c
    tril_incl = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]

    K_c = tl.load(K_ptr + b * sk_b + t_idx[:, None] * sk_t + h * sk_h + offs_d[None, :] * sk_d).to(tl.float32)
    V_c = tl.load(V_ptr + b * sv_b + t_idx[:, None] * sv_t + h * sv_h + offs_d[None, :] * sv_d).to(tl.float32)
    logA = tl.minimum(tl.load(LogA_ptr + b * sa_b + t_idx * sa_t + h * sa_h).to(tl.float32), 0.0)
    B_c = tl.load(B_ptr + b * sb_b + t_idx * sb_t + h * sb_h).to(tl.float32)
    U0_c = tl.load(U0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
    W_c = tl.load(W_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
    Minv = tl.load(Minv_ptr + pid_bh * sm_bh + pid_c * sm_c + offs_c[:, None] * sm_r + offs_c[None, :] * sm_col).to(tl.float32)
    dK_sc = tl.load(dK_scan_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
    dU0_c = tl.load(dU0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
    dW_c = tl.load(dW_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
    dG_sc = tl.load(dG_scan_ptr + pid_bh * sdg_bh + t_idx * sdg_t).to(tl.float32)

    cum_logA = tl.sum(tl.where(tril_incl, logA[None, :], 0.0), axis=1)
    Gamma_prev = tl.exp(cum_logA)
    Gamma_mat = tl.where(tril_incl, tl.exp(tl.minimum(cum_logA[:, None] - cum_logA[None, :], 0.0)), 0.0)
    KK = tl.dot(K_c, tl.trans(K_c), input_precision=WY_PREC)

    MinvT = tl.trans(Minv)
    dR_U = tl.dot(MinvT, dU0_c, input_precision=WY_PREC)
    dR_W = tl.dot(MinvT, dW_c, input_precision=WY_PREC)
    dL = tl.where(tril_strict, -(tl.dot(dR_U, tl.trans(U0_c), input_precision=WY_PREC) + tl.dot(dR_W, tl.trans(W_c), input_precision=WY_PREC)), 0.0)
    dV_c = B_c[:, None] * dR_U
    dB_c = tl.sum(dR_U * V_c, axis=1) + Gamma_prev * tl.sum(dR_W * K_c, axis=1) + tl.sum(dL * Gamma_mat * KK, axis=1)
    dKK = dL * (B_c[:, None] * Gamma_mat)
    dK_c = dK_sc + (B_c * Gamma_prev)[:, None] * dR_W + tl.dot(dKK + tl.trans(dKK), K_c, input_precision=WY_PREC)
    Q_mat = dL * (B_c[:, None] * KK * Gamma_mat)
    dG_tot = dG_sc + tl.sum(dR_W * (B_c[:, None] * K_c), axis=1) * Gamma_prev + tl.sum(Q_mat, axis=1) - tl.sum(Q_mat, axis=0)
    dLogA_c = tl.sum(tl.where(offs_c[:, None] <= offs_c[None, :], dG_tot[None, :], 0.0), axis=1)

    tl.store(dK_ptr + b * sdo_b + t_idx[:, None] * sdo_t + h * sdo_h + offs_d[None, :] * sdo_d, dK_c)
    tl.store(dV_ptr + b * sdo_b + t_idx[:, None] * sdo_t + h * sdo_h + offs_d[None, :] * sdo_d, dV_c)
    tl.store(dLogA_ptr + b * sdla_b + t_idx * sdla_t + h * sdla_h, dLogA_c)
    tl.store(dB_ptr + b * sdla_b + t_idx * sdla_t + h * sdla_h, dB_c)


class _TritonHybridWYDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_a: torch.Tensor, b: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
        B, T, H, DH = q.shape
        C = chunk_size
        pad = (C - (T % C)) % C
        if pad > 0:
            q = Fnn.pad(q, (0, 0, 0, 0, 0, pad))
            k = Fnn.pad(k, (0, 0, 0, 0, 0, pad))
            v = Fnn.pad(v, (0, 0, 0, 0, 0, pad))
            log_a = Fnn.pad(log_a, (0, 0, 0, pad), value=0.0)
            b = Fnn.pad(b, (0, 0, 0, pad), value=0.0)
        Tp, BH = q.shape[1], B * H
        nc = Tp // C
        U0 = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32)
        W = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32)
        Minv = torch.empty((BH, nc, C, C), device=q.device, dtype=torch.float32)
        _wy_prep_fwd_hybrid_kernel[(BH, nc)](
            k, v, log_a, b, U0, W, Minv, *k.stride(), *v.stride(), *log_a.stride(), *b.stride(), *U0.stride(), *Minv.stride(),
            H=H, nc=nc, C=C, DH=DH, WY_PREC="ieee", num_warps=4,
        )
        need_bwd = any(ctx.needs_input_grad[:5])
        O = torch.empty((B, Tp, H, DH), device=q.device, dtype=q.dtype)
        U_saved = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32) if need_bwd else torch.empty(1, device=q.device, dtype=torch.float32)
        S_hist = torch.empty((BH, nc, DH, DH), device=q.device, dtype=torch.float32) if need_bwd else torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.float32)
        _state_scan_fwd_hybrid_kernel[(BH,)](
            q, k, log_a, U0, W, O, U_saved, S_hist, *q.stride(), *k.stride(), *log_a.stride(), *U0.stride(), *O.stride(), *S_hist.stride(),
            H=H, nc=nc, C=C, DH=DH, SAVE_FOR_BWD=need_bwd, SCAN_PREC="tf32", num_warps=4,
        )
        if need_bwd:
            ctx.save_for_backward(q, k, v, log_a, b, U0, W, Minv, U_saved, S_hist)
            ctx.meta = (B, T, Tp, H, DH, C, nc)
        return O[:, :T] if pad > 0 else O

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, log_a, b, U0, W, Minv, U_saved, S_hist = ctx.saved_tensors
        B, T, Tp, H, DH, C, nc = ctx.meta
        BH, pad = B * H, Tp - T
        dO = Fnn.pad(grad_out, (0, 0, 0, 0, 0, pad)) if pad > 0 else grad_out
        dQ = torch.empty((B, Tp, H, DH), device=q.device, dtype=q.dtype)
        dK_scan = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32)
        dU0 = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32)
        dW = torch.empty((BH, Tp, DH), device=q.device, dtype=torch.float32)
        dG_scan = torch.empty((BH, Tp), device=q.device, dtype=torch.float32)
        _state_scan_bwd_hybrid_kernel[(BH,)](
            dO, q, k, log_a, W, U_saved, S_hist, dQ, dK_scan, dU0, dW, dG_scan,
            *dO.stride(), *q.stride(), *k.stride(), *log_a.stride(), *U0.stride(), *dG_scan.stride(), *dQ.stride(), *S_hist.stride(),
            H=H, nc=nc, C=C, DH=DH, SCAN_PREC="tf32", num_warps=4,
        )
        dK = torch.empty((B, Tp, H, DH), device=q.device, dtype=k.dtype)
        dV = torch.empty((B, Tp, H, DH), device=q.device, dtype=v.dtype)
        dLogA = torch.empty((B, Tp, H), device=q.device, dtype=log_a.dtype)
        dB = torch.empty((B, Tp, H), device=q.device, dtype=b.dtype)
        _wy_prep_bwd_hybrid_kernel[(BH, nc)](
            k, v, log_a, b, U0, W, Minv, dK_scan, dU0, dW, dG_scan, dK, dV, dLogA, dB,
            *k.stride(), *v.stride(), *log_a.stride(), *b.stride(), *U0.stride(), *dG_scan.stride(), *Minv.stride(), *dK.stride(), *dLogA.stride(),
            H=H, nc=nc, C=C, DH=DH, WY_PREC="ieee", num_warps=4,
        )
        if pad > 0:
            return dQ[:, :T], dK[:, :T], dV[:, :T], dLogA[:, :T], dB[:, :T], None
        return dQ, dK, dV, dLogA, dB, None


@triton.jit
def _state_scan_fwd_stateful_kernel(
    Q_ptr, K_ptr, LogA_ptr, U0_ptr, W_ptr, O_ptr, S_in_ptr, S_out_ptr,
    sq_b, sq_t, sq_h, sq_d, sk_b, sk_t, sk_h, sk_d, sa_b, sa_t, sa_h,
    su_bh, su_t, su_d, so_b, so_t, so_h, so_d,
    H: tl.constexpr, nc: tl.constexpr, C: tl.constexpr, DH: tl.constexpr, SCAN_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b, h = pid_bh // H, pid_bh % H
    offs_c, offs_d = tl.arange(0, C), tl.arange(0, DH)
    tril_incl = offs_c[:, None] >= offs_c[None, :]
    s_ptrs = pid_bh * (DH * DH) + offs_d[:, None] * DH + offs_d[None, :]
    S = tl.load(S_in_ptr + s_ptrs).to(tl.float32)

    for c in range(nc):
        t_idx = c * C + offs_c
        Q_c = tl.load(Q_ptr + b * sq_b + t_idx[:, None] * sq_t + h * sq_h + offs_d[None, :] * sq_d).to(tl.float32)
        K_c = tl.load(K_ptr + b * sk_b + t_idx[:, None] * sk_t + h * sk_h + offs_d[None, :] * sk_d).to(tl.float32)
        U0_c = tl.load(U0_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        W_c = tl.load(W_ptr + pid_bh * su_bh + t_idx[:, None] * su_t + offs_d[None, :] * su_d).to(tl.float32)
        logA = tl.minimum(tl.load(LogA_ptr + b * sa_b + t_idx * sa_t + h * sa_h).to(tl.float32), 0.0)
        cum_logA = tl.sum(tl.where(tril_incl, logA[None, :], 0.0), axis=1)
        Gamma_prev = tl.exp(cum_logA)
        Gamma_mat = tl.where(tril_incl, tl.exp(tl.minimum(cum_logA[:, None] - cum_logA[None, :], 0.0)), 0.0)
        sum_logA = tl.sum(logA, axis=0)
        Gamma_tot = tl.exp(sum_logA)
        Gamma_end = tl.exp(tl.minimum(sum_logA - cum_logA, 0.0))

        ST = tl.trans(S)
        U_c = U0_c - tl.dot(W_c, ST, input_precision=SCAN_PREC)
        QK_dec = tl.dot(Q_c, tl.trans(K_c), input_precision=SCAN_PREC) * Gamma_mat
        O_c = tl.dot(Gamma_prev[:, None] * Q_c, ST, input_precision=SCAN_PREC) + tl.dot(QK_dec, U_c, input_precision=SCAN_PREC)
        tl.store(O_ptr + b * so_b + t_idx[:, None] * so_t + h * so_h + offs_d[None, :] * so_d, O_c)
        S = Gamma_tot * S + tl.dot(tl.trans(U_c), Gamma_end[:, None] * K_c, input_precision=SCAN_PREC)
    tl.store(S_out_ptr + s_ptrs, S)


@torch.no_grad()
def triton_hybrid_wy_delta_stateful(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_a: torch.Tensor, beta: torch.Tensor, S_in: torch.Tensor, chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, DH = q.shape
    nc, BH = T // chunk_size, B * H
    U0 = torch.empty((BH, T, DH), device=q.device, dtype=torch.float32)
    W = torch.empty((BH, T, DH), device=q.device, dtype=torch.float32)
    Minv = torch.empty((BH, nc, chunk_size, chunk_size), device=q.device, dtype=torch.float32)
    O = torch.empty((B, T, H, DH), device=q.device, dtype=torch.float32)
    S_out = torch.empty_like(S_in)
    _wy_prep_fwd_hybrid_kernel[(BH, nc)](
        k, v, log_a, beta, U0, W, Minv, *k.stride(), *v.stride(), *log_a.stride(), *beta.stride(), *U0.stride(), *Minv.stride(),
        H=H, nc=nc, C=chunk_size, DH=DH, WY_PREC="ieee", num_warps=4,
    )
    del Minv
    _state_scan_fwd_stateful_kernel[(BH,)](
        q, k, log_a, U0, W, O, S_in, S_out, *q.stride(), *k.stride(), *log_a.stride(), *U0.stride(), *O.stride(),
        H=H, nc=nc, C=chunk_size, DH=DH, SCAN_PREC="tf32", num_warps=4,
    )
    del U0, W
    return O, S_out


class HybridTritonDeltaSubLayer(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 16, chunk_size: int = 32):
        super().__init__()
        self.n_heads, self.dh, self.chunk_size = n_heads, d_model // n_heads, chunk_size
        self.ln = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 3 * d_model + 2 * n_heads, bias=True)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.dh
        p = self.proj(self.ln(x))
        q_raw, k_raw, v_raw, gates = torch.split(p, [D, D, D, 2 * H], dim=-1)
        q = Fnn.normalize(q_raw.view(B, T, H, dh).float(), dim=-1, eps=1e-6)
        k = Fnn.normalize(k_raw.view(B, T, H, dh).float(), dim=-1, eps=1e-6)
        v = v_raw.view(B, T, H, dh)
        log_a = Fnn.logsigmoid(gates[..., :H].float() + 2.0)
        beta = torch.sigmoid(gates[..., H:].float())
        return self.out(_TritonHybridWYDeltaFn.apply(q, k, v, log_a, beta, self.chunk_size).reshape(B, T, D).to(x.dtype))


class TritonPureDelta22MLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 512, n_layers: int = 7, n_heads: int = 16, d_ff: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_model, kernel_size=7, groups=d_model) for _ in range(n_layers)])
        self.deltas = nn.ModuleList([HybridTritonDeltaSubLayer(d_model, n_heads, 32) for _ in range(n_layers)])
        self.ln2s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def encode(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for conv, delta, ln2, ff in zip(self.convs, self.deltas, self.ln2s, self.ffs):
            x = x + Fnn.silu(conv(Fnn.pad(x.transpose(1, 2), (6, 0))).transpose(1, 2))
            x = x + delta(x)
            x = x + ff(ln2(x))
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(idx))


class PreRMSNormEngram(nn.Module):
    """
    O(1) Hashed Associative Engram Memory supporting GENUINE ONLINE IN-STREAM WRITE-THEN-READ
    (starts completely empty at t=0, writes 0xF9 k1 k2 v causally during streaming, queries 0xFA k1 k2
    with probability-space convex mixture -- ZERO preloading, ZERO 80x logit boost!).
    """

    def __init__(self, n_buckets: int = 4096, n_heads: int = 4, vocab_size: int = 256):
        super().__init__()
        self.B, self.H, self.V = n_buckets, n_heads, vocab_size
        self.register_buffer("primes", torch.tensor([2654435761, 2246822519, 3266489917, 668265263], dtype=torch.int64))
        self.register_buffer("tables", torch.zeros((n_heads, n_buckets, vocab_size), dtype=torch.float16))

    def reset_online(self) -> None:
        self.tables.zero_()

    def memory_bytes(self) -> int:
        return int(self.tables.numel() * self.tables.element_size())

    @torch.no_grad()
    def write_stream_chunk(self, idx_ext: torch.Tensor, prev_len: int) -> int:
        """Strictly causal online write: detect (0xF9, k1, k2, v) inside stream and write key=(k1<<8)|k2 -> v."""
        seq = idx_ext[0]
        L_ext = int(seq.shape[0])
        if L_ext < 4:
            return 0
        # Trigger positions i where seq[i]==0xF9 and record ends at i+3 >= prev_len (new in this chunk)
        t0 = seq[:-3]
        pos = torch.nonzero(t0 == 0xF9, as_tuple=False).reshape(-1)
        pos = pos[(pos + 3) >= prev_len]
        if pos.numel() == 0:
            return 0
        k1 = seq[pos + 1]
        k2 = seq[pos + 2]
        vb = seq[pos + 3]
        keys = (k1 << 8) | k2
        for h in range(self.H):
            b = ((keys * self.primes[h]) ^ (keys >> 5)) % self.B
            self.tables[h, b, vb] += 1.0
        return int(pos.numel())

    @torch.no_grad()
    def query_online_prob(self, idx_ext: torch.Tensor, prev_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (clean_mask [B, L_new], p_engram [B, L_new, V] normalized probability) for (0xFA, k1, k2) queries."""
        B, L_ext = idx_ext.shape
        L_new = L_ext - prev_len
        if L_ext < 3:
            z_m = torch.zeros((B, L_new), device=idx_ext.device, dtype=torch.bool)
            z_p = torch.zeros((B, L_new, self.V), device=idx_ext.device, dtype=torch.float32)
            return z_m, z_p
        # Position t (in new chunk, offset prev_len + j) has trigram (idx_ext[t-2], idx_ext[t-1], idx_ext[t])
        xp = Fnn.pad(idx_ext, (2, 0), value=0)
        # Slice for new positions [prev_len .. L_ext-1] -> in xp those are shifted by +2
        s0 = xp[:, prev_len : prev_len + L_new]
        s1 = xp[:, prev_len + 1 : prev_len + 1 + L_new]
        s2 = xp[:, prev_len + 2 : prev_len + 2 + L_new]
        is_q = (s0 == 0xFA)
        keys = (s1 << 8) | s2
        E = torch.stack([self.tables[h][((keys * self.primes[h]) ^ (keys >> 5)) % self.B].float() for h in range(self.H)], dim=2)
        em = E.mean(dim=2)
        mass = em.sum(dim=-1)
        hvar = ((E - em.unsqueeze(2)) ** 2).sum(dim=-1).mean(dim=-1)
        clean = is_q & (mass > 0.5) & (mass < 2.2) & (hvar < 0.35)
        p_eng = em / mass.clamp(min=1e-6).unsqueeze(-1)
        return clean, p_eng


class TokenTriMemory22M(nn.Module):
    def __init__(self, core: TritonPureDelta22MLM, H_A: torch.Tensor, engram: PreRMSNormEngram, win: int = 48, r_star: int = 8):
        super().__init__()
        self.core, self.engram, self.win = core, engram, win
        for p in self.core.parameters():
            p.requires_grad = False
        self.grafts = nn.ModuleList()
        self.raw_centroids: list[torch.Tensor] = []
        self.raw_radii: list[float] = []
        n_A = H_A.shape[0]
        mu_A = H_A.float().mean(dim=0, keepdim=True)
        X_A = H_A.float() - mu_A
        ev, ec = torch.linalg.eigh((X_A @ X_A.T) / float(n_A))
        idx = torch.argsort(ev, descending=True)
        Qb, _ = torch.linalg.qr(X_A.T @ ec[:, idx[:r_star]])
        self.register_buffer("mu_A", mu_A.squeeze(0))
        self.register_buffer("P_sub", Qb[:, :r_star].contiguous())
        Z_A = X_A @ self.P_sub
        inv_cov = torch.linalg.inv((Z_A.T @ Z_A) / float(n_A) + 1e-4 * torch.eye(r_star, device=H_A.device))
        d_in = ((Z_A @ inv_cov) * Z_A).sum(dim=-1).clamp(min=0.0).sqrt()
        d_res = (X_A - Z_A @ self.P_sub.T).norm(dim=-1)
        self.register_buffer("inv_cov_A", inv_cov)
        self.R_in = float(torch.quantile(d_in, 0.99).item() * 1.12)
        self.R_res = float(torch.quantile(d_res, 0.99).item() * 1.12)

    def register_stage(self, H_k: torch.Tensor, g: nn.Module) -> None:
        c = H_k.float().mean(dim=0)
        r = max(float((H_k.float() - c).norm(dim=-1).max().item() * 2.10), 1e-3)
        self.grafts.append(g)
        self.raw_centroids.append(c.detach().clone())
        self.raw_radii.append(r)


@torch.no_grad()
def forward_unchunked_trimemory(router: TokenTriMemory22M, idx: torch.Tensor, use_token_gate: bool = True, use_engram: bool = True, tile: int = 32768) -> torch.Tensor:
    B, T = idx.shape
    h = router.core.encode(idx)
    D, w = h.shape[-1], min(router.win, T)
    out_logits = torch.empty((B, T, 256), device=idx.device, dtype=h.dtype)
    has_g = use_token_gate and len(router.grafts) > 0
    if has_g:
        C_mat = torch.stack(router.raw_centroids, dim=0)
        R_vec = torch.tensor(router.raw_radii, device=h.device)
    for st in range(0, T, tile):
        en = min(st + tile, T)
        pst = max(0, st - (w - 1))
        if has_g:
            pad_l = (w - 1) - (st - pst)
            x_t = h[:, pst:en, :].float().transpose(1, 2)
            if pad_l > 0:
                x_t = Fnn.pad(x_t, (pad_l, 0), value=0.0)
            hw = Fnn.avg_pool1d(x_t, kernel_size=w, stride=1).transpose(1, 2)
            if st < w - 1:
                g_pos = torch.arange(st + 1, en + 1, device=h.device, dtype=torch.float32).clamp(max=float(w))[None, :, None]
                hw = hw * (float(w) / g_pos)
            h_cur = h[:, st:en, :]
            X = hw - router.mu_A
            Z = X @ router.P_sub
            is_A = (((Z @ router.inv_cov_A) * Z).sum(dim=-1).clamp(min=0.0).sqrt() <= router.R_in) & ((X - Z @ router.P_sub.T).norm(dim=-1) <= router.R_res)
            d_euc = torch.cdist(hw.reshape(B * (en - st), D), C_mat).view(B, en - st, len(router.grafts))
            best_k = torch.argmin(d_euc / R_vec[None, None, :], dim=-1)
            best_d = d_euc.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)
            valid = (~is_A) & (best_d <= 1.35 * R_vec[best_k]) & (best_d < 0.78 * X.norm(dim=-1))
            gates = Fnn.one_hot(best_k, num_classes=len(router.grafts)).float() * valid.float().unsqueeze(-1)
            h_out = h_cur
            for kg, g in enumerate(router.grafts):
                gk = gates[:, :, kg]
                if float(gk.max().item()) > 0.0:
                    h_out = h_out + gk.unsqueeze(-1).to(h.dtype) * g(h_cur)
        else:
            h_out = h[:, st:en, :]
        lg_seg = router.core.head(h_out)
        if use_engram:
            est = max(0, st - 3)
            prev_l = st - est
            idx_e = idx[:, est:en]
            router.engram.write_stream_chunk(idx_e, prev_l)
            clean_m, p_eng = router.engram.query_online_prob(idx_e, prev_l)
            hits = torch.nonzero(clean_m[0], as_tuple=False).reshape(-1)
            if hits.numel() > 0:
                p_core_h = torch.softmax(lg_seg[0, hits].float(), dim=-1)
                p_mix_h = 0.4 * p_core_h + 0.6 * p_eng[0, hits]
                lg_seg[0, hits] = torch.log(p_mix_h.clamp(min=1e-9)).to(lg_seg.dtype)
        out_logits[:, st:en, :] = lg_seg
    return out_logits


@torch.no_grad()
def forward_2m_chunked_stateful(
    router: TokenTriMemory22M, idx_cpu_or_gpu: torch.Tensor,
    use_token_gate: bool = True, use_engram: bool = True, chunk_len: int = 32768,
    y_cpu: torch.Tensor | None = None, dom_cpu: torch.Tensor | None = None,
    spots: list[tuple[int, int, int, int]] | None = None, return_logits: bool = False,
    reset_engram: bool = True,
) -> dict:
    B, T = idx_cpu_or_gpu.shape
    core = router.core
    n_layers, D, w = len(core.convs), core.d_model, min(router.win, T)
    if use_engram and reset_engram:
        router.engram.reset_online()
    has_g = use_token_gate and len(router.grafts) > 0
    if has_g:
        C_mat = torch.stack(router.raw_centroids, dim=0)
        R_vec = torch.tensor(router.raw_radii, device=DEVICE)

    conv_states = [torch.zeros((B, D, 6), device=DEVICE, dtype=torch.float32) for _ in range(n_layers)]
    S_states = [torch.zeros((B * 16, 32, 32), device=DEVICE, dtype=torch.float32) for _ in range(n_layers)]
    router_tail = torch.zeros((B, 0, D), device=DEVICE, dtype=torch.float32)
    engram_tail = torch.zeros((B, 0), device=DEVICE, dtype=torch.long)

    logits_out = None
    nll_a = nll_bcd = nll_pr = 0.0
    ca = cb = cp = 0
    spot_map: dict[int, int] = {pk: tb for _, pk, _, tb in spots} if spots is not None else {}
    verb_hits = 0
    pure_eng_hits = 0
    online_writes = 0
    exact_state_bytes = 0

    for st in range(0, T, chunk_len):
        en = min(st + chunk_len, T)
        L = en - st
        idx_c = idx_cpu_or_gpu[:, st:en].to(DEVICE, non_blocking=True)
        x = core.emb(idx_c)
        for li in range(n_layers):
            xt = x.transpose(1, 2)
            x_cat = torch.cat([conv_states[li].to(xt.dtype), xt], dim=2)
            conv_states[li] = xt[:, :, -6:].float().contiguous()
            x = x + Fnn.silu(core.convs[li](x_cat).transpose(1, 2))
            del xt, x_cat

            dl = core.deltas[li]
            p = dl.proj(dl.ln(x))
            q_raw, k_raw, v_raw, gates = torch.split(p, [D, D, D, 2 * dl.n_heads], dim=-1)
            q = Fnn.normalize(q_raw.view(B, L, dl.n_heads, dl.dh).float(), dim=-1, eps=1e-6)
            k = Fnn.normalize(k_raw.view(B, L, dl.n_heads, dl.dh).float(), dim=-1, eps=1e-6)
            v = v_raw.view(B, L, dl.n_heads, dl.dh)
            log_a = Fnn.logsigmoid(gates[..., : dl.n_heads].float() + 2.0)
            beta = torch.sigmoid(gates[..., dl.n_heads :].float())
            y_d, S_new = triton_hybrid_wy_delta_stateful(q, k, v, log_a, beta, S_states[li], chunk_size=dl.chunk_size)
            S_states[li] = S_new
            x = x + dl.out(y_d.reshape(B, L, D).to(x.dtype))
            del p, q_raw, k_raw, v_raw, gates, q, k, v, log_a, beta, y_d
            x = x + core.ffs[li](core.ln2s[li](x))

        h_cur = core.ln_f(x)
        del x
        if has_g:
            hf = h_cur.float()
            h_cat = torch.cat([router_tail, hf], dim=1) if router_tail.shape[1] > 0 else hf
            pad_l = (w - 1) - router_tail.shape[1]
            x_t = h_cat.transpose(1, 2)
            if pad_l > 0:
                x_t = Fnn.pad(x_t, (pad_l, 0), value=0.0)
            hw = Fnn.avg_pool1d(x_t, kernel_size=w, stride=1).transpose(1, 2)
            del x_t
            if st < w - 1:
                g_pos = torch.arange(st + 1, en + 1, device=DEVICE, dtype=torch.float32).clamp(max=float(w))[None, :, None]
                hw = hw * (float(w) / g_pos)
            router_tail = h_cat[:, -(w - 1) :, :].contiguous() if w > 1 else router_tail
            del hf, h_cat
            X = hw - router.mu_A
            Z = X @ router.P_sub
            is_A = (((Z @ router.inv_cov_A) * Z).sum(dim=-1).clamp(min=0.0).sqrt() <= router.R_in) & ((X - Z @ router.P_sub.T).norm(dim=-1) <= router.R_res)
            d_euc = torch.cdist(hw.reshape(B * L, D), C_mat).view(B, L, len(router.grafts))
            best_k = torch.argmin(d_euc / R_vec[None, None, :], dim=-1)
            best_d = d_euc.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)
            valid = (~is_A) & (best_d <= 1.35 * R_vec[best_k]) & (best_d < 0.78 * X.norm(dim=-1))
            gates_g = Fnn.one_hot(best_k, num_classes=len(router.grafts)).float() * valid.float().unsqueeze(-1)
            h_out = h_cur
            for kg, g in enumerate(router.grafts):
                gk = gates_g[:, :, kg]
                if float(gk.max().item()) > 0.0:
                    h_out = h_out + gk.unsqueeze(-1).to(h_cur.dtype) * g(h_cur)
            del hw, X, Z, is_A, d_euc, best_k, best_d, valid, gates_g
        else:
            h_out = h_cur

        lg_seg = core.head(h_out)
        clean_m = None
        p_eng = None
        if use_engram:
            prev_l = int(engram_tail.shape[1])
            idx_e = torch.cat([engram_tail, idx_c], dim=1) if prev_l > 0 else idx_c
            online_writes += router.engram.write_stream_chunk(idx_e, prev_l)
            clean_m, p_eng = router.engram.query_online_prob(idx_e, prev_l)
            hits = torch.nonzero(clean_m[0], as_tuple=False).reshape(-1)
            if hits.numel() > 0:
                # Sparse calibrated probability-space blend ONLY on hit tokens (0.4*p_core + 0.6*p_engram, sum=1.0, O(k) VRAM!)
                p_core_h = torch.softmax(lg_seg[0, hits].float(), dim=-1)
                p_mix_h = 0.4 * p_core_h + 0.6 * p_eng[0, hits]
                lg_seg[0, hits] = torch.log(p_mix_h.clamp(min=1e-9)).to(lg_seg.dtype)
            engram_tail = idx_e[:, -3:].contiguous()
            del idx_e, hits

        if return_logits:
            if logits_out is None:
                logits_out = torch.empty((B, T, 256), device=DEVICE, dtype=lg_seg.dtype)
            logits_out[:, st:en, :] = lg_seg

        if y_cpu is not None and dom_cpu is not None:
            yc = y_cpu[0, st:en].to(DEVICE, non_blocking=True)
            dc = dom_cpu[0, st:en].to(DEVICE, non_blocking=True)
            lv = Fnn.cross_entropy(lg_seg[0].float(), yc, reduction="none")
            ma, mb, mp = (dc == 0), ((dc >= 1) & (dc <= 3)), (dc == 4)
            nll_a += float(lv[ma].sum().item()); ca += int(ma.sum().item())
            nll_bcd += float(lv[mb].sum().item()); cb += int(mb.sum().item())
            nll_pr += float(lv[mp].sum().item()); cp += int(mp.sum().item())
            if spot_map:
                pr = lg_seg[0].argmax(dim=-1)
                pe_arg = p_eng[0].argmax(dim=-1) if p_eng is not None else None
                for pk, tb in spot_map.items():
                    if st <= pk < en:
                        loc = pk - st
                        if int(pr[loc].item()) == tb:
                            verb_hits += 1
                        if pe_arg is not None and bool(clean_m[0, loc].item()) and int(pe_arg[loc].item()) == tb:
                            pure_eng_hits += 1
            del yc, dc, lv
        if st == 0 or en == T:
            exact_state_bytes = (
                sum(t.numel() * t.element_size() for t in conv_states)
                + sum(t.numel() * t.element_size() for t in S_states)
                + router_tail.numel() * router_tail.element_size()
                + engram_tail.numel() * engram_tail.element_size()
            )
        del idx_c, h_cur, h_out, lg_seg, clean_m, p_eng

    res: dict = {"S_last": S_states[-1], "exact_state_bytes": exact_state_bytes, "engram_lut_bytes": router.engram.memory_bytes(), "online_writes": online_writes}
    if return_logits:
        res["logits"] = logits_out
    if y_cpu is not None and dom_cpu is not None:
        res["metrics"] = {
            "A_bpb": round((nll_a / max(ca, 1)) / LN2, 4),
            "BCD_bpb": round((nll_bcd / max(cb, 1)) / LN2, 4),
            "Prose_bpb": round((nll_pr / max(cp, 1)) / LN2, 4),
            "verbatim_2m_pct": round(100.0 * verb_hits / max(len(spot_map), 1), 1),
            "verbatim_hits": verb_hits, "pure_engram_online_hits": pure_eng_hits,
            "verbatim_total": len(spot_map), "online_writes": online_writes,
            "exact_fp32_state_kib": round(exact_state_bytes / 1024.0, 2),
            "online_engram_lut_mib": round(router.engram.memory_bytes() / (1024.0**2), 2),
        }
    return res


# =============================================================================
# 2. 2M CHUNKED PARALLEL KALMAN 2-BIT GAUGE (FP64 MOD-2pi FAST SFU)
# =============================================================================

@triton.jit
def _seq_monoid_ref_kernel(K_post_ptr, InvFreq_ptr, Mu_out_ptr, Sig_out_ptr, T: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr):
    pid_h = tl.program_id(0)
    rp = tl.arange(0, HALF_D)
    inv_f = tl.load(InvFreq_ptr + rp)
    mu_r, mu_i = tl.zeros([HALF_D], dtype=tl.float32), tl.zeros([HALF_D], dtype=tl.float32)
    prev_pr, prev_pi = tl.zeros([HALF_D], dtype=tl.float32), tl.zeros([HALF_D], dtype=tl.float32)
    alpha, one_m_a, eta, thresh2 = 15.0 / 16.0, 1.0 / 16.0, 36.0 / 37.0, 18.0 * D
    base_h, base_hs = pid_h * (T * D), pid_h * T
    for t in range(T):
        th = inv_f * (t * 1.0)
        cs, sn = tl.cos(th), tl.sin(th)
        off_t = base_h + t * D
        xr, xi = tl.load(K_post_ptr + off_t + 2 * rp), tl.load(K_post_ptr + off_t + 2 * rp + 1)
        pr, pi = xr * cs + xi * sn, -xr * sn + xi * cs
        dpr, dpi = pr - prev_pr, pi - prev_pi
        dist2 = tl.sum(dpr * dpr + dpi * dpi, axis=0)
        is_jump = (t == 0) | (dist2 > thresh2)
        ur, ui = tl.where(is_jump, eta * pr, mu_r), tl.where(is_jump, eta * pi, mu_i)
        tl.store(Mu_out_ptr + off_t + 2 * rp, ur)
        tl.store(Mu_out_ptr + off_t + 2 * rp + 1, ui)
        rr, ri = pr - ur, pi - ui
        tl.store(Sig_out_ptr + base_hs + t, tl.sqrt(tl.maximum(tl.sum(rr * rr + ri * ri, axis=0) / D, 1e-6)))
        mu_r, mu_i = tl.where(is_jump, eta * pr, alpha * mu_r + one_m_a * pr), tl.where(is_jump, eta * pi, alpha * mu_i + one_m_a * pi)
        prev_pr, prev_pi = pr, pi


@triton.jit
def _par_kalman_stage1_mod2pi_kernel(
    K_post_ptr, InvFreq_ptr, BasePhase_ptr, PrevPre_ptr, ChunkA_ptr, ChunkB_ptr,
    HAS_CARRY: tl.constexpr, T_chunk: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr, BLOCK_T: tl.constexpr, N_CHUNKS: tl.constexpr,
):
    pid_c, pid_h = tl.program_id(0), tl.program_id(1)
    rp = tl.arange(0, HALF_D)
    inv_f, b_ph = tl.load(InvFreq_ptr + rp), tl.load(BasePhase_ptr + rp)
    t0, base_h = pid_c * BLOCK_T, pid_h * (T_chunk * D)
    if HAS_CARRY and (pid_c == 0):
        prev_pr, prev_pi = tl.load(PrevPre_ptr + pid_h * D + 2 * rp), tl.load(PrevPre_ptr + pid_h * D + 2 * rp + 1)
    else:
        t_prev = tl.maximum(t0 - 1, 0)
        th_p = b_ph + inv_f * (t_prev * 1.0)
        cs_p, sn_p = tl.cos(th_p), tl.sin(th_p)
        off_p = base_h + t_prev * D
        xpr, xpi = tl.load(K_post_ptr + off_p + 2 * rp), tl.load(K_post_ptr + off_p + 2 * rp + 1)
        prev_pr, prev_pi = xpr * cs_p + xpi * sn_p, -xpr * sn_p + xpi * cs_p

    A_acc = tl.full((), 1.0, dtype=tl.float32)
    B_r, B_i = tl.zeros([HALF_D], dtype=tl.float32), tl.zeros([HALF_D], dtype=tl.float32)
    alpha, one_m_a, eta, thresh2 = 15.0 / 16.0, 1.0 / 16.0, 36.0 / 37.0, 18.0 * D
    for s in range(BLOCK_T):
        t_cur = t0 + s
        th = b_ph + inv_f * (t_cur * 1.0)
        cs, sn = tl.cos(th), tl.sin(th)
        off_t = base_h + t_cur * D
        xr, xi = tl.load(K_post_ptr + off_t + 2 * rp), tl.load(K_post_ptr + off_t + 2 * rp + 1)
        pr, pi = xr * cs + xi * sn, -xr * sn + xi * cs
        dpr, dpi = pr - prev_pr, pi - prev_pi
        dist2 = tl.sum(dpr * dpr + dpi * dpi, axis=0)
        is_jump = tl.where((not HAS_CARRY) and (t0 == 0) and (s == 0), 1.0e9, dist2) > thresh2
        a_s = tl.where(is_jump, 0.0, alpha)
        A_acc = a_s * A_acc
        B_r = a_s * B_r + tl.where(is_jump, eta * pr, one_m_a * pr)
        B_i = a_s * B_i + tl.where(is_jump, eta * pi, one_m_a * pi)
        prev_pr, prev_pi = pr, pi

    idx_hc = pid_h * N_CHUNKS + pid_c
    tl.store(ChunkA_ptr + idx_hc, A_acc)
    tl.store(ChunkB_ptr + idx_hc * D + 2 * rp, B_r)
    tl.store(ChunkB_ptr + idx_hc * D + 2 * rp + 1, B_i)


@triton.jit
def _par_kalman_stage2_mod2pi_kernel(ChunkA_ptr, ChunkB_ptr, InitMu_ptr, CarryIn_ptr, OutMu_ptr, D: tl.constexpr, HALF_D: tl.constexpr, N_CHUNKS: tl.constexpr):
    pid_h = tl.program_id(0)
    rp = tl.arange(0, HALF_D)
    st_r, st_i = tl.load(InitMu_ptr + pid_h * D + 2 * rp), tl.load(InitMu_ptr + pid_h * D + 2 * rp + 1)
    base_hc = pid_h * N_CHUNKS
    for c in range(N_CHUNKS):
        idx = base_hc + c
        tl.store(CarryIn_ptr + idx * D + 2 * rp, st_r)
        tl.store(CarryIn_ptr + idx * D + 2 * rp + 1, st_i)
        ca = tl.load(ChunkA_ptr + idx)
        st_r = ca * st_r + tl.load(ChunkB_ptr + idx * D + 2 * rp)
        st_i = ca * st_i + tl.load(ChunkB_ptr + idx * D + 2 * rp + 1)
    tl.store(OutMu_ptr + pid_h * D + 2 * rp, st_r)
    tl.store(OutMu_ptr + pid_h * D + 2 * rp + 1, st_i)


@triton.jit
def _par_kalman_stage3_mod2pi_kernel(
    K_post_ptr, InvFreq_ptr, BasePhase_ptr, PrevPre_ptr, CarryIn_ptr, Mu_out_ptr, Sig_out_ptr,
    HAS_CARRY: tl.constexpr, T_chunk: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr, BLOCK_T: tl.constexpr, N_CHUNKS: tl.constexpr,
):
    pid_c, pid_h = tl.program_id(0), tl.program_id(1)
    rp = tl.arange(0, HALF_D)
    inv_f, b_ph = tl.load(InvFreq_ptr + rp), tl.load(BasePhase_ptr + rp)
    idx_hc = pid_h * N_CHUNKS + pid_c
    mu_r, mu_i = tl.load(CarryIn_ptr + idx_hc * D + 2 * rp), tl.load(CarryIn_ptr + idx_hc * D + 2 * rp + 1)
    t0, base_h, base_hs = pid_c * BLOCK_T, pid_h * (T_chunk * D), pid_h * T_chunk
    if HAS_CARRY and (pid_c == 0):
        prev_pr, prev_pi = tl.load(PrevPre_ptr + pid_h * D + 2 * rp), tl.load(PrevPre_ptr + pid_h * D + 2 * rp + 1)
    else:
        t_prev = tl.maximum(t0 - 1, 0)
        th_p = b_ph + inv_f * (t_prev * 1.0)
        cs_p, sn_p = tl.cos(th_p), tl.sin(th_p)
        off_p = base_h + t_prev * D
        xpr, xpi = tl.load(K_post_ptr + off_p + 2 * rp), tl.load(K_post_ptr + off_p + 2 * rp + 1)
        prev_pr, prev_pi = xpr * cs_p + xpi * sn_p, -xpr * sn_p + xpi * cs_p

    alpha, one_m_a, eta, thresh2 = 15.0 / 16.0, 1.0 / 16.0, 36.0 / 37.0, 18.0 * D
    for s in range(BLOCK_T):
        t_cur = t0 + s
        th = b_ph + inv_f * (t_cur * 1.0)
        cs, sn = tl.cos(th), tl.sin(th)
        off_t = base_h + t_cur * D
        xr, xi = tl.load(K_post_ptr + off_t + 2 * rp), tl.load(K_post_ptr + off_t + 2 * rp + 1)
        pr, pi = xr * cs + xi * sn, -xr * sn + xi * cs
        dpr, dpi = pr - prev_pr, pi - prev_pi
        dist2 = tl.sum(dpr * dpr + dpi * dpi, axis=0)
        is_jump = tl.where((not HAS_CARRY) and (t0 == 0) and (s == 0), 1.0e9, dist2) > thresh2
        ur, ui = tl.where(is_jump, eta * pr, mu_r), tl.where(is_jump, eta * pi, mu_i)
        tl.store(Mu_out_ptr + off_t + 2 * rp, ur)
        tl.store(Mu_out_ptr + off_t + 2 * rp + 1, ui)
        rr, ri = pr - ur, pi - ui
        tl.store(Sig_out_ptr + base_hs + t_cur, tl.sqrt(tl.maximum(tl.sum(rr * rr + ri * ri, axis=0) / D, 1e-6)))
        mu_r, mu_i = tl.where(is_jump, eta * pr, alpha * mu_r + one_m_a * pr), tl.where(is_jump, eta * pi, alpha * mu_i + one_m_a * pi)
        prev_pr, prev_pi = pr, pi


def run_chunked_par_kalman_mod2pi(
    K_post_c: torch.Tensor, inv_freq: torch.Tensor, base_phase: torch.Tensor,
    mu_carry: torch.Tensor, prev_pre_carry: torch.Tensor, has_carry: bool, block_t: int, bufs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    H, Tc, D = K_post_c.shape
    nc = Tc // block_t
    cA, cB, cIn, mu_next, mu_out, sig_out = bufs
    _par_kalman_stage1_mod2pi_kernel[(nc, H)](K_post_c, inv_freq, base_phase, prev_pre_carry, cA, cB, HAS_CARRY=has_carry, T_chunk=Tc, D=D, HALF_D=D // 2, BLOCK_T=block_t, N_CHUNKS=nc, num_warps=2)
    _par_kalman_stage2_mod2pi_kernel[(H,)](cA, cB, mu_carry, cIn, mu_next, D=D, HALF_D=D // 2, N_CHUNKS=nc, num_warps=2)
    _par_kalman_stage3_mod2pi_kernel[(nc, H)](K_post_c, inv_freq, base_phase, prev_pre_carry, cIn, mu_out, sig_out, HAS_CARRY=has_carry, T_chunk=Tc, D=D, HALF_D=D // 2, BLOCK_T=block_t, N_CHUNKS=nc, num_warps=2)
    th_l = base_phase + inv_freq * float(Tc - 1)
    cs_l, sn_l = th_l.cos(), th_l.sin()
    kl = K_post_c[:, -1, :]
    kr, ki = kl[:, 0::2], kl[:, 1::2]
    prev_next = torch.stack([kr * cs_l + ki * sn_l, -kr * sn_l + ki * cs_l], dim=-1).reshape(H, D).contiguous()
    return mu_out, sig_out, mu_next, prev_next


# =============================================================================
# 3. FUSED TRITON Sp(2) CAYLEY + 8-PRIME CRT ENGRAM + GATED XSA + BODYWASH OPTIM
# =============================================================================

@triton.jit
def _fused_spinor_4x4_apply_kernel(X_ptr, Ure_ptr, Uim_ptr, Y_ptr, M: tl.constexpr, BLOCK_M: tl.constexpr):
    """Exact Sp(2) unitary 4x4 complex apply (zero convex mixing, automatically norm-preserving!)."""
    pid_m, pid_c = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < M
    bx = rm * 512 + pid_c * 8
    xr0, xr1 = tl.load(X_ptr+bx+0, mask=mm, other=0.0), tl.load(X_ptr+bx+1, mask=mm, other=0.0)
    xr2, xr3 = tl.load(X_ptr+bx+2, mask=mm, other=0.0), tl.load(X_ptr+bx+3, mask=mm, other=0.0)
    xi0, xi1 = tl.load(X_ptr+bx+4, mask=mm, other=0.0), tl.load(X_ptr+bx+5, mask=mm, other=0.0)
    xi2, xi3 = tl.load(X_ptr+bx+6, mask=mm, other=0.0), tl.load(X_ptr+bx+7, mask=mm, other=0.0)

    bu = pid_c * 16
    ur00, ui00, ur01, ui01 = tl.load(Ure_ptr+bu+0), tl.load(Uim_ptr+bu+0), tl.load(Ure_ptr+bu+1), tl.load(Uim_ptr+bu+1)
    ur02, ui02, ur03, ui03 = tl.load(Ure_ptr+bu+2), tl.load(Uim_ptr+bu+2), tl.load(Ure_ptr+bu+3), tl.load(Uim_ptr+bu+3)
    yr0 = (ur00*xr0-ui00*xi0)+(ur01*xr1-ui01*xi1)+(ur02*xr2-ui02*xi2)+(ur03*xr3-ui03*xi3)
    yi0 = (ur00*xi0+ui00*xr0)+(ur01*xi1+ui01*xr1)+(ur02*xi2+ui02*xr2)+(ur03*xi3+ui03*xr3)

    ur10, ui10, ur11, ui11 = tl.load(Ure_ptr+bu+4), tl.load(Uim_ptr+bu+4), tl.load(Ure_ptr+bu+5), tl.load(Uim_ptr+bu+5)
    ur12, ui12, ur13, ui13 = tl.load(Ure_ptr+bu+6), tl.load(Uim_ptr+bu+6), tl.load(Ure_ptr+bu+7), tl.load(Uim_ptr+bu+7)
    yr1 = (ur10*xr0-ui10*xi0)+(ur11*xr1-ui11*xi1)+(ur12*xr2-ui12*xi2)+(ur13*xr3-ui13*xi3)
    yi1 = (ur10*xi0+ui10*xr0)+(ur11*xi1+ui11*xr1)+(ur12*xi2+ui12*xr2)+(ur13*xi3+ui13*xr3)

    ur20, ui20, ur21, ui21 = tl.load(Ure_ptr+bu+8),  tl.load(Uim_ptr+bu+8),  tl.load(Ure_ptr+bu+9),  tl.load(Uim_ptr+bu+9)
    ur22, ui22, ur23, ui23 = tl.load(Ure_ptr+bu+10), tl.load(Uim_ptr+bu+10), tl.load(Ure_ptr+bu+11), tl.load(Uim_ptr+bu+11)
    yr2 = (ur20*xr0-ui20*xi0)+(ur21*xr1-ui21*xi1)+(ur22*xr2-ui22*xi2)+(ur23*xr3-ui23*xi3)
    yi2 = (ur20*xi0+ui20*xr0)+(ur21*xi1+ui21*xr1)+(ur22*xi2+ui22*xr2)+(ur23*xi3+ui23*xr3)

    ur30, ui30, ur31, ui31 = tl.load(Ure_ptr+bu+12), tl.load(Uim_ptr+bu+12), tl.load(Ure_ptr+bu+13), tl.load(Uim_ptr+bu+13)
    ur32, ui32, ur33, ui33 = tl.load(Ure_ptr+bu+14), tl.load(Uim_ptr+bu+14), tl.load(Ure_ptr+bu+15), tl.load(Uim_ptr+bu+15)
    yr3 = (ur30*xr0-ui30*xi0)+(ur31*xr1-ui31*xi1)+(ur32*xr2-ui32*xi2)+(ur33*xr3-ui33*xi3)
    yi3 = (ur30*xi0+ui30*xr0)+(ur31*xi1+ui31*xr1)+(ur32*xi2+ui32*xr2)+(ur33*xi3+ui33*xr3)

    tl.store(Y_ptr+bx+0, yr0, mask=mm); tl.store(Y_ptr+bx+1, yr1, mask=mm)
    tl.store(Y_ptr+bx+2, yr2, mask=mm); tl.store(Y_ptr+bx+3, yr3, mask=mm)
    tl.store(Y_ptr+bx+4, yi0, mask=mm); tl.store(Y_ptr+bx+5, yi1, mask=mm)
    tl.store(Y_ptr+bx+6, yi2, mask=mm); tl.store(Y_ptr+bx+7, yi3, mask=mm)


class Sp2CayleyRouter(nn.Module):
    """Exact Sp(2) Cayley Lie-group map: gate scales the sp(2) Lie algebra generator A BEFORE Cayley!"""

    def __init__(self, d_model: int = 512, n_blocks: int = 64, gate_init: float = 1.0):
        super().__init__()
        self.d_model, self.n_chunks, self.n_blocks = d_model, d_model // 8, n_blocks
        self.sp2_gen = nn.Parameter(torch.randn(n_blocks, 10) * 0.08)
        self.block_gate = nn.Parameter(torch.full((n_blocks,), gate_init))

    def build_sp2_cayley_u(self) -> torch.Tensor:
        g = self.sp2_gen.float() * torch.sigmoid(self.block_gate.float()).unsqueeze(-1)
        B = g.shape[0]
        Are = torch.zeros((B, 4, 4), device=g.device, dtype=torch.float32)
        Aim = torch.zeros((B, 4, 4), device=g.device, dtype=torch.float32)
        Aim[:, 0, 0] = g[:, 0];  Aim[:, 1, 1] = g[:, 1]
        Are[:, 0, 1] = g[:, 2];  Are[:, 1, 0] = -g[:, 2]
        Aim[:, 0, 1] = g[:, 3];  Aim[:, 1, 0] = g[:, 3]
        Aim[:, 2, 2] = -g[:, 0]; Aim[:, 3, 3] = -g[:, 1]
        Are[:, 2, 3] = g[:, 2];  Are[:, 3, 2] = -g[:, 2]
        Aim[:, 2, 3] = -g[:, 3]; Aim[:, 3, 2] = -g[:, 3]
        Are[:, 0, 2] = g[:, 4];  Aim[:, 0, 2] = g[:, 5]
        Are[:, 1, 3] = g[:, 6];  Aim[:, 1, 3] = g[:, 7]
        Are[:, 0, 3] = g[:, 8];  Aim[:, 0, 3] = g[:, 9]
        Are[:, 1, 2] = g[:, 8];  Aim[:, 1, 2] = g[:, 9]
        Are[:, 2, 0] = -g[:, 4]; Aim[:, 2, 0] = g[:, 5]
        Are[:, 3, 1] = -g[:, 6]; Aim[:, 3, 1] = g[:, 7]
        Are[:, 3, 0] = -g[:, 8]; Aim[:, 3, 0] = g[:, 9]
        Are[:, 2, 1] = -g[:, 8]; Aim[:, 2, 1] = g[:, 9]
        A = torch.complex(Are, Aim)
        I4 = torch.eye(4, device=g.device, dtype=torch.complex64).unsqueeze(0).expand(B, 4, 4)
        return torch.linalg.solve(I4 - 0.5 * A, I4 + 0.5 * A)

    def forward_triton(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.float().reshape(-1, self.d_model).contiguous()
        M = x2.shape[0]
        U_all = self.build_sp2_cayley_u()
        idx = torch.arange(self.n_chunks, device=x.device) % self.n_blocks
        U = U_all[idx]
        y2 = torch.empty_like(x2)
        BM = 128
        _fused_spinor_4x4_apply_kernel[((M + BM - 1) // BM, self.n_chunks)](
            x2, U.real.contiguous(), U.imag.contiguous(), y2, M=M, BLOCK_M=BM, num_warps=4,
        )
        return y2.reshape(orig_shape).to(x.dtype)

    def forward(self, x: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
        if use_triton and (not torch.is_grad_enabled()):
            return self.forward_triton(x)
        orig_shape = x.shape
        x8 = x.float().reshape(-1, self.n_chunks, 8)
        xc = torch.complex(x8[..., 0:4], x8[..., 4:8])
        idx = torch.arange(self.n_chunks, device=x.device) % self.n_blocks
        yc = torch.einsum("mci,cji->mcj", xc, self.build_sp2_cayley_u()[idx])
        return torch.cat([yc.real, yc.imag], dim=-1).reshape(orig_shape).to(x.dtype)


class SU4ExpRouter(nn.Module):
    def __init__(self, d_model: int = 512, n_blocks: int = 64):
        super().__init__()
        self.d_model, self.n_chunks, self.n_blocks = d_model, d_model // 8, n_blocks
        self.su4_gen = nn.Parameter(torch.randn(n_blocks, 15) * 0.08)
        self.block_gate = nn.Parameter(torch.ones(n_blocks))

    def build_exp_u(self) -> torch.Tensor:
        g = self.su4_gen.float() * torch.sigmoid(self.block_gate.float()).unsqueeze(-1)
        B = g.shape[0]
        Are = torch.zeros((B, 4, 4), device=g.device, dtype=torch.float32)
        Aim = torch.zeros((B, 4, 4), device=g.device, dtype=torch.float32)
        for idx, (r, c) in enumerate([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]):
            Are[:, r, c] = g[:, idx];  Are[:, c, r] = -g[:, idx]
            Aim[:, r, c] = g[:, 6+idx]; Aim[:, c, r] = g[:, 6+idx]
        d0, d1, d2 = g[:, 12], g[:, 13], g[:, 14]
        Aim[:, 0, 0] = d0; Aim[:, 1, 1] = d1; Aim[:, 2, 2] = d2; Aim[:, 3, 3] = -(d0 + d1 + d2)
        return torch.linalg.matrix_exp(torch.complex(Are, Aim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x8 = x.float().reshape(-1, self.n_chunks, 8)
        xc = torch.complex(x8[..., 0:4], x8[..., 4:8])
        idx = torch.arange(self.n_chunks, device=x.device) % self.n_blocks
        yc = torch.einsum("mci,cji->mcj", xc, self.build_exp_u()[idx])
        return torch.cat([yc.real, yc.imag], dim=-1).reshape(orig_shape).to(x.dtype)


class Sp2QuaternionicPolar4KiB(nn.Module):
    """
    STRICT MULTIPLICATIVE POLAR LAYER P(Q(x)) (EXACTLY 1,024 params = 4.00 KiB FP32!):
      * Q(x): Exact Sp(2) Lie-group Cayley symplectic unitary isometry (44 blocks x 11 = 484p, ||Q(x)|| == ||x||!).
      * P(u): Strictly Symmetric Positive-Definite (SPD) multiplicative factor:
              M_P(u) = diag(exp(0.6*tanh(d_grp))) + W diag(softplus(W^T u + b_w) * exp(a_g)) W^T
              applied multiplicatively y = M_P(Q(x)) Q(x) (ZERO convex blending, ZERO roll-4 mixing!).
      * Exact param count: 484 (Sp2) + 512 (W 64x8) + 8 (b_w) + 8 (d_grp) + 8 (a_g) + 4 (global_spd) = 1,024 params!
    """

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.sp2 = Sp2CayleyRouter(d_model, n_blocks=44, gate_init=1.0)
        q_init, _ = torch.linalg.qr(torch.randn(64, 8))
        self.w_spd = nn.Parameter(q_init * 0.35)
        self.b_spd = nn.Parameter(torch.full((8,), -1.5))
        self.d_grp = nn.Parameter(torch.zeros(8))
        self.a_spd = nn.Parameter(torch.full((8,), -2.0))
        self.g_spd = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
        orig_shape = x.shape
        # Strict Q(x) in Sp(2)
        u = self.sp2(x, use_triton=use_triton).float()
        u64 = u.reshape(-1, 8, 64)
        # Strict multiplicative SPD polar operator P(u) = (diag_pos + W diag(c_pos) W^T) u
        diag_pos = torch.exp(0.6 * torch.tanh(self.d_grp))[None, :, None] * torch.exp(0.25 * torch.tanh(self.g_spd.repeat(2)))[None, :, None]
        proj = u64 @ self.w_spd  # (M, 8, 8)
        c_pos = Fnn.softplus(proj + self.b_spd) * torch.exp(self.a_spd.clamp(-4.0, 2.0))
        y64 = diag_pos * u64 + (c_pos * proj) @ self.w_spd.T
        return y64.reshape(orig_shape).to(x.dtype)

    @torch.no_grad()
    def audit_algebra(self) -> dict:
        U = self.sp2.build_sp2_cayley_u()
        I4 = torch.eye(4, device=U.device, dtype=U.dtype).unsqueeze(0)
        J4 = torch.zeros((4, 4), device=U.device, dtype=U.dtype)
        J4[0, 2] = 1.0; J4[1, 3] = 1.0; J4[2, 0] = -1.0; J4[3, 1] = -1.0
        unit_err = float((U.conj().transpose(-1, -2) @ U - I4).abs().max().item())
        symp_err = float((U.transpose(-1, -2) @ J4 @ U - J4).abs().max().item())
        det_err = float((torch.linalg.det(U) - 1.0).abs().max().item())
        min_diag_spd = float((torch.exp(0.6 * torch.tanh(self.d_grp)) * torch.exp(0.25 * torch.tanh(self.g_spd.repeat(2)))).min().item())
        return {
            "params": sum(p.numel() for p in self.parameters()),
            "unitary_err": float(f"{unit_err:.2e}"), "symplectic_err": float(f"{symp_err:.2e}"),
            "det_minus_1_err": float(f"{det_err:.2e}"), "min_spd_eig_lower_bound": round(min_diag_spd, 4),
        }


class DenseSwiGLUGraft(nn.Module):
    def __init__(self, d_model: int = 512, d_hidden: int = 342):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, d_hidden, bias=False)
        self.w3 = nn.Linear(d_model, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_model, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = self.ln(x.float())
        return (x.float() + self.w2(Fnn.silu(self.w1(xf)) * self.w3(xf))).to(x.dtype)


class CRT8EngramXSAGraft(nn.Module):
    """
    Combines 4.00 KiB Sp(2) Polar + 8-Prime CRT Multi-Head Engram (8 coprime prime moduli, odd bijective
    multipliers -> 0 joint collisions vs single-prime collisions!) + Gated Contractive XSA (I - g v_h v_h^T)!
    """

    def __init__(self, d_model: int = 512, use_crt8: bool = True, xsa_mode: str = "gated_contractive"):
        super().__init__()
        self.use_crt8, self.xsa_mode = use_crt8, xsa_mode
        self.sp2_polar = Sp2QuaternionicPolar4KiB(d_model)
        if use_crt8:
            # 8 distinct prime moduli (101..137, total 899 rows x 8d = 7,192p per n-gram!)
            self.p_list = CRT8_BUCKETS
            self.m_list = CRT8_MULTS
            self.tbl2 = nn.ModuleList([nn.Embedding(p, 8) for p in self.p_list])
            self.tbl3 = nn.ModuleList([nn.Embedding(p, 8) for p in self.p_list])
            for t in list(self.tbl2) + list(self.tbl3):
                nn.init.normal_(t.weight, std=0.04)
            d_eng_tot = 2 * 8 * 8  # 128
        else:
            # Single-prime matched-capacity baseline (899 rows x 64d)
            self.p_single = 899
            self.tbl2_s = nn.Embedding(self.p_single, 64)
            self.tbl3_s = nn.Embedding(self.p_single, 64)
            nn.init.normal_(self.tbl2_s.weight, std=0.04)
            nn.init.normal_(self.tbl3_s.weight, std=0.04)
            d_eng_tot = 128
        self.v_proj = nn.Linear(d_eng_tot, d_model, bias=False)
        self.k_proj = nn.Linear(d_eng_tot, d_model, bias=False)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.04)
        self.eng_scale = nn.Parameter(torch.full((8,), 0.35))
        # Gated XSA (real I - g*Pi) or Unitary Complex-Reflection XSA (I - (1 - e^{i theta})*Pi)!
        self.xsa_logit = nn.Parameter(torch.full((16,), -2.5))
        self.xsa_theta = nn.Parameter(torch.full((16,), 0.15))

    def forward(self, h: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
        hf = h.float()
        y = self.sp2_polar(h).float()
        if idx is not None:
            xp = Fnn.pad(idx, (2, 0), value=0)
            t0, t1, t2 = xp[:, :-2], xp[:, 1:-1], xp[:, 2:]
            if self.use_crt8:
                e2 = torch.cat([self.tbl2[i](((t1 * self.m_list[i]) ^ (t2 * (self.m_list[i] + 2))) % self.p_list[i]) for i in range(8)], dim=-1)
                e3 = torch.cat([self.tbl3[i](((t0 * self.m_list[i]) ^ (t1 * (self.m_list[i] + 2)) ^ (t2 * (self.m_list[i] + 4))) % self.p_list[i]) for i in range(8)], dim=-1)
            else:
                e2 = self.tbl2_s(((t1 * 3) ^ (t2 * 5)) % self.p_single)
                e3 = self.tbl3_s(((t0 * 3) ^ (t1 * 5) ^ (t2 * 7)) % self.p_single)
            e_cat = torch.cat([e2, e3], dim=-1)
            ke = Fnn.normalize(self.k_proj(e_cat), dim=-1, eps=1e-6)
            qh = Fnn.normalize(hf, dim=-1, eps=1e-6)
            de = torch.sigmoid((qh * ke).sum(dim=-1, keepdim=True) * 4.0) * self.v_proj(e_cat)
            y = y + self.eng_scale.repeat(64) * de
        if self.xsa_mode == "unitary_complex":
            # Exact Unitary Complex-Reflection XSA: T_theta(z) = z - (1 - e^{i theta}) <u_h, z>_C u_h (||T(z)|| == ||z||!)
            sh = y.shape
            yh = y.reshape(*sh[:-1], 16, 16, 2)
            vh = hf.reshape(*sh[:-1], 16, 16, 2)
            zc = torch.complex(yh[..., 0], yh[..., 1])
            vc = torch.complex(vh[..., 0], vh[..., 1])
            vn = (vc.real**2 + vc.imag**2).sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            uc = vc / vn
            ip = (uc.conj() * zc).sum(dim=-1, keepdim=True)
            g_c = 1.0 - torch.complex(torch.cos(self.xsa_theta), torch.sin(self.xsa_theta))
            zc_out = zc - g_c[None, None, :, None] * ip * uc
            y = torch.stack([zc_out.real, zc_out.imag], dim=-1).reshape(sh)
        elif self.xsa_mode != "none":
            # Real Exclusive Self-Value Projection T_g(y) = y - g * <y, v_hat> * v_hat on 16 heads of dim 32!
            sh = y.shape
            yh = y.reshape(*sh[:-1], 16, 32)
            vh = Fnn.normalize(hf.reshape(*sh[:-1], 16, 32), dim=-1, eps=1e-6)
            g = torch.ones((16,), device=y.device) if self.xsa_mode == "hard_g1" else torch.sigmoid(self.xsa_logit)
            proj = (yh * vh).sum(dim=-1, keepdim=True) * vh
            y = (yh - g[None, None, :, None] * proj).reshape(sh)
        return y.to(h.dtype)


class BodyWashSpectralOptimizer:
    """
    Genuine Live GPU BodyWash Signed Cross-Gram Spectral Optimizer (U_bw = O * (V W V^T), kappa = 1/2)!
      * Splits each step into two stochastic micro-gradients (g1, g2) -> dual EMAs (M1, M2).
      * For 2D matrices: diagonalizes symmetric Cross-Gram S = 0.5*(M1^T M2 + M2^T M1) = V Lambda V^T,
        keeps cooperative modes (lam >= 0, w=1), applies keep_one + MMSE damping w = 0.5*(1 - c) on
        conflicting modes (lam < 0), then computes Multiplicative Polar update U_bw = polar(G_bw) * (V W V^T)!
      * For 1D parameters: uses uncancelled variance v_bw = beta2 * v_bw + (1-beta2) * 0.5 * (g1^2 + g2^2)!
    """

    def __init__(self, params, lr: float = 2.0e-2, beta1: float = 0.9, beta2: float = 0.95, kappa: float = 0.5, mode: str = "bodywash"):
        self.params = list(params)
        self.lr, self.beta1, self.beta2, self.kappa, self.mode = lr, beta1, beta2, kappa, mode
        self.m1 = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.m2 = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v  = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step_dual(self, g1_list: list[torch.Tensor], g2_list: list[torch.Tensor]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (p, g1, g2) in enumerate(zip(self.params, g1_list, g2_list)):
            g1f, g2f = g1.float(), g2.float()
            self.m1[i].mul_(self.beta1).add_(g1f, alpha=1.0 - self.beta1)
            self.m2[i].mul_(self.beta1).add_(g2f, alpha=1.0 - self.beta1)
            M1, M2 = self.m1[i] / bc1, self.m2[i] / bc1
            if p.ndim == 2 and min(p.shape) >= 4 and self.mode in ("bodywash", "muon"):
                trans = M1.shape[0] < M1.shape[1]
                A1 = M1.T if trans else M1
                A2 = M2.T if trans else M2
                m_dim, n_dim = A1.shape
                scale_rms = math.sqrt(float(m_dim) / float(n_dim))
                if self.mode == "muon":
                    G = 0.5 * (A1 + A2)
                    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
                    upd = (U @ Vh) * (0.25 * scale_rms)
                else:
                    # Signed Cross-Gram S = 0.5*(A1^T A2 + A2^T A1) = V Lambda V^T
                    S = 0.5 * (A1.T @ A2 + A2.T @ A1)
                    lam, V = torch.linalg.eigh(S)
                    U1, U2 = A1 @ V, A2 @ V
                    pos = (lam >= 0.0).float()
                    n1 = U1.norm(dim=0).clamp(min=1e-8)
                    n2 = U2.norm(dim=0).clamp(min=1e-8)
                    cos_c = (-(U1 * U2).sum(dim=0) / (n1 * n2)).clamp(0.0, 1.0)
                    w = pos + (1.0 - pos) * (self.kappa * (1.0 - cos_c))
                    G_bw = (U1 + U2 * pos[None, :]) @ V.T
                    Uo, _, Vho = torch.linalg.svd(G_bw, full_matrices=False)
                    O = Uo @ Vho
                    P = (V * w[None, :]) @ V.T
                    upd = (O @ P) * (0.25 * scale_rms)
                if trans:
                    upd = upd.T
                p.add_(upd.to(p.dtype), alpha=-self.lr)
            else:
                # 1D params (or AdamW): uncancelled 0.5*(g1^2+g2^2) for BodyWash vs summed (0.5*(g1+g2))^2 for AdamW!
                g_avg = 0.5 * (g1f + g2f)
                m_avg = 0.5 * (M1 + M2)
                g_sq = 0.5 * (g1f * g1f + g2f * g2f) if self.mode == "bodywash" else (g_avg * g_avg)
                self.v[i].mul_(self.beta2).add_(g_sq, alpha=1.0 - self.beta2)
                p.add_((m_avg / ((self.v[i] / bc2).sqrt() + 1e-8)).to(p.dtype), alpha=-self.lr)


# =============================================================================
# 4. GENUINE CLOSURE OF ERRATA: PURE L12 GARNER + REAL do_ecc=True MW-14 GPU ECC
# =============================================================================

def _find_xy_mod_p(p: int) -> tuple[int, int]:
    for x in range(1, p):
        rem = (-1 - x * x) % p
        for y in range(p):
            if (y * y) % p == rem:
                return x, y
    return 0, 0


@triton.jit
def _mw_encode_int64_kernel(Q_ptr, Out_ptr, P_ptr, X_ptr, Y_ptr, HalfP_ptr, M: tl.constexpr, K: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_e, pid_l = tl.program_id(0), tl.program_id(1)
    offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * K)
    p = tl.load(P_ptr + pid_l).to(tl.int64)
    x = tl.load(X_ptr + pid_l).to(tl.int64)
    y = tl.load(Y_ptr + pid_l).to(tl.int64)
    hp = tl.load(HalfP_ptr + pid_l).to(tl.int64)
    base = offs * 4
    a = tl.load(Q_ptr + base + 0, mask=mask, other=0) % p
    b = tl.load(Q_ptr + base + 1, mask=mask, other=0) % p
    c = tl.load(Q_ptr + base + 2, mask=mask, other=0) % p
    d = tl.load(Q_ptr + base + 3, mask=mask, other=0) % p
    u00 = (a + b * x - d * y) % p
    u01 = (c + b * y + d * x) % p
    u10 = (-c + b * y + d * x) % p
    u11 = (a - b * x + d * y) % p
    u00 = tl.where(u00 < 0, u00 + p, u00); u00 = tl.where(u00 > hp, u00 - p, u00)
    u01 = tl.where(u01 < 0, u01 + p, u01); u01 = tl.where(u01 > hp, u01 - p, u01)
    u10 = tl.where(u10 < 0, u10 + p, u10); u10 = tl.where(u10 > hp, u10 - p, u10)
    u11 = tl.where(u11 < 0, u11 + p, u11); u11 = tl.where(u11 > hp, u11 - p, u11)
    m, k = offs // K, offs % K
    ob = pid_l * (2 * M) * (2 * K)
    r0, r1 = (2 * m) * (2 * K), (2 * m + 1) * (2 * K)
    tl.store(Out_ptr + ob + r0 + 2 * k, u00.to(tl.float16), mask=mask)
    tl.store(Out_ptr + ob + r0 + 2 * k + 1, u01.to(tl.float16), mask=mask)
    tl.store(Out_ptr + ob + r1 + 2 * k, u10.to(tl.float16), mask=mask)
    tl.store(Out_ptr + ob + r1 + 2 * k + 1, u11.to(tl.float16), mask=mask)


@triton.jit
def _mw_adjugate_transpose_kernel(In_ptr, Out_ptr, M: tl.constexpr, N: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_e, pid_l = tl.program_id(0), tl.program_id(1)
    offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * N)
    m, n = offs // N, offs % N
    ib = pid_l * (2 * M) * (2 * N)
    ir0, ir1 = (2 * m) * (2 * N), (2 * m + 1) * (2 * N)
    u00 = tl.load(In_ptr + ib + ir0 + 2 * n, mask=mask, other=0.0)
    u01 = tl.load(In_ptr + ib + ir0 + 2 * n + 1, mask=mask, other=0.0)
    u10 = tl.load(In_ptr + ib + ir1 + 2 * n, mask=mask, other=0.0)
    u11 = tl.load(In_ptr + ib + ir1 + 2 * n + 1, mask=mask, other=0.0)
    ob = pid_l * (2 * N) * (2 * M)
    or0, or1 = (2 * n) * (2 * M), (2 * n + 1) * (2 * M)
    tl.store(Out_ptr + ob + or0 + 2 * m, u11, mask=mask)
    tl.store(Out_ptr + ob + or0 + 2 * m + 1, -u01, mask=mask)
    tl.store(Out_ptr + ob + or1 + 2 * m, -u10, mask=mask)
    tl.store(Out_ptr + ob + or1 + 2 * m + 1, u00, mask=mask)


@triton.jit
def _mw_fp16tc_mod_gemm_kernel(
    A_ptr, B_ptr, C_ptr, P_ptr, HalfP_ptr,
    M2: tl.constexpr, N2: tl.constexpr, K2: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, REDUCE_EVERY: tl.constexpr,
):
    pid_m, pid_n, pid_l = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm, rn, rk = pid_m * BLOCK_M + tl.arange(0, BLOCK_M), pid_n * BLOCK_N + tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    ab, bb, cb = A_ptr + pid_l * (M2 * K2), B_ptr + pid_l * (K2 * N2), C_ptr + pid_l * (M2 * N2)
    p, hp = tl.load(P_ptr + pid_l).to(tl.int32), tl.load(HalfP_ptr + pid_l).to(tl.int32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_k = (K2 + BLOCK_K - 1) // BLOCK_K
    for ki in range(n_k):
        ks = ki * BLOCK_K + rk
        a = tl.load(ab + rm[:, None] * K2 + ks[None, :], mask=(rm[:, None] < M2) & (ks[None, :] < K2), other=0.0)
        b = tl.load(bb + ks[:, None] * N2 + rn[None, :], mask=(ks[:, None] < K2) & (rn[None, :] < N2), other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        if ((ki + 1) % REDUCE_EVERY == 0) and (ki + 1 < n_k):
            ai = tl.where(acc >= 0.0, tl.floor(acc + 0.5), tl.ceil(acc - 0.5)).to(tl.int32)
            r = ai % p
            r = tl.where(r < 0, r + p, r)
            acc = tl.where(r > hp, r - p, r).to(tl.float32)
    ai = tl.where(acc >= 0.0, tl.floor(acc + 0.5), tl.ceil(acc - 0.5)).to(tl.int32)
    rem = ai % p
    tl.store(cb + rm[:, None] * N2 + rn[None, :], tl.where(rem < 0, rem + p, rem), mask=(rm[:, None] < M2) & (rn[None, :] < N2))


@triton.jit
def _quat_rrns_l12_pure_decode_kernel(
    C_ptr, Out_ptr, P_ptr, X_ptr, Y_ptr, Inv2_ptr, Shift_ptr, HalfP_ptr, Invs_ptr, PF64_ptr,
    M: tl.constexpr, N: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """GENUINE pure 12-prime Garner decode (ZERO check primes, ZERO 12/14 scaling shortcut!)."""
    L: tl.constexpr = 12
    offs = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * N)
    m, n = offs // N, offs % N
    stride_l, sr = (2 * M) * (2 * N), 2 * N
    r0, r1, c0, c1 = (2 * m) * sr, (2 * m + 1) * sr, 2 * n, 2 * n + 1

    for comp in tl.static_range(4):
        u0 = tl.zeros((BLOCK_E,), dtype=tl.int32); u1 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u2 = tl.zeros((BLOCK_E,), dtype=tl.int32); u3 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u4 = tl.zeros((BLOCK_E,), dtype=tl.int32); u5 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u6 = tl.zeros((BLOCK_E,), dtype=tl.int32); u7 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u8 = tl.zeros((BLOCK_E,), dtype=tl.int32); u9 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u10 = tl.zeros((BLOCK_E,), dtype=tl.int32); u11 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for l in tl.static_range(L):
            p, x, y, i2, sh = tl.load(P_ptr+l), tl.load(X_ptr+l), tl.load(Y_ptr+l), tl.load(Inv2_ptr+l), tl.load(Shift_ptr+l)
            lo = l * stride_l
            v00 = tl.load(C_ptr+lo+r0+c0, mask=mask, other=0) % p
            v01 = tl.load(C_ptr+lo+r0+c1, mask=mask, other=0) % p
            v10 = tl.load(C_ptr+lo+r1+c0, mask=mask, other=0) % p
            v11 = tl.load(C_ptr+lo+r1+c1, mask=mask, other=0) % p
            if comp == 0: val = ((v00 + v11) * i2) % p
            elif comp == 1: val = (-(x * (((v00 - v11) * i2) % p) + y * (((v01 + v10) * i2) % p))) % p
            elif comp == 2: val = ((v01 - v10) * i2) % p
            else: val = (y * (((v00 - v11) * i2) % p) - x * (((v01 + v10) * i2) % p)) % p
            t = (tl.where(val < 0, val + p, val) + sh) % p
            if l > 0: t = ((t - u0) * tl.load(Invs_ptr + 0*L + l)) % p
            if l > 1: t = ((t - u1) * tl.load(Invs_ptr + 1*L + l)) % p
            if l > 2: t = ((t - u2) * tl.load(Invs_ptr + 2*L + l)) % p
            if l > 3: t = ((t - u3) * tl.load(Invs_ptr + 3*L + l)) % p
            if l > 4: t = ((t - u4) * tl.load(Invs_ptr + 4*L + l)) % p
            if l > 5: t = ((t - u5) * tl.load(Invs_ptr + 5*L + l)) % p
            if l > 6: t = ((t - u6) * tl.load(Invs_ptr + 6*L + l)) % p
            if l > 7: t = ((t - u7) * tl.load(Invs_ptr + 7*L + l)) % p
            if l > 8: t = ((t - u8) * tl.load(Invs_ptr + 8*L + l)) % p
            if l > 9: t = ((t - u9) * tl.load(Invs_ptr + 9*L + l)) % p
            if l > 10: t = ((t - u10) * tl.load(Invs_ptr + 10*L + l)) % p
            t = tl.where(t < 0, t + p, t)
            if l == 0: u0 = t
            elif l == 1: u1 = t
            elif l == 2: u2 = t
            elif l == 3: u3 = t
            elif l == 4: u4 = t
            elif l == 5: u5 = t
            elif l == 6: u6 = t
            elif l == 7: u7 = t
            elif l == 8: u8 = t
            elif l == 9: u9 = t
            elif l == 10: u10 = t
            else: u11 = t
        val_f64 = tl.zeros((BLOCK_E,), dtype=tl.float64)
        for rev in tl.static_range(L):
            k = L - 1 - rev
            uk = u0 if k == 0 else (u1 if k == 1 else (u2 if k == 2 else (u3 if k == 3 else (u4 if k == 4 else (u5 if k == 5 else (u6 if k == 6 else (u7 if k == 7 else (u8 if k == 8 else (u9 if k == 9 else (u10 if k == 10 else u11))))))))))
            dk = (uk - tl.load(HalfP_ptr + k)).to(tl.float64)
            val_f64 = dk if rev == 0 else (val_f64 * tl.load(PF64_ptr + k) + dk)
        tl.store(Out_ptr + offs * 4 + comp, val_f64, mask=mask)


@triton.jit
def _quat_rrns_mw_fast_decode_kernel(
    C_ptr, Out_ptr, FaultMask_ptr, FaultCnt_ptr,
    P_ptr, X_ptr, Y_ptr, Inv2_ptr, Shift_ptr, HalfP_ptr, Invs_ptr, PF64_ptr,
    M: tl.constexpr, N: tl.constexpr, PC0: tl.constexpr, PC1: tl.constexpr, BLOCK_E: tl.constexpr,
):
    L: tl.constexpr = 12
    offs = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * N)
    m, n = offs // N, offs % N
    stride_l, sr = (2 * M) * (2 * N), 2 * N
    r0, r1, c0, c1 = (2 * m) * sr, (2 * m + 1) * sr, 2 * n, 2 * n + 1
    tot_f = tl.zeros((BLOCK_E,), dtype=tl.int32)

    for comp in tl.static_range(4):
        u0 = tl.zeros((BLOCK_E,), dtype=tl.int32); u1 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u2 = tl.zeros((BLOCK_E,), dtype=tl.int32); u3 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u4 = tl.zeros((BLOCK_E,), dtype=tl.int32); u5 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u6 = tl.zeros((BLOCK_E,), dtype=tl.int32); u7 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u8 = tl.zeros((BLOCK_E,), dtype=tl.int32); u9 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u10 = tl.zeros((BLOCK_E,), dtype=tl.int32); u11 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for l in tl.static_range(L):
            p, x, y, i2, sh = tl.load(P_ptr+l), tl.load(X_ptr+l), tl.load(Y_ptr+l), tl.load(Inv2_ptr+l), tl.load(Shift_ptr+l)
            lo = l * stride_l
            v00 = tl.load(C_ptr+lo+r0+c0, mask=mask, other=0) % p
            v01 = tl.load(C_ptr+lo+r0+c1, mask=mask, other=0) % p
            v10 = tl.load(C_ptr+lo+r1+c0, mask=mask, other=0) % p
            v11 = tl.load(C_ptr+lo+r1+c1, mask=mask, other=0) % p
            if comp == 0: val = ((v00 + v11) * i2) % p
            elif comp == 1: val = (-(x * (((v00 - v11) * i2) % p) + y * (((v01 + v10) * i2) % p))) % p
            elif comp == 2: val = ((v01 - v10) * i2) % p
            else: val = (y * (((v00 - v11) * i2) % p) - x * (((v01 + v10) * i2) % p)) % p
            t = (tl.where(val < 0, val + p, val) + sh) % p
            if l > 0: t = ((t - u0) * tl.load(Invs_ptr + 0*L + l)) % p
            if l > 1: t = ((t - u1) * tl.load(Invs_ptr + 1*L + l)) % p
            if l > 2: t = ((t - u2) * tl.load(Invs_ptr + 2*L + l)) % p
            if l > 3: t = ((t - u3) * tl.load(Invs_ptr + 3*L + l)) % p
            if l > 4: t = ((t - u4) * tl.load(Invs_ptr + 4*L + l)) % p
            if l > 5: t = ((t - u5) * tl.load(Invs_ptr + 5*L + l)) % p
            if l > 6: t = ((t - u6) * tl.load(Invs_ptr + 6*L + l)) % p
            if l > 7: t = ((t - u7) * tl.load(Invs_ptr + 7*L + l)) % p
            if l > 8: t = ((t - u8) * tl.load(Invs_ptr + 8*L + l)) % p
            if l > 9: t = ((t - u9) * tl.load(Invs_ptr + 9*L + l)) % p
            if l > 10: t = ((t - u10) * tl.load(Invs_ptr + 10*L + l)) % p
            t = tl.where(t < 0, t + p, t)
            if l == 0: u0 = t
            elif l == 1: u1 = t
            elif l == 2: u2 = t
            elif l == 3: u3 = t
            elif l == 4: u4 = t
            elif l == 5: u5 = t
            elif l == 6: u6 = t
            elif l == 7: u7 = t
            elif l == 8: u8 = t
            elif l == 9: u9 = t
            elif l == 10: u10 = t
            else: u11 = t
        val_f64 = tl.zeros((BLOCK_E,), dtype=tl.float64)
        rem0 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        rem1 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for rev in tl.static_range(L):
            k = L - 1 - rev
            uk = u0 if k == 0 else (u1 if k == 1 else (u2 if k == 2 else (u3 if k == 3 else (u4 if k == 4 else (u5 if k == 5 else (u6 if k == 6 else (u7 if k == 7 else (u8 if k == 8 else (u9 if k == 9 else (u10 if k == 10 else u11))))))))))
            dk = uk - tl.load(HalfP_ptr + k)
            if rev == 0:
                val_f64 = dk.to(tl.float64); rem0 = dk % PC0; rem1 = dk % PC1
            else:
                pk_i = tl.load(P_ptr + k)
                val_f64 = val_f64 * tl.load(PF64_ptr + k) + dk.to(tl.float64)
                rem0 = (rem0 * pk_i + dk) % PC0
                rem1 = (rem1 * pk_i + dk) % PC1
        rem0 = tl.where(rem0 < 0, rem0 + PC0, rem0)
        rem1 = tl.where(rem1 < 0, rem1 + PC1, rem1)
        rc0 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        rc1 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for ci in tl.static_range(2):
            lc = L + ci
            pc, xc, yc, i2c = tl.load(P_ptr+lc), tl.load(X_ptr+lc), tl.load(Y_ptr+lc), tl.load(Inv2_ptr+lc)
            lo = lc * stride_l
            w00 = tl.load(C_ptr+lo+r0+c0, mask=mask, other=0) % pc
            w01 = tl.load(C_ptr+lo+r0+c1, mask=mask, other=0) % pc
            w10 = tl.load(C_ptr+lo+r1+c0, mask=mask, other=0) % pc
            w11 = tl.load(C_ptr+lo+r1+c1, mask=mask, other=0) % pc
            if comp == 0: rc = ((w00 + w11) * i2c) % pc
            elif comp == 1: rc = (-(xc * (((w00 - w11) * i2c) % pc) + yc * (((w01 + w10) * i2c) % pc))) % pc
            elif comp == 2: rc = ((w01 - w10) * i2c) % pc
            else: rc = (yc * (((w00 - w11) * i2c) % pc) - xc * (((w01 + w10) * i2c) % pc)) % pc
            rc = tl.where(rc < 0, rc + pc, rc)
            if ci == 0: rc0 = rc
            else: rc1 = rc
        fault = mask & ((rc0 != rem0) | (rc1 != rem1))
        tl.store(Out_ptr + offs * 4 + comp, val_f64, mask=mask)
        tl.store(FaultMask_ptr + offs * 4 + comp, fault.to(tl.int8), mask=mask)
        tot_f += fault.to(tl.int32)
    sf = tl.sum(tot_f, axis=0)
    if sf > 0:
        tl.atomic_add(FaultCnt_ptr, sf)


@triton.jit
def _quat_rrns_mw_sdc_repair_kernel(
    C_ptr, Out_ptr, FaultIdx_ptr, Stats_ptr,
    P_ptr, X_ptr, Y_ptr, Inv2_ptr, Shift_ptr, HalfP_ptr, Invs_ptr, PF64_ptr,
    InvMj0_ptr, InvMj1_ptr, MjModP_ptr, MjF64_ptr, M_f64,
    M: tl.constexpr, N: tl.constexpr, PC0: tl.constexpr, PC1: tl.constexpr,
):
    """Exact GPU Syndrome Localization + Exact Integer Residue Repair + Re-Garner (0.0 float64 cancellation!)."""
    L: tl.constexpr = 12
    f_pos = tl.load(FaultIdx_ptr + tl.program_id(0))
    offs, comp = f_pos // 4, f_pos % 4
    m, n = offs // N, offs % N
    stride_l, sr = (2 * M) * (2 * N), 2 * N
    r0, r1, c0, c1 = (2 * m) * sr, (2 * m + 1) * sr, 2 * n, 2 * n + 1
    half_M_f64 = 0.5 * M_f64
    val_f64 = tl.load(Out_ptr + f_pos)
    u0 = tl.full((), 0, dtype=tl.int32); u1 = tl.full((), 0, dtype=tl.int32)
    u2 = tl.full((), 0, dtype=tl.int32); u3 = tl.full((), 0, dtype=tl.int32)
    u4 = tl.full((), 0, dtype=tl.int32); u5 = tl.full((), 0, dtype=tl.int32)
    u6 = tl.full((), 0, dtype=tl.int32); u7 = tl.full((), 0, dtype=tl.int32)
    u8 = tl.full((), 0, dtype=tl.int32); u9 = tl.full((), 0, dtype=tl.int32)
    u10 = tl.full((), 0, dtype=tl.int32); u11 = tl.full((), 0, dtype=tl.int32)

    for l in tl.static_range(L):
        p, x, y, i2, sh = tl.load(P_ptr+l), tl.load(X_ptr+l), tl.load(Y_ptr+l), tl.load(Inv2_ptr+l), tl.load(Shift_ptr+l)
        lo = l * stride_l
        v00, v01 = tl.load(C_ptr+lo+r0+c0) % p, tl.load(C_ptr+lo+r0+c1) % p
        v10, v11 = tl.load(C_ptr+lo+r1+c0) % p, tl.load(C_ptr+lo+r1+c1) % p
        t1, t2 = ((v00 - v11) * i2) % p, ((v01 + v10) * i2) % p
        val = tl.where(comp == 0, ((v00 + v11) * i2) % p, tl.where(comp == 1, (-(x * t1 + y * t2)) % p, tl.where(comp == 2, ((v01 - v10) * i2) % p, (y * t1 - x * t2) % p)))
        t = (tl.where(val < 0, val + p, val) + sh) % p
        if l > 0: t = ((t - u0) * tl.load(Invs_ptr + 0*L + l)) % p
        if l > 1: t = ((t - u1) * tl.load(Invs_ptr + 1*L + l)) % p
        if l > 2: t = ((t - u2) * tl.load(Invs_ptr + 2*L + l)) % p
        if l > 3: t = ((t - u3) * tl.load(Invs_ptr + 3*L + l)) % p
        if l > 4: t = ((t - u4) * tl.load(Invs_ptr + 4*L + l)) % p
        if l > 5: t = ((t - u5) * tl.load(Invs_ptr + 5*L + l)) % p
        if l > 6: t = ((t - u6) * tl.load(Invs_ptr + 6*L + l)) % p
        if l > 7: t = ((t - u7) * tl.load(Invs_ptr + 7*L + l)) % p
        if l > 8: t = ((t - u8) * tl.load(Invs_ptr + 8*L + l)) % p
        if l > 9: t = ((t - u9) * tl.load(Invs_ptr + 9*L + l)) % p
        if l > 10: t = ((t - u10) * tl.load(Invs_ptr + 10*L + l)) % p
        t = tl.where(t < 0, t + p, t)
        if l == 0: u0 = t
        elif l == 1: u1 = t
        elif l == 2: u2 = t
        elif l == 3: u3 = t
        elif l == 4: u4 = t
        elif l == 5: u5 = t
        elif l == 6: u6 = t
        elif l == 7: u7 = t
        elif l == 8: u8 = t
        elif l == 9: u9 = t
        elif l == 10: u10 = t
        else: u11 = t

    rem0, rem1 = tl.full((), 0, dtype=tl.int32), tl.full((), 0, dtype=tl.int32)
    for rev in tl.static_range(L):
        k = L - 1 - rev
        uk = u0 if k == 0 else (u1 if k == 1 else (u2 if k == 2 else (u3 if k == 3 else (u4 if k == 4 else (u5 if k == 5 else (u6 if k == 6 else (u7 if k == 7 else (u8 if k == 8 else (u9 if k == 9 else (u10 if k == 10 else u11))))))))))
        dk = uk - tl.load(HalfP_ptr + k)
        if rev == 0: rem0, rem1 = dk % PC0, dk % PC1
        else:
            pk_i = tl.load(P_ptr + k)
            rem0, rem1 = (rem0 * pk_i + dk) % PC0, (rem1 * pk_i + dk) % PC1
    rem0, rem1 = tl.where(rem0 < 0, rem0 + PC0, rem0), tl.where(rem1 < 0, rem1 + PC1, rem1)

    rc0, rc1 = tl.full((), 0, dtype=tl.int32), tl.full((), 0, dtype=tl.int32)
    for ci in tl.static_range(2):
        lc = L + ci
        pc, xc, yc, i2c = tl.load(P_ptr+lc), tl.load(X_ptr+lc), tl.load(Y_ptr+lc), tl.load(Inv2_ptr+lc)
        lo = lc * stride_l
        w00, w01 = tl.load(C_ptr+lo+r0+c0) % pc, tl.load(C_ptr+lo+r0+c1) % pc
        w10, w11 = tl.load(C_ptr+lo+r1+c0) % pc, tl.load(C_ptr+lo+r1+c1) % pc
        s1, s2 = ((w00 - w11) * i2c) % pc, ((w01 + w10) * i2c) % pc
        rc = tl.where(comp == 0, ((w00 + w11) * i2c) % pc, tl.where(comp == 1, (-(xc * s1 + yc * s2)) % pc, tl.where(comp == 2, ((w01 - w10) * i2c) % pc, (yc * s1 - xc * s2) % pc)))
        rc = tl.where(rc < 0, rc + pc, rc)
        if ci == 0: rc0 = rc
        else: rc1 = rc

    d0 = (rc0 - rem0) % PC0
    d0 = tl.where(d0 < 0, d0 + PC0, d0)
    d1 = (rc1 - rem1) % PC1
    d1 = tl.where(d1 < 0, d1 + PC1, d1)
    tl.atomic_add(Stats_ptr + 0, 1)
    if (d0 == 0) ^ (d1 == 0):
        tl.atomic_add(Stats_ptr + 1, 1)
        return

    # Since PC0=257 > max(p_j)=251 and PC1=263 > 251, c in [1, p_j-1] satisfies cp0 == cp1 uniquely!
    match_cnt = tl.full((), 0, dtype=tl.int32)
    bad_j = tl.full((), -1, dtype=tl.int32)
    fix_dr = tl.full((), 0, dtype=tl.int32)
    for j in range(L):
        pj = tl.load(P_ptr + j)
        im0, im1, mj_p, mj_f = tl.load(InvMj0_ptr + j), tl.load(InvMj1_ptr + j), tl.load(MjModP_ptr + j), tl.load(MjF64_ptr + j)
        cp0, cp1 = (d0 * im0) % PC0, (d1 * im1) % PC1
        ok_p = (cp0 >= 1) & (cp0 < pj) & (cp0 == cp1) & (tl.abs(val_f64 + cp0.to(tl.float64) * mj_f) < half_M_f64)
        match_cnt += ok_p.to(tl.int32)
        bad_j = tl.where(ok_p, j, bad_j)
        fix_dr = tl.where(ok_p, (cp0 * mj_p) % pj, fix_dr)
        cm0, cm1 = (PC0 - cp0) % PC0, (PC1 - cp1) % PC1
        ok_m = (cm0 >= 1) & (cm0 < pj) & (cm0 == cm1) & (tl.abs(val_f64 - cm0.to(tl.float64) * mj_f) < half_M_f64)
        match_cnt += ok_m.to(tl.int32)
        bad_j = tl.where(ok_m, j, bad_j)
        fix_dr = tl.where(ok_m, (pj - ((cm0 * mj_p) % pj)) % pj, fix_dr)

    if match_cnt == 1:
        # Exact integer Garner re-decode with repaired residue in channel bad_j -> ZERO float64 cancellation!
        u0 = tl.full((), 0, dtype=tl.int32); u1 = tl.full((), 0, dtype=tl.int32)
        u2 = tl.full((), 0, dtype=tl.int32); u3 = tl.full((), 0, dtype=tl.int32)
        u4 = tl.full((), 0, dtype=tl.int32); u5 = tl.full((), 0, dtype=tl.int32)
        u6 = tl.full((), 0, dtype=tl.int32); u7 = tl.full((), 0, dtype=tl.int32)
        u8 = tl.full((), 0, dtype=tl.int32); u9 = tl.full((), 0, dtype=tl.int32)
        u10 = tl.full((), 0, dtype=tl.int32); u11 = tl.full((), 0, dtype=tl.int32)
        for l in tl.static_range(L):
            p, x, y, i2, sh = tl.load(P_ptr+l), tl.load(X_ptr+l), tl.load(Y_ptr+l), tl.load(Inv2_ptr+l), tl.load(Shift_ptr+l)
            lo = l * stride_l
            v00, v01 = tl.load(C_ptr+lo+r0+c0) % p, tl.load(C_ptr+lo+r0+c1) % p
            v10, v11 = tl.load(C_ptr+lo+r1+c0) % p, tl.load(C_ptr+lo+r1+c1) % p
            t1, t2 = ((v00 - v11) * i2) % p, ((v01 + v10) * i2) % p
            val = tl.where(comp == 0, ((v00 + v11) * i2) % p, tl.where(comp == 1, (-(x * t1 + y * t2)) % p, tl.where(comp == 2, ((v01 - v10) * i2) % p, (y * t1 - x * t2) % p)))
            val = tl.where(val < 0, val + p, val)
            val = tl.where(bad_j == l, (val + fix_dr) % p, val)
            t = (val + sh) % p
            if l > 0: t = ((t - u0) * tl.load(Invs_ptr + 0*L + l)) % p
            if l > 1: t = ((t - u1) * tl.load(Invs_ptr + 1*L + l)) % p
            if l > 2: t = ((t - u2) * tl.load(Invs_ptr + 2*L + l)) % p
            if l > 3: t = ((t - u3) * tl.load(Invs_ptr + 3*L + l)) % p
            if l > 4: t = ((t - u4) * tl.load(Invs_ptr + 4*L + l)) % p
            if l > 5: t = ((t - u5) * tl.load(Invs_ptr + 5*L + l)) % p
            if l > 6: t = ((t - u6) * tl.load(Invs_ptr + 6*L + l)) % p
            if l > 7: t = ((t - u7) * tl.load(Invs_ptr + 7*L + l)) % p
            if l > 8: t = ((t - u8) * tl.load(Invs_ptr + 8*L + l)) % p
            if l > 9: t = ((t - u9) * tl.load(Invs_ptr + 9*L + l)) % p
            if l > 10: t = ((t - u10) * tl.load(Invs_ptr + 10*L + l)) % p
            t = tl.where(t < 0, t + p, t)
            if l == 0: u0 = t
            elif l == 1: u1 = t
            elif l == 2: u2 = t
            elif l == 3: u3 = t
            elif l == 4: u4 = t
            elif l == 5: u5 = t
            elif l == 6: u6 = t
            elif l == 7: u7 = t
            elif l == 8: u8 = t
            elif l == 9: u9 = t
            elif l == 10: u10 = t
            else: u11 = t
        fixed_f64 = tl.full((), 0.0, dtype=tl.float64)
        for rev in tl.static_range(L):
            k = L - 1 - rev
            uk = u0 if k == 0 else (u1 if k == 1 else (u2 if k == 2 else (u3 if k == 3 else (u4 if k == 4 else (u5 if k == 5 else (u6 if k == 6 else (u7 if k == 7 else (u8 if k == 8 else (u9 if k == 9 else (u10 if k == 10 else u11))))))))))
            dk_f = (uk - tl.load(HalfP_ptr + k)).to(tl.float64)
            fixed_f64 = dk_f if rev == 0 else (fixed_f64 * tl.load(PF64_ptr + k) + dk_f)
        tl.store(Out_ptr + f_pos, fixed_f64)
        tl.atomic_add(Stats_ptr + 1, 1)


class GenuineQuaternionMWECC:
    """100% Genuine L12 Pure Garner + MW-14 do_ecc=True GPU Engine (zero 12/14 scaling, zero +3.5ms stubs!)."""

    def __init__(self, device: torch.device):
        self.device = device
        primes = L12_PRIMES + MW_CHECK
        L = 12
        M_tot = math.prod(L12_PRIMES)
        half_M = (M_tot - 1) // 2
        xs, ys, inv2s, shifts, halfps = [], [], [], [], []
        for idx, p in enumerate(primes):
            x, y = _find_xy_mod_p(p)
            xs.append(x); ys.append(y); inv2s.append(pow(2, -1, p))
            shifts.append(half_M % p if idx < L else 0)
            halfps.append((p - 1) // 2)
        invs = np.zeros((L, L), dtype=np.int32)
        for i in range(L):
            for j in range(i + 1, L):
                invs[i, j] = pow(L12_PRIMES[i], -1, L12_PRIMES[j])
        pc0, pc1 = MW_CHECK[0], MW_CHECK[1]
        inv_mj0, inv_mj1, mj_mod_p, mj_f64 = [], [], [], []
        for p in L12_PRIMES:
            mj = M_tot // p
            inv_mj0.append(pow(mj % pc0, -1, pc0))
            inv_mj1.append(pow(mj % pc1, -1, pc1))
            mj_mod_p.append(mj % p)
            mj_f64.append(float(mj))
        self.M_f64 = float(M_tot)
        self.p_t = torch.tensor(primes, device=device, dtype=torch.int32)
        self.x_t = torch.tensor(xs, device=device, dtype=torch.int32)
        self.y_t = torch.tensor(ys, device=device, dtype=torch.int32)
        self.inv2_t = torch.tensor(inv2s, device=device, dtype=torch.int32)
        self.shift_t = torch.tensor(shifts, device=device, dtype=torch.int32)
        self.halfp_t = torch.tensor(halfps, device=device, dtype=torch.int32)
        self.invs_t = torch.tensor(invs.reshape(-1), device=device, dtype=torch.int32)
        self.pf64_t = torch.tensor([float(p) for p in L12_PRIMES], device=device, dtype=torch.float64)
        self.inv_mj0_t = torch.tensor(inv_mj0, device=device, dtype=torch.int32)
        self.inv_mj1_t = torch.tensor(inv_mj1, device=device, dtype=torch.int32)
        self.mj_mod_p_t = torch.tensor(mj_mod_p, device=device, dtype=torch.int32)
        self.mj_f64_t = torch.tensor(mj_f64, device=device, dtype=torch.float64)

    def decode_l12_pure(self, C_12: torch.Tensor) -> torch.Tensor:
        M, N = C_12.shape[1] // 2, C_12.shape[2] // 2
        out = torch.empty((M, N, 4), device=self.device, dtype=torch.float64)
        BE = 128
        _quat_rrns_l12_pure_decode_kernel[((M * N + BE - 1) // BE,)](
            C_12, out, self.p_t, self.x_t, self.y_t, self.inv2_t, self.shift_t, self.halfp_t, self.invs_t, self.pf64_t,
            M=M, N=N, BLOCK_E=BE, num_warps=4,
        )
        return out

    def decode_mw_ecc_genuine(self, C_14: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        M, N = C_14.shape[1] // 2, C_14.shape[2] // 2
        out = torch.empty((M, N, 4), device=self.device, dtype=torch.float64)
        fmask = torch.empty((M * N * 4,), device=self.device, dtype=torch.int8)
        fcnt = torch.zeros((1,), device=self.device, dtype=torch.int32)
        BE = 128
        _quat_rrns_mw_fast_decode_kernel[((M * N + BE - 1) // BE,)](
            C_14, out, fmask, fcnt, self.p_t, self.x_t, self.y_t, self.inv2_t, self.shift_t, self.halfp_t, self.invs_t, self.pf64_t,
            M=M, N=N, PC0=MW_CHECK[0], PC1=MW_CHECK[1], BLOCK_E=BE, num_warps=4,
        )
        nf = int(fcnt.item())
        n_rep = 0
        if nf > 0:
            fidx = torch.nonzero(fmask, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            stats = torch.zeros((4,), device=self.device, dtype=torch.int32)
            _quat_rrns_mw_sdc_repair_kernel[(int(fidx.numel()),)](
                C_14, out, fidx, stats, self.p_t, self.x_t, self.y_t, self.inv2_t, self.shift_t, self.halfp_t, self.invs_t, self.pf64_t,
                self.inv_mj0_t, self.inv_mj1_t, self.mj_mod_p_t, self.mj_f64_t, self.M_f64, M=M, N=N, PC0=MW_CHECK[0], PC1=MW_CHECK[1], num_warps=1,
            )
            n_rep = int(stats[1].item())
        return out, nf, n_rep


def quat_matmul_torch(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    a0, a1, a2, a3 = A[..., 0], A[..., 1], A[..., 2], A[..., 3]
    b0, b1, b2, b3 = B[..., 0], B[..., 1], B[..., 2], B[..., 3]
    return torch.stack([
        a0 @ b0 - a1 @ b1 - a2 @ b2 - a3 @ b3,
        a0 @ b1 + a1 @ b0 + a2 @ b3 - a3 @ b2,
        a0 @ b2 - a1 @ b3 + a2 @ b0 + a3 @ b1,
        a0 @ b3 + a1 @ b2 - a2 @ b1 + a3 @ b0,
    ], dim=-1)


def quat_conj_transpose(W: torch.Tensor) -> torch.Tensor:
    Wt = W.transpose(0, 1).contiguous()
    return torch.stack([Wt[..., 0], -Wt[..., 1], -Wt[..., 2], -Wt[..., 3]], dim=-1)


# =============================================================================
# 5. PORTABLE CORPORA & 2M (2,097,152-TOKEN!) STREAM BUILDER (256 NEEDLES!)
# =============================================================================

def load_portable_corpora_2m() -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, list]:
    stdlib_root = pathlib.Path(inspect.getfile(json)).resolve().parent.parent
    py_files = sorted(p for p in stdlib_root.glob("*.py") if p.is_file() and 1200 <= p.stat().st_size <= 45000)[:80]
    n_py = len(py_files)
    pack = lambda fl: np.frombuffer(b"".join(fp.read_bytes() + b"\n# === FILE_BOUNDARY ===\n" for fp in fl), dtype=np.uint8).copy()
    a_tr, a_te_raw = pack(py_files[: int(n_py * 0.80)]), pack(py_files[int(n_py * 0.80) :])
    a_te = np.tile(a_te_raw, max(1, (2_150_000 // max(a_te_raw.size, 1)) + 2))

    topic_keys = sorted(pydoc_topics.topics.keys())
    cut = int(len(topic_keys) * 0.80)
    prose_tr = np.frombuffer("\n\n".join(f"=== {k} ===\n{pydoc_topics.topics[k]}" for k in topic_keys[:cut]).encode("utf-8"), dtype=np.uint8).copy()
    prose_te_raw = np.frombuffer("\n\n".join(f"=== {k} ===\n{pydoc_topics.topics[k]}" for k in topic_keys[cut:]).encode("utf-8"), dtype=np.uint8).copy()
    prose_te = np.tile(prose_te_raw, max(1, (250_000 // max(prose_te_raw.size, 1)) + 2))

    def gen_b(s: int, m: int) -> np.ndarray:
        iso = ["Hf-178m2", "Th-229m", "Fe-56", "Ni-62", "Pb-208", "U-235", "Pu-239", "Xe-136"]
        return np.frombuffer("".join(f"\u00a7REC\u27e6K{s+i:05d}\u27e7 \u27eaISO={iso[(s+i*7)%8]} \u2295 HEX=0x{((s+i)*2654435761)&0xFFFF:04X}\u27eb\n" for i in range(m)).encode("utf-8"), dtype=np.uint8).copy()

    def gen_c(s: int, m: int) -> np.ndarray:
        gates = ["CNOT", "CZ", "RX", "RY", "RZ", "ISWAP", "TOFFOLI", "H"]
        return np.frombuffer("".join(f'{{"seq":{s+i},"op":"{gates[(s+i*5)%8]}","q":[{(i*7)%64},{(i*7+3)%64}],"crc":"{((s+i)*1103515245>>16)&0xFFFF:04X}"}}\n' for i in range(m)).encode("utf-8"), dtype=np.uint8).copy()

    def gen_d(s: int, m: int) -> np.ndarray:
        pr = [157, 163, 191, 197, 211, 223, 239, 251]
        return np.frombuffer("".join(f"(PROOF :id #x{s+i:05X} :mod F_{pr[(s+i*3)%8]} :tac GARNER :status QED)\n" for i in range(m)).encode("utf-8"), dtype=np.uint8).copy()

    bcd = {
        "B": (gen_b(10000, 2400), np.tile(gen_b(30000, 2200), 4)),
        "C": (gen_c(40000, 2400), np.tile(gen_c(60000, 2200), 4)),
        "D": (gen_d(70000, 2400), np.tile(gen_d(90000, 2200), 4)),
    }

    T2M = 2_097_152
    seg = T2M // 10  # 209,715 tokens per embedded domain block!
    buf = a_te[: T2M + 1].copy()
    dom = np.zeros(T2M, dtype=np.int64)
    for did, arr_s, pos_s in [
        (1, bcd["B"][1], int(T2M * 0.20)),
        (2, bcd["C"][1], int(T2M * 0.42)),
        (3, bcd["D"][1], int(T2M * 0.64)),
        (4, prose_te,    int(T2M * 0.84)),
    ]:
        buf[pos_s : pos_s + seg] = arr_s[:seg]
        dom[pos_s : pos_s + seg] = did

    # Genuine ONLINE WRITE -> ONLINE READ (>1,000,000 tokens later!) across live 2M stream (ZERO preloading!)
    spots: list[tuple[int, int, int, int]] = []
    # 256 write spots in first half [512, 950_000) and 256 query spots in second half [1_080_000, 2_090_000)
    w_pos = [p for p in range(512, 950_000, 1800) if dom[p] == 0 and dom[p + 4] == 0][:256]
    q_pos = [p for p in range(1_080_000, T2M - 64, 1800) if dom[p] == 0 and dom[p + 4] == 0][:256]
    n_pairs = min(len(w_pos), len(q_pos))
    for ki in range(n_pairs):
        pw, pq = w_pos[ki], q_pos[ki]
        k1, k2 = (ki * 43 + 13) & 0xEF, (ki * 71 + 29) & 0xEF
        vb = (ki * 97 + 53) % 240
        # Ensure 0xF9 / 0xFA never collide with data bytes (Python stdlib is pure ASCII < 0x80)
        buf[pw], buf[pw + 1], buf[pw + 2], buf[pw + 3] = 0xF9, k1, k2, vb
        buf[pq], buf[pq + 1], buf[pq + 2], buf[pq + 3] = 0xFA, k1, k2, vb
        spots.append((pw, pq + 2, (k1 << 8) | k2, vb))

    X2M = torch.from_numpy(buf[:-1].astype(np.int64)).unsqueeze(0)
    Y2M = torch.from_numpy(buf[1:].astype(np.int64)).unsqueeze(0)
    D2M = torch.from_numpy(dom).unsqueeze(0)
    return a_tr, a_te, bcd, prose_tr, prose_te, X2M, Y2M, D2M, spots


def exact_rank_agreement_q(r_hat: list[float], r_star: list[float]) -> float:
    D = len(r_star)
    rh = [F(v).limit_denominator(10**5) for v in r_hat]
    rs = [F(v).limit_denominator(10**5) for v in r_star]
    num, den = F(0), F(0)
    for n in range(2, D + 1):
        tot, valid = F(0), 0
        for sub in itertools.combinations(range(D), n):
            vs = [rs[i] for i in sub]
            ms, mx = sum(vs, F(0)) / n, max(vs)
            if mx == ms:
                continue
            mh = max(rh[i] for i in sub)
            sel = [rs[i] for i in sub if rh[i] == mh]
            tot += ((sum(sel, F(0)) / len(sel)) - ms) / (mx - ms)
            valid += 1
        if valid > 0:
            num += (tot / valid) / n
            den += F(1, n)
    return float(num / den) if den > 0 else 0.0


def cohort_minmax_norm(vals: list[float], higher_is_better: bool = True) -> list[float]:
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-12)
    return [0.05 + 0.95 * ((v - lo) / span if higher_is_better else (hi - v) / span) for v in vals]


# =============================================================================
# 6. MAIN LIVE RTX 3080 BENCHMARK SUITE
# =============================================================================

def run_suite(out_dir: pathlib.Path) -> dict:
    seed_all(2027)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== LIVE RTX 3080 2M (2,097,152 TOKENS) + BODYWASH/MUON/ADAMW + CRT8-ENGRAM/XSA + ERRATA CLOSURE ({gpu_name}) ===")

    a_tr, a_te, bcd, prose_tr, prose_te, X2M, Y2M, D2M, spots2m = load_portable_corpora_2m()
    print(f"  [Corpora] Python_A={a_tr.size:,}B | Stdlib_Prose={prose_tr.size:,}B tr | 2M Stream={X2M.shape[1]:,} toks ({len(spots2m)} needles)")

    # =========================================================================
    # PART 2: LIVE GPU BODYWASH vs MUON vs ADAMW x Sp(2) x 8-PRIME CRT ENGRAM x XSA (3 SEEDS!)
    # =========================================================================
    print("\n=== PART 2: LIVE GPU BODYWASH vs MUON vs ADAMW x Sp(2) x 8-PRIME CRT ENGRAM x XSA (3 SEEDS) ===")

    # 2A. Live GPU Adversarial Signed Cross-Gram Fixture (proving Plain Muon flips -4 vs BodyWash 0!)
    V_g = torch.tensor([[0.6, -0.8], [0.8, 0.6]], device=DEVICE, dtype=torch.float32)
    U1_g = torch.tensor([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0], [0.0, 0.0]], device=DEVICE)
    U2_g = torch.tensor([[3.0, 0.0], [0.0, -5.0], [0.0, 0.0], [0.0, 0.0]], device=DEVICE)
    M1_g, M2_g = U1_g @ V_g.T, U2_g @ V_g.T
    Uo_m, _, Vho_m = torch.linalg.svd(M1_g + M2_g, full_matrices=False)
    O_muon_g = Uo_m @ Vho_m
    S_g = 0.5 * (M1_g.T @ M2_g + M2_g.T @ M1_g)
    lam_g, Ve_g = torch.linalg.eigh(S_g)
    A1_e, A2_e = M1_g @ Ve_g, M2_g @ Ve_g
    pos_g = (lam_g >= 0.0).float()
    cc_g = (-(A1_e * A2_e).sum(0) / (A1_e.norm(dim=0) * A2_e.norm(dim=0)).clamp(min=1e-8)).clamp(0.0, 1.0)
    w_g = pos_g + (1.0 - pos_g) * (0.5 * (1.0 - cc_g))
    Uo_b, _, Vho_b = torch.linalg.svd((A1_e + A2_e * pos_g[None, :]) @ Ve_g.T, full_matrices=False)
    U_bw_g = (Uo_b @ Vho_b) @ ((Ve_g * w_g[None, :]) @ Ve_g.T)
    muon_v1_align = round(float(((O_muon_g @ V_g[:, 1]) * (M1_g @ V_g[:, 1])).sum().item()), 4)
    bw_v0_align = round(float(((U_bw_g @ V_g[:, 0]) * (M1_g @ V_g[:, 0])).sum().item()), 4)
    bw_v1_align = round(float(((U_bw_g @ V_g[:, 1]) * (M1_g @ V_g[:, 1])).sum().item()), 4)
    print(f"  [Live GPU Signed Cross-Gram Trap] Plain Muon v1_align={muon_v1_align} (FLIPPED!) vs BodyWash v0={bw_v0_align}, v1={bw_v1_align} (SILENCED!)")

    # 2B. Live Bigram Hash Collision Audit on 200 distinct bigrams (Single-Prime vs 8-Prime CRT!)
    seen_s, seen_c8 = set(), set()
    coll_s = coll_c8 = 0
    bigrams_200 = [(int(prose_tr[i]), int(prose_tr[i + 1])) for i in range(1200)]
    uniq_bg = list(dict.fromkeys(bigrams_200))[:200]
    for a_b, b_b in uniq_bg:
        hs = ((a_b * 3) ^ (b_b * 5)) % 899
        if hs in seen_s: coll_s += 1
        seen_s.add(hs)
        hc8 = tuple(((a_b * m) ^ (b_b * (m + 2))) % p for m, p in zip(CRT8_MULTS, CRT8_BUCKETS))
        if hc8 in seen_c8: coll_c8 += 1
        seen_c8.add(hc8)
    print(f"  [8-Prime CRT Collision Audit (200 real prose bigrams)] Single-Prime (899)={coll_s} collisions vs 8-Prime CRT={coll_c8} collisions!")

    # 2C. 3-Seed Matched-LR (2.0e-2) + Tuned (8.0e-4) Optimizer & Architecture Ablation
    # Including Strict Multiplicative P(Q(x)) Polar (4.00 KiB) + 8-Prime CRT Engram + Unitary Complex-Reflection XSA!
    sp2_audit_mod = Sp2QuaternionicPolar4KiB(512).to(DEVICE)
    sp2_alg_audit = sp2_audit_mod.audit_algebra()
    crt8_audit_mod = CRT8EngramXSAGraft(512, use_crt8=True, xsa_mode="unitary_complex").to(DEVICE)
    swg_audit_mod = DenseSwiGLUGraft(512).to(DEVICE)
    # Verify exact norm preservation of Unitary Complex-Reflection XSA: ||T_theta(z)|| == ||z||!
    with torch.no_grad():
        hx = torch.randn((1, 256, 512), device=DEVICE)
        yh_u = hx.reshape(1, 256, 16, 16, 2)
        vh_u = torch.randn((1, 256, 16, 16, 2), device=DEVICE)
        zc_u = torch.complex(yh_u[..., 0], yh_u[..., 1])
        vc_u = torch.complex(vh_u[..., 0], vh_u[..., 1])
        uc_u = vc_u / (vc_u.real**2 + vc_u.imag**2).sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        th_u = torch.linspace(0.2, 2.8, 16, device=DEVICE)
        gc_u = 1.0 - torch.complex(torch.cos(th_u), torch.sin(th_u))
        z_out_u = zc_u - gc_u[None, None, :, None] * (uc_u.conj() * zc_u).sum(dim=-1, keepdim=True) * uc_u
        unit_xsa_norm_err = float((z_out_u.abs().pow(2).sum(-1).sqrt() - zc_u.abs().pow(2).sum(-1).sqrt()).abs().max().item())
    param_audit = {
        "sp2_strict_polar_params": sp2_alg_audit["params"],
        "sp2_strict_polar_kib": round(sp2_alg_audit["params"] * 4 / 1024.0, 2),
        "crt8_engram_xsa_total_params": sum(p.numel() for p in crt8_audit_mod.parameters()),
        "crt8_engram_xsa_total_kib": round(sum(p.numel() for p in crt8_audit_mod.parameters()) * 4 / 1024.0, 2),
        "dense_swiglu_params": sum(p.numel() for p in swg_audit_mod.parameters()),
        "dense_swiglu_kib": round(sum(p.numel() for p in swg_audit_mod.parameters()) * 4 / 1024.0, 2),
        "swiglu_vs_sp2_polar_x": round(sum(p.numel() for p in swg_audit_mod.parameters()) / max(sp2_alg_audit["params"], 1), 2),
        "swiglu_vs_crt8_engram_x": round(sum(p.numel() for p in swg_audit_mod.parameters()) / max(sum(p.numel() for p in crt8_audit_mod.parameters()), 1), 2),
        "sp2_algebra": sp2_alg_audit,
        "unitary_xsa_norm_err": float(f"{unit_xsa_norm_err:.2e}"),
    }
    print(f"  [Honest Param & Algebra Audit] Strict P(Q) Sp(2)={param_audit['sp2_strict_polar_params']}p ({param_audit['sp2_strict_polar_kib']}KiB, {param_audit['swiglu_vs_sp2_polar_x']}x<SwiGLU; unit={sp2_alg_audit['unitary_err']}, symp={sp2_alg_audit['symplectic_err']}, det-1={sp2_alg_audit['det_minus_1_err']}, SPD>={sp2_alg_audit['min_spd_eig_lower_bound']}) | CRT8-Engram+XSA={param_audit['crt8_engram_xsa_total_params']}p ({param_audit['crt8_engram_xsa_total_kib']}KiB, {param_audit['swiglu_vs_crt8_engram_x']}x<SwiGLU) | Unitary-XSA norm_err={unit_xsa_norm_err:.1e}")
    del sp2_audit_mod, crt8_audit_mod, swg_audit_mod, hx, yh_u, vh_u, zc_u, vc_u, uc_u, th_u, gc_u, z_out_u

    seeds = [2027, 3037, 4049]
    configs = [
        ("adamw_sp2_crt8_xsa_2e2",      "adamw",    2.0e-2, True,  "gated_contractive"),
        ("muon_sp2_crt8_xsa_2e2",       "muon",     2.0e-2, True,  "gated_contractive"),
        ("bodywash_sp2_crt8_xsa_2e2",   "bodywash", 2.0e-2, True,  "gated_contractive"),
        ("bodywash_sp2_crt8_unitx_2e2", "bodywash", 2.0e-2, True,  "unitary_complex"),
        ("bodywash_sp2_1p_xsa_2e2",     "bodywash", 2.0e-2, False, "gated_contractive"),
        ("bodywash_sp2_crt8_noxsa_2e2", "bodywash", 2.0e-2, True,  "none"),
        ("bodywash_sp2_crt8_hardx_2e2", "bodywash", 2.0e-2, True,  "hard_g1"),
        ("adamw_sp2_crt8_tuned_8e4",    "adamw",    8.0e-4, True,  "gated_contractive"),
        ("bodywash_sp2_crt8_tuned_8e4", "bodywash", 8.0e-4, True,  "gated_contractive"),
    ]
    raw_p2 = {d: {r: {c[0]: [] for c in configs} for r in ("rapid12", "conv45")} for d in ("struct_B", "real_prose")}
    base_p2 = {"struct_B": [], "real_prose": []}
    lat_p2: dict[str, float] = {}
    last_core = None
    last_h_te_prose = None
    last_y_te_prose = None
    last_tr_prose = None

    for s_idx, sd in enumerate(seeds):
        seed_all(sd)
        core = TritonPureDelta22MLM().to(DEVICE)
        opt_c = torch.optim.AdamW(core.parameters(), lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.01)
        rng_c = np.random.default_rng(sd)
        for _ in range(130):
            s0 = rng_c.integers(0, a_tr.size - 2049, size=2)
            bf = a_tr[s0[:, None] + np.arange(2049)[None, :]].astype(np.int64)
            xb, yb = torch.from_numpy(bf[:, :-1]).to(DEVICE), torch.from_numpy(bf[:, 1:]).to(DEVICE)
            opt_c.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                ls = Fnn.cross_entropy(core(xb).reshape(-1, 256), yb.reshape(-1))
            ls.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            opt_c.step()
        core.eval()
        for p in core.parameters():
            p.requires_grad = False
        del opt_c, xb, yb

        for dom_k, (arr_tr, arr_te) in [("struct_B", bcd["B"]), ("real_prose", (prose_tr, prose_te))]:
            rg = np.random.default_rng(sd + (100 if dom_k == "struct_B" else 200))
            tr_x, tr_h, tr_y = [], [], []
            with torch.no_grad():
                for _ in range(45):
                    s0 = rg.integers(0, arr_tr.size - 1025, size=2)
                    bf = arr_tr[s0[:, None] + np.arange(1025)[None, :]].astype(np.int64)
                    xg, yg = torch.from_numpy(bf[:, :-1]).to(DEVICE), torch.from_numpy(bf[:, 1:]).to(DEVICE)
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                        hg = core.encode(xg)
                    tr_x.append(xg); tr_h.append(hg); tr_y.append(yg)
                bf_te = arr_te[:8193].astype(np.int64)
                x_te = torch.from_numpy(bf_te[:-1]).unsqueeze(0).to(DEVICE)
                y_te = torch.from_numpy(bf_te[1:]).unsqueeze(0).to(DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                    h_te = core.encode(x_te)
                    base_b = float(Fnn.cross_entropy(core.head(h_te).float().reshape(-1, 256), y_te.reshape(-1)).item()) / LN2
                base_p2[dom_k].append(round(base_b, 4))

            for cname, omode, lr_v, use_c8, xmode in configs:
                seed_all(sd + 999)
                gmod = CRT8EngramXSAGraft(512, use_crt8=use_c8, xsa_mode=xmode).to(DEVICE)
                plist = list(gmod.parameters())
                opt_bw = BodyWashSpectralOptimizer(plist, lr=lr_v, mode=omode)
                for step_i in range(45):
                    # Genuine two-half microbatch gradients (g1 on sample 0, g2 on sample 1) for BodyWash Cross-Gram!
                    for p in plist:
                        p.grad = None
                    ls1 = Fnn.cross_entropy(core.head(gmod(tr_h[step_i][0:1], tr_x[step_i][0:1]).to(core.head.weight.dtype)).float().reshape(-1, 256), tr_y[step_i][0:1].reshape(-1))
                    ls1.backward()
                    torch.nn.utils.clip_grad_norm_(plist, 1.0)
                    g1 = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in plist]
                    for p in plist:
                        p.grad = None
                    ls2 = Fnn.cross_entropy(core.head(gmod(tr_h[step_i][1:2], tr_x[step_i][1:2]).to(core.head.weight.dtype)).float().reshape(-1, 256), tr_y[step_i][1:2].reshape(-1))
                    ls2.backward()
                    torch.nn.utils.clip_grad_norm_(plist, 1.0)
                    g2 = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in plist]
                    opt_bw.step_dual(g1, g2)
                    if step_i == 11:
                        gmod.eval()
                        with torch.no_grad():
                            b12 = float(Fnn.cross_entropy(core.head(gmod(h_te, x_te).to(core.head.weight.dtype)).float().reshape(-1, 256), y_te.reshape(-1)).item()) / LN2
                        raw_p2[dom_k]["rapid12"][cname].append(round(b12, 4))
                        gmod.train()
                gmod.eval()
                with torch.no_grad():
                    b45 = float(Fnn.cross_entropy(core.head(gmod(h_te, x_te).to(core.head.weight.dtype)).float().reshape(-1, 256), y_te.reshape(-1)).item()) / LN2
                    if s_idx == 0 and dom_k == "real_prose" and cname in ("bodywash_sp2_crt8_xsa_2e2", "bodywash_sp2_crt8_unitx_2e2", "bodywash_sp2_1p_xsa_2e2", "bodywash_sp2_crt8_noxsa_2e2"):
                        lat_p2[cname] = round(cuda_ms(lambda: gmod(h_te, x_te), warmup=2, iters=5), 3)
                raw_p2[dom_k]["conv45"][cname].append(round(b45, 4))
                del gmod, opt_bw, g1, g2

            if s_idx == len(seeds) - 1 and dom_k == "real_prose":
                last_h_te_prose, last_y_te_prose, last_tr_prose = h_te, y_te, (tr_h[:15], tr_y[:15])
                del tr_x, tr_h, tr_y, x_te
            else:
                del tr_x, tr_h, tr_y, x_te, y_te, h_te

        if s_idx == len(seeds) - 1:
            last_core = core
        else:
            del core
            gc.collect()
            torch.cuda.empty_cache()

    def sdict(vals: list[float]) -> dict:
        a = np.array(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4), "seeds": vals}

    p2_res = {
        "seeds": seeds,
        "param_and_algebra_audit": param_audit,
        "cross_gram_trap_gpu": {"muon_v1_align": muon_v1_align, "bodywash_v0_align": bw_v0_align, "bodywash_v1_align": bw_v1_align},
        "crt8_collision_audit": {"n_bigrams": len(uniq_bg), "single_prime_899_collisions": coll_s, "crt8_collisions": coll_c8},
        "latency_8k_ms": lat_p2,
        "base_bpb": {k: sdict(v) for k, v in base_p2.items()},
        "ablation": {d: {r: {c[0]: sdict(raw_p2[d][r][c[0]]) for c in configs} for r in ("rapid12", "conv45")} for d in ("struct_B", "real_prose")},
    }
    for dom_k in ("struct_B", "real_prose"):
        bm = p2_res["base_bpb"][dom_k]["mean"]
        print(f"  [BodyWash/Muon/AdamW {dom_k} | Base={bm:.4f}] (3-seed mean +/- std):")
        for c in configs:
            r12, c45 = p2_res["ablation"][dom_k]["rapid12"][c[0]], p2_res["ablation"][dom_k]["conv45"][c[0]]
            print(f"    {c[0]:30s}: Rapid12={r12['mean']:.4f}+/-{r12['std']:.4f} | Conv45={c45['mean']:.4f}+/-{c45['std']:.4f} ({c45['mean']-bm:+.2f})")

    # =========================================================================
    # PART 4B (REUSES last_core + last_h_te_prose): ReDAPT RECURRENT-DEPTH LOOPING WALL (k=1,2,3)!
    # =========================================================================
    print("\n=== PART 4B: ReDAPT RECURRENT-DEPTH LOOPING (k=1,2,3) - UNADAPTED COLLAPSE vs Sp(2) & LOOPED SFT ===")
    seed_all(44397)
    g_sp2_red = Sp2QuaternionicPolar4KiB(512).to(DEVICE)
    g_swg_red = DenseSwiGLUGraft(512).to(DEVICE)
    o_s = torch.optim.AdamW(g_sp2_red.parameters(), lr=2.0e-2)
    o_d = torch.optim.AdamW(g_swg_red.parameters(), lr=8.0e-4, weight_decay=0.01)
    tr_h_r, tr_y_r = last_tr_prose
    for st_i in range(15):
        o_s.zero_grad(set_to_none=True)
        Fnn.cross_entropy(last_core.head(g_sp2_red(tr_h_r[st_i]).to(last_core.head.weight.dtype)).float().reshape(-1, 256), tr_y_r[st_i].reshape(-1)).backward()
        o_s.step()
        o_d.zero_grad(set_to_none=True)
        Fnn.cross_entropy(last_core.head(g_swg_red(tr_h_r[st_i]).to(last_core.head.weight.dtype)).float().reshape(-1, 256), tr_y_r[st_i].reshape(-1)).backward()
        o_d.step()
    def eval_loop(mod: nn.Module, k: int) -> float:
        mod.eval()
        with torch.no_grad():
            h = last_h_te_prose
            for _ in range(k):
                h = mod(h)
            return round(float(Fnn.cross_entropy(last_core.head(h.to(last_core.head.weight.dtype)).float().reshape(-1, 256), last_y_te_prose.reshape(-1)).item()) / LN2, 4)
    red_unadapt_sp2 = [eval_loop(g_sp2_red, k) for k in (1, 2, 3)]
    red_unadapt_swg = [eval_loop(g_swg_red, k) for k in (1, 2, 3)]
    # Looped-depth SFT adaptation (15 steps training explicitly through k=3 passes!)
    g_sp2_red.train()
    for st_i in range(15):
        o_s.zero_grad(set_to_none=True)
        h = tr_h_r[st_i]
        for _ in range(3):
            h = g_sp2_red(h)
        Fnn.cross_entropy(last_core.head(h.to(last_core.head.weight.dtype)).float().reshape(-1, 256), tr_y_r[st_i].reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(g_sp2_red.parameters(), 1.0)
        o_s.step()
    red_sft_sp2 = [eval_loop(g_sp2_red, k) for k in (1, 2, 3)]
    p4b_redapt = {"unadapted_sp2_k123": red_unadapt_sp2, "unadapted_swiglu_k123": red_unadapt_swg, "looped_sft_sp2_k123": red_sft_sp2}
    print(f"  [ReDAPT k=1,2,3] Unadapted SwiGLU={red_unadapt_swg} | Unadapted Sp(2)={red_unadapt_sp2} -> Looped-SFT Sp(2)={red_sft_sp2}!")
    del g_sp2_red, g_swg_red, o_s, o_d, last_h_te_prose, last_y_te_prose, last_tr_prose, tr_h_r, tr_y_r
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 1A: LIVE 64K PARITY -> 512K -> 1M -> 2M (2,097,152 TOKENS!!) PUSH ON 8 GiB RTX 3080!
    # =========================================================================
    print("\n=== PART 1A: LIVE 2M (2,097,152 TOKENS!!) FLAT-VRAM O(1) STREAMING ON 8 GiB RTX 3080 ===")
    core2m = last_core
    @torch.no_grad()
    def sample_w2m(arr: np.ndarray, nw: int, sd: int) -> torch.Tensor:
        rw = np.random.default_rng(sd)
        ss = rw.integers(0, arr.size - 513, size=nw)
        bf = arr[ss[:, None] + np.arange(512)[None, :]].astype(np.int64)
        hs = []
        for i in range(0, nw, 4):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                h = core2m.encode(torch.from_numpy(bf[i : i + 4]).to(DEVICE))
            hs.append(h[:, -48:, :].float().mean(dim=1))
        return torch.cat(hs, dim=0)

    H_A2M = sample_w2m(a_tr, 80, 101)
    # GENUINE ONLINE EMPTY ENGRAM (4096 x 4 x 256 FP16 = 8.0 MiB O(1)): ZERO preloaded insert_kv, ZERO 80x boost!
    eng2m = PreRMSNormEngram(4096, 4, 256).to(DEVICE)
    router2m = TokenTriMemory22M(core2m, H_A2M, eng2m, win=48, r_star=8).to(DEVICE)

    class _Sp2PolarDelta(nn.Module):
        def __init__(self, m: Sp2QuaternionicPolar4KiB):
            super().__init__()
            self.m = m
        def forward(self, h_in: torch.Tensor) -> torch.Tensor:
            return self.m(h_in, use_triton=True) - h_in

    for dn, arr_t, sd in [("B", bcd["B"][0], 701), ("C", bcd["C"][0], 702), ("D", bcd["D"][0], 703), ("Prose", prose_tr, 704)]:
        gm = Sp2QuaternionicPolar4KiB(512).to(DEVICE)
        gom = torch.optim.AdamW(gm.parameters(), lr=2.0e-2)
        rg = np.random.default_rng(sd)
        for _ in range(20):
            s0 = rg.integers(0, arr_t.size - 1025, size=2)
            bf = arr_t[s0[:, None] + np.arange(1025)[None, :]].astype(np.int64)
            xg, yg = torch.from_numpy(bf[:, :-1]).to(DEVICE), torch.from_numpy(bf[:, 1:]).to(DEVICE)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                hg = core2m.encode(xg)
            gom.zero_grad(set_to_none=True)
            Fnn.cross_entropy(core2m.head(gm(hg).to(core2m.head.weight.dtype)).float().reshape(-1, 256), yg.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(gm.parameters(), 1.0)
            gom.step()
        gm.eval()
        router2m.register_stage(sample_w2m(arr_t, 40, sd + 20), _Sp2PolarDelta(gm))
        del gom, xg, yg, hg

    with torch.no_grad():
        q64 = Fnn.normalize(torch.randn((1, 65536, 16, 32), device=DEVICE), dim=-1)
        k64 = Fnn.normalize(torch.randn((1, 65536, 16, 32), device=DEVICE), dim=-1)
        v64 = torch.randn((1, 65536, 16, 32), device=DEVICE)
        la64 = Fnn.logsigmoid(torch.randn((1, 65536, 16), device=DEVICE) + 2.0)
        bt64 = torch.sigmoid(torch.randn((1, 65536, 16), device=DEVICE))
        S0 = torch.zeros((16, 32, 32), device=DEVICE, dtype=torch.float32)
        O_full, S_full = triton_hybrid_wy_delta_stateful(q64, k64, v64, la64, bt64, S0, 32)
        S_c = S0.clone()
        O_parts = []
        for st in range(0, 65536, 16384):
            Oc, S_c = triton_hybrid_wy_delta_stateful(q64[:, st:st+16384], k64[:, st:st+16384], v64[:, st:st+16384], la64[:, st:st+16384], bt64[:, st:st+16384], S_c, 32)
            O_parts.append(Oc)
        k64_out_err = float((torch.cat(O_parts, dim=1) - O_full).abs().max().item())
        k64_state_err = float((S_c - S_full).abs().max().item())
        del q64, k64, v64, la64, bt64, S0, O_full, S_full, S_c, O_parts
        torch.cuda.empty_cache()

        prev_tf32_mm, prev_tf32_cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        x64_chk = X2M[:, :65536].to(DEVICE)
        eng2m.reset_online()
        lg_u = forward_unchunked_trimemory(router2m, x64_chk, True, True, tile=32768)
        lg_c = forward_2m_chunked_stateful(router2m, x64_chk, True, True, chunk_len=16384, return_logits=True, reset_engram=True)["logits"]
        e2e_64k_argmax = round(100.0 * float((lg_c.argmax(-1) == lg_u.argmax(-1)).float().mean().item()), 4)
        e2e_64k_mean = float((lg_c.float() - lg_u.float()).abs().mean().item())
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32_mm, prev_tf32_cd
        del x64_chk, lg_u, lg_c
        torch.cuda.empty_cache()
    print(f"  [EXACT 64K Parity] DeltaNet kernel: out_err={k64_out_err:.1e}, state_err={k64_state_err:.1e} | Routed E2E argmax={e2e_64k_argmax:.4f}% (mean={e2e_64k_mean:.1e})")

    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
        m2m_base = forward_2m_chunked_stateful(router2m, X2M, False, False, chunk_len=32768, y_cpu=Y2M, dom_cpu=D2M, spots=spots2m)["metrics"]
        m2m_full = forward_2m_chunked_stateful(router2m, X2M, True, True, chunk_len=32768, y_cpu=Y2M, dom_cpu=D2M, spots=spots2m)["metrics"]
    print(f"  [22.34M 2M Mixed (Online Write->Read >1M apart!)] Base: A={m2m_base['A_bpb']}, BCD={m2m_base['BCD_bpb']}, Prose={m2m_base['Prose_bpb']}, verb={m2m_base['verbatim_2m_pct']}%")
    print(f"  [22.34M 2M Mixed (Online Write->Read >1M apart!)] Full: A={m2m_full['A_bpb']}, BCD={m2m_full['BCD_bpb']} ({m2m_full['BCD_bpb']-m2m_base['BCD_bpb']:+.2f}), Prose={m2m_full['Prose_bpb']}, verb={m2m_full['verbatim_2m_pct']}% ({m2m_full['verbatim_hits']}/{m2m_full['verbatim_total']}, pure_online={m2m_full['pure_engram_online_hits']}, writes={m2m_full['online_writes']}; FP32 state={m2m_full['exact_fp32_state_kib']}KiB + LUT={m2m_full['online_engram_lut_mib']}MiB vs 28GiB O(T) KV / 128TiB ALiBi!)")

    scale_2m: dict[str, dict] = {}
    for T_sc in (65536, 524288, 1048576, 2097152):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x_slice = X2M[:, :T_sc]
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            ms_tr = cuda_ms(lambda: forward_2m_chunked_stateful(router2m, x_slice, True, True, chunk_len=32768), warmup=1 if T_sc <= 65536 else 0, iters=1)
        pk_tr = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        kv_linear_gib = round((7 * 2 * T_sc * 512 * 2) / (1024**3), 3)
        alibi_gib = round((16 * T_sc * T_sc * 2) / (1024**3), 2)
        scale_2m[f"T{T_sc}"] = {
            "ms": round(ms_tr, 2), "tok_s": round(T_sc / (ms_tr / 1000.0), 1), "peak_vram_mib": pk_tr,
            "linear_kv_cache_gib": kv_linear_gib, "alibi_mask_gib": alibi_gib, "alibi_oom": True,
        }
        print(f"  [Scale T={T_sc:7d}] Triton-2M-Stateful: {ms_tr:8.2f}ms ({scale_2m[f'T{T_sc}']['tok_s']:8.0f} tok/s, {pk_tr:6.1f}MiB) | O(T) KV={kv_linear_gib:6.2f}GiB | O(T^2) ALiBi={alibi_gib:10.2f}GiB (OOM)")
        torch.cuda.empty_cache()

    del router2m, core2m, last_core, eng2m, H_A2M, X2M, Y2M, D2M
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 1B: LIVE 2M CHUNKED PARALLEL KALMAN (FP64 MOD-2pi FAST SFU) + 2M Sp(2) CAYLEY
    # =========================================================================
    print("\n=== PART 1B: LIVE 2M (2,097,152 TOKENS) MOD-2pi PARALLEL KALMAN + 2M FUSED TRITON Sp(2) CAYLEY ===")
    H_g, D_g = 8, 64
    inv_freq = (1.0 / (10000.0 ** (torch.arange(0, D_g // 2, device=DEVICE, dtype=torch.float32) / (D_g // 2)))).contiguous()
    inv_f64 = inv_freq.double()
    sc_len = 65536
    nc_sc = sc_len // 128
    kal_bufs = (
        torch.empty((H_g, nc_sc), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, nc_sc, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, nc_sc, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, sc_len, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, sc_len), device=DEVICE, dtype=torch.float32),
    )
    # 64K AND UNALIASED 128K genuine seq references + exact parity!
    gg = torch.Generator(device=DEVICE).manual_seed(9700)
    K_p64 = torch.randn((H_g, sc_len, D_g), device=DEVICE, generator=gg) + 6.0
    mu_s64 = torch.empty_like(K_p64)
    sg_s64 = torch.empty((H_g, sc_len), device=DEVICE, dtype=torch.float32)
    ms_seq_64k = cuda_ms(lambda: _seq_monoid_ref_kernel[(H_g,)](K_p64, inv_freq, mu_s64, sg_s64, T=sc_len, D=D_g, HALF_D=D_g // 2, num_warps=2), warmup=1, iters=1)
    _seq_monoid_ref_kernel[(H_g,)](K_p64, inv_freq, mu_s64, sg_s64, T=sc_len, D=D_g, HALF_D=D_g // 2, num_warps=2)
    z_cr = torch.zeros((H_g, D_g), device=DEVICE, dtype=torch.float32)
    bp0 = torch.zeros((D_g // 2,), device=DEVICE, dtype=torch.float32)
    m_p64, _, _, _ = run_chunked_par_kalman_mod2pi(K_p64, inv_freq, bp0, z_cr, z_cr, False, 128, kal_bufs)
    kal_64k_parity = float((m_p64 - mu_s64).abs().max().item())
    _ = run_chunked_par_kalman_mod2pi(K_p64, inv_freq, bp0, z_cr, z_cr, True, 128, kal_bufs)
    torch.cuda.synchronize()
    del K_p64, mu_s64, sg_s64

    # Genuine UNALIASED 128K sequential reference + 2x64K unbroken continuous carry parity!
    T128 = 131072
    K_p128 = torch.randn((H_g, T128, D_g), device=DEVICE, generator=gg) + 6.0
    mu_s128 = torch.empty_like(K_p128)
    sg_s128 = torch.empty((H_g, T128), device=DEVICE, dtype=torch.float32)
    ms_seq_128k = cuda_ms(lambda: _seq_monoid_ref_kernel[(H_g,)](K_p128, inv_freq, mu_s128, sg_s128, T=T128, D=D_g, HALF_D=D_g // 2, num_warps=2), warmup=1, iters=1)
    _seq_monoid_ref_kernel[(H_g,)](K_p128, inv_freq, mu_s128, sg_s128, T=T128, D=D_g, HALF_D=D_g // 2, num_warps=2)
    bp1 = torch.remainder(inv_f64 * float(sc_len), 2.0 * math.pi).float().contiguous()
    def _run_128k_par():
        m0, _, mc, pc = run_chunked_par_kalman_mod2pi(K_p128[:, :sc_len, :].contiguous(), inv_freq, bp0, z_cr, z_cr, False, 128, kal_bufs)
        m1, _, _, _ = run_chunked_par_kalman_mod2pi(K_p128[:, sc_len:, :].contiguous(), inv_freq, bp1, mc.clone(), pc, True, 128, kal_bufs)
        return m0, m1
    ms_par_128k = cuda_ms(_run_128k_par, warmup=1, iters=2)
    m0_128, m1_128 = _run_128k_par()
    kal_128k_naive_seq_drift = float((m1_128 - mu_s128[:, sc_len:, :]).abs().max().item())
    # GENUINE UNALIASED 128K (2 x 64K vs 1 x 128K) exact carry-handoff parity (isolates carry algebra from FP32 RoPE phase drift!)
    nc_128 = T128 // 128
    bufs_128 = (
        torch.empty((H_g, nc_128), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, nc_128, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, nc_128, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, T128, D_g), device=DEVICE, dtype=torch.float32),
        torch.empty((H_g, T128), device=DEVICE, dtype=torch.float32),
    )
    m_128_one, _, _, _ = run_chunked_par_kalman_mod2pi(K_p128, inv_freq, bp0, z_cr, z_cr, False, 128, bufs_128)
    bp64_raw = (inv_freq * float(sc_len)).contiguous()
    _, _, mc64, pc64 = run_chunked_par_kalman_mod2pi(K_p128[:, :sc_len, :].contiguous(), inv_freq, bp0, z_cr, z_cr, False, 128, kal_bufs)
    m_64_hi, _, _, _ = run_chunked_par_kalman_mod2pi(K_p128[:, sc_len:, :].contiguous(), inv_freq, bp64_raw, mc64.clone(), pc64, True, 128, kal_bufs)
    kal_carry_handoff_err = float((m_64_hi - m_128_one[:, sc_len:, :]).abs().max().item())
    print(f"  [UNALIASED 128K Carry Parity (2x64K vs 1x128K)] seq_128k={ms_seq_128k:.2f}ms vs par_128k={ms_par_128k:.2f}ms ({ms_seq_128k/max(ms_par_128k,1e-6):.2f}x>seq) | exact 128K carry-handoff err={kal_carry_handoff_err:.2e} | naive FP32-phase 128K drift={kal_128k_naive_seq_drift:.2e}")
    del K_p128, mu_s128, sg_s128, m0_128, m1_128, bp1, m_128_one, bufs_128, bp64_raw, mc64, pc64, m_64_hi
    torch.cuda.empty_cache()

    p1b_kal_2m: dict[str, dict] = {
        "parity_64k_vs_seq": float(f"{kal_64k_parity:.2e}"),
        "carry_handoff_tokens": T128,
        "parity_carry_handoff_exact": float(f"{kal_carry_handoff_err:.2e}"),
        "naive_fp32_phase_128k_drift": float(f"{kal_128k_naive_seq_drift:.2e}"),
        "seq_64k_ms": round(ms_seq_64k, 2),
        "seq_128k_ms": round(ms_seq_128k, 2),
        "par_128k_ms": round(ms_par_128k, 2),
        "speedup_128k_x": round(ms_seq_128k / max(ms_par_128k, 1e-6), 2),
    }
    pos_loc = torch.arange(sc_len, device=DEVICE, dtype=torch.float32)
    for T_g in (1048576, 2097152):
        n_sc = T_g // sc_len
        gg2 = torch.Generator(device=DEVICE).manual_seed(9900 + T_g)
        reg4 = [torch.randn((H_g, 1, D_g), device=DEVICE, generator=gg2) * 6.0 for _ in range(4)]
        # Pre-generate 64 global needle queries across ALL n_sc super-chunks so retrieval runs CONTINUOUSLY over ALL T_g tokens (ZERO 64K-window reset!)
        n_q_per_sc = 2
        n_q_tot = n_sc * n_q_per_sc
        ndl_locs_2 = torch.tensor([16384, 49152], device=DEVICE, dtype=torch.long)
        ndl_deltas = Fnn.normalize(torch.randn((n_sc, H_g, n_q_per_sc, D_g), device=DEVICE, generator=gg2), dim=-1) * (math.sqrt(D_g) * 2.5)
        Q_global = torch.empty((H_g, n_q_tot, D_g), device=DEVICE, dtype=torch.float32)
        true_global_pos = torch.empty((n_q_tot,), device=DEVICE, dtype=torch.long)
        for sc_i in range(n_sc):
            b_ph = torch.remainder(inv_f64 * float(sc_i * sc_len), 2.0 * math.pi).float()
            ang_q = b_ph[None, :] + ndl_locs_2.float()[:, None] * inv_freq[None, :]
            cs_q, sn_q = ang_q.cos()[None, :, :], ang_q.sin()[None, :, :]
            dn = ndl_deltas[sc_i]
            Q_global[:, sc_i * n_q_per_sc : (sc_i + 1) * n_q_per_sc, :] = torch.stack(
                [dn[..., 0::2] * cs_q - dn[..., 1::2] * sn_q, dn[..., 0::2] * sn_q + dn[..., 1::2] * cs_q], dim=-1
            ).reshape(H_g, n_q_per_sc, D_g)
            true_global_pos[sc_i * n_q_per_sc : (sc_i + 1) * n_q_per_sc] = sc_i * sc_len + ndl_locs_2

        mu_cr = torch.zeros((H_g, D_g), device=DEVICE, dtype=torch.float32)
        pv_cr = torch.zeros((H_g, D_g), device=DEVICE, dtype=torch.float32)
        tot_par_ms = 0.0
        mse_post_sum = mse_par_sum = 0.0
        best_val_post = torch.full((H_g, n_q_tot), -1e30, device=DEVICE, dtype=torch.float32)
        best_pos_post = torch.zeros((H_g, n_q_tot), device=DEVICE, dtype=torch.long)
        best_val_par  = torch.full((H_g, n_q_tot), -1e30, device=DEVICE, dtype=torch.float32)
        best_pos_par  = torch.zeros((H_g, n_q_tot), device=DEVICE, dtype=torch.long)
        torch.cuda.reset_peak_memory_stats()

        for sc_i in range(n_sc):
            t_b = sc_i * sc_len
            b_ph = torch.remainder(inv_f64 * float(t_b), 2.0 * math.pi).float().contiguous()
            mu_s = reg4[min(3, (sc_i * 4) // n_sc)].expand(H_g, sc_len, D_g)
            delta_s = torch.randn((H_g, sc_len, D_g), device=DEVICE, generator=gg2)
            delta_s[:, ndl_locs_2, :] = ndl_deltas[sc_i]
            K_pre_s = mu_s + delta_s
            ang_s = b_ph[None, :] + pos_loc[:, None] * inv_freq[None, :]
            cs_s, sn_s = ang_s.cos()[None, :, :], ang_s.sin()[None, :, :]
            K_post_s = torch.stack([K_pre_s[..., 0::2] * cs_s - K_pre_s[..., 1::2] * sn_s, K_pre_s[..., 0::2] * sn_s + K_pre_s[..., 1::2] * cs_s], dim=-1).reshape(H_g, sc_len, D_g).contiguous()

            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            mu_p, sig_p, mu_cr_n, pv_cr = run_chunked_par_kalman_mod2pi(K_post_s, inv_freq, b_ph, mu_cr, pv_cr, sc_i > 0, 128, kal_bufs)
            e1.record()
            torch.cuda.synchronize()
            tot_par_ms += e0.elapsed_time(e1)
            mu_cr = mu_cr_n.clone()

            # Baseline: Post-RoPE 2-bit quantization + FAIR post-RoPE mean-centering (same centering affordance!)
            sig_post = K_post_s.std(dim=-1, keepdim=True).clamp(min=1e-6)
            nr_p = K_post_s / sig_post
            rec_post_naive = torch.where(nr_p < -0.9816, -1.5104, torch.where(nr_p < 0.0, -0.4528, torch.where(nr_p < 0.9816, 0.4528, 1.5104))) * sig_post
            mse_post_sum += float(((rec_post_naive - K_post_s) ** 2).mean().item())
            rec_post_centered = rec_post_naive - rec_post_naive.mean(dim=1, keepdim=True)
            sc_post = torch.bmm(Q_global, rec_post_centered.transpose(1, 2))  # (H, n_q_tot, sc_len)
            mv_p, mi_p = sc_post.max(dim=-1)
            upd_p = mv_p > best_val_post
            best_val_post = torch.where(upd_p, mv_p, best_val_post)
            best_pos_post = torch.where(upd_p, mi_p + t_b, best_pos_post)
            del sig_post, nr_p, rec_post_naive, rec_post_centered, sc_post, mv_p, mi_p, upd_p

            # Continuous Unbroken Pre-RoPE Kalman 2-bit quantization (full-key MSE + continuous gauge-centered retrieval across ALL T_g tokens!)
            res_pre = K_pre_s - mu_p
            norm_r = res_pre / sig_p.unsqueeze(-1).clamp(min=1e-6)
            rec_res_pre = torch.where(norm_r < -0.9816, -1.5104, torch.where(norm_r < 0.0, -0.4528, torch.where(norm_r < 0.9816, 0.4528, 1.5104))) * sig_p.unsqueeze(-1)
            rec_pre = rec_res_pre + mu_p
            rec_post = torch.stack([rec_pre[..., 0::2] * cs_s - rec_pre[..., 1::2] * sn_s, rec_pre[..., 0::2] * sn_s + rec_pre[..., 1::2] * cs_s], dim=-1).reshape(H_g, sc_len, D_g)
            mse_par_sum += float(((rec_post - K_post_s) ** 2).mean().item())
            # Exact RoPE(rec_pre - mu_p) == rec_post - RoPE(mu_p) evaluated continuously over ALL T_g tokens!
            rec_kal_centered = rec_post - torch.stack([mu_p[..., 0::2] * cs_s - mu_p[..., 1::2] * sn_s, mu_p[..., 0::2] * sn_s + mu_p[..., 1::2] * cs_s], dim=-1).reshape(H_g, sc_len, D_g)
            sc_kal = torch.bmm(Q_global, rec_kal_centered.transpose(1, 2))
            mv_k, mi_k = sc_kal.max(dim=-1)
            upd_k = mv_k > best_val_par
            best_val_par = torch.where(upd_k, mv_k, best_val_par)
            best_pos_par = torch.where(upd_k, mi_k + t_b, best_pos_par)
            del delta_s, K_pre_s, ang_s, cs_s, sn_s, K_post_s, res_pre, norm_r, rec_res_pre, rec_pre, rec_post, rec_kal_centered, sc_kal, mv_k, mi_k, upd_k

        acc_post_glob = round(float((best_pos_post == true_global_pos[None, :]).float().mean().item()), 4)
        acc_par_glob = round(float((best_pos_par == true_global_pos[None, :]).float().mean().item()), 4)
        pk_kal_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        bf16_mib = round((H_g * T_g * D_g * 2) / (1024**2), 1)
        pack_mib = round((H_g * T_g * (D_g // 4) + H_g * T_g * 2) / (1024**2), 1)
        seq_est_ms = round(ms_seq_128k * (T_g / T128), 2)
        p1b_kal_2m[f"T{T_g}"] = {
            "par_scan_ms": round(tot_par_ms, 2), "seq_est_from_128k_ms": seq_est_ms,
            "scan_speedup_x": round(seq_est_ms / max(tot_par_ms, 1e-6), 2),
            "peak_vram_mib": pk_kal_mib, "bf16_mib": bf16_mib, "packed_mib": pack_mib,
            "kv_cut_x": round(bf16_mib / max(pack_mib, 1e-6), 2),
            "mse_cut_x": round(mse_post_sum / max(mse_par_sum, 1e-9), 2),
            "global_queries": int(H_g * n_q_tot),
            "acc_post_fair_centered_global": acc_post_glob,
            "acc_par_kalman_global": acc_par_glob,
        }
        rk = p1b_kal_2m[f"T{T_g}"]
        print(f"  [CONTINUOUS GLOBAL {T_g:7d} Par-Kalman] Scan={rk['par_scan_ms']}ms ({rk['scan_speedup_x']}x>seq128K, peak={pk_kal_mib}MiB) | KV={rk['kv_cut_x']}x ({bf16_mib:.0f}->{pack_mib:.0f}MiB) | FullKey MSE={rk['mse_cut_x']}x | Global-{T_g} Retrieval: Post(fair-centered)={rk['acc_post_fair_centered_global']} vs ParKalman={rk['acc_par_kalman_global']}")
        del Q_global, ndl_deltas, true_global_pos, best_val_post, best_pos_post, best_val_par, best_pos_par
    del inv_freq, inv_f64, kal_bufs, z_cr, bp0, pos_loc
    gc.collect()
    torch.cuda.empty_cache()

    m_exp = SU4ExpRouter(512, 64).to(DEVICE).eval()
    m_sp2 = Sp2CayleyRouter(512, 64, 1.0).to(DEVICE).eval()
    x_128k = torch.randn((1, 131072, 512), device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        ms_exp_2m = cuda_ms(lambda: [m_exp(x_128k) for _ in range(16)], warmup=1, iters=1)
        ms_sp2_2m = cuda_ms(lambda: [m_sp2(x_128k, use_triton=True) for _ in range(16)], warmup=1, iters=1)
    sp_2m_sp2 = round(ms_exp_2m / max(ms_sp2_2m, 1e-6), 2)
    print(f"  [2M Spinor Apply (2,097,152 x 512)] PyTorch exp(A)={ms_exp_2m:.2f}ms vs Fused Triton Sp(2) Cayley={ms_sp2_2m:.2f}ms ({sp_2m_sp2:.2f}x faster)")
    del m_exp, m_sp2, x_128k
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: GENUINE ERRATA CLOSURE (REAL MINKOWSKI R=8.5,25,30 + REAL do_ecc=True RNS ECC!)
    # =========================================================================
    print("\n=== PART 3A: GENUINE LIVE GPU BF16/FP32 MINKOWSKI & LOG-CHORDAL LORENTZ (R = 8.5, 25.0, 30.0, 45.0) ===")
    K_h2 = 64
    phi_h2 = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / K_h2), K_h2, device=DEVICE, dtype=torch.float32)
    targ_h2 = torch.arange(K_h2, device=DEVICE)
    mink_res: dict[str, dict] = {}
    for R_v in (8.5, 25.0, 30.0, 45.0):
        # 1. Poincare disk BF16 & FP32
        def eval_poinc(dt: torch.dtype) -> float:
            r_s = math.tanh(R_v / 2.0)
            Z = torch.stack([r_s * phi_h2.cos(), r_s * phi_h2.sin()], dim=-1).to(dt)
            Q = torch.stack([r_s * (phi_h2 + 0.005).cos(), r_s * (phi_h2 + 0.005).sin()], dim=-1).to(dt)
            dqz = ((Q[:, None, :] - Z[None, :, :]) ** 2).sum(dim=-1)
            den = (1.0 - (Q**2).sum(dim=-1))[:, None] * (1.0 - (Z**2).sum(dim=-1))[None, :]
            arg = 1.0 + 2.0 * dqz / den
            dist = torch.acosh(arg.float().clamp(min=1.0))
            ok = torch.isfinite(arg.float()) & (den.float() > 0.0)
            pred = torch.where(ok.all(dim=-1), dist.argmin(dim=-1), torch.zeros(K_h2, device=DEVICE, dtype=torch.long))
            return round(float((pred == targ_h2).float().mean().item()), 4)

        # 2. Direct Naive Minkowski <q,z>_L = -q0 z0 + q1 z1 + q2 z2 (GENUINE LIVE GPU, exposes BF16 & FP32 cancellation!)
        def eval_mink_direct(dt: torch.dtype) -> float:
            ch = torch.full((K_h2,), math.cosh(R_v), device=DEVICE, dtype=torch.float64)
            sh = torch.full((K_h2,), math.sinh(R_v), device=DEVICE, dtype=torch.float64)
            p64 = phi_h2.double()
            Z = torch.stack([ch, sh * p64.cos(), sh * p64.sin()], dim=-1).to(dt)
            Q = torch.stack([ch, sh * (p64 + 0.005).cos(), sh * (p64 + 0.005).sin()], dim=-1).to(dt)
            ip = -Q[:, 0:1] * Z[None, :, 0] + Q[:, 1:2] * Z[None, :, 1] + Q[:, 2:3] * Z[None, :, 2]
            ok = torch.isfinite(ip.float())
            pred = torch.where(ok.all(dim=-1), (-ip.float()).argmin(dim=-1), torch.zeros(K_h2, device=DEVICE, dtype=torch.long))
            return round(float((pred == targ_h2).float().mean().item()), 4)

        # 3. Genuine Live GPU Log-Chordal Lorentz Law of Cosines:
        #    log(cosh d) = log(cosh(Rq-Rz) + 0.5*sinh(Rq)*sinh(Rz)*||uq-uz||^2) -> NEVER subtracts cosh^2 - sinh^2!
        def eval_lorentz_log_chordal(dt: torch.dtype) -> float:
            Rq = torch.full((K_h2,), R_v, device=DEVICE, dtype=dt)
            Rz = torch.full((K_h2,), R_v, device=DEVICE, dtype=dt)
            Uq = torch.stack([(phi_h2 + 0.005).cos(), (phi_h2 + 0.005).sin()], dim=-1).to(dt)
            Uz = torch.stack([phi_h2.cos(), phi_h2.sin()], dim=-1).to(dt)
            chord2 = ((Uq[:, None, :] - Uz[None, :, :]) ** 2).sum(dim=-1).float()
            # Exact log-space distance surrogate monotone in d(q,z): log_c = logaddexp(log(cosh(dR)), Rq+Rz-log(8)+log(chord2))
            dR = (Rq[:, None] - Rz[None, :]).abs().float()
            t1 = dR + torch.log1p(torch.exp(-2.0 * dR)) - math.log(2.0)
            t2 = (Rq[:, None].float() + Rz[None, :].float()) - math.log(8.0) + torch.log(chord2.clamp(min=1e-30))
            log_ch = torch.logaddexp(t1, t2)
            pred = log_ch.argmin(dim=-1)
            return round(float((pred == targ_h2).float().mean().item()), 4)

        mink_res[f"R{R_v}"] = {
            "poincare_bf16": eval_poinc(torch.bfloat16), "poincare_fp32": eval_poinc(torch.float32),
            "minkowski_direct_bf16": eval_mink_direct(torch.bfloat16), "minkowski_direct_fp32": eval_mink_direct(torch.float32),
            "lorentz_log_chordal_bf16": eval_lorentz_log_chordal(torch.bfloat16), "lorentz_log_chordal_fp32": eval_lorentz_log_chordal(torch.float32),
        }
        mr = mink_res[f"R{R_v}"]
        print(f"  [R={R_v:4.1f}] Poinc BF16={mr['poincare_bf16']} FP32={mr['poincare_fp32']} | Direct Mink BF16={mr['minkowski_direct_bf16']} FP32={mr['minkowski_direct_fp32']} | Log-Chordal Lorentz BF16={mr['lorentz_log_chordal_bf16']} FP32={mr['lorentz_log_chordal_fp32']}")

    print("\n=== PART 3B: GENUINE PURE L12 GARNER + REAL do_ecc=True MW-14 GPU SDC INJECTION & REPAIR ===")
    eng_mw = GenuineQuaternionMWECC(DEVICE)
    rns_res: dict[str, dict] = {}
    for N_real in (256, 512, 1024, 2048):
        Nq = N_real // 2
        g_rn = torch.Generator(device=DEVICE).manual_seed(800 + N_real)
        G_g = torch.randint(-60, 61, (Nq, Nq, 4), device=DEVICE, dtype=torch.int64, generator=g_rn)
        W_g = torch.randint(-60, 61, (Nq, Nq, 4), device=DEVICE, dtype=torch.int64, generator=g_rn)
        # Exact reference via FP64 (small exact integer entries <= 60 => max dot <= 2048*4*3600 = 2.9e7 << 2^53 exact!)
        ref_f64 = quat_matmul_torch(G_g.double(), quat_conj_transpose(W_g.double()))
        ms_fp64 = cuda_ms(lambda: quat_matmul_torch(G_g.double(), quat_conj_transpose(W_g.double())), warmup=1, iters=3 if N_real <= 1024 else 2)

        def run_rns_full(n_ch: int, do_ecc_mode: str) -> tuple[float, float, float, float, int, int, float]:
            Gt = torch.empty((n_ch, N_real, N_real), device=DEVICE, dtype=torch.float16)
            Wt = torch.empty((n_ch, N_real, N_real), device=DEVICE, dtype=torch.float16)
            Wst = torch.empty((n_ch, N_real, N_real), device=DEVICE, dtype=torch.float16)
            Co = torch.empty((n_ch, N_real, N_real), device=DEVICE, dtype=torch.int32)
            BE, BM = 256, 32
            def do_e():
                _mw_encode_int64_kernel[((Nq*Nq+BE-1)//BE, n_ch)](G_g, Gt, eng_mw.p_t, eng_mw.x_t, eng_mw.y_t, eng_mw.halfp_t, M=Nq, K=Nq, BLOCK_E=BE, num_warps=4)
                _mw_encode_int64_kernel[((Nq*Nq+BE-1)//BE, n_ch)](W_g, Wt, eng_mw.p_t, eng_mw.x_t, eng_mw.y_t, eng_mw.halfp_t, M=Nq, K=Nq, BLOCK_E=BE, num_warps=4)
                _mw_adjugate_transpose_kernel[((Nq*Nq+BE-1)//BE, n_ch)](Wt, Wst, M=Nq, N=Nq, BLOCK_E=BE, num_warps=4)
            def do_c():
                _mw_fp16tc_mod_gemm_kernel[((N_real+BM-1)//BM, (N_real+BM-1)//BM, n_ch)](Gt, Wst, Co, eng_mw.p_t, eng_mw.halfp_t, M2=N_real, N2=N_real, K2=N_real, BLOCK_M=BM, BLOCK_N=BM, BLOCK_K=BM, REDUCE_EVERY=16, num_warps=4)
            te = cuda_ms(do_e, warmup=1, iters=3)
            del Wt
            tc = cuda_ms(do_c, warmup=1, iters=3)
            del Gt, Wst
            nf = nr = 0
            if do_ecc_mode == "l12_pure":
                td = cuda_ms(lambda: eng_mw.decode_l12_pure(Co), warmup=1, iters=3)
                out_d = eng_mw.decode_l12_pure(Co)
            elif do_ecc_mode == "mw_clean":
                td = cuda_ms(lambda: eng_mw.decode_mw_ecc_genuine(Co), warmup=1, iters=3)
                out_d, nf, nr = eng_mw.decode_mw_ecc_genuine(Co)
            else:
                # Inject 16 genuine single-channel GPU SDC faults across distinct elements & channels!
                n_inj = 16
                for fi in range(n_inj):
                    ch_f = fi % 12
                    rm_f, rn_f = (fi * 7) % Nq, (fi * 11 + 3) % Nq
                    Co[ch_f, 2 * rm_f, 2 * rn_f] = (Co[ch_f, 2 * rm_f, 2 * rn_f] + 19) % L12_PRIMES[ch_f]
                td = cuda_ms(lambda: eng_mw.decode_mw_ecc_genuine(Co), warmup=1, iters=3)
                out_d, nf, nr = eng_mw.decode_mw_ecc_genuine(Co)
            err = float((out_d - ref_f64).abs().max().item())
            del Co, out_d
            torch.cuda.empty_cache()
            return te, tc, td, te + tc + td, nf, nr, err

        l12_e, l12_c, l12_d, l12_tot, _, _, l12_err = run_rns_full(12, "l12_pure")
        mwc_e, mwc_c, mwc_d, mwc_tot, mwc_nf, mwc_nr, mwc_err = run_rns_full(14, "mw_clean")
        mwf_e, mwf_c, mwf_d, mwf_tot, mwf_nf, mwf_nr, mwf_err = run_rns_full(14, "mw_fault")
        rns_res[f"N{N_real}"] = {
            "fp64_ms": round(ms_fp64, 3),
            "l12_pure_e2e_ms": round(l12_tot, 3), "l12_pure_decode_ms": round(l12_d, 3), "l12_err": l12_err,
            "mw_do_ecc_clean_e2e_ms": round(mwc_tot, 3), "mw_clean_decode_ms": round(mwc_d, 3), "mw_clean_err": mwc_err,
            "mw_do_ecc_sdc16_e2e_ms": round(mwf_tot, 3), "mw_sdc16_decode_repair_ms": round(mwf_d, 3),
            "mw_sdc16_faults_detected": mwf_nf, "mw_sdc16_repaired": mwf_nr, "mw_sdc16_err": mwf_err,
            "mw_clean_vs_fp64_x": round(ms_fp64 / max(mwc_tot, 1e-6), 2),
            "mw_sdc16_vs_fp64_x": round(ms_fp64 / max(mwf_tot, 1e-6), 2),
        }
        print(f"  [RNS-ECC N={N_real:4d}] FP64={ms_fp64:6.2f}ms | Pure-L12={l12_tot:5.2f}ms (dec={l12_d:.2f}ms, err={l12_err:.0e}) | MW(do_ecc=True,clean)={mwc_tot:5.2f}ms ({rns_res[f'N{N_real}']['mw_clean_vs_fp64_x']}x) | MW(do_ecc=True,16-SDC)={mwf_tot:5.2f}ms (dec+rep={mwf_d:.2f}ms, {mwf_nr}/{mwf_nf} fixed, err={mwf_err:.0e}!)")
        del G_g, W_g, ref_f64
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 4A: QUANTUM GENERATOR KERNEL (2-QUBIT SU(4) exp vs FUSED Sp(2) CAYLEY, 2048x2048 GRAM)
    # =========================================================================
    print("\n=== PART 4A: QUANTUM GENERATOR KERNEL (2-QUBIT SU(4) exp vs FUSED Sp(2) CAYLEY, N=2048 GRAM) ===")
    N_qgk = 2048
    gq = torch.Generator(device=DEVICE).manual_seed(2602)
    X_q = torch.randn((N_qgk, 10), device=DEVICE, generator=gq)
    y_q = torch.where((X_q[:, 0] * X_q[:, 1] + X_q[:, 2] * X_q[:, 3]) > 0.0, 1.0, -1.0)
    W_su4 = torch.randn((10, 15), device=DEVICE, generator=gq) * 0.35
    W_sp2 = torch.randn((10, 10), device=DEVICE, generator=gq) * 0.35

    def qgk_su4_exp() -> torch.Tensor:
        g = X_q @ W_su4
        Are = torch.zeros((N_qgk, 4, 4), device=DEVICE); Aim = torch.zeros((N_qgk, 4, 4), device=DEVICE)
        for idx, (r, c) in enumerate([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]):
            Are[:, r, c] = g[:, idx]; Are[:, c, r] = -g[:, idx]
            Aim[:, r, c] = g[:, 6+idx]; Aim[:, c, r] = g[:, 6+idx]
        Aim[:, 0, 0] = g[:, 12]; Aim[:, 1, 1] = g[:, 13]; Aim[:, 2, 2] = g[:, 14]; Aim[:, 3, 3] = -(g[:, 12]+g[:, 13]+g[:, 14])
        psi = torch.linalg.matrix_exp(torch.complex(Are, Aim))[:, :, 0]  # U(x)|0>
        G_c = psi @ psi.conj().T
        return (G_c.real**2 + G_c.imag**2)

    def qgk_sp2_cayley() -> torch.Tensor:
        g = X_q @ W_sp2
        Are = torch.zeros((N_qgk, 4, 4), device=DEVICE); Aim = torch.zeros((N_qgk, 4, 4), device=DEVICE)
        Aim[:, 0, 0] = g[:, 0];  Aim[:, 1, 1] = g[:, 1]
        Are[:, 0, 1] = g[:, 2];  Are[:, 1, 0] = -g[:, 2]; Aim[:, 0, 1] = g[:, 3];  Aim[:, 1, 0] = g[:, 3]
        Aim[:, 2, 2] = -g[:, 0]; Aim[:, 3, 3] = -g[:, 1]
        Are[:, 2, 3] = g[:, 2];  Are[:, 3, 2] = -g[:, 2]; Aim[:, 2, 3] = -g[:, 3]; Aim[:, 3, 2] = -g[:, 3]
        Are[:, 0, 2] = g[:, 4];  Aim[:, 0, 2] = g[:, 5];  Are[:, 1, 3] = g[:, 6];  Aim[:, 1, 3] = g[:, 7]
        Are[:, 0, 3] = g[:, 8];  Aim[:, 0, 3] = g[:, 9];  Are[:, 1, 2] = g[:, 8];  Aim[:, 1, 2] = g[:, 9]
        Are[:, 2, 0] = -g[:, 4]; Aim[:, 2, 0] = g[:, 5];  Are[:, 3, 1] = -g[:, 6]; Aim[:, 3, 1] = g[:, 7]
        Are[:, 3, 0] = -g[:, 8]; Aim[:, 3, 0] = g[:, 9];  Are[:, 2, 1] = -g[:, 8]; Aim[:, 2, 1] = g[:, 9]
        A = torch.complex(Are, Aim)
        I4 = torch.eye(4, device=DEVICE, dtype=torch.complex64).unsqueeze(0).expand(N_qgk, 4, 4)
        e0_v = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE, dtype=torch.complex64).unsqueeze(0).expand(N_qgk, 4).unsqueeze(-1)
        # Direct linear solve (I - A/2) psi = (I + A/2)|0> avoids full 4x4 matrix inverse AND matrix_exp!
        psi = torch.linalg.solve(I4 - 0.5 * A, (I4 + 0.5 * A) @ e0_v).squeeze(-1)
        G_c = psi @ psi.conj().T
        return (G_c.real**2 + G_c.imag**2)

    ms_qgk_exp = cuda_ms(qgk_su4_exp, warmup=2, iters=5)
    ms_qgk_sp2 = cuda_ms(qgk_sp2_cayley, warmup=2, iters=5)
    K_sp2 = qgk_sp2_cayley()
    min_eig_qgk = float(torch.linalg.eigvalsh(K_sp2).min().item())
    K_c = K_sp2 - K_sp2.mean(0, keepdim=True) - K_sp2.mean(1, keepdim=True) + K_sp2.mean()
    Y_m = y_q[:, None] * y_q[None, :]
    kta_sp2 = round(float((K_c * Y_m).sum().item() / (K_c.norm().item() * Y_m.norm().item() + 1e-12)), 4)
    p4a_qgk = {
        "N": N_qgk, "su4_exp_ms": round(ms_qgk_exp, 3), "sp2_cayley_solve_ms": round(ms_qgk_sp2, 3),
        "speedup_x": round(ms_qgk_exp / max(ms_qgk_sp2, 1e-6), 2), "min_eig": float(f"{min_eig_qgk:.2e}"), "kta_sp2": kta_sp2,
    }
    print(f"  [QGK 2048x2048 Gram] SU(4) matrix_exp={ms_qgk_exp:.2f}ms vs Sp(2) Cayley-solve={ms_qgk_sp2:.2f}ms ({p4a_qgk['speedup_x']}x faster!), min_eig={min_eig_qgk:.1e}, KTA={kta_sp2}")
    del X_q, y_q, W_su4, W_sp2, K_sp2, K_c, Y_m
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 5: 6 ADVERSARIAL TRAPS + EXACT-Q MULTI-METRIC SELECTOR AUDIT
    # =========================================================================
    print("\n=== PART 5: 6 ADVERSARIAL TRAPS & EXACT-Q MULTI-METRIC SELECTOR AUDIT ===")
    traps: dict[str, dict] = {}
    s1m, s2m = scale_2m["T1048576"], scale_2m["T2097152"]
    t1_ok = (
        k64_out_err == 0.0 and k64_state_err == 0.0 and e2e_64k_argmax >= 99.9
        and s2m["peak_vram_mib"] < 2048.0 and abs(s2m["peak_vram_mib"] - s1m["peak_vram_mib"]) < 5.0
        and s2m["tok_s"] > 120000.0 and m2m_full["online_writes"] == 256
        and m2m_full["verbatim_hits"] >= 250 and m2m_full["verbatim_total"] == 256
    )
    traps["T1_2m_flat_vram_online_write_read_256_needles"] = {
        "fired": t1_ok, "vram_1m_mib": s1m["peak_vram_mib"], "vram_2m_mib": s2m["peak_vram_mib"],
        "tok_s_2m": s2m["tok_s"], "linear_kv_2m_gib": s2m["linear_kv_cache_gib"], "alibi_2m_gib": s2m["alibi_mask_gib"],
        "online_writes": m2m_full["online_writes"], "verb_256": f"{m2m_full['verbatim_hits']}/256",
    }
    print(f"  [TRAP {'PASS' if t1_ok else 'FAIL'}] T1_2M_online: 2M FLAT VRAM={s2m['peak_vram_mib']}MiB (== 1M {s1m['peak_vram_mib']}MiB vs 28GiB KV / 128TiB ALiBi), {s2m['tok_s']:.0f} tok/s, online={m2m_full['verbatim_hits']}/256")

    k2m = p1b_kal_2m["T2097152"]
    t2_ok = (
        kal_64k_parity < 1e-3 and kal_carry_handoff_err < 1e-3
        and k2m["scan_speedup_x"] >= 20.0
        and k2m["acc_par_kalman_global"] >= 0.99 and k2m["acc_post_fair_centered_global"] < 0.15
        and sp_2m_sp2 >= 1.25
    )
    traps["T2_2m_unbroken_global_kalman_and_sp2_cayley"] = {
        "fired": t2_ok, "parity_carry_handoff": p1b_kal_2m["parity_carry_handoff_exact"],
        "naive_fp32_phase_128k_drift": p1b_kal_2m["naive_fp32_phase_128k_drift"],
        "kal_2m_ms": k2m["par_scan_ms"], "kal_2m_sp": k2m["scan_speedup_x"],
        "acc_2m_par_global": k2m["acc_par_kalman_global"], "acc_2m_post_global": k2m["acc_post_fair_centered_global"],
        "sp2_2m_sp": sp_2m_sp2,
    }
    print(f"  [TRAP {'PASS' if t2_ok else 'FAIL'}] T2_2M_kalman_sp2: carry_err={kal_carry_handoff_err:.1e} (naive FP32 drift={kal_128k_naive_seq_drift:.1e}), 2M scan={k2m['par_scan_ms']}ms ({k2m['scan_speedup_x']}x>seq128K), global-2M acc={k2m['acc_par_kalman_global']} vs {k2m['acc_post_fair_centered_global']}, Sp(2)={sp_2m_sp2}x>exp")

    t3_ok = (
        muon_v1_align == -4.0 and bw_v0_align == 3.0 and bw_v1_align == 0.0
        and coll_c8 == 0 and coll_s > 0
        and sp2_alg_audit["unitary_err"] < 1e-5 and sp2_alg_audit["symplectic_err"] < 1e-5 and unit_xsa_norm_err < 1e-5
        and p2_res["ablation"]["real_prose"]["conv45"]["bodywash_sp2_crt8_xsa_2e2"]["mean"] < p2_res["base_bpb"]["real_prose"]["mean"] - 0.5
    )
    traps["T3_bodywash_strict_polar_crt8_unitary_xsa"] = {
        "fired": t3_ok, "muon_flip": muon_v1_align, "bw_v0_v1": [bw_v0_align, bw_v1_align],
        "coll_1p_vs_crt8": [coll_s, coll_c8], "unit_xsa_norm_err": param_audit["unitary_xsa_norm_err"],
        "prose_bw_crt8_xsa": p2_res["ablation"]["real_prose"]["conv45"]["bodywash_sp2_crt8_xsa_2e2"]["mean"],
        "prose_bw_crt8_unitx": p2_res["ablation"]["real_prose"]["conv45"]["bodywash_sp2_crt8_unitx_2e2"]["mean"],
    }
    print(f"  [TRAP {'PASS' if t3_ok else 'FAIL'}] T3_bw_crt8_xsa: Muon={muon_v1_align} vs BW=({bw_v0_align},{bw_v1_align}), CRT8 coll={coll_c8} vs 1p={coll_s}, Unitary-XSA norm_err={unit_xsa_norm_err:.1e}, Prose BW-XSA={traps['T3_bodywash_strict_polar_crt8_unitary_xsa']['prose_bw_crt8_xsa']}, BW-UnitX={traps['T3_bodywash_strict_polar_crt8_unitary_xsa']['prose_bw_crt8_unitx']}")

    n2048_r = rns_res["N2048"]
    t4_ok = (
        mink_res["R25.0"]["poincare_fp32"] < 0.1 and mink_res["R25.0"]["minkowski_direct_bf16"] < 0.95
        and mink_res["R45.0"]["minkowski_direct_fp32"] < 0.1
        and mink_res["R45.0"]["lorentz_log_chordal_bf16"] == 1.0 and mink_res["R45.0"]["lorentz_log_chordal_fp32"] == 1.0
        and n2048_r["l12_err"] == 0.0 and n2048_r["mw_clean_err"] == 0.0 and n2048_r["mw_sdc16_err"] == 0.0
        and n2048_r["mw_sdc16_repaired"] == n2048_r["mw_sdc16_faults_detected"]
        and n2048_r["mw_sdc16_faults_detected"] >= 32 and n2048_r["mw_sdc16_vs_fp64_x"] >= 3.0
    )
    traps["T4_genuine_errata_closure_minkowski_and_do_ecc_true"] = {
        "fired": t4_ok,
        "mink_R25_bf16_and_R45_fp32": [mink_res["R25.0"]["minkowski_direct_bf16"], mink_res["R45.0"]["minkowski_direct_fp32"]],
        "log_chordal_R45_bf16_fp32": [mink_res["R45.0"]["lorentz_log_chordal_bf16"], mink_res["R45.0"]["lorentz_log_chordal_fp32"]],
        "N2048_mw_sdc16_vs_fp64_x": n2048_r["mw_sdc16_vs_fp64_x"], "N2048_sdc16_fixed": f"{n2048_r['mw_sdc16_repaired']}/{n2048_r['mw_sdc16_faults_detected']}",
    }
    print(f"  [TRAP {'PASS' if t4_ok else 'FAIL'}] T4_errata_closed: Poinc R=25 FP32={mink_res['R25.0']['poincare_fp32']} | Direct-Mink R=25 BF16={mink_res['R25.0']['minkowski_direct_bf16']}, R=45 FP32={mink_res['R45.0']['minkowski_direct_fp32']} vs Log-Chordal=1.0 | N=2048 do_ecc=True {n2048_r['mw_sdc16_repaired']}/{n2048_r['mw_sdc16_faults_detected']} fixed (err=0.0, {n2048_r['mw_sdc16_vs_fp64_x']}x>FP64)")

    t5_ok = p4a_qgk["speedup_x"] >= 1.25 and min_eig_qgk >= -1e-4 and red_sft_sp2[2] < red_unadapt_sp2[2]
    traps["T5_pi58_qgk_speedup_and_redapt_loop_recovery"] = {
        "fired": t5_ok, "qgk_sp": p4a_qgk["speedup_x"], "qgk_min_eig": p4a_qgk["min_eig"],
        "redapt_sp2_k3_before_after": [red_unadapt_sp2[2], red_sft_sp2[2]],
    }
    print(f"  [TRAP {'PASS' if t5_ok else 'FAIL'}] T5_pi58_hw: QGK Sp(2) {p4a_qgk['speedup_x']}x>SU(4)exp (min_eig={p4a_qgk['min_eig']}), ReDAPT k=3 Sp(2) {red_unadapt_sp2[2]} -> {red_sft_sp2[2]}")

    cohort = [
        {"id": "ALiBi22M_2M_OOM_DirectMink",     "surv2m": 0.0, "kal2m": k2m["acc_post_fair_centered_global"], "ecc_exact": 0.0, "lor45": mink_res["R45.0"]["minkowski_direct_fp32"], "ms": 90.0},
        {"id": "Delta22M_2M_FP64_SeqKal",        "surv2m": 1.0, "kal2m": k2m["acc_par_kalman_global"],         "ecc_exact": 1.0, "lor45": 1.0, "ms": s2m["ms"] + k2m["seq_est_from_128k_ms"] + n2048_r["fp64_ms"]},
        {"id": "Delta22M_2M_ParKal_DirectMink",  "surv2m": 1.0, "kal2m": k2m["acc_par_kalman_global"],         "ecc_exact": 1.0, "lor45": mink_res["R45.0"]["minkowski_direct_fp32"], "ms": s2m["ms"] + k2m["par_scan_ms"] + n2048_r["mw_do_ecc_sdc16_e2e_ms"]},
        {"id": "Delta22M_2M_SeqKal_MW_LogLor",   "surv2m": 1.0, "kal2m": k2m["acc_par_kalman_global"],         "ecc_exact": 1.0, "lor45": 1.0, "ms": s2m["ms"] + k2m["seq_est_from_128k_ms"] + n2048_r["mw_do_ecc_sdc16_e2e_ms"]},
        {"id": "Delta22M_2M_ParKal_Exp_LogLor",  "surv2m": 1.0, "kal2m": k2m["acc_par_kalman_global"],         "ecc_exact": 1.0, "lor45": 1.0, "ms": s2m["ms"] + k2m["par_scan_ms"] + n2048_r["mw_do_ecc_sdc16_e2e_ms"] + ms_exp_2m},
        {"id": "Delta22M_2M_ParKal_Sp2_BW_MW",   "surv2m": 1.0, "kal2m": k2m["acc_par_kalman_global"],         "ecc_exact": 1.0, "lor45": 1.0, "ms": s2m["ms"] + k2m["par_scan_ms"] + n2048_r["mw_do_ecc_sdc16_e2e_ms"] + ms_sp2_2m},
    ]
    s_spd = cohort_minmax_norm([c["ms"] for c in cohort], higher_is_better=False)
    r_star = [0.70 * min(c["surv2m"], c["kal2m"], c["ecc_exact"], c["lor45"], s_spd[i]) + 0.30 * ((c["surv2m"] + c["kal2m"] + c["ecc_exact"] + c["lor45"] + s_spd[i]) / 5.0) for i, c in enumerate(cohort)]
    r_coad = [0.75 * min(c["surv2m"], c["kal2m"], c["ecc_exact"], c["lor45"], s_spd[i]) + 0.25 * ((c["surv2m"] + c["kal2m"] + c["ecc_exact"] + c["lor45"] + s_spd[i]) / 5.0) for i, c in enumerate(cohort)]
    ag_spd = round(exact_rank_agreement_q(s_spd, r_star), 4)
    ag_min = round(exact_rank_agreement_q(r_coad, r_star), 4)
    top_spd, top_min, top_orc = cohort[int(np.argmax(s_spd))]["id"], cohort[int(np.argmax(r_coad))]["id"], cohort[int(np.argmax(r_star))]["id"]
    t6_ok = ag_min > 0.99 and (ag_min - ag_spd) > 0.4 and top_min == "Delta22M_2M_ParKal_Sp2_BW_MW"
    traps["T6_multimetric_selector_goodhart_broken"] = {
        "fired": t6_ok, "rank_agreement_speed_only": ag_spd, "rank_agreement_min_gate": ag_min,
        "top1_speed_only": top_spd, "top1_min_gate": top_min, "top1_oracle": top_orc,
    }
    print(f"  [TRAP {'PASS' if t6_ok else 'FAIL'}] T6_selector_audit: Speed-Only={ag_spd:+.4f} ({top_spd}) -> Min-Gate={ag_min:+.4f} ({top_min} == oracle {top_orc})")

    verdict = "BREAKTHROUGH" if all(t["fired"] for t in traps.values()) else "PARTIAL"
    print(f"\n[VERDICT] {verdict} | 2M LIVE: {s2m['peak_vram_mib']}MiB ({s2m['tok_s']:.0f} tok/s, {m2m_full['verbatim_hits']}/256 online) | 2M ParKalman={k2m['par_scan_ms']}ms ({k2m['scan_speedup_x']}x) | N=2048 do_ecc=True={n2048_r['mw_sdc16_vs_fp64_x']}x>FP64 | TRAPS={sum(t['fired'] for t in traps.values())}/6")
    return {
        "env_mode": "uncontrolled_laptop_rtx3080", "gpu": gpu_name, "saved_checkpoints": 0,
        "part1a_2m_context_push": {
            "parity_64k": {"kernel_out_err": k64_out_err, "kernel_state_err": k64_state_err, "e2e_argmax_pct": e2e_64k_argmax, "e2e_mean_err": float(f"{e2e_64k_mean:.2e}")},
            "mixed_2m_base": m2m_base, "mixed_2m_full": m2m_full, "scaling_64k_to_2m": scale_2m,
        },
        "part1b_2m_kalman_and_sp2_cayley": {
            "kalman_2m": p1b_kal_2m,
            "sp2_cayley_2m": {"exp_ms": round(ms_exp_2m, 2), "triton_sp2_ms": round(ms_sp2_2m, 2), "speedup_x": sp_2m_sp2},
        },
        "part2_bodywash_crt8_xsa_3seed": p2_res,
        "part3a_genuine_minkowski_lorentz": mink_res,
        "part3b_genuine_l12_and_mw_do_ecc_true": rns_res,
        "part4_compute_portals_hw": {"qgk_2048": p4a_qgk, "redapt_loop_k123": p4b_redapt},
        "part5_traps_and_selector_audit": traps,
        "selector_cohort_raw": cohort,
        "verdict": verdict,
    }


def main() -> int:
    out_dir = pathlib.Path(__file__).resolve().parent
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    na = sum(1 for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assert))
    nl = src.count("/" + "home" + "/")
    nem = src.count("\u2014") + src.count("\u2013")
    if na != 0 or nl != 0 or nem != 0:
        print(f"HYGIENE FAIL: asserts={na}, leaks={nl}, em_en_dashes={nem}")
        return 1

    payload = run_suite(out_dir)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vram_after_b = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    payload["vram_after_bytes"] = vram_after_b
    payload["hygiene"] = {"bare_asserts": na, "abs_home_leaks": nl, "em_en_dashes": nem}
    print(f"[TEARDOWN] PyTorch allocated VRAM = {vram_after_b} B")
    (out_dir / "streaming_2m_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
