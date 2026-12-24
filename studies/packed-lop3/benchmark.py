#!/usr/bin/env python3
"""Train three Boolean classifiers, compile the exported gates and time CUDA inference."""
from __future__ import annotations

import argparse
import ctypes
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VerificationError(RuntimeError):
    """Fail-closed verification exception (replaces bare assert)."""


def check(ok: bool, label: str) -> None:
    if not ok:
        raise VerificationError(label)


NVCC_BIN = shutil.which("nvcc") or "/opt/cuda/bin/nvcc"
CUOBJDUMP_BIN = shutil.which("cuobjdump") or "/opt/cuda/bin/cuobjdump"

# Official Zalando Fashion-MNIST IDX gzip mirrors + pinned SHA-256 digests
FASHION_URLS = {
    "train-images-idx3-ubyte.gz": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    ),
    "train-labels-idx1-ubyte.gz": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    ),
    "t10k-images-idx3-ubyte.gz": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    ),
}


# ============================================================================
# Section 1: Exact WHT_3 Matrix, ANF Degree Census & Even-A16 Projection
# ============================================================================

def build_h8_matrix() -> np.ndarray:
    """Exact 8x8 Walsh-Hadamard matrix H_8 = H_2^{otimes 3}, H_8^2 = 8 I_8."""
    h = np.empty((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            h[r, c] = -1.0 if ((r & c).bit_count() & 1) else 1.0
    return h


def build_walsh_orders() -> np.ndarray:
    """Walsh order r = popcount(k) in {0, 1, 2, 3} for k = 0..7."""
    return np.array([k.bit_count() for k in range(8)], dtype=np.int64)


def anf_degree_table() -> np.ndarray:
    """Precomputed exact ANF degree (0..3) for all 256 3-input truth tables."""
    degs = np.zeros(256, dtype=np.int64)
    for t in range(256):
        a = [(t >> m) & 1 for m in range(8)]
        s = 1
        while s < 8:
            for i in range(8):
                if i & s:
                    a[i] ^= a[i - s]
            s *= 2
        degs[t] = max((k.bit_count() for k, v in enumerate(a) if v), default=0)
    return degs


ANF_DEGREES = anf_degree_table()
H8_NP = build_h8_matrix()
WALSH_ORDERS_NP = build_walsh_orders()


def analyze_imm8_spectrum(imm8: np.ndarray) -> Dict[str, object]:
    """Exact ANF degree census and Walsh-order Parseval energy breakdown."""
    flat = imm8.reshape(-1).astype(np.int64)
    degs = ANF_DEGREES[flat]
    deg_hist = [int((degs == d).sum()) for d in range(4)]
    # Exact integer Walsh spectra W = H_8 s where s_m = 1 - 2*bit(t, m)
    bits = ((flat[:, None] >> np.arange(8)[None, :]) & 1).astype(np.float64)
    spins = 1.0 - 2.0 * bits
    w = spins @ H8_NP.astype(np.float64).T  # [G, 8]
    parseval = (w * w).sum(axis=1)
    check(bool(np.allclose(parseval, 64.0, atol=1e-9)), "parseval_64_on_exported_gates")
    e_by_order = [
        float(((w[:, WALSH_ORDERS_NP == r] ** 2).sum(axis=1)).mean())
        for r in range(4)
    ]
    odd_frac = float((degs == 3).mean())
    return {
        "total_gates": int(flat.size),
        "anf_deg_0_1_2_3": deg_hist,
        "odd_cubic_frac": round(odd_frac, 5),
        "even_a16_frac": round(1.0 - odd_frac, 5),
        "mean_parseval_by_walsh_order_0_1_2_3": [round(v, 4) for v in e_by_order],
        "mean_parseval_total": round(sum(e_by_order), 4),
    }


def project_even_a16_ste(theta: torch.Tensor, p_soft: torch.Tensor) -> torch.Tensor:
    """Exact minimum-margin projection onto the 128-vertex Even-A16 (deg_ANF <= 2)
    demihypercube {b in {0,1}^8 : popcount(b) even}, with STE gradient passthrough.
    """
    with torch.no_grad():
        b_hard = (theta > 0.0).to(torch.int64)
        odd_mask = (b_hard.sum(dim=-1) & 1).to(torch.bool)
        if bool(odd_mask.any()):
            min_idx = theta.abs().argmin(dim=-1)
            flip = F.one_hot(min_idx, num_classes=8).to(torch.int64)
            b_hard = torch.where(odd_mask.unsqueeze(-1), b_hard ^ flip, b_hard)
        t_hard = b_hard.to(p_soft.dtype)
    return t_hard + (p_soft - p_soft.detach())


def export_imm8_from_theta(theta: torch.Tensor, enforce_even_a16: bool = False) -> np.ndarray:
    """Export exact 8-bit PTX lop3.b32 truth-table immediates from corner logits."""
    th = theta.detach().cpu()
    b = (th > 0.0).to(torch.int64)
    if enforce_even_a16:
        odd = (b.sum(dim=-1) & 1).to(torch.bool)
        if bool(odd.any()):
            m_idx = th.abs().argmin(dim=-1)
            flip = F.one_hot(m_idx, num_classes=8).to(torch.int64)
            b = torch.where(odd.unsqueeze(-1), b ^ flip, b)
        check(int((b.sum(dim=-1) & 1).sum().item()) == 0, "even_a16_export_parity_zero")
    b_np = b.numpy().astype(np.uint8)
    imm8 = np.zeros(b_np.shape[:-1], dtype=np.uint8)
    for m in range(8):
        imm8 |= (b_np[..., m] << m).astype(np.uint8)
    if enforce_even_a16:
        check(bool(np.all(ANF_DEGREES[imm8.reshape(-1)] <= 2)), "even_a16_anf_deg_le_2")
    return imm8


# ============================================================================
# Section 2: Unified Multi-Branch LOP3 Network (Raw TT vs WHT_3 vs Even-A16)
# ============================================================================

def encode_thermometer_u8(img_u8: torch.Tensor, thresh_u8: Sequence[int]) -> torch.Tensor:
    """Encode uint8 images [N, 784] with strict byte thresholds -> float32 [N, 784*T]."""
    x_flat = img_u8.reshape(img_u8.shape[0], -1)
    return torch.cat([(x_flat > int(t)).to(torch.float32) for t in thresh_u8], dim=1)


def _make_balanced_wires(
    in_dim: int, out_dim: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = np.concatenate([rng.permutation(in_dim) for _ in range((out_dim + in_dim - 1) // in_dim)])
    wa = perm[:out_dim].astype(np.int64)
    wb = np.empty(out_dim, dtype=np.int64)
    wc = np.empty(out_dim, dtype=np.int64)
    for g in range(out_dim):
        a_i = int(wa[g])
        b_i = int(rng.integers(0, in_dim - 1))
        if b_i >= a_i:
            b_i += 1
        c_i = int(rng.integers(0, in_dim - 2))
        lo, hi = (a_i, b_i) if a_i < b_i else (b_i, a_i)
        if c_i >= lo:
            c_i += 1
        if c_i >= hi:
            c_i += 1
        wb[g], wc[g] = b_i, c_i
    return wa, wb, wc


def _make_cross_channel_l0_wires(
    active_ids: np.ndarray,
    out_dim: int,
    n_pix: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-channel incidence rule (Thermometer-Affine Theorem):
    Forbid wiring 3 thresholds of the SAME pixel into one Layer-0 gate, because
    single-pixel thermometer triples collapse to the 16-gate affine subspace!
    """
    wa = np.empty(out_dim, dtype=np.int64)
    wb = np.empty(out_dim, dtype=np.int64)
    wc = np.empty(out_dim, dtype=np.int64)
    pool = active_ids
    for g in range(out_dim):
        for _ in range(32):
            tri = rng.choice(pool, size=3, replace=False)
            pix = tri % n_pix
            if len({int(pix[0]), int(pix[1]), int(pix[2])}) >= 2:
                wa[g], wb[g], wc[g] = int(tri[0]), int(tri[1]), int(tri[2])
                break
        else:
            raise VerificationError("insufficient_cross_pixel_wiring")
    return wa, wb, wc


class SpectralLOP3Net(nn.Module):
    """Multi-Branch Register-Resident LOP3 Network supporting three parameterizations:
      - mode='raw_tt':    Baseline 03-lop3-net raw 8-corner logits theta
      - mode='wht3':      Orthonormal WHT_3 spectral basis theta = U_8 (g * omega)
      - mode='even_a16':  WHT_3 basis constrained to Even-A16 (deg_ANF <= 2)
    """

    def __init__(
        self,
        in_dim: int,
        n_pix: int = 784,
        num_classes: int = 10,
        num_branches: int = 16,
        width: int = 60,
        depth: int = 4,
        votes_per_class: int = 6,
        mode: str = "wht3",
        active_ids: Optional[np.ndarray] = None,
        group_temp: float = 7.0,
        init_std: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__()
        check(mode in ("raw_tt", "wht3", "even_a16"), f"unknown_mode_{mode}")
        check(depth >= 2, "depth_ge_2")
        self.in_dim = int(in_dim)
        self.n_pix = int(n_pix)
        self.num_classes = int(num_classes)
        self.num_branches = int(num_branches)
        self.width = int(width)
        self.depth = int(depth)
        self.votes_per_class = int(votes_per_class)
        self.out_per_branch = num_classes * votes_per_class
        self.mode = mode
        self.group_temp = float(group_temp)

        u8 = torch.from_numpy(H8_NP / math.sqrt(8.0))  # Orthonormal: U_8^T U_8 = I_8
        self.register_buffer("u8", u8)
        self.register_buffer("walsh_orders", torch.from_numpy(WALSH_ORDERS_NP))

        pool = active_ids if active_ids is not None else np.arange(in_dim, dtype=np.int64)
        rng = np.random.default_rng(seed)

        # Build identical deterministic wiring across all arms for matched seed!
        layer_params: List[nn.Parameter] = []
        branch_wires: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
            [] for _ in range(num_branches)
        ]

        for l_idx in range(depth):
            d_out = self.out_per_branch if l_idx == depth - 1 else width
            wa_list, wb_list, wc_list = [], [], []
            for b in range(num_branches):
                if l_idx == 0:
                    wa, wb, wc = _make_cross_channel_l0_wires(pool, d_out, n_pix, rng)
                    branch_wires[b].append((wa, wb, wc))
                    wa_list.append(wa)
                    wb_list.append(wb)
                    wc_list.append(wc)
                else:
                    wa, wb, wc = _make_balanced_wires(width, d_out, rng)
                    branch_wires[b].append((wa, wb, wc))
                    off = b * width
                    wa_list.append(wa + off)
                    wb_list.append(wb + off)
                    wc_list.append(wc + off)
            self.register_buffer(f"wa_{l_idx}", torch.from_numpy(np.concatenate(wa_list)))
            self.register_buffer(f"wb_{l_idx}", torch.from_numpy(np.concatenate(wb_list)))
            self.register_buffer(f"wc_{l_idx}", torch.from_numpy(np.concatenate(wc_list)))

            # Matched random initialization via exact RNG stream; because U_8 is orthogonal,
            # N(0, init_std^2 I_8) has identical distribution in raw and WHT_3 coordinates!
            g_torch = torch.Generator().manual_seed(seed * 1000 + l_idx + 17)
            p_init = torch.randn(num_branches * d_out, 8, generator=g_torch) * init_std
            layer_params.append(nn.Parameter(p_init))

        self.layer_params = nn.ParameterList(layer_params)
        self._branch_wires = branch_wires

    def total_gates(self) -> int:
        return sum(p.shape[0] for p in self.layer_params)

    def used_input_features(self) -> np.ndarray:
        """Sorted unique input feature indices actually read by Layer 0."""
        l0_idx = torch.cat([self.wa_0, self.wb_0, self.wc_0], dim=0).cpu().numpy()
        return np.unique(l0_idx)

    def get_corner_theta(
        self, l_idx: int, order_gains: Optional[Tuple[float, float, float, float]] = None
    ) -> torch.Tensor:
        p = self.layer_params[l_idx]
        if self.mode == "raw_tt":
            return p
        if order_gains is not None:
            g_vec = p.new_tensor(
                [order_gains[int(r)] for r in WALSH_ORDERS_NP.tolist()]
            )
            p_eff = p * g_vec.unsqueeze(0)
        else:
            p_eff = p
        # Exact orthonormal inverse WHT_3: theta = (g * omega) @ U_8^T
        return p_eff @ self.u8

    def spectral_regularizer(self) -> torch.Tensor:
        """Order-weighted spectral decay (penalizes Walsh orders 2 & 3 gently)
        plus smooth Even-A16 parity-wall penalty in 'even_a16' mode.
        """
        reg = self.layer_params[0].new_zeros(())
        if self.mode in ("wht3", "even_a16"):
            # Order weights [0.0, 0.0, 0.25, 1.0] encourage clean affine/linear structure first
            w_ord = self.layer_params[0].new_tensor(
                [0.0 if r <= 1 else (0.25 if r == 2 else 1.0) for r in WALSH_ORDERS_NP.tolist()]
            )
            for p in self.layer_params:
                reg = reg + ((p * p) * w_ord.unsqueeze(0)).mean()
        return reg

    def parity_wall_penalty(self, tau: float = 0.5) -> torch.Tensor:
        """Smooth parity penalty: 0.5 * (1 - prod_m tanh(theta_m / tau)).
        Approaches the parity bit as all logit magnitudes grow.
        """
        pen = self.layer_params[0].new_zeros(())
        for l_idx in range(self.depth):
            th = self.get_corner_theta(l_idx)
            s_soft = torch.tanh(th / max(tau, 0.1))
            prod_s = torch.prod(s_soft, dim=-1)
            pen = pen + (0.5 * (1.0 - prod_s)).mean()
        return pen / float(self.depth)

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard_ste: bool = False,
        order_gains: Optional[Tuple[float, float, float, float]] = None,
    ) -> torch.Tensor:
        h = x
        for l_idx in range(self.depth):
            wa = getattr(self, f"wa_{l_idx}")
            wb = getattr(self, f"wb_{l_idx}")
            wc = getattr(self, f"wc_{l_idx}")
            a, b, c = h[:, wa], h[:, wb], h[:, wc]
            th = self.get_corner_theta(l_idx, order_gains=order_gains)
            t_soft = torch.sigmoid(th / tau)
            if self.mode == "even_a16":
                t = project_even_a16_ste(th, t_soft)
            elif hard_ste:
                t_hard = (th > 0.0).to(t_soft.dtype)
                t = t_hard + (t_soft - t_soft.detach())
            else:
                t = t_soft
            t0, t1, t2, t3, t4, t5, t6, t7 = t.unbind(dim=-1)
            c00 = t0 + c * (t1 - t0)
            c01 = t2 + c * (t3 - t2)
            c10 = t4 + c * (t5 - t4)
            c11 = t6 + c * (t7 - t6)
            b0 = c00 + b * (c01 - c00)
            b1 = c10 + b * (c11 - c10)
            h = b0 + a * (b1 - b0)
        votes = h.view(x.shape[0], self.num_branches, self.num_classes, self.votes_per_class).sum(dim=(1, 3))
        return votes / self.group_temp

    @torch.no_grad()
    def export_all_imm8(self) -> List[np.ndarray]:
        enforce_even = (self.mode == "even_a16")
        return [
            export_imm8_from_theta(self.get_corner_theta(l_idx), enforce_even_a16=enforce_even)
            for l_idx in range(self.depth)
        ]

    @torch.no_grad()
    def forward_discrete_votes(self, x_bits_u8: torch.Tensor) -> torch.Tensor:
        """Exact bit-level discrete votes matching hardware LOP3.LUT execution."""
        enforce_even = (self.mode == "even_a16")
        h = x_bits_u8.to(torch.int64)
        for l_idx in range(self.depth):
            wa = getattr(self, f"wa_{l_idx}")
            wb = getattr(self, f"wb_{l_idx}")
            wc = getattr(self, f"wc_{l_idx}")
            idx = (h[:, wa] << 2) | (h[:, wb] << 1) | h[:, wc]
            imm8 = export_imm8_from_theta(self.get_corner_theta(l_idx), enforce_even_a16=enforce_even)
            bits = torch.from_numpy(((imm8[:, None] >> np.arange(8)[None, :]) & 1).astype(np.int64)).to(h.device)
            gate_ids = torch.arange(bits.shape[0], device=h.device).unsqueeze(0)
            h = bits[gate_ids, idx]
        votes = h.view(x_bits_u8.shape[0], self.num_branches, self.num_classes, self.votes_per_class).sum(dim=(1, 3))
        return votes.to(torch.int32)


class BaselineFP16MLP(nn.Module):
    """Matched dense 3-layer MLP (784 -> h1 -> h2 -> 10) for apples-to-apples benchmark."""

    def __init__(self, in_pix: int = 784, hidden: Tuple[int, int] = (64, 32), num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_pix, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], num_classes)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


# ============================================================================
# Section 3: Datasets (Controlled Synthetic Cubic-Boolean + Pure-Stdlib Fashion-MNIST)
# ============================================================================

def make_synthetic_boolean_mix(
    n_train: int = 12000,
    n_val: int = 2000,
    n_test: int = 4000,
    n_pix: int = 784,
    seed: int = 1337,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic controllable 10-class Boolean teacher dataset on uint8 [N, 784]:
    Each class score is a sum of 8 cross-channel 3-input degree-3 cubic + quadratic
    Boolean patterns (e.g. 0x80 AND3, 0x5D cubic, 0xE8 majority, 0x96 XOR3) over
    ordered thermometer features, with Gaussian score noise (sigma 0.35).
    Explicitly tests whether crossing the A_16 parity wall is needed!
    """
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_val + n_test
    # Correlated spatial-patch uint8 images (resembling real image statistics + rare corners!)
    base_patches = rng.integers(0, 256, size=(n_tot, 49), dtype=np.uint8)
    imgs = np.repeat(base_patches, 16, axis=1)[:, :n_pix].copy()
    # Add pixel-level variation
    noise = rng.integers(-40, 41, size=imgs.shape, dtype=np.int16)
    imgs = np.clip(imgs.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    thresh_u8 = (20, 89, 173)
    xb = np.concatenate([(imgs > t).astype(np.uint8) for t in thresh_u8], axis=1)
    n_in = xb.shape[1]

    # Planted 10-class teacher: 8 cross-channel cubic/quadratic gates per class
    cubic_imms = np.array([0x80, 0x5D, 0x7F, 0x01, 0xE8, 0x96, 0xB2, 0x6A], dtype=np.uint8)
    scores = np.zeros((n_tot, 10), dtype=np.float32)
    for c in range(10):
        for g in range(8):
            p3 = rng.choice(n_pix, size=3, replace=False)
            t3 = rng.integers(0, 3, size=3)
            f0, f1, f2 = int(t3[0] * n_pix + p3[0]), int(t3[1] * n_pix + p3[1]), int(t3[2] * n_pix + p3[2])
            idx = (xb[:, f0] << 2) | (xb[:, f1] << 1) | xb[:, f2]
            imm = int(cubic_imms[g])
            out = ((imm >> idx) & 1).astype(np.float32)
            # Weight degree-3 cubic gates higher so parity-wall crossing directly impacts accuracy
            w_g = 1.6 if ANF_DEGREES[imm] == 3 else 1.0
            scores[:, c] += w_g * out
    scores += rng.normal(0.0, 0.35, size=scores.shape).astype(np.float32)
    y = scores.argmax(axis=1).astype(np.int64)

    x_t = torch.from_numpy(imgs)
    y_t = torch.from_numpy(y)
    return (
        x_t[:n_train], y_t[:n_train],
        x_t[n_train : n_train + n_val], y_t[n_train : n_train + n_val],
        x_t[n_train + n_val :], y_t[n_train + n_val :],
    )


def _read_idx_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = struct.unpack(">I", raw[:4])[0]
    if magic == 2051:  # images
        n, rows, cols = struct.unpack(">III", raw[4:16])
        return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, rows * cols).copy()
    if magic == 2049:  # labels
        (n,) = struct.unpack(">I", raw[4:8])
        return np.frombuffer(raw[8:], dtype=np.uint8).reshape(n).astype(np.int64).copy()
    raise VerificationError(f"unexpected_idx_magic_{magic}")


def load_fashion_mnist(
    data_dir: Path, seed: int = 42, allow_download: bool = True
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pure-stdlib Fashion-MNIST IDX loader with SHA-256 verification (no torchvision!)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, (url, digest) in FASHION_URLS.items():
        dst = data_dir / fname
        if not dst.exists():
            if not allow_download:
                return None
            try:
                urllib.request.urlretrieve(url, dst)
            except Exception:
                return None
        got = sha256(dst.read_bytes()).hexdigest()
        check(got == digest, f"fashion_mnist_sha256_{fname}")

    x_tr = torch.from_numpy(_read_idx_gz(data_dir / "train-images-idx3-ubyte.gz"))
    y_tr = torch.from_numpy(_read_idx_gz(data_dir / "train-labels-idx1-ubyte.gz"))
    x_te = torch.from_numpy(_read_idx_gz(data_dir / "t10k-images-idx3-ubyte.gz"))
    y_te = torch.from_numpy(_read_idx_gz(data_dir / "t10k-labels-idx1-ubyte.gz"))

    perm = torch.randperm(x_tr.shape[0], generator=torch.Generator().manual_seed(seed))
    val_idx, fit_idx = perm[:5000], perm[5000:]
    return x_tr[fit_idx], y_tr[fit_idx], x_tr[val_idx], y_tr[val_idx], x_te, y_te


# ============================================================================
# Section 4: Bare-Metal sm_86 CUDA Code Generator (5 Kernels + cuBLAS Baseline)
# ============================================================================

class _CSAEmitter:
    """Emits pure inline PTX lop3.b32 CSA popcount & bit-sliced argmax."""

    def __init__(self) -> None:
        self._id = 0
        self.lines: List[str] = []

    def tmp(self, prefix: str = "t") -> str:
        name = f"{prefix}{self._id}"
        self._id += 1
        return name

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def lop3(self, a: str, b: str, c: str, imm8: int, dst: Optional[str] = None) -> str:
        if dst is None:
            dst = self.tmp("u")
            self.emit(f"    uint32_t {dst};")
        self.emit(
            f'    asm("lop3.b32 %0, %1, %2, %3, {imm8};" : "=r"({dst}) : "r"({a}), "r"({b}), "r"({c}));'
        )
        return dst

    def full_adder(self, x: str, y: str, z: str) -> Tuple[str, str]:
        return self.lop3(x, y, z, 0x96), self.lop3(x, y, z, 0xE8)

    def half_adder(self, x: str, y: str) -> Tuple[str, str]:
        s, c = self.tmp("hs"), self.tmp("hc")
        self.emit(f"    uint32_t {s} = {x} ^ {y};")
        self.emit(f"    uint32_t {c} = {x} & {y};")
        return s, c

    def popcount_bits(self, bits: List[str]) -> List[str]:
        cols: Dict[int, List[str]] = {0: list(bits)}
        b = 0
        while True:
            cur = cols.get(b, [])
            if not cur:
                if all(k <= b for k in cols):
                    break
                b += 1
                continue
            while len(cur) >= 3:
                x, y, z = cur.pop(), cur.pop(), cur.pop()
                s, c = self.full_adder(x, y, z)
                cur.append(s)
                cols.setdefault(b + 1, []).append(c)
            while len(cur) >= 2:
                x, y = cur.pop(), cur.pop()
                s, c = self.half_adder(x, y)
                cur.append(s)
                cols.setdefault(b + 1, []).append(c)
            cols[b] = cur
            b += 1
        max_b = max(cols.keys()) if cols else 0
        return [cols[i][0] if i in cols and cols[i] else "0u" for i in range(max_b + 1)]

    def add_into_acc(self, acc: List[str], val: List[str], prev_max: int, add_max: int) -> None:
        if prev_max == 0:
            for i, v in enumerate(val):
                self.emit(f"    {acc[i]} = {v};")
            return
        new_max = prev_max + add_max
        out_bits = new_max.bit_length()
        prev_bits = prev_max.bit_length()
        carry: Optional[str] = None
        for i in range(out_bits):
            inputs: List[str] = []
            if i < prev_bits:
                inputs.append(acc[i])
            if i < len(val) and val[i] != "0u":
                inputs.append(val[i])
            if carry is not None:
                inputs.append(carry)
            is_last = (i == out_bits - 1)
            if len(inputs) == 0:
                carry = None
            elif len(inputs) == 1:
                if inputs[0] != acc[i]:
                    self.emit(f"    {acc[i]} = {inputs[0]};")
                carry = None
            elif len(inputs) == 2:
                if is_last:
                    self.emit(f"    {acc[i]} = {inputs[0]} ^ {inputs[1]};")
                    carry = None
                else:
                    s, c = self.half_adder(inputs[0], inputs[1])
                    self.emit(f"    {acc[i]} = {s};")
                    carry = c
            else:
                if is_last:
                    self.emit(f"    {acc[i]} = {self.lop3(inputs[0], inputs[1], inputs[2], 0x96)};")
                    carry = None
                else:
                    s, c = self.full_adder(inputs[0], inputs[1], inputs[2])
                    self.emit(f"    {acc[i]} = {s};")
                    carry = c


def generate_sm86_foundry_cuda(
    model: SpectralLOP3Net,
    compact_map: Optional[Dict[int, int]] = None,
) -> Tuple[str, int, int]:
    """Generate complete self-contained sm_86 CUDA library with:
      1) Baseline 1-warp 128B-strided packer (reproducing 03-lop3-net wall)
      2) Coalesced 8-warp __ballot_sync 128B-store packer (full & active-compacted!)
      3) Compiled zero-weight-VRAM LOP3.LUT inference kernels (fast, u8, votes, multi-block chain)
      4) Zero-Unpack SiliQuant A16 Syndrome-Fiber -> 32-lane SWAR Ballot -> LOP3 Router
      5) Native C++ cuBLAS FP16 Tensor Core 3-layer MLP baseline
    """
    imm_layers = model.export_all_imm8()
    num_classes = model.num_classes
    max_votes = model.num_branches * model.votes_per_class
    acc_bits = max(1, max_votes.bit_length())
    idx_bits = max(1, (num_classes - 1).bit_length())
    in_dim_effective = len(compact_map) if compact_map is not None else model.in_dim

    def emit_body(use_compact: bool, chain_blocks: int = 1) -> str:
        em = _CSAEmitter()
        acc: List[List[str]] = []
        for c in range(num_classes):
            row = []
            for b in range(acc_bits):
                nm = f"acc_{c}_{b}"
                row.append(nm)
                em.emit(f"    uint32_t {nm} = 0u;")
            acc.append(row)

        max_w = max(model.width, model.out_per_branch)
        for i in range(max_w):
            em.emit(f"    uint32_t r{i} = 0u, s{i} = 0u; (void)r{i}; (void)s{i};")

        prev_max = 0
        for b_idx in range(model.num_branches):
            if b_idx > 0:
                em.emit('    asm volatile("" ::: "memory");')
            wa0, wb0, wc0 = model._branch_wires[b_idx][0]
            imm0 = imm_layers[0][b_idx * model.width : (b_idx + 1) * model.width]
            for g in range(model.width):
                fa = compact_map[int(wa0[g])] if use_compact and compact_map is not None else int(wa0[g])
                fb = compact_map[int(wb0[g])] if use_compact and compact_map is not None else int(wb0[g])
                fc = compact_map[int(wc0[g])] if use_compact and compact_map is not None else int(wc0[g])
                em.emit(f"    {{ uint32_t da = base[{fa * 32}], db = base[{fb * 32}], dc = base[{fc * 32}];")
                em.lop3("da", "db", "dc", int(imm0[g]), dst=f"s{g}")
                em.emit("    }")

            # Optional packed-in / packed-out multi-block chaining in pure registers!
            src_pfx, dst_pfx = "s", "r"
            for blk_rep in range(chain_blocks):
                for l_idx in range(1, model.depth):
                    d_out = model.out_per_branch if l_idx == model.depth - 1 else model.width
                    # For intermediate chained blocks (blk_rep < chain_blocks - 1), keep width=width
                    if blk_rep < chain_blocks - 1 and l_idx == model.depth - 1:
                        continue
                    wa, wb, wc = model._branch_wires[b_idx][l_idx]
                    imm_l = imm_layers[l_idx][b_idx * d_out : (b_idx + 1) * d_out]
                    for g in range(d_out):
                        em.lop3(
                            f"{src_pfx}{int(wa[g])}",
                            f"{src_pfx}{int(wb[g])}",
                            f"{src_pfx}{int(wc[g])}",
                            int(imm_l[g]),
                            dst=f"{dst_pfx}{g}",
                        )
                    src_pfx, dst_pfx = dst_pfx, src_pfx

            v_per_c = model.votes_per_class
            for c in range(num_classes):
                bits = [f"{src_pfx}{c * v_per_c + v}" for v in range(v_per_c)]
                val_vars = em.popcount_bits(bits)
                em.add_into_acc(acc[c], val_vars, prev_max=prev_max, add_max=v_per_c)
            prev_max += v_per_c

        for b in range(acc_bits):
            em.emit(f"    uint32_t best_v_{b} = {acc[0][b]};")
        for k in range(idx_bits):
            em.emit(f"    uint32_t best_i_{k} = 0u;")
        for c in range(1, num_classes):
            gt = em.tmp("gt")
            em.emit(f"    uint32_t {gt} = {acc[c][0]} & ~best_v_0;")
            for b in range(1, acc_bits):
                em.lop3(acc[c][b], f"best_v_{b}", gt, 0xB2, dst=gt)
            if c < num_classes - 1:
                for b in range(acc_bits):
                    em.lop3(gt, acc[c][b], f"best_v_{b}", 0xCA, dst=f"best_v_{b}")
            for k in range(idx_bits):
                if (c >> k) & 1:
                    em.emit(f"    best_i_{k} |= {gt};")
                else:
                    em.emit(f"    best_i_{k} &= ~{gt};")
        return "\n".join(em.lines)

    body_full = emit_body(use_compact=False, chain_blocks=1)
    body_compact = emit_body(use_compact=True, chain_blocks=1)
    # A self-shuffle returns the original lane value. Its XOR is zero,
    # but makes the next branch's read addresses depend on this branch.
    token = " ^ ".join(f"acc_{i}_0" for i in range(num_classes))
    barrier = ("    { uint32_t token = " + token +
               "; base += token ^ __shfl_sync(__activemask(), token, threadIdx.x & 31); }")
    cached = body_compact.replace('    asm volatile("" ::: "memory");', barrier)
    cached = re.sub(r"base\[(\d+)\]", r"__ldg(base + \1)", cached)
    body_chain2 = emit_body(use_compact=True, chain_blocks=2)

    store_pred_bits = "\n".join(
        f"    out_pred_bits[(size_t){k} * (size_t)num_words + (size_t)w] = best_i_{k};"
        for k in range(idx_bits)
    )
    cls_expr = " | ".join(f"(((best_i_{k} >> lane) & 1u) << {k})" for k in range(idx_bits))
    store_pred_u8 = f"""    uint32_t* out32 = reinterpret_cast<uint32_t*>(out_pred_u8 + (size_t)w * 32);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {{
        uint32_t pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            int lane = g * 4 + j;
            uint32_t cls = {cls_expr};
            pack |= (cls << (j * 8));
        }}
        if (w * 32 + g * 4 + 3 < num_samples) {{
            out32[g] = pack;
        }} else {{
            for (int j = 0; j < 4; ++j) {{
                int s_idx = w * 32 + g * 4 + j;
                if (s_idx < num_samples) out_pred_u8[s_idx] = (uint8_t)((pack >> (j * 8)) & 0xFFu);
            }}
        }}
    }}"""

    vote_rows = []
    for c in range(num_classes):
        terms = " | ".join(f"(((acc_{c}_{b} >> lane) & 1u) << {b})" for b in range(acc_bits))
        vote_rows.append(f"            row[{c}] = (uint16_t)({terms});")
    vote_unpack = (
        "    if (out_votes != nullptr) {\n"
        "        for (int lane = 0; lane < 32; ++lane) {\n"
        "            int s_idx = w * 32 + lane;\n"
        "            if (s_idx >= num_samples) break;\n"
        f"            uint16_t* row = out_votes + (size_t)s_idx * {num_classes};\n"
        + "\n".join(vote_rows)
        + "\n        }\n    }"
    )

    cuda_src = f"""// Zero-Unpack Bit-Native LOP3 x SiliQuant sm_86 Foundry
// Gates: {model.total_gates()} | Branches: {model.num_branches} | Width: {model.width} | Depth: {model.depth}
// Full in_dim: {model.in_dim} | Active compacted in_dim: {in_dim_effective} | Weight VRAM: 0 bytes
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>

// ============================================================================
// 1. Baseline 03-lop3-net 1-Warp Strided-Store Packer (Reproducing Conversion Wall)
// ============================================================================
__global__ void pack_baseline_1warp_strided_kernel(
    const uint8_t* __restrict__ img_u8,
    uint32_t* __restrict__ out_swar,
    int num_samples, int n_pix, int n_thresh,
    uint8_t t0, uint8_t t1, uint8_t t2
) {{
    __shared__ uint8_t tile[32][33];
    int w = blockIdx.x;
    int p0 = blockIdx.y * 32;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int base_s = w * 32;
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {{
        int s = base_s + r;
        int p = p0 + tx;
        tile[r][tx] = (s < num_samples && p < n_pix) ? img_u8[(size_t)s * (size_t)n_pix + (size_t)p] : 0;
    }}
    __syncthreads();
    if (ty == 0) {{
        int p = p0 + tx;
        if (p < n_pix) {{
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {{
                uint8_t v = tile[r][tx];
                if (v > t0) m0 |= (1u << r);
                if (n_thresh >= 2 && v > t1) m1 |= (1u << r);
                if (n_thresh >= 3 && v > t2) m2 |= (1u << r);
            }}
            int warp_id = w >> 5;
            int lane_id = w & 31;
            size_t n_in = (size_t)n_pix * (size_t)n_thresh;
            size_t warp_base = (size_t)warp_id * n_in * 32u + (size_t)lane_id;
            out_swar[warp_base + (size_t)p * 32u] = m0;
            if (n_thresh >= 2) out_swar[warp_base + (size_t)(p + n_pix) * 32u] = m1;
            if (n_thresh >= 3) out_swar[warp_base + (size_t)(p + 2 * n_pix) * 32u] = m2;
        }}
    }}
}}

// ============================================================================
// 2. Coalesced 8-Warp VOTE.BALLOT + 128-Byte-Store SWAR Packer
//    - 8x higher active warp utilization (8/8 warps vs 1/8)
//    - Hardware __ballot_sync transpose (zero serial bit-shift loop)
//    - 100% coalesced 128B warp stores along lane_w=0..31 (8x fewer store sectors)
//    - Optional active-feature compaction (skips unread planes!)
// ============================================================================
template <bool USE_COMPACT>
__global__ void pack_ballot_coalesced_128b_kernel(
    const uint8_t* __restrict__ img_u8,
    uint32_t* __restrict__ out_swar,
    const int* __restrict__ feat_map,
    int num_samples, int n_pix, int n_thresh, int out_in_dim,
    uint8_t t0, uint8_t t1, uint8_t t2
) {{
    __shared__ uint8_t btile[8][32][33];
    __shared__ uint32_t swar_tile[3][32][33];

    int warp_id = blockIdx.x;
    int p0 = blockIdx.y * 32;
    int tx = threadIdx.x; // 0..31
    int ty = threadIdx.y; // 0..7 (warp index in block)
    int p_load = p0 + tx;

    for (int lw = ty; lw < 32; lw += 8) {{
        int w = warp_id * 32 + lw;
        int base_s = w * 32;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {{
            int s = base_s + r;
            btile[ty][r][tx] = (s < num_samples && p_load < n_pix)
                ? img_u8[(size_t)s * (size_t)n_pix + (size_t)p_load] : 0;
        }}
        __syncwarp();
        #pragma unroll 4
        for (int p_off = 0; p_off < 32; ++p_off) {{
            uint8_t v = btile[ty][tx][p_off];
            uint32_t m0 = __ballot_sync(0xFFFFFFFFu, v > t0);
            uint32_t m1 = (n_thresh >= 2) ? __ballot_sync(0xFFFFFFFFu, v > t1) : 0u;
            uint32_t m2 = (n_thresh >= 3) ? __ballot_sync(0xFFFFFFFFu, v > t2) : 0u;
            if (tx == 0) {{
                swar_tile[0][p_off][lw] = m0;
                if (n_thresh >= 2) swar_tile[1][p_off][lw] = m1;
                if (n_thresh >= 3) swar_tile[2][p_off][lw] = m2;
            }}
        }}
    }}
    __syncthreads();

    size_t warp_base = (size_t)warp_id * (size_t)out_in_dim * 32u;
    for (int p_off = ty; p_off < 32; p_off += 8) {{
        int p = p0 + p_off;
        if (p < n_pix) {{
            if constexpr (!USE_COMPACT) {{
                out_swar[warp_base + (size_t)p * 32u + (size_t)tx] = swar_tile[0][p_off][tx];
                if (n_thresh >= 2)
                    out_swar[warp_base + (size_t)(p + n_pix) * 32u + (size_t)tx] = swar_tile[1][p_off][tx];
                if (n_thresh >= 3)
                    out_swar[warp_base + (size_t)(p + 2 * n_pix) * 32u + (size_t)tx] = swar_tile[2][p_off][tx];
            }} else {{
                int f0 = feat_map[p];
                if (f0 >= 0) out_swar[warp_base + (size_t)f0 * 32u + (size_t)tx] = swar_tile[0][p_off][tx];
                if (n_thresh >= 2) {{
                    int f1 = feat_map[p + n_pix];
                    if (f1 >= 0) out_swar[warp_base + (size_t)f1 * 32u + (size_t)tx] = swar_tile[1][p_off][tx];
                }}
                if (n_thresh >= 3) {{
                    int f2 = feat_map[p + 2 * n_pix];
                    if (f2 >= 0) out_swar[warp_base + (size_t)f2 * 32u + (size_t)tx] = swar_tile[2][p_off][tx];
                }}
            }}
        }}
    }}
}}

// ============================================================================
// 3. Zero-Weight-VRAM LOP3.LUT Inference Kernels (Full, Compact, Multi-Block Chain)
// ============================================================================
extern "C" __global__ void lop3_infer_full_u8(
    const uint32_t* __restrict__ x_bits,
    uint8_t* __restrict__ out_pred_u8,
    int num_words, int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    // volatile base pins per-branch load scheduling in CUDA 13.4 ptxas:
    // eliminates 1.5-4.5 KiB register spills and drops reg pressure 255 -> 168 regs (+50% occupancy)!
    const volatile uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){model.in_dim}u) << 5) + (size_t)(w & 31);
{body_full}
{store_pred_u8}
}}

extern "C" __global__ void lop3_infer_compact_u8(
    const uint32_t* __restrict__ x_bits,
    uint8_t* __restrict__ out_pred_u8,
    int num_words, int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const volatile uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){in_dim_effective}u) << 5) + (size_t)(w & 31);
{body_compact}
{store_pred_u8}
}}

extern "C" __global__ void lop3_infer_cached_u8(
    const uint32_t* __restrict__ x_bits,
    uint8_t* __restrict__ out_pred_u8,
    int num_words, int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){in_dim_effective}u) << 5) + (size_t)(w & 31);
{cached}
{store_pred_u8}
}}

extern "C" __global__ void lop3_infer_compact_fast(
    const uint32_t* __restrict__ x_bits,
    uint32_t* __restrict__ out_pred_bits,
    int num_words
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const volatile uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){in_dim_effective}u) << 5) + (size_t)(w & 31);
{body_compact}
{store_pred_bits}
}}

extern "C" __global__ void lop3_infer_compact_chain2_u8(
    const uint32_t* __restrict__ x_bits,
    uint8_t* __restrict__ out_pred_u8,
    int num_words, int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const volatile uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){in_dim_effective}u) << 5) + (size_t)(w & 31);
{body_chain2}
{store_pred_u8}
}}

extern "C" __global__ void lop3_infer_compact_votes(
    const uint32_t* __restrict__ x_bits,
    uint16_t* __restrict__ out_votes,
    uint32_t* __restrict__ out_pred_bits,
    int num_words, int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const volatile uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){in_dim_effective}u) << 5) + (size_t)(w & 31);
{body_compact}
{store_pred_bits}
{vote_unpack}
}}

// ============================================================================
// 4. Zero-Unpack SiliQuant A16 Syndrome-Fiber -> SWAR Ballot -> LOP3 Router
//    Consumes packed 8B A16 blocks (lo, hi), extracts 5-bit extended Hamming
//    [16,11,4] syndrome via lop3 0x28 + __popc, recenters signs via lop3 0x6A,
//    ballots 32 lanes directly into register SWAR planes (ZERO DRAM transpose,
//    ZERO FP16 dequant), and runs a 2-layer LOP3 router emitting 2-bit draft widths!
// ============================================================================
__device__ __forceinline__ uint32_t ptx_lop3_0x28(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}}

__device__ __forceinline__ uint32_t ptx_lop3_0x6A(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}}

extern "C" __global__ void siliquant_a16_syndrome_to_lop3_router(
    const uint2* __restrict__ a16_blocks,  // [num_samples] pairs of (lo, hi) = 8B/A16 block
    uint32_t* __restrict__ out_route_b0,   // [num_words] bit 0 of 2-bit route decision
    uint32_t* __restrict__ out_route_b1,   // [num_words] bit 1 of 2-bit route decision
    uint8_t* __restrict__ out_syndromes,   // optional [num_samples] exact 5-bit syndrome audit
    int num_samples
) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_global = tid >> 5;
    int lane = tid & 31;
    int num_words = (num_samples + 31) >> 5;
    if (warp_global >= num_words) return;

    uint2 blk = (tid < num_samples) ? __ldg(a16_blocks + tid) : make_uint2(0u, 0u);
    uint32_t lo = blk.x, hi = blk.y;

    // 1) SiliQuant A16 exact 5-bit syndrome via LOP3 0x28 + 5 POPC
    uint32_t px = ptx_lop3_0x28(lo, hi, 0x11111111u);
    uint32_t p0 = __popc(px) & 1u;
    uint32_t s1 = __popc(px & 0x10101010u) & 1u;
    uint32_t s2 = __popc(px & 0x11001100u) & 1u;
    uint32_t s3 = __popc(px & 0x11110000u) & 1u;
    uint32_t s4 = __popc(hi & 0x11111111u) & 1u;
    uint32_t synd = s1 | (s2 << 1) | (s3 << 2) | (s4 << 3) | (p0 << 4);
    if (out_syndromes != nullptr && tid < num_samples) {{
        out_syndromes[tid] = (uint8_t)synd;
    }}

    // 2) Recentered nibble MSB feature via LOP3 0x6A (zero FP16 dequant!)
    uint32_t rec_lo = ptx_lop3_0x6A(lo, 0x0F0F0F0Fu, 0x08080808u);
    uint32_t sign_maj = (__popc(rec_lo & 0x08080808u) >= 2) ? 1u : 0u;

    // 3) Register-only VOTE.BALLOT -> 6 native 32-lane SWAR planes (0 B DRAM transpose!)
    uint32_t pl_s1 = __ballot_sync(0xFFFFFFFFu, s1 != 0u);
    uint32_t pl_s2 = __ballot_sync(0xFFFFFFFFu, s2 != 0u);
    uint32_t pl_s3 = __ballot_sync(0xFFFFFFFFu, s3 != 0u);
    uint32_t pl_s4 = __ballot_sync(0xFFFFFFFFu, s4 != 0u);
    uint32_t pl_p0 = __ballot_sync(0xFFFFFFFFu, p0 != 0u);
    uint32_t pl_sm = __ballot_sync(0xFFFFFFFFu, sign_maj != 0u);

    // 4) 2-layer LOP3.LUT router operating directly on 32-lane syndrome planes (lane 0 commits!)
    if (lane == 0) {{
        uint32_t h0, h1, h2, r0, r1;
        asm("lop3.b32 %0, %1, %2, %3, 0x5D;" : "=r"(h0) : "r"(pl_p0), "r"(pl_s4), "r"(pl_s3));
        asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(h1) : "r"(pl_s2), "r"(pl_s1), "r"(pl_sm));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(h2) : "r"(pl_s4), "r"(pl_s2), "r"(pl_s1));
        asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r0) : "r"(pl_p0), "r"(h0), "r"(h1));
        asm("lop3.b32 %0, %1, %2, %3, 0xB2;" : "=r"(r1) : "r"(h1), "r"(h2), "r"(h0));
        out_route_b0[warp_global] = r0;
        out_route_b1[warp_global] = r1;
    }}
}}

// ============================================================================
// 5. Native C++ cuBLAS FP16 Tensor Core 3-Layer MLP Baseline
// ============================================================================
__global__ void bias_relu_fp16_kernel(__half* __restrict__ y, const __half* __restrict__ b, int rows, int cols) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    float v = __half2float(y[idx]) + __half2float(b[idx % cols]);
    y[idx] = __float2half(v > 0.0f ? v : 0.0f);
}}

__global__ void bias_argmax10_fp16_kernel(
    const __half* __restrict__ y, const __half* __restrict__ b, uint8_t* __restrict__ out_pred, int rows
) {{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const __half* row = y + (size_t)r * 10u;
    float best_v = __half2float(row[0]) + __half2float(b[0]);
    uint8_t best_c = 0;
    for (int c = 1; c < 10; ++c) {{
        float v = __half2float(row[c]) + __half2float(b[c]);
        if (v > best_v) {{ best_v = v; best_c = (uint8_t)c; }}
    }}
    out_pred[r] = best_c;
}}

struct CublasMLP {{
    cublasHandle_t handle;
    int in_pix, h1, h2;
    const __half *w1, *b1, *w2, *b2, *w3, *b3;
}};

extern "C" void* cublas_mlp_create(
    int in_pix, int h1, int h2,
    const __half* d_w1, const __half* d_b1,
    const __half* d_w2, const __half* d_b2,
    const __half* d_w3, const __half* d_b3
) {{
    CublasMLP* m = new CublasMLP();
    cublasCreate(&m->handle);
    cublasSetMathMode(m->handle, CUBLAS_TENSOR_OP_MATH);
    m->in_pix = in_pix; m->h1 = h1; m->h2 = h2;
    m->w1 = d_w1; m->b1 = d_b1; m->w2 = d_w2; m->b2 = d_b2; m->w3 = d_w3; m->b3 = d_b3;
    return (void*)m;
}}

extern "C" void cublas_mlp_destroy(void* ptr) {{
    CublasMLP* m = reinterpret_cast<CublasMLP*>(ptr);
    cublasDestroy(m->handle);
    delete m;
}}

static void cublas_mlp_step(
    CublasMLP* m, const __half* d_x, __half* d_a1, __half* d_a2, __half* d_log, uint8_t* d_pred, int batch
) {{
    const __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    cublasGemmEx(m->handle, CUBLAS_OP_T, CUBLAS_OP_N, m->h1, batch, m->in_pix,
        &alpha, m->w1, CUDA_R_16F, m->in_pix, d_x, CUDA_R_16F, m->in_pix, &beta, d_a1, CUDA_R_16F, m->h1,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    bias_relu_fp16_kernel<<<(batch * m->h1 + 255) / 256, 256>>>(d_a1, m->b1, batch, m->h1);
    cublasGemmEx(m->handle, CUBLAS_OP_T, CUBLAS_OP_N, m->h2, batch, m->h1,
        &alpha, m->w2, CUDA_R_16F, m->h1, d_a1, CUDA_R_16F, m->h1, &beta, d_a2, CUDA_R_16F, m->h2,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    bias_relu_fp16_kernel<<<(batch * m->h2 + 255) / 256, 256>>>(d_a2, m->b2, batch, m->h2);
    cublasGemmEx(m->handle, CUBLAS_OP_T, CUBLAS_OP_N, 10, batch, m->h2,
        &alpha, m->w3, CUDA_R_16F, m->h2, d_a2, CUDA_R_16F, m->h2, &beta, d_log, CUDA_R_16F, 10,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    bias_argmax10_fp16_kernel<<<(batch + 255) / 256, 256>>>(d_log, m->b3, d_pred, batch);
}}

// ============================================================================
// 6. C-API Timing & Verification Entry Points (CUDA Events, Single-Run Precise)
// ============================================================================
static float time_cuda_loop(int warmup, int iters, void (*fn)(void*), void* ctx) {{
    for (int i = 0; i < warmup; ++i) fn(ctx);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn(ctx);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / (float)iters;
}}

extern "C" float bench_pack_baseline_ms(
    const uint8_t* img, uint32_t* swar, int n_samp, int n_pix, int n_th,
    uint8_t t0, uint8_t t1, uint8_t t2, int warmup, int iters
) {{
    struct Ctx {{ const uint8_t* i; uint32_t* o; int ns, np, nt; uint8_t t0, t1, t2; }} ctx {{img, swar, n_samp, n_pix, n_th, t0, t1, t2}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        int nw = (c->ns + 31) / 32;
        pack_baseline_1warp_strided_kernel<<<dim3(nw, (c->np + 31) / 32), dim3(32, 8)>>>(
            c->i, c->o, c->ns, c->np, c->nt, c->t0, c->t1, c->t2);
    }}, &ctx);
}}

extern "C" float bench_pack_ballot_ms(
    const uint8_t* img, uint32_t* swar, const int* feat_map, int use_compact,
    int n_samp, int n_pix, int n_th, int out_in_dim,
    uint8_t t0, uint8_t t1, uint8_t t2, int warmup, int iters
) {{
    struct Ctx {{ const uint8_t* i; uint32_t* o; const int* fm; int uc, ns, np, nt, od; uint8_t t0, t1, t2; }} ctx {{
        img, swar, feat_map, use_compact, n_samp, n_pix, n_th, out_in_dim, t0, t1, t2}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        int n_words = (c->ns + 31) / 32;
        int n_warps = (n_words + 31) / 32;
        if (c->uc) {{
            pack_ballot_coalesced_128b_kernel<true><<<dim3(n_warps, (c->np + 31) / 32), dim3(32, 8)>>>(
                c->i, c->o, c->fm, c->ns, c->np, c->nt, c->od, c->t0, c->t1, c->t2);
        }} else {{
            pack_ballot_coalesced_128b_kernel<false><<<dim3(n_warps, (c->np + 31) / 32), dim3(32, 8)>>>(
                c->i, c->o, c->fm, c->ns, c->np, c->nt, c->od, c->t0, c->t1, c->t2);
        }}
    }}, &ctx);
}}

extern "C" float bench_lop3_u8_ms(
    const uint32_t* x_bits, uint8_t* out_u8, int mode_id, int n_words, int n_samp, int warmup, int iters
) {{
    struct Ctx {{ const uint32_t* x; uint8_t* o; int mode, nw, ns; }} ctx {{x_bits, out_u8, mode_id, n_words, n_samp}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        int grid = (c->nw + 127) / 128;
        if (c->mode == 0) lop3_infer_full_u8<<<grid, 128>>>(c->x, c->o, c->nw, c->ns);
        else if (c->mode == 1) lop3_infer_compact_u8<<<grid, 128>>>(c->x, c->o, c->nw, c->ns);
        else if (c->mode == 3) lop3_infer_cached_u8<<<grid, 128>>>(c->x, c->o, c->nw, c->ns);
        else lop3_infer_compact_chain2_u8<<<grid, 128>>>(c->x, c->o, c->nw, c->ns);
    }}, &ctx);
}}

extern "C" float bench_lop3_e2e_fused_sequence_ms(
    const uint8_t* img, uint32_t* swar, const int* feat_map, uint8_t* out_u8,
    int use_ballot, int use_compact, int chain2,
    int n_samp, int n_pix, int n_th, int out_in_dim,
    uint8_t t0, uint8_t t1, uint8_t t2, int warmup, int iters
) {{
    struct Ctx {{
        const uint8_t* img; uint32_t* swar; const int* fm; uint8_t* out_u8;
        int ub, uc, c2, ns, np, nt, od; uint8_t t0, t1, t2;
    }} ctx {{img, swar, feat_map, out_u8, use_ballot, use_compact, chain2, n_samp, n_pix, n_th, out_in_dim, t0, t1, t2}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        int n_words = (c->ns + 31) / 32;
        int n_warps = (n_words + 31) / 32;
        if (!c->ub) {{
            pack_baseline_1warp_strided_kernel<<<dim3(n_words, (c->np + 31) / 32), dim3(32, 8)>>>(
                c->img, c->swar, c->ns, c->np, c->nt, c->t0, c->t1, c->t2);
            lop3_infer_full_u8<<<(n_words + 127) / 128, 128>>>(c->swar, c->out_u8, n_words, c->ns);
        }} else if (!c->uc) {{
            pack_ballot_coalesced_128b_kernel<false><<<dim3(n_warps, (c->np + 31) / 32), dim3(32, 8)>>>(
                c->img, c->swar, c->fm, c->ns, c->np, c->nt, c->od, c->t0, c->t1, c->t2);
            lop3_infer_full_u8<<<(n_words + 127) / 128, 128>>>(c->swar, c->out_u8, n_words, c->ns);
        }} else {{
            pack_ballot_coalesced_128b_kernel<true><<<dim3(n_warps, (c->np + 31) / 32), dim3(32, 8)>>>(
                c->img, c->swar, c->fm, c->ns, c->np, c->nt, c->od, c->t0, c->t1, c->t2);
            if (c->c2 == 3) lop3_infer_cached_u8<<<(n_words + 127) / 128, 128>>>(c->swar, c->out_u8, n_words, c->ns);
            else if (c->c2) lop3_infer_compact_chain2_u8<<<(n_words + 127) / 128, 128>>>(c->swar, c->out_u8, n_words, c->ns);
            else lop3_infer_compact_u8<<<(n_words + 127) / 128, 128>>>(c->swar, c->out_u8, n_words, c->ns);
        }}
    }}, &ctx);
}}

extern "C" void run_lop3_compact_votes(
    const uint32_t* x_bits, uint16_t* out_votes, uint32_t* out_pred_bits, int n_words, int n_samp
) {{
    lop3_infer_compact_votes<<<(n_words + 127) / 128, 128>>>(x_bits, out_votes, out_pred_bits, n_words, n_samp);
    cudaDeviceSynchronize();
}}

extern "C" float bench_siliquant_a16_bridge_ms(
    const uint2* a16_blocks, uint32_t* r0, uint32_t* r1, uint8_t* synd, int n_samp, int warmup, int iters
) {{
    struct Ctx {{ const uint2* a; uint32_t *r0, *r1; uint8_t* s; int ns; }} ctx {{a16_blocks, r0, r1, synd, n_samp}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        int grid = (c->ns + 255) / 256;
        siliquant_a16_syndrome_to_lop3_router<<<grid, 256>>>(c->a, c->r0, c->r1, c->s, c->ns);
    }}, &ctx);
}}

extern "C" float bench_cublas_mlp_ms(
    void* ptr, const __half* d_x, __half* d_a1, __half* d_a2, __half* d_log, uint8_t* d_pred,
    int batch, int warmup, int iters
) {{
    struct Ctx {{ CublasMLP* m; const __half* x; __half *a1, *a2, *lg; uint8_t* pr; int b; }} ctx {{
        reinterpret_cast<CublasMLP*>(ptr), d_x, d_a1, d_a2, d_log, d_pred, batch}};
    return time_cuda_loop(warmup, iters, [](void* p) {{
        auto* c = (Ctx*)p;
        cublas_mlp_step(c->m, c->x, c->a1, c->a2, c->lg, c->pr, c->b);
    }}, &ctx);
}}
"""
    # Reject CUDA and cuBLAS errors instead of timing unsuccessful calls.
    cuda_src = cuda_src.replace("#include <stdio.h>", """#include <stdio.h>
#include <stdlib.h>
#define CHECK_GPU(call) do { if ((call) != 0) { fprintf(stderr, "%s failed\\n", #call); abort(); } } while(0)
""")
    cuda_src = re.sub(r"\b((?:cudaDeviceSynchronize|cudaEvent\w+|cublas[A-Z]\w+)\([^;]*?\));",
                      r"CHECK_GPU(\1);", cuda_src)
    return cuda_src, acc_bits, idx_bits


def compile_and_audit_sm86_cuda(
    cuda_src: str, work_dir: Path
) -> Dict[str, object]:
    """Compile sm_86 shared library + cubin via nvcc (CPU-only, zero GPU touched!)
    and audit ptxas register/spill report + cuobjdump SASS LOP3.LUT census.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    cu_path = work_dir / "lop3_foundry.cu"
    so_path = work_dir / "liblop3_foundry.so"
    cu_path.write_text(cuda_src)

    cmd_so = [
        NVCC_BIN, "-O3", "-std=c++17", "-arch=sm_86",
        "--shared", "-Xcompiler", "-fPIC", "--ptxas-options=-v",
        str(cu_path), "-o", str(so_path), "-lcublas",
    ]
    res_so = subprocess.run(cmd_so, capture_output=True, text=True, check=False)
    check(res_so.returncode == 0, f"nvcc_so_failed:\n{res_so.stderr}")

    cmd_sass = [CUOBJDUMP_BIN, "--dump-sass", str(so_path)]
    res_sass = subprocess.run(cmd_sass, capture_output=True, text=True, check=False)
    check(res_sass.returncode == 0, f"cuobjdump_failed:\n{res_sass.stderr}")
    sass_text = res_sass.stdout

    # Parse ptxas stderr for spills & registers per kernel
    ptxas_log = res_so.stderr
    spills = [
        int(m.group(1))
        for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", ptxas_log)
    ]
    max_spill = max(spills, default=0)
    regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", ptxas_log)]

    # Count SASS opcodes across the compiled sm_86 shared library
    lop3_ops = len(re.findall(r"\bLOP3\.LUT\b", sass_text))
    vote_ops = len(re.findall(r"\bVOTE\.BALLOT\b|\bVOTE\.ANY\b|\bVOTE\b", sass_text))
    popc_ops = len(re.findall(r"\bPOPC\b", sass_text))
    stl_ops = len(re.findall(r"\bSTL\b", sass_text))
    ldl_ops = len(re.findall(r"\bLDL\b", sass_text))

    stacks = [int(x) for x in re.findall(r"(\d+) bytes stack frame", ptxas_log)]
    check(len(regs) == len(stacks) == 12 and len(spills) == 24 and max(stacks) == 0,
          "missing_ptxas_records_or_stack")
    pieces = re.split(r"Function\s*:\s*(\S+)", sass_text)
    kernel_sass = dict(zip(pieces[1::2], pieces[2::2]))
    from collections import Counter
    loads = {name: dict(Counter(re.findall(r"\bLDG[.\w]*", kernel_sass[name])))
             for name in ("lop3_infer_compact_u8", "lop3_infer_cached_u8")}
    check(all(loads.values()), "missing_loads")
    check(max_spill == 0 and stl_ops == 0 and ldl_ops == 0,
          f"zero_local_spills_violation: max_spill={max_spill}, stl={stl_ops}, ldl={ldl_ops}")
    check(lop3_ops > 100, f"expected_lop3_lut_instructions_got_{lop3_ops}")
    check(vote_ops >= 1, f"expected_vote_ballot_got_{vote_ops}")

    return {
        "cu_path": str(cu_path),
        "so_path": str(so_path),
        "so_sha256": sha256(so_path.read_bytes()).hexdigest(),
        "max_spill_bytes": max_spill,
        "registers_per_kernel": dict(zip(re.findall(r"Compiling entry function '([^']+)'", ptxas_log), regs)),
        "stack_bytes": max(stacks),
        "load_opcodes": loads,
        "sass_lop3_lut_total": lop3_ops,
        "sass_vote_total": vote_ops,
        "sass_popc_total": popc_ops,
        "sass_stl_ldl_total": stl_ops + ldl_ops,
    }


# ============================================================================
# Section 5: Training Loop & NVML Power Sampler (nvidia-smi subprocess)
# ============================================================================

class NvidiaSmiPowerMonitor:
    """Zero-dependency nvidia-smi power sampler (no pynvml required)."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.samples_w: List[float] = []
        self.trace = []
        self.failures = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0
        self._t1 = 0.0

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip()
                if out:
                    watts, mib = map(float, out.splitlines()[0].split(","))
                    check(math.isfinite(watts) and watts > 0 and mib > 0, "invalid_sample")
                    self.samples_w.append(watts)
                    self.trace.append([round(time.perf_counter() - self._t0, 6), watts, mib])
            except Exception:
                self.failures += 1
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "NvidiaSmiPowerMonitor":
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t1 = time.perf_counter()

    def summary(self) -> Dict[str, float]:
        dt = max(self._t1 - self._t0, 1e-6)
        check(len(self.trace) >= 2, "missing_telemetry")
        avg_w = float(np.mean(self.samples_w))
        energy_j = avg_w * dt
        return {
            "elapsed_s": dt,
            "failed_polls": self.failures,
            "sampled_peak_mib": max(row[2] for row in self.trace),
            "nvml_samples": len(self.samples_w),
            "nvml_avg_power_w": avg_w,
            "energy_j_run": energy_j,
            "energy_wh_run": energy_j / 3600.0,
        }


@torch.no_grad()
def evaluate_lop3_model(
    model: SpectralLOP3Net, x_bin: torch.Tensor, y: torch.Tensor, batch_size: int = 2048
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    n = x_bin.shape[0]
    soft_ok = 0
    disc_ok = 0
    votes_all = []
    for i in range(0, n, batch_size):
        xb = x_bin[i : i + batch_size]
        yb = y[i : i + batch_size]
        soft_ok += int((model(xb, tau=1.0, hard_ste=False).argmax(1) == yb).sum().item())
        v = model.forward_discrete_votes(xb.to(torch.uint8))
        disc_ok += int((v.argmax(1) == yb).sum().item())
        votes_all.append(v.cpu().numpy())
    return soft_ok / n, disc_ok / n, np.concatenate(votes_all, axis=0)


def train_lop3_arm(
    mode: str,
    x_fit_bin: torch.Tensor,
    y_fit: torch.Tensor,
    x_val_bin: torch.Tensor,
    y_val: torch.Tensor,
    x_te_bin: torch.Tensor,
    y_te: torch.Tensor,
    active_ids: np.ndarray,
    num_branches: int,
    width: int,
    depth: int,
    votes_per_class: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Tuple[SpectralLOP3Net, Dict[str, object]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SpectralLOP3Net(
        in_dim=x_fit_bin.shape[1],
        n_pix=max(x_fit_bin.shape[1] // 3, 1),
        num_classes=10,
        num_branches=num_branches,
        width=width,
        depth=depth,
        votes_per_class=votes_per_class,
        mode=mode,
        active_ids=active_ids,
        group_temp=7.0,
        seed=seed,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.08)

    best_val_disc = -1.0
    best_state = None
    n_fit = x_fit_bin.shape[0]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        frac = float(ep - 1) / float(max(epochs - 1, 1))
        # WHT_3 Parity Curriculum: ramp higher Walsh orders (|k|=2,3) over first 25% epochs
        if mode in ("wht3", "even_a16"):
            ramp = min(1.0, frac / 0.25) if epochs >= 4 else 1.0
            order_gains = (1.0, 1.0, ramp, ramp * ramp)
            tau = 1.0 - 0.75 * frac  # linear anneal 1.0 -> 0.25
            use_ste = (frac >= 0.75)
        else:
            order_gains = None
            tau = 1.0
            use_ste = False

        perm = torch.randperm(n_fit, device=device)
        for i in range(0, n_fit, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_fit_bin[idx], y_fit[idx]
            logits = model(xb, tau=tau, hard_ste=use_ste, order_gains=order_gains)
            loss = F.cross_entropy(logits, yb)
            if mode in ("wht3", "even_a16"):
                loss = loss + 1e-3 * model.spectral_regularizer()
            if mode == "even_a16":
                loss = loss + 0.05 * model.parity_wall_penalty(tau=tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep == 1 or ep == epochs or (epochs >= 10 and ep % max(epochs // 5, 1) == 0):
            _, val_disc, _ = evaluate_lop3_model(model, x_val_bin, y_val)
            if val_disc >= best_val_disc:
                best_val_disc = val_disc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    te_soft, te_disc, te_votes = evaluate_lop3_model(model, x_te_bin, y_te)
    all_imm = np.concatenate(model.export_all_imm8(), axis=0)
    spec = analyze_imm8_spectrum(all_imm)
    if mode == "even_a16":
        check(spec["anf_deg_0_1_2_3"][3] == 0, "even_a16_arm_zero_cubic_gates")

    return model, {
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "best_val_disc_acc": round(best_val_disc, 5),
        "test_soft_acc": round(te_soft, 5),
        "test_disc_acc": round(te_disc, 5),
        "discretization_gap": round(te_soft - te_disc, 5),
        "spectrum": spec,
        "votes_sha256": sha256(te_votes.tobytes()).hexdigest(),
    }


def train_fp16_mlp(
    x_fit_u8: torch.Tensor, y_fit: torch.Tensor,
    x_te_u8: torch.Tensor, y_te: torch.Tensor,
    hidden: Tuple[int, int], epochs: int, batch_size: int, seed: int, device: torch.device,
) -> Tuple[BaselineFP16MLP, Dict[str, object]]:
    torch.manual_seed(seed)
    mlp = BaselineFP16MLP(in_pix=784, hidden=hidden, num_classes=10).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
    xf = x_fit_u8.to(torch.float32) / 255.0
    xt = x_te_u8.to(torch.float32) / 255.0
    t0 = time.perf_counter()
    for _ in range(epochs):
        mlp.train()
        perm = torch.randperm(xf.shape[0], device=device)
        for i in range(0, xf.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            loss = F.cross_entropy(mlp(xf[idx]), y_fit[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    mlp.eval().half()
    with torch.no_grad():
        pred = mlp(xt.half()).argmax(dim=1)
        acc = float((pred == y_te).to(torch.float32).mean().item())
    n_params = sum(p.numel() for p in mlp.parameters())
    return mlp, {
        "hidden": list(hidden),
        "fp16_weight_bytes": n_params * 2,
        "test_fp16_acc": round(acc, 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# Section 6: Exact Host Oracle for SiliQuant A16 Syndrome -> LOP3 Router
# ============================================================================

def host_a16_syndrome_router_ref(a16_u32_pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU reference for siliquant_a16_syndrome_to_lop3_router."""
    n = a16_u32_pairs.shape[0]
    n_words = (n + 31) // 32
    synd = np.zeros(n, dtype=np.uint8)
    s1_a = np.zeros(n_words * 32, dtype=np.uint32)
    s2_a = np.zeros(n_words * 32, dtype=np.uint32)
    s3_a = np.zeros(n_words * 32, dtype=np.uint32)
    s4_a = np.zeros(n_words * 32, dtype=np.uint32)
    p0_a = np.zeros(n_words * 32, dtype=np.uint32)
    sm_a = np.zeros(n_words * 32, dtype=np.uint32)

    for i in range(n):
        lo = int(a16_u32_pairs[i, 0])
        hi = int(a16_u32_pairs[i, 1])
        px = (lo ^ hi) & 0x11111111
        p0 = px.bit_count() & 1
        s1 = (px & 0x10101010).bit_count() & 1
        s2 = (px & 0x11001100).bit_count() & 1
        s3 = (px & 0x11110000).bit_count() & 1
        s4 = (hi & 0x11111111).bit_count() & 1
        synd[i] = s1 | (s2 << 1) | (s3 << 2) | (s4 << 3) | (p0 << 4)
        rec_lo = (lo & 0x0F0F0F0F) ^ 0x08080808
        sm = 1 if (rec_lo & 0x08080808).bit_count() >= 2 else 0
        s1_a[i], s2_a[i], s3_a[i], s4_a[i], p0_a[i], sm_a[i] = s1, s2, s3, s4, p0, sm

    def lop3_u32(imm: int, a: int, b: int, c: int) -> int:
        out = 0
        for m in range(8):
            if (imm >> m) & 1:
                w = 0xFFFFFFFF
                w &= a if (m & 4) else (~a & 0xFFFFFFFF)
                w &= b if (m & 2) else (~b & 0xFFFFFFFF)
                w &= c if (m & 1) else (~c & 0xFFFFFFFF)
                out |= w
        return out

    r0 = np.zeros(n_words, dtype=np.uint32)
    r1 = np.zeros(n_words, dtype=np.uint32)
    shifts = (1 << np.arange(32, dtype=np.uint32))
    for w in range(n_words):
        sl = slice(w * 32, (w + 1) * 32)
        pl_s1 = int((s1_a[sl] * shifts).sum())
        pl_s2 = int((s2_a[sl] * shifts).sum())
        pl_s3 = int((s3_a[sl] * shifts).sum())
        pl_s4 = int((s4_a[sl] * shifts).sum())
        pl_p0 = int((p0_a[sl] * shifts).sum())
        pl_sm = int((sm_a[sl] * shifts).sum())
        h0 = lop3_u32(0x5D, pl_p0, pl_s4, pl_s3)
        h1 = lop3_u32(0xE8, pl_s2, pl_s1, pl_sm)
        h2 = lop3_u32(0x96, pl_s4, pl_s2, pl_s1)
        r0[w] = lop3_u32(0xCA, pl_p0, h0, h1)
        r1[w] = lop3_u32(0xB2, h1, h2, h0)
    return r0, r1, synd


# ============================================================================
# Section 7: Live RTX 3080 Benchmark & comparison
# ============================================================================

def paired_bootstrap_ci(ratios: Sequence[float], seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(ratios, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = rng.choice(arr, size=(2000, arr.size), replace=True)
    meds = np.median(boots, axis=1)
    return float(np.median(arr)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def run_gpu_benchmark_suite(args: argparse.Namespace) -> Dict[str, object]:
    check(torch.cuda.is_available(), "cuda_required_for_run_gpu")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    check(cc == (8, 6) and "3080" in gpu_name, f"expected_ampere_sm86_got_{cc}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thresh_u8 = (20, 89, 173)

    verdict: Dict[str, object] = {
        "gpu_name": gpu_name,
        "compute_cap": f"sm_{cc[0]}{cc[1]}",
        "torch_version": torch.__version__,
        "seed": args.seed,
        "training_shootout": {},
        "kernel_audit": {},
        "latency_benchmarks": [],
        "siliquant_a16_bridge": {},
    }

    with torch.cuda.device(device):
        # 1) Training Shootout on selected dataset(s)
        datasets_to_run: List[Tuple[str, Tuple[torch.Tensor, ...]]] = []
        if args.dataset in ("synthetic", "both"):
            datasets_to_run.append(("synthetic_boolean_mix", make_synthetic_boolean_mix(seed=args.seed)))
        if args.dataset in ("fashion_mnist", "both"):
            fm = load_fashion_mnist(out_dir / "data" / "fashion_mnist", seed=args.seed, allow_download=not args.offline)
            if fm is not None:
                datasets_to_run.append(("fashion_mnist", fm))
            else:
                raise VerificationError("fashion_mnist_unavailable")

        primary_wht3_model: Optional[SpectralLOP3Net] = None
        primary_mlp: Optional[BaselineFP16MLP] = None
        primary_test_img_u8: Optional[torch.Tensor] = None
        primary_test_y: Optional[torch.Tensor] = None

        for ds_name, (x_fit_u8, y_fit, x_val_u8, y_val, x_te_u8, y_te) in datasets_to_run:
            xf_g, yf_g = x_fit_u8.to(device), y_fit.to(device)
            xv_g, yv_g = x_val_u8.to(device), y_val.to(device)
            xt_g, yt_g = x_te_u8.to(device), y_te.to(device)

            x_fit_bin = encode_thermometer_u8(xf_g, thresh_u8)
            x_val_bin = encode_thermometer_u8(xv_g, thresh_u8)
            x_te_bin = encode_thermometer_u8(xt_g, thresh_u8)

            stds = x_fit_bin.std(dim=0).cpu().numpy()
            active_ids = np.nonzero(stds > 0.05)[0]
            if active_ids.size < 16:
                active_ids = np.arange(x_fit_bin.shape[1], dtype=np.int64)

            ds_res: Dict[str, object] = {}
            epochs_lop3 = args.epochs if ds_name == "fashion_mnist" else min(args.epochs, 60)
            modes = ("wht3",) if args.load_control else ("raw_tt", "wht3", "even_a16")
            for arm_mode in modes:
                print(ds_name, args.seed, arm_mode, flush=True)
                m, stats = train_lop3_arm(
                    mode=arm_mode,
                    x_fit_bin=x_fit_bin, y_fit=yf_g,
                    x_val_bin=x_val_bin, y_val=yv_g,
                    x_te_bin=x_te_bin, y_te=yt_g,
                    active_ids=active_ids,
                    num_branches=args.branches,
                    width=args.width,
                    depth=args.depth,
                    votes_per_class=args.votes,
                    epochs=epochs_lop3,
                    batch_size=512,
                    lr=0.025,
                    seed=args.seed,
                    device=device,
                )
                ds_res[arm_mode] = stats
                print(stats["test_disc_acc"], flush=True)
                if arm_mode == "wht3":
                    primary_wht3_model = m.cpu()
                    primary_test_img_u8 = x_te_u8.clone()
                    primary_test_y = y_te.clone()

            mlp_m, mlp_stats = train_fp16_mlp(
                xf_g, yf_g, xt_g, yt_g,
                hidden=(64, 32), epochs=min(35, epochs_lop3), batch_size=512, seed=args.seed, device=device,
            )
            ds_res["fp16_mlp_64_32"] = mlp_stats
            primary_mlp = mlp_m
            verdict["training_shootout"][ds_name] = ds_res

            del xf_g, yf_g, xv_g, yv_g, xt_g, yt_g, x_fit_bin, x_val_bin, x_te_bin
            torch.cuda.empty_cache()

        if args.training_only:
            return verdict
        check(primary_wht3_model is not None and primary_mlp is not None, "primary_models_built")
        used_feats = primary_wht3_model.used_input_features()
        compact_map = {int(f): idx for idx, f in enumerate(used_feats.tolist())}
        feat_map_arr = np.full(primary_wht3_model.in_dim, -1, dtype=np.int32)
        for orig_f, comp_f in compact_map.items():
            feat_map_arr[orig_f] = comp_f

        # 2) Compile & Audit Bare-Metal sm_86 CUDA Foundry
        cuda_src, acc_bits, idx_bits = generate_sm86_foundry_cuda(primary_wht3_model, compact_map=compact_map)
        audit = compile_and_audit_sm86_cuda(cuda_src, out_dir / "compiled_sm86")
        audit["full_in_dim"] = primary_wht3_model.in_dim
        audit["compact_in_dim"] = len(compact_map)
        audit["compaction_ratio_x"] = round(primary_wht3_model.in_dim / max(len(compact_map), 1), 3)
        verdict["kernel_audit"] = {k: v for k, v in audit.items() if not k.endswith("_path")}

        lib = ctypes.CDLL(audit["so_path"])
        lib.bench_pack_baseline_ms.restype = ctypes.c_float
        lib.bench_pack_ballot_ms.restype = ctypes.c_float
        lib.bench_lop3_u8_ms.restype = ctypes.c_float
        lib.bench_lop3_e2e_fused_sequence_ms.restype = ctypes.c_float
        lib.bench_siliquant_a16_bridge_ms.restype = ctypes.c_float
        lib.bench_cublas_mlp_ms.restype = ctypes.c_float
        lib.cublas_mlp_create.restype = ctypes.c_void_p

        d_feat_map = torch.from_numpy(feat_map_arr).to(device)
        out_in_dim = len(compact_map)

        # 3) Exact Bit-for-Bit Vote & Tail Verification (Kill on 1 mismatch!)
        # Test full test set + tail sizes {1, 31, 32, 33, 1023, 1024, 1025}
        tail_checks = list(range(1, 65)) + [511, 1023, 1024, 1025, 2049, 4097, int(primary_test_img_u8.shape[0])]
        verdict["kernel_audit"]["tails"] = tail_checks
        total_votes_checked = 0
        total_preds_checked = 0
        for n_chk in tail_checks:
            if n_chk <= primary_test_img_u8.shape[0]:
                sub_u8 = primary_test_img_u8[:n_chk].contiguous().to(device)
            else:
                reps = (n_chk + primary_test_img_u8.shape[0] - 1) // primary_test_img_u8.shape[0]
                sub_u8 = primary_test_img_u8.repeat(reps, 1)[:n_chk].contiguous().to(device)
            n_words = (n_chk + 31) // 32
            n_warps = (n_words + 31) // 32
            d_swar_comp = torch.zeros((n_warps, out_in_dim, 32), dtype=torch.int32, device=device)
            d_votes = torch.zeros((n_chk, 10), dtype=torch.int16, device=device)
            d_pbits = torch.zeros((idx_bits, n_words), dtype=torch.int32, device=device)

            lib.bench_pack_ballot_ms(
                ctypes.c_void_p(sub_u8.data_ptr()),
                ctypes.c_void_p(d_swar_comp.data_ptr()),
                ctypes.c_void_p(d_feat_map.data_ptr()),
                ctypes.c_int(1), ctypes.c_int(n_chk), ctypes.c_int(784), ctypes.c_int(3),
                ctypes.c_int(out_in_dim),
                ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                ctypes.c_int(0), ctypes.c_int(1),
            )
            lib.run_lop3_compact_votes(
                ctypes.c_void_p(d_swar_comp.data_ptr()),
                ctypes.c_void_p(d_votes.data_ptr()),
                ctypes.c_void_p(d_pbits.data_ptr()),
                ctypes.c_int(n_words), ctypes.c_int(n_chk),
            )
            # Compare against PyTorch exact discrete oracle
            x_bin_ref = encode_thermometer_u8(sub_u8, thresh_u8).to(torch.uint8)
            votes_ref = primary_wht3_model.to(device).forward_discrete_votes(x_bin_ref).cpu().numpy()
            votes_gpu = d_votes.cpu().numpy().astype(np.int32)
            check(bool(np.array_equal(votes_gpu, votes_ref)), f"bit_exact_votes_mismatch_N{n_chk}")

            # Verify bit-sliced argmax predictions (strict > keeps lowest class ID on tie!)
            pbits_np = d_pbits.cpu().numpy().astype(np.uint32)
            pred_gpu = np.zeros(n_words * 32, dtype=np.uint8)
            for lane in range(32):
                cls = np.zeros(n_words, dtype=np.uint8)
                for k_b in range(idx_bits):
                    cls |= (((pbits_np[k_b] >> lane) & 1) << k_b).astype(np.uint8)
                pred_gpu[lane::32] = cls
            pred_gpu = pred_gpu[:n_chk]
            pred_ref = votes_ref.argmax(axis=1).astype(np.uint8)
            check(bool(np.array_equal(pred_gpu, pred_ref)), f"bit_exact_pred_mismatch_N{n_chk}")
            # Check the actual timed byte outputs, including ties and the tail.
            for variant in (1, 3):
                output = torch.full((n_chk + 32,), 255, dtype=torch.uint8, device=device)
                lib.bench_lop3_u8_ms(ctypes.c_void_p(d_swar_comp.data_ptr()),
                                    ctypes.c_void_p(output.data_ptr()), variant,
                                    n_words, n_chk, 0, 1)
                got = output.cpu().numpy()
                check(np.array_equal(got[:n_chk], pred_ref) and np.all(got[n_chk:] == 255),
                      f"byte_output_mode{variant}_N{n_chk}")
            total_votes_checked += int(votes_ref.size)
            total_preds_checked += int(n_chk)

            # Also verify uncompacted baseline packer == uncompacted ballot packer bit-for-bit
            d_sw_base = torch.zeros((n_warps, primary_wht3_model.in_dim, 32), dtype=torch.int32, device=device)
            d_sw_bal = torch.zeros((n_warps, primary_wht3_model.in_dim, 32), dtype=torch.int32, device=device)
            lib.bench_pack_baseline_ms(
                ctypes.c_void_p(sub_u8.data_ptr()), ctypes.c_void_p(d_sw_base.data_ptr()),
                ctypes.c_int(n_chk), ctypes.c_int(784), ctypes.c_int(3),
                ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                ctypes.c_int(0), ctypes.c_int(1),
            )
            lib.bench_pack_ballot_ms(
                ctypes.c_void_p(sub_u8.data_ptr()), ctypes.c_void_p(d_sw_bal.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_int(0),
                ctypes.c_int(n_chk), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(primary_wht3_model.in_dim),
                ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                ctypes.c_int(0), ctypes.c_int(1),
            )
            check(torch.equal(d_sw_bal[:, used_feats, :], d_swar_comp), "compact_planes")
            check(bool(torch.equal(d_sw_base, d_sw_bal)), f"packer_baseline_vs_ballot_exact_N{n_chk}")

        primary_wht3_model.cpu()
        verdict["kernel_audit"]["bit_exact_votes_verified"] = total_votes_checked
        verdict["kernel_audit"]["bit_exact_preds_verified"] = total_preds_checked

        # 4) Verify & Benchmark Zero-Unpack SiliQuant A16 Syndrome-Fiber -> LOP3 Router
        # Exhaustive 65,536 low-bit pattern verification!
        expand = np.array([sum(((v >> i) & 1) << (4 * i) for i in range(8)) for v in range(256)], dtype=np.uint32)
        all_v = np.arange(65536, dtype=np.uint32)
        # Mix non-zero upper nibble bits too so 0x28 masking is exercised on real nibbles!
        a16_host = np.stack([
            expand[all_v & 0xFF] | np.uint32(0xA642E824),
            expand[all_v >> 8] | np.uint32(0xC2846A42),
        ], axis=1).astype(np.uint32)
        ref_r0, ref_r1, ref_synd = host_a16_syndrome_router_ref(a16_host)
        d_a16 = torch.from_numpy(a16_host.view(np.int32)).to(device)
        d_r0 = torch.zeros(65536 // 32, dtype=torch.int32, device=device)
        d_r1 = torch.zeros(65536 // 32, dtype=torch.int32, device=device)
        d_synd = torch.zeros(65536, dtype=torch.uint8, device=device)
        check(np.array_equal(np.bincount(ref_synd), np.full(32, 2048)), "syndrome_fibers")
        ms_a16_65k = float(lib.bench_siliquant_a16_bridge_ms(
            ctypes.c_void_p(d_a16.data_ptr()), ctypes.c_void_p(d_r0.data_ptr()),
            ctypes.c_void_p(d_r1.data_ptr()), ctypes.c_void_p(d_synd.data_ptr()),
            ctypes.c_int(65536), ctypes.c_int(20), ctypes.c_int(100),
        ))
        check(bool(np.array_equal(d_synd.cpu().numpy(), ref_synd)), "a16_gpu_syndrome_65536_exact")
        check(bool(np.array_equal(d_r0.cpu().numpy().view(np.uint32), ref_r0)), "a16_gpu_route_b0_65536_exact")
        check(bool(np.array_equal(d_r1.cpu().numpy().view(np.uint32), ref_r1)), "a16_gpu_route_b1_65536_exact")
        # Benchmark pure zero-synd-dump mode at 262,144 A16 blocks
        d_a16_262k = d_a16.repeat(4, 1).contiguous()
        d_r0_262k = torch.zeros(262144 // 32, dtype=torch.int32, device=device)
        d_r1_262k = torch.zeros(262144 // 32, dtype=torch.int32, device=device)
        ms_a16_262k = float(lib.bench_siliquant_a16_bridge_ms(
            ctypes.c_void_p(d_a16_262k.data_ptr()), ctypes.c_void_p(d_r0_262k.data_ptr()),
            ctypes.c_void_p(d_r1_262k.data_ptr()), ctypes.c_void_p(0),
            ctypes.c_int(262144), ctypes.c_int(30), ctypes.c_int(200),
        ))
        verdict["siliquant_a16_bridge"] = {
            "exhaustive_65536_bit_exact": True,
            "lat_65536_us": round(ms_a16_65k * 1000.0, 2),
            "lat_262144_us": round(ms_a16_262k * 1000.0, 2),
            "throughput_262144_Mblocks_per_s": round(262144.0 / (ms_a16_262k * 1e-3) / 1e6, 2),
        }
        del d_a16, d_a16_262k, d_r0, d_r1, d_synd, d_r0_262k, d_r1_262k

        # 5) Honest End-to-End Pack-Cost-Charged Benchmark Across Batch Sizes!
        w1 = primary_mlp.fc1.weight.detach().half().contiguous()
        b1 = primary_mlp.fc1.bias.detach().half().contiguous()
        w2 = primary_mlp.fc2.weight.detach().half().contiguous()
        b2 = primary_mlp.fc2.bias.detach().half().contiguous()
        w3 = primary_mlp.fc3.weight.detach().half().contiguous()
        b3 = primary_mlp.fc3.bias.detach().half().contiguous()
        h1, h2 = primary_mlp.hidden
        cpp_mlp = lib.cublas_mlp_create(
            ctypes.c_int(784), ctypes.c_int(h1), ctypes.c_int(h2),
            ctypes.c_void_p(w1.data_ptr()), ctypes.c_void_p(b1.data_ptr()),
            ctypes.c_void_p(w2.data_ptr()), ctypes.c_void_p(b2.data_ptr()),
            ctypes.c_void_p(w3.data_ptr()), ctypes.c_void_p(b3.data_ptr()),
        )

        batches = [1024, 4096, 10016, 65536, 262144]
        n_trials = args.trials
        try:
            for b in batches:
                n_words = (b + 31) // 32
                n_warps = (n_words + 31) // 32
                d_img = torch.randint(0, 256, (b, 784), dtype=torch.uint8, device=device)
                d_swar_full = torch.zeros((n_warps, primary_wht3_model.in_dim, 32), dtype=torch.int32, device=device)
                d_swar_comp = torch.zeros((n_warps, out_in_dim, 32), dtype=torch.int32, device=device)
                d_out_u8 = torch.zeros(b, dtype=torch.uint8, device=device)

                d_fp16 = torch.randn((b, 784), dtype=torch.float16, device=device)
                d_a1 = torch.empty((b, h1), dtype=torch.float16, device=device)
                d_a2 = torch.empty((b, h2), dtype=torch.float16, device=device)
                d_log = torch.empty((b, 10), dtype=torch.float16, device=device)
                d_pred_fp = torch.empty(b, dtype=torch.uint8, device=device)

                t_pack_base, t_pack_bal, t_pack_comp = [], [], []
                t_lop3_comp, t_e2e_base, t_e2e_bal, t_e2e_comp, t_e2e_chain2, t_fp16 = [], [], [], [], [], []
                iters_inner = 20 if b >= 65536 else 50
                cached_kernel, cached_e2e = [], []
                for _ in range(n_trials):
                    t_pack_base.append(1000.0 * float(lib.bench_pack_baseline_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_full.data_ptr()),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_pack_bal.append(1000.0 * float(lib.bench_pack_ballot_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_full.data_ptr()),
                        ctypes.c_void_p(0), ctypes.c_int(0), ctypes.c_int(b), ctypes.c_int(784),
                        ctypes.c_int(3), ctypes.c_int(primary_wht3_model.in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_pack_comp.append(1000.0 * float(lib.bench_pack_ballot_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_comp.data_ptr()),
                        ctypes.c_void_p(d_feat_map.data_ptr()), ctypes.c_int(1), ctypes.c_int(b), ctypes.c_int(784),
                        ctypes.c_int(3), ctypes.c_int(out_in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_lop3_comp.append(1000.0 * float(lib.bench_lop3_u8_ms(
                        ctypes.c_void_p(d_swar_comp.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(1), ctypes.c_int(n_words), ctypes.c_int(b), ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_e2e_base.append(1000.0 * float(lib.bench_lop3_e2e_fused_sequence_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_full.data_ptr()),
                        ctypes.c_void_p(0), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(primary_wht3_model.in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_e2e_bal.append(1000.0 * float(lib.bench_lop3_e2e_fused_sequence_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_full.data_ptr()),
                        ctypes.c_void_p(0), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(1), ctypes.c_int(0), ctypes.c_int(0),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(primary_wht3_model.in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_e2e_comp.append(1000.0 * float(lib.bench_lop3_e2e_fused_sequence_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_comp.data_ptr()),
                        ctypes.c_void_p(d_feat_map.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(1), ctypes.c_int(1), ctypes.c_int(0),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(out_in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_e2e_chain2.append(1000.0 * float(lib.bench_lop3_e2e_fused_sequence_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_comp.data_ptr()),
                        ctypes.c_void_p(d_feat_map.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(1), ctypes.c_int(1), ctypes.c_int(1),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(out_in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    t_fp16.append(1000.0 * float(lib.bench_cublas_mlp_ms(
                        ctypes.c_void_p(cpp_mlp), ctypes.c_void_p(d_fp16.data_ptr()),
                        ctypes.c_void_p(d_a1.data_ptr()), ctypes.c_void_p(d_a2.data_ptr()),
                        ctypes.c_void_p(d_log.data_ptr()), ctypes.c_void_p(d_pred_fp.data_ptr()),
                        ctypes.c_int(b), ctypes.c_int(5), ctypes.c_int(iters_inner))))

                    cached_kernel.append(1000.0 * float(lib.bench_lop3_u8_ms(
                        ctypes.c_void_p(d_swar_comp.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(3), ctypes.c_int(n_words), ctypes.c_int(b), ctypes.c_int(5), ctypes.c_int(iters_inner))))
                    cached_e2e.append(1000.0 * float(lib.bench_lop3_e2e_fused_sequence_ms(
                        ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_comp.data_ptr()),
                        ctypes.c_void_p(d_feat_map.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                        ctypes.c_int(1), ctypes.c_int(1), ctypes.c_int(3),
                        ctypes.c_int(b), ctypes.c_int(784), ctypes.c_int(3), ctypes.c_int(out_in_dim),
                        ctypes.c_uint8(thresh_u8[0]), ctypes.c_uint8(thresh_u8[1]), ctypes.c_uint8(thresh_u8[2]),
                        ctypes.c_int(5), ctypes.c_int(iters_inner))))

                sp_med, sp_lo, sp_hi = paired_bootstrap_ci([f / c for f, c in zip(t_fp16, t_e2e_comp)])
                pk_med, pk_lo, pk_hi = paired_bootstrap_ci([o / n for o, n in zip(t_pack_base, t_pack_comp)])
                row = {
                    "batch": b,
                    "trials_us": dict(pack_base=t_pack_base, pack=t_pack_comp, kernel=t_lop3_comp,
                                      e2e=t_e2e_comp, fp16=t_fp16, cached_kernel=cached_kernel,
                                      cached_e2e=cached_e2e),
                    "cached_kernel_us": float(np.median(cached_kernel)),
                    "cached_e2e_us": float(np.median(cached_e2e)),
                    "cached_vs_fp16": paired_bootstrap_ci(np.divide(t_fp16, cached_e2e)),
                    "volatile_over_cached_kernel": paired_bootstrap_ci(np.divide(t_lop3_comp, cached_kernel)),
                    "speed_pass": sp_lo > 1.10 and pk_med >= 2.0,
                    "pack_baseline_us": round(float(np.median(t_pack_base)), 2),
                    "pack_ballot_full_us": round(float(np.median(t_pack_bal)), 2),
                    "pack_ballot_compact_us": round(float(np.median(t_pack_comp)), 2),
                    "packer_speedup_med_ci95": [round(pk_med, 3), round(pk_lo, 3), round(pk_hi, 3)],
                    "lop3_prepacked_u8_us": round(float(np.median(t_lop3_comp)), 2),
                    "e2e_baseline_us": round(float(np.median(t_e2e_base)), 2),
                    "e2e_ballot_full_us": round(float(np.median(t_e2e_bal)), 2),
                    "e2e_ballot_compact_us": round(float(np.median(t_e2e_comp)), 2),
                    "e2e_chain2_compact_us": round(float(np.median(t_e2e_chain2)), 2),
                    "cublas_fp16_64_32_us": round(float(np.median(t_fp16)), 2),
                    "e2e_compact_vs_fp16_med_ci95": [round(sp_med, 3), round(sp_lo, 3), round(sp_hi, 3)],
                }
                check(all(math.isfinite(x) and x > 0 for trial in row["trials_us"].values()
                          for x in trial), "invalid_timing")
                print(b, row["e2e_ballot_compact_us"], row["cublas_fp16_64_32_us"], flush=True)
                verdict["latency_benchmarks"].append(row)
                if b == 262144:
                    # Sustained, separate energy window for the original two kernels.
                    with NvidiaSmiPowerMonitor(0.1) as power:
                        iters = 8192
                        ms = lib.bench_lop3_e2e_fused_sequence_ms(
                            ctypes.c_void_p(d_img.data_ptr()), ctypes.c_void_p(d_swar_comp.data_ptr()),
                            ctypes.c_void_p(d_feat_map.data_ptr()), ctypes.c_void_p(d_out_u8.data_ptr()),
                            1, 1, 0, b, 784, 3, out_in_dim,
                            ctypes.c_uint8(20), ctypes.c_uint8(89), ctypes.c_uint8(173), 0, iters)
                    power_report = power.summary()
                    joules = power_report["energy_j_run"]
                    power_report.update(samples=b*iters, gpu_ms_per_batch=ms,
                                        energy_j_per_sample=joules/(b*iters),
                                        samples_per_j=b*iters/joules)
                    verdict["inference_power"] = power_report
                    save(out_dir / "inference_trace.json", power.trace)
                del d_img, d_swar_full, d_swar_comp, d_out_u8, d_fp16, d_a1, d_a2, d_log, d_pred_fp
                torch.cuda.empty_cache()
        finally:
            lib.cublas_mlp_destroy(ctypes.c_void_p(cpp_mlp))

        del d_feat_map, primary_mlp, w1, b1, w2, b2, w3, b3
        torch.cuda.empty_cache()

    return verdict


def save(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def measured_run(args):
    import gc
    out = Path(args.out_dir)
    with NvidiaSmiPowerMonitor() as monitor:
        report = run_gpu_benchmark_suite(args)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    report["telemetry"] = monitor.summary()
    report["telemetry"].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               exit_vram_bytes=torch.cuda.memory_allocated())
    save(out / f"trace_{args.seed}.json", monitor.trace)
    save(out / f"seed_{args.seed}.json", report)
    if not args.training_only and not args.load_control:
        save(out / "STAGE1_VERDICT.json", report)
    return report


# ============================================================================
# Section 8: CPU-Only Self-Test & sm_86 NVCC Static Audit
# ============================================================================

def run_cpu_selftest(args: argparse.Namespace) -> Dict[str, object]:
    """CPU-only verification (ZERO GPU touched):
      1) Quick synthetic training test across raw_tt vs wht3 vs even_a16
      2) Verify Even-A16 arm exports 0 cubic gates & exact Parseval=64 on all gates
      3) Verify host SiliQuant A16 syndrome -> LOP3 router oracle on 256 samples
      4) If --check-nvcc: compile generated sm_86 CUDA library via nvcc and audit
         ptxas zero-spill + cuobjdump SASS LOP3.LUT / VOTE.BALLOT / POPC counts!
    """
    device = torch.device("cpu")
    x_fit_u8, y_fit, x_val_u8, y_val, x_te_u8, y_te = make_synthetic_boolean_mix(
        n_train=1024, n_val=256, n_test=256, seed=args.seed
    )
    thresh_u8 = (20, 89, 173)
    xf = encode_thermometer_u8(x_fit_u8, thresh_u8)
    xv = encode_thermometer_u8(x_val_u8, thresh_u8)
    xt = encode_thermometer_u8(x_te_u8, thresh_u8)
    active_ids = np.nonzero(xf.std(dim=0).numpy() > 0.05)[0]

    arms = {}
    wht3_model = None
    for mode in ("raw_tt", "wht3", "even_a16"):
        m, st = train_lop3_arm(
            mode=mode,
            x_fit_bin=xf, y_fit=y_fit, x_val_bin=xv, y_val=y_val, x_te_bin=xt, y_te=y_te,
            active_ids=active_ids, num_branches=4, width=24, depth=3, votes_per_class=3,
            epochs=4, batch_size=256, lr=0.04, seed=args.seed, device=device,
        )
        arms[mode] = st
        if mode == "wht3":
            wht3_model = m

    # Host A16 router check
    rng = np.random.default_rng(7)
    a16_sample = rng.integers(0, 2**32, size=(256, 2), dtype=np.uint32)
    r0, r1, synd = host_a16_syndrome_router_ref(a16_sample)
    check(r0.shape == (8,) and r1.shape == (8,) and synd.shape == (256,), "a16_host_shapes")
    check(int(synd.max()) <= 31, "a16_syndrome_5bit_range")

    result: Dict[str, object] = {
        "selftest_mode": "cpu_only_zero_gpu",
        "toy_arms": arms,
        "a16_host_router_words": int(r0.size),
    }

    if args.check_nvcc:
        check(wht3_model is not None, "wht3_model_exists")
        used = wht3_model.used_input_features()
        cmap = {int(f): idx for idx, f in enumerate(used.tolist())}
        cuda_src, acc_bits, idx_bits = generate_sm86_foundry_cuda(wht3_model, compact_map=cmap)
        with tempfile.TemporaryDirectory(prefix="nvcc_audit_") as td:
            audit = compile_and_audit_sm86_cuda(cuda_src, Path(td))
            audit["acc_bits"] = acc_bits
            audit["idx_bits"] = idx_bits
            audit["compact_in_dim"] = len(cmap)
            audit["full_in_dim"] = wht3_model.in_dim
            result["nvcc_sm86_static_audit"] = audit

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-selftest", action="store_true", help="Run CPU-only self-test (zero GPU)")
    parser.add_argument("--check-nvcc", action="store_true", help="Compile & SASS-audit sm_86 CUDA on CPU")
    parser.add_argument("--run-gpu", action="store_true", help="Run live RTX 3080 benchmark suite")
    parser.add_argument("--dataset", choices=("synthetic", "fashion_mnist", "both"), default="both")
    parser.add_argument("--load-control", action="store_true", help="Only train the Walsh arm and FP16")
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Skip downloading Fashion-MNIST if uncached")
    parser.add_argument("--out-dir", type=str, default="./results")
    parser.add_argument("--branches", type=int, default=16)
    parser.add_argument("--width", type=int, default=60)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--votes", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.cpu_selftest:
        res = run_cpu_selftest(args)
        print(json.dumps(res, indent=2, sort_keys=True))
        return
    if args.run_gpu:
        res = measured_run(args)
        print(json.dumps(res, indent=2, sort_keys=True))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
