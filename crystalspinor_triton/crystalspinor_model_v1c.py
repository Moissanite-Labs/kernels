"""fused benchmark fused training and quantized inference, with explicit recurrent stores."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from typing import Literal

from triton_crystalspinor_kernels import (
    FEEDBACK, LSB, NEAREST, Q411, TRUNCATE, ewald_delta_triton, pcs_wy_scan_triton,
    q115, q411, _q115_row_scale, _q411_store,
)


def stereographic_to_s2(xy: torch.Tensor) -> torch.Tensor:
    """Rational inverse stereographic projection R^{2m} -> (S^2)^m subset R^{3m}.

    Maps (a, b) -> (2a, 2b, 1 - a^2 - b^2) / (1 + a^2 + b^2).
    Properties:
      - Exact unit norm ||s_c||_2 == 1 identically (zero sqrt, exact over Q!).
      - Exact crest bound S_act <= sqrt(3) on (S^2)^m.
      - Globally 2-Lipschitz everywhere on R^2 (||D Phi||_2 = 2/(1 + r^2) <= 2),
        eliminating the 1/||v|| -> inf Lipschitz pole of raw 3D normalization v/||v||!
    """
    if xy.shape[-1] % 2 != 0:
        raise ValueError(f"Expected last dim divisible by 2, got {xy.shape[-1]}")
    orig = xy.shape
    pairs = xy.reshape(*orig[:-1], -1, 2)
    a = pairs[..., 0]
    b = pairs[..., 1]
    r_sq = a * a + b * b
    denom = 1.0 + r_sq
    sx = (2.0 * a) / denom
    sy = (2.0 * b) / denom
    sz = (1.0 - r_sq) / denom
    return torch.stack((sx, sy, sz), dim=-1).reshape(*orig[:-1], -1)


def project_product_s2(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project (..., 3*m) tensor onto product of unit 2-spheres (S^2)^m.

    Zero vectors deterministically map to +e_z = (0, 0, 1) so every spin
    channel stays strictly on S^2 with ||s_c||_2 == 1 and S_act <= sqrt(3).
    """
    if x.shape[-1] % 3 != 0:
        raise ValueError(f"Expected last dim divisible by 3, got {x.shape[-1]}")
    orig_shape = x.shape
    v = x.reshape(*orig_shape[:-1], -1, 3)
    norm_sq = (v * v).sum(dim=-1, keepdim=True)
    deg = norm_sq <= (eps * eps)
    # Replace degenerate zero vectors before sqrt so backward gradient stays finite.
    fallback = torch.zeros_like(v)
    fallback[..., 2] = 1.0
    v_safe = torch.where(deg, fallback, v)
    v_unit = v_safe / torch.sqrt((v_safe * v_safe).sum(dim=-1, keepdim=True))
    return v_unit.reshape(orig_shape)


def project_unit_sphere(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project (..., d) tensor onto unit sphere S^{d-1} with safe zero fallback."""
    norm_sq = (x * x).sum(dim=-1, keepdim=True)
    deg = norm_sq <= (eps * eps)
    fallback = torch.zeros_like(x)
    fallback[..., 0] = 1.0
    x_safe = torch.where(deg, fallback, x)
    return x_safe / torch.sqrt((x_safe * x_safe).sum(dim=-1, keepdim=True))


class IsometricExitHead(nn.Module):
    """Exact orthogonal exit rotation decoupling contractive workspace from readout.

    Modes:
      - 'block_so3': independent SO(3) Cayley rotation per spinor channel (3x3 skew-sym).
                     Strictly preserves (S^2)^m AND S_act <= sqrt(3) at the exit!
      - 'global_cayley': full O(3m) Cayley transform Q = (I - A)(I + A)^{-1}, A = -A^T.
                         Strictly preserves local_bank norm (kappa == 1.0, zero kick amplification).
    """

    def __init__(self, n_spins: int, mode: Literal["block_so3", "global_cayley"] = "block_so3") -> None:
        super().__init__()
        if mode not in ("block_so3", "global_cayley"):
            raise ValueError(f"Unsupported exit mode: {mode}")
        self.n_spins = n_spins
        self.dim = 3 * n_spins
        self.mode = mode
        if mode == "block_so3":
            # 3 skew-symmetric parameters per spinor channel (so(3) Lie algebra)
            self.omega = nn.Parameter(torch.zeros(n_spins, 3))
        else:
            # Strict upper-triangular generator of so(3m)
            self.skew_raw = nn.Parameter(torch.zeros(self.dim, self.dim))

    def rotation_matrix(self) -> torch.Tensor:
        """Return exact orthogonal matrix: (M, 3, 3) for block_so3 or (3M, 3M) for global_cayley."""
        if self.mode == "block_so3":
            wx, wy, wz = self.omega[:, 0], self.omega[:, 1], self.omega[:, 2]
            zeros = torch.zeros_like(wx)
            # Skew-symmetric A = [omega]_x
            row0 = torch.stack((zeros, -wz, wy), dim=-1)
            row1 = torch.stack((wz, zeros, -wx), dim=-1)
            row2 = torch.stack((-wy, wx, zeros), dim=-1)
            a_mat = torch.stack((row0, row1, row2), dim=-2)  # (M, 3, 3)
            eye3 = torch.eye(3, dtype=self.omega.dtype, device=self.omega.device).unsqueeze(0)
            # Cayley transform: (I + A)^{-1} (I - A) in SO(3) (exact, det == +1)
            return torch.linalg.solve(eye3 + a_mat, eye3 - a_mat)
        a_mat = 0.5 * (self.skew_raw - self.skew_raw.transpose(-1, -2))
        eye_d = torch.eye(self.dim, dtype=a_mat.dtype, device=a_mat.device)
        return torch.linalg.solve(eye_d + a_mat, eye_d - a_mat)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        q = self.rotation_matrix()
        if self.mode == "block_so3":
            orig = s.shape
            sv = s.reshape(*orig[:-1], self.n_spins, 3)
            out = torch.einsum("...mi,mji->...mj", sv, q)
            return out.reshape(orig)
        return torch.matmul(s, q.transpose(-1, -2))


@dataclass
class CrystalSpinorConfig:
    vocab_size: int = 256
    n_spins: int = 64              # d_model = 3 * n_spins = 192
    n_layers: int = 2              # physical recurrent layers
    n_loops: int = 4               # autonomous fixed-point iterations
    ewald_heads: int = 4           # Causal O(1) Ewald orthogonal memory heads
    ewald_dk: int = 32             # Ewald key dimension per head (capacity ceiling)
    ffn_spins: int = 128           # Product-sphere FFN spinor channels (384 dims)
    chunk_size: int = 16           # Compact-WY chunk length
    dt: float = 0.5                # PCS-WY step size (zero CFL limit)
    enable_precession: bool = True # False => gamma_prec == 0 ablation
    enable_ewald: bool = True      # False => Local-LLG ablation (no Ewald)
    exit_mode: Literal["block_so3", "global_cayley"] = "block_so3"
    logit_scale: float = 8.0       # Fixed geometric logit scale (no LayerNorm!)

    @property
    def d_model(self) -> int:
        return 3 * self.n_spins

    @property
    def ewald_dv(self) -> int:
        if self.d_model % self.ewald_heads != 0:
            raise ValueError("d_model must be divisible by ewald_heads")
        return self.d_model // self.ewald_heads


class CrystalSpinorBlock(nn.Module):
    """Single autonomous CrystalSpinor-0 layer: PCS-WY + Causal O(1) Ewald + (S^2)^m Mixer.

    Initialises the projections shared by the benchmark arms.
    """

    def __init__(self, cfg: CrystalSpinorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        m = cfg.n_spins

        # 1. Causal O(1) Ewald orthogonal memory projections
        self.enable_ewald = cfg.enable_ewald
        if self.enable_ewald:
            self.ewald_k = nn.Linear(d, cfg.ewald_heads * cfg.ewald_dk, bias=False)
            self.ewald_q = nn.Linear(d, cfg.ewald_heads * cfg.ewald_dk, bias=False)
            # Rational stereographic lift R^{2m} -> (S^2)^m: globally 2-Lipschitz, zero 3D pole!
            self.ewald_v = nn.Linear(d, 2 * m, bias=True)
            self.ewald_beta = nn.Linear(d, cfg.ewald_heads, bias=True)
            self.ewald_out = nn.Linear(d, 2 * m, bias=True)
            nn.init.constant_(self.ewald_beta.bias, -1.0)

        # 2. PCS-WY effective field H(s, ewald, x_anchor) + damping/precession generators
        self.field_from_state = nn.Linear(d, d, bias=True)
        self.field_from_anchor = nn.Linear(d, d, bias=False)
        if self.enable_ewald:
            self.field_from_ewald = nn.Linear(d, d, bias=False)
        # Per-spinor positive Gilbert damping alpha_G = softplus(raw) + 0.05
        self.alpha_proj = nn.Linear(d, m, bias=True)
        nn.init.constant_(self.alpha_proj.bias, -0.5)
        # Per-spinor gyromagnetic precession gamma_prec (disabled cleanly if enable_precession=False)
        self.enable_precession = cfg.enable_precession
        if self.enable_precession:
            self.gamma_proj = nn.Linear(d, m, bias=True)
            nn.init.normal_(self.gamma_proj.bias, mean=0.0, std=0.5)
        # Learnable initial spinor state on S^2 for t=0 boundary
        self.psi0_bloch = nn.Parameter(torch.tensor([[0.0, 0.0, 1.0]]).repeat(m, 1))

        # 3. Product-Sphere (S^2)^{ffn_spins} Channel Mixer via rational stereographic lift
        #    (zero LayerNorm/RMSNorm, globally bounded Lipschitz everywhere!)
        self.mix_up = nn.Linear(d, 2 * cfg.ffn_spins, bias=True)
        self.mix_down = nn.Linear(3 * cfg.ffn_spins, d, bias=True)
        self.mix_gate = nn.Parameter(torch.zeros(m, 1))


def benchmark_linear_q115(x, dim=None):
    """Linear scaling used by the historical benchmark."""
    positive = x.amax(dim=dim, keepdim=True).clamp_min(0) / (1 - LSB)
    negative = -x.amin(dim=dim, keepdim=True).clamp_max(0)
    required = torch.maximum(positive, negative)
    # Clamp only the zero/subnormal scale. x is FP32 or FP64 at every linear store.
    exponent = required.clamp_min(torch.finfo(x.dtype).tiny).log2().ceil()
    scale = torch.where(required == 0, 1.0, exponent.exp2())
    # log2 can round a value just above a power of two down to that power.
    scale = torch.where(required > scale, 2 * scale, scale)
    normalized = x / scale
    return q115(normalized) * scale, scale


def stable_beta(y, phi):
    """Real channels of 1 - exp(-y + i phi), including at odd multiples of pi."""
    radius = torch.exp(-y)
    sine, cosine = phi.sin(), phi.cos()
    # Use the complementary form for cos(phi) < 0, where it is well-conditioned.
    denominator = 1 + cosine.clamp_min(0)
    angular = torch.where(cosine >= 0, sine.square() / denominator, 1 - cosine)
    return torch.stack((-torch.expm1(-y) + radius * angular, -radius * sine), -1)


def lift(s):
    x, y, z = s.unbind(-1)
    north = z >= 0
    denom = (2 * (1 + torch.where(north, z, -z))).sqrt()
    large = denom * 0.5
    zero = torch.zeros_like(x)
    return torch.stack((torch.where(north, large, x / denom),
                        torch.where(north, zero, -y / denom),
                        torch.where(north, x / denom, large),
                        torch.where(north, y / denom, zero)), -1).unflatten(-1, (2, 2))


def hopf(psi):
    a, b, c, d = psi.flatten(-2).unbind(-1)
    upper, lower = a.square() + b.square(), c.square() + d.square()
    norm = upper + lower
    good = norm > 1e-30
    denom = torch.where(good, norm, 1)
    return torch.stack((2 * (a * c + b * d) / denom,
                        2 * (a * d - b * c) / denom,
                        torch.where(good, (upper - lower) / denom, 1)), -1)


def unit_spinor(psi):
    sq = psi.square().sum((-2, -1), keepdim=True)
    north = psi.new_tensor([[1., 0.], [0., 0.]])
    return torch.where(sq <= 1e-30, north, psi / sq.clamp_min(1e-30).sqrt())


def build_pcs_factors(field, alpha, gamma, dt=1.0):
    squared = field.square().sum(-1)
    zero = squared <= 1e-24
    norm = torch.where(zero, 1, squared).sqrt()
    size = torch.where(zero, 0, norm)
    direction = field / norm.unsqueeze(-1)
    pole = field.new_tensor((0, 0, 1))
    axis = torch.where(zero.unsqueeze(-1), pole, direction)
    # Match the original charts up to global phase, including at the equator.
    y = dt * alpha * size
    return lift(-axis), stable_beta(y, dt * gamma * size), torch.exp(-y)


def pcs_matrices(u, beta):
    """2x2 complex operators represented as a pair of real 2x2 matrices."""
    real, imag = u.unbind(-1)
    outer = real.unsqueeze(-1) * real.unsqueeze(-2) + imag.unsqueeze(-1) * imag.unsqueeze(-2)
    cross = imag.unsqueeze(-1) * real.unsqueeze(-2) - real.unsqueeze(-1) * imag.unsqueeze(-2)
    r, i = beta[..., 0, None, None], beta[..., 1, None, None]
    eye = torch.eye(2, dtype=u.dtype, device=u.device)
    return torch.stack((eye - (r * outer - i * cross), -(i * outer + r * cross)), -3)


def cmatrix_mul(left, right):
    ar, ai = left.unbind(-3)
    br, bi = right.unbind(-3)
    return torch.stack((ar @ br - ai @ bi, ar @ bi + ai @ br), -3)


def capply(matrix, spin):
    real, imag = matrix.unbind(-3)
    x, y = spin.unbind(-1)
    # Elementwise dot products avoid small GEMM dispatch in the event path.
    x, y = x.unsqueeze(-2), y.unsqueeze(-2)
    return torch.stack(((real * x - imag * y).sum(-1),
                        (real * y + imag * x).sum(-1)), -1)


def normalize_matrix(matrix):
    return matrix / matrix.square().sum((-3, -2, -1), keepdim=True).clamp_min(1e-30).sqrt()


def inclusive_prefix(values, axis, compose):
    """Work-efficient ordered scan. Batches all independent pairs at each tree level."""
    length = values[0].shape[axis]
    if length == 1:
        return values

    def select(items, start, end, stride):
        index = (slice(None),) * axis + (slice(start, end, stride),)
        return tuple(item[index] for item in items)

    paired = compose(select(values, 1, None, 2), select(values, 0, length - 1, 2))
    odd = inclusive_prefix(paired, axis, compose)
    count = (length - 1) // 2
    even_tail = compose(select(values, 2, None, 2), select(odd, 0, count, 1))
    interleaved = []
    for original, o, e in zip(values, odd, even_tail):
        evens = torch.cat((original.narrow(axis, 0, 1), e), axis)
        both = torch.stack((evens.narrow(axis, 0, length // 2), o), axis + 1).flatten(axis, axis + 1)
        interleaved.append(torch.cat((both, evens.narrow(axis, length // 2, 1)), axis) if length % 2 else both)
    return tuple(interleaved)


def pad_time(x, chunk_size):
    if chunk_size < 1 or x.shape[1] < 1:
        raise ValueError("Scan requires a positive chunk size and at least one event")
    pad = (-x.shape[1]) % chunk_size
    return torch.cat((x, x.new_zeros((x.shape[0], pad, *x.shape[2:]))), dim=1) if pad else x


def pcs_wy_scan_chunked(u, beta, psi0, chunk_size=16):
    """Apply the same WY products by composing real 2x2 PCS transfers directly."""
    length = u.shape[1]
    matrices = pcs_matrices(pad_time(u, chunk_size), pad_time(beta, chunk_size))
    matrices = matrices.unflatten(1, (-1, chunk_size))
    within, = inclusive_prefix((matrices,), 2, lambda a, b: (cmatrix_mul(a[0], b[0]),))
    ends = normalize_matrix(within[:, :, -1])
    starts, = inclusive_prefix((ends,), 1, lambda a, b: (normalize_matrix(cmatrix_mul(a[0], b[0])),))
    initial = psi0.unsqueeze(1)
    inputs = torch.cat((initial, unit_spinor(capply(starts[:, :-1], initial))), dim=1)
    path = capply(within, inputs.unsqueeze(2)).flatten(1, 2)[:, :length]
    return hopf(path), unit_spinor(path[:, -1])


def ewald_delta_chunked(key, query, value, beta, chunk_size=16, m0=None, alpha_recip=1.0):
    """Vectorized Compact-WY solves and an ordered affine prefix over chunk carries."""
    if not 0 < alpha_recip <= 1:
        raise ValueError("alpha_recip must lie in (0, 1]")
    length = key.shape[1]
    k, q, v, gate = (pad_time(x, chunk_size).unflatten(1, (-1, chunk_size)).transpose(2, 3)
                     for x in (key, query, value, beta.unsqueeze(-1)))
    decay = alpha_recip ** torch.arange(1, chunk_size + 1, device=k.device, dtype=k.dtype)
    v_unscaled = v / decay[:, None]
    eye = torch.eye(k.shape[-1], dtype=k.dtype, device=k.device)
    mask = torch.arange(chunk_size, device=k.device)
    lower = mask[:, None] > mask[None, :]
    gram = k @ k.transpose(-1, -2)
    # The diagonal is structurally one, and its value is ignored by the solver.
    coeff = torch.where(lower, gram * gate, 0)
    rhs = torch.cat((k, v_unscaled), dim=-1) * gate
    p, u = torch.linalg.solve_triangular(coeff, rhs, upper=False, unitriangular=True).split(
        (k.shape[-1], v.shape[-1]), dim=-1)
    kt = k.transpose(-1, -2)
    full_decay = decay[-1]
    transfer = full_decay * (eye - kt @ p)
    drive = full_decay * (kt @ u)
    if m0 is None:
        m0 = k.new_zeros((k.shape[0], k.shape[2], v.shape[-1], k.shape[-1]))
    initial = m0.transpose(-1, -2).unsqueeze(1)

    def compose(later, earlier):
        a, b = later
        c, d = earlier
        return a @ c, a @ d + b

    a, b = inclusive_prefix((transfer, drive), 1, compose)
    starts = torch.cat((initial, a[:, :-1] @ initial + b[:, :-1]), dim=1)
    read = torch.where(~lower.T, q @ kt, 0)
    out = decay[:, None] * (q @ starts + read @ (u - p @ starts))
    # Padded events are no-ops in the true state. Undo their pure decay.
    last = (a[:, -1:] @ initial + b[:, -1:]).squeeze(1) / alpha_recip ** ((-length) % chunk_size)
    return out.transpose(2, 3).flatten(1, 2)[:, :length], last.transpose(-1, -2)


def pcs_write(matrix, psi, mode=None, renormalize=False, audit=None):
    candidate = capply(matrix, psi)
    if renormalize:
        candidate = unit_spinor(candidate)
    if mode is None:
        return candidate
    stored = q115(candidate, mode)
    if audit is not None:
        audit("pcs_store", candidate, stored, LSB)
    return stored


def ewald_write(key, query, value, beta, bank, alpha_recip=1.0, mode=None, audit=None,
                read_before_write=False):
    prior = alpha_recip * bank
    error = value - (prior * key.unsqueeze(-2)).sum(-1)
    candidate = prior + (beta.unsqueeze(-1) * error).unsqueeze(-1) * key.unsqueeze(-2)
    stored = candidate if mode is None else q411(candidate)
    if mode is not None and audit is not None:
        audit("ewald_store", candidate, stored, Q411)
    read = bank if read_before_write else stored
    return (read * query.unsqueeze(-2)).sum(-1), stored


def pcs_recurrent(matrices, psi, mode, chunk_size, audit=None):
    if matrices.is_cuda:
        return _pcs_cuda(matrices, psi, mode, chunk_size, audit)
    path = []
    residual = 0
    for index, matrix in enumerate(matrices.unbind(1), 1):
        raw = pcs_write(matrix, psi, None, index % chunk_size == 0)
        next_psi = q115(raw + residual, mode)
        if audit is not None:
            audit("pcs_store", raw + residual, next_psi, LSB)
            audit.stuck(psi, raw, next_psi)
        if mode == FEEDBACK:
            residual = raw + residual - next_psi
        psi = next_psi
        path.append(psi)
    return torch.stack(path, 1), psi


def ewald_recurrent(key, query, value, beta, bank, alpha_recip, mode, audit=None):
    if key.is_cuda:
        return _ewald_cuda(key, query, value, beta, bank, alpha_recip, mode, audit)
    path = []
    for k, q, v, g in zip(*(x.unbind(1) for x in (key, query, value, beta))):
        out, bank = ewald_write(k, q, v, g, bank, alpha_recip, mode, audit)
        path.append(out)
    return torch.stack(path, 1), bank


@dataclass
class Config(CrystalSpinorConfig):
    local_bank: bool = False
    exit_inside: bool = False


class LayerState(NamedTuple):
    spin: torch.Tensor
    bank: torch.Tensor | None


class StreamState(NamedTuple):
    tick: int
    layers: tuple[LayerState, ...]


class CrystalSpinorBlockV1C(CrystalSpinorBlock):
    def bank_inputs(self, state, linear, boundary):
        b, t, _ = state.shape
        h, dk, dv = self.cfg.ewald_heads, self.cfg.ewald_dk, self.cfg.ewald_dv
        key = project_unit_sphere(linear(self.ewald_k, state).reshape(b, t, h, dk))
        query = project_unit_sphere(linear(self.ewald_q, state).reshape(b, t, h, dk))
        value = boundary("sphere_ewald_value", stereographic_to_s2(linear(self.ewald_v, state)))
        return key, query, value.reshape(b, t, h, dv), linear(self.ewald_beta, state).sigmoid()

    def initial(self, batch):
        spins = self.cfg.n_spins
        psi = lift(project_product_s2(self.psi0_bloch.flatten()).reshape(spins, 3))
        bank = None
        if self.enable_ewald and not self.cfg.local_bank:
            bank = psi.new_zeros(batch, self.cfg.ewald_heads, self.cfg.ewald_dv, self.cfg.ewald_dk)
        return LayerState(psi.expand(batch, -1, -1, -1), bank)

    def factors(self, state, anchor, read, linear, boundary, dt, alpha_scale, state_gain=1.):
        field = state_gain * linear(self.field_from_state, state) + linear(self.field_from_anchor, anchor)
        if read is not None:
            reciprocal = boundary("sphere_ewald_out", stereographic_to_s2(
                linear(self.ewald_out, read.flatten(-2))))
            field = field + state_gain * linear(self.field_from_ewald, reciprocal)
        alpha = (F.softplus(linear(self.alpha_proj, state)) + 0.05) * alpha_scale
        gamma = linear(self.gamma_proj, state) if self.enable_precession else torch.zeros_like(alpha)
        return build_pcs_factors(field.unflatten(-1, (-1, 3)), alpha, gamma, dt)

    def mix(self, spins, linear, boundary):
        pcs = boundary("sphere_pcs", spins.flatten(-2))
        hidden = boundary("sphere_mixer", stereographic_to_s2(linear(self.mix_up, pcs)))
        delta = linear(self.mix_down, hidden).tanh().unflatten(-1, (-1, 3))
        gate = 0.35 * self.mix_gate.sigmoid()
        out = project_product_s2((pcs.unflatten(-1, (-1, 3)) + gate * delta).flatten(-2))
        return boundary("sphere_workspace", out)

    def forward(self, state, anchor, linear, boundary, mode=None, audit=None,
                dt=None, alpha_scale=1.0, alpha_recip=1.0, zero_bank=False, state_gain=1.):
        dt = self.cfg.dt if dt is None else dt
        initial = self.initial(state.shape[0])
        read = None
        if self.enable_ewald and not zero_bank:
            k, q, v, gate = self.bank_inputs(state, linear, boundary)
            if self.cfg.local_bank:
                read = (k * q).sum(-1, keepdim=True) * gate.unsqueeze(-1) * v
            elif mode is None:
                scan = ewald_delta_triton if k.is_cuda else ewald_delta_chunked
                read, _ = scan(k, q, v, gate, self.cfg.chunk_size, initial.bank, alpha_recip)
            else:
                read, _ = ewald_recurrent(k, q, v, gate, initial.bank, alpha_recip, mode, audit)
        u, beta, rate = self.factors(state, anchor, read, linear, boundary, dt, alpha_scale, state_gain)
        if mode is None:
            scan = pcs_wy_scan_triton if u.is_cuda else pcs_wy_scan_chunked
            spins, _ = scan(u, beta, initial.spin, self.cfg.chunk_size)
        else:
            if audit is not None:
                audit.rates(rate)
                audit('pcs_initial', initial.spin, q115(initial.spin, mode), LSB)
            path, _ = pcs_recurrent(pcs_matrices(u, beta), q115(initial.spin, mode),
                                    mode, self.cfg.chunk_size, audit)
            spins = hopf(path)
            if audit is not None:
                audit.denominators.append(path.square().sum((-2, -1)).amin())
        return self.mix(spins, linear, boundary)

    def event(self, state, anchor, carry, tick, mode, alpha_recip, zero_bank, read_before_write):
        bank = carry.bank
        read = None
        if self.enable_ewald and not zero_bank:
            k, q, v, gate = self.bank_inputs(state, direct_linear, identity_boundary)
            if self.cfg.local_bank:
                read = (k * q).sum(-1, keepdim=True) * gate.unsqueeze(-1) * v
            else:
                read, bank = ewald_write(k[:, 0], q[:, 0], v[:, 0], gate[:, 0], bank,
                                         alpha_recip, mode, read_before_write=read_before_write)
                read = read.unsqueeze(1)
        u, beta, _ = self.factors(state, anchor, read, direct_linear, identity_boundary,
                                  self.cfg.dt, 1.0)
        psi = pcs_write(pcs_matrices(u[:, 0], beta[:, 0]), carry.spin, mode,
                        tick % self.cfg.chunk_size == 0)
        return self.mix(hopf(psi).unsqueeze(1), direct_linear, identity_boundary), LayerState(psi, bank)


def direct_linear(module, x):
    return module(x)


def mixed_linear(module, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return module(x).float()


def identity_boundary(_name, x):
    return x


class BlockExit(IsometricExitHead):
    def rotation_matrix(self):
        w = self.omega
        x, y, z = w.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
        # (I + A)^-1 (I - A) = I + 2(A² - A)/(1 + ||omega||²).
        eye = torch.eye(3, dtype=w.dtype, device=w.device)
        return eye + 2 * (skew @ skew - skew) / (1 + w.square().sum(-1, keepdim=True).unsqueeze(-1))


class CrystalSpinorV1C(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(CrystalSpinorBlockV1C(cfg) for _ in range(cfg.n_layers))
        self.exit_head = BlockExit(cfg.n_spins)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=1 / math.sqrt(cfg.d_model))

    def embed(self, ids, boundary=identity_boundary):
        return boundary("sphere_anchor", project_product_s2(self.token_embed(ids)))

    def refine(self, state, anchor, linear=direct_linear, boundary=identity_boundary,
               mode=None, audit=None, dt=None, alpha_scale=1.0, alpha_recip=1.0, zero_bank=False, state_gain=1.):
        for block in self.blocks:
            state = block(state, anchor, linear, boundary, mode, audit, dt, alpha_scale,
                          alpha_recip, zero_bank, state_gain)
        if self.cfg.exit_inside:
            state = boundary("sphere_exit", self.exit_head(state))
        return state

    def readout(self, state, position=None, linear=direct_linear, boundary=identity_boundary):
        if position is not None:
            state = state[position] if isinstance(position, tuple) else state[:, position]
        if not self.cfg.exit_inside:
            state = boundary("sphere_exit", self.exit_head(state))
        weight = project_unit_sphere(self.lm_head.weight)
        if linear is direct_linear or linear is mixed_linear:
            out = F.linear(state, weight)
        else:
            out = linear(self.lm_head, state, weight=weight)
        return out * (self.cfg.logit_scale / math.sqrt(self.cfg.n_spins))

    def initial_state(self, batch, depth=4, mode=None, *, zero_bank=False):
        if mode == FEEDBACK:
            raise ValueError("Feedback requires the full recurrent path")
        if depth < 1:
            raise ValueError("Streaming depth must be positive")
        mode_initial = []
        for _ in range(depth):
            for block in self.blocks:
                spin, bank = block.initial(batch)
                mode_initial.append(LayerState(q115(spin, mode) if mode else spin, None if zero_bank else bank))
        return StreamState(0, tuple(mode_initial))

    def step(self, event, state, *, mode=None, alpha_recip=1.0, zero_bank=False,
             read_before_write=False):
        """Commit one byte event, reading the updated bank by default."""
        anchor = self.embed(event.unsqueeze(1))
        work = anchor
        carries = []
        tick = state.tick + 1
        for index, carry in enumerate(state.layers):
            work, new_carry = self.blocks[index % len(self.blocks)].event(
                work, anchor, carry, tick, mode, alpha_recip, zero_bank, read_before_write)
            carries.append(new_carry)
            if self.cfg.exit_inside and (index + 1) % len(self.blocks) == 0:
                work = self.exit_head(work)
        return self.readout(work).squeeze(1), StreamState(tick, tuple(carries))


class TFBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(192, eps=1e-6)
        self.norm2 = nn.RMSNorm(192, eps=1e-6)
        self.qkv = nn.Linear(192, 576, bias=False)
        self.attn = nn.Linear(192, 192, bias=False)
        self.up = nn.Linear(192, 732, bias=False)
        self.down = nn.Linear(366, 192, bias=False)

    def forward(self, state, cos, sin, linear):
        batch, length, _ = state.shape
        q, k, v = linear(self.qkv, self.norm1(state)).reshape(
            batch, length, 3, 4, 48).permute(2, 0, 3, 1, 4).unbind()

        def rotate(x):
            even, odd = x[..., ::2], x[..., 1::2]
            return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)

        h = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        state = state + linear(self.attn, h.transpose(1, 2).reshape(batch, length, 192))
        a, b = linear(self.up, self.norm2(state)).chunk(2, -1)
        return state + linear(self.down, F.silu(a) * b)


class LoopedTF(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embed = nn.Embedding(256, 192)
        self.blocks = nn.ModuleList(TFBlock() for _ in range(2))
        self.norm = nn.RMSNorm(192, eps=1e-6)
        self.head = nn.Linear(192, 256, bias=False)
        angle = torch.arange(1024)[:, None] * (10000 ** (-torch.arange(24) / 24))
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def embed(self, ids, boundary=identity_boundary):
        return self.token_embed(ids)

    def refine(self, state, anchor, linear=direct_linear, boundary=identity_boundary, **_):
        length = state.shape[1]
        for block in self.blocks:
            state = block(state, self.cos[:length], self.sin[:length], linear)
        return state

    def readout(self, state, position=None, linear=direct_linear, boundary=identity_boundary):
        if position is not None:
            state = state[position] if isinstance(position, tuple) else state[:, position]
        return linear(self.head, self.norm(state))


ARMS = {
    "spinor_wy": "Spinor-WY",
    "local_bank": "Local-LLG, matched FFN and token-local projection control",
    "rope_sdpa": "Looped causal RoPE Transformer",
    "no_precession": "Spinor-WY with gamma=0",
    "inside_exit": "Spinor-WY with exit rotation inside the loop",
}


def model_for(arm):
    if arm == "rope_sdpa":
        return LoopedTF()
    settings = {"spinor_wy": {}, "local_bank": {"local_bank": True},
                "no_precession": {"enable_precession": False, "ffn_spins": 141},
                "inside_exit": {"exit_inside": True}}
    return CrystalSpinorV1C(Config(**settings[arm]))


def arm_counts():
    counts = {arm: sum(p.numel() for p in model_for(arm).parameters() if p.requires_grad) for arm in ARMS}
    if counts["spinor_wy"] != 815304 or max(counts.values()) - min(counts.values()) > counts["spinor_wy"] * .01:
        raise ValueError(f"Parameter match failed with counts {counts}")
    return counts


# Fused inference only. Training uses the differentiable real/affine scans above.
# Importing Triton does not select a device or initialize CUDA.
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _store_q115(x, nearest: tl.constexpr):
    scaled = x * 32768.0
    code = libdevice.rint(scaled) if nearest else libdevice.trunc(scaled)
    return tl.minimum(32767.0, tl.maximum(-32768.0, code)) * (1.0 / 32768.0)


@triton.jit
def _pcs_kernel(mats, initial, path, final, stats, streams: tl.constexpr,
                ticks, chunk: tl.constexpr, nearest: tl.constexpr, feedback: tl.constexpr, audit: tl.constexpr,
                lanes: tl.constexpr):
    stream = tl.program_id(0) * lanes + tl.arange(0, lanes)
    mask = stream < streams
    a = tl.load(initial + stream * 4, mask, 0)
    b = tl.load(initial + stream * 4 + 1, mask, 0)
    c = tl.load(initial + stream * 4 + 2, mask, 0)
    d = tl.load(initial + stream * 4 + 3, mask, 0)
    peaks = tl.full((lanes,), 0, tl.float32)
    worst = tl.full((lanes,), 0, tl.float32)
    clips = tl.full((lanes,), 0, tl.int32)
    nonfinite = tl.full((lanes,), 0, tl.int32)
    ra = tl.full((lanes,), 0., tl.float32)
    rb, rc, rd = ra, ra, ra
    stuck, eligible = clips, clips
    for tick in range(ticks):
        offset = (tick * streams + stream) * 8
        r00 = tl.load(mats + offset, mask, 0)
        r01 = tl.load(mats + offset + 1, mask, 0)
        r10 = tl.load(mats + offset + 2, mask, 0)
        r11 = tl.load(mats + offset + 3, mask, 0)
        i00 = tl.load(mats + offset + 4, mask, 0)
        i01 = tl.load(mats + offset + 5, mask, 0)
        i10 = tl.load(mats + offset + 6, mask, 0)
        i11 = tl.load(mats + offset + 7, mask, 0)
        aa = (r00 * a - i00 * b) + (r01 * c - i01 * d)
        bb = (r00 * b + i00 * a) + (r01 * d + i01 * c)
        cc = (r10 * a - i10 * b) + (r11 * c - i11 * d)
        dd = (r10 * b + i10 * a) + (r11 * d + i11 * c)
        if (tick + 1) % chunk == 0:
            norm = tl.sqrt(tl.maximum(((aa * aa + bb * bb) + cc * cc) + dd * dd, 1e-30))
            small = norm <= 1.e-15
            aa, bb = tl.where(small,1.,aa/norm), tl.where(small,0.,bb/norm)
            cc, dd = tl.where(small,0.,cc/norm), tl.where(small,0.,dd/norm)
        old = (a,b,c,d)
        raw = (aa,bb,cc,dd)
        if feedback:
            aa,bb,cc,dd = aa+ra,bb+rb,cc+rc,dd+rd
        a = _store_q115(aa, nearest)
        b = _store_q115(bb, nearest)
        c = _store_q115(cc, nearest)
        d = _store_q115(dd, nearest)
        if feedback:
            ra,rb,rc,rd = aa-a,bb-b,cc-c,dd-d
        if audit:
            values = ((aa, a), (bb, b), (cc, c), (dd, d))
            for channel in tl.static_range(4):
                x, stored = values[channel]
                changed = (old[channel] != 0.) & (raw[channel] != old[channel])
                eligible += changed.to(tl.int32)
                stuck += (changed & (stored == old[channel])).to(tl.int32)
                absolute = tl.abs(x)
                good = absolute < float("inf")
                nonfinite += (~good).to(tl.int32)
                peaks = tl.maximum(peaks, tl.where(good, absolute, 0.0))
                worst = tl.maximum(worst, tl.where(good, tl.abs(x - stored) * 32768.0, 0.0))
                clips += ((x < -1.0) | (x > 32767.0 / 32768.0)).to(tl.int32)
        pos = (tick * streams + stream) * 4
        tl.store(path + pos, a, mask)
        tl.store(path + pos + 1, b, mask)
        tl.store(path + pos + 2, c, mask)
        tl.store(path + pos + 3, d, mask)
    tl.store(final + stream * 4, a, mask)
    tl.store(final + stream * 4 + 1, b, mask)
    tl.store(final + stream * 4 + 2, c, mask)
    tl.store(final + stream * 4 + 3, d, mask)
    if audit:
        tl.store(stats + stream * 6, peaks, mask)
        tl.store(stats + stream * 6 + 1, worst, mask)
        tl.store(stats + stream * 6 + 2, clips, mask)
        tl.store(stats + stream * 6 + 3, nonfinite, mask)
        tl.store(stats + stream * 6 + 4, stuck, mask)
        tl.store(stats + stream * 6 + 5, eligible, mask)


@triton.jit
def _ewald_kernel(keys, queries, values, gates, initial, path, final, stats,
                  ticks, heads: tl.constexpr, dk: tl.constexpr, dv: tl.constexpr,
                  alpha: tl.constexpr, dynamic: tl.constexpr, legacy_scale: tl.constexpr, audit: tl.constexpr,
                  width: tl.constexpr):
    row = tl.program_id(0)
    stream, channel = row // dv, row % dv
    column = tl.arange(0, width)
    mask = column < dk
    bank = tl.load(initial + row * dk + column, mask, 0)
    peaks = tl.full((width,), 0, tl.float32)
    worst = tl.full((width,), 0, tl.float32)
    clips = tl.full((width,), 0, tl.int32)
    nonfinite = tl.full((width,), 0, tl.int32)
    for tick in range(ticks):
        offset = tick * heads + stream
        k = tl.load(keys + offset * dk + column, mask, 0)
        q = tl.load(queries + offset * dk + column, mask, 0)
        v = tl.load(values + offset * dv + channel)
        gate = tl.load(gates + offset)
        prior = alpha * bank
        error = v - tl.sum(prior * k, 0)
        candidate = prior + (gate * error) * k
        if dynamic:
            if legacy_scale:
                need = tl.maximum(tl.max(candidate, 0) * (32768. / 32767.), -tl.min(candidate, 0))
                scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(need, 1.e-30))))
                scale = tl.where(need > scale, scale * 2., scale)
            else:
                scale = _q115_row_scale(candidate)
            bank = _store_q115(candidate/scale,True)*scale
            step = scale/32768.
            high = scale-step
        else:
            scale = 8.
            step = 1./2048.
            high = scale-step
            bank = _q411_store(candidate)
        if audit:
            absolute = tl.abs(candidate)
            good = absolute < float("inf")
            nonfinite += (mask & ~good).to(tl.int32)
            peaks = tl.maximum(peaks, tl.where(good & mask, absolute, 0.0))
            worst = tl.maximum(worst, tl.where(good & mask, tl.abs(candidate - bank) / step, 0.0))
            clips += (mask & ((candidate < -scale) | (candidate > high))).to(tl.int32)
        tl.store(path + offset * dv + channel, tl.sum(bank * q, 0))
    tl.store(final + row * dk + column, bank, mask)
    if audit:
        tl.store(stats + row * 4, tl.max(peaks, 0))
        tl.store(stats + row * 4 + 1, tl.max(worst, 0))
        tl.store(stats + row * 4 + 2, tl.sum(clips, 0))
        tl.store(stats + row * 4 + 3, tl.sum(nonfinite, 0))


def _pcs_cuda(matrices, psi, mode, chunk_size, audit):
    batch, ticks, spins = matrices.shape[:3]
    streams = batch * spins
    matrices = matrices.transpose(0, 1).contiguous()
    path = psi.new_empty((ticks, batch, spins, 2, 2))
    final = torch.empty_like(psi, memory_format=torch.contiguous_format)
    stats = psi.new_empty((streams, 6)) if audit is not None else final
    _pcs_kernel[(triton.cdiv(streams, 32),)](
        matrices, psi.contiguous(), path, final, stats, streams, ticks, chunk_size,
        mode != TRUNCATE, mode == FEEDBACK, audit is not None, 32, num_warps=1, enable_fp_fusion=False)
    if audit is not None:
        audit.kernel("pcs_store", stats, path.numel())
    return path.transpose(0, 1), final


def _ewald_cuda(key, query, value, beta, bank, alpha_recip, mode, audit):
    batch, ticks, heads, dk = key.shape
    dv = value.shape[-1]
    key, query, value, beta = (x.transpose(0, 1).contiguous() for x in (key, query, value, beta))
    out = torch.empty_like(value)
    final = torch.empty_like(bank, memory_format=torch.contiguous_format)
    rows = batch * heads * dv
    stats = bank.new_empty((rows, 4)) if audit is not None else final
    _ewald_kernel[(rows,)](key, query, value, beta, bank.contiguous(), out, final, stats,
                          ticks, batch * heads, dk, dv, alpha_recip, getattr(audit, 'dynamic', False),
                          getattr(audit, "legacy_scale", False), audit is not None,
                          triton.next_power_of_2(dk), num_warps=1,
                          enable_fp_fusion=False)
    if audit is not None:
        audit.kernel("ewald_pow2" if audit.dynamic else "ewald_store", stats, ticks * bank.numel())
    return out.transpose(0, 1), final
