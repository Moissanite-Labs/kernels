"""Portable PyTorch & Triton kernels for DetReduce-TSD and Q_safe int64 Log-Barycenter merge.

Portable across CPU (PyTorch), NVIDIA Ampere (sm_86), Hopper (sm_90), and Blackwell (sm_120):
- Zero SM90-only TMA/Gluon instructions; uses standard Triton tl.int64 fixed-point
  accumulation with adaptive per-row Q_safe radix selection so signed int64 sums are
  overflow-free and strictly 0-ULP associative across block splits and permutations.
- Enforces the exact 0-bpw k_bias log-mass gauge shift (+scale * q^T b_k) before merging
  the exponential and positive-kernel linear branches.
- Enforces the fail-closed Law-4 RoPE linear-branch obstruction guard (zero bare asserts).
"""

from __future__ import annotations

import math
from typing import Sequence

from .detreduce_tsd import _require, _require_int
from .log_barycenter_kbias import (
    RoPELinearBranchObstructionError,
    guard_positive_linear_branch,
)

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency for pure-stdlib CI
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional dependency for pure-stdlib CI
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def has_torch() -> bool:
    return torch is not None


def has_triton_cuda() -> bool:
    return (
        torch is not None
        and triton is not None
        and tl is not None
        and bool(torch.cuda.is_available())
    )


if triton is not None and tl is not None:

    @triton.jit
    def _qsafe_int64_split_reduce_kernel(
        x_ptr,
        q_shift_ptr,
        partial_i64_ptr,
        n_cols,
        stride_row,
        stride_partial_row,
        split_size,
        BLOCK: tl.constexpr,
    ):
        """Reduce one split slice of a row into exact signed int64 using per-row Q_safe."""
        row = tl.program_id(0)
        split_id = tl.program_id(1)
        q_shift = tl.load(q_shift_ptr + row).to(tl.int32)
        # Compute 2^q_shift exactly in FP64 via IEEE-754 exponent bit construction
        # q_shift in [-60, 52] => biased fp64 exponent in [963, 1075] (strictly normal).
        exp_bits = (q_shift.to(tl.int64) + 1023) << 52
        scale_f64 = exp_bits.to(tl.float64, bitcast=True)

        start = split_id * split_size
        end = tl.minimum(start + split_size, n_cols)
        acc = tl.zeros((), dtype=tl.int64)
        offset = start
        while offset < end:
            cols = offset + tl.arange(0, BLOCK)
            mask = cols < end
            vals = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float64)
            scaled = vals * scale_f64
            # Round-to-nearest-even in FP64 (IEEE-754 rint) before exact int64 cast
            rounded = tl.extra.cuda.libdevice.rint(scaled).to(tl.int64)
            acc += tl.sum(tl.where(mask, rounded, 0), axis=0)
            offset += BLOCK
        tl.store(partial_i64_ptr + row * stride_partial_row + split_id, acc)

    @triton.jit
    def _qsafe_log_barycenter_kbias_kernel(
        o_lin_ptr,
        log_z_lin_ptr,
        o_exp_ptr,
        log_z_exp_ptr,
        gauge_shift_ptr,
        out_ptr,
        out_log_z_ptr,
        d_val,
        stride_o_row,
        APPLY_GAUGE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 0-bpw k_bias log-mass gauge shift + dominant-anchored log-barycenter merge.

        Runs identically across sm_86, sm_90, and sm_120 in FP64/FP32 working arithmetic
        so BF16/FP32 inputs preserve exact constant-value and convex-hull bounds (<1e-6 err).
        """
        row = tl.program_id(0)
        ll = tl.load(log_z_lin_ptr + row).to(tl.float64)
        le_tilde = tl.load(log_z_exp_ptr + row).to(tl.float64)
        g_shift = tl.load(gauge_shift_ptr + row).to(tl.float64)
        le = le_tilde + g_shift if APPLY_GAUGE else le_tilde

        has_lin = (ll > -float("inf")) & (ll < float("inf"))
        has_exp = (le > -float("inf")) & (le < float("inf"))
        both = has_lin & has_exp

        m_log = tl.maximum(ll, le)
        safe_m = tl.where(both, m_log, 0.0)
        min_log = tl.minimum(ll, le)
        delta = tl.where(both, min_log - safe_m, -float("inf"))
        small_w = tl.exp(delta)
        z_shifted = 1.0 + small_w
        p_other = small_w / z_shifted
        merged_log = tl.where(
            both,
            safe_m + tl.log(z_shifted),
            tl.where(has_lin, ll, tl.where(has_exp, le, -float("inf"))),
        )
        tl.store(out_log_z_ptr + row, merged_log.to(tl.float32))

        lin_dom = ll >= le
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d_val
        ol = tl.load(o_lin_ptr + row * stride_o_row + cols, mask=mask, other=0.0).to(tl.float64)
        oe = tl.load(o_exp_ptr + row * stride_o_row + cols, mask=mask, other=0.0).to(tl.float64)

        # Order-invariant tie-breaking anchor when ll == le (exact min of branch coords)
        tie = both & (ll == le)
        dom = tl.where(tie, tl.minimum(ol, oe), tl.where(lin_dom, ol, oe))
        other = tl.where(tie, tl.maximum(ol, oe), tl.where(lin_dom, oe, ol))
        blended = dom + p_other * (other - dom)
        res = tl.where(
            both,
            blended,
            tl.where(has_lin, ol, tl.where(has_exp, oe, 0.0)),
        )
        tl.store(out_ptr + row * stride_o_row + cols, res.to(out_ptr.dtype.element_ty), mask=mask)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor kernels")


def _compute_row_qsafe_shifts_torch(
    x_2d: "torch.Tensor",
    *,
    validate_finite: bool = True,
) -> "torch.Tensor":
    """Compute associative per-row Q_safe shifts on-device from ceil_pow2(row_amax)."""
    _require_torch()
    _require(x_2d.ndim == 2 and x_2d.shape[1] > 0, "expected non-empty 2D tensor")
    n_cols = int(x_2d.shape[1])
    if validate_finite and not bool(torch.isfinite(x_2d).all().item()):
        raise ValueError("input tensor must be finite")
    row_amax = x_2d.detach().to(torch.float64).abs().amax(dim=1)
    floor_v = math.ldexp(1.0, -100)
    clamped = torch.clamp(row_amax, min=floor_v)
    mant, exp = torch.frexp(clamped)
    # frexp(ceil_pow2(v)) has exponent e if mant == 0.5 else e + 1
    e_max = torch.where(mant == 0.5, exp, exp + 1).to(torch.int32)
    bits_n = (n_cols - 1).bit_length() if n_cols > 1 else 0
    q_nonzero = torch.clamp(62 - bits_n - e_max, min=-60, max=52)
    return torch.where(row_amax == 0.0, torch.full_like(q_nonzero, 30), q_nonzero)


def qsafe_int64_row_reduce_torch(
    x_2d: "torch.Tensor",
    *,
    n_splits: int = 1,
    use_triton: bool = True,
) -> "torch.Tensor":
    """Zero-ULP row-wise Q_safe int64 reduction (Triton CUDA on GPU, exact PyTorch on CPU).

    Produces bit-identical FP64 sums across arbitrary n_splits and within-row column
    permutations on CPU and CUDA (sm_86 / sm_90 / sm_120).
    """
    _require_torch()
    _require(x_2d.ndim == 2 and x_2d.shape[0] > 0 and x_2d.shape[1] > 0, "x_2d must be non-empty 2D")
    sp = _require_int(n_splits, "n_splits")
    n_rows, n_cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    _require(1 <= sp <= n_cols, f"n_splits={sp} must be in [1, {n_cols}]")

    x_contig = x_2d.contiguous()
    q_shifts = _compute_row_qsafe_shifts_torch(x_contig)

    if use_triton and x_contig.is_cuda and has_triton_cuda():
        split_size = (n_cols + sp - 1) // sp
        n_active_splits = (n_cols + split_size - 1) // split_size
        partials = torch.empty((n_rows, n_active_splits), dtype=torch.int64, device=x_contig.device)
        block = 128 if n_cols >= 128 else max(16, 1 << (n_cols - 1).bit_length())
        _qsafe_int64_split_reduce_kernel[(n_rows, n_active_splits)](
            x_contig,
            q_shifts,
            partials,
            n_cols,
            x_contig.stride(0),
            partials.stride(0),
            split_size,
            BLOCK=block,
            num_warps=4,
        )
        # Signed int64 sum across splits is exact and associative (no overflow by Q_safe)
        total_i64 = partials.sum(dim=1, dtype=torch.int64)
        inv_scales = torch.ldexp(
            torch.ones(n_rows, dtype=torch.float64, device=x_contig.device),
            -q_shifts.to(torch.int32),
        )
        return total_i64.to(torch.float64) * inv_scales

    # Portable PyTorch CPU/CUDA exact path using ldexp + rint + int64 split-tree sum
    x_f64 = x_contig.to(torch.float64)
    scales = torch.ldexp(
        torch.ones((n_rows, 1), dtype=torch.float64, device=x_contig.device),
        q_shifts.unsqueeze(1),
    )
    inv_scales = torch.ldexp(
        torch.ones(n_rows, dtype=torch.float64, device=x_contig.device),
        -q_shifts,
    )
    scaled_i64 = torch.round(x_f64 * scales).to(torch.int64)
    split_size = (n_cols + sp - 1) // sp
    partials_list = []
    for start in range(0, n_cols, split_size):
        end = min(start + split_size, n_cols)
        partials_list.append(scaled_i64[:, start:end].sum(dim=1, dtype=torch.int64))
    total_i64 = torch.stack(partials_list, dim=1).sum(dim=1, dtype=torch.int64)
    return total_i64.to(torch.float64) * inv_scales


def qsafe_segmented_reduce_torch(
    values_1d: "torch.Tensor",
    segment_sizes: Sequence[int],
    *,
    n_splits: int = 1,
    use_triton: bool = True,
) -> "torch.Tensor":
    """Zero-ULP ragged segmented reduction where each segment is isolated from siblings."""
    _require_torch()
    _require(values_1d.ndim == 1, "values_1d must be 1D")
    sizes = [_require_int(s, f"segment_sizes[{i}]") for i, s in enumerate(segment_sizes)]
    _require(len(sizes) > 0 and all(s > 0 for s in sizes), "segment_sizes must be positive")
    _require(sum(sizes) == int(values_1d.shape[0]), "sum(segment_sizes) != len(values_1d)")

    out_dtype = values_1d.dtype
    outs = []
    offset = 0
    for sz in sizes:
        seg = values_1d[offset : offset + sz].unsqueeze(0)
        offset += sz
        sp_eff = min(n_splits, sz)
        s_f64 = qsafe_int64_row_reduce_torch(seg, n_splits=sp_eff, use_triton=use_triton)
        outs.append(s_f64.to(out_dtype).squeeze(0))
    return torch.stack(outs, dim=0)


def qsafe_logprob_tsd_torch(
    logits_2d: "torch.Tensor",
    target_ids: "torch.Tensor",
    *,
    n_splits: int = 1,
    use_triton: bool = True,
) -> "torch.Tensor":
    """Deterministic per-token log-probabilities log pi(y_t | s_t) with 0-ULP TSD parity."""
    _require_torch()
    _require(logits_2d.ndim == 2 and logits_2d.shape[0] > 0 and logits_2d.shape[1] > 0, "logits_2d must be 2D")
    _require(target_ids.ndim == 1 and target_ids.shape[0] == logits_2d.shape[0], "target_ids mismatch")
    if not bool(torch.isfinite(logits_2d).all().item()):
        raise ValueError("logits must be finite")

    z_f32 = logits_2d.to(torch.float32)
    row_max = z_f32.amax(dim=1, keepdim=True)
    weights = torch.exp(z_f32 - row_max)
    sp_eff = min(n_splits, int(logits_2d.shape[1]))
    z_sum = qsafe_int64_row_reduce_torch(weights, n_splits=sp_eff, use_triton=use_triton)
    lse = row_max.squeeze(1).to(torch.float64) + torch.log(z_sum)
    target_logits = z_f32.gather(1, target_ids.to(torch.int64).unsqueeze(1)).squeeze(1).to(torch.float64)
    return (target_logits - lse).to(torch.float32)


def qsafe_log_barycenter_kbias_merge_torch(
    o_lin: "torch.Tensor",
    log_z_lin: "torch.Tensor",
    o_exp_tilde: "torch.Tensor",
    log_z_exp_tilde: "torch.Tensor",
    query: "torch.Tensor",
    k_bias: "torch.Tensor",
    *,
    scale: float | None = None,
    apply_kbias_gauge: bool = True,
    linear_branch_uses_rope: bool = False,
    linear_dot_products: "torch.Tensor | None" = None,
    n_splits: int = 1,
    use_triton: bool = True,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Portable PyTorch/Triton Q_safe log-barycenter merge with 0-bpw k_bias gauge shift.

    Args:
        o_lin: [N, Dv] linear branch mean output (fp32 or bf16).
        log_z_lin: [N] linear branch log-mass (fp32, finite or -inf).
        o_exp_tilde: [N, Dv] exponential branch mean computed on centered keys k - b_k.
        log_z_exp_tilde: [N] exponential branch log-mass computed on centered keys.
        query: [N, Dk] query vectors.
        k_bias: [Dk] or [N, Dk] constant key bias b_k.
        scale: attention logit scale (defaults to 1 / sqrt(Dk)).
        apply_kbias_gauge: True applies exact +scale*(q . b_k) gauge shift; False is
            diagnostic negative control reproducing naive bias corruption.
        linear_branch_uses_rope: MUST be False; True raises RoPELinearBranchObstructionError.
        linear_dot_products: optional tensor of linear-branch feature dot products checked
            for strict non-negativity (negative values raise RoPELinearBranchObstructionError).

    Returns:
        (merged_output [N, Dv], merged_log_mass [N] fp32, gauge_shift [N] fp64).
    """
    _require_torch()
    guard_positive_linear_branch(linear_branch_uses_rope=linear_branch_uses_rope)

    if o_lin.ndim != 2 or o_exp_tilde.shape != o_lin.shape:
        raise ValueError("o_lin and o_exp_tilde must share 2D shape [N, Dv]")
    n_rows, d_val = int(o_lin.shape[0]), int(o_lin.shape[1])
    if log_z_lin.shape != (n_rows,) or log_z_exp_tilde.shape != (n_rows,):
        raise ValueError("log_z_lin and log_z_exp_tilde must have shape [N]")
    if query.ndim != 2 or query.shape[0] != n_rows or query.shape[1] <= 0:
        raise ValueError("query must have shape [N, Dk]")
    d_k = int(query.shape[1])

    # Validate log masses (reject NaN / +inf)
    ll_f64 = log_z_lin.to(torch.float64)
    le_f64 = log_z_exp_tilde.to(torch.float64)
    if bool((torch.isnan(ll_f64) | torch.isposinf(ll_f64)).any().item()):
        raise RoPELinearBranchObstructionError(
            "linear log_z_lin must be finite or -inf (non-positive/NaN mass rejected)"
        )
    if bool((torch.isnan(le_f64) | torch.isposinf(le_f64)).any().item()):
        raise ValueError("log_z_exp_tilde must be finite or -inf")
    if linear_dot_products is not None:
        if not bool(torch.isfinite(linear_dot_products).all().item()):
            raise RoPELinearBranchObstructionError("linear_dot_products must be finite")
        min_dp = float(linear_dot_products.detach().to(torch.float64).min().item())
        if min_dp < 0.0:
            raise RoPELinearBranchObstructionError(
                f"Law-4 obstruction: negative linear-branch inner product {min_dp!r} "
                f"violates positive-kernel mass contract."
            )

    if k_bias.ndim == 1:
        _require(k_bias.shape == (d_k,), f"1D k_bias must have shape ({d_k},)")
        kb_2d = k_bias.unsqueeze(0).expand(n_rows, d_k)
    elif k_bias.ndim == 2:
        _require(k_bias.shape == (n_rows, d_k), f"2D k_bias must have shape ({n_rows}, {d_k})")
        kb_2d = k_bias
    else:
        raise ValueError("k_bias must be 1D [Dk] or 2D [N, Dk]")

    eff_scale = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    _require(math.isfinite(eff_scale), "scale must be finite")

    # Deterministic Q_safe int64 dot product for 0-bpw k_bias gauge shift
    prods = query.to(torch.float64) * kb_2d.to(torch.float64)
    sp_eff = min(n_splits, d_k)
    dot_qb = qsafe_int64_row_reduce_torch(prods, n_splits=sp_eff, use_triton=use_triton)
    gauge_shift = dot_qb * eff_scale

    if (
        use_triton
        and o_lin.is_cuda
        and has_triton_cuda()
        and d_val <= 2048
    ):
        o_lin_c = o_lin.contiguous()
        o_exp_c = o_exp_tilde.contiguous()
        ll_c = log_z_lin.contiguous()
        le_c = log_z_exp_tilde.contiguous()
        gs_c = gauge_shift.contiguous()
        out = torch.empty_like(o_lin_c)
        out_log = torch.empty((n_rows,), dtype=torch.float32, device=o_lin.device)
        block_d = max(16, 1 << (d_val - 1).bit_length())
        _qsafe_log_barycenter_kbias_kernel[(n_rows,)](
            o_lin_c,
            ll_c,
            o_exp_c,
            le_c,
            gs_c,
            out,
            out_log,
            d_val,
            o_lin_c.stride(0),
            APPLY_GAUGE=bool(apply_kbias_gauge),
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out, out_log, gauge_shift

    # Portable PyTorch CPU/CUDA exact dominant-anchored log-barycenter path
    le_eff = le_f64 + gauge_shift if apply_kbias_gauge else le_f64
    has_lin = torch.isfinite(ll_f64)
    has_exp = torch.isfinite(le_eff)
    both = has_lin & has_exp

    m_log = torch.maximum(ll_f64, le_eff)
    safe_m = torch.where(both, m_log, torch.zeros_like(m_log))
    min_log = torch.minimum(ll_f64, le_eff)
    delta = torch.where(both, min_log - safe_m, torch.full_like(m_log, -float("inf")))
    small_w = torch.exp(delta)
    z_shifted = 1.0 + small_w
    p_other = (small_w / z_shifted).unsqueeze(1)
    merged_log = torch.where(
        both,
        safe_m + torch.log(z_shifted),
        torch.where(has_lin, ll_f64, torch.where(has_exp, le_eff, torch.full_like(ll_f64, -float("inf")))),
    )

    ol_f64 = o_lin.to(torch.float64)
    oe_f64 = o_exp_tilde.to(torch.float64)
    lin_dom = (ll_f64 >= le_eff).unsqueeze(1)
    tie = (both & (ll_f64 == le_eff)).unsqueeze(1)
    dom = torch.where(tie, torch.minimum(ol_f64, oe_f64), torch.where(lin_dom, ol_f64, oe_f64))
    other = torch.where(tie, torch.maximum(ol_f64, oe_f64), torch.where(lin_dom, oe_f64, ol_f64))
    blended = dom + p_other * (other - dom)

    both_2d = both.unsqueeze(1)
    has_lin_2d = has_lin.unsqueeze(1)
    has_exp_2d = has_exp.unsqueeze(1)
    res_f64 = torch.where(
        both_2d,
        blended,
        torch.where(has_lin_2d, ol_f64, torch.where(has_exp_2d, oe_f64, torch.zeros_like(ol_f64))),
    )
    return res_f64.to(o_lin.dtype), merged_log.to(torch.float32), gauge_shift
