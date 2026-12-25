# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room <50 us SuffixAutomaton + Daughter A4 + k=1/2->4 Loop-Draft + one-bit + TWCR-v1 Engine.

Zero external dependencies (Python stdlib + optional ctypes bridge to libsuffix_draft.so).
Zero bare asserts; R4 3-mode safe (-I -B, -I -O -B, -I -B -W error).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import random
import struct
from typing import Callable, Optional, Sequence


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# -----------------------------------------------------------------------------
# 1. Pure-Python Exact SuffixAutomaton Reference (for zero-C fallback & parity)
# -----------------------------------------------------------------------------
class PurePythonSuffixAutomaton:
    """Exact online O(1)-amortized SuffixAutomaton with recency endpos tracking."""

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.st_len: list[int] = [0]
        self.st_link: list[int] = [-1]
        self.st_first_pos: list[int] = [-1]
        self.st_recent_pos: list[int] = [-1]
        self.st_next: list[dict[int, int]] = [{}]
        self.last_state: int = 0
        self.last_match_len: int = 0
        self.last_match_end: int = -1

    def append(self, tok: int) -> tuple[int, int]:
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.st_len)
        self.st_len.append(self.st_len[self.last_state] + 1)
        self.st_link.append(0)
        self.st_first_pos.append(pos)
        self.st_recent_pos.append(pos)
        self.st_next.append({})

        p = self.last_state
        while p != -1 and tok not in self.st_next[p]:
            self.st_next[p][tok] = cur
            p = self.st_link[p]

        if p == -1:
            link_target = 0
        else:
            q = self.st_next[p][tok]
            if self.st_len[p] + 1 == self.st_len[q]:
                link_target = q
            else:
                clone = len(self.st_len)
                self.st_len.append(self.st_len[p] + 1)
                self.st_link.append(self.st_link[q])
                self.st_first_pos.append(self.st_first_pos[q])
                self.st_recent_pos.append(self.st_recent_pos[q])
                self.st_next.append(dict(self.st_next[q]))
                while p != -1 and self.st_next[p].get(tok) == q:
                    self.st_next[p][tok] = clone
                    p = self.st_link[p]
                self.st_link[q] = clone
                link_target = clone

        self.st_link[cur] = link_target
        self.last_state = cur

        if link_target > 0:
            match_end = self.st_recent_pos[link_target]
            if match_end < 0 or match_end >= pos:
                match_end = self.st_first_pos[link_target]
            self.last_match_len = self.st_len[link_target]
            self.last_match_end = match_end
            self.st_recent_pos[link_target] = pos
        else:
            self.last_match_len = 0
            self.last_match_end = -1
        return self.last_match_len, self.last_match_end


# -----------------------------------------------------------------------------
# 2. Fast C-Accelerated SuffixAutomaton + Daughter A4 (PostBlock-Shift-Ptr) + Tier-1
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class DraftProposal:
    draft_tokens: tuple[int, ...]
    sam_match_len: int
    sam_match_end: int
    shortlist: tuple[tuple[int, float], ...]


class Dory2SuffixA4Drafter:
    """<50 us/step CPU drafter fusing SuffixAutomaton + Daughter A4 Shift-Ptr + Tier-1."""

    def __init__(
        self,
        max_tokens: int = 32768,
        ptr_dim: int = 64,
        ptr_window: int = 128,
        lib_path: Optional[Path] = None,
    ) -> None:
        if lib_path is None:
            lib_path = Path(__file__).resolve().parent / "libsuffix_draft.so"
        _require(lib_path.is_file(), f"Missing compiled C library: {lib_path}")
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_symbols()
        abi = int(self._lib.dory2_draft_abi_version())
        _require(abi == 100, f"Unexpected suffix_draft ABI version: {abi}")

        self._ptr_dim = ptr_dim
        self._handle = self._lib.dory2_draft_create(
            ctypes.c_int32(max_tokens),
            ctypes.c_int32(ptr_dim),
            ctypes.c_int32(ptr_window),
        )
        _require(bool(self._handle), "dory2_draft_create failed")

        # Preallocated ctypes scratch buffers (0 per-step allocations!)
        self._max_k = 32
        self._draft_buf = (ctypes.c_int32 * self._max_k)()
        self._draft_len = ctypes.c_int32(0)
        self._sam_len = ctypes.c_int32(0)
        self._sam_end = ctypes.c_int32(-1)
        self._sl_toks = (ctypes.c_int32 * self._max_k)()
        self._sl_probs = (ctypes.c_float * self._max_k)()
        self._sl_len = ctypes.c_int32(0)
        self._q_buf = (ctypes.c_float * ptr_dim)()
        self._k_buf = (ctypes.c_float * ptr_dim)()

    def _bind_symbols(self) -> None:
        lib = self._lib
        lib.dory2_draft_abi_version.restype = ctypes.c_int
        lib.dory2_draft_abi_version.argtypes = []

        lib.dory2_draft_create.restype = ctypes.c_void_p
        lib.dory2_draft_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]

        lib.dory2_draft_destroy.restype = None
        lib.dory2_draft_destroy.argtypes = [ctypes.c_void_p]

        lib.dory2_draft_reset.restype = None
        lib.dory2_draft_reset.argtypes = [ctypes.c_void_p]

        lib.dory2_draft_append.restype = ctypes.c_int
        lib.dory2_draft_append.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]

        lib.dory2_draft_step.restype = ctypes.c_int
        lib.dory2_draft_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]

        lib.dory2_twcr_window_or_xor_flux.restype = ctypes.c_int
        lib.dory2_twcr_window_or_xor_flux.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
        ]

        lib.dory2_twcr_loop_xor_ratio.restype = ctypes.c_double
        lib.dory2_twcr_loop_xor_ratio.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
        ]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dory2_draft_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        _require(bool(self._handle), "Drafter is closed")
        self._lib.dory2_draft_reset(self._handle)

    def _pack_vec(self, vec: Optional[Sequence[float]], buf: ctypes.Array) -> Optional[ctypes.POINTER(ctypes.c_float)]:
        if vec is None:
            return None
        _require(len(vec) == self._ptr_dim, f"Expected vector len {self._ptr_dim}, got {len(vec)}")
        for i, val in enumerate(vec):
            buf[i] = float(val)
        return ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))

    def append(
        self,
        tok: int,
        q_vec: Optional[Sequence[float]] = None,
        k_raw_vec: Optional[Sequence[float]] = None,
    ) -> None:
        _require(bool(self._handle), "Drafter is closed")
        qp = self._pack_vec(q_vec, self._q_buf)
        kp = self._pack_vec(k_raw_vec, self._k_buf)
        rc = int(self._lib.dory2_draft_append(self._handle, ctypes.c_int32(tok), qp, kp))
        if rc != 0:
            raise RuntimeError(f"dory2_draft_append failed with rc={rc}")

    def step(
        self,
        tok: int,
        *,
        draft_k: int = 4,
        min_sam_len: int = 2,
        shortlist_k: int = 8,
        q_vec: Optional[Sequence[float]] = None,
        k_raw_vec: Optional[Sequence[float]] = None,
    ) -> DraftProposal:
        """Append token and return combined SAM + Daughter A4 + Tier-1 proposal in one call."""
        _require(bool(self._handle), "Drafter is closed")
        _require(0 <= draft_k <= self._max_k and 0 <= shortlist_k <= self._max_k, "k out of bounds")
        qp = self._pack_vec(q_vec, self._q_buf)
        kp = self._pack_vec(k_raw_vec, self._k_buf)
        rc = int(
            self._lib.dory2_draft_step(
                self._handle,
                ctypes.c_int32(tok),
                qp,
                kp,
                ctypes.c_int32(draft_k),
                ctypes.c_int32(min_sam_len),
                ctypes.c_int32(shortlist_k),
                self._draft_buf,
                ctypes.byref(self._draft_len),
                ctypes.byref(self._sam_len),
                ctypes.byref(self._sam_end),
                self._sl_toks,
                self._sl_probs,
                ctypes.byref(self._sl_len),
            )
        )
        if rc != 0:
            raise RuntimeError(f"dory2_draft_step failed with rc={rc}")
        dlen = int(self._draft_len.value)
        slen = int(self._sl_len.value)
        draft_toks = tuple(int(self._draft_buf[i]) for i in range(dlen))
        shortlist = tuple((int(self._sl_toks[i]), float(self._sl_probs[i])) for i in range(slen))
        return DraftProposal(
            draft_tokens=draft_toks,
            sam_match_len=int(self._sam_len.value),
            sam_match_end=int(self._sam_end.value),
            shortlist=shortlist,
        )

    def step_raw_fast(self, tok: int, draft_k: int = 4, min_sam_len: int = 2, shortlist_k: int = 8) -> int:
        """Zero-allocation hot-path step (results read directly from preallocated ctypes buffers)."""
        rc = int(
            self._lib.dory2_draft_step(
                self._handle,
                ctypes.c_int32(tok),
                None,
                None,
                ctypes.c_int32(draft_k),
                ctypes.c_int32(min_sam_len),
                ctypes.c_int32(shortlist_k),
                self._draft_buf,
                ctypes.byref(self._draft_len),
                ctypes.byref(self._sam_len),
                ctypes.byref(self._sam_end),
                self._sl_toks,
                self._sl_probs,
                ctypes.byref(self._sl_len),
            )
        )
        if rc != 0:
            raise RuntimeError(f"dory2_draft_step failed with rc={rc}")
        return int(self._draft_len.value)


# -----------------------------------------------------------------------------
# 3. one-bit 1-Bit Waiting & Beating Early-Exit & Rendezvous Gate
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class WaitingBeatingResult:
    w_a: float
    w_b: float
    abs_diff: float
    sign_bit: int  # 1 if x >= y else 0


def waiting_beating_decompose(x: float, y: float) -> WaitingBeatingResult:
    """Exact one-bit Waiting & Beating duality: w_A + w_B == |x - y|."""
    m = x if x >= y else y
    w_a = m - x
    w_b = m - y
    sign_bit = 1 if x >= y else 0
    return WaitingBeatingResult(w_a=w_a, w_b=w_b, abs_diff=abs(x - y), sign_bit=sign_bit)


class OneBitExitGate:
    """1-bit Waiting & Beating gate for Dory 2.0 k=1..4 loop exit & async pipelined K.

    Law-5 boundary:
      - Uses 1-bit sign(m_i - m_{i-1}) >= 0 AND margin m_i >= theta_m for Dory 2.0
        k=1..4 looped state early stopping (optionally fused with TWCR-v1 relu^2 XOR).
      - Uses 1-bit sign(t_draft - t_verify) strictly for ASYNC pipelined max-rendezvous.
      - Uses exact acceptance-rate DP (select_serial_horizon) for SERIAL additive decode.
    """

    def __init__(
        self,
        margin_threshold: float = 2.0,
        xor_threshold: Optional[float] = None,
        k_min: int = 1,
        k_max: int = 8,
        initial_k: int = 4,
    ) -> None:
        _require(1 <= k_min <= initial_k <= k_max, "Invalid horizon bounds")
        self.margin_threshold = float(margin_threshold)
        self.xor_threshold = None if xor_threshold is None else float(xor_threshold)
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.current_k = int(initial_k)

    def should_exit_loop(
        self,
        loop_idx: int,
        margin_cur: float,
        margin_prev: float,
        twcr_xor_ratio: Optional[float] = None,
        max_loops: int = 4,
    ) -> tuple[bool, int]:
        """Return (should_exit, sign_bit) for Dory 2.0 loop_idx in {1..max_loops}."""
        if loop_idx >= max_loops:
            wb = waiting_beating_decompose(margin_cur, margin_prev)
            return True, wb.sign_bit
        if loop_idx < 2:
            return False, 0
        wb = waiting_beating_decompose(margin_cur, margin_prev)
        margin_ok = (margin_cur >= self.margin_threshold) and (wb.sign_bit == 1)
        xor_ok = True
        if self.xor_threshold is not None and twcr_xor_ratio is not None:
            xor_ok = twcr_xor_ratio <= self.xor_threshold
        return (margin_ok and xor_ok), wb.sign_bit

    def update_async_horizon(self, t_draft: float, t_verify: float) -> tuple[int, WaitingBeatingResult]:
        """Async pipelined max-rendezvous controller: T = max(t_draft(K), t_verify)."""
        wb = waiting_beating_decompose(t_draft, t_verify)
        # sign_bit == 0 -> t_draft < t_verify (draft waiting on verify -> raise K)
        # sign_bit == 1 -> t_draft >= t_verify (verify waiting on draft -> lower K if strict >)
        if t_draft < t_verify:
            self.current_k = min(self.k_max, self.current_k + 1)
        elif t_draft > t_verify:
            self.current_k = max(self.k_min, self.current_k - 1)
        return self.current_k, wb

    @staticmethod
    def select_serial_horizon(
        alpha: float,
        t_draft_per_tok: float,
        t_verify_fn: Callable[[int], float],
        k_min: int = 1,
        k_max: int = 8,
    ) -> int:
        """Exact Law-5 serial additive DP selector maximizing E[accepted+1] / (t_draft + t_verify)."""
        _require(0.0 <= alpha <= 1.0, "alpha must be in [0, 1]")
        best_k = k_min
        best_rate = -1.0
        for k in range(k_min, k_max + 1):
            if abs(1.0 - alpha) < 1e-12:
                expected_toks = float(k + 1)
            else:
                expected_toks = (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)
            cost = t_draft_per_tok * k + t_verify_fn(k)
            rate = expected_toks / max(cost, 1e-12)
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return best_k


# -----------------------------------------------------------------------------
# 4. Exact Lossless k=1/2 -> 4 Self-Speculative Loop-Draft Verifier & Scheduler
# -----------------------------------------------------------------------------
def _argmax_deterministic(probs: Sequence[float]) -> int:
    _require(len(probs) > 0, "Empty distribution")
    best_i = 0
    best_v = float(probs[0])
    for i in range(1, len(probs)):
        v = float(probs[i])
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _sample_from_probs(probs: Sequence[float], u: float) -> int:
    """Inverse-CDF categorical draw from exact probability vector using u in [0, 1)."""
    _require(len(probs) > 0, "Empty distribution")
    cdf = 0.0
    last_pos = len(probs) - 1
    for i, p in enumerate(probs):
        pf = float(p)
        if pf > 0.0:
            last_pos = i
            cdf += pf
            if u < cdf:
                return i
    return last_pos


@dataclass(frozen=True)
class VerifyStepResult:
    emitted_tokens: tuple[int, ...]
    accepted_draft_count: int
    proposed_draft_count: int
    draft_loop_depth: int


def verify_draft_greedy(
    draft_tokens: Sequence[int],
    target_probs_seq: Sequence[Sequence[float]],
    draft_loop_depth: int = 1,
) -> VerifyStepResult:
    """Exact lossless greedy verification: bit-identical to sequential k=4 argmax decode."""
    k = len(draft_tokens)
    _require(len(target_probs_seq) == k + 1, f"Need k+1={k+1} target distributions, got {len(target_probs_seq)}")
    emitted: list[int] = []
    accepted = 0
    for i in range(k):
        t_tok = _argmax_deterministic(target_probs_seq[i])
        if int(draft_tokens[i]) == t_tok:
            emitted.append(t_tok)
            accepted += 1
        else:
            emitted.append(t_tok)
            return VerifyStepResult(
                emitted_tokens=tuple(emitted),
                accepted_draft_count=accepted,
                proposed_draft_count=k,
                draft_loop_depth=draft_loop_depth,
            )
    # All K accepted -> emit bonus token from position K
    bonus = _argmax_deterministic(target_probs_seq[k])
    emitted.append(bonus)
    return VerifyStepResult(
        emitted_tokens=tuple(emitted),
        accepted_draft_count=accepted,
        proposed_draft_count=k,
        draft_loop_depth=draft_loop_depth,
    )


def verify_draft_stochastic(
    draft_tokens: Sequence[int],
    draft_probs_seq: Sequence[Sequence[float]],
    target_probs_seq: Sequence[Sequence[float]],
    rng: random.Random,
    draft_loop_depth: int = 1,
) -> VerifyStepResult:
    """Exact lossless speculative rejection sampling (Leviathan/Chen).

    Guarantees exact marginal distribution P(emitted) == P_target (k=4) at every step,
    using exact residual distribution norm(max(0, p - q)) on first rejection.
    """
    k = len(draft_tokens)
    _require(len(draft_probs_seq) == k, f"Need k={k} draft distributions, got {len(draft_probs_seq)}")
    _require(len(target_probs_seq) == k + 1, f"Need k+1={k+1} target distributions, got {len(target_probs_seq)}")

    emitted: list[int] = []
    accepted = 0
    for i in range(k):
        x = int(draft_tokens[i])
        p_vec = target_probs_seq[i]
        q_vec = draft_probs_seq[i]
        px = float(p_vec[x])
        qx = float(q_vec[x])
        u = rng.random()
        # Accept iff u * q(x) <= p(x) (when q(x) == 0, only accept if p(x) > 0, never happens for sampled x)
        if qx > 0.0 and (u * qx <= px):
            emitted.append(x)
            accepted += 1
        else:
            # Sample exact residual: max(0, p(v) - q(v)) / Z
            res = [max(0.0, float(pv) - float(qv)) for pv, qv in zip(p_vec, q_vec)]
            z = sum(res)
            if z > 0.0:
                inv_z = 1.0 / z
                res_norm = [r * inv_z for r in res]
                tok = _sample_from_probs(res_norm, rng.random())
            else:
                tok = _sample_from_probs(p_vec, rng.random())
            emitted.append(tok)
            return VerifyStepResult(
                emitted_tokens=tuple(emitted),
                accepted_draft_count=accepted,
                proposed_draft_count=k,
                draft_loop_depth=draft_loop_depth,
            )

    # All K accepted -> sample bonus token from target_probs_seq[k]
    bonus = _sample_from_probs(target_probs_seq[k], rng.random())
    emitted.append(bonus)
    return VerifyStepResult(
        emitted_tokens=tuple(emitted),
        accepted_draft_count=accepted,
        proposed_draft_count=k,
        draft_loop_depth=draft_loop_depth,
    )


def exact_rejection_marginal(p_vec: Sequence[float], q_vec: Sequence[float]) -> list[float]:
    """Compute analytic exact output distribution of verify_draft_stochastic for 1 step."""
    _require(len(p_vec) == len(q_vec) and len(p_vec) > 0, "Distribution length mismatch")
    accept_prob = 0.0
    res = []
    for pv, qv in zip(p_vec, q_vec):
        pf = float(pv)
        qf = float(qv)
        accept_prob += min(pf, qf)
        res.append(max(0.0, pf - qf))
    reject_prob = max(0.0, 1.0 - accept_prob)
    z = sum(res)
    out = []
    for pv, qv, rv in zip(p_vec, q_vec, res):
        pf = float(pv)
        qf = float(qv)
        p_acc = min(pf, qf)
        p_rej = (reject_prob * (rv / z)) if z > 0.0 else 0.0
        out.append(p_acc + p_rej)
    return out


class Dory2LoopDraftScheduler:
    """Unified k=1/2 -> 4 self-speculative loop-draft scheduler with SAM+A4 & one-bit.

    Uses:
      1. Fast CPU SuffixAutomaton + Daughter A4 proposal first (0 GPU FLOPs when SAM matches).
      2. Self-speculative k=1 or k=2 loop draft gated by one-bit 1-bit Waiting & Beating sign.
      3. Single parallel k=4 target verification (M = K + 1) with exact lossless greedy or
         rejection sampling so outputs are mathematically equivalent to sequential k=4.
    """

    def __init__(
        self,
        drafter: Dory2SuffixA4Drafter,
        gate: OneBitExitGate,
        default_k: int = 4,
        min_sam_len: int = 3,
    ) -> None:
        self.drafter = drafter
        self.gate = gate
        self.default_k = int(default_k)
        self.min_sam_len = int(min_sam_len)
        self.total_proposed = 0
        self.total_accepted = 0
        self.total_verify_calls = 0
        self.sam_hits = 0

    def generate_greedy(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        draft_fn: Callable[[list[int], int], tuple[list[int], int]],
        target_verify_fn: Callable[[list[int], list[int]], list[list[float]]],
    ) -> list[int]:
        """Exact lossless greedy decode bit-identical to sequential k=4 target."""
        _require(len(prompt) > 0 and max_new_tokens >= 0, "Invalid prompt or max_new_tokens")
        self.drafter.reset()
        seq = [int(t) for t in prompt]
        for t in seq[:-1]:
            self.drafter.append(t)
        last_prop = self.drafter.step(seq[-1], draft_k=self.default_k, min_sam_len=self.min_sam_len)

        generated = 0
        while generated < max_new_tokens:
            rem = max_new_tokens - generated
            k_budget = min(self.gate.current_k, rem - 1) if rem > 1 else 0
            if k_budget == 0:
                probs = target_verify_fn(seq, [])
                tok = _argmax_deterministic(probs[0])
                seq.append(tok)
                last_prop = self.drafter.step(tok, draft_k=self.default_k, min_sam_len=self.min_sam_len)
                generated += 1
                self.total_verify_calls += 1
                continue

            if last_prop.sam_match_len >= self.min_sam_len and len(last_prop.draft_tokens) >= 1:
                draft_toks = list(last_prop.draft_tokens[:k_budget])
                loop_depth = 0  # Zero-VRAM CPU SAM hit!
                self.sam_hits += 1
            else:
                draft_toks, loop_depth = draft_fn(seq, k_budget)
                draft_toks = draft_toks[:k_budget]

            target_probs = target_verify_fn(seq, draft_toks)
            res = verify_draft_greedy(draft_toks, target_probs, draft_loop_depth=loop_depth)
            self.total_proposed += res.proposed_draft_count
            self.total_accepted += res.accepted_draft_count
            self.total_verify_calls += 1

            emitted = list(res.emitted_tokens[:rem])
            for idx, tok in enumerate(emitted):
                seq.append(tok)
                if idx + 1 < len(emitted):
                    self.drafter.append(tok)
                else:
                    last_prop = self.drafter.step(tok, draft_k=self.default_k, min_sam_len=self.min_sam_len)
            generated += len(emitted)

            # Adaptive async horizon hint using 1-bit Waiting & Beating sign (simulated overlap timing)
            est_draft_t = 0.05 * len(draft_toks) if loop_depth == 0 else (0.35 * loop_depth * len(draft_toks))
            est_verify_t = 1.0 + 0.04 * (len(draft_toks) + 1)
            self.gate.update_async_horizon(est_draft_t, est_verify_t)

        return seq

    def generate_stochastic(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        draft_dist_fn: Callable[[list[int], int], tuple[list[int], list[list[float]], int]],
        target_verify_fn: Callable[[list[int], list[int]], list[list[float]]],
        seed: int = 42,
    ) -> list[int]:
        """Exact lossless seeded stochastic speculative decoding (exact k=4 distribution)."""
        _require(len(prompt) > 0 and max_new_tokens >= 0, "Invalid prompt or max_new_tokens")
        rng = random.Random(seed)
        seq = [int(t) for t in prompt]
        generated = 0
        while generated < max_new_tokens:
            rem = max_new_tokens - generated
            k_budget = min(self.gate.current_k, rem - 1) if rem > 1 else 0
            if k_budget == 0:
                probs = target_verify_fn(seq, [])
                tok = _sample_from_probs(probs[0], rng.random())
                seq.append(tok)
                generated += 1
                self.total_verify_calls += 1
                continue

            draft_toks, draft_probs, loop_depth = draft_dist_fn(seq, k_budget)
            target_probs = target_verify_fn(seq, draft_toks)
            res = verify_draft_stochastic(draft_toks, draft_probs, target_probs, rng, draft_loop_depth=loop_depth)
            self.total_proposed += res.proposed_draft_count
            self.total_accepted += res.accepted_draft_count
            self.total_verify_calls += 1

            emitted = list(res.emitted_tokens[:rem])
            seq.extend(emitted)
            generated += len(emitted)
        return seq


# -----------------------------------------------------------------------------
# 5. TWCR-v1 relu^2 XOR Piano-Roll Tracker (23 relu^2 MLP Layers of Dory 2.0 4B)
# -----------------------------------------------------------------------------
TWCR_MAGIC = b"TWCR"
TWCR_VERSION = 1
TWCR_HEADER_FMT = "<4sBBHHHI"
TWCR_HEADER_BYTES = struct.calcsize(TWCR_HEADER_FMT)  # 16 bytes


class TWCRv1PianoRoll:
    """Compact 1-bit active-neuron mask delta tracker & TWCR-v1 wire codec.

    Default shape matches Dory 2.0 4B's 23 unique relu^2 MLP layers x 96 group-128
    neuron tiles (= 2,208 tiles/token = 276 B/token raw, <=150 B/token wire-coded).
    Follows the sparse-trace benchmark: defaults to flags.bit0 = 0 (raw WBR-8 bitplanes)
    avoiding the 1.053x sparse 1-token XOR expansion, computing 8-token windowed
    OR-envelope XOR+POPCNT flux client-side in O(C/64) ops.
    """

    def __init__(
        self,
        n_layers: int = 23,
        n_tiles: int = 96,
        lib_path: Optional[Path] = None,
    ) -> None:
        _require(n_layers > 0 and n_tiles > 0, "Invalid TWCR dimensions")
        self.n_layers = int(n_layers)
        self.n_tiles = int(n_tiles)
        self.n_cols = self.n_layers * self.n_tiles
        self.n_words = (self.n_cols + 63) // 64
        self.frames_u64: list[list[int]] = []

        self._lib: Optional[ctypes.CDLL] = None
        if lib_path is None:
            cand = Path(__file__).resolve().parent / "libsuffix_draft.so"
            if cand.is_file():
                lib_path = cand
        if lib_path is not None and lib_path.is_file():
            lib = ctypes.CDLL(str(lib_path))
            lib.dory2_twcr_window_or_xor_flux.restype = ctypes.c_int
            lib.dory2_twcr_window_or_xor_flux.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.dory2_twcr_loop_xor_ratio.restype = ctypes.c_double
            lib.dory2_twcr_loop_xor_ratio.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            self._lib = lib

    def pack_active_mask(self, active_bits: Sequence[int]) -> list[int]:
        """Pack n_cols (0/1) active-tile indicators into uint64 words."""
        _require(len(active_bits) == self.n_cols, f"Expected {self.n_cols} bits, got {len(active_bits)}")
        words = [0] * self.n_words
        for idx, b in enumerate(active_bits):
            if b:
                words[idx >> 6] |= 1 << (idx & 63)
        return words

    def record_frame(self, active_bits: Sequence[int]) -> list[int]:
        words = self.pack_active_mask(active_bits)
        self.frames_u64.append(words)
        return words

    def loop_xor_ratio(self, prev_words: Sequence[int], cur_words: Sequence[int]) -> float:
        """Cross-loop relu^2 active-tile XOR flip fraction in [0, 1] for one-bit."""
        _require(len(prev_words) == self.n_words and len(cur_words) == self.n_words, "Word length mismatch")
        if self._lib is not None:
            a = (ctypes.c_uint64 * self.n_words)(*prev_words)
            b = (ctypes.c_uint64 * self.n_words)(*cur_words)
            return float(self._lib.dory2_twcr_loop_xor_ratio(a, b, self.n_words, self.n_cols))
        diff = 0
        for pw, cw in zip(prev_words, cur_words):
            diff += (pw ^ cw).bit_count()
        return diff / float(self.n_cols)

    def window_or_xor_flux(self, window: int = 8) -> list[int]:
        """Compute exact windowed OR-envelope XOR+POPCNT flux POPCNT(S_t ^ S_{t-window})."""
        n_frames = len(self.frames_u64)
        _require(window > 0, "Window must be positive")
        if n_frames == 0:
            return []
        if self._lib is not None:
            flat = (ctypes.c_uint64 * (n_frames * self.n_words))()
            for t, row in enumerate(self.frames_u64):
                base = t * self.n_words
                for w_i, val in enumerate(row):
                    flat[base + w_i] = val
            out = (ctypes.c_uint32 * n_frames)()
            rc = int(self._lib.dory2_twcr_window_or_xor_flux(flat, n_frames, self.n_words, window, out))
            if rc != 0:
                raise RuntimeError(f"dory2_twcr_window_or_xor_flux failed rc={rc}")
            return [int(out[t]) for t in range(n_frames)]

        flux = [0] * n_frames
        for t in range(window, n_frames - window + 1):
            env_a = [0] * self.n_words
            env_b = [0] * self.n_words
            for u in range(window):
                fa = self.frames_u64[t - window + u]
                fb = self.frames_u64[t + u]
                for w_i in range(self.n_words):
                    env_a[w_i] |= fa[w_i]
                    env_b[w_i] |= fb[w_i]
            flux[t] = sum((env_a[w_i] ^ env_b[w_i]).bit_count() for w_i in range(self.n_words))
        return flux

    def encode_wire(self, use_xor_plane: bool = False) -> bytes:
        """Encode recorded frames into exact TWCR-v1 binary wire format (0 bit errors).

        Header (16 B): <4sBBHHHI = ("TWCR", 1, flags, n_layers, n_tiles, n_frames, payload_bytes).
        Each 8-tick stripe packs a column presence bitmap (ceil(C/8) B) + nonzero uint8 bytes.
        """
        n_frames = len(self.frames_u64)
        flags = (1 if use_xor_plane else 0) | 0x02  # bit1 = wbr8_skip enabled
        n_stripes = (n_frames + 7) // 8
        bm_bytes = (self.n_cols + 7) // 8
        payload = bytearray()

        prev_frame = [0] * self.n_words
        effective_frames: list[list[int]] = []
        for f in self.frames_u64:
            if use_xor_plane:
                effective_frames.append([a ^ b for a, b in zip(f, prev_frame)])
                prev_frame = f
            else:
                effective_frames.append(f)

        for s in range(n_stripes):
            t0 = s * 8
            t1 = min(n_frames, t0 + 8)
            # Build per-column 8-bit tick mask across ticks [t0..t1)
            col_bytes = bytearray(self.n_cols)
            stripe_flux = 0
            for dt, t in enumerate(range(t0, t1)):
                bit_val = 1 << dt
                row = effective_frames[t]
                for c in range(self.n_cols):
                    if (row[c >> 6] >> (c & 63)) & 1:
                        col_bytes[c] |= bit_val
                        stripe_flux += 1

            if stripe_flux == 0:
                payload.append(0)  # row_flag = 0 (all-zero stripe skipped!)
            else:
                payload.append(1)  # row_flag = 1 (active stripe)
                payload.extend(struct.pack("<H", min(stripe_flux, 0xFFFF)))
                bm = bytearray(bm_bytes)
                nz = bytearray()
                for c, bval in enumerate(col_bytes):
                    if bval:
                        bm[c >> 3] |= 1 << (c & 7)
                        nz.append(bval)
                payload.extend(bm)
                payload.extend(nz)

        header = struct.pack(
            TWCR_HEADER_FMT,
            TWCR_MAGIC,
            TWCR_VERSION,
            flags,
            self.n_layers,
            self.n_tiles,
            n_frames,
            len(payload),
        )
        return header + bytes(payload)

    @classmethod
    def decode_wire(cls, blob: bytes) -> "TWCRv1PianoRoll":
        """Lossless TWCR-v1 decoder returning an exact TWCRv1PianoRoll instance."""
        _require(len(blob) >= TWCR_HEADER_BYTES, "Truncated TWCR-v1 header")
        magic, version, flags, n_layers, n_tiles, n_frames, payload_bytes = struct.unpack(
            TWCR_HEADER_FMT, blob[:TWCR_HEADER_BYTES]
        )
        _require(magic == TWCR_MAGIC, f"Bad TWCR magic: {magic!r}")
        _require(version == TWCR_VERSION, f"Unsupported TWCR version: {version}")
        _require(len(blob) == TWCR_HEADER_BYTES + payload_bytes, "Payload size mismatch")

        use_xor = bool(flags & 0x01)
        roll = cls(n_layers=n_layers, n_tiles=n_tiles)
        n_stripes = (n_frames + 7) // 8
        bm_bytes = (roll.n_cols + 7) // 8

        raw_frames: list[list[int]] = [[0] * roll.n_words for _ in range(n_frames)]
        off = TWCR_HEADER_BYTES
        for s in range(n_stripes):
            _require(off < len(blob), "Unexpected EOF in TWCR stripe")
            row_flag = blob[off]
            off += 1
            if row_flag == 0:
                continue
            _require(row_flag == 1, f"Unknown TWCR row_flag: {row_flag}")
            _require(off + 2 + bm_bytes <= len(blob), "Truncated TWCR stripe bitmap")
            off += 2  # skip u16 stripe_flux summary
            bm = blob[off : off + bm_bytes]
            off += bm_bytes
            t0 = s * 8
            t1 = min(n_frames, t0 + 8)
            for c in range(roll.n_cols):
                if (bm[c >> 3] >> (c & 7)) & 1:
                    _require(off < len(blob), "Truncated TWCR nonzero bytes")
                    bval = blob[off]
                    off += 1
                    w_i = c >> 6
                    bit_mask = 1 << (c & 63)
                    for dt, t in enumerate(range(t0, t1)):
                        if (bval >> dt) & 1:
                            raw_frames[t][w_i] |= bit_mask

        _require(off == len(blob), "Trailing bytes after TWCR decode")
        if use_xor:
            prev = [0] * roll.n_words
            for rf in raw_frames:
                cur = [a ^ b for a, b in zip(rf, prev)]
                roll.frames_u64.append(cur)
                prev = cur
        else:
            roll.frames_u64 = raw_frames
        return roll
