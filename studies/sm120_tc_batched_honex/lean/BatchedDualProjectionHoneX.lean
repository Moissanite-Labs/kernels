/-
SPDX-License-Identifier: Apache-2.0

Formal verification certificates (pure Lean 4 `Init`, zero external dependencies,
zero `sorry`, zero `axiom`, zero `omega`, zero `native_decide`) for:
  1. Batched Matrix Dual-Projection Identity over arbitrary B-column activations
     and gated Tensor-Core branch decomposition (zero inner-loop Hadamard butterflies).
  2. Exact bit-width accounting and arithmetic-intensity roofline crossover B*
     between SIMT decode GEMV and Tensor-Core MMA.
  3. GPU-resident 24-byte strictly-causal Hone-X controller epilogue:
     two's-complement floor shift, invariant box preservation, hard debt cap,
     non-finite (NaN/Inf) fail-closed escalation overriding the debt cap without
     corrupting persistent state, multi-sequence disjoint-state commutativity,
     and commutative/associative parallel Top-2 logit reduction.
-/

namespace BatchedDualProjectionHoneX

/-! ## Part I: Finite Sums & Exact Batched Matrix Dual-Projection Identity -/

/-- Recursive integer sum `∑_{i=0}^{n-1} f i`. -/
def sumN : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumN n f + f n

theorem sumN_congr {n : Nat} {f g : Nat → Int}
    (h : ∀ i, i < n → f i = g i) : sumN n f = sumN n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumN]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumN_add (n : Nat) (f g : Nat → Int) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN]
    rw [ih]
    rw [Int.add_assoc, Int.add_assoc]
    have hswap : sumN k g + (f k + g k) = f k + (sumN k g + g k) := by
      rw [← Int.add_assoc, Int.add_comm (sumN k g) (f k), Int.add_assoc]
    rw [hswap]

theorem sumN_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumN n (fun i => c * f i) = c * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN]
    rw [ih, ← Int.mul_add]

theorem sumN_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumN n (fun i => f i * c) = sumN n f * c := by
  induction n with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN]
    rw [ih, ← Int.add_mul]

theorem sumN_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumN m (fun i => sumN n (fun j => f i j)) =
    sumN n (fun j => sumN m (fun i => f i j)) := by
  induction m with
  | zero =>
    induction n with
    | zero => rfl
    | succ k ihk =>
      change 0 = sumN k (fun j => sumN 0 (fun i => f i j)) + 0
      rw [← ihk]
      rfl
  | succ p ihp =>
    simp only [sumN]
    rw [ihp, ← sumN_add]

/-- 4-bit popcount for index range `0..15`. -/
def popcount4 (n : Nat) : Nat :=
  (n % 2) + ((n / 2) % 2) + ((n / 4) % 2) + ((n / 8) % 2)

/-- Unnormalized 16x16 Walsh-Hadamard entry `H_16[i, j] ∈ {-1, +1}`. -/
def h16Entry (i j : Nat) : Int :=
  if popcount4 (Nat.land i j) % 2 == 0 then 1 else -1

/-- Theorem 1: `H_16` is symmetric on `Fin 16 × Fin 16`. -/
theorem h16_symm : ∀ i j : Fin 16, h16Entry i.val j.val = h16Entry j.val i.val := by
  decide

/-- Theorem 2: Diagonal of `H_16^T H_16` equals `16`. -/
theorem h16_orthog_self :
    ∀ i : Fin 16, sumN 16 (fun k => h16Entry i.val k * h16Entry k i.val) = 16 := by
  decide

/-- Theorem 3: Off-diagonal of `H_16^T H_16` equals `0`. -/
theorem h16_orthog_ne :
    ∀ i j : Fin 16, i ≠ j →
      sumN 16 (fun k => h16Entry i.val k * h16Entry k j.val) = 0 := by
  decide

/-- Exact integer weight reconstruction for a 16-element block (scaled by 4 on Hadamard
    so every coefficient stays in `Int`):
    `gate = true`  => `4 * μ + ∑_{k=0}^{15} H_16[j, k] * z[k]` (i.e. `4 * (μ + H_norm z)`),
    `gate = false` => `4 * z[j]`. -/
def deqBlockScaled (mu : Int) (gate : Bool) (z : Nat → Int) (j : Nat) : Int :=
  if gate then
    4 * mu + sumN 16 (fun k => h16Entry j k * z k)
  else
    4 * z j

/-- Pre-transformed batched activation column `Y_fwht[k, b] = (H_16 X)[k, b]`. -/
def actFwht16 (X : Nat → Nat → Int) (k b : Nat) : Int :=
  sumN 16 (fun j => h16Entry k j * X j b)

/-- Pre-transformed batched activation block sum `s[b] = (1^T X)[b]`. -/
def actSum16 (X : Nat → Nat → Int) (b : Nat) : Int :=
  sumN 16 (fun j => X j b)

/-- Theorem 4: Exact Batched Single-Block Dual-Projection Identity.
    For arbitrary `B`-column activation matrix `X : Nat → Nat → Int` and any column `b`,
    dotting the reconstructed block against column `b` equals the pre-projected form
    with ZERO Hadamard butterflies inside the weight loop. -/
theorem batched_block_dual_proj
    (mu : Int) (gate : Bool) (z : Nat → Int) (X : Nat → Nat → Int) (b : Nat) :
    sumN 16 (fun j => deqBlockScaled mu gate z j * X j b) =
    if gate then
      4 * mu * actSum16 X b + sumN 16 (fun k => z k * actFwht16 X k b)
    else
      4 * sumN 16 (fun j => z j * X j b) := by
  cases gate with
  | false =>
    change sumN 16 (fun j => (if false = true then 4 * mu + sumN 16 (fun k => h16Entry j k * z k) else 4 * z j) * X j b) =
           4 * sumN 16 (fun j => z j * X j b)
    have h0 : sumN 16 (fun j => (if false = true then 4 * mu + sumN 16 (fun k => h16Entry j k * z k) else 4 * z j) * X j b) =
              sumN 16 (fun j => 4 * (z j * X j b)) := by
      apply sumN_congr
      intro j _
      exact Int.mul_assoc 4 (z j) (X j b)
    rw [h0, sumN_mul_left]
  | true =>
    change sumN 16 (fun j => (if true = true then 4 * mu + sumN 16 (fun k => h16Entry j k * z k) else 4 * z j) * X j b) =
           4 * mu * sumN 16 (fun j => X j b) + sumN 16 (fun k => z k * sumN 16 (fun j => h16Entry k j * X j b))
    have hsplit :
        sumN 16 (fun j => (if true = true then 4 * mu + sumN 16 (fun k => h16Entry j k * z k) else 4 * z j) * X j b) =
        sumN 16 (fun j => 4 * mu * X j b) +
        sumN 16 (fun j => sumN 16 (fun k => h16Entry j k * z k) * X j b) := by
      rw [← sumN_add]
      apply sumN_congr
      intro j _
      exact Int.add_mul (4 * mu) (sumN 16 (fun k => h16Entry j k * z k)) (X j b)
    rw [hsplit]
    have hmu : sumN 16 (fun j => 4 * mu * X j b) = 4 * mu * sumN 16 (fun j => X j b) :=
      sumN_mul_left 16 (4 * mu) (fun j => X j b)
    rw [hmu]
    have hinner :
        sumN 16 (fun j => sumN 16 (fun k => h16Entry j k * z k) * X j b) =
        sumN 16 (fun k => z k * sumN 16 (fun j => h16Entry k j * X j b)) := by
      have h1 :
          sumN 16 (fun j => sumN 16 (fun k => h16Entry j k * z k) * X j b) =
          sumN 16 (fun j => sumN 16 (fun k => h16Entry j k * z k * X j b)) := by
        apply sumN_congr
        intro j _
        rw [← sumN_mul_right]
      rw [h1, sumN_swap]
      apply sumN_congr
      intro k hk
      rw [← sumN_mul_left]
      apply sumN_congr
      intro j hj
      have hsym : h16Entry j k = h16Entry k j := h16_symm ⟨j, hj⟩ ⟨k, hk⟩
      rw [hsym]
      rw [Int.mul_comm (h16Entry k j) (z k), Int.mul_assoc]
    rw [hinner]

/-- Masked latent block for dual-branch Tensor-Core decomposition:
    `Z0` holds raw-domain blocks (`gate = false`), `Z1` holds Hadamard-domain blocks (`gate = true`). -/
def maskedRaw (gate : Bool) (v : Int) : Int := if gate then 0 else v
def maskedFwht (gate : Bool) (v : Int) : Int := if gate then v else 0

/-- Theorem 5: Exact Gated Tensor-Core Dual-Branch Decomposition (single block, any batch column `b`).
    Partitioning registers into `Z0` and `Z1` evaluates
    `W_scaled X = 4 * Z0 * X_raw + Z1 * (H_16 X) + 4 * M1 * (1^T X)`
    identically for both `gate = false` and `gate = true`. -/
theorem batched_dual_proj_gated_partition
    (mu : Int) (gate : Bool) (z : Nat → Int) (X : Nat → Nat → Int) (b : Nat) :
    sumN 16 (fun j => deqBlockScaled mu gate z j * X j b) =
    4 * sumN 16 (fun j => maskedRaw gate (z j) * X j b) +
    sumN 16 (fun k => maskedFwht gate (z k) * actFwht16 X k b) +
    4 * maskedFwht gate mu * actSum16 X b := by
  rw [batched_block_dual_proj]
  cases gate with
  | false =>
    have hz0 : sumN 16 (fun j => maskedRaw false (z j) * X j b) = sumN 16 (fun j => z j * X j b) := by
      apply sumN_congr; intro j _; rfl
    have hz1 : sumN 16 (fun k => maskedFwht false (z k) * actFwht16 X k b) = 0 := by
      have h1 : sumN 16 (fun k => maskedFwht false (z k) * actFwht16 X k b) =
                sumN 16 (fun k => (0 : Int) * actFwht16 X k b) := by
        apply sumN_congr; intro k _; rfl
      rw [h1, sumN_mul_left, Int.zero_mul]
    change 4 * sumN 16 (fun j => z j * X j b) =
           4 * sumN 16 (fun j => maskedRaw false (z j) * X j b) +
           sumN 16 (fun k => maskedFwht false (z k) * actFwht16 X k b) +
           4 * 0 * actSum16 X b
    rw [hz0, hz1, Int.add_zero, Int.mul_zero, Int.zero_mul, Int.add_zero]
  | true =>
    have hz0 : sumN 16 (fun j => maskedRaw true (z j) * X j b) = 0 := by
      have h1 : sumN 16 (fun j => maskedRaw true (z j) * X j b) =
                sumN 16 (fun j => (0 : Int) * X j b) := by
        apply sumN_congr; intro j _; rfl
      rw [h1, sumN_mul_left, Int.zero_mul]
    have hz1 : sumN 16 (fun k => maskedFwht true (z k) * actFwht16 X k b) =
               sumN 16 (fun k => z k * actFwht16 X k b) := by
      apply sumN_congr; intro k _; rfl
    change 4 * mu * actSum16 X b + sumN 16 (fun k => z k * actFwht16 X k b) =
           4 * sumN 16 (fun j => maskedRaw true (z j) * X j b) +
           sumN 16 (fun k => maskedFwht true (z k) * actFwht16 X k b) +
           4 * mu * actSum16 X b
    rw [hz0, hz1, Int.mul_zero, Int.zero_add, Int.add_comm]

/-- Theorem 6: Multi-Block Batched Matrix Dual-Projection over arbitrary `G` K-blocks
    and arbitrary output row `i` and batch column `b`. -/
theorem batched_dual_proj_multi_block
    (G : Nat)
    (mu : Nat → Nat → Int)
    (gate : Nat → Nat → Bool)
    (z : Nat → Nat → Nat → Int)
    (X : Nat → Nat → Nat → Int)
    (i b : Nat) :
    sumN G (fun g => sumN 16 (fun j => deqBlockScaled (mu i g) (gate i g) (z i g) j * X g j b)) =
    4 * sumN G (fun g => sumN 16 (fun j => maskedRaw (gate i g) (z i g j) * X g j b)) +
    sumN G (fun g => sumN 16 (fun k => maskedFwht (gate i g) (z i g k) * actFwht16 (X g) k b)) +
    4 * sumN G (fun g => maskedFwht (gate i g) (mu i g) * actSum16 (X g) b) := by
  have hstep :
      sumN G (fun g => sumN 16 (fun j => deqBlockScaled (mu i g) (gate i g) (z i g) j * X g j b)) =
      sumN G (fun g =>
        (4 * sumN 16 (fun j => maskedRaw (gate i g) (z i g j) * X g j b) +
         sumN 16 (fun k => maskedFwht (gate i g) (z i g k) * actFwht16 (X g) k b)) +
        4 * maskedFwht (gate i g) (mu i g) * actSum16 (X g) b) := by
    apply sumN_congr
    intro g _
    exact batched_dual_proj_gated_partition (mu i g) (gate i g) (z i g) (X g) b
  rw [hstep]
  rw [sumN_add, sumN_add]
  rw [sumN_mul_left]
  have hmu4 :
      sumN G (fun g => 4 * maskedFwht (gate i g) (mu i g) * actSum16 (X g) b) =
      4 * sumN G (fun g => maskedFwht (gate i g) (mu i g) * actSum16 (X g) b) := by
    rw [← sumN_mul_left]
    apply sumN_congr
    intro g _
    rw [Int.mul_assoc]
  rw [hmu4]

/-- Theorem 7: Common Reference-Scale Factorization Commutes with Batched MMA Accumulation.
    Factoring `g_ref` out of the K-loop preserves exact accumulation. -/
theorem scale_factor_commutes (G : Nat) (g_ref : Int) (accTerm : Nat → Int) :
    sumN G (fun g => g_ref * accTerm g) = g_ref * sumN G accTerm :=
  sumN_mul_left G g_ref accTerm

/-- Theorem 8: Butterfly Amortization Ratio.
    Precomputing `H_16 X` once per batch uses `4 * B * K` butterfly ops vs `4 * N * B * K`
    inside an `N`-row GEMM, saving strictly `(N - 1) * 4 * B * K` operations whenever `N ≥ 2`. -/
theorem pretransform_amortization_strict
    (N B K : Nat) (hN : 2 ≤ N) (hB : 1 ≤ B) (hK : 1 ≤ K) :
    4 * B * K < 4 * N * B * K := by
  have h1 : 1 < N := Nat.lt_of_lt_of_le (by decide : 1 < 2) hN
  have hBK : 0 < 4 * B * K := by
    have h4B : 0 < 4 * B := Nat.mul_pos (by decide : 0 < 4) (Nat.lt_of_lt_of_le (by decide : 0 < 1) hB)
    exact Nat.mul_pos h4B (Nat.lt_of_lt_of_le (by decide : 0 < 1) hK)
  have hmul : 1 * (4 * B * K) < N * (4 * B * K) :=
    Nat.mul_lt_mul_of_pos_right h1 hBK
  rw [Nat.one_mul] at hmul
  have hreassoc : N * (4 * B * K) = 4 * N * B * K := by
    rw [← Nat.mul_assoc, ← Nat.mul_assoc, Nat.mul_comm N 4]
  rw [hreassoc] at hmul
  exact hmul

/-! ## Part II: Bit-Width Accounting & Arithmetic-Intensity Crossover B* -/

/-- Exact bits per 16-weight block for Plain NVFP4 (`16*4 + 8 = 72`),
    Joint1b x 4/6 (`16*4 + 8 + 16 + 1 = 89`), and BF16 (`16*16 = 256`). -/
def plainNvfp4Bits16 : Nat := 16 * 4 + 8
def joint1b46Bits16  : Nat := 16 * 4 + 8 + 16 + 1
def bf16Bits16       : Nat := 16 * 16

/-- Theorem 9: Exact block bit-widths (`72`, `89`, `256` bits per 16 weights = `4.5`, `5.5625`, `16.0` bpw). -/
theorem exact_block_bit_widths :
    plainNvfp4Bits16 = 72 ∧ joint1b46Bits16 = 89 ∧ bf16Bits16 = 256 := by
  decide

/-- Theorem 10: Exact theoretical DRAM bandwidth advantage of Joint1b x 4/6 over BF16
    lies strictly in `(2.87, 2.88)` (exact integer cross-multiplication: `256/89`). -/
theorem joint1b46_vs_bf16_bw_bounds :
    joint1b46Bits16 * 287 < bf16Bits16 * 100 ∧
    bf16Bits16 * 100 < joint1b46Bits16 * 288 := by
  decide

/-- Theorem 11: Exact Joint1b x 4/6 metadata overhead over Plain NVFP4 is strictly `< 24%` (`89/72`). -/
theorem joint1b46_vs_plain_overhead_lt_24pct :
    joint1b46Bits16 * 100 < plainNvfp4Bits16 * 124 := by
  decide

/-- Roofline ridge condition (division-free):
    For `b16` bits per 16 weights (`b16 / 128` bytes/weight) and `2` FLOPs/weight/token,
    batch `B` exceeds the compute ridge point of peak throughput `F_gflops` (GFLOP/s)
    at memory bandwidth `R_gbs` (GB/s) iff `256 * B * R_gbs > b16 * F_gflops`. -/
def exceedsRidge (B b16 R_gbs F_gflops : Nat) : Prop :=
  b16 * F_gflops < 256 * B * R_gbs

/-- Theorem 12: Monotonicity of compute-boundedness in batch size `B`. -/
theorem exceedsRidge_mono_B {B1 B2 b16 R F : Nat}
    (hB : B1 ≤ B2) (hR : exceedsRidge B1 b16 R F) :
    exceedsRidge B2 b16 R F := by
  unfold exceedsRidge at *
  have h1 : 256 * B1 ≤ 256 * B2 := Nat.mul_le_mul_left 256 hB
  have h2 : 256 * B1 * R ≤ 256 * B2 * R := Nat.mul_le_mul_right R h1
  exact Nat.lt_of_lt_of_le hR h2

/-- Theorem 13: Tensor-Core MMA strictly dominates SIMT once batch `B` is compute-bound
    on SIMT (`F_simt < F_tc`) and `B` exceeds the SIMT ridge point (scaled time comparison:
    `T_simt = B / F_simt > max(b16 / (256 R), B / F_tc)` cross-multiplied by `256 R F_simt F_tc`). -/
theorem tc_dominates_simt_above_ridge
    (B b16 R F_simt F_tc : Nat)
    (hB : 0 < B) (hR : 0 < R) (hFsimt : 0 < F_simt)
    (hFast : F_simt < F_tc)
    (hRidge : exceedsRidge B b16 R F_simt) :
    (b16 * F_simt * F_tc < 256 * B * R * F_tc) ∧
    (256 * B * R * F_simt < 256 * B * R * F_tc) := by
  have hFtc : 0 < F_tc := Nat.lt_trans hFsimt hFast
  constructor
  · exact Nat.mul_lt_mul_of_pos_right hRidge hFtc
  · have hpos : 0 < 256 * B * R :=
      Nat.mul_pos (Nat.mul_pos (by decide : 0 < 256) hB) hR
    exact Nat.mul_lt_mul_of_pos_left hFast hpos

/-- Theorem 14: Concrete Blackwell RTX PRO 4500 (`R = 770 GB/s`, `b16 = 89` for Joint1b x 4/6,
    effective SIMT `HFMA2` `F_simt = 22000 GFLOP/s`, TC `HMMA.16816` `F_tc = 92000 GFLOP/s`)
    exact ridge witness:
    - `B = 8` is still below the `22 TFLOPS` SIMT ridge (`89 * 22000 > 256 * 8 * 770`),
    - `B = 10` strictly exceeds the SIMT ridge (`89 * 22000 < 256 * 10 * 770`),
    - `B = 32` remains strictly below the `92 TFLOPS` Tensor-Core ridge (`256 * 32 * 770 < 89 * 92000`),
      so Tensor-Core MMA remains memory-bandwidth-efficient across the core batched decode window `B = 8..32`! -/
theorem sm120_concrete_ridge_witness :
    ¬ exceedsRidge 8 joint1b46Bits16 770 22000 ∧
    exceedsRidge 10 joint1b46Bits16 770 22000 ∧
    ¬ exceedsRidge 32 joint1b46Bits16 770 92000 ∧
    exceedsRidge 64 joint1b46Bits16 770 92000 := by
  unfold exceedsRidge joint1b46Bits16
  decide

/-! ## Part III: GPU-Resident Hone-X 24B Epilogue, Fail-Closed Bounds & Batched Determinism -/

def SCALE32     : Int := 4294967296          -- 2^32
def SCALE16     : Int := 65536               -- 2^16
def M_MAX_Q32   : Int := 256 * SCALE32       -- 256 * 2^32
def TAU_FLOOR   : Int := 1073741824          -- 0.25 * 2^32
def DRIFT_MAX   : Int := SCALE32

/-- Exact 3 x int64_t (24-byte) persistent state matching `honex_24b_ref.h`. -/
structure HoneX24State where
  tau_q32   : Int
  debt_q32  : Int
  drift_q32 : Int
  deriving DecidableEq, Repr

/-- Exact controller configuration matching `honex_24b_ref.h`. -/
structure HoneX24Config where
  p_star_q16    : Nat
  kp_pos_shift  : Nat
  kp_neg_shift  : Nat
  beta_shift    : Nat
  eta_slow      : Nat
  eta_med       : Nat
  eta_fast_down : Nat
  eta_fast_up   : Nat
  d_hard_q32    : Int
  d_max_q32     : Int
  deriving DecidableEq, Repr

def validConfig (cfg : HoneX24Config) : Prop :=
  1 ≤ cfg.p_star_q16 ∧ cfg.p_star_q16 ≤ 65535 ∧
  0 ≤ cfg.d_hard_q32 ∧ cfg.d_hard_q32 + SCALE32 ≤ cfg.d_max_q32 ∧
  cfg.d_max_q32 ≤ M_MAX_Q32

def clampInt (x lo hi : Int) : Int :=
  if x < lo then lo else if x > hi then hi else x

/-- Two's-complement exact floor division by `2^k` matching `honex24_fshr64`. -/
def fshrInt (x : Int) (k : Nat) : Int :=
  if k == 0 then x
  else if 0 ≤ x then Int.ediv x (Int.ofNat (Nat.pow 2 k))
  else -(Int.ediv (-1 - x) (Int.ofNat (Nat.pow 2 k))) - 1

/-- Theorem 15: Exact clamp range invariant (`lo ≤ hi → lo ≤ clamp x lo hi ≤ hi`). -/
theorem clampInt_bounds (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clampInt x lo hi ∧ clampInt x lo hi ≤ hi := by
  unfold clampInt
  by_cases h1 : x < lo
  · simp only [h1, ↓reduceIte]
    exact ⟨Int.le_refl lo, h⟩
  · simp only [h1, ↓reduceIte]
    have hge : lo ≤ x := Int.not_lt.mp h1
    by_cases h2 : x > hi
    · simp only [h2, ↓reduceIte]
      exact ⟨h, Int.le_refl hi⟩
    · simp only [h2, ↓reduceIte]
      have hle : x ≤ hi := Int.not_lt.mp h2
      exact ⟨hge, hle⟩

/-- Theorem 16: Two's-complement floor shift matches Euclidean floor division `Int.ediv`
    for EVERY `x : Int` and shift `k : Nat`. -/
theorem fshrInt_eq_ediv (x : Int) (k : Nat) :
    fshrInt x k = Int.ediv x (Int.ofNat (Nat.pow 2 k)) := by
  cases k with
  | zero =>
    unfold fshrInt
    exact (Int.ediv_one x).symm
  | succ k' =>
    unfold fshrInt
    have hkf : (Nat.succ k' == 0) = false := rfl
    rw [hkf]
    cases x with
    | ofNat n =>
      have hx : (0 : Int) ≤ Int.ofNat n := Int.natCast_nonneg n
      simp only [Bool.false_eq_true, ↓reduceIte, hx]
    | negSucc n =>
      have hx : ¬ ((0 : Int) ≤ Int.negSucc n) := fun h => by
        cases h
      simp only [Bool.false_eq_true, ↓reduceIte, hx]
      have hd_pos : 0 < Nat.pow 2 (Nat.succ k') := Nat.pow_pos (by decide : 0 < 2)
      have hneg1 : (-1 : Int) - Int.negSucc n = Int.ofNat n := by
        change (-1 : Int) - (-(Int.ofNat n + 1)) = Int.ofNat n
        rw [Int.sub_eq_add_neg, Int.neg_neg, Int.add_comm, Int.add_assoc]
        have h1 : (1 : Int) + (-1 : Int) = 0 := rfl
        rw [h1, Int.add_zero]
      rw [hneg1]
      cases hpow : Nat.pow 2 (Nat.succ k') with
      | zero =>
        rw [hpow] at hd_pos
        exact absurd hd_pos (Nat.lt_irrefl 0)
      | succ d =>
        change -(Int.ofNat (n / (d + 1))) - 1 = Int.negSucc (n / (d + 1))
        rw [Int.negSucc_eq, Int.neg_add, Int.sub_eq_add_neg]
        rfl

/-- Exact pure-integer `Hone-X 24B` single-step transition matching `honex24_step`. -/
def honexStep (st : HoneX24State) (cfg : HoneX24Config) (margin_q32 : Int) :
    Bool × HoneX24State :=
  let m := clampInt margin_q32 0 M_MAX_Q32
  let p_star_q32 : Int := Int.ofNat cfg.p_star_q16 * SCALE16
  let scale := if st.tau_q32 > TAU_FLOOR then st.tau_q32 else TAU_FLOOR
  let scale_q16 := fshrInt scale 16
  let debt_q16 := fshrInt st.debt_q32 16
  let kp_s := if st.debt_q32 > 0 then cfg.kp_pos_shift else cfg.kp_neg_shift
  let adj_q32 := fshrInt (scale_q16 * debt_q16) kp_s
  let tau_eff := clampInt (st.tau_q32 - adj_q32) 0 M_MAX_Q32
  let esc : Bool := if st.debt_q32 ≥ cfg.d_hard_q32 then false else decide (m ≤ tau_eff)
  let q_ind : Bool := decide (m ≤ st.tau_q32)
  let one_minus_p := SCALE32 - p_star_q32
  let hi_fast := fshrInt one_minus_p 3
  let hi_med  := fshrInt one_minus_p 4
  let lo_fast := -fshrInt (p_star_q32 * 3) 2
  let lo_med  := -fshrInt p_star_q32 1
  let eta_shift :=
    if st.drift_q32 ≥ hi_fast then cfg.eta_fast_down
    else if st.drift_q32 ≤ lo_fast then cfg.eta_fast_up
    else if st.drift_q32 ≥ hi_med ∨ st.drift_q32 ≤ lo_med then cfg.eta_med
    else cfg.eta_slow
  let err_q16 : Int := (if q_ind then SCALE16 else 0) - Int.ofNat cfg.p_star_q16
  let eta_raw := fshrInt scale (16 + eta_shift)
  let eta_q16 := if eta_raw < 1 then 1 else eta_raw
  let delta_tau := eta_q16 * err_q16
  let tau_next := clampInt (st.tau_q32 - delta_tau) 0 M_MAX_Q32
  let esc_q32 : Int := if esc then SCALE32 else 0
  let debt_next := clampInt (st.debt_q32 + (esc_q32 - p_star_q32)) (-cfg.d_max_q32) cfg.d_max_q32
  let q_err_q32 : Int := (if q_ind then SCALE32 else 0) - p_star_q32
  let drift_step := fshrInt (q_err_q32 - st.drift_q32) cfg.beta_shift
  let drift_next := clampInt (st.drift_q32 + drift_step) (-DRIFT_MAX) DRIFT_MAX
  (esc, ⟨tau_next, debt_next, drift_next⟩)

/-- State invariant box predicate for `HoneX24State`. -/
def stateInBox (cfg : HoneX24Config) (st : HoneX24State) : Prop :=
  (0 ≤ st.tau_q32 ∧ st.tau_q32 ≤ M_MAX_Q32) ∧
  (-cfg.d_max_q32 ≤ st.debt_q32 ∧ st.debt_q32 ≤ cfg.d_max_q32) ∧
  (-DRIFT_MAX ≤ st.drift_q32 ∧ st.drift_q32 ≤ DRIFT_MAX)

/-- Helper: `0 ≤ cfg.d_max_q32` for any valid config, so `-d_max ≤ d_max`. -/
theorem validConfig_neg_dmax_le_dmax {cfg : HoneX24Config} (hcfg : validConfig cfg) :
    -cfg.d_max_q32 ≤ cfg.d_max_q32 := by
  have hd0 : 0 ≤ cfg.d_hard_q32 := hcfg.2.2.1
  have hsc : (0 : Int) ≤ SCALE32 := by decide
  have hsum : 0 ≤ cfg.d_hard_q32 + SCALE32 := Int.add_nonneg hd0 hsc
  have hdm : 0 ≤ cfg.d_max_q32 := Int.le_trans hsum hcfg.2.2.2.1
  have hneg : -cfg.d_max_q32 ≤ 0 := Int.neg_nonpos_of_nonneg hdm
  exact Int.le_trans hneg hdm

/-- Theorem 17: `honexStep` unconditionally preserves the 24-byte state invariant box
    for EVERY valid config, EVERY prior state, and EVERY integer margin. -/
theorem honex_step_preserves_box
    (st : HoneX24State) (cfg : HoneX24Config) (hcfg : validConfig cfg) (m : Int) :
    stateInBox cfg (honexStep st cfg m).2 := by
  unfold honexStep stateInBox
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · exact clampInt_bounds _ 0 M_MAX_Q32 (by decide)
  · exact clampInt_bounds _ (-cfg.d_max_q32) cfg.d_max_q32 (validConfig_neg_dmax_le_dmax hcfg)
  · exact clampInt_bounds _ (-DRIFT_MAX) DRIFT_MAX (by decide)

/-- Theorem 18: Unconditional hard debt cap on finite margins — when `debt_q32 ≥ d_hard_q32`,
    `honexStep` returns `esc = false` regardless of how small the finite margin is. -/
theorem honex_hard_debt_cap_blocks_finite
    (st : HoneX24State) (cfg : HoneX24Config) (m : Int)
    (hdebt : st.debt_q32 ≥ cfg.d_hard_q32) :
    (honexStep st cfg m).1 = false := by
  unfold honexStep
  dsimp only
  simp [hdebt]

/-- GPU-resident fused LM-Head epilogue step:
    - `some m` => finite margin quantized to Q32.32, dispatched to exact `honexStep`.
    - `none`   => non-finite (`NaN` / `+Inf` / `-Inf`) logit corruption sentinel:
                  fail-closed escalates (`esc = true`) AND freezes the 24-byte state. -/
def gpuEpilogueStep (st : HoneX24State) (cfg : HoneX24Config) (marginOpt : Option Int) :
    Bool × HoneX24State :=
  match marginOpt with
  | none   => (true, st)
  | some m => honexStep st cfg m

/-- Theorem 19: Non-finite (`NaN`/`Inf`) logit corruption ALWAYS fails closed (`esc = true`),
    strictly overriding the hard debt cap (`debt_q32 ≥ d_hard_q32`), while freezing persistent state. -/
theorem gpu_epilogue_nonfinite_fail_closed
    (st : HoneX24State) (cfg : HoneX24Config) :
    (gpuEpilogueStep st cfg none).1 = true ∧
    (gpuEpilogueStep st cfg none).2 = st :=
  ⟨rfl, rfl⟩

/-- Theorem 20: GPU epilogue step preserves the invariant box for BOTH finite and non-finite inputs. -/
theorem gpu_epilogue_preserves_box
    (st : HoneX24State) (cfg : HoneX24Config)
    (hcfg : validConfig cfg) (hst : stateInBox cfg st) (m : Option Int) :
    stateInBox cfg (gpuEpilogueStep st cfg m).2 := by
  cases m with
  | none => exact hst
  | some v => exact honex_step_preserves_box st cfg hcfg v

/-- Batched multi-sequence state map (`seq_id → HoneX24State`). -/
abbrev BatchState := Nat → HoneX24State

/-- Update a single sequence slot `b` inside a batched GPU state table. -/
def updateSeq (S : BatchState) (b : Nat) (cfg : HoneX24Config) (m : Option Int) : BatchState :=
  fun k => if k == b then (gpuEpilogueStep (S b) cfg m).2 else S k

/-- Theorem 21: Multi-Sequence Disjoint-State Commutativity (GPU Determinism).
    For any two distinct batch sequences `b1 ≠ b2`, arbitrary GPU CTA/warp completion order
    yields the EXACT bit-identical batched `HoneX24State` across every sequence `k`. -/
theorem batched_disjoint_seq_commute
    (S : BatchState) (cfg : HoneX24Config)
    (b1 b2 : Nat) (hne : b1 ≠ b2)
    (m1 m2 : Option Int) (k : Nat) :
    updateSeq (updateSeq S b1 cfg m1) b2 cfg m2 k =
    updateSeq (updateSeq S b2 cfg m2) b1 cfg m1 k := by
  unfold updateSeq
  cases hk2 : (k == b2) with
  | true =>
    have hkb2 : k = b2 := Nat.eq_of_beq_eq_true hk2
    have hne_kb1 : (k == b1) = false := by
      cases h : (k == b1) with
      | false => rfl
      | true => exact absurd ((Nat.eq_of_beq_eq_true h).symm.trans hkb2) hne
    have hne_b2b1 : (b2 == b1) = false := by
      cases h : (b2 == b1) with
      | false => rfl
      | true => exact absurd (Nat.eq_of_beq_eq_true h).symm hne
    simp only [hne_kb1, hne_b2b1, Bool.false_eq_true, ↓reduceIte]
  | false =>
    cases hk1 : (k == b1) with
    | true =>
      have hne_b1b2 : (b1 == b2) = false := by
        cases h : (b1 == b2) with
        | false => rfl
        | true => exact absurd (Nat.eq_of_beq_eq_true h) hne
      simp only [hne_b1b2, Bool.false_eq_true, ↓reduceIte]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]

/-- Fold a list of batched `(seq_id, marginOpt)` epilogue updates. -/
def foldBatchUpdates (cfg : HoneX24Config) : List (Nat × Option Int) → BatchState → BatchState
  | [], S => S
  | (b, m) :: rest, S => foldBatchUpdates cfg rest (updateSeq S b cfg m)

/-- Theorem 22: Arbitrary-length batched epilogue execution preserves the 24-byte invariant
    box simultaneously across ALL sequences in the batch. -/
theorem batched_fold_preserves_all_boxes
    (cfg : HoneX24Config) (hcfg : validConfig cfg)
    (updates : List (Nat × Option Int)) (S : BatchState)
    (hS : ∀ k, stateInBox cfg (S k)) :
    ∀ k, stateInBox cfg (foldBatchUpdates cfg updates S k) := by
  induction updates generalizing S with
  | nil => exact hS
  | cons u rest ih =>
    cases u with
    | mk b m =>
      apply ih
      intro k
      unfold updateSeq
      by_cases hkb : k == b
      · simp only [hkb, ↓reduceIte]
        exact gpu_epilogue_preserves_box (S b) cfg hcfg (hS b) m
      · simp only [hkb, Bool.false_eq_true, ↓reduceIte]
        exact hS k

/-! ## Part IV: Exact Commutative & Associative Parallel Top-2 Logit Reduction -/

/-- Scored vocabulary entry `(val, idx)` with deterministic lowest-index tie breaking. -/
structure ScoredEntry where
  val : Int
  idx : Nat
  deriving DecidableEq, Repr

/-- Total linear order: `a ≤ b` iff `a.val < b.val` or (`a.val = b.val` and `b.idx ≤ a.idx`),
    so higher score wins and ties break deterministically toward smaller vocabulary index. -/
def leEntry (a b : ScoredEntry) : Prop :=
  a.val < b.val ∨ (a.val = b.val ∧ b.idx ≤ a.idx)

instance (a b : ScoredEntry) : Decidable (leEntry a b) := by
  unfold leEntry
  infer_instance

theorem leEntry_refl (a : ScoredEntry) : leEntry a a :=
  Or.inr ⟨rfl, Nat.le_refl a.idx⟩

theorem leEntry_antisymm {a b : ScoredEntry} (h1 : leEntry a b) (h2 : leEntry b a) : a = b := by
  cases a with | mk av ai =>
  cases b with | mk bv bi =>
  unfold leEntry at h1 h2
  dsimp only at h1 h2
  cases h1 with
  | inl hlt =>
    cases h2 with
    | inl hgt => exact absurd (Int.lt_trans hlt hgt) (Int.lt_irrefl av)
    | inr heq => exact absurd (heq.1 ▸ hlt) (Int.lt_irrefl bv)
  | inr heq1 =>
    cases h2 with
    | inl hgt => exact absurd (heq1.1 ▸ hgt) (Int.lt_irrefl av)
    | inr heq2 =>
      have hi : ai = bi := Nat.le_antisymm heq2.2 heq1.2
      rw [heq1.1, hi]

theorem leEntry_trans {a b c : ScoredEntry} (h1 : leEntry a b) (h2 : leEntry b c) :
    leEntry a c := by
  unfold leEntry at *
  cases h1 with
  | inl hlt1 =>
    cases h2 with
    | inl hlt2 => exact Or.inl (Int.lt_trans hlt1 hlt2)
    | inr heq2 => exact Or.inl (heq2.1 ▸ hlt1)
  | inr heq1 =>
    cases h2 with
    | inl hlt2 => exact Or.inl (heq1.1.symm ▸ hlt2)
    | inr heq2 => exact Or.inr ⟨heq1.1.trans heq2.1, Nat.le_trans heq2.2 heq1.2⟩

theorem leEntry_total (a b : ScoredEntry) : leEntry a b ∨ leEntry b a := by
  unfold leEntry
  by_cases hlt : a.val < b.val
  · exact Or.inl (Or.inl hlt)
  · by_cases hgt : b.val < a.val
    · exact Or.inr (Or.inl hgt)
    · have heq : a.val = b.val := Int.le_antisymm (Int.not_lt.mp hgt) (Int.not_lt.mp hlt)
      cases Nat.le_total b.idx a.idx with
      | inl hle => exact Or.inl (Or.inr ⟨heq, hle⟩)
      | inr hge => exact Or.inr (Or.inr ⟨heq.symm, hge⟩)

def maxEntry (a b : ScoredEntry) : ScoredEntry :=
  if leEntry a b then b else a

theorem maxEntry_comm (a b : ScoredEntry) : maxEntry a b = maxEntry b a := by
  unfold maxEntry
  by_cases h1 : leEntry a b
  · by_cases h2 : leEntry b a
    · simp only [h1, h2, ↓reduceIte]
      exact (leEntry_antisymm h1 h2).symm
    · simp only [h1, h2, ↓reduceIte]
  · have h2 : leEntry b a := (leEntry_total a b).resolve_left h1
    simp only [h1, h2, ↓reduceIte]

theorem maxEntry_le_right (a b : ScoredEntry) : leEntry b (maxEntry a b) := by
  unfold maxEntry
  by_cases h : leEntry a b
  · simp only [h, ↓reduceIte]
    exact leEntry_refl b
  · simp only [h, ↓reduceIte]
    exact (leEntry_total a b).resolve_left h

theorem maxEntry_le_left (a b : ScoredEntry) : leEntry a (maxEntry a b) := by
  rw [maxEntry_comm]
  exact maxEntry_le_right b a

theorem maxEntry_lub {a b c : ScoredEntry} (ha : leEntry a c) (hb : leEntry b c) :
    leEntry (maxEntry a b) c := by
  unfold maxEntry
  by_cases h : leEntry a b
  · simp only [h, ↓reduceIte]; exact hb
  · simp only [h, ↓reduceIte]; exact ha

theorem maxEntry_assoc (a b c : ScoredEntry) :
    maxEntry (maxEntry a b) c = maxEntry a (maxEntry b c) := by
  apply leEntry_antisymm
  · apply maxEntry_lub
    · apply maxEntry_lub
      · exact maxEntry_le_left a (maxEntry b c)
      · exact leEntry_trans (maxEntry_le_left b c) (maxEntry_le_right a (maxEntry b c))
    · exact leEntry_trans (maxEntry_le_right b c) (maxEntry_le_right a (maxEntry b c))
  · apply maxEntry_lub
    · exact leEntry_trans (maxEntry_le_left a b) (maxEntry_le_left (maxEntry a b) c)
    · apply maxEntry_lub
      · exact leEntry_trans (maxEntry_le_right a b) (maxEntry_le_left (maxEntry a b) c)
      · exact maxEntry_le_right (maxEntry a b) c

theorem maxEntry_eq_right_of_le {a b : ScoredEntry} (h : leEntry a b) : maxEntry a b = b := by
  unfold maxEntry; simp [h]

theorem maxEntry_eq_left_of_le {a b : ScoredEntry} (h : leEntry b a) : maxEntry a b = a := by
  rw [maxEntry_comm]; exact maxEntry_eq_right_of_le h

/-- Ordered Top-2 logit accumulator `(first, second)` with invariant `leEntry second first`. -/
structure Top2 where
  first  : ScoredEntry
  second : ScoredEntry
  deriving DecidableEq, Repr

def Top2Ordered (t : Top2) : Prop := leEntry t.second t.first

/-- Exact 2-branch GPU Top-2 merge matching the CTA/warp epilogue reducer. -/
def mergeTop2 (a b : Top2) : Top2 :=
  if leEntry b.first a.first then
    ⟨a.first, maxEntry a.second b.first⟩
  else
    ⟨b.first, maxEntry b.second a.first⟩

/-- Theorem 23: `mergeTop2` preserves ordering (`second ≤ first`) and non-negative margin
    (`first.val - second.val ≥ 0`). -/
theorem mergeTop2_ordered_and_nonneg_margin
    (a b : Top2) (ha : Top2Ordered a) (hb : Top2Ordered b) :
    Top2Ordered (mergeTop2 a b) ∧
    0 ≤ (mergeTop2 a b).first.val - (mergeTop2 a b).second.val := by
  have hord : Top2Ordered (mergeTop2 a b) := by
    unfold Top2Ordered mergeTop2
    by_cases h : leEntry b.first a.first
    · simp only [h, ↓reduceIte]
      exact maxEntry_lub ha h
    · simp only [h, ↓reduceIte]
      exact maxEntry_lub hb ((leEntry_total b.first a.first).resolve_left h)
  refine ⟨hord, ?_⟩
  have hval : (mergeTop2 a b).second.val ≤ (mergeTop2 a b).first.val := by
    cases hord with
    | inl hlt => exact Int.le_of_lt hlt
    | inr heq => rw [heq.1]; exact Int.le_refl _
  exact Int.sub_nonneg.mpr hval

/-- Theorem 24: `mergeTop2` is unconditionally commutative on ordered Top-2 pairs,
    certifying order-independent parallel CTA/warp Top-2 reduction across the vocabulary. -/
theorem mergeTop2_comm
    (a b : Top2) (ha : Top2Ordered a) (hb : Top2Ordered b) :
    mergeTop2 a b = mergeTop2 b a := by
  unfold mergeTop2
  by_cases h1 : leEntry b.first a.first
  · by_cases h2 : leEntry a.first b.first
    · simp only [h1, h2, ↓reduceIte]
      have heq : a.first = b.first := leEntry_antisymm h2 h1
      have hm1 : maxEntry a.second b.first = b.first :=
        maxEntry_eq_right_of_le (heq ▸ ha)
      have hm2 : maxEntry b.second a.first = a.first :=
        maxEntry_eq_right_of_le (heq.symm ▸ hb)
      rw [hm1, hm2, heq]
    · simp only [h1, h2, ↓reduceIte]
  · have h2 : leEntry a.first b.first := (leEntry_total b.first a.first).resolve_left h1
    simp only [h1, h2, ↓reduceIte]

/-- Theorem 25: `mergeTop2` is unconditionally associative on all Top-2 pairs,
    certifying exact tree-reduction equivalence between any GPU grid partitioning and
    sequential CPU Top-2 scanning. -/
theorem mergeTop2_assoc
    (a b c : Top2) :
    mergeTop2 (mergeTop2 a b) c = mergeTop2 a (mergeTop2 b c) := by
  unfold mergeTop2
  by_cases hab : leEntry b.first a.first
  · by_cases hbc : leEntry c.first b.first
    · have hac : leEntry c.first a.first := leEntry_trans hbc hab
      simp only [hab, hbc, hac, ↓reduceIte]
      have h1 : maxEntry (maxEntry a.second b.first) c.first = maxEntry a.second b.first := by
        apply maxEntry_eq_left_of_le
        exact leEntry_trans hbc (maxEntry_le_right a.second b.first)
      rw [h1]
    · have hcb : leEntry b.first c.first := (leEntry_total c.first b.first).resolve_left hbc
      by_cases hac : leEntry c.first a.first
      · simp only [hab, hbc, hac, ↓reduceIte]
        have h1 : maxEntry (maxEntry a.second b.first) c.first = maxEntry a.second c.first := by
          rw [maxEntry_assoc, maxEntry_eq_right_of_le hcb]
        rw [h1]
      · have hca : leEntry a.first c.first := (leEntry_total c.first a.first).resolve_left hac
        simp only [hab, hbc, hac, ↓reduceIte]
        have h1 : maxEntry (maxEntry c.second b.first) a.first = maxEntry c.second a.first := by
          rw [maxEntry_assoc, maxEntry_eq_right_of_le hab]
        rw [h1]
  · have hba : leEntry a.first b.first := (leEntry_total b.first a.first).resolve_left hab
    by_cases hbc : leEntry c.first b.first
    · simp only [hab, hbc, ↓reduceIte]
      have h1 : maxEntry (maxEntry b.second a.first) c.first =
                maxEntry (maxEntry b.second c.first) a.first := by
        rw [maxEntry_assoc, maxEntry_comm a.first c.first, ← maxEntry_assoc]
      rw [h1]
    · have hcb : leEntry b.first c.first := (leEntry_total c.first b.first).resolve_left hbc
      have hca : leEntry a.first c.first := leEntry_trans hba hcb
      by_cases hac : leEntry c.first a.first
      · -- a.first = b.first = c.first
        have heq_ac : a.first = c.first := leEntry_antisymm hca hac
        have heq_ab : a.first = b.first := leEntry_antisymm hba (heq_ac.symm ▸ hcb)
        exact absurd (heq_ab ▸ leEntry_refl a.first) hab
      · simp only [hab, hbc, hac, ↓reduceIte]
        have h1 : maxEntry (maxEntry c.second b.first) a.first = maxEntry c.second b.first := by
          apply maxEntry_eq_left_of_le
          exact leEntry_trans hba (maxEntry_le_right c.second b.first)
        rw [h1]

end BatchedDualProjectionHoneX
