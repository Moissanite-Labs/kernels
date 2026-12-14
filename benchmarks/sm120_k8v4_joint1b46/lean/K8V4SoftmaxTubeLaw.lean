-- SPDX-License-Identifier: Apache-2.0
/-
  Pure-Init Formal Certificates for the Asymmetric K8V4-FWHT Softmax-Key Wilkinson-Tube Law.
  Zero Mathlib, zero sorry, zero custom axioms, zero omega, zero native_decide.

  Covers four exact algebraic pillars:
    1. Value-perturbation convex linearity (1-Lipschitz stability over arbitrary sequence length).
    2. Exact Key-margin Wilkinson-tube preservation & sign-flip cliff witness vs linear Value bound.
    3. Universal Sylvester-Hadamard orthogonality H_{2^k}^T H_{2^k} = 2^k I_{2^k} for all k,
       specializations for d in {2, 4, 8, 16, 128}, exact inner-product/involution identities,
       and exact 1-hot outlier spreading.
    4. Bit-exact K8V4 nibble pack/unpack 256-state bijection, E2M1 LUT exactness, and iso-bandwidth
       byte-budget identities (200 B == 200 B for K8V4 vs swapped control K4V8).
-/

namespace K8V4SoftmaxTubeLaw

-- ============================================================================
-- Helper arithmetic lemmas (Pure Init, zero omega)
-- ============================================================================

private theorem int_mul_nonneg_le {w a b : Int} (hw : 0 ≤ w) (hab : a ≤ b) : w * a ≤ w * b :=
  Int.mul_le_mul_of_nonneg_left hab hw

private theorem int_add_sub_add (a b c d : Int) :
    (a + b) - (c + d) = (a - c) + (b - d) := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  rw [Int.add_assoc a b, Int.add_left_comm b (-c) (-d), ← Int.add_assoc a (-c)]

-- ============================================================================
-- Pillar 1: Exact Value-Perturbation Convex Linearity (Arbitrary Sequence Length)
-- ============================================================================

def sumNat : List Nat → Nat
  | [] => 0
  | w :: ws => w + sumNat ws

def weightedSum : List Nat → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, v :: vs => (w : Int) * v + weightedSum ws vs

def zipSub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: zipSub as bs

def listBoundedBy (eps : Int) : List Int → List Int → Prop
  | [], [] => True
  | a :: as, b :: bs => (-eps ≤ a - b ∧ a - b ≤ eps) ∧ listBoundedBy eps as bs
  | _, _ => False

def listConst (c : Int) : List Int → Prop
  | [] => True
  | v :: vs => v = c ∧ listConst c vs

/-- Theorem 1: Exact linearity of weighted attention sum under Value perturbation. -/
theorem weightedSum_sub :
    ∀ (ws : List Nat) (vs vs' : List Int),
      ws.length = vs.length → vs.length = vs'.length →
      weightedSum ws vs - weightedSum ws vs' = weightedSum ws (zipSub vs vs')
  | [], [], [], _, _ => by rfl
  | w :: ws, v :: vs, v' :: vs', h1, h2 => by
      have h1' : ws.length = vs.length := Nat.succ.inj h1
      have h2' : vs.length = vs'.length := Nat.succ.inj h2
      have ih := weightedSum_sub ws vs vs' h1' h2'
      simp only [weightedSum, zipSub]
      rw [← ih, Int.mul_sub, int_add_sub_add]
  | [], _ :: _, _, h1, _ => by cases h1
  | _ :: _, [], _, h1, _ => by cases h1
  | _ :: _, _ :: _, [], _, h2 => by cases h2

/-- Theorem 2: Universal upper bound on Value-perturbed weighted attention output. -/
theorem weightedSum_value_upper_bound (eps : Int) :
    ∀ (ws : List Nat) (vs vs' : List Int),
      ws.length = vs.length → listBoundedBy eps vs vs' →
      weightedSum ws vs - weightedSum ws vs' ≤ (sumNat ws : Int) * eps
  | [], [], [], _, _ => by
      simp only [weightedSum, sumNat, Int.sub_self, Int.natCast_zero, Int.zero_mul]
      exact Int.le_refl 0
  | w :: ws, v :: vs, v' :: vs', hlen, ⟨⟨_, hup⟩, hrest⟩ => by
      have hlen' : ws.length = vs.length := Nat.succ.inj hlen
      have ih := weightedSum_value_upper_bound eps ws vs vs' hlen' hrest
      simp only [weightedSum, sumNat, Int.natCast_add, Int.add_mul]
      have hw0 : (0 : Int) ≤ (w : Int) := Int.natCast_nonneg w
      have hterm : (w : Int) * (v - v') ≤ (w : Int) * eps := int_mul_nonneg_le hw0 hup
      rw [int_add_sub_add, ← Int.mul_sub]
      exact Int.add_le_add hterm ih
  | [], _ :: _, _, hlen, _ => by cases hlen
  | _ :: _, [], _, hlen, _ => by cases hlen
  | _ :: _, _ :: _, [], _, hb => by cases hb

/-- Theorem 3: Universal lower bound on Value-perturbed weighted attention output. -/
theorem weightedSum_value_lower_bound (eps : Int) :
    ∀ (ws : List Nat) (vs vs' : List Int),
      ws.length = vs.length → listBoundedBy eps vs vs' →
      -((sumNat ws : Int) * eps) ≤ weightedSum ws vs - weightedSum ws vs'
  | [], [], [], _, _ => by
      simp only [weightedSum, sumNat, Int.sub_self, Int.natCast_zero, Int.zero_mul, Int.neg_zero]
      exact Int.le_refl 0
  | w :: ws, v :: vs, v' :: vs', hlen, ⟨⟨hlo, _⟩, hrest⟩ => by
      have hlen' : ws.length = vs.length := Nat.succ.inj hlen
      have ih := weightedSum_value_lower_bound eps ws vs vs' hlen' hrest
      simp only [weightedSum, sumNat, Int.natCast_add, Int.add_mul, Int.neg_add]
      have hw0 : (0 : Int) ≤ (w : Int) := Int.natCast_nonneg w
      have hterm : -((w : Int) * eps) ≤ (w : Int) * (v - v') := by
        rw [← Int.mul_neg]
        exact int_mul_nonneg_le hw0 hlo
      rw [int_add_sub_add, ← Int.mul_sub]
      exact Int.add_le_add hterm ih
  | [], _ :: _, _, hlen, _ => by cases hlen
  | _ :: _, [], _, hlen, _ => by cases hlen
  | _ :: _, _ :: _, [], _, hb => by cases hb

/-- Theorem 4: Two-sided 1-Lipschitz Value-perturbation stability envelope (independent of length L). -/
theorem weightedSum_value_lipschitz_envelope (eps : Int) (ws : List Nat) (vs vs' : List Int)
    (hlen : ws.length = vs.length) (hb : listBoundedBy eps vs vs') :
    -((sumNat ws : Int) * eps) ≤ weightedSum ws vs - weightedSum ws vs' ∧
    weightedSum ws vs - weightedSum ws vs' ≤ (sumNat ws : Int) * eps :=
  ⟨weightedSum_value_lower_bound eps ws vs vs' hlen hb,
   weightedSum_value_upper_bound eps ws vs vs' hlen hb⟩

/-- Theorem 5: Exact affine reproduction of constant Value streams under arbitrary weights. -/
theorem weightedSum_constant_exact (c : Int) :
    ∀ (ws : List Nat) (vs : List Int),
      ws.length = vs.length → listConst c vs →
      weightedSum ws vs = (sumNat ws : Int) * c
  | [], [], _, _ => by simp only [weightedSum, sumNat, Int.natCast_zero, Int.zero_mul]
  | w :: ws, v :: vs, hlen, ⟨hv, hrest⟩ => by
      have ih := weightedSum_constant_exact c ws vs (Nat.succ.inj hlen) hrest
      simp only [weightedSum, sumNat, Int.natCast_add, Int.add_mul, hv, ih]
  | [], _ :: _, hlen, _ => by cases hlen
  | _ :: _, [], hlen, _ => by cases hlen

/-- Theorem 6: Exact scale invariance of attention weights (online FlashDecoding rescaling). -/
theorem weightedSum_scale_weights (c : Nat) :
    ∀ (ws : List Nat) (vs : List Int),
      weightedSum (ws.map (fun w => c * w)) vs = (c : Int) * weightedSum ws vs
  | [], _ => by simp only [List.map, weightedSum, Int.mul_zero]
  | _ :: _, [] => by simp only [List.map, weightedSum, Int.mul_zero]
  | w :: ws, v :: vs => by
      have ih := weightedSum_scale_weights c ws vs
      simp only [List.map, weightedSum, ih, Int.natCast_mul, Int.mul_add, Int.mul_assoc]

-- ============================================================================
-- Pillar 2: Softmax-Key Wilkinson-Tube Law & Sign-Flip Cliff Witness
-- ============================================================================

/-- Theorem 7: Exact shift-invariance of logit margins (online FlashDecoding max subtraction). -/
theorem logit_margin_shift_invariant (s_a s_b c : Int) :
    (s_a - c) - (s_b - c) = s_a - s_b := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
  rw [Int.neg_add, Int.neg_neg]
  rw [Int.add_assoc s_a (-c), Int.add_left_comm (-c) (-s_b) c]
  rw [Int.add_left_neg, Int.add_zero, ← Int.sub_eq_add_neg]

/-- Theorem 8: Exact algebraic threshold for top-1 argmax routing flip under Key perturbation. -/
theorem key_margin_flip_iff (s_a s_b dk_a dk_b : Int) :
    s_b + dk_b > s_a + dk_a ↔ dk_b - dk_a > s_a - s_b := by
  constructor
  · intro h
    have h1 : (s_a + dk_a) + (-s_b - dk_a) < (s_b + dk_b) + (-s_b - dk_a) :=
      Int.add_lt_add_right h (-s_b - dk_a)
    have hl : (s_a + dk_a) + (-s_b - dk_a) = s_a - s_b := by
      rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg]
      rw [Int.add_assoc s_a dk_a, Int.add_left_comm dk_a (-s_b) (-dk_a)]
      rw [Int.add_right_neg, Int.add_zero]
    have hr : (s_b + dk_b) + (-s_b - dk_a) = dk_b - dk_a := by
      rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg]
      rw [Int.add_comm s_b dk_b, Int.add_assoc dk_b s_b, ← Int.add_assoc s_b (-s_b),
          Int.add_right_neg, Int.zero_add]
    rw [hl, hr] at h1
    exact h1
  · intro h
    have h1 : (s_a - s_b) + (s_b + dk_a) < (dk_b - dk_a) + (s_b + dk_a) :=
      Int.add_lt_add_right h (s_b + dk_a)
    have hl : (s_a - s_b) + (s_b + dk_a) = s_a + dk_a := by
      rw [Int.sub_eq_add_neg, Int.add_assoc s_a (-s_b), ← Int.add_assoc (-s_b) s_b,
          Int.add_left_neg, Int.zero_add]
    have hr : (dk_b - dk_a) + (s_b + dk_a) = s_b + dk_b := by
      rw [Int.sub_eq_add_neg, Int.add_comm s_b dk_a, Int.add_assoc dk_b (-dk_a),
          ← Int.add_assoc (-dk_a) dk_a, Int.add_left_neg, Int.zero_add, Int.add_comm]
    rw [hl, hr] at h1
    exact h1

/-- Theorem 9: Wilkinson-Tube Margin Preservation Law.
    If the clean logit margin exceeds 2 * delta_K, ANY key perturbation within [-delta_K, delta_K]
    strictly preserves the top-1 attention routing order. -/
theorem wilkinson_tube_margin_preserved (s_a s_b dk_a dk_b delta_K : Int)
    (hmargin : s_a - s_b > delta_K + delta_K)
    (ha : -delta_K ≤ dk_a)
    (hb : dk_b ≤ delta_K) :
    s_a + dk_a > s_b + dk_b := by
  have hdiff : dk_b - dk_a ≤ delta_K + delta_K := by
    have hneg : -dk_a ≤ delta_K := by
      have h1 := Int.neg_le_neg ha
      rw [Int.neg_neg] at h1
      exact h1
    rw [Int.sub_eq_add_neg]
    exact Int.add_le_add hb hneg
  have hlt : dk_b - dk_a < s_a - s_b := Int.lt_of_le_of_lt hdiff hmargin
  have hstep : (dk_b - dk_a) + (s_b + dk_a) < (s_a - s_b) + (s_b + dk_a) :=
    Int.add_lt_add_right hlt (s_b + dk_a)
  have hl : (dk_b - dk_a) + (s_b + dk_a) = s_b + dk_b := by
    rw [Int.sub_eq_add_neg, Int.add_comm s_b dk_a, Int.add_assoc dk_b (-dk_a),
        ← Int.add_assoc (-dk_a) dk_a, Int.add_left_neg, Int.zero_add, Int.add_comm]
  have hr : (s_a - s_b) + (s_b + dk_a) = s_a + dk_a := by
    rw [Int.sub_eq_add_neg, Int.add_assoc s_a (-s_b), ← Int.add_assoc (-s_b) s_b,
        Int.add_left_neg, Int.zero_add]
  rw [hl, hr] at hstep
  exact hstep

/-- Theorem 10: Concrete Exact Separation Witness (K4V8 Sign-Flip Cliff vs K8V4 Preservation & Linear V Bound).
    At fixed clean margin 10 and value magnitude V = 1000:
      - A K4 key error of magnitude 8 (dk_a = -8, dk_b = +8) flips top-1 routing (s_b' > s_a')
        and induces a 2000-unit hard-attention output cliff (250x amplification of the 8-unit error).
      - An 8-bit K8 key error bounded by delta_K = 1 strictly preserves top-1 routing.
      - The identical 8-unit Value perturbation on normalized weights [99, 1] (sum = 100)
        perturbs the weighted output sum by at most 800 (exact 1x amplification: 800 / 100 = 8). -/
theorem k4_cliff_vs_k8_preservation_and_v_linearity_witness :
    let s_a : Int := 100
    let s_b : Int := 90
    let dk4_a : Int := -8
    let dk4_b : Int := 8
    let dk8_a : Int := -1
    let dk8_b : Int := 1
    let V_pos : Int := 1000
    let V_neg : Int := -1000
    (s_b + dk4_b > s_a + dk4_a) ∧
    (s_a + dk8_a > s_b + dk8_b) ∧
    (V_pos - V_neg = 2000) ∧
    (weightedSum [99, 1] [V_pos, V_neg] - weightedSum [99, 1] [V_pos - 8, V_neg + 8] ≤ (sumNat [99, 1] : Int) * 8) ∧
    (-((sumNat [99, 1] : Int) * 8) ≤ weightedSum [99, 1] [V_pos, V_neg] - weightedSum [99, 1] [V_pos - 8, V_neg + 8]) := by
  refine ⟨by decide, by decide, by rfl, ?_, ?_⟩
  · exact weightedSum_value_upper_bound 8 [99, 1] [1000, -1000] [1000 - 8, -1000 + 8] rfl
      ⟨⟨by decide, by decide⟩, ⟨⟨by decide, by decide⟩, trivial⟩⟩
  · exact weightedSum_value_lower_bound 8 [99, 1] [1000, -1000] [1000 - 8, -1000 + 8] rfl
      ⟨⟨by decide, by decide⟩, ⟨⟨by decide, by decide⟩, trivial⟩⟩

/-- Theorem 11: Exact Split-KV FlashDecoding merge identity (algebraic equivalence of split vs unsplit sums). -/
theorem split_kv_merge_exact (w1 w2 : Nat) (l1 l2 : Nat) (o1 o2 : Int)
    (ws1 ws2 : List Nat) (vs1 vs2 : List Int)
    (h1 : o1 = weightedSum ws1 vs1) (h2 : o2 = weightedSum ws2 vs2)
    (hl1 : l1 = sumNat ws1) (hl2 : l2 = sumNat ws2) :
    (w1 : Int) * o1 + (w2 : Int) * o2 =
      weightedSum (ws1.map (fun x => w1 * x)) vs1 + weightedSum (ws2.map (fun x => w2 * x)) vs2 ∧
    w1 * l1 + w2 * l2 = w1 * sumNat ws1 + w2 * sumNat ws2 := by
  constructor
  · rw [h1, h2, weightedSum_scale_weights, weightedSum_scale_weights]
  · rw [hl1, hl2]

-- ============================================================================
-- Pillar 3: Universal Sylvester-Hadamard Orthogonality H_{2^k}^T H_{2^k} = 2^k I_{2^k}
-- ============================================================================

def pow2 : Nat → Nat
  | 0 => 1
  | k + 1 => 2 * pow2 k

def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

def hadamard : Nat → Nat → Nat → Int
  | 0, _, _ => 1
  | k + 1, i, j =>
    let half := pow2 k
    if i < half then
      if j < half then hadamard k i j else hadamard k i (j - half)
    else
      if j < half then hadamard k (i - half) j else -(hadamard k (i - half) (j - half))

def hadamardGram (k i j : Nat) : Int :=
  sumRange (pow2 k) (fun r => hadamard k r i * hadamard k r j)

def hadamardApply (k : Nat) (x : Nat → Int) (i : Nat) : Int :=
  sumRange (pow2 k) (fun j => hadamard k i j * x j)

def dotRange (n : Nat) (x y : Nat → Int) : Int :=
  sumRange n (fun i => x i * y i)

private theorem sumRange_zero (n : Nat) : sumRange n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumRange, ih, Int.add_zero]

private theorem sumRange_congr (n : Nat) (f g : Nat → Int) (h : ∀ r, r < n → f r = g r) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
      simp only [sumRange]
      rw [ih (fun r hr => h r (Nat.lt_succ_of_lt hr)), h m (Nat.lt_succ_self m)]

private theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun r => f r + g r) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp only [sumRange, Int.add_zero]
  | succ m ih =>
      simp only [sumRange, ih]
      rw [Int.add_assoc (sumRange m f) (sumRange m g), Int.add_left_comm (sumRange m g) (f m),
          ← Int.add_assoc (sumRange m f), Int.add_assoc]

private theorem sumRange_neg (n : Nat) (f : Nat → Int) :
    sumRange n (fun r => -(f r)) = -(sumRange n f) := by
  induction n with
  | zero => simp only [sumRange, Int.neg_zero]
  | succ m ih =>
      simp only [sumRange, ih, Int.neg_add]

private theorem sumRange_scale_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun r => c * f r) = c * sumRange n f := by
  induction n with
  | zero => simp only [sumRange, Int.mul_zero]
  | succ m ih =>
      simp only [sumRange, ih, Int.mul_add]

private theorem sumRange_scale_right (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun r => f r * c) = sumRange n f * c := by
  induction n with
  | zero => simp only [sumRange, Int.zero_mul]
  | succ m ih =>
      simp only [sumRange, ih, Int.add_mul]

private theorem sumRange_split (a b : Nat) (f : Nat → Int) :
    sumRange (a + b) f = sumRange a f + sumRange b (fun r => f (a + r)) := by
  induction b with
  | zero => simp only [Nat.add_zero, sumRange, Int.add_zero]
  | succ m ih =>
      rw [Nat.add_succ]
      simp only [sumRange, ih, Int.add_assoc]

private theorem sumRange_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumRange m (fun i => sumRange n (fun j => f i j)) =
    sumRange n (fun j => sumRange m (fun i => f i j)) := by
  induction m with
  | zero =>
      simp only [sumRange]
      exact (sumRange_zero n).symm
  | succ p ihp =>
      simp only [sumRange, ihp, ← sumRange_add]

private theorem sumRange_kronecker_gen (m idx : Nat) (c : Int) (g : Nat → Int) (hlt : idx < m) :
    sumRange m (fun j => (if idx = j then c else 0) * g j) = c * g idx := by
  induction m with
  | zero => exact False.elim (Nat.not_lt_zero idx hlt)
  | succ p ihp =>
      rw [sumRange]
      cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hlt) with
      | inl heq =>
          subst heq
          have hzero : sumRange idx (fun j => (if idx = j then c else 0) * g j) = 0 := by
            have hcongr : sumRange idx (fun j => (if idx = j then c else 0) * g j) =
                          sumRange idx (fun _ => (0 : Int)) := by
              apply sumRange_congr
              intro r hr
              have hne : idx ≠ r := Nat.ne_of_gt hr
              simp [hne]
            rw [hcongr, sumRange_zero idx]
          rw [hzero, Int.zero_add]
          simp
      | inr hlt' =>
          have hne : idx ≠ p := Nat.ne_of_lt hlt'
          rw [ihp hlt']
          simp [hne]

private theorem two_mul_eq_add (n : Nat) : 2 * n = n + n := by
  rw [Nat.two_mul]

private theorem not_lt_add_self (a b : Nat) : ¬ (a + b < a) :=
  Nat.not_lt.mpr (Nat.le_add_right a b)

private theorem sub_lt_of_lt_add_self {x half : Nat} (hge : ¬ (x < half)) (hlt : x < half + half) :
    x - half < half := by
  have hle : half ≤ x := Nat.le_of_not_lt hge
  have hadd : (x - half) + half = x := Nat.sub_add_cancel hle
  rw [← hadd] at hlt
  exact Nat.lt_of_add_lt_add_right hlt

/-- Theorem 12: Every entry of H_{2^k} has unit square (+1 or -1) for all k. -/
theorem hadamard_entry_sq (k i j : Nat) :
    hadamard k i j * hadamard k i j = 1 := by
  induction k generalizing i j with
  | zero => rfl
  | succ m ih =>
      simp only [hadamard]
      split
      · split
        · exact ih i j
        · exact ih i (j - pow2 m)
      · split
        · exact ih (i - pow2 m) j
        · rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
          exact ih (i - pow2 m) (j - pow2 m)

/-- Theorem 13: Exact symmetry H_{2^k}^T = H_{2^k} for all k. -/
theorem hadamard_symm (k : Nat) :
    ∀ i j, hadamard k i j = hadamard k j i := by
  induction k with
  | zero => intro _ _; rfl
  | succ m ih =>
      intro i j
      simp only [hadamard]
      by_cases hi : i < pow2 m <;> by_cases hj : j < pow2 m
      · simp [hi, hj, ih i j]
      · simp [hi, hj, ih i (j - pow2 m)]
      · simp [hi, hj, ih (i - pow2 m) j]
      · simp [hi, hj, ih (i - pow2 m) (j - pow2 m)]

/-- Theorem 14: Universal Inductive Sylvester-Hadamard Orthogonality Theorem:
    H_{2^k}^T H_{2^k} = 2^k I_{2^k} for ALL k : Nat (including d = 2, 4, 8, 16, 128, ...). -/
theorem hadamard_gram_sylvester (k : Nat) :
    ∀ i j, i < pow2 k → j < pow2 k →
      hadamardGram k i j = if i = j then (pow2 k : Int) else 0 := by
  induction k with
  | zero =>
      intro i j hi hj
      have hi0 : i = 0 := Nat.lt_one_iff.mp hi
      have hj0 : j = 0 := Nat.lt_one_iff.mp hj
      subst hi0; subst hj0
      rfl
  | succ m ih =>
      intro i j hi hj
      simp only [hadamardGram, pow2]
      rw [two_mul_eq_add (pow2 m), sumRange_split]
      have hi_add : i < pow2 m + pow2 m := by rw [← two_mul_eq_add]; exact hi
      have hj_add : j < pow2 m + pow2 m := by rw [← two_mul_eq_add]; exact hj
      by_cases hil : i < pow2 m <;> by_cases hjl : j < pow2 m
      · -- Block (top-left): i < half, j < half
        have htop : sumRange (pow2 m) (fun r => hadamard (m + 1) r i * hadamard (m + 1) r j) =
                    hadamardGram m i j := by
          apply sumRange_congr
          intro r hr
          simp [hadamard, hr, hil, hjl]
        have hbot : sumRange (pow2 m) (fun r => hadamard (m + 1) (pow2 m + r) i * hadamard (m + 1) (pow2 m + r) j) =
                    hadamardGram m i j := by
          apply sumRange_congr
          intro r _
          have hnr : ¬ (pow2 m + r < pow2 m) := not_lt_add_self (pow2 m) r
          simp [hadamard, hnr, hil, hjl, Nat.add_sub_cancel_left]
        rw [htop, hbot, ih i j hil hjl]
        by_cases hij : i = j
        · simp [hij, Int.natCast_add]
        · simp [hij]
      · -- Block (top-right): i < half, j >= half (always i != j -> exact cancellation)
        have hne : i ≠ j := fun h => hjl (h ▸ hil)
        have htop : sumRange (pow2 m) (fun r => hadamard (m + 1) r i * hadamard (m + 1) r j) =
                    hadamardGram m i (j - pow2 m) := by
          apply sumRange_congr
          intro r hr
          simp [hadamard, hr, hil, hjl]
        have hbot : sumRange (pow2 m) (fun r => hadamard (m + 1) (pow2 m + r) i * hadamard (m + 1) (pow2 m + r) j) =
                    -(hadamardGram m i (j - pow2 m)) := by
          simp only [hadamardGram]
          rw [← sumRange_neg]
          apply sumRange_congr
          intro r _
          have hnr : ¬ (pow2 m + r < pow2 m) := not_lt_add_self (pow2 m) r
          simp [hadamard, hnr, hil, hjl, Nat.add_sub_cancel_left, Int.mul_neg]
        rw [htop, hbot, Int.add_right_neg]
        simp [hne]
      · -- Block (bottom-left): i >= half, j < half (always i != j -> exact cancellation)
        have hne : i ≠ j := fun h => hil (h.symm ▸ hjl)
        have htop : sumRange (pow2 m) (fun r => hadamard (m + 1) r i * hadamard (m + 1) r j) =
                    hadamardGram m (i - pow2 m) j := by
          apply sumRange_congr
          intro r hr
          simp [hadamard, hr, hil, hjl]
        have hbot : sumRange (pow2 m) (fun r => hadamard (m + 1) (pow2 m + r) i * hadamard (m + 1) (pow2 m + r) j) =
                    -(hadamardGram m (i - pow2 m) j) := by
          simp only [hadamardGram]
          rw [← sumRange_neg]
          apply sumRange_congr
          intro r _
          have hnr : ¬ (pow2 m + r < pow2 m) := not_lt_add_self (pow2 m) r
          simp [hadamard, hnr, hil, hjl, Nat.add_sub_cancel_left, Int.neg_mul]
        rw [htop, hbot, Int.add_right_neg]
        simp [hne]
      · -- Block (bottom-right): i >= half, j >= half
        have hi' : i - pow2 m < pow2 m := sub_lt_of_lt_add_self hil hi_add
        have hj' : j - pow2 m < pow2 m := sub_lt_of_lt_add_self hjl hj_add
        have htop : sumRange (pow2 m) (fun r => hadamard (m + 1) r i * hadamard (m + 1) r j) =
                    hadamardGram m (i - pow2 m) (j - pow2 m) := by
          apply sumRange_congr
          intro r hr
          simp [hadamard, hr, hil, hjl]
        have hbot : sumRange (pow2 m) (fun r => hadamard (m + 1) (pow2 m + r) i * hadamard (m + 1) (pow2 m + r) j) =
                    hadamardGram m (i - pow2 m) (j - pow2 m) := by
          apply sumRange_congr
          intro r _
          have hnr : ¬ (pow2 m + r < pow2 m) := not_lt_add_self (pow2 m) r
          simp [hadamard, hnr, hil, hjl, Nat.add_sub_cancel_left, Int.neg_mul, Int.mul_neg, Int.neg_neg]
        rw [htop, hbot, ih (i - pow2 m) (j - pow2 m) hi' hj']
        have hiff : (i - pow2 m = j - pow2 m) ↔ (i = j) := by
          have hle_i : pow2 m ≤ i := Nat.le_of_not_lt hil
          have hle_j : pow2 m ≤ j := Nat.le_of_not_lt hjl
          constructor
          · intro hsub
            have h1 := congrArg (fun x => x + pow2 m) hsub
            rw [Nat.sub_add_cancel hle_i, Nat.sub_add_cancel hle_j] at h1
            exact h1
          · intro heq; rw [heq]
        by_cases hij : i = j
        · simp [hij, Int.natCast_add]
        · have hnsub : i - pow2 m ≠ j - pow2 m := fun h => hij (hiff.mp h)
          simp [hij, hnsub]

/-- Theorem 15: Exact specialization H_2^T H_2 = 2 I_2. -/
theorem hadamard_orthog_d2 (i j : Nat) (hi : i < 2) (hj : j < 2) :
    hadamardGram 1 i j = if i = j then 2 else 0 :=
  hadamard_gram_sylvester 1 i j hi hj

/-- Theorem 16: Exact specialization H_4^T H_4 = 4 I_4. -/
theorem hadamard_orthog_d4 (i j : Nat) (hi : i < 4) (hj : j < 4) :
    hadamardGram 2 i j = if i = j then 4 else 0 :=
  hadamard_gram_sylvester 2 i j hi hj

/-- Theorem 17: Exact specialization H_8^T H_8 = 8 I_8. -/
theorem hadamard_orthog_d8 (i j : Nat) (hi : i < 8) (hj : j < 8) :
    hadamardGram 3 i j = if i = j then 8 else 0 :=
  hadamard_gram_sylvester 3 i j hi hj

/-- Theorem 18: Exact specialization H_16^T H_16 = 16 I_16 (Joint1b block dimension). -/
theorem hadamard_orthog_d16 (i j : Nat) (hi : i < 16) (hj : j < 16) :
    hadamardGram 4 i j = if i = j then 16 else 0 :=
  hadamard_gram_sylvester 4 i j hi hj

/-- Theorem 19: Exact specialization H_128^T H_128 = 128 I_128 (K8V4-FWHT head dimension D = 128). -/
theorem hadamard_orthog_d128 (i j : Nat) (hi : i < 128) (hj : j < 128) :
    hadamardGram 7 i j = if i = j then 128 else 0 :=
  hadamard_gram_sylvester 7 i j hi hj

/-- Theorem 20: Exact Scaled Involution H_{2^k}(H_{2^k} x) = 2^k x for ALL k and vectors x.
    Certifies exact recovery of unrotated output O = H_tilde(O') in k_flashdecode_combine. -/
theorem hadamard_involution (k : Nat) (x : Nat → Int) (i : Nat) (hi : i < pow2 k) :
    hadamardApply k (hadamardApply k x) i = (pow2 k : Int) * x i := by
  simp only [hadamardApply]
  have h1 :
      sumRange (pow2 k) (fun r => hadamard k i r * sumRange (pow2 k) (fun j => hadamard k r j * x j)) =
      sumRange (pow2 k) (fun r => sumRange (pow2 k) (fun j => (hadamard k i r * hadamard k r j) * x j)) := by
    apply sumRange_congr
    intro r _
    rw [← sumRange_scale_left]
    apply sumRange_congr
    intro j _
    rw [Int.mul_assoc]
  rw [h1, sumRange_swap]
  have h2 :
      sumRange (pow2 k) (fun j => sumRange (pow2 k) (fun r => (hadamard k i r * hadamard k r j) * x j)) =
      sumRange (pow2 k) (fun j => (if i = j then (pow2 k : Int) else 0) * x j) := by
    apply sumRange_congr
    intro j hj
    rw [sumRange_scale_right]
    have hsym : sumRange (pow2 k) (fun r => hadamard k i r * hadamard k r j) = hadamardGram k i j := by
      apply sumRange_congr
      intro r _
      rw [hadamard_symm k i r]
    rw [hsym, hadamard_gram_sylvester k i j hi hj]
  rw [h2, sumRange_kronecker_gen (pow2 k) i (pow2 k : Int) x hi]

/-- Theorem 21: Exact Parseval / Inner-Product Preservation (H_{2^k} q) · (H_{2^k} x) = 2^k (q · x).
    Certifies zero algebraic distortion of attention logits q^T k under FWHT preconditioning. -/
theorem hadamard_inner_product_preservation (k : Nat) (q x : Nat → Int) :
    dotRange (pow2 k) (hadamardApply k q) (hadamardApply k x) =
      (pow2 k : Int) * dotRange (pow2 k) q x := by
  simp only [dotRange, hadamardApply]
  have h1 :
      sumRange (pow2 k) (fun r => sumRange (pow2 k) (fun i => hadamard k r i * q i) *
                                  sumRange (pow2 k) (fun j => hadamard k r j * x j)) =
      sumRange (pow2 k) (fun r => sumRange (pow2 k) (fun i =>
        (hadamard k r i * q i) * sumRange (pow2 k) (fun j => hadamard k r j * x j))) := by
    apply sumRange_congr
    intro r _
    rw [← sumRange_scale_right]
  rw [h1, sumRange_swap]
  have h2 :
      sumRange (pow2 k) (fun i => sumRange (pow2 k) (fun r =>
        (hadamard k r i * q i) * sumRange (pow2 k) (fun j => hadamard k r j * x j))) =
      sumRange (pow2 k) (fun i => (pow2 k : Int) * (q i * x i)) := by
    apply sumRange_congr
    intro i hi
    have hpull :
        sumRange (pow2 k) (fun r => (hadamard k r i * q i) * sumRange (pow2 k) (fun j => hadamard k r j * x j)) =
        q i * sumRange (pow2 k) (fun r => hadamard k i r * sumRange (pow2 k) (fun j => hadamard k r j * x j)) := by
      rw [← sumRange_scale_left]
      apply sumRange_congr
      intro r _
      rw [hadamard_symm k i r, Int.mul_comm (hadamard k r i) (q i), Int.mul_assoc]
    rw [hpull]
    have hinv := hadamard_involution k x i hi
    simp only [hadamardApply] at hinv
    rw [hinv, Int.mul_left_comm]
  rw [h2, sumRange_scale_left]

/-- Theorem 22: Exact Walsh-Hadamard 1-Hot Outlier Spreading Theorem.
    An impulse outlier vector A * e_0 spreads completely uniformly to constant amplitude A across
    all 2^k coordinates under H_{2^k} (reducing normalized peak amplitude by exact factor sqrt(2^k)). -/
theorem hadamard_impulse_uniform_spread (k : Nat) (A : Int) (i : Nat) (hi : i < pow2 k) :
    hadamardApply k (fun j => if j = 0 then A else 0) i = A := by
  have hcol0 : ∀ m r, hadamard m r 0 = 1 := by
    intro m
    induction m with
    | zero => intro _; rfl
    | succ p ihp =>
        intro r
        have hpos0 : 0 < pow2 p := by
          clear ihp r
          induction p with
          | zero => exact Nat.zero_lt_one
          | succ q ihq =>
              simp only [pow2]
              exact Nat.lt_of_lt_of_le ihq (Nat.le_mul_of_pos_left (pow2 q) (by decide : 0 < 2))
        simp only [hadamard, hpos0, ite_true]
        split
        · exact ihp r
        · exact ihp (r - pow2 p)
  have h0lt : 0 < pow2 k := Nat.lt_of_le_of_lt (Nat.zero_le i) hi
  simp only [hadamardApply]
  have hterm :
      sumRange (pow2 k) (fun j => hadamard k i j * (if j = 0 then A else 0)) =
      sumRange (pow2 k) (fun j => (if 0 = j then (1 : Int) else 0) * (hadamard k i j * A)) := by
    apply sumRange_congr
    intro j _
    by_cases hj0 : j = 0
    · subst hj0; simp
    · have h0ne : (0 : Nat) ≠ j := fun h => hj0 h.symm
      simp [hj0, h0ne]
  rw [hterm]
  rw [sumRange_kronecker_gen (pow2 k) 0 (1 : Int) (fun j => hadamard k i j * A) h0lt]
  rw [hcol0 k i, Int.one_mul, Int.one_mul]

-- ============================================================================
-- Pillar 4: Bit-Exact K8V4 Nibble Pack/Unpack Bijection & Byte-Budget Identities
-- ============================================================================

def packNibbles (lo hi : Nat) : Nat := (lo % 16) + 16 * (hi % 16)
def unpackLo (b : Nat) : Nat := b % 16
def unpackHi (b : Nat) : Nat := (b / 16) % 16

/-- Theorem 23: Bit-exact low-nibble round-trip decode for all 4-bit FP4 values. -/
theorem k8v4_nibble_pack_unpack_lo (lo hi : Nat) (hlo : lo < 16) :
    unpackLo (packNibbles lo hi) = lo := by
  simp only [unpackLo, packNibbles]
  rw [Nat.mod_eq_of_lt hlo, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlo]

/-- Theorem 24: Bit-exact high-nibble round-trip decode for all 4-bit FP4 values. -/
theorem k8v4_nibble_pack_unpack_hi (lo hi : Nat) (hlo : lo < 16) (hhi : hi < 16) :
    unpackHi (packNibbles lo hi) = hi := by
  simp only [unpackHi, packNibbles]
  rw [Nat.mod_eq_of_lt hlo, Nat.mod_eq_of_lt hhi]
  have h16pos : 0 < 16 := by decide
  rw [Nat.add_mul_div_left lo hi h16pos, Nat.div_eq_of_lt hlo, Nat.zero_add, Nat.mod_eq_of_lt hhi]

/-- Constructive helper avoiding `Classical.choice` in `Nat.div_add_mod`. -/
private theorem div16_mod16_spec (n : Nat) :
    ∀ b : Nat, b < 16 * n → b % 16 < 16 ∧ b / 16 < n ∧ b % 16 + 16 * (b / 16) = b := by
  induction n with
  | zero =>
      intro b hb
      exact False.elim (Nat.not_lt_zero b hb)
  | succ m ih =>
      intro b hb
      have h16pos : 0 < 16 := by decide
      by_cases hlt : b < 16
      · refine ⟨?_, ?_, ?_⟩
        · rw [Nat.mod_eq_of_lt hlt]; exact hlt
        · rw [Nat.div_eq_of_lt hlt]
          exact Nat.zero_lt_succ m
        · rw [Nat.mod_eq_of_lt hlt, Nat.div_eq_of_lt hlt, Nat.mul_zero, Nat.add_zero]
      · have hge : 16 ≤ b := Nat.le_of_not_lt hlt
        have hbsub : b - 16 + 16 * 1 = b := by
          rw [Nat.mul_one]
          exact Nat.sub_add_cancel hge
        have hltm : b - 16 < 16 * m := by
          have h1 : b - 16 + 16 < 16 * m + 16 := by
            rw [Nat.sub_add_cancel hge]
            simpa [Nat.mul_succ] using hb
          exact Nat.lt_of_add_lt_add_right h1
        have ⟨hlo', hdiv', heq'⟩ := ih (b - 16) hltm
        have hmod : b % 16 = (b - 16) % 16 := by
          conv => lhs; rw [← hbsub]
          exact Nat.add_mul_mod_self_left (b - 16) 16 1
        have hdiv : b / 16 = (b - 16) / 16 + 1 := by
          conv => lhs; rw [← hbsub]
          rw [Nat.add_mul_div_left (b - 16) 1 h16pos]
        refine ⟨?_, ?_, ?_⟩
        · rw [hmod]; exact hlo'
        · rw [hdiv]; exact Nat.succ_lt_succ hdiv'
        · rw [hmod, hdiv, Nat.mul_succ, ← Nat.add_assoc, heq', Nat.sub_add_cancel hge]

/-- Theorem 25: Full 256-state packed-byte bijection (unpack -> pack = id for all bytes b < 256). -/
theorem k8v4_nibble_unpack_pack_byte (b : Nat) (hb : b < 256) :
    packNibbles (unpackLo b) (unpackHi b) = b := by
  simp only [packNibbles, unpackLo, unpackHi]
  have ⟨hlo, hdiv, heq⟩ := div16_mod16_spec 16 b hb
  rw [Nat.mod_eq_of_lt hlo, Nat.mod_eq_of_lt hdiv, Nat.mod_eq_of_lt hdiv, heq]

/-- Exact integer-scaled FP4 E2M1 magnitude LUT (2x exact value: {0, 1, 2, 3, 4, 6, 8, 12}). -/
def e2m1TwiceMag (m : Nat) : Nat :=
  match m % 8 with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

def e2m1TwiceVal (nib : Nat) : Int :=
  let mag : Int := (e2m1TwiceMag (nib % 8) : Int)
  if (nib / 8) % 2 = 1 then -mag else mag

/-- Theorem 26: Exact E2M1 symmetry & non-zero magnitude injectivity across all 16 nibble codes. -/
theorem e2m1_symmetry_and_nonzero_distinct :
    (∀ m : Fin 8, e2m1TwiceVal (m.val + 8) = -(e2m1TwiceVal m.val)) ∧
    (∀ m1 m2 : Fin 8, e2m1TwiceMag m1.val = e2m1TwiceMag m2.val → m1 = m2) ∧
    (e2m1TwiceVal 0 = 0 ∧ e2m1TwiceVal 8 = 0) := by
  decide

/-- Theorem 27: Exact KV cache per-token-per-head byte budgets & iso-bandwidth control identity.
    With D = 128 and FP32 per-token scales (4 B each for K and V):
      BF16 = 512 B, K8V8 = 264 B, K8V4 = K4V8 = 200 B (exact iso-bandwidth swap), K4V4 = 136 B,
      giving exact 2.56x reduction vs BF16 (512 / 200 = 64 / 25) and 1.32x vs K8V8 (264 / 200 = 33 / 25). -/
theorem kv_byte_budget_exact_identities :
    let bytes_bf16 : Nat := 128 * 2 + 128 * 2
    let bytes_k8v8 : Nat := 128 + 4 + 128 + 4
    let bytes_k8v4 : Nat := 128 + 4 + 64 + 4
    let bytes_k4v8 : Nat := 64 + 4 + 128 + 4
    let bytes_k4v4 : Nat := 64 + 4 + 64 + 4
    bytes_bf16 = 512 ∧
    bytes_k8v8 = 264 ∧
    bytes_k8v4 = 200 ∧
    bytes_k4v8 = 200 ∧
    bytes_k4v4 = 136 ∧
    bytes_k8v4 = bytes_k4v8 ∧
    bytes_bf16 * 25 = bytes_k8v4 * 64 ∧
    bytes_k8v8 * 25 = bytes_k8v4 * 33 := by
  decide

end K8V4SoftmaxTubeLaw
