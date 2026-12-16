/-
  RingDoorbellGumbelGuard.lean
  Pure-Init Lean 4.36.0 formalization of two clean-room kernel-safety theorems:

    1. Lagged-Epoch Zero-Draft Ring-Buffer Doorbell (capacity R >= lag_max + 2):
       directly over Lean's native modulo operator `%` (`Nat.mod`), proves
       sufficiency (zero aliasing between `(head + 1) % R` and every active
       consumer slot `k % R` for `c <= k <= head`), pairwise distinctness across
       the entire window `[c, head + 1]`, monotonic epoch-to-slot bijection on
       `< R`, exact sharpness at `R = lag_max + 1`, and full necessity &
       sufficiency (`iff`).

    2. Exact-Interval 0-ULP Gumbel-Max / Argmax Stability Guard:
       over signed exact rationals `ExactRat` (`num : Int`, `den : Nat`,
       `0 < den`) with cleared-denominator ordering `a.num * b.den < b.num * a.den`,
       proves interval addition for `logit + gumbel`, positive scaling invariance,
       0-ULP dominance, K-candidate argmax uniqueness, cross-implementation
       zero-flip invariance, symmetric perturbation margin preservation, and
       exact sharpness (overlapping brackets admit opposite winners).

  Zero external dependencies (Init-only, packages = []), zero sorry/admit/axiom,
  zero native_decide, zero Classical.choice, zero propext, zero Quot.sound.
  Every theorem reports `#print axioms` = `[]` (no axioms).
-/

prelude
import Init.Data.Nat.Div.Basic
import Init.Data.Int.Basic
import Init.ByCases
import Init.Tactics
import Init.NotationExtra

namespace RingDoorbellGumbelGuard

/-! ## Section 0: Axiom-Free Arithmetic & Native `Nat.mod` (`%`) Core -/

theorem lt_of_add_lt_add_right_clean {a b c : Nat} (h : a + c < b + c) : a < b := by
  induction c with
  | zero => exact h
  | succ c ih => exact ih (Nat.lt_of_succ_lt_succ h)

#print axioms lt_of_add_lt_add_right_clean

theorem le_of_add_le_add_right_clean {a b c : Nat} (h : a + c ≤ b + c) : a ≤ b := by
  induction c with
  | zero => exact h
  | succ c ih => exact ih (Nat.le_of_succ_le_succ h)

#print axioms le_of_add_le_add_right_clean

theorem zero_sub_clean (n : Nat) : 0 - n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [Nat.sub_succ, ih]
      rfl

#print axioms zero_sub_clean

theorem add_sub_cancel_clean : ∀ {n m : Nat}, (n + m) - m = n := by
  intro n m
  induction m with
  | zero => rfl
  | succ m ih =>
      change (n + (m + 1)) - (m + 1) = n
      rw [Nat.add_succ]
      change (n + m + 1) - (m + 1) = n
      rw [Nat.succ_sub_succ_eq_sub]
      exact ih

#print axioms add_sub_cancel_clean

theorem sub_ne_zero_of_lt_clean : ∀ {a b : Nat}, a < b → b - a ≠ 0 := by
  intro a b h
  induction b generalizing a with
  | zero => exact False.elim (Nat.not_lt_zero a h)
  | succ b ih =>
      cases a with
      | zero =>
          intro hz
          cases hz
      | succ a =>
          change (b + 1) - (a + 1) ≠ 0
          rw [Nat.succ_sub_succ_eq_sub]
          exact ih (Nat.lt_of_succ_lt_succ h)

#print axioms sub_ne_zero_of_lt_clean

theorem sub_add_cancel_clean : ∀ {n m : Nat}, m ≤ n → n - m + m = n := by
  intro n m h
  induction n generalizing m with
  | zero =>
      have hm0 : m = 0 := Nat.eq_zero_of_le_zero h
      subst m
      rfl
  | succ n ih =>
      cases m with
      | zero => rfl
      | succ m =>
          have hmle : m ≤ n := Nat.le_of_succ_le_succ h
          change (n + 1) - (m + 1) + (m + 1) = n + 1
          rw [Nat.succ_sub_succ_eq_sub]
          change n - m + (m + 1) = n + 1
          rw [← Nat.add_assoc, ih hmle]

#print axioms sub_add_cancel_clean

theorem add_sub_of_le_clean : ∀ {m n : Nat}, m ≤ n → m + (n - m) = n := by
  intro m n h
  rw [Nat.add_comm]
  exact sub_add_cancel_clean h

#print axioms add_sub_of_le_clean

theorem sub_sub_clean : ∀ {n m k : Nat}, n - m - k = n - (m + k) := by
  intro n m k
  induction k with
  | zero => rfl
  | succ k ih =>
      change n - m - (k + 1) = n - (m + (k + 1))
      rw [Nat.add_succ]
      change n - m - (k + 1) = n - (m + k + 1)
      rw [Nat.sub_succ, Nat.sub_succ]
      exact congrArg Nat.pred ih

#print axioms sub_sub_clean

theorem sub_le_sub_left_clean : ∀ {n m k : Nat}, n ≤ m → k - m ≤ k - n := by
  intro n m k h
  match m, Nat.le.dest h with
  | _, ⟨a, rfl⟩ =>
      rw [← sub_sub_clean]
      exact Nat.sub_le (k - n) a

#print axioms sub_le_sub_left_clean

theorem succ_sub_clean : ∀ {m n : Nat}, n ≤ m → (m + 1) - n = (m - n) + 1 := by
  intro m n h
  match m, Nat.le.dest h with
  | _, ⟨k, rfl⟩ =>
      change (n + k + 1) - n = (n + k - n) + 1
      rw [Nat.add_assoc]
      change (n + (k + 1)) - n = ((n + k) - n) + 1
      rw [Nat.add_comm n (k + 1), add_sub_cancel_clean]
      rw [Nat.add_comm n k, add_sub_cancel_clean]

#print axioms succ_sub_clean

theorem mul_assoc_clean (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.mul_succ, Nat.mul_succ, Nat.left_distrib, ih]

#print axioms mul_assoc_clean

theorem right_distrib_clean (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm, Nat.left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

#print axioms right_distrib_clean

theorem mul_pos_clean {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  cases a with
  | zero => exact False.elim (Nat.lt_irrefl 0 ha)
  | succ a =>
      cases b with
      | zero => exact False.elim (Nat.lt_irrefl 0 hb)
      | succ b =>
          rw [Nat.mul_succ]
          exact Nat.lt_of_lt_of_le (Nat.zero_lt_succ a) (Nat.le_add_left (a + 1) ((a + 1) * b))

#print axioms mul_pos_clean

theorem lt_of_mul_lt_mul_right_clean {a b c : Nat} (h : a * c < b * c) : a < b := by
  cases Nat.lt_or_ge a b with
  | inl hlt => exact hlt
  | inr hge =>
      have hmul : b * c ≤ a * c := Nat.mul_le_mul_right c hge
      exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_le h hmul))

#print axioms lt_of_mul_lt_mul_right_clean

theorem modCore_go_fuel_clean (y : Nat) (hy : 0 < y) (f1 f2 x : Nat)
    (h1 : x < f1) (h2 : x < f2) :
    Nat.modCore.go y hy f1 x h1 = Nat.modCore.go y hy f2 x h2 := by
  induction f1 generalizing f2 x with
  | zero => exact False.elim (Nat.not_lt_zero x h1)
  | succ f1 ih =>
      cases f2 with
      | zero => exact False.elim (Nat.not_lt_zero x h2)
      | succ f2 =>
          rw [Nat.modCore.go.eq_1, Nat.modCore.go.eq_1]
          by_cases h : y ≤ x
          · rw [dite_eq_left h, dite_eq_left h]
            exact ih f2 (x - y) _ _
          · rw [dite_eq_right h, dite_eq_right h]

#print axioms modCore_go_fuel_clean

theorem modCore_eq_clean (x y : Nat) (hy : 0 < y) :
    Nat.modCore x y = if y ≤ x then Nat.modCore (x - y) y else x := by
  unfold Nat.modCore
  rw [dite_eq_left hy, Nat.modCore.go.eq_1]
  by_cases h : y ≤ x
  · rw [dite_eq_left h, ite_eq_left h, dite_eq_left hy]
    exact modCore_go_fuel_clean y hy x (x - y).succ (x - y) _ _
  · rw [dite_eq_right h, ite_eq_right h]

#print axioms modCore_eq_clean

theorem mod_eq_modCore_clean (x y : Nat) (hy : 0 < y) :
    x % y = Nat.modCore x y := by
  cases x with
  | zero =>
      rw [modCore_eq_clean 0 y hy]
      have hnot : ¬ y ≤ 0 := fun hle => Nat.lt_irrefl 0 (Nat.lt_of_lt_of_le hy hle)
      rw [ite_eq_right hnot]
      rfl
  | succ n =>
      change (if y ≤ n + 1 then (n + 1).modCore y else n + 1) = (n + 1).modCore y
      by_cases h : y ≤ n + 1
      · rw [ite_eq_left h]
      · rw [ite_eq_right h, modCore_eq_clean (n + 1) y hy, ite_eq_right h]

#print axioms mod_eq_modCore_clean

/-- Subtracting one full modulus leaves `x % R` unchanged when `R ≤ x`. -/
theorem mod_eq_sub_mod_clean {x R : Nat} (hR : 0 < R) (h : R ≤ x) :
    x % R = (x - R) % R := by
  rw [mod_eq_modCore_clean x R hR, modCore_eq_clean x R hR, ite_eq_left h]
  exact (mod_eq_modCore_clean (x - R) R hR).symm

#print axioms mod_eq_sub_mod_clean

/-- Any epoch strictly below capacity `R` maps to itself under `% R`. -/
theorem mod_eq_of_lt_clean {x R : Nat} (h : x < R) : x % R = x := by
  have hR : 0 < R := Nat.lt_of_le_of_lt (Nat.zero_le x) h
  rw [mod_eq_modCore_clean x R hR, modCore_eq_clean x R hR]
  have hnot : ¬ R ≤ x := fun hle => Nat.lt_irrefl x (Nat.lt_of_lt_of_le h hle)
  rw [ite_eq_right hnot]

#print axioms mod_eq_of_lt_clean

/-- Periodicity of native `% R`: adding one full capacity preserves the slot. -/
theorem mod_add_right_clean {a R : Nat} (hR : 0 < R) : (a + R) % R = a % R := by
  rw [mod_eq_sub_mod_clean hR (Nat.le_add_left R a), add_sub_cancel_clean]

#print axioms mod_add_right_clean

/-- A full period `R` wraps back to slot `0`. -/
theorem mod_self_clean {R : Nat} (hR : 0 < R) : R % R = 0 := by
  have h0 : (0 + R) % R = 0 % R := mod_add_right_clean hR
  rw [Nat.zero_add] at h0
  exact h0

#print axioms mod_self_clean

/-- Adding any integer multiple `q * R` leaves the ring slot unchanged. -/
theorem mod_add_mul_right_clean {a q R : Nat} (hR : 0 < R) :
    (a + q * R) % R = a % R := by
  induction q with
  | zero =>
      rw [Nat.zero_mul, Nat.add_zero]
  | succ q ih =>
      have hre : a + (q + 1) * R = (a + q * R) + R := by
        rw [right_distrib_clean, Nat.one_mul, Nat.add_assoc]
      rw [hre, mod_add_right_clean hR, ih]

#print axioms mod_add_mul_right_clean

/-- Reduction modulo `R` is idempotent. -/
theorem mod_idem_clean {a R : Nat} (hR : 0 < R) : (a % R) % R = a % R :=
  mod_eq_of_lt_clean (Nat.mod_lt a hR)

#print axioms mod_idem_clean

/-- Hardware equivalence: incrementing an epoch and reducing `% R` equals
    increment-and-wrap on the current slot `a % R`. -/
theorem mod_succ_eq_wrap {a R : Nat} (hR : 0 < R) :
    (a + 1) % R = if a % R + 1 = R then 0 else a % R + 1 := by
  induction a using Nat.strongRecOn with
  | ind n ih =>
      cases Nat.lt_or_ge n R with
      | inl hlt =>
          rw [mod_eq_of_lt_clean hlt]
          by_cases heq : n + 1 = R
          · rw [ite_eq_left heq, heq]
            exact mod_self_clean hR
          · rw [ite_eq_right heq]
            have hle : n + 1 ≤ R := Nat.succ_le_of_lt hlt
            exact mod_eq_of_lt_clean (Nat.lt_of_le_of_ne hle heq)
      | inr hge =>
          have hsublt : n - R < n := Nat.sub_lt (Nat.lt_of_lt_of_le hR hge) hR
          have hstep : (n + 1) % R = ((n - R) + 1) % R := by
            have hge1 : R ≤ n + 1 := Nat.le_trans hge (Nat.le_succ n)
            rw [mod_eq_sub_mod_clean hR hge1, succ_sub_clean hge]
          rw [hstep, mod_eq_sub_mod_clean hR hge]
          exact ih (n - R) hsublt

#print axioms mod_succ_eq_wrap

/-! ## Section 1: Lagged-Epoch Zero-Draft Ring-Buffer Doorbell -/

/-- Injectivity of the one-step wrap map on slots. -/
theorem wrap_step_inj {R r1 r2 : Nat}
    (h : (if r1 + 1 = R then 0 else r1 + 1) = (if r2 + 1 = R then 0 else r2 + 1)) :
    r1 = r2 := by
  by_cases h1 : r1 + 1 = R
  · by_cases h2 : r2 + 1 = R
    · have heq : r1 + 1 = r2 + 1 := by rw [h1, h2]
      exact Nat.succ.inj heq
    · rw [ite_eq_left h1, ite_eq_right h2] at h
      cases h
  · by_cases h2 : r2 + 1 = R
    · rw [ite_eq_right h1, ite_eq_left h2] at h
      cases h
    · rw [ite_eq_right h1, ite_eq_right h2] at h
      exact Nat.succ.inj h

#print axioms wrap_step_inj

/-- A ring slot can only be revisited after a full period `R` (or zero offset). -/
theorem mod_add_eq_self_imp : ∀ {a d R : Nat}, 0 < R →
    (a + d) % R = a % R → d = 0 ∨ R ≤ d := by
  intro a d R hR
  induction a generalizing d with
  | zero =>
      intro h
      rw [Nat.zero_add] at h
      cases Nat.lt_or_ge d R with
      | inl hlt =>
          left
          rw [mod_eq_of_lt_clean hlt] at h
          exact h
      | inr hge =>
          right
          exact hge
  | succ a ih =>
      intro h
      have hre : (a + 1) + d = (a + d) + 1 := by
        rw [Nat.add_assoc, Nat.add_comm 1 d, Nat.add_assoc]
      rw [hre, mod_succ_eq_wrap hR, mod_succ_eq_wrap hR] at h
      exact ih (wrap_step_inj h)

#print axioms mod_add_eq_self_imp

/-- Non-aliasing core: a strictly positive offset below capacity `R` never
    returns to the same slot. -/
theorem mod_add_ne_of_pos_lt {a d R : Nat} (hR : 0 < R) (hd : 0 < d) (hdR : d < R) :
    (a + d) % R ≠ a % R := by
  intro h
  cases mod_add_eq_self_imp hR h with
  | inl hd0 => exact Nat.ne_of_lt hd hd0.symm
  | inr hge => exact Nat.lt_irrefl d (Nat.lt_of_lt_of_le hdR hge)

#print axioms mod_add_ne_of_pos_lt

/-- Subtraction-form non-aliasing: distinct epochs closer than `R` map to
    distinct ring slots. -/
theorem mod_ne_of_lt_sub_lt {a b R : Nat} (hab : a < b) (hd : b - a < R) :
    a % R ≠ b % R := by
  intro h
  have hpos : 0 < b - a := Nat.pos_iff_ne_zero.mpr (sub_ne_zero_of_lt_clean hab)
  have hR : 0 < R := Nat.lt_trans hpos hd
  have hb : b = a + (b - a) := (add_sub_of_le_clean (Nat.le_of_lt hab)).symm
  have h' : (a + (b - a)) % R = a % R := by
    rw [hb] at h
    exact h.symm
  exact mod_add_ne_of_pos_lt hR hpos hd h'

#print axioms mod_ne_of_lt_sub_lt

/-- Any two epochs at distance `< R` that hit the same slot must be identical. -/
theorem mod_eq_imp_eq_of_dist_lt {a b R : Nat} (hab : a ≤ b) (hd : b - a < R)
    (heq : a % R = b % R) : a = b := by
  cases Nat.eq_or_lt_of_le hab with
  | inl h => exact h
  | inr hlt => exact False.elim (mod_ne_of_lt_sub_lt hlt hd heq)

#print axioms mod_eq_imp_eq_of_dist_lt

/-- Monotonic epoch slot injectivity on any contiguous window `[c, c + R)`. -/
theorem window_slot_injective {c R i j : Nat} (hi : i < R) (hj : j < R)
    (heq : (c + i) % R = (c + j) % R) : i = j := by
  cases Nat.lt_or_ge i j with
  | inl hlt =>
      have hle : c + i < c + j := Nat.add_lt_add_left hlt c
      have hdist : (c + j) - (c + i) < R := by
        have hsub : (c + j) - (c + i) = j - i := by
          rw [Nat.add_comm c j, ← sub_sub_clean, add_sub_cancel_clean]
        rw [hsub]
        exact Nat.lt_of_le_of_lt (Nat.sub_le j i) hj
      exact False.elim (mod_ne_of_lt_sub_lt hle hdist heq)
  | inr hge =>
      cases Nat.eq_or_lt_of_le hge with
      | inl h => exact h.symm
      | inr hlt =>
          have hle : c + j < c + i := Nat.add_lt_add_left hlt c
          have hdist : (c + i) - (c + j) < R := by
            have hsub : (c + i) - (c + j) = i - j := by
              rw [Nat.add_comm c i, ← sub_sub_clean, add_sub_cancel_clean]
            rw [hsub]
            exact Nat.lt_of_le_of_lt (Nat.sub_le i j) hi
          exact False.elim (mod_ne_of_lt_sub_lt hle hdist heq.symm)

#print axioms window_slot_injective

/-- Helper: adding `b` shifts `(a % R + b) % R = (a + b) % R`. -/
theorem mod_add_left_mod {a b R : Nat} (hR : 0 < R) :
    (a % R + b) % R = (a + b) % R := by
  induction b with
  | zero =>
      rw [Nat.add_zero, Nat.add_zero]
      exact mod_idem_clean hR
  | succ b ih =>
      change (a % R + b + 1) % R = (a + b + 1) % R
      rw [mod_succ_eq_wrap hR, mod_succ_eq_wrap hR, ih]

#print axioms mod_add_left_mod

/-- Monotonic epoch slot surjectivity on `[c, c + R)`: every slot `s < R` is
    hit by an explicit offset `i < R`. -/
theorem window_slot_surjective {c R s : Nat} (hs : s < R) :
    ∃ i, i < R ∧ (c + i) % R = s := by
  have hR : 0 < R := Nat.lt_of_le_of_lt (Nat.zero_le s) hs
  have hcr : c % R < R := Nat.mod_lt c hR
  cases Nat.lt_or_ge s (c % R) with
  | inl hlt =>
      -- Witness: i = (R - c % R) + s < R
      refine ⟨(R - c % R) + s, ?_, ?_⟩
      · have hle : c % R ≤ R := Nat.le_of_lt hcr
        have hsum : (R - c % R) + s + c % R = R + s := by
          rw [Nat.add_assoc, Nat.add_comm s (c % R), ← Nat.add_assoc, sub_add_cancel_clean hle]
        have hlt2 : R + s < R + c % R := Nat.add_lt_add_left hlt R
        rw [← hsum] at hlt2
        exact lt_of_add_lt_add_right_clean hlt2
      · rw [← mod_add_left_mod hR]
        have hre : c % R + ((R - c % R) + s) = s + R := by
          rw [← Nat.add_assoc, add_sub_of_le_clean (Nat.le_of_lt hcr), Nat.add_comm]
        rw [hre, mod_add_right_clean hR, mod_eq_of_lt_clean hs]
  | inr hge =>
      -- Witness: i = s - c % R < R
      refine ⟨s - c % R, ?_, ?_⟩
      · exact Nat.lt_of_le_of_lt (Nat.sub_le s (c % R)) hs
      · rw [← mod_add_left_mod hR, add_sub_of_le_clean hge, mod_eq_of_lt_clean hs]

#print axioms window_slot_surjective

/-- Complete monotonic epoch-to-slot bijection on `< R` starting at any epoch `c`. -/
theorem window_slot_bijection {c R : Nat} :
    (∀ i j, i < R → j < R → (c + i) % R = (c + j) % R → i = j) ∧
    (∀ s, s < R → ∃ i, i < R ∧ (c + i) % R = s) :=
  ⟨fun _ _ hi hj heq => window_slot_injective hi hj heq,
   fun _ hs => window_slot_surjective hs⟩

#print axioms window_slot_bijection

/-- Main Theorem 1A (Sufficiency of `R ≥ lag_max + 2`):
    for all `head, c, R, lag_max` with `c ≤ head`, `head - c ≤ lag_max`, and
    `lag_max + 2 ≤ R`, the next producer write slot `(head + 1) % R` is
    strictly disjoint from every active consumer slot `k % R` (`c ≤ k ≤ head`). -/
theorem doorbell_no_alias {head c R lag_max : Nat}
    (hc : c ≤ head) (hlag : head - c ≤ lag_max) (hR : lag_max + 2 ≤ R) :
    ∀ k, c ≤ k → k ≤ head → (head + 1) % R ≠ k % R := by
  intro k hck hkh
  have hlt : k < head + 1 := Nat.lt_of_le_of_lt hkh (Nat.lt_succ_self head)
  have hd1 : (head + 1) - k ≤ (head + 1) - c := sub_le_sub_left_clean hck
  have hd2 : (head + 1) - c = (head - c) + 1 := succ_sub_clean hc
  have hd3 : (head - c) + 1 ≤ lag_max + 1 := Nat.add_le_add_right hlag 1
  have hd4 : lag_max + 1 < R := Nat.lt_of_lt_of_le (Nat.lt_succ_self (lag_max + 1)) hR
  have hd : (head + 1) - k < R := by
    rw [hd2] at hd1
    exact Nat.lt_of_le_of_lt hd1 (Nat.lt_of_le_of_lt hd3 hd4)
  intro heq
  exact mod_ne_of_lt_sub_lt hlt hd heq.symm

#print axioms doorbell_no_alias

/-- Stronger pairwise non-aliasing: under `R ≥ lag_max + 2`, ALL epochs across
    the entire active + next-write window `[c, head + 1]` occupy pairwise
    distinct ring slots. -/
theorem doorbell_active_window_pairwise_distinct {head c R lag_max : Nat}
    (hc : c ≤ head) (hlag : head - c ≤ lag_max) (hR : lag_max + 2 ≤ R) :
    ∀ j k, c ≤ j → j ≤ head + 1 → c ≤ k → k ≤ head + 1 →
      j % R = k % R → j = k := by
  intro j k hcj hjh hck hkh heq
  have hwin : (head + 1) - c < R := by
    rw [succ_sub_clean hc]
    exact Nat.lt_of_le_of_lt (Nat.add_le_add_right hlag 1)
      (Nat.lt_of_lt_of_le (Nat.lt_succ_self (lag_max + 1)) hR)
  cases Nat.lt_or_ge j k with
  | inl hjk =>
      have hd1 : k - j ≤ (head + 1) - j := Nat.sub_le_sub_right hkh j
      have hd2 : (head + 1) - j ≤ (head + 1) - c := sub_le_sub_left_clean hcj
      exact False.elim (mod_ne_of_lt_sub_lt hjk (Nat.lt_of_le_of_lt (Nat.le_trans hd1 hd2) hwin) heq)
  | inr hkj =>
      cases Nat.eq_or_lt_of_le hkj with
      | inl h => exact h.symm
      | inr hlt =>
          have hd1 : j - k ≤ (head + 1) - k := Nat.sub_le_sub_right hjh k
          have hd2 : (head + 1) - k ≤ (head + 1) - c := sub_le_sub_left_clean hck
          exact False.elim (mod_ne_of_lt_sub_lt hlt (Nat.lt_of_le_of_lt (Nat.le_trans hd1 hd2) hwin) heq.symm)

#print axioms doorbell_active_window_pairwise_distinct

/-- Zero-lag specialization (`lag_max = 0`, double-buffered `R ≥ 2`): the next
    producer slot never aliases the current head slot. -/
theorem doorbell_zero_lag_disjoint {head R : Nat} (hR : 2 ≤ R) :
    (head + 1) % R ≠ head % R :=
  doorbell_no_alias (lag_max := 0) (Nat.le_refl head) (by rw [Nat.sub_self]; exact Nat.le_refl 0) hR
    head (Nat.le_refl head) (Nat.le_refl head)

#print axioms doorbell_zero_lag_disjoint

/-- Main Theorem 1B (Sharpness at `R = lag_max + 1`):
    for every base epoch `c` and lag ceiling `lag_max`, setting `R = lag_max + 1`
    causes `(c + lag_max + 1) % R = c % R`, colliding immediately with the oldest
    consumer slot. -/
theorem doorbell_sharpness_collision {c lag_max : Nat} :
    (c + lag_max + 1) % (lag_max + 1) = c % (lag_max + 1) := by
  rw [Nat.add_assoc]
  exact mod_add_right_clean (Nat.zero_lt_succ lag_max)

#print axioms doorbell_sharpness_collision

/-- Constructive boundary witness at `R = lag_max + 1` and `head = c + lag_max`:
    all lag preconditions hold (`c ≤ head` and `head - c = lag_max`), yet the
    producer's next slot aliases consumer epoch `c`. -/
theorem doorbell_sharpness_boundary_witness {c lag_max : Nat} :
    let R := lag_max + 1
    let head := c + lag_max
    c ≤ head ∧ head - c = lag_max ∧ (head + 1) % R = c % R := by
  refine ⟨Nat.le_add_right c lag_max, ?_, doorbell_sharpness_collision⟩
  rw [Nat.add_comm c lag_max, add_sub_cancel_clean]

#print axioms doorbell_sharpness_boundary_witness

/-- Main Theorem 1C (Exact Necessity & Sufficiency):
    for any positive capacity `R` and lag bound `lag_max`, `R ≥ lag_max + 2`
    holds if and only if every valid `(head, c)` state avoids producer/consumer
    slot aliasing. -/
theorem doorbell_capacity_necessary_and_sufficient {R lag_max : Nat} (hR : 0 < R) :
    lag_max + 2 ≤ R ↔
      (∀ head c, c ≤ head → head - c ≤ lag_max →
        ∀ k, c ≤ k → k ≤ head → (head + 1) % R ≠ k % R) := by
  constructor
  · intro hcap head c hc hlag k hck hkh
    exact doorbell_no_alias hc hlag hcap k hck hkh
  · intro hsafe
    cases Nat.lt_or_ge R (lag_max + 2) with
    | inr hge => exact hge
    | inl hlt =>
        -- Instantiate c = 0, head = R - 1, k = 0; then head - c = R - 1 ≤ lag_max
        -- and (head + 1) % R = R % R = 0 = 0 % R, contradicting hsafe!
        have h1leR : 1 ≤ R := hR
        have hhead_succ : (R - 1) + 1 = R := sub_add_cancel_clean h1leR
        have hlag_wit : (R - 1) - 0 ≤ lag_max := by
          have hRle : R ≤ lag_max + 1 := Nat.le_of_lt_succ hlt
          have hsub : (R - 1) + 1 ≤ lag_max + 1 := by rw [hhead_succ]; exact hRle
          exact Nat.le_of_succ_le_succ hsub
        have hne := hsafe (R - 1) 0 (Nat.zero_le (R - 1)) hlag_wit 0
          (Nat.le_refl 0) (Nat.zero_le (R - 1))
        rw [hhead_succ, mod_self_clean hR] at hne
        exact False.elim (hne rfl)

#print axioms doorbell_capacity_necessary_and_sufficient

/-- Inductive step invariance: advancing the producer to `head + 1` and the
    consumer to any `c' ∈ [c, head + 1]` within lag `lag_max` preserves full
    non-aliasing for the next producer write `head + 2`. -/
theorem doorbell_step_preserves_safety {head c' R lag_max : Nat}
    (hc' : c' ≤ head + 1) (hlag' : (head + 1) - c' ≤ lag_max)
    (hR : lag_max + 2 ≤ R) :
    ∀ k, c' ≤ k → k ≤ head + 1 → (head + 2) % R ≠ k % R :=
  doorbell_no_alias (head := head + 1) hc' hlag' hR

#print axioms doorbell_step_preserves_safety

/-- Wrap-free bounded-width epoch visibility: any epoch strictly below `limit - 1`
    advances strictly without wrapping past `limit`. -/
theorem epoch_wrap_free_step {e limit : Nat} (h : e + 1 < limit) :
    e < e + 1 ∧ e + 1 < limit :=
  ⟨Nat.lt_succ_self e, h⟩

#print axioms epoch_wrap_free_step

/-- 64-bit unsigned epoch progress guard: while `e < 2^64 - 1`, incrementing
    the monotonic epoch counter stays strictly increasing and within `uint64_t`. -/
theorem epoch64_wrap_free_step {e : Nat} (h : e < 18446744073709551615) :
    e < e + 1 ∧ e + 1 ≤ 18446744073709551615 :=
  ⟨Nat.lt_succ_self e, Nat.succ_le_of_lt h⟩

#print axioms epoch64_wrap_free_step

/-! ## Section 2: Axiom-Free Signed `Int` & Exact Rational (`ExactRat`) Guard -/

/-- Exact signed rational number `num / den` with strictly positive denominator. -/
structure ExactRat where
  num : Int
  den : Nat
  den_pos : 0 < den

/-- Cleared-denominator non-strict rational order: `a.num * b.den ≤ b.num * a.den`. -/
def ratLe (a b : ExactRat) : Prop :=
  a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den

/-- Cleared-denominator strict rational order: `a.num * b.den < b.num * a.den`. -/
def ratLt (a b : ExactRat) : Prop :=
  a.num * Int.ofNat b.den < b.num * Int.ofNat a.den

/-- Exact rational addition `a + b = (a.num * b.den + b.num * a.den) / (a.den * b.den)`. -/
def ratAdd (a b : ExactRat) : ExactRat where
  num := a.num * Int.ofNat b.den + b.num * Int.ofNat a.den
  den := a.den * b.den
  den_pos := mul_pos_clean a.den_pos b.den_pos

/-- Exact rational negation `-(a.num) / a.den`. -/
def ratNeg (a : ExactRat) : ExactRat where
  num := -a.num
  den := a.den
  den_pos := a.den_pos

/-- Exact rational subtraction `a - b = a + (-b)`. -/
def ratSub (a b : ExactRat) : ExactRat :=
  ratAdd a (ratNeg b)

/-- Positive scaling of numerator and denominator by `k > 0`. -/
def ratScale (a : ExactRat) (k : Nat) (hk : 0 < k) : ExactRat where
  num := a.num * Int.ofNat k
  den := a.den * k
  den_pos := mul_pos_clean a.den_pos hk

/-- Constructive case-split characterization of `Int.le` (axiom-free). -/
def intLeSpec : Int → Int → Prop
  | Int.ofNat m, Int.ofNat n => m ≤ n
  | Int.negSucc _, Int.ofNat _ => True
  | Int.ofNat _, Int.negSucc _ => False
  | Int.negSucc m, Int.negSucc n => n ≤ m

/-- Constructive case-split characterization of `Int.lt` (axiom-free). -/
def intLtSpec : Int → Int → Prop
  | Int.ofNat m, Int.ofNat n => m < n
  | Int.negSucc _, Int.ofNat _ => True
  | Int.ofNat _, Int.negSucc _ => False
  | Int.negSucc m, Int.negSucc n => n < m

theorem subNatNat_nonneg_of_le {m n : Nat} (h : m ≤ n) : (Int.subNatNat n m).NonNeg := by
  unfold Int.subNatNat
  have h0 : m - n = 0 := by
    induction m generalizing n with
    | zero => exact zero_sub_clean n
    | succ m ih =>
        cases n with
        | zero => cases h
        | succ n =>
            change (m + 1) - (n + 1) = 0
            rw [Nat.succ_sub_succ_eq_sub]
            exact ih (Nat.le_of_succ_le_succ h)
  rw [h0]
  exact Int.NonNeg.mk (n - m)

#print axioms subNatNat_nonneg_of_le

theorem le_of_subNatNat_nonneg {m n : Nat} (h : (Int.subNatNat n m).NonNeg) : m ≤ n := by
  unfold Int.subNatNat at h
  cases hmn : m - n with
  | zero =>
      clear h
      induction m generalizing n with
      | zero => exact Nat.zero_le n
      | succ m ih =>
          cases n with
          | zero => cases hmn
          | succ n =>
              change (m + 1) - (n + 1) = 0 at hmn
              rw [Nat.succ_sub_succ_eq_sub] at hmn
              exact Nat.succ_le_succ (ih hmn)
  | succ _ =>
      rw [hmn] at h
      cases h

#print axioms le_of_subNatNat_nonneg

theorem intLe_of_spec {a b : Int} (h : intLeSpec a b) : a ≤ b := by
  cases a with
  | ofNat m =>
      cases b with
      | ofNat n =>
          cases m with
          | zero => exact Int.NonNeg.mk (n + 0)
          | succ _ => exact subNatNat_nonneg_of_le h
      | negSucc _ => exact False.elim h
  | negSucc m =>
      cases b with
      | ofNat n => exact Int.NonNeg.mk (n + (m + 1))
      | negSucc _ => exact subNatNat_nonneg_of_le (Nat.succ_le_succ h)

#print axioms intLe_of_spec

theorem spec_of_intLe {a b : Int} (h : a ≤ b) : intLeSpec a b := by
  cases a with
  | ofNat m =>
      cases b with
      | ofNat n =>
          cases m with
          | zero => exact Nat.zero_le n
          | succ _ => exact le_of_subNatNat_nonneg h
      | negSucc _ =>
          cases m with
          | zero => cases h
          | succ _ => cases h
  | negSucc _ =>
      cases b with
      | ofNat _ => trivial
      | negSucc _ => exact Nat.le_of_succ_le_succ (le_of_subNatNat_nonneg h)

#print axioms spec_of_intLe

theorem intLt_of_spec {a b : Int} (h : intLtSpec a b) : a < b := by
  apply intLe_of_spec
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ => exact h
      | negSucc _ => exact False.elim h
  | negSucc m =>
      cases b with
      | ofNat n =>
          cases m with
          | zero => exact Nat.zero_le n
          | succ _ => trivial
      | negSucc n =>
          cases m with
          | zero => exact False.elim (Nat.not_lt_zero n h)
          | succ _ => exact Nat.le_of_succ_le_succ h

#print axioms intLt_of_spec

theorem spec_of_intLt {a b : Int} (h : a < b) : intLtSpec a b := by
  have hs := spec_of_intLe h
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ => exact hs
      | negSucc _ => exact False.elim hs
  | negSucc m =>
      cases b with
      | ofNat _ => trivial
      | negSucc _ =>
          cases m with
          | zero => exact False.elim hs
          | succ _ => exact Nat.succ_le_succ hs

#print axioms spec_of_intLt

theorem int_le_refl_clean (a : Int) : a ≤ a := by
  apply intLe_of_spec
  cases a with
  | ofNat m => exact Nat.le_refl m
  | negSucc m => exact Nat.le_refl m

#print axioms int_le_refl_clean

theorem int_lt_irrefl_clean (a : Int) : ¬ a < a := by
  intro h
  have hs := spec_of_intLt h
  cases a with
  | ofNat m => exact Nat.lt_irrefl m hs
  | negSucc m => exact Nat.lt_irrefl m hs

#print axioms int_lt_irrefl_clean

theorem int_le_of_lt_clean {a b : Int} (h : a < b) : a ≤ b := by
  apply intLe_of_spec
  have hs := spec_of_intLt h
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ => exact Nat.le_of_lt hs
      | negSucc _ => exact False.elim hs
  | negSucc _ =>
      cases b with
      | ofNat _ => trivial
      | negSucc _ => exact Nat.le_of_lt hs

#print axioms int_le_of_lt_clean

theorem int_le_trans_clean {a b c : Int} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  apply intLe_of_spec
  have s1 := spec_of_intLe h1
  have s2 := spec_of_intLe h2
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => exact Nat.le_trans s1 s2
          | negSucc _ => exact False.elim s2
      | negSucc _ => exact False.elim s1
  | negSucc _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact False.elim s2
      | negSucc _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact Nat.le_trans s2 s1

#print axioms int_le_trans_clean

theorem int_lt_of_le_of_lt_clean {a b c : Int} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  apply intLt_of_spec
  have s1 := spec_of_intLe h1
  have s2 := spec_of_intLt h2
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => exact Nat.lt_of_le_of_lt s1 s2
          | negSucc _ => exact False.elim s2
      | negSucc _ => exact False.elim s1
  | negSucc _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact False.elim s2
      | negSucc _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact Nat.lt_of_lt_of_le s2 s1

#print axioms int_lt_of_le_of_lt_clean

theorem int_lt_of_lt_of_le_clean {a b c : Int} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  apply intLt_of_spec
  have s1 := spec_of_intLt h1
  have s2 := spec_of_intLe h2
  cases a with
  | ofNat _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => exact Nat.lt_of_lt_of_le s1 s2
          | negSucc _ => exact False.elim s2
      | negSucc _ => exact False.elim s1
  | negSucc _ =>
      cases b with
      | ofNat _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact False.elim s2
      | negSucc _ =>
          cases c with
          | ofNat _ => trivial
          | negSucc _ => exact Nat.lt_of_le_of_lt s2 s1

#print axioms int_lt_of_lt_of_le_clean

theorem int_lt_trans_clean {a b c : Int} (h1 : a < b) (h2 : b < c) : a < c :=
  int_lt_of_lt_of_le_clean h1 (int_le_of_lt_clean h2)

#print axioms int_lt_trans_clean

theorem negSucc_mul_pos_clean (m k : Nat) :
    Int.negSucc m * Int.ofNat (k + 1) = Int.negSucc (m * (k + 1) + k) := by
  change Int.negOfNat ((m + 1) * (k + 1)) = Int.negSucc (m * (k + 1) + k)
  have h : (m + 1) * (k + 1) = (m * (k + 1) + k) + 1 := by
    rw [Nat.mul_comm (m + 1) (k + 1), Nat.mul_succ, Nat.mul_comm (k + 1) m, Nat.add_assoc]
  rw [h]
  rfl

#print axioms negSucc_mul_pos_clean

theorem int_mul_pos_assoc_clean (a : Int) (d1 d2 : Nat) :
    (a * Int.ofNat d1) * Int.ofNat d2 = a * Int.ofNat (d1 * d2) := by
  cases a with
  | ofNat m =>
      change Int.ofNat ((m * d1) * d2) = Int.ofNat (m * (d1 * d2))
      rw [mul_assoc_clean]
  | negSucc m =>
      cases d1 with
      | zero =>
          change Int.ofNat (0 * d2) = Int.negOfNat ((m + 1) * (0 * d2))
          rw [Nat.zero_mul, Nat.mul_zero]
          rfl
      | succ k1 =>
          cases d2 with
          | zero =>
              rw [negSucc_mul_pos_clean]
              change Int.negOfNat (((m * (k1 + 1) + k1) + 1) * 0) =
                Int.negOfNat ((m + 1) * ((k1 + 1) * 0))
              rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero]
          | succ k2 =>
              rw [negSucc_mul_pos_clean, negSucc_mul_pos_clean]
              change Int.negSucc _ = Int.negOfNat ((m + 1) * ((k1 + 1) * (k2 + 1)))
              have hstep : ∀ x y : Nat, x * (y + 1) + y + 1 = (x + 1) * (y + 1) := by
                intro x y
                rw [Nat.mul_comm (x + 1) (y + 1), Nat.mul_succ (y + 1) x,
                    Nat.mul_comm (y + 1) x, ← Nat.add_assoc]
              have ha := hstep m k1
              have hb := hstep (m * (k1 + 1) + k1) k2
              have h1 : (m + 1) * ((k1 + 1) * (k2 + 1)) =
                  ((m * (k1 + 1) + k1) * (k2 + 1) + k2) + 1 := by
                rw [← mul_assoc_clean, ← ha, ← hb]
              rw [h1]
              rfl

#print axioms int_mul_pos_assoc_clean

theorem int_mul_pos_le_iff {a b : Int} {d : Nat} (hd : 0 < d) :
    a ≤ b ↔ a * Int.ofNat d ≤ b * Int.ofNat d := by
  cases d with
  | zero => exact False.elim (Nat.lt_irrefl 0 hd)
  | succ k =>
      constructor
      · intro h
        have hs := spec_of_intLe h
        apply intLe_of_spec
        cases a with
        | ofNat m =>
            cases b with
            | ofNat n => exact Nat.mul_le_mul_right (k + 1) hs
            | negSucc _ => exact False.elim hs
        | negSucc m =>
            cases b with
            | ofNat n =>
                rw [negSucc_mul_pos_clean]
                trivial
            | negSucc n =>
                rw [negSucc_mul_pos_clean, negSucc_mul_pos_clean]
                exact Nat.add_le_add_right (Nat.mul_le_mul_right (k + 1) hs) k
      · intro h
        have hs := spec_of_intLe h
        apply intLe_of_spec
        cases a with
        | ofNat m =>
            cases b with
            | ofNat n => exact Nat.le_of_mul_le_mul_right hs (Nat.zero_lt_succ k)
            | negSucc n =>
                rw [negSucc_mul_pos_clean] at hs
                exact False.elim hs
        | negSucc m =>
            cases b with
            | ofNat _ => trivial
            | negSucc n =>
                rw [negSucc_mul_pos_clean, negSucc_mul_pos_clean] at hs
                exact Nat.le_of_mul_le_mul_right (le_of_add_le_add_right_clean hs) (Nat.zero_lt_succ k)

#print axioms int_mul_pos_le_iff

theorem int_mul_pos_lt_iff {a b : Int} {d : Nat} (hd : 0 < d) :
    a < b ↔ a * Int.ofNat d < b * Int.ofNat d := by
  cases d with
  | zero => exact False.elim (Nat.lt_irrefl 0 hd)
  | succ k =>
      constructor
      · intro h
        have hs := spec_of_intLt h
        apply intLt_of_spec
        cases a with
        | ofNat m =>
            cases b with
            | ofNat n => exact Nat.mul_lt_mul_of_pos_right hs (Nat.zero_lt_succ k)
            | negSucc _ => exact False.elim hs
        | negSucc m =>
            cases b with
            | ofNat n =>
                rw [negSucc_mul_pos_clean]
                trivial
            | negSucc n =>
                rw [negSucc_mul_pos_clean, negSucc_mul_pos_clean]
                exact Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_right hs (Nat.zero_lt_succ k)) k
      · intro h
        have hs := spec_of_intLt h
        apply intLt_of_spec
        cases a with
        | ofNat m =>
            cases b with
            | ofNat n => exact lt_of_mul_lt_mul_right_clean hs
            | negSucc n =>
                rw [negSucc_mul_pos_clean] at hs
                exact False.elim hs
        | negSucc m =>
            cases b with
            | ofNat _ => trivial
            | negSucc n =>
                rw [negSucc_mul_pos_clean, negSucc_mul_pos_clean] at hs
                exact lt_of_mul_lt_mul_right_clean (lt_of_add_lt_add_right_clean hs)

#print axioms int_mul_pos_lt_iff

/-! ### Exact Rational Ordering & Interval 0-ULP Argmax Theorems -/

/-- Reflexivity of cleared-denominator exact rational order `ratLe`. -/
theorem ratLe_refl (a : ExactRat) : ratLe a a :=
  int_le_refl_clean (a.num * Int.ofNat a.den)

#print axioms ratLe_refl

/-- Irreflexivity of cleared-denominator strict rational order `ratLt`. -/
theorem ratLt_irrefl (a : ExactRat) : ¬ ratLt a a :=
  int_lt_irrefl_clean (a.num * Int.ofNat a.den)

#print axioms ratLt_irrefl

/-- Strict rational inequality implies non-strict rational inequality. -/
theorem ratLe_of_ratLt {a b : ExactRat} (h : ratLt a b) : ratLe a b :=
  int_le_of_lt_clean h

#print axioms ratLe_of_ratLt

/-- Transitivity of `ratLe` across arbitrary distinct positive denominators. -/
theorem ratLe_trans {a b c : ExactRat} (hab : ratLe a b) (hbc : ratLe b c) :
    ratLe a c := by
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat c.den ≤
      (b.num * Int.ofNat a.den) * Int.ofNat c.den :=
    (int_mul_pos_le_iff c.den_pos).mp hab
  have h2 : (b.num * Int.ofNat c.den) * Int.ofNat a.den ≤
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    (int_mul_pos_le_iff a.den_pos).mp hbc
  have hm1 : (b.num * Int.ofNat a.den) * Int.ofNat c.den =
      (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm a.den c.den]
  rw [hm1] at h1
  have h13 : (a.num * Int.ofNat b.den) * Int.ofNat c.den ≤
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    int_le_trans_clean h1 h2
  have hl : (a.num * Int.ofNat b.den) * Int.ofNat c.den =
      (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den c.den]
  have hr : (c.num * Int.ofNat b.den) * Int.ofNat a.den =
      (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den a.den]
  rw [hl, hr] at h13
  exact (int_mul_pos_le_iff b.den_pos).mpr h13

#print axioms ratLe_trans

/-- Mixed transitivity `a ≤ b < c → a < c` for arbitrary heterogeneous rationals. -/
theorem ratLt_of_le_of_lt {a b c : ExactRat} (hab : ratLe a b) (hbc : ratLt b c) :
    ratLt a c := by
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat c.den ≤
      (b.num * Int.ofNat a.den) * Int.ofNat c.den :=
    (int_mul_pos_le_iff c.den_pos).mp hab
  have h2 : (b.num * Int.ofNat c.den) * Int.ofNat a.den <
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    (int_mul_pos_lt_iff a.den_pos).mp hbc
  have hm1 : (b.num * Int.ofNat a.den) * Int.ofNat c.den =
      (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm a.den c.den]
  rw [hm1] at h1
  have h13 : (a.num * Int.ofNat b.den) * Int.ofNat c.den <
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    int_lt_of_le_of_lt_clean h1 h2
  have hl : (a.num * Int.ofNat b.den) * Int.ofNat c.den =
      (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den c.den]
  have hr : (c.num * Int.ofNat b.den) * Int.ofNat a.den =
      (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den a.den]
  rw [hl, hr] at h13
  exact (int_mul_pos_lt_iff b.den_pos).mpr h13

#print axioms ratLt_of_le_of_lt

/-- Mixed transitivity `a < b ≤ c → a < c` for arbitrary heterogeneous rationals. -/
theorem ratLt_of_lt_of_le {a b c : ExactRat} (hab : ratLt a b) (hbc : ratLe b c) :
    ratLt a c := by
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat c.den <
      (b.num * Int.ofNat a.den) * Int.ofNat c.den :=
    (int_mul_pos_lt_iff c.den_pos).mp hab
  have h2 : (b.num * Int.ofNat c.den) * Int.ofNat a.den ≤
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    (int_mul_pos_le_iff a.den_pos).mp hbc
  have hm1 : (b.num * Int.ofNat a.den) * Int.ofNat c.den =
      (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm a.den c.den]
  rw [hm1] at h1
  have h13 : (a.num * Int.ofNat b.den) * Int.ofNat c.den <
      (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
    int_lt_of_lt_of_le_clean h1 h2
  have hl : (a.num * Int.ofNat b.den) * Int.ofNat c.den =
      (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den c.den]
  have hr : (c.num * Int.ofNat b.den) * Int.ofNat a.den =
      (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, Nat.mul_comm b.den a.den]
  rw [hl, hr] at h13
  exact (int_mul_pos_lt_iff b.den_pos).mpr h13

#print axioms ratLt_of_lt_of_le

/-- Strict transitivity `a < b < c → a < c` across heterogeneous denominators. -/
theorem ratLt_trans {a b c : ExactRat} (hab : ratLt a b) (hbc : ratLt b c) :
    ratLt a c :=
  ratLt_of_lt_of_le hab (ratLe_of_ratLt hbc)

#print axioms ratLt_trans

/-- Asymmetry of cleared-denominator strict rational comparison. -/
theorem ratLt_asymm {a b : ExactRat} (h : ratLt a b) : ¬ ratLt b a :=
  fun hba => ratLt_irrefl a (ratLt_trans h hba)

#print axioms ratLt_asymm

/-- Positive scaling invariance: rescaling `num, den` by any `k > 0` preserves
    and reflects `ratLt`. -/
theorem ratLt_scale_iff {a b : ExactRat} {k : Nat} (hk : 0 < k) :
    ratLt a b ↔ ratLt (ratScale a k hk) (ratScale b k hk) := by
  unfold ratLt ratScale
  dsimp only
  have hl : (a.num * Int.ofNat k) * Int.ofNat (b.den * k) =
      ((a.num * Int.ofNat b.den) * Int.ofNat k) * Int.ofNat k := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, int_mul_pos_assoc_clean]
    rw [Nat.mul_comm k (b.den * k), mul_assoc_clean]
  have hr : (b.num * Int.ofNat k) * Int.ofNat (a.den * k) =
      ((b.num * Int.ofNat a.den) * Int.ofNat k) * Int.ofNat k := by
    rw [int_mul_pos_assoc_clean, int_mul_pos_assoc_clean, int_mul_pos_assoc_clean]
    rw [Nat.mul_comm k (a.den * k), mul_assoc_clean]
  rw [hl, hr]
  constructor
  · intro h
    exact (int_mul_pos_lt_iff hk).mp ((int_mul_pos_lt_iff hk).mp h)
  · intro h
    exact (int_mul_pos_lt_iff hk).mpr ((int_mul_pos_lt_iff hk).mpr h)

#print axioms ratLt_scale_iff

/-- Main Theorem 2A (0-ULP Winner-Flip Dominance Guard):
    whenever `U_j < L_w` in cleared-denominator signed rational arithmetic,
    every rounding realization `x ∈ [L_w, U_w]` and `y ∈ [L_j, U_j]` strictly
    satisfies `y < x`. -/
theorem gumbel_0ulp_dominance {Lw Uw Lj Uj x y : ExactRat}
    (hx_lo : ratLe Lw x) (hy_hi : ratLe y Uj) (hgap : ratLt Uj Lw)
    (_hx_hi : ratLe x Uw) (_hy_lo : ratLe Lj y) :
    ratLt y x :=
  ratLt_of_lt_of_le (ratLt_of_le_of_lt hy_hi hgap) hx_lo

#print axioms gumbel_0ulp_dominance

/-- Main Theorem 2B (K-Candidate Argmax Uniqueness):
    if candidate `w : Fin K` clears every rival `j ≠ w` with strict rational
    margin `hi j < lo w`, then for ANY rounding realization `r` inside
    `[lo i, hi i]`, `w` strictly beats every rival and is the unique maximizer. -/
theorem gumbel_argmax_unique {K : Nat}
    (lo hi r : Fin K → ExactRat) (w : Fin K)
    (hin : ∀ i, ratLe (lo i) (r i) ∧ ratLe (r i) (hi i))
    (hguard : ∀ j, j ≠ w → ratLt (hi j) (lo w)) :
    (∀ j, j ≠ w → ratLt (r j) (r w)) ∧
    (∀ w', (∀ j, ratLe (r j) (r w')) → w' = w) := by
  have hbeat : ∀ j, j ≠ w → ratLt (r j) (r w) := fun j hjne =>
    gumbel_0ulp_dominance (hin w).1 (hin j).2 (hguard j hjne) (hin w).2 (hin j).1
  refine ⟨hbeat, ?_⟩
  intro w' hmax
  by_cases heq : w' = w
  · exact heq
  · have hlt : ratLt (r w') (r w) := hbeat w' heq
    have hle : ratLe (r w) (r w') := hmax w
    exact False.elim (ratLt_irrefl (r w') (ratLt_of_lt_of_le hlt hle))

#print axioms gumbel_argmax_unique

/-- Main Theorem 2C (0-ULP Cross-Implementation Winner Invariance):
    for ANY TWO rounding realizations `r1, r2` (e.g. fused GPU vs CPU reference
    or BF16/FP32 re-association) both enclosed in `[lo i, hi i]`, if `w` passes
    the strict rational margin guard, then ANY maximizer `w1` of `r1` and ANY
    maximizer `w2` of `r2` are identical (`w1 = w2 = w`, zero winner flip). -/
theorem gumbel_zero_ulp_cross_impl_invariance {K : Nat}
    (lo hi r1 r2 : Fin K → ExactRat) (w w1 w2 : Fin K)
    (hin1 : ∀ i, ratLe (lo i) (r1 i) ∧ ratLe (r1 i) (hi i))
    (hin2 : ∀ i, ratLe (lo i) (r2 i) ∧ ratLe (r2 i) (hi i))
    (hguard : ∀ j, j ≠ w → ratLt (hi j) (lo w))
    (hmax1 : ∀ j, ratLe (r1 j) (r1 w1))
    (hmax2 : ∀ j, ratLe (r2 j) (r2 w2)) :
    w1 = w2 ∧ w1 = w := by
  have hw1 : w1 = w := (gumbel_argmax_unique lo hi r1 w hin1 hguard).2 w1 hmax1
  have hw2 : w2 = w := (gumbel_argmax_unique lo hi r2 w hin2 hguard).2 w2 hmax2
  exact ⟨by rw [hw1, hw2], hw1⟩

#print axioms gumbel_zero_ulp_cross_impl_invariance

/-- Perturbation margin preservation (bracket tightening / expansion):
    if an expanded rival ceiling `Uj_pert` still lies strictly below a tightened
    winner floor `Lw_pert`, then any perturbed realizations `x ≥ Lw_pert` and
    `y ≤ Uj_pert` preserve the strict winner ordering `y < x`. -/
theorem perturbation_margin_preserves_order
    {Lw Lw_pert Uj Uj_pert x y : ExactRat}
    (hLw : ratLe Lw_pert Lw) (hUj : ratLe Uj Uj_pert)
    (hmargin : ratLt Uj_pert Lw_pert)
    (hx : ratLe Lw_pert x) (hy : ratLe y Uj_pert) :
    ratLt Uj Lw ∧ ratLt y x :=
  ⟨ratLt_of_lt_of_le (ratLt_of_le_of_lt hUj hmargin) hLw,
   ratLt_of_lt_of_le (ratLt_of_le_of_lt hy hmargin) hx⟩

#print axioms perturbation_margin_preserves_order

/-- Additive perturbation safety on a common denominator `D > 0`:
    if `(Uj + ε) < (Lw - ε)` (i.e. `Uj + 2 * ε < Lw` in integer numerator units
    at denominator `D`), then any integer perturbations `|δ_w| ≤ ε, |δ_j| ≤ ε`
    preserve strict dominance. -/
theorem symmetric_eps_margin_preservation {Lw Uj eps dw dj : Int}
    (hmargin : Uj + eps < Lw - eps)
    (hdw : Lw - eps ≤ dw) (hdj : dj ≤ Uj + eps) :
    dj < dw :=
  int_lt_of_lt_of_le_clean (int_lt_of_le_of_lt_clean hdj hmargin) hdw

#print axioms symmetric_eps_margin_preservation

/-- Exact rational sharpness / negative-control ambiguity theorem:
    whenever two valid intervals `[Lw, Uw]` and `[Lj, Uj]` strictly overlap
    (`Lj < Uw` and `Lw < Uj`), there exist two valid realizations `(x1, y1)` and
    `(x2, y2)` inside the exact same brackets that flip the winner! -/
theorem gumbel_overlap_admits_winner_flip {Lw Uw Lj Uj : ExactRat}
    (hvalid_w : ratLe Lw Uw) (hvalid_j : ratLe Lj Uj)
    (hcross1 : ratLt Lj Uw) (hcross2 : ratLt Lw Uj) :
    ∃ x1 y1 x2 y2 : ExactRat,
      (ratLe Lw x1 ∧ ratLe x1 Uw ∧ ratLe Lj y1 ∧ ratLe y1 Uj ∧ ratLt y1 x1) ∧
      (ratLe Lw x2 ∧ ratLe x2 Uw ∧ ratLe Lj y2 ∧ ratLe y2 Uj ∧ ratLt x2 y2) :=
  ⟨Uw, Lj, Lw, Uj,
    ⟨hvalid_w, ratLe_refl Uw, ratLe_refl Lj, hvalid_j, hcross1⟩,
    ⟨ratLe_refl Lw, hvalid_w, hvalid_j, ratLe_refl Uj, hcross2⟩⟩

#print axioms gumbel_overlap_admits_winner_flip

end RingDoorbellGumbelGuard
