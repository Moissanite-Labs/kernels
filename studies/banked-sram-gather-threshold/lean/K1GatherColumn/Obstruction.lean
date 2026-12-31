import K1GatherColumn.DeficitGraph

/-
K1 / Obstruction: feasibility with row support `k` forces `h ≤ q * d + gcd h d`.
-/

namespace K1GatherColumn

/-- Deficit of an entry: the amount missing from a full entry `h`, on the support only. -/
def deficit (h : Nat) (A : Nat → Nat → Nat) (b j : Nat) : Nat :=
  if 0 < A b j then h - A b j else 0

theorem deficit_add {h : Nat} {A : Nat → Nat → Nat} {b j : Nat} (hcap : A b j ≤ h) :
    A b j + deficit h A b j = h * (decide (0 < A b j)).toNat := by
  unfold deficit
  by_cases h0 : 0 < A b j
  · rw [ite_eq_left h0, toNat_decide_true h0]; omega
  · rw [ite_eq_right h0, toNat_decide_false h0]; omega

theorem deficit_support {h : Nat} {A : Nat → Nat → Nat} {b j : Nat}
    (hD : 0 < deficit h A b j) : 0 < A b j := by
  unfold deficit at hD
  by_cases h0 : 0 < A b j
  · exact h0
  · rw [ite_eq_right h0] at hD; exact absurd hD (Nat.lt_irrefl 0)

/-- Each row of a feasible matrix has deficit exactly `d`. -/
theorem deficit_row {p h k d : Nat} {a D : Nat → Nat} {s : Nat} (hd : d < h)
    (hp : p + d = k * h) (hrow : sumN p a = p) (hs : s ≤ k)
    (hsum : sumN p a + sumN p D = h * s) : sumN p D = d := by
  have h1 : s = k := by
    by_cases hlt : s < k
    · exfalso
      have h2 : h * (s + 1) ≤ h * k := Nat.mul_le_mul_left h hlt
      rw [Nat.mul_add, Nat.mul_comm h k] at h2
      omega
    · omega
  subst h1
  rw [Nat.mul_comm h s] at hsum
  omega

/-- Final arithmetic step of the obstruction. -/
theorem threshold_arith {q h d g n E : Nat} (hq : 1 ≤ q) (hlow : q * h + n ≤ q * g + E)
    (hup : E ≤ q * n + q * d) (hn : n ≤ q * d) : h ≤ q * d + g := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hq
  have h1 : r * n ≤ r * ((1 + r) * d) := Nat.mul_le_mul_left r hn
  have h2 : (1 + r) * n = n + r * n := by rw [Nat.add_mul, Nat.one_mul]
  have h3 : (1 + r) * ((1 + r) * d + g) = (1 + r) * d + r * ((1 + r) * d) + (1 + r) * g := by
    rw [Nat.mul_add, Nat.add_mul 1 r ((1 + r) * d), Nat.one_mul]
  have h4 : (1 + r) * h ≤ (1 + r) * ((1 + r) * d + g) := by rw [h3]; omega
  exact Nat.le_of_mul_le_mul_left h4 (by omega)

/-- **Obstruction.**  A feasible matrix with row support at most `k` forces
`h ≤ q * d + gcd h d`. -/
theorem feasible_imp_threshold {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (_hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h)
    (hF : FeasibleMatrix (q * h) p h k) : h ≤ q * d + Nat.gcd h d := by
  obtain ⟨A, hrow, hcol, hcap, hsup⟩ := nat_of_feasible hF
  let D := deficit h A
  let S : Nat → Nat → Nat := fun b j => (decide (0 < A b j)).toNat
  have hAD : ∀ b j, b < q * h → j < p → A b j + D b j = h * S b j :=
    fun b j hb hj => deficit_add (hcap b j hb hj)
  -- rows
  have hDrow : ∀ b, b < q * h → sumN p (D b) = d := by
    intro b hb
    apply deficit_row hdh hpd (hrow b hb) (hsup b hb)
    rw [← sumN_add, sumN_congr (fun j hj => hAD b j hb hj), sumN_mul_left]; rfl
  -- columns
  let c : Nat → Nat := fun j => sumN (q * h) (fun b => S b j)
  have hc : ∀ j, j < p → q * h + sumN (q * h) (fun b => D b j) = h * c j := by
    intro j hj
    have h1 := sumN_add (q * h) (fun b => A b j) (fun b => D b j)
    rw [hcol j hj, sumN_congr (fun b hb => hAD b j hb hj), sumN_mul_left] at h1
    exact h1.symm
  have hcq : ∀ j, j < p → q ≤ c j := by
    intro j hj
    have h1 := hc j hj
    have h2 : h * q ≤ h * c j := by rw [← h1, Nat.mul_comm h q]; exact Nat.le_add_right _ _
    exact Nat.le_of_mul_le_mul_left h2 (by omega)
  let e : Nat → Nat := fun j => c j - q
  have hDcol : ∀ j, j < p → sumN (q * h) (fun b => D b j) = h * e j := by
    intro j hj
    have h1 := hc j hj
    have h2 := hcq j hj
    simp only [e]
    rw [Nat.mul_sub, ← h1, Nat.mul_comm h q]; omega
  have hesum : sumN p e = q * d := by
    have h1 := sumN_swap (q * h) p D
    rw [sumN_congr hDrow, sumN_const, sumN_congr hDcol, sumN_mul_left] at h1
    apply Nat.eq_of_mul_eq_mul_left (show 0 < h by omega)
    rw [← h1, Nat.mul_comm q h, Nat.mul_assoc]
  -- lower bound from components
  have hBc : q * h = q * Nat.gcd h d * (h / Nat.gcd h d) := by
    rw [Nat.mul_assoc, Nat.mul_div_cancel' (Nat.gcd_dvd_left h d)]
  have hlow := deficit_edge_lower D e (show 0 < h by omega) hBc hDrow hDcol
  -- upper bound from column degrees
  have hup : posCount (q * h) p D ≤ q * cntN p (fun j => decide (0 < e j)) + q * d := by
    have h1 := sumN_swap (q * h) p (fun b j => (decide (0 < D b j)).toNat)
    have h2 : posCount (q * h) p D
        = sumN p (fun j => sumN (q * h) (fun b => (decide (0 < D b j)).toNat)) := h1
    have h3 : sumN p (fun j => q * (decide (0 < e j)).toNat + e j)
        = q * cntN p (fun j => decide (0 < e j)) + q * d := by
      rw [sumN_add, sumN_mul_left, hesum]; rfl
    rw [h2, ← h3]
    apply sumN_le
    intro j hj
    by_cases he : 0 < e j
    · have h4 : sumN (q * h) (fun b => (decide (0 < D b j)).toNat) ≤ c j := by
        apply sumN_le
        intro b _
        apply toNat_mono
        intro h5
        exact decide_eq_true (deficit_support (of_decide_eq_true h5))
      have h6 := hcq j hj
      rw [toNat_decide_true he]
      have h7 : e j = c j - q := rfl
      omega
    · have h4 : sumN (q * h) (fun b => D b j) = 0 := by
        rw [hDcol j hj, show e j = 0 by omega, Nat.mul_zero]
      have h5 : sumN (q * h) (fun b => (decide (0 < D b j)).toNat) = 0 :=
        sumN_zero (fun b hb => toNat_decide_false (by
          have := sumN_eq_zero h4 b hb
          omega))
      omega
  have hn : cntN p (fun j => decide (0 < e j)) ≤ q * d := by
    rw [← hesum]
    apply sumN_le
    intro j _
    by_cases he : 0 < e j
    · rw [toNat_decide_true he]; exact he
    · rw [toNat_decide_false he]; exact Nat.zero_le _
  exact threshold_arith (by omega) hlow hup hn

/-- No `32 × 41` matrix with entries at most `16` has row support at most `3`. -/
theorem apple7_41_obstructed : ¬ FeasibleMatrix 32 41 16 3 := by
  intro hF
  have h := feasible_imp_threshold (q := 2) (h := 16) (p := 41) (k := 3) (d := 7)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) hF
  exact absurd h (by decide)

/-- Every balanced `32 × 41` layout with same-field conflict at most `16` has a distinct-field
gather putting at least four lanes on one bank. -/
theorem apple7_41_layout_ge_4 (L : BalancedLayout 32 41) (hH : sameFieldConflictLe L.f 16) :
    ¬ gatherConflictLe L.f 3 := by
  intro hg
  exact apple7_41_obstructed
    ((balancedLayout_iff_feasibleMatrix (by decide) (by decide) (by decide)).mp ⟨L, hH, hg⟩)

/-- The obstruction is not local: a single column can be filled by the entries `9, 9, 14`,
whose deficits add up to one full entry. -/
theorem apple7_41_local_partition_exists :
    9 + 9 + 14 = 32 ∧ (16 - 9) + (16 - 9) + (16 - 14) = 16 ∧ 9 ≤ 16 ∧ 14 ≤ 16 := by
  decide

end K1GatherColumn
