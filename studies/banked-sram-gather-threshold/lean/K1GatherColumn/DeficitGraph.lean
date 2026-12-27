import K1GatherColumn.Basic

/-
K1 / DeficitGraph: the forest edge bound for finite graphs (through an explicit merging
labelling), component divisibility, and the resulting edge lower bound for deficit matrices.
-/

namespace K1GatherColumn

/-! ## Forest edge bound -/

/-- Label `l` is used by some vertex below `N`. -/
def labelHit (N : Nat) (lab : Nat → Nat) (l : Nat) : Bool :=
  decide (0 < cntN N (fun v => decide (lab v = l)))

/-- Number of labels below `N` that are used. -/
def classCount (N : Nat) (lab : Nat → Nat) : Nat := cntN N (labelHit N lab)

theorem labelHit_of {N : Nat} {lab : Nat → Nat} {l v : Nat} (hv : v < N) (h : lab v = l) :
    labelHit N lab l = true :=
  decide_eq_true (cntN_pos_of hv (decide_eq_true h))

theorem labelHit_elim {N : Nat} {lab : Nat → Nat} {l : Nat} (h : labelHit N lab l = true) :
    ∃ v, v < N ∧ lab v = l := by
  obtain ⟨v, hv, e⟩ := cntN_pos (of_decide_eq_true h)
  exact ⟨v, hv, of_decide_eq_true e⟩

/-- Every finite graph on `N` vertices has a labelling that is constant along edges and uses at
least `N - |edges|` labels.  Each edge merges at most two classes. -/
theorem forest_bound (N : Nat) (es : List (Nat × Nat))
    (hes : ∀ e, e ∈ es → e.1 < N ∧ e.2 < N) :
    ∃ lab : Nat → Nat, (∀ v, v < N → lab v < N) ∧ (∀ e, e ∈ es → lab e.1 = lab e.2) ∧
      N ≤ classCount N lab + es.length := by
  induction es with
  | nil =>
    refine ⟨fun v => v, fun _ hv => hv, ?_, ?_⟩
    · intro e he; exact absurd he List.not_mem_nil
    · have h : sumN N (fun _ => 1) ≤ classCount N (fun v => v) := by
        apply sumN_le
        intro i hi
        rw [labelHit_of (lab := fun v => v) hi rfl]; exact Nat.le_refl _
      rw [sumN_const] at h
      omega
  | cons e es ih =>
    obtain ⟨lab, h1, h2, h3⟩ := ih (fun e' he' => hes e' (List.mem_cons_of_mem _ he'))
    have hx := hes e List.mem_cons_self
    let lab' : Nat → Nat := fun v => if lab v = lab e.1 then lab e.2 else lab v
    have hin : ∀ v, lab v = lab e.1 → lab' v = lab e.2 := fun v h => ite_eq_left h
    have hout : ∀ v, lab v ≠ lab e.1 → lab' v = lab v := fun v h => ite_eq_right h
    refine ⟨lab', ?_, ?_, ?_⟩
    · intro v hv
      by_cases h : lab v = lab e.1
      · rw [hin v h]; exact h1 _ hx.2
      · rw [hout v h]; exact h1 _ hv
    · intro e' he'
      rcases List.mem_cons.mp he' with h | h
      · subst h
        rw [hin _ rfl]
        by_cases hh : lab e'.2 = lab e'.1
        · rw [hin _ hh]
        · rw [hout _ hh]
      · have hh := h2 e' h
        by_cases h4 : lab e'.1 = lab e.1
        · rw [hin _ h4, hin _ (hh.symm.trans h4)]
        · rw [hout _ h4, hout _ (fun h5 => h4 (hh.trans h5)), hh]
    · have hstep : classCount N lab ≤
          sumN N (fun l => (labelHit N lab' l).toNat + (decide (l = lab e.1)).toNat) := by
        apply sumN_le
        intro l _
        by_cases hl : l = lab e.1
        · have := toNat_le_one (labelHit N lab l)
          rw [toNat_decide_true hl]; omega
        · have : (labelHit N lab l).toNat ≤ (labelHit N lab' l).toNat := by
            apply toNat_mono
            intro h
            obtain ⟨v, hv, hvl⟩ := labelHit_elim h
            apply labelHit_of hv
            rw [hout v (fun h' => hl (hvl.symm.trans h'))]; exact hvl
          omega
      rw [sumN_add] at hstep
      have h5 : sumN N (fun l => (decide (l = lab e.1)).toNat) = 1 := cntN_eq (h1 _ hx.1)
      have h6 : classCount N lab' = sumN N (fun l => (labelHit N lab' l).toNat) := rfl
      rw [List.length_cons]
      omega

/-! ## The bipartite graph of a nonnegative matrix -/

/-- Edges `(b, B + j)` for the positive entries of `D`. -/
def matrixEdges (B p : Nat) (D : Nat → Nat → Nat) : List (Nat × Nat) :=
  (List.range B).flatMap
    (fun b => ((List.range p).filter (fun j => decide (0 < D b j))).map (fun j => (b, B + j)))

/-- Number of positive entries of `D`. -/
def posCount (B p : Nat) (D : Nat → Nat → Nat) : Nat :=
  sumN B (fun b => cntN p (fun j => decide (0 < D b j)))

theorem sum_map_range (n : Nat) (f : Nat → Nat) : ((List.range n).map f).sum = sumN n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append_nat, ih, sumN_succ]
    simp

theorem matrixEdges_length (B p : Nat) (D : Nat → Nat → Nat) :
    (matrixEdges B p D).length = posCount B p D := by
  unfold matrixEdges posCount
  rw [List.length_flatMap, ← sum_map_range]
  apply congrArg List.sum
  apply congrArg (fun g => (List.range B).map g)
  funext b
  rw [List.length_map, ← List.countP_eq_length_filter, countP_range]

theorem mem_matrixEdges {B p : Nat} {D : Nat → Nat → Nat} {e : Nat × Nat} :
    e ∈ matrixEdges B p D ↔ ∃ b j, b < B ∧ j < p ∧ 0 < D b j ∧ e = (b, B + j) := by
  unfold matrixEdges
  rw [List.mem_flatMap]
  constructor
  · rintro ⟨b, hb, he⟩
    obtain ⟨j, hj, e1⟩ := List.mem_map.mp he
    have hj' := List.mem_filter.mp hj
    exact ⟨b, j, List.mem_range.mp hb, List.mem_range.mp hj'.1, of_decide_eq_true hj'.2, e1.symm⟩
  · rintro ⟨b, j, hb, hj, hD, e1⟩
    exact ⟨b, List.mem_range.mpr hb, List.mem_map.mpr
      ⟨j, List.mem_filter.mpr ⟨List.mem_range.mpr hj, decide_eq_true hD⟩, e1.symm⟩⟩

/-! ## Component divisibility -/

/-- If `u * d = h * w` then `h / gcd h d` divides `u`. -/
theorem quotient_dvd {u d h w : Nat} (hh : 0 < h) (e : u * d = h * w) :
    h / Nat.gcd h d ∣ u := by
  have hg : 0 < Nat.gcd h d := Nat.gcd_pos_of_pos_left d hh
  have hc := Nat.coprime_div_gcd_div_gcd (m := h) (n := d) hg
  apply Nat.Coprime.dvd_of_dvd_mul_right hc
  refine ⟨w, ?_⟩
  apply Nat.eq_of_mul_eq_mul_left hg
  have e1 : Nat.gcd h d * (h / Nat.gcd h d) = h := Nat.mul_div_cancel' (Nat.gcd_dvd_left h d)
  have e2 : Nat.gcd h d * (d / Nat.gcd h d) = d := Nat.mul_div_cancel' (Nat.gcd_dvd_right h d)
  calc Nat.gcd h d * (u * (d / Nat.gcd h d))
      = u * (Nat.gcd h d * (d / Nat.gcd h d)) := Nat.mul_left_comm _ _ _
    _ = h * w := by rw [e2, e]
    _ = Nat.gcd h d * (h / Nat.gcd h d) * w := by rw [e1]
    _ = Nat.gcd h d * (h / Nat.gcd h d * w) := Nat.mul_assoc _ _ _

/-- Weight balance on one class: `u * d = h * w`, where `u` counts the banks in the class and `w`
adds up the field weights in the class. -/
theorem class_balance {B p h d : Nat} (D : Nat → Nat → Nat) (e : Nat → Nat) (lab : Nat → Nat)
    (hrow : ∀ b, b < B → sumN p (D b) = d)
    (hcol : ∀ j, j < p → sumN B (fun b => D b j) = h * e j)
    (hedge : ∀ b j, b < B → j < p → 0 < D b j → lab b = lab (B + j)) (l : Nat) :
    cntN B (fun b => decide (lab b = l)) * d =
      h * sumN p (fun j => (decide (lab (B + j) = l)).toNat * e j) := by
  have h1 : cntN B (fun b => decide (lab b = l)) * d
      = sumN B (fun b => sumN p (fun j => (decide (lab b = l)).toNat * D b j)) := by
    unfold cntN
    rw [← sumN_mul_right]
    apply sumN_congr
    intro b hb
    rw [sumN_mul_left, hrow b hb]
  have h2 : ∀ j, j < p → sumN B (fun b => (decide (lab b = l)).toNat * D b j)
      = h * ((decide (lab (B + j) = l)).toNat * e j) := by
    intro j hj
    have h3 : sumN B (fun b => (decide (lab b = l)).toNat * D b j)
        = sumN B (fun b => (decide (lab (B + j) = l)).toNat * D b j) := by
      apply sumN_congr
      intro b hb
      by_cases hD : 0 < D b j
      · rw [hedge b j hb hj hD]
      · have : D b j = 0 := by omega
        rw [this, Nat.mul_zero, Nat.mul_zero]
    rw [h3, sumN_mul_left, hcol j hj, Nat.mul_left_comm]
  rw [h1, sumN_swap, sumN_congr h2, sumN_mul_left]

/-- **Edge lower bound.**  Let `D` be a nonnegative matrix with row sums `d > 0` and column sums
`h * e j`, on `B = c * (h / gcd h d)` rows.  Every connected component holds a multiple of
`h / gcd h d` rows, so there are at most `c` components among rows and active columns, and `D` has
at least `B + #active - c` positive entries. -/
theorem deficit_edge_lower {B p h d c : Nat} (D : Nat → Nat → Nat) (e : Nat → Nat)
    (hh : 0 < h) (hB : B = c * (h / Nat.gcd h d))
    (hrow : ∀ b, b < B → sumN p (D b) = d)
    (hcol : ∀ j, j < p → sumN B (fun b => D b j) = h * e j) :
    B + cntN p (fun j => decide (0 < e j)) ≤ c + posCount B p D := by
  have hes : ∀ x, x ∈ matrixEdges B p D → x.1 < B + p ∧ x.2 < B + p := by
    intro x hx
    obtain ⟨b, j, hb, hj, _, rfl⟩ := mem_matrixEdges.mp hx
    exact ⟨Nat.lt_of_lt_of_le hb (Nat.le_add_right B p), Nat.add_lt_add_left hj B⟩
  obtain ⟨lab, hlt, hlab, hcount⟩ := forest_bound (B + p) (matrixEdges B p D) hes
  rw [matrixEdges_length] at hcount
  have hbal := class_balance D e lab hrow hcol
    (fun b j hb hj hD => hlab (b, B + j) (mem_matrixEdges.mpr ⟨b, j, hb, hj, hD, rfl⟩))
  have ht : 0 < h / Nat.gcd h d :=
    Nat.div_pos (Nat.le_of_dvd hh (Nat.gcd_dvd_left h d)) (Nat.gcd_pos_of_pos_left d hh)
  have hdvd : ∀ l, 0 < cntN B (fun b => decide (lab b = l)) →
      h / Nat.gcd h d ≤ cntN B (fun b => decide (lab b = l)) :=
    fun l hl => Nat.le_of_dvd hl (quotient_dvd hh (hbal l))
  obtain ⟨t, hte⟩ : ∃ t, t = h / Nat.gcd h d := ⟨_, rfl⟩
  rw [← hte] at hB ht
  simp only [← hte] at hdvd
  -- charge each used label to `t` of its rows, or to an inactive column carrying it
  have hcharge : ∀ l, l < B + p → (labelHit (B + p) lab l).toNat * t ≤
      cntN B (fun b => decide (lab b = l)) +
        t * cntN p (fun j => decide (l = lab (B + j)) && decide (e j = 0)) := by
    intro l _
    by_cases hu : 0 < cntN B (fun b => decide (lab b = l))
    · have h1 := hdvd l hu
      have h2 : (labelHit (B + p) lab l).toNat * t ≤ 1 * t :=
        Nat.mul_le_mul_right t (toNat_le_one _)
      omega
    · cases hhit : labelHit (B + p) lab l with
      | false => simp
      | true =>
        obtain ⟨v, hv, hvl⟩ := labelHit_elim hhit
        have hvB : ¬ v < B := fun h' =>
          hu (cntN_pos_of (P := fun b => decide (lab b = l)) h' (decide_eq_true hvl))
        obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hvB)
        have hj : j < p := by omega
        have h0 : cntN B (fun b => decide (lab b = l)) = 0 := by omega
        have h1 := hbal l
        rw [h0, Nat.zero_mul] at h1
        have h2 : sumN p (fun j => (decide (lab (B + j) = l)).toNat * e j) = 0 := by
          rcases Nat.mul_eq_zero.mp h1.symm with h' | h'
          · omega
          · exact h'
        have h3 := sumN_eq_zero h2 j hj
        rw [toNat_decide_true hvl, Nat.one_mul] at h3
        have h4 : 0 < cntN p (fun j => decide (l = lab (B + j)) && decide (e j = 0)) :=
          cntN_pos_of hj (by rw [h3, hvl]; simp)
        have h5 : t * 1 ≤ t * cntN p (fun j => decide (l = lab (B + j)) && decide (e j = 0)) :=
          Nat.mul_le_mul_left t h4
        have h6 : true.toNat = 1 := rfl
        rw [h6]; omega
  have hsum := sumN_le hcharge
  rw [sumN_mul_right, sumN_add, sumN_mul_left] at hsum
  have hrows : sumN (B + p) (fun l => cntN B (fun b => decide (lab b = l))) = B := by
    have h1 := sumN_swap (B + p) B (fun l b => (decide (lab b = l)).toNat)
    refine h1.trans ?_
    have h2 : ∀ b, b < B → sumN (B + p) (fun l => (decide (lab b = l)).toNat) = 1 := by
      intro b hb
      rw [← cntN_eq (hlt b (by omega))]
      exact cntN_congr (fun l _ => decide_eq_decide.mpr ⟨Eq.symm, Eq.symm⟩)
    rw [sumN_congr h2, sumN_const]; omega
  have hcols : sumN (B + p)
      (fun l => cntN p (fun j => decide (l = lab (B + j)) && decide (e j = 0)))
      = cntN p (fun j => decide (e j = 0)) := by
    have h1 := sumN_swap (B + p) p
      (fun l j => (decide (l = lab (B + j)) && decide (e j = 0)).toNat)
    refine h1.trans ?_
    apply sumN_congr
    intro j hj
    by_cases he : e j = 0
    · rw [toNat_decide_true he, ← cntN_eq (hlt (B + j) (by omega))]
      exact cntN_congr (fun l _ => by rw [decide_eq_true he, Bool.and_true])
    · rw [toNat_decide_false he]
      exact sumN_zero (fun l _ => by rw [decide_eq_false he, Bool.and_false]; rfl)
  rw [hrows, hcols] at hsum
  have hsplit := cntN_split_not p (fun j => decide (0 < e j))
  have hneg : cntN p (fun j => !decide (0 < e j)) = cntN p (fun j => decide (e j = 0)) := by
    apply cntN_congr
    intro j _
    by_cases he : e j = 0
    · rw [decide_eq_true he, decide_eq_false (by omega)]; rfl
    · rw [decide_eq_false he, decide_eq_true (by omega)]; rfl
  rw [hneg] at hsplit
  have hfin : classCount (B + p) lab ≤ c + cntN p (fun j => decide (e j = 0)) := by
    have h1 : classCount (B + p) lab * t ≤
        c * t + t * cntN p (fun j => decide (e j = 0)) := by rw [← hB]; exact hsum
    rw [Nat.mul_comm t, ← Nat.add_mul] at h1
    exact Nat.le_of_mul_le_mul_right h1 ht
  omega

end K1GatherColumn
