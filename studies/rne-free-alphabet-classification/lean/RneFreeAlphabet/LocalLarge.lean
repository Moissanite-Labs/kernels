import RneFreeAlphabet.LocalState
/-! Local determinism when every letter is at least 3. -/
namespace RneFree

theorem pv_ne {j o d0 d1 d2 x : Nat} (h : j ≠ 0) (k : Pv 1 o d0 d1 d2 x) : Pv j o d0 d1 d2 x := by
  obtain ⟨_,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11⟩ := k
  exact ⟨fun e => absurd e h, fun _ => a2 (by decide), fun _ => a3 (by decide), a4, a5, a6,
    fun _ => a7 (by decide), fun _ => a8 (by decide), fun _ => a9 (by decide), fun _ => a10 (by decide), a11⟩

theorem orb_per (q : Mode) (m k : Nat) : orb q (4 * m + k) = orb q k := by
  cases q <;> simp only [orb] <;> omega
theorem adv_per (q : Mode) (m k : Nat) : adv q (4 * m + k) = adv q k := by
  unfold adv; rw [show (4 * m + k) % 4 = k % 4 by omega]

/-- the last digits of a segment of length a ≥ 3 depend only on a mod 4 -/
theorem split3 (a : Nat) (h : 3 ≤ a) : ∃ m r, a = 4 * m + r ∧ (r = 3 ∨ r = 4 ∨ r = 5 ∨ r = 6) := by
  refine ⟨(a - 3) / 4, a - 4 * ((a - 3) / 4), by omega, ?_⟩
  rcases m4 (a - 3) with x|x|x|x <;> first
    | exact Or.inl (by omega) | exact Or.inr (Or.inl (by omega))
    | exact Or.inr (Or.inr (Or.inl (by omega))) | exact Or.inr (Or.inr (Or.inr (by omega)))

theorem cut_at (q : Mode) (a j : Nat) (h : 3 ≤ a) (hj : j ≠ 0) :
    Pv j (orb (adv q a) 0) (dig (orb q (a-1))) (dig (orb q (a-2))) (dig (orb q (a-3))) (orb q (a-1)) ∧
    Pv j (orb (adv q a) 1) (dig (orb (adv q a) 0)) (dig (orb q (a-1))) (dig (orb q (a-2))) (orb (adv q a) 0) := by
  obtain ⟨m, r, e, hr⟩ := split3 a h
  have e1 : a - 1 = 4 * m + (r - 1) := by omega
  have e2 : a - 2 = 4 * m + (r - 2) := by omega
  have e3 : a - 3 = 4 * m + (r - 3) := by omega
  rw [e1, e2, e3, e]
  simp only [orb_per, adv_per]
  refine ⟨pv_ne hj ?_, pv_ne hj ?_⟩ <;> rcases hr with x|x|x|x <;> subst x <;> cases q <;>
    (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> decide)

theorem loc3 (w : List Nat) (h : ∀ a, a ∈ w → 3 ≤ a) : Loc (rst .flat w.reverse) := by
  induction w with
  | nil =>
    intro j
    simp only [List.reverse_nil, rst, orb]
    have d0 := dig_cases (j % 4)
    have d1 := dig_cases ((j-1) % 4)
    have d2 := dig_cases ((j-2) % 4)
    (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)
  | cons a w ih =>
    have IH := ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
    have a3 := h a List.mem_cons_self
    obtain ⟨V1, V2, V3⟩ := snoc_vals w a
    intro j
    by_cases c1 : j + 1 < tot w + a
    · rw [V1 _ c1, V1 _ (by omega), V1 _ (by omega), V1 _ (by omega)]; exact IH j
    · have L : ∀ i, tot w ≤ i → i < tot w + a →
          rst .flat (a :: w).reverse i = orb (ex .flat w.reverse) (i - tot w) := by
        intro i h1 h2; rw [V1 i h2, V3 i h1]
      rw [V2 (j+1) (by omega)]
      by_cases c2 : j < tot w + a
      · rw [L j (by omega) c2, L (j-1) (by omega) (by omega), L (j-2) (by omega) (by omega)]
        have C := (cut_at (ex .flat w.reverse) a j a3 (by omega)).1
        rw [show j + 1 - (tot w + a) = 0 by omega, show j - tot w = a - 1 by omega,
          show j - 1 - tot w = a - 2 by omega, show j - 2 - tot w = a - 3 by omega]
        exact C
      · rw [V2 j (by omega)]
        by_cases c3 : j - 1 < tot w + a
        · rw [L (j-1) (by omega) c3, L (j-2) (by omega) (by omega)]
          have C := (cut_at (ex .flat w.reverse) a j a3 (by omega)).2
          rw [show j + 1 - (tot w + a) = 1 by omega, show j - (tot w + a) = 0 by omega,
            show j - 1 - tot w = a - 1 by omega, show j - 2 - tot w = a - 2 by omega]
          exact C
        · rw [V2 (j-1) (by omega)]
          have d0 := dig_cases (orb (adv (ex .flat w.reverse) a) (j - (tot w + a)))
          have d1 := dig_cases (orb (adv (ex .flat w.reverse) a) (j - 1 - (tot w + a)))
          have d2 := dig_cases (rst .flat (a :: w).reverse (j-2))
          by_cases c4 : j - 2 < tot w + a
          · revert d0 d1 d2
            generalize rst .flat (a :: w).reverse (j-2) = o2
            cases adv (ex .flat w.reverse) a <;>
              simp only [orb] <;> intro d0 d1 d2 <;> (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)
          · rw [V2 (j-2) (by omega)] at d2 ⊢
            revert d0 d1 d2
            cases adv (ex .flat w.reverse) a <;>
              simp only [orb] <;> intro d0 d1 d2 <;> (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)
end RneFree
