import RneFreeAlphabet.LocalState
/-! The two exceptional free pairs {1,e} and {2,u}: decoded from digits, since their
boundaries need not be locally visible. -/
namespace RneFree

def DEq (p : Mode) (u v : List Nat) : Prop := tot u = tot v ∧ ∀ j, j < tot u → dig (rst p u j) = dig (rst p v j)

theorem dig0 (p : Mode) (u : List Nat) (h : ∀ a, a ∈ u → 0 < a) : dig (rst p u 0) = 0 := by
  cases u with
  | nil => cases p <;> rfl
  | cons a u => rw [rst_cons_lt _ _ _ _ (h a List.mem_cons_self)]; cases p <;> rfl

theorem deq_tail {p : Mode} {a : Nat} {u v : List Nat} (h : DEq p (a::u) (a::v)) : DEq (adv p a) u v := by
  obtain ⟨T, D⟩ := h
  simp only [tot] at T D
  refine ⟨by omega, fun j hj => ?_⟩
  have := D (a + j) (by omega)
  rwa [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), Nat.add_sub_cancel_left] at this

/-- two-letter decoding from a head-clash lemma -/
theorem two (s b : Nat) (s0 : 0 < s) (b0 : 0 < b)
    (X : ∀ p u v, In (fun x => x = s ∨ x = b) u → In (fun x => x = s ∨ x = b) v →
      DEq p (s::u) (b::v) → False) (u v : List Nat) (p : Mode)
    (iu : In (fun x => x = s ∨ x = b) u) (iv : In (fun x => x = s ∨ x = b) v) (h : DEq p u v) : u = v := by
  induction u generalizing v p with
  | nil =>
    cases v with
    | nil => rfl
    | cons c v =>
      have := iv c List.mem_cons_self; have := h.1; simp only [tot] at this; omega
  | cons a u ih =>
    cases v with
    | nil => have := iu a List.mem_cons_self; have := h.1; simp only [tot] at this; omega
    | cons c v =>
      have iu' : In (fun x => x = s ∨ x = b) u := fun x hx => iu x (List.mem_cons_of_mem _ hx)
      have iv' : In (fun x => x = s ∨ x = b) v := fun x hx => iv x (List.mem_cons_of_mem _ hx)
      have e : a = c := by
        rcases iu a List.mem_cons_self with ha|ha <;> rcases iv c List.mem_cons_self with hc|hc
        · omega
        · subst ha; subst hc; exact (X p u v iu' iv' h).elim
        · subst ha; subst hc
          exact (X p v u iv' iu' ⟨h.1.symm, fun j hj => (h.2 j (by rw [h.1]; exact hj)).symm⟩).elim
        · omega
      subst e
      rw [ih v _ iu' iv' (deq_tail h)]

theorem clash1 (e : Nat) (e2 : e % 4 = 2) (e6 : 6 ≤ e) (p : Mode) (u v : List Nat)
    (iu : In (fun x => x = 1 ∨ x = e) u) (iv : In (fun x => x = 1 ∨ x = e) v)
    (h : DEq p (1::u) (e::v)) : False := by
  obtain ⟨T, D⟩ := h
  simp only [tot] at T D
  have pu : ∀ x, x ∈ u → 0 < x := fun x hx => by rcases iu x hx with h|h <;> omega
  have pv : ∀ x, x ∈ v → 0 < x := fun x hx => by rcases iv x hx with h|h <;> omega
  have d1 := D 1 (by omega)
  have d2 := D 2 (by omega)
  rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_lt _ _ _ _ (by omega)] at d1 d2
  rw [show (1:Nat) - 1 = 0 from rfl, dig0 _ _ pu] at d1
  cases p with
  | flat => exact absurd d1 (by decide)
  | up => exact absurd d1 (by decide)
  | down =>
    cases u with
    | nil => simp only [tot] at T; omega
    | cons c u =>
      have pu' : ∀ x, x ∈ u → 0 < x := fun x hx => pu x (List.mem_cons_of_mem _ hx)
      rcases iu c List.mem_cons_self with hc|hc
      · subst hc
        rw [rst_cons_ge _ _ _ _ (by omega), show (2:Nat) - 1 - 1 = 0 from rfl, dig0 _ _ pu'] at d2
        exact absurd d2 (by decide)
      · subst hc
        simp only [tot] at T D
        have d := D c (by omega)
        rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_lt _ _ _ _ (by omega),
            rst_cons_ge _ _ _ _ (Nat.le_refl _), Nat.sub_self, dig0 _ _ pv,
            show adv Mode.down 1 = .up from rfl] at d
        have k := dig_cases (orb .up (c - 1))
        simp only [orb] at k d; omega

/-- from phase `up` at offset s ≡ 0, words over {2,b} cannot print 0 at offset b ≡ 1 -/
theorem run2 (b : Nat) (b1 : b % 4 = 1) (b5 : 5 ≤ b) : ∀ (n : Nat) (t : List Nat) (s : Nat), t.length ≤ n →
    In (fun x => x = 2 ∨ x = b) t → s % 4 = 0 → s < b → b < s + tot t → (s = 0 → ∃ t', t = 2 :: t') →
    (∀ j, s + j < b → dig (rst .up t j) = dig (orb .up (s + j))) → dig (rst .up t (b - s)) = 0 → False := by
  intro n
  induction n with
  | zero =>
    intro t s hn it s4 sb len hd D Z
    cases t with
    | nil => simp only [tot] at len; omega
    | cons c t => simp at hn
  | succ n ih =>
    intro t s hn it s4 sb len hd D Z
    cases t with
    | nil => simp only [tot] at len; omega
    | cons c t =>
      have big : s ≠ 0 ∨ c = 2 := by
        by_cases h : s = 0
        · obtain ⟨t', h⟩ := hd h; injection h with h _; exact Or.inr h
        · exact Or.inl h
      clear hd
      rcases it c List.mem_cons_self with hc|hc
      · subst hc
        by_cases near : b = s + 1
        · rw [show b - s = 1 by omega, rst_cons_lt _ _ _ _ (by omega)] at Z
          exact absurd Z (by decide)
        · cases t with
          | nil => simp only [tot] at len; omega
          | cons c t =>
            have it' : In (fun x => x = 2 ∨ x = b) t :=
              fun x hx => it x (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hx))
            rcases it c (List.mem_cons_of_mem _ List.mem_cons_self) with hc|hc
            · subst hc
              have a1 : adv (adv Mode.up 2) 2 = .up := rfl
              refine ih t (s + 4) (by simp only [List.length_cons] at hn; omega) it' (by omega) (by omega)
                (by simp only [tot] at len; omega) (fun h => by exfalso; omega) ?_ ?_
              · intro j hj
                have := D (j + 4) (by omega)
                rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), a1,
                    show j + 4 - 2 - 2 = j by omega] at this
                rw [this]; congr 2; omega
              · rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), a1] at Z
                rwa [show b - (s + 4) = b - s - 2 - 2 by omega]
            · subst hc
              have := D 4 (by omega)
              rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_lt _ _ _ _ (by omega)] at this
              have k := dig_cases (orb .up (s + 4))
              have k' : dig (orb (adv Mode.up 2) (4 - 2)) = 2 := rfl
              rw [k'] at this
              simp only [orb] at k this; omega
      · subst hc
        rw [rst_cons_lt _ _ _ _ (by omega)] at Z
        have k := dig_cases (orb .up (c - s))
        simp only [orb] at k Z; omega

theorem clash2 (b : Nat) (b1 : b % 4 = 1) (b5 : 5 ≤ b) (p : Mode) (u v : List Nat)
    (iu : In (fun x => x = 2 ∨ x = b) u) (iv : In (fun x => x = 2 ∨ x = b) v)
    (h : DEq p (2::u) (b::v)) : False := by
  obtain ⟨T, D⟩ := h
  simp only [tot] at T D
  have pu : ∀ x, x ∈ u → 0 < x := fun x hx => by rcases iu x hx with h|h <;> omega
  have pv : ∀ x, x ∈ v → 0 < x := fun x hx => by rcases iv x hx with h|h <;> omega
  have d2 := D 2 (by omega)
  rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_lt _ _ _ _ (by omega), Nat.sub_self, dig0 _ _ pu] at d2
  cases p with
  | flat => exact absurd d2 (by decide)
  | down => exact absurd d2 (by decide)
  | up =>
    cases v with
    | nil =>
      -- 2 + tot u = b is odd, so u contains b, too long
      have odd : ∀ w, In (fun x => x = 2 ∨ x = b) w → b ≤ tot w ∨ tot w % 2 = 0 := by
        intro w; induction w with
        | nil => intro _; right; rfl
        | cons c w ih =>
          intro i
          have := ih (fun x hx => i x (List.mem_cons_of_mem _ hx))
          have := i c List.mem_cons_self
          simp only [tot]; omega
      have := odd u iu
      simp only [tot] at T; omega
    | cons c v =>
      have cp := pv c List.mem_cons_self
      simp only [tot] at T D
      refine run2 b b1 b5 _ (2::u) 0 (Nat.le_refl _) (in_cons (Or.inl rfl) iu) rfl (by omega)
        (by simp only [tot]; omega) (fun _ => ⟨u, rfl⟩) ?_ ?_
      · intro j hj
        rw [D j (by omega), rst_cons_lt _ _ _ _ (by omega), Nat.zero_add]
      · rw [Nat.sub_zero, D b (by omega), rst_cons_ge _ _ _ _ (Nat.le_refl _), Nat.sub_self]
        exact dig0 _ _ pv
end RneFree
