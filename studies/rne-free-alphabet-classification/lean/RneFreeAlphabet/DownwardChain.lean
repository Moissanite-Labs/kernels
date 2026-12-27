import RneFreeAlphabet.Downward
/-! Decoder B: the letter 3 and one letter u ≡ 1 mod 4; every other letter is ≡ 3 mod 4 and
these are distinct mod u+3. The pair u,3 prints nothing, so the decoder walks over copies of it. -/
namespace RneFree.Neg

theorem block (u : Nat) (w : List Nat) (x : Int) (hu : u % 4 = 1) (hx : x % 4 = 0) :
    cor (u :: 3 :: w) x = cor w (x - u - 3) := by
  by_cases l : x ≤ u
  · rw [cor_le _ _ _ l, cor_low _ _ (by omega)]
  · rw [cor_up _ _ _ (by omega) (by omega), cor_dn _ _ _ (by omega) (by omega)]
    have e : x - u + 1 - ((3:Nat):Int) - 1 = x - u - 3 := by omega
    rw [e]; omega

theorem cor4_ge (u : Nat) (w : List Nat) (hu : u % 4 = 1) (h : ∀ a, a ∈ w → a = u ∨ a % 4 = 3) : -1 ≤ cor w 4 := by
  induction w with
  | nil => decide
  | cons a w ih =>
    have i := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    have k := h a List.mem_cons_self
    by_cases a1 : a = 1
    · rw [cor_three _ _ _ (by omega)]; omega
    · by_cases a3 : a = 3
      · rw [cor_one _ _ _ (by omega)]; exact Int.le_refl _
      · rw [cor_le _ _ _ (by omega)]; decide

/-- after u the only way to hide the step is an immediate 3 -/
theorem next3 (u : Nat) (w : List Nat) (hu : u % 4 = 1) (h : ∀ a, a ∈ w → a = u ∨ a % 4 = 3)
    (c : 1 + cor w 4 ≤ 0) : ∃ t, w = 3 :: t := by
  cases w with
  | nil => exact absurd c (by decide)
  | cons a w =>
    have k := h a List.mem_cons_self
    by_cases a3 : a = 3
    · exact ⟨w, by rw [a3]⟩
    · exfalso
      by_cases a1 : a = 1
      · have i := cor4_ge u w hu fun x hx => h x (List.mem_cons_of_mem _ hx)
        rw [cor_three _ _ _ (by omega)] at c; omega
      · rw [cor_le _ _ _ (by omega)] at c; omega

theorem chain (A : Nat → Prop) (u b : Nat) (v : List Nat) (hu : u % 4 = 1) (hb : b % 4 = 3) (ab : A b)
    (cl : ∀ a, A a → a = u ∨ a % 4 = 3)
    (inc : ∀ a c, A a → A c → a % 4 = 3 → c % 4 = 3 → a < c → (c - a) % (u + 3) ≠ 0)
    (n : Nat) : ∀ (k : Nat) (w : List Nat), w.length ≤ n → In A w → (k = 0 → w.head? ≠ some b) →
      (∀ x : Int, 0 ≤ x → x % 4 = 0 → cor w (x - (k * (u + 3) : Nat)) = cor (b :: v) x) → False := by
  induction n with
  | zero =>
    intro k w l _ _ h
    cases w with
    | cons a w => rw [List.length_cons] at l; omega
    | nil =>
      have t := h (b + 1) (by omega) (by omega)
      rw [cor_one _ _ _ rfl] at t
      exact absurd t (by unfold cor; simp only [nrun, tot]; omega)
  | succ n ih =>
    intro k w l iw hd h
    have P4 : (k * (u + 3)) % 4 = 0 := by rw [Nat.mul_mod, show (u + 3) % 4 = 0 by omega]; rfl
    cases w with
    | nil =>
      have t := h (b + 1) (by omega) (by omega)
      rw [cor_one _ _ _ rfl] at t
      exact absurd t (by unfold cor; simp only [nrun, tot]; omega)
    | cons c w =>
      have ac := iw c List.mem_cons_self
      by_cases lt : b < k * (u + 3) + c
      · have t := h (b + 1) (by omega) (by omega)
        rw [cor_one _ _ _ rfl, cor_le _ _ _ (by omega)] at t
        omega
      by_cases c3 : c % 4 = 3
      · by_cases eq : b = k * (u + 3) + c
        · by_cases k0 : k = 0
          · subst k0
            exact hd rfl (by rw [List.head?_cons, eq, Nat.zero_mul, Nat.zero_add])
          · have pk : 0 < k * (u + 3) := Nat.mul_pos (by omega) (by omega)
            apply inc c b ac ab c3 hb (by omega)
            rw [show b - c = k * (u + 3) by omega]; exact Nat.mul_mod_left _ _
        · have t := h ((k * (u + 3) + c : Nat) + 1) (by omega) (by omega)
          rw [cor_one _ _ _ (by omega), cor_le _ _ _ (by omega)] at t
          omega
      · have cu : c = u := (cl c ac).elim id fun h => (c3 h).elim
        subst cu
        have t := h ((k * (c + 3) + c : Nat) + 3) (by omega) (by omega)
        rw [cor_three _ _ _ (by omega)] at t
        have s : cor (b :: v) ((k * (c + 3) + c : Nat) + 3) ≤ 0 := by
          by_cases g : k * (c + 3) + c + 3 ≤ b
          · rw [cor_le _ _ _ (by omega)]; exact Int.le_refl 0
          · rw [cor_one _ _ _ (by omega)]; decide
        obtain ⟨r, e⟩ := next3 c w hu (fun a h => cl a (iw a (List.mem_cons_of_mem _ h))) (by omega)
        subst e
        rw [List.length_cons, List.length_cons] at l
        refine ih (k + 1) r (by omega)
          (fun a h => iw a (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ h))) (fun h => by omega) ?_
        intro x hx x4
        rw [← h x hx x4, block _ _ _ hu (by omega), Nat.succ_mul]
        congr 1; omega

theorem decB (A : Nat → Prop) (u : Nat) (hu : u % 4 = 1) (cl : ∀ a, A a → a = u ∨ a % 4 = 3)
    (inc : ∀ a c, A a → A c → a % 4 = 3 → c % 4 = 3 → a < c → (c - a) % (u + 3) ≠ 0)
    (w : List Nat) : ∀ v, In A w → In A v → tot w = tot v → Ph 0 w v → w = v := by
  have odd : ∀ a, A a → a % 2 = 1 := fun a h => by have := cl a h; omega
  have start : ∀ (b : Nat) (w v : List Nat), In A w → In A (b :: v) → b % 4 = 3 → w.head? ≠ some b →
      Ph 0 w (b :: v) → False := by
    intro b w v iw iv hb hd h
    refine chain A u b v hu hb (iv b List.mem_cons_self) cl inc w.length 0 w (Nat.le_refl _) iw (fun _ => hd) ?_
    intro x hx x4
    rw [← h x hx x4, Nat.zero_mul]; congr 1; omega
  induction w with
  | nil =>
    intro v _ iv t _
    cases v with
    | nil => rfl
    | cons b v => have := odd b (iv b List.mem_cons_self); simp only [tot] at t; omega
  | cons a w ih =>
    intro v iw iv t h
    cases v with
    | nil => have := odd a (iw a List.mem_cons_self); simp only [tot] at t; omega
    | cons b v =>
      by_cases ab : a = b
      · subst ab
        simp only [tot] at t
        rw [ih v (fun x h => iw x (List.mem_cons_of_mem _ h)) (fun x h => iv x (List.mem_cons_of_mem _ h))
          (by omega) (ph_tail (Or.inl rfl) (odd a (iw a List.mem_cons_self)) h)]
      · exfalso
        by_cases b3 : b % 4 = 3
        · exact start b (a :: w) v iw iv b3 (fun e => ab (Option.some.inj e)) h
        · have bu : b = u := (cl b (iv b List.mem_cons_self)).elim id fun h => (b3 h).elim
          have a3 : a % 4 = 3 := (cl a (iw a List.mem_cons_self)).elim (fun h => (ab (h.trans bu.symm)).elim) id
          exact start a (b :: v) w iv iw a3 (fun e => ab (Option.some.inj e).symm) fun x y z => (h x y z).symm
end RneFree.Neg
