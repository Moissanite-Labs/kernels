import RneFreeAlphabet.Patterns
/-! # Negative letters. A word is a list of magnitudes b; each step adds -b and rounds.
`cor w x` is the total rounding correction. Everything is read forwards. -/
namespace RneFree.Neg

def nrun : List Nat → Int → Int
  | [], x => x
  | b :: w, x => nrun w (R (x - (b : Int)))

def cor (w : List Nat) (x : Int) : Int := nrun w x - x + tot w

theorem nrun_low (w : List Nat) (x : Int) (h : x ≤ 0) : nrun w x = x - tot w := by
  induction w generalizing x with
  | nil => simp only [nrun, tot]; omega
  | cons b w ih => simp only [nrun, tot]; rw [R_nonpos _ (by omega), ih _ (by omega)]; omega

theorem cor_low (w : List Nat) (x : Int) (h : x ≤ 0) : cor w x = 0 := by
  unfold cor; rw [nrun_low w x h]; omega

theorem cor_cons (b : Nat) (w : List Nat) (x : Int) :
    cor (b :: w) x = R (x - b) - (x - b) + cor w (R (x - b)) := by
  unfold cor; simp only [nrun, tot]; omega

theorem cor_le (b : Nat) (w : List Nat) (x : Int) (h : x ≤ b) : cor (b :: w) x = 0 := by
  rw [cor_cons, R_nonpos _ (by omega), cor_low _ _ (by omega)]; omega

theorem R_e (x : Int) (h : x % 2 = 0) : R x = x := by have := R_cases x; omega
theorem R_1 (x : Int) (h : 0 < x) (k : x % 4 = 1) : R x = x - 1 := by have := R_cases x; omega
theorem R_3 (x : Int) (h : 0 < x) (k : x % 4 = 3) : R x = x + 1 := by have := R_cases x; omega

/-- an even letter is a pure shift on even seeds -/
theorem cor_even (e : Nat) (w : List Nat) (x : Int) (he : e % 2 = 0) (hx : x % 2 = 0) :
    cor (e :: w) x = cor w (x - e) := by rw [cor_cons, R_e _ (by omega)]; omega

theorem cor_dn (b : Nat) (w : List Nat) (x : Int) (h : (b:Int) < x) (k : (x - b) % 4 = 1) :
    cor (b :: w) x = -1 + cor w (x - b - 1) := by rw [cor_cons, R_1 _ (by omega) k]; omega

theorem cor_up (b : Nat) (w : List Nat) (x : Int) (h : (b:Int) < x) (k : (x - b) % 4 = 3) :
    cor (b :: w) x = 1 + cor w (x - b + 1) := by rw [cor_cons, R_3 _ (by omega) k]; omega

/-- reached exactly one past the letter -/
theorem cor_one (b : Nat) (w : List Nat) (x : Int) (h : x = b + 1) : cor (b :: w) x = -1 := by
  rw [cor_dn _ _ _ (by omega) (by omega), cor_low _ _ (by omega)]; rfl

theorem cor_three (b : Nat) (w : List Nat) (x : Int) (h : x = b + 3) : cor (b :: w) x = 1 + cor w 4 := by
  rw [cor_up _ _ _ (by omega) (by omega)]; congr 2; omega

/-! ### Forbidden patterns -/
inductive NPattern (A : Nat → Prop) : Prop
  | n1 (e f : Nat) : A e → A f → e ≠ f → e % 2 = 0 → f % 2 = 0 → NPattern A
  | n2 (e a b : Nat) : A e → A a → A b → e % 2 = 0 → a % 2 = 1 → b % 2 = 1 → a < b → (b - a) % e = 0 → NPattern A
  | n3 (e u : Nat) : A 3 → A e → A u → e % 4 = 0 → u % 4 = 1 → NPattern A
  | n4 (e : Nat) : A 3 → A e → e % 4 = 2 → NPattern A
  | n5 : A 1 → A 2 → NPattern A
  | n6 (u v : Nat) : A 3 → A u → A v → u ≠ v → u % 4 = 1 → v % 4 = 1 → NPattern A
  | n7 (u a b : Nat) : A 3 → A u → A a → A b → u % 4 = 1 → a % 4 = 3 → b % 4 = 3 → a < b →
      (b - a) % (u + 3) = 0 → NPattern A

/-- agreement on seeds x ≥ 0 of one phase -/
def Ph (p : Int) (w v : List Nat) : Prop := ∀ x : Int, 0 ≤ x → x % 4 = p → cor w x = cor v x

theorem ph_tail {p : Int} (hp : p = 0 ∨ p = 2) {b : Nat} (hb : b % 2 = 1) {w v : List Nat}
    (h : Ph p (b :: w) (b :: v)) : Ph 0 w v := by
  intro y hy h4
  by_cases z : y = 0
  · subst z; rw [cor_low _ _ (by omega), cor_low _ _ (by omega)]
  · by_cases k : (y + 1) % 4 = (p - b) % 4
    · have t := h (y + b + 1) (by omega) (by omega)
      rw [cor_dn _ _ _ (by omega) (by omega), cor_dn _ _ _ (by omega) (by omega)] at t
      have e : y + b + 1 - b - 1 = y := by omega
      rw [e] at t; omega
    · have t := h (y + b - 1) (by omega) (by omega)
      rw [cor_up _ _ _ (by omega) (by omega), cor_up _ _ _ (by omega) (by omega)] at t
      have e : y + b - 1 - b + 1 = y := by omega
      rw [e] at t; omega

/-! ### Reading up to the first odd letter, one even letter e at most -/

def pw : Nat → Nat → List Nat → List Nat
  | 0, _, w => w
  | k+1, e, w => e :: pw k e w

theorem cor_pw (k e : Nat) (w : List Nat) (x : Int) (he : e % 2 = 0) (hx : x % 2 = 0) :
    cor (pw k e w) x = cor w (x - (k * e : Nat)) := by
  induction k generalizing x with
  | zero => simp only [pw, Nat.zero_mul]; congr 1; omega
  | succ k ih =>
    have q : (k+1) * e = k * e + e := Nat.succ_mul k e
    rw [pw, cor_even _ _ _ he hx, ih _ (by omega), q]; congr 1; omega

theorem tot_pw (k e : Nat) (w : List Nat) : tot (pw k e w) = k * e + tot w := by
  induction k with
  | zero => simp only [pw, Nat.zero_mul]; omega
  | succ k ih => have q : (k+1) * e = k * e + e := Nat.succ_mul k e
                 rw [pw, tot, ih, q]; omega

theorem len_pw (k e : Nat) (w : List Nat) : (pw k e w).length = k + w.length := by
  induction k with
  | zero => simp only [pw]; omega
  | succ k ih => rw [pw, List.length_cons, ih]; omega

/-- every word is e^k, or e^k followed by an odd letter -/
theorem split (e : Nat) (w : List Nat) (h : ∀ a, a ∈ w → a % 2 = 0 → a = e) :
    (∃ k, w = pw k e []) ∨ ∃ k o t, w = pw k e (o :: t) ∧ o % 2 = 1 ∧ o ∈ w ∧ ∀ a, a ∈ t → a ∈ w := by
  induction w with
  | nil => exact Or.inl ⟨0, rfl⟩
  | cons a w ih =>
    by_cases o : a % 2 = 1
    · exact Or.inr ⟨0, a, w, rfl, o, List.mem_cons_self, fun x hx => List.mem_cons_of_mem _ hx⟩
    · have ae : a = e := h a List.mem_cons_self (by omega)
      rcases ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) with ⟨k, r⟩ | ⟨k, o', t, r, i, j, l⟩
      · exact Or.inl ⟨k+1, by rw [pw, ← r, ae]⟩
      · exact Or.inr ⟨k+1, o', t, by rw [pw, ← r, ae], i, List.mem_cons_of_mem _ j,
          fun x hx => List.mem_cons_of_mem _ (l x hx)⟩

/-- without a 3, and without 1 and 2 together, nothing after an upward step can hide it -/
theorem cor4 (w : List Nat) (pos : ∀ a, a ∈ w → 0 < a) (n3 : ∀ a, a ∈ w → a ≠ 3)
    (n12 : ¬ (1 ∈ w ∧ 2 ∈ w)) : 0 ≤ cor w 4 := by
  induction w with
  | nil => exact Int.le_refl 0
  | cons a w ih =>
    have pa := pos a List.mem_cons_self
    have na := n3 a List.mem_cons_self
    by_cases a1 : a = 1
    · subst a1
      rw [cor_three _ _ _ (by omega)]
      have := ih (fun x hx => pos x (List.mem_cons_of_mem _ hx)) (fun x hx => n3 x (List.mem_cons_of_mem _ hx))
        (fun h => n12 ⟨List.mem_cons_self, List.mem_cons_of_mem _ h.2⟩)
      omega
    · by_cases a2 : a = 2
      · subst a2
        rw [cor_even _ _ _ rfl (by omega)]
        cases w with
        | nil => exact Int.le_refl 0
        | cons c w =>
          have := pos c (List.mem_cons_of_mem _ List.mem_cons_self)
          have : c ≠ 1 := fun h => n12 ⟨by rw [← h]; exact List.mem_cons_of_mem _ List.mem_cons_self, List.mem_cons_self⟩
          rw [cor_le _ _ _ (by omega)]; exact Int.le_refl 0
      · rw [cor_le _ _ _ (by omega)]; exact Int.le_refl 0

/-- the first visible event of e^k o t sits at m = k e + o; an earlier event cannot be matched -/
theorem clash {p : Int} (hp : p = 0 ∨ p = 2) (e k o : Nat) (t v : List Nat) (he : e % 2 = 0) (ho : o % 2 = 1)
    (vis : (k * e + o + 1 : Int) % 4 = p ∨ 0 ≤ cor t 4)
    (hv : ∀ x : Int, x % 2 = 0 → x ≤ (k * e + o : Nat) + 1 → cor v x = 0)
    (hw : cor v ((k * e + o : Nat) + 3) = 0 ∨ cor v ((k * e + o : Nat) + 3) = -1)
    (h : Ph p (pw k e (o :: t)) v) : False := by
  have ev : (k * e) % 2 = 0 := by rw [Nat.mul_mod, he]; rfl
  have c : ((k * e : Nat) : Int) = (k:Int) * e := by exact Int.natCast_mul k e
  by_cases g : (k * e + o + 1 : Int) % 4 = p
  · have a := h ((k * e + o : Nat) + 1) (by omega) (by omega)
    rw [cor_pw _ _ _ _ he (by omega), cor_one _ _ _ (by omega), hv _ (by omega) (by omega)] at a
    omega
  · have q : 0 ≤ cor t 4 := vis.elim (fun i => (g i).elim) id
    have a := h ((k * e + o : Nat) + 3) (by omega) (by omega)
    rw [cor_pw _ _ _ _ he (by omega), cor_three _ _ _ (by omega)] at a
    omega

theorem zero_before (e k o : Nat) (t : List Nat) (he : e % 2 = 0) (x : Int) (hx : x % 2 = 0)
    (l : x ≤ (k * e + o : Nat)) : cor (pw k e (o :: t)) x = 0 := by
  rw [cor_pw _ _ _ _ he hx, cor_le _ _ _ (by omega)]
end RneFree.Neg
