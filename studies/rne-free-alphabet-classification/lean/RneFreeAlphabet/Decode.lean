import RneFreeAlphabet.LocalState
import RneFreeAlphabet.Patterns
/-! Silent boundaries and the decoder. -/
namespace RneFree

theorem sync (u v : List Nat) (hu : Loc (rst .flat u)) (hv : Loc (rst .flat v)) (S : Sig .flat u v) :
    ∀ j, rst .flat u j = rst .flat v j := by
  obtain ⟨T, E, D⟩ := S
  have hi : ∀ j, tot u ≤ j → rst .flat u j = rst .flat v j := by
    intro j h; rw [rst_ge _ _ _ h, rst_ge _ _ _ (by omega), E, T]
  have D' : ∀ j, dig (rst .flat u j) = dig (rst .flat v j) := by
    intro j
    by_cases h : j < tot u
    · exact D j h
    · rw [hi j (by omega)]
  have main : ∀ n j, tot u ≤ j + n → rst .flat u j = rst .flat v j := by
    intro n
    induction n with
    | zero => intro j h; exact hi j h
    | succ n ih =>
      intro j h
      have a := hu j
      have b := hv j
      rw [ih (j+1) (by omega), D' j, D' (j-1), D' (j-2)] at a
      exact pv_fun a b
  exact fun j => main (tot u) j (by omega)

/-! ### Silent boundaries -/

def Sil (p : Mode) (a : Nat) : Prop := orb (adv p a) 0 = orb p a

theorem sil_iff (p : Mode) (a : Nat) :
    Sil p a ↔ a % 4 = 0 ∨ (p = .up ∧ a % 4 = 3) ∨ (p = .down ∧ a % 4 = 1) := by
  unfold Sil
  constructor
  · intro h
    rcases m4 a with A|A|A|A
    · exact Or.inl A
    · rw [adv1 _ A] at h
      cases p <;> simp only [orb] at h <;> first | exact Or.inr (Or.inr ⟨rfl, A⟩) | (exfalso; omega)
    · cases p <;> first | rw [adv2f A] at h | rw [adv2u A] at h | rw [adv2d A] at h
      all_goals (simp only [orb] at h; exfalso; omega)
    · rw [adv3 _ A] at h
      cases p <;> simp only [orb] at h <;> first | exact Or.inr (Or.inl ⟨rfl, A⟩) | (exfalso; omega)
  · intro h
    rcases h with A|⟨q,A⟩|⟨q,A⟩
    · rw [adv0 _ A]; cases p <;> simp only [orb] <;> omega
    · rw [adv3 _ A, q]; simp only [orb]; omega
    · rw [adv1 _ A, q]; simp only [orb]; omega

def Path (p : Mode) : Nat → Mode → List Nat → Prop
  | _, _, [] => True
  | s, q, a :: u => orb (adv q a) 0 = orb p (s + a) ∧ Path p (s + a) (adv q a) u

theorem orb_shift (p q : Mode) (s k : Nat) (h : orb q 0 = orb p s) : orb q k = orb p (s + k) := by
  cases p <;> cases q <;> simp only [orb] at * <;> omega

theorem orb0_inj (p q : Mode) (h : orb p 0 = orb q 0) : p = q := by
  cases p <;> cases q <;> first | rfl | (simp [orb] at h)

theorem rst_zero (p : Mode) (u : List Nat) (h : ∀ a, a ∈ u → 0 < a) : rst p u 0 = orb p 0 := by
  cases u with
  | nil => rfl
  | cons a u => exact rst_cons_lt _ _ _ _ (h a List.mem_cons_self)

theorem walk (p : Mode) (b : Nat) (nb : ¬ Sil p b) (t : List Nat) (q : Mode) (s : Nat)
    (pos : ∀ a, a ∈ t → 0 < a) (sb : s < b) (len : b ≤ s + tot t) (st : orb q 0 = orb p s)
    (lo : ∀ j, s + j < b → rst q t j = orb p (s + j)) (hi : rst q t (b - s) = orb (adv p b) 0) :
    ∃ pre c rest, t = pre ++ c :: rest ∧ Path p s q pre ∧ s + tot pre + c = b ∧
      adv (ex q pre) c = adv p b := by
  induction t generalizing q s with
  | nil => simp only [tot] at len; exfalso; omega
  | cons c t ih =>
    have cpos := pos c List.mem_cons_self
    have tpos : ∀ a, a ∈ t → 0 < a := fun a ha => pos a (List.mem_cons_of_mem _ ha)
    rcases Nat.lt_trichotomy (s + c) b with h|h|h
    · have e : orb (adv q c) 0 = orb p (s + c) := by
        have := lo c h
        rwa [rst_cons_ge _ _ _ _ (Nat.le_refl _), Nat.sub_self, rst_zero _ _ tpos] at this
      obtain ⟨pre, c', rest, h1, h2, h3, h4⟩ := ih (adv q c) (s + c) tpos h
        (by simp only [tot] at len; omega) e
        (by
          intro j hj
          have := lo (c + j) (by omega)
          rw [rst_cons_ge _ _ _ _ (by omega)] at this
          rwa [Nat.add_sub_cancel_left, ← Nat.add_assoc] at this)
        (by
          rw [rst_cons_ge _ _ _ _ (by omega)] at hi
          rwa [show b - (s + c) = b - s - c by omega])
      exact ⟨c :: pre, c', rest, by rw [h1]; rfl, ⟨e, h2⟩, by simp only [tot]; omega, h4⟩
    · refine ⟨[], c, t, rfl, trivial, by simp only [tot]; omega, ?_⟩
      rw [rst_cons_ge _ _ _ _ (by omega), show b - s - c = 0 by omega, rst_zero _ _ tpos] at hi
      exact orb0_inj _ _ hi
    · exfalso; apply nb
      rw [rst_cons_lt _ _ _ _ (by omega), orb_shift p q s _ st, show s + (b - s) = b by omega] at hi
      exact hi.symm

/-- Decoder. If silent letters are unique at each reachable phase and no letter equals a
silent path followed by one letter with the same exit, then states determine the word. -/
theorem decode (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (Q : Mode → Prop)
    (cl : ∀ p a, Q p → A a → Q (adv p a))
    (UI : ∀ p a b, Q p → A a → A b → Sil p a → Sil p b → a = b)
    (K : ∀ p b pre c, Q p → A b → In A pre → A c → 0 < tot pre → Path p 0 p pre →
      tot pre + c = b → adv (ex p pre) c = adv p b → False)
    (u v : List Nat) (p : Mode) (hp : Q p) (iu : In A u) (iv : In A v) (T : tot u = tot v)
    (S : ∀ j, rst p u j = rst p v j) : u = v := by
  have lt : ∀ (p : Mode) (_ : Q p) (a b : Nat) (u v : List Nat), In A (a::u) → In A (b::v) → tot (a::u) = tot (b::v) →
      (∀ j, rst p (a::u) j = rst p (b::v) j) → a < b → False := by
    intro p hp a b u v iu iv T S h
    have pu : ∀ x, x ∈ u → 0 < x := fun x hx => pos x (iu x (List.mem_cons_of_mem _ hx))
    have pv : ∀ x, x ∈ v → 0 < x := fun x hx => pos x (iv x (List.mem_cons_of_mem _ hx))
    have ha := iu a List.mem_cons_self
    have hb := iv b List.mem_cons_self
    have sa : Sil p a := by
      have := S a
      rwa [rst_cons_ge _ _ _ _ (Nat.le_refl _), Nat.sub_self, rst_zero _ _ pu, rst_cons_lt _ _ _ _ h] at this
    have nb : ¬ Sil p b := fun sb => by have := UI p a b hp ha hb sa sb; omega
    obtain ⟨pre, c, rest, h1, h2, h3, h4⟩ := walk p b nb (a::u) p 0 (fun x hx => pos x (iu x hx))
      (pos b hb) (by simp only [tot] at T ⊢; omega) rfl
      (fun j hj => by rw [S, rst_cons_lt _ _ _ _ (by omega), Nat.zero_add])
      (by rw [S, Nat.sub_zero, rst_cons_ge _ _ _ _ (Nat.le_refl _), Nat.sub_self, rst_zero _ _ pv])
    have ip : In A pre := fun x hx => iu x (by rw [h1]; exact List.mem_append_left _ hx)
    have ic : A c := iu c (by rw [h1]; exact List.mem_append_right _ List.mem_cons_self)
    cases pre with
    | nil =>
      simp only [List.nil_append] at h1; injection h1 with h1 _
      simp only [tot] at h3; omega
    | cons x pre =>
      have := pos x (ip x List.mem_cons_self)
      exact K p b (x::pre) c hp hb ip ic (by simp only [tot]; omega) h2 (by omega) h4
  induction u generalizing v p with
  | nil =>
    cases v with
    | nil => rfl
    | cons b v => have := pos b (iv b List.mem_cons_self); simp only [tot] at T; omega
  | cons a u ih =>
    cases v with
    | nil => have := pos a (iu a List.mem_cons_self); simp only [tot] at T; omega
    | cons b v =>
      rcases Nat.lt_trichotomy a b with h|h|h
      · exact (lt p hp a b u v iu iv T S h).elim
      · subst h
        have ha := iu a List.mem_cons_self
        have hp' := cl p a hp ha
        congr 1
        refine ih v (adv p a) hp' (fun x hx => iu x (List.mem_cons_of_mem _ hx))
          (fun x hx => iv x (List.mem_cons_of_mem _ hx)) (by simp only [tot] at T; omega) ?_
        intro j
        have := S (a + j)
        rwa [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), Nat.add_sub_cancel_left] at this
      · exact (lt p hp b a v u iv iu T.symm (fun j => (S j).symm) h).elim
end RneFree
