import RneFreeAlphabet.DownwardSparse
import RneFreeAlphabet.DownwardChain
import RneFreeAlphabet.DownwardConverse
/-! Negative letters: injective on words iff none of n1..n7. -/
namespace RneFree.Neg

theorem NPattern.mono {A B : Nat → Prop} (h : ∀ a, A a → B a) (P : NPattern A) : NPattern B := by
  cases P with
  | n1 e f a b c d g => exact .n1 e f (h _ a) (h _ b) c d g
  | n2 e a b i j k l m n o p => exact .n2 e a b (h _ i) (h _ j) (h _ k) l m n o p
  | n3 e u i j k l m => exact .n3 e u (h _ i) (h _ j) (h _ k) l m
  | n4 e i j k => exact .n4 e (h _ i) (h _ j) k
  | n5 i j => exact .n5 (h _ i) (h _ j)
  | n6 u v i j k l m n => exact .n6 u v (h _ i) (h _ j) (h _ k) l m n
  | n7 u a b i j k l m n o p q => exact .n7 u a b (h _ i) (h _ j) (h _ k) (h _ l) m n o p q

theorem le_tot {a : Nat} {L : List Nat} (h : a ∈ L) : a ≤ tot L := by
  induction L with
  | nil => cases h
  | cons b L ih =>
    simp only [tot]
    rcases List.mem_cons.mp h with e | e
    · omega
    · have := ih e; omega

theorem ph_of_same {w v : List Nat} (h : NSame w v) : tot w = tot v ∧ Ph 0 w v := by
  have T : tot w = tot v := by
    have := h 0 (Or.inl (Int.le_refl 0))
    rw [nrun_low _ _ (Int.le_refl 0), nrun_low _ _ (Int.le_refl 0)] at this; omega
  refine ⟨T, fun x _ hx => ?_⟩
  unfold cor; rw [h x (Or.inr (by omega)), T]

theorem ninj (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP0 : ¬ NPattern A) (w v : List Nat)
    (iw : In A w) (iv : In A v) (T : tot w = tot v) (P : Ph 0 w v) : w = v := by
  let L := w ++ v
  have LA : ∀ a, a ∈ L → A a := fun a h => in_app iw iv a h
  have NP : ¬ NPattern (fun a => a ∈ L) := fun P => NP0 (P.mono LA)
  have Lp : ∀ a, a ∈ L → 0 < a := fun a h => pos a (LA a h)
  have mw : In (fun a => a ∈ L) w := fun a h => List.mem_append_left _ h
  have mv : In (fun a => a ∈ L) v := fun a h => List.mem_append_right _ h
  -- pick the even letter, or a neutral modulus above every letter
  have pick : ∃ e, 0 < e ∧ e % 2 = 0 ∧ (∀ a, a ∈ L → a % 2 = 0 → a = e) ∧
      (∀ a b, a ∈ L → b ∈ L → a % 2 = 1 → b % 2 = 1 → a < b → (b - a) % e ≠ 0) ∧ (e % 4 = 0 ∨ e ∈ L) := by
    by_cases h : ∃ a, a ∈ L ∧ a % 2 = 0
    · obtain ⟨e, he, e2⟩ := h
      refine ⟨e, Lp e he, e2, ?_, ?_, Or.inr he⟩
      · intro a ha a2
        by_cases q : a = e
        · exact q
        · exact (NP (.n1 a e ha he q a2 e2)).elim
      · intro a b ha hb a1 b1 l m
        exact NP (.n2 e a b he ha hb e2 a1 b1 l m)
    · refine ⟨4 * (tot L + 1), by omega, by omega, fun a ha a2 => (h ⟨a, ha, a2⟩).elim, ?_, Or.inl (by omega)⟩
      intro a b _ hb _ _ l m
      have := le_tot hb
      rw [Nat.mod_eq_of_lt (by omega)] at m; omega
  obtain ⟨e, e0, e2, one, inc, e4⟩ := pick
  have go : Vis (fun a => a ∈ L) e 0 → w = v := fun V =>
    decA _ e e0 e2 Lp one inc w.length 0 w v (Or.inl rfl) V (Nat.le_refl _) mw mv T P
  have d3 : 3 ∈ L ∨ ¬ 3 ∈ L := by
    by_cases h : ∃ a, a ∈ L ∧ a = 3
    · obtain ⟨a, ha, q⟩ := h; rw [q] at ha; exact Or.inl ha
    · exact Or.inr fun k => h ⟨3, k, rfl⟩
  rcases d3 with h3 | h3
  · by_cases hu : ∃ u, u ∈ L ∧ u % 4 = 1
    · obtain ⟨u, iu, u1⟩ := hu
      have cl : ∀ a, a ∈ L → a = u ∨ a % 4 = 3 := by
        intro a ha
        by_cases a3 : a % 4 = 3
        · exact Or.inr a3
        · by_cases q : a = u
          · exact Or.inl q
          · exfalso
            by_cases a1 : a % 4 = 1
            · exact NP (.n6 a u h3 ha iu q a1 u1)
            · by_cases a0 : a % 4 = 0
              · exact NP (.n3 a u h3 ha iu a0 u1)
              · exact NP (.n4 a h3 ha (by omega))
      exact decB (fun a => a ∈ L) u u1 cl (fun a c ha hc a3 c3 l m => NP (.n7 u a c h3 iu ha hc u1 a3 c3 l m))
        w v mw mv T P
    · refine go (Or.inl ⟨rfl, ?_, ?_⟩)
      · rcases e4 with q | q
        · exact q
        · by_cases z : e % 4 = 0
          · exact z
          · exact (NP (.n4 e h3 q (by omega))).elim
      · intro a ha a1
        by_cases z : a % 4 = 3
        · exact z
        · exact (hu ⟨a, ha, by omega⟩).elim
  · exact go (Or.inr ⟨h3, fun h => NP (.n5 h.1 h.2)⟩)

/-- NEGATIVE CLASSIFICATION -/
theorem nfree_iff (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) :
    (∀ w v, In A w → In A v → NSame w v → w = v) ↔ ¬ NPattern A := by
  constructor
  · intro F P
    obtain ⟨w, v, iw, iv, _, n, S⟩ := coll_of_npattern pos P
    exact n (F w v iw iv S)
  · exact fun NP w v iw iv S => ninj A pos NP w v iw iv (ph_of_same S).1 (ph_of_same S).2

/-! ### Finite physical window: seeds B, B+4, ..., at most B+N+n+4 -/
theorem per (w : List Nat) (x : Int) (h : (tot w : Int) + w.length < x) : nrun w (x + 4) = nrun w x + 4 := by
  induction w generalizing x with
  | nil => rfl
  | cons b w ih =>
    rw [tot, List.length_cons] at h
    have a := R_cases (x + 4 - b); have c := R_cases (x - b)
    have e : R (x + 4 - b) = R (x - b) + 4 := by omega
    rw [nrun, nrun, e, ih _ (by omega)]

theorem window_ph (N n : Nat) (w v : List Nat) (tw : tot w ≤ N) (tv : tot v ≤ N) (lw : w.length ≤ n) (lv : v.length ≤ n)
    (h : ∀ x : Int, 0 ≤ x → x ≤ N + n + 4 → x % 4 = 0 → nrun w x = nrun v x) : tot w = tot v ∧ Ph 0 w v := by
  have T : tot w = tot v := by
    have := h 0 (by omega) (by omega) rfl
    rw [nrun_low _ _ (Int.le_refl 0), nrun_low _ _ (Int.le_refl 0)] at this; omega
  have all : ∀ j : Nat, nrun w (4 * (j:Int)) = nrun v (4 * (j:Int)) := by
    intro j
    induction j with
    | zero => exact h _ (by omega) (by omega) (by omega)
    | succ j ih =>
      by_cases l : 4 * ((j + 1 : Nat) : Int) ≤ N + n + 4
      · exact h _ (by omega) l (by omega)
      · have e : 4 * ((j + 1 : Nat) : Int) = 4 * (j:Int) + 4 := by omega
        rw [e, per w _ (by omega), per v _ (by omega), ih]
  refine ⟨T, fun x x0 x4 => ?_⟩
  have t := all (x / 4).toNat
  have e : 4 * (((x / 4).toNat : Nat) : Int) = x := by omega
  rw [e] at t
  unfold cor; rw [t, T]

/-- a one-message summary that is right on that window, at one public length, is injective -/
theorem neg_message (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ NPattern A) (N n : Nat) {M : Type}
    (enc : List Nat → M) (dec : M → Int → Int)
    (ok : ∀ w, In A w → tot w ≤ N → w.length = n → ∀ x : Int, 0 ≤ x → x ≤ N + n + 4 → x % 4 = 0 → dec (enc w) x = nrun w x)
    (w v : List Nat) (iw : In A w) (iv : In A v) (tw : tot w ≤ N) (tv : tot v ≤ N) (lw : w.length = n) (lv : v.length = n)
    (e : enc w = enc v) : w = v := by
  have t := window_ph N n w v tw tv (by omega) (by omega) fun x a b c => by
    rw [← ok w iw tw lw x a b c, e, ok v iv tv lv x a b c]
  exact ninj A pos NP w v iw iv t.1 t.2

/-- every running value from such a seed stays in [-N, N+n+4 + n] -/
theorem neg_range (w : List Nat) (x : Int) : x - tot w ≤ nrun w x + w.length ∧ nrun w x ≤ x + w.length := by
  have g : ∀ (w : List Nat) (y : Int), y - tot w - w.length ≤ nrun w y ∧ nrun w y ≤ y + w.length := by
    intro w; induction w with
    | nil => intro y; exact ⟨by rw [nrun, tot, List.length_nil]; omega, by rw [nrun, List.length_nil]; omega⟩
    | cons b w ih =>
      intro y
      have i := ih (R (y - b)); have r := R_cases (y - b)
      rw [nrun, tot, List.length_cons]
      exact ⟨by omega, by omega⟩
  have := g w x
  exact ⟨by omega, by omega⟩

/-- four letters can be needed here too -/
theorem neg_quartet : NPattern (fun a => a = 3 ∨ a = 5 ∨ a = 7 ∨ a = 15) :=
  .n7 5 7 15 (Or.inl rfl) (Or.inr (Or.inl rfl)) (Or.inr (Or.inr (Or.inl rfl))) (Or.inr (Or.inr (Or.inr rfl)))
    rfl rfl rfl (by decide) rfl

theorem neg_quartet_sharp (A : Nat → Prop) (sub : ∀ a, A a → a = 3 ∨ a = 5 ∨ a = 7 ∨ a = 15)
    (miss : ¬ (A 3 ∧ A 5 ∧ A 7 ∧ A 15)) : ¬ NPattern A := by
  intro P
  cases P with
  | n1 e f a _ _ h _ => have := sub e a; omega
  | n2 e a b i _ _ h _ _ _ _ => have := sub e i; omega
  | n3 e u _ i _ h _ => have := sub e i; omega
  | n4 e _ i h => have := sub e i; omega
  | n5 i _ => have := sub _ i; omega
  | n6 u v _ i j n h k => have := sub u i; have := sub v j; omega
  | n7 u a b i j k l h m n o p =>
    have := sub u j; have := sub a k; have := sub b l
    have u5 : u = 5 := by omega
    subst u5
    by_cases a7 : a = 7
    · have b15 : b = 15 := by omega
      subst a7; subst b15; exact miss ⟨i, j, k, l⟩
    · have a3 : a = 3 := by omega
      subst a3; omega
end RneFree.Neg
