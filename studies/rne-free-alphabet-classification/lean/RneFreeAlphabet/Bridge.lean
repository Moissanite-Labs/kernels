import RneFreeAlphabet.Complete
import RneFreeAlphabet.Fiber
import RneFreeAlphabet.Window

namespace RneFree
open Sg

-- A zero-only alphabet is free at every fixed length, even though [0] and [] agree.
theorem zeros_unique (A : Int → Prop) (only : ∀ a, A a → a = 0) : FreeZeq A := by
  intro w v hw hv l ignoreSame
  clear ignoreSame
  induction w generalizing v with
  | nil => cases v with
           | nil => rfl
           | cons => cases l
  | cons a w ih =>
    cases v with
    | nil => cases l
    | cons b v =>
      have x := only a (hw a List.mem_cons_self)
      have y := only b (hv b List.mem_cons_self)
      have e := ih v (fun c h => hw c (List.mem_cons_of_mem _ h))
        (fun c h => hv c (List.mem_cons_of_mem _ h)) (Nat.succ.inj l)
      rw [x,y,e]

theorem zero_swap (a : Int) : SameZ [0,a] [a,0] := by
  intro x hx
  have z : R (x+0) = x := zero_same x hx
  have l : Legal (R (x+a)) := by have := R_cases (x+a); unfold Legal; omega
  show R (R (x+0)+a) = R (R (x+a)+0)
  rw [z]
  exact (zero_same _ l).symm

theorem fixed_all (A : Int → Prop) :
    FreeZeq A ↔ (A 0 → ∀ a, A a → a = 0) ∧ (¬ A 0 → ¬ Bad A) := by
  constructor
  · intro f
    refine ⟨?_, fun h => (complete_equal_length A h).mp f⟩
    intro h a ha
    have i : InZ A [0,a] := by
      intro b k
      simp only [List.mem_cons, List.not_mem_nil, or_false] at k
      rcases k with rfl|rfl
      · exact h
      · exact ha
    have j : InZ A [a,0] := by
      intro b k
      simp only [List.mem_cons, List.not_mem_nil, or_false] at k
      rcases k with rfl|rfl
      · exact ha
      · exact h
    exact (List.cons.inj (f _ _ i j rfl (zero_swap a))).1.symm
  · rintro ⟨h,k⟩
    intro w v iw iv l e
    rcases Decidable.em (w = v) with q|q
    · exact q
    · have z : ¬ A 0 := fun t => q (zeros_unique A (h t) w v iw iv l e)
      exact (complete A).mpr (k z) w v iw iv e

def budget : List Int → Nat
  | [] => 0
  | a::w => a.natAbs + 1 + budget w

theorem lowZ (w : List Int) (x : Int) (h : x + budget w ≤ 0) :
    srun w x = x + w.sum := by
  induction w generalizing x with
  | nil => simp [srun]
  | cons a w ih =>
    rw [budget] at h
    rw [srun, R_nonpos _ (by omega), ih _ (by omega), List.sum_cons, Int.add_assoc]

theorem highZ (w : List Int) (x : Int) (h : (budget w : Int) ≤ x) :
    srun w (x+4) = srun w x + 4 := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    rw [budget] at h
    have c := R_cases (x+a)
    have d := R_cases (x+4+a)
    have e : R (x+4+a) = R (x+a)+4 := by omega
    rw [srun,srun,e,ih _ (by omega)]

theorem windowZ (B : Int) (b : B%4=0) (N : Nat) (w v : List Int)
    (u : budget w ≤ N) (t : budget v ≤ N) :
    SameZ w v ↔ ∀ x : Int, -(N:Int) ≤ x → x ≤ N+3 → Legal x →
      serialZ B w (B+x) = serialZ B v (B+x) := by
  constructor
  · intro s x _ _ l
    rw [serialZ_eq B b,serialZ_eq B b,s x l]
  · intro z
    have h : ∀ x : Int, -(N:Int) ≤ x → x ≤ N+3 → Legal x → srun w x = srun v x := by
      intro x a c l
      have e := z x a c l
      rw [serialZ_eq B b,serialZ_eq B b] at e
      omega
    have right : ∀ i : Nat, Legal (N+(i:Int)) → srun w (N+(i:Int)) = srun v (N+(i:Int)) := by
      intro i
      induction i using Nat.strongRecOn with
      | ind i ih =>
        intro l
        by_cases m : i ≤ 3
        · exact h _ (by omega) (by omega) l
        have p : (N:Int)+i = N+((i-4:Nat):Int)+4 := by omega
        have k := ih (i-4) (by omega) (by unfold Legal at *; omega)
        rw [p, highZ w _ (by omega),highZ v _ (by omega),k]
    intro x l
    by_cases m : x < -(N:Int)
    · have e := h (-N) (by omega) (by omega) (Or.inl (by omega))
      rw [lowZ _ _ (by omega),lowZ v _ (by omega)] at e
      rw [lowZ w _ (by omega),lowZ v _ (by omega)]
      omega
    by_cases q : x ≤ N+3
    · exact h x (by omega) q l
    have e : x = N+((x-N).toNat:Int) := by omega
    exact e.symm ▸ right (x-N).toNat (by rwa [← e])

def SafeZ (B : Int) : List Int → Int → Prop
  | [], s => B ≤ 2*s ∧ s < 2*B
  | a::w,s => B ≤ 2*s ∧ s < 2*B ∧ B ≤ 2*(s+a) ∧ s+a < 2*B ∧ SafeZ B w (fl B (s+a))

theorem safeZ (B : Int) (w : List Int) (s : Int)
    (lo : B ≤ 2*(s-budget w)) (hi : s+budget w < 2*B) : SafeZ B w s := by
  induction w generalizing s with
  | nil => simp only [budget, SafeZ] at *; constructor <;> omega
  | cons a w ih =>
    rw [budget] at lo hi
    have b : -1 ≤ fl B (s+a) - (s+a) ∧ fl B (s+a) - (s+a) ≤ 1 := by
      constructor <;> unfold fl <;> repeat' first | omega | split
    exact ⟨by omega,by omega,by omega,by omega,ih _ (by omega) (by omega)⟩

theorem rangeZ (B : Int) (N : Nat) (lo : 4*(N:Int) ≤ B) (hi : 2*(N:Int)+3 < B)
    (w : List Int) (u : budget w ≤ N) (x : Int) (a : -(N:Int) ≤ x) (c : x ≤ N+3) :
    SafeZ B w (B+x) := safeZ _ _ _ (by omega) (by omega)

theorem shortN7 : SameZ [-3,-5,-3,-7] [-3,-15] := by
  intro x l
  simp only [srun]
  have h := R_cases (x + -3)
  have h1 := R_cases (R (x + -3) + -5)
  have h2 := R_cases (R (R (x + -3) + -5) + -3)
  have h3 := R_cases (R (R (R (x + -3) + -5) + -3) + -7)
  have h4 := R_cases (R (x + -3) + -15)
  unfold Legal at l
  omega
end RneFree

namespace RneFree

theorem down_slot (x : Int) (h : x ≤ 0 ∨ x%4=0) :
    Sg.srun [-2,-2] x = Sg.srun [-1,-2,-1] x := by
  simp only [Sg.srun]
  have a := R_cases (x + -2)
  have b := R_cases (R (x + -2) + -2)
  have c := R_cases (x + -1)
  have d := R_cases (R (x + -1) + -2)
  have e := R_cases (R (R (x + -1) + -2) + -1)
  omega

theorem phase_trap :
    (∀ x : Int, x%4=0 → Sg.srun [-2,-2,-1,-2,-1] x = Sg.srun [-1,-2,-1,-2,-2] x) ∧
    serialZ 16777216 [-2,-2,-1,-2,-1] 16777218 = 16777210 ∧
    serialZ 16777216 [-1,-2,-1,-2,-2] 16777218 = 16777209 := by
  refine ⟨?_, by decide +kernel, by decide +kernel⟩
  intro x h
  change Sg.srun [-1,-2,-1] (Sg.srun [-2,-2] x) = Sg.srun [-2,-2] (Sg.srun [-1,-2,-1] x)
  rw [← down_slot x (Or.inr h)]
  symm
  apply down_slot
  simp only [Sg.srun]
  have a := R_cases (x + -2)
  have b := R_cases (R (x + -2) + -2)
  omega
end RneFree

namespace RneFree

theorem pattern_some {A : Nat → Prop} (P : Pattern A) : ∃ a, A a := by
  cases P with
  | f1 z _ h => exact ⟨z, h⟩
  | f2 z _ _ h => exact ⟨z, h⟩
  | f3 z _ _ h => exact ⟨z, h⟩
  | f4 a _ _ h => exact ⟨a, h⟩
  | f5 a h => exact ⟨a, h⟩
  | f6 u _ _ h => exact ⟨u, h⟩
  | f7 u _ _ _ h => exact ⟨u, h⟩
  | f8 s _ h => exact ⟨s, h⟩
  | f9 _ _ h => exact ⟨1, h⟩
  | f10 _ _ h => exact ⟨2, h⟩

theorem npattern_some {A : Nat → Prop} (P : Neg.NPattern A) : ∃ a, A a := by
  cases P with
  | n1 e _ h => exact ⟨e, h⟩
  | n2 e _ _ h => exact ⟨e, h⟩
  | n3 _ _ h => exact ⟨3, h⟩
  | n4 _ h => exact ⟨3, h⟩
  | n5 h => exact ⟨1, h⟩
  | n6 _ _ h => exact ⟨3, h⟩
  | n7 _ _ _ h => exact ⟨3, h⟩

/-- Among the subsets of {5,6,7,18}, only the full set fails to be free. -/
theorem up_quartet (A : Int → Prop) (sub : ∀ a, A a → a = 5 ∨ a = 6 ∨ a = 7 ∨ a = 18) :
    FreeZ A ↔ ¬ (A 5 ∧ A 6 ∧ A 7 ∧ A 18) := by
  constructor
  · rintro F ⟨h5, h6, h7, h18⟩
    exact (complete A).mp F (.pos (.f7 5 7 6 18 ⟨by decide, h5⟩ ⟨by decide, h7⟩ ⟨by decide, h6⟩
      ⟨by decide, h18⟩ rfl rfl rfl rfl (by decide) rfl))
  · intro miss
    apply (complete A).mpr
    intro bad
    cases bad with
    | zero h => have := sub _ h; omega
    | mixed a b a0 b0 ha hb => have := sub _ hb; omega
    | pos P =>
      refine (free_iff_no_pattern _ fun n k => k.1).mp (proper_free _ ?_ ?_) P
      · rintro n ⟨_, h⟩
        have := sub _ h
        unfold Four; exact Decidable.byContradiction fun _ => by omega
      · exact fun h => miss ⟨h.1.2, h.2.1.2, h.2.2.1.2, h.2.2.2.2⟩
    | neg P => obtain ⟨a, a0, h⟩ := npattern_some P; have := sub _ h; omega

/-- Among the subsets of {-3,-5,-7,-15}, only the full set fails to be free. -/
theorem down_quartet (A : Int → Prop) (sub : ∀ a, A a → a = -3 ∨ a = -5 ∨ a = -7 ∨ a = -15) :
    FreeZ A ↔ ¬ (A (-3) ∧ A (-5) ∧ A (-7) ∧ A (-15)) := by
  constructor
  · rintro F ⟨h3, h5, h7, h15⟩
    exact (complete A).mp F (.neg (.n7 5 7 15 ⟨by decide, h3⟩ ⟨by decide, h5⟩ ⟨by decide, h7⟩
      ⟨by decide, h15⟩ rfl rfl rfl (by decide) rfl))
  · intro miss
    apply (complete A).mpr
    intro bad
    cases bad with
    | zero h => have := sub _ h; omega
    | mixed a b a0 b0 ha hb => have := sub _ ha; omega
    | pos P => obtain ⟨a, a0, h⟩ := pattern_some P; have := sub _ h; omega
    | neg P =>
      refine Neg.neg_quartet_sharp _ ?_ ?_ P
      · rintro n ⟨_, h⟩
        have := sub _ h
        exact Decidable.byContradiction fun _ => by omega
      · exact fun h => miss ⟨h.1.2, h.2.1.2, h.2.2.1.2, h.2.2.2.2⟩
end RneFree
