import RneFreeAlphabet.LocalState
/-! Local determinism for one residue class, letters 1 and 2 allowed. -/
namespace RneFree

theorem ex_class1 (w : List Nat) (h : ∀ a, a ∈ w → a % 4 = 0 ∨ a % 4 = 1) (p : Mode) (hp : p ≠ .down) :
    ex p w ≠ .down := by
  induction w generalizing p with
  | nil => exact hp
  | cons a w ih =>
    refine ih (fun b hb => h b (List.mem_cons_of_mem _ hb)) _ ?_
    rcases h a List.mem_cons_self with k|k
    · rw [adv0 _ k]; exact hp
    · rw [adv1 _ k]; simp

theorem ex_class2 (w : List Nat) (h : ∀ a, a ∈ w → a % 4 = 0 ∨ a % 4 = 2) : ex .flat w = .flat := by
  induction w with
  | nil => rfl
  | cons a w ih =>
    simp only [ex]
    rcases h a List.mem_cons_self with k|k
    · rw [adv0 _ k]; exact ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
    · rw [adv2f k]; exact ih (fun b hb => h b (List.mem_cons_of_mem _ hb))

/-- one step relation of the state sequence when letters are 0,1 mod 4 (length one allowed) -/
theorem rel1 (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 1)) :
    rst .flat w.reverse 0 = 0 ∧ ∀ j, (rst .flat w.reverse (j+1), rst .flat w.reverse j) ∈
      [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)] := by
  induction w with
  | nil =>
    refine ⟨rfl, fun j => ?_⟩
    simp only [List.reverse_nil, rst, orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false]
    rcases m4 j with m|m|m|m <;> first
          | exact Or.inl ⟨by omega, by omega⟩
          | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
          | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
          | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩)))))))))
  | cons a w ih =>
    obtain ⟨I0, I⟩ := ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
    have ha := h a List.mem_cons_self
    obtain ⟨V1, V2, V3⟩ := snoc_vals w a
    have q := ex_class1 w.reverse (fun b hb => (h b (List.mem_cons_of_mem _ (List.mem_reverse.mp hb))).2) .flat (by simp)
    refine ⟨by rw [V1 0 (by omega)]; exact I0, fun j => ?_⟩
    by_cases c1 : j + 1 < tot w + a
    · rw [V1 _ c1, V1 _ (by omega)]; exact I j
    · rw [V2 (j+1) (by omega)]
      by_cases c2 : j < tot w + a
      · rw [V1 j c2, V3 j (by omega)]
        revert q
        rcases ha.2 with A|A <;> (first | rw [adv0 _ A] | rw [adv1 _ A]) <;>
          cases ex .flat w.reverse <;> intro q <;> (first | exact absurd rfl q | skip) <;>
          simp only [orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] <;> rcases m4 (j - tot w) with m|m|m|m <;> first
          | exact Or.inl ⟨by omega, by omega⟩
          | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
          | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
          | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩)))))))))
      · rw [V2 j (by omega)]
        cases adv (ex .flat w.reverse) a <;>
          simp only [orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] <;> rcases m4 (j - (tot w + a)) with m|m|m|m <;> first
          | exact Or.inl ⟨by omega, by omega⟩
          | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
          | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
          | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))))))))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩)))))))))

theorem pv1 {j o x y z : Nat} (h : j ≠ 0)
    (r0 : (o, x) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)])
    (r1 : (x, y) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)])
    (r2 : (y = 0 ∧ z = 0 ∧ x ≠ 0 ∧ x ≠ 7) ∨
      (y, z) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)]) :
    Pv j o (dig x) (dig y) (dig z) x := by
  have d0 := dig_cases x
  have d1 := dig_cases y
  have d2 := dig_cases z
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at r0 r1 r2
  rcases r0 with ⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩ <;> subst a <;> subst b <;> (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)

theorem loc1 (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 1)) :
    Loc (rst .flat w.reverse) := by
  obtain ⟨I0, I⟩ := rel1 w h
  intro j
  match j with
  | 0 =>
    have r0 := I 0
    show Pv 0 _ (dig (rst .flat w.reverse 0)) (dig (rst .flat w.reverse 0)) (dig (rst .flat w.reverse 0)) _
    rw [I0] at r0 ⊢
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at r0
    have d := dig_cases 0
    (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)
  | 1 =>
    refine pv1 (by omega) (I 1) (I 0) (Or.inl ⟨I0, I0, ?_, ?_⟩)
    all_goals
      have r1 := I 0
      simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at r1
      have : rst .flat w.reverse (0+1) = rst .flat w.reverse 1 := rfl
      omega
  | j+2 => exact pv1 (by omega) (I (j+2)) (I (j+1)) (Or.inr (I j))

theorem pv2 {j o x y z : Nat} (h : (j = 0 ∧ x = 0) ∨ j ≠ 0)
    (r0 : (o, x) ∈ [(1,0),(2,1),(3,2),(0,3),(0,1)]) : Pv j o (dig x) (dig y) (dig z) x := by
  have d0 := dig_cases x
  have d2 := dig_cases z
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at r0
  rcases r0 with ⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩|⟨a,b⟩ <;> subst a <;> subst b <;> (unfold Pv; refine ⟨?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_⟩ <;> intros <;> omega)

theorem loc2 (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 2)) :
    Loc (rst .flat w.reverse) := by
  have key : rst .flat w.reverse 0 = 0 ∧ ∀ j, (rst .flat w.reverse (j+1), rst .flat w.reverse j) ∈
      [(1,0),(2,1),(3,2),(0,3),(0,1)] := by
    induction w with
    | nil =>
      refine ⟨rfl, fun j => ?_⟩
      simp only [List.reverse_nil, rst, orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false]
      rcases m4 j with m|m|m|m <;> first
          | exact Or.inl ⟨by omega, by omega⟩
          | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
          | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
          | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩))))
    | cons a w ih =>
      obtain ⟨I0, I⟩ := ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
      have ha := h a List.mem_cons_self
      obtain ⟨V1, V2, V3⟩ := snoc_vals w a
      have q := ex_class2 w.reverse (fun b hb => (h b (List.mem_cons_of_mem _ (List.mem_reverse.mp hb))).2)
      have q' : adv (ex .flat w.reverse) a = .flat := by
        rw [q]; rcases ha.2 with k|k
        · exact adv0 _ k
        · exact adv2f k
      rw [q'] at V2; rw [q] at V3
      refine ⟨by rw [V1 0 (by omega)]; exact I0, fun j => ?_⟩
      by_cases c1 : j + 1 < tot w + a
      · rw [V1 _ c1, V1 _ (by omega)]; exact I j
      · rw [V2 (j+1) (by omega)]
        by_cases c2 : j < tot w + a
        · rw [V1 j c2, V3 j (by omega)]
          simp only [orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false]
          rcases m4 (j - tot w) with m|m|m|m <;> (first
            | exact Or.inl ⟨by omega, by omega⟩
            | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
            | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
            | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
            | exact Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩))))
            | exact (by omega : False).elim)
        · rw [V2 j (by omega)]
          simp only [orb, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false]
          rcases m4 (j - (tot w + a)) with m|m|m|m <;> first
          | exact Or.inl ⟨by omega, by omega⟩
          | exact Or.inr (Or.inl ⟨by omega, by omega⟩)
          | exact Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩))
          | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega⟩)))
          | exact Or.inr (Or.inr (Or.inr (Or.inr (⟨by omega, by omega⟩))))
  obtain ⟨I0, I⟩ := key
  intro j
  have r0 := I j
  have c : j = 0 ∨ j ≠ 0 := Nat.eq_zero_or_pos j |>.imp id (fun h => by omega)
  revert r0
  generalize rst .flat w.reverse (j+1) = o
  generalize rst .flat w.reverse (j-1) = y
  generalize rst .flat w.reverse (j-2) = z
  rcases c with c|c
  · subst c; rw [I0]; exact fun r0 => pv2 (Or.inl ⟨rfl, rfl⟩) r0
  · exact fun r0 => pv2 (Or.inr c) r0
end RneFree
