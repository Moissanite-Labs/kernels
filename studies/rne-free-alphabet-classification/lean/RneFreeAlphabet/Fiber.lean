import RneFreeAlphabet.Series
/-! # Exact size of every collision class over {a,2a}, a odd -/
namespace RneFree.Double

def ch : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => 0
  | s+1, k+1 => ch s k + ch s (k+1)

theorem Has.none {P : W → Prop} (h : ∀ w, ¬ P w) : Has P 0 :=
  ⟨[], List.nodup_nil, rfl, fun w => ⟨(fun i => by cases i), (fun p => (h w p).elim)⟩⟩

theorem Has.single {P : W → Prop} (h : ∀ w, P w ↔ w = []) : Has P 1 :=
  ⟨[[]], List.pairwise_singleton _ _, rfl, fun w => List.mem_singleton.trans (h w).symm⟩

/-- spellings u of the reduced word v that save exactly k letters -/
def Sp (a : Nat) (p : Mode) (v : W) (k : Nat) (u : W) : Prop :=
  In (Pair a) u ∧ norm a p u = v ∧ u.length + k = v.length

theorem ch_zero (s : Nat) : ch s 0 = 1 := by cases s <;> rfl

/-- keeping the first letter -/
theorem keep {a : Nat} (p : Mode) (x : Nat) (v : W) (k : Nat) (hx : Pair a x) (nl : ¬ (x = 2 * a ∧ J a p)) (u : W) :
    Sp a p (x :: v) k (x :: u) ↔ Sp a (adv p x) v k u := by
  unfold Sp
  rw [norm, ite_eq_right nl, List.length_cons, List.length_cons]
  constructor
  · rintro ⟨i, e, l⟩
    exact ⟨fun y h => i y (List.mem_cons_of_mem _ h), (List.cons.inj e).2, by omega⟩
  · rintro ⟨i, e, l⟩
    exact ⟨in_cons hx i, by rw [e], by omega⟩

/-- every class: the reduced word v with s slots has exactly C(s,k) spellings of length |v|-k -/
theorem fiber {a : Nat} (odd : a % 2 = 1) (n : Nat) : ∀ (p : Mode) (v : W) (k : Nat), v.length ≤ n → Reduced a p v →
    Has (Sp a p v k) (ch (slots a p v) k) := by
  have nilcase : ∀ p k, Has (Sp a p [] k) (ch (slots a p []) k) := by
    intro p k
    have only : ∀ u : W, u.length + k = 0 → u = [] ∧ k = 0 := by
      intro u h
      cases u with
      | nil => rw [List.length_nil] at h; exact ⟨rfl, by omega⟩
      | cons x u => rw [List.length_cons] at h; exfalso; omega
    cases k with
    | zero =>
      apply Has.single
      intro u
      constructor
      · rintro ⟨_, _, l⟩; exact (only u l).1
      · rintro rfl; exact ⟨in_nil _, rfl, rfl⟩
    | succ k =>
      apply Has.none
      rintro u ⟨_, _, l⟩
      have := (only u l).2; omega
  induction n with
  | zero =>
    intro p v k l r
    cases v with
    | nil => exact nilcase p k
    | cons x v => rw [List.length_cons] at l; exfalso; omega
  | succ n ih =>
    intro p v k l r
    cases v with
    | nil => exact nilcase p k
    | cons x v =>
      rw [List.length_cons] at l
      have r0 := r
      rw [Reduced] at r
      have px : Pair a x := r.1.elim Or.inl fun h => Or.inr h.1
      have nl : ¬ (x = 2 * a ∧ J a p) := by
        intro h; rcases r.1 with e | e
        · have := h.1; omega
        · exact e.2 h.2
      have tail := (ih (adv p x) v k (by omega) r.2).pre x
      by_cases sl : J a p ∧ x = a ∧ v.head? = some a
      · -- a slot: the first two letters may be one long letter
        obtain ⟨j, rfl, hd⟩ := sl
        cases v with
        | nil => cases hd
        | cons y v =>
          have ey : y = x := Option.some.inj hd
          subst ey
          have r2 := r.2
          rw [Reduced, (phase j).1] at r2
          rw [List.length_cons] at l
          have s1 : slots y (adv p y) (y :: v) = slots y (adv p (2*y)) v := by
            rw [slots, bonus, ite_eq_right (fun d => disjoint j d.1), (phase j).1, Nat.add_zero]
          have s2 : slots y p (y :: y :: v) = slots y (adv p (2*y)) v + 1 := by
            rw [slots, bonus, ite_eq_left ⟨j, rfl, rfl⟩, s1]
          rw [s1] at tail
          rw [s2]
          -- shape of a spelling
          have shape : ∀ u, Sp y p (y :: y :: v) k u ↔ Pre y (Sp y (adv p y) (y :: v) k) u ∨
              ∃ m, k = m + 1 ∧ Pre (2*y) (Sp y (adv p (2*y)) v m) u := by
            intro u
            constructor
            · intro h
              cases u with
              | nil => have := h.2.1; rw [norm] at this; cases this
              | cons z u =>
                rcases h.1 z List.mem_cons_self with e | e
                · subst e; exact Or.inl ⟨u, (keep p z _ k px nl u).mp h, rfl⟩
                · subst e
                  obtain ⟨i, e, q⟩ := h
                  rw [norm, ite_eq_left ⟨rfl, j⟩] at e
                  have e' := (List.cons.inj (List.cons.inj e).2).2
                  have b := (bounds y (adv p (2*y)) u).1
                  rw [e'] at b
                  rw [List.length_cons, List.length_cons, List.length_cons] at q
                  exact Or.inr ⟨k - 1, by omega, u, ⟨fun w h => i w (List.mem_cons_of_mem _ h), e', by omega⟩, rfl⟩
            · rintro (⟨t, h, rfl⟩ | ⟨m, rfl, t, ⟨i, e, q⟩, rfl⟩)
              · exact (keep p y _ k px nl t).mpr h
              · refine ⟨in_cons (Or.inr rfl) i, by rw [norm, ite_eq_left ⟨rfl, j⟩, e], ?_⟩
                rw [List.length_cons, List.length_cons, List.length_cons]; omega
          cases k with
          | zero =>
            rw [ch_zero]; rw [ch_zero] at tail
            apply tail.cast
            intro u
            rw [shape]
            refine ⟨fun h => ?_, Or.inl⟩
            rcases h with h | ⟨m, e, _⟩
            · exact h
            · cases e
          | succ k =>
            have long := (ih (adv p (2*y)) v k (by omega) r2.2).pre (2*y)
            rw [ch, Nat.add_comm (ch _ k)]
            refine tail.join long ?_ ?_
            · rintro _ ⟨u, _, rfl⟩ ⟨t, _, e⟩
              have := (List.cons.inj e).1; omega
            · intro u
              rw [shape]
              constructor
              · rintro (h | ⟨m, e, h⟩)
                · exact Or.inl h
                · have : m = k := by omega
                  subst this; exact Or.inr h
              · rintro (h | h)
                · exact Or.inl h
                · exact Or.inr ⟨k, rfl, h⟩
      · -- no slot: the first letter is forced
        have s1 : slots a p (x :: v) = slots a (adv p x) v := by rw [slots, bonus, ite_eq_right sl, Nat.add_zero]
        rw [s1]
        apply tail.cast
        intro u
        constructor
        · intro h
          cases u with
          | nil => have := h.2.1; rw [norm] at this; cases this
          | cons z u =>
            have zx : z = x := by
              have e := h.2.1
              rw [norm] at e
              by_cases q : z = 2 * a ∧ J a p
              · exfalso
                rw [ite_eq_left q] at e
                have e1 := (List.cons.inj e).1
                have e2 := (List.cons.inj e).2
                exact sl ⟨q.2, e1.symm, by rw [← e2]; rfl⟩
              · rw [ite_eq_right q] at e; exact (List.cons.inj e).1
            subst zx
            exact ⟨u, (keep p z _ k px nl u).mp h, rfl⟩
        · rintro ⟨t, h, rfl⟩
          exact (keep p x _ k px nl t).mpr h

/-- in terms of serial maps: the collision class of w at its own length has C(s,k) members -/
theorem class_size {a : Nat} (odd : a % 2 = 1) (w : W) (iw : In (Pair a) w) :
    Has (fun u => In (Pair a) u ∧ u.length = w.length ∧ Same u.reverse w.reverse)
      (ch (slots a .flat (norm a .flat w)) ((norm a .flat w).length - w.length)) := by
  have b := (bounds a .flat w).1
  apply (fiber odd _ .flat (norm a .flat w) ((norm a .flat w).length - w.length) (Nat.le_refl _) (reduced iw _)).cast
  intro u
  have key : In (Pair a) u → (Same u.reverse w.reverse ↔ norm a .flat u = norm a .flat w) := by
    intro iu
    have t := same_iff odd u.reverse w.reverse (by rw [List.reverse_reverse]; exact iu) (by rw [List.reverse_reverse]; exact iw)
    rwa [List.reverse_reverse, List.reverse_reverse] at t
  constructor
  · rintro ⟨i, l, s⟩; exact ⟨i, (key i).mp s, by omega⟩
  · rintro ⟨i, e, l⟩; exact ⟨i, by omega, (key i).mpr e⟩

/-! ### Sharp peak: s slots need length at least 1+3s, and that is attained -/

theorem room {a : Nat} (odd : a % 2 = 1) (n : Nat) : ∀ (p : Mode) (v : W), v.length ≤ n → Reduced a p v →
    (J a p → 3 * slots a p v ≤ v.length + 1) ∧ (¬ J a p → p ≠ .flat → 3 * slots a p v ≤ v.length) ∧
    (p = .flat → slots a p v = 0 ∨ 3 * slots a p v + 1 ≤ v.length) := by
  induction n with
  | zero =>
    intro p v l _
    cases v with
    | nil => rw [slots, List.length_nil]; exact ⟨fun _ => by omega, fun _ _ => by omega, fun _ => Or.inl rfl⟩
    | cons x v => rw [List.length_cons] at l; omega
  | succ n ih =>
    intro p v l r
    cases v with
    | nil => rw [slots, List.length_nil]; exact ⟨fun _ => by omega, fun _ _ => by omega, fun _ => Or.inl rfl⟩
    | cons x v =>
      rw [List.length_cons] at l
      rw [Reduced] at r
      have I := ih (adv p x) v (by omega) r.2
      -- the phase after a is never J and never flat
      have ha : ¬ J a (adv p a) ∧ adv p a ≠ .flat := by
        have c : a % 4 = 1 ∨ a % 4 = 3 := by omega
        rcases c with m | m
        · rw [adv1 _ m]; exact ⟨fun h => h.elim (fun q => by cases q.1) (fun q => by omega), fun h => by cases h⟩
        · rw [adv3 _ m]; exact ⟨fun h => h.elim (fun q => by omega) (fun q => by cases q.1), fun h => by cases h⟩
      by_cases j : J a p
      · have xa : x = a := r.1.elim id fun h => (h.2 j).elim
        subst xa
        have pf : p ≠ .flat := by rintro rfl; exact j.elim (fun q => by cases q.1) (fun q => by cases q.1)
        refine ⟨fun _ => ?_, fun h => (h j).elim, fun h => (pf h).elim⟩
        cases v with
        | nil =>
          rw [slots, bonus, ite_eq_right (fun d => by cases d.2.2), slots, List.length_cons]; omega
        | cons y v =>
          rw [List.length_cons] at l
          have t := I.2.1 ha.1 ha.2
          rw [List.length_cons] at t
          by_cases hy : y = x
          · subst hy
            have r2 := r.2
            rw [Reduced, (phase j).1] at r2
            have I2 := ih (adv p (2*y)) v (by omega) r2.2
            have e : adv p (2*y) = adv p y ∨ True := Or.inr trivial
            have nj : ¬ J y (adv p (2*y)) ∧ adv p (2*y) ≠ .flat := by
              rw [← (phase j).1]
              have c : y % 4 = 1 ∨ y % 4 = 3 := by omega
              rcases c with m | m
              · rw [adv1 _ m]; exact ⟨fun h => h.elim (fun q => by cases q.1) (fun q => by omega), fun h => by cases h⟩
              · rw [adv3 _ m]; exact ⟨fun h => h.elim (fun q => by omega) (fun q => by cases q.1), fun h => by cases h⟩
            have u := I2.2.1 nj.1 nj.2
            rw [slots, bonus, ite_eq_left ⟨j, rfl, rfl⟩, slots, bonus, ite_eq_right (fun d => disjoint j d.1),
              (phase j).1, List.length_cons, List.length_cons]
            omega
          · have nb : ¬ (J x p ∧ x = x ∧ (y :: v).head? = some x) := fun d => hy (Option.some.inj d.2.2)
            rw [slots, bonus, ite_eq_right nb, List.length_cons, List.length_cons]; omega
      · have nb : ¬ (J a p ∧ x = a ∧ v.head? = some a) := fun d => j d.1
        rw [slots, bonus, ite_eq_right nb, List.length_cons, Nat.add_zero]
        refine ⟨fun h => (j h).elim, fun _ pf => ?_, fun pf => ?_⟩
        · rcases r.1 with e | ⟨e, _⟩
          · subst e; have := I.2.1 ha.1 ha.2; omega
          · by_cases jj : J a (adv p x)
            · have := I.1 jj; omega
            · have nf : adv p x ≠ .flat := by
                have m : x % 4 = 2 := by omega
                cases p with
                | flat => exact (pf rfl).elim
                | up => rw [adv2u m]; exact fun h => by cases h
                | down => rw [adv2d m]; exact fun h => by cases h
              have := I.2.1 jj nf; omega
        · subst pf
          rcases r.1 with e | ⟨e, _⟩
          · subst e; have := I.2.1 ha.1 ha.2; omega
          · have f : adv .flat x = .flat := by
              have m : x % 4 = 2 := by omega
              unfold adv; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left m]
            have := I.2.2 f; omega

/-- upper bound: a class at length n is C(s,k) for a feasible pair s,k -/
theorem peak_bound {a : Nat} (odd : a % 2 = 1) (w : W) (iw : In (Pair a) w) (w0 : w ≠ []) :
    ∃ s k, k ≤ s ∧ 1 + 3 * s ≤ w.length + k ∧
      Has (fun u => In (Pair a) u ∧ u.length = w.length ∧ Same u.reverse w.reverse) (ch s k) := by
  have b := bounds a .flat w
  have r := (room odd _ .flat (norm a .flat w) (Nat.le_refl _) (reduced iw _)).2.2 rfl
  have l : 0 < w.length := List.length_pos_iff.mpr w0
  exact ⟨_, _, by omega, by rcases r with r | r <;> omega, class_size odd w iw⟩

def trip (a : Nat) : Nat → W → W
  | 0, t => t
  | s+1, t => 2*a :: a :: a :: trip a s t
def ones (a : Nat) : Nat → W
  | 0 => []
  | m+1 => a :: ones a m

/-- every feasible pair is attained -/
theorem peak_sharp {a : Nat} (odd : a % 2 = 1) (n s k : Nat) (ks : k ≤ s) (fit : 1 + 3 * s ≤ n + k) :
    ∃ w, In (Pair a) w ∧ w.length = n ∧
      Has (fun u => In (Pair a) u ∧ u.length = n ∧ Same u.reverse w.reverse) (ch s k) := by
  have c : a % 4 = 1 ∨ a % 4 = 3 := by omega
  have m2 : (2 * a) % 4 = 2 := by omega
  -- H is a fixed point of a, 2a leads to J
  obtain ⟨H, h0, hh, nj, jj⟩ : ∃ H, adv .flat a = H ∧ adv H a = H ∧ ¬ J a H ∧ J a (adv H (2*a)) := by
    rcases c with m | m
    · refine ⟨.up, adv1 _ m, adv1 _ m, ?_, ?_⟩
      · exact fun h => h.elim (fun q => by cases q.1) (fun q => by omega)
      · rw [adv2u m2]; exact Or.inl ⟨rfl, m⟩
    · refine ⟨.down, adv3 _ m, adv3 _ m, ?_, ?_⟩
      · exact fun h => h.elim (fun q => by omega) (fun q => by cases q.1)
      · rw [adv2d m2]; exact Or.inr ⟨rfl, m⟩
  have back : adv (adv H (2*a)) a = H := by
    rcases c with m | m
    · rw [adv1 _ m, ← hh, adv1 _ m]
    · rw [adv3 _ m, ← hh, adv3 _ m]
  have one : ∀ m, Reduced a H (ones a m) ∧ slots a H (ones a m) = 0 ∧ (ones a m).length = m := by
    intro m; induction m with
    | zero => exact ⟨trivial, rfl, rfl⟩
    | succ m ih =>
      refine ⟨?_, ?_, ?_⟩
      · rw [ones, Reduced, hh]; exact ⟨Or.inl rfl, ih.1⟩
      · rw [ones, slots, bonus, ite_eq_right (fun d => nj d.1), hh, ih.2.1]
      · rw [ones, List.length_cons, ih.2.2]
  have tri : ∀ s m, Reduced a H (trip a s (ones a m)) ∧ slots a H (trip a s (ones a m)) = s ∧
      (trip a s (ones a m)).length = 3 * s + m := by
    intro s m; induction s with
    | zero => rw [trip]; exact ⟨(one m).1, (one m).2.1, by rw [(one m).2.2]; omega⟩
    | succ s ih =>
      refine ⟨?_, ?_, ?_⟩
      · rw [trip, Reduced, Reduced, Reduced, back, hh]
        exact ⟨Or.inr ⟨rfl, nj⟩, Or.inl rfl, Or.inl rfl, ih.1⟩
      · rw [trip, slots, slots, slots, back, hh, ih.2.1, bonus, bonus, bonus, ite_eq_right (fun d => nj d.1),
          ite_eq_left ⟨jj, rfl, rfl⟩, ite_eq_right (fun d => nj d.1)]
      · rw [trip, List.length_cons, List.length_cons, List.length_cons, ih.2.2]; omega
  have T := tri s (n + k - 1 - 3 * s)
  have red : Reduced a .flat (a :: trip a s (ones a (n + k - 1 - 3 * s))) := by
    rw [Reduced, h0]; exact ⟨Or.inl rfl, T.1⟩
  have nf : ¬ J a .flat := fun h => h.elim (fun q => by cases q.1) (fun q => by cases q.1)
  have sl : slots a .flat (a :: trip a s (ones a (n + k - 1 - 3 * s))) = s := by
    rw [slots, bonus, ite_eq_right (fun d => nf d.1), h0, T.2.1, Nat.add_zero]
  have len : (a :: trip a s (ones a (n + k - 1 - 3 * s))).length = n + k := by
    rw [List.length_cons, T.2.2]; omega
  obtain ⟨w, iw, e, q⟩ := spell odd _ .flat _ (Nat.le_refl _) red k (by rw [sl]; exact ks)
  have t := class_size odd w iw
  have wn : w.length = n := by omega
  rw [e, sl, len, wn, show n + k - n = k by omega] at t
  exact ⟨w, iw, wn, t⟩

theorem peak32 : ch 13 8 = 1287 := by decide +kernel
end RneFree.Double
