import RneFreeAlphabet.Decode
/-! Arithmetic of silent paths, per residue class. -/
namespace RneFree

/-- one nonzero residue r, at most one multiple of four -/
def Q1 (r : Nat) (p : Mode) : Prop := (r = 1 → p ≠ .down) ∧ (r = 3 → p ≠ .up) ∧ (r = 2 → p = .flat)

theorem path1 (A : Nat → Prop) (r : Nat)
    (cls : ∀ a, A a → a % 4 = 0 ∨ a % 4 = r) (uz : ∀ a b, A a → A b → a % 4 = 0 → b % 4 = 0 → a = b)
    (p : Mode) (q1 : Q1 r p) (pre : List Nat) (s : Nat) (hs : s % 4 = 0) (ip : In A pre)
    (h : Path p s p pre) :
    ex p pre = p ∧ (tot pre = 0 ∨ ∃ z k, A z ∧ z % 4 = 0 ∧ tot pre = k * z) := by
  induction pre generalizing s with
  | nil => exact ⟨rfl, Or.inl rfl⟩
  | cons a pre ih =>
    have ha := ip a List.mem_cons_self
    have sil : Sil p a := by
      have := h.1; unfold Sil; rw [this]; cases p <;> simp only [orb] <;> omega
    have a0 : a % 4 = 0 := by
      rcases cls a ha with c|c
      · exact c
      · rcases (sil_iff p a).mp sil with x|⟨x,y⟩|⟨x,y⟩
        · exact x
        · exact absurd x (q1.2.1 (by omega))
        · exact absurd x (q1.1 (by omega))
    have h2 := h.2
    rw [adv0 _ a0] at h2
    obtain ⟨e, t⟩ := ih (s + a) (by omega) (fun x hx => ip x (List.mem_cons_of_mem _ hx)) h2
    refine ⟨by simp only [ex, adv0 _ a0, e], Or.inr ?_⟩
    simp only [tot]
    rcases t with t|⟨z, k, hz, z0, t⟩
    · exact ⟨a, 1, ha, a0, by omega⟩
    · have := uz a z ha hz a0 z0; subst this
      exact ⟨a, k+1, ha, a0, by rw [t, Nat.succ_mul]; omega⟩

theorem decode1 (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) (r : Nat)
    (hr : r = 1 ∨ r = 2 ∨ r = 3) (cls : ∀ a, A a → a % 4 = 0 ∨ a % 4 = r)
    (u v : List Nat) (iu : In A u) (iv : In A v) (T : tot u = tot v)
    (S : ∀ j, rst .flat u j = rst .flat v j) : u = v := by
  have uz : ∀ a b, A a → A b → a % 4 = 0 → b % 4 = 0 → a = b := by
    intro a b ha hb a0 b0
    by_cases n : a = b
    · exact n
    · exact (NP (.f1 a b ha hb n a0 b0)).elim
  have silz : ∀ p a, Q1 r p → A a → Sil p a → a % 4 = 0 := by
    intro p a q1 ha s
    rcases cls a ha with c|c
    · exact c
    · rcases (sil_iff p a).mp s with x|⟨x,_⟩|⟨x,_⟩
      · exact x
      · exact absurd x (q1.2.1 (by omega))
      · exact absurd x (q1.1 (by omega))
  refine decode A pos (Q1 r) ?_ ?_ ?_ u v .flat ⟨by simp, by simp, by simp⟩ iu iv T S
  · intro p a q1 ha
    rcases cls a ha with c|c
    · rw [adv0 _ c]; exact q1
    · rcases hr with h|h|h
      · subst h; rw [adv1 _ c]; exact ⟨by simp, by simp, by simp⟩
      · subst h; rw [q1.2.2 rfl, adv2f c]; exact ⟨by simp, by simp, by simp⟩
      · subst h; rw [adv3 _ c]; exact ⟨by simp, by simp, by simp⟩
  · intro p a b q1 ha hb sa sb
    exact uz a b ha hb (silz p a q1 ha sa) (silz p b q1 hb sb)
  · intro p b pre c q1 hb ip hc tp h e x
    obtain ⟨ep, t|⟨z, k, hz, z0, t⟩⟩ := path1 A r cls uz p q1 pre 0 rfl ip h
    · omega
    · have km : k * z % 4 = 0 := by rw [Nat.mul_mod, z0]; simp
      by_cases c0 : c % 4 = 0
      · have := uz c b hc hb c0 (by omega); omega
      · exact NP (.f2 z c b hz hc hb (by omega) z0 c0 (by rw [← e, t, Nat.add_comm _ c, Nat.add_mul_mod_self_right]))

/-- no multiple of four, at most one letter per odd class -/
theorem path2u (A : Nat → Prop) (nz : ∀ a, A a → a % 4 ≠ 0)
    (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b)
    (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b) (pre : List Nat) :
    ∀ (s : Nat) (q : Mode), In A pre → Path .up s q pre →
    ((q = .up ∧ (s = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s = k * (u + d))) ∨
     (q = .down ∧ ∃ d, A d ∧ d % 4 = 3 ∧ (s = d ∨ ∃ u k, A u ∧ u % 4 = 1 ∧ s = k * (u + d) + d))) →
    (let q' := ex q pre; let s' := s + tot pre
     (q' = .up ∧ (s' = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s' = k * (u + d))) ∨
     (q' = .down ∧ ∃ d, A d ∧ d % 4 = 3 ∧ (s' = d ∨ ∃ u k, A u ∧ u % 4 = 1 ∧ s' = k * (u + d) + d))) := by
  induction pre with
  | nil => intro s q _ _ h; exact h
  | cons a pre ih =>
    intro s q ip h inv
    have ha := ip a List.mem_cons_self
    have na := nz a ha
    have step := ih (s + a) (adv q a) (fun x hx => ip x (List.mem_cons_of_mem _ hx)) h.2 ?_
    · simp only [ex, tot]; rwa [Nat.add_assoc] at step
    have h1 := h.1
    rcases inv with ⟨hq, hs⟩|⟨hq, d, hd, d3, hs⟩
    · subst hq
      have s4 : s % 4 = 0 := by
        rcases hs with hs|⟨u, d, k, _, _, u1, d3, hs⟩
        · omega
        · rw [hs]; exact km4 u d k u1 d3
      have a3 : a % 4 = 3 := by
        clear hs
        rcases m4 a with x|x|x|x
        · omega
        · rw [adv1 _ x] at h1; simp only [orb] at h1; omega
        · rw [adv2u x] at h1; simp only [orb] at h1; omega
        · exact x
      refine Or.inr ⟨adv3 _ a3, a, ha, a3, ?_⟩
      rcases hs with hs|⟨u, d, k, hu, hd, u1, d3, hs⟩
      · left; omega
      · right; have := ud d a hd ha d3 a3; subst this; exact ⟨u, k, hu, u1, by omega⟩
    · subst hq
      have s4 : s % 4 = 3 := by
        rcases hs with hs|⟨u, k, _, u1, hs⟩
        · omega
        · have := km4 u d k u1 d3; omega
      have a1 : a % 4 = 1 := by
        clear hs
        rcases m4 a with x|x|x|x
        · omega
        · exact x
        · rw [adv2d x] at h1; simp only [orb] at h1; omega
        · rw [adv3 _ x] at h1; simp only [orb] at h1; omega
      refine Or.inl ⟨adv1 _ a1, Or.inr ?_⟩
      rcases hs with hs|⟨u, k, hu, u1, hs⟩
      · exact ⟨a, d, 1, ha, hd, a1, d3, by omega⟩
      · have := uu u a hu ha u1 a1; subst this
        exact ⟨u, d, k+1, hu, hd, u1, d3, by rw [Nat.succ_mul]; omega⟩

theorem path2d (A : Nat → Prop) (nz : ∀ a, A a → a % 4 ≠ 0)
    (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b)
    (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b) (pre : List Nat) :
    ∀ (s : Nat) (q : Mode), In A pre → Path .down s q pre →
    ((q = .down ∧ (s = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s = k * (u + d))) ∨
     (q = .up ∧ ∃ u, A u ∧ u % 4 = 1 ∧ (s = u ∨ ∃ d k, A d ∧ d % 4 = 3 ∧ s = k * (u + d) + u))) →
    (let q' := ex q pre; let s' := s + tot pre
     (q' = .down ∧ (s' = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s' = k * (u + d))) ∨
     (q' = .up ∧ ∃ u, A u ∧ u % 4 = 1 ∧ (s' = u ∨ ∃ d k, A d ∧ d % 4 = 3 ∧ s' = k * (u + d) + u))) := by
  induction pre with
  | nil => intro s q _ _ h; exact h
  | cons a pre ih =>
    intro s q ip h inv
    have ha := ip a List.mem_cons_self
    have na := nz a ha
    have step := ih (s + a) (adv q a) (fun x hx => ip x (List.mem_cons_of_mem _ hx)) h.2 ?_
    · simp only [ex, tot]; rwa [Nat.add_assoc] at step
    have h1 := h.1
    rcases inv with ⟨hq, hs⟩|⟨hq, u, hu, u1, hs⟩
    · subst hq
      have s4 : s % 4 = 0 := by
        rcases hs with hs|⟨u, d, k, _, _, u1, d3, hs⟩
        · omega
        · rw [hs]; exact km4 u d k u1 d3
      have a1 : a % 4 = 1 := by
        clear hs
        rcases m4 a with x|x|x|x
        · omega
        · exact x
        · rw [adv2d x] at h1; simp only [orb] at h1; omega
        · rw [adv3 _ x] at h1; simp only [orb] at h1; omega
      refine Or.inr ⟨adv1 _ a1, a, ha, a1, ?_⟩
      rcases hs with hs|⟨u, d, k, hu, hd, u1, d3, hs⟩
      · left; omega
      · right; have := uu u a hu ha u1 a1; subst this; exact ⟨d, k, hd, d3, by omega⟩
    · subst hq
      have s4 : s % 4 = 1 := by
        rcases hs with hs|⟨d, k, _, d3, hs⟩
        · omega
        · have := km4 u d k u1 d3; omega
      have a3 : a % 4 = 3 := by
        clear hs
        rcases m4 a with x|x|x|x
        · omega
        · rw [adv1 _ x] at h1; simp only [orb] at h1; omega
        · rw [adv2u x] at h1; simp only [orb] at h1; omega
        · exact x
      refine Or.inl ⟨adv3 _ a3, Or.inr ?_⟩
      rcases hs with hs|⟨d, k, hd, d3, hs⟩
      · exact ⟨u, a, 1, hu, ha, u1, a3, by omega⟩
      · have := ud d a hd ha d3 a3; subst this
        exact ⟨u, d, k+1, hu, hd, u1, d3, by rw [Nat.succ_mul]; omega⟩

theorem adv_eq_up (p : Mode) (a : Nat) (h : a % 4 ≠ 0) :
    adv p a = .up ↔ a % 4 = 1 ∨ (a % 4 = 2 ∧ p = .down) := by
  rcases m4 a with x|x|x|x <;> cases p <;> simp [adv, x] <;> omega
theorem adv_eq_down (p : Mode) (a : Nat) (h : a % 4 ≠ 0) :
    adv p a = .down ↔ a % 4 = 3 ∨ (a % 4 = 2 ∧ p = .up) := by
  rcases m4 a with x|x|x|x <;> cases p <;> simp [adv, x] <;> omega

theorem decode2 (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A)
    (nz : ∀ a, A a → a % 4 ≠ 0)
    (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b)
    (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b)
    (u v : List Nat) (iu : In A u) (iv : In A v) (T : tot u = tot v)
    (S : ∀ j, rst .flat u j = rst .flat v j) : u = v := by
  refine decode A pos (fun _ => True) (fun _ _ _ _ => trivial) ?_ ?_ u v .flat trivial iu iv T S
  · intro p a b _ ha hb sa sb
    have na := nz a ha
    have nb := nz b hb
    rcases (sil_iff p a).mp sa with x|⟨x,y⟩|⟨x,y⟩ <;> rcases (sil_iff p b).mp sb with x'|⟨x',y'⟩|⟨x',y'⟩ <;>
      first | omega | exact ud a b ha hb y y' | exact uu a b ha hb y y' | (rw [x] at x'; cases x')
  · intro p b pre c _ hb ip hc tp h e x
    have nc := nz c hc
    have nb := nz b hb
    cases p with
    | flat =>
      cases pre with
      | nil => simp [tot] at tp
      | cons a pre =>
        have h1 := h.1
        have na := nz a (ip a List.mem_cons_self)
        rcases m4 a with y|y|y|y
        · omega
        · rw [adv1 _ y] at h1; simp only [orb] at h1; omega
        · rw [adv2f y] at h1; simp only [orb] at h1; omega
        · rw [adv3 _ y] at h1; simp only [orb] at h1; omega
    | up =>
      have R := path2u A nz uu ud pre 0 .up ip h (Or.inl ⟨rfl, Or.inl rfl⟩)
      simp only [Nat.zero_add] at R
      rcases R with ⟨q, t|⟨u, d, k, hu, hd, u1, d3, t⟩⟩|⟨q, d, hd, d3, t⟩
      · omega
      · have km := km4 u d k u1 d3
        have m : c % 4 = b % 4 := by omega
        have ne : c ≠ b := by omega
        rcases m4 c with y|y|y|y
        · omega
        · exact ne (uu c b hc hb y (by omega))
        · exact NP (.f7 u d c b hu hd hc hb u1 d3 y (by omega) ne
            (by rw [← e, t, Nat.add_comm _ c, Nat.add_mul_mod_self_right]))
        · exact ne (ud c b hc hb y (by omega))
      · have t3 : tot pre % 4 = 3 := by
          rcases t with t|⟨u, k, _, u1, t⟩
          · omega
          · have := km4 u d k u1 d3; omega
        rw [q] at x
        rcases m4 c with y|y|y|y
        · clear t; omega
        · clear t; omega
        · -- b = path + d + c with c = 2 mod 4, so b is the letter of class 1
          have b1 : b % 4 = 1 := by clear t; omega
          refine NP (.f6 b d c hb hd hc b1 d3 y (Or.inl ?_))
          rcases t with t|⟨u, k, hu, u1, t⟩
          · have : 2 * b = c + (b + d) := by omega
            rw [this, Nat.add_mod_right]
          · have := uu u b hu hb u1 b1; subst this
            cases k with
            | zero =>
              have : 2 * u = c + (u + d) := by omega
              rw [this, Nat.add_mod_right]
            | succ k => rw [Nat.succ_mul] at t; omega
        · have := ud c d hc hd y d3; subst this
          have b2 : b % 4 = 2 := by clear t; omega
          rcases t with t|⟨u, k, hu, u1, t⟩
          · exact NP (.f5 c hc (by rw [show 2 * c = b by omega]; exact hb) (by omega))
          · refine NP (.f6 u c b hu hc hb u1 y b2 (Or.inr ?_))
            rw [show b = 2 * c + k * (u + c) by omega, Nat.add_mul_mod_self_right]
    | down =>
      have R := path2d A nz uu ud pre 0 .down ip h (Or.inl ⟨rfl, Or.inl rfl⟩)
      simp only [Nat.zero_add] at R
      rcases R with ⟨q, t|⟨u, d, k, hu, hd, u1, d3, t⟩⟩|⟨q, u, hu, u1, t⟩
      · omega
      · have km := km4 u d k u1 d3
        have m : c % 4 = b % 4 := by omega
        have ne : c ≠ b := by omega
        rcases m4 c with y|y|y|y
        · omega
        · exact ne (uu c b hc hb y (by omega))
        · exact NP (.f7 u d c b hu hd hc hb u1 d3 y (by omega) ne
            (by rw [← e, t, Nat.add_comm _ c, Nat.add_mul_mod_self_right]))
        · exact ne (ud c b hc hb y (by omega))
      · have t1 : tot pre % 4 = 1 := by
          rcases t with t|⟨d, k, _, d3, t⟩
          · omega
          · have := km4 u d k u1 d3; omega
        rcases m4 c with y|y|y|y
        · clear t; omega
        · have := uu c u hc hu y u1; subst this
          have b2 : b % 4 = 2 := by clear t; omega
          rcases t with t|⟨d, k, hd, d3, t⟩
          · exact NP (.f5 c hc (by rw [show 2 * c = b by omega]; exact hb) (by omega))
          · refine NP (.f6 c d b hc hd hb y d3 b2 (Or.inl ?_))
            rw [show b = 2 * c + k * (c + d) by omega, Nat.add_mul_mod_self_right]
        · have b3 : b % 4 = 3 := by clear t; omega
          refine NP (.f6 u b c hu hb hc u1 b3 y (Or.inr ?_))
          rcases t with t|⟨d, k, hd, d3, t⟩
          · have : 2 * b = c + (u + b) := by omega
            rw [this, Nat.add_mod_right]
          · have := ud d b hd hb d3 b3; subst this
            cases k with
            | zero =>
              have : 2 * d = c + (u + d) := by omega
              rw [this, Nat.add_mod_right]
            | succ k => rw [Nat.succ_mul] at t; omega
        · clear t; omega
end RneFree
