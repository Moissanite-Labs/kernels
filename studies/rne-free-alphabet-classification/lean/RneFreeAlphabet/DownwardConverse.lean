import RneFreeAlphabet.Downward
/-! Converse: each pattern gives two different equal-length words with the same serial map. -/
namespace RneFree.Neg

def NSame (w v : List Nat) : Prop := ∀ x : Int, Legal x → nrun w x = nrun v x

/-- seeds reachable after an odd letter -/
def Good (x : Int) : Prop := x ≤ 0 ∨ x % 4 = 0

theorem nrun_app (w v : List Nat) (x : Int) : nrun (w ++ v) x = nrun v (nrun w x) := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih _

theorem good_odd (o : Nat) (ho : o % 2 = 1) (x : Int) (h : Legal x) : Good (R (x - o)) := by
  have := R_cases (x - o); unfold Good; unfold Legal at h; omega

theorem legal_R (x : Int) : Legal (R x) := by have := R_cases x; unfold Legal; omega

theorem legal_run (w : List Nat) (x : Int) (h : Legal x) : Legal (nrun w x) := by
  induction w generalizing x with
  | nil => exact h
  | cons a w ih => exact ih _ (legal_R _)

theorem good_legal {x : Int} (h : Good x) : Legal x := by unfold Good at h; unfold Legal; omega

/-- equality on reachable seeds -/
def Eg (l r : List Nat) : Prop := ∀ x, Good x → nrun l x = nrun r x

theorem eg_of_cor (l r : List Nat) (t : tot l = tot r) (h : ∀ x : Int, 0 < x → x % 4 = 0 → cor l x = cor r x) : Eg l r := by
  intro x g
  by_cases p : 0 < x
  · have := h x p (by unfold Good at g; omega)
    unfold cor at this; omega
  · rw [nrun_low _ _ (by omega), nrun_low _ _ (by omega)]; omega

theorem zero_rep (u k : Nat) (hu : u % 4 = 1) (w : List Nat) (x : Int) (hx : x % 4 = 0) :
    cor (rep k [u, 3] ++ w) x = cor w (x - (k * (u + 3) : Nat)) := by
  induction k generalizing x with
  | zero => simp only [rep, List.nil_append, Nat.zero_mul]; congr 1; omega
  | succ k ih =>
    rw [rep, List.append_assoc]
    show cor (u :: 3 :: (rep k [u,3] ++ w)) x = _
    rw [cor_cons, cor_cons]
    have q : (k+1) * (u+3) = k * (u+3) + (u+3) := Nat.succ_mul _ _
    by_cases l : x ≤ u
    · rw [R_nonpos (x - u) (by omega), R_nonpos _ (by omega), cor_low _ _ (by omega), cor_low _ _ (by omega)]; omega
    · rw [R_3 (x - u) (by omega) (by omega), R_1 _ (by omega) (by omega), ih _ (by omega), q]
      have e : x - ↑u + 1 - ((3:Nat):Int) - 1 - ((k * (u+3) : Nat):Int) = x - ((k * (u+3) + (u+3) : Nat):Int) := by omega
      rw [e]; omega

theorem last (a b s : Nat) (x : Int) (h : b = s + a) : cor [a] (x - s) = cor [b] x := by
  rw [cor_cons, cor_cons]
  have e : x - (s:Int) - a = x - b := by omega
  rw [e]

theorem tot_rep2 (k u : Nat) : tot (rep k [u, 3]) = k * (u + 3) := by
  induction k with
  | zero => rw [Nat.zero_mul]; rfl
  | succ k ih => rw [rep, tot_app, ih, Nat.succ_mul]; simp only [tot]; omega

theorem coll_core {A : Nat → Prop} {l r : List Nat} (il : In A l) (ir : In A r) (len : l.length = r.length)
    (ne : l ≠ r) (o : Nat) (ao : A o) (ho : o % 2 = 1) (h : Eg l r) :
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v :=
  ⟨o :: l, o :: r, in_cons ao il, in_cons ao ir, by rw [List.length_cons, List.length_cons, len],
    fun e => ne (List.cons.inj e).2, fun x hx => h _ (good_odd o ho x hx)⟩

theorem swap {A : Nat → Prop} (l : List Nat) (a b o : Nat) (il : In A l) (aa : A a) (ab : A b) (ao : A o)
    (oo : o % 2 = 1) (ob : b % 2 = 1) (hd : ∃ c t, l = c :: t ∧ c ≠ b)
    (h : Eg (l ++ [a]) [b]) :
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v := by
  have i1 := in_app il (in_cons aa (in_nil A))
  have i2 : In A [b] := in_cons ab (in_nil A)
  refine coll_core (in_app i1 i2) (in_app i2 i1) (by rw [List.length_append (as := l ++ [a]), List.length_append (as := [b]), Nat.add_comm]) ?_ o ao oo ?_
  · obtain ⟨c, t, e, n⟩ := hd
    rw [e]; exact fun q => n (List.cons.inj q).1
  · intro x g
    have gb : Good (nrun [b] x) := good_odd b ob x (good_legal g)
    rw [nrun_app (l ++ [a]) [b], nrun_app [b] (l ++ [a]), h x g, h _ gb]

theorem coll_of_npattern {A : Nat → Prop} (pos : ∀ a, A a → 0 < a) (P : NPattern A) :
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v := by
  cases P with
  | n1 e f ae af ne he hf =>
    refine ⟨[e, f], [f, e], in_cons ae (in_cons af (in_nil A)), in_cons af (in_cons ae (in_nil A)), rfl,
      fun q => ne (List.cons.inj q).1, ?_⟩
    intro x hx
    simp only [nrun]
    have a := R_cases (x - e); have b := R_cases (x - f)
    have c := R_cases (R (x - e) - f); have d := R_cases (R (x - f) - e)
    unfold Legal at hx; omega
  | n2 e a b ae aa ab he oa ob lt md =>
    have e0 := pos e ae
    have q : b = ((b - a) / e) * e + a := by have := Nat.div_add_mod' (b - a) e; omega
    have k0 : (b - a) / e ≠ 0 := by intro z; rw [z, Nat.zero_mul] at q; omega
    obtain ⟨k, kk⟩ := Nat.exists_eq_succ_of_ne_zero k0
    have ip : ∀ k, In A (pw k e []) := by
      intro k; induction k with
      | zero => exact in_nil A
      | succ k ih => exact in_cons ae ih
    have pa : ∀ k, pw k e [] ++ [a] = pw k e [a] := by
      intro k; induction k with
      | zero => rfl
      | succ k ih => rw [pw, List.cons_append, ih]; rfl
    refine swap (pw ((b - a) / e) e []) a b a (ip _) aa ab aa oa ob ⟨e, pw k e [], by rw [kk]; rfl, by omega⟩ ?_
    rw [pa]
    refine eg_of_cor _ _ (by rw [tot_pw]; simp only [tot]; omega) fun x _ hx => ?_
    rw [cor_pw _ _ _ _ he (by omega)]; exact last _ _ _ _ q
  | n3 e u a3 ae au he hu =>
    refine coll_core (l := [u, 3, e]) (r := [e, u, 3]) (in_cons au (in_cons a3 (in_cons ae (in_nil A))))
      (in_cons ae (in_cons au (in_cons a3 (in_nil A)))) rfl (fun q => ?_) 3 a3 rfl ?_
    · have := (List.cons.inj q).1; omega
    · refine eg_of_cor _ _ (by simp only [tot]; omega) fun x _ hx => ?_
      have a := zero_rep u 1 hu [e] x hx
      have b := zero_rep u 1 hu [] (x - e) (by omega)
      rw [show cor [u, 3, e] x = _ from a, cor_even e [u, 3] x (by omega) (by omega),
        show cor [u, 3] (x - e) = _ from b, cor_even _ _ _ (by omega) (by omega)]
      unfold cor; simp only [nrun, tot]; omega
  | n4 e a3 ae he =>
    refine coll_core (l := [e, 3, 3, e, e]) (r := [e, e, e, 3, 3])
      (in_cons ae (in_cons a3 (in_cons a3 (in_cons ae (in_cons ae (in_nil A))))))
      (in_cons ae (in_cons ae (in_cons ae (in_cons a3 (in_cons a3 (in_nil A)))))) rfl (fun q => ?_) 3 a3 rfl ?_
    · have := (List.cons.inj (List.cons.inj q).2).1; omega
    · refine eg_of_cor _ _ (by simp only [tot]; omega) fun x _ hx => ?_
      have z : ∀ (w : List Nat) (y : Int), y % 4 = 2 → cor (3 :: 3 :: w) y = cor w (y - 6) := by
        intro w y hy
        by_cases l : y ≤ 3
        · rw [cor_le _ _ _ (by omega), cor_low _ _ (by omega)]
        · rw [cor_up _ _ _ (by omega) (by omega), cor_dn _ _ _ (by omega) (by omega)]
          have e : y - ((3:Nat):Int) + 1 - ((3:Nat):Int) - 1 = y - 6 := by omega
          rw [e]; omega
      rw [cor_even _ _ _ (by omega) (by omega), z _ _ (by omega), cor_even _ _ _ (by omega) (by omega),
        cor_even _ _ _ (by omega) (by omega), cor_even _ _ _ (by omega) (by omega),
        cor_even _ _ _ (by omega) (by omega), cor_even _ _ _ (by omega) (by omega), z _ _ (by omega)]
      unfold cor; simp only [nrun, tot]; omega
  | n5 a1 a2 =>
    refine coll_core (l := [1, 2, 1, 2, 2]) (r := [2, 2, 1, 2, 1])
      (in_cons a1 (in_cons a2 (in_cons a1 (in_cons a2 (in_cons a2 (in_nil A))))))
      (in_cons a2 (in_cons a2 (in_cons a1 (in_cons a2 (in_cons a1 (in_nil A)))))) rfl (by decide) 1 a1 rfl ?_
    refine eg_of_cor _ _ rfl fun x _ hx => ?_
    have z : ∀ (w : List Nat) (y : Int), y % 4 = 0 → cor (1 :: 2 :: 1 :: w) y = cor w (y - 4) := by
      intro w y hy
      by_cases l : y ≤ 0
      · rw [cor_low _ _ l, cor_low _ _ (by omega)]
      · rw [cor_up _ _ _ (by omega) (by omega), cor_even _ _ _ rfl (by omega), cor_dn _ _ _ (by omega) (by omega)]
        have e : y - ((1:Nat):Int) + 1 - ((2:Nat):Int) - ((1:Nat):Int) - 1 = y - 4 := by omega
        rw [e]; omega
    rw [z _ _ hx, cor_even _ _ _ rfl (by omega), cor_even _ _ _ rfl (by omega), cor_even _ _ _ rfl (by omega),
      cor_even _ _ _ rfl (by omega), z _ _ (by omega)]
    unfold cor; simp only [nrun, tot]; omega
  | n6 u v a3 au av ne hu hv =>
    refine coll_core (l := [u, 3, v, 3]) (r := [v, 3, u, 3]) (in_cons au (in_cons a3 (in_cons av (in_cons a3 (in_nil A)))))
      (in_cons av (in_cons a3 (in_cons au (in_cons a3 (in_nil A))))) rfl (fun q => ne (List.cons.inj q).1) 3 a3 rfl ?_
    refine eg_of_cor _ _ (by simp only [tot]; omega) fun x _ hx => ?_
    have a := zero_rep u 1 hu [v, 3] x hx
    have b := zero_rep v 1 hv [u, 3] x hx
    have c := zero_rep v 1 hv [] (x - ((1 * (u + 3) : Nat):Int)) (by omega)
    have d := zero_rep u 1 hu [] (x - ((1 * (v + 3) : Nat):Int)) (by omega)
    rw [show cor [u, 3, v, 3] x = _ from a, show cor [v, 3, u, 3] x = _ from b,
      show cor [v, 3] _ = _ from c, show cor [u, 3] _ = _ from d]
    unfold cor; simp only [nrun, tot]; omega
  | n7 u a b a3 au aa ab hu ha hb lt md =>
    have q : b = ((b - a) / (u+3)) * (u+3) + a := by have := Nat.div_add_mod' (b - a) (u+3); omega
    have k0 : (b - a) / (u+3) ≠ 0 := by intro z; rw [z, Nat.zero_mul] at q; omega
    obtain ⟨k, kk⟩ := Nat.exists_eq_succ_of_ne_zero k0
    refine swap (rep ((b - a) / (u+3)) [u, 3]) a b a (in_rep (in_cons au (in_cons a3 (in_nil A))) _) aa ab aa
      (by omega) (by omega) ⟨u, 3 :: rep k [u, 3], by rw [kk]; rfl, by omega⟩ ?_
    refine eg_of_cor _ _ (by rw [tot_app, tot_rep2]; simp only [tot]; omega) fun x _ hx => ?_
    rw [zero_rep _ _ hu _ _ hx]; exact last _ _ _ _ q
end RneFree.Neg
