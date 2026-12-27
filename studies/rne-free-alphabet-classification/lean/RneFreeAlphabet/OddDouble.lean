import RneFreeAlphabet.Upward
namespace RneFree.Double

def Pair (a x : Nat) := x = a ∨ x = 2*a

-- The only phase where a long letter may be expanded.
def J (a : Nat) (p : Mode) : Prop :=
  (p = .down ∧ a % 4 = 1) ∨ (p = .up ∧ a % 4 = 3)

instance decJ (a : Nat) (p : Mode) : Decidable (J a p) := by unfold J; infer_instance

def norm (a : Nat) (p : Mode) : List Nat → List Nat
  | [] => []
  | x::u => if x = 2*a ∧ J a p then a::a::norm a (adv p x) u
    else x::norm a (adv p x) u

def Reduced (a : Nat) (p : Mode) : List Nat → Prop
  | [] => True
  | x::u => (x = a ∨ (x = 2*a ∧ ¬ J a p)) ∧ Reduced a (adv p x) u

theorem phase {a : Nat} {p : Mode} (j : J a p) :
    adv (adv p a) a = adv p (2*a) ∧ orb (adv p a) 0 = orb p a := by
  rcases j with ⟨rfl,h⟩|⟨rfl,h⟩
  · rw [adv1 _ h, adv1 _ h, adv2d (by omega)]
    simp only [orb]; exact ⟨trivial, by omega⟩
  · rw [adv3 _ h, adv3 _ h, adv2u (by omega)]
    simp only [orb]; exact ⟨trivial, by omega⟩

theorem reduced {a : Nat} {w : List Nat} (hw : In (Pair a) w) (p : Mode) :
    Reduced a p (norm a p w) := by
  induction w generalizing p with
  | nil => trivial
  | cons x u ih =>
    have t := ih (fun y hy => hw y (List.mem_cons_of_mem _ hy)) (adv p x)
    have h := hw x List.mem_cons_self
    rw [norm]
    split
    · next k =>
        obtain ⟨rfl,j⟩ := k
        rw [Reduced, Reduced, (phase j).1]
        exact ⟨Or.inl rfl, Or.inl rfl, t⟩
    · next k =>
        exact ⟨h.elim Or.inl (fun e => Or.inr ⟨e, fun j => k ⟨e,j⟩⟩),t⟩

theorem preserves (a : Nat) (p : Mode) (u : List Nat) : Sig p u (norm a p u) := by
  induction u generalizing p with
  | nil => exact ⟨rfl,rfl,fun _ _ => rfl⟩
  | cons x u ih =>
    obtain ⟨T,E,D⟩ := ih (adv p x)
    rw [norm]
    split
    · next k =>
        obtain ⟨rfl,j⟩ := k
        refine ⟨by simp only [tot,T]; omega, by simp only [ex,(phase j).1,E], ?_⟩
        intro i hi
        by_cases l : i < a
        · rw [rst_cons_lt _ _ _ _ (by omega), rst_cons_lt _ _ _ _ l]
        rw [rst_cons_ge p a _ _ (by omega)]
        by_cases m : i < 2*a
        · rw [rst_cons_lt _ _ _ _ m, rst_cons_lt _ _ _ _ (by omega),
              orb_shift p _ a _ (phase j).2, Nat.add_sub_of_le (by omega)]
        simp only [tot] at hi
        rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega),
            (phase j).1, show i-a-a = i-2*a by omega, D _ (by omega)]
    · refine ⟨by simp only [tot,T], by simp only [ex,E], ?_⟩
      intro i hi
      by_cases l : i < x
      · rw [rst_cons_lt _ _ _ _ l, rst_cons_lt _ _ _ _ l]
      simp only [tot] at hi
      rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), D _ (by omega)]

-- Inspect the next short unit at offset 0 or 2, even for a=1.
theorem sample {a : Nat} (odd : a % 2 = 1) (p : Mode) (u : List Nat)
    (h : Reduced a p u) (k : Nat) (lt : k < a) : rst p u k = orb p k := by
  cases u with
  | nil => rfl
  | cons x u =>
    rw [Reduced] at h
    exact rst_cons_lt _ _ _ _ (by rcases h.1 with h|⟨h,_⟩ <;> omega)

theorem distinct {a : Nat} (odd : a % 2 = 1) (p : Mode) (u v : List Nat)
    (h : Reduced a (adv p a) u) (n : ¬ J a p)
    (d : DEq p (a::u) (2*a::v)) : False := by
  obtain ⟨T,D⟩ := d
  simp only [tot] at T D
  have obs : ∀ k, k < a → dig (orb (adv p a) k) = dig (orb p (a+k)) := by
    intro k lt
    have t := D (a+k) (by omega)
    rw [rst_cons_ge _ _ _ _ (by omega),Nat.add_sub_cancel_left,sample odd _ _ h k lt,
        rst_cons_lt _ _ _ _ (by omega)] at t
    exact t
  have cases4 : a%4=1 ∨ a%4=3 := by omega
  rcases cases4 with m|m
  · have t := obs 0 (by omega)
    rw [adv1 _ m] at t
    cases p <;> simp [dig,orb,J,m] at t n
  · have t := obs 2 (by omega)
    rw [adv3 _ m] at t
    have x : (a+2)%4=1 := by omega
    have y : (a+2+3)%4=0 := by omega
    cases p <;> simp [dig,orb,J,m,x,y] at t n

theorem unique {a : Nat} (odd : a % 2 = 1) (p : Mode) (u v : List Nat)
    (l : Reduced a p u) (r : Reduced a p v) (d : DEq p u v) : u = v := by
  induction u generalizing p v with
  | nil =>
    cases v with
    | nil => rfl
    | cons y v =>
      have t := d.1
      simp only [tot] at t
      rw [Reduced] at r
      rcases r.1 with h|⟨h,_⟩ <;> omega
  | cons x u ih =>
    rw [Reduced] at l
    cases v with
    | nil =>
      have t := d.1
      simp only [tot] at t
      rcases l.1 with h|⟨h,_⟩ <;> omega
    | cons y v =>
      rw [Reduced] at r
      have e : x = y := by
        rcases l.1 with h|⟨h,n⟩ <;> rcases r.1 with k|⟨k,m⟩
        · omega
        · subst x; subst y; exact (distinct odd p u v l.2 m d).elim
        · subst x; subst y
          exact (distinct odd p v u r.2 n ⟨d.1.symm,fun i hi => (d.2 i (by rw [d.1]; exact hi)).symm⟩).elim
        · omega
      subst y
      rw [ih _ v l.2 r.2 (deq_tail d)]

theorem same_iff {a : Nat} (odd : a % 2 = 1) (w v : List Nat)
    (hw : In (Pair a) w.reverse) (hv : In (Pair a) v.reverse) :
    Same w v ↔ norm a .flat w.reverse = norm a .flat v.reverse := by
  obtain ⟨T,E,D⟩ := preserves a .flat w.reverse
  obtain ⟨U,F,G⟩ := preserves a .flat v.reverse
  constructor
  · intro h
    obtain ⟨t,_,d⟩ := sig_of_same (tot w+tot v) w v (by omega) (by omega) (fun x _ _ l => h x l)
    apply unique odd _ _ _ (reduced hw _) (reduced hv _)
    refine ⟨by omega,fun i hi => ?_⟩
    rw [← D i (by omega), ← G i (by omega), d i (by omega)]
  · intro h
    rw [h] at T E D
    apply same_of_sig
    exact ⟨T.trans U.symm,E.trans F.symm,fun i hi => (D i hi).trans (G i (by omega)).symm⟩
end RneFree.Double
