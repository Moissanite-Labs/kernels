import RneFreeAlphabet.OddDouble
namespace RneFree.Double

def bonus (a : Nat) (p : Mode) (x : Nat) (u : List Nat) :=
  if J a p ∧ x = a ∧ u.head? = some a then 1 else 0

def slots (a : Nat) (p : Mode) : List Nat → Nat
  | [] => 0
  | x::u => slots a (adv p x) u + bonus a p x u

theorem extend (m n s t : Nat) (h : m ≤ n ∧ n ≤ m+s) :
    (m+1 ≤ n+2 ∧ n+2 ≤ m+1+(s+t+1)) ∧ (m+1 ≤ n+1 ∧ n+1 ≤ m+1+(s+t)) := by refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> omega

theorem bounds (a : Nat) (p : Mode) (u : List Nat) :
    u.length ≤ (norm a p u).length ∧
    (norm a p u).length ≤ u.length + slots a p (norm a p u) := by
  induction u generalizing p with
  | nil => exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  | cons x u ih =>
    have i := ih (adv p x)
    rw [norm]
    split
    · next k =>
        obtain ⟨rfl,j⟩ := k
        rw [slots, bonus, slots, (phase j).1, ite_eq_left (show J a p ∧ a = a ∧
            (a :: norm a (adv p (2*a)) u).head? = some a from ⟨j,rfl,rfl⟩)]
        exact (extend _ _ _ _ i).1
    · rw [slots]
      exact (extend _ _ _ _ i).2

theorem disjoint {a : Nat} {p : Mode} (j : J a p) : ¬ J a (adv p a) := by
  rcases j with ⟨rfl,h⟩|⟨rfl,h⟩
  · rw [adv1 _ h]; simp [J,h]
  · rw [adv3 _ h]; simp [J,h]

def Spells (a : Nat) (p : Mode) (v : List Nat) (k : Nat) : Prop :=
  ∃ u, In (Pair a) u ∧ norm a p u = v ∧ u.length + k = v.length

theorem spell {a : Nat} (odd : a % 2 = 1) (b : Nat) (p : Mode) (v : List Nat)
    (lim : v.length ≤ b) (r : Reduced a p v) (k : Nat) (hk : k ≤ slots a p v) :
    Spells a p v k := by
  induction b generalizing p v k with
  | zero =>
    cases v with
    | nil => rw [slots] at hk; exact ⟨[],in_nil _,rfl,by simp only [List.length_nil]; omega⟩
    | cons => rw [List.length_cons] at lim; exact (Nat.not_succ_le_zero _ lim).elim
  | succ b ih =>
    cases v with
    | nil => rw [slots] at hk; exact ⟨[],in_nil _,rfl,by simp only [List.length_nil]; omega⟩
    | cons x v =>
      rw [Reduced] at r
      rw [slots,bonus] at hk
      rw [List.length_cons] at lim
      by_cases t : k ≤ slots a (adv p x) v

      · clear hk; obtain ⟨u,i,e,l⟩ := ih _ v (by omega) r.2 k t
        have ne : ¬ (x = 2*a ∧ J a p) := by
          intro n
          rcases r.1 with h|h
          · have := n.1; omega
          · exact h.2 n.2
        exact ⟨x::u, in_cons (r.1.elim Or.inl (fun h => Or.inr h.1)) i,
          by rw [norm,ite_eq_right ne,e], by simp only [List.length_cons]; omega⟩
      · split at hk
        · next s =>
            obtain ⟨j,ea,h⟩ := s; subst x
            cases v with
            | nil => cases h
            | cons y v =>
              have eq : y = a := Option.some.inj h
              subst y
              rw [List.length_cons] at lim
              rw [slots,bonus,ite_eq_right (fun d => disjoint j d.1), (phase j).1] at hk
              have rr := r.2
              rw [Reduced, (phase j).1] at rr
              obtain ⟨u,i,e,l⟩ := ih _ v (by omega) rr.2 (k-1) (by omega)
              refine ⟨(2*a)::u,in_cons (Or.inr rfl) i,?_,?_⟩
              · rw [norm,ite_eq_left ⟨rfl,j⟩,e]
              · simp only [List.length_cons]; omega
        · exact (t (by omega)).elim

theorem image_iff {a : Nat} (odd : a % 2 = 1) (p : Mode) (v : List Nat) (n : Nat) :
    (∃ u, In (Pair a) u ∧ u.length = n ∧ norm a p u = v) ↔
     Reduced a p v ∧ n ≤ v.length ∧ v.length ≤ n + slots a p v := by
  constructor
  · rintro ⟨u,h,rfl,rfl⟩
    exact ⟨reduced h _,bounds a p u⟩
  · rintro ⟨r,l,h⟩
    obtain ⟨u,i,e,t⟩ := spell odd v.length p v (Nat.le_refl _) r (v.length-n) (by omega)
    exact ⟨u,i,by omega,e⟩
end RneFree.Double
