import RneFreeAlphabet.Lengths
namespace RneFree.Double
abbrev W := List Nat
def Has (P : W → Prop) (n : Nat) : Prop :=
  ∃ l : List W, l.Nodup ∧ l.length = n ∧ ∀ w, w ∈ l ↔ P w

def Pre (a : Nat) (P : W → Prop) (w : W) := ∃ v, P v ∧ w = a::v

theorem Has.pre {P : W → Prop} {n : Nat} (h : Has P n) (a : Nat) : Has (Pre a P) n := by
  obtain ⟨l,d,t,m⟩ := h
  refine ⟨l.map (List.cons a), List.pairwise_map.mpr (List.Pairwise.imp ?_ d),
    by rw [List.length_map,t],?_⟩
  · intro x y ne e
    exact ne (List.cons.inj e).2
  · intro w
    rw [List.mem_map]
    exact ⟨fun ⟨v,i,e⟩ => ⟨v,(m v).mp i,e.symm⟩,fun ⟨v,i,e⟩ => ⟨v,(m v).mpr i,e.symm⟩⟩

theorem Has.cast {P Q : W → Prop} {n : Nat} (h : Has P n) (eq : ∀ w, Q w ↔ P w) : Has Q n := by
  obtain ⟨l,d,t,m⟩ := h
  exact ⟨l,d,t,fun w => (m w).trans (eq w).symm⟩

theorem Has.join {P Q R : W → Prop} {n m : Nat} (h : Has P n) (g : Has Q m)
    (no : ∀ w, P w → Q w → False) (eq : ∀ w, R w ↔ P w ∨ Q w) : Has R (n+m) := by
  obtain ⟨l,d,t,f⟩ := h
  obtain ⟨r,e,u,k⟩ := g
  refine ⟨l++r,List.nodup_append.mpr ⟨d,e,?_⟩,by rw [List.length_append,t,u],?_⟩
  · rintro x i y j rfl
    exact no x ((f x).mp i) ((k x).mp j)
  · intro w
    rw [List.mem_append,f,k,eq]

theorem Has.two {P Q R : W → Prop} {n m a : Nat} (h : Has P n) (g : Has Q m)
    (odd : a%2=1) (eq : ∀ w, R w ↔ Pre a P w ∨ Pre (2*a) Q w) : Has R (n+m) := by
  refine (h.pre a).join (g.pre (2*a)) ?_ eq
  rintro _ ⟨u,_,rfl⟩ ⟨v,_,e⟩
  have := (List.cons.inj e).1
  omega

def I (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  Reduced a p w ∧ n ≤ w.length ∧ w.length ≤ n + slots a p w
def Exact (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  Reduced a p w ∧ w.length = n
def K (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  I a p n w ∧ (w.head? = some a → w.length = n)

theorem step {a n : Nat} {p : Mode} (nj : ¬ J a p) (x : Nat) (w : W) :
    I a p (n+1) (x::w) ↔ Pair a x ∧ I a (adv p x) n w := by
  rw [I,Reduced,List.length_cons,slots,bonus,ite_eq_right (fun b => nj b.1)]
  constructor
  · rintro ⟨⟨l,r⟩,u,v⟩
    exact ⟨l.elim Or.inl (fun t => Or.inr t.1),r,by omega,by omega⟩
  · rintro ⟨l,r,u,v⟩
    exact ⟨⟨l.elim Or.inl (fun t => Or.inr ⟨t,nj⟩),r⟩,by omega,by omega⟩

theorem branch {a n : Nat} {p : Mode} (nj : ¬ J a p) (w : W) :
    I a p (n+1) w ↔ Pre a (I a (adv p a) n) w ∨ Pre (2*a) (I a (adv p (2*a)) n) w := by
  constructor
  · intro h
    cases w with
    | nil => exact (Nat.not_succ_le_zero _ h.2.1).elim
    | cons x w =>
      obtain ⟨l,r⟩ := (step nj _ _).mp h
      rcases l with e|e <;> subst x
      · exact Or.inl ⟨w,r,rfl⟩
      · exact Or.inr ⟨w,r,rfl⟩
  · rintro (⟨v,h,rfl⟩|⟨v,h,rfl⟩)
    · exact (step nj _ _).mpr ⟨Or.inl rfl,h⟩
    · exact (step nj _ _).mpr ⟨Or.inr rfl,h⟩

theorem exactBranch {a n : Nat} {p : Mode} (nj : ¬ J a p) (w : W) :
    Exact a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w ∨ Pre (2*a) (Exact a (adv p (2*a)) n) w := by
  constructor
  · rintro ⟨r,l⟩
    cases w with
    | nil => cases l
    | cons x w =>
      rw [List.length_cons] at l
      rw [Reduced] at r
      rcases r.1 with e|⟨e,_⟩ <;> subst x
      · exact Or.inl ⟨w,⟨r.2,by omega⟩,rfl⟩
      · exact Or.inr ⟨w,⟨r.2,by omega⟩,rfl⟩
  · rintro (⟨v,⟨h,l⟩,rfl⟩|⟨v,⟨h,l⟩,rfl⟩)
    · exact ⟨⟨Or.inl rfl,h⟩,by rw [List.length_cons,l]⟩
    · exact ⟨⟨Or.inr ⟨rfl,nj⟩,h⟩,by rw [List.length_cons,l]⟩

theorem pending {a n : Nat} {p : Mode} (odd : a%2=1) (nj : ¬ J a p) (w : W) :
    K a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w ∨ Pre (2*a) (I a (adv p (2*a)) n) w := by
  constructor
  · rintro ⟨i,t⟩
    rcases (branch nj _).mp i with ⟨v,h,rfl⟩|h
    · have := t rfl
      rw [List.length_cons] at this
      exact Or.inl ⟨v,⟨h.1,by omega⟩,rfl⟩
    · exact Or.inr h
  · rintro (⟨v,⟨r,l⟩,rfl⟩|⟨v,h,rfl⟩)
    · exact ⟨(step nj _ _).mpr ⟨Or.inl rfl,r,by omega,by omega⟩,fun _ => by rw [List.length_cons,l]⟩
    · refine ⟨(step nj _ _).mpr ⟨Or.inr rfl,h⟩,fun e => ?_⟩
      have : 2*a=a := Option.some.inj e
      omega

theorem locked {a n : Nat} {p : Mode} (j : J a p) (w : W) :
    Exact a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w := by
  constructor
  · rintro ⟨r,l⟩
    cases w with
    | nil => cases l
    | cons x w =>
      rw [List.length_cons] at l
      rw [Reduced] at r
      have e := r.1.elim id (fun s => (s.2 j).elim)
      subst x
      exact ⟨w,⟨r.2,by omega⟩,rfl⟩
  · rintro ⟨v,⟨h,l⟩,rfl⟩
    exact ⟨⟨Or.inl rfl,h⟩,by rw [List.length_cons,l]⟩

-- At J the two possible prefixes A and AA overlap. Give AA priority
-- exactly when the tail starts with A and exceeds its input length.
theorem fork {a n : Nat} {p : Mode} (j : J a p) (w : W) :
    I a p (n+1) w ↔ Pre a (K a (adv p a) n) w ∨ Pre a (Pre a (I a (adv p (2*a)) n)) w := by
  constructor
  · rintro ⟨r,l,h⟩
    cases w with
    | nil => exact (Nat.not_succ_le_zero _ l).elim
    | cons x v =>
      rw [Reduced] at r
      have e := r.1.elim id (fun s => (s.2 j).elim)
      subst x
      rw [List.length_cons] at l h
      rw [slots,bonus] at h
      by_cases g : v.head? = some a
      · rw [ite_eq_left ⟨j,rfl,g⟩] at h
        by_cases t : v.length = n
        · exact Or.inl ⟨v,⟨⟨r.2,by omega,by omega⟩,fun _ => t⟩,rfl⟩
        cases v with
        | nil => cases g
        | cons y v =>
          have eq : y=a := Option.some.inj g
          subst y
          rw [List.length_cons] at t l h
          rw [slots,bonus,ite_eq_right (fun d => disjoint j d.1),(phase j).1] at h
          have s := r.2
          rw [Reduced,(phase j).1] at s
          exact Or.inr ⟨_,⟨v,⟨s.2,by omega,by omega⟩,rfl⟩,rfl⟩
      · rw [ite_eq_right (fun d => g d.2.2)] at h
        exact Or.inl ⟨v,⟨⟨r.2,by omega,by omega⟩,fun k => (g k).elim⟩,rfl⟩
  · rintro (⟨v,⟨⟨r,l,h⟩,_⟩,rfl⟩|⟨_,⟨v,⟨r,l,h⟩,rfl⟩,rfl⟩)
    · refine ⟨⟨Or.inl rfl,r⟩,by rw [List.length_cons];omega,?_⟩
      rw [List.length_cons,slots]; omega
    · rw [I,Reduced,Reduced,List.length_cons,List.length_cons,slots,bonus,ite_eq_left ⟨j,rfl,rfl⟩,
          slots,bonus,ite_eq_right (fun d => disjoint j d.1),(phase j).1]
      exact ⟨⟨Or.inl rfl,Or.inl rfl,r⟩,by omega,by omega⟩
end RneFree.Double

namespace RneFree.Double

structure Six where
  f : Nat
  h : Nat
  j : Nat
  k : Nat
  l : Nat
  m : Nat

def counts : Nat → Six
  | 0 => ⟨1,1,1,1,1,1⟩
  | n+1 =>
    let c := counts n
    ⟨c.h+c.f,c.h+c.j,c.k+c.h,c.l+c.j,c.l+c.m,c.l⟩

theorem one {P : W → Prop} (z : P []) (t : ∀ w, P w → w.length = 0) : Has P 1 := by
  refine ⟨[[]],by simp,rfl,fun w => ?_⟩
  rw [List.mem_singleton]
  exact ⟨fun e => by rw [e]; exact z, fun h => List.length_eq_zero_iff.mp (t w h)⟩

theorem initI {a : Nat} (odd : a%2=1) (p : Mode) (w : W) (h : I a p 0 w) : w.length = 0 := by
  obtain ⟨u,_,l,e⟩ := (image_iff odd p w 0).mpr h
  rw [List.length_eq_zero_iff.mp l] at e
  rw [← e]; rfl

theorem six {a : Nat} (odd : a%2=1) (p q : Mode) (p0 : ¬ J a p) (q0 : J a q)
    (fa : adv .flat a = p) (pa : adv p a = p) (qa : adv q a = p)
    (pb : adv p (2*a) = q) (qb : adv q (2*a) = p) (n : Nat) :
    Has (I a .flat n) (counts n).f ∧ Has (I a p n) (counts n).h ∧
    Has (I a q n) (counts n).j ∧ Has (K a p n) (counts n).k ∧
    Has (Exact a p n) (counts n).l ∧ Has (Exact a q n) (counts n).m := by
  have z : ∀ s, I a s 0 [] := fun _ => ⟨trivial,Nat.le_refl _,Nat.le_refl _⟩
  induction n with
  | zero =>
    exact ⟨one (z _) (initI odd _),one (z _) (initI odd _),one (z _) (initI odd _),
      one ⟨z _,fun _ => rfl⟩ (fun w h => initI odd _ w h.1),
      one ⟨trivial,rfl⟩ (fun _ h => h.2),one ⟨trivial,rfl⟩ (fun _ h => h.2)⟩
  | succ n ih =>
    obtain ⟨f,h,j,k,l,m⟩ := ih
    refine ⟨h.two f odd ?_,h.two j odd ?_,(k.pre a).join ((h.pre a).pre a) ?_ ?_,
      l.two j odd ?_,l.two m odd ?_,(l.pre a).cast ?_⟩
    · intro w
      have nf : ¬ J a .flat := by simp [J]
      rw [branch nf,fa,adv2f (by omega)]
    · intro w; rw [branch p0,pa,pb]
    · rintro _ ⟨v,b,rfl⟩ ⟨u,⟨y,i,rfl⟩,e⟩
      have eq := (List.cons.inj e).2
      subst v
      have t := b.2 rfl
      rw [List.length_cons] at t
      have := i.2.1
      omega
    · intro w; rw [fork q0,qa,qb]
    · intro w; rw [pending odd p0,pa,pb]
    · intro w; rw [exactBranch p0,pa,pb]
    · intro w; rw [locked q0,qa]

theorem count {a : Nat} (odd : a%2=1) (n : Nat) :
    Has (fun v => ∃ u, In (Pair a) u ∧ u.length = n ∧ norm a .flat u = v) (counts n).f := by
  have h : Has (I a .flat n) (counts n).f := by
    have b : (2*a)%4=2 := by omega
    have s : a%4=1 ∨ a%4=3 := by omega
    rcases s with s|s
    · exact (six odd .up .down (by simp [J,s]) (Or.inl ⟨rfl,s⟩) (adv1 _ s) (adv1 _ s)
        (adv1 _ s) (adv2u b) (adv2d b) n).1
    · exact (six odd .down .up (by simp [J,s]) (Or.inr ⟨rfl,s⟩) (adv3 _ s) (adv3 _ s)
        (adv3 _ s) (adv2d b) (adv2u b) n).1
  exact h.cast (fun w => image_iff odd _ w n)

theorem examples : (counts 6).f = 63 ∧ (counts 32).f = 507030013 ∧
    (counts 64).f = 79600155148395216 := by decide +kernel
end RneFree.Double
