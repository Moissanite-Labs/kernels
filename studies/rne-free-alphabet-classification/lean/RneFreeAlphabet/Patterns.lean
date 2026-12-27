import RneFreeAlphabet.Transfer
/-! Part 2. Ten forbidden patterns; each yields two different words with the same serial map. -/
namespace RneFree

inductive Pattern (A : Nat → Prop) : Prop
  | f1 (z y : Nat) : A z → A y → z ≠ y → z % 4 = 0 → y % 4 = 0 → Pattern A
  | f2 (z a b : Nat) : A z → A a → A b → a ≠ b → z % 4 = 0 → a % 4 ≠ 0 → a % z = b % z → Pattern A
  | f3 (z a b : Nat) : A z → A a → A b → z % 4 = 0 → a % 2 = 1 → b % 4 ≠ 0 → b % 4 ≠ a % 4 → Pattern A
  | f4 (a c b : Nat) : A a → A c → A b → a % 2 = 1 → a ≠ c → c % 4 = a % 4 → b % 4 ≠ 0 →
      b % 4 ≠ a % 4 → Pattern A
  | f5 (a : Nat) : A a → A (2 * a) → a % 2 = 1 → Pattern A
  | f6 (u d e : Nat) : A u → A d → A e → u % 4 = 1 → d % 4 = 3 → e % 4 = 2 →
      (e % (u + d) = (2 * u) % (u + d) ∨ e % (u + d) = (2 * d) % (u + d)) → Pattern A
  | f7 (u d e f : Nat) : A u → A d → A e → A f → u % 4 = 1 → d % 4 = 3 → e % 4 = 2 → f % 4 = 2 →
      e ≠ f → e % (u + d) = f % (u + d) → Pattern A
  | f8 (s d : Nat) : A s → A d → s = 1 ∨ s = 2 → d % 4 = 3 → Pattern A
  | f9 (e f : Nat) : A 1 → A e → A f → e % 4 = 2 → f % 4 = 2 → e ≠ f → Pattern A
  | f10 (u e : Nat) : A 2 → A u → A e → u % 4 = 1 → e % 4 = 2 → e ≠ 2 → Pattern A

def In (A : Nat → Prop) (w : List Nat) : Prop := ∀ a, a ∈ w → A a

theorem in_nil (A : Nat → Prop) : In A [] := by intro a h; cases h
theorem in_cons {A : Nat → Prop} {a : Nat} {w : List Nat} (h : A a) (k : In A w) : In A (a :: w) := by
  intro b hb
  rcases List.mem_cons.mp hb with e|e
  · rw [e]; exact h
  · exact k b e
theorem in_app {A : Nat → Prop} {u v : List Nat} (h : In A u) (k : In A v) : In A (u ++ v) := by
  intro b hb
  rcases List.mem_append.mp hb with e|e
  · exact h b e
  · exact k b e

def rep : Nat → List Nat → List Nat
  | 0, _ => []
  | k+1, x => x ++ rep k x

/-- u, read from phase q at offset s, prints what the template of p would have printed -/
def Fol (p : Mode) : Nat → Mode → List Nat → Prop
  | _, _, [] => True
  | s, q, a :: u => (∀ j, j < a → dig (orb q j) = dig (orb p (s + j))) ∧ Fol p (s + a) (adv q a) u

theorem fol_dig (p q : Mode) (s : Nat) (u : List Nat) (h : Fol p s q u) (j : Nat) (hj : j < tot u) :
    dig (rst q u j) = dig (orb p (s + j)) := by
  induction u generalizing s q j with
  | nil => simp [tot] at hj
  | cons a u ih =>
    simp only [tot] at hj
    by_cases g : j < a
    · rw [rst_cons_lt _ _ _ _ g]; exact h.1 j g
    · rw [rst_cons_ge _ _ _ _ (by omega), ih _ _ h.2 _ (by omega)]; congr 2; omega

theorem fol_app (p q : Mode) (s : Nat) (u v : List Nat) (h : Fol p s q u)
    (k : Fol p (s + tot u) (ex q u) v) : Fol p s q (u ++ v) := by
  induction u generalizing s q with
  | nil => exact k
  | cons a u ih =>
    refine ⟨h.1, ih _ _ h.2 ?_⟩
    simp only [tot, ex] at k
    rwa [Nat.add_assoc]

theorem rep_facts (p : Mode) (x : List Nat) (hx : tot x % 4 = 0) (e : ex p x = p)
    (h : ∀ s, s % 4 = 0 → Fol p s p x) (k s : Nat) (hs : s % 4 = 0) :
    Fol p s p (rep k x) ∧ ex p (rep k x) = p ∧ tot (rep k x) = k * tot x := by
  induction k generalizing s with
  | zero => simp [rep, Fol, ex, tot]
  | succ k ih =>
    have i := ih (s + tot x) (by omega)
    refine ⟨fol_app _ _ _ _ _ (h s hs) (by rw [e]; exact i.1), by simp only [rep, ex_app, e, i.2.1], ?_⟩
    simp only [rep, tot_app, i.2.2, Nat.succ_mul]; omega

theorem in_rep {A : Nat → Prop} {x : List Nat} (h : In A x) (k : Nat) : In A (rep k x) := by
  induction k with
  | zero => exact in_nil A
  | succ k ih => exact in_app h ih

/-- a collision in reading order -/
def Coll (A : Nat → Prop) : Prop := ∃ u v, In A u ∧ In A v ∧ u ≠ v ∧ Sig .flat u v

theorem coll_mk {A : Nat → Prop} (p : Mode) (pre x y : List Nat) (hp : ex .flat pre = p)
    (ip : In A pre) (ix : In A x) (iy : In A y) (n : x ≠ y) (fx : Fol p 0 p x) (fy : Fol p 0 p y)
    (t : tot x = tot y) (e : ex p x = ex p y) : Coll A := by
  refine ⟨pre ++ x, pre ++ y, in_app ip ix, in_app ip iy, fun h => n (List.append_cancel_left h), ?_, ?_, ?_⟩
  · rw [tot_app, tot_app, t]
  · rw [ex_app, ex_app, hp, e]
  · intro j hj
    rw [tot_app] at hj
    by_cases g : j < tot pre
    · rw [rst_lt _ _ _ _ g, rst_lt _ _ _ _ g]
    · rw [rst_le _ _ _ _ (by omega), rst_le _ _ _ _ (by omega), hp,
          fol_dig _ _ _ _ fx _ (by omega), fol_dig _ _ _ _ fy _ (by omega)]

theorem adv0 (p : Mode) {a : Nat} (h : a % 4 = 0) : adv p a = p := by simp [adv, h]
theorem adv1 (p : Mode) {a : Nat} (h : a % 4 = 1) : adv p a = .up := by simp [adv, h]
theorem adv3 (p : Mode) {a : Nat} (h : a % 4 = 3) : adv p a = .down := by simp [adv, h]
theorem adv2f {a : Nat} (h : a % 4 = 2) : adv .flat a = .flat := by simp [adv, h]
theorem adv2u {a : Nat} (h : a % 4 = 2) : adv .up a = .down := by simp [adv, h]
theorem adv2d {a : Nat} (h : a % 4 = 2) : adv .down a = .up := by simp [adv, h]

theorem cmp (q p : Mode) (s a : Nat)
    (h : (q = .flat ∧ p = .flat ∧ s % 4 = 0) ∨ (q = p ∧ s % 4 = 0) ∨
         (p = .up ∧ q = .down ∧ (s % 4 = 3 ∨ (s % 4 = 2 ∧ a = 2) ∨ (s % 4 ≠ 1 ∧ a = 1))) ∨
         (p = .down ∧ q = .up ∧ (s % 4 = 1 ∨ (s % 4 ≠ 2 ∧ a = 1))) ∨
         (p = q ∧ p = .up ∧ s % 4 ≠ 1 ∧ a = 1) ∨ (p = q ∧ p = .down ∧ s % 4 ≠ 2 ∧ a = 1)) :
    ∀ j, j < a → dig (orb q j) = dig (orb p (s + j)) := by
  intro j hj
  have h1 := dig_cases (orb q j)
  have h2 := dig_cases (orb p (s + j))
  cases p <;> cases q <;> simp only [orb] at h1 h2 ⊢ <;> simp at h <;> omega

theorem exists_pre {A : Nat → Prop} (a b : Nat) (ha : A a) (hb : A b) (o : a % 2 = 1)
    (n0 : b % 4 ≠ 0) (n : b % 4 ≠ a % 4) :
    ∃ pre, In A pre ∧ ((a % 4 = 1 ∧ ex .flat pre = .down) ∨ (a % 4 = 3 ∧ ex .flat pre = .up)) := by
  have h : a % 4 = 1 ∨ a % 4 = 3 := by omega
  rcases h with h|h <;> rcases m4 b with k|k|k|k <;> first | (exfalso; omega) | skip
  · exact ⟨[a, b], in_cons ha (in_cons hb (in_nil A)), Or.inl ⟨h, by simp only [ex, adv1 _ h, adv2u k]⟩⟩
  · exact ⟨[b], in_cons hb (in_nil A), Or.inl ⟨h, by simp only [ex, adv3 _ k]⟩⟩
  · exact ⟨[b], in_cons hb (in_nil A), Or.inr ⟨h, by simp only [ex, adv1 _ k]⟩⟩
  · exact ⟨[a, b], in_cons ha (in_cons hb (in_nil A)), Or.inr ⟨h, by simp only [ex, adv3 _ h, adv2d k]⟩⟩

theorem mod_split (a b m : Nat) (h : a % m = b % m) : ∃ k, b = a + k * m ∨ a = b + k * m := by
  have x := Nat.div_add_mod a m
  have y := Nat.div_add_mod b m
  rw [Nat.mul_comm] at x y
  rcases Nat.le_total (a / m) (b / m) with g|g
  · refine ⟨b / m - a / m, Or.inl ?_⟩
    have e : b / m * m = a / m * m + (b / m - a / m) * m := by rw [← Nat.add_mul]; congr 1; omega
    omega
  · refine ⟨a / m - b / m, Or.inr ?_⟩
    have e : a / m * m = b / m * m + (a / m - b / m) * m := by rw [← Nat.add_mul]; congr 1; omega
    omega

theorem in1 {A : Nat → Prop} {a : Nat} (h : A a) : In A [a] := in_cons h (in_nil A)
theorem in2 {A : Nat → Prop} {a b : Nat} (h : A a) (k : A b) : In A [a, b] := in_cons h (in1 k)

/-- f2 core: b = a + k z -/
theorem coll2 {A : Nat → Prop} (z a b k : Nat) (hz : A z) (ha : A a) (hb : A b) (n : a ≠ b)
    (z0 : z % 4 = 0) (a0 : a % 4 ≠ 0) (e : b = a + k * z) : Coll A := by
  have F := rep_facts .flat [z] (by simp only [tot]; omega) (by simp only [ex, adv0 _ z0])
    (fun s hs => ⟨cmp _ _ _ _ (by simp [hs]), trivial⟩) k 0 rfl
  have km : k * z % 4 = 0 := by rw [Nat.mul_mod, z0]; simp
  simp only [tot, Nat.add_zero] at F
  refine coll_mk .flat [] [b] (rep k [z] ++ [a]) rfl (in_nil A) (in1 hb)
    (in_app (in_rep (in1 hz) k) (in1 ha)) ?_ ⟨cmp _ _ _ _ (by simp), trivial⟩
    (fol_app _ _ _ _ _ F.1 ⟨cmp _ _ _ _ (by rw [F.2.1, F.2.2]; simp [km]), trivial⟩) ?_ ?_
  · cases k with
    | zero => simp only [rep, List.nil_append]; intro h; injection h; omega
    | succ k =>
      simp only [rep, List.cons_append]; intro h; injection h with h _
      have : b % 4 = 0 := by rw [h]; exact z0
      omega
  · rw [tot_app, F.2.2]; simp only [tot]; omega
  · rw [ex_app, F.2.1]; simp only [ex, adv]
    have : b % 4 = a % 4 := by omega
    rw [this]

/-- the silent odd pair, from either odd phase -/
theorem pair_facts (u d : Nat) (hu : u % 4 = 1) (hd : d % 4 = 3) (k : Nat) :
    (Fol .up 0 .up (rep k [d, u]) ∧ ex .up (rep k [d, u]) = .up ∧ tot (rep k [d, u]) = k * (u + d)) ∧
    (Fol .down 0 .down (rep k [u, d]) ∧ ex .down (rep k [u, d]) = .down ∧ tot (rep k [u, d]) = k * (u + d)) := by
  have F := rep_facts .up [d, u] (by simp only [tot]; omega) (by simp only [ex, adv1 _ hu])
    (fun s hs => ⟨cmp _ _ _ _ (by simp [hs]), by rw [adv3 _ hd]; exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩))))), trivial⟩) k 0 rfl
  have G := rep_facts .down [u, d] (by simp only [tot]; omega) (by simp only [ex, adv3 _ hd])
    (fun s hs => ⟨cmp _ _ _ _ (by simp [hs]), by rw [adv1 _ hu]; exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩))))), trivial⟩) k 0 rfl
  have e1 : tot [d, u] = u + d := by simp only [tot]; omega
  have e2 : tot [u, d] = u + d := by simp only [tot]; omega
  rw [e1] at F; rw [e2] at G
  exact ⟨F, G⟩

theorem km4 (u d k : Nat) (hu : u % 4 = 1) (hd : d % 4 = 3) : k * (u + d) % 4 = 0 := by
  rw [Nat.mul_mod, show (u + d) % 4 = 0 by omega]; simp

/-- f7 core: f = e + k (u+d) -/
theorem coll7 {A : Nat → Prop} (u d e f k : Nat) (hu : A u) (hd : A d) (he : A e) (hf : A f)
    (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2) (f2 : f % 4 = 2) (n : e ≠ f)
    (h : f = e + k * (u + d)) : Coll A := by
  have F := (pair_facts u d u1 d3 k).1
  have km := km4 u d k u1 d3
  refine coll_mk .up [u] [f] (rep k [d, u] ++ [e]) (by simp only [ex, adv1 _ u1]) (in1 hu) (in1 hf)
    (in_app (in_rep (in2 hd hu) k) (in1 he)) ?_ ⟨cmp _ _ _ _ (by simp), trivial⟩
    (fol_app _ _ _ _ _ F.1 ⟨cmp _ _ _ _ (by rw [F.2.1, F.2.2]; simp [km]), trivial⟩) ?_ ?_
  · cases k with
    | zero => simp only [rep, List.nil_append]; intro h; injection h; omega
    | succ k => simp only [rep, List.cons_append]; intro h; injection h; omega
  · rw [tot_app, F.2.2]; simp only [tot]; omega
  · rw [ex_app, F.2.1]; simp only [ex, adv2u e2, adv2u f2]

/-- f6 core, 2d side, both orders -/
theorem coll6d {A : Nat → Prop} (u d e k : Nat) (hu : A u) (hd : A d) (he : A e)
    (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2)
    (h : e = 2 * d + k * (u + d) ∨ 2 * d = e + k * (u + d)) : Coll A := by
  have F := (pair_facts u d u1 d3 k).1
  have km := km4 u d k u1 d3
  have P : ex .flat [u] = .up := by simp only [ex, adv1 _ u1]
  have D : ∀ s, s % 4 = 0 → Fol .up s .up [d, d] := fun s hs =>
    ⟨cmp _ _ _ _ (by simp [hs]), by rw [adv3 _ d3]; exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩))))), trivial⟩
  rcases h with h|h
  · refine coll_mk .up [u] [e] (rep k [d, u] ++ [d, d]) P (in1 hu) (in1 he)
      (in_app (in_rep (in2 hd hu) k) (in2 hd hd)) ?_ ⟨cmp _ _ _ _ (by simp), trivial⟩
      (fol_app _ _ _ _ _ F.1 (by rw [F.2.1, F.2.2]; exact D _ (by omega))) ?_ ?_
    · cases k <;> simp only [rep, List.nil_append, List.cons_append] <;> intro h <;> injection h <;> omega
    · rw [tot_app, F.2.2]; simp only [tot]; omega
    · rw [ex_app, F.2.1]; simp only [ex, adv2u e2, adv3 _ d3]
  · refine coll_mk .up [u] [d, d] (rep k [d, u] ++ [e]) P (in1 hu) (in2 hd hd)
      (in_app (in_rep (in2 hd hu) k) (in1 he)) ?_ (D 0 rfl)
      (fol_app _ _ _ _ _ F.1 ⟨cmp _ _ _ _ (by rw [F.2.1, F.2.2]; simp [km]), trivial⟩) ?_ ?_
    · cases k with
      | zero => simp [rep]
      | succ k => simp only [rep, List.cons_append]; intro h; injection h with _ h; injection h; omega
    · rw [tot_app, F.2.2]; simp only [tot]; omega
    · rw [ex_app, F.2.1]; simp only [ex, adv2u e2, adv3 _ d3]

/-- f6 core, 2u side -/
theorem coll6u {A : Nat → Prop} (u d e k : Nat) (hu : A u) (hd : A d) (he : A e)
    (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2)
    (h : e = 2 * u + k * (u + d) ∨ 2 * u = e + k * (u + d)) : Coll A := by
  have F := (pair_facts u d u1 d3 k).2
  have km := km4 u d k u1 d3
  have P : ex .flat [d] = .down := by simp only [ex, adv3 _ d3]
  have D : ∀ s, s % 4 = 0 → Fol .down s .down [u, u] := fun s hs =>
    ⟨cmp _ _ _ _ (by simp [hs]), by rw [adv1 _ u1]; exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩))))), trivial⟩
  rcases h with h|h
  · refine coll_mk .down [d] [e] (rep k [u, d] ++ [u, u]) P (in1 hd) (in1 he)
      (in_app (in_rep (in2 hu hd) k) (in2 hu hu)) ?_ ⟨cmp _ _ _ _ (by simp), trivial⟩
      (fol_app _ _ _ _ _ F.1 (by rw [F.2.1, F.2.2]; exact D _ (by omega))) ?_ ?_
    · cases k <;> simp only [rep, List.nil_append, List.cons_append] <;> intro h <;> injection h <;> omega
    · rw [tot_app, F.2.2]; simp only [tot]; omega
    · rw [ex_app, F.2.1]; simp only [ex, adv2d e2, adv1 _ u1]
  · refine coll_mk .down [d] [u, u] (rep k [u, d] ++ [e]) P (in1 hd) (in2 hu hu)
      (in_app (in_rep (in2 hu hd) k) (in1 he)) ?_ (D 0 rfl)
      (fol_app _ _ _ _ _ F.1 ⟨cmp _ _ _ _ (by rw [F.2.1, F.2.2]; simp [km]), trivial⟩) ?_ ?_
    · cases k with
      | zero => simp [rep]
      | succ k => simp only [rep, List.cons_append]; intro h; injection h with _ h; injection h; omega
    · rw [tot_app, F.2.2]; simp only [tot]; omega
    · rw [ex_app, F.2.1]; simp only [ex, adv2d e2, adv1 _ u1]

/-- two letters, both silent at p, commute -/
theorem swap {A : Nat → Prop} (p : Mode) (pre : List Nat) (a b : Nat) (ip : In A pre)
    (hp : ex .flat pre = p) (ha : A a) (hb : A b) (n : a ≠ b)
    (h : (a % 4 = 0 ∧ b % 4 = 0) ∨ (p = .down ∧ b % 4 = 1 ∧ (a % 4 = 0 ∨ a % 4 = 1)) ∨
      (p = .up ∧ b % 4 = 3 ∧ (a % 4 = 0 ∨ a % 4 = 3))) : Coll A := by
  refine coll_mk p pre [a, b] [b, a] hp ip (in2 ha hb) (in2 hb ha)
    (by intro h; injection h; omega) ⟨cmp _ _ _ _ (by simp), ?_, trivial⟩
    ⟨cmp _ _ _ _ (by simp), ?_, trivial⟩ (by simp only [tot]; omega) ?_
  · rcases h with ⟨h,_⟩|⟨h',_,h|h⟩|⟨h',_,h|h⟩ <;>
      first | rw [adv0 _ h] | rw [adv1 _ h, h'] | rw [adv3 _ h, h']
    all_goals exact cmp _ _ _ _ (by simp [h])
  · rcases h with ⟨_,h⟩|⟨h',h,_⟩|⟨h',h,_⟩ <;>
      first | rw [adv0 _ h] | rw [adv1 _ h, h'] | rw [adv3 _ h, h']
    all_goals exact cmp _ _ _ _ (by simp [h])
  · rcases h with ⟨h,k⟩|⟨h',k,h|h⟩|⟨h',k,h|h⟩ <;> simp only [ex] <;>
      first | rw [adv0 _ h, adv0 _ k, adv0 _ h] | rw [adv1 _ k, adv1 _ k, adv0 _ h]
            | rw [adv1 _ k, adv1 _ h] | rw [adv3 _ k, adv3 _ k, adv0 _ h] | rw [adv3 _ k, adv3 _ h]

theorem coll_of_pattern {A : Nat → Prop} (P : Pattern A) : Coll A := by
  cases P with
  | f1 z y hz hy n z0 y0 => exact swap .flat [] z y (in_nil A) rfl hz hy n (Or.inl ⟨z0, y0⟩)
  | f2 z a b hz ha hb n z0 a0 e =>
    obtain ⟨k, h|h⟩ := mod_split a b z e
    · exact coll2 z a b k hz ha hb n z0 a0 h
    · refine coll2 z b a k hz hb ha (Ne.symm n) z0 ?_ h
      have : k * z % 4 = 0 := by rw [Nat.mul_mod, z0]; simp
      omega
  | f3 z a b hz ha hb z0 o b0 n =>
    obtain ⟨pre, ip, ⟨h, e⟩|⟨h, e⟩⟩ := exists_pre a b ha hb o b0 n
    · exact swap .down pre z a ip e hz ha (by omega) (Or.inr (Or.inl ⟨rfl, h, Or.inl z0⟩))
    · exact swap .up pre z a ip e hz ha (by omega) (Or.inr (Or.inr ⟨rfl, h, Or.inl z0⟩))
  | f4 a c b ha hc hb o n c1 b0 m =>
    obtain ⟨pre, ip, ⟨h, e⟩|⟨h, e⟩⟩ := exists_pre a b ha hb o b0 m
    · exact swap .down pre a c ip e ha hc n (Or.inr (Or.inl ⟨rfl, by omega, Or.inr h⟩))
    · exact swap .up pre a c ip e ha hc n (Or.inr (Or.inr ⟨rfl, by omega, Or.inr h⟩))
  | f5 a ha hb o =>
    have b2 : (2 * a) % 4 = 2 := by omega
    have h : a % 4 = 1 ∨ a % 4 = 3 := by omega
    rcases h with h|h
    · exact coll_mk .down [a, 2*a] [2*a] [a, a] (by simp only [ex, adv1 _ h, adv2u b2])
        (in2 ha hb) (in1 hb) (in2 ha ha) (by simp) ⟨cmp _ _ _ _ (by simp), trivial⟩
        ⟨cmp _ _ _ _ (by simp), by rw [adv1 _ h]; exact cmp _ _ _ _ (by simp [h]), trivial⟩
        (by simp only [tot]; omega) (by simp only [ex, adv1 _ h, adv2d b2])
    · exact coll_mk .up [a, 2*a] [2*a] [a, a] (by simp only [ex, adv3 _ h, adv2d b2])
        (in2 ha hb) (in1 hb) (in2 ha ha) (by simp) ⟨cmp _ _ _ _ (by simp), trivial⟩
        ⟨cmp _ _ _ _ (by simp), by rw [adv3 _ h]; exact cmp _ _ _ _ (by simp [h]), trivial⟩
        (by simp only [tot]; omega) (by simp only [ex, adv3 _ h, adv2u b2])
  | f6 u d e hu hd he u1 d3 e2 h =>
    rcases h with h|h
    · obtain ⟨k, g⟩ := mod_split (2*u) e (u+d) h.symm
      exact coll6u u d e k hu hd he u1 d3 e2 g
    · obtain ⟨k, g⟩ := mod_split (2*d) e (u+d) h.symm
      exact coll6d u d e k hu hd he u1 d3 e2 g
  | f7 u d e f hu hd he hf u1 d3 e2 f2 n h =>
    obtain ⟨k, g|g⟩ := mod_split e f (u+d) h
    · exact coll7 u d e f k hu hd he hf u1 d3 e2 f2 n g
    · exact coll7 u d f e k hu hd hf he u1 d3 f2 e2 (Ne.symm n) g
  | f8 s d hs hd s12 d3 =>
    rcases s12 with rfl|rfl
    · refine coll_mk .down [d] [1, d, 1] [d, 1, 1] (by simp only [ex, adv3 _ d3]) (in1 hd)
        (in_cons hs (in2 hd hs)) (in_cons hd (in2 hs hs)) (by intro h; injection h; omega)
        ⟨?_, ?_, ?_, trivial⟩ ⟨?_, ?_, ?_, trivial⟩ (by simp only [tot]; omega)
        (by simp only [ex, adv3 _ d3, adv1 _ (show 1 % 4 = 1 from rfl)])
      all_goals try simp only [adv3 _ d3, adv1 _ (show 1 % 4 = 1 from rfl)]
      all_goals exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩)))))
    · refine coll_mk .up [d, 2] [2, 2, d, d] [d, d, 2, 2]
        (by simp only [ex, adv3 _ d3, adv2d (show 2 % 4 = 2 from rfl)]) (in2 hd hs)
        (in_cons hs (in_cons hs (in2 hd hd))) (in_cons hd (in_cons hd (in2 hs hs)))
        (by intro h; injection h; omega)
        ⟨?_, ?_, ?_, ?_, trivial⟩ ⟨?_, ?_, ?_, ?_, trivial⟩ (by simp only [tot]; omega)
        (by simp only [ex, adv3 _ d3, adv2d (show 2 % 4 = 2 from rfl), adv2u (show 2 % 4 = 2 from rfl)])
      all_goals try simp only [adv3 _ d3, adv2d (show 2 % 4 = 2 from rfl), adv2u (show 2 % 4 = 2 from rfl)]
      all_goals exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩)))))
  | f9 e f h1 he hf e2 f2 n =>
    refine coll_mk .up [1] [e, 1, 1, f] [f, 1, 1, e] rfl (in1 h1)
      (in_cons he (in_cons h1 (in2 h1 hf))) (in_cons hf (in_cons h1 (in2 h1 he)))
      (by intro h; injection h; omega)
      ⟨?_, ?_, ?_, ?_, trivial⟩ ⟨?_, ?_, ?_, ?_, trivial⟩ (by simp only [tot]; omega)
      (by simp only [ex, adv1 _ (show 1 % 4 = 1 from rfl), adv2u e2, adv2u f2])
    all_goals try simp only [adv1 _ (show 1 % 4 = 1 from rfl), adv2u e2, adv2u f2]
    all_goals exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩)))))
  | f10 u e h2 hu he u1 e2 n =>
    refine coll_mk .up [u] [e, 2, 2] [2, 2, e] (by simp only [ex, adv1 _ u1]) (in1 hu)
      (in_cons he (in2 h2 h2)) (in_cons h2 (in2 h2 he)) (by intro h; injection h; omega)
      ⟨?_, ?_, ?_, trivial⟩ ⟨?_, ?_, ?_, trivial⟩ (by simp only [tot]; omega)
      (by simp only [ex, adv2d (show 2 % 4 = 2 from rfl), adv2u (show 2 % 4 = 2 from rfl), adv2u e2])
    all_goals try simp only [adv2d (show 2 % 4 = 2 from rfl), adv2u (show 2 % 4 = 2 from rfl), adv2u e2]
    all_goals exact cmp _ _ _ _ (by first
        | exact Or.inl ⟨rfl, rfl, by omega⟩ | exact Or.inr (Or.inl ⟨rfl, by omega⟩)
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inl ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr (Or.inr ⟨by omega, by omega⟩)⟩))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inl (by omega)⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨by omega, by omega⟩⟩)))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, by omega, by omega⟩))))
        | exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, by omega, by omega⟩)))))
end RneFree
