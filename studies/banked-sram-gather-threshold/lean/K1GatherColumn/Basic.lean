/-
K1 / Basic: finite sums, balanced layouts, conflict bounds, and the exact equivalence between
bounded-multiplicity layouts and integer incidence matrices.
-/

namespace K1GatherColumn

/-! ## Finite sums over an initial segment of `Nat` -/

/-- `sumN n f = f 0 + ... + f (n - 1)`. -/
def sumN : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumN n f + f n

/-- Number of `i < n` with `P i = true`. -/
def cntN (n : Nat) (P : Nat → Bool) : Nat := sumN n (fun i => (P i).toNat)

theorem sumN_succ (n : Nat) (f : Nat → Nat) : sumN (n + 1) f = sumN n f + f n := rfl

theorem sumN_congr {n : Nat} {f g : Nat → Nat} (h : ∀ i, i < n → f i = g i) :
    sumN n f = sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumN_succ, sumN_succ, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumN_le {n : Nat} {f g : Nat → Nat} (h : ∀ i, i < n → f i ≤ g i) :
    sumN n f ≤ sumN n g := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h n (by omega)
    rw [sumN_succ, sumN_succ]; omega

theorem sumN_zero {n : Nat} {f : Nat → Nat} (h : ∀ i, i < n → f i = 0) : sumN n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumN_succ, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumN_const (n c : Nat) : sumN n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => rw [sumN_succ, ih, Nat.succ_mul]

theorem sumN_add (n : Nat) (f g : Nat → Nat) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumN_succ, sumN_succ, sumN_succ, ih]; omega

theorem sumN_mul_left (n c : Nat) (f : Nat → Nat) :
    sumN n (fun i => c * f i) = c * sumN n f := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumN_succ, sumN_succ, ih, Nat.mul_add]

theorem sumN_mul_right (n c : Nat) (f : Nat → Nat) :
    sumN n (fun i => f i * c) = sumN n f * c := by
  rw [Nat.mul_comm, ← sumN_mul_left]
  exact sumN_congr (fun i _ => Nat.mul_comm _ _)

theorem sumN_swap (n m : Nat) (f : Nat → Nat → Nat) :
    sumN n (fun i => sumN m (fun j => f i j)) = sumN m (fun j => sumN n (fun i => f i j)) := by
  induction n with
  | zero => exact (sumN_zero (fun _ _ => rfl)).symm
  | succ n ih =>
    rw [sumN_succ, ih, ← sumN_add]
    exact sumN_congr (fun _ _ => rfl)

theorem sumN_split (a b : Nat) (f : Nat → Nat) :
    sumN (a + b) f = sumN a f + sumN b (fun j => f (a + j)) := by
  induction b with
  | zero => rfl
  | succ b ih => rw [← Nat.add_assoc, sumN_succ, sumN_succ, ih]; omega

theorem sumN_prod (a b : Nat) (f : Nat → Nat) :
    sumN (a * b) f = sumN a (fun i => sumN b (fun j => f (i * b + j))) := by
  induction a with
  | zero => rw [Nat.zero_mul]; rfl
  | succ a ih => rw [Nat.succ_mul, sumN_split, ih, sumN_succ]

theorem le_sumN {n : Nat} {f : Nat → Nat} {i : Nat} (hi : i < n) : f i ≤ sumN n f := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sumN_succ]
    by_cases h : i < n
    · have := ih h; omega
    · have : i = n := by omega
      subst this; omega

theorem sumN_pos {n : Nat} {f : Nat → Nat} (h : 0 < sumN n f) : ∃ i, i < n ∧ 0 < f i := by
  induction n with
  | zero => exact absurd h (Nat.lt_irrefl 0)
  | succ n ih =>
    by_cases h' : 0 < f n
    · exact ⟨n, Nat.lt_succ_self n, h'⟩
    · rw [sumN_succ] at h
      obtain ⟨i, hi, hf⟩ := ih (by omega)
      exact ⟨i, by omega, hf⟩

theorem sumN_eq_zero {n : Nat} {f : Nat → Nat} (h : sumN n f = 0) : ∀ i, i < n → f i = 0 := by
  intro i hi
  have := le_sumN (f := f) hi
  omega

/-- A sum supported at one index. -/
theorem sumN_single {n : Nat} {f : Nat → Nat} {a : Nat} (ha : a < n)
    (h : ∀ i, i < n → i ≠ a → f i = 0) : sumN n f = f a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sumN_succ]
    by_cases hn : n = a
    · subst hn
      rw [sumN_zero (fun i hi => h i (by omega) (by omega))]; omega
    · rw [ih (by omega) (fun i hi hne => h i (by omega) hne), h n (by omega) hn, Nat.add_zero]

theorem sumN_mono {n m : Nat} (h : n ≤ m) (f : Nat → Nat) : sumN n f ≤ sumN m f := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [sumN_split]; omega

/-! ## Counting -/

theorem cntN_succ (n : Nat) (P : Nat → Bool) : cntN (n + 1) P = cntN n P + (P n).toNat := rfl

theorem toNat_le_one (b : Bool) : b.toNat ≤ 1 := by cases b <;> decide

theorem toNat_decide_true {p : Prop} [Decidable p] (h : p) : (decide p).toNat = 1 := by
  rw [decide_eq_true h]; rfl

theorem toNat_decide_false {p : Prop} [Decidable p] (h : ¬ p) : (decide p).toNat = 0 := by
  rw [decide_eq_false h]; rfl

theorem toNat_pos {b : Bool} (h : 0 < b.toNat) : b = true := by
  cases b with
  | true => rfl
  | false => exact absurd h (Nat.lt_irrefl 0)

theorem toNat_mono {a b : Bool} (h : a = true → b = true) : a.toNat ≤ b.toNat := by
  cases a with
  | false => exact Nat.zero_le _
  | true => rw [h rfl]; exact Nat.le_refl _

theorem cntN_congr {n : Nat} {P Q : Nat → Bool} (h : ∀ i, i < n → P i = Q i) :
    cntN n P = cntN n Q := sumN_congr (fun i hi => by rw [h i hi])

theorem cntN_mono {n : Nat} {P Q : Nat → Bool} (h : ∀ i, i < n → P i = true → Q i = true) :
    cntN n P ≤ cntN n Q := sumN_le (fun i hi => toNat_mono (h i hi))

theorem cntN_le (n : Nat) (P : Nat → Bool) : cntN n P ≤ n := by
  have h : cntN n P ≤ sumN n (fun _ => 1) := sumN_le (fun i _ => toNat_le_one (P i))
  rw [sumN_const] at h; omega

theorem cntN_pos {n : Nat} {P : Nat → Bool} (h : 0 < cntN n P) : ∃ i, i < n ∧ P i = true := by
  obtain ⟨i, hi, hp⟩ := sumN_pos h
  exact ⟨i, hi, toNat_pos hp⟩

theorem cntN_pos_of {n : Nat} {P : Nat → Bool} {i : Nat} (hi : i < n) (h : P i = true) :
    0 < cntN n P := by
  have := le_sumN (f := fun i => (P i).toNat) hi
  have h1 : (P i).toNat = 1 := by rw [h]; rfl
  unfold cntN; omega

theorem cntN_split_not (n : Nat) (P : Nat → Bool) : cntN n P + cntN n (fun i => !P i) = n := by
  unfold cntN
  rw [← sumN_add]
  have h : sumN n (fun i => (P i).toNat + (!P i).toNat) = sumN n (fun _ => 1) :=
    sumN_congr (fun i _ => by cases P i <;> rfl)
  rw [h, sumN_const]; omega

/-- Counting the points equal to a given `a < n` gives one. -/
theorem cntN_eq {n a : Nat} (ha : a < n) : cntN n (fun i => decide (i = a)) = 1 := by
  unfold cntN
  rw [sumN_single ha (fun i _ hne => toNat_decide_false hne)]
  exact toNat_decide_true rfl

/-- A predicate with at most one solution counts at most one. -/
theorem cntN_le_one {n : Nat} {P : Nat → Bool}
    (h : ∀ i j, i < n → j < n → P i = true → P j = true → i = j) : cntN n P ≤ 1 := by
  by_cases h0 : 0 < cntN n P
  · obtain ⟨a, ha, hP⟩ := cntN_pos h0
    have : cntN n P ≤ cntN n (fun i => decide (i = a)) :=
      cntN_mono (fun i hi hi' => decide_eq_true (h i a hi ha hi' hP))
    rw [cntN_eq ha] at this; exact this
  · omega

/-- Weighted double counting: `P` is covered by `m` cells each holding at most one point. -/
theorem cntN_le_of_inj {n m : Nat} {P : Nat → Bool} (g : Nat → Nat)
    (hg : ∀ i, i < n → P i = true → g i < m)
    (hinj : ∀ i j, i < n → j < n → P i = true → P j = true → g i = g j → i = j) :
    cntN n P ≤ m := by
  have h1 : cntN n P ≤ sumN n (fun i => cntN m (fun k => P i && decide (k = g i))) := by
    apply sumN_le
    intro i hi
    by_cases hP : P i = true
    · have h2 := cntN_pos_of (P := fun k => P i && decide (k = g i)) (hg i hi hP)
        (by rw [hP]; simp)
      have := toNat_le_one (P i)
      omega
    · have : P i = false := by simpa using hP
      rw [this]; exact Nat.zero_le _
  have h2 : sumN n (fun i => cntN m (fun k => P i && decide (k = g i)))
      = sumN m (fun k => cntN n (fun i => P i && decide (k = g i))) :=
    sumN_swap n m (fun i k => (P i && decide (k = g i)).toNat)
  have h3 : sumN m (fun k => cntN n (fun i => P i && decide (k = g i))) ≤ sumN m (fun _ => 1) := by
    apply sumN_le
    intro k _
    apply cntN_le_one
    intro i j hi hj h h'
    have e := (Bool.and_eq_true _ _).mp h
    have e' := (Bool.and_eq_true _ _).mp h'
    exact hinj i j hi hj e.1 e'.1 ((of_decide_eq_true e.2).symm.trans (of_decide_eq_true e'.2))
  rw [sumN_const] at h3
  omega

/-- Constructive pigeonhole: a map into fewer cells has an explicit collision. -/
theorem exists_collision {n m : Nat} (g : Nat → Nat) (hnm : m < n) (hg : ∀ i, i < n → g i < m) :
    ∃ i j, i < j ∧ j < n ∧ g i = g j := by
  by_cases h : ∃ j, j < n ∧ ∃ i, i < j ∧ g i = g j
  · obtain ⟨j, hj, i, hi, e⟩ := h
    exact ⟨i, j, hi, hj, e⟩
  · have hle : cntN n (fun _ => true) ≤ m := by
      apply cntN_le_of_inj g (fun i hi _ => hg i hi)
      intro i j hi hj _ _ e
      by_cases h1 : i < j
      · exact absurd ⟨j, hj, i, h1, e⟩ h
      · by_cases h2 : j < i
        · exact absurd ⟨i, hi, j, h2, e.symm⟩ h
        · omega
    have : cntN n (fun _ => true) = n := by
      have h1 : cntN n (fun _ => true) = sumN n (fun _ => 1) := rfl
      rw [h1, sumN_const]; omega
    exfalso; omega

/-! ## Sums over `Fin n` -/

/-- Sum of `f` over all of `Fin n`. -/
def sumFin (n : Nat) (f : Fin n → Nat) : Nat := ((List.finRange n).map f).sum

/-- Number of coordinates of `f` that are nonzero. -/
def supportCount (n : Nat) (f : Fin n → Nat) : Nat :=
  (List.finRange n).countP (fun i => decide (0 < f i))

/-- Extension by zero of a function on `Fin n`. -/
def ext0 {n : Nat} (f : Fin n → Nat) (i : Nat) : Nat := if h : i < n then f ⟨i, h⟩ else 0

theorem ext0_val {n : Nat} (f : Fin n → Nat) (i : Fin n) : ext0 f i.val = f i := by
  unfold ext0; rw [dite_eq_left i.isLt]

theorem sumFin_eq (n : Nat) (f : Nat → Nat) : sumFin n (fun i => f i.val) = sumN n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumFin at ih ⊢
    rw [List.finRange_succ_last, List.map_append, List.sum_append_nat, List.map_map]
    have : ((fun i : Fin (n + 1) => f i.val) ∘ Fin.castSucc) = (fun i : Fin n => f i.val) := rfl
    rw [this, ih]
    simp [sumN_succ]

theorem countP_finRange (n : Nat) (P : Nat → Bool) :
    (List.finRange n).countP (fun i => P i.val) = cntN n P := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.finRange_succ_last, List.countP_append, List.countP_map]
    have : ((fun i : Fin (n + 1) => P i.val) ∘ Fin.castSucc) = (fun i : Fin n => P i.val) := rfl
    rw [this, ih, cntN_succ]
    cases h : P n <;> simp [h]

theorem countP_range (n : Nat) (P : Nat → Bool) : (List.range n).countP P = cntN n P := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.countP_append, ih, cntN_succ]
    cases h : P n <;> simp [h]

theorem sumFin_congr {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  have : f = g := funext h
  rw [this]

theorem sumFin_ext0 (n : Nat) (f : Fin n → Nat) : sumFin n f = sumN n (ext0 f) := by
  rw [← sumFin_eq]
  exact sumFin_congr (fun i => (ext0_val f i).symm)

theorem countP_as_sum (n : Nat) (P : Fin n → Bool) :
    (List.finRange n).countP P = sumFin n (fun i => (P i).toNat) := by
  rw [sumFin_ext0]
  have h := countP_finRange n (fun i => decide (0 < ext0 (fun i => (P i).toNat) i))
  have e : (fun i : Fin n => decide (0 < ext0 (fun i => (P i).toNat) i.val)) = P := by
    funext i
    rw [ext0_val]
    cases P i <;> rfl
  rw [e] at h
  rw [h]
  apply sumN_congr
  intro i hi
  have e2 : ext0 (fun i => (P i).toNat) i = (P ⟨i, hi⟩).toNat := by unfold ext0; rw [dite_eq_left hi]
  show (decide (0 < ext0 (fun i => (P i).toNat) i)).toNat = _
  rw [e2]
  cases P ⟨i, hi⟩ <;> rfl

theorem sumFin_const (n c : Nat) : sumFin n (fun _ => c) = n * c := by
  rw [sumFin_eq n (fun _ => c), sumN_const]

theorem sumFin_swap (n m : Nat) (f : Fin n → Fin m → Nat) :
    sumFin n (fun i => sumFin m (fun j => f i j)) =
      sumFin m (fun j => sumFin n (fun i => f i j)) := by
  let F : Nat → Nat → Nat := fun a b => if h : a < n then ext0 (f ⟨a, h⟩) b else 0
  have e : ∀ i j, f i j = F i.val j.val := by
    intro i j
    simp only [F]
    rw [dite_eq_left i.isLt]
    exact (ext0_val (f i) j).symm
  have l : sumFin n (fun i => sumFin m (fun j => f i j)) =
      sumN n (fun a => sumN m (fun b => F a b)) := by
    rw [← sumFin_eq]
    apply sumFin_congr; intro i
    rw [← sumFin_eq]
    exact sumFin_congr (fun j => e i j)
  have r : sumFin m (fun j => sumFin n (fun i => f i j)) =
      sumN m (fun b => sumN n (fun a => F a b)) := by
    rw [← sumFin_eq]
    apply sumFin_congr; intro j
    rw [← sumFin_eq n (fun a => F a j.val)]
    exact sumFin_congr (fun i => e i j)
  rw [l, r, sumN_swap]

theorem sumFin_le {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  rw [sumFin_ext0, sumFin_ext0]
  apply sumN_le
  intro i hi
  have := h ⟨i, hi⟩
  unfold ext0
  rw [dite_eq_left hi, dite_eq_left hi]; exact this

theorem countP_eq_fin {n : Nat} (a : Fin n) :
    (List.finRange n).countP (fun i => decide (a = i)) = 1 := by
  have h := countP_finRange n (fun i => decide (i = a.val))
  rw [cntN_eq a.isLt] at h
  rw [← h]
  apply congrArg (fun P => (List.finRange n).countP P)
  funext i
  apply decide_eq_decide.mpr
  exact ⟨fun e => by rw [e], fun e => Fin.ext e.symm⟩

/-! ## Layouts and conflict bounds -/

/-- All `(record, field)` pairs. -/
def allPairs (B p : Nat) : List (Fin B × Fin p) :=
  (List.finRange B).flatMap (fun r => (List.finRange p).map (fun j => (r, j)))

/-- A layout of `B` records with `p` fields over `B` banks in which every bank stores exactly
`p` words. -/
structure BalancedLayout (B p : Nat) where
  /-- The bank holding field `j` of record `r`. -/
  f : Fin B → Fin p → Fin B
  /-- Every bank holds exactly `p` of the `B * p` words. -/
  balanced : ∀ b : Fin B, (allPairs B p).countP (fun rj => decide (f rj.1 rj.2 = b)) = p

/-- Number of records whose field `j` lies in bank `b`. -/
def incidence {B p : Nat} (f : Fin B → Fin p → Fin B) (b : Fin B) (j : Fin p) : Nat :=
  (List.finRange B).countP (fun r => decide (f r j = b))

/-- Every same-field access of `B` records puts at most `h` lanes on one bank. -/
def sameFieldConflictLe {B p : Nat} (f : Fin B → Fin p → Fin B) (h : Nat) : Prop :=
  ∀ b j, incidence f b j ≤ h

/-- Every gather whose `B` lanes read pairwise distinct fields (from arbitrary records) puts at
most `k` lanes on one bank. -/
def gatherConflictLe {B p : Nat} (f : Fin B → Fin p → Fin B) (k : Nat) : Prop :=
  ∀ (j : Fin B → Fin p) (r : Fin B → Fin B), Function.Injective j →
    ∀ b : Fin B, (List.finRange B).countP (fun i => decide (f (r i) (j i) = b)) ≤ k

/-- Integer bank-by-field matrices with row sums `p`, column sums `B`, entries at most `h`, and
at most `k` nonzero entries in each row. -/
def FeasibleMatrix (B p h k : Nat) : Prop :=
  ∃ A : Fin B → Fin p → Nat,
    (∀ b, sumFin p (A b) = p) ∧
    (∀ j, sumFin B (fun b => A b j) = B) ∧
    (∀ b j, A b j ≤ h) ∧
    (∀ b, supportCount p (A b) ≤ k)

/-- Bank loads are the row sums of the incidence matrix. -/
theorem load_eq_sum {B p : Nat} (f : Fin B → Fin p → Fin B) (b : Fin B) :
    (allPairs B p).countP (fun rj => decide (f rj.1 rj.2 = b)) = sumFin p (incidence f b) := by
  unfold allPairs
  rw [List.countP_flatMap]
  have h1 : (List.finRange B).map (List.countP (fun rj : Fin B × Fin p => decide (f rj.1 rj.2 = b)) ∘
      fun r => (List.finRange p).map (fun j => (r, j)))
      = (List.finRange B).map (fun r => sumFin p (fun j => (decide (f r j = b)).toNat)) := by
    apply congrArg (fun g => (List.finRange B).map g)
    funext r
    simp only [Function.comp]
    rw [List.countP_map]
    exact countP_as_sum p (fun j => decide (f r j = b))
  rw [h1]
  have h2 := sumFin_swap B p (fun r j => (decide (f r j = b)).toNat)
  unfold sumFin at h2 ⊢
  rw [h2]
  apply congrArg List.sum
  apply congrArg (fun g => (List.finRange p).map g)
  funext j
  exact (countP_as_sum B (fun r => decide (f r j = b))).symm

theorem incidence_col_sum {B p : Nat} (f : Fin B → Fin p → Fin B) (j : Fin p) :
    sumFin B (fun b => incidence f b j) = B := by
  have h : sumFin B (fun b => incidence f b j)
      = sumFin B (fun b => sumFin B (fun r => (decide (f r j = b)).toNat)) :=
    sumFin_congr (fun b => countP_as_sum B _)
  rw [h, sumFin_swap]
  have h2 : ∀ r : Fin B, sumFin B (fun b => (decide (f r j = b)).toNat) = 1 := by
    intro r
    rw [← countP_as_sum B (fun b => decide (f r j = b)), countP_eq_fin]
  rw [sumFin_congr h2, sumFin_const]; omega

/-! ### From layouts to matrices -/

/-- Fields met by `P`, listed before all the others. -/
def orderedFields (p : Nat) (P : Fin p → Bool) : List (Fin p) :=
  (List.finRange p).filter P ++ (List.finRange p).filter (fun j => !P j)

theorem orderedFields_length (p : Nat) (P : Fin p → Bool) : (orderedFields p P).length = p := by
  unfold orderedFields
  rw [List.length_append, ← List.countP_eq_length_filter, ← List.countP_eq_length_filter,
    countP_as_sum, countP_as_sum, sumFin_ext0, sumFin_ext0, ← sumN_add]
  have : sumN p (fun i => ext0 (fun j => (P j).toNat) i + ext0 (fun j => (!P j).toNat) i)
      = sumN p (fun _ => 1) := by
    apply sumN_congr
    intro i hi
    unfold ext0
    rw [dite_eq_left hi, dite_eq_left hi]
    show (P ⟨i, hi⟩).toNat + (!P ⟨i, hi⟩).toNat = 1
    cases P ⟨i, hi⟩ <;> rfl
  rw [this, sumN_const]; omega

theorem orderedFields_nodup (p : Nat) (P : Fin p → Bool) : (orderedFields p P).Nodup := by
  unfold orderedFields
  rw [List.nodup_append]
  refine ⟨(List.nodup_finRange p).filter _, (List.nodup_finRange p).filter _, ?_⟩
  intro a ha b hb e
  subst e
  have h1 := (List.mem_filter.mp ha).2
  have h2 := (List.mem_filter.mp hb).2
  rw [h1] at h2
  exact Bool.noConfusion h2

theorem gather_bounds_support {B p k : Nat} (f : Fin B → Fin p → Fin B) (hB : 0 < B) (hBp : B ≤ p)
    (hk : k < B) (hg : gatherConflictLe f k) (b : Fin B) :
    supportCount p (incidence f b) ≤ k := by
  let P : Fin p → Bool := fun j => decide (0 < incidence f b j)
  have hlen := orderedFields_length p P
  let j : Fin B → Fin p := fun i =>
    (orderedFields p P)[i.val]'(by rw [hlen]; exact Nat.lt_of_lt_of_le i.isLt hBp)
  have hj : Function.Injective j := by
    intro i i' e
    exact Fin.ext ((orderedFields_nodup p P).getElem_inj.mp e)
  let r : Fin B → Fin B := fun i =>
    ((List.finRange B).find? (fun r => decide (f r (j i) = b))).getD ⟨0, hB⟩
  have hr : ∀ i, 0 < incidence f b (j i) → f (r i) (j i) = b := by
    intro i hi
    obtain ⟨a, ha, hfa⟩ := List.countP_pos_iff.mp hi
    have hs : ((List.finRange B).find? (fun r => decide (f r (j i) = b))).isSome :=
      List.find?_isSome.mpr ⟨a, ha, hfa⟩
    obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp hs
    have hfc := List.find?_some hc
    simp only [r, hc, Option.getD_some]
    exact of_decide_eq_true hfc
  have hle := hg j r hj b
  have hS : ((List.finRange p).filter P).length = supportCount p (incidence f b) := by
    rw [← List.countP_eq_length_filter]; rfl
  by_cases hcon : supportCount p (incidence f b) ≤ k
  · exact hcon
  · exfalso
    have hlow : k + 1 ≤ (List.finRange B).countP (fun i => decide (f (r i) (j i) = b)) := by
      have h1 : cntN B (fun i => decide (i < k + 1)) = k + 1 := by
        obtain ⟨c, hc⟩ := Nat.exists_eq_add_of_le (show k + 1 ≤ B by omega)
        rw [hc]
        unfold cntN
        rw [sumN_split, sumN_congr (g := fun _ => 1)
          (fun i hi => toNat_decide_true hi), sumN_const,
          sumN_zero (fun i _ => toNat_decide_false (by omega))]
        omega
      rw [← h1, ← countP_finRange]
      apply List.countP_mono_left
      intro i _ hi
      have hi' : i.val < k + 1 := of_decide_eq_true hi
      apply decide_eq_true
      apply hr
      have hmem : j i ∈ (List.finRange p).filter P := by
        have hlt : i.val < ((List.finRange p).filter P).length := by rw [hS]; omega
        have e : j i = ((List.finRange p).filter P)[i.val] := by
          simp only [j, orderedFields]
          exact List.getElem_append_left hlt
        rw [e]
        exact List.getElem_mem hlt
      exact of_decide_eq_true (List.mem_filter.mp hmem).2
    omega

/-! ### From matrices to layouts -/

/-- Column `j` as a list of banks, bank `b` repeated `A b j` times. -/
def columnList {B p : Nat} (A : Fin B → Fin p → Nat) (j : Fin p) : List (Fin B) :=
  (List.finRange B).flatMap (fun b => List.replicate (A b j) b)

theorem columnList_length {B p : Nat} (A : Fin B → Fin p → Nat) (j : Fin p) :
    (columnList A j).length = sumFin B (fun b => A b j) := by
  unfold columnList sumFin
  rw [List.length_flatMap]
  simp only [List.length_replicate]

theorem countP_replicate_eq {α : Type} (P : α → Bool) (a : α) (n : Nat) :
    (List.replicate n a).countP P = if P a = true then n else 0 := by
  induction n with
  | zero => cases P a <;> rfl
  | succ n ih =>
    rw [List.replicate_succ, List.countP_cons, ih]
    cases P a <;> rfl

theorem columnList_countP {B p : Nat} (A : Fin B → Fin p → Nat) (j : Fin p) (b : Fin B) :
    (columnList A j).countP (fun c => decide (c = b)) = A b j := by
  unfold columnList
  rw [List.countP_flatMap]
  have h1 : (List.finRange B).map (List.countP (fun c => decide (c = b)) ∘
      fun b' => List.replicate (A b' j) b')
      = (List.finRange B).map (fun b' => if b' = b then A b j else 0) := by
    apply congrArg (fun g => (List.finRange B).map g)
    funext b'
    simp only [Function.comp, countP_replicate_eq, decide_eq_true_eq]
    by_cases e : b' = b
    · rw [ite_eq_left e, ite_eq_left e, e]
    · rw [ite_eq_right e, ite_eq_right e]
  rw [h1]
  have h2 : sumFin B (fun b' => if b' = b then A b j else 0)
      = sumN B (fun i => if i = b.val then A b j else 0) := by
    rw [← sumFin_eq]
    apply sumFin_congr
    intro i
    by_cases e : i = b
    · rw [ite_eq_left e, ite_eq_left (by rw [e])]
    · rw [ite_eq_right e, ite_eq_right (fun h => e (Fin.ext h))]
  have h3 : sumFin B (fun b' => if b' = b then A b j else 0) = A b j := by
    rw [h2, sumN_single b.isLt (fun i _ hne => ite_eq_right hne), ite_eq_left rfl]
  exact h3

theorem countP_getElem {α : Type} (l : List α) (P : α → Bool) (n : Nat) (hn : l.length = n) :
    (List.finRange n).countP (fun i : Fin n => P (l[i.val]'(by rw [hn]; exact i.isLt)))
      = l.countP P := by
  subst hn
  have h : (List.finRange l.length).map (fun i => l[i.val]) = l := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2; simp
  have h2 := List.countP_map (p := P) (f := fun i : Fin l.length => l[i.val])
    (l := List.finRange l.length)
  rw [h] at h2
  exact h2.symm

/-- An injective choice of columns cannot meet more columns than there are. -/
theorem countP_inj_le {B p : Nat} (P : Fin p → Bool) (j : Fin B → Fin p)
    (hj : Function.Injective j) :
    (List.finRange B).countP (fun i => P (j i)) ≤ (List.finRange p).countP P := by
  let Q : Nat → Bool := fun a => if h : a < p then P ⟨a, h⟩ else false
  let g : Nat → Nat := fun i => if h : i < B then (j ⟨i, h⟩).val else 0
  have hQ : ∀ c : Fin p, Q c.val = P c := by
    intro c; simp only [Q]; rw [dite_eq_left c.isLt]
  have hgv : ∀ i : Fin B, g i.val = (j i).val := by
    intro i; simp only [g]; rw [dite_eq_left i.isLt]
  have e1 : (fun i : Fin B => P (j i)) = fun i : Fin B => Q (g i.val) := by
    funext i; rw [hgv, hQ]
  have e2 : P = fun c : Fin p => Q c.val := by funext c; rw [hQ]
  rw [e1, countP_finRange B (fun i => Q (g i)), e2, countP_finRange p Q]
  -- swap the count over pairs `(i, c)` with `c = g i`
  have h1 : cntN B (fun i => Q (g i))
      ≤ sumN B (fun i => sumN p (fun c => (Q c && decide (c = g i)).toNat)) := by
    apply sumN_le
    intro i hi
    have hlt : g i < p := by rw [hgv ⟨i, hi⟩]; exact (j ⟨i, hi⟩).isLt
    have h2 := le_sumN (f := fun c => (Q c && decide (c = g i)).toNat) hlt
    simp only [decide_true, Bool.and_true] at h2
    exact h2
  rw [sumN_swap] at h1
  refine Nat.le_trans h1 (sumN_le ?_)
  intro c _
  cases hc : Q c with
  | false => exact Nat.le_of_eq (sumN_zero (fun _ _ => rfl))
  | true =>
    refine cntN_le_one (P := fun i => true && decide (c = g i)) ?_
    intro i i' hi hi' h h'
    have a1 := of_decide_eq_true (((Bool.and_eq_true _ _).mp h).2)
    have a2 := of_decide_eq_true (((Bool.and_eq_true _ _).mp h').2)
    have a3 := a1.symm.trans a2
    rw [hgv ⟨i, hi⟩, hgv ⟨i', hi'⟩] at a3
    exact Fin.mk.inj (hj (Fin.ext a3))

/-- **Layout/matrix equivalence.**  A balanced `B × p` layout with same-field conflict at most
`h` and distinct-field gather conflict at most `k` exists exactly when the integer matrix problem
is feasible. -/
theorem balancedLayout_iff_feasibleMatrix {B p h k : Nat} (hB : 0 < B) (hBp : B ≤ p)
    (hk : k < B) :
    (∃ L : BalancedLayout B p, sameFieldConflictLe L.f h ∧ gatherConflictLe L.f k) ↔
      FeasibleMatrix B p h k := by
  constructor
  · rintro ⟨L, hs, hg⟩
    refine ⟨incidence L.f, ?_, incidence_col_sum L.f, hs, ?_⟩
    · intro b; rw [← load_eq_sum]; exact L.balanced b
    · exact gather_bounds_support L.f hB hBp hk hg
  · rintro ⟨A, hrow, hcol, hcap, hsup⟩
    have hlen : ∀ j, (columnList A j).length = B := by
      intro j; rw [columnList_length]; exact hcol j
    let f : Fin B → Fin p → Fin B := fun r j =>
      (columnList A j)[r.val]'(by rw [hlen j]; exact r.isLt)
    have hinc : ∀ b j, incidence f b j = A b j := by
      intro b j
      have := countP_getElem (columnList A j) (fun c => decide (c = b)) B (hlen j)
      rw [columnList_countP] at this
      exact this
    have hbal : ∀ b : Fin B,
        (allPairs B p).countP (fun rj => decide (f rj.1 rj.2 = b)) = p := by
      intro b
      rw [load_eq_sum, sumFin_congr (hinc b)]
      exact hrow b
    refine ⟨⟨f, hbal⟩, ?_, ?_⟩
    · intro b j
      have := hcap b j
      rw [← hinc b j] at this
      exact this
    · intro j r hj b
      have h1 : (List.finRange B).countP (fun i => decide (f (r i) (j i) = b))
          ≤ (List.finRange B).countP (fun i => decide (0 < A b (j i))) := by
        apply List.countP_mono_left
        intro i _ hi
        apply decide_eq_true
        rw [← hinc b (j i)]
        exact List.countP_pos_iff.mpr ⟨r i, List.mem_finRange _, hi⟩
      have h2 := countP_inj_le (fun c => decide (0 < A b c)) j hj
      have h3 := hsup b
      unfold supportCount at h3
      exact Nat.le_trans h1 (Nat.le_trans h2 h3)

/-! ## `Nat`-indexed form of the matrix problem -/

/-- `FeasibleMatrix` with total functions on `Nat`, used for index arithmetic. -/
theorem feasible_of_nat {B p h k : Nat} (A : Nat → Nat → Nat)
    (hrow : ∀ b, b < B → sumN p (A b) = p)
    (hcol : ∀ j, j < p → sumN B (fun b => A b j) = B)
    (hcap : ∀ b j, b < B → j < p → A b j ≤ h)
    (hsup : ∀ b, b < B → cntN p (fun j => decide (0 < A b j)) ≤ k) :
    FeasibleMatrix B p h k := by
  refine ⟨fun b j => A b.val j.val, ?_, ?_, ?_, ?_⟩
  · intro b; rw [sumFin_eq p (A b.val)]; exact hrow b.val b.isLt
  · intro j; rw [sumFin_eq B (fun b => A b j.val)]; exact hcol j.val j.isLt
  · intro b j; exact hcap b.val j.val b.isLt j.isLt
  · intro b
    have := hsup b.val b.isLt
    rw [← countP_finRange] at this
    exact this

theorem nat_of_feasible {B p h k : Nat} (hF : FeasibleMatrix B p h k) :
    ∃ A : Nat → Nat → Nat,
      (∀ b, b < B → sumN p (A b) = p) ∧
      (∀ j, j < p → sumN B (fun b => A b j) = B) ∧
      (∀ b j, b < B → j < p → A b j ≤ h) ∧
      (∀ b, b < B → cntN p (fun j => decide (0 < A b j)) ≤ k) := by
  obtain ⟨A, hrow, hcol, hcap, hsup⟩ := hF
  let A' : Nat → Nat → Nat := fun b j =>
    if hb : b < B then (if hj : j < p then A ⟨b, hb⟩ ⟨j, hj⟩ else 0) else 0
  have e : ∀ (b : Fin B) (j : Fin p), A' b.val j.val = A b j := by
    intro b j
    simp only [A']
    rw [dite_eq_left b.isLt, dite_eq_left j.isLt]
  refine ⟨A', ?_, ?_, ?_, ?_⟩
  · intro b hb
    rw [← sumFin_eq, sumFin_congr (fun j => e ⟨b, hb⟩ j)]
    exact hrow ⟨b, hb⟩
  · intro j hj
    rw [← sumFin_eq B (fun b => A' b j), sumFin_congr (fun b => e b ⟨j, hj⟩)]
    exact hcol ⟨j, hj⟩
  · intro b j hb hj
    have := hcap ⟨b, hb⟩ ⟨j, hj⟩
    rw [← e] at this
    exact this
  · intro b hb
    have h1 := hsup ⟨b, hb⟩
    unfold supportCount at h1
    rw [← countP_finRange]
    have h2 : (fun j : Fin p => decide (0 < A' b j.val)) = fun j => decide (0 < A ⟨b, hb⟩ j) := by
      funext j; rw [← e]
    rw [h2]; exact h1

end K1GatherColumn
