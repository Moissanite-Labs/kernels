import K1GatherColumn.Obstruction

/-
K1 / IntervalCompletion: explicit matrices.  Overlaps of two interval partitions supply the
partial entries, a cyclic fill supplies the full entries.
-/

namespace K1GatherColumn

/-! ## Interval overlaps -/

/-- Length of the overlap of `[i * x, (i + 1) * x)` and `[j * y, (j + 1) * y)`. -/
def overlap (x y i j : Nat) : Nat := min ((i + 1) * x) ((j + 1) * y) - max (i * x) (j * y)

theorem overlap_comm (x y i j : Nat) : overlap x y i j = overlap y x j i := by
  unfold overlap; rw [Nat.min_comm, Nat.max_comm]

theorem overlap_le_left (x y i j : Nat) : overlap x y i j ≤ x := by
  unfold overlap
  have : (i + 1) * x = i * x + x := Nat.succ_mul i x
  omega

theorem overlap_pos {x y i j : Nat} (h : 0 < overlap x y i j) :
    i * x < (j + 1) * y ∧ j * y < (i + 1) * x := by
  unfold overlap at h
  constructor <;> omega

theorem sum_overlap_aux (lo hi y n : Nat) (h : lo ≤ hi) :
    sumN n (fun j => min hi ((j + 1) * y) - max lo (j * y))
      = min hi (n * y) - min lo (n * y) := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    have e : (n + 1) * y = n * y + y := Nat.succ_mul n y
    rw [sumN_succ, ih, e]; omega

theorem overlap_row_sum {x y i n : Nat} (h : (i + 1) * x ≤ n * y) :
    sumN n (fun j => overlap x y i j) = x := by
  have e : (i + 1) * x = i * x + x := Nat.succ_mul i x
  have h1 := sum_overlap_aux (i * x) ((i + 1) * x) y n (by omega)
  unfold overlap
  rw [h1]; omega

theorem overlap_col_sum {x y j n : Nat} (h : (j + 1) * y ≤ n * x) :
    sumN n (fun i => overlap x y i j) = y := by
  rw [sumN_congr (fun i _ => overlap_comm x y i j)]
  exact overlap_row_sum h

/-- A row interval no longer than the columns meets at most two of them. -/
theorem overlap_row_support {x y i n : Nat} (hy : 0 < y) (hxy : x ≤ y) :
    cntN n (fun j => decide (0 < overlap x y i j)) ≤ 2 := by
  have key : ∀ j, decide (0 < overlap x y i j) = true → i * x / y ≤ j ∧ j ≤ i * x / y + 1 := by
    intro j hj
    obtain ⟨h1, h2⟩ := overlap_pos (of_decide_eq_true hj)
    have e : (i + 1) * x = i * x + x := Nat.succ_mul i x
    refine ⟨Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hy).mpr h1), ?_⟩
    rw [← Nat.add_div_right _ hy]
    apply (Nat.le_div_iff_mul_le hy).mpr
    omega
  apply cntN_le_of_inj (fun j => j - i * x / y)
  · intro j _ hj
    have := key j hj
    show j - i * x / y < 2
    omega
  · intro j j' _ _ hj hj' e
    have h1 := key j hj
    have h2 := key j' hj'
    have e' : j - i * x / y = j' - i * x / y := e
    omega

/-! ## Cyclic fill -/

/-- Row `i` receives `a i` consecutive slots of a cyclic list of `m` columns. -/
def fill (a : Nat → Nat) (m i j : Nat) : Nat :=
  cntN (a i) (fun t => decide (j = (sumN i a + t) % m))

theorem fill_row {a : Nat → Nat} {m : Nat} (hm : 0 < m) (i : Nat) :
    sumN m (fun j => fill a m i j) = a i := by
  have h := sumN_swap m (a i) (fun j t => (decide (j = (sumN i a + t) % m)).toNat)
  refine h.trans ?_
  have h1 : ∀ t, t < a i →
      sumN m (fun j => (decide (j = (sumN i a + t) % m)).toNat) = 1 :=
    fun t _ => cntN_eq (Nat.mod_lt _ hm)
  rw [sumN_congr h1, sumN_const]
  omega

theorem sumN_prefix (R : Nat) (a F : Nat → Nat) :
    sumN R (fun i => sumN (a i) (fun t => F (sumN i a + t))) = sumN (sumN R a) F := by
  induction R with
  | zero => rfl
  | succ R ih => rw [sumN_succ, ih, sumN_succ, sumN_split]

theorem divmod_block {c d j : Nat} (hj : j < d) : (c * d + j) / d = c ∧ (c * d + j) % d = j := by
  constructor
  · rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hj, Nat.add_zero]
  · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]

theorem fill_col {a : Nat → Nat} {m q R : Nat} (hsum : sumN R a = q * m) {j : Nat} (hj : j < m) :
    sumN R (fun i => fill a m i j) = q := by
  have h := sumN_prefix R a (fun T => (decide (j = T % m)).toNat)
  refine h.trans ?_
  rw [hsum, sumN_prod]
  have h1 : ∀ c, c < q → sumN m (fun t => (decide (j = (c * m + t) % m)).toNat) = 1 := by
    intro c _
    rw [← cntN_eq hj]
    apply cntN_congr
    intro t ht
    rw [(divmod_block ht).2]
    exact decide_eq_decide.mpr ⟨Eq.symm, Eq.symm⟩
  rw [sumN_congr h1, sumN_const]; omega

theorem fill_le_one {a : Nat → Nat} {m i : Nat} (ha : a i ≤ m) (j : Nat) :
    fill a m i j ≤ 1 := by
  have key : ∀ t t', t ≤ t' → t' < m →
      (sumN i a + t) % m = (sumN i a + t') % m → t = t' := by
    intro t t' hle hlt e
    have h1 := Nat.sub_mod_eq_zero_of_mod_eq e.symm
    have h2 : sumN i a + t' - (sumN i a + t) = t' - t := by omega
    rw [h2, Nat.mod_eq_of_lt (by omega)] at h1
    omega
  apply cntN_le_one
  intro t t' ht ht' h h'
  have e := (of_decide_eq_true h).symm.trans (of_decide_eq_true h')
  by_cases hle : t ≤ t'
  · exact key t t' hle (by omega) e
  · exact (key t' t (by omega) (by omega) e.symm).symm

/-! ## Completion of an exceptional block by full entries -/

/-- An exceptional block `E` on `n` columns with column sums `q * h`, plus `a b` full entries in
row `b`, completes to a feasible matrix on `n + m` columns. -/
theorem complete {q h n m K : Nat} (E : Nat → Nat → Nat) (a : Nat → Nat) (hh : 0 < h) (hm : 0 < m)
    (hEcol : ∀ J, J < n → sumN (q * h) (fun b => E b J) = q * h)
    (hEcap : ∀ b J, b < q * h → J < n → E b J ≤ h)
    (hrow : ∀ b, b < q * h → sumN n (E b) + h * a b = n + m)
    (ham : ∀ b, b < q * h → a b ≤ m)
    (hsup : ∀ b, b < q * h → cntN n (fun J => decide (0 < E b J)) + a b ≤ K) :
    FeasibleMatrix (q * h) (n + m) h K := by
  -- the slot total is forced by double counting
  have hslots : sumN (q * h) a = q * m := by
    have h1 : sumN (q * h) (fun b => sumN n (E b) + h * a b) = (q * h) * (n + m) := by
      rw [sumN_congr hrow, sumN_const]
    have h2 : sumN (q * h) (fun b => sumN n (E b)) = n * (q * h) := by
      rw [sumN_swap, sumN_congr hEcol, sumN_const]
    rw [sumN_add, h2, sumN_mul_left, Nat.mul_add, Nat.mul_comm n] at h1
    have h3 : h * sumN (q * h) a = q * h * m := by omega
    apply Nat.eq_of_mul_eq_mul_left hh
    rw [h3, Nat.mul_comm q h, Nat.mul_assoc]
  let A : Nat → Nat → Nat := fun b j => if j < n then E b j else h * fill a m b (j - n)
  have hA1 : ∀ b j, j < n → A b j = E b j := fun b j hj => ite_eq_left hj
  have hA2 : ∀ b j, A b (n + j) = h * fill a m b j := by
    intro b j
    have h1 : ¬ n + j < n := by omega
    have h2 : n + j - n = j := by omega
    have h3 : A b (n + j) = h * fill a m b (n + j - n) := ite_eq_right h1
    rw [h3, h2]
  apply feasible_of_nat A
  · intro b hb
    rw [sumN_split, sumN_congr (fun j hj => hA1 b j hj), sumN_congr (fun j _ => hA2 b j),
      sumN_mul_left, fill_row hm]
    exact hrow b hb
  · intro j hj
    by_cases hjn : j < n
    · rw [sumN_congr (fun b _ => hA1 b j hjn)]; exact hEcol j hjn
    · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hjn)
      rw [sumN_congr (fun b _ => hA2 b i), sumN_mul_left, fill_col hslots (by omega),
        Nat.mul_comm]
  · intro b j hb hj
    by_cases hjn : j < n
    · rw [hA1 b j hjn]; exact hEcap b j hb hjn
    · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hjn)
      rw [hA2]
      have := Nat.mul_le_mul_left h (fill_le_one (ham b hb) i)
      omega
  · intro b hb
    have h1 := hsup b hb
    have h0 : cntN (n + m) (fun j => decide (0 < A b j))
        = cntN n (fun j => decide (0 < A b j))
          + sumN m (fun j => (decide (0 < A b (n + j))).toNat) := sumN_split n m _
    have h00 : cntN n (fun j => decide (0 < A b j)) = cntN n (fun J => decide (0 < E b J)) :=
      cntN_congr (fun j hj => by rw [hA1 b j hj])
    rw [h0, h00]
    have h2 : sumN m (fun j => (decide (0 < A b (n + j))).toNat) ≤ a b := by
      have h3 : sumN m (fun j => (decide (0 < A b (n + j))).toNat)
          ≤ sumN m (fun j => fill a m b j) := by
        apply sumN_le
        intro j _
        rw [hA2]
        by_cases h0 : 0 < h * fill a m b j
        · rw [toNat_decide_true h0]; exact Nat.pos_of_mul_pos_left h0
        · rw [toNat_decide_false h0]; exact Nat.zero_le _
      rw [fill_row hm] at h3; exact h3
    omega

/-! ## Row support `k + 1` always suffices -/

theorem support_gt {q h p k d : Nat} (hqp : q * h < p) (hpd : p + d = k * h) : q + 1 ≤ k := by
  by_cases hc : k ≤ q
  · have := Nat.mul_le_mul_right h hc
    exfalso; omega
  · omega

/-- **Universal upper bound.**  Row support `k + 1` is always achievable. -/
theorem feasible_k_succ {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h) :
    FeasibleMatrix (q * h) p h (k + 1) := by
  have hk := support_gt hqp hpd
  obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
  have e1 : (1 + l) * h = h + l * h := by rw [Nat.add_mul, Nat.one_mul]
  have e2 : p = (h - d) + l * h := by omega
  have hqh : h - d ≤ q * h := by
    have := Nat.mul_le_mul_right h (show 1 ≤ q by omega)
    omega
  have hl : l * 1 ≤ l * h := Nat.mul_le_mul_left l (by omega)
  have hrowfit : ∀ b, b < q * h → (b + 1) * (h - d) ≤ (h - d) * (q * h) := by
    intro b hb
    rw [Nat.mul_comm (h - d)]
    exact Nat.mul_le_mul_right _ hb
  rw [e2]
  apply complete (fun b J => overlap (h - d) (q * h) b J) (fun _ => l) (by omega) (by omega)
  · intro J hJ
    apply overlap_col_sum
    rw [Nat.mul_comm (q * h)]
    exact Nat.mul_le_mul_right _ hJ
  · intro b J _ _
    have := overlap_le_left (h - d) (q * h) b J
    show overlap (h - d) (q * h) b J ≤ h
    omega
  · intro b hb
    have h1 := overlap_row_sum (hrowfit b hb)
    have h2 : h * l = l * h := Nat.mul_comm h l
    show sumN (h - d) (fun J => overlap (h - d) (q * h) b J) + h * l = _
    rw [h1, h2]
  · intro _ _; omega
  · intro b _
    have := overlap_row_support (n := h - d) (i := b) (show 0 < q * h by omega) hqh
    omega

/-! ## Row support `k` above the threshold -/

theorem sumN_block (q d : Nat) (f : Nat → Nat → Nat) :
    sumN (q * d) (fun J => f (J / d) (J % d)) = sumN q (fun c => sumN d (fun j => f c j)) := by
  rw [sumN_prod]
  apply sumN_congr; intro c _
  apply sumN_congr; intro j hj
  rw [(divmod_block hj).1, (divmod_block hj).2]

theorem cntN_lt {n w : Nat} (h : w ≤ n) : cntN n (fun i => decide (i < w)) = w := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
  unfold cntN
  rw [sumN_split, sumN_congr (g := fun _ => 1) (fun i hi => toNat_decide_true hi), sumN_const,
    sumN_zero (fun i _ => toNat_decide_false (by omega))]
  omega

/-- Copies (other than `c'`) that top up a column of copy `c'`: the first `w` of them. -/
def topCopy (w c' c : Nat) : Bool :=
  if w ≤ c' then decide (c < w) else decide (c ≤ w) && decide (c ≠ c')

theorem topCopy_ne {w c' c : Nat} (h : topCopy w c' c = true) : c ≠ c' := by
  unfold topCopy at h
  by_cases hw : w ≤ c'
  · rw [ite_eq_left hw] at h
    have := of_decide_eq_true h
    omega
  · rw [ite_eq_right hw] at h
    exact of_decide_eq_true ((Bool.and_eq_true _ _).mp h).2

theorem topCopy_count {q w c' : Nat} (hc : c' < q) (hw : w + 1 ≤ q) :
    cntN q (topCopy w c') = w := by
  by_cases h : w ≤ c'
  · have h1 : ∀ c, c < q → topCopy w c' c = decide (c < w) := fun c _ => ite_eq_left h
    rw [cntN_congr h1]
    exact cntN_lt (by omega)
  · have h1 : cntN q (fun c => decide (c < w + 1)) = w + 1 := cntN_lt hw
    have h2 : sumN q (fun c => (topCopy w c' c).toNat + (decide (c = c')).toNat) = w + 1 := by
      rw [← h1]
      apply sumN_congr
      intro c _
      unfold topCopy
      rw [ite_eq_right h]
      by_cases hcc : c = c'
      · subst hcc
        have h3 : c ≤ w := by omega
        have h4 : c < w + 1 := by omega
        simp [h3, h4]
      · by_cases h3 : c ≤ w
        · have h4 : c < w + 1 := by omega
          simp [h3, h4, hcc]
        · have h4 : ¬ c < w + 1 := by omega
          simp [h3, h4, hcc]
    rw [sumN_add] at h2
    have h3 : sumN q (fun c => (decide (c = c')).toNat) = 1 := cntN_eq hc
    have h4 : cntN q (topCopy w c') = sumN q (fun c => (topCopy w c' c).toNat) := rfl
    omega

/-- Number of rows of one copy met by exceptional column `j`. -/
def meet (h d j : Nat) : Nat := cntN h (fun i => decide (0 < overlap d h i j))

/-- Entry of row `i` in copy `c` against exceptional column `j` of copy `c'`. -/
def exc (q h d c i c' j : Nat) : Nat :=
  if c = c' then (if 0 < overlap d h i j then h - overlap d h i j else 0)
  else if (decide (i = j * h / d) && topCopy (q + 1 - meet h d j) c' c) = true then h else 0

theorem exc_same (q h d c i j : Nat) :
    exc q h d c i c j = if 0 < overlap d h i j then h - overlap d h i j else 0 := ite_eq_left rfl

theorem exc_other {q h d c i c' j : Nat} (hne : c ≠ c') :
    exc q h d c i c' j = h * (decide (i = j * h / d) && topCopy (q + 1 - meet h d j) c' c).toNat := by
  unfold exc
  rw [ite_eq_right hne]
  cases (decide (i = j * h / d) && topCopy (q + 1 - meet h d j) c' c) <;> simp

theorem exc_le (q h d c i c' j : Nat) : exc q h d c i c' j ≤ h := by
  by_cases hne : c = c'
  · subst hne
    rw [exc_same]
    split <;> omega
  · rw [exc_other hne]
    have := Nat.mul_le_mul_left h
      (toNat_le_one (decide (i = j * h / d) && topCopy (q + 1 - meet h d j) c' c))
    omega

/-- Entry plus own overlap is a full entry exactly on the support. -/
theorem exc_add {q h d : Nat} (hdh : d < h) (c i c' j : Nat) :
    exc q h d c i c' j + (if c = c' then overlap d h i j else 0)
      = h * (decide (0 < exc q h d c i c' j)).toNat := by
  by_cases hne : c = c'
  · subst hne
    rw [exc_same, ite_eq_left rfl]
    have h1 := overlap_le_left d h i j
    by_cases h0 : 0 < overlap d h i j
    · rw [ite_eq_left h0, toNat_decide_true (by omega)]; omega
    · rw [ite_eq_right h0, toNat_decide_false (by omega)]; omega
  · rw [exc_other hne, ite_eq_right hne]
    cases (decide (i = j * h / d) && topCopy (q + 1 - meet h d j) c' c) with
    | false => simp
    | true =>
      have : 0 < h * true.toNat := by simp; omega
      rw [toNat_decide_true this]; rfl

theorem meet_ge_two {h d j : Nat} (hdh : d < h) (hj : j < d) : 2 ≤ meet h d j := by
  have h1 : sumN h (fun i => overlap d h i j) = h :=
    overlap_col_sum (by rw [Nat.mul_comm h]; exact Nat.mul_le_mul_right _ hj)
  have h2 : sumN h (fun i => overlap d h i j)
      ≤ sumN h (fun i => d * (decide (0 < overlap d h i j)).toNat) := by
    apply sumN_le
    intro i _
    by_cases h0 : 0 < overlap d h i j
    · rw [toNat_decide_true h0, Nat.mul_one]; exact overlap_le_left d h i j
    · omega
  rw [h1, sumN_mul_left] at h2
  have h3 : h ≤ d * meet h d j := h2
  by_cases hc : meet h d j ≤ 1
  · have := Nat.mul_le_mul_left d hc
    exfalso; omega
  · omega

/-- The threshold inequality bounds how many rows of a copy one column can meet. -/
theorem meet_le {q h d j : Nat} (hd : 0 < d) (hthr : h ≤ q * d + Nat.gcd h d) :
    meet h d j ≤ q + 1 := by
  have hlow : j * h / d * d ≤ j * h := Nat.div_mul_le_self _ _
  have hhigh : j * h < (j * h / d + 1) * d := Nat.lt_mul_of_div_lt (Nat.lt_succ_self _) hd
  have hgap : j * h + Nat.gcd h d ≤ (j * h / d + 1) * d := by
    have h1 : Nat.gcd h d ∣ (j * h / d + 1) * d - j * h :=
      Nat.dvd_sub (Nat.dvd_mul_left_of_dvd (Nat.gcd_dvd_right h d) _)
        (Nat.dvd_mul_left_of_dvd (Nat.gcd_dvd_left h d) _)
    have := Nat.le_of_dvd (by omega) h1
    omega
  have key : ∀ i, decide (0 < overlap d h i j) = true →
      j * h / d ≤ i ∧ i ≤ j * h / d + q := by
    intro i hi
    obtain ⟨h1, h2⟩ := overlap_pos (of_decide_eq_true hi)
    refine ⟨Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hd).mpr h2), ?_⟩
    by_cases hc : i ≤ j * h / d + q
    · exact hc
    · exfalso
      have h3 : (j * h / d + 1 + q) * d ≤ i * d := Nat.mul_le_mul_right d (by omega)
      rw [Nat.add_mul (j * h / d + 1)] at h3
      have h4 : (j + 1) * h = j * h + h := Nat.succ_mul j h
      omega
  apply cntN_le_of_inj (fun i => i - j * h / d)
  · intro i _ hi
    have := key i hi
    show i - j * h / d < q + 1
    omega
  · intro i i' _ _ hi hi' e
    have h1 := key i hi
    have h2 := key i' hi'
    have e' : i - j * h / d = i' - j * h / d := e
    omega

theorem exc_col {q h d c' j : Nat} (hdh : d < h) (hj : j < d) (hc : c' < q)
    (hthr : h ≤ q * d + Nat.gcd h d) :
    sumN q (fun c => sumN h (fun i => exc q h d c i c' j)) = q * h := by
  have hm2 := meet_ge_two hdh hj
  have hmq := meet_le (j := j) (show 0 < d by omega) hthr
  have hi0 : j * h / d < h := by
    apply (Nat.div_lt_iff_lt_mul (by omega)).mpr
    rw [Nat.mul_comm h]
    exact Nat.mul_lt_mul_of_pos_right hj (by omega)
  have hblock : ∀ c, c < q → sumN h (fun i => exc q h d c i c' j)
      = h * (topCopy (q + 1 - meet h d j) c' c).toNat
        + (h * (meet h d j - 1)) * (decide (c = c')).toNat := by
    intro c _
    by_cases hcc : c = c'
    · subst hcc
      have htop : topCopy (q + 1 - meet h d j) c c = false := by
        cases ht : topCopy (q + 1 - meet h d j) c c with
        | false => rfl
        | true => exact absurd rfl (topCopy_ne ht)
      have h1 := sumN_congr (n := h) (fun i _ => exc_add (q := q) hdh c i c j)
      rw [sumN_add, sumN_mul_left] at h1
      have h2 : sumN h (fun i => if c = c then overlap d h i j else 0) = h := by
        rw [sumN_congr (fun i _ => ite_eq_left (rfl : c = c))]
        exact overlap_col_sum (by rw [Nat.mul_comm h]; exact Nat.mul_le_mul_right _ hj)
      have h3 : sumN h (fun i => (decide (0 < exc q h d c i c j)).toNat) = meet h d j := by
        apply sumN_congr
        intro i _
        rw [exc_same]
        have h5 := overlap_le_left d h i j
        by_cases h0 : 0 < overlap d h i j
        · rw [ite_eq_left h0, toNat_decide_true h0, toNat_decide_true (by omega)]
        · rw [ite_eq_right h0, toNat_decide_false h0, toNat_decide_false (by omega)]
      rw [h2, h3] at h1
      rw [htop, toNat_decide_true rfl, Nat.mul_sub]
      have h6 : h * false.toNat = 0 := rfl
      omega
    · rw [toNat_decide_false hcc, sumN_congr (fun i _ => exc_other hcc), sumN_mul_left]
      cases topCopy (q + 1 - meet h d j) c' c with
      | false =>
        rw [sumN_zero (fun i _ => by rw [Bool.and_false]; rfl)]; rfl
      | true =>
        have h1 : sumN h (fun i => (decide (i = j * h / d) && true).toNat) = 1 := by
          rw [← cntN_eq hi0]
          exact sumN_congr (fun i _ => by rw [Bool.and_true])
        rw [h1]; rfl
  rw [sumN_congr hblock, sumN_add, sumN_mul_left, sumN_mul_left]
  have h1 : sumN q (fun c => (topCopy (q + 1 - meet h d j) c' c).toNat) = q + 1 - meet h d j :=
    topCopy_count hc (by omega)
  have h2 : sumN q (fun c => (decide (c = c')).toNat) = 1 := cntN_eq hc
  rw [h1, h2, Nat.mul_one, ← Nat.mul_add, Nat.mul_comm q h]
  apply congrArg (fun z => h * z)
  omega

theorem exc_row_support {q h d c i : Nat} (hd : 0 < d) (hdh : d < h) (hc : c < q) :
    sumN q (fun c' => sumN d (fun j => (decide (0 < exc q h d c i c' j)).toNat)) ≤ q + 1 := by
  have h1 : sumN q (fun c' => sumN d (fun j => (decide (0 < exc q h d c i c' j)).toNat))
      ≤ sumN q (fun c' => 1 + (decide (c' = c)).toNat) := by
    apply sumN_le
    intro c' _
    by_cases hcc : c' = c
    · subst hcc
      rw [toNat_decide_true rfl]
      have h2 := overlap_row_support (n := d) (i := i) (show 0 < h by omega) (Nat.le_of_lt hdh)
      refine Nat.le_trans (sumN_le ?_) h2
      intro j _
      apply toNat_mono
      intro h3
      have h4 := of_decide_eq_true h3
      rw [exc_same] at h4
      apply decide_eq_true
      by_cases h0 : 0 < overlap d h i j
      · exact h0
      · rw [ite_eq_right h0] at h4; exact absurd h4 (Nat.lt_irrefl 0)
    · rw [toNat_decide_false hcc]
      have hcc' : c ≠ c' := fun e => hcc e.symm
      have key : ∀ j, decide (0 < exc q h d c i c' j) = true → i = j * h / d := by
        intro j hj
        have h4 := of_decide_eq_true hj
        rw [exc_other hcc'] at h4
        have h5 := toNat_pos (Nat.pos_of_mul_pos_left h4)
        exact of_decide_eq_true ((Bool.and_eq_true _ _).mp h5).1
      have mono : ∀ j j', j < j' → j * h / d < j' * h / d := by
        intro j j' hjj
        have h6 : (j + 1) * h ≤ j' * h := Nat.mul_le_mul_right h hjj
        have h7 : (j + 1) * h = j * h + h := Nat.succ_mul j h
        have h8 : (j * h + d) / d ≤ j' * h / d := Nat.div_le_div_right (by omega)
        rw [Nat.add_div_right _ hd] at h8
        omega
      apply cntN_le_one (P := fun j => decide (0 < exc q h d c i c' j))
      intro j j' _ _ hj hj'
      have e := (key j hj).symm.trans (key j' hj')
      by_cases h9 : j < j'
      · have := mono j j' h9; exfalso; omega
      · by_cases h10 : j' < j
        · have := mono j' j h10; exfalso; omega
        · omega
  rw [sumN_add, sumN_const] at h1
  have h2 : sumN q (fun c' => (decide (c' = c)).toNat) = 1 := cntN_eq hc
  omega

/-- **Converse.**  Above the threshold an explicit matrix with row support at most `k` exists. -/
theorem threshold_imp_feasible {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h)
    (hthr : h ≤ q * d + Nat.gcd h d) : FeasibleMatrix (q * h) p h k := by
  have hk := support_gt hqp hpd
  by_cases hd : d = 0
  · subst hd
    have e : p = 0 + k * h := by omega
    have hkh : k * 1 ≤ k * h := Nat.mul_le_mul_left k (by omega)
    rw [e]
    apply complete (fun _ _ => 0) (fun _ => k) (by omega) (by omega)
    · intro J hJ; exact absurd hJ (Nat.not_lt_zero J)
    · intro b J _ hJ; exact absurd hJ (Nat.not_lt_zero J)
    · intro b _
      show 0 + h * k = 0 + k * h
      rw [Nat.mul_comm h k]
    · intro b _; omega
    · intro b _
      show 0 + k ≤ k
      omega
  · have hd0 : 0 < d := by omega
    have hqd : q * d ≤ q * h := Nat.mul_le_mul_left q (by omega)
    obtain ⟨m, hm⟩ := Nat.exists_eq_add_of_le (show q * d ≤ p by omega)
    -- there are at least `k` ordinary columns
    have hkm : k ≤ m := by
      obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ h by omega)
      have h1 : (q + 1) * d ≤ k * x := Nat.mul_le_mul hk (by omega)
      rw [Nat.add_mul, Nat.one_mul] at h1
      rw [Nat.mul_add, Nat.mul_one] at hpd
      omega
    let E : Nat → Nat → Nat := fun b J => exc q h d (b / h) (b % h) (J / d) (J % d)
    let s : Nat → Nat := fun b => cntN (q * d) (fun J => decide (0 < E b J))
    have hdiv : ∀ b, b < q * h → b / h < q := fun b hb => (Nat.div_lt_iff_lt_mul (by omega)).mpr hb
    have hs : ∀ b, b < q * h → s b ≤ q + 1 := by
      intro b hb
      have h1 := sumN_block q d
        (fun c' j => (decide (0 < exc q h d (b / h) (b % h) c' j)).toNat)
      have h2 : s b = _ := h1
      rw [h2]
      exact exc_row_support hd0 hdh (hdiv b hb)
    have hErow : ∀ b, b < q * h → sumN (q * d) (E b) + d = h * s b := by
      intro b hb
      let Lb : Nat → Nat := fun J => if b / h = J / d then overlap d h (b % h) (J % d) else 0
      have h1 : sumN (q * d) (fun J => E b J + Lb J)
          = sumN (q * d) (fun J => h * (decide (0 < E b J)).toNat) :=
        sumN_congr (fun J _ => exc_add hdh (b / h) (b % h) (J / d) (J % d))
      have h2 : sumN (q * d) Lb = d := by
        have h3 := sumN_block q d (fun c' j => if b / h = c' then overlap d h (b % h) j else 0)
        refine Eq.trans h3 ?_
        rw [sumN_single (hdiv b hb)
          (fun c' _ hne => sumN_zero (fun j _ => ite_eq_right (fun e => hne e.symm)))]
        rw [sumN_congr (fun j _ => ite_eq_left (rfl : b / h = b / h))]
        apply overlap_row_sum
        rw [Nat.mul_comm d]
        exact Nat.mul_le_mul_right d (Nat.mod_lt b (by omega))
      rw [sumN_add, h2, sumN_mul_left] at h1
      exact h1
    rw [hm]
    apply complete E (fun b => k - s b) (by omega) (by omega)
    · intro J hJ
      have h1 := sumN_block q h (fun c i => exc q h d c i (J / d) (J % d))
      refine Eq.trans h1 ?_
      exact exc_col hdh (Nat.mod_lt J hd0) ((Nat.div_lt_iff_lt_mul hd0).mpr hJ) hthr
    · intro b J _ _; exact exc_le _ _ _ _ _ _ _
    · intro b hb
      have h1 := hErow b hb
      have h2 := hs b hb
      have h3 : h * s b ≤ h * k := Nat.mul_le_mul_left h (by omega)
      have h4 : h * k = k * h := Nat.mul_comm h k
      show sumN (q * d) (E b) + h * (k - s b) = q * d + m
      rw [Nat.mul_sub]; omega
    · intro b _
      show k - s b ≤ m
      omega
    · intro b hb
      have h2 := hs b hb
      show s b + (k - s b) ≤ k
      omega

/-- **Exact bounded-multiplicity threshold.**  With `B = q * h` banks and `p = k * h - d` fields
(`0 ≤ d < h`), row support `k` is feasible exactly when `h ≤ q * d + gcd h d`, and row support
`k + 1` is always feasible. -/
theorem bounded_gather_minimax_iff {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h) :
    (FeasibleMatrix (q * h) p h k ↔ h ≤ q * d + Nat.gcd h d) ∧
      FeasibleMatrix (q * h) p h (k + 1) :=
  ⟨⟨feasible_imp_threshold hq hh hqp hkq hdh hpd, threshold_imp_feasible hq hh hqp hkq hdh hpd⟩,
    feasible_k_succ hq hh hqp hkq hdh hpd⟩

end K1GatherColumn
