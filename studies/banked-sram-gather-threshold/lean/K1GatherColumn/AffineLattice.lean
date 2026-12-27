import K1GatherColumn.Basic

/-
K1 / AffineLattice: the exact lane-conflict law for two-digit affine bank maps, the unit gap at
`B = 4 ^ m`, a floor for three-digit affine maps, and row-offset tables that beat every affine map
with odd multiplier.
-/

set_option linter.unusedSimpArgs false

namespace K1GatherColumn

/-! ## Definitions -/

/-- Two-digit affine bank map. -/
def affine2d (B c x : Nat) : Nat := (x + c * (x / B)) % B

/-- Three-digit affine bank map on `32` banks. -/
def affine3d (c1 c2 x : Nat) : Nat := (x + c1 * (x / 32) + c2 * (x / 1024)) % 32

/-- Lanes `i < L` of the progression `b + i * s` that stay below `N` and land on bank `bk`. -/
def laneLoad (N L : Nat) (T : Nat → Nat) (s b bk : Nat) : Nat :=
  (List.range L).countP (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk))

/-- A nonzero conflict vector `(u, v)` of sup norm at most `r`. -/
def ShortVec (B c r : Nat) : Prop :=
  ∃ u v : Int, (u ≠ 0 ∨ v ≠ 0) ∧ u.natAbs ≤ r ∧ v.natAbs ≤ r ∧ (v + c * u) % B = 0

/-- Boolean search for a conflict vector of sup norm at most `r`. -/
def shortVecB (B c r : Nat) : Bool :=
  (List.range (2 * r + 1)).any (fun a => (List.range (2 * r + 1)).any (fun b =>
    (decide ((a : Int) - r ≠ 0) || decide ((b : Int) - r ≠ 0)) &&
      decide ((((b : Int) - r) + c * ((a : Int) - r)) % B = 0)))

/-- First radius from `r` on that has a conflict vector, trying at most `fuel` steps. -/
def lamSearch (B c : Nat) : Nat → Nat → Nat
  | 0, r => r
  | fuel + 1, r => if shortVecB B c r = true then r else lamSearch B c fuel (r + 1)

/-- Smallest `r ≥ 1` such that the conflict lattice has a nonzero vector of sup norm at most
`r`. -/
def lamInf (B c : Nat) : Nat := lamSearch B c (B - 1) 1

theorem shortVecB_iff (B c r : Nat) : shortVecB B c r = true ↔ ShortVec B c r := by
  unfold shortVecB ShortVec
  constructor
  · intro h
    obtain ⟨a, ha, h1⟩ := List.any_eq_true.mp h
    obtain ⟨b, hb, h2⟩ := List.any_eq_true.mp h1
    have h3 := (Bool.and_eq_true _ _).mp h2
    have ha' := List.mem_range.mp ha
    have hb' := List.mem_range.mp hb
    refine ⟨(a : Int) - r, (b : Int) - r, ?_, by omega, by omega, of_decide_eq_true h3.2⟩
    rcases (Bool.or_eq_true _ _).mp h3.1 with h4 | h4
    · exact Or.inl (of_decide_eq_true h4)
    · exact Or.inr (of_decide_eq_true h4)
  · rintro ⟨u, v, h0, hu, hv, he⟩
    have eu : (((u + r).toNat : Nat) : Int) - r = u := by omega
    have ev : (((v + r).toNat : Nat) : Int) - r = v := by omega
    apply List.any_eq_true.mpr
    refine ⟨(u + r).toNat, List.mem_range.mpr (by omega), ?_⟩
    apply List.any_eq_true.mpr
    refine ⟨(v + r).toNat, List.mem_range.mpr (by omega), ?_⟩
    rw [eu, ev]
    apply (Bool.and_eq_true _ _).mpr
    refine ⟨(Bool.or_eq_true _ _).mpr ?_, decide_eq_true he⟩
    rcases h0 with h | h
    · exact Or.inl (decide_eq_true h)
    · exact Or.inr (decide_eq_true h)

theorem lamSearch_spec (B c : Nat) (fuel r : Nat) (hend : ShortVec B c (r + fuel)) :
    r ≤ lamSearch B c fuel r ∧ ShortVec B c (lamSearch B c fuel r) ∧
      ∀ x, r ≤ x → ShortVec B c x → lamSearch B c fuel r ≤ x := by
  induction fuel generalizing r with
  | zero => exact ⟨Nat.le_refl _, hend, fun x hx _ => hx⟩
  | succ fuel ih =>
    unfold lamSearch
    by_cases h : shortVecB B c r = true
    · rw [ite_eq_left h]
      exact ⟨Nat.le_refl _, (shortVecB_iff B c r).mp h, fun x hx _ => hx⟩
    · rw [ite_eq_right h]
      have e : r + 1 + fuel = r + (fuel + 1) := by omega
      obtain ⟨h1, h2, h3⟩ := ih (r + 1) (by rw [e]; exact hend)
      refine ⟨by omega, h2, ?_⟩
      intro x hx hs
      by_cases hxr : x = r
      · subst hxr; exact absurd ((shortVecB_iff B c x).mpr hs) h
      · exact h3 x (by omega) hs

/-- `lamInf` is the least radius `≥ 1` carrying a nonzero conflict vector. -/
theorem lamInf_spec {B c : Nat} (hB : 1 ≤ B) :
    1 ≤ lamInf B c ∧ ShortVec B c (lamInf B c) ∧
      ∀ r, 1 ≤ r → ShortVec B c r → lamInf B c ≤ r := by
  apply lamSearch_spec
  refine ⟨0, B, Or.inr (by omega), by omega, by omega, ?_⟩
  rw [Int.mul_zero, Int.add_zero, Int.emod_self]

theorem shortVec_pos {B c r : Nat} (h : ShortVec B c r) : 1 ≤ r := by
  obtain ⟨u, v, h0, hu, hv, _⟩ := h
  rcases h0 with h | h <;> omega

theorem lamInf_le {B c r : Nat} (hB : 1 ≤ B) (h : ShortVec B c r) : lamInf B c ≤ r :=
  (lamInf_spec hB).2.2 r (shortVec_pos h) h

/-! ## Integer identities -/

theorem int_dvd_of_dvd_mul {B c : Nat} {y : Int} (hc : Nat.gcd c B = 1)
    (h : (B : Int) ∣ (c : Int) * y) : (B : Int) ∣ y := by
  have h1 := Int.ofNat_dvd_left.mp h
  rw [Int.natAbs_mul, Int.natAbs_natCast] at h1
  apply Int.ofNat_dvd_left.mpr
  exact Nat.Coprime.dvd_of_dvd_mul_left (Nat.Coprime.symm hc) h1

/-- An integer multiple of `m` smaller than `m` in absolute value is zero. -/
theorem int_eq_zero_of_dvd {m x : Int} (h : m ∣ x) (h1 : -m < x) (h2 : x < m) : x = 0 := by
  obtain ⟨z, rfl⟩ := h
  by_cases hz : z = 0
  · rw [hz, Int.mul_zero]
  · exfalso
    have hm : 0 < m := by omega
    by_cases hp : 0 < z
    · have := Int.mul_le_mul_of_nonneg_left (show 1 ≤ z by omega) (Int.le_of_lt hm)
      rw [Int.mul_one] at this; omega
    · have := Int.mul_le_mul_of_nonneg_left (show z ≤ -1 by omega) (Int.le_of_lt hm)
      have e : m * -1 = -m := by omega
      rw [e] at this; omega

theorem mul_le_of_box {M i a P : Int} (h0 : 0 ≤ i) (h1 : i ≤ M) (hP : a ≤ P) (hP0 : 0 ≤ P) :
    i * a ≤ M * P :=
  Int.le_trans (Int.mul_le_mul_of_nonneg_left hP h0) (Int.mul_le_mul_of_nonneg_right h1 hP0)

/-- Twice the signed area of a triangle in the box `[0, M] ^ 2` is at most `M ^ 2`. -/
theorem triangle_le {M i j k a b c : Int} (hi : 0 ≤ i) (hi' : i ≤ M) (hj : 0 ≤ j) (hj' : j ≤ M)
    (hk : 0 ≤ k) (hk' : k ≤ M) (ha : 0 ≤ a) (ha' : a ≤ M) (hb : 0 ≤ b) (hb' : b ≤ M)
    (hc : 0 ≤ c) (hc' : c ≤ M) :
    i * (b - c) + j * (c - a) + k * (a - b) ≤ M * M := by
  have h1 := mul_le_of_box hi hi' (show b - c ≤ max (b - c) 0 by omega) (by omega)
  have h2 := mul_le_of_box hj hj' (show c - a ≤ max (c - a) 0 by omega) (by omega)
  have h3 := mul_le_of_box hk hk' (show a - b ≤ max (a - b) 0 by omega) (by omega)
  have h4 : max (b - c) 0 + max (c - a) 0 + max (a - b) 0 ≤ M := by omega
  have h5 := Int.mul_le_mul_of_nonneg_left h4 (show 0 ≤ M by omega)
  rw [Int.mul_add, Int.mul_add] at h5
  omega

/-- **Digit-box step.**  In the box `[0, B) ^ 2` a cross product divisible by `B ^ 2` vanishes. -/
theorem affine2d_collinear_cross_zero {B c : Nat} (_hc : Nat.gcd c B = 1) {a a' v v' : Int}
    (ha : 0 ≤ a ∧ a < B) (ha' : 0 ≤ a' ∧ a' < B) (hv : 0 ≤ v ∧ v < B) (hv' : 0 ≤ v' ∧ v' < B)
    (h : (B : Int) ^ 2 ∣ a * v' - a' * v) : a * v' = a' * v := by
  have h1 := mul_le_of_box (M := (B : Int) - 1) ha.1 (by omega)
    (show v' ≤ (B : Int) - 1 by omega) (by omega)
  have h2 := mul_le_of_box (M := (B : Int) - 1) ha'.1 (by omega)
    (show v ≤ (B : Int) - 1 by omega) (by omega)
  have h3 := Int.mul_nonneg ha.1 hv'.1
  have h4 := Int.mul_nonneg ha'.1 hv.1
  have e : ((B : Int) - 1) * ((B : Int) - 1) = (B : Int) ^ 2 - 2 * B + 1 := by
    rw [Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul, Int.sub_mul, Int.mul_sub]
    omega
  rw [e] at h1 h2
  have := int_eq_zero_of_dvd h (by omega) (by omega)
  omega

/-- The cross product of two same-bank differences is a multiple of `B ^ 2`.  Here `p, q` are lane
differences, `A, A'` low-digit differences and `V, V'` high-digit differences. -/
theorem cross_dvd {B c : Nat} (hc : Nat.gcd c B = 1) {p q s A A' V V' : Int}
    (h1 : B * V = p * s - A) (h2 : B * V' = q * s - A')
    (m1 : (B : Int) ∣ A + c * V) (m2 : (B : Int) ∣ A' + c * V') :
    (B : Int) * B ∣ p * A' - q * A := by
  obtain ⟨m, hm⟩ := m1
  obtain ⟨m', hm'⟩ := m2
  have hY : (B : Int) * (q * V - p * V') = p * A' - q * A := by
    have e1 := congrArg (fun z => q * z) h1
    have e2 := congrArg (fun z => p * z) h2
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul, Int.mul_comm, Int.mul_left_comm, Int.mul_assoc] at e1 e2 ⊢
    omega
  have hcY : (B : Int) ∣ c * (q * V - p * V') := by
    refine ⟨q * m - p * m' + (q * V - p * V'), ?_⟩
    have e1 := congrArg (fun z => q * z) hm
    have e2 := congrArg (fun z => p * z) hm'
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul, Int.mul_comm, Int.mul_left_comm, Int.mul_assoc] at hY e1 e2 ⊢
    omega
  obtain ⟨z, hz⟩ := int_dvd_of_dvd_mul hc hcY
  refine ⟨z, ?_⟩
  rw [← hY, hz, Int.mul_assoc]

/-! ## The upper bound -/

/-- Points of `[0, B)` with pairwise gaps at least `l` number at most `(B - 1) / l + 1`. -/
theorem count_le_of_gap {n B l : Nat} {P : Nat → Bool} (f : Nat → Nat) (hl : 0 < l)
    (hf : ∀ i, i < n → P i = true → f i < B)
    (hgap : ∀ i j, i < n → j < n → P i = true → P j = true → i ≠ j →
      l ≤ ((f i : Int) - f j).natAbs) :
    cntN n P ≤ (B - 1) / l + 1 := by
  apply cntN_le_of_inj (fun i => f i / l)
  · intro i hi hP
    have := hf i hi hP
    exact Nat.lt_succ_of_le (Nat.div_le_div_right (by omega))
  · intro i j hi hj hPi hPj e
    by_cases hij : i = j
    · exact hij
    · exfalso
      have h1 := hgap i j hi hj hPi hPj hij
      have e' : f i / l = f j / l := e
      have h2 := Nat.div_add_mod (f i) l
      have h3 := Nat.div_add_mod (f j) l
      have h4 := Nat.mod_lt (f i) hl
      have h5 := Nat.mod_lt (f j) hl
      rw [e'] at h2
      omega

/-- Digit data of one lane. -/
structure LanePoint (B c s b bk i : Nat) (a v : Int) : Prop where
  lane : (i : Int) < B
  a0 : 0 ≤ a
  a1 : a < B
  v0 : 0 ≤ v
  v1 : v < B
  value : (B : Int) * v + a = b + i * s
  bank : (a + c * v) % B = bk

theorem lanePoint_of {B c s b bk i : Nat} (hB : 0 < B) (hi : i < B) (hx : b + i * s < B ^ 2)
    (e : affine2d B c (b + i * s) = bk) :
    LanePoint B c s b bk i (((b + i * s) % B : Nat) : Int) (((b + i * s) / B : Nat) : Int) := by
  have h1 := Nat.mod_lt (b + i * s) hB
  have h2 := Nat.div_add_mod (b + i * s) B
  have h3 : (b + i * s) / B < B := by
    apply (Nat.div_lt_iff_lt_mul hB).mpr
    rw [Nat.pow_two] at hx; exact hx
  refine ⟨Int.ofNat_lt.mpr hi, Int.natCast_nonneg _, Int.ofNat_lt.mpr h1, Int.natCast_nonneg _,
    Int.ofNat_lt.mpr h3, ?_, ?_⟩
  · rw [← Int.natCast_mul, ← Int.natCast_add, h2, Int.natCast_add, Int.natCast_mul]
  · unfold affine2d at e
    have h4 : ((b + i * s) % B + c * ((b + i * s) / B)) % B = bk := by
      rw [Nat.mod_add_mod]; exact e
    rw [← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_emod, h4]

theorem lane_diff_dvd {B c s b bk i j : Nat} {a v a' v' : Int}
    (h : LanePoint B c s b bk i a v) (h' : LanePoint B c s b bk j a' v') :
    (B : Int) ∣ (a' - a) + c * (v' - v) := by
  have e := h'.bank.trans h.bank.symm
  have e1 := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp e)
  have e2 : (a' - a) + c * (v' - v) = (a' + c * v') - (a + c * v) := by
    rw [Int.mul_sub]; omega
  rw [e2]; exact e1

theorem lane_diff_value {B c s b bk i j : Nat} {a v a' v' : Int}
    (h : LanePoint B c s b bk i a v) (h' : LanePoint B c s b bk j a' v') :
    (B : Int) * (v' - v) = ((j : Int) - i) * s - (a' - a) := by
  have e1 := h.value
  have e2 := h'.value
  rw [Int.mul_sub, Int.sub_mul]; omega

/-- Three lanes on one bank have collinear `(lane, low digit)` points. -/
theorem lanes_collinear {B c s b bk i j k : Nat} {a v a' v' a'' v'' : Int}
    (hc : Nat.gcd c B = 1) (h : LanePoint B c s b bk i a v) (h' : LanePoint B c s b bk j a' v')
    (h'' : LanePoint B c s b bk k a'' v'') :
    ((j : Int) - i) * (a'' - a) = ((k : Int) - i) * (a' - a) := by
  have hd := cross_dvd hc (lane_diff_value h h') (lane_diff_value h h'')
    (lane_diff_dvd h h') (lane_diff_dvd h h'')
  have b1 := triangle_le (M := (B : Int) - 1) (i := i) (j := j) (k := k) (a := a) (b := a')
    (c := a'') (by omega) (by have := h.lane; omega) (by omega) (by have := h'.lane; omega)
    (by omega) (by have := h''.lane; omega) h.a0 (by have := h.a1; omega) h'.a0
    (by have := h'.a1; omega) h''.a0 (by have := h''.a1; omega)
  have b2 := triangle_le (M := (B : Int) - 1) (i := i) (j := k) (k := j) (a := a) (b := a'')
    (c := a') (by omega) (by have := h.lane; omega) (by omega) (by have := h''.lane; omega)
    (by omega) (by have := h'.lane; omega) h.a0 (by have := h.a1; omega) h''.a0
    (by have := h''.a1; omega) h'.a0 (by have := h'.a1; omega)
  have hB1 : (1 : Int) ≤ B := by have := h.a0; have := h.a1; omega
  have e : ((B : Int) - 1) * ((B : Int) - 1) = (B : Int) * B - 2 * B + 1 := by
    rw [Int.sub_mul, Int.mul_sub]; omega
  rw [e] at b1 b2
  have hz := int_eq_zero_of_dvd hd
    (by simp only [Int.mul_sub, Int.sub_mul] at b1 b2 ⊢; omega)
    (by simp only [Int.mul_sub, Int.sub_mul] at b1 b2 ⊢; omega)
  omega

/-- All difference vectors between lanes on one bank are parallel. -/
theorem lanes_parallel {B c s b bk i j k l : Nat} {a1 v1 a2 v2 a3 v3 a4 v4 : Int}
    (hB : 0 < B) (hc : Nat.gcd c B = 1)
    (h1 : LanePoint B c s b bk i a1 v1) (h2 : LanePoint B c s b bk j a2 v2)
    (h3 : LanePoint B c s b bk k a3 v3) (h4 : LanePoint B c s b bk l a4 v4) :
    (a2 - a1) * (v4 - v3) = (a4 - a3) * (v2 - v1) := by
  have c1 := lanes_collinear hc h1 h2 h3
  have c2 := lanes_collinear hc h1 h2 h4
  have d1 := lane_diff_value h1 h2
  have d2 := lane_diff_value h3 h4
  -- collinearity relative to the pair `(k, l)`
  have c3 : ((j : Int) - i) * (a4 - a3) = ((l : Int) - k) * (a2 - a1) := by
    simp only [Int.mul_sub, Int.sub_mul] at c1 c2 ⊢; omega
  generalize (j : Int) - i = p at c3 d1
  generalize (l : Int) - k = q at c3 d2
  generalize a4 - a3 = A' at c3 d2 ⊢
  generalize a2 - a1 = A at c3 d1 ⊢
  generalize v4 - v3 = V' at d2 ⊢
  generalize v2 - v1 = V at d1 ⊢
  apply Int.eq_of_mul_eq_mul_left (a := (B : Int)) (by omega)
  have e1 := congrArg (fun z => A' * z) d1
  have e2 := congrArg (fun z => A * z) d2
  have e3 := congrArg (fun z => (s : Int) * z) c3
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul, Int.mul_comm, Int.mul_left_comm, Int.mul_assoc] at e1 e2 e3 ⊢
  omega

/-- If `x * w = y * z` with `|z| ≤ |x|` and `x ≠ 0` then `|w| ≤ |y|`. -/
theorem dominated {x y z w : Int} (hx : x ≠ 0) (hzx : z.natAbs ≤ x.natAbs)
    (e : x * w = y * z) : w.natAbs ≤ y.natAbs := by
  have h := congrArg Int.natAbs e
  rw [Int.natAbs_mul, Int.natAbs_mul] at h
  have h1 : y.natAbs * z.natAbs ≤ y.natAbs * x.natAbs := Nat.mul_le_mul_left _ hzx
  rw [← h, Nat.mul_comm] at h1
  exact Nat.le_of_mul_le_mul_right h1 (by omega)

/-- Distinct lanes on one bank differ by a conflict vector, so by at least `lamInf` in sup norm. -/
theorem lane_gap {B c s b bk i j : Nat} {a v a' v' : Int} (hB : 0 < B) (hs : 1 ≤ s)
    (h : LanePoint B c s b bk i a v) (h' : LanePoint B c s b bk j a' v') (hij : i ≠ j) :
    lamInf B c ≤ max (a - a').natAbs (v - v').natAbs := by
  apply lamInf_le hB
  refine ⟨v - v', a - a', ?_, by omega, by omega,
    Int.emod_eq_zero_of_dvd (lane_diff_dvd h' h)⟩
  by_cases hv : v = v'
  · by_cases ha : a = a'
    · exfalso
      have e1 := h.value
      have e2 := h'.value
      rw [hv, ha, e2] at e1
      have e3 : (i : Int) * s = j * s := by omega
      have e4 := Int.eq_of_mul_eq_mul_right (show (s : Int) ≠ 0 by omega) e3
      omega
    · exact Or.inr (by omega)
  · exact Or.inl (by omega)

theorem laneLoad_eq (N L : Nat) (T : Nat → Nat) (s b bk : Nat) :
    laneLoad N L T s b bk
      = cntN L (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk)) :=
  countP_range _ _

theorem affine2d_upper {B c s : Nat} (hB : 2 ≤ B) (hc : Nat.gcd c B = 1) (hs : 1 ≤ s)
    (b bk : Nat) :
    laneLoad (B ^ 2) B (affine2d B c) s b bk ≤ (B - 1) / lamInf B c + 1 := by
  rw [laneLoad_eq]
  let P : Nat → Bool := fun i =>
    decide (b + i * s < B ^ 2) && decide (affine2d B c (b + i * s) = bk)
  let a : Nat → Nat := fun i => (b + i * s) % B
  let v : Nat → Nat := fun i => (b + i * s) / B
  have hpt : ∀ i, i < B → P i = true → LanePoint B c s b bk i (a i : Int) (v i : Int) := by
    intro i hi hP
    have h := (Bool.and_eq_true _ _).mp hP
    exact lanePoint_of (by omega) hi (of_decide_eq_true h.1) (of_decide_eq_true h.2)
  have hl : 0 < lamInf B c := (lamInf_spec (by omega)).1
  show cntN B P ≤ _
  by_cases hex : ∃ j, j < B ∧ ∃ i, i < j ∧ P i = true ∧ P j = true
  · obtain ⟨j, hj, i, hij, hPi, hPj⟩ := hex
    have hpi := hpt i (by omega) hPi
    have hpj := hpt j hj hPj
    have hgap0 := lane_gap (by omega) hs hpi hpj (by omega)
    have hpar : ∀ k l, k < B → l < B → P k = true → P l = true →
        ((a j : Int) - a i) * ((v k : Int) - v l) = ((a k : Int) - a l) * ((v j : Int) - v i) :=
      fun k l hk hl hPk hPl => lanes_parallel (by omega) hc hpi hpj (hpt l hl hPl) (hpt k hk hPk)
    by_cases hdom : ((v j : Int) - v i).natAbs ≤ ((a j : Int) - a i).natAbs
    · apply count_le_of_gap a hl
      · intro k hk hPk
        have := (hpt k hk hPk).a1
        omega
      · intro k l hk hl' hPk hPl hkl
        have g1 := lane_gap (by omega) hs (hpt k hk hPk) (hpt l hl' hPl) hkl
        have g2 := dominated (by omega) hdom (hpar k l hk hl' hPk hPl)
        omega
    · apply count_le_of_gap v hl
      · intro k hk hPk
        have := (hpt k hk hPk).v1
        omega
      · intro k l hk hl' hPk hPl hkl
        have g1 := lane_gap (by omega) hs (hpt k hk hPk) (hpt l hl' hPl) hkl
        have e := hpar k l hk hl' hPk hPl
        rw [Int.mul_comm, Int.mul_comm ((a k : Int) - a l)] at e
        have g2 := dominated (by omega) (by omega) e.symm
        omega
  · have h1 : cntN B P ≤ 1 := by
      apply cntN_le_one
      intro i j hi hj hPi hPj
      by_cases h1 : i < j
      · exact absurd ⟨j, hj, i, h1, hPi, hPj⟩ hex
      · by_cases h2 : j < i
        · exact absurd ⟨i, hi, j, h2, hPj, hPi⟩ hex
        · clear hex; omega
    exact Nat.le_trans h1 (Nat.le_add_left 1 _)

/-! ## The matching witness -/

/-- For `B ≥ 2` the conflict lattice has a vector of sup norm below `B`. -/
theorem lamInf_lt {B c : Nat} (hB : 2 ≤ B) : lamInf B c ≤ B - 1 := by
  apply lamInf_le (by omega)
  have h1 := Nat.mod_lt c (show 0 < B by omega)
  refine ⟨1, -((c % B : Nat) : Int), Or.inl (by decide), by omega, by omega, ?_⟩
  have h2 := Nat.div_add_mod c B
  have e : -((c % B : Nat) : Int) + (c : Int) * 1 = (B : Int) * ((c / B : Nat) : Int) := by
    rw [← Int.natCast_mul]; omega
  rw [e, Int.mul_emod_right]

theorem affine2d_digits {B c l r : Nat} (hl : l < B) :
    affine2d B c (B * r + l) = (l + c * r) % B := by
  unfold affine2d
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hl, Nat.add_zero, Nat.add_assoc,
    Nat.mul_add_mod]

/-- A run of `M` lanes on one bank gives load at least `M`. -/
theorem laneLoad_ge {N L M : Nat} {T : Nat → Nat} {s b bk : Nat} (hM : M ≤ L)
    (h : ∀ i, i < M → b + i * s < N ∧ T (b + i * s) = bk) : M ≤ laneLoad N L T s b bk := by
  rw [laneLoad_eq]
  have h1 : cntN M (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk)) = M := by
    have h2 : ∀ i, i < M →
        (decide (b + i * s < N) && decide (T (b + i * s) = bk)).toNat = 1 := by
      intro i hi
      rw [decide_eq_true (h i hi).1, decide_eq_true (h i hi).2]; rfl
    unfold cntN
    rw [sumN_congr h2, sumN_const]; omega
  have h2 : cntN M (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk))
      ≤ cntN L (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk)) := sumN_mono hM _
  omega

/-- A conflict vector of sup norm `l < B` with nonnegative entries `(u, w)` or `(u, -w)`. -/
theorem shortVec_normal {B c l : Nat} (hl : l < B) (h : ShortVec B c l) :
    ∃ u w : Nat, 1 ≤ u ∧ u ≤ l ∧ w ≤ l ∧ (B ∣ w + c * u ∨ ∃ z, c * u = w + B * z) := by
  obtain ⟨u, v, h0, hu, hv, he⟩ := h
  have hu0 : u ≠ 0 := by
    intro e
    rw [e, Int.mul_zero, Int.add_zero] at he
    have := int_eq_zero_of_dvd (Int.dvd_of_emod_eq_zero he) (by omega) (by omega)
    rcases h0 with h | h <;> omega
  -- normalise the sign of `u`
  have key : ∀ x y : Int, 0 < x → x.natAbs ≤ l → y.natAbs ≤ l → (B : Int) ∣ y + c * x →
      ∃ u w : Nat, 1 ≤ u ∧ u ≤ l ∧ w ≤ l ∧ (B ∣ w + c * u ∨ ∃ z, c * u = w + B * z) := by
    intro x y hx hxl hyl hd
    refine ⟨x.natAbs, y.natAbs, by omega, hxl, hyl, ?_⟩
    have ex : (x.natAbs : Int) = x := by omega
    by_cases hy : 0 ≤ y
    · left
      apply Int.ofNat_dvd.mp
      have ey : (y.natAbs : Int) = y := by omega
      rw [Int.natCast_add, Int.natCast_mul, ex, ey]; exact hd
    · right
      have ey : (y.natAbs : Int) = -y := by omega
      obtain ⟨z, hz⟩ := hd
      have hcx : 0 ≤ (c : Int) * x := Int.mul_nonneg (by omega) (by omega)
      have hz0 : 0 ≤ z := by
        by_cases hz' : 0 ≤ z
        · exact hz'
        · exfalso
          have := Int.mul_le_mul_of_nonneg_left (show z ≤ -1 by omega) (show 0 ≤ (B : Int) by omega)
          have e : (B : Int) * -1 = -B := by omega
          rw [e] at this
          omega
      refine ⟨z.toNat, ?_⟩
      apply Int.ofNat_inj.mp
      rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul, ex, ey, Int.toNat_of_nonneg hz0]
      omega
  have hd := Int.dvd_of_emod_eq_zero he
  by_cases hpos : 0 < u
  · exact key u v hpos hu hv hd
  · apply key (-u) (-v) (by omega) (by omega) (by omega)
    have e : -v + (c : Int) * -u = -(v + c * u) := by rw [Int.mul_neg]; omega
    rw [e]; exact Int.dvd_neg.mpr hd

theorem affine2d_witness {B c : Nat} (hB : 2 ≤ B) :
    ∃ s b bk, 1 ≤ s ∧ s < B ^ 2 ∧ b < B ^ 2 ∧
      (B - 1) / lamInf B c + 1 ≤ laneLoad (B ^ 2) B (affine2d B c) s b bk := by
  have hlt := lamInf_lt (c := c) hB
  have hl0 : 0 < lamInf B c := (lamInf_spec (by omega)).1
  have hsv : ShortVec B c (lamInf B c) := (lamInf_spec (by omega)).2.1
  generalize lamInf B c = l at hlt hl0 hsv
  have hM : (B - 1) / l + 1 ≤ B := by
    have := Nat.div_le_self (B - 1) l; omega
  have hrun : ∀ i x, i < (B - 1) / l + 1 → x ≤ l → i * x ≤ B - 1 := by
    intro i x hi hx
    have h1 : i * x ≤ (B - 1) / l * l := Nat.mul_le_mul (by omega) hx
    have h2 := Nat.div_mul_le_self (B - 1) l
    omega
  have hsq : ∀ r z, r ≤ B - 1 → z < B → B * r + z < B ^ 2 := by
    intro r z hr hz
    have h1 : B * (r + 1) ≤ B * B := Nat.mul_le_mul_left B (by omega)
    rw [Nat.mul_add, Nat.mul_one] at h1
    rw [Nat.pow_two]; omega
  obtain ⟨u, w, hu1, hul, hwl, hcase⟩ := shortVec_normal (by omega) hsv
  have hBu : B * 1 ≤ B * u := Nat.mul_le_mul_left B hu1
  rcases hcase with hdv | ⟨z, hz⟩
  · refine ⟨B * u + w, 0, 0, by omega, hsq u w (by omega) (by omega),
      by have := hsq 0 0 (by omega) (by omega); omega, laneLoad_ge hM ?_⟩
    intro i hi
    have e : 0 + i * (B * u + w) = B * (i * u) + i * w := by
      rw [Nat.mul_add, Nat.mul_left_comm]; omega
    have hw := hrun i w hi hwl
    rw [e]
    refine ⟨hsq _ _ (hrun i u hi hul) (by omega), ?_⟩
    rw [affine2d_digits (by omega), Nat.mul_left_comm c i u, ← Nat.mul_add]
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left_of_dvd hdv i)
  · refine ⟨B * u - w, B - 1, B - 1, by omega, ?_,
      by have := hsq 0 (B - 1) (by omega) (by omega); omega, laneLoad_ge hM ?_⟩
    · have := hsq u 0 (by omega) (by omega); omega
    · intro i hi
      have hw := hrun i w hi hwl
      have h1 : i * w ≤ i * (B * u) := Nat.mul_le_mul_left i (by omega)
      have e : B - 1 + i * (B * u - w) = B * (i * u) + (B - 1 - i * w) := by
        rw [Nat.mul_sub, Nat.mul_left_comm B i u]; omega
      rw [e]
      refine ⟨hsq _ _ (hrun i u hi hul) (by omega), ?_⟩
      rw [affine2d_digits (by omega), Nat.mul_left_comm c i u, hz, Nat.mul_add]
      have e2 : B - 1 - i * w + (i * w + i * (B * z)) = B * (i * z) + (B - 1) := by
        rw [Nat.mul_left_comm B i z]; omega
      rw [e2, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]

/-- **Exact two-digit affine law.**  For `gcd c B = 1` the largest number of lanes of an in-range
progression on one bank equals `(B - 1) / lamInf B c + 1`: the bound holds for every stride, base
and bank, and some progression attains it. -/
theorem affine2d_exact_law {B c : Nat} (hB : 2 ≤ B) (hc : Nat.gcd c B = 1) :
    (∀ s b bk, 1 ≤ s → s < B ^ 2 → b < B ^ 2 →
      laneLoad (B ^ 2) B (affine2d B c) s b bk ≤ (B - 1) / lamInf B c + 1) ∧
    (∃ s b bk, 1 ≤ s ∧ s < B ^ 2 ∧ b < B ^ 2 ∧
      laneLoad (B ^ 2) B (affine2d B c) s b bk = (B - 1) / lamInf B c + 1) := by
  refine ⟨fun s b bk hs _ _ => affine2d_upper hB hc hs b bk, ?_⟩
  obtain ⟨s, b, bk, h1, h2, h3, h4⟩ := affine2d_witness (c := c) hB
  exact ⟨s, b, bk, h1, h2, h3, Nat.le_antisymm (affine2d_upper hB hc h1 b bk) h4⟩

/-! ## The unit gap at `B = 4 ^ m` -/

/-- On `N * N` banks with `N ∤ c`, some conflict vector has sup norm at most `N - 1`. -/
theorem shortVec_square {N c : Nat} (hN : 2 ≤ N) (hc : ¬ N ∣ c) :
    ShortVec (N * N) c (N - 1) := by
  have hNN : 0 < N * N := Nat.mul_pos (by omega) (by omega)
  let g : Nat → Nat := fun i =>
    if i < N * N then (i % N + c * (i / N)) % (N * N) else (c * N) % (N * N)
  have hg1 : ∀ i, i < N * N → g i = (i % N + c * (i / N)) % (N * N) := fun i hi => ite_eq_left hi
  have hg2 : g (N * N) = (c * N) % (N * N) := ite_eq_right (Nat.lt_irrefl _)
  have hdig : ∀ i, i < N * N → i / N < N := fun i hi => (Nat.div_lt_iff_lt_mul (by omega)).mpr hi
  obtain ⟨i, j, hij, hj, e⟩ := exists_collision (n := N * N + 1) (m := N * N) g (by omega) (by
    intro i _
    by_cases hi : i < N * N
    · rw [hg1 i hi]; exact Nat.mod_lt _ hNN
    · have h : g i = (c * N) % (N * N) := ite_eq_right hi
      rw [h]; exact Nat.mod_lt _ hNN)
  have hi : i < N * N := by omega
  have hi1 := hdig i hi
  have hi2 := Nat.mod_lt i (show 0 < N by omega)
  have hi3 := Nat.div_add_mod i N
  rw [hg1 i hi] at e
  by_cases hjN : j < N * N
  · -- two points of the box
    rw [hg1 j hjN] at e
    have hj1 := hdig j hjN
    have hj2 := Nat.mod_lt j (show 0 < N by omega)
    have hj3 := Nat.div_add_mod j N
    generalize i / N = qi at e hi1 hi3
    generalize i % N = ri at e hi2 hi3
    generalize j / N = qj at e hj1 hj3
    generalize j % N = rj at e hj2 hj3
    refine ⟨(qi : Int) - (qj : Int), (ri : Int) - (rj : Int), ?_, by omega, by omega, ?_⟩
    · by_cases hq : qi = qj
      · right; rw [hq] at hi3; omega
      · left; omega
    · have e1 : (((ri + c * qi) % (N * N) : Nat) : Int)
          = (((rj + c * qj) % (N * N) : Nat) : Int) := by rw [e]
      rw [Int.natCast_emod, Int.natCast_emod] at e1
      have e2 := Int.emod_eq_emod_iff_emod_sub_eq_zero.mp e1
      rw [Int.natCast_add, Int.natCast_add, Int.natCast_mul c, Int.natCast_mul c] at e2
      rw [← e2, Int.mul_sub]
      apply congrArg (fun z => z % ((N * N : Nat) : Int))
      omega
  · -- the extra point `(N, 0)`
    have hjj : j = N * N := by omega
    rw [hjj, hg2] at e
    generalize i / N = qi at e hi1 hi3
    generalize i % N = ri at e hi2 hi3
    by_cases hq : qi = 0
    · exfalso
      rw [hq, Nat.mul_zero, Nat.add_zero] at e
      have h1 : ri < N * N := by
        have := Nat.mul_le_mul_right N (show 1 ≤ N by omega); omega
      rw [Nat.mod_eq_of_lt h1, Nat.mul_mod_mul_right] at e
      have h2 : N ∣ ri := ⟨c % N, by rw [e, Nat.mul_comm]⟩
      have h3 : ri = 0 := by
        by_cases h0 : ri = 0
        · exact h0
        · have := Nat.le_of_dvd (by omega) h2; omega
      rw [h3] at e
      rcases Nat.mul_eq_zero.mp e.symm with h4 | h4
      · exact hc (Nat.dvd_of_mod_eq_zero h4)
      · omega
    · refine ⟨(qi : Int) - (N : Int), (ri : Int), Or.inl (by omega),
        by omega, by omega, ?_⟩
      have e1 : (((ri + c * qi) % (N * N) : Nat) : Int)
          = (((c * N) % (N * N) : Nat) : Int) := by rw [e]
      rw [Int.natCast_emod, Int.natCast_emod] at e1
      have e2 := Int.emod_eq_emod_iff_emod_sub_eq_zero.mp e1
      rw [Int.natCast_add, Int.natCast_mul c, Int.natCast_mul c] at e2
      rw [← e2, Int.mul_sub]
      apply congrArg (fun z => z % ((N * N : Nat) : Int))
      omega

theorem four_pow (m : Nat) : 4 ^ m = 2 ^ m * 2 ^ m := by
  rw [← Nat.mul_pow]

theorem two_pow_ge {m : Nat} (hm : 2 ≤ m) : 4 ≤ 2 ^ m :=
  Nat.pow_le_pow_right (n := 2) (by decide) hm

theorem gcd_odd_pow4 {m c : Nat} (hc : c % 2 = 1) : Nat.gcd c (4 ^ m) = 1 := by
  have h1 : Nat.Coprime c 2 := by
    unfold Nat.Coprime
    rw [Nat.gcd_comm, Nat.gcd_rec, hc, Nat.gcd_one_left]
  rw [four_pow]
  exact Nat.Coprime.mul_right (Nat.Coprime.pow_right m h1) (Nat.Coprime.pow_right m h1)

theorem lamInf_pow4_le {m c : Nat} (hm : 2 ≤ m) (hc : c % 2 = 1) :
    lamInf (4 ^ m) c ≤ 2 ^ m - 1 := by
  have h4 := two_pow_ge hm
  have hpos : 0 < 2 ^ m * 2 ^ m := Nat.mul_pos (by omega) (by omega)
  rw [four_pow]
  apply lamInf_le hpos
  apply shortVec_square (by omega)
  intro hd
  have h2 : 2 ∣ 2 ^ m := by
    have := Nat.pow_dvd_pow 2 (show 1 ≤ m by omega)
    rw [Nat.pow_one] at this; exact this
  have := Nat.dvd_trans h2 hd
  omega

/-- `(N * N - 1) / l ≥ N + 1` for `1 ≤ l ≤ N - 1`. -/
theorem square_div_ge {N l : Nat} (hl : 1 ≤ l) (hlN : l ≤ N - 1) :
    N + 1 ≤ (N * N - 1) / l := by
  apply (Nat.le_div_iff_mul_le hl).mpr
  have h1 : (N + 1) * l ≤ (N + 1) * (N - 1) := Nat.mul_le_mul_left _ hlN
  have h2 : (N + 1) * (N - 1) + 1 = N * N := by
    obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ N by omega)
    rw [show 1 + x - 1 = x by omega, Nat.add_mul, Nat.mul_add, Nat.add_mul 1 x 1]
    omega
  omega

/-- **Unit gap.**  For `B = 4 ^ m` and odd `c` the shortest conflict vector is strictly shorter
than `2 ^ m`, so some progression puts at least `2 ^ m + 2` lanes on one bank. -/
theorem affine2d_pow4_unit_gap {m c : Nat} (hm : 2 ≤ m) (hc : c % 2 = 1) :
    lamInf (4 ^ m) c < 2 ^ m ∧
    ∃ s b bk, 1 ≤ s ∧ s < (4 ^ m) ^ 2 ∧ b < (4 ^ m) ^ 2 ∧
      2 ^ m + 2 ≤ laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) c) s b bk := by
  have h4 := two_pow_ge hm
  have hle := lamInf_pow4_le hm hc
  have hB : 2 ≤ 4 ^ m := by
    rw [four_pow]
    have := Nat.mul_le_mul_right (2 ^ m) (show 1 ≤ 2 ^ m by omega)
    omega
  have hl := (lamInf_spec (B := 4 ^ m) (c := c) (by omega)).1
  refine ⟨by omega, ?_⟩
  obtain ⟨s, b, bk, h1, h2, h3, h5⟩ := affine2d_witness (c := c) hB
  refine ⟨s, b, bk, h1, h2, h3, Nat.le_trans ?_ h5⟩
  have h6 := square_div_ge hl hle
  rw [← four_pow] at h6
  omega

/-- For `c = N - 1` on `N * N` banks no conflict vector is shorter than `N - 1`. -/
theorem shortVec_square_ge {N r : Nat} (hN : 1 ≤ N) (h : ShortVec (N * N) (N - 1) r) :
    N - 1 ≤ r := by
  by_cases hr : N - 1 ≤ r
  · exact hr
  · exfalso
    obtain ⟨u, v, h0, hu, hv, he⟩ := h
    obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le hN
    have e1 : 1 + x - 1 = x := by omega
    rw [e1] at he hr
    have hub : ((x : Int) * u).natAbs ≤ x * (x - 1) := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
      exact Nat.mul_le_mul_left x (by omega)
    have hxx : x * (x - 1) + x = x * x := by
      obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ x by omega)
      rw [show 1 + y - 1 = y by omega, Nat.mul_add (1 + y) 1 y]; omega
    have hsq : (1 + x) * (1 + x) = x * x + 2 * x + 1 := by
      rw [Nat.add_mul, Nat.mul_add x 1 x]; omega
    have hz := int_eq_zero_of_dvd (Int.dvd_of_emod_eq_zero he)
      (by rw [hsq]; omega) (by rw [hsq]; omega)
    -- now `v = -x * u`, which is too long unless `u = 0`
    have hvu : v.natAbs = x * u.natAbs := by
      have : v = -((x : Int) * u) := by omega
      rw [this, Int.natAbs_neg, Int.natAbs_mul, Int.natAbs_natCast]
    by_cases hu0 : u = 0
    · rw [hu0, Int.natAbs_zero, Nat.mul_zero] at hvu
      rcases h0 with h | h <;> omega
    · have : x * 1 ≤ x * u.natAbs := Nat.mul_le_mul_left x (by omega)
      omega

/-- The unit gap is attained at `c = 2 ^ m - 1`: the worst load there is exactly `2 ^ m + 2`. -/
theorem affine2d_pow4_attained {m : Nat} (hm : 2 ≤ m) :
    lamInf (4 ^ m) (2 ^ m - 1) = 2 ^ m - 1 ∧
    (∀ s b bk, 1 ≤ s → s < (4 ^ m) ^ 2 → b < (4 ^ m) ^ 2 →
      laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) (2 ^ m - 1)) s b bk ≤ 2 ^ m + 2) ∧
    (∃ s b bk, 1 ≤ s ∧ s < (4 ^ m) ^ 2 ∧ b < (4 ^ m) ^ 2 ∧
      laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) (2 ^ m - 1)) s b bk = 2 ^ m + 2) := by
  have h4 := two_pow_ge hm
  have h2 : 2 ∣ 2 ^ m := by
    have := Nat.pow_dvd_pow 2 (show 1 ≤ m by omega)
    rw [Nat.pow_one] at this; exact this
  have hodd : (2 ^ m - 1) % 2 = 1 := by omega
  have hB : 2 ≤ 4 ^ m := by
    rw [four_pow]
    have := Nat.mul_le_mul_right (2 ^ m) (show 1 ≤ 2 ^ m by omega)
    omega
  have hlam : lamInf (4 ^ m) (2 ^ m - 1) = 2 ^ m - 1 := by
    apply Nat.le_antisymm (lamInf_pow4_le hm hodd)
    have hs := (lamInf_spec (B := 4 ^ m) (c := 2 ^ m - 1) (by omega)).2.1
    generalize lamInf (4 ^ m) (2 ^ m - 1) = l at hs
    rw [four_pow] at hs
    exact shortVec_square_ge (by omega) hs
  have hval : (4 ^ m - 1) / (2 ^ m - 1) + 1 = 2 ^ m + 2 := by
    rw [four_pow]
    generalize 2 ^ m = N at h4
    obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ N by omega)
    have e : (1 + x) * (1 + x) - 1 = x * (2 + x) := by
      rw [Nat.add_mul, Nat.mul_add x 1 x, Nat.mul_add x 2 x]; omega
    rw [e, show 1 + x - 1 = x by omega, Nat.mul_div_cancel_left _ (by omega)]
    omega
  have hlaw := affine2d_exact_law hB (gcd_odd_pow4 (m := m) hodd)
  rw [hlam, hval] at hlaw
  exact ⟨hlam, hlaw.1, hlaw.2⟩

/-- On `16` banks every odd multiplier has worst load at least `6`, and `c = 3` attains `6`. -/
theorem affine2d_16_opt :
    (∀ c, c % 2 = 1 → ∃ s b bk, 1 ≤ s ∧ s < 256 ∧ b < 256 ∧
      6 ≤ laneLoad 256 16 (affine2d 16 c) s b bk) ∧
    (∀ s b bk, 1 ≤ s → s < 256 → b < 256 → laneLoad 256 16 (affine2d 16 3) s b bk ≤ 6) :=
  ⟨fun _ hc => (affine2d_pow4_unit_gap (m := 2) (by decide) hc).2,
    (affine2d_pow4_attained (m := 2) (by decide)).2.1⟩

/-- On `32` banks the multiplier `5` has worst load exactly `7`. -/
theorem affine2d_32_5 :
    lamInf 32 5 = 5 ∧
    (∀ s b bk, 1 ≤ s → s < 1024 → b < 1024 → laneLoad 1024 32 (affine2d 32 5) s b bk ≤ 7) ∧
    (∃ s b bk, 1 ≤ s ∧ s < 1024 ∧ b < 1024 ∧ laneLoad 1024 32 (affine2d 32 5) s b bk = 7) := by
  have hlam : lamInf 32 5 = 5 := by decide +kernel
  have h := affine2d_exact_law (B := 32) (c := 5) (by decide) (by decide)
  rw [hlam] at h
  exact ⟨hlam, h.1, h.2⟩

/-! ## A floor for three-digit affine maps -/

theorem affine3d_digits {c1 c2 x0 x1 x2 : Nat} (h0 : x0 < 32) (h1 : x1 < 32) :
    affine3d c1 c2 (x0 + 32 * x1 + 1024 * x2) = (x0 + c1 * x1 + c2 * x2) % 32 := by
  unfold affine3d
  have e1 : (x0 + 32 * x1 + 1024 * x2) / 32 = x1 + 32 * x2 := by omega
  have e2 : (x0 + 32 * x1 + 1024 * x2) / 1024 = x2 := by omega
  rw [e1, e2, Nat.mul_add, Nat.mul_left_comm c1 32 x2]
  omega

/-- **Three-digit floor.**  Every affine map on `32` banks has an in-range progression of eight
lanes on a single bank inside `8192` words.  The box `5 * 5 * 2 = 50` exceeds `32` residues. -/
theorem affine3d_8192_floor_8 (c1 c2 : Fin 32) :
    ∃ s b, 1 ≤ s ∧ b + 7 * s < 8192 ∧
      ∀ i : Fin 8, affine3d c1.val c2.val (b + i.val * s) = affine3d c1.val c2.val b := by
  generalize c1.val = c
  generalize c2.val = e
  obtain ⟨i, j, hij, hj, hc⟩ := exists_collision (n := 50) (m := 32)
    (fun i => (i % 5 + c * (i / 5 % 5) + e * (i / 25)) % 32) (by decide)
    (fun i _ => Nat.mod_lt _ (by decide))
  have hc' : (i % 5 + c * (i / 5 % 5) + e * (i / 25)) % 32
      = (j % 5 + c * (j / 5 % 5) + e * (j / 25)) % 32 := hc
  obtain ⟨d0, hd0⟩ : ∃ d : Int, d = ((j % 5 : Nat) : Int) - ((i % 5 : Nat) : Int) := ⟨_, rfl⟩
  obtain ⟨d1, hd1⟩ : ∃ d : Int, d = ((j / 5 % 5 : Nat) : Int) - ((i / 5 % 5 : Nat) : Int) :=
    ⟨_, rfl⟩
  obtain ⟨d2, hd2⟩ : ∃ d : Nat, d = j / 25 - i / 25 := ⟨_, rfl⟩
  have b2 : (d2 : Int) = ((j / 25 : Nat) : Int) - ((i / 25 : Nat) : Int) := by omega
  -- the collision, as a divisibility
  have hdvd : (32 : Int) ∣ d0 + c * d1 + e * d2 := by
    have e1 : (((i % 5 + c * (i / 5 % 5) + e * (i / 25) : Nat) : Int)) % 32
        = (((j % 5 + c * (j / 5 % 5) + e * (j / 25) : Nat) : Int)) % 32 := by
      have := congrArg (fun z : Nat => (z : Int)) hc'
      simp only [Int.natCast_emod] at this
      exact this
    have e2 := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp e1.symm)
    rw [hd0, hd1, b2, Int.mul_sub, Int.mul_sub]
    rw [Int.natCast_add, Int.natCast_add, Int.natCast_mul, Int.natCast_mul, Int.natCast_add,
      Int.natCast_add, Int.natCast_mul, Int.natCast_mul] at e2
    omega
  have r0 : -4 ≤ d0 ∧ d0 ≤ 4 := ⟨by omega, by omega⟩
  have r1 : -4 ≤ d1 ∧ d1 ≤ 4 := ⟨by omega, by omega⟩
  have hs : 1 ≤ d0 + 32 * d1 + 1024 * d2 := by
    have ei : i = i % 5 + 5 * (i / 5 % 5) + 25 * (i / 25) := by omega
    have ej : j = j % 5 + 5 * (j / 5 % 5) + 25 * (j / 25) := by omega
    have hlin : 1 ≤ d0 + 5 * d1 + 25 * d2 := by
      clear hc hc' hdvd r0 r1
      omega
    clear hc hc' hdvd hd0 hd1 hd2 b2 ei ej hij hj
    omega
  have r2 : d2 ≤ 1 := by omega
  clear hd0 hd1 hd2 b2 hc hc' hij hj
  -- start each low digit at the end of its range from which it moves inward
  obtain ⟨o0, ho0⟩ : ∃ o : Nat, (0 ≤ d0 ∧ o = 0) ∨ (d0 < 0 ∧ o = 31) := by
    by_cases h : 0 ≤ d0
    · exact ⟨0, Or.inl ⟨h, rfl⟩⟩
    · exact ⟨31, Or.inr ⟨by omega, rfl⟩⟩
  obtain ⟨o1, ho1⟩ : ∃ o : Nat, (0 ≤ d1 ∧ o = 0) ∨ (d1 < 0 ∧ o = 31) := by
    by_cases h : 0 ≤ d1
    · exact ⟨0, Or.inl ⟨h, rfl⟩⟩
    · exact ⟨31, Or.inr ⟨by omega, rfl⟩⟩
  refine ⟨(d0 + 32 * d1 + 1024 * d2).toNat, o0 + 32 * o1, by omega, by omega, ?_⟩
  intro ⟨t, ht⟩
  show affine3d c e (o0 + 32 * o1 + t * (d0 + 32 * d1 + 1024 * d2).toNat)
    = affine3d c e (o0 + 32 * o1)
  -- digits of lane `t`
  have m0 : ∀ d : Int, -4 ≤ d → d ≤ 4 → ∀ o : Nat, ((0 ≤ d ∧ o = 0) ∨ (d < 0 ∧ o = 31)) →
      0 ≤ (o : Int) + t * d ∧ (o : Int) + t * d < 32 := by
    intro d h1 h2 o ho
    have h3 : (t : Int) * d ≤ 7 * max d 0 := mul_le_of_box (by omega) (by omega) (by omega)
      (by omega)
    have h4 : (t : Int) * (-d) ≤ 7 * max (-d) 0 := mul_le_of_box (by omega) (by omega) (by omega)
      (by omega)
    rw [Int.mul_neg] at h4
    constructor <;> omega
  have x0 := m0 d0 r0.1 r0.2 o0 ho0
  have x1 := m0 d1 r1.1 r1.2 o1 ho1
  obtain ⟨X0, hX0⟩ := Int.eq_ofNat_of_zero_le x0.1
  obtain ⟨X1, hX1⟩ := Int.eq_ofNat_of_zero_le x1.1
  have eX : o0 + 32 * o1 + t * (d0 + 32 * d1 + 1024 * d2).toNat = X0 + 32 * X1 + 1024 * (t * d2) := by
    apply Int.ofNat_inj.mp
    rw [Int.natCast_add, Int.natCast_mul t, Int.toNat_of_nonneg (by omega), Int.mul_add,
      Int.mul_add, Int.mul_left_comm (t : Int) 32 d1, Int.mul_left_comm (t : Int) 1024]
    rw [Int.natCast_add, Int.natCast_add, Int.natCast_add, Int.natCast_mul 1024, Int.natCast_mul t]
    omega
  have eO : o0 + 32 * o1 = o0 + 32 * o1 + 1024 * 0 := rfl
  rw [eX, affine3d_digits (by omega) (by omega), eO,
    affine3d_digits (by omega) (by omega)]
  -- the two values differ by `t` times the conflict vector
  have hfin : (((X0 + c * X1 + e * (t * d2) : Nat) : Int)) - ((o0 + c * o1 + e * 0 : Nat) : Int)
      = t * (d0 + c * d1 + e * d2) := by
    rw [Int.natCast_add, Int.natCast_add, Int.natCast_mul c, ← hX1, ← hX0, Int.natCast_mul e,
      Int.natCast_mul t, Int.natCast_add, Int.natCast_add, Int.natCast_mul c, Nat.mul_zero]
    simp only [Int.mul_add, Int.mul_left_comm]
    omega
  have hdt : (32 : Int) ∣ (((X0 + c * X1 + e * (t * d2) : Nat) : Int))
      - ((o0 + c * o1 + e * 0 : Nat) : Int) := by
    rw [hfin]; exact Int.dvd_mul_of_dvd_right hdvd
  omega

/-! ## Row-offset tables -/

/-- Lanes on bank `bk` among `n` steps of stride `s` from `x`, stopping when leaving `[0, N)`. -/
@[specialize] def runCount (T : Nat → Nat) (N bk s : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x =>
    if x < N then (if T x = bk then runCount T N bk s n (x + s) + 1 else runCount T N bk s n (x + s))
    else 0

/-- For each stride and each start with at least `bound + 1` lanes in range, count the lanes that
share the bank of the first one. -/
@[specialize] def checkTable (T : Nat → Nat) (N L bound : Nat) : Bool :=
  (List.range N).all (fun s' => (List.range (N - bound * (s' + 1))).all (fun x =>
    decide (runCount T N (T x) (s' + 1) L x ≤ bound)))

theorem runCount_succ (T : Nat → Nat) (N bk s n x : Nat) :
    runCount T N bk s (n + 1) x = if x < N then
      (if T x = bk then runCount T N bk s n (x + s) + 1 else runCount T N bk s n (x + s)) else 0 :=
  rfl

theorem runCount_eq (T : Nat → Nat) (N bk s n x : Nat) :
    runCount T N bk s n x
      = cntN n (fun i => decide (x + i * s < N) && decide (T (x + i * s) = bk)) := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    have hsplit : cntN (n + 1) (fun i => decide (x + i * s < N) && decide (T (x + i * s) = bk))
        = (decide (x < N) && decide (T x = bk)).toNat
          + cntN n (fun i => decide (x + s + i * s < N) && decide (T (x + s + i * s) = bk)) := by
      unfold cntN
      rw [Nat.add_comm n 1, sumN_split]
      have h0 : sumN 1 (fun i => (decide (x + i * s < N) && decide (T (x + i * s) = bk)).toNat)
          = (decide (x < N) && decide (T x = bk)).toNat := by
        rw [sumN_succ, Nat.zero_mul]; simp [sumN]
      rw [h0]
      apply congrArg
      apply sumN_congr
      intro i _
      have e : x + (1 + i) * s = x + s + i * s := by rw [Nat.add_mul, Nat.one_mul]; omega
      show (decide (x + (1 + i) * s < N) && decide (T (x + (1 + i) * s) = bk)).toNat = _
      rw [e]
    rw [hsplit, ← ih, runCount_succ]
    by_cases h1 : x < N
    · rw [ite_eq_left h1, decide_eq_true h1, Bool.true_and]
      by_cases h2 : T x = bk
      · rw [ite_eq_left h2, toNat_decide_true h2, Nat.add_comm]
      · rw [ite_eq_right h2, toNat_decide_false h2, Nat.zero_add]
    · rw [ite_eq_right h1, decide_eq_false h1, Bool.false_and]
      cases n with
      | zero => rfl
      | succ n =>
        have h3 : ¬ x + s < N := by omega
        rw [runCount_succ, ite_eq_right h3]; rfl

theorem runCount_mono (T : Nat → Nat) (N bk s x : Nat) {n m : Nat} (h : n ≤ m) :
    runCount T N bk s n x ≤ runCount T N bk s m x := by
  rw [runCount_eq, runCount_eq]; exact sumN_mono h _

/-- It is enough to bound runs that start on the bank being counted and whose first `bound + 1`
lanes stay in range. -/
theorem laneLoad_le_of_runs {T : Nat → Nat} {N L bound s : Nat}
    (h : ∀ x, x + bound * s < N → runCount T N (T x) s L x ≤ bound) (b bk : Nat) :
    laneLoad N L T s b bk ≤ bound := by
  have hself : ∀ x, runCount T N (T x) s L x ≤ bound := by
    intro x
    by_cases hr : x + bound * s < N
    · exact h x hr
    · rw [runCount_eq]
      apply cntN_le_of_inj (fun i => i)
      · intro i _ hi
        have h1 := of_decide_eq_true ((Bool.and_eq_true _ _).mp hi).1
        show i < bound
        by_cases hib : i < bound
        · exact hib
        · have := Nat.mul_le_mul_right s (Nat.le_of_not_lt hib)
          exfalso; omega
      · intro i j _ _ _ _ e; exact e
  -- skip lanes until the first one on the bank
  have hall : ∀ n, n ≤ L → ∀ x, runCount T N bk s n x ≤ bound := by
    intro n
    induction n with
    | zero => intro _ x; exact Nat.zero_le _
    | succ n ih =>
      intro hn x
      by_cases h1 : x < N
      · by_cases h2 : T x = bk
        · have h3 := hself x
          rw [h2] at h3
          exact Nat.le_trans (runCount_mono T N bk s x hn) h3
        · rw [runCount_succ, ite_eq_left h1, ite_eq_right h2]
          exact ih (by omega) (x + s)
      · rw [runCount_succ, ite_eq_right h1]; exact Nat.zero_le _
  rw [laneLoad_eq, ← runCount_eq]
  exact hall L (Nat.le_refl L) b

/-- **Soundness of the table check** for strides `1 ≤ s ≤ N`. -/
theorem checkTable_sound {T : Nat → Nat} {N L bound : Nat} (h : checkTable T N L bound = true)
    {s : Nat} (hs : 1 ≤ s) (hsN : s ≤ N) (b bk : Nat) : laneLoad N L T s b bk ≤ bound := by
  apply laneLoad_le_of_runs
  intro x hx
  have h1 := List.all_eq_true.mp h (s - 1) (List.mem_range.mpr (by omega))
  have e : s - 1 + 1 = s := by omega
  rw [e] at h1
  exact of_decide_eq_true (List.all_eq_true.mp h1 x (List.mem_range.mpr (by omega)))

/-! ### A form of the check that the kernel evaluates quickly -/

/-- `runCount` written with recursors and `Nat` primitives. -/
def kRun (T : Nat → Nat) (N bk s n : Nat) : Nat → Nat :=
  Nat.rec (motive := fun _ => Nat → Nat) (fun _ => 0)
    (fun _ ih x => cond (Nat.ble N x) 0
      (cond (Nat.beq (T x) bk) (Nat.succ (ih (Nat.add x s))) (ih (Nat.add x s)))) n

/-- Bounded universal quantifier written with a recursor. -/
def kAll (n : Nat) (P : Nat → Bool) : Bool :=
  Nat.rec (motive := fun _ => Bool) true (fun i ih => cond (P i) ih false) n

theorem kAll_elim {n : Nat} {P : Nat → Bool} (h : kAll n P = true) : ∀ i, i < n → P i = true := by
  induction n with
  | zero => intro i hi; exact absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    intro i hi
    have h' : cond (P n) (kAll n P) false = true := h
    cases hP : P n with
    | false => rw [hP] at h'; exact Bool.noConfusion h'
    | true =>
      rw [hP] at h'
      by_cases hin : i = n
      · rw [hin]; exact hP
      · exact ih h' i (by omega)

theorem kRun_eq {T T' : Nat → Nat} {N : Nat} (hT : ∀ x, x < N → T' x = T x) (bk s n x : Nat) :
    kRun T' N bk s n x = runCount T N bk s n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    have h : kRun T' N bk s (n + 1) x = cond (Nat.ble N x) 0
      (cond (Nat.beq (T' x) bk) (kRun T' N bk s n (x + s) + 1) (kRun T' N bk s n (x + s))) := rfl
    rw [h, ih, runCount_succ]
    by_cases h1 : x < N
    · have h2 : Nat.ble N x = false := by
        cases hb : Nat.ble N x with
        | false => rfl
        | true => have := Nat.le_of_ble_eq_true hb; exfalso; omega
      rw [ite_eq_left h1, h2, hT x h1]
      by_cases h3 : T x = bk
      · rw [ite_eq_left h3, h3, Nat.beq_refl]; rfl
      · have h4 : Nat.beq (T x) bk = false := by
          cases hb : Nat.beq (T x) bk with
          | false => rfl
          | true => exact absurd (Nat.eq_of_beq_eq_true hb) h3
        rw [ite_eq_right h3, h4]; rfl
    · have h2 : Nat.ble N x = true := Nat.ble_eq_true_of_le (by omega)
      rw [ite_eq_right h1, h2]; rfl

/-- Row offsets of the `16`-bank table. -/
def g16 : Array Nat := #[0, 8, 11, 13, 9, 6, 0, 10, 6, 2, 1, 4, 13, 4, 13, 4]

/-- Bank map of the `16`-bank table on `256` words. -/
def table16 (x : Nat) : Nat := (x + g16[x / 16]!) % 16

/-- The `256` values of `table16`, four bits each. -/
def table16Bits : Nat :=
  35157813903477534390962448637159340836189121410662290759765003159733365667601259203275013129062991585869965177115202430563699721216116926584112476171249076964546127654421785201669300503410178385651540050685677362855844338063248778745083908192395248043400593929542899331411394163151786751529339274806443651600

/-- `table16` read from the packed literal. -/
def table16K (x : Nat) : Nat := Nat.land (Nat.shiftRight table16Bits (Nat.mul 4 x)) 15

theorem table16K_eq : ∀ x, x < 256 → table16K x = table16 x := by decide +kernel

/-- All runs of stride `s ≤ 63` starting at `x` with `x + 4 * s < 256`. -/
theorem table16_check :
    kAll 63 (fun s' => kAll (Nat.sub 256 (Nat.mul 4 (Nat.succ s'))) (fun x =>
      Nat.ble (kRun table16K 256 (table16K x) (Nat.succ s') 16 x) 4)) = true := by
  decide +kernel

theorem table16_load_le {s : Nat} (hs : 1 ≤ s) (b bk : Nat) :
    laneLoad 256 16 table16 s b bk ≤ 4 := by
  apply laneLoad_le_of_runs
  intro x hx
  have h1 := kAll_elim table16_check (s - 1) (by omega)
  have e : Nat.succ (s - 1) = s := by omega
  rw [e] at h1
  have h2 : Nat.ble (kRun table16K 256 (table16K x) s 16 x) 4 = true :=
    kAll_elim h1 x (show x < 256 - 4 * s by omega)
  rw [kRun_eq table16K_eq, table16K_eq x (by omega)] at h2
  exact Nat.le_of_ble_eq_true h2

/-- **Non-affine separation.**  The table keeps every bank at `4` lanes or fewer, while every
affine map with odd multiplier has a progression with at least `6` lanes on one bank. -/
theorem nonaffine_16_beats_affine :
    (∀ s b bk, 1 ≤ s → s < 256 → b < 256 → bk < 16 → laneLoad 256 16 table16 s b bk ≤ 4) ∧
    (∀ c, c % 2 = 1 → ∃ s b bk, 1 ≤ s ∧ s < 256 ∧ b < 256 ∧
      6 ≤ laneLoad 256 16 (affine2d 16 c) s b bk) :=
  ⟨fun _ b bk hs _ _ _ => table16_load_le hs b bk, affine2d_16_opt.1⟩

/-- Row offsets of the `32`-bank table on `8192` words. -/
def g256 : Array Nat :=
  #[14, 3, 30, 29, 24, 28, 10, 31, 0, 13, 27, 24, 26, 24, 18, 7,
    30, 14, 1, 1, 26, 30, 22, 13, 20, 3, 12, 25, 3, 28, 4, 0,
    29, 20, 25, 4, 14, 30, 9, 0, 20, 9, 31, 19, 12, 31, 22, 9,
    2, 20, 4, 20, 27, 1, 8, 20, 5, 30, 14, 1, 24, 21, 26, 8,
    6, 18, 4, 26, 16, 13, 1, 23, 5, 30, 12, 22, 29, 3, 22, 18,
    3, 6, 5, 26, 29, 5, 7, 22, 19, 24, 23, 22, 1, 21, 5, 11,
    14, 12, 9, 20, 31, 20, 29, 15, 22, 23, 4, 9, 16, 16, 21, 25,
    14, 3, 17, 1, 19, 16, 22, 15, 29, 29, 23, 3, 23, 22, 10, 26,
    1, 1, 5, 7, 0, 13, 11, 31, 23, 20, 0, 5, 24, 15, 9, 1,
    24, 3, 12, 19, 15, 10, 6, 19, 1, 28, 14, 16, 20, 11, 12, 5,
    14, 1, 3, 31, 31, 3, 27, 2, 22, 28, 0, 24, 31, 24, 25, 9,
    18, 16, 21, 19, 29, 6, 27, 26, 24, 24, 3, 20, 28, 0, 2, 15,
    0, 8, 3, 16, 23, 22, 13, 30, 8, 21, 25, 31, 19, 23, 25, 4,
    18, 10, 14, 7, 23, 4, 9, 6, 19, 6, 3, 16, 7, 13, 27, 1,
    0, 4, 31, 7, 4, 21, 15, 27, 7, 22, 12, 29, 27, 29, 28, 18,
    13, 6, 14, 2, 13, 30, 1, 25, 2, 28, 21, 24, 29, 0, 29, 4]

theorem g256_size : g256.size = 256 := by decide +kernel

/-- Executable check that the row-offset table `g` keeps every bank at `bound` lanes or fewer for
every in-range progression on `8192` words. -/
def checkTable8192 (g : Array Nat) (bound : Nat) : Bool :=
  checkTable (fun x => (x + g[x / 32]!) % 32) 8192 32 bound

/-- **Soundness of the `8192`-word check.** -/
theorem checkTable8192_sound {g : Array Nat} {bound : Nat} (_hsize : g.size = 256)
    (h : checkTable8192 g bound = true) :
    ∀ s b bk, 1 ≤ s → s < 8192 → b < 8192 → bk < 32 →
      (List.range 32).countP (fun i => decide (b + i * s < 8192) &&
        decide (((b + i * s) + g[(b + i * s) / 32]!) % 32 = bk)) ≤ bound :=
  fun _ b bk hs hs' _ _ => checkTable_sound h hs (Nat.le_of_lt hs') b bk

end K1GatherColumn
