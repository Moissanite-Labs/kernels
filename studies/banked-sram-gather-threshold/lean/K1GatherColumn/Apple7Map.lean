import K1GatherColumn.Obstruction

/-
K1 / Apple7Map: the block-rotation address map, its inverse, its two conflict bounds, and
concrete tile and modular-wrap results.
-/

namespace K1GatherColumn

/-! ## The map -/

/-- Rotate the low digit of the column inside its block of size `h` by the row start. -/
def apple7Addr (B p h x : Nat) : Nat :=
  let c := x % B
  let row := x - c
  row + (c / h) * h + ((row % p + c) % h)

/-- Bank of word `x` after the rotation. -/
def apple7Bank (B p h x : Nat) : Nat := apple7Addr B p h x % B

/-- Explicit inverse of `apple7Addr`: rotate back. -/
def apple7Inv (B p h y : Nat) : Nat :=
  let c := y % B
  let row := y - c
  row + (c / h) * h + ((c + (h - row % p % h)) % h)

/-- Same-field load: records `r < B` whose field `j` lies in bank `b` under `f`. -/
def bankLoad (B p : Nat) (f : Nat → Nat) (b j : Nat) : Nat :=
  (List.range B).countP (fun r => decide (f (r * p + j) = b))

/-- Number of distinct fields `j < p` that bank `b` holds for some record `r < B`. -/
def fieldSpread (B p : Nat) (f : Nat → Nat) (b : Nat) : Nat :=
  (List.range p).countP (fun j => (List.range B).any (fun r => decide (f (r * p + j) = b)))

/-! ## Block arithmetic -/

theorem block_lt {B h c z : Nat} (hd : h ∣ B) (hc : c < B) (hz : z < h) : c / h * h + z < B := by
  obtain ⟨m, rfl⟩ := hd
  have h1 : c / h < m := (Nat.div_lt_iff_lt_mul (by omega)).mpr (by rw [Nat.mul_comm]; exact hc)
  have h2 : (c / h + 1) * h ≤ m * h := Nat.mul_le_mul_right h h1
  rw [Nat.succ_mul, Nat.mul_comm m] at h2
  omega

theorem block_div {h a z : Nat} (hz : z < h) : (a * h + z) / h = a := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hz, Nat.add_zero]

theorem block_mod (h a z : Nat) : (a * h + z) % h = z % h := by
  rw [Nat.mul_comm, Nat.mul_add_mod]

theorem rot_back {h : Nat} (hh : 0 < h) (s c : Nat) :
    ((s + c) % h + (h - s % h)) % h = c % h := by
  have h1 := Nat.mod_lt s hh
  have h2 := Nat.div_add_mod s h
  rw [Nat.mod_add_mod]
  have h3 : s + c + (h - s % h) = h * (s / h + 1) + c := by rw [Nat.mul_add]; omega
  rw [h3, Nat.mul_add_mod]

theorem rot_forth {h : Nat} (hh : 0 < h) (s c : Nat) :
    (s + (c + (h - s % h)) % h) % h = c % h := by
  have h1 := Nat.mod_lt s hh
  have h2 := Nat.div_add_mod s h
  rw [Nat.add_mod_mod]
  have h3 : s + (c + (h - s % h)) = h * (s / h + 1) + c := by rw [Nat.mul_add]; omega
  rw [h3, Nat.mul_add_mod]

theorem row_eq (B x : Nat) : x - x % B = B * (x / B) := by
  have := Nat.div_add_mod x B
  omega

theorem apple7Addr_eq (B p h x : Nat) :
    apple7Addr B p h x
      = B * (x / B) + (x % B / h * h + (B * (x / B) % p + x % B) % h) := by
  unfold apple7Addr
  simp only []
  rw [row_eq, Nat.add_assoc]

theorem apple7Inv_eq (B p h y : Nat) :
    apple7Inv B p h y
      = B * (y / B) + (y % B / h * h + (y % B + (h - B * (y / B) % p % h)) % h) := by
  unfold apple7Inv
  simp only []
  rw [row_eq, Nat.add_assoc]

theorem split_row {B r z : Nat} (hz : z < B) : (B * r + z) / B = r ∧ (B * r + z) % B = z := by
  constructor
  · rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hz, Nat.add_zero]
  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hz]

theorem apple7Addr_split {B p h x : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B) :
    apple7Addr B p h x / B = x / B ∧
      apple7Addr B p h x % B = x % B / h * h + (B * (x / B) % p + x % B) % h := by
  rw [apple7Addr_eq]
  exact split_row (block_lt hd (Nat.mod_lt x hB) (Nat.mod_lt _ hh))

theorem apple7Inv_split {B p h y : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B) :
    apple7Inv B p h y / B = y / B ∧
      apple7Inv B p h y % B = y % B / h * h + (y % B + (h - B * (y / B) % p % h)) % h := by
  rw [apple7Inv_eq]
  exact split_row (block_lt hd (Nat.mod_lt y hB) (Nat.mod_lt _ hh))

theorem apple7Inv_addr {B p h : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B) (x : Nat) :
    apple7Inv B p h (apple7Addr B p h x) = x := by
  obtain ⟨h1, h2⟩ := apple7Addr_split (p := p) (x := x) hB hh hd
  rw [apple7Inv_eq, h1, h2, block_div (Nat.mod_lt _ hh)]
  have h3 : (x % B / h * h + (B * (x / B) % p + x % B) % h + (h - B * (x / B) % p % h)) % h
      = x % B % h := by
    rw [Nat.add_assoc, block_mod]; exact rot_back hh _ _
  rw [h3, Nat.mul_comm (x % B / h), Nat.div_add_mod, Nat.div_add_mod]

theorem apple7Addr_inv {B p h : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B) (y : Nat) :
    apple7Addr B p h (apple7Inv B p h y) = y := by
  obtain ⟨h1, h2⟩ := apple7Inv_split (p := p) (y := y) hB hh hd
  rw [apple7Addr_eq, h1, h2, block_div (Nat.mod_lt _ hh)]
  have h3 : (B * (y / B) % p + (y % B / h * h + (y % B + (h - B * (y / B) % p % h)) % h)) % h
      = y % B % h := by
    rw [Nat.add_left_comm, block_mod]; exact rot_forth hh _ _
  rw [h3, Nat.mul_comm (y % B / h), Nat.div_add_mod, Nat.div_add_mod]

/-- The map keeps every word in its row and permutes `[0, B * p)`, with explicit inverse
`apple7Inv`. -/
theorem apple7Addr_row_preserving {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) :
    (∀ x, apple7Addr B p h x / B = x / B) ∧
    (∀ x, x < B * p →
      apple7Addr B p h x < B * p ∧ apple7Inv B p h x < B * p ∧
      apple7Inv B p h (apple7Addr B p h x) = x ∧ apple7Addr B p h (apple7Inv B p h x) = x) := by
  constructor
  · intro x
    by_cases hB : 0 < B
    · exact (apple7Addr_split hB hh hd).1
    · have : B = 0 := by omega
      subst this
      rw [Nat.div_zero, Nat.div_zero]
  · intro x hx
    have hB : 0 < B := Nat.pos_of_mul_pos_right (Nat.lt_of_le_of_lt (Nat.zero_le x) hx)
    rw [Nat.mul_comm] at hx ⊢
    have hxd := (Nat.div_lt_iff_lt_mul hB).mpr hx
    refine ⟨(Nat.div_lt_iff_lt_mul hB).mp ?_, (Nat.div_lt_iff_lt_mul hB).mp ?_,
      apple7Inv_addr hB hh hd x, apple7Addr_inv hB hh hd x⟩
    · rw [(apple7Addr_split hB hh hd).1]; exact hxd
    · rw [(apple7Inv_split hB hh hd).1]; exact hxd

/-- `apple7Addr` as a self-map of `Fin (B * p)`. -/
def apple7AddrFin {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) (x : Fin (B * p)) : Fin (B * p) :=
  ⟨apple7Addr B p h x.val, ((apple7Addr_row_preserving hh hd).2 x.val x.isLt).1⟩

/-- The self-map of `Fin (B * p)` is injective and surjective. -/
theorem apple7AddrFin_bijective {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) :
    Function.Injective (apple7AddrFin (B := B) (p := p) hh hd) ∧
      Function.Surjective (apple7AddrFin (B := B) (p := p) hh hd) := by
  constructor
  · intro x y e
    have e1 : apple7Addr B p h x.val = apple7Addr B p h y.val := Fin.mk.inj e
    have hx := ((apple7Addr_row_preserving (p := p) hh hd).2 x.val x.isLt).2.2.1
    have hy := ((apple7Addr_row_preserving (p := p) hh hd).2 y.val y.isLt).2.2.1
    apply Fin.ext
    rw [← hx, ← hy, e1]
  · intro y
    have hy := (apple7Addr_row_preserving (p := p) hh hd).2 y.val y.isLt
    exact ⟨⟨apple7Inv B p h y.val, hy.2.1⟩, Fin.ext hy.2.2.2⟩

/-! ## Conflict bounds -/

theorem apple7Bank_eq {B p h x : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B) :
    apple7Bank B p h x = x % B / h * h + (B * (x / B) % p + x % B) % h :=
  (apple7Addr_split hB hh hd).2

theorem apple7Bank_block {B p h x b : Nat} (hB : 0 < B) (hh : 0 < h) (hd : h ∣ B)
    (e : apple7Bank B p h x = b) :
    x % B / h = b / h ∧ (B * (x / B) % p + x % B) % h = b % h := by
  rw [apple7Bank_eq hB hh hd] at e
  subst e
  refine ⟨(block_div (Nat.mod_lt _ hh)).symm, ?_⟩
  rw [block_mod, Nat.mod_mod]

/-- Records are determined by their residue class and by the column of the word. -/
theorem record_inj {B p g j r r' : Nat} (hg : 0 < g) (hgB : g = Nat.gcd B p) (hle : r ≤ r')
    (hq : r / (B / g) = r' / (B / g)) (e : (r * p + j) % B = (r' * p + j) % B) : r = r' := by
  have hgB' : g ∣ B := by rw [hgB]; exact Nat.gcd_dvd_left B p
  have hgp : g ∣ p := by rw [hgB]; exact Nat.gcd_dvd_right B p
  have h1 := Nat.sub_mod_eq_zero_of_mod_eq e.symm
  have h2 : r' * p + j - (r * p + j) = (r' - r) * p := by rw [Nat.sub_mul]; omega
  rw [h2] at h1
  have h3 : B ∣ (r' - r) * p := Nat.dvd_of_mod_eq_zero h1
  have h4 : B / g ∣ (r' - r) * (p / g) := by
    apply Nat.dvd_of_mul_dvd_mul_left hg
    rw [Nat.mul_div_cancel' hgB', Nat.mul_left_comm, Nat.mul_div_cancel' hgp]
    exact h3
  have hc : Nat.Coprime (B / g) (p / g) := by
    rw [hgB]; exact Nat.coprime_div_gcd_div_gcd (by rw [← hgB]; exact hg)
  have h5 : B / g ∣ r' - r := Nat.Coprime.dvd_of_dvd_mul_right hc h4
  by_cases h0 : r = r'
  · exact h0
  · exfalso
    have h6 := Nat.le_of_dvd (by omega) h5
    by_cases hz : 0 < B / g
    · have h7 : (r + B / g) / (B / g) ≤ r' / (B / g) := Nat.div_le_div_right (by omega)
      rw [Nat.add_div_right _ hz] at h7
      omega
    · rw [Nat.eq_zero_of_not_pos hz] at h5
      have := Nat.eq_zero_of_zero_dvd h5
      omega

/-- **Same-field bound.**  At most `h` of the `B` records put field `j` on bank `b`. -/
theorem apple7Bank_H_le {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) (hp : 0 < p)
    (hg : Nat.gcd B p ∣ h) (b j : Nat) : bankLoad B p (apple7Bank B p h) b j ≤ h := by
  unfold bankLoad
  rw [countP_range]
  obtain ⟨g, hgdef⟩ : ∃ g, g = Nat.gcd B p := ⟨_, rfl⟩
  have hg0 : 0 < g := by rw [hgdef]; exact Nat.gcd_pos_of_pos_right B hp
  have hgB : g ∣ B := by rw [hgdef]; exact Nat.gcd_dvd_left B p
  have hgp : g ∣ p := by rw [hgdef]; exact Nat.gcd_dvd_right B p
  rw [← hgdef] at hg
  have hgh : g * (h / g) = h := Nat.mul_div_cancel' hg
  have hblk : ∀ r, r < B → decide (apple7Bank B p h (r * p + j) = b) = true →
      (r * p + j) % B / h = b / h := fun r hr e =>
    (apple7Bank_block (by omega) hh hd (of_decide_eq_true e)).1
  have hlow : ∀ r, (r * p + j) % B % h / g < h / g := by
    intro r
    apply (Nat.div_lt_iff_lt_mul hg0).mpr
    rw [Nat.mul_comm (h / g), hgh]; exact Nat.mod_lt _ hh
  -- every column is congruent to `j` modulo `g`
  have hres : ∀ r, (r * p + j) % B % h % g = j % g := by
    intro r
    rw [Nat.mod_mod_of_dvd _ hg, Nat.mod_mod_of_dvd _ hgB]
    obtain ⟨p', rfl⟩ := hgp
    rw [Nat.mul_left_comm, Nat.mul_add_mod]
  apply cntN_le_of_inj (fun r => r / (B / g) * (h / g) + (r * p + j) % B % h / g)
  · intro r hr _
    have h1 : r / (B / g) < g := by
      have hBg : g * (B / g) = B := Nat.mul_div_cancel' hgB
      apply (Nat.div_lt_iff_lt_mul (Nat.div_pos (Nat.le_of_dvd (by omega) hgB) hg0)).mpr
      rw [hBg]; exact hr
    have h2 : (r / (B / g) + 1) * (h / g) ≤ g * (h / g) := Nat.mul_le_mul_right _ h1
    have h3 := hlow r
    rw [Nat.succ_mul, hgh] at h2
    show r / (B / g) * (h / g) + (r * p + j) % B % h / g < h
    omega
  · intro r r' hr hr' e1 e2 e
    have e' : r / (B / g) * (h / g) + (r * p + j) % B % h / g
        = r' / (B / g) * (h / g) + (r' * p + j) % B % h / g := e
    have hq : r / (B / g) = r' / (B / g) := by
      rw [← block_div (a := r / (B / g)) (hlow r), e', block_div (hlow r')]
    have hl : (r * p + j) % B % h / g = (r' * p + j) % B % h / g := by
      rw [hq] at e'; exact Nat.add_left_cancel e'
    have hm : (r * p + j) % B % h = (r' * p + j) % B % h := by
      rw [← Nat.div_add_mod ((r * p + j) % B % h) g, hl, hres r, ← hres r', Nat.div_add_mod]
    have hc : (r * p + j) % B = (r' * p + j) % B := by
      rw [← Nat.div_add_mod ((r * p + j) % B) h, hblk r hr e1, ← hblk r' hr' e2, hm,
        Nat.div_add_mod]
    by_cases hle : r ≤ r'
    · exact record_inj hg0 hgdef hle hq hc
    · exact (record_inj hg0 hgdef (Nat.le_of_not_le hle) hq.symm hc.symm).symm

/-- A set of points covered by `K` explicit values has at most `K` elements. -/
theorem cntN_le_of_image {n K : Nat} {P : Nat → Bool} (φ : Nat → Nat)
    (h : ∀ j, j < n → P j = true → ∃ i, i < K ∧ j = φ i) : cntN n P ≤ K := by
  have h1 : cntN n P ≤ sumN n (fun j => sumN K (fun i => (decide (j = φ i)).toNat)) := by
    apply sumN_le
    intro j hj
    by_cases hP : P j = true
    · obtain ⟨i, hi, e⟩ := h j hj hP
      have h2 := le_sumN (f := fun i => (decide (j = φ i)).toNat) hi
      have h3 : (decide (j = φ i)).toNat = 1 := toNat_decide_true e
      have h4 := toNat_le_one (P j)
      have h5 : (decide (j = φ i)).toNat ≤ sumN K (fun i => (decide (j = φ i)).toNat) := h2
      omega
    · have : P j = false := by simpa using hP
      rw [this]; exact Nat.zero_le _
  rw [sumN_swap] at h1
  have h2 : sumN K (fun i => sumN n (fun j => (decide (j = φ i)).toNat)) ≤ sumN K (fun _ => 1) := by
    apply sumN_le
    intro i _
    apply cntN_le_one (P := fun j => decide (j = φ i))
    intro j j' _ _ e e'
    exact (of_decide_eq_true e).trans (of_decide_eq_true e').symm
  rw [sumN_const] at h2
  omega

/-- **Distinct-field bound.**  Every bank holds words of at most
`⌈(p + h - gcd B p) / h⌉` distinct fields. -/
theorem apple7Bank_W_le {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) (hp : 0 < p)
    (hg : Nat.gcd B p ∣ h) (b : Nat) (hb : b < B) :
    fieldSpread B p (apple7Bank B p h) b ≤ (p + h - Nat.gcd B p + h - 1) / h := by
  unfold fieldSpread
  rw [countP_range]
  have hB : 0 < B := by omega
  have hg0 : 0 < Nat.gcd B p := Nat.gcd_pos_of_pos_right B hp
  have hgh : Nat.gcd B p ≤ h := Nat.le_of_dvd hh hg
  have hgp : Nat.gcd B p ≤ p := Nat.le_of_dvd hp (Nat.gcd_dvd_right B p)
  apply cntN_le_of_image (fun i => (b / h * h + (i * h + b % h)) % p)
  intro j hj hP
  obtain ⟨r, _, hr⟩ := List.any_eq_true.mp hP
  obtain ⟨h1, h2⟩ := apple7Bank_block hB hh hd (of_decide_eq_true hr)
  obtain ⟨x, hx⟩ : ∃ x, x = r * p + j := ⟨_, rfl⟩
  rw [← hx] at h1 h2
  -- the row start is a multiple of the gcd, so its residue is at most `p - gcd`
  have hrow : B * (x / B) % p + Nat.gcd B p ≤ p := by
    have hlt := Nat.mod_lt (B * (x / B)) hp
    have hdv : Nat.gcd B p ∣ p - B * (x / B) % p := by
      apply Nat.dvd_sub (Nat.gcd_dvd_right B p)
      exact (Nat.dvd_mod_iff (Nat.gcd_dvd_right B p)).mpr
        (Nat.dvd_mul_right_of_dvd (Nat.gcd_dvd_left B p) _)
    have := Nat.le_of_dvd (by omega) hdv
    omega
  obtain ⟨s, hs⟩ : ∃ s, s = B * (x / B) % p := ⟨_, rfl⟩
  rw [← hs] at h2 hrow
  have hc : x % B = b / h * h + x % B % h := by
    rw [← h1, Nat.mul_comm]; exact (Nat.div_add_mod _ _).symm
  have hcm := Nat.mod_lt (x % B) hh
  refine ⟨(s + x % B % h) / h, ?_, ?_⟩
  · have h3 : (p + h - Nat.gcd B p + h - 1) = (p - Nat.gcd B p + (h - 1)) + h := by omega
    rw [h3, Nat.add_div_right _ hh]
    apply Nat.lt_succ_of_le
    exact Nat.div_le_div_right (by omega)
  · have h4 : (s + x % B % h) % h = b % h := by rw [← h2, Nat.add_mod_mod]
    have h5 : (s + x % B % h) / h * h + b % h = s + x % B % h := by
      rw [← h4, Nat.mul_comm]; exact Nat.div_add_mod _ _
    show j = (b / h * h + ((s + x % B % h) / h * h + b % h)) % p
    rw [h5, Nat.add_left_comm, ← hc, hs, Nat.mod_add_mod, Nat.div_add_mod, hx,
      Nat.mul_comm r p, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]

/-! ## Concrete tiles -/

/-- `41` fields, blocks of `16`: loads `16` and `4`, and `3` is impossible for any layout. -/
theorem apple7_41_h16_optimal :
    (∀ b j, bankLoad 32 41 (apple7Bank 32 41 16) b j ≤ 16) ∧
    (∀ b, b < 32 → fieldSpread 32 41 (apple7Bank 32 41 16) b ≤ 4) ∧
    ¬ FeasibleMatrix 32 41 16 3 :=
  ⟨apple7Bank_H_le (by decide) (by decide) (by decide) (by decide),
    apple7Bank_W_le (by decide) (by decide) (by decide) (by decide), apple7_41_obstructed⟩

/-- `41` fields, blocks of `8`. -/
theorem apple7_41_h8_optimal :
    (∀ b j, bankLoad 32 41 (apple7Bank 32 41 8) b j ≤ 8) ∧
    (∀ b, b < 32 → fieldSpread 32 41 (apple7Bank 32 41 8) b ≤ 6) :=
  ⟨apple7Bank_H_le (by decide) (by decide) (by decide) (by decide),
    apple7Bank_W_le (by decide) (by decide) (by decide) (by decide)⟩

/-- The digit-affine swizzle with multipliers `23` and `31`. -/
def oldSwizzle (x : Nat) : Nat := (x + 23 * (x / 32) + 31 * (x / 1024)) % 32

/-- `66` fields, blocks of `8`; the swizzle `(23, 31)` spreads bank `9` over `18` fields. -/
theorem apple7_66_h8_optimal :
    (∀ b j, bankLoad 32 66 (apple7Bank 32 66 8) b j ≤ 8) ∧
    (∀ b, b < 32 → fieldSpread 32 66 (apple7Bank 32 66 8) b ≤ 9) ∧
    fieldSpread 32 66 oldSwizzle 9 = 18 :=
  ⟨apple7Bank_H_le (by decide) (by decide) (by decide) (by decide),
    apple7Bank_W_le (by decide) (by decide) (by decide) (by decide), by decide +kernel⟩

/-- `66` fields, blocks of `16`. -/
theorem apple7_66_h16_optimal :
    (∀ b j, bankLoad 32 66 (apple7Bank 32 66 16) b j ≤ 16) ∧
    (∀ b, b < 32 → fieldSpread 32 66 (apple7Bank 32 66 16) b ≤ 5) :=
  ⟨apple7Bank_H_le (by decide) (by decide) (by decide) (by decide),
    apple7Bank_W_le (by decide) (by decide) (by decide) (by decide)⟩

/-- Stride `13` from `173` puts lanes `0, 7, 24, 31` on bank `2`. -/
theorem apple7_41_sharpness_witness :
    [0, 7, 24, 31].map (fun i => 173 + i * 13) = [173, 264, 485, 576] ∧
    [173, 264, 485, 576].map (apple7Bank 32 41 16) = [2, 2, 2, 2] := by
  decide +kernel

/-! ## Modular wrap defeats the old swizzle -/

/-- The `32` addresses `(b + i * s) % N`. -/
def wrapProgression (N b s : Nat) : List Nat := (List.range 32).map (fun i => (b + i * s) % N)

theorem old_wrap_32768_32way :
    (wrapProgression 32768 0 1025).Nodup ∧
    (∀ x, x ∈ wrapProgression 32768 0 1025 → oldSwizzle x = 0) := by
  decide +kernel

theorem old_wrap_8192_10way :
    (wrapProgression 8192 0 372).Nodup ∧
    ∃ bk, bk < 32 ∧ 10 ≤ (wrapProgression 8192 0 372).countP (fun x => decide (oldSwizzle x = bk)) :=
  ⟨by decide +kernel, 9, by decide, by decide +kernel⟩

theorem old_wrap_8192_16way :
    (wrapProgression 8192 4176 2761).Nodup ∧
    ∃ bk, bk < 32 ∧
      16 ≤ (wrapProgression 8192 4176 2761).countP (fun x => decide (oldSwizzle x = bk)) :=
  ⟨by decide +kernel, 3, by decide, by decide +kernel⟩

end K1GatherColumn
